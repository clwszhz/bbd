#!/usr/bin/env python3
"""M2 native/unit and real MPI checks. All artifacts stay in this solver's build.

Run with build/toolchain/bin/python3 tests/milestone2_check.py.
The default covers both backends, four matrices, 4/8 ranks, depths 0..3,
serial/levels/ready/hybrid, and five numeric repetitions per case.
"""
from argparse import ArgumentParser
from array import array
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bbdlu.cli import options
from bbdlu.intra import execute, resolve
from bbdlu.kernels import Kernel, NativeTask

OUT = ROOT / 'build/m2-checks'
MATRICES = [ROOT.parent / 'matrices/asym12.mtx', ROOT.parent / 'matrices/Hamm-add32.mtx',
            ROOT.parent / 'build/preprocess-suite-compact/Hamm-hcircuit.csc.bin',
            ROOT.parent / 'build/preprocess-suite-compact/Freescale-transient.csc.bin']
ENV = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}


def check_cli():
    for n, threads, expected in ((127999, 8, 0), (128000, 8, 1), (192000, 8, 2),
                                  (384000, 8, 3), (1280000, 8, 3), (1280000, 1, 0),
                                  (12800000, 4, 2)):
        args = options([str(MATRICES[0]), '--depth', '3', '--intra-depth', 'auto', '--threads', str(threads)])
        resolve(args, n, 8)
        assert args.intra_depth == expected
        assert args.effective_depth == 3 + expected and args.local_nd_depth == 0
        assert args.intra_schedule == ('levels' if expected else 'serial')
    args = options([str(MATRICES[0])])
    resolve(args, 1_000_000, 4)
    assert (args.intra_depth, args.intra_schedule, args.owner_policy) == (0, 'serial', 'legacy')
    for flags in (['--intra-depth', '-1'], ['--intra-depth', 'x'], ['--intra-depth', '1', '--flat-bbd'],
                  ['--intra-phases', 'numeric,wrong'], ['--intra-phases', 'solve,solve']):
        result = subprocess.run([sys.executable, str(ROOT / 'bin/bbdlu'), str(MATRICES[0]), *flags],
                                env=ENV, capture_output=True)
        assert result.returncode != 0
    print('PASS CLI defaults, auto thresholds, independent ND and rejection rules', flush=True)


def check_scheduler():
    main = threading.get_ident()
    ids = range(1, 16)
    deps = {nid: ({2*nid, 2*nid+1} if nid < 8 else set()) for nid in ids}
    for mode, hybrid in (('serial', False), ('levels', False), ('levels', True), ('ready', False), ('ready', True)):
        published, tids, teams = {}, set(), []
        lock = threading.Lock()
        active = peak = budget = 0
        def prepare(nid, threads):
            assert threading.get_ident() == main
            assert deps[nid] <= published.keys()
            return tuple(published[c] for c in sorted(deps[nid]))
        def compute(nid, item, lane, threads):
            nonlocal active, peak, budget
            with lock:
                tids.add(threading.get_ident())
                teams.append((lane, threads))
                active += 1
                budget += threads
                assert budget <= 4
                peak = max(peak, active)
            time.sleep(.003)
            with lock:
                active -= 1
                budget -= threads
            return nid + sum(item)
        def publish(nid, result):
            assert threading.get_ident() == main
            published[nid] = result
        with ThreadPoolExecutor(4) as pool:
            execute(ids, deps, prepare, compute, publish, pool, 4, mode, hybrid=hybrid)
        assert published[1] == sum(ids)
        assert (peak == 1 if mode == 'serial' else peak > 1)
        assert (None, 4) in teams
        if not hybrid:
            assert all(threads == 1 for lane, threads in teams if lane is not None)
        else:
            assert any(lane is not None and threads == 2 for lane, threads in teams)
    print('PASS dependency scheduler: main-thread handoffs, concurrency, bounded hybrid teams, singleton execution', flush=True)


def check_updates():
    """Force packed tiled GEMM, run slices, scatter and partial-rectangle tiles.

    Compare every factor and every values slot, including Schur, byte-for-byte
    against the legacy geometry path, serial and OpenMP, five repeats each.
    """
    PACKED, SHARED, PACKED_ROW, DENSE_ROW = 1 << 59, 1 << 62, 1 << 61, 1 << 63
    for backend in ('blas', 'aocl'):
        kernel = Kernel(str(ROOT / f'build/{backend}/libbbdlu_blas.so'))
        fn = kernel._update_functions['pivoted_factor']
        for layout in ('direct', 'runs', 'scatter', 'partial'):
            w, r, c = 8, 328, 300
            panel_n = w * (w + r + c)
            columns = ([i + i//32 for i in range(c)] if layout == 'runs' else
                       [2*i for i in range(c)] if layout == 'scatter' else list(range(c)))
            targets = array('Q', [0]) * r
            targets.extend(columns)
            starts, total = [], panel_n
            for i in range(r):
                targets[i] = len(targets)
                starts.append(total)
                if layout == 'direct':
                    targets.extend((PACKED_ROW | DENSE_ROW, total))
                else:
                    row_cols = list(range(columns[-1] + 1))
                    targets.extend((PACKED_ROW | len(row_cols), total, *row_cols))
                total += columns[-1] + 1 + (i % 2 if layout == 'partial' else 0)
            tasks = (NativeTask * 1)(NativeTask(0, w, r, c, 0, SHARED | PACKED, 0))
            panels = (ct.c_ulonglong * panel_n)(*range(panel_n))
            target_view = Kernel.slot_view(targets)
            offsets = (ct.c_int * 2)(0, 1)
            original = array('d', [0.0]) * total
            for i in range(w):
                original[i*(w+1)] = 10.0 + i
            for i in range(w*w, panel_n):
                original[i] = (i % 23 - 11) * .001
            for i in range(panel_n, total):
                original[i] = (i % 17 - 8) * .002
            plan = kernel.update_plan_create(1, tasks, target_view)
            assert plan
            ws = kernel.workspace_create()
            try:
                for threads in (1, 4):
                    for _ in range(5):
                        legacy, planned = array('d', original), array('d', original)
                        factor_a, factor_b = (ct.c_double * panel_n)(), (ct.c_double * panel_n)()
                        failed_a, failed_b, used_a, used_b = (ct.c_int() for _ in range(4))
                        args_a = (1, offsets, tasks, panels, target_view, 1e-14, kernel.active_view(legacy),
                                  factor_a, threads, ct.byref(failed_a), ct.byref(used_a), None)
                        args_b = (1, offsets, tasks, panels, target_view, 1e-14, kernel.active_view(planned),
                                  factor_b, threads, ct.byref(failed_b), ct.byref(used_b), None)
                        assert kernel._factor_call('pivoted_factor', ws, *args_a) == 0
                        assert fn(*args_b, ws, plan) == 0
                        assert legacy.tobytes() == planned.tobytes(), (backend, layout, threads)
                        assert bytes(factor_a) == bytes(factor_b)
                        assert any(planned[i] != original[i] for i in starts)
            finally:
                kernel.update_plan_destroy(plan)
                kernel.workspace_destroy(ws)
    print('PASS both backends: packed tiled GEMM/runs/scatter/partial descriptors, all slots and factors bitwise equal (80 pairs)', flush=True)


def mpi_case(name, matrix, ranks, depth, intra, schedule, backend, extra=(), threads=8):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / 'build/toolchain/bin/mpiexec'), '-launcher', 'fork', '-n', str(ranks),
           sys.executable, str(ROOT / 'bin/bbdlu'), str(matrix), '--depth', str(depth),
           '--intra-depth', str(intra), '--intra-schedule', schedule, '--threads', str(threads),
           '--numeric-repeats', '5', '--mode', 'supernode', '--super-width', '16',
           '--kernel', str(ROOT / f'build/{backend}/libbbdlu_blas.so'), '--no-btf',
           '--refinement-steps', '2', '--log-dir', str(folder), '--solution', str(folder / 'solution.txt'), *extra]
    result = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=240)
    (folder / 'stdout.log').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (name, result.stdout[-1000:], result.stderr[-3000:])
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['passed'] and summary['relative_residual'] <= 1e-9
    assert (summary['mpi_depth'], summary['intra_depth'], summary['effective_depth']) == (depth, intra, depth+intra)
    assert summary['intra_schedule'] == schedule
    cross_edges, node_owners, observed = set(), {}, False
    for rank in range(ranks):
        events = [json.loads(line) for line in (folder / f'rank-{rank:02d}.jsonl').read_text().splitlines()]
        metrics = [e for e in events if e['event'] == 'metrics']
        assert len(metrics) == 5
        assert len({e['solution_sha256'] for e in metrics}) == 1, (name, rank, 'nondeterministic repeats')
        for metric in metrics:
            repeat = metric.get('repeat', 0)
            factors = [e for e in events if e['event'] == 'factor' and e.get('repeat', 0) == repeat]
            assert all(e['end_s'] >= e['start_s'] and e['factor_s'] >= 0 for e in factors)
            if factors:
                span = max(e['end_s'] for e in factors) - min(e['start_s'] for e in factors)
                assert metric['factor_wall_s'] >= span
                observed |= any(a['node'] != b['node'] and a['start_s'] < b['start_s'] < a['end_s']
                                for a in factors for b in factors)
        for e in events:
            if e['event'] == 'factor':
                node_owners[e['node']] = rank
                if intra and e['depth'] >= depth:
                    owner = (e['node'] >> (e['depth']-depth)) - (1 << depth)
                    if '--owner-order' in extra:
                        owner = int(extra[extra.index('--owner-order')+1].split(',')[owner])
                    assert rank == owner
            if e.get('phase') == 'schur' and e.get('operation') == 'send':
                cross_edges.add(e['node'])
    assert len(cross_edges) == ranks - 1, (name, cross_edges)
    solution = [float(v) for v in (folder / 'solution.txt').read_text().split()]
    print(f"PASS {name}: residual={summary['relative_residual']:.3g}, MPI edges={len(cross_edges)}, overlap={observed}", flush=True)
    return summary, solution


def check_mpi(backends):
    total = 0
    for backend in backends:
        for matrix in MATRICES:
            for ranks in (4, 8):
                depth = int(math.log2(ranks))
                for intra in range(4):
                    prefix = f'{backend}-{matrix.stem}-{ranks}-d{intra}'
                    base, expected = mpi_case(prefix+'-serial', matrix, ranks, depth, intra, 'serial', backend)
                    total += 1
                    for mode, extra in (('levels', ()), ('ready', ()), ('levels', ('--intra-hybrid-threads',)),
                                        ('levels', ('--no-precompute-updates',)),
                                        ('ready', ('--intra-hybrid-threads',))):
                        label = mode+'-hybrid' if '--intra-hybrid-threads' in extra else 'runtime-updates' if extra else mode
                        result, actual = mpi_case(prefix+'-'+label, matrix, ranks, depth, intra, mode, backend, extra)
                        assert base['permutation_sha256'] == result['permutation_sha256']
                        if '--no-precompute-updates' in extra:
                            assert base['relative_residual'] == result['relative_residual']
                        error = max((abs(a-b) for a,b in zip(expected, actual)), default=0.0)
                        assert len(actual) == len(expected) and error < 1e-12, (prefix, label, error)
                        total += 1
    # Per-phase gating, central/native preparation, nonpersistent lanes, column kernels,
    # deterministic refinement mapping, auto depth and single-thread fallback.
    for extra, label in ((('--intra-phases', 'symbolic'), 'symbolic-only'),
                         (('--intra-phases', 'numeric'), 'numeric-only'),
                         (('--intra-phases', 'solve'), 'solve-only'),
                         (('--intra-phases', ''), 'no-phases'),
                         (('--no-persistent',), 'ephemeral'),
                         (('--no-distributed-symbolic',), 'central'),
                         (('--mode', 'column'), 'column'),
                         (('--owner-order', '3,2,1,0'), 'permuted-owners'),
                         (('--intra-depth', 'auto'), 'auto-zero'),
                         (('--local-nd-depth', '1'), 'independent-nd')):
        mpi_case('extra-'+label, MATRICES[1], 4, 2, 0 if label == 'auto-zero' else 2, 'ready', backends[0], extra)
        total += 1
    mpi_case('extra-single-thread', MATRICES[1], 4, 2, 2, 'levels', backends[0], threads=1)
    mpi_case('extra-auto-positive', MATRICES[3], 4, 2, 2, 'ready', backends[0], ('--intra-depth', 'auto'))
    _, manual = mpi_case('extra-manual-tree', MATRICES[1], 4, 4, 0, 'serial', backends[0],
                         ('--owner-policy', 'subtree'))
    _, nested = mpi_case('extra-equivalent-tree', MATRICES[1], 4, 2, 2, 'levels', backends[0])
    assert manual == nested
    total += 4
    print(f'Milestone 2 MPI verification: {total} cases x 5 repeats ALL PASS', flush=True)


def check_funneled():
    for ranks, schedule, backend, extra in ((4, 'levels', 'aocl', ()),
                                            (8, 'ready', 'blas', ('--intra-hybrid-threads',))):
        folder = OUT / ('funneled-' + schedule)
        cmd = [str(ROOT / 'build/toolchain/bin/mpiexec'), '-launcher', 'fork', '-n', str(ranks),
               sys.executable, str(ROOT / 'tests/mpi_milestone2_funneled.py'), str(MATRICES[2]),
               '--depth', str(int(math.log2(ranks))), '--intra-depth', '2', '--threads', '4',
               '--intra-schedule', schedule, '--mode', 'supernode', '--numeric-repeats', '5',
               '--kernel', str(ROOT / f'build/{backend}/libbbdlu_blas.so'), '--no-btf',
               '--log-dir', str(folder), *extra]
        result = subprocess.run(cmd, capture_output=True, text=True, env=ENV, timeout=240)
        (OUT / ('funneled-' + schedule + '.log')).write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stderr[-3000:]
        assert result.stdout.count('FUNNELED GUARDS PASS') == ranks
        print(f'PASS real MPI main-thread guards: {ranks} ranks, {schedule}, {backend}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--backend', action='append', choices=('blas', 'aocl'))
    parser.add_argument('--unit-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check_cli()
    check_scheduler()
    check_updates()
    if not args.unit_only:
        check_mpi(args.backend or ['blas', 'aocl'])
        check_funneled()


if __name__ == '__main__':
    main()
