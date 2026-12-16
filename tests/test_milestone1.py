"""Targeted native workspace, persistent buffer lifetime and retry tests."""
from array import array
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.cli import options
from bbdlu.kernels import FactorKind, FactorState, Kernel, NativeTask
from bbdlu.numeric import RankSession, worker
from bbdlu.preprocessing import prepare
from bbdlu.transport import MpiTransport
from bbdlu import workspace

LIB = str(ROOT / "build/blas/libbbdlu_blas.so")
OUT = ROOT / "build/m1-checks"


class Milestone1Tests(unittest.TestCase):
    def test_workspace_wave_growth_reset_and_serial_scratch(self):
        for library in (LIB, str(ROOT / "build/aocl/libbbdlu_blas.so"),
                        str(ROOT / "build/plain/libbbdlu.so")):
            kernel = Kernel(library)
            ws = kernel.workspace_create()
            self.assertTrue(ws)
            try:
                for count, threads, fail in ((8, 2, False), (70, 2, False), (3, 2, True),
                                              (8, 2, False), (70, 1, False), (3, 1, False)):
                    w, r, c = 8, 64, 64
                    panels_n = w * (w + r + c)
                    stride = panels_n + r*c
                    tasks = (NativeTask * count)(*(NativeTask(i*w, w, r, c, i*panels_n, i*r*c, 0)
                                                   for i in range(count)))
                    panels = (ct.c_ulonglong * (count*panels_n))(
                        *(i*stride + j for i in range(count) for j in range(panels_n)))
                    targets = (ct.c_ulonglong * (count*r*c))(
                        *(i*stride + panels_n + j for i in range(count) for j in range(r*c)))
                    offsets = (ct.c_int * 2)(0, count)
                    original = array("d", [0.0]) * (count*stride)
                    for i in range(count):
                        base = i*stride
                        for j in range(w):
                            original[base + j*(w+1)] = 10.0
                        for j in range(w*w, panels_n):
                            original[base+j] = 0.02
                    if fail:
                        original[0] = 0.0
                    expected, actual = array("d", original), array("d", original)
                    factors_a = (ct.c_double * len(panels))()
                    factors_b = (ct.c_double * len(panels))()
                    failed_a, failed_b = ct.c_int(), ct.c_int()
                    used_a, used_b = ct.c_int(), ct.c_int()
                    args_a = (1, offsets, tasks, panels, targets, 1e-14, kernel.active_view(expected),
                              factors_a, threads, ct.byref(failed_a), ct.byref(used_a), None)
                    args_b = (1, offsets, tasks, panels, targets, 1e-14, kernel.active_view(actual),
                              factors_b, threads, ct.byref(failed_b), ct.byref(used_b), None)
                    a = kernel.pivoted_factor(*args_a)
                    b = kernel._factor_call("pivoted_factor", ws, *args_b)
                    self.assertEqual(a, b)
                    if not fail:
                        self.assertEqual(expected, actual)
                        self.assertEqual(list(factors_a), list(factors_b))
                    if threads > 1 and count >= 8:
                        self.assertEqual(used_b.value, 2)
            finally:
                kernel.workspace_destroy(ws)

    def test_non_openmp_zero_and_workspace(self):
        OUT.mkdir(parents=True, exist_ok=True)
        library = OUT / "libkernels_noomp.so"
        subprocess.run([str(ROOT / "build/toolchain/bin/cc"), "-shared", "-fPIC", "-O2",
                        "-I", str(ROOT / "include"), str(ROOT / "src/kernels.c"), "-lm", "-o", str(library)],
                       check=True, capture_output=True)
        kernel = Kernel(str(library))
        self.assertIsNone(kernel.level_factor)
        values = (ct.c_double * 6)(*range(1, 7))
        kernel.zero_values(6, values, 2)
        self.assertEqual(list(values), [0.0]*6)
        # One 2x2 panel with a 1x1 update requires serial scratch even without OpenMP.
        tasks = (NativeTask * 1)(NativeTask(0, 2, 1, 1, 0, 0, 0))
        panels = (ct.c_ulonglong * 8)(*range(8))
        targets = (ct.c_ulonglong * 1)(8)
        offsets = (ct.c_int * 2)(0, 1)
        factors = (ct.c_double * 8)()
        failed, used = ct.c_int(), ct.c_int()
        ws = kernel.workspace_create()
        try:
            for _ in range(5):
                values = (ct.c_double * 9)(4, 1, 1, 3, .2, .3, .4, .5, 0)
                status = kernel._factor_call("pivoted_factor", ws, 1, offsets, tasks, panels, targets,
                                             1e-14, values, factors, 1, ct.byref(failed), ct.byref(used), None)
                self.assertEqual(status, 0)
                self.assertLess(values[8], 0)
        finally:
            kernel.workspace_destroy(ws)

    def test_older_library_workspace_and_zero_fallback(self):
        real = ct.CDLL(LIB)

        class OldLibrary:
            def __getattr__(self, name):
                if name.endswith("_ws") or name.startswith("bbd_workspace_") or name == "bbd_zero_values":
                    raise AttributeError(name)
                return getattr(real, name)

        with patch("bbdlu.kernels.ct.CDLL", return_value=OldLibrary()):
            kernel = Kernel(LIB)
        self.assertIsNone(kernel.workspace_create)
        self.assertEqual(kernel._workspace_functions, {})
        values = (ct.c_double * 5)(1, 2, 3, 4, 5)
        kernel.zero_values(5, values, 2)
        self.assertEqual(list(values), [0.0] * 5)
        values[0] = 2.0
        tasks = (NativeTask * 1)(NativeTask(0, 1, 0, 0, 0, 0, 0))
        indices = (ct.c_ulonglong * 1)(0)
        factors, failed = (ct.c_double * 1)(), ct.c_int()
        status = kernel._factor_call("node_factor", ct.c_void_p(123), 1, tasks, indices, indices,
                                     1e-14, values, factors, ct.byref(failed))
        self.assertEqual(status, 0)
        self.assertEqual(factors[0], 2.0)

    def test_factor_kind_dispatch_ignores_task_identity(self):
        kernel = Kernel(None)
        calls = []
        kernel.column_forward = lambda *args: calls.append("column")
        kernel.pivoted_forward = lambda *args: calls.append("supernode")
        kernel.node_forward = lambda *args: calls.append("static")
        kernel.pivoted_factor = True
        tasks = (NativeTask * 0)()
        prepared = SimpleNamespace(tasks=(NativeTask * 0)(), indices=None)
        for kind, expected in ((FactorKind.COLUMN_RECOVERED, "column"),
                               (FactorKind.SUPERNODE_PIVOTED, "supernode"),
                               (FactorKind.STATIC, "static"),
                               (FactorKind.PERTURBED_NO_PIVOT, "static")):
            factor = FactorState(tasks, None, [] if "PIVOTED" in kind.name or kind == FactorKind.COLUMN_RECOVERED else None, kind)
            kernel.forward_prepared_node(prepared, factor, array("d"))
            self.assertEqual(calls[-1], expected)
        kernel.forward_prepared_node(prepared, (prepared.tasks, None, None), array("d"))
        self.assertEqual(calls[-1], "static")

    def test_preallocated_receive_does_not_allocate(self):
        class Comm:
            def Irecv(self, buffer, **kwargs):
                self.received = buffer[0]
                return object()
        mpi = SimpleNamespace(COMM_WORLD=Comm(), DOUBLE=object())
        transport = MpiTransport(mpi)
        buffer = array("d", [0.0]) * 3
        with patch("bbdlu.transport.private_doubles", side_effect=AssertionError("allocation")):
            pending = transport.post_recv(1, 7, 3, into=buffer)
            self.assertIs(pending[1], buffer)
            self.assertIs(mpi.COMM_WORLD.received, buffer)
            with self.assertRaises(ValueError):
                transport.post_recv(1, 7, 4, into=buffer)

    def test_persistent_mmap_lifetime_and_no_repeat_allocations(self):
        args = options([str(ROOT.parent / "matrices/asym5.mtx"), "--transport", "pipe", "--depth", "2",
                        "--bind", "inherited"])
        by_rank, _ = prepare(args, 1)
        transport = SimpleNamespace(barrier=lambda: None, sleep_barrier=lambda: None)
        # Force all nonempty persistent buffers down the real mmap path.
        with patch.object(workspace, "PARALLEL_MOVE_MIN", 1):
            with RankSession(0, by_rank[0], transport, args) as session:
                pages = [buf.obj for buf in session._buffers if isinstance(buf, memoryview)]
                pages.append(session.lane.values.obj)
                self.assertTrue(all(isinstance(page, mmap.mmap) for page in pages))
                pointers = {nid: ct.addressof(factors) for nid, factors in session.node_factors.items()}
                expected = None
                with patch("bbdlu.numeric.private_doubles", side_effect=AssertionError("repeat allocation")):
                    for _ in range(10):
                        actual, stats = session.run_repeat(lambda e: None)
                        if expected is None:
                            expected = actual
                        self.assertEqual(expected, actual)
                        self.assertEqual(pointers, {nid: ct.addressof(f) for nid, f in session.node_factors.items()})
                        self.assertEqual(len(session.factors), len(by_rank[0]))
                session.messages.check_drained()
            self.assertTrue(all(page.closed for page in pages))
            session.close()  # idempotent

    def test_mmap_failure_cleanup_preserves_diagnostic(self):
        args = options([str(ROOT.parent / "matrices/asym5.mtx"), "--transport", "pipe",
                        "--depth", "0", "--bind", "inherited"])
        by_rank, _ = prepare(args, 1)
        transport = SimpleNamespace(barrier=lambda: None, sleep_barrier=lambda: None)
        with patch.object(workspace, "PARALLEL_MOVE_MIN", 1):
            with self.assertRaisesRegex(ArithmeticError, "numeric failure"):
                with RankSession(0, by_rank[0], transport, args) as session:
                    pages = [buf.obj for buf in session._buffers if isinstance(buf, memoryview)]
                    pages.append(session.lane.values.obj)
                    def fail(*args, **kwargs):
                        raise ArithmeticError("numeric failure")
                    with patch.object(session.kernel, "factor_prepared_node", new=fail):
                        session.run_repeat(lambda e: None)
            self.assertTrue(all(page.closed for page in pages))

    def test_collective_pivot_retry_success_and_exhaustion(self):
        folder = OUT / "retry-unit"
        folder.mkdir(parents=True, exist_ok=True)
        matrix, rhs = folder / "weak.mtx", folder / "rhs.txt"
        from bbdlu.matrix import write_matrix
        # Four disconnected weak 2x2 blocks give each of four ranks a local block.
        entries = {}
        for base in range(0, 8, 2):
            entries.update({(base, base): 1e-13, (base, base+1): 1.,
                            (base+1, base): 1., (base+1, base+1): 1.})
        write_matrix(matrix, 8, entries)
        rhs.write_text("1\n2\n" * 4)
        for persistent in (True, False):
            for exhausted in (False, True):
                out = folder / f"{persistent}-{exhausted}"
                cmd = [str(ROOT / "build/toolchain/bin/mpiexec"), "-launcher", "fork", "-n", "4",
                       sys.executable, str(ROOT / "bin/bbdlu"), str(matrix), "--rhs", str(rhs),
                       "--depth", "2", "--partition", "bfs", "--local-nd-min", "9", "--mc64-diag-tol", "0",
                       "--pivot-tol", "1e-14", "--pivot-policy", "retry", "--pivot-retry-tols", "0.1,1.0",
                       "--log-dir", str(out), "--persistent" if persistent else "--no-persistent"]
                if exhausted:
                    cmd.extend(["--residual-limit", "1e-30"])
                done = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                      env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertEqual(done.returncode, 1 if exhausted else 0, done.stdout + done.stderr)
                result = json.loads((out / "summary.json").read_text())
                self.assertEqual(result["pivot_retries"], 2 if exhausted else 1)
                self.assertEqual(result["pivot_tol"], 1.0 if exhausted else .1)
                for rank in range(4):
                    events = [json.loads(line) for line in (out / f"rank-{rank:02d}.jsonl").read_text().splitlines()]
                    self.assertEqual(sum(e["event"] == "pivot_retry" for e in events), result["pivot_retries"])


if __name__ == "__main__":
    unittest.main()
