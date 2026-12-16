"""Focused preset and safeguarded right-GMRES coverage (no NumPy required)."""
from array import array
import contextlib
import io
import json
import os
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bbdlu.cli import options
from bbdlu.csc import VectorOps
from bbdlu.intra import resolve
from bbdlu.results import collective_refinement, original_solution

LIB = str(ROOT / 'build/blas/libbbdlu_blas.so')


class OneRank:
    def gather(self, value, root=0):
        return [value]

    def bcast(self, value, root=0):
        return value

    def scatter(self, value, root=0):
        return value[0]


class Milestone25Tests(unittest.TestCase):
    def test_empirical_auto_thresholds(self):
        for local, expected in ((0, 0), (11999, 0), (12000, 0), (13200, 0),
                                (15999, 0), (16000, 1),
                                (22400, 1), (40200, 2), (51800, 3),
                                (440414, 3), (1_000_000, 3), (775243, 3)):
            args = options(['unused', '--threads', '8', '--depth', '3', '--intra-depth', 'auto'])
            resolve(args, 8 * local, 8)
            self.assertEqual(args.intra_depth, expected)
        for threads, expected in ((1, 0), (2, 1), (3, 1), (4, 2), (8, 3), (16, 3)):
            args = options(['unused', '--threads', str(threads), '--depth', '3', '--intra-depth', 'auto'])
            resolve(args, 8_000_000, 8)
            self.assertEqual(args.intra_depth, expected)

    def test_profile_and_explicit_overrides(self):
        for n, width in ((9999, 1), (10000, 24), (299999, 24), (300000, 64),
                         (321821, 64), (414604, 64), (999999, 64),
                         (1000000, 128), (6201944, 128)):
            args = options(['unused', '--profile', 'v0.1'])
            resolve(args, n, 1)
            self.assertEqual(args.super_width, width)
            self.assertEqual((args.persistent, args.mode, args.intra_schedule, args.metis_ufactor,
                              args.max_panel_entries, args.pivot_policy, args.pivot_retry_tols,
                              args.gmres_ir_steps, args.refinement_steps),
                             (True, 'supernode', 'ready', 100, 32000000, 'retry', '0.1,1.0', 5, 10))
        args = options(['unused', '--mode=column', '--super-width=7', '--no-persistent',
                        '--intra-depth=0', '--intra-schedule=serial', '--metis-ufactor=25',
                        '--max-panel-entries=33', '--pivot-policy=fixed', '--pivot-retry-tols=0.2,0.9',
                        '--gmres-ir-steps=0', '--refinement-steps=0', '--profile=v0.1'])
        resolve(args, 400000, 1)
        self.assertEqual((args.mode, args.super_width, args.persistent, args.intra_depth,
                          args.intra_schedule, args.metis_ufactor, args.max_panel_entries,
                          args.pivot_policy, args.pivot_retry_tols, args.gmres_ir_steps,
                          args.refinement_steps),
                         ('column', 7, False, 0, 'serial', 25, 33, 'fixed', '0.2,0.9', 0, 0))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            options(['unused', '--gmres-ir-steps=-1'])

    def test_right_gmres_mapping_true_residual_and_stop(self):
        # Nontrivial row/column ordering and scaling exercise both preconditioner maps.
        order = array('i', [2, 0, 1])
        rows = array('i', [1, 2, 0])
        row_scales = array('d', [2, 4, 8])
        col_scales = array('d', [3, 5, 7])
        prepared = SimpleNamespace(entries={(i, i): d for i, d in enumerate((1., 2., 4.))},
                                   rhs=array('d', [1., 1., 1.]), expected=None,
                                   permutation=order, column_scales=col_scales,
                                   row_scales=row_scales, refinement_rows=[[rows]])
        ops = VectorOps(LIB)
        templates = [[(0, array('d', [0., 0., 0.]))]]
        events = []
        calls = []
        def solve(rhs):
            # Identity preconditioner in original coordinates, represented in factor order.
            v = array('d', [0., 0., 0.])
            for j, i in enumerate(rows):
                v[i] = rhs[0][j] * row_scales[i]
            calls.append(v)
            return ops.solution_blocks(v, templates, order, col_scales)[0]
        refine = collective_refinement(OneRank(), 0, prepared, 1e-12, 5, LIB)
        solution, used = refine.gmres(templates[0], events.append, solve)
        actual = original_solution([solution], order, col_scales)
        self.assertEqual(used, 3)
        self.assertEqual(len(calls), 3)
        for got, expected in zip(actual, (1., .5, .25)):
            self.assertAlmostEqual(got, expected, places=13)
        self.assertTrue(events[-2]['accepted'])
        self.assertLessEqual(events[-2]['relative_residual'], 1e-12)
        self.assertEqual(events[-1]['gmres_ir_steps_used'], 3)
        # Already passing and explicitly disabled paths never call the sweep.
        for steps, initial in ((5, solution), (0, templates[0])):
            refine = collective_refinement(OneRank(), 0, prepared, 1e-12, steps, LIB)
            unchanged, used = refine.gmres(initial, events.append,
                                            lambda rhs: self.fail('unexpected fallback solve'))
            self.assertEqual(used, 0)
            self.assertEqual(unchanged, initial)

    def test_happy_breakdown_and_rejection(self):
        # Identity converges at Arnoldi breakdown; zero preconditioner stops safely.
        prep = SimpleNamespace(entries={(0, 0): 1.}, rhs=array('d', [2.]), expected=None,
                               permutation=array('i', [0]), column_scales=None,
                               row_scales=None, refinement_rows=[[array('i', [0])]])
        for zero in (False, True):
            refine = collective_refinement(OneRank(), 0, prep, 1e-12, 5, LIB)
            initial = [(0, array('d', [0.]))]
            result, used = refine.gmres(initial, lambda e: None,
                lambda rhs: [(0, array('d', [0.]))] if zero else [(0, rhs[0])])
            self.assertEqual(used, 1)
            self.assertEqual(result[0][1][0], 0. if zero else 2.)

    def test_rejects_larger_true_infinity_residual(self):
        prep = SimpleNamespace(entries={(0, 0): -.1, (1, 1): 1.}, rhs=array('d', [1., 1.]),
                               expected=None, permutation=array('i', [0, 1]), column_scales=None,
                               row_scales=None, refinement_rows=[[array('i', [0, 1])]])
        initial = [(0, array('d', [0., 0.]))]
        events = []
        refine = collective_refinement(OneRank(), 0, prep, 1e-12, 1, LIB)
        result, used = refine.gmres(initial, events.append, lambda rhs: [(0, rhs[0])])
        self.assertEqual(used, 1)
        self.assertFalse(events[0]['accepted'])
        self.assertGreater(events[0]['relative_residual'], 1.)
        self.assertEqual(result, initial)

    def test_real_collective_fallback_and_factor_lifetime(self):
        folder = ROOT / 'build/m25-checks/collective-unit'
        folder.mkdir(parents=True, exist_ok=True)
        from bbdlu.matrix import write_matrix
        entries = {}
        for base in range(0, 8, 2):
            entries.update({(base, base): 1e-13, (base, base+1): 1.,
                            (base+1, base): 1., (base+1, base+1): 1.})
        matrix, rhs = folder / 'weak.mtx', folder / 'rhs.txt'
        write_matrix(matrix, 8, entries)
        rhs.write_text('1\n2\n' * 4)
        for persistent, classic, gmres in ((True, 0, 5), (False, 1, 5),
                                           (True, 0, 0), (False, 0, 5)):
            log = folder / f'{persistent}-{classic}-{gmres}'
            cmd = [str(ROOT / 'build/toolchain/bin/mpiexec'), '-launcher', 'fork', '-n', '4',
                   sys.executable, str(ROOT / 'bin/bbdlu'), str(matrix), '--rhs', str(rhs),
                   '--depth', '2', '--partition', 'bfs', '--local-nd-min', '9', '--mc64-diag-tol', '0',
                   '--pivot-tol', '1e-14', '--kernel', LIB, '--refinement-steps', str(classic),
                   '--gmres-ir-steps', str(gmres), '--log-dir', str(log),
                   '--persistent' if persistent else '--no-persistent']
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                  env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            result = json.loads((log / 'summary.json').read_text())
            expected_fallback = persistent and gmres > 0
            self.assertEqual(done.returncode, 0 if (classic or expected_fallback) else 1,
                             done.stdout + done.stderr)
            self.assertEqual(result['gmres_ir_steps_used'] > 0, expected_fallback)
            self.assertEqual(result['profile'], 'default')


if __name__ == '__main__':
    unittest.main()
