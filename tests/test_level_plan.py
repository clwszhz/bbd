"""Check level planning independently of sparse ordering and partition heuristics."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.kernels import Kernel, NativeTask, LevelStats

LIB = ROOT / "build/blas/libbbdlu_blas.so"
I, Q, D = ct.c_int, ct.c_ulonglong, ct.c_double
SHARED, DIRECT, PACKED = 1 << 62, 1 << 61, 1 << 59


class LevelPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ct.CDLL(str(LIB))
        cls.kernel = Kernel(str(LIB))

    def test_example(self):
        tasks = (NativeTask * 3)(*(NativeTask(0, w, 4, 4) for w in (2, 2, 3)))
        for task, expected in zip(tasks, ((3, 16, 8, 24, 64, 48, 75, 16, 75),)*2 +
                                        ((13, 36, 24, 60, 96, 80, 153, 16, 153),)):
            f = (Q*9)()
            self.assertEqual(self.lib.bbd_task_flops(ct.byref(task), f), 0)
            self.assertEqual(tuple(f), expected)
        ids, imbalance = (I*3)(), D()
        for policy in (1, 2):
            self.assertEqual(self.lib.bbd_level_assignment(3, tasks, policy, 2, ids, ct.byref(imbalance)), 0)
            self.assertEqual(ids[:], [0, 0, 1])
            self.assertAlmostEqual(imbalance.value, 306/303)

    def test_scalar_and_overflow(self):
        f = (Q*9)()
        for flags in (0, DIRECT):
            t = NativeTask(0, 1, 5, 9, 0, flags)
            self.assertEqual(self.lib.bbd_task_flops(ct.byref(t), f), 0)
            self.assertEqual(f[6]+f[7], 95)
            self.assertEqual(f[6], 5 if flags else 50)
        self.assertEqual(self.lib.bbd_task_flops(ct.byref(NativeTask(0, 1)), f), 0)
        self.assertEqual(f[8], 1)
        self.assertNotEqual(self.lib.bbd_task_flops(ct.byref(NativeTask(0, 2**31-1)), f), 0)

    def test_thresholds_and_workspace_fallback(self):
        kernel = self.kernel
        for r, c, flags, waves, fallback in (
                (31, 62, DIRECT, 0, 0), (31, 63, DIRECT, 1, 0),
                (255, 254, 0, 0, 0), (255, 255, 0, 1, 0),
                (2048, 2048, 0, 1, 0), (2048, 2049, 0, 0, 1)):
            tasks = (NativeTask*2)(*(NativeTask(i, 1, r, c, 0, flags) for i in range(2)))
            offsets = (I*2)(0, 2)
            plan = kernel.level_plan_create(1, offsets, tasks, None, None, 2, 3, (I*3)(2,3,7))
            self.assertTrue(plan)
            self.addCleanup(kernel.level_plan_destroy, plan)
            stats = LevelStats()
            self.assertEqual(kernel.level_plan_stats(plan, ct.byref(stats)), 0)
            self.assertEqual((stats.wave_levels, stats.workspace_fallback_levels), (waves, fallback))
            self.assertEqual(stats.wave_eval_flops+stats.ordered_commit_flops, waves*2*(r+2*r*c))
            self.assertEqual(stats.max_predicted_imbalance, waves)

    def run_level(self, width, side, direct, policy, workers, replay=False):
        # All eight independent panels accumulate onto the same dense rectangle.
        n = 8
        stride = width*(width+2*side)
        flags = PACKED | SHARED | (DIRECT if direct else 0)
        tasks = (NativeTask*n)(*(NativeTask(i*width, width, side, side, i*stride, flags)
                                 for i in range(n)))
        panels = (Q*(stride*n))(*range(stride*n))
        offsets = (I*2)(0, n)
        targets = (Q*(4*side))()
        values = (D*(stride*n+side*side))()
        for i in range(side):
            targets[i] = 2*side+2*i
            targets[side+i] = i
            targets[2*side+2*i] = (1 << 63) | (1 << 61)
            targets[2*side+2*i+1] = stride*n+i*side
        for i in range(n):
            for j in range(width):
                values[stride*i+j*(width+1)] = 0 if replay and i in (1, 6) else 3+i
            for j in range(width*width, stride):
                values[stride*i+j] = (i+1)/(j+3)
        kernel = self.kernel
        updates = kernel.update_plan_create(n, tasks, targets)
        self.addCleanup(kernel.update_plan_destroy, updates)
        plan = kernel.level_plan_create(1, offsets, tasks, targets, updates, policy, 5, (I*5)(1,3,5,7,7))
        self.assertTrue(plan)
        self.addCleanup(kernel.level_plan_destroy, plan)
        stats = LevelStats()
        self.assertEqual(kernel.level_plan_stats(plan, ct.byref(stats)), 0)
        tiled = width > 1 and side > 256
        self.assertEqual((stats.wave_levels, stats.tiled_fallback_levels), (int(not tiled), int(tiled)))
        ws = kernel.workspace_create()
        self.addCleanup(kernel.workspace_destroy, ws)
        self.assertEqual(kernel.reserve_levels(ws, plan), 0)
        factors = (D*(stride*n))()
        failed, used, changed = I(), I(), I()
        pivots = (I*(n*width))()
        args = (1, offsets, tasks, panels, targets, 1e-14)
        tail = (values, factors, workers, ct.byref(failed), ct.byref(used))
        extra = (ws, updates, plan)
        fn = kernel._level_functions
        if replay:
            saved = bytes(values)
            self.assertGreater(fn["checked_columns"](*args, *tail, (I*side)(), *extra), 0)
            self.assertEqual(failed.value, 1)
            ct.memmove(values, saved, len(saved))
            rc = fn["pivoted_factor_perturb"](*args, 1e-8, *tail, None, ct.byref(changed), *extra)
            self.assertEqual(changed.value, 2)
        elif width > 1:
            rc = fn["pivoted_factor"](*args, *tail, pivots, *extra)
        else:
            rc = fn["level_factor"](*args, *tail, *extra)
        self.assertEqual(rc, 0)
        self.assertLess(values[-1], 0)
        if os.getenv("OMP_THREAD_LIMIT") == "2" and not tiled:
            self.assertLessEqual(used.value, 2)
        return bytes(values), bytes(factors), bytes(pivots)

    def test_overlap(self):
        for width, side, direct, replay in ((1, 32, True, False), (1, 130, False, True),
                                            (3, 101, False, False), (3, 300, False, False)):
            expected = self.run_level(width, side, direct, 0, 3, replay)
            for workers in (3, 5, 7):
                for policy in (1, 2):
                    with self.subTest(width=width, side=side, workers=workers, policy=policy):
                        actual = self.run_level(width, side, direct, policy, workers, replay)
                        self.assertTrue(actual == expected)

    def test_undersized_team(self):
        subprocess.run([sys.executable, __file__, "LevelPlanTests.test_overlap"],
                       env=dict(os.environ, OMP_THREAD_LIMIT="2"), check=True)


if __name__ == "__main__":
    unittest.main()
