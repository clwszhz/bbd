"""Wave 1 presets, thread budgets and outer BTF integration."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.cli import options
from bbdlu.intra import resolve
from bbdlu.kernels import Kernel
from bbdlu.runtime import _block_args, _btf_metrics


class WaveCliTests(unittest.TestCase):
    def test_preset(self):
        old, new = (options(["unused", "--profile", name]) for name in ("v0.1", "v0.2"))
        self.assertEqual(new.level_schedule, "guided")
        for key in vars(old):
            if key != "profile":
                self.assertEqual(getattr(old, key), getattr(new, key), key)
        explicit = options(["unused", "--mode=column", "--level-schedule=flop-lpt",
                            "--profile=v0.2", "--intra-depth=0", "--super-width=12"])
        resolve(explicit, 500000, 1)
        self.assertEqual((explicit.mode, explicit.level_schedule, explicit.super_width),
                         ("column", "flop-lpt", 12))

    def test_block_isolation_and_predicate(self):
        args = options(["unused", "--profile=v0.2", "--intra-depth=0", "--pivot-policy=fixed",
                        "--owner-policy=vertices", "--owner-order=1,0", "--btf-min-size=1"])
        resolve(args, 500000, 2)
        original = vars(args).copy()
        for size, depth in ((1, 0), (2, 1)):
            sub = _block_args(args, 500, size)
            self.assertEqual((sub.mpi_depth, sub.depth, sub.effective_depth, sub.intra_depth),
                             (depth, depth, depth, 0))
            self.assertEqual((sub.owner_policy, sub.owner_order, sub.super_width), ("legacy", None, 1))
        self.assertEqual(vars(args), original)
        info = dict(block_ptr=[0, 300, 600, 900, 950], max_block=300, num_blocks=4, large_blocks=3)
        metrics = _btf_metrics(info, 950, args)
        self.assertEqual(metrics["btf_small_rows"], 50)
        self.assertEqual(metrics["btf_skip_reason"], "insufficient_small_rows")

    def solve(self, matrix, *flags, ranks=1):
        cmd = [str(ROOT / "build/toolchain/bin/mpiexec"), "-launcher", "fork", "-n", str(ranks),
               sys.executable, str(ROOT / "bin/bbdlu"), str(matrix), "--depth", str(ranks-1), *flags]
        run = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout[-500:])
        result = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertLessEqual(result["relative_residual"], 1e-9)
        return result

    def test_blas(self):
        for backend in ("blas", "aocl"):
            kernel = Kernel(str(ROOT / f"build/{backend}/libbbdlu_blas.so"))
            try:
                kernel.set_blas_threads(4)
                self.assertEqual(kernel.get_blas_threads(), 4)
            finally:
                kernel.set_blas_threads(1)
        for threads, depth, expected in ((1, 0, 4), (3, 0, 4), (3, 1, 1)):
            result = self.solve(ROOT.parent / "matrices/grid5.mtx", "--blas-threads=4",
                                f"--threads={threads}", f"--intra-depth={depth}",
                                "--intra-schedule=ready" if depth else "--intra-schedule=serial")
            self.assertEqual(result["blas_threads_factor_effective"], expected)
            self.assertEqual(result["blas_threads_solve_effective"], expected)
            if depth:
                self.assertEqual(result["btf_skip_reason"], "intra_depth>0")

    def test_btf(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            path = Path(tmp) / "blocks.mtx"
            for large in (0, 100):
                entries = [f"{i} {i} 5" for i in range(1, 401)]
                for i in range(1, large):
                    entries.extend((f"{i} {i+1} -1", f"{i+1} {i} -1"))
                path.write_text("%%MatrixMarket matrix coordinate real general\n"
                                f"400 400 {len(entries)}\n" + "\n".join(entries)+"\n")
                for ranks, flags in ((1, ()), (2, ("--no-distributed-symbolic",)), (2, ())):
                    result = self.solve(path, "--btf-min-size=1", *flags, ranks=ranks)
                    self.assertTrue(result["btf_applied"])
                    self.assertEqual(result["btf_small_rows"], 400-large)
                    self.assertEqual(result["btf_max_block"], large or 1)
                    self.assertIsNone(result["btf_skip_reason"])
            for flag, reason in (("--no-btf", "disabled"), ("--pivot-policy=retry", "pivot_policy=retry"),
                                 ("--numeric-repeats=2", "numeric_repeats>1")):
                result = self.solve(path, "--btf-min-size=1", flag)
                self.assertEqual(result["btf_skip_reason"], reason)
                self.assertEqual(result["btf_probed"], flag != "--no-btf")

    def test_recovery_and_solution_replay(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            path = Path(tmp) / "weak.mtx"
            path.write_text("%%MatrixMarket matrix coordinate real general\n"
                            "2 2 4\n1 1 1e-13\n1 2 1\n2 1 1\n2 2 1\n")
            for mode in ("column", "supernode"):
                hashes = set()
                for schedule in ("guided", "flop-static", "flop-lpt"):
                    result = self.solve(path, "--mc64-diag-tol=0", "--threads=3", "--numeric-repeats=2",
                                        f"--mode={mode}", f"--level-schedule={schedule}")
                    if mode == "column":
                        self.assertGreater(result["column_recoveries"], 0)
                    hashes.add(result["solution_sha256"])
                self.assertEqual(len(hashes), 1)
