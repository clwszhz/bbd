"""Wire protocol, replay and actual MPI overlap tests."""
from array import array
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbdlu.cli import options
from bbdlu.intra import execute
from bbdlu.kernels import Kernel, SlotRuns
from bbdlu.matrix import write_matrix
from bbdlu.messages import RankMessages
from bbdlu.symbolic import Edge, schur_segments
from bbdlu.transport import MpiTransport


def chunks(k=4, threshold=0):
    return SimpleNamespace(comm_overlap="chunked", comm_chunks=k, comm_chunk_min_bytes=threshold)


class CommTests(unittest.TestCase):
    def test_options(self):
        for profile in ("default", "v0.1", "v0.2"):
            args = options(["unused", "--profile", profile])
            self.assertEqual((args.comm_overlap, args.comm_chunks, args.comm_chunk_min_bytes),
                             ("off", 4, 1 << 20))
        for flag in ("--comm-chunks=0", "--comm-chunk-min-bytes=-1", "--comm-overlap=other"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(["unused", flag])

    def test_milestones_and_slices(self):
        layout = SlotRuns(11, array("Q", [10, 4, 2, 2, 18, 5]))
        keys = [i << 32 for i in range(11)]
        segs = schur_segments(layout, chunks(), keys, [0, 1, 3, 5, 6, 9, 10], 2)
        self.assertEqual([s.count for s in segs], [2, 3, 3, 3])
        self.assertEqual([s.ready_after_tile for s in segs], [1, 2, 3, 4])
        self.assertEqual(len(schur_segments(layout, chunks(threshold=89))), 1)
        self.assertEqual(len(schur_segments(layout, chunks(threshold=88))), 4)
        self.assertEqual(len(schur_segments(layout, chunks(20))), 11)
        self.assertEqual([s.count for s in schur_segments([], chunks())], [0])
        kernel = Kernel(str(ROOT / "build/blas/libbbdlu_blas.so"))
        for slots in (layout, array("Q", layout)):
            wire = array("d", [0])*11
            original = array("d", range(24))
            arena = array("d", [0])*24
            for gather, values in ((1, original), (0, arena)):
                for s in reversed(segs):
                    kernel.schur_slice(kernel.active_view(values), kernel.slot_view(slots),
                                       kernel.active_view(wire), s.first, s.count,
                                       isinstance(slots, SlotRuns), s.gather_run, s.gather_skip, gather)
            self.assertEqual(list(wire), list(layout))
            self.assertEqual([arena[i] for i in layout], list(layout))

    def test_out_of_order_and_fragment_counts(self):
        class Comm:
            def Irecv(self, buf, source, tag):
                return len(buf[0])

        class Reverse(MpiTransport):
            def test_some(self, requests):
                return []
            def wait_some(self, requests):
                return [(len(requests)-1, requests[-1])]

        transport = Reverse(SimpleNamespace(COMM_WORLD=Comm(), DOUBLE=object()))
        values = array("d", range(13))
        edge = Edge(9, 1, array("Q", range(13)), (), (), schur_segments(values, chunks()))
        plan = SimpleNamespace(incoming=[edge], segments=())
        state = RankMessages(0, transport, {"factor_wait_s": 0.}, lambda e: None, {9: values}, "chunked")
        with patch("bbdlu.transport.MPI_CHUNK_DOUBLES", 2):
            state.post_schur([plan])
            self.assertEqual(len(state.receives), 8)
            order = []
            retained = state.receive_child(edge, lambda data, seg: order.append(seg.first))
            self.assertEqual(order, [9, 6, 3, 0])
            self.assertIs(retained, values)
            self.assertEqual(list(retained), list(range(13)))
            state.finish_factor_epoch()
            state.post_schur([plan])
            with patch.object(transport, "test_some", return_value=[(0, 999)]):
                with self.assertRaisesRegex(RuntimeError, "count mismatch"):
                    state.progress_schur()

    def test_bounded_progress(self):
        main = threading.get_ident()
        for schedule in ("levels", "ready"):
            started, release = threading.Event(), threading.Event()
            calls = []
            def idle():
                self.assertEqual(threading.get_ident(), main)
                if started.is_set():
                    calls.append(1)
                    if len(calls) >= 5:
                        release.set()
            def work(*args):
                started.set()
                self.assertTrue(release.wait(3))
            with ThreadPoolExecutor(2) as pool:
                execute([0, 1], {0: set(), 1: set()}, lambda *args: None, work,
                        lambda *args: None, pool, 2, schedule, on_idle=idle)
            self.assertTrue(release.is_set())

    def compare(self, path, *extra, ranks=2):
        bundled_mpiexec = ROOT / "build/toolchain/bin/mpiexec"
        if bundled_mpiexec.is_file():
            launcher = [str(bundled_mpiexec), "-launcher", "fork"]
        else:
            launcher = [shutil.which("mpiexec") or "mpiexec"]
        results = []
        for mode in ("off", "nonblocking", "chunked"):
            cmd = [*launcher, "-n", str(ranks),
                   sys.executable, str(ROOT/"bin/bbdlu"), str(path), "--depth", str((ranks-1).bit_length()),
                   "--threads=2", "--comm-overlap", mode, "--comm-chunks=4",
                   "--comm-chunk-min-bytes=64", "--no-btf", "--numeric-repeats=3", *extra]
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(result["comm_overlap"], mode)
            self.assertEqual(result["numeric_samples"], 2)
            self.assertLessEqual(result["relative_residual"], 1e-9)
            results.append(result)
        for key in ("solution_sha256", "schur_bytes_sent", "column_recoveries", "perturbed_pivots"):
            self.assertEqual(len({r[key] for r in results}), 1, key)
        self.assertEqual(results[0]["schur_segments_sent"], results[1]["schur_segments_sent"])
        return results

    def test_mpi_central_and_distributed(self):
        for flags in (("--no-distributed-symbolic", "--mode=column"),
                      ("--mode=supernode", "--intra-depth=1", "--intra-schedule=ready")):
            baseline, _, segmented = self.compare(ROOT.parent/"matrices/asym12.mtx", *flags)
            self.assertGreater(segmented["schur_segments_sent"], baseline["schur_segments_sent"])

    def test_empty_and_recovered_columns(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
            path = Path(tmp)/"test.mtx"
            entries = {(i, i): 1. for i in range(8)}
            write_matrix(path, 8, entries)
            empty = self.compare(path, "--local-nd-min=9", "--owner-order=1,2,0", ranks=3)[-1]
            self.assertEqual(empty["schur_bytes_sent"], 0)
            self.assertGreater(empty["schur_segments_sent"], 0)
            for i in range(7):
                entries[i, i+1] = entries[i+1, i] = 1.
            entries.update({(1, 3): .25, (2, 3): .4, (3, 1): -.2, (3, 2): .1,
                            (3, 3): 5., (3, 4): .1, (4, 3): .1, (4, 4): 4., (5, 5): 1.25})
            write_matrix(path, 8, entries)
            result = self.compare(path, "--local-nd-min=9", "--partition=bfs", "--mode=column")[-1]
            self.assertEqual(result["column_recoveries"], 2)
            self.assertEqual(result["schur_early_segments_sent"], 0)

    def test_parent_perturbation_replay(self):
        # The two children cancel node 2's diagonal exactly. Its replay
        # needs both the local child and the retained remote receive.
        diagonal = [1, 2, 2, 2, 2, 2, 1] + [4]*8
        entries = {(i, i): float(v) for i, v in enumerate(diagonal)}
        for i in range(14):
            entries[i, i+1] = entries[i+1, i] = 1.
        with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
            path = Path(tmp)/"replay.mtx"
            write_matrix(path, 15, entries)
            result = self.compare(path, "--local-nd-min=17", "--partition=bfs", "--mode=column",
                                  "--intra-schedule=ready", ranks=4)[-1]
            self.assertEqual(result["perturbed_pivots"], 1)
            self.assertEqual(result["schur_segments_sent"], 3)

    def test_real_terminal_stream(self):
        sandia_env = os.environ.get("BBD_SANDIA_MATRIX")
        matrix_dir = os.environ.get("BBD_TEST_MATRIX_DIR")
        sandia = Path(sandia_env) if sandia_env else (
            Path(matrix_dir) / "Sandia-ASIC_320k.mtx" if matrix_dir else ROOT.parent / "matrices/Sandia-ASIC_320k.mtx"
        )
        if not sandia.is_file():
            self.skipTest("Sandia-ASIC_320k.mtx unavailable (set BBD_SANDIA_MATRIX or BBD_TEST_MATRIX_DIR)")
        results = self.compare(sandia, "--profile=v0.2",
                               "--intra-depth=0", "--comm-chunk-min-bytes=65536", ranks=8)
        self.assertGreater(results[-1]["schur_early_segments_sent"], 0)
        self.assertGreater(results[-1]["comm_first_segment_lead_s"], 0)
        self.assertTrue(all(r["schur_early_segments_sent"] == 0 for r in results[:2]))


if __name__ == "__main__":
    unittest.main()
