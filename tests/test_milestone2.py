"""Fast M2 coverage; the exhaustive MPI matrix lives in milestone2_check.py."""
import unittest
from milestone2_check import check_cli, check_scheduler, check_updates


class Milestone2Tests(unittest.TestCase):
    def test_cli(self):
        check_cli()

    def test_main_thread_dag_handoffs(self):
        check_scheduler()

    def test_precomputed_tiled_schur_equivalence(self):
        check_updates()

    def test_failed_ready_worker_drains_native_peers(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from bbdlu.intra import execute
        lock = threading.Lock()
        active = 0
        gate = threading.Barrier(2)
        def compute(nid, item, lane, threads):
            nonlocal active
            with lock:
                active += 1
            try:
                gate.wait(timeout=2)
                if nid == 1:
                    raise ArithmeticError('worker failure')
                time.sleep(.03)
            finally:
                with lock:
                    active -= 1
        with ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(ArithmeticError, 'worker failure'):
                execute([1, 2], {1: set(), 2: set()}, lambda *a: None, compute,
                        lambda *a: None, pool, 2, 'ready')
            self.assertEqual(active, 0)

    def test_local_column_replay_and_schur_lifetime(self):
        from array import array
        import threading
        from types import SimpleNamespace
        from milestone2_check import ROOT, OUT
        from bbdlu.cli import options
        from bbdlu.matrix import write_matrix
        from bbdlu.numeric import RankSession
        from bbdlu.preprocessing import prepare
        from bbdlu.results import check_solution, collective_refinement
        folder = OUT / 'local-replay'
        folder.mkdir(parents=True, exist_ok=True)
        matrix, rhs = folder / 'weak.mtx', folder / 'rhs.txt'
        n = 65
        entries = {(n-1, n-1): 10.0}
        for i in range(0, n-1, 2):
            entries.update({(i, i): 1e-13, (i, i+1): 1., (i+1, i): 1., (i+1, i+1): 1.,
                            (i+1, n-1): .002, (n-1, i+1): .003})
        write_matrix(matrix, n, entries)
        b = [0.0]*n
        for (i, j), v in entries.items():
            b[i] += v
        rhs.write_text('\n'.join(map(str, b)))
        main = threading.get_ident()
        def main_only():
            self.assertEqual(threading.get_ident(), main)
        transport = SimpleNamespace(barrier=main_only, sleep_barrier=main_only)
        reference = None
        for schedule in ('serial', 'levels', 'ready'):
            args = options([str(matrix), '--rhs', str(rhs), '--depth', '0', '--intra-depth', '3',
                            '--threads', '4', '--intra-schedule', schedule, '--mc64-diag-tol', '0',
                            '--preprocess-workers', '1', '--bind', 'inherited', '--refinement-steps', '3'])
            args.cpu_plan = None
            args.cpu_set = None
            plans, prepared = prepare(args, 1)
            with RankSession(0, plans[0], transport, args) as session:
                for _ in range(5):
                    comm = SimpleNamespace(gather=lambda x, root: [x], bcast=lambda x, root: x,
                                           scatter=lambda x, root: x[0])
                    solution, stats = session.run_repeat(lambda e: None,
                        collective_refinement(comm, 0, prepared, 1e-9))
                    self.assertGreater(stats['refinements'], 0)
                    _, errors = check_solution([(solution, stats)], prepared)
                    self.assertLessEqual(errors['relative_residual'], 1e-9)
                    self.assertGreater(stats['column_recoveries'], 1)
                    snapshot = ([array('d', vals).tobytes() for _, vals in solution],
                                {nid: array('d', buf).tobytes() for nid, buf in session.send_buffers.items()})
                    if reference is None:
                        reference = snapshot
                    self.assertEqual(reference, snapshot)
