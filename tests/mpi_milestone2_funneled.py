"""Runtime guards for every transport/communicator call in an actual MPI run."""
from functools import wraps
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bbdlu.cli import main
from bbdlu import numeric
from bbdlu.kernels import Kernel
from bbdlu.native_symbolic import NativeSymbolic
from bbdlu.transport import MpiTransport
import mpi4py
mpi4py.rc.thread_level = 'funneled'
from mpi4py import MPI

MAIN = threading.get_ident()
progress_calls = set()
progress_methods = {"post_recv_segments", "test_some", "wait_some"}
seen = {phase: set() for phase in ('symbolic', 'numeric', 'forward', 'backward')}


def assert_main():
    assert threading.get_ident() == MAIN and MPI.Is_thread_main(), 'MPI call outside main thread'


class GuardComm:
    def __init__(self, comm):
        self.comm = comm

    def __getattr__(self, name):
        value = getattr(self.comm, name)
        if not callable(value):
            return value
        @wraps(value)
        def checked(*args, **kwargs):
            assert_main()
            result = value(*args, **kwargs)
            return GuardComm(result) if isinstance(result, MPI.Comm) else result
        return checked


original_init = MpiTransport.__init__
def init(self, mpi):
    original_init(self, mpi)
    self.comm = GuardComm(self.comm)
MpiTransport.__init__ = init
for name, method in list(vars(MpiTransport).items()):
    if not name.startswith('_') and callable(method):
        def guarded(self, *args, _method=method, **kwargs):
            assert_main()
            if _method.__name__ in progress_methods:
                progress_calls.add(_method.__name__)
            return _method(self, *args, **kwargs)
        setattr(MpiTransport, name, guarded)


def observe(phase, method):
    @wraps(method)
    def wrapped(*args, **kwargs):
        seen[phase].add(threading.get_ident())
        return method(*args, **kwargs)
    return wrapped


NativeSymbolic.schedule = observe('symbolic', NativeSymbolic.schedule)
numeric.factor_local_node = observe('numeric', numeric.factor_local_node)
Kernel.forward_prepared_node = observe('forward', Kernel.forward_prepared_node)
original_kernel_init = Kernel.__init__
def kernel_init(self, *args, **kwargs):
    original_kernel_init(self, *args, **kwargs)
    if self.node_backward:
        self.node_backward = observe('backward', self.node_backward)
Kernel.__init__ = kernel_init

code = main(sys.argv[1:])
assert code == 0
assert MPI.Query_thread() >= MPI.THREAD_FUNNELED
if any(arg in ("nonblocking", "chunked", "--comm-overlap=nonblocking", "--comm-overlap=chunked")
       for arg in sys.argv):
    observed = set.union(*MPI.COMM_WORLD.allgather(progress_calls))
    # Waitsome can be unnecessary when all receives have already completed.
    assert {"post_recv_segments", "test_some"} <= observed, observed
    if not MPI.COMM_WORLD.rank:
        print("Guarded progress calls", sorted(observed))
for phase, tids in seen.items():
    assert tids - {MAIN}, (MPI.COMM_WORLD.rank, phase, 'no concurrent worker observed')
print('FUNNELED GUARDS PASS', MPI.COMM_WORLD.rank, flush=True)
