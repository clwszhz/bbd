"""The MPI protocol (chunk-safe >2 GiB, async Isend, sleeping barrier) and pipe transport."""

from array import array
import io
import mmap
import multiprocessing as mp
from multiprocessing.connection import wait
import pickle
import sys
from time import sleep
import traceback
import threading

from .messages import message_tag
from .numeric import worker
from .workspace import private_doubles


# Chunk sizes strictly below 2 GiB (INT_MAX) to avoid 32-bit MPI_Count overflows.
MPI_CHUNK_BYTES = 512 << 20
MPI_CHUNK_DOUBLES = 64 << 20
MPI_CHUNK_U64 = 64 << 20
PLAN_HEADER_TAG = 0
PLAN_BUFFER_TAG_BASE = 1


def restore_plan_buffer(typecode, data):
    # The memoryview keeps the receiver's private mapping alive for the plan.
    return memoryview(data).cast(typecode)


class PlanPickler(pickle.Pickler):
    def reducer_override(self, item):
        if isinstance(item, array) and len(item) * item.itemsize >= 1 << 20:
            return restore_plan_buffer, (item.typecode, pickle.PickleBuffer(item))
        return NotImplemented


class MpiTransport:
    def __init__(self, mpi):
        if hasattr(mpi, "Query_thread") and (mpi.Query_thread() < mpi.THREAD_FUNNELED or not mpi.Is_thread_main()):
            raise RuntimeError("MPI requires main-thread FUNNELED support")
        self.main_thread = threading.get_ident()
        self.mpi = mpi
        self.comm = mpi.COMM_WORLD

    def barrier(self):
        self.comm.Barrier()

    def sleep_barrier(self, poll_s=0.0005):
        """Non-spinning collective barrier so retired ranks yield CPU cores."""
        if self.comm.size <= 1:
            return
        req = self.comm.Ibarrier()
        while not req.Test():
            sleep(poll_s)

    def _chunk_slices(self, buf, chunk_len):
        total = len(buf)
        if total <= chunk_len:
            return (buf,)
        view = memoryview(buf)
        return tuple(view[off:off + chunk_len] for off in range(0, total, chunk_len))

    def send(self, peer, tag, values):
        for chunk in self._chunk_slices(values, MPI_CHUNK_DOUBLES):
            self.comm.Send([chunk, self.mpi.DOUBLE], dest=peer, tag=tag)

    def isend(self, peer, tag, values):
        """Post non-blocking double send(s); caller keeps `values` alive until requests complete."""
        chunks = self._chunk_slices(values, MPI_CHUNK_DOUBLES)
        reqs = [self.comm.Isend([chunk, self.mpi.DOUBLE], dest=peer, tag=tag) for chunk in chunks]
        return reqs, chunks

    def wait_all(self, requests):
        if requests:
            self.mpi.Request.Waitall(requests)

    def test_all(self, requests):
        return self.mpi.Request.Testall(requests) if requests else True

    def send_u64(self, peer, tag, values):
        total = len(values)
        self.comm.send(total, dest=peer, tag=tag)
        if total:
            for chunk in self._chunk_slices(values, MPI_CHUNK_U64):
                self.comm.Send([chunk, self.mpi.UINT64_T], dest=peer, tag=tag)

    def recv_u64(self, peer, tag):
        total = self.comm.recv(source=peer, tag=tag)
        out = array("Q", [0]) * total
        if total:
            status = self.mpi.Status()
            if total <= MPI_CHUNK_U64:
                self.comm.Recv([out, self.mpi.UINT64_T], source=peer, tag=tag, status=status)
                if status.Get_count(self.mpi.UINT64_T) != total:
                    raise RuntimeError(f"unexpected MPI uint64 payload length for rank {peer}, tag {tag}")
            else:
                view = memoryview(out)
                try:
                    for off in range(0, total, MPI_CHUNK_U64):
                        chunk = view[off:off + MPI_CHUNK_U64]
                        try:
                            self.comm.Recv([chunk, self.mpi.UINT64_T], source=peer, tag=tag, status=status)
                            if status.Get_count(self.mpi.UINT64_T) != len(chunk):
                                raise RuntimeError(f"unexpected MPI uint64 payload length for rank {peer}, tag {tag}")
                        finally:
                            chunk.release()
                finally:
                    view.release()
        return out

    def distribute_plans(self, plans):
        delivered = 0
        batch_size = 4
        for first in range(1, len(plans), batch_size):
            requests = []
            payloads = []
            last = min(first + batch_size, len(plans))
            for peer in range(first, last):
                buffers = []
                stream = io.BytesIO()
                PlanPickler(stream, protocol=5, buffer_callback=buffers.append).dump(plans[peer])
                views = [buffer.raw() for buffer in buffers]
                sizes = [view.nbytes for view in views]
                payloads.extend(views)
                requests.append(self.comm.isend((stream.getvalue(), sizes), dest=peer, tag=PLAN_HEADER_TAG))
                for idx, view in enumerate(views):
                    btag = PLAN_BUFFER_TAG_BASE + idx
                    nbytes = view.nbytes
                    if nbytes <= MPI_CHUNK_BYTES:
                        requests.append(self.comm.Isend([view, self.mpi.BYTE], dest=peer, tag=btag))
                    else:
                        for off in range(0, nbytes, MPI_CHUNK_BYTES):
                            slice_view = view[off:off + MPI_CHUNK_BYTES]
                            payloads.append(slice_view)
                            requests.append(self.comm.Isend([slice_view, self.mpi.BYTE], dest=peer, tag=btag))
                delivered += sum(sizes)
            self.mpi.Request.Waitall(requests)
            for peer in range(first, last):
                plans[peer] = None
        return delivered

    def recv_plan(self):
        data, sizes = self.comm.recv(source=0, tag=PLAN_HEADER_TAG)
        buffers = []
        status = self.mpi.Status()
        for idx, size in enumerate(sizes):
            btag = PLAN_BUFFER_TAG_BASE + idx
            target = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            if size <= MPI_CHUNK_BYTES:
                self.comm.Recv([target, self.mpi.BYTE], source=0, tag=btag, status=status)
                if status.Get_count(self.mpi.BYTE) != size:
                    raise RuntimeError("unexpected MPI plan buffer length")
            else:
                view = memoryview(target)
                try:
                    for off in range(0, size, MPI_CHUNK_BYTES):
                        chunk = view[off:off + MPI_CHUNK_BYTES]
                        try:
                            self.comm.Recv([chunk, self.mpi.BYTE], source=0, tag=btag, status=status)
                            if status.Get_count(self.mpi.BYTE) != len(chunk):
                                raise RuntimeError("unexpected MPI plan chunk length")
                        finally:
                            chunk.release()
                finally:
                    view.release()
            buffers.append(target)
        return pickle.loads(data, buffers=buffers)

    def recv(self, peer, tag, count):
        return self.finish_recv(peer, tag, self.post_recv(peer, tag, count))

    def post_recv(self, peer, tag, count, into=None):
        if into is not None and (len(into) != count or into.itemsize != 8):
            raise ValueError("preallocated MPI receive buffer must contain exactly count doubles")
        values = private_doubles(count) if into is None else into
        if count <= MPI_CHUNK_DOUBLES:
            request = self.comm.Irecv([values, self.mpi.DOUBLE], source=peer, tag=tag)
            return ((request, count, None),), values, None
        view = memoryview(values)
        reqs = []
        for off in range(0, count, MPI_CHUNK_DOUBLES):
            chunk = view[off:off + MPI_CHUNK_DOUBLES]
            reqs.append((self.comm.Irecv([chunk, self.mpi.DOUBLE], source=peer, tag=tag), len(chunk), chunk))
        return tuple(reqs), values, view

    def _guard(self):
        if threading.get_ident() != self.main_thread:
            raise RuntimeError("MPI progress outside the main thread")

    def post_recv_segments(self, peer, tag, count, segments, into=None):
        self._guard()
        values = private_doubles(count) if into is None else into
        if len(values) != count or values.itemsize != 8:
            raise ValueError("incorrect Schur receive arena")
        requests = []
        for i, seg in enumerate(segments):
            view = memoryview(values)[seg.first:seg.first+seg.count]
            for chunk in self._chunk_slices(view, MPI_CHUNK_DOUBLES):
                req = self.comm.Irecv([chunk, self.mpi.DOUBLE], source=peer, tag=tag)
                requests.append((req, i, len(chunk), chunk))
        return values, requests

    def _some(self, requests, wait):
        self._guard()
        if not requests:
            return []
        statuses = [self.mpi.Status() for _ in requests]
        fn = self.mpi.Request.Waitsome if wait else self.mpi.Request.Testsome
        indices = fn(requests, statuses) or ()
        return [(idx, status.Get_count(self.mpi.DOUBLE)) for idx, status in zip(indices, statuses)]

    def test_some(self, requests):
        return self._some(requests, False)

    def wait_some(self, requests):
        return self._some(requests, True)

    def finish_recv(self, peer, tag, pending):
        reqs, values, view = pending
        status = self.mpi.Status()
        try:
            for req, expected, chunk in reqs:
                try:
                    req.Wait(status)
                    if status.Get_count(self.mpi.DOUBLE) != expected:
                        raise RuntimeError(f"unexpected MPI payload length for rank {peer}, tag {tag}")
                finally:
                    if chunk is not None:
                        chunk.release()
        finally:
            if view is not None:
                view.release()
        return values


class PipeTransport:
    def __init__(self, rank, channels, barrier):
        self.rank = rank
        self.channels = channels
        self.gate = barrier

    def barrier(self):
        self.gate.wait()

    def sleep_barrier(self, poll_s=0.0005):
        self.gate.wait()

    def send(self, peer, tag, values):
        self.channels[self.rank, peer, tag][1].send_bytes(values)

    def recv(self, peer, tag, count):
        target = array("d", [0.0]) * count
        if self.channels[peer, self.rank, tag][0].recv_bytes_into(target) != count * target.itemsize:
            raise RuntimeError(f"unexpected pipe payload length for rank {peer}, tag {tag}")
        return target


def pipe_worker(rank, plans, args, channels, barrier, results, make_log):
    try:
        for (sender, receiver, _), (read, write) in channels.items():
            if rank != sender:
                write.close()
            if rank != receiver:
                read.close()
        for peer, (read, write) in enumerate(results):
            read.close()
            if peer != rank:
                write.close()
        with make_log(args.log_dir, f"rank-{rank:02d}") as log:
            output = worker(rank, plans, PipeTransport(rank, channels, barrier), args, log)
        results[rank][1].send(("ok", output))
    except BaseException:
        results[rank][1].send(("error", traceback.format_exc()))
        sys.exit(1)


def run_pipe(plans_by_rank, args, make_log):
    ctx = mp.get_context("fork")
    size = len(plans_by_rank)
    channels = {}
    for plans in plans_by_rank:
        for plan in plans:
            a, b, node = plan.node.owner, plan.parent_owner, plan.node.id
            if b >= 0 and a != b:
                for source, target, phase in ((a, b, "schur"), (a, b, "forward"), (b, a, "backward")):
                    channels[source, target, message_tag(node, phase)] = ctx.Pipe(duplex=False)
    results = [ctx.Pipe(duplex=False) for _ in range(size)]
    barrier = ctx.Barrier(size)
    processes = [
        ctx.Process(target=pipe_worker, args=(rank, plans, args, channels, barrier, results, make_log))
        for rank, plans in enumerate(plans_by_rank)
    ]
    pending = {read: rank for rank, (read, _) in enumerate(results)}
    output = [None] * size
    try:
        for proc in processes:
            proc.start()
        for read, write in channels.values():
            read.close()
            write.close()
        for _, write in results:
            write.close()
        while pending:
            sentinels = {proc.sentinel: rank for rank, proc in enumerate(processes)
                         if output[rank] is None}
            ready = wait([*pending, *sentinels])
            for read in ready:
                if read not in pending:
                    continue
                rank = pending.pop(read)
                try:
                    status, payload = read.recv()
                except EOFError as error:
                    raise RuntimeError(f"rank {rank} exited without a result") from error
                if status != "ok":
                    raise RuntimeError(f"rank {rank} failed\n{payload}")
                output[rank] = payload
            for sentinel in ready:
                if sentinel in sentinels:
                    rank = sentinels[sentinel]
                    if output[rank] is None and not results[rank][0].poll():
                        raise RuntimeError(f"rank {rank} exited with status {processes[rank].exitcode}")
        return output
    finally:
        complete = all(result is not None for result in output)
        for proc in processes:
            if proc.pid is None:
                continue
            if not complete and proc.is_alive():
                proc.terminate()
            proc.join()
        for read, write in [*results, *channels.values()]:
            read.close()
            write.close()
