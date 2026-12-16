"""Rank-local DAG execution. Prepare and publish callbacks always run on the caller."""
from concurrent.futures import FIRST_COMPLETED, wait
import math


def resolve(args, n, size):
    if getattr(args, "profile_super_width", False):
        args.super_width = (1 if n < 10_000 else 24 if n < 300_000 else
                            64 if n < 1_000_000 else 128)
    d = getattr(args, "intra_depth", 0)
    if d == "auto":
        local = n // max(1, size)
        d = (0 if args.threads <= 1 or local < 16_000 else
             min(int(math.log2(args.threads)), max(0, int(math.log2(local / 6_000))), 3))
    args.intra_depth = d
    args.mpi_depth = getattr(args, "mpi_depth", args.depth)
    args.effective_depth = args.mpi_depth + d
    if args.effective_depth > 16:
        raise ValueError("effective tree depth must be <= 16")
    if d and args.flat_bbd:
        raise ValueError("--intra-depth requires recursive nested BBD")
    if d and args.owner_policy == "legacy":
        args.owner_policy = "subtree"
    if d and args.owner_policy == "subtree" and size != 2 ** args.mpi_depth:
        raise ValueError("intra-depth subtree ownership requires ranks == 2**depth")
    if getattr(args, "intra_schedule", None) is None:
        args.intra_schedule = "levels" if d else "serial"


def enabled(args, phase):
    return (args.threads > 1 and getattr(args, "intra_schedule", "serial") != "serial"
            and phase in getattr(args, "intra_phases", ()))


def execute(ids, dependencies, prepare, compute, publish, pool, threads, schedule,
            *, eligible=None, weight=lambda nid: 0, hybrid=False, on_idle=None):
    """Bounded DAG scheduler; no worker touches MPI or shared result dictionaries.

    A singleton frontier is exclusive on the calling thread. Ready scheduling
    uses bounded single-thread kernels unless hybrid teams are requested.
    """
    def wait_workers(futures):
        if not on_idle:
            return wait(futures, return_when=FIRST_COMPLETED)
        while True:
            on_idle()
            done, remaining = wait(futures, timeout=0.001, return_when=FIRST_COMPLETED)
            if done:
                return done, remaining

    def publish_and_progress(nid, result):
        publish(nid, result)
        if on_idle:
            on_idle()

    pending = set(ids)
    done = set()
    if schedule == "levels":
        while pending:
            frontier = sorted((nid for nid in pending if dependencies[nid] <= done),
                              key=lambda nid: (-weight(nid), nid))
            local = [nid for nid in frontier if eligible is None or nid in eligible]
            if local:
                frontier = local
            if not frontier:
                raise RuntimeError("rank-local DAG has unresolved dependencies")
            # Finish the complete frontier before unblocking the next level.
            for first in range(0, len(frontier), threads):
                batch = frontier[first:first + threads]
                if eligible is not None and batch[0] not in eligible:
                    for nid in batch:
                        publish_and_progress(nid, compute(nid, prepare(nid, threads), None, threads))
                        pending.remove(nid)
                        done.add(nid)
                    continue
                if len(batch) == 1:
                    nid = batch[0]
                    publish_and_progress(nid, compute(nid, prepare(nid, threads), None, threads))
                else:
                    node_threads = max(1, threads // len(batch)) if hybrid else 1
                    items = [(nid, prepare(nid, node_threads)) for nid in batch]
                    futures = []
                    try:
                        for lane, (nid, item) in enumerate(items):
                            futures.append((nid, pool.submit(compute, nid, item, lane, node_threads)))
                            if on_idle:
                                on_idle()
                        outstanding = {future for _, future in futures}
                        if on_idle:
                            while outstanding:
                                _, outstanding = wait_workers(outstanding)
                        else:
                            wait(outstanding)
                    except BaseException:
                        wait([future for _, future in futures])
                        raise
                    for nid, future in futures:
                        publish_and_progress(nid, future.result())
                pending.difference_update(batch)
                done.update(batch)
        return
    running = {}
    free = list(range(threads))
    try:
        while pending or running:
            ready = sorted((nid for nid in pending if dependencies[nid] <= done),
                           key=lambda nid: (-weight(nid), nid))
            local = [nid for nid in ready if eligible is None or nid in eligible]
            if local:
                ready = local
            elif running:
                ready = []  # finish local computation before a potentially blocking remote receive
            if schedule == "serial":
                ready = ready[:1]
            if ready and not running and (len(ready) == 1 or schedule == "serial" or
                                         (eligible is not None and ready[0] not in eligible)):
                nid = ready[0]
                item = prepare(nid, threads)
                publish_and_progress(nid, compute(nid, item, None, threads))
                pending.remove(nid)
                done.add(nid)
                continue
            available = threads - sum(item[2] for item in running.values())
            batch = ready[:min(len(free), available)]
            node_threads = max(1, available // len(batch)) if hybrid and batch else 1
            for nid in batch:
                lane = free.pop()
                item = prepare(nid, node_threads)
                running[pool.submit(compute, nid, item, lane, node_threads)] = (nid, lane, node_threads)
                pending.remove(nid)
                if on_idle:
                    on_idle()
            if not running:
                raise RuntimeError("rank-local DAG has unresolved dependencies")
            completed, _ = wait_workers(running)
            for future in sorted(completed, key=lambda f: running[f][0]):
                nid, lane, _ = running.pop(future)
                publish_and_progress(nid, future.result())
                done.add(nid)
                free.append(lane)
    finally:
        # A failed worker must not let the caller resize BLAS or release arenas
        # until every other in-flight native call has left its private lane.
        if running:
            wait(running)
