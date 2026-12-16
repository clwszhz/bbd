"""Right-looking factorization, single-host core reclamation, and numeric execution."""

from array import array
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from ctypes import memmove, sizeof
import ctypes as ct
import hashlib
import os
import threading
import traceback
from time import perf_counter as clock

from .intra import enabled as intra_enabled, execute as execute_intra

from .audit import verify_schur
from .kernels import LEVEL_COUNTERS, Kernel, NativeNode, PARALLEL_MOVE_MIN, PivotError, SlotRuns
from .messages import RankMessages
from .solve import triangular_sweep
from .workspace import add, gather, private_doubles, zeros


def factor_node(plan, values, kernel, floor, pool, threads):
    factors = []
    seen_threads = set()
    active = kernel.active_view(values)

    def evaluate(task):
        panels = kernel(task, active, floor)
        return panels, threading.get_native_id()

    for level in plan.levels:
        for start in range(0, len(level), threads):
            batch = level[start:start + threads]
            outcomes = pool.map(evaluate, batch) if pool and len(batch) > 1 else map(evaluate, batch)
            for task, ((a, left, right, delta), thread_id) in zip(batch, outcomes):
                seen_threads.add(thread_id)
                factors.append((task, a, left, right))
                if kernel.add_indexed:
                    kernel.add_indexed(len(task.targets), active, kernel.slot_view(task.targets), delta)
                else:
                    add(values, task.targets, delta)
    return factors, seen_threads


def initialize_node(plan, prepared, kernel):
    if prepared is None:
        values = array("d", plan.start_values)
        values.extend(zeros(plan.slot_count - len(values)))
        return values, None
    input_slots = prepared.input_slots
    threads = prepared.move_threads
    if threads > 1 and plan.slot_count >= PARALLEL_MOVE_MIN:
        values = private_doubles(plan.slot_count, huge=True)
        active = prepared.active_buffer.from_buffer(values)
        kernel.zero_values(plan.slot_count, active, threads)
    else:
        values = active = prepared.active_buffer()
    original = prepared.original_values
    if input_slots is not None and threads > 1 and len(input_slots) >= PARALLEL_MOVE_MIN:
        kernel.add_distinct(len(input_slots), active, input_slots, original, threads)
    elif input_slots is not None:
        kernel.add_indexed(len(input_slots), active, input_slots, original)
    elif original:
        memmove(active, original, sizeof(original))
    return values, active


def assemble_child(plan, prepared, kernel, values, active, index, message):
    layout = plan.incoming[index].schur_slots
    if prepared is not None and kernel.gather_indexed:
        slots = prepared.incoming[index]
        chunks = prepared.incoming_chunks[index]
        data = kernel.active_view(message)
        if isinstance(layout, SlotRuns):
            if chunks is None:
                kernel.add_runs(len(slots) // 2, active, slots, data)
            else:
                kernel.add_run_chunks(len(layout), active, slots, data, prepared.move_threads, chunks)
        elif prepared.move_threads > 1 and len(slots) >= PARALLEL_MOVE_MIN:
            kernel.add_distinct(len(slots), active, slots, data, prepared.move_threads)
        else:
            kernel.add_indexed(len(slots), active, slots, data)
    else:
        add(values, layout, message)


def receive_and_assemble(plan, prepared, kernel, values, active, index, messages):
    """Complete children in canonical order. Slots within one child are distinct."""
    edge = plan.incoming[index]
    if messages.overlap and len(edge.segments) > 1 and prepared and kernel.schur_slice:
        def scatter(buffer, seg):
            kernel.schur_slice(active, prepared.incoming[index], kernel.active_view(buffer),
                               seg.first, seg.count, isinstance(edge.schur_slots, SlotRuns),
                               seg.gather_run, seg.gather_skip, 0)
        return messages.receive_child(edge, scatter)
    buffer = messages.receive_child(edge)
    assemble_child(plan, prepared, kernel, values, active, index, buffer)
    return buffer


def factor_and_stream(plan, prepared, active, args, threads, perturb, buffers, kernel,
                      messages, output, recovery):
    """Only the exclusive main lane may suspend the terminal update."""
    stream = (messages is not None and messages.overlap and plan.terminal_tiles
              and recovery is None and kernel.terminal_prepare)
    owned = None
    if stream:
        if output is None:
            output = private_doubles(len(plan.schur_out))
        if not buffers.get("workspace"):
            owned = kernel.workspace_create()
            if not owned:
                raise MemoryError("terminal workspace")
            buffers = dict(buffers, workspace=owned)
    try:
        if stream:
            ws = buffers["workspace"]
            if kernel.terminal_prepare(ws, ct.byref(prepared.tasks[-1])) != plan.terminal_tiles:
                raise RuntimeError("terminal tile geometry changed")
        factor, used, changed = kernel.factor_prepared_node(
            plan, prepared, active, args.pivot_floor, threads, args.pivoting,
            perturb=perturb, **buffers)
        if not stream:
            return factor, used, changed, None
        wire = kernel.active_view(output)
        observed = ct.c_int(used)
        first_send = None
        cursor = 0
        for seg in plan.segments:
            end = seg.ready_after_tile
            if end > cursor:
                if kernel.tile_range(ws, end, ct.byref(observed)):
                    raise RuntimeError("invalid terminal tile range")
                cursor = end
                if end == plan.terminal_tiles and first_send is not None:
                    stats = messages.stats
                    stats["comm_first_segment_lead_s"] = max(stats["comm_first_segment_lead_s"],
                                                               clock()-first_send)
            kernel.schur_slice(active, prepared.outgoing, wire, seg.first, seg.count,
                               isinstance(plan.schur_out, SlotRuns), seg.gather_run, seg.gather_skip, 1)
            if end < plan.terminal_tiles:
                messages.send_segment(plan.node.id, plan.parent_owner, output, seg, early=True)
                if first_send is None:
                    first_send = clock()
                messages.progress_schur()
        return factor, observed.value, changed, output
    finally:
        if owned:
            kernel.workspace_destroy(owned)


def pack_schur(plan, prepared, kernel, values, active, out=None):
    count = len(plan.schur_out)
    if out is not None and len(out) != count:
        raise ValueError("preallocated Schur buffer length mismatch")
    if prepared is None or not kernel.gather_indexed or not count:
        if out is None:
            return gather(values, plan.schur_out)
        for index, slot in enumerate(plan.schur_out):
            out[index] = values[slot]
        return out
    if out is None:
        out = private_doubles(count, huge=True) if prepared.move_threads > 1 else zeros(count)
    out_view = prepared.out_buffer.from_buffer(out)
    if isinstance(plan.schur_out, SlotRuns):
        if prepared.outgoing_chunks is None:
            kernel.gather_runs(len(prepared.outgoing) // 2, active, prepared.outgoing, out_view)
        else:
            kernel.gather_run_chunks(count, active, prepared.outgoing, out_view,
                                     prepared.move_threads, prepared.outgoing_chunks)
    elif prepared.move_threads > 1 and count >= PARALLEL_MOVE_MIN:
        kernel.gather_indexed_threaded(count, active, prepared.outgoing, out_view, prepared.move_threads)
    else:
        kernel.gather_indexed(count, active, prepared.outgoing, out_view)
    return out


def _set_process_affinity(cpus):
    """Apply CPU affinity to the main thread and all existing OpenMP/BLAS worker threads."""
    os.sched_setaffinity(0, cpus)
    try:
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except OSError:
                pass
    except OSError:
        pass


def _select_node_threads_and_cpus(node, plan, prepared, base_threads, base_cpus, reclaim_plan):
    reclaimed = reclaim_plan.get(node.id) if reclaim_plan else None
    if not reclaimed or len(reclaimed) <= len(base_cpus):
        return base_threads, base_cpus
    nI = node.stop - node.start
    if prepared is not None and prepared.is_dense_root:
        if nI < 384:
            return base_threads, base_cpus
        cap = 8 if nI < 1536 else (16 if nI < 3072 else 32)
        target_threads = min(len(reclaimed), max(base_threads, min(cap, max(2, nI // 96))))
    else:
        products = plan.packed.update_products if (plan.packed is not None and plan.packed.update_products) else 0
        if products < 25_000_000 and plan.factor_nnz < 2_000_000:
            return base_threads, base_cpus
        ideal = max(base_threads, min(16, int(max(products // 25_000_000, plan.factor_nnz // 1_000_000)) + 1))
        target_threads = min(len(reclaimed), ideal)
    if target_threads <= base_threads:
        return base_threads, base_cpus
    target_cpus = reclaimed[:max(target_threads, len(base_cpus))]
    return target_threads, target_cpus


def _prepare_rank(rank, plans, args, reclaim_plan):
    cpu_set = args.cpu_plan[rank] if args.cpu_plan else getattr(args, "cpu_set", None)
    # Expose full reclaimable CPU set during Kernel/OpenBLAS dlopen so OpenBLAS does
    # not pin its internal thread pool solely to base_cpus, then bind tightly to base_cpus.
    if reclaim_plan and cpu_set:
        max_cpus = sorted(set(cpu_set).union(*reclaim_plan.values()))
        os.sched_setaffinity(0, max_cpus)
    kernel = Kernel(args.kernel_library, pivot_tol=getattr(args, "pivot_tol", 1e-3),
                    blas_threads=args.blas_threads)
    if cpu_set:
        _set_process_affinity(cpu_set)
    base_cpus = sorted(os.sched_getaffinity(0))

    packing_started = clock()
    native = ({plan.node.id: NativeNode(plan, kernel.reindex) for plan in plans}
              if kernel.node_factor and (args.threads == 1 or kernel.level_factor) else None)
    if native is None and any(plan.packed is not None for plan in plans):
        raise RuntimeError("MPI worker cannot execute the native symbolic plan with this numerical library")
    if native is not None:
        for plan in plans:
            native[plan.node.id].prepare_moves(plan, kernel, args.threads)
            native[plan.node.id].prepare_updates(kernel, getattr(args, "precompute_updates", True))
            node = native[plan.node.id]
            reclaimed, _ = _select_node_threads_and_cpus(
                plan.node, plan, node, args.threads, base_cpus, reclaim_plan)
            budgets = {1, args.threads, reclaimed}
            if getattr(args, "intra_hybrid_threads", False):
                budgets.update(range(2, args.threads))
            node.prepare_levels(kernel, getattr(args, "level_schedule", "guided"), budgets)
    column_orders = {}
    if native is not None and args.pivoting == "match" and kernel.column_recovery:
        if args.mode == "column" or kernel.checked_columns:
            column_orders = {node: prepared.ordered_columns() for node, prepared in native.items()
                             if not prepared.supernodes}
    packing_elapsed = clock() - packing_started if native is not None else 0.0
    if native is not None:
        kernel.backend += "-node"
    return kernel, native, column_orders, base_cpus, packing_elapsed


def worker(rank, plans, transport, args, log, refine=None, reclaim_plan=None):
    if args.kernel_library and any(intra_enabled(args, phase) for phase in ("numeric", "solve")) and not args.audit:
        with RankSession(rank, plans, transport, args, reclaim_plan) as session:
            return session.run_repeat(log, refine)
    kernel, native, column_orders, base_cpus, packing_elapsed = _prepare_rank(rank, plans, args, reclaim_plan)
    try:
        return _run_numeric(rank, plans, transport, args, log, refine, reclaim_plan,
                            kernel, native, column_orders, base_cpus, packing_elapsed)
    finally:
        for prepared in (native or {}).values():
            prepared.close()


@dataclass
class AssembledNode:
    values: object
    active: object
    inputs: list
    assembly_s: float


def factor_local_node(plan, incoming_messages, session, lane, node_threads):
    """Private arena and retained inputs. Only the main lane may stream."""
    rank, args, kernel = session.rank, session.args, session.kernel
    main_thread = threading.get_native_id()
    native_threads = 0
    events = []
    trace = events.append if args.log_dir else lambda event: None
    stats = dict(factor_local_s=0.0, root_s=0.0, factor_assembly_s=0.0,
                 factor_pack_s=0.0, factor_nnz=0, supernodes=0,
                 column_recoveries=0, perturbed_pivots=0)
    perturb_val = max(args.pivot_floor * 1e4, 1e-12) if args.pivoting == "match" else 0.0
    node = plan.node
    stage = clock()
    prepared = session.native[node.id]
    recovery_order = session.column_orders.get(node.id)
    messages = [] if recovery_order is not None else None
    exclusive = lane is session.lane
    streamed = None
    if isinstance(incoming_messages, AssembledNode):
        # Remote dependencies are scheduled exclusively by the main thread.
        values, active = incoming_messages.values, incoming_messages.active
        assembly = incoming_messages.assembly_s
        if messages is not None:
            messages.extend(incoming_messages.inputs)
        incoming_messages = ()
    else:
        values, active = session.reset_and_assemble(plan, prepared, lane)
        assembly = clock() - stage
    for index, message in enumerate(incoming_messages):
        stage = clock()
        assemble_child(plan, prepared, kernel, values, active, index, message)
        assembly += clock() - stage
        if messages is not None:
            messages.append(message)
        del message
    initial = {pair: values[slot] for pair, slot in plan.audit_slots} if args.audit else None

    stage = clock()
    factor_buffers = dict(factors_out=session.node_factors[node.id], pivots_out=session.node_pivots[node.id],
                          workspace=lane.workspace)
    retry_assembly = 0.0
    try:
        failed_column = None
        try:
            # In supernode + match mode, perturb only engages on an otherwise-fatal <= floor pivot.
            first_perturb = perturb_val if (prepared.supernodes and args.pivoting == "match") else 0.0
            factor, available, perturbed, streamed = factor_and_stream(
                plan, prepared, active, args, node_threads, first_perturb, factor_buffers, kernel,
                session.messages if exclusive else None, session.send_buffers.get(node.id), recovery_order)
            stats["perturbed_pivots"] += perturbed
        except PivotError as error:
            if recovery_order is None:
                raise
            failed_column = error.index
        if failed_column is not None:
            restore_start = clock()
            del active, values
            values, active = session.reset_and_assemble(plan, prepared, lane)
            for index, message in enumerate(messages):
                assemble_child(plan, prepared, kernel, values, active, index, message)
            retry_assembly += clock() - restore_start
            try:
                factor, available = kernel.recover_prepared_columns(
                    plan, prepared, recovery_order, active, args.pivot_floor, node_threads, **factor_buffers)
                stats["column_recoveries"] += 1
                trace({"event": "column_pivot_recovery", "node": node.id, "global": failed_column,
                       "row_swaps": sum(bool(swap) for swap in factor[2])})
            except PivotError:
                if not (kernel.pivoted_factor_perturb and perturb_val > 0.0):
                    raise
                # Static zero-fill swap incompatible: replay with tiny diagonal perturbation + IR.
                restore2 = clock()
                del active, values
                values, active = session.reset_and_assemble(plan, prepared, lane)
                for index, message in enumerate(messages):
                    assemble_child(plan, prepared, kernel, values, active, index, message)
                retry_assembly += clock() - restore2
                factor, available, perturbed = kernel.factor_prepared_perturbed(
                    plan, prepared, active, args.pivot_floor, perturb_val, node_threads,
                    use_pivots=False, **factor_buffers)
                stats["perturbed_pivots"] += perturbed
                trace({"event": "pivot_perturbation", "node": node.id, "global": failed_column,
                       "perturbed_pivots": perturbed})
        native_threads = max(native_threads, available)
        used = (main_thread,) if prepared.tasks else ()
        supernodes = prepared.supernodes
    except PivotError as error:
        original = node.block[error.index - node.start]
        raise ArithmeticError(f"{error}; node={node.id}, original={original}, owner={rank}") from error
    factor_completed = clock()
    del messages
    assembly += retry_assembly
    stats["factor_assembly_s"] += assembly
    factor_seconds = factor_completed - stage - retry_assembly
    stats["root_s" if node.id == 1 else "factor_local_s"] += factor_seconds
    stats["factor_nnz"] += plan.factor_nnz
    stats["supernodes"] += supernodes
    out = streamed
    if out is None:
        out = pack_schur(plan, prepared, kernel, values, active,
                         out=session.send_buffers[node.id]) if plan.parent_owner >= 0 else ()
    stats["factor_pack_s"] += clock() - factor_completed
    del active
    record = {"event": "factor", "node": node.id, "rank": rank, "depth": node.depth,
              "start_s": stage, "end_s": factor_completed,
              "factor_s": factor_seconds, "assembly_s": assembly,
              "numeric_threads": available,
              "reclaimed_cpus": len(os.sched_getaffinity(0)),
              "original_entries": len(plan.start_values), "children": node.children,
              "schur_slots": len(out), "numeric_slots": len(values),
              "dense_root": bool(prepared is not None and prepared.is_dense_root and not node.parent)}
    if args.audit:
        record.update(
            schur_oracle_error=verify_schur(plan, initial, out),
            assembly=[(i, j, v) for (i, j), v in sorted(initial.items())],
            schur=[(i, j, v) for (i, j), v in zip(plan.output_keys, out)],
        )
    trace(record)
    del values
    return factor, out, stats, events, used, native_threads


def factor_rank_dag(session, messages, stats, events, thread_ids):
    """The main thread owns dependency state, all transport, and result commits."""
    args, plans, kernel = session.args, session.plans, session.kernel
    by_id = {p.node.id: p for p in plans}
    deps = {nid: {e.peer for e in p.incoming if e.owner == session.rank} for nid, p in by_id.items()}
    pure = set()
    for p in plans:
        if all(e.owner == session.rank and e.peer in pure for e in p.incoming):
            pure.add(p.node.id)
    native_threads = 0
    current_cpus = session.base_cpus

    def prepare(nid, threads):
        nonlocal current_cpus
        p = by_id[nid]
        preassemble = messages.overlap and any(e.owner != session.rank for e in p.incoming)
        if preassemble:
            stage = clock()
            waited = stats["factor_wait_s"]
            prepared = session.native[nid]
            values, active = session.reset_and_assemble(p, prepared)
            inputs = [receive_and_assemble(p, prepared, kernel, values, active, i, messages)
                      for i in range(len(p.incoming))]
            incoming = AssembledNode(values, active, inputs, clock()-stage-(stats["factor_wait_s"]-waited))
        if threads == args.threads:
            threads, cpus = _select_node_threads_and_cpus(
                p.node, p, session.native[nid], threads, session.base_cpus, session.reclaim_plan)
            if cpus != current_cpus:
                _set_process_affinity(cpus)
                current_cpus = cpus
            stats["reclaimed_max_threads"] = max(stats["reclaimed_max_threads"], threads)
        session.native[nid].prepare_moves(p, kernel, threads)
        if not preassemble:
            incoming = [messages.receive_child(e) for e in p.incoming]
        return incoming, threads

    def compute(nid, item, lane_id, threads):
        incoming, actual_threads = item
        lane = session.lane if lane_id is None else session.lanes[lane_id]
        return factor_local_node(by_id[nid], incoming, session, lane, actual_threads)

    def publish(nid, result):
        nonlocal native_threads
        factor, out, local_stats, local_events, used, available = result
        session.factors[nid] = factor
        thread_ids.update(used)
        native_threads = max(native_threads, available)
        for key, value in local_stats.items():
            stats[key] += value
        events.extend(local_events)
        p = by_id[nid]
        if p.parent_owner >= 0:
            messages.exchange("schur", True, nid, p.parent_owner, session.rank, p.parent_owner, out)

    # BLAS configuration and tolerance are process-global and remain frozen
    # while Python workers (optionally launching bounded OpenMP teams) run.
    if kernel.set_pivot_tolerance:
        kernel.set_pivot_tolerance(args.pivot_tol)
    try:
        execute_intra(by_id, deps, prepare, compute, publish, session.pool, args.threads,
                      args.intra_schedule, eligible=pure,
                      weight=lambda nid: (getattr(by_id[nid].packed, "update_products", None) or by_id[nid].factor_nnz),
                      hybrid=getattr(args, "intra_hybrid_threads", False),
                      on_idle=messages.progress_schur if messages.overlap else None)
    finally:
        if current_cpus != session.base_cpus:
            _set_process_affinity(session.base_cpus)
    return native_threads


def _run_numeric(rank, plans, transport, args, log, refine, reclaim_plan,
                 kernel, native, column_orders, base_cpus, packing_elapsed, session=None):
    current_cpus = base_cpus
    events = []
    trace = events.append if args.log_dir else lambda event: None
    stats = dict(rank=rank, factor_local_s=0.0, root_s=0.0, factor_assembly_s=0.0,
                 factor_pack_s=0.0, factor_post_recv_s=0.0, factor_send_s=0.0, factor_wait_s=0.0, solve_comm_s=0.0,
                 schur_bytes_sent=0, factor_nnz=0, supernodes=0, column_recoveries=0,
                 perturbed_pivots=0, reclaimed_max_threads=args.threads,
                 plan_packing_s=packing_elapsed,
                 session_setup_s=session.session_setup_s if session is not None and session.repeats == 0 else 0.0)
    stats.update(level_schedule=getattr(args, "level_schedule", "guided"),
                 omp_threads_requested=args.threads, blas_threads_requested=args.blas_threads)
    levels = [node.level_stats for node in (native or {}).values()]
    for key in LEVEL_COUNTERS:
        stats[key] = sum(getattr(level, key) for level in levels)
    stats["level_load_imbalance_max"] = max((level.max_predicted_imbalance for level in levels), default=0.)
    if kernel.set_blas_resize_allowed:
        kernel.set_blas_resize_allowed(0)

    def configure_blas(phase):
        concurrent = args.threads > 1 and (getattr(args, "intra_depth", 0) or
                                           intra_enabled(args, phase) or native is None)
        if kernel.set_blas_threads:
            kernel.set_blas_threads(1 if concurrent else args.blas_threads)
        return kernel.get_blas_threads()

    stats["blas_threads_factor_effective"] = configure_blas("numeric")
    log({"event": "binding", "rank": rank, "cpus": base_cpus,
         "threads": args.threads, "kernel": kernel.backend,
         "blas_threads": str(stats["blas_threads_factor_effective"])})
    factors = {} if session is None else session.factors
    thread_ids = set()
    main_thread = threading.get_native_id()
    native_threads = 0
    rank_messages = RankMessages(rank, transport, stats, trace,
                                 overlap=getattr(args, "comm_overlap", "off"),
                                 recv_buffers=session.recv_buffers if session is not None else None)
    if session is not None:
        session.messages = rank_messages
    exchange = rank_messages.exchange
    perturb_val = max(args.pivot_floor * 1e4, 1e-12) if args.pivoting == "match" else 0.0

    context = ThreadPoolExecutor(args.threads) if args.threads > 1 and native is None else nullcontext()
    with context as pool:
        transport.barrier()
        began = clock()
        if hasattr(transport, "post_recv"):
            rank_messages.post_schur(plans)
            stats["factor_post_recv_s"] = clock() - began
        factor_completed = began
        parallel_numeric = session is not None and intra_enabled(args, "numeric")
        if parallel_numeric:
            native_threads = factor_rank_dag(session, rank_messages, stats, events, thread_ids)
        for plan in (() if parallel_numeric else plans):
            node = plan.node
            streamed = None
            if rank_messages.overlap:
                rank_messages.progress_schur()
            stage = clock()
            prepared = native[node.id] if native is not None else None
            recovery_order = column_orders.get(node.id)
            messages = [] if recovery_order is not None else None
            values, active = (initialize_node(plan, prepared, kernel) if session is None
                              else session.reset_and_assemble(plan, prepared))
            assembly = clock() - stage
            for index, edge in enumerate(plan.incoming):
                stage = clock()
                waited = stats["factor_wait_s"]
                message = receive_and_assemble(plan, prepared, kernel, values, active, index, rank_messages)
                assembly += clock() - stage - (stats["factor_wait_s"]-waited)
                if messages is not None:
                    messages.append(message)
                del message
            initial = {pair: values[slot] for pair, slot in plan.audit_slots} if args.audit else None

            # Expand CPU affinity & thread count onto retired same-host sibling cores for heavy nodes.
            node_threads, target_cpus = _select_node_threads_and_cpus(
                node, plan, prepared, args.threads, base_cpus, reclaim_plan)
            if target_cpus != current_cpus:
                _set_process_affinity(target_cpus)
                current_cpus = target_cpus
            if node_threads > stats["reclaimed_max_threads"]:
                stats["reclaimed_max_threads"] = node_threads

            stage = clock()
            factor_buffers = ({} if session is None else dict(
                factors_out=session.node_factors[node.id], pivots_out=session.node_pivots[node.id],
                workspace=session.workspace))
            retry_assembly = 0.0
            try:
                if native is None:
                    factor, used = factor_node(plan, values, kernel, args.pivot_floor, pool, node_threads)
                    supernodes = sum(len(task.pivots) > 1 for task, *_ in factor)
                    available = len(used)
                else:
                    failed_column = None
                    try:
                        # In supernode + match mode, perturb only engages on an otherwise-fatal <= floor pivot.
                        first_perturb = perturb_val if (prepared.supernodes and args.pivoting == "match") else 0.0
                        factor, available, perturbed, streamed = factor_and_stream(
                            plan, prepared, active, args, node_threads, first_perturb, factor_buffers, kernel,
                            rank_messages, session.send_buffers.get(node.id) if session else None, recovery_order)
                        stats["perturbed_pivots"] += perturbed
                    except PivotError as error:
                        if recovery_order is None:
                            raise
                        failed_column = error.index
                    if failed_column is not None:
                        restore_start = clock()
                        del active, values
                        values, active = (initialize_node(plan, prepared, kernel) if session is None
                                          else session.reset_and_assemble(plan, prepared))
                        for index, message in enumerate(messages):
                            assemble_child(plan, prepared, kernel, values, active, index, message)
                        retry_assembly += clock() - restore_start
                        try:
                            factor, available = kernel.recover_prepared_columns(
                                plan, prepared, recovery_order, active, args.pivot_floor, node_threads, **factor_buffers)
                            stats["column_recoveries"] += 1
                            trace({"event": "column_pivot_recovery", "node": node.id, "global": failed_column,
                                   "row_swaps": sum(bool(swap) for swap in factor[2])})
                        except PivotError:
                            if not (kernel.pivoted_factor_perturb and perturb_val > 0.0):
                                raise
                            # Static zero-fill swap incompatible: replay with tiny diagonal perturbation + IR.
                            restore2 = clock()
                            del active, values
                            values, active = (initialize_node(plan, prepared, kernel) if session is None
                                              else session.reset_and_assemble(plan, prepared))
                            for index, message in enumerate(messages):
                                assemble_child(plan, prepared, kernel, values, active, index, message)
                            retry_assembly += clock() - restore2
                            factor, available, perturbed = kernel.factor_prepared_perturbed(
                                plan, prepared, active, args.pivot_floor, perturb_val, node_threads,
                                use_pivots=False, **factor_buffers)
                            stats["perturbed_pivots"] += perturbed
                            trace({"event": "pivot_perturbation", "node": node.id, "global": failed_column,
                                   "perturbed_pivots": perturbed})
                    native_threads = max(native_threads, available)
                    used = (main_thread,) if prepared.tasks else ()
                    supernodes = prepared.supernodes
            except PivotError as error:
                original = node.block[error.index - node.start]
                raise ArithmeticError(f"{error}; node={node.id}, original={original}, owner={rank}") from error
            factor_completed = clock()
            del messages
            assembly += retry_assembly
            stats["factor_assembly_s"] += assembly
            factor_seconds = factor_completed - stage - retry_assembly
            thread_ids.update(used)
            factors[node.id] = factor
            stats["root_s" if node.id == 1 else "factor_local_s"] += factor_seconds
            stats["factor_nnz"] += plan.factor_nnz
            stats["supernodes"] += supernodes
            out = streamed
            if out is None:
                out = pack_schur(plan, prepared, kernel, values, active,
                                 out=session.send_buffers[node.id] if session is not None else None) if plan.parent_owner >= 0 else ()
            stats["factor_pack_s"] += clock() - factor_completed
            del active
            record = {"event": "factor", "node": node.id, "rank": rank, "depth": node.depth,
                      "start_s": stage, "end_s": factor_completed,
                      "factor_s": factor_seconds, "assembly_s": assembly,
                      "numeric_threads": available if native is not None else len(used),
                      "reclaimed_cpus": len(current_cpus),
                      "original_entries": len(plan.start_values), "children": node.children,
                      "schur_slots": len(out), "numeric_slots": len(values),
                      "dense_root": bool(prepared is not None and prepared.is_dense_root and not node.parent)}
            if args.audit:
                record.update(
                    schur_oracle_error=verify_schur(plan, initial, out),
                    assembly=[(i, j, v) for (i, j), v in sorted(initial.items())],
                    schur=[(i, j, v) for (i, j), v in zip(plan.output_keys, out)],
                )
            trace(record)
            del values
            if plan.parent_owner >= 0:
                exchange("schur", True, node.id, plan.parent_owner, rank, plan.parent_owner, out)
                factor_completed = clock()
            del out
        rank_messages.finish_factor_epoch()
        stats["factor_wall_s"] = clock() - began

    if current_cpus != base_cpus:
        _set_process_affinity(base_cpus)
        current_cpus = base_cpus

    trace({"event": "factor_finished", "rank": rank, "last_node": plans[-1].node.id if plans else None,
           "remaining_owned_factors": len(factors), "native_thread_ids": sorted(thread_ids),
           "native_parallel_threads": native_threads, "factor_wall_s": stats["factor_wall_s"]})
    for event in events:
        log(event)
    events.clear()

    stats["omp_threads_observed"] = max(1, native_threads)
    stats["blas_threads_solve_effective"] = configure_blas("solve")
    # Retired ranks sleep cooperatively (0% CPU) while parent/root reclaims their cores!
    transport.sleep_barrier()

    # Activate automatic iterative refinement whenever any rank perturbed a diagonal pivot.
    total_perturbed = stats["perturbed_pivots"]
    if hasattr(transport, "comm") and transport.comm.size > 1:
        total_perturbed = transport.comm.allreduce(total_perturbed)
    max_refine = max(args.refinement_steps, 5 if (total_perturbed > 0 and refine is not None) else 0)
    keep_factors = session is not None or (refine is not None and max_refine > 0)

    began = clock()
    solution = triangular_sweep(rank, plans, factors, kernel, native, exchange, keep_factors=keep_factors, session=session)
    stats["refinements"] = 0
    if refine is not None and max_refine > 0:
        best_solution = None
        for _ in range(max_refine):
            action, rhs = refine(solution, trace)
            if action == "revert":
                if best_solution is not None:
                    solution = best_solution
                break
            if action != "continue" or rhs is None:
                break
            best_solution = [(start, array("d", vals)) for start, vals in solution]
            corrections = triangular_sweep(rank, plans, factors, kernel, native, exchange,
                                           rhs=rhs, keep_factors=True, session=session)
            if kernel.vector_axpy_inplace is not None:
                for i, (_, vals) in enumerate(solution):
                    corr = corrections[i][1]
                    if vals:
                        kernel.vector_axpy_inplace(len(vals), kernel.active_view(vals),
                                                   kernel.active_view(corr))
            else:
                solution = [(start, array("d", (a + b for a, b in zip(vals, corrections[i][1]))))
                            for i, (start, vals) in enumerate(solution)]
            stats["refinements"] += 1
        else:
            # Final safeguard check after last refinement step: revert if the last step worsened residual.
            if best_solution is not None:
                action, _ = refine(solution, trace)
                if action == "revert":
                    solution = best_solution
    stats["gmres_ir_steps_used"] = 0
    if refine is not None and keep_factors and getattr(args, "gmres_ir_steps", 0) > 0:
        solution, stats["gmres_ir_steps_used"] = refine.gmres(
            solution, trace, lambda rhs: triangular_sweep(
                rank, plans, factors, kernel, native, exchange,
                rhs=rhs, keep_factors=True, session=session))
    if session is None:
        factors.clear()
    rank_messages.check_drained()
    stats["solve_wall_s"] = clock() - began
    stats["kernel"] = kernel.backend
    if args.log_dir:
        digest = hashlib.sha256()
        for start, values in solution:
            digest.update(str(start).encode("ascii") + b":")
            digest.update(values.tobytes())
        stats["solution_sha256"] = digest.hexdigest()
    for event in events:
        log(event)
    log({"event": "metrics", **stats})
    if session is not None:
        session.repeats += 1
    return solution, stats


class Lane:
    """A private, grow-on-demand values arena and C scratch workspace."""

    def __init__(self, count, kernel, threads):
        self.kernel = kernel
        self.workspace = kernel.workspace_create() if kernel.workspace_create else None
        if kernel.workspace_create and not self.workspace:
            raise MemoryError("unable to create lane workspace")
        self.values = private_doubles(count, huge=True)
        kernel.zero_values(count, kernel.active_view(self.values), threads)

    def active_view(self, count):
        if count > len(self.values):
            _close_private_buffer(self.values)
            self.values = private_doubles(count, huge=True)
        return memoryview(self.values)[:count]

    def close(self, defer=False):
        if self.workspace:
            self.kernel.workspace_destroy(self.workspace)
            self.workspace = None
        _close_private_buffer(self.values, defer)
        self.values = None


def _close_private_buffer(buffer, defer=False):
    if isinstance(buffer, memoryview):
        pages = buffer.obj
        try:
            buffer.release()
            pages.close()
        except BufferError:
            if not defer:
                raise
            # An in-flight MPI request can still own an exported pointer on
            # a failed repeat. Its final reference will release the mapping.



class RankSession:
    """Persistent native plans, factors, transfers and C scratch owned by one MPI rank."""

    def __init__(self, rank, plans, transport, args, reclaim_plan=None):
        began = clock()
        self.rank, self.plans, self.transport, self.args = rank, plans, transport, args
        self.reclaim_plan = reclaim_plan
        self.workspace = None
        self.messages = None
        self.repeats = 0
        self.factors = {}
        self.node_factors, self.node_pivots = {}, {}
        self.recv_buffers, self.send_buffers = {}, {}
        self._buffers = []
        self.lane = None
        self.lanes = []
        self.pool = None
        (self.kernel, self.native, self.column_orders,
         self.base_cpus, self.plan_packing_s) = _prepare_rank(rank, plans, args, reclaim_plan)
        if self.native is None:
            raise RuntimeError("persistent execution requires native node kernels")
        try:
            self.lane = Lane(max((plan.slot_count for plan in plans), default=0), self.kernel, args.threads)
            if any(intra_enabled(args, phase) for phase in ("numeric", "solve")):
                self.pool = ThreadPoolExecutor(max_workers=args.threads)
                if intra_enabled(args, "numeric"):
                    self.lanes = [Lane(0, self.kernel, 1) for _ in range(args.threads)]
            for plan in plans:
                nid = plan.node.id
                prepared = self.native[nid]
                if prepared.level_plan:
                    for lane in (self.lane, *self.lanes):
                        if self.kernel.reserve_levels(lane.workspace, prepared.level_plan):
                            raise MemoryError("unable to reserve level workspace")
                buffer = self._allocate(len(prepared.panels))
                self.node_factors[nid] = prepared.factor_buffer.from_buffer(buffer)
                self.node_pivots[nid] = (ct.c_int * (plan.node.stop - plan.node.start))()
                ct.memset(self.node_pivots[nid], 0, ct.sizeof(self.node_pivots[nid]))
                for edge in plan.incoming:
                    if edge.owner != rank:
                        self.recv_buffers[edge.peer] = self._allocate(len(edge.schur_slots))
                if plan.parent_owner >= 0:
                    self.send_buffers[nid] = self._allocate(len(plan.schur_out))
            self.workspace = self.lane.workspace
        except BaseException:
            self.close()
            raise
        self.session_setup_s = clock() - began

    def _allocate(self, count):
        buffer = private_doubles(count, huge=True)
        self._buffers.append(buffer)
        self.kernel.zero_values(count, self.kernel.active_view(buffer), self.args.threads)
        return buffer

    def reset_and_assemble(self, plan, prepared, lane=None):
        values = (lane or self.lane).active_view(plan.slot_count)
        active = prepared.active_buffer.from_buffer(values)
        # Every repeat and every pivot retry starts from a clean arena.
        self.kernel.zero_values(plan.slot_count, active, prepared.move_threads)
        slots, original = prepared.input_slots, prepared.original_values
        if slots is not None and prepared.move_threads > 1 and len(slots) >= PARALLEL_MOVE_MIN:
            self.kernel.add_distinct(len(slots), active, slots, original, prepared.move_threads)
        elif slots is not None:
            self.kernel.add_indexed(len(slots), active, slots, original)
        elif len(original):
            memmove(active, original, sizeof(original))
        return values, active

    def run_repeat(self, log, refine=None):
        if self.lane is None:
            raise RuntimeError("rank session is closed")
        if self.messages is not None:
            self.messages.drain_sends(wait=True)
            self.messages.check_drained()
        self.factors.clear()
        return _run_numeric(self.rank, self.plans, self.transport, self.args, log, refine,
                            self.reclaim_plan, self.kernel, self.native, self.column_orders,
                            self.base_cpus, self.plan_packing_s if not self.repeats else 0.0, self)

    def close(self, defer=False):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        for lane in self.lanes:
            lane.close(defer)
        self.lanes.clear()
        self.workspace = None  # owned and destroyed by the main lane
        self.factors.clear()
        self.node_factors.clear()  # drop ctypes exported pointers before closing mmap
        self.node_pivots.clear()
        self.recv_buffers.clear()
        self.send_buffers.clear()
        self.messages = None
        for buffer in self._buffers:
            _close_private_buffer(buffer, defer)
        self._buffers.clear()
        if self.lane is not None:
            self.lane.close(defer)
            self.lane = None
        if self.native is not None:
            for prepared in self.native.values():
                prepared.close()
        self.native = self.column_orders = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Failed native calls retain ctypes views in traceback frame locals.
        # Clear those locals before releasing our mappings, preserving the
        # exception type, message and traceback locations for diagnostics.
        error, seen = exc, set()
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            traceback.clear_frames(error.__traceback__)
            error = error.__cause__ or error.__context__
        self.close(defer=exc_type is not None)
