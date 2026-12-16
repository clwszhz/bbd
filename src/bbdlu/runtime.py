"""Coordinate MPI distributed preprocessing, BTF outer driver, core reclamation, and execution."""

from .intra import resolve as resolve_intra, enabled as intra_enabled, execute as execute_intra
from concurrent.futures import ThreadPoolExecutor

from array import array
from copy import copy
from contextlib import nullcontext
import ctypes as ct
import hashlib
import json
import os
import sys
from time import perf_counter as clock, sleep
import traceback

from .affinity import affinity_plan, compute_reclaim_plan
from .csc import CapturedMatrix, CsrGraph, view
from .matching import match_diagonal
from .matrix import symmetric_graph
from .messages import PHASES, message_tag
from .native_symbolic import NativeSymbolic
from .numeric import RankSession, worker
from .order import Node, assign_owners, elimination_parents, finalize_tree_order, make_tree
from .metis import MetisTuning
from .partitioner import make_partitioner
from .preprocessing import PreparedSystem, default_prep_workers, load_input, prepare, probe_btf
from .results import check_solution, collective_refinement, configuration_metrics, execution_metrics, summarize
from .symbolic import Edge, Plan, Task, assemble_region_inputs, prepare_segments
from .trace import json_log, log_preparation
from .transport import MpiTransport, run_pipe


SYM_TAG_BASE = 20000


def _bcast_sleeping(comm, MPI, value, rank, size):
    """Non-spinning broadcast of a small integer status code while rank 0 preprocesses."""
    flag = array("i", [value if rank == 0 else 0])
    if size > 1:
        req = comm.Ibcast([flag, MPI.INT], root=0)
        if rank == 0:
            req.Wait()
        else:
            while not req.Test():
                sleep(0.002)
    return flag[0]


def _setup_host_affinity(comm, MPI, args):
    """Bind ranks on each host and return (base_cpus, host_cpus_by_rank)."""
    rank = comm.rank
    local = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    try:
        if args.bind == "auto":
            masks = local.allgather(sorted(os.sched_getaffinity(0)))
            args.cpu_set = affinity_plan(local.size, args, masks)[local.rank]
            os.sched_setaffinity(0, args.cpu_set)
        base_cpus = sorted(os.sched_getaffinity(0))
        host_entries = local.allgather((rank, base_cpus))
        host_cpus_by_rank = {r: cpus for r, cpus in host_entries}
    finally:
        local.Free()
    return base_cpus, host_cpus_by_rank


def _bcast_int_array(comm, MPI, arr, length, rank):
    chunk_len = 64 << 20
    if rank != 0:
        arr = array("i", [0]) * length
    if length <= chunk_len:
        comm.Bcast([arr, MPI.INT], root=0)
    else:
        view = memoryview(arr)
        for off in range(0, length, chunk_len):
            comm.Bcast([view[off:off + chunk_len], MPI.INT], root=0)
        view.release()
    return arr


def _distributed_prepare_mpi(comm, MPI, transport, args, preloaded=None, skip_matching=False,
                             pre_match=None, began_override=None):
    """Run top-level BBD splits on rank 0, leaf ordering + Eisenstat-Liu symbolic across ALL ranks."""
    rank, size = comm.rank, comm.size
    began = began_override if began_override is not None else clock()
    prepared = None
    failure = None
    leaf_jobs = None
    metis_options = None
    row_scales = column_scales = None
    row_for_col = None
    entries = rhs = expected = None
    nodes = graph = None
    read_s = matching_s = graph_s = split_s = 0.0
    btf_info = None
    compact = False
    n = 0
    graph_basis = "original_matrix"
    amd_enabled = bool(args.partition == "metis" and args.amd_lib and args.amd_max_size)

    if rank == 0:
        try:
            owners = list(range(size))
            if args.owner_order:
                owners = [int(value) for value in args.owner_order.split(",")]
                if sorted(owners) != list(range(size)):
                    raise ValueError("--owner-order must be a permutation of all ranks")
            if size > 2 ** args.depth and not args.flat_bbd:
                raise ValueError("more ranks than possible leaves at the requested --depth")
            if args.log_dir:
                args.log_dir.mkdir(parents=True, exist_ok=True)
            t0 = clock()
            if preloaded is not None:
                if len(preloaded) == 5:
                    n, entries, rhs, expected, read_s = preloaded
                else:
                    n, entries, rhs, expected = preloaded
                    read_s = 0.0
            else:
                n, entries, rhs, expected = load_input(args)
                read_s = clock() - t0
            resolve_intra(args, n, size)
            prep_workers = default_prep_workers(n, args.preprocess_workers)
            with json_log(args.log_dir, "preprocess") as log:
                log({"event": "input", "matrix": str(args.matrix.resolve()), "n": n, "nnz": len(entries),
                     "partition": args.partition, "mode": args.mode, "depth": args.depth,
                     "flat_bbd": bool(args.flat_bbd),
                     "workers": prep_workers, "transport": args.transport,
                     "ranks": size, "threads": args.threads, "owner_order": owners,
                     "distributed_symbolic": True})
                if pre_match is not None:
                    row_for_col, row_scales, column_scales, matching_s, btf_info = pre_match[:5]
                    for event in pre_match[5:]:
                        log(event)
                else:
                    t0 = clock()
                    if args.pivoting == "match" and not skip_matching:
                        row_for_col, row_scales, column_scales = match_diagonal(
                            n, entries, args.pivot_floor, log, diag_tol=getattr(args, "mc64_diag_tol", 1e-3))
                    matching_s = clock() - t0
                    btf_info = probe_btf(entries, row_for_col, args) if not skip_matching else None

                t0 = clock()
                graph = symmetric_graph(n, entries, row_for_col)
                graph_s = clock() - t0
                graph_basis = "matched_matrix" if row_for_col is not None else "original_matrix"

                if args.partition == "metis":
                    metis_options = (args.metis_lib, args.metis_idx_width, args.metis_real_width,
                                     args.amd_lib, args.separator_method, MetisTuning.from_args(args))
                    make_partitioner(metis_options)

                t0 = clock()
                nodes, _ = make_tree(
                    graph, args.effective_depth, args.min_child, args.local_nd_min, prep_workers,
                    metis_options, args.seed, False, log, "spawn",
                    args.amd_max_size, args.local_nd_depth,
                    hub_peel=getattr(args, "hub_peel", True),
                    defer_leaf_order=True,
                    flat_bbd=args.flat_bbd,
                )
                split_s = clock() - t0
                assign_owners(nodes, size, owners, log, balance_work=(not args.owner_order),
                              allow_idle=args.flat_bbd, policy=getattr(args, "owner_policy", "legacy"),
                              mpi_depth=args.mpi_depth if args.intra_depth else None)
                compact = make_partitioner(metis_options).supports_compact(
                    graph, flat=args.flat_bbd and args.depth > 0)

                # Extract compact induced CSR subgraphs for each leaf, grouped by owner rank.
                leaf_jobs = [[] for _ in range(size)]
                mapping_arr = array("i", [-1]) * len(graph)
                mapping = view(mapping_arr, ct.c_int)
                for node in nodes:
                    if not node.children:
                        verts = node.block if isinstance(node.block, array) else array("i", node.block)
                        if isinstance(graph, CsrGraph):
                            loc_off, loc_idx = graph.induced(verts, mapping, return_arrays=True)
                        else:
                            vmap = {v: i for i, v in enumerate(verts)}
                            loc_off = array("i", [0])
                            loc_idx = array("i")
                            for v in verts:
                                nbrs = sorted(vmap[nb] for nb in graph[v] if nb in vmap)
                                loc_idx.extend(nbrs)
                                loc_off.append(len(loc_idx))
                        leaf_jobs[node.owner].append((node.id, verts, loc_off, loc_idx))
                largest_node = max(node.id for node in nodes)
                if max(message_tag(largest_node, PHASES[-1]), SYM_TAG_BASE + 2*largest_node + 1) > comm.Get_attr(MPI.TAG_UB):
                    raise RuntimeError("tree exceeds MPI_TAG_UB")
        except Exception:
            failure = traceback.format_exc()

    ok = _bcast_sleeping(comm, MPI, 1 if failure is None else 0, rank, size)
    if not ok:
        if rank == 0:
            print(failure, file=sys.stderr)
        return None, None, None

    # Phase A: All MPI ranks order their own leaves in parallel!
    leaf_order_start = clock()
    metis_options = comm.bcast(metis_options, root=0)
    my_leaf_jobs = comm.scatter(leaf_jobs, root=0)
    del leaf_jobs
    partitioner = make_partitioner(metis_options)
    ordered_leaves = []
    for node_id, verts, loc_off, loc_idx in my_leaf_jobs:
        local_graph = CsrGraph(loc_off, loc_idx, args.kernel_library)
        local_ids = array("i", range(len(verts)))
        local_perm, _, _ = partitioner.order_local(
            local_ids, local_graph, args.seed,
            args.local_nd_depth, args.amd_max_size, args.local_nd_min)
        mapped = array("i", (verts[idx] for idx in local_perm))
        ordered_leaves.append((node_id, mapped))
    del my_leaf_jobs
    all_ordered_leaves = comm.gather(ordered_leaves, root=0)
    del ordered_leaves
    leaf_order_s = clock() - leaf_order_start

    # Rank 0 finalizes permutation, global elimination tree, and region entry buckets.
    node_meta_full = None
    scatter_raw = None
    parents = None
    level_tree_s = 0.0
    assembly_s = 0.0
    permutation_hash = None
    if rank == 0:
        by_id = {node.id: node for node in nodes}
        for batch in all_ordered_leaves:
            for nid, block in batch:
                by_id[nid].block = block
        del all_ordered_leaves
        nodes, permutation = finalize_tree_order(nodes, graph, compact)
        rows = permutation
        if row_for_col is not None:
            ordered_rows = (row_for_col[col] for col in permutation)
            rows = array("i", ordered_rows) if isinstance(entries, CapturedMatrix) else tuple(ordered_rows)
        del row_for_col

        t0 = clock()
        parents = elimination_parents(graph, permutation)
        level_tree_s = clock() - t0
        if getattr(args, "owner_policy", "legacy") == "etree":
            if not isinstance(graph, CsrGraph):
                raise RuntimeError("etree owner policy requires the native graph backend")
            counts = graph.column_counts(permutation, parents)
            assign_owners(nodes, size, owners, lambda event: None, allow_idle=args.flat_bbd,
                          policy="etree", counts=counts)
            del counts
        del graph

        t0 = clock()
        originals, _, _ = assemble_region_inputs(
            by_id, permutation, rows, entries, row_scales, column_scales, False, lambda e: None)
        assembly_s = clock() - t0

        permutation_hash = hashlib.sha256(array("q", permutation)).hexdigest()
        node_meta_full = [(nd.id, nd.depth, nd.parent, nd.children, nd.owner, nd.start, nd.stop) for nd in nodes]

        refinement_rows = [[] for _ in range(size)]
        scatter_raw = [[] for _ in range(size)]
        is_csc = isinstance(entries, CapturedMatrix)
        for nd in nodes:
            keys, vals = originals.pop(nd.id)
            node_rows = rows[nd.start:nd.stop]
            if is_csc:
                node_rhs = entries.scale_gather(rhs, node_rows, row_scales)
            else:
                node_rhs = array("d", (rhs[v] if row_scales is None else rhs[v] / row_scales[v]
                                       for v in node_rows))
            scatter_raw[nd.owner].append((nd.id, array("i", nd.block), keys, vals, node_rhs))
            refinement_rows[nd.owner].append(array("i", node_rows))
        if is_csc and hasattr(entries.lib, "bbd_unpermute_solution_block"):
            permutation = array("i", permutation)

    # Broadcast tiny tree metadata + global parents array (4*n bytes) and distribute raw entries.
    dist_start = clock()
    meta_bundle = comm.bcast((node_meta_full, n) if rank == 0 else None, root=0)
    node_meta_full, n = meta_bundle
    parents = _bcast_int_array(comm, MPI, parents, n, rank)
    if rank == 0:
        my_raw = scatter_raw[0]
        raw_bytes = transport.distribute_plans(scatter_raw)
    else:
        my_raw = transport.recv_plan()
        raw_bytes = 0
    del scatter_raw
    dist_s = comm.reduce(clock() - dist_start, op=MPI.MAX, root=0)

    # Phase B: All ranks execute bottom-up Eisenstat-Liu symbolic analysis in parallel in NUMA-local RAM!
    sym_start = clock()
    sym_backend = NativeSymbolic(args.kernel_library, args.symbolic_backend,
                                 pack=True, numeric_threads=args.threads)
    if not sym_backend.analyze or not sym_backend.pack:
        raise RuntimeError("distributed symbolic analysis requires the native packed symbolic backend")
    row_major_values = bool(args.row_major_values and sym_backend.map_inputs)
    row_layout = 2 if row_major_values else int(args.row_major_fill)
    width = args.super_width if args.mode == "supernode" else 1
    tree_buffer = (ct.c_int * len(parents)).from_buffer(parents)

    meta_by_id = {nid: (depth, parent, children, owner, start, stop)
                  for nid, depth, parent, children, owner, start, stop in node_meta_full}
    local_out, plans_by_id = {}, {}
    raw_by_id = {raw[0]: raw for raw in my_raw}
    dependencies = {nid: {cid for cid in meta_by_id[nid][2] if cid in raw_by_id} for nid in raw_by_id}

    def prepare_one(nid, threads):
        child_results = {}
        for cid in meta_by_id[nid][2]:
            c_owner = meta_by_id[cid][3]
            if c_owner == rank:
                child_results[cid] = local_out.pop(cid)
            else:
                ck = transport.recv_u64(c_owner, SYM_TAG_BASE + cid * 2)
                cf, cb = comm.recv(source=c_owner, tag=SYM_TAG_BASE + cid * 2 + 1)
                child_results[cid] = ck, cf, cb
        return child_results

    def analyze_one(nid, child_results, lane, threads):
        # NativeSymbolic/CDLL releases the GIL. C++ owns all mutable state in
        # each analysis handle; shared parents and metadata are read-only.
        # METIS is deliberately kept outside this thread pool.
        _, block, orig_keys, orig_vals, node_rhs = raw_by_id[nid]
        depth, parent_id, children, owner, start, stop = meta_by_id[nid]
        node_obj = Node(nid, depth, (), block, children, parent_id, owner, start, stop)
        child_keys_map = {cid: result[0] for cid, result in child_results.items()}
        child_fwd_map = {cid: result[1] for cid, result in child_results.items()}
        child_bwd_map = {cid: result[2] for cid, result in child_results.items()}
        child_slots = {cid: array("Q", [0]) * len(child_keys_map[cid]) for cid in children}
        child_inputs = [(child_keys_map[cid], child_slots[cid]) for cid in children]
        packed, outgoing, slot_count, factor_nnz = sym_backend.schedule(
            nid, start, stop, orig_keys, width, args.super_extra, args.max_panel_entries, Task,
            children=child_inputs, packed_keys=True,
            dense_width=(args.dense_root_width if parent_id == 0 else 0),
            row_major=row_layout, parents=tree_buffer,
        )
        del child_inputs, child_keys_map, orig_keys

        output_keys, schur_slots = outgoing
        if row_major_values:
            schur_slots = sym_backend.compact_schur_slots(schur_slots)
            child_slots = {cid: sym_backend.compact_schur_slots(sl) for cid, sl in child_slots.items()}

        boundary_rows, boundary_cols = packed.boundary_rows, packed.boundary_cols
        forward_ids = set(boundary_rows)
        backward_ids = set(boundary_cols)
        for cid in children:
            forward_ids.update(child_fwd_map[cid])
            backward_ids.update(child_bwd_map[cid])
        forward_ids = tuple(sorted(i for i in forward_ids if i >= stop))
        backward_ids = tuple(sorted(i for i in backward_ids if i >= stop))
        forward_lut = {index: stop + j - start for j, index in enumerate(forward_ids)}
        backward_lut = {index: stop + j - start for j, index in enumerate(backward_ids)}
        incoming = tuple(Edge(
            cid, meta_by_id[cid][3], child_slots[cid],
            tuple(i - start if i < stop else forward_lut[i] for i in child_fwd_map[cid]),
            tuple(i - start if i < stop else backward_lut[i] for i in child_bwd_map[cid]),
        ) for cid in children)

        parent_owner = meta_by_id[parent_id][3] if parent_id else -1
        plan = Plan(node_obj, orig_vals, slot_count, (), incoming,
                    parent_owner, schur_slots,
                    tuple(range(stop - start, stop - start + len(forward_ids))),
                    forward_ids, backward_ids, boundary_rows, boundary_cols,
                    factor_nnz, (), (), rhs=node_rhs, packed=packed)
        prepare_segments(plan, output_keys, args, sym_backend)
        return plan, (output_keys, forward_ids, backward_ids)

    def publish_one(nid, result):
        plan, outgoing = result
        plans_by_id[nid] = plan
        if plan.node.parent:
            if plan.parent_owner == rank:
                local_out[nid] = outgoing
            else:
                transport.send_u64(plan.parent_owner, SYM_TAG_BASE + nid * 2, outgoing[0])
                comm.send(outgoing[1:], dest=plan.parent_owner, tag=SYM_TAG_BASE + nid * 2 + 1)

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        execute_intra(raw_by_id, dependencies, prepare_one, analyze_one, publish_one,
                      pool, args.threads, args.intra_schedule if intra_enabled(args, "symbolic") else "serial")
    plans = [plans_by_id[raw[0]] for raw in my_raw]

    del my_raw, tree_buffer, parents, local_out
    sym_s = comm.reduce(clock() - sym_start, op=MPI.MAX, root=0)
    node_meta = [(nid, parent, owner) for nid, _, parent, _, owner, _, _ in node_meta_full]

    if rank == 0:
        metadata = {
            "matrix": str(args.matrix.resolve()), "transport": args.transport, "partition": args.partition,
            "kernel_library": args.kernel_library, "mode": args.mode, "depth": args.depth,
            "separator_method": ("kway-greedy-cover" if args.flat_bbd and args.depth
                                 else args.separator_method),
            "flat_bbd": bool(args.flat_bbd),
            "local_nd_depth": args.local_nd_depth, "amd_max_size": args.amd_max_size,
            "amd_enabled": amd_enabled,
            "super_width": width, "super_extra": args.super_extra,
            "max_panel_entries": args.max_panel_entries,
            "dense_root_width": args.dense_root_width,
            "row_major_fill": args.row_major_fill, "row_major_values": row_major_values,
            "ranks": size, "threads": args.threads, "blas_threads": args.blas_threads,
            "n": n, "nnz": len(entries),
            "leaves": sum(not ch for _, _, _, ch, _, _, _ in node_meta_full),
            "root_n": meta_by_id[1][5] - meta_by_id[1][4],
            "partition_graph": graph_basis,
            "distributed_symbolic": True,
            "btf_blocks": btf_info["num_blocks"] if btf_info else None,
            "btf_max_block": btf_info["max_block"] if btf_info else None,
            "btf_applied": False,
            "read_s": read_s, "graph_s": graph_s,
            "partition_s": split_s + leaf_order_s,
            "symbolic_s": sym_s + assembly_s,
            "matching_s": matching_s,
            "level_tree_s": level_tree_s,
            "plan_distribution_s": dist_s,
            "plan_buffer_bytes": raw_bytes,
            "preprocess_s": clock() - began,
            "level_graph": "undirected_symbolic_fill",
            "symbolic_backend": "native-packed",
            "permutation_sha256": permutation_hash,
            "mpi_library": MPI.Get_library_version().strip(),
        }
        prepared = PreparedSystem(entries, permutation, expected, rhs, row_scales, column_scales,
                                  refinement_rows, metadata, node_meta=node_meta)
    return plans, prepared, node_meta


def _run_btf_pure_small(entries, rhs, expected, row_for_col, row_scales, col_scales,
                        btf_info, read_s, matching_s, began, args, size, mpi_lib_version=None):
    """Exact C-level BTF solve when every SCC diagonal block has size <= 64."""
    n = entries.order
    perm = btf_info["perm"]
    block_ptr = btf_info["block_ptr"]
    num_blocks = btf_info["num_blocks"]

    btf_rows = array("i", (row_for_col[col] for col in perm)) if row_for_col is not None else perm
    row_to_btf = entries.inverse_order(btf_rows)

    def btf_solve_vec(rhs_orig):
        rhs_btf = entries.scale_gather(rhs_orig, btf_rows, row_scales)
        x_btf = array("d", [0.0]) * n
        entries.btf_solve_range(
            perm, block_ptr, row_for_col, row_to_btf, row_scales, col_scales,
            0, num_blocks - 1, rhs_btf, x_btf, args.pivot_floor)
        return entries.solution_in_original_order([[(0, x_btf)]], perm, col_scales)

    prep_elapsed = clock() - began
    solve_start = clock()
    x_orig = btf_solve_vec(rhs)
    solve_s = clock() - solve_start

    err_inf, rel, bwd = entries.residual(rhs, x_orig)
    refinements = 0
    max_ref = max(args.refinement_steps, 2)
    while rel > args.residual_limit and refinements < max_ref:
        d = entries.defect(rhs, x_orig)
        corr = btf_solve_vec(d)
        cand = array("d", (a + b for a, b in zip(x_orig, corr)))
        c_inf, c_rel, c_bwd = entries.residual(rhs, cand)
        if c_rel < rel:
            x_orig, err_inf, rel, bwd = cand, c_inf, c_rel, c_bwd
            refinements += 1
        else:
            break

    factor_nnz = sum((block_ptr[k + 1] - block_ptr[k]) ** 2 for k in range(num_blocks))
    fwd_err = (max(abs(a - b) for a, b in zip(x_orig, expected)) if expected is not None else None)
    result = {
        "matrix": str(args.matrix.resolve()), "transport": args.transport, "partition": args.partition,
        "kernel_library": args.kernel_library, "mode": args.mode, "depth": args.depth,
        "separator_method": ("kway-greedy-cover" if args.flat_bbd and args.depth
                             else args.separator_method),
        "flat_bbd": bool(args.flat_bbd),
        "ranks": size, "threads": args.threads, "blas_threads": args.blas_threads,
        "n": n, "nnz": len(entries), "leaves": 0, "root_n": 0,
        "partition_graph": "btf_exact",
        "btf_blocks": num_blocks, "btf_max_block": btf_info["max_block"],
        "btf_applied": True, "btf_s": btf_info["btf_s"],
        "read_s": read_s, "matching_s": matching_s, "graph_s": 0.0,
        "partition_s": 0.0, "symbolic_s": 0.0, "level_tree_s": 0.0,
        "plan_distribution_s": 0.0, "plan_packing_s": 0.0,
        "preprocess_s": prep_elapsed,
        "factor_wall_s": solve_s * 0.5, "solve_wall_s": solve_s * 0.5,
        "root_s": 0.0, "factor_local_s": solve_s * 0.5,
        "factor_assembly_s": 0.0, "factor_pack_s": 0.0,
        "factor_post_recv_s": 0.0, "factor_send_s": 0.0, "factor_wait_s": 0.0, "solve_comm_s": 0.0,
        "schur_bytes_sent": 0, "factor_nnz": factor_nnz, "supernodes": 0,
        "fill_ratio": factor_nnz / len(entries) if len(entries) else None,
        "numeric_samples": 1, "refinements": refinements, "gmres_ir_steps_used": 0, "column_recoveries": 0,
        "perturbed_pivots": 0, "reclaimed_max_threads": args.threads,
        "kernel": "native-btf-exact", "symbolic_backend": "native-btf",
        "residual_inf": err_inf, "relative_residual": rel, "backward_error": bwd,
        "forward_error_inf": fwd_err,
        "passed": rel <= args.residual_limit,
    }
    result.update(configuration_metrics(args))
    result.update(_btf_metrics(btf_info, n, args))
    result.update(execution_metrics(args, []))
    result["solution_sha256"] = hashlib.sha256(array("d", x_orig)).hexdigest()
    if mpi_lib_version:
        result["mpi_library"] = mpi_lib_version
    if args.solution:
        args.solution.write_text("".join(f"{v:.17g}\n" for v in x_orig), encoding="ascii")
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        (args.log_dir / "summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result["passed"] else 1


def _btf_metrics(info, n, args):
    requested = getattr(args, "btf", True)
    small = None
    if info:
        small = info.get("small_rows")
        if small is None and "block_sizes" in info:
            small = sum(k for k in info["block_sizes"] if k <= 64)
        if small is None:
            ptr = info.get("block_ptr", ())
            small = n if info["max_block"] <= 64 else sum(
                ptr[i+1]-ptr[i] for i in range(len(ptr)-1) if ptr[i+1]-ptr[i] <= 64)
    reason = None
    if not requested:
        reason = "disabled"
    elif args.audit:
        reason = "audit"
    elif args.flat_bbd and args.depth:
        reason = "flat_bbd"
    elif args.pivoting != "match":
        reason = "pivoting!=match"
    elif getattr(args, "pivot_policy", "fixed") == "retry":
        reason = "pivot_policy=retry"
    elif getattr(args, "intra_depth", 0):
        reason = "intra_depth>0"
    elif args.numeric_repeats > 1:
        reason = "numeric_repeats>1"
    elif info is None:
        reason = "native_csc_unavailable"
    elif n < getattr(args, "btf_min_size", 2048):
        reason = "below_min_size"
    elif info["num_blocks"] <= 1:
        reason = "single_block"
    elif info["max_block"] > 64:
        if info["large_blocks"] > 4:
            reason = "too_many_large_blocks"
        elif small < 256 or 2*small <= n:
            reason = "insufficient_small_rows"
    return dict(btf_requested=requested, btf_probed=info is not None, btf_applied=reason is None,
                btf_skip_reason=reason, btf_blocks=info["num_blocks"] if info else None,
                btf_max_block=info["max_block"] if info else None, btf_small_rows=small,
                btf_s=info.get("btf_s", 0.) if info else 0.)


def _should_apply_btf(btf_info, n, args):
    return _btf_metrics(btf_info, n, args)["btf_applied"]


def _block_args(args, n, size):
    sub = copy(args)
    sub.depth = sub.mpi_depth = (size-1).bit_length()
    sub.intra_depth = 0
    sub.owner_order, sub.owner_policy = None, "legacy"
    sub.ranks, sub.log_dir, sub.btf = size, None, False
    resolve_intra(sub, n, size)
    return sub


def _run_btf_mixed_mpi(comm, MPI, transport, args, base_cpus, host_cpus_by_rank,
                       entries, rhs, expected, row_for_col, row_scales, col_scales,
                       btf_info, read_s, matching_s, began):
    """Solve mixed BTF (small <= 64 blocks in C + large > 64 blocks via distributed MPI BBD)."""
    rank, size = comm.rank, comm.size
    n = comm.bcast(entries.order if rank == 0 else 0, root=0)
    num_blocks = comm.bcast(btf_info["num_blocks"] if rank == 0 else 0, root=0)
    block_sizes = comm.bcast(
        [btf_info["block_ptr"][k + 1] - btf_info["block_ptr"][k] for k in range(num_blocks)]
        if rank == 0 else None, root=0)

    if rank == 0:
        perm = btf_info["perm"]
        block_ptr = btf_info["block_ptr"]
        btf_rows = array("i", (row_for_col[col] for col in perm)) if row_for_col is not None else perm
        row_to_btf = entries.inverse_order(btf_rows)
        rhs_btf = entries.scale_gather(rhs, btf_rows, row_scales)
        x_btf = array("d", [0.0]) * n
        total_factor_nnz = 0
        total_supernodes = 0
        total_gmres_steps = 0
        total_schur_bytes = 0
        total_factor_s = 0.0
        total_solve_s = 0.0
        total_prep_s = 0.0
        total_extract_s = 0.0
        kernel_name = "native-btf"
        block_stats = []

    k = num_blocks - 1
    while k >= 0:
        if block_sizes[k] <= 64:
            k_hi = k
            while k >= 0 and block_sizes[k] <= 64:
                k -= 1
            k_lo = k + 1
            if rank == 0:
                t0 = clock()
                entries.btf_solve_range(
                    perm, block_ptr, row_for_col, row_to_btf, row_scales, col_scales,
                    k_lo, k_hi, rhs_btf, x_btf, args.pivot_floor)
                total_solve_s += clock() - t0
                for idx in range(k_lo, k_hi + 1):
                    total_factor_nnz += block_sizes[idx] * block_sizes[idx]
            continue

        bsize = block_sizes[k]

        # Large BTF block: solve via full MPI BBD (or 1-rank on rank 0 if too small for all ranks).
        sub_mat = sub_rhs = None
        if rank == 0:
            t_ex = clock()
            bstart, bstop = block_ptr[k], block_ptr[k + 1]
            block_cols = perm[bstart:bstop]
            sub_mat = entries.extract_submatrix(block_cols, row_for_col, row_scales, col_scales)
            sub_rhs = rhs_btf[bstart:bstop]
            total_extract_s += clock() - t_ex

        use_mpi = size > 1 and bsize >= max(2 * size, 2 ** args.depth)
        sub_args = _block_args(args, bsize, size if use_mpi else 1)
        if use_mpi:
            loaded = (bsize, sub_mat, sub_rhs, None)
            if sub_args.distributed_symbolic and sub_args.symbolic_backend != "python":
                sub_plans, sub_prep, sub_meta = _distributed_prepare_mpi(
                    comm, MPI, transport, sub_args, preloaded=loaded, skip_matching=True)
            else:
                sub_prep = sub_meta = None
                failure = None
                if rank == 0:
                    try:
                        by_rank, sub_prep = prepare(sub_args, size, preloaded=loaded, skip_matching=True)
                        sub_meta = sub_prep.node_meta
                    except Exception:
                        failure = traceback.format_exc()
                failure, sub_meta = comm.bcast((failure, sub_meta), root=0)
                if failure:
                    raise RuntimeError(failure)
                if rank == 0:
                    transport.distribute_plans(by_rank)
                    sub_plans = by_rank[0]
                    del by_rank
                else:
                    sub_plans = transport.recv_plan()
            if sub_plans is None:
                return 1
            reclaim = (compute_reclaim_plan(sub_meta, rank, base_cpus, host_cpus_by_rank)
                       if args.reclaim_cores else None)
            refine_fn = collective_refinement(comm, rank, sub_prep, args.residual_limit,
                                              args.gmres_ir_steps, args.kernel_library)
            output = worker(rank, sub_plans, transport, sub_args, lambda e: None, refine_fn, reclaim_plan=reclaim)
            outputs = comm.gather(output, root=0)
            if rank == 0:
                x_blk = sub_mat.solution_in_original_order(
                    (blks for blks, _ in outputs), sub_prep.permutation, None)
                stats_list = [st for _, st in outputs]
                block_stats.extend(stats_list)
                total_factor_nnz += sum(st["factor_nnz"] for st in stats_list)
                total_supernodes += sum(st["supernodes"] for st in stats_list)
                total_gmres_steps += max(st.get("gmres_ir_steps_used", 0) for st in stats_list)
                total_schur_bytes += sum(st["schur_bytes_sent"] for st in stats_list)
                total_factor_s += max(st["factor_wall_s"] for st in stats_list)
                total_solve_s += max(st["solve_wall_s"] for st in stats_list)
                total_prep_s += sub_prep.metrics["preprocess_s"] + max(st["plan_packing_s"] for st in stats_list)
                kernel_name = stats_list[0]["kernel"]
        elif rank == 0:
            by_rank, sub_prep = prepare(sub_args, 1, preloaded=(bsize, sub_mat, sub_rhs, None), skip_matching=True)
            dummy_transport = type("_T", (), {"barrier": lambda s: None, "sleep_barrier": lambda s: None})()
            output = worker(0, by_rank[0], dummy_transport, sub_args, lambda e: None)
            x_blk = sub_mat.solution_in_original_order([output[0]], sub_prep.permutation, None)
            st = output[1]
            block_stats.append(st)
            total_factor_nnz += st["factor_nnz"]
            total_supernodes += st["supernodes"]
            total_factor_s += st["factor_wall_s"]
            total_solve_s += st["solve_wall_s"]
            total_prep_s += sub_prep.metrics["preprocess_s"] + st["plan_packing_s"]
            kernel_name = st["kernel"]

        if rank == 0:
            x_btf[bstart:bstop] = x_blk
            if bstart > 0:
                t_up = clock()
                entries.btf_offdiag_update(
                    row_to_btf, perm, row_scales, col_scales,
                    bstart, bstop, x_blk, bstart, rhs_btf)
                total_solve_s += clock() - t_up
        k -= 1

    code = 0
    if rank == 0:
        x_orig = entries.solution_in_original_order([[(0, x_btf)]], perm, col_scales)
        err_inf, rel, bwd = entries.residual(rhs, x_orig)
        fwd_err = (max(abs(a - b) for a, b in zip(x_orig, expected)) if expected is not None else None)
        result = {
            "matrix": str(args.matrix.resolve()), "transport": args.transport, "partition": args.partition,
            "kernel_library": args.kernel_library, "mode": args.mode, "depth": args.depth,
            "separator_method": ("kway-greedy-cover" if args.flat_bbd and args.depth
                                 else args.separator_method),
            "flat_bbd": bool(args.flat_bbd),
            "ranks": size, "threads": args.threads, "blas_threads": args.blas_threads,
            "n": n, "nnz": len(entries), "leaves": 0, "root_n": 0,
            "partition_graph": "btf_mixed",
            "btf_blocks": num_blocks, "btf_max_block": btf_info["max_block"],
            "btf_large_blocks": btf_info["large_blocks"], "btf_applied": True,
            "btf_s": btf_info["btf_s"],
            "read_s": read_s, "matching_s": matching_s,
            "preprocess_s": total_prep_s + total_extract_s + read_s + matching_s + btf_info["btf_s"],
            "factor_wall_s": total_factor_s, "solve_wall_s": total_solve_s,
            "schur_bytes_sent": total_schur_bytes, "factor_nnz": total_factor_nnz,
            "supernodes": total_supernodes,
            "fill_ratio": total_factor_nnz / len(entries) if len(entries) else None,
            "numeric_samples": 1, "refinements": 0, "gmres_ir_steps_used": total_gmres_steps, "column_recoveries": 0,
            "perturbed_pivots": 0, "reclaimed_max_threads": args.threads,
            "kernel": kernel_name, "symbolic_backend": sub_prep.metrics["symbolic_backend"],
            "mpi_library": MPI.Get_library_version().strip(),
            "residual_inf": err_inf, "relative_residual": rel, "backward_error": bwd,
            "forward_error_inf": fwd_err,
            "passed": rel <= args.residual_limit,
        }
        result.update(configuration_metrics(args))
        result.update(_btf_metrics(btf_info, n, args))
        result.update(execution_metrics(args, block_stats))
        result["solution_sha256"] = hashlib.sha256(array("d", x_orig)).hexdigest()
        if args.solution:
            args.solution.write_text("".join(f"{v:.17g}\n" for v in x_orig), encoding="ascii")
        if args.log_dir:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            (args.log_dir / "summary.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        code = 0 if result["passed"] else 1
    return code if size == 1 else comm.bcast(code, root=0)


def run(args):
    if args.transport == "mpi":
        return run_mpi(args)
    by_rank, prepared = prepare(args, args.ranks)
    prepared.metrics["plan_distribution_s"] = None
    log_preparation(args.log_dir, prepared.metrics)
    return summarize(run_pipe(by_rank, args, json_log), prepared, args)


def run_mpi(args):
    import mpi4py

    mpi4py.rc.thread_level = "funneled"
    from mpi4py import MPI

    transport = MpiTransport(MPI)
    comm = transport.comm
    rank, size = comm.rank, comm.size
    args.cpu_plan = None
    args.cpu_set = None

    try:
        base_cpus, host_cpus_by_rank = _setup_host_affinity(comm, MPI, args)

        # Quick outer BTF screen on rank 0 before deciding BTF vs distributed vs centralized path.
        # Mode codes: 0=error, 1=centralized, 2=distributed, 3=btf_pure_small, 4=btf_mixed
        mode_code = 1
        failure = None
        preloaded = None
        pre_match = None
        btf_payload = None
        can_distribute = (
            size > 1
            and getattr(args, "distributed_symbolic", True)
            and not args.audit
            and args.kernel_library is not None
            and args.symbolic_backend != "python"
        )

        if rank == 0:
            try:
                began = clock()
                t0 = clock()
                n, entries, rhs, expected = load_input(args)
                read_s = clock() - t0
                resolve_intra(args, n, size)
                preloaded = (n, entries, rhs, expected, read_s)

                btf_info = None
                if args.btf:
                    t0 = clock()
                    matching_events = []
                    row_for_col = row_scales = col_scales = None
                    if args.pivoting == "match":
                        row_for_col, row_scales, col_scales = match_diagonal(
                            n, entries, args.pivot_floor, matching_events.append,
                            diag_tol=getattr(args, "mc64_diag_tol", 1e-3))
                    matching_s = clock() - t0
                    btf_info = probe_btf(entries, row_for_col, args)
                    if _should_apply_btf(btf_info, n, args):
                        btf_payload = (entries, rhs, expected, row_for_col, row_scales, col_scales,
                                       btf_info, read_s, matching_s, began)
                        mode_code = 3 if btf_info["max_block"] <= 64 else 4
                    else:
                        pre_match = (row_for_col, row_scales, col_scales, matching_s, btf_info, *matching_events)
                if mode_code == 1 and can_distribute and isinstance(entries, CapturedMatrix):
                    mode_code = 2
            except Exception:
                failure = traceback.format_exc()
                mode_code = 0

        mode_code = _bcast_sleeping(comm, MPI, mode_code, rank, size)
        if mode_code == 0:
            if rank == 0:
                print(failure, file=sys.stderr)
            return 1

        resolve_intra(args, comm.bcast(n if rank == 0 else None, root=0), size)

        if mode_code == 3:
            code = 0
            if rank == 0:
                code = _run_btf_pure_small(
                    *btf_payload, args, size,
                    mpi_lib_version=MPI.Get_library_version().strip())
            return code if size == 1 else comm.bcast(code, root=0)

        if mode_code == 4:
            if rank != 0:
                btf_payload = (None,) * 10
            return _run_btf_mixed_mpi(comm, MPI, transport, args, base_cpus, host_cpus_by_rank, *btf_payload)

        if mode_code == 2:
            plans, prepared, node_meta = _distributed_prepare_mpi(
                comm, MPI, transport, args, preloaded=preloaded, pre_match=pre_match,
                began_override=(began if rank == 0 else None))
            if plans is None:
                return 1
        else:
            prepared = None
            scatter_data = None
            node_meta = None
            if rank == 0:
                try:
                    scatter_data, prepared = prepare(
                        args, size, preloaded=preloaded, pre_match=pre_match, began_override=began)
                    node_meta = prepared.node_meta
                    largest_node = max(plan.node.id for rank_plans in scatter_data for plan in rank_plans)
                    if message_tag(largest_node, PHASES[-1]) > comm.Get_attr(MPI.TAG_UB):
                        raise RuntimeError("tree exceeds MPI_TAG_UB")
                except Exception:
                    failure = traceback.format_exc()
            ok = _bcast_sleeping(comm, MPI, 1 if failure is None else 0, rank, size)
            if not ok:
                if rank == 0:
                    print(failure, file=sys.stderr)
                return 1
            node_meta = comm.bcast(node_meta, root=0) if size > 1 else node_meta
            scatter_start = clock()
            plan_buffer_bytes = 0
            if rank == 0:
                plans = scatter_data[0]
                plan_buffer_bytes = transport.distribute_plans(scatter_data)
            else:
                plans = transport.recv_plan()
            del scatter_data
            distribution = 0.0 if size == 1 else comm.reduce(clock() - scatter_start, op=MPI.MAX, root=0)
            if rank == 0:
                prepared.metrics["plan_distribution_s"] = distribution
                prepared.metrics["plan_buffer_bytes"] = plan_buffer_bytes
                prepared.metrics["preprocess_s"] += distribution
                prepared.metrics["mpi_library"] = MPI.Get_library_version().strip()

        if rank == 0:
            prepared.metrics.update(_btf_metrics(btf_info, n, args))
            log_preparation(args.log_dir, prepared.metrics)
        reclaim_plan = (compute_reclaim_plan(node_meta, rank, base_cpus, host_cpus_by_rank)
                        if args.reclaim_cores and size > 1 else None)
        if args.log_dir:
            args.log_dir.mkdir(parents=True, exist_ok=True)
        samples = []
        worst_errors = None
        checked = None
        # Audit, pipe and outer BTF retain their legacy execution paths.
        native_available = False
        if args.kernel_library is not None:
            lib = ct.CDLL(args.kernel_library)
            native_available = hasattr(lib, "bbd_factor_node") and (
                args.threads == 1 or (hasattr(lib, "bbd_openmp_enabled") and lib.bbd_openmp_enabled()))
        args.used_persistent = bool(getattr(args, "persistent", True) and not args.audit and native_available)
        args.pivot_retries = 0
        retry_tols = [float(value) for value in getattr(args, "pivot_retry_tols", "0.1,1.0").split(",")]
        context = (RankSession(rank, plans, transport, args, reclaim_plan) if args.used_persistent
                   else nullcontext(None))
        with context as session, json_log(args.log_dir, f"rank-{rank:02d}") as log:
            if session is not None:
                setup = comm.reduce(session.session_setup_s, op=MPI.MAX, root=0)
                packing = comm.reduce(session.plan_packing_s, op=MPI.MAX, root=0)
                if rank == 0:
                    prepared.metrics["session_setup_s"] = setup
                    prepared.metrics["session_plan_packing_s"] = packing
                log({"event": "session_setup", "rank": rank, "session_setup_s": session.session_setup_s,
                     "plan_packing_s": session.plan_packing_s})
            for repeat in range(args.numeric_repeats):
                trace = log
                if args.numeric_repeats > 1:
                    trace = lambda event: log({**event, "repeat": repeat})
                while True:
                    # Preserve retry policy: try stronger pivots before the final fallback.
                    gmres_steps = (0 if args.pivot_policy == "retry" and
                                   any(tol > args.pivot_tol for tol in retry_tols)
                                   else args.gmres_ir_steps)
                    refine = collective_refinement(comm, rank, prepared, args.residual_limit,
                                                   gmres_steps, args.kernel_library)
                    output = (session.run_repeat(trace, refine) if session is not None else
                              worker(rank, plans, transport, args, trace, refine, reclaim_plan=reclaim_plan))
                    outputs = [output] if size == 1 else comm.gather(output, root=0)
                    if getattr(args, "pivot_policy", "fixed") != "retry":
                        break
                    next_tol = None
                    if rank == 0:
                        _, errors = check_solution(outputs, prepared)
                        trace({"event": "pivot_verification", "pivot_tol": args.pivot_tol, **errors})
                        if errors["relative_residual"] > args.residual_limit:
                            next_tol = next((tol for tol in retry_tols if tol > args.pivot_tol), None)
                    next_tol = comm.bcast(next_tol, root=0)
                    if next_tol is None:
                        break
                    args.pivot_tol = next_tol
                    args.pivot_retries += 1
                    if session is not None:
                        if session.kernel.set_pivot_tolerance is None:
                            raise RuntimeError("pivot retry requires native pivot tolerance control")
                        session.kernel.set_pivot_tolerance(next_tol)
                    trace({"event": "pivot_retry", "pivot_tol": next_tol, "pivot_retries": args.pivot_retries})
                if rank == 0 and (repeat or args.numeric_repeats == 1):
                    samples.append([statistics for _, statistics in outputs])
                    if args.numeric_repeats > 1:
                        actual, errors = check_solution(outputs, prepared)
                        trace({"event": "verification", **errors})
                        if worst_errors is None:
                            worst_errors = errors.copy()
                        else:
                            for key, value in errors.items():
                                if value is not None:
                                    worst_errors[key] = max(worst_errors[key], value)
                        if repeat + 1 == args.numeric_repeats:
                            checked = actual, worst_errors
                        else:
                            del actual
        code = summarize(outputs, prepared, args, samples, checked) if rank == 0 else None
        return code if size == 1 else comm.bcast(code, root=0)
    except BaseException:
        traceback.print_exc()
        comm.Abort(1)
        raise
