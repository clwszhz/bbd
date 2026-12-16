"""Build the BBD tree, MC64/BTF preprocessing, and rank plans."""

from .intra import resolve as resolve_intra

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from time import perf_counter as clock

from .affinity import affinity_plan
from .csc import CapturedMatrix, CsrGraph
from .matching import match_diagonal
from .matrix import exact_problem, read_circuit_cache, read_matrix, read_matrix_native, read_vector, symmetric_graph
from .metis import MetisTuning
from .native_symbolic import NativeSymbolic
from .order import Metis, assign_owners, elimination_parents, make_tree
from .symbolic import symbolic
from .trace import json_log


@dataclass
class PreparedSystem:
    """Original system and metadata retained by the coordinating process."""

    entries: CapturedMatrix | dict[tuple[int, int], float]
    permutation: Sequence[int]
    expected: Sequence[float] | None
    rhs: Sequence[float]
    row_scales: Sequence[float] | None
    column_scales: Sequence[float] | None
    refinement_rows: list[list[array]] | None
    metrics: dict[str, object]
    node_meta: list[tuple[int, int, int]] | None = None


def default_prep_workers(n, requested):
    if requested is not None:
        return requested
    # Avoid ~0.7-0.9s Python 'spawn' pool startup cost when top-level splits are fast serially.
    if n < 400_000:
        return 1
    if n < 1_000_000:
        return min(os.cpu_count() or 4, 4)
    return min(os.cpu_count() or 4, 8)


def load_input(args):
    """Read input matrix (.csc.bin or .mtx via fast C++ reader) and optional paired RHS."""
    captured_rhs = None
    expected = None
    if args.matrix.name.endswith(".csc.bin"):
        n, entries, captured_rhs = read_circuit_cache(args.matrix, args.kernel_library)
    else:
        native_loaded = read_matrix_native(args.matrix, args.kernel_library) if not args.audit else None
        if native_loaded is not None:
            n, entries, captured_rhs = native_loaded
            if not args.rhs and n <= 10_000:
                expected = [1 + ((index * 7) % 31 - 15) / 32 for index in range(n)]
        else:
            n, entries = read_matrix(args.matrix)
    if args.audit and n > 144:
        raise ValueError("--audit supports at most 144 vertices")
    if args.rhs:
        expected, rhs = None, read_vector(args.rhs, n)
    elif captured_rhs is not None:
        rhs = captured_rhs
    else:
        expected, rhs = exact_problem(n, entries)
    return n, entries, rhs, expected


def probe_btf(entries, row_for_col, args):
    """Run iterative C++ Tarjan SCC BTF when enabled and native CSC is available."""
    if not (isinstance(entries, CapturedMatrix) and hasattr(entries.lib, "bbd_csc_btf")):
        return None
    if not args.btf:
        return None
    began = clock()
    perm, block_ptr, num_blocks = entries.btf(row_for_col)
    btf_s = clock() - began
    max_block = 0
    small_rows = large_blocks = 0
    for k in range(num_blocks):
        bsz = block_ptr[k + 1] - block_ptr[k]
        if bsz > max_block:
            max_block = bsz
        if bsz > 64:
            large_blocks += 1
        else:
            small_rows += bsz
    return {
        "perm": perm,
        "block_ptr": block_ptr,
        "num_blocks": num_blocks,
        "max_block": max_block,
        "large_blocks": large_blocks,
        "small_rows": small_rows,
        "btf_s": btf_s,
    }


def prepare(args, size, preloaded=None, skip_matching=False, pre_match=None, began_override=None):
    """Centralized preparation (used by pipe transport, --audit, 1-rank, or --no-distributed-symbolic)."""
    began = began_override if began_override is not None else clock()
    amd_enabled = bool(args.partition == "metis" and args.amd_lib and args.amd_max_size)
    owners = list(range(size))
    if args.owner_order:
        owners = [int(value) for value in args.owner_order.split(",")]
        if sorted(owners) != list(range(size)):
            raise ValueError("--owner-order must be a permutation of all ranks")
    if size > 2 ** args.depth and not args.flat_bbd:
        raise ValueError("more ranks than possible leaves at the requested --depth")
    if args.transport == "pipe":
        args.cpu_plan = affinity_plan(size, args)
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)

    start = clock()
    if preloaded is not None:
        if len(preloaded) == 5:
            n, entries, rhs, expected, read_seconds = preloaded
        else:
            n, entries, rhs, expected = preloaded
            read_seconds = 0.0
    else:
        n, entries, rhs, expected = load_input(args)
        read_seconds = clock() - start

    resolve_intra(args, n, size)
    prep_workers = default_prep_workers(n, args.preprocess_workers)
    btf_info = None
    with json_log(args.log_dir, "preprocess") as log:
        log({"event": "input", "matrix": str(args.matrix.resolve()), "n": n, "nnz": len(entries),
             "partition": args.partition, "mode": args.mode, "depth": args.depth,
             "flat_bbd": bool(args.flat_bbd),
             "workers": prep_workers, "transport": args.transport,
             "ranks": size, "threads": args.threads, "owner_order": owners,
             "local_nd_min": args.local_nd_min, "local_nd_depth": args.local_nd_depth,
             "amd_max_size": args.amd_max_size, "amd_enabled": amd_enabled,
             "min_child": args.min_child, "seed": args.seed,
             "pivot_floor": args.pivot_floor, "pivot_tol": getattr(args, "pivot_tol", 1e-3),
             "super_width": args.super_width, "super_extra": args.super_extra,
             "dense_root_width": args.dense_root_width,
             "row_major_fill": args.row_major_fill, "row_major_values": args.row_major_values,
             "bind": args.bind})
        start = clock()
        row_for_col, row_scales, column_scales = None, None, None
        if pre_match is not None:
            row_for_col, row_scales, column_scales, matching_seconds, btf_info = pre_match[:5]
            for event in pre_match[5:]:
                log(event)
        else:
            if args.pivoting == "match" and not skip_matching:
                row_for_col, row_scales, column_scales = match_diagonal(
                    n, entries, args.pivot_floor, log, diag_tol=getattr(args, "mc64_diag_tol", 1e-3))
            matching_seconds = clock() - start
            btf_info = probe_btf(entries, row_for_col, args) if not skip_matching else None

        start = clock()
        graph = symmetric_graph(n, entries, row_for_col)
        graph_seconds = clock() - start
        graph_basis = "matched_matrix" if row_for_col is not None else "original_matrix"
        metis_options = None
        if args.partition == "metis":
            metis_options = (args.metis_lib, args.metis_idx_width, args.metis_real_width,
                             args.amd_lib, args.separator_method, MetisTuning.from_args(args))
            Metis(*metis_options)
        start = clock()
        nodes, permutation = make_tree(
            graph, args.effective_depth, args.min_child, args.local_nd_min, prep_workers,
            metis_options, args.seed, args.audit, log, "spawn" if args.transport == "mpi" else "fork",
            args.amd_max_size, args.local_nd_depth, hub_peel=getattr(args, "hub_peel", True),
            flat_bbd=args.flat_bbd,
        )
        partition_seconds = clock() - start
        assign_owners(nodes, size, owners, log, balance_work=(not args.audit and not args.owner_order),
                      allow_idle=args.flat_bbd, policy=getattr(args, "owner_policy", "legacy"),
                              mpi_depth=args.mpi_depth if args.intra_depth else None)
        rows = permutation
        if row_for_col is not None:
            ordered_rows = (row_for_col[col] for col in permutation)
            if isinstance(entries, CapturedMatrix) and not args.audit:
                rows = array("i", ordered_rows)
            else:
                rows = tuple(ordered_rows)
        del row_for_col
        symbolic_backend = NativeSymbolic(args.kernel_library, args.symbolic_backend,
                                          pack=True, numeric_threads=args.threads)
        start = clock()
        parents = elimination_parents(graph, permutation)
        level_tree_seconds = clock() - start
        if getattr(args, "owner_policy", "legacy") == "etree":
            if not isinstance(graph, CsrGraph):
                raise RuntimeError("etree owner policy requires the native graph backend")
            counts = graph.column_counts(permutation, parents)
            assign_owners(nodes, size, owners, lambda event: None, allow_idle=args.flat_bbd,
                          policy="etree", counts=counts)
            del counts
        del graph
        start = clock()
        plans, inverse = symbolic(nodes, permutation, entries, args.mode, args.super_width,
                                  args.super_extra, args.max_panel_entries, args.audit, log, rows, row_scales,
                                  column_scales, symbolic_backend if symbolic_backend.analyze else None, prep_workers,
                                  dense_root_width=args.dense_root_width, row_major_fill=args.row_major_fill,
                                  parents=parents, row_major_values=args.row_major_values, comm_args=args)
        symbolic_seconds = clock() - start
        permutation_hash = hashlib.sha256(array("q", permutation)).hexdigest()
        if args.audit:
            log({"event": "permutation", "global_to_original": permutation,
                 "original_to_global": inverse, "global_to_original_rows": rows, "sha256": permutation_hash,
                 "row_scales": list(row_scales) if row_scales is not None else None,
                 "column_scales": list(column_scales) if column_scales is not None else None})

    by_rank = [[] for _ in range(size)]
    keep_refine_rows = args.transport == "mpi"
    refinement_rows = [[] for _ in range(size)] if keep_refine_rows else None
    is_csc = isinstance(entries, CapturedMatrix)
    for node in nodes:
        plan = plans[node.id]
        node_rows = rows[node.start:node.stop]
        if is_csc:
            plan.rhs = entries.scale_gather(rhs, node_rows, row_scales)
        else:
            plan.rhs = array("d", (rhs[vertex] if row_scales is None else rhs[vertex] / row_scales[vertex]
                                   for vertex in node_rows))
        by_rank[node.owner].append(plan)
        if refinement_rows is not None:
            refinement_rows[node.owner].append(array("i", node_rows))
    if is_csc and hasattr(entries.lib, "bbd_unpermute_solution_block"):
        permutation = array("i", permutation)
    node_meta = [(node.id, node.parent, node.owner) for node in nodes]
    metadata = {
        "matrix": str(args.matrix.resolve()), "transport": args.transport, "partition": args.partition,
        "kernel_library": args.kernel_library, "mode": args.mode, "depth": args.depth,
        "flat_bbd": bool(args.flat_bbd),
        "separator_method": ("kway-greedy-cover" if args.flat_bbd and args.depth
                             else args.separator_method),
        "local_nd_depth": args.local_nd_depth, "amd_max_size": args.amd_max_size,
        "amd_enabled": amd_enabled,
        "super_width": args.super_width if args.mode == "supernode" else 1,
        "super_extra": args.super_extra, "max_panel_entries": args.max_panel_entries,
        "dense_root_width": args.dense_root_width,
        "row_major_fill": args.row_major_fill,
        "row_major_values": args.row_major_values,
        "ranks": size, "threads": args.threads, "blas_threads": args.blas_threads, "n": n, "nnz": len(entries),
        "leaves": sum(not node.children for node in nodes), "root_n": len(nodes[-1].block),
        "partition_graph": graph_basis,
        "distributed_symbolic": False,
        "btf_blocks": btf_info["num_blocks"] if btf_info else None,
        "btf_max_block": btf_info["max_block"] if btf_info else None,
        "btf_applied": False,
        "btf_requested": args.btf, "btf_probed": btf_info is not None,
        "btf_s": btf_info["btf_s"] if btf_info else 0.,
        "btf_small_rows": btf_info["small_rows"] if btf_info else None,
        "btf_skip_reason": ("pipe_transport" if args.transport == "pipe" else None) if args.btf else "disabled",
        "read_s": read_seconds, "graph_s": graph_seconds, "partition_s": partition_seconds,
        "symbolic_s": symbolic_seconds, "matching_s": matching_seconds, "preprocess_s": clock() - began,
        "level_graph": "undirected_symbolic_fill",
        "level_tree_s": level_tree_seconds,
        "symbolic_backend": ("native-packed" if symbolic_backend.pack else
                             "native" if symbolic_backend.analyze else "python"),
        "permutation_sha256": permutation_hash,
    }
    return by_rank, PreparedSystem(entries, permutation, expected, rhs, row_scales, column_scales,
                                   refinement_rows, metadata, node_meta=node_meta)
