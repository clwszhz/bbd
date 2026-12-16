"""Recover original solution, safeguarded iterative refinement, and result aggregation."""

from array import array
import hashlib
import json
import math
from statistics import median

from .csc import CapturedMatrix, VectorOps
from .matrix import defect, residual
from .metis import MetisTuning


def original_solution(blocks_by_rank, permutation, column_scales, entries=None):
    if isinstance(entries, CapturedMatrix) and isinstance(permutation, array):
        return entries.solution_in_original_order(blocks_by_rank, permutation, column_scales)
    actual = [math.nan] * len(permutation)
    seen = set()
    for blocks in blocks_by_rank:
        for start, block in blocks:
            for index, value in enumerate(block, start):
                if index in seen:
                    raise RuntimeError(f"duplicate solution global index {index}")
                original = permutation[index]
                actual[original] = value if column_scales is None else value / column_scales[original]
                seen.add(index)
    if len(seen) != len(actual) or any(not math.isfinite(v) for v in actual):
        raise ArithmeticError("solution contains missing or non-finite entries")
    return actual


def collective_refinement(comm, rank, prepared, limit, gmres_steps=0, library=None):
    rhs_norm = None
    if rank == 0:
        if isinstance(prepared.entries, CapturedMatrix):
            rhs_norm = prepared.entries.max_abs(prepared.rhs) or 1.0
        else:
            rhs_norm = max(map(abs, prepared.rhs)) or 1.0
    state = {"best_rel": math.inf, "prev_rel": math.inf}

    def step(solution, trace):
        """Return (action, rhs_or_None) where action is 'continue', 'stop', or 'revert'."""
        gathered = comm.gather(solution, root=0)
        action = "stop"
        correction = None
        if rank == 0:
            actual = original_solution(gathered, prepared.permutation, prepared.column_scales, prepared.entries)
            d = defect(len(actual), prepared.entries, prepared.rhs, actual)
            if isinstance(prepared.entries, CapturedMatrix):
                rel = prepared.entries.max_abs(d) / rhs_norm
            else:
                rel = max(map(abs, d)) / rhs_norm
            trace({"event": "refinement_residual", "relative_residual": rel})
            improved = math.isfinite(rel) and rel < state["best_rel"]
            if improved:
                state["best_rel"] = rel
                if gmres_steps > 0 and library is not None:
                    state["best_blocks"] = gathered
            if not math.isfinite(rel) or (state["prev_rel"] < math.inf and rel > state["best_rel"] * 1.05):
                action = "revert"
            elif rel <= limit:
                action = "stop"
            elif state["prev_rel"] < math.inf and rel >= 0.9 * state["prev_rel"]:
                action = "stop"
            else:
                action = "continue"
                state["prev_rel"] = rel
                if isinstance(prepared.entries, CapturedMatrix):
                    correction = [
                        [prepared.entries.scale_gather(d, rows, prepared.row_scales)
                         for rows in rank_rows]
                        for rank_rows in prepared.refinement_rows
                    ]
                else:
                    correction = [
                        [array("d", (d[i] if prepared.row_scales is None else d[i] / prepared.row_scales[i]
                                     for i in rows))
                         for rows in rank_rows]
                        for rank_rows in prepared.refinement_rows
                    ]
        action = comm.bcast(action, root=0)
        if action == "continue":
            return action, comm.scatter(correction, root=0)
        return action, None

    def gmres(solution, trace, solve):
        """All ranks replay the same scatter/sweep/gather protocol, on the MPI thread."""
        if gmres_steps <= 0 or library is None:
            return solution, 0
        if comm.bcast(state["best_rel"] <= limit if rank == 0 else None, root=0):
            return solution, 0
        templates = comm.gather(solution, root=0)
        active = False
        if rank == 0:
            templates = state.get("best_blocks", templates)
            base = original_solution(templates, prepared.permutation, prepared.column_scales, prepared.entries)
            errors = residual(len(base), prepared.entries, prepared.rhs, prepared.expected, base)
            active = errors["relative_residual"] > limit
            if active:
                try:
                    ops = VectorOps(library)
                except AttributeError:
                    # Older native libraries retain their classic refinement behavior.
                    active = False
        if not comm.bcast(active, root=0):
            return solution, 0
        used = 0
        if rank == 0:
            r = defect(len(base), prepared.entries, prepared.rhs, base)
            beta = math.sqrt(ops.dot(r, r))
            best_rel = errors["relative_residual"]
            best_blocks = templates
            basis, zs, h, rotations = [], [], [], []
            g = [beta] + [0.0] * gmres_steps
            if beta > 0 and math.isfinite(beta):
                ops.scale(r, 1.0 / beta)
                basis.append(r)
        for j in range(gmres_steps):
            correction = None
            if rank == 0:
                active = len(basis) > j
                if active:
                    v = basis[j]
                    if isinstance(prepared.entries, CapturedMatrix):
                        correction = [[prepared.entries.scale_gather(v, rows, prepared.row_scales)
                                       for rows in rank_rows] for rank_rows in prepared.refinement_rows]
                    else:
                        correction = [[array("d", (v[i] / prepared.row_scales[i]
                                                  if prepared.row_scales is not None else v[i] for i in rows))
                                       for rows in rank_rows] for rank_rows in prepared.refinement_rows]
            if not comm.bcast(active if rank == 0 else None, root=0):
                break
            local_rhs = comm.scatter(correction, root=0)
            local_z = solve(local_rhs)
            gathered = comm.gather(local_z, root=0)
            used += 1
            stop = False
            if rank == 0:
                z = array("d", original_solution(
                    gathered, prepared.permutation, prepared.column_scales, prepared.entries))
                zs.append(z)
                # The native long-double defect evaluator with b=0 gives -A*z.
                w = defect(len(base), prepared.entries, array("d", [0.0]) * len(base), z)
                ops.scale(w, -1.0)
                col = [0.0] * (j + 2)
                # Twice-modified Gram-Schmidt avoids loss of orthogonality near convergence.
                for _ in range(2):
                    for i, v in enumerate(basis):
                        value = ops.dot(v, w)
                        col[i] += value
                        ops.axpy(w, v, -value)
                norm = math.sqrt(max(0.0, ops.dot(w, w)))
                col[j + 1] = norm
                if norm > 0 and math.isfinite(norm):
                    ops.scale(w, 1.0 / norm)
                    basis.append(w)
                for i, (c, s) in enumerate(rotations):
                    col[i], col[i + 1] = c * col[i] + s * col[i + 1], -s * col[i] + c * col[i + 1]
                diagonal = math.hypot(col[j], col[j + 1])
                if not diagonal or not math.isfinite(diagonal):
                    stop = True
                else:
                    c, s = col[j] / diagonal, col[j + 1] / diagonal
                    rotations.append((c, s))
                    col[j], col[j + 1] = diagonal, 0.0
                    h.append(col)
                    g[j + 1], g[j] = -s * g[j], c * g[j]
                    y = [0.0] * (j + 1)
                    for i in range(j, -1, -1):
                        y[i] = (g[i] - sum(h[k][i] * y[k] for k in range(i + 1, j + 1))) / h[i][i]
                    candidate = array("d", base)
                    for value, vector in zip(y, zs):
                        ops.axpy(candidate, vector, value)
                    # Verify the exact representation returned to the distributed solver,
                    # including column-scale rounding, in the original system.
                    blocks = ops.solution_blocks(candidate, templates, prepared.permutation, prepared.column_scales)
                    _, candidate_errors = check_solution([(b, {}) for b in blocks], prepared)
                    rel = candidate_errors["relative_residual"]
                    accepted = math.isfinite(rel) and rel < best_rel
                    if accepted:
                        best_rel, best_blocks = rel, blocks
                    trace({"event": "gmres_ir_residual", "gmres_ir_steps_used": used,
                           "relative_residual": rel, "accepted": accepted})
                    stop = best_rel <= limit or norm == 0
            if comm.bcast(stop, root=0):
                break
        trace({"event": "gmres_ir_complete", "gmres_ir_steps_used": used})
        return comm.scatter(best_blocks if rank == 0 else None, root=0), used

    step.gmres = gmres
    return step


def check_solution(outputs, prepared):
    actual = original_solution((blocks for blocks, _ in outputs), prepared.permutation,
                               prepared.column_scales, prepared.entries)
    return actual, residual(len(actual), prepared.entries, prepared.rhs, prepared.expected, actual)


def execution_metrics(args, ranks):
    from .kernels import LEVEL_COUNTERS
    metrics = {key: sum(rank.get(key, 0) for rank in ranks) for key in LEVEL_COUNTERS}
    for key in ("schur_segments_sent", "schur_early_segments_sent"):
        metrics[key] = sum(rank.get(key, 0) for rank in ranks)
    metrics["comm_first_segment_lead_s"] = max((r.get("comm_first_segment_lead_s", 0.) for r in ranks), default=0.)
    for key in ("level_load_imbalance_max", "blas_threads_factor_effective",
                "blas_threads_solve_effective", "omp_threads_observed"):
        metrics[key] = max((rank[key] for rank in ranks), default=0)
    metrics.update(level_schedule=getattr(args, "level_schedule", "guided"),
                   blas_threads_requested=args.blas_threads, omp_threads_requested=args.threads)
    return metrics


def configuration_metrics(args, persistent=False):
    return {
        "profile": getattr(args, "profile", "default"),
        "comm_overlap": getattr(args, "comm_overlap", "off"),
        "comm_chunks": getattr(args, "comm_chunks", 4),
        "comm_chunk_min_bytes": getattr(args, "comm_chunk_min_bytes", 1048576),
        "metis_tuning": MetisTuning.from_args(args).nondefaults(),
        "owner_policy": getattr(args, "owner_policy", "legacy"),
        "mpi_depth": getattr(args, "mpi_depth", args.depth),
        "intra_depth": getattr(args, "intra_depth", 0),
        "effective_depth": getattr(args, "effective_depth", args.depth),
        "intra_schedule": getattr(args, "intra_schedule", "serial"),
        "intra_phases": list(getattr(args, "intra_phases", ())),
        "intra_hybrid_threads": getattr(args, "intra_hybrid_threads", False),
        "precompute_updates": getattr(args, "precompute_updates", True),
        "persistent": bool(persistent),
        "pivot_tol": getattr(args, "pivot_tol", 1e-3),
        "pivot_retries": getattr(args, "pivot_retries", 0),
    }


def summarize(outputs, prepared, args, samples=None, checked=None):
    result = prepared.metrics
    result["flat_bbd"] = bool(args.flat_bbd)
    result.update(configuration_metrics(args, getattr(args, "used_persistent", False)))
    rank_stats = [stats for _, stats in outputs]
    result.update(execution_metrics(args, rank_stats))
    result["kernel"] = rank_stats[0]["kernel"]
    if any(stats["kernel"] != result["kernel"] for stats in rank_stats):
        raise RuntimeError("ranks are running different numerical kernels")
    actual, errors = check_solution(outputs, prepared) if checked is None else checked
    result.update(errors)
    result["solution_sha256"] = hashlib.sha256(actual if isinstance(actual, array) else array("d", actual)).hexdigest()
    if args.solution:
        args.solution.write_text("".join(f"{value:.17g}\n" for value in actual), encoding="ascii")
    local_max = ("factor_local_s", "factor_assembly_s", "factor_pack_s", "factor_post_recv_s",
                 "factor_send_s", "factor_wait_s", "solve_comm_s", "root_s", "factor_wall_s", "solve_wall_s")
    if samples is None:
        samples = [rank_stats]
    result.update({key: median(max(rank[key] for rank in sample) for sample in samples)
                   for key in (*local_max, "plan_packing_s")})
    if "session_plan_packing_s" in result:
        result["plan_packing_s"] = result.pop("session_plan_packing_s")
    result["numeric_samples"] = len(samples)
    result["gmres_ir_steps_used"] = max(rank.get("gmres_ir_steps_used", 0) for rank in rank_stats)
    result["refinements"] = max(rank["refinements"] for rank in rank_stats)
    result["column_recoveries"] = max(sum(rank["column_recoveries"] for rank in sample) for sample in samples)
    result["perturbed_pivots"] = max(sum(rank.get("perturbed_pivots", 0) for rank in sample) for sample in samples)
    result["reclaimed_max_threads"] = max(rank.get("reclaimed_max_threads", args.threads) for rank in rank_stats)
    result["preprocess_s"] += result["plan_packing_s"]
    summed = ("factor_nnz", "supernodes", "schur_bytes_sent")
    result.update({key: sum(rank[key] for rank in rank_stats) for key in summed})
    result["fill_ratio"] = result["factor_nnz"] / result["nnz"] if result["nnz"] else None
    result["passed"] = result["relative_residual"] <= args.residual_limit
    if args.audit:
        result["solution_original_order"] = list(actual)
    if args.log_dir:
        (args.log_dir / "summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result["passed"] else 1
