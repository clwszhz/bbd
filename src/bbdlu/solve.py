"""Forward and backward triangular sweeps over rank-owned factors."""

from array import array
import itertools

from .intra import enabled as intra_enabled, execute as execute_intra

from .workspace import add, gather, zeros


def apply_forward(plan, factors, vector):
    start, stop = plan.node.start, plan.node.stop
    external = {i: stop - start + j for j, i in enumerate(plan.forward_ids)}
    for task, diag, left, _ in factors:
        width = len(task.pivots)
        first = task.pivots[0] - start
        for i in range(width):
            for j in range(i):
                vector[first + i] -= diag[i * width + j] * vector[first + j]
        for i, index in enumerate(task.rows):
            location = index - start if index < stop else external[index]
            for j in range(width):
                vector[location] -= left[i * width + j] * vector[first + j]


def apply_backward(plan, factors, vector):
    start, stop = plan.node.start, plan.node.stop
    external = {i: stop - start + j for j, i in enumerate(plan.backward_ids)}
    for task, diag, _, right in reversed(factors):
        width, cols = len(task.pivots), len(task.cols)
        first = task.pivots[0] - start
        for j, index in enumerate(task.cols):
            value = vector[index - start if index < stop else external[index]]
            for i in range(width):
                vector[first + i] -= right[i * cols + j] * value
        for i in reversed(range(width)):
            for j in range(i + 1, width):
                vector[first + i] -= diag[i * width + j] * vector[first + j]
            vector[first + i] /= diag[i * width + i]


def triangular_sweep(rank, plans, factors, kernel, native, exchange, *, rhs=None, keep_factors=False, session=None):
    if session is not None and intra_enabled(session.args, "solve"):
        return parallel_sweep(rank, plans, factors, kernel, native, exchange, rhs, keep_factors, session)
    forward_cache = {}
    vec_add = kernel.vector_add_indexed if native is not None else None
    vec_gather = kernel.vector_gather_indexed if native is not None else None

    for index, plan in enumerate(plans):
        node = plan.node
        owned = node.stop - node.start
        b = plan.rhs if rhs is None else rhs[index]
        values = array("d", b)
        if plan.forward_ids:
            values.extend(zeros(len(plan.forward_ids)))
        prepared = native[node.id] if native is not None else None
        val_view = kernel.active_view(values) if (vec_add or vec_gather) else None
        for edge_idx, edge in enumerate(plan.incoming):
            incoming = exchange(
                "forward", False, edge.peer, edge.owner, edge.owner, rank, len(edge.forward_slots)
            )
            if vec_add is not None and edge.forward_slots:
                vec_add(len(edge.forward_slots), val_view, prepared.forward_in_slots[edge_idx],
                        kernel.active_view(incoming))
            else:
                add(values, edge.forward_slots, incoming)
        if native is None:
            apply_forward(plan, factors[node.id], values)
        else:
            kernel.forward_prepared_node(prepared, factors[node.id], values)
        forward_cache[node.id] = values[:owned]
        if plan.parent_owner >= 0:
            if vec_gather is not None and plan.forward_out:
                outgoing = zeros(len(plan.forward_out))
                vec_gather(len(plan.forward_out), val_view, prepared.forward_out_slots,
                           kernel.active_view(outgoing))
            else:
                outgoing = gather(values, plan.forward_out)
            exchange("forward", True, node.id, plan.parent_owner, rank, plan.parent_owner, outgoing)

    solution = []
    for plan in reversed(plans):
        node = plan.node
        values = forward_cache.pop(node.id)
        if plan.parent_owner >= 0:
            values.extend(exchange("backward", False, node.id, plan.parent_owner,
                                   plan.parent_owner, rank, len(plan.backward_ids)))
        factor = factors[node.id] if keep_factors else factors.pop(node.id)
        prepared = native[node.id] if native is not None else None
        if native is None:
            apply_backward(plan, factor, values)
        else:
            tasks, panel, _ = factor
            kernel.node_backward(len(tasks), tasks, prepared.indices, panel, kernel.active_view(values))
        val_view = kernel.active_view(values) if vec_gather is not None else None
        for edge_idx in range(len(plan.incoming) - 1, -1, -1):
            edge = plan.incoming[edge_idx]
            if vec_gather is not None and edge.backward_slots:
                payload = zeros(len(edge.backward_slots))
                vec_gather(len(edge.backward_slots), val_view, prepared.backward_out_slots[edge_idx],
                           kernel.active_view(payload))
            else:
                payload = gather(values, edge.backward_slots)
            exchange("backward", True, edge.peer, edge.owner, rank, edge.owner, payload)
        solution.append((node.start, values[:node.stop - node.start]))
    return solution


def parallel_sweep(rank, plans, factors, kernel, native, exchange, rhs, keep_factors, session):
    """Parallel compute with main-thread MPI, handoffs and deterministic output order."""
    by_id = {p.node.id: p for p in plans}
    indices = {p.node.id: i for i, p in enumerate(plans)}
    forward_cache, solutions_by_id = {}, {}
    dependencies = {nid: {e.peer for e in p.incoming if e.owner == rank} for nid, p in by_id.items()}
    pure = set()
    for p in plans:
        if all(e.owner == rank and e.peer in pure for e in p.incoming):
            pure.add(p.node.id)

    def prepare_forward(nid, threads):
        p = by_id[nid]
        return [exchange("forward", False, e.peer, e.owner, e.owner, rank, len(e.forward_slots))
                for e in p.incoming]

    def forward(nid, incoming, lane, threads):
        p, prepared = by_id[nid], native[nid]
        owned = p.node.stop - p.node.start
        values = array("d", p.rhs if rhs is None else rhs[indices[nid]])
        values.extend(zeros(len(p.forward_ids)))
        active = kernel.active_view(values)
        for i, (edge, message) in enumerate(zip(p.incoming, incoming)):
            if kernel.vector_add_indexed is not None and edge.forward_slots:
                kernel.vector_add_indexed(len(edge.forward_slots), active, prepared.forward_in_slots[i],
                                          kernel.active_view(message))
            else:
                add(values, edge.forward_slots, message)
        kernel.forward_prepared_node(prepared, factors[nid], values)
        outgoing = zeros(len(p.forward_out))
        if kernel.vector_gather_indexed is not None:
            kernel.vector_gather_indexed(len(outgoing), active, prepared.forward_out_slots,
                                         kernel.active_view(outgoing))
        else:
            outgoing = gather(values, p.forward_out)
        return values[:owned], outgoing

    def publish_forward(nid, result):
        cached, outgoing = result
        forward_cache[nid] = cached
        p = by_id[nid]
        if p.parent_owner >= 0:
            exchange("forward", True, nid, p.parent_owner, rank, p.parent_owner, outgoing)

    args = session.args
    execute_intra(by_id, dependencies, prepare_forward, forward, publish_forward,
                  session.pool, args.threads, args.intra_schedule, eligible=pure)
    dependencies = {nid: ({p.node.parent} if p.node.parent in by_id else set())
                    for nid, p in by_id.items()}

    def prepare_backward(nid, threads):
        p = by_id[nid]
        values = forward_cache.pop(nid)
        if p.parent_owner >= 0:
            values.extend(exchange("backward", False, nid, p.parent_owner,
                                   p.parent_owner, rank, len(p.backward_ids)))
        return values

    def backward(nid, values, lane, threads):
        p, prepared = by_id[nid], native[nid]
        tasks, panel, _ = factors[nid]
        kernel.node_backward(len(tasks), tasks, prepared.indices, panel, kernel.active_view(values))
        active = kernel.active_view(values)
        payloads = []
        for i, edge in enumerate(p.incoming):
            payload = zeros(len(edge.backward_slots))
            if kernel.vector_gather_indexed is not None:
                kernel.vector_gather_indexed(len(payload), active, prepared.backward_out_slots[i],
                                             kernel.active_view(payload))
            else:
                payload = gather(values, edge.backward_slots)
            payloads.append(payload)
        return values[:p.node.stop - p.node.start], payloads

    def publish_backward(nid, result):
        values, payloads = result
        p = by_id[nid]
        solutions_by_id[nid] = (p.node.start, values)
        if not keep_factors:
            factors.pop(nid)
        for edge, payload in reversed(list(zip(p.incoming, payloads))):
            exchange("backward", True, edge.peer, edge.owner, rank, edge.owner, payload)

    execute_intra(by_id, dependencies, prepare_backward, backward, publish_backward,
                  session.pool, args.threads, args.intra_schedule, eligible=pure)
    return [solutions_by_id[p.node.id] for p in reversed(plans)]
