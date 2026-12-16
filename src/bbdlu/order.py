"""Nested or flat BBD partitioning, hub peeling, elimination order, and MPI ownership."""

from array import array
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import itertools
import math
import multiprocessing as mp
import os
from tempfile import NamedTemporaryFile
import time

from .csc import CsrGraph, WorkerGraph
from .metis import Metis  # Re-exported for compatibility.
from .partitioner import make_partitioner


@dataclass
class Node:
    id: int
    depth: int
    vertices: tuple
    block: tuple | array
    children: tuple
    parent: int = 0
    owner: int = -1
    start: int = 0
    stop: int = 0


def elimination_parents(graph, permutation):
    if isinstance(graph, CsrGraph):
        parents = graph.elimination_parents(permutation)
        if parents is not None:
            return parents
    inverse = array("i", [0]) * len(permutation)
    for position, vertex in enumerate(permutation):
        inverse[vertex] = position
    parents = array("i", [-1]) * len(permutation)
    ancestor = array("i", parents)
    for pivot, vertex in enumerate(permutation):
        for neighbor in graph[vertex]:
            earlier = inverse[neighbor]
            while 0 <= earlier < pivot:
                previous = ancestor[earlier]
                ancestor[earlier] = pivot
                if previous < 0:
                    parents[earlier] = pivot
                earlier = previous
    return parents


def _maybe_peel_hubs(vertices, graph, min_child, hub_peel, audit):
    if not hub_peel or audit or not isinstance(graph, CsrGraph) or len(vertices) < 2000:
        return vertices, None
    threshold = max(2000, int(10.0 * math.sqrt(len(vertices))))
    kept, hubs = graph.peel_hubs(vertices, threshold)
    max_hubs = max(64, len(vertices) // 100)
    if 0 < len(hubs) <= max_hubs and len(kept) >= 2 * min_child:
        return kept, hubs
    return vertices, None


def split(task):
    (graph, depth, min_child, local_nd_min, amd_max, local_nd_depth,
     partitioner, seed, audit, hub_peel, defer_leaf_order) = _worker_config
    node_id, level, vertices, parent = task
    started = time.perf_counter_ns()
    event = {"event": "partition", "node": node_id, "depth": level, "n": len(vertices),
             "start_ns": started, "pid": os.getpid(), "method": partitioner.name}
    children = ()
    cut_start = cut_stop = None
    peeled_hubs = None

    if node_id == 1 and level == 0:
        vertices, peeled_hubs = _maybe_peel_hubs(vertices, graph, min_child, hub_peel, audit)
        if peeled_hubs is not None:
            event["hub_peeled"] = len(peeled_hubs)

    if level >= depth:
        block, reason = vertices, "depth_limit"
    elif len(vertices) < 2 * min_child:
        block, reason = vertices, "too_few_vertices"
    else:
        ((left, right, selected), crossing, components,
         sep_method, cut_start, cut_stop) = partitioner.bisect_separator(vertices, graph, seed, min_child)
        if peeled_hubs is not None:
            if isinstance(selected, array):
                selected = array("i", selected)
                selected.extend(peeled_hubs)
            else:
                selected = tuple(selected) + tuple(peeled_hubs)
            peeled_hubs = None
        event.update(left_n=len(left), right_n=len(right), separator_n=len(selected),
                     cut_edges=len(crossing), cut_components=components,
                     separator_method=sep_method)
        if audit:
            event.update(left=left, right=right, separator=selected, cross_edges=crossing)
        if min(len(left), len(right)) < min_child:
            block, reason = vertices, "unusable_interior"
            if event.get("hub_peeled"):
                if isinstance(block, array):
                    block = array("i", block)
                    block.extend(selected[len(selected) - event["hub_peeled"]:])
                else:
                    block = tuple(block) + tuple(selected[len(selected) - event["hub_peeled"]:])
        else:
            block, reason = selected, "split"
            children = ((2 * node_id, level + 1, left, node_id),
                        (2 * node_id + 1, level + 1, right, node_id))

    event.update(end_ns=time.perf_counter_ns(), cut_start_ns=cut_start, cut_end_ns=cut_stop,
                 reason=reason)
    event["local_ordering"] = "natural"
    is_leaf = not children
    if not (defer_leaf_order and is_leaf):
        block, ordering_name, counts = partitioner.order_local(
            block, graph, seed, local_nd_depth, amd_max, local_nd_min)
        event["local_ordering"] = ordering_name
        if counts is not None:
            event["local_nd"] = counts
    else:
        event["local_ordering"] = "deferred"

    # If depth == 0 peeled hubs on a single-node tree, place peeled hubs last in the elimination order.
    if peeled_hubs is not None:
        if isinstance(block, array):
            block = array("i", block)
            block.extend(peeled_hubs)
        else:
            block = tuple(block) + tuple(peeled_hubs)

    return Node(node_id, level, vertices if audit else (), block,
                tuple(child[0] for child in children), parent), children, event


def split_flat_root(vertices, graph, depth, min_child, partitioner, seed, audit,
                    hub_peel, local_nd_min, amd_max, local_nd_depth, defer_leaf_order):
    """One k-way cut and one global cover; children are terminal interior blocks."""
    started = time.perf_counter_ns()
    event = {"event": "partition", "node": 1, "depth": 0, "n": len(vertices),
             "start_ns": started, "pid": os.getpid(), "method": partitioner.name,
             "flat_bbd": True, "target_parts": 2 ** depth,
             "separator_method": "kway-greedy-cover"}
    kept, hubs = _maybe_peel_hubs(vertices, graph, min_child, hub_peel, audit)
    interiors, selected, cut = [], (), 0
    cut_start = cut_stop = None
    if len(kept) >= max(2, 2 * min_child):
        interiors, selected, cut, cut_start, cut_stop = partitioner.flat_separator(
            kept, graph, seed, min(2 ** depth, len(kept)))
    if hubs is not None:
        selected = array("i", selected) if isinstance(vertices, array) else tuple(selected)
        selected += hubs
        event["hub_peeled"] = len(hubs)
    usable = len(interiors) >= 2
    block = selected if usable else vertices
    children = tuple((i + 2, 1, interior, 1) for i, interior in enumerate(interiors)) if usable else ()
    event.update(interior_sizes=[len(block) for block in interiors], separator_n=len(selected),
                 cut_edges=cut, cut_start_ns=cut_start, cut_end_ns=cut_stop,
                 reason="split" if usable else "unusable_interior", children=[job[0] for job in children])
    if audit:
        event.update(interiors=interiors, separator=selected)
    if defer_leaf_order and not children:
        event["local_ordering"] = "deferred"
    else:
        block, name, counts = partitioner.order_local(
            block, graph, seed, local_nd_depth, amd_max, local_nd_min)
        event["local_ordering"] = name
        if counts is not None:
            event["local_nd"] = counts
    event["end_ns"] = time.perf_counter_ns()
    return Node(1, 0, vertices if audit else (), block, tuple(job[0] for job in children)), children, event


def init_partition_worker(graph, depth, min_child, local_nd_min, amd_max, local_nd_depth,
                          metis_options, seed, audit, hub_peel, defer_leaf_order, gate=None):
    global _worker_config
    if isinstance(graph, WorkerGraph):
        graph = graph.open()
    partitioner = make_partitioner(metis_options)
    _worker_config = (graph, depth, min_child, local_nd_min, amd_max, local_nd_depth,
                      partitioner, seed, audit, hub_peel, defer_leaf_order)
    if gate is not None:
        gate.wait(timeout=30)


def make_tree(graph, depth, min_child, local_nd_min, workers, metis_options, seed,
              audit, log, worker_start, amd_max=0, local_nd_depth=0,
              hub_peel=True, defer_leaf_order=False, flat_bbd=False):
    global _worker_config
    partitioner_probe = make_partitioner(metis_options)
    compact = (not audit) and partitioner_probe.supports_compact(graph, flat=flat_bbd and depth > 0)
    nodes = {}
    events = {}
    vertices = array("i", range(len(graph))) if compact else tuple(range(len(graph)))
    layer = [(1, 0, vertices, 0)]
    if flat_bbd and depth > 0:
        root, layer, event = split_flat_root(
            vertices, graph, depth, min_child, partitioner_probe, seed, audit,
            hub_peel, local_nd_min, amd_max, local_nd_depth, defer_leaf_order)
        nodes[1], events[1] = root, event
        log(event)
    del partitioner_probe
    settings = (graph, 1 if flat_bbd and depth else depth, min_child, local_nd_min, amd_max, local_nd_depth,
                metis_options, seed, audit, hub_peel, defer_leaf_order)
    del vertices
    pool = None
    graph_file = None
    try:
        if workers > 1 and depth > 0 and layer and not (flat_bbd and defer_leaf_order):
            context = mp.get_context(worker_start)
            worker_count = min(workers, 2 ** depth)
            if worker_start == "spawn" and isinstance(graph, CsrGraph) and graph.nbytes >= 8 << 20:
                try:
                    graph_file = NamedTemporaryFile(prefix="bbdlu-csr-")
                    settings = (graph.write_worker_graph(graph_file), *settings[1:])
                except OSError:
                    if graph_file is not None:
                        graph_file.close()
                        graph_file = None
            gate = context.Barrier(worker_count) if worker_start == "spawn" else None
            pool = ProcessPoolExecutor(
                max_workers=worker_count, mp_context=context,
                initializer=init_partition_worker, initargs=(*settings, gate),
            )
            if gate is not None:
                list(pool.map(int, range(worker_count)))
            apply = pool.map
        else:
            init_partition_worker(*settings)
            apply = map
        while layer:
            next_layer = []
            for node, child_tasks, event in apply(split, layer):
                event["flat_bbd"] = bool(flat_bbd)
                nodes[node.id] = node
                next_layer.extend(child_tasks)
                events[node.id] = event
                log(event)
            layer = next_layer
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        else:
            _worker_config = None
        if graph_file is not None:
            graph_file.close()

    for node in nodes.values():
        if node.children:
            siblings = [events[child] for child in node.children]
            overlap = min(e["end_ns"] for e in siblings) - max(e["start_ns"] for e in siblings)
            cut_overlap = (min(e["cut_end_ns"] for e in siblings)
                           - max(e["cut_start_ns"] for e in siblings)
                           if all(e["cut_start_ns"] is not None and e["cut_end_ns"] is not None
                                  for e in siblings) else 0)
            log({"event": "sibling_overlap", "node": node.id, "siblings": node.children,
                 "split_overlap_ns": max(overlap, 0), "cut_overlap_ns": max(cut_overlap, 0)})

    def postorder(node_id):
        for child in nodes[node_id].children:
            yield from postorder(child)
        yield nodes[node_id]

    ordered = list(postorder(1))
    if defer_leaf_order:
        return ordered, None
    return finalize_tree_order(ordered, graph, compact)


def finalize_tree_order(ordered, graph, compact):
    if compact:
        permutation = array("i")
        for node in ordered:
            permutation.extend(node.block)
        valid = graph.is_permutation(permutation)
    else:
        permutation = tuple(itertools.chain.from_iterable(node.block for node in ordered))
        valid = len(permutation) == len(graph) and set(permutation) == set(range(len(graph)))
    if not valid:
        raise RuntimeError("BBD permutation does not cover every vertex exactly once")
    for node, start in zip(ordered, itertools.accumulate([0] + [len(x.block) for x in ordered])):
        node.start, node.stop = start, start + len(node.block)
    return ordered, permutation


def assign_owners(nodes, size, owners, log, balance_work=False, allow_idle=False,
                  policy="legacy", counts=None, mpi_depth=None):
    leaves = [node for node in nodes if not node.children]
    if len(leaves) < size and not allow_idle:
        raise ValueError(f"{len(leaves)} usable leaves for {size} ranks; inspect partition reasons")
    if policy == "subtree":
        mpi_depth = size.bit_length() - 1 if mpi_depth is None else mpi_depth
        by_id = {node.id: node for node in nodes}
        if any(node.children and node.children != (2 * node.id, 2 * node.id + 1) for node in nodes):
            raise ValueError("subtree owner policy requires a recursive binary BBD tree")
        frontier = range(1 << mpi_depth, 1 << (mpi_depth + 1))
        if size != 1 << mpi_depth or any(nid not in by_id or by_id[nid].depth != mpi_depth for nid in frontier):
            raise ValueError("subtree owner policy requires a power-of-two rank count and complete coarse frontier")
        for node in nodes:
            if node.depth >= mpi_depth:
                coarse_root = node.id >> (node.depth - mpi_depth)
                node.owner = owners[coarse_root - (1 << mpi_depth)]
            elif node.children:
                node.owner = by_id[node.children[0]].owner
        for level in sorted({node.depth for node in nodes}, reverse=True):
            log({"event": "stage", "depth": level,
                 "active_ranks": sorted({node.owner for node in nodes if node.depth == level})})
        return
    if policy == "etree" and counts is not None:
        weights = [sum(int(c) ** 2 for c in counts[leaf.start:leaf.stop]) for leaf in leaves]
        blocks = min(size, len(leaves))
        if not blocks:
            return
        low, high = max(weights, default=0), sum(weights)
        # Greedy feasibility + integer binary search is exact contiguous min-max.
        while low < high:
            limit = (low + high) // 2
            groups, work = 1, 0
            for weight in weights:
                if work + weight > limit:
                    groups += 1
                    work = 0
                work += weight
            if groups <= blocks:
                high = limit
            else:
                low = limit + 1
        # Split from the right, reserving at least one leaf per earlier rank.
        owner, work = blocks - 1, 0
        for index in range(len(leaves) - 1, -1, -1):
            weight = weights[index]
            if owner > 0 and (work + weight > low or index < owner):
                owner -= 1
                work = 0
            leaves[index].owner = owners[owner]
            work += weight
        by_id = {node.id: node for node in nodes}
        for node in nodes:
            if node.children:
                node.owner = by_id[node.children[0]].owner
        return
    if policy != "legacy":
        balance_work = policy == "vertices" or (policy == "etree" and counts is None)
    if balance_work and len(leaves) > size:
        # Assign contiguous leaf groups balanced by vertex count while keeping subtree locality.
        weights = [len(leaf.block) for leaf in leaves]
        total = sum(weights)
        rank_idx = 0
        acc = 0
        for idx, (leaf, w) in enumerate(zip(leaves, weights)):
            remaining_leaves = len(leaves) - idx
            remaining_ranks = size - rank_idx
            if rank_idx + 1 < size and acc > 0 and (
                remaining_leaves == remaining_ranks - 1
                or acc + w / 2 > total * (rank_idx + 1) / size
            ):
                rank_idx += 1
            leaf.owner = owners[rank_idx]
            acc += w
    else:
        for index, leaf in enumerate(leaves):
            leaf.owner = owners[index if len(leaves) < size else index * size // len(leaves)]
    by_id = {node.id: node for node in nodes}
    for node in nodes:
        if node.children:
            node.owner = by_id[node.children[0]].owner
    for level in sorted({node.depth for node in nodes}, reverse=True):
        active = sorted({node.owner for node in nodes if node.depth == level})
        log({"event": "stage", "depth": level, "active_ranks": active})
