"""Build vertex separators covering binary or flat k-way cuts of undirected graphs."""

from array import array
from collections import deque
import ctypes as ct
import heapq

from .csc import CsrGraph, flat_separator_grouper, view
from .matching import maximum_matching


def flat_separator(vertices, parts, graph, k, csr=None, expected_cut=None):
    """Greedy maximum remaining cut-degree cover; never select both endpoints blindly.

    Ties prefer larger original parts, then larger original vertex IDs. Native CSR
    extraction uses O(n + k) workspace and does not materialize the cut-edge graph.
    The heap fallback also works with old kernel libraries and 64-bit METIS labels.
    """
    if k < 1 or len(parts) != len(vertices):
        raise RuntimeError("flat BBD partition has an invalid part count or missing labels")
    native = (flat_separator_grouper(graph.library)
              if isinstance(graph, CsrGraph) and csr is not None
              and getattr(parts, "_type_", None) is ct.c_int else None)
    if native is not None:
        verts = vertices if isinstance(vertices, array) else array("i", vertices)
        grouped = array("i", [0]) * len(verts)
        boundaries = (ct.c_int * (k + 2))()
        cut = ct.c_longlong()
        status = native(len(verts), *csr, k, parts, view(verts, ct.c_int),
                        view(grouped, ct.c_int), boundaries, ct.byref(cut))
        if status == -1:
            raise MemoryError("unable to extract the flat BBD separator")
        if status:
            raise RuntimeError("flat BBD separator invariants failed (labels or cross-interior edges)")
        groups = [grouped[boundaries[p]:boundaries[p + 1]] for p in range(k + 1)]
        if not isinstance(vertices, array):
            groups = [tuple(group) for group in groups]
        cut_count = cut.value
    else:
        labels = dict(zip(vertices, parts))
        if len(parts) != len(vertices) or len(labels) != len(vertices):
            raise RuntimeError("flat BBD partition has duplicate or missing vertices")
        sizes = [0] * k
        for p in labels.values():
            if not 0 <= p < k:
                raise RuntimeError("invalid flat BBD partition label or METIS ABI")
            sizes[p] += 1
        neighbors = {v: [w for w in graph[v] if w in labels and labels[w] != p]
                     for v, p in labels.items()}
        degree = {v: len(nbs) for v, nbs in neighbors.items()}
        cut_count = sum(degree.values()) // 2
        heap = [(-d, -sizes[labels[v]], -v) for v, d in degree.items() if d]
        heapq.heapify(heap)
        selected = set()
        while heap:
            negative_degree, _, negative_v = heapq.heappop(heap)
            v = -negative_v
            if v in selected or -negative_degree != degree[v]:
                continue
            selected.add(v)
            for w in neighbors[v]:
                if w not in selected:
                    degree[w] -= 1
                    if degree[w]:
                        heapq.heappush(heap, (-degree[w], -sizes[labels[w]], -w))
        groups = [[] for _ in range(k + 1)]
        for v in vertices:
            groups[k if v in selected else labels[v]].append(v)
        if (sum(map(len, groups)) != len(vertices)
                or any(v not in selected and w not in selected
                       for v, nbs in neighbors.items() for w in nbs)):
            raise RuntimeError("flat BBD separator invariants failed")
        groups = [array("i", group) if isinstance(vertices, array) else tuple(group) for group in groups]
    if expected_cut is not None and expected_cut != cut_count:
        raise RuntimeError("enumerated flat edge cut disagrees with METIS")
    return [group for group in groups[:-1] if group], groups[-1], cut_count


def bfs(vertices, graph, reverse=False):
    remaining = set(vertices)
    degree = {vertex: len(graph[vertex] & remaining) for vertex in vertices}
    result = []
    for root in sorted(vertices, key=lambda vertex: (degree[vertex], vertex)):
        if root not in remaining:
            continue
        remain_start = len(result)
        queue = deque([root])
        remaining.remove(root)
        while queue:
            vertex = queue.popleft()
            result.append(vertex)
            next_vertices = sorted(graph[vertex] & remaining, key=lambda v: (degree[v], v))
            remaining.difference_update(next_vertices)
            queue.extend(next_vertices)
        if reverse:
            result[remain_start:] = reversed(result[remain_start:])
    return tuple(result)


def minimum_vertex_cover(crossing):
    adjacent = {}
    for left, right in crossing:
        adjacent.setdefault(left, []).append(right)
    matched, right_owner = maximum_matching(adjacent)
    reachable_left = set(adjacent) - matched.keys()
    reachable_right = set()
    pending = deque(reachable_left)
    while pending:
        left = pending.popleft()
        for right in adjacent[left]:
            if right != matched.get(left) and right not in reachable_right:
                reachable_right.add(right)
                partner = right_owner.get(right)
                if partner is not None and partner not in reachable_left:
                    reachable_left.add(partner)
                    pending.append(partner)
    return (set(adjacent) - reachable_left) | reachable_right


def separator(vertices, part, graph, min_child):
    left = {v for v in vertices if part[v] == 0}
    right = set(vertices) - left
    crossing = [(v, w) for v in sorted(left) for w in sorted(graph[v] & right)]
    neighbors = {}
    for a, b in crossing:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    remaining = set(neighbors)
    components = []
    for root in sorted(neighbors):
        if root not in remaining:
            continue
        stack = [root]
        remaining.remove(root)
        sides = (set(), set())
        while stack:
            vertex = stack.pop()
            sides[part[vertex]].add(vertex)
            for other in neighbors[vertex]:
                if other in remaining:
                    remaining.remove(other)
                    stack.append(other)
        components.append(sides)

    # Each component is connected. Taking either entire side selects exactly one endpoint
    # for every cut edge, including edges that share a vertex.
    removed = [0, 0]
    choices = []
    components.sort(key=lambda sides: (
        -max(map(len, sides)), -min(map(len, sides)), min(sides[0])
    ))
    sizes = [len(left), len(right)]
    for sides in components:
        def cost(side):
            interior = sizes.copy()
            for region in (0, 1):
                interior[region] -= removed[region]
            interior[side] -= len(sides[side])
            return (min(interior) < min_child, len(sides[side]), abs(interior[0] - interior[1]), side)

        choice = min((0, 1), key=cost)
        choices.append(choice)
        removed[choice] += len(sides[choice])

    if any(size - used < min_child for size, used in zip(sizes, removed)):
        capacities = [size - min_child for size in sizes]
        feasible = feasible_sides(components, capacities)
        if feasible is not None:
            choices = feasible
    selected = set().union(*(sides[side] for sides, side in zip(components, choices)))
    if crossing and len(selected) > len(components):
        cover = minimum_vertex_cover(crossing)
        if (len(cover) < len(selected) or min(len(left - selected), len(right - selected)) < min_child
                ) and min(len(left - cover), len(right - cover)) >= min_child:
            selected = cover
    left -= selected
    right -= selected
    if (left | right | selected != set(vertices) or left & right or left & selected or right & selected
            or any(a not in selected and b not in selected for a, b in crossing)
            or any(graph[v] & right for v in left)):
        raise RuntimeError("edge-cut separator invariants failed")
    groups = tuple(tuple(sorted(group)) for group in (left, right, selected))
    return groups, crossing, len(components)



def feasible_sides(components, capacities):
    """Recover a feasible orientation after an unsuccessful greedy attempt."""
    if min(capacities) < 0:
        return None
    frontier = {0: (0, None)}
    for sides in components:
        options = {}
        for left, (right, decisions) in frontier.items():
            costs = ((left + len(sides[0]), right), (left, right + len(sides[1])))
            for side, (new_left, new_right) in enumerate(costs):
                if new_left <= capacities[0] and new_right <= capacities[1]:
                    if new_left not in options or new_right < options[new_left][0]:
                        options[new_left] = new_right, (side, decisions)
        frontier = {}
        minimum_right = capacities[1] + 1
        for left, (right, decisions) in sorted(options.items()):
            if right < minimum_right:
                frontier[left] = right, decisions
                minimum_right = right
        if not frontier:
            return None
    _, (_, decisions) = min(frontier.items(), key=lambda item: (
        item[0] + item[1][0],
        abs((capacities[0] - item[0]) - (capacities[1] - item[1][0])),
        item[0],
    ))
    choices = []
    while decisions is not None:
        side, decisions = decisions
        choices.append(side)
    return list(reversed(choices))
