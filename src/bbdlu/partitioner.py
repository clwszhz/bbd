"""Pluggable graph partitioner interface for BBD separators and local ND ordering."""

from abc import ABC, abstractmethod
import time

from .csc import CsrGraph, separator_grouper
from .metis import Metis
from .separator import bfs, flat_separator, separator


class Partitioner(ABC):
    """Abstract interface for serial or distributed BBD graph partitioners.

    Concrete implementations (e.g., MetisPartitioner, BfsPartitioner, or future
    ParMetisPartitioner / MtMetisPartitioner) provide vertex-separator bisection
    and local fill-reducing ordering for a subgraph induced by `vertices`.
    """

    name: str = "abstract"

    @abstractmethod
    def bisect_separator(self, vertices, graph, seed, min_child):
        """Return ((left, right, sep), crossing, components, method_name, cut_start_ns, cut_stop_ns)."""

    @abstractmethod
    def order_local(self, block, graph, seed, local_nd_depth, amd_max, local_nd_min):
        """Return (ordered_block, ordering_name, counts_or_None)."""

    def supports_compact(self, graph, flat=False):
        return False

    def flat_separator(self, vertices, graph, seed, k):
        raise ValueError(f"flat k-way partitioning is unsupported by {self.name}")


class MetisPartitioner(Partitioner):
    name = "metis"

    def __init__(self, metis_options):
        self.metis_options = metis_options
        self.metis = Metis(*metis_options)

    def supports_compact(self, graph, flat=False):
        return (isinstance(graph, CsrGraph)
                and self.metis_options[1] == 32
                and (flat or (self.metis_options[4] == "metis-vertex"
                              and separator_grouper(graph.library) is not None)))

    def flat_separator(self, vertices, graph, seed, k):
        parts, csr, cut, started, ended = self.metis.kway(vertices, graph, seed, k)
        interiors, selected, cut = flat_separator(vertices, parts, graph, k, csr, cut)
        return interiors, selected, cut, started, ended

    def bisect_separator(self, vertices, graph, seed, min_child):
        metis = self.metis
        use_vertex_separator = metis.separator_method == "metis-vertex"
        if use_vertex_separator:
            (left, right, selected), cut_start, cut_stop = metis.vertex_separator(vertices, graph, seed)
            crossing, components = [], 0
            if min(len(left), len(right)) < min_child:
                # Disconnected or degenerate graphs may fail vertex separator balance;
                # fall back to BFS edge-cover which cleanly splits disconnected components.
                order = bfs(vertices, graph)
                parts = {vertex: int(i >= len(order) // 2) for i, vertex in enumerate(order)}
                (b_left, b_right, b_sep), b_cross, b_comp = separator(vertices, parts, graph, min_child)
                if min(len(b_left), len(b_right)) >= min_child:
                    from array import array as _array
                    if isinstance(vertices, _array):
                        b_left = _array("i", b_left)
                        b_right = _array("i", b_right)
                        b_sep = _array("i", b_sep)
                    return (b_left, b_right, b_sep), b_cross, b_comp, "edge-cover", cut_start, cut_stop
            return (left, right, selected), crossing, components, "metis-vertex", cut_start, cut_stop

        parts, cut_count, cut_start, cut_stop = metis.cut(vertices, graph, seed)
        (left, right, selected), crossing, components = separator(vertices, parts, graph, min_child)
        if cut_count is not None and cut_count != len(crossing):
            raise RuntimeError("enumerated edge cut disagrees with METIS")
        method = "edge-cover"
        if min(len(left), len(right)) < min_child:
            candidate, fallback_start, fallback_stop = metis.vertex_separator(vertices, graph, seed)
            if min(map(len, candidate[:2])) >= min_child:
                left, right, selected = candidate
                cut_start, cut_stop = fallback_start, fallback_stop
                crossing, components = [], 0
                method = "metis-vertex"
        return (left, right, selected), crossing, components, method, cut_start, cut_stop

    def order_local(self, block, graph, seed, local_nd_depth, amd_max, local_nd_min):
        if len(block) < local_nd_min:
            return block, "natural", None
        metis = self.metis
        if metis.amd_order and len(block) <= amd_max:
            return metis.amd(block, graph), "amd", None
        if local_nd_depth:
            ordered, counts = metis.local_nd(block, graph, seed, local_nd_depth, amd_max, local_nd_min)
            return ordered, "recursive_nd", counts
        return metis.nd(block, graph, seed), "nd", None


class BfsPartitioner(Partitioner):
    name = "bfs"

    def flat_separator(self, vertices, graph, seed, k):
        started = time.perf_counter_ns()
        order = bfs(vertices, graph)
        labels = {v: i * k // len(order) for i, v in enumerate(order)}
        parts = [labels[v] for v in vertices]
        ended = time.perf_counter_ns()
        interiors, selected, cut = flat_separator(vertices, parts, graph, k)
        return interiors, selected, cut, started, ended

    def bisect_separator(self, vertices, graph, seed, min_child):
        cut_start = time.perf_counter_ns()
        order = bfs(vertices, graph)
        parts = {vertex: int(i >= len(order) // 2) for i, vertex in enumerate(order)}
        cut_stop = time.perf_counter_ns()
        (left, right, selected), crossing, components = separator(vertices, parts, graph, min_child)
        return (left, right, selected), crossing, components, "edge-cover", cut_start, cut_stop

    def order_local(self, block, graph, seed, local_nd_depth, amd_max, local_nd_min):
        if len(block) < local_nd_min:
            return block, "natural", None
        return bfs(block, graph, reverse=True), "rcm", None


def make_partitioner(metis_options):
    if metis_options is not None:
        return MetisPartitioner(metis_options)
    return BfsPartitioner()
