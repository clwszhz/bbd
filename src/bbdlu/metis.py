"""Serial METIS and AMD adapters for one induced circuit subgraph."""

from array import array
import ctypes as ct
from dataclasses import dataclass, asdict
from ctypes.util import find_library
import time

from .csc import CsrGraph, graph_extractor, separator_check, separator_grouper, view


@dataclass(frozen=True)
class MetisTuning:
    """Independent coarse separator and leaf NodeND options; None preserves METIS defaults."""
    metis_ufactor: int | None = None
    metis_nseps: int | None = None
    metis_ncuts: int | None = None
    metis_niter: int | None = None
    metis_ctype: str | None = None
    metis_rtype: str | None = None
    metis_iptype: str | None = None
    metis_no2hop: int | None = None
    nd_ufactor: int | None = None
    nd_nseps: int | None = None
    nd_ctype: str | None = None
    nd_rtype: str | None = None
    nd_compress: int | None = None
    nd_ccorder: int | None = None
    nd_pfactor: int | None = None

    @classmethod
    def from_args(cls, args):
        return cls(**{name: getattr(args, name, None) for name in cls.__dataclass_fields__})

    def nondefaults(self):
        return {name: value for name, value in asdict(self).items() if value is not None}

    def apply(self, options, kind):
        if kind not in ("edge", "vertex", "nd", "kway"):
            raise ValueError(f"unknown METIS operation: {kind}")
        enums = {"shem": 1, "rm": 0, "sep1sided": 3, "sep2sided": 2, "edge": 2, "node": 3}
        indices = {
            "metis_ufactor": 18, "metis_nseps": 17, "metis_ncuts": 8, "metis_niter": 7,
            "metis_ctype": 2, "metis_rtype": 4, "metis_iptype": 3, "metis_no2hop": 10,
            "nd_ufactor": 18, "nd_nseps": 17, "nd_ctype": 2, "nd_rtype": 4,
            "nd_compress": 14, "nd_ccorder": 15, "nd_pfactor": 16,
        }
        for name, index in indices.items():
            if name.startswith("nd_") != (kind == "nd"):
                continue
            if name == "metis_nseps" and kind != "vertex":
                continue
            if name == "metis_ncuts" and kind not in ("edge", "kway"):
                continue
            if name in ("metis_rtype", "metis_iptype") and kind != "vertex":
                continue
            value = getattr(self, name)
            if value is not None:
                options[index] = enums[value] if isinstance(value, str) else value


class Metis:
    """The usual METIS 5 ABI is 32-bit idx_t and 32-bit real_t."""

    def __init__(self, library, idx_width, real_width, amd_library=None, separator_method="edge-cover", tuning=None):
        name = library or find_library("metis")
        if not name:
            raise RuntimeError("METIS 5 not found; install libmetis or supply --metis-lib")
        self.lib = ct.CDLL(name)
        self.idx = {32: ct.c_int32, 64: ct.c_int64}[idx_width]
        self.separator_method = separator_method
        self.tuning = tuning or MetisTuning()
        self.subgraph_source = None
        self.subgraph_mapping = None
        real = {32: ct.c_float, 64: ct.c_double}[real_width]
        index_arg, real_arg = ct.POINTER(self.idx), ct.POINTER(real)
        self.lib.METIS_SetDefaultOptions.argtypes = [index_arg]
        self.lib.METIS_PartGraphRecursive.argtypes = (
            [index_arg] * 8 + [real_arg] * 2 + [index_arg] * 3
        )
        self.lib.METIS_PartGraphKway.argtypes = self.lib.METIS_PartGraphRecursive.argtypes
        self.lib.METIS_NodeND.argtypes = [index_arg] * 7
        self.lib.METIS_ComputeVertexSeparator.argtypes = [index_arg] * 7
        for function in (self.lib.METIS_SetDefaultOptions, self.lib.METIS_PartGraphRecursive,
                         self.lib.METIS_PartGraphKway,
                         self.lib.METIS_NodeND, self.lib.METIS_ComputeVertexSeparator):
            function.restype = ct.c_int
        self.amd_order = None
        if amd_library:
            amd = ct.CDLL(amd_library)
            self.amd_order = amd.amd_order if idx_width == 32 else amd.amd_l_order
            self.amd_order.argtypes = [self.idx, index_arg, index_arg, index_arg,
                                       ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
            self.amd_order.restype = ct.c_int

    def csr(self, vertices, graph):
        if isinstance(graph, CsrGraph) and ct.sizeof(self.idx) == 4:
            if graph is not self.subgraph_source:
                self.subgraph_source = graph
                self.subgraph_mapping = (view(array("i", [-1]) * len(graph), ct.c_int)
                                         if graph_extractor(graph.library, True) is not None else None)
            if self.subgraph_mapping is not None or len(vertices) >= 1024:
                offset, adjacency = graph.induced(vertices, self.subgraph_mapping)
                return self.idx(len(vertices)), offset, adjacency
        local = {vertex: index for index, vertex in enumerate(vertices)}
        adjacency = []
        starts = [0]
        for vertex in vertices:
            adjacency.extend(sorted(local[other] for other in graph[vertex] if other in local))
            starts.append(len(adjacency))
        if len(adjacency) >= 2 ** (ct.sizeof(self.idx) * 8 - 1):
            raise ValueError("METIS CSR exceeds configured idx_t")
        return (self.idx(len(vertices)), (self.idx * len(starts))(*starts),
                (self.idx * len(adjacency))(*adjacency))

    def options(self, seed, kind="edge"):
        options = (self.idx * 40)()
        if self.lib.METIS_SetDefaultOptions(options) != 1:
            raise RuntimeError("METIS_SetDefaultOptions failed")
        # METIS 5 metis.h: METIS_OPTION_SEED = 9, METIS_OPTION_NUMBERING = 19.
        # (Index 8 is METIS_OPTION_NCUTS.)
        options[9] = seed
        options[19] = 0
        self.tuning.apply(options, kind)
        return options

    def cut(self, vertices, graph, seed):
        n, offset, adjacency = self.csr(vertices, graph)
        parts = (self.idx * len(vertices))()
        cut_size = self.idx()
        options = self.options(seed, "edge")
        started = time.perf_counter_ns()
        status = self.lib.METIS_PartGraphRecursive(
            ct.byref(n), ct.byref(self.idx(1)), offset, adjacency, None, None, None,
            ct.byref(self.idx(2)), None, None, options, ct.byref(cut_size), parts
        )
        finished = time.perf_counter_ns()
        if status != 1:
            raise RuntimeError(f"METIS_PartGraphRecursive status={status}")
        if any(part not in (0, 1) for part in parts):
            raise RuntimeError("invalid METIS partition labels or METIS ABI")
        return {vertex: part for vertex, part in zip(vertices, parts)}, cut_size.value, started, finished

    def nd(self, vertices, graph, seed):
        n, offset, adjacency = self.csr(vertices, graph)
        perm = (self.idx * len(vertices))()
        inverse = (self.idx * len(vertices))()
        status = self.lib.METIS_NodeND(
            ct.byref(n), offset, adjacency, None, self.options(seed, "nd"), perm, inverse
        )
        if status != 1:
            raise RuntimeError(f"METIS_NodeND status={status}")
        if set(perm) != set(range(len(vertices))) or any(inverse[p] != i for i, p in enumerate(perm)):
            raise RuntimeError("invalid METIS_NodeND permutation or METIS ABI")
        return tuple(vertices[index] for index in perm)

    def kway(self, vertices, graph, seed, k):
        """Partition once, retaining compact local labels and CSR for the global cover."""
        if not 2 <= k <= len(vertices):
            raise ValueError("METIS k-way partition count must be between 2 and the vertex count")
        n, offsets, adjacency = self.csr(vertices, graph)
        parts = (self.idx * len(vertices))()
        cut_size = self.idx()
        options = self.options(seed, "kway")
        started = time.perf_counter_ns()
        status = self.lib.METIS_PartGraphKway(
            ct.byref(n), ct.byref(self.idx(1)), offsets, adjacency, None, None, None,
            ct.byref(self.idx(k)), None, None, options, ct.byref(cut_size), parts)
        ended = time.perf_counter_ns()
        if status != 1:
            raise RuntimeError(f"METIS_PartGraphKway status={status}")
        # The cover validates labels in C on compact graphs, or in the Python fallback.
        return parts, (offsets, adjacency), cut_size.value, started, ended

    def vertex_separator(self, vertices, graph, seed, kind="vertex"):
        n, offset, adjacency = self.csr(vertices, graph)
        parts = (self.idx * len(vertices))()
        count = self.idx()
        options = self.options(seed, kind)
        started = time.perf_counter_ns()
        status = self.lib.METIS_ComputeVertexSeparator(ct.byref(n), offset, adjacency, None,
                                                      options, ct.byref(count), parts)
        ended = time.perf_counter_ns()
        if status != 1:
            raise RuntimeError(f"METIS_ComputeVertexSeparator status={status}")
        if (isinstance(graph, CsrGraph) and ct.sizeof(self.idx) == 4 and isinstance(vertices, array)
                and vertices.typecode == "i" and separator_grouper(graph.library) is not None):
            return graph.groups(vertices, offset, adjacency, parts, count.value), started, ended
        check = (separator_check(graph.library) if isinstance(graph, CsrGraph) and ct.sizeof(self.idx) == 4
                 else None)
        if check is not None and not check(n.value, offset, adjacency, parts, count.value):
            raise RuntimeError("METIS vertex separator does not disconnect the two interiors")
        groups = [[], [], []]
        for vertex, group in zip(vertices, parts):
            if check is None and group not in (0, 1, 2):
                raise RuntimeError("invalid METIS vertex separator label")
            groups[group].append(vertex)
        if check is None:
            right = set(groups[1])
            if len(groups[2]) != count.value or any(graph[v] & right for v in groups[0]):
                raise RuntimeError("METIS vertex separator does not disconnect the two interiors")
        return tuple(map(tuple, groups)), started, ended

    def amd(self, vertices, graph):
        n, offset, adjacency = self.csr(vertices, graph)
        perm = (self.idx * len(vertices))()
        status = self.amd_order(n, offset, adjacency, perm, None, None)
        if status not in (0, 1) or set(perm) != set(range(len(vertices))):
            raise RuntimeError(f"invalid AMD permutation, status={status}")
        return tuple(vertices[index] for index in perm)

    def local_nd(self, vertices, graph, seed, levels, amd_max, min_size):
        compact = isinstance(vertices, array)
        ordered = array("i") if compact else []
        counts = {"splits": 0, "amd_leaves": 0, "metis_leaves": 0}

        def visit(block, depth):
            if len(block) < min_size:
                ordered.extend(block)
                return
            if self.amd_order and len(block) <= amd_max:
                ordered.extend(self.amd(block, graph))
                counts["amd_leaves"] += 1
                return
            if depth and len(block) >= 2:
                (left, right, boundary), _, _ = self.vertex_separator(block, graph, seed, kind="nd")
                if left and right:
                    counts["splits"] += 1
                    for child in (left, right, boundary):
                        if child:
                            visit(child, depth - 1)
                    return
            ordered.extend(self.nd(block, graph, seed))
            counts["metis_leaves"] += 1

        visit(vertices, levels)
        return (ordered if compact else tuple(ordered)), counts
