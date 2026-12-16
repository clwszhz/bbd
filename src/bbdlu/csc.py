"""Compact CSC input, symmetric CSR, C++ MC64/BTF, and fast C vector helpers."""

from array import array
from bisect import bisect_left
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import mmap


IntPtr = ct.POINTER(ct.c_int)
DoublePtr = ct.POINTER(ct.c_double)
KeyPtr = ct.POINTER(ct.c_ulonglong)


def view(values, item):
    return (item * len(values)).from_buffer(values)


class CscView(ct.Structure):
    _fields_ = [("n", ct.c_int), ("nnz", ct.c_int), ("p", IntPtr), ("rows", IntPtr),
                ("values", DoublePtr), ("rhs", DoublePtr)]


class Neighbors:
    def __init__(self, indices, begin, end):
        self.indices = indices
        self.begin = begin
        self.end = end

    def __len__(self):
        return self.end - self.begin

    def __iter__(self):
        return (self.indices[i] for i in range(self.begin, self.end))

    def __contains__(self, vertex):
        at = bisect_left(self.indices, vertex, self.begin, self.end)
        return at < self.end and self.indices[at] == vertex

    def __and__(self, vertices):
        return {vertex for vertex in self if vertex in vertices}


class CsrGraph:
    def __init__(self, offsets, indices, library):
        self.offsets = offsets
        self.indices = indices
        self.library = library

    def __len__(self):
        return len(self.offsets) - 1

    @property
    def nbytes(self):
        return (len(self.offsets) + len(self.indices)) * self.offsets.itemsize

    def write_worker_graph(self, stream):
        stream.write(memoryview(self.offsets).cast("B"))
        stream.write(memoryview(self.indices).cast("B"))
        stream.flush()
        return WorkerGraph(stream.name, len(self.offsets), self.library)

    def __getitem__(self, vertex):
        if not 0 <= vertex < len(self):
            raise IndexError(vertex)
        return Neighbors(self.indices, self.offsets[vertex], self.offsets[vertex + 1])

    def induced(self, vertices, mapping=None, return_arrays=False):
        compact = vertices if isinstance(vertices, array) and vertices.typecode == "i" else array("i", vertices)
        vertex_buffer = view(compact, ct.c_int)
        offsets_view = view(self.offsets, ct.c_int)
        upper_fn = graph_extract_upper(self.library)
        if upper_fn is not None:
            upper = upper_fn(offsets_view, len(compact), vertex_buffer)
        else:
            upper = sum(self.offsets[v + 1] - self.offsets[v] for v in compact)
        offsets = array("i", [0]) * (len(compact) + 1)
        indices = array("i", [0]) * max(upper, 1)
        buffers = (len(self), offsets_view, view(self.indices, ct.c_int),
                   len(compact), vertex_buffer, view(offsets, ct.c_int), view(indices, ct.c_int))
        if mapping is None:
            size = graph_extractor(self.library)(*buffers)
        else:
            size = graph_extractor(self.library, True)(*buffers, mapping)
        if size < 0:
            raise MemoryError("unable to extract the local METIS graph")
        if return_arrays:
            del buffers
            del indices[size:]
            return offsets, indices
        return view(offsets, ct.c_int), view(indices, ct.c_int)

    def peel_hubs(self, vertices, threshold):
        """Partition `vertices` into (kept, hubs) where hubs have degree > threshold."""
        peel = graph_hub_peeler(self.library)
        compact = vertices if isinstance(vertices, array) and vertices.typecode == "i" else array("i", vertices)
        if peel is not None:
            kept = array("i", [0]) * len(compact)
            hubs = array("i", [0]) * len(compact)
            hub_count = ct.c_int(0)
            n_kept = peel(view(self.offsets, ct.c_int), len(compact), view(compact, ct.c_int),
                          int(threshold), view(kept, ct.c_int), view(hubs, ct.c_int), ct.byref(hub_count))
            del kept[n_kept:]
            del hubs[hub_count.value:]
            if isinstance(vertices, array):
                return kept, hubs
            return tuple(kept), tuple(hubs)
        kept_list, hub_list = [], []
        for v in vertices:
            if self.offsets[v + 1] - self.offsets[v] > threshold:
                hub_list.append(v)
            else:
                kept_list.append(v)
        if isinstance(vertices, array):
            return array("i", kept_list), array("i", hub_list)
        return tuple(kept_list), tuple(hub_list)

    def groups(self, vertices, offsets, adjacency, parts, expected):
        gathered = array("i", [0]) * len(vertices)
        boundaries = (ct.c_int * 2)()
        if not separator_grouper(self.library)(len(vertices), offsets, adjacency, parts, expected,
                                               view(vertices, ct.c_int), view(gathered, ct.c_int), boundaries):
            raise RuntimeError("METIS vertex separator does not disconnect the two interiors")
        left, right = boundaries
        return gathered[:left], gathered[left:right], gathered[right:]

    def is_permutation(self, order):
        if len(order) != len(self):
            return False
        validate = ct.CDLL(self.library).bbd_graph_check_order
        validate.argtypes = (ct.c_int, IntPtr)
        validate.restype = ct.c_int
        status = validate(len(self), view(order, ct.c_int))
        if status < 0:
            raise MemoryError("unable to validate the nested BBD permutation")
        return bool(status)

    def elimination_parents(self, permutation):
        compute = getattr(ct.CDLL(self.library), "bbd_graph_elimination_tree", None)
        if compute is None:
            return None
        compute.argtypes = (ct.c_int, IntPtr, IntPtr, IntPtr, IntPtr)
        compute.restype = ct.c_int
        parents = array("i", [-1]) * len(self)
        perm_arr = permutation if isinstance(permutation, array) and permutation.typecode == "i" else array("i", permutation)
        if compute(len(self), view(self.offsets, ct.c_int), view(self.indices, ct.c_int),
                   view(perm_arr, ct.c_int), view(parents, ct.c_int)):
            raise MemoryError("unable to build the undirected elimination tree")
        return parents


    def column_counts(self, permutation, parents):
        compute = getattr(ct.CDLL(self.library), "bbd_graph_column_counts", None)
        if compute is None:
            raise RuntimeError("etree owner policy requires bbd_graph_column_counts")
        if len(permutation) != len(self) or len(parents) != len(self):
            raise ValueError("column count order/tree length mismatch")
        compute.argtypes = (ct.c_int,) + (IntPtr,) * 5
        compute.restype = ct.c_int
        order = array("i", permutation)
        tree = array("i", parents)
        counts = array("i", [0]) * len(self)
        status = compute(len(self), view(self.offsets, ct.c_int), view(self.indices, ct.c_int),
                         view(order, ct.c_int), view(tree, ct.c_int), view(counts, ct.c_int))
        if status:
            raise RuntimeError(f"undirected column counts failed: {status}")
        return counts


@dataclass(frozen=True)
class WorkerGraph:
    path: str
    offset_count: int
    library: str

    def open(self):
        with open(self.path, "rb") as stream:
            payload = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)).cast("i")
        return CsrGraph(payload[:self.offset_count], payload[self.offset_count:], self.library)


@lru_cache(maxsize=2)
def graph_extract_upper(library):
    fn = getattr(ct.CDLL(library), "bbd_graph_extract_upper", None)
    if fn is not None:
        fn.argtypes = (IntPtr, ct.c_int, IntPtr)
        fn.restype = ct.c_longlong
    return fn


@lru_cache(maxsize=2)
def graph_hub_peeler(library):
    fn = getattr(ct.CDLL(library), "bbd_graph_peel_hubs", None)
    if fn is not None:
        fn.argtypes = (IntPtr, ct.c_int, IntPtr, ct.c_int, IntPtr, IntPtr, IntPtr)
        fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=2)
def graph_extractor(library, workspace=False):
    lib = ct.CDLL(library)
    extract = (getattr(lib, "bbd_graph_extract_workspace", None) if workspace else lib.bbd_graph_extract)
    if extract is not None:
        extract.argtypes = (ct.c_int, IntPtr, IntPtr, ct.c_int, IntPtr, IntPtr, IntPtr)
        if workspace:
            extract.argtypes += (IntPtr,)
        extract.restype = ct.c_int
    return extract


@lru_cache(maxsize=2)
def separator_check(library):
    check = getattr(ct.CDLL(library), "bbd_graph_check_separator", None)
    if check is not None:
        check.argtypes = (ct.c_int, IntPtr, IntPtr, IntPtr, ct.c_int)
        check.restype = ct.c_int
    return check


@lru_cache(maxsize=2)
def separator_grouper(library):
    group = getattr(ct.CDLL(library), "bbd_graph_group_separator", None)
    if group is not None:
        group.argtypes = (ct.c_int, IntPtr, IntPtr, IntPtr, ct.c_int, IntPtr, IntPtr, IntPtr)
        group.restype = ct.c_int
    return group


@lru_cache(maxsize=2)
def flat_separator_grouper(library):
    group = getattr(ct.CDLL(library), "bbd_graph_flat_separator", None)
    if group is not None:
        group.argtypes = (ct.c_int, IntPtr, IntPtr, ct.c_int, IntPtr, IntPtr,
                          IntPtr, IntPtr, ct.POINTER(ct.c_longlong))
        group.restype = ct.c_int
    return group


class CapturedMatrix:
    def __init__(self, lib, offsets, rows, values, rhs, already_compacted=False):
        self.lib = lib
        self.offsets = offsets
        self.rows = rows
        self.values = values
        self.order = len(offsets) - 1
        if already_compacted:
            self.nnz = len(rows)
        else:
            self.compact = lib.bbd_csc_compact
            self.compact.argtypes = (ct.c_int, ct.c_int, IntPtr, IntPtr, DoublePtr, DoublePtr)
            self.compact.restype = ct.c_int
            self.nnz = self.compact(self.order, len(rows), view(offsets, ct.c_int), view(rows, ct.c_int),
                                    view(values, ct.c_double), view(rhs, ct.c_double))
            if self.nnz < 0:
                raise ValueError("invalid CSC offsets, indices, values or paired RHS")
            del self.rows[self.nnz:]
            del self.values[self.nnz:]
        self.offset_view = view(self.offsets, ct.c_int)
        self.row_view = view(self.rows, ct.c_int)
        self.value_view = view(self.values, ct.c_double)

    def __len__(self):
        return self.nnz

    def items(self):
        for col in range(self.order):
            for pos in range(self.offsets[col], self.offsets[col + 1]):
                yield (self.rows[pos], col), self.values[pos]

    def get(self, pair, fallback=None):
        row, col = pair
        start, stop = self.offsets[col], self.offsets[col + 1]
        at = bisect_left(self.rows, row, start, stop)
        return self.values[at] if at < stop and self.rows[at] == row else fallback

    def __getitem__(self, pair):
        value = self.get(pair)
        if value is None:
            raise KeyError(pair)
        return value

    def pivot_data(self):
        diagonal, rows, cols = (array("d", [0.0]) * self.order for _ in range(3))
        measure = self.lib.bbd_csc_pivot_data
        measure.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, DoublePtr, DoublePtr, DoublePtr)
        measure.restype = None
        measure(self.order, self.offset_view, self.row_view, self.value_view,
                view(diagonal, ct.c_double), view(rows, ct.c_double), view(cols, ct.c_double))
        return diagonal, rows, cols

    def mc64_match(self, floor, diag_tol=1e-3, force=False):
        """Run C++ Duff-Koster MC64 maximum-product weighted matching + dual scaling."""
        fn = self.lib.bbd_csc_mc64_match
        fn.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, ct.c_double, ct.c_double, ct.c_int,
                       IntPtr, DoublePtr, DoublePtr, IntPtr, IntPtr)
        fn.restype = ct.c_int
        row_for_col = array("i", [0]) * self.order
        row_scale = array("d", [1.0]) * self.order
        col_scale = array("d", [1.0]) * self.order
        moved = ct.c_int(0)
        status = ct.c_int(0)
        rc = fn(self.order, self.offset_view, self.row_view, self.value_view,
                float(floor), float(diag_tol), int(bool(force)),
                view(row_for_col, ct.c_int), view(row_scale, ct.c_double),
                view(col_scale, ct.c_double), ct.byref(moved), ct.byref(status))
        if rc == -2:
            raise ArithmeticError(
                f"structurally singular matrix: matched {moved.value} of {self.order} columns")
        if rc != 0:
            raise ArithmeticError("MC64 weighted matching and dual scaling failed")
        return row_for_col, row_scale, col_scale, moved.value, status.value

    def btf(self, row_for_col=None):
        """Run iterative C++ Tarjan SCC Block Upper Triangular Form on the matched matrix."""
        fn = self.lib.bbd_csc_btf
        fn.argtypes = (ct.c_int, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr)
        fn.restype = ct.c_int
        perm = array("i", [0]) * self.order
        block_ptr = array("i", [0]) * (self.order + 1)
        num_blocks = ct.c_int(0)
        r2c_ptr = None
        if row_for_col is not None:
            compact = (row_for_col if isinstance(row_for_col, array) and row_for_col.typecode == "i"
                       else array("i", row_for_col))
            r2c_ptr = view(compact, ct.c_int)
        if fn(self.order, self.offset_view, self.row_view, r2c_ptr,
              view(perm, ct.c_int), view(block_ptr, ct.c_int), ct.byref(num_blocks)):
            raise RuntimeError("Tarjan BTF decomposition failed")
        nb = num_blocks.value
        del block_ptr[nb + 1:]
        return perm, block_ptr, nb

    def extract_submatrix(self, block_cols, row_for_col=None, row_scales=None, col_scales=None):
        """Extract a matched, scaled CSC submatrix for one BTF diagonal block."""
        bsize = len(block_cols)
        if row_for_col is not None:
            orig_row_to_local = {row_for_col[col]: idx for idx, col in enumerate(block_cols)}
        else:
            orig_row_to_local = {col: idx for idx, col in enumerate(block_cols)}
        sub_p = array("i", [0])
        sub_i = array("i")
        sub_a = array("d")
        offsets, rows, values = self.offsets, self.rows, self.values
        use_scale = row_scales is not None and col_scales is not None
        for col in block_cols:
            cscale = col_scales[col] if use_scale else 1.0
            entries = []
            for pos in range(offsets[col], offsets[col + 1]):
                orig_r = rows[pos]
                loc_r = orig_row_to_local.get(orig_r)
                if loc_r is not None:
                    val = (values[pos] / row_scales[orig_r]) / cscale if use_scale else values[pos]
                    if val != 0.0:
                        entries.append((loc_r, val))
            if len(entries) > 1:
                entries.sort(key=lambda pair: pair[0])
            for loc_r, val in entries:
                sub_i.append(loc_r)
                sub_a.append(val)
            sub_p.append(len(sub_i))
        dummy_rhs = array("d", [0.0]) * bsize
        return CapturedMatrix(self.lib, sub_p, sub_i, sub_a, dummy_rhs, already_compacted=True)

    def btf_solve_small_block(self, block_cols, row_for_col, row_scales, col_scales,
                              rhs_scaled, x_scaled, floor):
        fn = self.lib.bbd_btf_solve_small_block
        fn.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, IntPtr, IntPtr,
                       DoublePtr, DoublePtr, DoublePtr, DoublePtr, ct.c_double)
        fn.restype = ct.c_int
        cols_arr = block_cols if isinstance(block_cols, array) and block_cols.typecode == "i" else array("i", block_cols)
        r2c_ptr = view(row_for_col, ct.c_int) if row_for_col is not None else None
        rscale_ptr = view(row_scales, ct.c_double) if row_scales is not None else None
        cscale_ptr = view(col_scales, ct.c_double) if col_scales is not None else None
        rc = fn(len(cols_arr), self.offset_view, self.row_view, self.value_view,
                view(cols_arr, ct.c_int), r2c_ptr, rscale_ptr, cscale_ptr,
                view(rhs_scaled, ct.c_double), view(x_scaled, ct.c_double), float(floor))
        if rc != 0:
            raise ArithmeticError(f"singular or unstable small BTF block of size {len(cols_arr)}")

    def btf_offdiag_update(self, row_to_global, col_for_global, row_scales, col_scales,
                           src_start, src_stop, x_src, dst_stop, rhs_global):
        fn = self.lib.bbd_btf_offdiag_update
        fn.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, IntPtr, IntPtr,
                       DoublePtr, DoublePtr, ct.c_int, ct.c_int, DoublePtr, ct.c_int, DoublePtr)
        fn.restype = None
        rscale_ptr = view(row_scales, ct.c_double) if row_scales is not None else None
        cscale_ptr = view(col_scales, ct.c_double) if col_scales is not None else None
        fn(self.order, self.offset_view, self.row_view, self.value_view,
           view(row_to_global, ct.c_int), view(col_for_global, ct.c_int),
           rscale_ptr, cscale_ptr, int(src_start), int(src_stop),
           view(x_src, ct.c_double), int(dst_stop), view(rhs_global, ct.c_double))

    def btf_solve_range(self, perm, block_ptr, row_for_col, row_to_global,
                        row_scales, col_scales, k_lo, k_hi, rhs_global, x_global, floor):
        fn = self.lib.bbd_btf_solve_range
        fn.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, IntPtr, IntPtr,
                       IntPtr, IntPtr, DoublePtr, DoublePtr, ct.c_int, ct.c_int,
                       DoublePtr, DoublePtr, ct.c_double)
        fn.restype = ct.c_int
        r2c_ptr = view(row_for_col, ct.c_int) if row_for_col is not None else None
        rscale_ptr = view(row_scales, ct.c_double) if row_scales is not None else None
        cscale_ptr = view(col_scales, ct.c_double) if col_scales is not None else None
        rc = fn(self.order, self.offset_view, self.row_view, self.value_view,
                view(perm, ct.c_int), view(block_ptr, ct.c_int),
                r2c_ptr, view(row_to_global, ct.c_int),
                rscale_ptr, cscale_ptr, int(k_lo), int(k_hi),
                view(rhs_global, ct.c_double), view(x_global, ct.c_double), float(floor))
        if rc != 0:
            raise ArithmeticError("singular or unstable small BTF block in back-substitution")

    def scale_gather(self, src, indices, scales):
        out = array("d", [0.0]) * len(indices)
        fn = getattr(self.lib, "bbd_vector_scale_gather", None)
        if fn is not None:
            fn.argtypes = (ct.c_int, DoublePtr, IntPtr, DoublePtr, DoublePtr)
            fn.restype = None
            src_arr = src if isinstance(src, array) and src.typecode == "d" else array("d", src)
            idx_arr = indices if isinstance(indices, array) and indices.typecode == "i" else array("i", indices)
            sc_ptr = (view(scales, ct.c_double) if scales is not None and isinstance(scales, array)
                      else view(array("d", scales), ct.c_double) if scales is not None else None)
            fn(len(idx_arr), view(src_arr, ct.c_double), view(idx_arr, ct.c_int),
               sc_ptr, view(out, ct.c_double))
            return out
        if scales is None:
            return array("d", (src[i] for i in indices))
        return array("d", (src[i] / scales[i] for i in indices))

    def max_abs(self, values):
        fn = getattr(self.lib, "bbd_vector_max_abs", None)
        if fn is not None and isinstance(values, array) and values.typecode == "d":
            fn.argtypes = (ct.c_int, DoublePtr)
            fn.restype = ct.c_double
            return fn(len(values), view(values, ct.c_double))
        return max(map(abs, values), default=0.0)

    def column_entries(self, col):
        return [(self.rows[i], self.values[i]) for i in range(self.offsets[col], self.offsets[col + 1])]

    @property
    def can_pack_regions(self):
        return hasattr(self.lib, "bbd_pack_region_entries")

    def inverse_order(self, permutation):
        inverse = array("i", [0]) * self.order
        invert = getattr(self.lib, "bbd_inverse_order", None)
        if invert is not None:
            compact = permutation
            if not isinstance(compact, array) or compact.typecode != "i":
                compact = array("i", compact)
            invert.argtypes = (ct.c_int, IntPtr, IntPtr)
            invert.restype = None
            invert(self.order, view(compact, ct.c_int), view(inverse, ct.c_int))
        else:
            for index, original in enumerate(permutation):
                inverse[original] = index
        return inverse

    def solution_in_original_order(self, blocks_by_rank, permutation, column_scales):
        if len(permutation) != self.order or (column_scales is not None and len(column_scales) != self.order):
            raise ArithmeticError("solution order or column scaling has the wrong size")
        solution = array("d", [float("nan")]) * self.order
        out = view(solution, ct.c_double)
        order = view(permutation, ct.c_int)
        scales = (view(column_scales, ct.c_double)
                  if column_scales is not None and isinstance(column_scales, array)
                  else view(array("d", column_scales), ct.c_double) if column_scales is not None else None)
        unpermute = self.lib.bbd_unpermute_solution_block
        unpermute.argtypes = (ct.c_int, ct.c_int, ct.c_int, IntPtr, DoublePtr, DoublePtr, DoublePtr)
        unpermute.restype = ct.c_int
        count = 0
        for blocks in blocks_by_rank:
            for start, block in blocks:
                if unpermute(self.order, start, len(block), order, view(block, ct.c_double), scales, out):
                    raise ArithmeticError("solution block contains duplicate, invalid or non-finite entries")
                count += len(block)
        if count != self.order:
            raise ArithmeticError("solution contains missing entries")
        return solution

    def pack_regions(self, row_order, col_order, region, group_ids, row_scale, col_scale):
        groups = max(group_ids) + 1
        counts = (ct.c_size_t * groups)()
        indices = (self.order, self.offset_view, self.row_view)
        order = tuple(view(values, ct.c_int) for values in (row_order, col_order, region))
        count = self.lib.bbd_count_region_entries
        count.argtypes = (ct.c_int, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, ct.POINTER(ct.c_size_t))
        count.restype = None
        count(*indices, *order, counts)
        out = {group: (array("Q", [0]) * counts[group], array("d", [0.0]) * counts[group])
               for group in group_ids}
        key_buffers = (KeyPtr * groups)()
        value_buffers = (DoublePtr * groups)()
        for group, (keys, values) in out.items():
            key_buffers[group] = view(keys, ct.c_ulonglong)
            value_buffers[group] = view(values, ct.c_double)
        scales = tuple(
            view(values, ct.c_double) if values is not None and isinstance(values, array)
            else view(array("d", values), ct.c_double) if values is not None else None
            for values in (row_scale, col_scale)
        )
        pack = self.lib.bbd_pack_region_entries
        pack.argtypes = (ct.c_int, IntPtr, IntPtr, DoublePtr, IntPtr, IntPtr, IntPtr,
                         DoublePtr, DoublePtr, ct.c_int, ct.POINTER(KeyPtr), ct.POINTER(DoublePtr))
        pack.restype = ct.c_int
        if pack(*indices, self.value_view, *order, *scales, groups, key_buffers, value_buffers):
            raise MemoryError("failed to allocate sparse region packing offsets")
        return out

    def symmetric_graph(self, row_to_pair=None):
        if self.nnz >= 2**30:
            raise MemoryError("symmetric CSC graph exceeds 32-bit METIS inputs")
        offsets = array("i", [0]) * (self.order + 1)
        indices = array("i", [0]) * (2 * self.nnz)
        graph = self.lib.bbd_csc_graph
        rows, mapping = self.row_view, ()
        if row_to_pair is not None:
            matched_graph = getattr(self.lib, "bbd_csc_graph_matched", None)
            if matched_graph is not None:
                graph, mapping = matched_graph, (view(row_to_pair, ct.c_int),)
            else:
                matched_rows = array("i")
                for col in range(self.order):
                    begin, end = self.offsets[col], self.offsets[col + 1]
                    matched_rows.extend(sorted(row_to_pair[self.rows[j]] for j in range(begin, end)))
                rows = view(matched_rows, ct.c_int)
        graph.argtypes = (ct.c_int,) + (IntPtr,) * (4 + len(mapping))
        graph.restype = ct.c_int
        size = graph(self.order, self.offset_view, rows, *mapping, view(offsets, ct.c_int), view(indices, ct.c_int))
        if size < 0:
            raise MemoryError("unable to build symmetric circuit graph")
        del indices[size:]
        return CsrGraph(offsets, indices, self.lib._name)

    def residual(self, rhs, solution):
        b = rhs if isinstance(rhs, array) else array("d", rhs)
        x = solution if isinstance(solution, array) else array("d", solution)
        matrix = CscView(self.order, self.nnz, self.offset_view, self.row_view, self.value_view, view(b, ct.c_double))
        relative, backward = ct.c_double(), ct.c_double()
        verify = self.lib.bbd_csc_residual
        verify.argtypes = (ct.POINTER(CscView), DoublePtr, DoublePtr, DoublePtr)
        verify.restype = ct.c_int
        if verify(ct.byref(matrix), view(x, ct.c_double), ct.byref(relative), ct.byref(backward)):
            raise ArithmeticError("failed to validate the captured circuit solution")
        max_rhs = self.max_abs(b)
        return relative.value * (max_rhs or 1.0), relative.value, backward.value

    def defect(self, rhs, solution):
        b = rhs if isinstance(rhs, array) else array("d", rhs)
        x = solution if isinstance(solution, array) else array("d", solution)
        if not hasattr(self.lib, "bbd_csc_defect"):
            raise RuntimeError("the selected kernel needs to be rebuilt for residual refinement")
        matrix = CscView(self.order, self.nnz, self.offset_view, self.row_view, self.value_view, view(b, ct.c_double))
        out = array("d", [0.0]) * self.order
        defect = self.lib.bbd_csc_defect
        defect.argtypes = (ct.POINTER(CscView), DoublePtr, DoublePtr)
        defect.restype = ct.c_int
        if defect(ct.byref(matrix), view(x, ct.c_double), view(out, ct.c_double)):
            raise ArithmeticError("failed to calculate finite residual corrections")
        return out


class VectorOps:
    """Native streaming operations; no Python iteration over matrix-sized vectors."""
    def __init__(self, library):
        lib = ct.CDLL(library)
        self.lib = lib
        self._dot = lib.bbd_vector_dot
        self._dot.argtypes = (ct.c_int, DoublePtr, DoublePtr)
        self._dot.restype = ct.c_double
        self._scale = lib.bbd_vector_scale
        self._scale.argtypes = (ct.c_int, DoublePtr, ct.c_double)
        self._scale.restype = None
        self._axpy = lib.bbd_vector_axpy_scaled
        self._axpy.argtypes = (ct.c_int, DoublePtr, DoublePtr, ct.c_double)
        self._axpy.restype = None

    def solution_blocks(self, x, templates, permutation, scales):
        fn = self.lib.bbd_solution_gather
        fn.argtypes = (ct.c_int, IntPtr, DoublePtr, DoublePtr, DoublePtr)
        fn.restype = None
        order = array("i", permutation)
        scale = array("d", scales) if scales is not None else None
        out = []
        for blocks in templates:
            rank_blocks = []
            for start, values in blocks:
                block = array("d", [0.0]) * len(values)
                indices = order[start:start + len(values)]
                fn(len(values), view(indices, ct.c_int), view(x, ct.c_double),
                   view(scale, ct.c_double) if scale is not None else None,
                   view(block, ct.c_double))
                rank_blocks.append((start, block))
            out.append(rank_blocks)
        return out

    def dot(self, a, b):
        return self._dot(len(a), view(a, ct.c_double), view(b, ct.c_double))

    def scale(self, a, value):
        self._scale(len(a), view(a, ct.c_double), value)

    def axpy(self, dst, src, value):
        self._axpy(len(dst), view(dst, ct.c_double), view(src, ct.c_double), value)
