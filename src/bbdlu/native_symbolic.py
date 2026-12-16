"""Convert a native region schedule to the MPI plan representation."""

from array import array
import ctypes as ct
from dataclasses import dataclass

from .kernels import Kernel, NativeTask, SlotRuns


Index = ct.c_ulonglong
IndexPointer = ct.POINTER(Index)


class SymbolicTask(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("pivot", "width", "rows", "cols", "level")] + [
        (name, Index) for name in ("panel", "target", "indices")
    ]


class SymbolicView(ct.Structure):
    _fields_ = [("tasks", ct.POINTER(SymbolicTask))] + [
        (name, IndexPointer) for name in ("panel_slots", "target_slots", "out_keys", "out_slots")
    ] + [("indices", ct.POINTER(ct.c_int))] + [
        (name, Index) for name in ("task_count", "panel_count", "target_count", "index_count", "out_count", "slot_count")
    ]


class PackedView(ct.Structure):
    _fields_ = [("tasks", ct.POINTER(NativeTask))] + [
        (name, ct.POINTER(ct.c_int)) for name in ("levels", "boundary_rows", "boundary_cols")
    ] + [(name, Index) for name in ("level_count", "row_count", "col_count", "supernodes", "peak_entries")]


class SchurInput(ct.Structure):
    _fields_ = [("count", Index), ("keys", IndexPointer), ("slots", IndexPointer)]


@dataclass
class PackedSchedule:
    task_count: int
    tasks: bytes
    levels: array
    panels: array
    targets: array
    indices: array
    boundary_rows: tuple
    boundary_cols: tuple
    supernodes: int
    peak_entries: int
    update_products: int | None
    input_slots: array | None = None


class NativeSymbolic:
    def __init__(self, library, backend, pack=False, numeric_threads=1):
        self.analyze = None
        self.measure_boundary = None
        self.update_products = None
        self.map_inputs = None
        self.encode_runs = None
        self.pack = None
        lib = ct.CDLL(library) if library and backend != "python" else None
        self.tile_rows = getattr(lib, "bbd_terminal_tile_rows", None)
        if self.tile_rows:
            self.tile_rows.argtypes = (ct.POINTER(NativeTask),)
        if lib and hasattr(lib, "bbd_symbolic_analyze_etree"):
            self.analyze = lib.bbd_symbolic_analyze_etree
            self.analyze.argtypes = (ct.c_int, ct.c_int, ct.c_int, ct.c_double, Index, Index, IndexPointer,
                                     ct.POINTER(SymbolicView), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int),
                                     ct.c_int, ct.c_int, ct.c_int, ct.POINTER(SchurInput),
                                     ct.c_int, ct.POINTER(ct.c_int))
            self.analyze.restype = ct.c_int
            self.release = lib.bbd_symbolic_free
            self.release.argtypes = (ct.c_void_p,)
            self.release.restype = None
            if hasattr(lib, "bbd_symbolic_boundary_stats_ancestors"):
                self.measure_boundary = lib.bbd_symbolic_boundary_stats_ancestors
                self.measure_boundary.argtypes = (ct.c_int, Index, ct.POINTER(ct.c_int),
                                                  Index, IndexPointer, ct.c_int,
                                                  ct.POINTER(ct.c_int), IndexPointer)
                self.measure_boundary.restype = ct.c_int
            if hasattr(lib, "bbd_symbolic_update_products"):
                self.update_products = lib.bbd_symbolic_update_products
                self.update_products.argtypes = (ct.c_void_p,)
                self.update_products.restype = Index
            if hasattr(lib, "bbd_symbolic_input_slots"):
                self.map_inputs = lib.bbd_symbolic_input_slots
                self.map_inputs.argtypes = (ct.c_void_p, IndexPointer)
                self.map_inputs.restype = IndexPointer
            if hasattr(lib, "bbd_encode_slot_runs"):
                self.encode_runs = lib.bbd_encode_slot_runs
                self.encode_runs.argtypes = (Index, IndexPointer, Index, IndexPointer)
                self.encode_runs.restype = Index
            if (pack and hasattr(lib, "bbd_symbolic_pack") and hasattr(lib, "bbd_reindex_node")
                    and (numeric_threads == 1 or lib.bbd_openmp_enabled())):
                self.pack = lib.bbd_symbolic_pack
                self.pack.argtypes = (ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(PackedView))
                self.pack.restype = ct.c_int
        if backend == "native" and not self.analyze:
            raise ValueError("--symbolic-backend native requires a kernel with undirected elimination-tree support")

    @staticmethod
    def indices(pointer, offset, count, typecode="Q"):
        result = array(typecode)
        if count:
            begin = ct.cast(pointer, ct.c_void_p).value + offset * result.itemsize
            result.frombytes((ct.c_char * (count * result.itemsize)).from_address(begin))
        return result

    def packed(self, owner, view, start, stop):
        packed = PackedView()
        if self.pack(owner, start, stop, ct.byref(packed)):
            raise MemoryError(f"unable to pack native schedule for global range {start}:{stop}")
        input_slots = None
        if self.map_inputs:
            count = Index()
            pointer = self.map_inputs(owner, ct.byref(count))
            if count.value:
                input_slots = self.indices(pointer, 0, count.value)
        return PackedSchedule(
            view.task_count, ct.string_at(packed.tasks, ct.sizeof(NativeTask) * view.task_count),
            self.indices(packed.levels, 0, packed.level_count + 1, "i"),
            self.indices(view.panel_slots, 0, view.panel_count),
            self.indices(view.target_slots, 0, view.target_count),
            self.indices(view.indices, 0, view.index_count, "i"),
            tuple(packed.boundary_rows[:packed.row_count]), tuple(packed.boundary_cols[:packed.col_count]),
            packed.supernodes, packed.peak_entries, self.update_products(owner) if self.update_products else None,
            input_slots,
        )

    def boundary_stats(self, node_id, stop, block_of, keys, ancestors):
        cross = Index()
        status = self.measure_boundary(stop, len(block_of), (ct.c_int * len(block_of)).from_buffer(block_of),
                                       len(keys), (Index * len(keys)).from_buffer(keys), len(ancestors),
                                       (ct.c_int * len(ancestors))(*ancestors), ct.byref(cross))
        if status == -1:
            raise RuntimeError(f"node {node_id}: invalid coordinate in Schur output")
        if status:
            raise RuntimeError(f"node {node_id}: Schur output does not belong to ancestors")
        return cross.value

    def compact_schur_slots(self, slots):
        count = len(slots)
        if not self.encode_runs or count < 16:
            return slots
        source = Kernel.slot_view(slots)
        # Keep runs only when their storage is at most half the index list.
        run_count = self.encode_runs(count, source, count // 4, None)
        if not run_count:
            return slots
        runs = array("Q", [0]) * (2 * run_count)
        if self.encode_runs(count, source, run_count, Kernel.slot_view(runs)) != run_count:
            raise RuntimeError("Schur slot run count changed during encoding")
        return SlotRuns(count, runs)

    def schedule(self, node_id, start, stop, keys, width, extra, max_panel, task_class, *,
                 children, parents, packed_keys=False, dense_width=0, row_major=0):
        view, owner, pivot = SymbolicView(), ct.c_void_p(), ct.c_int()
        args = (start, stop, width, extra, max_panel, len(keys), (Index * len(keys)).from_buffer(keys),
                ct.byref(view), ct.byref(owner), ct.byref(pivot))
        inputs = (SchurInput * len(children))(*(SchurInput(
            len(child_keys), (Index * len(child_keys)).from_buffer(child_keys),
            (Index * len(child_slots)).from_buffer(child_slots),
        ) for child_keys, child_slots in children))
        status = self.analyze(*args, int(self.pack is not None), dense_width, len(inputs), inputs,
                              row_major, parents)
        if status == -2:
            raise MemoryError(f"node {node_id}, global pivot {pivot.value}: compact update exceeds "
                              f"--max-panel-entries {max_panel}")
        if status == -3:
            raise RuntimeError("directed panel dependency missing from undirected fill graph")
        if status == -4:
            raise RuntimeError(f"child update touches an eliminated vertex at node {node_id}")
        if status:
            raise MemoryError(f"native symbolic allocation failed at node {node_id}, global pivot {pivot.value}")
        try:
            out_keys = self.indices(view.out_keys, 0, view.out_count)
            if not packed_keys:
                out_keys = tuple((key >> 32, key & 0xffffffff) for key in out_keys)
            outgoing = out_keys, self.indices(view.out_slots, 0, view.out_count)
            if self.pack:
                return self.packed(owner, view, start, stop), outgoing, view.slot_count, view.panel_count
            tasks = []
            unpack = self.indices
            panels = view.panel_slots
            for i in range(view.task_count):
                task = view.tasks[i]
                width, nr, nc = task.width, task.rows, task.cols
                pivot, start_idx, offset = task.pivot, task.indices, task.panel
                pivots = tuple(range(pivot, pivot + width))
                rows = tuple(view.indices[start_idx:start_idx + nr])
                cols = tuple(view.indices[start_idx + nr:start_idx + nr + nc])
                diag = unpack(panels, offset, width * width)
                lower = unpack(panels, offset + width * width, nr * width)
                upper = unpack(panels, offset + width * (width + nr), width * nc)
                targets = unpack(view.target_slots, task.target, nr * nc)
                tasks.append(task_class(pivots, rows, cols, diag, lower, upper, targets, task.level))
            return tasks, outgoing, view.slot_count, view.panel_count
        finally:
            self.release(owner)
