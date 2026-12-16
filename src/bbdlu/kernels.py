"""Dense panel factorization with native C/CBLAS/LAPACK backend and C vector helpers."""

from array import array
import ctypes as ct
from dataclasses import dataclass
from enum import Enum
import math
import weakref


def reference_factor(width, rows, cols, floor, a, left, right, delta):
    for pivot in range(width):
        pos = pivot * width + pivot
        value = a[pos]
        if not math.isfinite(value) or abs(value) <= floor:
            return pivot + 1
        for i in range(pivot + 1, width):
            start = i * width
            multiplier = a[start + pivot] / value
            a[start + pivot] = multiplier
            for j in range(pivot + 1, width):
                a[start + j] -= multiplier * a[pivot * width + j]
    for i in range(rows):
        start = i * width
        for k in range(width):
            left[start + k] /= a[k * width + k]
            for j in range(k + 1, width):
                left[start + j] -= left[start + k] * a[k * width + j]
    for k in range(width):
        for j in range(cols):
            for p in range(k):
                right[k * cols + j] -= a[k * width + p] * right[p * cols + j]
    for i in range(rows):
        for j in range(cols):
            value = 0.0
            for k in range(width):
                value -= left[i * width + k] * right[k * cols + j]
            delta[i * cols + j] = value
    return 0


class PivotError(ArithmeticError):
    def __init__(self, index, value, floor):
        super().__init__(f"pivot global={index}, value={value:.17g}, floor={floor:g}")
        self.index = index


class FactorKind(Enum):
    STATIC = "STATIC"
    SUPERNODE_PIVOTED = "SUPERNODE_PIVOTED"
    COLUMN_RECOVERED = "COLUMN_RECOVERED"
    PERTURBED_NO_PIVOT = "PERTURBED_NO_PIVOT"


@dataclass(frozen=True)
class FactorState:
    tasks: object
    panel: object
    pivots: object
    factor_kind: FactorKind = FactorKind.STATIC

    # Preserve the public three-item factor protocol used by existing callers.
    def __iter__(self):
        return iter((self.tasks, self.panel, self.pivots))

    def __getitem__(self, index):
        return (self.tasks, self.panel, self.pivots)[index]

    def __len__(self):
        return 3


class NativeTask(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("pivot", "width", "rows", "cols")] + [
        (name, ct.c_ulonglong) for name in ("panel", "update", "vector")
    ]


@dataclass(frozen=True)
class SlotRuns:
    count: int
    runs: array

    def __len__(self):
        return self.count

    def __iter__(self):
        for offset in range(0, len(self.runs), 2):
            start, length = self.runs[offset], self.runs[offset + 1]
            yield from range(start, start + length)


PARALLEL_MOVE_MIN = 1 << 19


LEVEL_COUNTERS = ("wave_levels", "wave_tasks", "wave_eval_flops", "ordered_commit_flops",
                  "tiled_fallback_levels", "workspace_fallback_levels")


class LevelStats(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in LEVEL_COUNTERS] + [
        ("max_predicted_imbalance", ct.c_double)]


class NativeNode:
    def __init__(self, plan, reindex):
        start, stop = plan.node.start, plan.node.stop
        if len(plan.start_values) > plan.slot_count:
            raise RuntimeError(f"original coefficients exceed the numeric slots for node {plan.node.id}")
        self.update_plan = None
        self.level_plan = self._level_finalizer = None
        self.level_stats = LevelStats()
        self._update_finalizer = None
        self.active_buffer = ct.c_double * plan.slot_count
        self.original_values = (ct.c_double * len(plan.start_values)).from_buffer(plan.start_values)
        self.input_slots = None
        self.incoming = tuple(Kernel.slot_view(edge.schur_slots) for edge in plan.incoming)
        self.outgoing = Kernel.slot_view(plan.schur_out)
        self.out_buffer = ct.c_double * len(plan.schur_out)
        # Pre-pack triangular solve scatter/gather index arrays for fast C calls.
        self.forward_in_slots = tuple((ct.c_int * len(edge.forward_slots))(*edge.forward_slots)
                                      for edge in plan.incoming)
        self.backward_out_slots = tuple((ct.c_int * len(edge.backward_slots))(*edge.backward_slots)
                                        for edge in plan.incoming)
        self.forward_out_slots = (ct.c_int * len(plan.forward_out))(*plan.forward_out)
        if plan.packed is not None:
            if reindex is None:
                raise RuntimeError("MPI worker does not support the packed symbolic plan")
            schedule = plan.packed
            if schedule.input_slots is not None:
                self.input_slots = Kernel.slot_view(schedule.input_slots)
            self.tasks = (NativeTask * schedule.task_count).from_buffer_copy(schedule.tasks)
            self.offsets = (ct.c_int * len(schedule.levels)).from_buffer(schedule.levels)
            self.panels = Kernel.slot_view(schedule.panels)
            self.factor_buffer = ct.c_double * len(self.panels)
            self.targets = Kernel.slot_view(schedule.targets)
            self.indices = (ct.c_int * len(schedule.indices)).from_buffer_copy(schedule.indices)
            forward = (ct.c_int * len(plan.forward_ids))(*plan.forward_ids)
            backward = (ct.c_int * len(plan.backward_ids))(*plan.backward_ids)
            status = reindex(len(self.tasks), self.tasks, start, stop, self.indices,
                             len(forward), forward, len(backward), backward)
            if status:
                raise RuntimeError(f"symbolic solve indices cannot be mapped for node {plan.node.id}")
            self.supernodes = schedule.supernodes
            self.is_dense_root = (len(self.tasks) == 1 and self.tasks[0].width >= 128
                                  and self.tasks[0].rows == 0 and self.tasks[0].cols == 0)
            return
        forward = {index: stop - start + j for j, index in enumerate(plan.forward_ids)}
        backward = {index: stop - start + j for j, index in enumerate(plan.backward_ids)}
        tasks, panels, targets, indices = [], array("Q"), array("Q"), array("i")
        offsets = [0]
        self.supernodes = 0
        for level in plan.levels:
            for task in level:
                width = len(task.pivots)
                self.supernodes += width > 1
                tasks.append(NativeTask(task.pivots[0] - start, width, len(task.rows), len(task.cols),
                                        len(panels), len(targets), len(indices)))
                panels.extend(task.diag)
                panels.extend(task.lower)
                panels.extend(task.upper)
                targets.extend(task.targets)
                indices.extend(i - start if i < stop else forward[i] for i in task.rows)
                indices.extend(i - start if i < stop else backward[i] for i in task.cols)
            offsets.append(len(tasks))
        self.tasks = (NativeTask * len(tasks))(*tasks)
        self.offsets = (ct.c_int * len(offsets))(*offsets)
        self.panels = Kernel.slot_view(panels)
        self.factor_buffer = ct.c_double * len(self.panels)
        self.targets = Kernel.slot_view(targets)
        self.indices = (ct.c_int * len(indices)).from_buffer(indices)
        self.is_dense_root = (len(self.tasks) == 1 and self.tasks[0].width >= 128
                              and self.tasks[0].rows == 0 and self.tasks[0].cols == 0)

    def prepare_updates(self, kernel, enabled=True):
        if enabled and kernel.update_plan_create is not None and self.update_plan is None:
            self.update_plan = kernel.update_plan_create(len(self.tasks), self.tasks, self.targets)
            if not self.update_plan:
                raise MemoryError("unable to precompute Schur update descriptors")
            self._update_finalizer = weakref.finalize(self, kernel.update_plan_destroy, self.update_plan)

    def prepare_levels(self, kernel, schedule, budgets):
        if kernel.level_plan_create is None:
            if schedule != "guided":
                raise RuntimeError("selected kernel lacks static level scheduling")
            return
        budgets = sorted(set(budgets))
        policy = ("guided", "flop-static", "flop-lpt").index(schedule)
        plan = kernel.level_plan_create(len(self.offsets)-1, self.offsets, self.tasks, self.targets,
                                        self.update_plan, policy, len(budgets),
                                        (ct.c_int * len(budgets))(*budgets))
        if not plan:
            raise MemoryError("unable to prepare level partitions or FLOP count overflow")
        if self._level_finalizer:
            self._level_finalizer()
        self.level_plan = plan
        self._level_finalizer = weakref.finalize(self, kernel.level_plan_destroy, plan)
        kernel.level_plan_stats(plan, ct.byref(self.level_stats))

    def close(self):
        if self._level_finalizer:
            self._level_finalizer()
            self._level_finalizer = self.level_plan = None
        if self._update_finalizer is not None:
            self._update_finalizer()
            self._update_finalizer = None
        self.update_plan = None

    def prepare_moves(self, plan, kernel, threads):
        self.move_threads = threads if kernel.split_slot_runs else 1
        self.incoming_chunks = tuple(kernel.move_chunks(edge.schur_slots, indices, self.move_threads)
                                     for edge, indices in zip(plan.incoming, self.incoming))
        self.outgoing_chunks = kernel.move_chunks(plan.schur_out, self.outgoing, self.move_threads)

    def ordered_columns(self):
        columns = type(self.tasks)()
        for task in self.tasks:
            if task.width != 1 or not 0 <= task.pivot < len(columns) or columns[task.pivot].width:
                raise RuntimeError("column recovery requires one task per pivot")
            columns[task.pivot] = task
        return columns


class Kernel:
    signature = (ct.c_int,) * 3 + (ct.c_double,) + (ct.POINTER(ct.c_double),) * 4

    def __init__(self, library, pivot_tol=1e-3, blas_threads=1):
        self.update_plan_create = self.update_plan_destroy = None
        self._update_functions = {}
        self._level_functions = {}
        self.get_blas_threads = lambda: 1
        self.level_plan_create = self.schur_slice = self.terminal_prepare = None
        self.set_blas_resize_allowed = None
        self.workspace_create = None
        self.workspace_destroy = None
        self._workspace_functions = {}
        self.zero_values = lambda count, values, threads=1: ct.memset(values, 0, count * ct.sizeof(ct.c_double))
        self.native = None
        self.indexed = None
        self.add_indexed = None
        self.node_factor = None
        self.level_factor = None
        self.pivoted_factor = None
        self.pivoted_factor_perturb = None
        self.checked_columns = None
        self.column_recovery = None
        self.dense_factor = None
        self.reindex = None
        self.gather_indexed = None
        self.gather_runs = None
        self.add_runs = None
        self.split_slot_runs = None
        self.blas_enabled = False
        self.lapack_enabled = False
        self.set_blas_threads = None
        self.set_pivot_tolerance = None
        self.vector_add_indexed = None
        self.vector_gather_indexed = None
        self.vector_axpy_inplace = None
        self.backend = "python"
        if library:
            lib = ct.CDLL(library)
            lib.bbd_blas_enabled.argtypes = []
            lib.bbd_blas_enabled.restype = ct.c_int
            self.blas_enabled = bool(lib.bbd_blas_enabled())
            self.backend = "native-cblas" if self.blas_enabled else "native-c"
            if hasattr(lib, "bbd_lapack_enabled"):
                lib.bbd_lapack_enabled.argtypes = []
                lib.bbd_lapack_enabled.restype = ct.c_int
                self.lapack_enabled = bool(lib.bbd_lapack_enabled())
                if self.lapack_enabled:
                    self.backend += "-lapack"
            if hasattr(lib, "bbd_set_blas_threads"):
                self.set_blas_threads = lib.bbd_set_blas_threads
                self.set_blas_threads.argtypes = (ct.c_int,)
                self.set_blas_threads.restype = None
                self.set_blas_threads(int(blas_threads))
            if hasattr(lib, "bbd_set_pivot_tolerance"):
                self.set_pivot_tolerance = lib.bbd_set_pivot_tolerance
                self.set_pivot_tolerance.argtypes = (ct.c_double,)
                self.set_pivot_tolerance.restype = None
                self.set_pivot_tolerance(float(pivot_tol))
            self.native = lib.bbd_factor
            self.native.argtypes = self.signature
            self.native.restype = ct.c_int
            if hasattr(lib, "bbd_workspace_create") and hasattr(lib, "bbd_workspace_destroy"):
                self.workspace_create = lib.bbd_workspace_create
                self.workspace_create.argtypes = ()
                self.workspace_create.restype = ct.c_void_p
                self.workspace_destroy = lib.bbd_workspace_destroy
                self.workspace_destroy.argtypes = (ct.c_void_p,)
                self.workspace_destroy.restype = None
            if hasattr(lib, "bbd_schur_slice"):
                self.schur_slice = lib.bbd_schur_slice
                self.schur_slice.argtypes = (ct.POINTER(ct.c_double), ct.POINTER(ct.c_ulonglong),
                    ct.POINTER(ct.c_double), ct.c_ulonglong, ct.c_ulonglong, ct.c_int,
                    ct.c_ulonglong, ct.c_ulonglong, ct.c_int)
                self.schur_slice.restype = None
                self.terminal_prepare = lib.bbd_factor_terminal_prepare
                self.terminal_prepare.argtypes = (ct.c_void_p, ct.POINTER(NativeTask))
                self.tile_range = lib.bbd_update_tile_range
                self.tile_range.argtypes = (ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int))
            if hasattr(lib, "bbd_get_blas_threads"):
                self.get_blas_threads = lib.bbd_get_blas_threads
                self.get_blas_threads.argtypes = ()
                self.get_blas_threads.restype = ct.c_int
            if self.workspace_create and hasattr(lib, "bbd_level_plan_create") and hasattr(lib, "bbd_workspace_reserve_levels"):
                self.level_plan_create = lib.bbd_level_plan_create
                self.level_plan_create.argtypes = (ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(NativeTask),
                    ct.POINTER(ct.c_ulonglong), ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(ct.c_int))
                self.level_plan_create.restype = ct.c_void_p
                self.level_plan_destroy = lib.bbd_level_plan_destroy
                self.level_plan_destroy.argtypes = (ct.c_void_p,)
                self.level_plan_destroy.restype = None
                self.level_plan_stats = lib.bbd_level_plan_stats
                self.level_plan_stats.argtypes = (ct.c_void_p, ct.POINTER(LevelStats))
                self.reserve_levels = lib.bbd_workspace_reserve_levels
                self.reserve_levels.argtypes = (ct.c_void_p, ct.c_void_p)
            if hasattr(lib, "bbd_update_plan_create"):
                self.update_plan_create = lib.bbd_update_plan_create
                self.update_plan_create.argtypes = (ct.c_int, ct.POINTER(NativeTask), ct.POINTER(ct.c_ulonglong))
                self.update_plan_create.restype = ct.c_void_p
                self.update_plan_destroy = lib.bbd_update_plan_destroy
                self.update_plan_destroy.argtypes = (ct.c_void_p,)
                self.update_plan_destroy.restype = None
            if hasattr(lib, "bbd_set_blas_resize_allowed"):
                self.set_blas_resize_allowed = lib.bbd_set_blas_resize_allowed
                self.set_blas_resize_allowed.argtypes = (ct.c_int,)
                self.set_blas_resize_allowed.restype = None
            double_ptr = ct.POINTER(ct.c_double)
            if hasattr(lib, "bbd_zero_values"):
                self.zero_values = lib.bbd_zero_values
                self.zero_values.argtypes = (ct.c_ulonglong, double_ptr, ct.c_int)
                self.zero_values.restype = None
            index_ptr = ct.POINTER(ct.c_ulonglong)
            integer_ptr = ct.POINTER(ct.c_int)
            if hasattr(lib, "bbd_vector_add_indexed"):
                self.vector_add_indexed = lib.bbd_vector_add_indexed
                self.vector_add_indexed.argtypes = (ct.c_int, double_ptr, integer_ptr, double_ptr)
                self.vector_add_indexed.restype = None
            if hasattr(lib, "bbd_vector_gather_indexed"):
                self.vector_gather_indexed = lib.bbd_vector_gather_indexed
                self.vector_gather_indexed.argtypes = (ct.c_int, double_ptr, integer_ptr, double_ptr)
                self.vector_gather_indexed.restype = None
            if hasattr(lib, "bbd_vector_axpy_inplace"):
                self.vector_axpy_inplace = lib.bbd_vector_axpy_inplace
                self.vector_axpy_inplace.argtypes = (ct.c_int, double_ptr, double_ptr)
                self.vector_axpy_inplace.restype = None
            if hasattr(lib, "bbd_factor_indexed") and hasattr(lib, "bbd_add_indexed"):
                self.indexed = lib.bbd_factor_indexed
                self.indexed.argtypes = (*self.signature[:4], double_ptr,
                                         index_ptr, index_ptr, index_ptr, *self.signature[4:])
                self.indexed.restype = ct.c_int
                self.add_indexed = lib.bbd_add_indexed
                self.add_indexed.argtypes = (ct.c_ulonglong, double_ptr, index_ptr, double_ptr)
                self.add_indexed.restype = None
                self.backend += "-indexed"
            if hasattr(lib, "bbd_gather_indexed"):
                self.gather_indexed = lib.bbd_gather_indexed
                self.gather_indexed.argtypes = (ct.c_ulonglong, double_ptr, index_ptr, double_ptr)
                self.gather_indexed.restype = None
            if hasattr(lib, "bbd_gather_runs"):
                self.gather_runs = lib.bbd_gather_runs
                self.add_runs = lib.bbd_add_runs
                for run_kernel in (self.gather_runs, self.add_runs):
                    run_kernel.argtypes = (ct.c_ulonglong, double_ptr, index_ptr, double_ptr)
                    run_kernel.restype = None
            if hasattr(lib, "bbd_factor_node"):
                task_ptr = ct.POINTER(NativeTask)
                self.node_factor = lib.bbd_factor_node
                self.node_factor.argtypes = (ct.c_int, task_ptr, index_ptr, index_ptr, ct.c_double,
                                             double_ptr, double_ptr, integer_ptr)
                self.node_factor.restype = ct.c_int
                self.node_forward = lib.bbd_forward_node
                self.node_backward = lib.bbd_backward_node
                for sweep in (self.node_forward, self.node_backward):
                    sweep.argtypes = (ct.c_int, task_ptr, integer_ptr, double_ptr, double_ptr)
                    sweep.restype = None
                level_args = (ct.c_int, integer_ptr, task_ptr, index_ptr, index_ptr, ct.c_double,
                              double_ptr, double_ptr, ct.c_int, integer_ptr, integer_ptr)
                if hasattr(lib, "bbd_factor_pivoted_levels") and hasattr(lib, "bbd_forward_pivoted_node"):
                    self.pivoted_factor = lib.bbd_factor_pivoted_levels
                    self.pivoted_factor.argtypes = (*level_args, integer_ptr)
                    self.pivoted_factor.restype = ct.c_int
                    self.pivoted_forward = lib.bbd_forward_pivoted_node
                    self.pivoted_forward.argtypes = (*self.node_forward.argtypes, integer_ptr)
                    self.pivoted_forward.restype = None
                if hasattr(lib, "bbd_factor_pivoted_levels_perturb"):
                    self.pivoted_factor_perturb = lib.bbd_factor_pivoted_levels_perturb
                    self.pivoted_factor_perturb.argtypes = (
                        ct.c_int, integer_ptr, task_ptr, index_ptr, index_ptr,
                        ct.c_double, ct.c_double, double_ptr, double_ptr,
                        ct.c_int, integer_ptr, integer_ptr, integer_ptr, integer_ptr,
                    )
                    self.pivoted_factor_perturb.restype = ct.c_int
                if hasattr(lib, "bbd_factor_column_recovery") and hasattr(lib, "bbd_forward_column_recovery"):
                    self.column_recovery = lib.bbd_factor_column_recovery
                    self.column_recovery.argtypes = (ct.c_int, task_ptr, integer_ptr, index_ptr, index_ptr,
                                                      ct.c_double, double_ptr, double_ptr, ct.c_int,
                                                      integer_ptr, integer_ptr, integer_ptr)
                    self.column_recovery.restype = ct.c_int
                    self.column_forward = lib.bbd_forward_column_recovery
                    self.column_forward.argtypes = (*self.node_forward.argtypes, integer_ptr)
                    self.column_forward.restype = None
                    if hasattr(lib, "bbd_factor_checked_columns"):
                        self.checked_columns = lib.bbd_factor_checked_columns
                        self.checked_columns.argtypes = (*level_args, integer_ptr)
                        self.checked_columns.restype = ct.c_int
                if hasattr(lib, "bbd_reindex_node"):
                    self.reindex = lib.bbd_reindex_node
                    self.reindex.argtypes = (ct.c_int, task_ptr, ct.c_int, ct.c_int, integer_ptr,
                                             ct.c_int, integer_ptr, ct.c_int, integer_ptr)
                    self.reindex.restype = ct.c_int
                if hasattr(lib, "bbd_factor_dense_pivoted"):
                    self.dense_factor = lib.bbd_factor_dense_pivoted
                    self.dense_factor.argtypes = (ct.c_int, index_ptr, ct.c_double, double_ptr,
                                                  double_ptr, integer_ptr)
                    self.dense_factor.restype = ct.c_int
                if hasattr(lib, "bbd_openmp_enabled") and lib.bbd_openmp_enabled():
                    self.level_factor = lib.bbd_factor_levels
                    self.level_factor.argtypes = level_args
                    self.level_factor.restype = ct.c_int
                    if hasattr(lib, "bbd_split_slot_runs"):
                        self.split_slot_runs = lib.bbd_split_slot_runs
                        self.split_slot_runs.argtypes = (ct.c_ulonglong, index_ptr, ct.c_ulonglong,
                                                         ct.c_int, index_ptr)
                        self.split_slot_runs.restype = ct.c_int
                        self.add_distinct = lib.bbd_add_distinct
                        self.gather_indexed_threaded = lib.bbd_gather_indexed_threaded
                        self.add_run_chunks = lib.bbd_add_run_chunks
                        self.gather_run_chunks = lib.bbd_gather_run_chunks
                        move_args = (ct.c_ulonglong, double_ptr, index_ptr, double_ptr, ct.c_int)
                        for move in (self.add_distinct, self.gather_indexed_threaded):
                            move.argtypes = move_args
                            move.restype = None
                        for move in (self.add_run_chunks, self.gather_run_chunks):
                            move.argtypes = (*move_args, index_ptr)
                            move.restype = None

            for name, symbol in (
                ("node_factor", "bbd_factor_node"), ("level_factor", "bbd_factor_levels"),
                ("pivoted_factor", "bbd_factor_pivoted_levels"),
                ("pivoted_factor_perturb", "bbd_factor_pivoted_levels_perturb"),
                ("checked_columns", "bbd_factor_checked_columns"),
                ("column_recovery", "bbd_factor_column_recovery"),
            ):
                legacy, function = getattr(self, name), getattr(lib, symbol + "_ws", None)
                if legacy is not None and function is not None:
                    function.argtypes = (*legacy.argtypes, ct.c_void_p)
                    function.restype = ct.c_int
                    self._workspace_functions[name] = function
                    planned = getattr(lib, symbol + "_ws_plan", None)
                    if planned is not None:
                        planned.argtypes = (*function.argtypes, ct.c_void_p)
                        planned.restype = ct.c_int
                        self._update_functions[name] = planned
                        v2 = getattr(lib, symbol + "_ws_plan_v2", None)
                        if v2:
                            v2.argtypes = (*planned.argtypes, ct.c_void_p)
                            v2.restype = ct.c_int
                            self._level_functions[name] = v2

    def _factor_call(self, name, workspace, *args, prepared=None):
        # Recovery tasks have a different order and width one (no tiled GEMM).
        plan = prepared.update_plan if prepared is not None and name != "column_recovery" else None
        levels = getattr(prepared, "level_plan", None) if name in self._level_functions else None
        function = self._level_functions[name] if levels else self._update_functions.get(name) if plan else None
        if function is not None:
            temporary = workspace is None
            if temporary:
                workspace = self.workspace_create()
                if not workspace:
                    raise MemoryError("unable to create temporary node workspace")
            try:
                if levels:
                    if temporary and self.reserve_levels(workspace, levels):
                        raise MemoryError("unable to reserve level workspace")
                    return function(*args, workspace, plan, levels)
                return function(*args, workspace, plan)
            finally:
                if temporary:
                    self.workspace_destroy(workspace)
        function = self._workspace_functions.get(name) if workspace is not None else None
        return function(*args, workspace) if function is not None else getattr(self, name)(*args)

    def move_chunks(self, layout, indices, threads):
        if threads <= 1 or len(layout) < PARALLEL_MOVE_MIN or not isinstance(layout, SlotRuns):
            return None
        starts = (ct.c_ulonglong * (2 * threads))()
        if self.split_slot_runs(len(indices) // 2, indices, len(layout), threads, starts):
            raise RuntimeError("invalid Schur run lengths in the symbolic plan")
        return starts

    def factor_prepared_node(self, plan, prepared, active, floor, threads, pivoting, perturb=0.0,
                             factors_out=None, pivots_out=None, workspace=None):
        factors = prepared.factor_buffer() if factors_out is None else factors_out
        failed = ct.c_int()
        pivots = None
        perturbed = ct.c_int(0)
        kind = FactorKind.STATIC
        dense = prepared.tasks[0] if len(prepared.tasks) == 1 else None
        if pivoting == "match" and prepared.supernodes and (self.pivoted_factor_perturb or self.pivoted_factor):
            used = ct.c_int(1)
            pivots = (ct.c_int * (plan.node.stop - plan.node.start))() if pivots_out is None else pivots_out
            kind = FactorKind.SUPERNODE_PIVOTED
            if self.pivoted_factor_perturb and perturb > 0.0:
                status = self._factor_call("pivoted_factor_perturb", workspace,
                    len(prepared.offsets) - 1, prepared.offsets, prepared.tasks,
                    prepared.panels, prepared.targets, floor, perturb, active, factors,
                    threads, ct.byref(failed), ct.byref(used), pivots, ct.byref(perturbed), prepared=prepared)
            else:
                status = self._factor_call("pivoted_factor", workspace,
                    len(prepared.offsets) - 1, prepared.offsets, prepared.tasks,
                    prepared.panels, prepared.targets, floor, active, factors, threads,
                    ct.byref(failed), ct.byref(used), pivots, prepared=prepared)
            nthreads = used.value
        elif (self.dense_factor and pivoting == "match" and dense is not None
                and dense.width >= 128 and not dense.rows and not dense.cols):
            pivots = (ct.c_int * dense.width)() if pivots_out is None else pivots_out
            kind = FactorKind.SUPERNODE_PIVOTED
            status = self.dense_factor(dense.width, prepared.panels, floor, active, factors, pivots)
            nthreads = 1
        elif pivoting == "match" and not prepared.supernodes and self.checked_columns:
            used = ct.c_int(1)
            status = self._factor_call("checked_columns", workspace, len(prepared.offsets) - 1, prepared.offsets, prepared.tasks,
                                          prepared.panels, prepared.targets, floor, active, factors, threads,
                                          ct.byref(failed), ct.byref(used), prepared.indices, prepared=prepared)
            nthreads = used.value
        elif threads > 1:
            used = ct.c_int(1)
            status = self._factor_call("level_factor", workspace, len(prepared.offsets) - 1, prepared.offsets, prepared.tasks,
                                       prepared.panels, prepared.targets, floor, active, factors, threads,
                                       ct.byref(failed), ct.byref(used), prepared=prepared)
            nthreads = used.value
        else:
            status = self._factor_call("node_factor", workspace, len(prepared.tasks), prepared.tasks, prepared.panels, prepared.targets,
                                      floor, active, factors, ct.byref(failed), prepared=prepared)
            nthreads = 1
        self.check_factor(plan, prepared.tasks, factors, status, failed.value, floor)
        return FactorState(prepared.tasks, factors, pivots, kind), nthreads, perturbed.value

    def factor_prepared_perturbed(self, plan, prepared, active, floor, perturb, threads, use_pivots=False,
                                  factors_out=None, pivots_out=None, workspace=None):
        """Replay a failed node with diagonal perturbation (to be refined by iterative refinement)."""
        factors = prepared.factor_buffer() if factors_out is None else factors_out
        failed, used, perturbed = ct.c_int(), ct.c_int(1), ct.c_int(0)
        pivots = ((ct.c_int * (plan.node.stop - plan.node.start))() if pivots_out is None else pivots_out) if use_pivots else None
        status = self._factor_call("pivoted_factor_perturb", workspace,
            len(prepared.offsets) - 1, prepared.offsets, prepared.tasks,
            prepared.panels, prepared.targets, floor, perturb, active, factors,
            threads, ct.byref(failed), ct.byref(used), pivots, ct.byref(perturbed), prepared=prepared)
        self.check_factor(plan, prepared.tasks, factors, status, failed.value, floor)
        return FactorState(prepared.tasks, factors, pivots,
                           FactorKind.SUPERNODE_PIVOTED if use_pivots else FactorKind.PERTURBED_NO_PIVOT), used.value, perturbed.value

    @staticmethod
    def check_factor(plan, tasks, factors, status, failed, floor):
        if status < 0:
            raise MemoryError(f"unable to allocate native Schur workspace for node {plan.node.id}")
        if status > 0:
            task = tasks[failed]
            pivot = status - 1
            raise PivotError(plan.node.start + task.pivot + pivot,
                             factors[task.panel + pivot * (task.width + 1)], floor)

    def recover_prepared_columns(self, plan, prepared, columns, active, floor, threads,
                                 factors_out=None, pivots_out=None, workspace=None):
        factors = prepared.factor_buffer() if factors_out is None else factors_out
        pivots = (ct.c_int * len(columns))() if pivots_out is None else pivots_out
        failed, used = ct.c_int(), ct.c_int()
        status = self._factor_call("column_recovery", workspace, len(columns), columns, prepared.indices, prepared.panels,
                                      prepared.targets, floor, active, factors, threads,
                                      ct.byref(failed), ct.byref(used), pivots, prepared=prepared)
        self.check_factor(plan, columns, factors, status, failed.value, floor)
        return FactorState(columns, factors, pivots, FactorKind.COLUMN_RECOVERED), used.value

    def forward_prepared_node(self, prepared, factor, values):
        tasks, panel, pivots = factor
        kind = getattr(factor, "factor_kind", None)
        if kind is None:
            # Compatibility for callers still passing a raw three-tuple.
            kind = (FactorKind.COLUMN_RECOVERED if pivots is not None and tasks is not prepared.tasks
                    else FactorKind.SUPERNODE_PIVOTED if pivots is not None else FactorKind.STATIC)
        if pivots is not None:
            if kind == FactorKind.COLUMN_RECOVERED:
                self.column_forward(len(tasks), tasks, prepared.indices,
                                    panel, self.active_view(values), pivots)
                return
            if self.pivoted_factor:
                self.pivoted_forward(len(tasks), tasks, prepared.indices,
                                     panel, self.active_view(values), pivots)
                return
            for i, pivot in enumerate(pivots):
                values[i], values[pivot] = values[pivot], values[i]
        self.node_forward(len(tasks), tasks, prepared.indices, panel, self.active_view(values))

    @staticmethod
    def slot_view(slots):
        if isinstance(slots, SlotRuns):
            slots = slots.runs
        return (ct.c_ulonglong * len(slots)).from_buffer(slots)

    def active_view(self, values):
        return (ct.c_double * len(values)).from_buffer(values) if self.indexed else values

    def __call__(self, task, values, floor):
        width, rows, cols = len(task.pivots), len(task.rows), len(task.cols)
        if self.indexed:
            a, left, right, delta = ((ct.c_double * len(slots))() for slots in
                                     (task.diag, task.lower, task.upper, task.targets))
            failed = self.indexed(width, rows, cols, floor, values, self.slot_view(task.diag),
                                  self.slot_view(task.lower), self.slot_view(task.upper),
                                  a, left, right, delta)
        else:
            a = array("d", (values[i] for i in task.diag))
            left = array("d", (values[i] for i in task.lower))
            right = array("d", (values[i] for i in task.upper))
            delta = array("d", [0.0]) * len(task.targets)
            if self.native is None:
                failed = reference_factor(width, rows, cols, floor, a, left, right, delta)
            else:
                buffers = [(ct.c_double * len(panel)).from_buffer(panel)
                           for panel in (a, left, right, delta)]
                failed = self.native(width, rows, cols, floor, *buffers)
        if failed:
            index = failed - 1
            raise PivotError(task.pivots[index], a[index * width + index], floor)
        return a, left, right, delta
