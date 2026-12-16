"""Directed symbolic elimination and precomputed read, update and message slots."""

from array import array
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import ctypes
from dataclasses import dataclass
from time import perf_counter

from .csc import CapturedMatrix
from .kernels import NativeTask, SlotRuns
from .matrix import inverse_order


@dataclass
class Task:
    pivots: tuple
    rows: tuple
    cols: tuple
    diag: array
    lower: array
    upper: array
    targets: array
    level: int


@dataclass
class Edge:
    peer: int
    owner: int
    schur_slots: array | SlotRuns
    forward_slots: tuple
    backward_slots: tuple
    segments: tuple = ()


@dataclass
class Plan:
    node: object
    start_values: array
    slot_count: int
    levels: tuple
    incoming: tuple
    parent_owner: int
    schur_out: array | SlotRuns
    forward_out: tuple
    forward_ids: tuple
    backward_ids: tuple
    boundary_rows: tuple
    boundary_cols: tuple
    factor_nnz: int
    output_keys: tuple | array
    audit_slots: tuple
    rhs: array | None = None
    packed: object = None
    segments: tuple = ()
    terminal_tiles: int = 0


@dataclass(frozen=True)
class BbdSchurSegment:
    first: int
    count: int
    ready_after_tile: int
    gather_run: int
    gather_skip: int


def schur_segments(layout, args, keys=None, rows=(), tile_rows=0):
    """Both endpoints derive identical wire boundaries solely from payload size."""
    n = len(layout)
    parts = (min(n, args.comm_chunks) if args.comm_overlap == "chunked"
             and n*8 >= args.comm_chunk_min_bytes else 1)
    parts = max(1, parts)
    run = pos = 0
    result = []
    for i in range(parts):
        first, end = n*i//parts, n*(i+1)//parts
        if isinstance(layout, SlotRuns):
            while pos < first and pos + layout.runs[2*run+1] <= first:
                pos += layout.runs[2*run+1]
                run += 1
        ready = 0
        if tile_rows:
            # Conservative prefix through the last global row of this segment.
            last = keys[end-1] >> 32
            ready = (bisect_right(rows, last) + tile_rows-1)//tile_rows
            if i == parts-1:
                ready = (len(rows)+tile_rows-1)//tile_rows
        result.append(BbdSchurSegment(first, end-first, ready, run, first-pos))
    return tuple(result)


def prepare_segments(plan, keys, args, native):
    if getattr(args, "comm_overlap", "off") == "off" or args.transport != "mpi":
        return
    for edge in plan.incoming:
        if edge.owner != plan.node.owner:
            edge.segments = schur_segments(edge.schur_slots, args)
    if plan.parent_owner in (-1, plan.node.owner):
        return
    packed = plan.packed
    rows, height = (), 0
    if (args.comm_overlap == "chunked" and args.comm_chunks > 1 and len(keys) > 1
            and len(keys)*8 >= args.comm_chunk_min_bytes and not args.audit
            and packed and packed.task_count and native.tile_rows):
        task = NativeTask.from_buffer_copy(packed.tasks, (packed.task_count-1)*ctypes.sizeof(NativeTask))
        height = native.tile_rows(ctypes.byref(task))
        if height:
            rows = packed.indices[task.vector:task.vector+task.rows]
            if any(rows[i] <= rows[i-1] for i in range(1, len(rows))):
                height = 0
            else:
                plan.terminal_tiles = (len(rows)+height-1)//height
    plan.segments = schur_segments(plan.schur_out, args, keys, rows, height)


class ActivePattern:
    def __init__(self):
        self.rows = defaultdict(set)
        self.cols = defaultdict(set)
        self.slot = {}

    def insert(self, row, col):
        if col not in self.rows[row]:
            self.rows[row].add(col)
            self.cols[col].add(row)
            if (row, col) not in self.slot:
                self.slot[row, col] = len(self.slot)
        return self.slot[row, col]

    def remove(self, pivot):
        for col in self.rows.pop(pivot, ()):
            self.cols[col].remove(pivot)
        for row in self.cols.pop(pivot, ()):
            self.rows[row].remove(pivot)

    def panels(self, start, stop):
        rows, cols = set(), set()
        for pivot in range(start, stop):
            rows.update(v for v in self.cols[pivot] if v >= stop)
            cols.update(v for v in self.rows[pivot] if v >= stop)
        return tuple(sorted(rows)), tuple(sorted(cols))

    def scalar_cost(self, start, stop):
        """Count factor and new update slots for a candidate in scalar elimination."""
        rows, cols = defaultdict(set), defaultdict(set)
        added = count = 0
        for pivot in range(start, stop):
            r = [i for i in self.cols[pivot] | cols[pivot] if i > pivot]
            c = [i for i in self.rows[pivot] | rows[pivot] if i > pivot]
            count += 1 + len(r) + len(c)
            for i in r:
                for j in c:
                    if j not in self.rows[i] and j not in rows[i]:
                        added += 1
                        rows[i].add(j)
                        cols[j].add(i)
        return count + added

    def width(self, start, limit, threshold, max_panel):
        stop = start + 1
        while stop < limit:
            if not (self.rows[stop - 1] & self.rows[stop]
                    or self.cols[stop - 1] & self.cols[stop]):
                break
            end = stop + 1
            rows, cols = self.panels(start, end)
            width = end - start
            if len(rows) * len(cols) > max_panel:
                break
            extra_slots = sum(col not in self.rows[row] for row in rows for col in cols)
            dense_cost = width * (width + len(rows) + len(cols)) + extra_slots
            if dense_cost > self.scalar_cost(start, end) * (1 + threshold):
                break
            stop = end
        return stop


def reference_schedule(active, node_id, start, stop, width, super_extra, max_panel, parents):
    last_writer = {}
    undirected_level = [0] * (stop - start)
    factor_nnz = 0
    tasks = []
    pivot = start
    while pivot < stop:
        end = pivot + 1
        if width > 1:
            end = active.width(pivot, min(stop, pivot + width), super_extra, max_panel)
        pivots = tuple(range(pivot, end))
        rows, cols = active.panels(pivot, end)
        if len(rows) * len(cols) > max_panel:
            raise MemoryError(
                f"node {node_id}, global pivot {pivot}: compact update {len(rows)}x{len(cols)} "
                f"exceeds --max-panel-entries {max_panel}"
            )
        diag = array("Q", (active.insert(i, j) for i in pivots for j in pivots))
        lower = array("Q", (active.insert(i, j) for i in rows for j in pivots))
        upper = array("Q", (active.insert(i, j) for i in pivots for j in cols))
        directed_level = 1 + max((last_writer.get(slot, -1) for slots in (diag, lower, upper)
                                  for slot in slots), default=-1)
        level = max(undirected_level[pivot - start:end - start])
        if directed_level > level:
            raise RuntimeError("directed panel dependency missing from undirected fill graph")
        for pivot_parent in parents[pivot:end]:
            if end <= pivot_parent < stop:
                index = pivot_parent - start
                undirected_level[index] = max(undirected_level[index], level + 1)
        # The numerical panels also constrain the schedule after matching
        # and relaxed supernode amalgamation.
        for vertex in rows + cols:
            if vertex < stop:
                index = vertex - start
                undirected_level[index] = max(undirected_level[index], level + 1)
        targets = array("Q", (active.insert(i, j) for i in rows for j in cols))
        for slot in targets:
            last_writer[slot] = max(level, last_writer.get(slot, -1))
        tasks.append(Task(pivots, rows, cols, diag, lower, upper, targets, level))
        factor_nnz += len(diag) + len(lower) + len(upper)
        for eliminated in pivots:
            active.remove(eliminated)
        pivot = end

    output_keys = tuple(sorted((i, j) for i, cols in active.rows.items() for j in cols))
    outgoing = output_keys, array("Q", (active.slot[pair] for pair in output_keys))
    return tasks, outgoing, len(active.slot), factor_nnz


def assemble_region_inputs(nodes_by_id, permutation, row_permutation, entries, row_scales, column_scales,
                           audit, log):
    started = perf_counter()
    native_assembly = not audit and isinstance(entries, CapturedMatrix) and entries.can_pack_regions
    invert = entries.inverse_order if native_assembly else inverse_order
    original_to_global = invert(permutation)
    matching_order = row_permutation is permutation or row_permutation is None
    row_to_global = original_to_global if matching_order else invert(row_permutation)
    block_of = array("i", [0]) * len(permutation)
    for node in nodes_by_id.values():
        block_of[node.start:node.stop] = array("i", [node.id]) * (node.stop - node.start)
    if native_assembly:
        originals = entries.pack_regions(row_to_global, original_to_global, block_of, nodes_by_id,
                                         row_scales, column_scales)
    else:
        originals = {node_id: (array("Q"), array("d")) for node_id in nodes_by_id}
        for (row, col), value in entries.items():
            i, j = row_to_global[row], original_to_global[col]
            if row_scales is not None:
                value = (value / row_scales[row]) / column_scales[col]
            keys, values = originals[block_of[min(i, j)]]
            keys.append((i << 32) | j)
            values.append(value)
    log({"event": "region_assembly", "seconds": perf_counter() - started,
         "backend": "native-csc" if native_assembly else "python"})
    return originals, block_of, original_to_global


def triangular_routes(node, plans, child_slots, boundary_rows, boundary_cols):
    start, stop = node.start, node.stop
    forward_ids, backward_ids = set(boundary_rows), set(boundary_cols)
    for child in node.children:
        forward_ids.update(plans[child].forward_ids)
        backward_ids.update(plans[child].backward_ids)
    forward_ids = tuple(sorted(i for i in forward_ids if i >= stop))
    backward_ids = tuple(sorted(i for i in backward_ids if i >= stop))
    forward_lut = {index: stop + j - start for j, index in enumerate(forward_ids)}
    backward_lut = {index: stop + j - start for j, index in enumerate(backward_ids)}
    incoming = tuple(Edge(
        child, plans[child].node.owner, child_slots[child],
        tuple(i - start if i < stop else forward_lut[i] for i in plans[child].forward_ids),
        tuple(i - start if i < stop else backward_lut[i] for i in plans[child].backward_ids),
    ) for child in node.children)
    return incoming, forward_ids, backward_ids


def count_cross_level_slots(node, output_keys, block_of, ancestors, native):
    if native and native.measure_boundary and isinstance(output_keys, array):
        return native.boundary_stats(node.id, node.stop, block_of, output_keys, ancestors)
    allowed_ancestors = set(ancestors)
    boundary_pairs = output_keys
    if isinstance(output_keys, array):
        boundary_pairs = ((key >> 32, key & 0xffffffff) for key in output_keys)
    cross_level = 0
    for i, j in boundary_pairs:
        if i < node.stop or j < node.stop:
            raise RuntimeError(f"node {node.id}: eliminated pivot remains in Schur output")
        row_node, col_node = block_of[i], block_of[j]
        if row_node not in allowed_ancestors or col_node not in allowed_ancestors:
            raise RuntimeError(f"node {node.id}: Schur output does not belong to ancestors")
        cross_level += row_node != col_node
    return cross_level


def analyze_parallel(nodes_by_id, plans, analyze, workers, log):
    # The C++ symbolic kernel releases the GIL. Submit a parent when all
    # child schedules are available, including for uneven separator trees.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(node):
            log({"event": "symbolic_submit", "node": node.id, "nI": node.stop - node.start})
            return pool.submit(analyze, node)

        pending = {submit(node) for node in nodes_by_id.values() if not node.children}
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                plan, event = future.result()
                node = plan.node
                plans[node.id] = plan
                log(event)
                if node.parent:
                    parent = nodes_by_id[node.parent]
                    if all(child in plans for child in parent.children):
                        pending.add(submit(parent))


def symbolic(nodes, permutation, entries, mode, super_width, super_extra, max_panel, audit, log,
             row_permutation=None, row_scales=None, column_scales=None, native=None, workers=1,
             *, parents, dense_root_width=0, row_major_fill=False, row_major_values=False, comm_args=None):
    nodes_by_id = {node.id: node for node in nodes}
    originals, block_of, original_to_global = assemble_region_inputs(
        nodes_by_id, permutation, row_permutation, entries, row_scales, column_scales, audit, log)

    width = super_width if mode == "supernode" else 1
    plans = {}
    tree_buffer = (ctypes.c_int * len(permutation)).from_buffer(parents) if native else None
    if dense_root_width and (not native or mode != "supernode"):
        raise ValueError("--dense-root-width requires the native symbolic backend in supernode mode")
    if row_major_fill and (not native or not native.pack):
        raise ValueError("--row-major-fill requires a native packed symbolic backend with row-major support")
    if row_major_values and (not native or not native.pack or not native.map_inputs):
        row_major_values = False
    row_layout = 2 if row_major_values else int(row_major_fill)

    def analyze(node):
        began = perf_counter()
        node_id, start, stop = node.id, node.start, node.stop
        keys, values = originals.pop(node_id)
        active = None if native else ActivePattern()
        child_inputs = None
        if native:
            child_slots = {child: array("Q", [0]) * len(plans[child].output_keys) for child in node.children}
            child_inputs = []
            for child in node.children:
                child_keys = plans[child].output_keys
                if audit:
                    child_keys = array("Q", ((row << 32) | col for row, col in child_keys))
                child_inputs.append((child_keys, child_slots[child]))
        else:
            for key in keys:
                active.insert(key >> 32, key & 0xffffffff)

            def insert_child(pair):
                i, j = pair
                if min(i, j) < start:
                    raise RuntimeError(f"child update touches an eliminated vertex at node {node_id}")
                return active.insert(i, j)

            child_slots = {child: array("Q", (insert_child(pair) for pair in plans[child].output_keys))
                           for child in node.children}
        initial = None
        if audit:
            initial = (active.slot.copy() if active is not None else
                       {(key >> 32, key & 0xffffffff): index for index, key in enumerate(keys)})
        analysis_started = perf_counter()
        if native:
            tasks, outgoing, slot_count, factor_nnz = native.schedule(
                node_id, start, stop, keys, width, super_extra, max_panel, Task,
                children=child_inputs, packed_keys=not audit,
                dense_width=dense_root_width if not node.parent else 0, row_major=row_layout,
                parents=tree_buffer)
        else:
            tasks, outgoing, slot_count, factor_nnz = reference_schedule(
                active, node_id, start, stop, width, super_extra, max_panel, parents)
        analysis_seconds = perf_counter() - analysis_started
        if audit and native:
            if native.pack and tasks.input_slots is not None:
                initial = {pair: tasks.input_slots[slot] for pair, slot in initial.items()}
            for child in node.children:
                initial.update(zip(plans[child].output_keys, child_slots[child]))
        if not audit:
            for child in node.children:
                plans[child].output_keys = ()
        del child_inputs
        initial_slots = tuple(initial.items()) if audit else ()
        output_keys, schur_slots = outgoing
        if row_major_values:
            schur_slots = native.compact_schur_slots(schur_slots)
            child_slots = {child: native.compact_schur_slots(slots) for child, slots in child_slots.items()}
        packed = tasks if native and native.pack else None
        if packed is None:
            boundary_rows = tuple(sorted({row for task in tasks for row in task.rows if row >= stop}))
            boundary_cols = tuple(sorted({col for task in tasks for col in task.cols if col >= stop}))
            levels = [[] for _ in range(max((task.level for task in tasks), default=-1) + 1)]
            for task in tasks:
                levels[task.level].append(task)
            level_widths = list(map(len, levels))
            supernodes = sum(len(task.pivots) > 1 for task in tasks)
            panel_peak = max((len(task.targets) for task in tasks), default=0)
            task_widths = [len(task.pivots) for task in tasks] if audit else None
        else:
            boundary_rows, boundary_cols = packed.boundary_rows, packed.boundary_cols
            levels = ()
            level_widths = [b - a for a, b in zip(packed.levels, packed.levels[1:])]
            supernodes, panel_peak = packed.supernodes, packed.peak_entries
            task_widths = ([task.width for task in
                            (NativeTask * packed.task_count).from_buffer_copy(packed.tasks)] if audit else None)
        incoming, forward_ids, backward_ids = triangular_routes(node, plans, child_slots, boundary_rows, boundary_cols)
        ancestors = tuple(ancestor_ids(node, nodes_by_id))
        cross_level = count_cross_level_slots(node, output_keys, block_of, ancestors, native)
        parent_owner = nodes_by_id[node.parent].owner if node.parent else -1
        plan = Plan(node, values, slot_count, tuple(map(tuple, levels)), incoming,
                    parent_owner, schur_slots,
                    tuple(range(stop - start, stop - start + len(forward_ids))),
                    forward_ids, backward_ids, boundary_rows, boundary_cols,
                    factor_nnz, output_keys, initial_slots, packed=packed)
        prepare_segments(plan, output_keys, comm_args, native)
        event = {
            "event": "symbolic", "node": node_id, "owner": node.owner, "depth": node.depth,
            "nI": stop - start, "boundary_shape": [len(boundary_rows), len(boundary_cols)],
            "parent_separator_n": len(nodes_by_id[node.parent].block) if node.parent else 0,
            "root_separator_n": len(nodes_by_id[1].block),
            "all_ancestor_separator_n": sum(len(nodes_by_id[i].block) for i in ancestors),
            "panel_peak_entries": panel_peak,
            "schur_update_products": (packed.update_products if packed is not None else
                                      sum(len(task.targets) * len(task.pivots) for task in tasks)),
            "schur_slots": len(output_keys), "schur_payload_bytes": len(output_keys) * 8,
            "schur_index_runs": len(schur_slots.runs) // 2 if isinstance(schur_slots, SlotRuns) else None,
            "incoming_schur_index_runs": [len(edge.schur_slots.runs) // 2 if isinstance(edge.schur_slots, SlotRuns)
                                          else None for edge in incoming],
            "cross_level_slots": cross_level,
            "schur_assembly": "native" if native else "python",
            "level_graph": "undirected_symbolic_fill",
            "level_count": len(level_widths),
            "max_level_width": max(level_widths, default=0),
            "parallel_levels": sum(count > 1 for count in level_widths),
            "level_widths": level_widths if audit else None,
            "task_widths": task_widths,
            "supernodes": supernodes,
            "factor_nnz": factor_nnz, "slot_count": slot_count,
            "analysis_seconds": analysis_seconds, "total_seconds": perf_counter() - began,
            "target_index_words": len(packed.targets) if packed is not None else None,
        }
        if audit:
            def parent(i, originals):
                return {"global": i, "original": originals[i], "node": block_of[i]}

            original_rows = row_permutation if row_permutation is not None else permutation
            event.update(node_vertices=node.vertices,
                         local_to_global=list(range(start, stop)),
                         local_to_original=node.block,
                         local_to_original_rows=original_rows[start:stop],
                         boundary_rows=[parent(i, original_rows) for i in plan.boundary_rows],
                         boundary_cols=[parent(i, permutation) for i in plan.boundary_cols],
                         output_keys=output_keys, original_entries=len(values),
                         child_keys={child: plans[child].output_keys for child in node.children})
        return plan, event

    if native and workers > 1 and len(nodes) > 1:
        analyze_parallel(nodes_by_id, plans, analyze, workers, log)
    else:
        for node in nodes:
            plan, event = analyze(node)
            plans[node.id] = plan
            log(event)
    return plans, original_to_global


def ancestor_ids(node, nodes_by_id):
    parent = node.parent
    while parent:
        yield parent
        parent = nodes_by_id[parent].parent
