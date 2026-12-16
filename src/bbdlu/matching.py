"""Match original rows to columns (C++ MC64 + dual scaling) before partitioning."""

from array import array
from collections import deque

from .csc import CapturedMatrix


def maximum_matching(adjacency, initial=()):
    """Return both directions of a maximum matching, extending a valid seed."""
    left = dict(initial)
    right = {row: col for col, row in left.items()}
    candidates = [col for col in adjacency if col not in left]
    extend_matching(adjacency, candidates, left, right, left.get, right.get, None)
    return left, right


def extend_matching(adjacency, candidates, left, right, row_for, col_for, absent):
    added = 0
    for col in candidates:
        for row in adjacency[col]:
            if col_for(row) == absent:
                left[col], right[row] = row, col
                added += 1
                break
    for root in candidates:
        if row_for(root) != absent:
            continue
        previous = {root: None}
        queue = deque([root])
        while queue:
            col = queue.popleft()
            for row in adjacency[col]:
                owner = col_for(row)
                if owner == absent:
                    while col is not None:
                        old_row = row_for(col)
                        left[col], right[row] = row, col
                        row, col = old_row, previous[col]
                    queue.clear()
                    added += 1
                    break
                if owner not in previous:
                    previous[owner] = col
                    queue.append(owner)
    return added


class CapturedAdjacency:
    def __init__(self, matrix, scales):
        self.matrix = matrix
        self.scales = scales

    def __getitem__(self, col):
        entries = self.matrix.column_entries(col)
        entries.sort(key=lambda entry: (-abs(entry[1]) / self.scales[entry[0]], entry[0]))
        return [row for row, _ in entries]


def match_diagonal(size, entries, floor, log, diag_tol=1e-3, force=False):
    """Return the original row paired with each original column and any scaling."""
    compact = isinstance(entries, CapturedMatrix)
    if compact and hasattr(entries.lib, "bbd_csc_mc64_match"):
        row_for_col, row_scales, col_scales, moved, status = entries.mc64_match(
            floor, diag_tol=diag_tol, force=force)
        if status == 0:
            return None, None, None
        if status == 1:
            log({"event": "diagonal_matching", "moved_rows": 0, "method": "ruiz",
                 "row_scaling": "ruiz", "column_scaling": "ruiz"})
            return None, row_scales, col_scales
        log({"event": "diagonal_matching", "moved_rows": moved, "method": "mc64",
             "row_scaling": "mc64_dual", "column_scaling": "mc64_dual"})
        if not moved:
            return None, row_scales, col_scales
        return row_for_col, row_scales, col_scales

    if compact:
        diagonal, row_scales, column_scales = entries.pivot_data()
        col_max = [0.0] * size
        for col in range(size):
            for pos in range(entries.offsets[col], entries.offsets[col + 1]):
                mag = abs(entries.values[pos])
                if mag > col_max[col]:
                    col_max[col] = mag
    else:
        diagonal = [abs(entries.get((v, v), 0.0)) for v in range(size)]
        row_scales = [0.0] * size
        col_max = [0.0] * size
        for (row, col), value in entries.items():
            mag = abs(value)
            if mag > row_scales[row]:
                row_scales[row] = mag
            if mag > col_max[col]:
                col_max[col] = mag

    strong_diag = (not force) and all(
        diagonal[v] > floor
        and diagonal[v] >= diag_tol * row_scales[v]
        and diagonal[v] >= diag_tol * col_max[v]
        for v in range(size)
    )
    if strong_diag:
        pos_rows = [v for v in row_scales if v > 0.0]
        pos_cols = [v for v in col_max if v > 0.0]
        if (pos_rows and pos_cols and max(pos_rows) / min(pos_rows) <= 1e6
                and max(pos_cols) / min(pos_cols) <= 1e6):
            return None, None, None

    if compact:
        adjacency = CapturedAdjacency(entries, row_scales)
        unseeded = array("i", (
            col for col, value in enumerate(diagonal)
            if value <= floor or value < diag_tol * row_scales[col] or value < diag_tol * col_max[col]
        ))
        row_for_col = array("i", range(size))
        for col in unseeded:
            row_for_col[col] = -1
        col_for_row = array("i", row_for_col)
        matched = size - len(unseeded) + extend_matching(
            adjacency, unseeded, row_for_col, col_for_row,
            row_for_col.__getitem__, col_for_row.__getitem__, -1)
    else:
        adjacency = {col: [] for col in range(size)}
        for (row, col), value in entries.items():
            adjacency[col].append(row)
        column_scales = [0.0] * size
        for col, rows in adjacency.items():
            strengths = {row: abs(entries[row, col]) / row_scales[row] for row in rows if row_scales[row] > 0.0}
            column_scales[col] = max(strengths.values(), default=0.0)
            rows.sort(key=lambda row: (-strengths.get(row, 0.0), row))
        seed = (
            (col, col) for col, value in enumerate(diagonal)
            if value > floor and value >= diag_tol * row_scales[col] and value >= diag_tol * col_max[col]
        )
        row_for_col, _ = maximum_matching(adjacency, seed)
        matched = len(row_for_col)
    if matched != size:
        raise ArithmeticError(f"structurally singular matrix: matched {matched} of {size} columns")
    if any(value == 0.0 for value in column_scales):
        raise ArithmeticError("column scaling underflowed after row equilibration")

    moved = sum(row_for_col[col] != col for col in range(size))
    log({"event": "diagonal_matching", "moved_rows": moved,
         "row_scaling": "max_entry", "column_scaling": "max_scaled_entry"})
    if not moved:
        return None, row_scales, column_scales
    if not compact:
        row_for_col = tuple(row_for_col[col] for col in range(size))
    return row_for_col, row_scales, column_scales
