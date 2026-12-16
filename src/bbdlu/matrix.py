"""Matrix Market input and reproducible regression fixtures."""

from collections import defaultdict
from array import array
import ctypes as ct
import gzip
import math
import struct
import sys

from .csc import CapturedMatrix, CscView, view


def read_matrix_native(path, library):
    """Read an uncompressed Matrix Market file directly into CapturedMatrix via C++."""
    if not library or str(path).endswith(".gz"):
        return None
    lib = ct.CDLL(library)
    reader = getattr(lib, "bbd_mtx_read", None)
    freer = getattr(lib, "bbd_csc_free", None)
    if reader is None or freer is None:
        return None
    reader.argtypes = (ct.c_char_p, ct.POINTER(CscView))
    reader.restype = ct.c_int
    freer.argtypes = (ct.POINTER(CscView),)
    freer.restype = None
    mat = CscView()
    if reader(str(path).encode("utf-8"), ct.byref(mat)) != 0:
        raise ValueError(f"failed to parse Matrix Market file: {path}")
    try:
        n, nnz = mat.n, mat.nnz
        offsets = array("i", [0]) * (n + 1)
        rows = array("i", [0]) * nnz
        values = array("d", [0.0]) * nnz
        rhs = array("d", [0.0]) * n
        ct.memmove(ct.addressof(view(offsets, ct.c_int)), mat.p, (n + 1) * 4)
        if nnz:
            ct.memmove(ct.addressof(view(rows, ct.c_int)), mat.rows, nnz * 4)
            ct.memmove(ct.addressof(view(values, ct.c_double)), mat.values, nnz * 8)
        ct.memmove(ct.addressof(view(rhs, ct.c_double)), mat.rhs, n * 8)
    finally:
        freer(ct.byref(mat))
    return n, CapturedMatrix(lib, offsets, rows, values, rhs, already_compacted=True), rhs


def read_matrix(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        banner = stream.readline().lower().split()
        if len(banner) != 5 or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]:
            raise ValueError("expected Matrix Market coordinate input")
        field, symmetry = banner[3:]
        if field not in {"real", "integer", "pattern"} or symmetry not in {
            "general", "symmetric", "skew-symmetric"
        }:
            raise ValueError(f"unsupported Matrix Market format: {field} {symmetry}")
        lines = (line.split() for line in stream if line.strip() and not line.lstrip().startswith("%"))
        dimensions = next(lines, ())
        if len(dimensions) != 3:
            raise ValueError("missing or invalid Matrix Market dimensions")
        n, cols, expected = map(int, dimensions)
        if n < 1 or n != cols or expected < 0:
            raise ValueError("expected a nonempty square matrix and nonnegative entry count")
        entries = defaultdict(float)
        seen = 0
        for entry in lines:
            if len(entry) != (2 if field == "pattern" else 3):
                raise ValueError(f"invalid Matrix Market entry {seen + 1}")
            row, col = (int(token) - 1 for token in entry[:2])
            value = 1.0 if field == "pattern" else float(entry[2])
            if not (0 <= row < n and 0 <= col < n and math.isfinite(value)):
                raise ValueError(f"invalid Matrix Market entry {seen + 1}")
            entries[row, col] += value
            if row != col and symmetry != "general":
                entries[col, row] += value if symmetry == "symmetric" else -value
            if row == col and symmetry == "skew-symmetric" and value:
                raise ValueError("nonzero diagonal in skew-symmetric matrix")
            seen += 1
        if seen != expected or any(not math.isfinite(value) for value in entries.values()):
            raise ValueError("invalid Matrix Market entry count or duplicate sum")
    return n, {key: value for key, value in entries.items() if value}


def read_circuit_cache(path, library=None):
    """Read the validated capture's CSC matrix and original paired RHS."""
    with path.open("rb") as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError("truncated circuit CSC header")
        n, stored = struct.unpack("<QQ", header)
        if not 1 <= n < 2**31 or stored >= 2**31 or path.stat().st_size != 20 + 12 * (n + stored):
            raise ValueError("invalid circuit CSC dimensions or file length")
        offsets, rows, values, rhs = array("i"), array("i"), array("d"), array("d")
        for data, count in ((offsets, n + 1), (rows, stored), (values, stored), (rhs, n)):
            data.fromfile(stream, count)
            if sys.byteorder == "big":
                data.byteswap()
    if library:
        lib = ct.CDLL(library)
        if all(hasattr(lib, method) for method in ("bbd_csc_compact", "bbd_csc_pivot_data", "bbd_graph_extract")):
            return n, CapturedMatrix(lib, offsets, rows, values, rhs), rhs
    if offsets[0] != 0 or offsets[-1] != stored or any(not math.isfinite(value) for value in rhs):
        raise ValueError("invalid circuit CSC offsets or RHS")
    entries = {}
    for col in range(n):
        first, last = offsets[col], offsets[col + 1]
        if not 0 <= first <= last <= stored:
            raise ValueError(f"invalid circuit CSC column offset at column {col}")
        previous = -1
        for pos in range(first, last):
            row, value = rows[pos], values[pos]
            if not previous < row < n or not math.isfinite(value):
                raise ValueError(f"invalid or unsorted circuit CSC entry at column {col}")
            previous = row
            if value:
                entries[row, col] = value
    return n, entries, rhs


def grid(side, asymmetric):
    entries = {}
    for row in range(side):
        for col in range(side):
            vertex = row * side + col
            if col + 1 < side:
                entries[vertex, vertex + 1] = -0.8 if asymmetric else -1.0
                if not asymmetric or (row + col) % 3:
                    entries[vertex + 1, vertex] = -1.3 if asymmetric else -1.0
            if row + 1 < side:
                entries[vertex + side, vertex] = -1.1 if asymmetric else -1.0
                if not asymmetric or (row + col) % 4:
                    entries[vertex, vertex + side] = -0.6 if asymmetric else -1.0
            if asymmetric and row + 1 < side and col + 1 < side and (row + col) % 3 == 1:
                entries[vertex + side + 1, vertex] = 0.2
            entries[vertex, vertex] = (5.0 + (vertex % 7) * 0.17) if asymmetric else 5.0
    return side * side, entries


def write_matrix(path, n, entries):
    with open(path, "w", encoding="ascii") as output:
        print("%%MatrixMarket matrix coordinate real general", file=output)
        print(n, n, len(entries), file=output)
        for (row, col), value in sorted(entries.items()):
            print(row + 1, col + 1, format(value, ".17g"), file=output)


def inverse_order(permutation):
    inverse = [0] * len(permutation)
    for global_id, vertex in enumerate(permutation):
        inverse[vertex] = global_id
    return inverse


def symmetric_graph(n, entries, row_for_col=None):
    """Symmetrize the matched structure, labeling each pair by its original column."""
    if isinstance(entries, CapturedMatrix):
        row_to_pair = entries.inverse_order(row_for_col) if row_for_col is not None else None
        return entries.symmetric_graph(row_to_pair)
    if row_for_col is not None:
        row_to_pair = inverse_order(row_for_col)
        coordinates = ((row_to_pair[row], col) for row, col in entries)
    else:
        coordinates = iter(entries)
    graph = [set() for _ in range(n)]
    for row, col in coordinates:
        if row != col:
            graph[row].add(col)
            graph[col].add(row)
    return graph


def exact_problem(n, entries):
    solution = [1 + ((index * 7) % 31 - 15) / 32 for index in range(n)]
    return solution, matvec(n, entries, solution)


def matvec(n, entries, vector):
    rows = [[] for _ in range(n)]
    for (row, col), value in entries.items():
        rows[row].append(value * vector[col])
    return [math.fsum(row) for row in rows]


def read_vector(path, n):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        first = stream.readline()
        if first.lstrip().lower().startswith("%%matrixmarket"):
            header = first.lower().split()
            if header not in (["%%matrixmarket", "matrix", "array", "real", "general"],
                              ["%%matrixmarket", "matrix", "array", "integer", "general"]):
                raise ValueError("expected a real Matrix Market array vector")
            lines = (line for line in stream if line.strip() and not line.lstrip().startswith("%"))
            if next(lines, "").split() != [str(n), "1"]:
                raise ValueError(f"expected a Matrix Market vector of size {n}x1")
            values = [float(value) for line in lines for value in line.split()]
        else:
            values = [float(value) for value in first.split()]
            values.extend(float(value) for line in stream for value in line.split())
    if len(values) != n or any(not math.isfinite(value) for value in values):
        raise ValueError(f"expected {n} finite RHS values")
    return values


def residual(n, entries, rhs, expected, solution):
    if isinstance(entries, CapturedMatrix):
        error, relative, backward = entries.residual(rhs, solution)
        return {"residual_inf": error, "relative_residual": relative, "backward_error": backward,
                "forward_error_inf": None}
    ax = matvec(n, entries, solution)
    error = max(abs(got - want) for got, want in zip(ax, rhs))
    row_norm = [0.0] * n
    for (row, _), value in entries.items():
        row_norm[row] += abs(value)
    max_rhs = max(map(abs, rhs))
    max_solution = max(map(abs, solution))
    backward_scale = max(row_norm) * max_solution + max_rhs
    forward = (max(abs(got - want) for got, want in zip(solution, expected))
               if expected is not None else None)
    return {
        "residual_inf": error,
        "relative_residual": error / max_rhs if max_rhs else error,
        "backward_error": error / backward_scale if backward_scale else error,
        "forward_error_inf": forward,
    }


def defect(n, entries, rhs, solution):
    if isinstance(entries, CapturedMatrix):
        return entries.defect(rhs, solution)
    products = [[value] for value in rhs]
    for (row, col), value in entries.items():
        products[row].append(-value * solution[col])
    return array("d", map(math.fsum, products))
