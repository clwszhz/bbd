"""Independent small-matrix Schur oracle using dense partial-pivoting solves."""

import math


def partial_pivot_solve(matrix, rhs):
    n = len(rhs)
    for k in range(n):
        swap = max(range(k, n), key=lambda row: abs(matrix[row][k]))
        if matrix[swap][k] == 0:
            raise ArithmeticError("singular I×I matrix in Schur audit")
        matrix[k], matrix[swap] = matrix[swap], matrix[k]
        rhs[k], rhs[swap] = rhs[swap], rhs[k]
        for i in range(k + 1, n):
            multiplier = matrix[i][k] / matrix[k][k]
            for j in range(k + 1, n):
                matrix[i][j] -= multiplier * matrix[k][j]
            rhs[i] -= multiplier * rhs[k]
    for i in reversed(range(n)):
        rhs[i] = (rhs[i] - math.fsum(matrix[i][j] * rhs[j] for j in range(i + 1, n))) / matrix[i][i]
    return rhs


def verify_schur(plan, initial, out):
    start, stop = plan.node.start, plan.node.stop
    interior = range(start, stop)
    row_ids = {i for (i, j), value in initial.items() if i >= stop > j and value}
    col_ids = {j for (i, j), value in initial.items() if j >= stop > i and value}
    dense = [[initial.get((i, j), 0.0) for j in interior] for i in interior]
    solves = {
        col: partial_pivot_solve([row.copy() for row in dense],
                                [initial.get((i, col), 0.0) for i in interior])
        for col in col_ids
    }
    candidates = set(plan.output_keys)
    candidates.update((i, j) for i, j in initial if i >= stop and j >= stop)
    candidates.update((i, j) for i in row_ids for j in col_ids)
    actual = dict(zip(plan.output_keys, out))
    max_error, scale = 0.0, 0.0
    for i, j in candidates:
        expected = initial.get((i, j), 0.0)
        if i in row_ids and j in col_ids:
            expected -= math.fsum(initial.get((i, k), 0.0) * x for k, x in zip(interior, solves[j]))
        error = abs(actual.get((i, j), 0.0) - expected)
        if not math.isfinite(error):
            raise ArithmeticError(f"non-finite Schur audit result at node {plan.node.id}")
        max_error = max(error, max_error)
        scale = max(abs(expected), scale)
    if not math.isfinite(max_error) or max_error > 1e-11 * max(scale, 1):
        raise ArithmeticError(f"Schur oracle mismatch at node {plan.node.id}: error={max_error:.4g}")
    return max_error
