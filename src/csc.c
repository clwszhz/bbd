#include "bbdlu_csc.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void bbd_csc_free(BbdCsc *matrix)
{
    free(matrix->p);
    free(matrix->i);
    free(matrix->a);
    free(matrix->b);
    *matrix = (BbdCsc){0};
}

void bbd_inverse_order(int n, const int *order, int *inverse)
{
    for (int id = 0; id < n; ++id)
        inverse[order[id]] = id;
}

int bbd_unpermute_solution_block(int n, int start, int count, const int *order,
                                 const double *block, const double *column_scale, double *out)
{
    if (start < 0 || start > n || count < 0 || count > n - start)
        return -1;
    for (int i = 0; i < count; ++i) {
        int column = order[start + i];
        if (column < 0 || column >= n || !isnan(out[column]))
            return -1;
        double value = column_scale ? block[i] / column_scale[column] : block[i];
        if (!isfinite(value))
            return -1;
        out[column] = value;
    }
    return 0;
}

void bbd_count_region_entries(int n, const int *p, const int *rows, const int *row_order,
                              const int *col_order, const int *region, size_t *counts)
{
    for (int col = 0; col < n; ++col) {
        int j = col_order[col];
        for (int k = p[col]; k < p[col + 1]; ++k) {
            int i = row_order[rows[k]];
            ++counts[region[i < j ? i : j]];
        }
    }
}

int bbd_pack_region_entries(int n, const int *p, const int *rows, const double *a,
                            const int *row_order, const int *col_order, const int *region,
                            const double *row_scale, const double *col_scale, int groups,
                            unsigned long long *const *keys, double *const *values)
{
    size_t *cursor = calloc((size_t)groups, sizeof(*cursor));
    if (!cursor)
        return -1;
    for (int col = 0; col < n; ++col) {
        int j = col_order[col];
        for (int k = p[col]; k < p[col + 1]; ++k) {
            int row = rows[k];
            int i = row_order[row];
            int owner = region[i < j ? i : j];
            size_t at = cursor[owner]++;
            keys[owner][at] = (unsigned long long)i << 32 | (unsigned int)j;
            values[owner][at] = row_scale ? (a[k] / row_scale[row]) / col_scale[col] : a[k];
        }
    }
    free(cursor);
    return 0;
}

int bbd_csc_compact(int n, int stored, int *p, int *rows, double *values, const double *rhs)
{
    if (n <= 0 || stored < 0 || p[0] != 0 || p[n] != stored)
        return -1;
    int out = 0;
    for (int col = 0; col < n; ++col) {
        int begin = p[col], end = p[col + 1];
        if (begin < 0 || begin > end || end > stored || !isfinite(rhs[col]))
            return -1;
        p[col] = out;
        int previous = -1;
        for (int j = begin; j < end; ++j) {
            int row = rows[j];
            double value = values[j];
            if (row <= previous || row >= n || !isfinite(value))
                return -1;
            previous = row;
            if (value != 0.0) {
                rows[out] = row;
                values[out++] = value;
            }
        }
    }
    p[n] = out;
    return out;
}

void bbd_csc_pivot_data(int n, const int *p, const int *rows, const double *values,
                        double *diagonal, double *row_scale, double *col_scale)
{
    for (int col = 0; col < n; ++col) {
        for (int j = p[col]; j < p[col + 1]; ++j) {
            int row = rows[j];
            double magnitude = fabs(values[j]);
            row_scale[row] = fmax(row_scale[row], magnitude);
            if (row == col)
                diagonal[col] = magnitude;
        }
    }
    for (int col = 0; col < n; ++col)
        for (int j = p[col]; j < p[col + 1]; ++j)
            col_scale[col] = fmax(col_scale[col], fabs(values[j]) / row_scale[rows[j]]);
}

int bbd_csc_to_csr(const BbdCsc *matrix, int *p, int *cols, double *values)
{
    int *cursor = malloc((size_t)matrix->n * sizeof(*cursor));
    if (!cursor)
        return -1;
    memset(p, 0, ((size_t)matrix->n + 1) * sizeof(*p));
    for (int j = 0; j < matrix->nnz; ++j)
        ++p[matrix->i[j] + 1];
    for (int row = 0; row < matrix->n; ++row) {
        p[row + 1] += p[row];
        cursor[row] = p[row];
    }
    for (int col = 0; col < matrix->n; ++col) {
        for (int j = matrix->p[col]; j < matrix->p[col + 1]; ++j) {
            int at = cursor[matrix->i[j]]++;
            cols[at] = col;
            if (values)
                values[at] = matrix->a[j];
        }
    }
    free(cursor);
    return 0;
}

int bbd_csc_read(const char *path, BbdCsc *matrix)
{
    const uint16_t little_endian = 1;
    if (*(const unsigned char *)&little_endian != 1 || sizeof(int) != 4 || sizeof(double) != 8)
        return -1;

    *matrix = (BbdCsc){0};
    FILE *file = fopen(path, "rb");
    if (!file)
        return -1;

    uint64_t header[2];
    if (fread(header, sizeof(*header), 2, file) != 2 || header[0] == 0
        || header[0] >= INT_MAX || header[1] > INT_MAX)
        goto invalid;
    const size_t n = header[0], nnz = header[1];
    matrix->p = malloc((n + 1) * sizeof(*matrix->p));
    matrix->i = malloc((nnz + 1) * sizeof(*matrix->i));
    matrix->a = malloc((nnz + 1) * sizeof(*matrix->a));
    matrix->b = malloc(n * sizeof(*matrix->b));
    if (!(matrix->p && matrix->i && matrix->a && matrix->b)
        || fread(matrix->p, sizeof(*matrix->p), n + 1, file) != n + 1
        || fread(matrix->i, sizeof(*matrix->i), nnz, file) != nnz
        || fread(matrix->a, sizeof(*matrix->a), nnz, file) != nnz
        || fread(matrix->b, sizeof(*matrix->b), n, file) != n
        || fgetc(file) != EOF || ferror(file) || matrix->p[0] != 0 || matrix->p[n] != (int)nnz)
        goto invalid;

    int out = bbd_csc_compact((int)n, (int)nnz, matrix->p, matrix->i, matrix->a, matrix->b);
    if (out < 0)
        goto invalid;
    matrix->n = (int)n;
    matrix->nnz = out;
    fclose(file);
    return 0;

invalid:
    fclose(file);
    bbd_csc_free(matrix);
    return -1;
}

static void accumulate_defect(const BbdCsc *matrix, const double *x, long double *error, double *row_sum)
{
    for (int row = 0; row < matrix->n; ++row)
        error[row] = matrix->b[row];
    for (int col = 0; col < matrix->n; ++col) {
        for (int j = matrix->p[col]; j < matrix->p[col + 1]; ++j) {
            int row = matrix->i[j];
            error[row] -= (long double)matrix->a[j] * x[col];
            if (row_sum)
                row_sum[row] += fabs(matrix->a[j]);
        }
    }
}

int bbd_csc_defect(const BbdCsc *matrix, const double *x, double *out)
{
    long double *error = malloc((size_t)matrix->n * sizeof(*error));
    if (!error)
        return -1;
    accumulate_defect(matrix, x, error, NULL);
    int status = 0;
    for (int row = 0; row < matrix->n; ++row) {
        out[row] = (double)error[row];
        if (!isfinite(out[row]))
            status = -1;
    }
    free(error);
    return status;
}

int bbd_csc_residual(const BbdCsc *matrix, const double *x, double *relative, double *backward)
{
    const int n = matrix->n;
    long double *error = malloc((size_t)n * sizeof(*error));
    double *row_sum = calloc((size_t)n, sizeof(*row_sum));
    if (!error || !row_sum) {
        free(error);
        free(row_sum);
        return -1;
    }
    double x_norm = 0.0, rhs_norm = 0.0, a_norm = 0.0;
    long double residual = 0.0L;
    int status = -1;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i]))
            goto finished;
        x_norm = fmax(x_norm, fabs(x[i]));
        rhs_norm = fmax(rhs_norm, fabs(matrix->b[i]));
    }
    accumulate_defect(matrix, x, error, row_sum);
    for (int i = 0; i < n; ++i) {
        a_norm = fmax(a_norm, row_sum[i]);
        residual = fmaxl(residual, fabsl(error[i]));
    }
    long double scale = (long double)a_norm * x_norm + rhs_norm;
    *relative = (double)(rhs_norm ? residual / rhs_norm : residual);
    *backward = (double)(scale ? residual / scale : residual);
    status = 0;

finished:
    free(row_sum);
    free(error);
    return status;
}

void bbd_vector_add_indexed(int count, double *values, const int *slots, const double *delta)
{
    for (int i = 0; i < count; ++i)
        values[slots[i]] += delta[i];
}

void bbd_vector_gather_indexed(int count, const double *values, const int *slots, double *out)
{
    for (int i = 0; i < count; ++i)
        out[i] = values[slots[i]];
}

void bbd_vector_axpy_inplace(int count, double *dst, const double *src)
{
    for (int i = 0; i < count; ++i)
        dst[i] += src[i];
}

void bbd_vector_scale_gather(int count, const double *src, const int *indices,
                             const double *scales, double *out)
{
    if (scales) {
        for (int i = 0; i < count; ++i) {
            int idx = indices[i];
            out[i] = src[idx] / scales[idx];
        }
    } else {
        for (int i = 0; i < count; ++i)
            out[i] = src[indices[i]];
    }
}

double bbd_vector_max_abs(int count, const double *values)
{
    double best = 0.0;
    for (int i = 0; i < count; ++i) {
        double mag = fabs(values[i]);
        if (mag > best)
            best = mag;
    }
    return best;
}

static int find_sorted_row(const int *rows, int begin, int end, int target)
{
    int low = begin, high = end;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (rows[mid] < target)
            low = mid + 1;
        else
            high = mid;
    }
    return low < end && rows[low] == target ? low : -1;
}

int bbd_btf_solve_small_block(int bsize, const int *p, const int *rows, const double *a,
                              const int *block_cols, const int *row_for_col,
                              const double *row_scale, const double *col_scale,
                              const double *rhs_scaled, double *x_scaled, double floor)
{
    if (bsize <= 0 || bsize > 64)
        return -1;
    if (bsize == 1) {
        int col = block_cols[0];
        int orig_row = row_for_col ? row_for_col[col] : col;
        int pos = find_sorted_row(rows, p[col], p[col + 1], orig_row);
        if (pos < 0)
            return -1;
        double val = a[pos];
        if (row_scale)
            val = (val / row_scale[orig_row]) / col_scale[col];
        if (!isfinite(val) || fabs(val) <= floor)
            return -1;
        x_scaled[0] = rhs_scaled[0] / val;
        return 0;
    }
    double mat[64 * 64];
    double rhs[64];
    int target_rows[64];
    memset(mat, 0, (size_t)bsize * (size_t)bsize * sizeof(double));
    for (int i = 0; i < bsize; ++i) {
        rhs[i] = rhs_scaled[i];
        target_rows[i] = row_for_col ? row_for_col[block_cols[i]] : block_cols[i];
    }
    for (int j = 0; j < bsize; ++j) {
        int col = block_cols[j];
        int begin = p[col], end = p[col + 1];
        double cscale = col_scale ? col_scale[col] : 1.0;
        for (int i = 0; i < bsize; ++i) {
            int orig_row = target_rows[i];
            int pos = find_sorted_row(rows, begin, end, orig_row);
            if (pos >= 0) {
                double val = a[pos];
                if (row_scale)
                    val = (val / row_scale[orig_row]) / cscale;
                mat[i * bsize + j] = val;
            }
        }
    }
    /* Gaussian elimination with partial pivoting. */
    for (int k = 0; k < bsize; ++k) {
        int best = k;
        double best_mag = fabs(mat[k * bsize + k]);
        for (int i = k + 1; i < bsize; ++i) {
            double mag = fabs(mat[i * bsize + k]);
            if (mag > best_mag) {
                best_mag = mag;
                best = i;
            }
        }
        if (!isfinite(best_mag) || best_mag <= floor)
            return -1;
        if (best != k) {
            for (int j = k; j < bsize; ++j) {
                double tmp = mat[k * bsize + j];
                mat[k * bsize + j] = mat[best * bsize + j];
                mat[best * bsize + j] = tmp;
            }
            double tmp = rhs[k];
            rhs[k] = rhs[best];
            rhs[best] = tmp;
        }
        double piv = mat[k * bsize + k];
        for (int i = k + 1; i < bsize; ++i) {
            double mult = mat[i * bsize + k] / piv;
            if (mult == 0.0)
                continue;
            for (int j = k + 1; j < bsize; ++j)
                mat[i * bsize + j] -= mult * mat[k * bsize + j];
            rhs[i] -= mult * rhs[k];
        }
    }
    for (int i = bsize - 1; i >= 0; --i) {
        double acc = rhs[i];
        for (int j = i + 1; j < bsize; ++j)
            acc -= mat[i * bsize + j] * x_scaled[j];
        x_scaled[i] = acc / mat[i * bsize + i];
    }
    return 0;
}

void bbd_btf_offdiag_update(int n, const int *p, const int *rows, const double *a,
                            const int *row_to_global, const int *col_for_global,
                            const double *row_scale, const double *col_scale,
                            int src_start, int src_stop, const double *x_src,
                            int dst_stop, double *rhs_global)
{
    (void)n;
    for (int g = src_start; g < src_stop; ++g) {
        double xval = x_src[g - src_start];
        if (xval == 0.0)
            continue;
        int orig_col = col_for_global[g];
        double scaled_x = col_scale ? (xval / col_scale[orig_col]) : xval;
        for (int k = p[orig_col]; k < p[orig_col + 1]; ++k) {
            int orig_row = rows[k];
            int row_g = row_to_global[orig_row];
            if (row_g < dst_stop) {
                double aval = row_scale ? (a[k] / row_scale[orig_row]) : a[k];
                rhs_global[row_g] -= aval * scaled_x;
            }
        }
    }
}

int bbd_btf_solve_range(int n, const int *p, const int *rows, const double *a,
                        const int *perm, const int *block_ptr,
                        const int *row_for_col, const int *row_to_global,
                        const double *row_scale, const double *col_scale,
                        int k_lo, int k_hi, double *rhs_global, double *x_global,
                        double floor)
{
    for (int k = k_hi; k >= k_lo; --k) {
        int bstart = block_ptr[k];
        int bstop = block_ptr[k + 1];
        int bsize = bstop - bstart;
        if (bbd_btf_solve_small_block(bsize, p, rows, a, perm + bstart, row_for_col,
                                      row_scale, col_scale, rhs_global + bstart,
                                      x_global + bstart, floor) != 0)
            return -1;
        if (bstart > 0) {
            bbd_btf_offdiag_update(n, p, rows, a, row_to_global, perm,
                                   row_scale, col_scale, bstart, bstop,
                                   x_global + bstart, bstart, rhs_global);
        }
    }
    return 0;
}

/* Streaming vector operations for the small GMRES refinement basis. */
double bbd_vector_dot(int n, const double *a, const double *b)
{
    long double sum = 0.0L;
    for (int i = 0; i < n; ++i) sum += (long double)a[i] * b[i];
    return (double)sum;
}

void bbd_vector_scale(int n, double *a, double scale)
{
    for (int i = 0; i < n; ++i) a[i] *= scale;
}

void bbd_vector_axpy_scaled(int n, double *dst, const double *src, double scale)
{
    for (int i = 0; i < n; ++i) dst[i] += scale * src[i];
}

void bbd_solution_gather(int count, const int *order, const double *x,
                         const double *scales, double *out)
{
    for (int i = 0; i < count; ++i) {
        int j = order[i];
        out[i] = scales ? x[j] * scales[j] : x[j];
    }
}
