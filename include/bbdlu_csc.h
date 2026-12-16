#ifndef BBDLU_CSC_H
#define BBDLU_CSC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n;
    int nnz;
    int *p;
    int *i;
    double *a;
    double *b;
} BbdCsc;

/* Read the little-endian circuit capture format, dropping stored zero entries. */
int bbd_csc_read(const char *path, BbdCsc *matrix);
/* Read a real/integer/pattern Matrix Market coordinate file directly into sorted CSC. */
int bbd_mtx_read(const char *path, BbdCsc *matrix);
int bbd_csc_compact(int n, int stored, int *p, int *rows, double *values, const double *rhs);
void bbd_csc_pivot_data(int n, const int *p, const int *rows, const double *values,
                        double *diagonal, double *row_scale, double *col_scale);
/* MC64 maximum-product weighted matching + dual equilibration.
 * Returns 0 on success (status_out: 0=skipped/identity, 1=scaled-only, 2=matched+scaled),
 * -2 if structurally singular (moved_out receives matched count), -1 on allocation/input error. */
int bbd_csc_mc64_match(int n, const int *p, const int *rows, const double *values,
                       double floor, double diag_tol, int force,
                       int *row_for_col, double *row_scale, double *col_scale,
                       int *moved_out, int *status_out);
/* Tarjan SCC Block Triangular Form (block upper triangular) on the matched directed graph.
 * If row_for_col is NULL, uses identity matching. Outputs perm[0..n-1] (block-ordered original
 * pair/column IDs) and block_ptr[0..num_blocks]. Returns 0 on success. */
int bbd_csc_btf(int n, const int *p, const int *rows, const int *row_for_col,
                int *perm, int *block_ptr, int *num_blocks);
int bbd_csc_graph(int n, const int *p, const int *rows, int *offsets, int *edges);
/* Symmetrize after mapping each original row to its paired column. */
int bbd_csc_graph_matched(int n, const int *p, const int *rows, const int *row_to_pair,
                          int *offsets, int *edges);
long long bbd_graph_extract_upper(const int *offsets, int count, const int *vertices);
int bbd_graph_extract(int n, const int *offsets, const int *edges, int count, const int *vertices,
                      int *local_offsets, int *local_indices);
/* Worker-private workspace initialized to -1. Restore mapped entries before returning. */
int bbd_graph_extract_workspace(int n, const int *offsets, const int *edges, int count,
                                const int *vertices, int *local_offsets, int *local_indices, int *mapping);
/* Partition vertices into kept (deg <= threshold) and hubs (deg > threshold). */
int bbd_graph_peel_hubs(const int *offsets, int count, const int *vertices, int threshold,
                        int *kept, int *hubs, int *hub_count);
int bbd_graph_check_separator(int n, const int *offsets, const int *edges, const int *parts, int expected);
int bbd_graph_group_separator(int n, const int *offsets, const int *edges, const int *parts, int expected,
                              const int *vertices, int *grouped, int *boundaries);
/* Cover the k-way cut using maximum remaining cut degree, then group interiors
 * [0,k) and the single separator k. boundaries has k+2 entries. Returns 0 on
 * success, -1 on allocation failure, -2 on invalid labels or separation. */
int bbd_graph_flat_separator(int n, const int *offsets, const int *edges, int k,
                             const int *parts, const int *vertices, int *grouped,
                             int *boundaries, long long *cut_edges);
int bbd_graph_check_order(int n, const int *order);
int bbd_graph_elimination_tree(int n, const int *offsets, const int *edges,
                               const int *order, int *parents);
/* Pass NULL for values to transpose only the structural indices. */
int bbd_csc_to_csr(const BbdCsc *matrix, int *p, int *cols, double *values);
void bbd_inverse_order(int n, const int *order, int *inverse);
/* Unpermute a contiguous solution block into an output initialized to NaNs. */
int bbd_unpermute_solution_block(int n, int start, int count, const int *order,
                                 const double *block, const double *column_scale, double *out);
void bbd_count_region_entries(int n, const int *p, const int *rows, const int *row_order,
                              const int *col_order, const int *region, size_t *counts);
int bbd_pack_region_entries(int n, const int *p, const int *rows, const double *a,
                            const int *row_order, const int *col_order, const int *region,
                            const double *row_scale, const double *col_scale, int groups,
                            unsigned long long *const *keys, double *const *values);
void bbd_csc_free(BbdCsc *matrix);
int bbd_csc_residual(const BbdCsc *matrix, const double *x, double *relative, double *backward);
int bbd_csc_defect(const BbdCsc *matrix, const double *x, double *out);
/* Fast C vector helpers for triangular solve and iterative refinement. */
void bbd_vector_add_indexed(int count, double *values, const int *slots, const double *delta);
void bbd_vector_gather_indexed(int count, const double *values, const int *slots, double *out);
double bbd_vector_dot(int n, const double *a, const double *b);
void bbd_vector_scale(int n, double *a, double scale);
void bbd_vector_axpy_scaled(int n, double *dst, const double *src, double scale);
void bbd_solution_gather(int count, const int *order, const double *x,
                         const double *scales, double *out);
void bbd_vector_axpy_inplace(int count, double *dst, const double *src);
void bbd_vector_scale_gather(int count, const double *src, const int *indices,
                             const double *scales, double *out);
double bbd_vector_max_abs(int count, const double *values);
/* Solve 1x1 and small BTF diagonal blocks and apply off-diagonal SpMV updates in C. */
int bbd_btf_solve_small_block(int bsize, const int *p, const int *rows, const double *a,
                              const int *block_cols, const int *row_for_col,
                              const double *row_scale, const double *col_scale,
                              const double *rhs_scaled, double *x_scaled, double floor);
/* Compute y[row_idx] -= A[orig_row, orig_col] * x[col_idx] for off-diagonal BTF coupling. */
void bbd_btf_offdiag_update(int n, const int *p, const int *rows, const double *a,
                            const int *row_to_global, const int *col_for_global,
                            const double *row_scale, const double *col_scale,
                            int src_start, int src_stop, const double *x_src,
                            int dst_stop, double *rhs_global);
/* Solve a contiguous range of small BTF blocks [k_hi .. k_lo] (all size <= 64) in C. */
int bbd_btf_solve_range(int n, const int *p, const int *rows, const double *a,
                        const int *perm, const int *block_ptr,
                        const int *row_for_col, const int *row_to_global,
                        const double *row_scale, const double *col_scale,
                        int k_lo, int k_hi, double *rhs_global, double *x_global,
                        double floor);

#ifdef __cplusplus
}
#endif

int bbd_graph_column_counts(int n, const int *offsets, const int *edges,
                            const int *order, const int *parents, int *counts);

#endif
