/* Row-major dense work on a compact pivot block and two directed panels. */
#include "bbdlu_kernels.h"
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(BBD_USE_MKL)
#include <mkl_cblas.h>
#elif defined(BBD_USE_BLAS)
#include <cblas.h>
#endif

#ifdef BBD_HAS_LAPACKE
#define BBD_LAPACK_ROW_MAJOR 101
extern int LAPACKE_dgetrf(int matrix_layout, int m, int n, double *a, int lda, int *ipiv);
#endif
#ifdef BBD_HAS_OPENBLAS_THREADS
extern void openblas_set_num_threads(int num_threads);
#endif
#ifdef BBD_HAS_MKL_THREADS
extern void mkl_set_num_threads(int nt);
extern void mkl_set_dynamic(int flag);
#endif
#ifdef BBD_HAS_BLIS_THREADS
extern void bli_thread_set_num_threads(int64_t number_of_threads);
#endif

/* Configurable threshold pivoting ratio (1 / pivot_tol). Default tol = 1e-3. */
static double g_pivot_inv_tol = 1e3;
static int g_blas_threads = 1;
/* Written only by the main thread between concurrent phases. */
static int g_blas_resize_allowed = 1;
void bbd_set_blas_resize_allowed(int allowed) { g_blas_resize_allowed = allowed; }

void bbd_set_pivot_tolerance(double tol)
{
    if (tol > 0.0 && tol <= 1.0)
        g_pivot_inv_tol = 1.0 / tol;
    else
        g_pivot_inv_tol = 1e8;
}

void bbd_set_blas_threads(int threads)
{
    if (threads < 1)
        threads = 1;
    g_blas_threads = threads;
    (void)g_blas_threads;
#ifdef BBD_HAS_OPENBLAS_THREADS
    openblas_set_num_threads(threads);
#endif
#ifdef BBD_HAS_MKL_THREADS
    mkl_set_dynamic(0);
    mkl_set_num_threads(threads);
#endif
#ifdef BBD_HAS_BLIS_THREADS
    bli_thread_set_num_threads((int64_t)threads);
#endif
}

int bbd_get_blas_threads(void)
{
#ifdef BBD_HAS_OPENBLAS_GETTER
    extern int openblas_get_num_threads(void);
    return openblas_get_num_threads();
#elif defined(BBD_HAS_BLIS_GETTER)
    extern int64_t bli_thread_get_num_threads(void);
    return (int)bli_thread_get_num_threads();
#elif defined(BBD_HAS_MKL_GETTER)
    extern int mkl_get_max_threads(void);
    return mkl_get_max_threads();
#else
    return g_blas_threads;
#endif
}

int bbd_blas_enabled(void)
{
#ifdef BBD_USE_BLAS
    return 1;
#else
    return 0;
#endif
}

int bbd_lapack_enabled(void)
{
#ifdef BBD_HAS_LAPACKE
    return 1;
#else
    return 0;
#endif
}

/* Keep the dependency-free kernel buildable without libc development headers. */
static int valid_pivot(double value, double floor)
{
    double magnitude = __builtin_fabs(value);
    return __builtin_isfinite(value) && magnitude > floor;
}

static double pivot_candidate_limit(double value, double floor)
{
    /* Keep a valid diagonal unless a local row reduces growth beyond 1 / tol. */
    return valid_pivot(value, floor) ? __builtin_fabs(value) * g_pivot_inv_tol : floor;
}

static int apply_pivot_perturb(double *slot, double perturb, int *perturbed_count)
{
    double value = *slot;
    if (perturb <= 0.0 || !__builtin_isfinite(value))
        return 0;
    *slot = value < 0.0 ? -perturb : perturb;
    if (perturbed_count)
        ++(*perturbed_count);
    return 1;
}

static void swap_row(int count, double *a, double *b)
{
    for (int i = 0; i < count; ++i) {
        double value = a[i];
        a[i] = b[i];
        b[i] = value;
    }
}

#ifdef BBD_USE_BLAS
static void dense_trailing_update(int width, int count, int trailing, double *lower,
                                  const double *upper, int threads, int *used_threads)
{
#ifdef _OPENMP
    if (threads > 1 && trailing >= 256) {
        int cap = trailing / 64;
        int workers = threads < cap ? threads : cap;
        if (workers > 1) {
#pragma omp parallel num_threads(workers)
            {
                int thread = omp_get_thread_num(), team = omp_get_num_threads();
                int begin = (int)((long long)trailing * thread / team);
                int end = (int)((long long)trailing * (thread + 1) / team);
                double *panel = lower + (size_t)begin * width;
                if (thread == 0 && used_threads && team > *used_threads)
                    *used_threads = team;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, end - begin, trailing, count,
                            -1.0, panel, width, upper, width, 1.0, panel + count, width);
            }
            return;
        }
    }
#else
    (void)threads;
    (void)used_threads;
#endif
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, trailing, trailing, count,
                -1.0, lower, width, upper, width, 1.0, lower + count, width);
}

static int factor_dense_blocked(int width, double floor, double perturb, double *a,
                                int *pivots, int threads, int *used_threads,
                                int *perturbed_count)
{
    const int block = 64;
    for (int start = 0; start < width; start += block) {
        int trailing = width - start;
        int count = trailing < block ? trailing : block;
        int end = start + count;
        for (int pivot = start; pivot < end; ++pivot) {
            double *pivot_row = a + (size_t)pivot * width;
            if (pivots) {
                int best = pivot;
                double best_mag = __builtin_fabs(pivot_row[pivot]);
                for (int i = pivot + 1; i < width; ++i) {
                    double mag = __builtin_fabs(a[(size_t)i * width + pivot]);
                    if (mag > best_mag) {
                        best_mag = mag;
                        best = i;
                    }
                }
                pivots[pivot] = best;
                if (best != pivot)
                    swap_row(width, pivot_row, a + (size_t)best * width);
            }
            double value = pivot_row[pivot];
            if (!valid_pivot(value, floor)) {
                if (!apply_pivot_perturb(pivot_row + pivot, perturb, perturbed_count))
                    return pivot + 1;
                value = pivot_row[pivot];
            }
            int panel_rows = pivots ? width : end;
            for (int i = pivot + 1; i < panel_rows; ++i) {
                double *row = a + (size_t)i * width;
                double multiplier = row[pivot] / value;
                row[pivot] = multiplier;
                for (int j = pivot + 1; j < end; ++j)
                    row[j] -= multiplier * pivot_row[j];
            }
        }
        trailing -= count;
        if (!trailing)
            continue;
        double *diag = a + (size_t)start * width + start;
        double *upper = diag + count;
        double *lower = a + (size_t)end * width + start;
#ifdef _OPENMP
        if (threads > 1 && trailing >= 512) {
            int workers = threads < trailing ? threads : trailing;
#pragma omp parallel num_threads(workers)
            {
                int thread = omp_get_thread_num(), team = omp_get_num_threads();
                int begin = (int)((long long)trailing * thread / team);
                int stop = (int)((long long)trailing * (thread + 1) / team);
                if (thread == 0 && used_threads && team > *used_threads)
                    *used_threads = team;
                if (begin < stop) {
                    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                                count, stop - begin, 1.0, diag, width, upper + begin, width);
                    if (!pivots)
                        cblas_dtrsm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                                    stop - begin, count, 1.0, diag, width,
                                    lower + (size_t)begin * width, width);
                }
            }
        } else
#endif
        {
            cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        count, trailing, 1.0, diag, width, upper, width);
            if (!pivots)
                cblas_dtrsm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                            trailing, count, 1.0, diag, width, lower, width);
        }
        dense_trailing_update(width, count, trailing, lower, upper, threads, used_threads);
    }
    return 0;
}

#ifdef BBD_HAS_LAPACKE
static int factor_dense_lapack(int width, double floor, double *a, int *pivots,
                               int threads, int *used_threads)
{
    int prev_blas = g_blas_threads;
    int target_threads = threads > 1 ? threads : 1;
    if (threads > 1 && g_blas_resize_allowed && target_threads != prev_blas)
        bbd_set_blas_threads(target_threads);
    (void)used_threads; /* A BLAS budget is not an observed OpenMP team. */
    int info = LAPACKE_dgetrf(BBD_LAPACK_ROW_MAJOR, width, width, a, width, pivots);
    if (threads > 1 && g_blas_resize_allowed && target_threads != prev_blas)
        bbd_set_blas_threads(prev_blas);
    if (info < 0)
        return -1;
    if (info > 0)
        return info;
    for (int i = 0; i < width; ++i) {
        if (!valid_pivot(a[(size_t)i * width + i], floor))
            return i + 1;
        pivots[i] -= 1;
    }
    return 0;
}
#endif

static int factor_dense(int width, double floor, double perturb, double *a,
                        int *pivots, int threads, int *used_threads,
                        int *perturbed_count)
{
#ifdef BBD_HAS_LAPACKE
#ifdef BBD_HAS_MKL_THREADS
    if (pivots && width >= 128) {
        int status = factor_dense_lapack(width, floor, a, pivots, threads, used_threads);
        if (status <= 0 || perturb <= 0.0)
            return status;
        return status;
    }
#else
    /* OpenBLAS pthread pool lazily faults 32 MiB/thread on first multithreaded resize;
     * use single-thread LAPACKE_dgetrf when threads <= 1 or compact width, and our
     * OpenMP-parallel blocked CBLAS3 dgetrf (zero pthread pool conflict) for multi-thread roots. */
    if (pivots && width >= 128 && (threads <= 1 || width < 512)) {
        int status = factor_dense_lapack(width, floor, a, pivots, 1, used_threads);
        if (status <= 0 || perturb <= 0.0)
            return status;
        return status;
    }
#endif
#endif
    return factor_dense_blocked(width, floor, perturb, a, pivots, threads, used_threads,
                                perturbed_count);
}
#endif

static void schur_product(int width, int rows, int cols, const double *left,
                          const double *right, double *delta)
{
    if (!rows || !cols)
        return;
#ifdef BBD_USE_BLAS
    if (width >= 4 && (unsigned long long)rows * cols * width >= 256ULL) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols,
                    width, -1.0, left, width, right, cols, 0.0, delta, cols);
        return;
    }
#endif
    for (int i = 0; i < rows; ++i) {
        double *dst = delta + (size_t)i * cols;
        const double *lrow = left + (size_t)i * width;
        double l0 = -lrow[0];
        const double *r0 = right;
        for (int j = 0; j < cols; ++j)
            dst[j] = l0 * r0[j];
        for (int k = 1; k < width; ++k) {
            double lk = -lrow[k];
            if (lk == 0.0)
                continue;
            const double *rk = right + (size_t)k * cols;
            for (int j = 0; j < cols; ++j)
                dst[j] += lk * rk[j];
        }
    }
}

#ifndef BBD_PARALLEL_PANEL_WORK
#define BBD_PARALLEL_PANEL_WORK 0
#endif

#ifdef BBD_USE_BLAS
static void solve_panels(int width, int rows, int cols, const double *diagonal,
                         double *left, double *right, int threads, int *used_threads)
{
#if defined(_OPENMP) && BBD_PARALLEL_PANEL_WORK
    if (threads > 1 && (unsigned long long)width * width * ((unsigned long long)rows + cols)
                      >= BBD_PARALLEL_PANEL_WORK) {
        /* Lower-panel rows and upper-panel columns are independent RHSs. */
#pragma omp parallel num_threads(threads)
        {
            int thread = omp_get_thread_num(), team = omp_get_num_threads();
            int lower_first = (int)((long long)rows * thread / team);
            int lower_end = (int)((long long)rows * (thread + 1) / team);
            int upper_first = (int)((long long)cols * thread / team);
            int upper_end = (int)((long long)cols * (thread + 1) / team);
            if (thread == 0 && used_threads && team > *used_threads)
                *used_threads = team;
            if (lower_first < lower_end)
                cblas_dtrsm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                            lower_end - lower_first, width, 1.0, diagonal, width,
                            left + (size_t)lower_first * width, width);
            if (upper_first < upper_end)
                cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                            width, upper_end - upper_first, 1.0, diagonal, width,
                            right + upper_first, cols);
        }
        return;
    }
#else
    (void)threads;
    (void)used_threads;
#endif
    if (rows)
        cblas_dtrsm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    rows, width, 1.0, diagonal, width, left, width);
    if (cols)
        cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                    width, cols, 1.0, diagonal, width, right, cols);
}
#endif

/* A = L U, right = L^-1 B, left = C U^-1, delta = -left right.
 * The caller owns disjoint outputs and keeps all column dependencies outside this kernel.
 * Return the one-based index of a rejected pivot or zero on success.
 */
static int factor_block(int width, int rows, int cols, double floor, double perturb,
                        double *a, double *left, double *right, double *delta, int *pivots,
                        int threads, int *used_threads, int *perturbed_count)
{
#ifdef BBD_USE_BLAS
    if (width >= 128 && !rows && !cols)
        return factor_dense(width, floor, perturb, a, pivots, threads, used_threads, perturbed_count);
#else
    (void)threads;
    (void)used_threads;
#endif
    for (int pivot = 0; pivot < width; ++pivot) {
        double *pivot_row = a + (size_t)pivot * width;
        double value = pivot_row[pivot];
        if (pivots) {
            int best = pivot;
            double limit = pivot_candidate_limit(value, floor);
            for (int i = pivot + 1; i < width; ++i) {
                double candidate = a[(size_t)i * width + pivot];
                double magnitude = __builtin_fabs(candidate);
                if (magnitude > limit && __builtin_isfinite(candidate)) {
                    best = i;
                    value = candidate;
                    limit = magnitude;
                }
            }
            if (best != pivot) {
                swap_row(width, pivot_row, a + (size_t)best * width);
                swap_row(cols, right + (size_t)pivot * cols, right + (size_t)best * cols);
            }
            pivots[pivot] = best;
        }
        if (!valid_pivot(value, floor)) {
            if (!apply_pivot_perturb(pivot_row + pivot, perturb, perturbed_count))
                return pivot + 1;
            value = pivot_row[pivot];
        }
        for (int i = pivot + 1; i < width; ++i) {
            double *row = a + (size_t)i * width;
            double multiplier = row[pivot] / value;
            row[pivot] = multiplier;
            for (int j = pivot + 1; j < width; ++j)
                row[j] -= multiplier * pivot_row[j];
        }
    }

#ifdef BBD_USE_BLAS
    if (width >= 4 && (unsigned long long)width * width * ((unsigned long long)rows + cols) >= 256ULL) {
        solve_panels(width, rows, cols, a, left, right, threads, used_threads);
        if (delta)
            schur_product(width, rows, cols, left, right, delta);
        return 0;
    }
#endif

    for (int i = 0; i < rows; ++i) {
        double *row = left + (size_t)i * width;
        for (int k = 0; k < width; ++k) {
            const double *ak = a + (size_t)k * width;
            double val = row[k] / ak[k];
            row[k] = val;
            if (val != 0.0) {
                for (int j = k + 1; j < width; ++j)
                    row[j] -= val * ak[j];
            }
        }
    }
    for (int k = 1; k < width; ++k) {
        double *rk = right + (size_t)k * cols;
        const double *ak = a + (size_t)k * width;
        for (int p = 0; p < k; ++p) {
            double factor = ak[p];
            if (factor == 0.0)
                continue;
            const double *rp = right + (size_t)p * cols;
            for (int j = 0; j < cols; ++j)
                rk[j] -= factor * rp[j];
        }
    }

    if (delta)
        schur_product(width, rows, cols, left, right, delta);
    return 0;
}

int bbd_factor(int width, int rows, int cols, double floor,
               double *a, double *left, double *right, double *delta)
{
    return factor_block(width, rows, cols, floor, 0.0, a, left, right, delta, NULL, 1, NULL, NULL);
}

void bbd_gather_indexed(unsigned long long count, const double *values,
                        const unsigned long long *slots, double *panel)
{
    for (unsigned long long i = 0; i < count; ++i)
        panel[i] = values[slots[i]];
}

#ifdef BBD_USE_BLAS
int bbd_factor_dense_pivoted(int width, const unsigned long long *panels, double floor,
                             const double *values, double *factors, int *pivots)
{
    bbd_gather_indexed((unsigned long long)width * width, values, panels, factors);
    return factor_dense(width, floor, 0.0, factors, pivots, 1, NULL, NULL);
}
#endif

int bbd_factor_indexed(int width, int rows, int cols, double floor,
                       const double *values, const unsigned long long *diagonal_slots,
                       const unsigned long long *left_slots, const unsigned long long *right_slots,
                       double *diagonal, double *left, double *right, double *delta)
{
    bbd_gather_indexed((unsigned long long)width * width, values, diagonal_slots, diagonal);
    bbd_gather_indexed((unsigned long long)rows * width, values, left_slots, left);
    bbd_gather_indexed((unsigned long long)width * cols, values, right_slots, right);
    return bbd_factor(width, rows, cols, floor, diagonal, left, right, delta);
}

void bbd_add_indexed(unsigned long long count, double *values,
                     const unsigned long long *slots, const double *delta)
{
    for (unsigned long long i = 0; i < count; ++i)
        values[slots[i]] += delta[i];
}

unsigned long long bbd_encode_slot_runs(unsigned long long count, const unsigned long long *slots,
                                        unsigned long long capacity, unsigned long long *runs)
{
    unsigned long long run = 0;
    for (unsigned long long first = 0; first < count;) {
        if (run == capacity)
            return 0;
        unsigned long long slot = slots[first], end = first + 1;
        while (end < count && slots[end] - slot == end - first)
            ++end;
        if (runs) {
            runs[2 * run] = slot;
            runs[2 * run + 1] = end - first;
        }
        ++run;
        first = end;
    }
    return run;
}

void bbd_gather_runs(unsigned long long count, const double *values,
                     const unsigned long long *runs, double *result)
{
    for (unsigned long long run = 0; run < count; ++run) {
        unsigned long long first = runs[2 * run], size = runs[2 * run + 1];
        memcpy(result, values + first, size * sizeof(*result));
        result += size;
    }
}

static void add_contiguous(double *restrict values, const double *restrict delta, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        values[i] += delta[i];
}

void bbd_add_runs(unsigned long long count, double *values,
                  const unsigned long long *runs, const double *delta)
{
    for (unsigned long long run = 0; run < count; ++run) {
        unsigned long long first = runs[2 * run], size = runs[2 * run + 1];
        add_contiguous(values + first, delta, size);
        delta += size;
    }
}

static unsigned long long chunk_offset(unsigned long long count, int worker, int workers)
{
    return (count / workers) * worker + (count % workers) * worker / workers;
}

void bbd_zero_values(unsigned long long count, double *values, int threads)
{
#ifdef _OPENMP
    if (threads > 1 && count >= 65536ULL) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int worker = 0; worker < threads; ++worker) {
            unsigned long long first = chunk_offset(count, worker, threads);
            unsigned long long end = chunk_offset(count, worker + 1, threads);
            memset(values + first, 0, (end - first) * sizeof(*values));
        }
        return;
    }
#else
    (void)threads;
#endif
    memset(values, 0, count * sizeof(*values));
}

void bbd_add_distinct(unsigned long long count, double *values, const unsigned long long *slots,
                     const double *delta, int threads)
{
#ifdef _OPENMP
    if (threads > 1 && count >= 65536ULL) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (unsigned long long i = 0; i < count; ++i)
            values[slots[i]] += delta[i];
        return;
    }
#else
    (void)threads;
#endif
    for (unsigned long long i = 0; i < count; ++i)
        values[slots[i]] += delta[i];
}

void bbd_gather_indexed_threaded(unsigned long long count, const double *values,
                                const unsigned long long *slots, double *result, int threads)
{
#ifdef _OPENMP
    if (threads > 1 && count >= 65536ULL) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (unsigned long long i = 0; i < count; ++i)
            result[i] = values[slots[i]];
        return;
    }
#else
    (void)threads;
#endif
    for (unsigned long long i = 0; i < count; ++i)
        result[i] = values[slots[i]];
}

int bbd_split_slot_runs(unsigned long long run_count, const unsigned long long *runs,
                        unsigned long long count, int workers, unsigned long long *starts)
{
    unsigned long long run = 0, prefix = 0;
    for (int worker = 0; worker <= workers; ++worker) {
        unsigned long long offset = chunk_offset(count, worker, workers);
        while (run < run_count && runs[2 * run + 1] <= offset - prefix) {
            prefix += runs[2 * run + 1];
            ++run;
        }
        if (worker == workers)
            return run == run_count && prefix == count ? 0 : -1;
        if (run == run_count)
            return -1;
        starts[2 * worker] = run;
        starts[2 * worker + 1] = offset - prefix;
    }
    return -1;
}

static void transfer_run_chunks(unsigned long long count, const double *source, const unsigned long long *runs,
                                double *destination, int workers, const unsigned long long *starts, int gather)
{
#ifdef _OPENMP
    if (workers > 1 && count >= 65536ULL) {
#pragma omp parallel for schedule(static) num_threads(workers)
        for (int worker = 0; worker < workers; ++worker) {
            unsigned long long offset = chunk_offset(count, worker, workers);
            unsigned long long remaining = chunk_offset(count, worker + 1, workers) - offset;
            const unsigned long long *run = runs + 2 * starts[2 * worker];
            unsigned long long skip = starts[2 * worker + 1];
            while (remaining) {
                unsigned long long first = run[0] + skip, length = run[1] - skip;
                if (length > remaining)
                    length = remaining;
                if (gather)
                    memcpy(destination + offset, source + first, length * sizeof(*source));
                else
                    add_contiguous(destination + first, source + offset, length);
                offset += length;
                remaining -= length;
                run += 2;
                skip = 0;
            }
        }
        return;
    }
#endif
    for (int worker = 0; worker < workers; ++worker) {
        unsigned long long offset = chunk_offset(count, worker, workers);
        unsigned long long remaining = chunk_offset(count, worker + 1, workers) - offset;
        const unsigned long long *run = runs + 2 * starts[2 * worker];
        unsigned long long skip = starts[2 * worker + 1];
        while (remaining) {
            unsigned long long first = run[0] + skip, length = run[1] - skip;
            if (length > remaining)
                length = remaining;
            if (gather)
                memcpy(destination + offset, source + first, length * sizeof(*source));
            else
                add_contiguous(destination + first, source + offset, length);
            offset += length;
            remaining -= length;
            run += 2;
            skip = 0;
        }
    }
}

void bbd_gather_run_chunks(unsigned long long count, const double *values, const unsigned long long *runs,
                           double *result, int workers, const unsigned long long *starts)
{
    transfer_run_chunks(count, values, runs, result, workers, starts, 1);
}

void bbd_add_run_chunks(unsigned long long count, double *values, const unsigned long long *runs,
                        const double *delta, int workers, const unsigned long long *starts)
{
    transfer_run_chunks(count, delta, runs, values, workers, starts, 0);
}

typedef struct {
    const unsigned long long *next;
    unsigned long long at, remaining;
    int compressed;
} TargetSlots;

static TargetSlots target_slots(const unsigned long long *targets, unsigned long long update)
{
    TargetSlots slots = {targets + (update & ~BBD_COMPRESSED_TARGETS), 0, 0,
                         (update & BBD_COMPRESSED_TARGETS) != 0};
    return slots;
}

static unsigned long long next_slot(TargetSlots *slots)
{
    if (!slots->compressed)
        return *slots->next++;
    if (!slots->remaining) {
        slots->at = *slots->next++;
        slots->remaining = *slots->next++;
    }
    --slots->remaining;
    return slots->at++;
}

static void add_scaled(double *restrict values, const double *restrict update, double scale, int count)
{
    for (int i = 0; i < count; ++i)
        values[i] += scale * update[i];
}

static size_t lower_bound_key(const unsigned long long *keys, size_t count, int stride,
                              unsigned long long value)
{
    size_t low = 0, high = count;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        if (keys[(size_t)stride * middle] < value)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

static unsigned long long shared_row_slot(const unsigned long long *slots, unsigned long long layout,
                                          int dense, unsigned long long column)
{
    if (dense)
        return slots[column - layout];
    return slots[2 * lower_bound_key(slots, layout, 2, column) + 1];
}

static const unsigned long long *add_sparse_columns(const unsigned long long *slots,
                                                     const unsigned long long *columns,
                                                     double *values, const double *update,
                                                     double scale, int first, int last)
{
    for (int col = first; col < last; ++col) {
        while (*slots < columns[col])
            slots += 2;
        values[slots[1]] += scale * update[col];
        slots += 2;
    }
    return slots;
}

static unsigned long long packed_row_run(unsigned long long header, const unsigned long long *data,
                                         const unsigned long long *columns, int count, int consecutive)
{
    if (header & BBD_DENSE_TARGET_ROW) {
        unsigned long long first = header & ~(BBD_DENSE_TARGET_ROW | BBD_PACKED_TARGET_ROW);
        return consecutive ? data[0] + columns[0] - first : ULLONG_MAX;
    }
    size_t length = header & ~BBD_PACKED_TARGET_ROW;
    size_t first = lower_bound_key(data + 1, length, 1, columns[0]);
    size_t last = first + count - 1;
    if (last < length && data[1 + last] == columns[count - 1])
        return data[0] + first;
    return ULLONG_MAX;
}

typedef struct {
    int first, end;
} PackedColumnRun;

typedef struct {
    double *delta;
    int status;
    int perturbed;
} WaveTask;

enum { GENERIC_SCATTER, DIRECT_GEMM, CONTIGUOUS_RUNS };
typedef struct {
    int kind;
    unsigned long long base;
    int stride;
} BbdUpdateTile;
typedef struct {
    size_t run_offset, tile_offset;
    int run_count, tile_count;
} BbdUpdateDescriptor;
struct BbdUpdatePlan {
    int count;
    BbdUpdateDescriptor *descriptors;
    PackedColumnRun *runs;
    BbdUpdateTile *tiles;
};

typedef struct {
    const BbdTask *task, *base;
    const BbdUpdatePlan *plan;
    const unsigned long long *targets;
    double *values;
    const double *left, *right;
    int rows, tiles, threads, next;
} TerminalUpdate;

struct BbdWorkspace {
    TerminalUpdate terminal;
    const BbdLevelPlan *level_plan;
    const BbdUpdatePlan *update_plan;
    const BbdTask *update_tasks;
    WaveTask *wave;
    double *storage, *scratch;
    PackedColumnRun *runs;
    unsigned long long *pivot_slots;
    size_t wave_cap, storage_cap, scratch_cap, runs_cap, pivot_slots_cap;
};

BbdWorkspace *bbd_workspace_create(void)
{
    return calloc(1, sizeof(BbdWorkspace));
}

void bbd_workspace_destroy(BbdWorkspace *ws)
{
    if (!ws) return;
    free(ws->wave);
    free(ws->storage);
    free(ws->scratch);
    free(ws->runs);
    free(ws->pivot_slots);
    free(ws);
}

static size_t add_packed_sparse_columns(const unsigned long long *columns, const unsigned long long *row_columns,
                                        double *row, const double *update, double scale, int first, int end,
                                        size_t slot)
{
    for (int col = first; col < end; ++col) {
        while (row_columns[slot] < columns[col])
            ++slot;
        row[slot++] += scale * update[col];
    }
    return slot;
}

static void add_packed_row(unsigned long long header, const unsigned long long *data,
                           const unsigned long long *columns, int count, int consecutive,
                           double *values, const double *update, double scale,
                           const PackedColumnRun *column_runs, int run_count)
{
    unsigned long long run = packed_row_run(header, data, columns, count, consecutive);
    if (run != ULLONG_MAX) {
        add_scaled(values + run, update, scale, count);
    } else if (header & BBD_DENSE_TARGET_ROW) {
        unsigned long long first = header & ~(BBD_DENSE_TARGET_ROW | BBD_PACKED_TARGET_ROW);
        double *row = values + data[0];
        for (int col = 0; col < count; ++col)
            row[columns[col] - first] += scale * update[col];
    } else {
        size_t length = header & ~BBD_PACKED_TARGET_ROW;
        size_t slot = lower_bound_key(data + 1, length, 1, columns[0]);
        double *row = values + *data++;
        int col = 0;
        for (int i = 0; i < run_count; ++i) {
            int first = column_runs[i].first, end = column_runs[i].end;
            slot = add_packed_sparse_columns(columns, data, row, update, scale, col, first, slot);
            while (data[slot] < columns[first])
                ++slot;
            add_scaled(row + slot, update + first, scale, end - first);
            slot += end - first;
            col = end;
        }
        add_packed_sparse_columns(columns, data, row, update, scale, col, count, slot);
    }
}

static void add_shared_rows(const BbdTask *task, const unsigned long long *targets,
                            double *values, const double *delta, const double *left,
                            const double *right, int start, int count,
                            const PackedColumnRun *column_runs, int run_count)
{
    const unsigned long long *rows = targets + (task->update & ~BBD_UPDATE_FLAGS);
    const unsigned long long *columns = rows + task->rows;
    const int consecutive = columns[task->cols - 1] - columns[0] == (unsigned long long)(task->cols - 1);
    int chunk_start = 0, chunk_length = consecutive ? task->cols : 0;
    if (!consecutive && (task->update & BBD_ORDERED_UPDATES)) {
        int run_start = 0;
        for (int col = 1; col < task->cols; ++col) {
            if (columns[col] != columns[col - 1] + 1) {
                if (col - run_start > chunk_length) {
                    chunk_start = run_start;
                    chunk_length = col - run_start;
                }
                run_start = col;
            }
        }
        if (task->cols - run_start > chunk_length) {
            chunk_start = run_start;
            chunk_length = task->cols - run_start;
        }
    }
    const unsigned long long chunk_first = columns[chunk_start];
    const unsigned long long chunk_end = chunk_first + chunk_length;
    for (int row = start; row < start + count; ++row) {
        const unsigned long long *slots = targets + rows[row];
        const unsigned long long header = *slots++;
        const double *update = delta ? delta + (size_t)(row - start) * task->cols : right;
        const double scale = delta ? 1.0 : -left[row];
        if (header & BBD_PACKED_TARGET_ROW) {
            add_packed_row(header, slots, columns, task->cols, consecutive, values, update, scale,
                           column_runs, run_count);
            continue;
        }
        const unsigned long long layout = header & ~(BBD_DENSE_TARGET_ROW | BBD_TARGET_ROW_INTERVAL);
        const int dense = (header & BBD_DENSE_TARGET_ROW) != 0;
        int first_run = 0, last_run = 0;
        unsigned long long vector_slot = 0;
        if (header & BBD_TARGET_ROW_INTERVAL) {
            const unsigned long long first = *slots++, last = *slots++;
            if (last > columns[0] && first <= columns[task->cols - 1]) {
                if (consecutive) {
                    first_run = first > columns[0] ? (int)(first - columns[0]) : 0;
                    last_run = last <= columns[task->cols - 1] ? (int)(last - columns[0]) : task->cols;
                } else {
                    first_run = (int)lower_bound_key(columns, task->cols, 1, first);
                    last_run = (int)lower_bound_key(columns, task->cols, 1, last);
                }
                if (last_run - first_run >= 16) {
                    vector_slot = shared_row_slot(slots, layout, dense, columns[first_run]);
                    unsigned long long end_slot = shared_row_slot(slots, layout, dense, columns[last_run - 1]);
                    if (end_slot - vector_slot != (unsigned long long)(last_run - first_run - 1)) {
                        first_run = last_run = 0;
                        if (chunk_length >= 16 && last > chunk_first && first < chunk_end) {
                            first_run = chunk_start + (first > chunk_first ? (int)(first - chunk_first) : 0);
                            last_run = chunk_start + (last < chunk_end ? (int)(last - chunk_first) : chunk_length);
                            if (last_run - first_run >= 16)
                                vector_slot = shared_row_slot(slots, layout, dense, columns[first_run]);
                        }
                    }
                }
            }
            if (last_run - first_run < 16)
                first_run = last_run = 0;
        }
        if (dense) {
            if (consecutive) {
                slots += columns[0] - layout;
                for (int col = 0; col < first_run; ++col)
                    values[slots[col]] += scale * update[col];
                if (last_run > first_run)
                    add_scaled(values + vector_slot, update + first_run, scale, last_run - first_run);
                for (int col = last_run; col < task->cols; ++col)
                    values[slots[col]] += scale * update[col];
            } else {
                for (int col = 0; col < first_run; ++col)
                    values[slots[columns[col] - layout]] += scale * update[col];
                if (last_run > first_run)
                    add_scaled(values + vector_slot, update + first_run, scale, last_run - first_run);
                for (int col = last_run; col < task->cols; ++col)
                    values[slots[columns[col] - layout]] += scale * update[col];
            }
        } else {
            slots += 2 * lower_bound_key(slots, layout, 2, columns[0]);
            if (consecutive) {
                for (int col = 0; col < first_run; ++col)
                    values[slots[2 * (size_t)col + 1]] += scale * update[col];
                if (last_run > first_run)
                    add_scaled(values + vector_slot, update + first_run, scale, last_run - first_run);
                for (int col = last_run; col < task->cols; ++col)
                    values[slots[2 * (size_t)col + 1]] += scale * update[col];
            } else {
                slots = add_sparse_columns(slots, columns, values, update, scale, 0, first_run);
                if (last_run > first_run) {
                    while (*slots < columns[first_run])
                        slots += 2;
                    add_scaled(values + vector_slot, update + first_run, scale, last_run - first_run);
                    slots += 2 * (size_t)(last_run - first_run);
                }
                add_sparse_columns(slots, columns, values, update, scale, last_run, task->cols);
            }
        }
    }
}

static void add_shared_update(const BbdTask *task, const unsigned long long *targets,
                              double *values, const double *delta, const double *left,
                              const double *right)
{
    add_shared_rows(task, targets, values, delta, left, right, 0, task->rows, NULL, 0);
}

static void add_scalar_update(const BbdTask *task, const unsigned long long *targets,
                              double *values, const double *left, const double *right,
                              int threads, int *used_threads)
{
#ifdef _OPENMP
    if (threads > 1 && task->rows > 1 && (unsigned long long)task->rows * task->cols >= 262144ULL) {
        int workers = threads < task->rows ? threads : task->rows;
#pragma omp parallel num_threads(workers)
        {
            int thread = omp_get_thread_num();
            int team = omp_get_num_threads();
            int begin = (int)((long long)task->rows * thread / team);
            int end = (int)((long long)task->rows * (thread + 1) / team);
            if (thread == 0 && used_threads && team > *used_threads)
                *used_threads = team;
            add_shared_rows(task, targets, values, NULL, left, right, begin, end - begin, NULL, 0);
        }
        return;
    }
#else
    (void)threads;
    (void)used_threads;
#endif
    add_shared_update(task, targets, values, NULL, left, right);
}

static int packed_rectangle_geometry(const BbdTask *task, const unsigned long long *targets,
                                   int start, int count, BbdUpdateTile *descriptor)
{
    const unsigned long long *rows = targets + (task->update & ~BBD_UPDATE_FLAGS);
    const unsigned long long *columns = rows + task->rows;
    int consecutive = columns[task->cols - 1] - columns[0] == (unsigned long long)(task->cols - 1);
    unsigned long long base = 0, previous = 0, stride = task->cols;
    for (int i = 0; i < count; ++i) {
        const unsigned long long *row = targets + rows[start + i];
        unsigned long long first = packed_row_run(row[0], row + 1, columns, task->cols, consecutive);
        if (first == ULLONG_MAX)
            return 0;
        if (!i) {
            base = first;
        } else if (i == 1) {
            stride = first - previous;
            if (stride < (unsigned long long)task->cols || stride > INT_MAX)
                return 0;
        } else if (first - previous != stride) {
            return 0;
        }
        previous = first;
    }
    descriptor->kind = DIRECT_GEMM;
    descriptor->base = base;
    descriptor->stride = (int)stride;
    return 1;
}

#ifdef BBD_USE_BLAS
static void update_rectangle(const BbdTask *task, const BbdUpdateTile *descriptor,
                              double *values, const double *left, const double *right,
                              int start, int count)
{
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, task->cols, task->width,
                -1.0, left + (size_t)start * task->width, task->width, right, task->cols,
                1.0, values + descriptor->base, descriptor->stride);
}
#endif

static void update_tile(const BbdTask *task, const unsigned long long *targets,
                        double *values, const double *left, const double *right,
                        double *tile, int row, int tile_rows,
                        const PackedColumnRun *column_runs, int run_count, const BbdUpdateTile *descriptor)
{
    (void)descriptor;
    int remaining = task->rows - row;
    int count = remaining < tile_rows ? remaining : tile_rows;
#ifdef BBD_USE_BLAS
    BbdUpdateTile runtime_descriptor;
    if (descriptor == NULL && (task->update & BBD_PACKED_UPDATES) &&
        packed_rectangle_geometry(task, targets, row, count, &runtime_descriptor))
        descriptor = &runtime_descriptor;
    if (descriptor && descriptor->kind == DIRECT_GEMM) {
        update_rectangle(task, descriptor, values, left, right, row, count);
        return;
    }
#endif
    schur_product(task->width, count, task->cols, left + (size_t)row * task->width, right, tile);
    add_shared_rows(task, targets, values, tile, NULL, NULL, row, count, column_runs, run_count);
}

static PackedColumnRun *packed_update_runs(const BbdTask *task, const unsigned long long *targets,
                                           int *run_count, BbdWorkspace *ws)
{
    const int minimum = 16;
    if (!(task->update & BBD_PACKED_UPDATES) || task->cols < minimum)
        return NULL;
    const unsigned long long *columns = targets + (task->update & ~BBD_UPDATE_FLAGS) + task->rows;
    if (columns[task->cols - 1] - columns[0] == (unsigned long long)(task->cols - 1))
        return NULL;
    size_t needed = (size_t)(task->cols / minimum);
    if (needed > ws->runs_cap) {
        PackedColumnRun *grown = realloc(ws->runs, needed * sizeof(*grown));
        if (!grown) return NULL; /* optional acceleration */
        ws->runs = grown;
        ws->runs_cap = needed;
    }
    PackedColumnRun *runs = ws->runs;
    if (runs) {
        int first = 0;
        for (int end = 1; end < task->cols; ++end) {
            if (columns[end] != columns[end - 1] + 1) {
                if (end - first >= minimum)
                    runs[(*run_count)++] = (PackedColumnRun){first, end};
                first = end;
            }
        }
        if (task->cols - first >= minimum)
            runs[(*run_count)++] = (PackedColumnRun){first, task->cols};
    }
    return runs;
}

static void add_tiled_range(const BbdTask *task, const unsigned long long *targets,
                             double *values, const double *left, const double *right,
                             double *workspace, int tile_rows, int first, int tiles, int threads,
                             int *used_threads, BbdWorkspace *ws)
{
    int run_count = 0;
    const BbdUpdatePlan *plan = ws->update_plan;
    const BbdUpdateDescriptor *descriptor = plan ? plan->descriptors + (task - ws->update_tasks) : NULL;
    const PackedColumnRun *column_runs;
    if (descriptor) {
        run_count = descriptor->run_count;
        column_runs = run_count ? plan->runs + descriptor->run_offset : NULL;
    } else {
        column_runs = packed_update_runs(task, targets, &run_count, ws);
    }
    const BbdUpdateTile *tile_plan = descriptor ? plan->tiles + descriptor->tile_offset : NULL;
#ifdef _OPENMP
    if (threads > 1) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int index = first; index < tiles; ++index) {
            double *tile = workspace + (size_t)omp_get_thread_num() * tile_rows * task->cols;
            if (index == first && used_threads && omp_get_num_threads() > *used_threads)
                *used_threads = omp_get_num_threads();
            update_tile(task, targets, values, left, right, tile, index * tile_rows, tile_rows,
                        column_runs, run_count, tile_plan ? tile_plan + index : NULL);
        }
        return;
    }
#else
    (void)threads;
    (void)used_threads;
#endif
    for (int index = first; index < tiles; ++index)
        update_tile(task, targets, values, left, right, workspace, index * tile_rows, tile_rows,
                    column_runs, run_count, tile_plan ? tile_plan + index : NULL);
}


int bbd_update_tile_range(BbdWorkspace *ws, int end_tile, int *used_threads)
{
    if (!ws) return -1;
    TerminalUpdate *u = &ws->terminal;
    if (!u->values || end_tile < u->next || end_tile > u->tiles) return -1;
    ws->update_plan = u->plan;
    ws->update_tasks = u->base;
    if (end_tile > u->next)
        add_tiled_range(u->task, u->targets, u->values, u->left, u->right, ws->scratch,
                        u->rows, u->next, end_tile, u->threads, used_threads, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    u->next = end_tile;
    if (end_tile == u->tiles) *u = (TerminalUpdate){0};
    return 0;
}

void bbd_schur_slice(double *values, const unsigned long long *slots, double *wire,
                     unsigned long long first, unsigned long long count, int runs,
                     unsigned long long run, unsigned long long skip, int gather)
{
    if (!count) return;
    if (runs) {
        const unsigned long long starts[] = {run, skip};
        if (gather) bbd_gather_run_chunks(count, values, slots, wire+first, 1, starts);
        else bbd_add_run_chunks(count, values, slots, wire+first, 1, starts);
    } else if (gather) bbd_gather_indexed(count, values, slots+first, wire+first);
    else bbd_add_indexed(count, values, slots+first, wire+first);
}

static void add_task_update(const BbdTask *task, const unsigned long long *targets,
                            double *values, const double *delta)
{
    unsigned long long entries = (unsigned long long)task->rows * task->cols;
    if (task->update & BBD_SHARED_TARGETS) {
        add_shared_update(task, targets, values, delta, NULL, NULL);
        return;
    }
    if (!(task->update & BBD_COMPRESSED_TARGETS)) {
        bbd_add_indexed(entries, values, targets + task->update, delta);
        return;
    }
    TargetSlots slots = target_slots(targets, task->update);
    for (unsigned long long i = 0; i < entries; ++i)
        values[next_slot(&slots)] += delta[i];
}

static void scale_scalar_panel(int rows, double pivot, double *left)
{
    for (int row = 0; row < rows; ++row)
        left[row] /= pivot;
}

#ifndef BBD_PACKED_SCHUR_TILE_ENTRIES
#define BBD_PACKED_SCHUR_TILE_ENTRIES 32768
#endif

enum { SCHUR_TILE_ENTRIES = 131072 };

static int schur_tile_entries(const BbdTask *task)
{
    return (task->update & BBD_PACKED_UPDATES) ? BBD_PACKED_SCHUR_TILE_ENTRIES : SCHUR_TILE_ENTRIES;
}

static int use_tiled_update(const BbdTask *task, unsigned long long entries)
{
    return task->width > 1 && (task->update & BBD_SHARED_TARGETS) && entries > 2ULL * schur_tile_entries(task);
}

int bbd_terminal_tile_rows(const BbdTask *task)
{
    if (!task || !use_tiled_update(task, (unsigned long long)task->rows * task->cols)) return 0;
    int rows = schur_tile_entries(task) / task->cols;
    return rows ? rows : 1;
}

int bbd_factor_terminal_prepare(BbdWorkspace *ws, const BbdTask *task)
{
    int rows = bbd_terminal_tile_rows(task);
    if (!ws || !rows || ws->terminal.task) return -1;
    ws->terminal.task = task;
    return 1 + (task->rows - 1) / rows;
}

typedef struct {
    const int *indices;
    int owned;
} ColumnPivotGuard;

void bbd_update_plan_destroy(BbdUpdatePlan *plan)
{
    if (!plan) return;
    free(plan->descriptors);
    free(plan->runs);
    free(plan->tiles);
    free(plan);
}

BbdUpdatePlan *bbd_update_plan_create(int count, const BbdTask *tasks,
                                      const unsigned long long *targets)
{
    if (count < 0) return NULL;
    BbdUpdatePlan *plan = calloc(1, sizeof(*plan));
    if (!plan) return NULL;
    plan->count = count;
    int tiled = 0;
    for (int i = 0; i < count; ++i)
        tiled |= use_tiled_update(tasks + i, (unsigned long long)tasks[i].rows * tasks[i].cols);
    /* Scalar and small-panel nodes need no geometry storage. */
    if (!tiled) return plan;
    plan->descriptors = calloc(count ? (size_t)count : 1, sizeof(*plan->descriptors));
    if (!plan->descriptors) { bbd_update_plan_destroy(plan); return NULL; }
    size_t runs_total = 0, tiles_total = 0;
    BbdWorkspace temporary = {0};
    for (int i = 0; i < count; ++i) {
        const BbdTask *task = tasks + i;
        BbdUpdateDescriptor *desc = plan->descriptors + i;
        unsigned long long entries = (unsigned long long)task->rows * task->cols;
        if (!use_tiled_update(task, entries)) continue;
        int tile_rows = schur_tile_entries(task) / task->cols;
        if (!tile_rows) tile_rows = 1;
        desc->tile_count = 1 + (task->rows - 1) / tile_rows;
        desc->tile_offset = tiles_total;
        BbdUpdateTile *grown = realloc(plan->tiles, (tiles_total + desc->tile_count) * sizeof(*grown));
        if (!grown) goto fail;
        plan->tiles = grown;
        PackedColumnRun *runs = packed_update_runs(task, targets, &desc->run_count, &temporary);
        desc->run_offset = runs_total;
        if (desc->run_count) {
            PackedColumnRun *next = realloc(plan->runs, (runs_total + desc->run_count) * sizeof(*next));
            if (!next) goto fail;
            plan->runs = next;
            memcpy(next + runs_total, runs, desc->run_count * sizeof(*next));
            runs_total += desc->run_count;
        }
        for (int j = 0; j < desc->tile_count; ++j) {
            BbdUpdateTile *tile = plan->tiles + tiles_total++;
            *tile = (BbdUpdateTile){desc->run_count ? CONTIGUOUS_RUNS : GENERIC_SCATTER, 0, 0};
            int first = j * tile_rows, n = task->rows - first;
            if (n > tile_rows) n = tile_rows;
            if (task->update & BBD_PACKED_UPDATES)
                packed_rectangle_geometry(task, targets, first, n, tile);
        }
    }
    free(temporary.runs);
    return plan;
fail:
    free(temporary.runs);
    bbd_update_plan_destroy(plan);
    return NULL;
}

static int unstable_column_pivot(const BbdTask *task, const ColumnPivotGuard *guard,
                                 double value, const double *lower)
{
    const int *rows = guard->indices + task->vector;
    double limit = __builtin_fabs(value) * g_pivot_inv_tol;
    for (int i = 0; i < task->rows; ++i)
        if (__builtin_fabs(lower[i]) > limit && rows[i] < guard->owned && __builtin_isfinite(lower[i]))
            return 1;
    return 0;
}

static int ensure_double_buffer(double **buffer, size_t *capacity, size_t needed)
{
    if (needed <= *capacity)
        return 0;
    size_t target = *capacity ? *capacity : 256;
    while (target < needed) {
        if (target > SIZE_MAX / 2) {
            target = needed;
            break;
        }
        target *= 2;
    }
    if (target > SIZE_MAX / sizeof(double))
        return -1;
    double *grown = realloc(*buffer, target * sizeof(double));
    if (!grown)
        return -1;
    *buffer = grown;
    *capacity = target;
    return 0;
}

static int factor_node_with_scratch(int count, const BbdTask *tasks, const unsigned long long *panels,
                                    const unsigned long long *targets, double floor, double perturb,
                                    double *values, double *factors, int *failed_task, int *pivots,
                                    int threads, int *used_threads, const ColumnPivotGuard *guard,
                                    int *perturbed_count, double **scratch_ptr, size_t *scratch_cap, BbdWorkspace *ws)
{
    for (int task = 0; task < count; ++task) {
        const BbdTask *t = tasks + task;
        const int w = t->width, r = t->rows, c = t->cols;
        const unsigned long long entries = (unsigned long long)r * c;
        double *diag = factors + t->panel;
        double *left = diag + (size_t)w * w;
        double *right = left + (size_t)w * r;
        bbd_gather_indexed((unsigned long long)w * (w + (unsigned long long)r + c),
                           values, panels + t->panel, diag);
#ifdef BBD_USE_BLAS
        if (w >= 128 && !r && !c) {
            int *task_pivots = pivots ? pivots + t->pivot : NULL;
            int status = factor_dense(w, floor, perturb, diag, task_pivots, threads, used_threads,
                                      perturbed_count);
#ifdef BBD_HAS_LAPACKE
            if (status > 0 && task_pivots && perturb > 0.0) {
                /* Re-gather untouched dense values and replay with perturbation. */
                bbd_gather_indexed((unsigned long long)w * w, values, panels + t->panel, diag);
                status = factor_dense_blocked(w, floor, perturb, diag, task_pivots, threads,
                                              used_threads, perturbed_count);
            }
#endif
            if (status) {
                *failed_task = task;
                return status;
            }
            continue;
        }
#endif
        if (w == 1) {
            double pivot = *diag;
            if (!valid_pivot(pivot, floor)) {
                if (!apply_pivot_perturb(diag, perturb, perturbed_count)) {
                    *failed_task = task;
                    return 1;
                }
                pivot = *diag;
            }
            if (!(t->update & (BBD_SHARED_TARGETS | BBD_COMPRESSED_TARGETS))) {
                const unsigned long long *slots = targets + t->update;
                const int *rows = guard ? guard->indices + t->vector : NULL;
                double limit = guard ? __builtin_fabs(pivot) * g_pivot_inv_tol : __builtin_huge_val();
                for (int row = 0; row < r; ++row) {
                    double entry = left[row];
                    if (__builtin_fabs(entry) > limit && guard && rows[row] < guard->owned
                        && __builtin_isfinite(entry)) {
                        *failed_task = task;
                        return 1;
                    }
                    double scaled = entry / pivot;
                    left[row] = scaled;
                    for (int col = 0; col < c; ++col)
                        values[*slots++] -= scaled * right[col];
                }
                continue;
            }
            if (guard && unstable_column_pivot(t, guard, pivot, left)) {
                *failed_task = task;
                return 1;
            }
            if (t->update & BBD_SHARED_TARGETS) {
                scale_scalar_panel(r, pivot, left);
                add_scalar_update(t, targets, values, left, right, threads, used_threads);
                continue;
            }
            TargetSlots slots = target_slots(targets, t->update);
            for (int row = 0; row < r; ++row) {
                left[row] /= pivot;
                for (int col = 0; col < c; ++col)
                    values[next_slot(&slots)] -= left[row] * right[col];
            }
            continue;
        }
        int tile_rows = 0, tiles = 0, tile_threads = 1;
        if (use_tiled_update(t, entries)) {
            tile_rows = schur_tile_entries(t) / c;
            if (!tile_rows)
                tile_rows = 1;
            tiles = 1 + (r - 1) / tile_rows;
            const unsigned long long minimum_parallel_work =
                (t->update & BBD_PACKED_UPDATES) ? 1048576ULL : 2097152ULL;
            if (entries >= (minimum_parallel_work + w - 1) / w)
                tile_threads = threads < tiles ? threads : tiles;
        }
        const size_t workspace = tile_rows ? (size_t)tile_rows * c : entries;
        if (workspace > SIZE_MAX / sizeof(double) / (size_t)tile_threads)
            return -1;
        size_t total_needed = workspace * (size_t)tile_threads;
        if (total_needed && ensure_double_buffer(scratch_ptr, scratch_cap, total_needed) != 0)
            return -1;
        double *delta = total_needed ? *scratch_ptr : NULL;
        int status = factor_block(w, r, c, floor, perturb, diag, left, right,
                                  tile_rows ? NULL : delta,
                                  pivots ? pivots + t->pivot : NULL,
                                  threads, used_threads, perturbed_count);
        if (!status) {
            if (tile_rows && ws->terminal.task == t) {
                ws->terminal = (TerminalUpdate){t, ws->update_tasks, ws->update_plan, targets,
                    values, left, right, tile_rows, tiles, tile_threads, 0};
            } else if (tile_rows)
                add_tiled_range(t, targets, values, left, right, delta, tile_rows, 0, tiles,
                                 tile_threads, used_threads, ws);
            else if (entries)
                add_task_update(t, targets, values, delta);
        }
        if (status) {
            *failed_task = task;
            return status;
        }
    }
    return 0;
}

int bbd_factor_node_ws(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task, BbdWorkspace *ws)
{
    return factor_node_with_scratch(count, tasks, panels, targets, floor, 0.0, values, factors,
                       failed_task, NULL, 1, NULL, NULL, NULL, &ws->scratch, &ws->scratch_cap, ws);
}

static int sorted_index(const int *values, int count, int index)
{
    int low = 0, high = count;
    while (low < high) {
        int middle = low + (high - low) / 2;
        if (values[middle] < index)
            low = middle + 1;
        else
            high = middle;
    }
    return low < count && values[low] == index ? low : -1;
}

static int map_pivot_cell(int column, unsigned long long slot, const int *pivot_cols,
                          int count, const double *values, unsigned long long *mapped)
{
    int index = sorted_index(pivot_cols, count, column);
    if (index < 0)
        return values[slot] == 0.0;
    mapped[index] = slot;
    return 1;
}

static int compatible_pivot_rows(const BbdTask *columns, const int *indices,
                                 const unsigned long long *panels, const double *values,
                                 int pivot, int row, unsigned long long *mapped)
{
    const BbdTask *task = columns + pivot;
    const int *pivot_cols = indices + task->vector + task->rows;
    for (int j = 0; j < task->cols; ++j)
        mapped[j] = ULLONG_MAX;
    for (int column = pivot + 1; column < row; ++column) {
        const BbdTask *earlier = columns + column;
        int index = sorted_index(indices + earlier->vector, earlier->rows, row);
        if (index >= 0 && !map_pivot_cell(column, panels[earlier->panel + 1 + index],
                                          pivot_cols, task->cols, values, mapped))
            return 0;
    }
    const BbdTask *candidate = columns + row;
    if (!map_pivot_cell(row, panels[candidate->panel], pivot_cols, task->cols, values, mapped))
        return 0;
    const int *candidate_cols = indices + candidate->vector + candidate->rows;
    const unsigned long long *candidate_slots = panels + candidate->panel + 1 + candidate->rows;
    for (int j = 0; j < candidate->cols; ++j)
        if (!map_pivot_cell(candidate_cols[j], candidate_slots[j], pivot_cols, task->cols, values, mapped))
            return 0;
    const unsigned long long *pivot_slots = panels + task->panel + 1 + task->rows;
    for (int j = 0; j < task->cols; ++j)
        if (mapped[j] == ULLONG_MAX && values[pivot_slots[j]] != 0.0)
            return 0;
    return 1;
}

static int recover_column_pivot(int count, const BbdTask *columns, const int *indices,
                                const unsigned long long *panels, double floor, double *values, int pivot, BbdWorkspace *ws)
{
    const BbdTask *task = columns + pivot;
    const int *rows = indices + task->vector;
    const unsigned long long *lower = panels + task->panel + 1;
    size_t span = (size_t)task->cols + 1;
    if (span > SIZE_MAX / (2 * sizeof(unsigned long long)))
        return -1;
    if (2 * span > ws->pivot_slots_cap) {
        unsigned long long *grown = realloc(ws->pivot_slots, 2 * span * sizeof(*grown));
        if (!grown) return -1;
        ws->pivot_slots = grown;
        ws->pivot_slots_cap = 2 * span;
    }
    unsigned long long *workspace = ws->pivot_slots;
    unsigned long long *mapped = workspace, *best_slots = workspace + span;
    double best_magnitude = pivot_candidate_limit(values[panels[task->panel]], floor);
    int best = -1;
    for (int i = 0; i < task->rows && rows[i] < count; ++i) {
        double value = values[lower[i]];
        double magnitude = __builtin_fabs(value);
        if (__builtin_isfinite(value) && magnitude > best_magnitude &&
            compatible_pivot_rows(columns, indices, panels, values, pivot, rows[i], mapped)) {
            best_magnitude = magnitude;
            best = i;
            unsigned long long *previous = best_slots;
            best_slots = mapped;
            mapped = previous;
        }
    }
    if (best >= 0) {
        swap_row(1, values + panels[task->panel], values + lower[best]);
        const unsigned long long *upper = lower + task->rows;
        for (int j = 0; j < task->cols; ++j)
            if (best_slots[j] != ULLONG_MAX)
                swap_row(1, values + upper[j], values + best_slots[j]);
    }
    return best < 0 ? pivot : rows[best];
}

int bbd_factor_column_recovery_ws(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws)
{
    *used_threads = 1;
    for (int pivot = 0; pivot < count; ++pivot) {
        const BbdTask *task = columns + pivot;
        const unsigned long long *slots = panels + task->panel;
        const int *rows = indices + task->vector;
        double value = values[slots[0]];
        double limit = pivot_candidate_limit(value, floor);
        int row = pivot;
        for (int i = 0; i < task->rows && rows[i] < count; ++i) {
            double candidate = values[slots[1 + i]];
            if (__builtin_fabs(candidate) > limit && __builtin_isfinite(candidate)) {
                row = recover_column_pivot(count, columns, indices, panels, floor, values, pivot, ws);
                break;
            }
        }
        if (row < 0) {
            return -1;
        }
        pivots[pivot] = row - pivot;
        int status = factor_node_with_scratch(1, task, panels, targets, floor, 0.0, values, factors,
                                              failed_task, NULL, threads, used_threads, NULL, NULL,
                                              &ws->scratch, &ws->scratch_cap, ws);
        if (status) {
            *failed_task = pivot;
            return status;
        }
    }
    return 0;
}

int bbd_openmp_enabled(void)
{
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

#ifdef _OPENMP

static int evaluate_task(const BbdTask *task, const unsigned long long *panels,
                         double floor, double perturb, const double *values, double *factors,
                         double *delta, int *pivots, const ColumnPivotGuard *guard,
                         int *perturbed_count)
{
    const int w = task->width, r = task->rows, c = task->cols;
    double *diag = factors + task->panel;
    double *left = diag + (size_t)w * w;
    double *right = left + (size_t)w * r;
    if (task->update & BBD_DIRECT_UPDATE) {
        bbd_gather_indexed(1ULL + r + c, values, panels + task->panel, diag);
        if (!valid_pivot(*diag, floor)) {
            if (!apply_pivot_perturb(diag, perturb, perturbed_count))
                return 1;
        }
        if (guard && unstable_column_pivot(task, guard, *diag, left))
            return 1;
        scale_scalar_panel(r, *diag, left);
        return 0;
    }
    bbd_gather_indexed((unsigned long long)w * (w + (unsigned long long)r + c),
                       values, panels + task->panel, diag);
    if (guard && unstable_column_pivot(task, guard, *diag, left))
        return 1;
    return factor_block(w, r, c, floor, perturb, diag, left, right, delta,
                        pivots && w > 1 ? pivots + task->pivot : NULL, 1, NULL, perturbed_count);
}
#endif

#include "level_plan.inc"

static int factor_levels_ws(int levels, const int *offsets, const BbdTask *tasks,
                         const unsigned long long *panels, const unsigned long long *targets,
                         double floor, double perturb, double *values, double *factors, int threads,
                         int *failed_task, int *used_threads, int *pivots,
                         const ColumnPivotGuard *guard, int *perturbed_count, BbdWorkspace *ws)
{
    *used_threads = 1;
    if (perturbed_count)
        *perturbed_count = 0;
#ifdef _OPENMP
    if (threads < 2)
        return factor_node_with_scratch(offsets[levels], tasks, panels, targets, floor, perturb, values, factors,
                           failed_task, pivots, 1, used_threads, guard, perturbed_count,
                           &ws->scratch, &ws->scratch_cap, ws);
    WaveTask *wave = ws->wave;
    size_t wave_cap = ws->wave_cap;
    double *storage = ws->storage;
    size_t storage_cap = ws->storage_cap;
    int final_status = 0;

    for (int level = 0; level < levels; ++level) {
        int begin = offsets[level], count = offsets[level + 1] - begin;
        const BbdLevelPlan *plan = ws->level_plan;
        Level level_info = plan ? plan->level[level] : classify_level(count, tasks+begin, NULL);
        int wave_threads = threads < level_info.cap ? threads : level_info.cap;
        size_t workspace = level_info.workspace;
        if (wave_threads < 2) {
            int status = factor_node_with_scratch(count, tasks + begin, panels, targets, floor,
                                                  perturb, values, factors, failed_task, pivots,
                                                  threads, used_threads, guard, perturbed_count,
                                                  &ws->scratch, &ws->scratch_cap, ws);
            if (status) {
                if (status > 0)
                    *failed_task += begin;
                final_status = status;
                break;
            }
            continue;
        }
        const Partition *part = NULL;
        if (plan && plan->schedule != BBD_LEVEL_GUIDED) {
            part = lookup_partition(&level_info, wave_threads);
            if (!part) {
                final_status = -1;
                break;
            }
            if (workspace) workspace += 7;
        }
        if ((size_t)count > wave_cap) {
            size_t grown = wave_cap ? wave_cap * 2 : 64;
            while (grown < (size_t)count)
                grown *= 2;
            WaveTask *next_wave = realloc(wave, grown * sizeof(*wave));
            if (!next_wave) {
                final_status = -1;
                break;
            }
            wave = next_wave;
            wave_cap = grown;
        }
        if (workspace && ensure_double_buffer(&storage, &storage_cap, workspace) != 0) {
            final_status = -1;
            break;
        }
        size_t offset = 0;
        size_t pad = (-(uintptr_t)storage & 63) / sizeof(double);
        for (int i = 0; i < count; ++i) {
            const BbdTask *t = tasks + begin + i;
            size_t entries = (t->update & BBD_DIRECT_UPDATE) ? 0 : (size_t)t->rows * t->cols;
            wave[i].delta = entries ? storage + (part ? pad + part->delta_offset[i] : offset) : NULL;
            wave[i].status = 0;
            wave[i].perturbed = 0;
            offset += entries;
        }
        int active_threads = 1;
        if (part) {
            /* Minimize (original index, status) together without shared worker writes. */
            uint64_t first = UINT64_MAX;
            int changed = 0;
#pragma omp parallel num_threads(part->workers) reduction(min:first) reduction(+:changed)
            {
                int tid = omp_get_thread_num(), team = omp_get_num_threads();
                if (!tid) active_threads = team;
                for (int b = tid; b < part->workers; b += team) {
                    for (int j = part->thread_ptr[b]; j < part->thread_ptr[b+1]; ++j) {
                        int i = part->task_ids[j];
                        int code = evaluate_task(tasks+begin+i, panels, floor, perturb, values,
                                                 factors, wave[i].delta, pivots, guard, &changed);
                        if (code) {
                            uint64_t failure = ((uint64_t)i << 32) | (uint32_t)code;
                            if (failure < first) first = failure;
                        }
                    }
                }
            }
            if (first != UINT64_MAX) wave[first >> 32].status = (int32_t)first;
            if (perturbed_count) *perturbed_count += changed;
        } else {
#pragma omp parallel for num_threads(wave_threads) schedule(guided)
            for (int i = 0; i < count; ++i) {
                if (i == 0)
                    active_threads = omp_get_num_threads();
                wave[i].status = evaluate_task(tasks + begin + i, panels, floor, perturb, values,
                                               factors, wave[i].delta, pivots, guard,
                                               &wave[i].perturbed);
            }
        }
        if (active_threads > *used_threads)
            *used_threads = active_threads;
        int status = 0;
        for (int i = 0; i < count; ++i) {
            const BbdTask *t = tasks + begin + i;
            if (perturbed_count)
                *perturbed_count += wave[i].perturbed;
            if (!status && wave[i].status) {
                *failed_task = begin + i;
                status = wave[i].status;
            }
            if (!status) {
                if (t->update & BBD_DIRECT_UPDATE) {
                    const double *left = factors + t->panel + 1;
                    add_scalar_update(t, targets, values, left, left + t->rows, threads, used_threads);
                } else if (t->rows && t->cols) {
                    add_task_update(t, targets, values, wave[i].delta);
                }
            }
        }
        if (status) {
            final_status = status;
            break;
        }
    }
    ws->wave = wave;
    ws->wave_cap = wave_cap;
    ws->storage = storage;
    ws->storage_cap = storage_cap;
    return final_status;
#else
    (void)threads;
    return factor_node_with_scratch(offsets[levels], tasks, panels, targets, floor, perturb, values, factors,
                       failed_task, pivots, 1, used_threads, guard, perturbed_count,
                           &ws->scratch, &ws->scratch_cap, ws);
#endif
}

int bbd_factor_pivoted_levels_ws(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws)
{
    return factor_levels_ws(levels, offsets, tasks, panels, targets, floor, 0.0, values, factors,
                         threads, failed_task, used_threads, pivots, NULL, NULL, ws);
}

int bbd_factor_pivoted_levels_perturb_ws(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws)
{
    return factor_levels_ws(levels, offsets, tasks, panels, targets, floor, perturb, values, factors,
                         threads, failed_task, used_threads, pivots, NULL, perturbed_count, ws);
}

int bbd_factor_checked_columns_ws(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws)
{
    const ColumnPivotGuard guard = {indices, offsets[levels]};
    return factor_levels_ws(levels, offsets, tasks, panels, targets, floor, 0.0, values, factors,
                         threads, failed_task, used_threads, NULL, &guard, NULL, ws);
}

int bbd_factor_levels_ws(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws)
{
    return bbd_factor_pivoted_levels_ws(levels, offsets, tasks, panels, targets, floor, values,
                                     factors, threads, failed_task, used_threads, NULL, ws);
}

static void forward_node(int count, const BbdTask *tasks, const int *indices,
                         const double *factors, double *vector, const int *pivots, int scalar_swaps)
{
#ifdef BBD_USE_BLAS
    double stack_buf[256];
    double *heap_buf = NULL;
    size_t heap_cap = 0;
#endif

    for (int task = 0; task < count; ++task) {
        const BbdTask *t = tasks + task;
        const int w = t->width;
        const int rows = t->rows;
        const double *diag = factors + t->panel;
        const double *left = diag + (size_t)w * w;
        double *x = vector + t->pivot;
        if (pivots && (w > 1 || scalar_swaps)) {
            const int *swaps = pivots + t->pivot;
            for (int i = 0; i < w; ++i)
                if (swaps[i] != i)
                    swap_row(1, x + i, x + swaps[i]);
        }
#ifdef BBD_USE_BLAS
        if (w >= 64) {
            cblas_dtrsv(CblasRowMajor, CblasLower, CblasNoTrans, CblasUnit, w, diag, w, x, 1);
        } else
#endif
        {
            for (int i = 1; i < w; ++i) {
                const double *di = diag + (size_t)i * w;
                double acc = x[i];
                for (int j = 0; j < i; ++j)
                    acc -= di[j] * x[j];
                x[i] = acc;
            }
        }
        if (!rows)
            continue;
        const int *row_idx = indices + t->vector;
        if (w == 1) {
            double x0 = x[0];
            for (int i = 0; i < rows; ++i)
                vector[row_idx[i]] -= left[i] * x0;
            continue;
        }
#ifdef BBD_USE_BLAS
        if (w >= 4 && (size_t)rows * w >= 4096) {
            double *tmp = stack_buf;
            if ((size_t)rows > sizeof(stack_buf) / sizeof(stack_buf[0])) {
                if (ensure_double_buffer(&heap_buf, &heap_cap, (size_t)rows) == 0)
                    tmp = heap_buf;
                else
                    tmp = NULL;
            }
            if (tmp) {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, rows, w, 1.0, left, w, x, 1, 0.0, tmp, 1);
                for (int i = 0; i < rows; ++i)
                    vector[row_idx[i]] -= tmp[i];
                continue;
            }
        }
#endif
        for (int i = 0; i < rows; ++i) {
            const double *li = left + (size_t)i * w;
            double acc = 0.0;
            for (int j = 0; j < w; ++j)
                acc += li[j] * x[j];
            vector[row_idx[i]] -= acc;
        }
    }
#ifdef BBD_USE_BLAS
    free(heap_buf);
#endif
}

void bbd_forward_pivoted_node(int count, const BbdTask *tasks, const int *indices,
                              const double *factors, double *vector, const int *pivots)
{
    forward_node(count, tasks, indices, factors, vector, pivots, 0);
}

void bbd_forward_column_recovery(int count, const BbdTask *columns, const int *indices,
                                 const double *factors, double *vector, const int *pivots)
{
    forward_node(count, columns, indices, factors, vector, pivots, 1);
}

void bbd_forward_node(int count, const BbdTask *tasks, const int *indices,
                      const double *factors, double *vector)
{
    bbd_forward_pivoted_node(count, tasks, indices, factors, vector, NULL);
}

void bbd_backward_node(int count, const BbdTask *tasks, const int *indices,
                       const double *factors, double *vector)
{
    double stack_buf[256];
    double *heap_buf = NULL;
    size_t heap_cap = 0;

    for (int task = count - 1; task >= 0; --task) {
        const BbdTask *t = tasks + task;
        const int w = t->width, cols = t->cols;
        const double *diag = factors + t->panel;
        const double *right = diag + (size_t)w * (w + (size_t)t->rows);
        double *x = vector + t->pivot;
        if (cols) {
            const int *col_idx = indices + t->vector + t->rows;
            if (w == 1) {
                double acc = 0.0;
                for (int j = 0; j < cols; ++j)
                    acc += right[j] * vector[col_idx[j]];
                x[0] -= acc;
            } else {
                double *rhs = stack_buf;
                if ((size_t)cols > sizeof(stack_buf) / sizeof(stack_buf[0])) {
                    if (ensure_double_buffer(&heap_buf, &heap_cap, (size_t)cols) == 0)
                        rhs = heap_buf;
                    else
                        rhs = NULL;
                }
                if (rhs) {
                    for (int j = 0; j < cols; ++j)
                        rhs[j] = vector[col_idx[j]];
#ifdef BBD_USE_BLAS
                    if (w >= 4 && (size_t)w * cols >= 4096) {
                        cblas_dgemv(CblasRowMajor, CblasNoTrans, w, cols, -1.0, right, cols,
                                    rhs, 1, 1.0, x, 1);
                    } else
#endif
                    {
                        for (int i = 0; i < w; ++i) {
                            const double *ri = right + (size_t)i * cols;
                            double acc = 0.0;
                            for (int j = 0; j < cols; ++j)
                                acc += ri[j] * rhs[j];
                            x[i] -= acc;
                        }
                    }
                } else {
                    for (int i = 0; i < w; ++i) {
                        const double *ri = right + (size_t)i * cols;
                        double acc = 0.0;
                        for (int j = 0; j < cols; ++j)
                            acc += ri[j] * vector[col_idx[j]];
                        x[i] -= acc;
                    }
                }
            }
        }
#ifdef BBD_USE_BLAS
        if (w >= 64) {
            cblas_dtrsv(CblasRowMajor, CblasUpper, CblasNoTrans, CblasNonUnit, w, diag, w, x, 1);
        } else
#endif
        {
            for (int i = w - 1; i >= 0; --i) {
                const double *di = diag + (size_t)i * w;
                double acc = x[i];
                for (int j = i + 1; j < w; ++j)
                    acc -= di[j] * x[j];
                x[i] = acc / di[i];
            }
        }
    }
    free(heap_buf);
}

static int vector_slot(int index, int start, int stop, int count, const int *external)
{
    if (index >= start && index < stop)
        return index - start;
    int low = 0, high = count;
    while (low < high) {
        int middle = low + (high - low) / 2;
        if (external[middle] < index)
            low = middle + 1;
        else
            high = middle;
    }
    return low < count && external[low] == index ? stop - start + low : -1;
}

int bbd_reindex_node(int count, const BbdTask *tasks, int start, int stop, int *indices,
                     int forward_count, const int *forward, int backward_count, const int *backward)
{
    for (int j = 0; j < count; ++j) {
        const BbdTask *task = tasks + j;
        int *rows = indices + task->vector;
        int *cols = rows + task->rows;
        for (int i = 0; i < task->rows; ++i)
            if ((rows[i] = vector_slot(rows[i], start, stop, forward_count, forward)) < 0)
                return -1;
        for (int i = 0; i < task->cols; ++i)
            if ((cols[i] = vector_slot(cols[i], start, stop, backward_count, backward)) < 0)
                return -1;
    }
    return 0;
}

int bbd_factor_node(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_node_ws(count, tasks, panels, targets, floor, values, factors, failed_task, ws);
    bbd_workspace_destroy(ws);
    return status;
}

int bbd_factor_levels(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_levels_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, ws);
    bbd_workspace_destroy(ws);
    return status;
}

int bbd_factor_pivoted_levels(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_pivoted_levels_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, pivots, ws);
    bbd_workspace_destroy(ws);
    return status;
}

int bbd_factor_pivoted_levels_perturb(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_pivoted_levels_perturb_ws(levels, offsets, tasks, panels, targets, floor, perturb, values, factors, threads, failed_task, used_threads, pivots, perturbed_count, ws);
    bbd_workspace_destroy(ws);
    return status;
}

int bbd_factor_checked_columns(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_checked_columns_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, indices, ws);
    bbd_workspace_destroy(ws);
    return status;
}

int bbd_factor_column_recovery(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots)
{
    BbdWorkspace *ws = bbd_workspace_create();
    if (!ws) return -1;
    int status = bbd_factor_column_recovery_ws(count, columns, indices, panels, targets, floor, values, factors, threads, failed_task, used_threads, pivots, ws);
    bbd_workspace_destroy(ws);
    return status;
}

/* Optional immutable descriptors; the M1 workspace ABI remains available. */
int bbd_factor_node_ws_plan(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != count)) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = tasks;
    int status = bbd_factor_node_ws(count, tasks, panels, targets, floor, values, factors, failed_task, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_column_recovery_ws_plan(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != count)) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = columns;
    int status = bbd_factor_column_recovery_ws(count, columns, indices, panels, targets, floor, values, factors, threads, failed_task, used_threads, pivots, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_pivoted_levels_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != offsets[levels])) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = tasks;
    int status = bbd_factor_pivoted_levels_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, pivots, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_pivoted_levels_perturb_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != offsets[levels])) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = tasks;
    int status = bbd_factor_pivoted_levels_perturb_ws(levels, offsets, tasks, panels, targets, floor, perturb, values, factors, threads, failed_task, used_threads, pivots, perturbed_count, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_checked_columns_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != offsets[levels])) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = tasks;
    int status = bbd_factor_checked_columns_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, indices, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_levels_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws, const BbdUpdatePlan *update_plan)
{
    if (!ws || (update_plan && update_plan->count != offsets[levels])) return -1;
    ws->update_plan = update_plan;
    ws->update_tasks = tasks;
    int status = bbd_factor_levels_ws(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, ws);
    ws->update_plan = NULL;
    ws->update_tasks = NULL;
    return status;
}

int bbd_factor_pivoted_levels_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan)
{
    if (!ws || (level_plan && (level_plan->levels != levels ||
        level_plan->tasks != tasks || level_plan->offsets != offsets))) return -1;
    ws->level_plan = level_plan;
    int rc = bbd_factor_pivoted_levels_ws_plan(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, pivots, ws, update_plan);
    ws->level_plan = NULL;
    return rc;
}

int bbd_factor_pivoted_levels_perturb_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan)
{
    if (!ws || (level_plan && (level_plan->levels != levels ||
        level_plan->tasks != tasks || level_plan->offsets != offsets))) return -1;
    ws->level_plan = level_plan;
    int rc = bbd_factor_pivoted_levels_perturb_ws_plan(levels, offsets, tasks, panels, targets, floor, perturb, values, factors, threads, failed_task, used_threads, pivots, perturbed_count, ws, update_plan);
    ws->level_plan = NULL;
    return rc;
}

int bbd_factor_checked_columns_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan)
{
    if (!ws || (level_plan && (level_plan->levels != levels ||
        level_plan->tasks != tasks || level_plan->offsets != offsets))) return -1;
    ws->level_plan = level_plan;
    int rc = bbd_factor_checked_columns_ws_plan(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, indices, ws, update_plan);
    ws->level_plan = NULL;
    return rc;
}

int bbd_factor_levels_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan)
{
    if (!ws || (level_plan && (level_plan->levels != levels ||
        level_plan->tasks != tasks || level_plan->offsets != offsets))) return -1;
    ws->level_plan = level_plan;
    int rc = bbd_factor_levels_ws_plan(levels, offsets, tasks, panels, targets, floor, values, factors, threads, failed_task, used_threads, ws, update_plan);
    ws->level_plan = NULL;
    return rc;
}
