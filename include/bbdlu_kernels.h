#ifndef BBDLU_KERNELS_H
#define BBDLU_KERNELS_H

int bbd_blas_enabled(void);
int bbd_lapack_enabled(void);
void bbd_set_blas_threads(int threads);
void bbd_set_blas_resize_allowed(int allowed);
void bbd_set_pivot_tolerance(double tol);

int bbd_factor(int width, int rows, int cols, double floor,
               double *diagonal, double *left, double *right, double *delta);

int bbd_factor_indexed(int width, int rows, int cols, double floor,
                       const double *values, const unsigned long long *diagonal_slots,
                       const unsigned long long *left_slots, const unsigned long long *right_slots,
                       double *diagonal, double *left, double *right, double *delta);
void bbd_add_indexed(unsigned long long count, double *values,
                     const unsigned long long *slots, const double *delta);
void bbd_gather_indexed(unsigned long long count, const double *values,
                        const unsigned long long *slots, double *result);
unsigned long long bbd_encode_slot_runs(unsigned long long count, const unsigned long long *slots,
                                        unsigned long long capacity, unsigned long long *runs);
void bbd_gather_runs(unsigned long long count, const double *values,
                     const unsigned long long *runs, double *result);
void bbd_add_runs(unsigned long long count, double *values,
                  const unsigned long long *runs, const double *delta);
void bbd_zero_values(unsigned long long count, double *values, int threads);
void bbd_add_distinct(unsigned long long count, double *values, const unsigned long long *slots,
                     const double *delta, int threads);
void bbd_gather_indexed_threaded(unsigned long long count, const double *values,
                                const unsigned long long *slots, double *result, int threads);
int bbd_split_slot_runs(unsigned long long run_count, const unsigned long long *runs,
                        unsigned long long count, int workers, unsigned long long *starts);
void bbd_gather_run_chunks(unsigned long long count, const double *values, const unsigned long long *runs,
                           double *result, int workers, const unsigned long long *starts);
void bbd_add_run_chunks(unsigned long long count, double *values, const unsigned long long *runs,
                        const double *delta, int workers, const unsigned long long *starts);

typedef struct {
    int pivot, width, rows, cols;
    unsigned long long panel, update, vector;
} BbdTask;

#define BBD_COMPRESSED_TARGETS (1ULL << 63)
#define BBD_SHARED_TARGETS (1ULL << 62)
#define BBD_DIRECT_UPDATE (1ULL << 61)
#define BBD_ORDERED_UPDATES (1ULL << 60)
#define BBD_PACKED_UPDATES (1ULL << 59)
#define BBD_UPDATE_FLAGS (BBD_COMPRESSED_TARGETS | BBD_SHARED_TARGETS | BBD_DIRECT_UPDATE | BBD_ORDERED_UPDATES | BBD_PACKED_UPDATES)
#define BBD_DENSE_TARGET_ROW (1ULL << 63)
#define BBD_TARGET_ROW_INTERVAL (1ULL << 62)
#define BBD_PACKED_TARGET_ROW (1ULL << 61)

typedef struct BbdUpdatePlan BbdUpdatePlan;
BbdUpdatePlan *bbd_update_plan_create(int count, const BbdTask *tasks, const unsigned long long *targets);
void bbd_update_plan_destroy(BbdUpdatePlan *plan);

typedef struct BbdWorkspace BbdWorkspace;
BbdWorkspace *bbd_workspace_create(void);
/* Arm the final tiled task, factor normally, then resume up to each exclusive
 * tile end. Keep the task, update plan, values and factors alive throughout. */
int bbd_terminal_tile_rows(const BbdTask *task);
int bbd_factor_terminal_prepare(BbdWorkspace *ws, const BbdTask *task);
int bbd_update_tile_range(BbdWorkspace *ws, int end_tile, int *used_threads);
void bbd_schur_slice(double *values, const unsigned long long *slots, double *wire,
                     unsigned long long first, unsigned long long count, int runs,
                     unsigned long long run, unsigned long long skip, int gather);
void bbd_workspace_destroy(BbdWorkspace *ws);

int bbd_factor_node(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task);
int bbd_factor_dense_pivoted(int width, const unsigned long long *panels, double floor,
                             const double *values, double *factors, int *pivots);
int bbd_openmp_enabled(void);
int bbd_factor_levels(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads);
int bbd_factor_pivoted_levels(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots);
int bbd_factor_pivoted_levels_perturb(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count);
/* For a schedule with one task per owned column. Report a conservative local
 * pivot rejection so the owner can restore the input and replay with row swaps. */
int bbd_factor_checked_columns(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices);
int bbd_factor_column_recovery(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots);
void bbd_forward_node(int count, const BbdTask *tasks, const int *indices,
                      const double *factors, double *vector);
void bbd_forward_pivoted_node(int count, const BbdTask *tasks, const int *indices,
                              const double *factors, double *vector, const int *pivots);
void bbd_forward_column_recovery(int count, const BbdTask *columns, const int *indices,
                                 const double *factors, double *vector, const int *pivots);
void bbd_backward_node(int count, const BbdTask *tasks, const int *indices,
                       const double *factors, double *vector);
int bbd_reindex_node(int count, const BbdTask *tasks, int start, int stop, int *indices,
                     int forward_count, const int *forward, int backward_count, const int *backward);

int bbd_factor_node_ws(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task, BbdWorkspace *ws);
int bbd_factor_levels_ws(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws);
int bbd_factor_pivoted_levels_ws(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws);
int bbd_factor_pivoted_levels_perturb_ws(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws);
int bbd_factor_checked_columns_ws(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws);
int bbd_factor_column_recovery_ws(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws);

int bbd_factor_node_ws_plan(int count, const BbdTask *tasks, const unsigned long long *panels,
                    const unsigned long long *targets, double floor, double *values,
                    double *factors, int *failed_task, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);
int bbd_factor_column_recovery_ws_plan(int count, const BbdTask *columns, const int *indices,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);
int bbd_factor_pivoted_levels_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);
int bbd_factor_pivoted_levels_perturb_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);
int bbd_factor_checked_columns_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);
int bbd_factor_levels_ws_plan(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws, const BbdUpdatePlan *update_plan);


int bbd_get_blas_threads(void);
typedef enum {
    BBD_LEVEL_GUIDED = 0, BBD_LEVEL_FLOP_STATIC = 1, BBD_LEVEL_FLOP_LPT = 2
} BbdLevelSchedule;
typedef struct {
    unsigned long long diagonal, lower, upper, panels, schur, product, eval, commit, weight;
} BbdTaskFlops;
typedef struct {
    unsigned long long wave_levels, wave_tasks, wave_eval_flops, ordered_commit_flops;
    unsigned long long tiled_fallback_levels, workspace_fallback_levels;
    double max_predicted_imbalance;
} BbdLevelPlanStats;
typedef struct BbdLevelPlan BbdLevelPlan;
int bbd_task_flops(const BbdTask *task, BbdTaskFlops *out);
int bbd_level_assignment(int n, const BbdTask *tasks, int schedule, int workers,
                         int *owner, double *imbalance);
/* Tasks and offsets must remain immutable and alive until plan destruction. */
BbdLevelPlan *bbd_level_plan_create(int levels, const int *offsets, const BbdTask *tasks,
    const unsigned long long *targets, const BbdUpdatePlan *updates, int schedule,
    int budget_count, const int *thread_budgets);
void bbd_level_plan_destroy(BbdLevelPlan *plan);
int bbd_workspace_reserve_levels(BbdWorkspace *ws, const BbdLevelPlan *plan);
int bbd_level_plan_stats(const BbdLevelPlan *plan, BbdLevelPlanStats *out);
int bbd_factor_pivoted_levels_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                              const unsigned long long *panels, const unsigned long long *targets,
                              double floor, double *values, double *factors, int threads,
                              int *failed_task, int *used_threads, int *pivots, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan);
int bbd_factor_pivoted_levels_perturb_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                                      const unsigned long long *panels, const unsigned long long *targets,
                                      double floor, double perturb, double *values, double *factors,
                                      int threads, int *failed_task, int *used_threads,
                                      int *pivots, int *perturbed_count, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan);
int bbd_factor_checked_columns_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                               const unsigned long long *panels, const unsigned long long *targets,
                               double floor, double *values, double *factors, int threads,
                               int *failed_task, int *used_threads, const int *indices, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan);
int bbd_factor_levels_ws_plan_v2(int levels, const int *offsets, const BbdTask *tasks,
                      const unsigned long long *panels, const unsigned long long *targets,
                      double floor, double *values, double *factors, int threads,
                      int *failed_task, int *used_threads, BbdWorkspace *ws, const BbdUpdatePlan *update_plan,
                              const BbdLevelPlan *level_plan);

#endif
