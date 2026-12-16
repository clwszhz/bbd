#ifndef BBDLU_SYMBOLIC_H
#define BBDLU_SYMBOLIC_H

#include "bbdlu_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef unsigned long long BbdIndex;

typedef struct {
    int pivot, width, rows, cols, level;
    BbdIndex panel, target, indices;
} BbdSymbolicTask;

typedef struct {
    const BbdSymbolicTask *tasks;
    const BbdIndex *panel_slots, *target_slots, *out_keys, *out_slots;
    const int *indices;
    BbdIndex task_count, panel_count, target_count, index_count, out_count, slot_count;
} BbdSymbolicView;

typedef struct {
    const BbdTask *tasks;
    const int *levels, *boundary_rows, *boundary_cols;
    BbdIndex level_count, row_count, col_count, supernodes, peak_entries;
} BbdPackedView;

typedef struct {
    BbdIndex count;
    const BbdIndex *keys;
    BbdIndex *slots;
} BbdSchurInput;

int bbd_symbolic_analyze(int start, int stop, int width, double extra, BbdIndex limit,
                         BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                         void **owner, int *failed_pivot);
int bbd_symbolic_analyze_compact(int start, int stop, int width, double extra, BbdIndex limit,
                                 BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                 void **owner, int *failed_pivot);
int bbd_symbolic_analyze_assembled(int start, int stop, int width, double extra, BbdIndex limit,
                                  BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                  void **owner, int *failed_pivot, int compact, int dense_width,
                                  int child_count, const BbdSchurInput *children);
int bbd_symbolic_analyze_row_major(int start, int stop, int width, double extra, BbdIndex limit,
                                   BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                   void **owner, int *failed_pivot, int compact, int dense_width,
                                   int child_count, const BbdSchurInput *children);
int bbd_symbolic_analyze_etree(int start, int stop, int width, double extra, BbdIndex limit,
                               BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                               void **owner, int *failed_pivot, int compact, int dense_width,
                               int child_count, const BbdSchurInput *children, int row_major,
                               const int *parents);
int bbd_symbolic_boundary_stats(int node, int stop, BbdIndex vertex_count, const int *block_of,
                                BbdIndex count, const BbdIndex *keys, BbdIndex *cross_level);
/* Explicit tree ancestry supports arbitrary node IDs and child counts. */
int bbd_symbolic_boundary_stats_ancestors(int stop, BbdIndex vertex_count, const int *block_of,
                                         BbdIndex count, const BbdIndex *keys, int ancestor_count,
                                         const int *ancestors, BbdIndex *cross_level);
void bbd_symbolic_free(void *owner);
int bbd_symbolic_pack(void *owner, int start, int stop, BbdPackedView *view);
BbdIndex bbd_symbolic_update_products(const void *owner);
const BbdIndex *bbd_symbolic_input_slots(const void *owner, BbdIndex *count);

#ifdef __cplusplus
}
#endif
#endif
