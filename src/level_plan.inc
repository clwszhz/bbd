/* Included after the update and workspace helpers in kernels.c. */
typedef unsigned long long Cost;
typedef __uint128_t Wide;

int bbd_task_flops(const BbdTask *t, BbdTaskFlops *out)
{
    if (!t || !out || t->width < 1 || t->rows < 0 || t->cols < 0) return -1;
    Wide w = t->width, r = t->rows, c = t->cols;
    Wide d = w*(w-1)*(4*w+1)/6, l = r*w*w, u = c*w*(w-1);
    Wide s = 2*w*r*c, commit = (t->update & BBD_DIRECT_UPDATE) ? s : r*c;
    Wide eval = d+l+u+s-commit;
    if (eval+commit > UINT64_MAX) return -1;
    *out = (BbdTaskFlops){d,l,u,l+u,s,s-commit,eval,commit,eval ? eval : 1};
    return 0;
}

typedef struct Partition {
    int workers, *thread_ptr, *task_ids;
    size_t *delta_offset;
    struct Partition *next;
} Partition;

typedef struct {
    int cap;
    size_t workspace;
    Partition *parts;
} Level;

struct BbdLevelPlan {
    int levels, schedule;
    const BbdTask *tasks;
    const int *offsets;
    size_t wave, storage, scratch, runs, pivot_slots;
    BbdLevelPlanStats stats;
    Level level[];
};

typedef struct { Cost weight; int id; } Job;

static int heavier_first(const void *a, const void *b)
{
    const Job *x = a, *y = b;
    if (x->weight == y->weight) return x->id - y->id;
    return x->weight > y->weight ? -1 : 1;
}

/* Also usable for inspecting a single hypothetical partition below the wave threshold. */
int bbd_level_assignment(int n, const BbdTask *tasks, int schedule, int workers,
                         int *owner, double *imbalance)
{
    if (!tasks || !owner || !imbalance || workers < 1 || workers > n ||
        (schedule != BBD_LEVEL_FLOP_STATIC && schedule != BBD_LEVEL_FLOP_LPT)) return -1;
    Job *jobs = calloc(n, sizeof(Job));
    Cost *load = calloc(workers, sizeof(Cost));
    int *labels = calloc(workers, sizeof(int));
    int rc = -1;
    if (!jobs || !load || !labels) goto done;
    Cost total = 0, peak = 0;
    for (int i = 0; i < n; ++i) {
        BbdTaskFlops f;
        if (bbd_task_flops(tasks+i, &f) || UINT64_MAX-total < f.weight) goto done;
        jobs[i] = (Job){f.weight,i};
        total += f.weight;
    }
    if (schedule == BBD_LEVEL_FLOP_LPT)
        qsort(jobs, n, sizeof(Job), heavier_first);
    Cost prefix = 0;
    int b = 0;
    for (int i = 0; i < n; ++i) {
        if (schedule == BBD_LEVEL_FLOP_LPT) {
            b = 0;
            for (int j = 1; j < workers; ++j)
                if (load[j] < load[b]) b = j;
        } else if (b+1 < workers && load[b] &&
                   (n-i == workers-b-1 ||
                    (2*(Wide)prefix+jobs[i].weight)*workers >= 2*(Wide)total*(b+1))) {
            ++b;
        }
        owner[jobs[i].id] = b;
        prefix += jobs[i].weight;
        load[b] += jobs[i].weight;
        if (peak < load[b]) peak = load[b];
    }
    /* Canonical physical thread numbering by first task, after all greedy ties. */
    int next = 0;
    for (int i = 0; i < n; ++i) {
        int *label = labels + owner[i];
        if (!*label) *label = ++next;
        owner[i] = *label-1;
    }
    *imbalance = (double)peak*workers/total;
    rc = 0;
done:
    free(labels);
    free(load);
    free(jobs);
    return rc;
}

void bbd_level_plan_destroy(BbdLevelPlan *p)
{
    if (!p) return;
    for (int l = 0; l < p->levels; ++l) {
        Partition *part = p->level[l].parts;
        while (part) {
            Partition *next = part->next;
            free(part->thread_ptr);
            free(part->task_ids);
            free(part->delta_offset);
            free(part);
            part = next;
        }
    }
    free(p);
}

static const Partition *lookup_partition(const Level *level, int workers)
{
    for (Partition *q = level->parts; q; q = q->next)
        if (q->workers == workers) return q;
    return NULL;
}

static int make_partition(BbdLevelPlan *p, Level *level, const BbdTask *tasks, int n, int workers)
{
    Partition *q = calloc(1, sizeof(*q));
    if (!q) return -1;
    q->next = level->parts;
    level->parts = q;
    q->workers = workers;
    q->thread_ptr = calloc((size_t)workers+1, sizeof(int));
    q->task_ids = calloc(n, sizeof(int));
    q->delta_offset = calloc(n, sizeof(size_t));
    int *owner = calloc(n, sizeof(int));
    double imbalance;
    if (!q->thread_ptr || !q->task_ids || !q->delta_offset || !owner ||
        bbd_level_assignment(n, tasks, p->schedule, workers, owner, &imbalance)) {
        free(owner);
        return -1;
    }
    if (imbalance > p->stats.max_predicted_imbalance)
        p->stats.max_predicted_imbalance = imbalance;
    for (int i = 0; i < n; ++i) ++q->thread_ptr[owner[i]];
    for (int b = 1; b <= workers; ++b) q->thread_ptr[b] += q->thread_ptr[b-1];
    for (int i = n-1; i >= 0; --i) q->task_ids[--q->thread_ptr[owner[i]]] = i;
    free(owner);
    size_t offset = 0;
    for (int b = 0; b < workers; ++b) {
        offset = (offset+7) & ~(size_t)7;
        for (int j = q->thread_ptr[b]; j < q->thread_ptr[b+1]; ++j) {
            int i = q->task_ids[j];
            q->delta_offset[i] = offset;
            if (!(tasks[i].update & BBD_DIRECT_UPDATE))
                offset += (size_t)tasks[i].rows*tasks[i].cols;
        }
    }
    if (offset > level->workspace) level->workspace = offset;
    return 0;
}

static Level classify_level(int n, const BbdTask *tasks, BbdLevelPlanStats *stats)
{
    Level level = {0};
    if (n <= 1) return level;
    Wide work = 0;
    int direct = 0;
    for (int i = 0; i < n; ++i) {
        const BbdTask *t = tasks+i;
        size_t entries = (size_t)t->rows*t->cols;
        if (t->update & BBD_DIRECT_UPDATE) direct = 1;
        else if (use_tiled_update(t, entries)) {
            if (stats) ++stats->tiled_fallback_levels;
            return level;
        } else if (entries > 8*1024*1024-level.workspace) {
            if (stats) ++stats->workspace_fallback_levels;
            return level;
        } else level.workspace += entries;
        work += (Wide)t->width*(1ULL+t->rows)*(1ULL+t->cols);
    }
    if (direct && work >= 4096) level.cap = n;
    else if (work >= 131072) level.cap = work/32768 < (Wide)n ? (int)(work/32768) : n;
    return level;
}

BbdLevelPlan *bbd_level_plan_create(int levels, const int *offsets, const BbdTask *tasks,
    const unsigned long long *targets, const BbdUpdatePlan *updates, int schedule,
    int budget_count, const int *budgets)
{
    (void)targets;
    if (levels < 0 || !offsets || offsets[0] || (!tasks && offsets[levels]) ||
        (updates && updates->count != offsets[levels]) || schedule < 0 || schedule > 2 ||
        budget_count < 1 || !budgets) return NULL;
    BbdLevelPlan *p = calloc(1, sizeof(*p)+(size_t)levels*sizeof(Level));
    if (!p) return NULL;
    p->levels = levels;
    p->tasks = tasks;
    p->offsets = offsets;
    p->schedule = schedule;
    int cap = 1;
    for (int k = 0; k < budget_count; ++k) {
        if (budgets[k] < 1) goto fail;
        if (cap < budgets[k]) cap = budgets[k];
    }
    for (int l = 0; l < levels; ++l) {
        if (offsets[l+1] < offsets[l] || offsets[l+1] > offsets[levels]) goto fail;
        int n = offsets[l+1]-offsets[l];
        if (!n) continue;
        const BbdTask *base = tasks+offsets[l];
        Wide eval = 0, commit = 0;
        for (int i = 0; i < n; ++i) {
            const BbdTask *t = base+i;
            BbdTaskFlops f;
            if (bbd_task_flops(t, &f)) goto fail;
            eval += f.eval;
            commit += f.commit;
            size_t cols = t->cols, need = (size_t)t->rows*cols;
            if (t->width == 1) {
                if (p->pivot_slots < 2*(cols+1)) p->pivot_slots = 2*(cols+1);
                continue;
            }
            if (use_tiled_update(t, need)) {
                size_t rows = schur_tile_entries(t)/cols;
                if (!rows) rows = 1;
                size_t tiles = 1+(t->rows-1)/rows;
                size_t threshold = (t->update & BBD_PACKED_UPDATES) ? 1048576 : 2097152;
                size_t teams = need*(Wide)t->width >= threshold ? (size_t)cap : 1;
                need = rows*cols*(teams < tiles ? teams : tiles);
                if (p->runs < cols/16) p->runs = cols/16;
            }
            if (need > p->scratch) p->scratch = need;
        }
        Level *level = p->level+l;
        *level = classify_level(n, base, &p->stats);
        if (cap < 2 || level->cap < 2) continue;
        if (eval > UINT64_MAX-p->stats.wave_eval_flops ||
            commit > UINT64_MAX-p->stats.ordered_commit_flops) goto fail;
        ++p->stats.wave_levels;
        p->stats.wave_tasks += n;
        p->stats.wave_eval_flops += eval;
        p->stats.ordered_commit_flops += commit;
        if (schedule != BBD_LEVEL_GUIDED)
            for (int k = 0; k < budget_count; ++k) {
                int w = budgets[k] < level->cap ? budgets[k] : level->cap;
                if (w > 1 && !lookup_partition(level,w) && make_partition(p,level,base,n,w)) goto fail;
            }
        if (p->wave < (size_t)n) p->wave = n;
        if (p->storage < level->workspace) p->storage = level->workspace;
    }
    return p;
fail:
    bbd_level_plan_destroy(p);
    return NULL;
}

int bbd_level_plan_stats(const BbdLevelPlan *p, BbdLevelPlanStats *out)
{
    if (!p || !out) return -1;
    *out = p->stats;
    return 0;
}

int bbd_workspace_reserve_levels(BbdWorkspace *ws, const BbdLevelPlan *p)
{
    if (!ws || !p) return -1;
#define RESERVE(field, amount) do { \
    size_t count = (amount); \
    if (ws->field##_cap < count) { \
        if (count > SIZE_MAX/sizeof(*ws->field)) return -1; \
        void *buf = realloc(ws->field, count*sizeof(*ws->field)); \
        if (!buf) return -1; \
        ws->field = buf; \
        ws->field##_cap = count; \
    } \
} while (0)
    RESERVE(wave, p->wave);
    RESERVE(storage, p->storage ? p->storage+7 : 0);
    RESERVE(scratch, p->scratch);
    RESERVE(runs, p->runs);
    RESERVE(pivot_slots, p->pivot_slots);
#undef RESERVE
    return 0;
}
