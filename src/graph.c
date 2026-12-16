#include "bbdlu_csc.h"

#include <limits.h>
#include <stdlib.h>

int bbd_csc_graph(int n, const int *p, const int *rows, int *offsets, int *edges)
{
    if (n <= 0 || p[n] > INT_MAX / 2)
        return -1;
    int *count = calloc((size_t)n + 1, sizeof(*count));
    int *cursor = calloc((size_t)n, sizeof(*cursor));
    int *transpose = malloc(((size_t)p[n] + 1) * sizeof(*transpose));
    if (!count || !cursor || !transpose) {
        free(count);
        free(cursor);
        free(transpose);
        return -1;
    }
    for (int j = 0; j < p[n]; ++j)
        ++count[rows[j] + 1];
    for (int row = 0; row < n; ++row) {
        count[row + 1] += count[row];
        cursor[row] = count[row];
    }
    for (int col = 0; col < n; ++col)
        for (int j = p[col]; j < p[col + 1]; ++j)
            transpose[cursor[rows[j]]++] = col;
    int size = 0;
    offsets[0] = 0;
    for (int v = 0; v < n; ++v) {
        int low = p[v], high = p[v + 1], back = count[v], back_end = count[v + 1];
        while (low < high || back < back_end) {
            int a = low < high ? rows[low] : n;
            int b = back < back_end ? transpose[back] : n;
            int neighbor = a < b ? a : b;
            low += a == neighbor;
            back += b == neighbor;
            if (neighbor != v)
                edges[size++] = neighbor;
        }
        offsets[v + 1] = size;
    }
    free(count);
    free(cursor);
    free(transpose);
    return size;
}

static int compare_int(const void *left, const void *right)
{
    int a = *(const int *)left, b = *(const int *)right;
    return (a > b) - (a < b);
}

int bbd_csc_graph_matched(int n, const int *p, const int *rows, const int *row_to_pair,
                          int *offsets, int *edges)
{
    if (n <= 0 || p[n] > INT_MAX / 2)
        return -1;
    int *matched = malloc(((size_t)p[n] + 1) * sizeof(*matched));
    if (!matched)
        return -1;
    for (int col = 0; col < n; ++col) {
        int begin = p[col], end = p[col + 1];
        int previous = -1, ordered = 1;
        for (int j = begin; j < end; ++j) {
            int pair = row_to_pair[rows[j]];
            matched[j] = pair;
            ordered &= previous < pair;
            previous = pair;
        }
        if (!ordered)
            qsort(matched + begin, (size_t)(end - begin), sizeof(int), compare_int);
    }
    int size = bbd_csc_graph(n, p, matched, offsets, edges);
    free(matched);
    return size;
}

int bbd_graph_extract_workspace(int n, const int *offsets, const int *edges, int count,
                                const int *vertices, int *local_offsets, int *local_indices, int *mapping)
{
    int ordered = 1;
    for (int i = 0; i < count; ++i) {
        int vertex = vertices[i];
        if (vertex < 0 || vertex >= n || mapping[vertex] >= 0) {
            for (int j = 0; j < i; ++j)
                mapping[vertices[j]] = -1;
            return -1;
        }
        mapping[vertex] = i;
        ordered &= i == 0 || vertices[i - 1] < vertex;
    }
    int filled = 0;
    local_offsets[0] = 0;
    for (int i = 0; i < count; ++i) {
        int vertex = vertices[i], previous = filled;
        for (int j = offsets[vertex]; j < offsets[vertex + 1]; ++j) {
            int neighbor = mapping[edges[j]];
            if (neighbor >= 0)
                local_indices[filled++] = neighbor;
        }
        if (!ordered && filled - previous > 1)
            qsort(local_indices + previous, (size_t)(filled - previous), sizeof(int), compare_int);
        local_offsets[i + 1] = filled;
    }
    for (int i = 0; i < count; ++i)
        mapping[vertices[i]] = -1;
    return filled;
}

int bbd_graph_extract(int n, const int *offsets, const int *edges, int count, const int *vertices,
                      int *local_offsets, int *local_indices)
{
    int *mapping = malloc((size_t)n * sizeof(*mapping));
    if (!mapping)
        return -1;
    for (int i = 0; i < n; ++i)
        mapping[i] = -1;
    int filled = bbd_graph_extract_workspace(n, offsets, edges, count, vertices,
                                             local_offsets, local_indices, mapping);
    free(mapping);
    return filled;
}

long long bbd_graph_extract_upper(const int *offsets, int count, const int *vertices)
{
    long long total = 0;
    for (int i = 0; i < count; ++i) {
        int v = vertices[i];
        total += (long long)(offsets[v + 1] - offsets[v]);
    }
    return total;
}

int bbd_graph_peel_hubs(const int *offsets, int count, const int *vertices, int threshold,
                        int *kept, int *hubs, int *hub_count)
{
    int n_kept = 0, n_hubs = 0;
    for (int i = 0; i < count; ++i) {
        int v = vertices[i];
        int deg = offsets[v + 1] - offsets[v];
        if (deg > threshold)
            hubs[n_hubs++] = v;
        else
            kept[n_kept++] = v;
    }
    if (hub_count)
        *hub_count = n_hubs;
    return n_kept;
}

static int separator_counts(int n, const int *offsets, const int *edges, const int *parts, int *counts)
{
    for (int i = 0; i < n; ++i) {
        if (parts[i] < 0 || parts[i] > 2)
            return 0;
        ++counts[parts[i]];
        if (parts[i] == 0)
            for (int j = offsets[i]; j < offsets[i + 1]; ++j)
                if (parts[edges[j]] == 1)
                    return 0;
    }
    return 1;
}

int bbd_graph_check_separator(int n, const int *offsets, const int *edges, const int *parts, int expected)
{
    int counts[3] = {0};
    return separator_counts(n, offsets, edges, parts, counts) && counts[2] == expected;
}

int bbd_graph_group_separator(int n, const int *offsets, const int *edges, const int *parts, int expected,
                              const int *vertices, int *grouped, int *boundaries)
{
    int counts[3] = {0};
    if (!separator_counts(n, offsets, edges, parts, counts) || counts[2] != expected)
        return 0;
    int next[3] = {0, counts[0], counts[0] + counts[1]};
    boundaries[0] = next[1];
    boundaries[1] = next[2];
    for (int i = 0; i < n; ++i)
        grouped[next[parts[i]]++] = vertices[i];
    return 1;
}

/* Indexed max heap: degrees only decrease, so updates need just sift-down.
 * Unlike a lazy heap, its memory stays O(n), even on very large cut graphs. */
typedef struct {
    int *heap, *position, *degree;
    const int *parts, *sizes, *vertices;
    int count;
} CutHeap;

static int cut_precedes(const CutHeap *h, int a, int b)
{
    if (h->degree[a] != h->degree[b])
        return h->degree[a] > h->degree[b];
    int sa = h->sizes[h->parts[a]], sb = h->sizes[h->parts[b]];
    return sa != sb ? sa > sb : h->vertices[a] > h->vertices[b];
}

static void cut_sift_down(CutHeap *h, int at)
{
    int vertex = h->heap[at];
    while (at < h->count / 2) {
        int child = 2 * at + 1;
        if (child + 1 < h->count && cut_precedes(h, h->heap[child + 1], h->heap[child]))
            ++child;
        if (!cut_precedes(h, h->heap[child], vertex))
            break;
        h->heap[at] = h->heap[child];
        h->position[h->heap[at]] = at;
        at = child;
    }
    h->heap[at] = vertex;
    h->position[vertex] = at;
}

int bbd_graph_flat_separator(int n, const int *offsets, const int *edges, int k,
                             const int *parts, const int *vertices, int *grouped,
                             int *boundaries, long long *cut_edges)
{
    if (n < 0 || k < 1)
        return -2;
    int *work = calloc((size_t)3 * ((size_t)n + 1) + 2 * ((size_t)k + 1), sizeof(int));
    unsigned char *selected = calloc((size_t)n + 1, 1);
    if (!work || !selected) {
        free(work);
        free(selected);
        return -1;
    }
    int *degree = work, *heap = degree + n + 1, *position = heap + n + 1;
    int *sizes = position + n + 1, *counts = sizes + k + 1;
    int status = -2;
    for (int v = 0; v < n; ++v) {
        if (parts[v] < 0 || parts[v] >= k)
            goto done;
        ++sizes[parts[v]];
    }
    CutHeap h = {heap, position, degree, parts, sizes, vertices, 0};
    long long directed_cut = 0;
    for (int v = 0; v < n; ++v) {
        for (int j = offsets[v]; j < offsets[v + 1]; ++j) {
            int w = edges[j];
            if (w < 0 || w >= n)
                goto done;
            degree[v] += parts[v] != parts[w];
        }
        directed_cut += degree[v];
        position[v] = -1;
        if (degree[v]) {
            position[v] = h.count;
            heap[h.count++] = v;
        }
    }
    for (int i = h.count / 2; i > 0; --i)
        cut_sift_down(&h, i - 1);
    while (h.count && degree[heap[0]]) {
        int v = heap[0];
        selected[v] = 1;
        position[v] = -1;
        --h.count;
        if (h.count) {
            heap[0] = heap[h.count];
            position[heap[0]] = 0;
            cut_sift_down(&h, 0);
        }
        for (int j = offsets[v]; j < offsets[v + 1]; ++j) {
            int w = edges[j];
            if (parts[w] != parts[v] && !selected[w]) {
                --degree[w];
                cut_sift_down(&h, position[w]);
            }
        }
    }
    /* Verify every cross-part edge is covered before emitting disjoint groups.
     * Each local vertex is emitted exactly once; final tree permutation validation
     * additionally checks global coverage, including peeled hubs. */
    for (int v = 0; v < n; ++v) {
        ++counts[selected[v] ? k : parts[v]];
        if (!selected[v])
            for (int j = offsets[v]; j < offsets[v + 1]; ++j) {
                int w = edges[j];
                if (!selected[w] && parts[w] != parts[v])
                    goto done;
            }
    }
    boundaries[0] = 0;
    for (int p = 0; p <= k; ++p) {
        boundaries[p + 1] = boundaries[p] + counts[p];
        counts[p] = boundaries[p];
    }
    if (boundaries[k + 1] != n)
        goto done;
    for (int v = 0; v < n; ++v)
        grouped[counts[selected[v] ? k : parts[v]]++] = vertices[v];
    *cut_edges = directed_cut / 2;
    status = 0;
done:
    free(work);
    free(selected);
    return status;
}

int bbd_graph_check_order(int n, const int *order)
{
    if (n <= 0)
        return n == 0;
    unsigned char *seen = calloc((size_t)n, sizeof(*seen));
    if (!seen)
        return -1;
    int result = 1;
    for (int i = 0; i < n; ++i) {
        int vertex = order[i];
        if (vertex < 0 || vertex >= n || seen[vertex]) {
            result = 0;
            break;
        }
        seen[vertex] = 1;
    }
    free(seen);
    return result;
}

int bbd_graph_elimination_tree(int n, const int *offsets, const int *edges,
                               const int *order, int *parents)
{
    if (!n)
        return 0;
    int *work = malloc(2 * (size_t)n * sizeof(*work));
    if (!work)
        return -1;
    int *inverse = work, *ancestor = work + n;
    bbd_inverse_order(n, order, inverse);
    // Path compression discovers parents without storing the fill edges.
    for (int pivot = 0; pivot < n; ++pivot) {
        ancestor[pivot] = parents[pivot] = -1;
        int vertex = order[pivot];
        for (int j = offsets[vertex]; j < offsets[vertex + 1]; ++j) {
            int earlier = inverse[edges[j]];
            while (earlier >= 0 && earlier < pivot) {
                int next = ancestor[earlier];
                ancestor[earlier] = pivot;
                if (next < 0)
                    parents[earlier] = pivot;
                earlier = next;
            }
        }
    }
    free(work);
    return 0;
}

/* Gilbert-Ng-Peyton leaf/LCA column counts on the paired undirected graph.
 * The CSR rows also supply the transpose needed by the symmetric algorithm.
 * All tree walks are iterative; workspace is O(n), independent of fill. */
int bbd_graph_column_counts(int n, const int *offsets, const int *edges,
                            const int *order, const int *parents, int *counts)
{
    if (n < 0) return -1;
    if (!n) return 0;
    int *work = malloc(8 * (size_t)n * sizeof(*work));
    if (!work) return -1;
    int *inverse = work, *post = work + n, *head = work + 2*(size_t)n;
    int *next = work + 3*(size_t)n, *stack = work + 4*(size_t)n;
    int *first = work + 5*(size_t)n, *maxfirst = work + 6*(size_t)n;
    int *prevleaf = work + 7*(size_t)n;
    for (int j = 0; j < n; ++j) inverse[j] = head[j] = first[j] = maxfirst[j] = prevleaf[j] = -1;
    for (int j = 0; j < n; ++j) {
        if (order[j] < 0 || order[j] >= n || inverse[order[j]] != -1 ||
            (parents[j] != -1 && (parents[j] <= j || parents[j] >= n))) {
            free(work);
            return -2;
        }
        inverse[order[j]] = j;
    }
    for (int j = n-1; j >= 0; --j) {
        int p = parents[j];
        if (p != -1) { next[j] = head[p]; head[p] = j; }
    }
    int k = 0;
    for (int root = 0; root < n; ++root) {
        if (parents[root] != -1) continue;
        int top = 0;
        stack[0] = root;
        while (top >= 0) {
            int v = stack[top], child = head[v];
            if (child == -1) { --top; post[k++] = v; }
            else { head[v] = next[child]; stack[++top] = child; }
        }
    }
    for (k = 0; k < n; ++k) {
        int j = post[k];
        counts[j] = first[j] == -1;
        while (j != -1 && first[j] == -1) { first[j] = k; j = parents[j]; }
    }
    int *ancestor = head;
    for (int j = 0; j < n; ++j) ancestor[j] = j;
    for (k = 0; k < n; ++k) {
        int j = post[k], parent = parents[j], v = order[j];
        if (parent != -1) --counts[parent];
        for (int p = offsets[v]; p < offsets[v+1]; ++p) {
            int i = inverse[edges[p]];
            if (i <= j || first[j] <= maxfirst[i]) continue;
            maxfirst[i] = first[j];
            int previous = prevleaf[i];
            prevleaf[i] = j;
            ++counts[j];
            if (previous != -1) {
                int q = previous;
                while (q != ancestor[q]) q = ancestor[q];
                while (previous != q) {
                    int a = ancestor[previous];
                    ancestor[previous] = q;
                    previous = a;
                }
                --counts[q];
            }
        }
        if (parent != -1) ancestor[j] = parent;
    }
    for (int j = 0; j < n; ++j)
        if (parents[j] != -1) counts[parents[j]] += counts[j];
    free(work);
    return 0;
}
