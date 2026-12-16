/* Exact Eisenstat-Liu nonsymmetric symbolic elimination with symmetric pruning,
 * O(nnz(L+U)) bidirected-chain relaxed supernode formation, single-pass dense-front
 * detection, and zero-hash flat CSR row-major slot packing. */
#include "bbdlu_symbolic.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace {

inline int row_of(BbdIndex key) { return static_cast<int>(key >> 32); }
inline int col_of(BbdIndex key) { return static_cast<int>(key & 0xffffffffULL); }
inline BbdIndex pack_key(int row, int col) {
    return (static_cast<BbdIndex>(static_cast<uint32_t>(row)) << 32) |
           static_cast<BbdIndex>(static_cast<uint32_t>(col));
}

struct Schedule {
    std::vector<BbdSymbolicTask> tasks;
    std::vector<BbdIndex> panels, targets, out_keys, out_slots, input_slots;
    std::vector<int> indices;
    std::vector<BbdTask> packed;
    std::vector<int> levels, boundary_rows, boundary_cols;
    BbdIndex update_products = 0;
};

static inline void unique_sort_int(std::vector<int> &v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

static inline size_t find_sorted_int(const int *data, size_t begin, size_t end, int target) {
    size_t low = begin, high = end;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (data[mid] < target)
            low = mid + 1;
        else
            high = mid;
    }
    return (low < end && data[low] == target) ? low : end;
}

static int analyze_empty_node(int start, BbdIndex inputs, const BbdIndex *keys,
                              BbdSymbolicView *view, void **owner,
                              int child_count, const BbdSchurInput *children,
                              bool packed_rows) {
    auto result = std::make_unique<Schedule>();
    size_t total = static_cast<size_t>(inputs);
    for (int c = 0; c < child_count; ++c)
        total += static_cast<size_t>(children[c].count);

    std::vector<BbdIndex> all_keys;
    all_keys.reserve(total);
    for (BbdIndex i = 0; i < inputs; ++i) {
        if (row_of(keys[i]) < start || col_of(keys[i]) < start)
            return -4;
        all_keys.push_back(keys[i]);
    }
    for (int c = 0; c < child_count; ++c) {
        const BbdSchurInput &ch = children[c];
        for (BbdIndex i = 0; i < ch.count; ++i) {
            if (row_of(ch.keys[i]) < start || col_of(ch.keys[i]) < start)
                return -4;
            all_keys.push_back(ch.keys[i]);
        }
    }
    std::sort(all_keys.begin(), all_keys.end());
    all_keys.erase(std::unique(all_keys.begin(), all_keys.end()), all_keys.end());

    const BbdIndex unique_count = all_keys.size();
    result->out_keys = std::move(all_keys);
    result->out_slots.resize(static_cast<size_t>(unique_count));

    auto lookup_out = [&](BbdIndex key) -> size_t {
        auto it = std::lower_bound(result->out_keys.begin(), result->out_keys.end(), key);
        return static_cast<size_t>(it - result->out_keys.begin());
    };

    if (packed_rows) {
        for (BbdIndex k = 0; k < unique_count; ++k)
            result->out_slots[static_cast<size_t>(k)] = k;
        result->input_slots.resize(static_cast<size_t>(inputs));
        for (BbdIndex i = 0; i < inputs; ++i)
            result->input_slots[static_cast<size_t>(i)] = lookup_out(keys[i]);
        for (int c = 0; c < child_count; ++c) {
            const BbdSchurInput &ch = children[c];
            for (BbdIndex i = 0; i < ch.count; ++i)
                ch.slots[i] = lookup_out(ch.keys[i]);
        }
    } else {
        const BbdIndex empty = ~BbdIndex{0};
        std::vector<BbdIndex> slot_of(static_cast<size_t>(unique_count), empty);
        BbdIndex next_slot = 0;
        bool has_dup = false;
        for (BbdIndex i = 0; i < inputs; ++i) {
            size_t idx = lookup_out(keys[i]);
            if (slot_of[idx] == empty)
                slot_of[idx] = next_slot++;
            else
                has_dup = true;
        }
        for (BbdIndex k = 0; k < unique_count; ++k) {
            if (slot_of[static_cast<size_t>(k)] == empty)
                slot_of[static_cast<size_t>(k)] = next_slot++;
            result->out_slots[static_cast<size_t>(k)] = slot_of[static_cast<size_t>(k)];
        }
        if (has_dup) {
            result->input_slots.resize(static_cast<size_t>(inputs));
            for (BbdIndex i = 0; i < inputs; ++i)
                result->input_slots[static_cast<size_t>(i)] = slot_of[lookup_out(keys[i])];
        }
        for (int c = 0; c < child_count; ++c) {
            const BbdSchurInput &ch = children[c];
            for (BbdIndex i = 0; i < ch.count; ++i)
                ch.slots[i] = slot_of[lookup_out(ch.keys[i])];
        }
    }

    *view = {nullptr, nullptr, nullptr, result->out_keys.data(), result->out_slots.data(),
             nullptr, 0, 0, 0, 0, unique_count, unique_count};
    *owner = result.release();
    return 0;
}

static int analyze_core(int start, int stop, int width, double extra, BbdIndex limit,
                        BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                        void **owner, int *failed_pivot, bool compact, int dense_width,
                        int child_count, const BbdSchurInput *children, int row_major,
                        const int *parents) {
    *owner = nullptr;
    *failed_pivot = start;
    try {
        const int nI = stop - start;
        const bool packed_rows = (row_major == 2) && compact;
        if (nI == 0) {
            return analyze_empty_node(start, inputs, keys, view, owner,
                                      child_count, children, packed_rows);
        }

        const BbdIndex order = static_cast<BbdIndex>(nI);
        const BbdIndex dense_entries = order * order;
        const BbdIndex empty = ~BbdIndex{0};

        auto affordable_dense = [&](BbdIndex nnz_est) -> bool {
            if (order < 192 || order > 16384)
                return false;
            BbdIndex cap_w = static_cast<BbdIndex>(std::max(width, dense_width));
            if (order > cap_w || width <= 1)
                return false;
            if (dense_width > 0 && order <= static_cast<BbdIndex>(dense_width)) {
                if (order <= 4096)
                    return 3 * nnz_est >= dense_entries;
                return 2 * nnz_est >= dense_entries;
            }
            return 3 * nnz_est >= 2 * dense_entries && dense_entries <= (1.0 + extra) * nnz_est;
        };

        /* 1. Validate inputs, collect external global vertices >= stop. */
        BbdIndex total_in = inputs;
        for (int c = 0; c < child_count; ++c)
            total_in += children[c].count;

        std::vector<int> ext_global;
        bool all_inside = true;
        for (BbdIndex i = 0; i < inputs; ++i) {
            int r = row_of(keys[i]), c = col_of(keys[i]);
            if (r < start || c < start)
                return -4;
            if (r >= stop) {
                ext_global.push_back(r);
                all_inside = false;
            }
            if (c >= stop) {
                ext_global.push_back(c);
                all_inside = false;
            }
        }
        for (int ch = 0; ch < child_count; ++ch) {
            const BbdSchurInput &in = children[ch];
            for (BbdIndex i = 0; i < in.count; ++i) {
                int r = row_of(in.keys[i]), c = col_of(in.keys[i]);
                if (r < start || c < start)
                    return -4;
                if (r >= stop) {
                    ext_global.push_back(r);
                    all_inside = false;
                }
                if (c >= stop) {
                    ext_global.push_back(c);
                    all_inside = false;
                }
            }
        }

        auto publish_dense_terminal = [&]() -> int {
            auto result = std::make_unique<Schedule>();
            result->panels.assign(static_cast<size_t>(dense_entries), empty);
            auto panel_slot = [&](BbdIndex pair) -> BbdIndex & {
                BbdIndex r = static_cast<BbdIndex>(row_of(pair) - start);
                BbdIndex c = static_cast<BbdIndex>(col_of(pair) - start);
                return result->panels[static_cast<size_t>(r * order + c)];
            };
            BbdIndex slots = 0;
            bool has_dup = false;
            for (BbdIndex i = 0; i < inputs; ++i) {
                BbdIndex &slot = panel_slot(keys[i]);
                if (slot == empty)
                    slot = slots++;
                else
                    has_dup = true;
            }
            if (has_dup) {
                result->input_slots.resize(static_cast<size_t>(inputs));
                for (BbdIndex i = 0; i < inputs; ++i)
                    result->input_slots[static_cast<size_t>(i)] = panel_slot(keys[i]);
            }
            for (int ch = 0; ch < child_count; ++ch) {
                const BbdSchurInput &in = children[ch];
                for (BbdIndex i = 0; i < in.count; ++i) {
                    BbdIndex &slot = panel_slot(in.keys[i]);
                    if (slot == empty)
                        slot = slots++;
                    in.slots[i] = slot;
                }
            }
            bool used_zero = false;
            BbdIndex zero_slot = slots;
            for (BbdIndex &slot : result->panels) {
                if (slot == empty) {
                    slot = zero_slot;
                    used_zero = true;
                }
            }
            if (used_zero)
                ++slots;
            result->tasks.assign(1, {start, nI, 0, 0, 0, 0, 0, 0});
            *view = {result->tasks.data(), result->panels.data(), nullptr, nullptr, nullptr,
                     nullptr, 1, dense_entries, 0, 0, 0, slots};
            *owner = result.release();
            return 0;
        };

        /* Fast early dense-front check when initial entries already make the terminal front dense. */
        if (all_inside && affordable_dense(total_in)) {
            /* Count unique entries in dense grid before committing if total_in could have duplicates. */
            if (affordable_dense(std::min(total_in, dense_entries))) {
                std::vector<unsigned char> seen(static_cast<size_t>(dense_entries), 0);
                BbdIndex uniq = 0;
                for (BbdIndex i = 0; i < inputs; ++i) {
                    size_t idx = static_cast<size_t>(row_of(keys[i]) - start) * static_cast<size_t>(order) +
                                 static_cast<size_t>(col_of(keys[i]) - start);
                    if (!seen[idx]) {
                        seen[idx] = 1;
                        ++uniq;
                    }
                }
                for (int ch = 0; ch < child_count; ++ch) {
                    const BbdSchurInput &in = children[ch];
                    for (BbdIndex i = 0; i < in.count; ++i) {
                        size_t idx = static_cast<size_t>(row_of(in.keys[i]) - start) * static_cast<size_t>(order) +
                                     static_cast<size_t>(col_of(in.keys[i]) - start);
                        if (!seen[idx]) {
                            seen[idx] = 1;
                            ++uniq;
                        }
                    }
                }
                if (affordable_dense(uniq))
                    return publish_dense_terminal();
            }
        }

        unique_sort_int(ext_global);
        const int nE = static_cast<int>(ext_global.size());
        const int m = nI + nE;

        auto to_local = [&](int g) -> int {
            if (g < stop)
                return g - start;
            auto it = std::lower_bound(ext_global.begin(), ext_global.end(), g);
            return nI + static_cast<int>(it - ext_global.begin());
        };
        auto to_global = [&](int loc) -> int {
            return loc < nI ? (start + loc) : ext_global[static_cast<size_t>(loc - nI)];
        };

        /* 2. Build local CSC of initial entries (original + child Schur). */
        std::vector<size_t> a_col_ptr(static_cast<size_t>(m) + 1, 0);
        for (BbdIndex i = 0; i < inputs; ++i)
            ++a_col_ptr[static_cast<size_t>(to_local(col_of(keys[i]))) + 1];
        for (int ch = 0; ch < child_count; ++ch) {
            const BbdSchurInput &in = children[ch];
            for (BbdIndex i = 0; i < in.count; ++i)
                ++a_col_ptr[static_cast<size_t>(to_local(col_of(in.keys[i]))) + 1];
        }
        for (int c = 0; c < m; ++c)
            a_col_ptr[static_cast<size_t>(c) + 1] += a_col_ptr[static_cast<size_t>(c)];

        std::vector<size_t> cursor(a_col_ptr.begin(), a_col_ptr.begin() + m);
        std::vector<int> a_rows(static_cast<size_t>(total_in));
        for (BbdIndex i = 0; i < inputs; ++i) {
            int lc = to_local(col_of(keys[i]));
            a_rows[cursor[static_cast<size_t>(lc)]++] = to_local(row_of(keys[i]));
        }
        for (int ch = 0; ch < child_count; ++ch) {
            const BbdSchurInput &in = children[ch];
            for (BbdIndex i = 0; i < in.count; ++i) {
                int lc = to_local(col_of(in.keys[i]));
                a_rows[cursor[static_cast<size_t>(lc)]++] = to_local(row_of(in.keys[i]));
            }
        }
        std::vector<size_t>().swap(cursor);

        /* 3. Exact Eisenstat-Liu column-reach with symmetric pruning:
         *    Computes exact L[:, 0..nI-1], U[:, 0..m-1], and S[:, nI..m-1]. */
        std::vector<size_t> l_begin(static_cast<size_t>(nI), 0);
        std::vector<size_t> l_end(static_cast<size_t>(nI), 0);
        std::vector<size_t> l_pruned_end(static_cast<size_t>(nI), 0);
        std::vector<size_t> l_scan(static_cast<size_t>(nI), 0);
        std::vector<unsigned char> l_pruned(static_cast<size_t>(nI), 0);
        std::vector<int> l_data;
        l_data.reserve(static_cast<size_t>(total_in) * 2 + 64);

        /* Store U columns directly as U_rows (row-major) by counting & filling after, or
         * keep u_col_ptr + u_col_data (strictly smaller than hashing, cache-sequential!). */
        std::vector<size_t> u_col_ptr(static_cast<size_t>(m) + 1, 0);
        std::vector<int> u_data;
        u_data.reserve(static_cast<size_t>(total_in) * 2 + 64);

        std::vector<size_t> s_col_ptr(static_cast<size_t>(nE) + 1, 0);
        std::vector<int> s_data;
        if (nE > 0)
            s_data.reserve(static_cast<size_t>(total_in) + 64);

        std::vector<int> visited(static_cast<size_t>(m), 0);
        std::vector<int> dfs_stack;
        std::vector<int> u_buf, l_buf, s_buf;
        dfs_stack.reserve(256);
        u_buf.reserve(256);
        l_buf.reserve(256);
        s_buf.reserve(256);

        for (int j = 0; j < m; ++j) {
            const int stamp = j + 1;
            const int lim = j < nI ? j : nI;
            u_buf.clear();
            l_buf.clear();
            s_buf.clear();
            dfs_stack.clear();

            for (size_t pos = a_col_ptr[static_cast<size_t>(j)];
                 pos < a_col_ptr[static_cast<size_t>(j) + 1]; ++pos) {
                int r = a_rows[pos];
                if (visited[static_cast<size_t>(r)] == stamp)
                    continue;
                visited[static_cast<size_t>(r)] = stamp;
                if (r < lim) {
                    u_buf.push_back(r);
                    dfs_stack.push_back(r);
                } else if (j < nI) {
                    if (r > j)
                        l_buf.push_back(r);
                } else {
                    s_buf.push_back(r);
                }
            }

            while (!dfs_stack.empty()) {
                int k = dfs_stack.back();
                dfs_stack.pop_back();
                const size_t kb = l_begin[static_cast<size_t>(k)];
                const size_t ke = l_pruned_end[static_cast<size_t>(k)];
                for (size_t pos = kb; pos < ke; ++pos) {
                    int r = l_data[pos];
                    if (visited[static_cast<size_t>(r)] == stamp)
                        continue;
                    visited[static_cast<size_t>(r)] = stamp;
                    if (r < lim) {
                        u_buf.push_back(r);
                        dfs_stack.push_back(r);
                    } else if (j < nI) {
                        if (r > j)
                            l_buf.push_back(r);
                    } else {
                        s_buf.push_back(r);
                    }
                }
            }

            /* Store U[:, j] (all rows r < min(j, nI)). */
            u_data.insert(u_data.end(), u_buf.begin(), u_buf.end());
            u_col_ptr[static_cast<size_t>(j) + 1] = u_data.size();

            if (j < nI) {
                /* Eisenstat-Liu symmetric pruning: for every unpruned k in U[:, j],
                 * if L[j, k] != 0 then prune L[:, k] permanently to rows <= j. */
                for (int k : u_buf) {
                    if (l_pruned[static_cast<size_t>(k)])
                        continue;
                    size_t &sc = l_scan[static_cast<size_t>(k)];
                    const size_t le = l_end[static_cast<size_t>(k)];
                    while (sc < le && l_data[sc] < j)
                        ++sc;
                    if (sc < le && l_data[sc] == j) {
                        l_pruned_end[static_cast<size_t>(k)] = sc + 1;
                        l_pruned[static_cast<size_t>(k)] = 1;
                    }
                }
                std::sort(l_buf.begin(), l_buf.end());
                size_t lb = l_data.size();
                l_data.insert(l_data.end(), l_buf.begin(), l_buf.end());
                size_t le = l_data.size();
                l_begin[static_cast<size_t>(j)] = lb;
                l_end[static_cast<size_t>(j)] = le;
                l_pruned_end[static_cast<size_t>(j)] = le;
                l_scan[static_cast<size_t>(j)] = lb;
            } else {
                std::sort(s_buf.begin(), s_buf.end());
                s_data.insert(s_data.end(), s_buf.begin(), s_buf.end());
                s_col_ptr[static_cast<size_t>(j - nI) + 1] = s_data.size();
            }
        }

        /* Release initial CSC and pruning scratch before building final structures. */
        std::vector<size_t>().swap(a_col_ptr);
        std::vector<int>().swap(a_rows);
        std::vector<size_t>().swap(l_pruned_end);
        std::vector<size_t>().swap(l_scan);
        std::vector<unsigned char>().swap(l_pruned);
        std::vector<int>().swap(visited);
        std::vector<int>().swap(dfs_stack);
        std::vector<int>().swap(u_buf);
        std::vector<int>().swap(l_buf);
        std::vector<int>().swap(s_buf);

        const BbdIndex total_real_slots =
            static_cast<BbdIndex>(nI) + l_data.size() + u_data.size() + s_data.size();

        /* Single-pass dense-front collapse if a terminal root became dense during symbolic LU. */
        if (all_inside && affordable_dense(total_real_slots)) {
            return publish_dense_terminal();
        }

        /* 4. Transpose U_cols -> U_rows (sorted ascending column indices per owned row 0..nI-1). */
        std::vector<size_t> u_row_ptr(static_cast<size_t>(nI) + 1, 0);
        for (int r : u_data)
            ++u_row_ptr[static_cast<size_t>(r) + 1];
        for (int r = 0; r < nI; ++r)
            u_row_ptr[static_cast<size_t>(r) + 1] += u_row_ptr[static_cast<size_t>(r)];
        std::vector<size_t> u_row_cur(u_row_ptr.begin(), u_row_ptr.begin() + nI);
        std::vector<int> u_row_cols(u_data.size());
        for (int j = 0; j < m; ++j) {
            for (size_t pos = u_col_ptr[static_cast<size_t>(j)];
                 pos < u_col_ptr[static_cast<size_t>(j) + 1]; ++pos) {
                int r = u_data[pos];
                u_row_cols[u_row_cur[static_cast<size_t>(r)]++] = j;
            }
        }
        std::vector<size_t>().swap(u_col_ptr);
        std::vector<int>().swap(u_data);
        std::vector<size_t>().swap(u_row_cur);

        /* 5. Build complete row-major CSR of exact L + U + S slots (strictly sorted per row!). */
        std::vector<size_t> row_ptr(static_cast<size_t>(m) + 1, 0);
        for (int r = 0; r < nI; ++r)
            row_ptr[static_cast<size_t>(r) + 1] += 1 + (u_row_ptr[static_cast<size_t>(r) + 1] - u_row_ptr[static_cast<size_t>(r)]);
        for (int r : l_data)
            ++row_ptr[static_cast<size_t>(r) + 1];
        for (int r : s_data)
            ++row_ptr[static_cast<size_t>(r) + 1];
        for (int r = 0; r < m; ++r)
            row_ptr[static_cast<size_t>(r) + 1] += row_ptr[static_cast<size_t>(r)];

        std::vector<size_t> row_cur(row_ptr.begin(), row_ptr.begin() + m);
        std::vector<int> row_cols(static_cast<size_t>(total_real_slots));
        /* Pass A: L entries (c < r) in ascending c order. */
        for (int c = 0; c < nI; ++c) {
            for (size_t pos = l_begin[static_cast<size_t>(c)];
                 pos < l_end[static_cast<size_t>(c)]; ++pos) {
                int r = l_data[pos];
                row_cols[row_cur[static_cast<size_t>(r)]++] = c;
            }
        }
        /* Pass B: diagonal (c == r) + U entries (c > r) for owned rows. */
        for (int r = 0; r < nI; ++r) {
            row_cols[row_cur[static_cast<size_t>(r)]++] = r;
            for (size_t pos = u_row_ptr[static_cast<size_t>(r)];
                 pos < u_row_ptr[static_cast<size_t>(r) + 1]; ++pos) {
                row_cols[row_cur[static_cast<size_t>(r)]++] = u_row_cols[pos];
            }
        }
        /* Pass C: S entries (c >= nI) for boundary rows in ascending c order. */
        for (int j = 0; j < nE; ++j) {
            int col = nI + j;
            for (size_t pos = s_col_ptr[static_cast<size_t>(j)];
                 pos < s_col_ptr[static_cast<size_t>(j) + 1]; ++pos) {
                int r = s_data[pos];
                row_cols[row_cur[static_cast<size_t>(r)]++] = col;
            }
        }
        std::vector<size_t>().swap(row_cur);
        std::vector<size_t>().swap(s_col_ptr);
        std::vector<int>().swap(s_data);

        /* 6. Assign value slots & map original + child inputs. */
        auto result = std::make_unique<Schedule>();
        std::vector<BbdIndex> row_slots;
        auto find_slot_pos = [&](int lr, int lc) -> size_t {
            return find_sorted_int(row_cols.data(),
                                   row_ptr[static_cast<size_t>(lr)],
                                   row_ptr[static_cast<size_t>(lr) + 1], lc);
        };

        if (packed_rows) {
            /* Identity mapping: slot == CSR position (every row is 100% contiguous). */
            result->input_slots.resize(static_cast<size_t>(inputs));
            for (BbdIndex i = 0; i < inputs; ++i) {
                int lr = to_local(row_of(keys[i])), lc = to_local(col_of(keys[i]));
                result->input_slots[static_cast<size_t>(i)] = static_cast<BbdIndex>(find_slot_pos(lr, lc));
            }
            for (int ch = 0; ch < child_count; ++ch) {
                const BbdSchurInput &in = children[ch];
                for (BbdIndex i = 0; i < in.count; ++i) {
                    int lr = to_local(row_of(in.keys[i])), lc = to_local(col_of(in.keys[i]));
                    in.slots[i] = static_cast<BbdIndex>(find_slot_pos(lr, lc));
                }
            }
        } else {
            row_slots.assign(static_cast<size_t>(total_real_slots), empty);
            BbdIndex next_slot = 0;
            bool has_dup = false;
            for (BbdIndex i = 0; i < inputs; ++i) {
                int lr = to_local(row_of(keys[i])), lc = to_local(col_of(keys[i]));
                size_t pos = find_slot_pos(lr, lc);
                if (row_slots[pos] == empty)
                    row_slots[pos] = next_slot++;
                else
                    has_dup = true;
            }
            if (row_major == 1) {
                /* Keep original inputs at [0..inputs-1], order remaining slots row-major. */
                for (size_t pos = 0; pos < static_cast<size_t>(total_real_slots); ++pos)
                    if (row_slots[pos] == empty)
                        row_slots[pos] = next_slot++;
            } else {
                for (int ch = 0; ch < child_count; ++ch) {
                    const BbdSchurInput &in = children[ch];
                    for (BbdIndex i = 0; i < in.count; ++i) {
                        int lr = to_local(row_of(in.keys[i])), lc = to_local(col_of(in.keys[i]));
                        size_t pos = find_slot_pos(lr, lc);
                        if (row_slots[pos] == empty)
                            row_slots[pos] = next_slot++;
                    }
                }
                for (size_t pos = 0; pos < static_cast<size_t>(total_real_slots); ++pos)
                    if (row_slots[pos] == empty)
                        row_slots[pos] = next_slot++;
            }
            if (has_dup) {
                result->input_slots.resize(static_cast<size_t>(inputs));
                for (BbdIndex i = 0; i < inputs; ++i) {
                    int lr = to_local(row_of(keys[i])), lc = to_local(col_of(keys[i]));
                    result->input_slots[static_cast<size_t>(i)] = row_slots[find_slot_pos(lr, lc)];
                }
            }
            for (int ch = 0; ch < child_count; ++ch) {
                const BbdSchurInput &in = children[ch];
                for (BbdIndex i = 0; i < in.count; ++i) {
                    int lr = to_local(row_of(in.keys[i])), lc = to_local(col_of(in.keys[i]));
                    in.slots[i] = row_slots[find_slot_pos(lr, lc)];
                }
            }
        }

        auto slot_at_pos = [&](size_t pos) -> BbdIndex {
            return packed_rows ? static_cast<BbdIndex>(pos) : row_slots[pos];
        };

        /* 7. Bidirected-chain relaxed supernode formation + undirected etree scheduling. */
        const BbdIndex zero_slot = total_real_slots;
        bool used_zero_slot = false;
        std::vector<int> level_at(static_cast<size_t>(nI), 0);
        std::vector<BbdIndex> update_runs;
        const bool ordered_updates = packed_rows || (row_major == 1 && compact);

        for (int s = 0; s < nI;) {
            *failed_pivot = start + s;
            int e = s + 1;
            if (width > 1) {
                BbdIndex l_cnt = l_end[static_cast<size_t>(s)] - l_begin[static_cast<size_t>(s)];
                BbdIndex u_cnt = u_row_ptr[static_cast<size_t>(s) + 1] - u_row_ptr[static_cast<size_t>(s)];
                BbdIndex scalar_cost = 1 + l_cnt + u_cnt;
                while (e < nI && (e - s) < width) {
                    /* Bidirected chain check (symmetric under transpose):
                     * L[e, e-1] != 0 && U[e-1, e] != 0 guarantees zero external fill! */
                    size_t prev_lb = l_begin[static_cast<size_t>(e - 1)];
                    size_t prev_le = l_end[static_cast<size_t>(e - 1)];
                    if (prev_lb == prev_le || l_data[prev_lb] != e)
                        break;
                    size_t prev_ub = u_row_ptr[static_cast<size_t>(e - 1)];
                    size_t prev_ue = u_row_ptr[static_cast<size_t>(e - 1) + 1];
                    if (prev_ub == prev_ue || u_row_cols[prev_ub] != e)
                        break;

                    BbdIndex nl = l_end[static_cast<size_t>(e)] - l_begin[static_cast<size_t>(e)];
                    BbdIndex nu = u_row_ptr[static_cast<size_t>(e) + 1] - u_row_ptr[static_cast<size_t>(e)];
                    if (nl * nu > limit)
                        break;
                    BbdIndex cand_w = static_cast<BbdIndex>(e + 1 - s);
                    BbdIndex cand_scalar = scalar_cost + 1 + nl + nu;
                    BbdIndex dense_factor = cand_w * (cand_w + nl + nu);
                    if (dense_factor > static_cast<double>(cand_scalar) * (1.0 + extra))
                        break;
                    scalar_cost = cand_scalar;
                    ++e;
                }
            }

            const int w = e - s;
            const size_t lb = l_begin[static_cast<size_t>(e - 1)];
            const size_t le = l_end[static_cast<size_t>(e - 1)];
            const size_t ub = u_row_ptr[static_cast<size_t>(e - 1)];
            const size_t ue = u_row_ptr[static_cast<size_t>(e - 1) + 1];
            const int nr = static_cast<int>(le - lb);
            const int nc = static_cast<int>(ue - ub);
            const BbdIndex target_count = static_cast<BbdIndex>(nr) * static_cast<BbdIndex>(nc);
            const bool direct = target_count > limit;
            if (direct && (!compact || w != 1))
                return -2;

            int level = 0;
            for (int v = s; v < e; ++v)
                if (level_at[static_cast<size_t>(v)] > level)
                    level = level_at[static_cast<size_t>(v)];

            BbdSymbolicTask task{
                start + s, w, nr, nc, level,
                result->panels.size(), result->targets.size(), result->indices.size()
            };

            /* Emit panel slots: diag (w x w), lower (nr x w), upper (w x nc). */
            auto lookup_panel_slot = [&](int lr, int lc) -> BbdIndex {
                size_t end_pos = row_ptr[static_cast<size_t>(lr) + 1];
                size_t pos = find_sorted_int(row_cols.data(), row_ptr[static_cast<size_t>(lr)], end_pos, lc);
                if (pos == end_pos) {
                    used_zero_slot = true;
                    return zero_slot;
                }
                return slot_at_pos(pos);
            };

            for (int i = s; i < e; ++i) {
                size_t rp = row_ptr[static_cast<size_t>(i)];
                size_t re = row_ptr[static_cast<size_t>(i) + 1];
                size_t p = find_sorted_int(row_cols.data(), rp, re, s);
                if (p == re) {
                    /* Advance p to first entry >= s via lower_bound. */
                    p = static_cast<size_t>(
                        std::lower_bound(row_cols.data() + rp, row_cols.data() + re, s) - row_cols.data());
                }
                for (int j = s; j < e; ++j) {
                    while (p < re && row_cols[p] < j)
                        ++p;
                    if (p < re && row_cols[p] == j) {
                        result->panels.push_back(slot_at_pos(p));
                        ++p;
                    } else {
                        used_zero_slot = true;
                        result->panels.push_back(zero_slot);
                    }
                }
            }

            if (w == 1) {
                for (size_t idx = lb; idx < le; ++idx)
                    result->panels.push_back(lookup_panel_slot(l_data[idx], s));
                size_t rp = row_ptr[static_cast<size_t>(s)];
                size_t re = row_ptr[static_cast<size_t>(s) + 1];
                size_t p = static_cast<size_t>(
                    std::lower_bound(row_cols.data() + rp, row_cols.data() + re, e) - row_cols.data());
                for (size_t idx = ub; idx < ue; ++idx) {
                    int lc = u_row_cols[idx];
                    while (row_cols[p] < lc)
                        ++p;
                    result->panels.push_back(slot_at_pos(p++));
                }
            } else {
                for (size_t idx = lb; idx < le; ++idx) {
                    int lr = l_data[idx];
                    size_t rp = row_ptr[static_cast<size_t>(lr)];
                    size_t re = row_ptr[static_cast<size_t>(lr) + 1];
                    size_t p = static_cast<size_t>(
                        std::lower_bound(row_cols.data() + rp, row_cols.data() + re, s) - row_cols.data());
                    for (int j = s; j < e; ++j) {
                        while (p < re && row_cols[p] < j)
                            ++p;
                        if (p < re && row_cols[p] == j) {
                            result->panels.push_back(slot_at_pos(p));
                            ++p;
                        } else {
                            used_zero_slot = true;
                            result->panels.push_back(zero_slot);
                        }
                    }
                }
                for (int i = s; i < e; ++i) {
                    size_t rp = row_ptr[static_cast<size_t>(i)];
                    size_t re = row_ptr[static_cast<size_t>(i) + 1];
                    size_t p = static_cast<size_t>(
                        std::lower_bound(row_cols.data() + rp, row_cols.data() + re, e) - row_cols.data());
                    for (size_t idx = ub; idx < ue; ++idx) {
                        int lc = u_row_cols[idx];
                        while (p < re && row_cols[p] < lc)
                            ++p;
                        if (p < re && row_cols[p] == lc) {
                            result->panels.push_back(slot_at_pos(p));
                            ++p;
                        } else {
                            used_zero_slot = true;
                            result->panels.push_back(zero_slot);
                        }
                    }
                }
            }

            /* Update undirected etree & directed panel levels. */
            if (parents) {
                for (int v = s; v < e; ++v) {
                    int parent_g = parents[start + v];
                    if (parent_g >= start + e && parent_g < stop) {
                        int lp = parent_g - start;
                        if (level + 1 > level_at[static_cast<size_t>(lp)])
                            level_at[static_cast<size_t>(lp)] = level + 1;
                    }
                }
            }
            for (size_t idx = lb; idx < le; ++idx) {
                int lr = l_data[idx];
                if (lr < nI && level + 1 > level_at[static_cast<size_t>(lr)])
                    level_at[static_cast<size_t>(lr)] = level + 1;
                result->indices.push_back(to_global(lr));
            }
            for (size_t idx = ub; idx < ue; ++idx) {
                int lc = u_row_cols[idx];
                if (lc < nI && level + 1 > level_at[static_cast<size_t>(lc)])
                    level_at[static_cast<size_t>(lc)] = level + 1;
                result->indices.push_back(to_global(lc));
            }

            /* Emit target slots. */
            if (compact && (direct || (target_count >= 4096 && nc >= 32))) {
                task.target |= BBD_SHARED_TARGETS;
                if (direct)
                    task.target |= BBD_DIRECT_UPDATE;
                if (packed_rows)
                    task.target |= BBD_PACKED_UPDATES;
                else if (ordered_updates)
                    task.target |= BBD_ORDERED_UPDATES;
                for (size_t idx = lb; idx < le; ++idx)
                    result->targets.push_back(static_cast<BbdIndex>(l_data[idx]));
                for (size_t idx = ub; idx < ue; ++idx)
                    result->targets.push_back(static_cast<BbdIndex>(to_global(u_row_cols[idx])));
                result->tasks.push_back(task);
                s = e;
                continue;
            }

            if (target_count > 0) {
                const bool try_runs = compact && target_count >= 64;
                update_runs.clear();
                for (size_t ir = lb; ir < le; ++ir) {
                    int lr = l_data[ir];
                    size_t rp = row_ptr[static_cast<size_t>(lr)];
                    size_t re = row_ptr[static_cast<size_t>(lr) + 1];
                    int first_lc = u_row_cols[ub];
                    size_t p = static_cast<size_t>(
                        std::lower_bound(row_cols.data() + rp, row_cols.data() + re, first_lc) - row_cols.data());
                    for (size_t ic = ub; ic < ue; ++ic) {
                        int lc = u_row_cols[ic];
                        while (row_cols[p] < lc)
                            ++p;
                        BbdIndex slot = slot_at_pos(p++);
                        if (!try_runs) {
                            result->targets.push_back(slot);
                        } else if (!update_runs.empty() &&
                                   slot == update_runs[update_runs.size() - 2] + update_runs.back()) {
                            ++update_runs.back();
                        } else {
                            update_runs.push_back(slot);
                            update_runs.push_back(1);
                        }
                    }
                }
                if (try_runs) {
                    if (update_runs.size() < target_count) {
                        task.target |= BBD_COMPRESSED_TARGETS;
                        result->targets.insert(result->targets.end(), update_runs.begin(), update_runs.end());
                    } else {
                        for (size_t k = 0; k < update_runs.size(); k += 2)
                            for (BbdIndex j = 0; j < update_runs[k + 1]; ++j)
                                result->targets.push_back(update_runs[k] + j);
                    }
                }
            }
            result->tasks.push_back(task);
            s = e;
        }

        /* 8. Emit shared target row descriptors directly from flat CSR (zero hash maps!). */
        std::vector<BbdIndex> shared_row_offset(static_cast<size_t>(m), empty);
        auto append_shared_row = [&](int lr, int min_local_col) -> BbdIndex {
            const BbdIndex offset = result->targets.size();
            const size_t rp = row_ptr[static_cast<size_t>(lr)];
            const size_t re = row_ptr[static_cast<size_t>(lr) + 1];
            const size_t first_pos = static_cast<size_t>(
                std::lower_bound(row_cols.data() + rp, row_cols.data() + re, min_local_col) - row_cols.data());
            const size_t count = re - first_pos;
            const int begin_g = to_global(row_cols[first_pos]);
            const int end_g = to_global(row_cols[re - 1]);
            const BbdIndex span = static_cast<BbdIndex>(end_g - begin_g) + 1;

            if (packed_rows) {
                const bool consecutive = (span == count);
                BbdIndex layout = consecutive
                    ? (BBD_DENSE_TARGET_ROW | static_cast<BbdIndex>(begin_g))
                    : static_cast<BbdIndex>(count);
                result->targets.push_back(BBD_PACKED_TARGET_ROW | layout);
                result->targets.push_back(static_cast<BbdIndex>(first_pos));
                if (!consecutive) {
                    for (size_t p = first_pos; p < re; ++p)
                        result->targets.push_back(static_cast<BbdIndex>(to_global(row_cols[p])));
                }
                return offset;
            }

            const bool dense = span <= 2 * count;
            result->targets.push_back(dense
                ? (BBD_DENSE_TARGET_ROW | static_cast<BbdIndex>(begin_g))
                : static_cast<BbdIndex>(count));
            if (ordered_updates) {
                result->targets[static_cast<size_t>(offset)] |= BBD_TARGET_ROW_INTERVAL;
                result->targets.resize(result->targets.size() + 2, 0);
            }
            const BbdIndex base = result->targets.size();
            if (dense)
                result->targets.resize(static_cast<size_t>(base + span), empty);
            int run_begin = 0, run_size = 0, best_size = 0;
            BbdIndex prev_slot = ~BbdIndex{1};
            for (size_t p = first_pos; p < re; ++p) {
                int cg = to_global(row_cols[p]);
                BbdIndex slot = slot_at_pos(p);
                if (dense) {
                    result->targets[static_cast<size_t>(base + static_cast<BbdIndex>(cg - begin_g))] = slot;
                } else {
                    result->targets.push_back(static_cast<BbdIndex>(cg));
                    result->targets.push_back(slot);
                }
                if (ordered_updates) {
                    if (slot != prev_slot + 1) {
                        run_begin = cg;
                        run_size = 0;
                    }
                    if (++run_size > best_size) {
                        best_size = run_size;
                        result->targets[static_cast<size_t>(offset + 1)] = static_cast<BbdIndex>(run_begin);
                        result->targets[static_cast<size_t>(offset + 2)] = static_cast<BbdIndex>(cg) + 1;
                    }
                    prev_slot = slot;
                }
            }
            return offset;
        };

        for (const auto &task : result->tasks) {
            if (!(task.target & BBD_SHARED_TARGETS))
                continue;
            const BbdIndex off = task.target & ~BBD_UPDATE_FLAGS;
            const int min_local_col = (task.pivot - start) + task.width;
            for (int i = 0; i < task.rows; ++i) {
                int lr = static_cast<int>(result->targets[static_cast<size_t>(off) + static_cast<size_t>(i)]);
                if (shared_row_offset[static_cast<size_t>(lr)] == empty)
                    shared_row_offset[static_cast<size_t>(lr)] = append_shared_row(lr, min_local_col);
                result->targets[static_cast<size_t>(off) + static_cast<size_t>(i)] =
                    shared_row_offset[static_cast<size_t>(lr)];
            }
        }

        /* 9. Emit outgoing Schur keys & slots in sorted row-major global order. */
        if (nE > 0) {
            for (int lr = nI; lr < m; ++lr) {
                int rg = to_global(lr);
                size_t rp = row_ptr[static_cast<size_t>(lr)];
                size_t re = row_ptr[static_cast<size_t>(lr) + 1];
                size_t p = static_cast<size_t>(
                    std::lower_bound(row_cols.data() + rp, row_cols.data() + re, nI) - row_cols.data());
                for (; p < re; ++p) {
                    result->out_keys.push_back(pack_key(rg, to_global(row_cols[p])));
                    result->out_slots.push_back(slot_at_pos(p));
                }
            }
        }

        const BbdIndex final_slots = total_real_slots + (used_zero_slot ? 1ULL : 0ULL);
        *view = {
            result->tasks.data(), result->panels.data(), result->targets.data(),
            result->out_keys.data(), result->out_slots.data(), result->indices.data(),
            result->tasks.size(), result->panels.size(), result->targets.size(),
            result->indices.size(), result->out_keys.size(), final_slots
        };
        *owner = result.release();
        return 0;
    } catch (const std::bad_alloc &) {
        return -1;
    }
}

} // namespace

extern "C" {

int bbd_symbolic_analyze(int start, int stop, int width, double extra, BbdIndex limit,
                         BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                         void **owner, int *failed_pivot) {
    return analyze_core(start, stop, width, extra, limit, inputs, keys, view, owner, failed_pivot,
                        false, 0, 0, nullptr, 0, nullptr);
}

int bbd_symbolic_analyze_compact(int start, int stop, int width, double extra, BbdIndex limit,
                                 BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                 void **owner, int *failed_pivot) {
    return analyze_core(start, stop, width, extra, limit, inputs, keys, view, owner, failed_pivot,
                        true, 0, 0, nullptr, 0, nullptr);
}

int bbd_symbolic_analyze_assembled(int start, int stop, int width, double extra, BbdIndex limit,
                                   BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                   void **owner, int *failed_pivot, int compact, int dense_width,
                                   int child_count, const BbdSchurInput *children) {
    return analyze_core(start, stop, width, extra, limit, inputs, keys, view, owner, failed_pivot,
                        compact != 0, dense_width, child_count, children, 0, nullptr);
}

int bbd_symbolic_analyze_row_major(int start, int stop, int width, double extra, BbdIndex limit,
                                   BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                                   void **owner, int *failed_pivot, int compact, int dense_width,
                                   int child_count, const BbdSchurInput *children) {
    return analyze_core(start, stop, width, extra, limit, inputs, keys, view, owner, failed_pivot,
                        compact != 0, dense_width, child_count, children, 1, nullptr);
}

int bbd_symbolic_analyze_etree(int start, int stop, int width, double extra, BbdIndex limit,
                               BbdIndex inputs, const BbdIndex *keys, BbdSymbolicView *view,
                               void **owner, int *failed_pivot, int compact, int dense_width,
                               int child_count, const BbdSchurInput *children, int row_major,
                               const int *parents) {
    return analyze_core(start, stop, width, extra, limit, inputs, keys, view, owner, failed_pivot,
                        compact != 0, dense_width, child_count, children, row_major, parents);
}

int bbd_symbolic_boundary_stats(int node, int stop, BbdIndex vertex_count, const int *block_of,
                                BbdIndex count, const BbdIndex *keys, BbdIndex *cross_level) {
    // Legacy ABI for callers whose node IDs encode a binary heap.
    std::vector<int> ancestors;
    for (int parent = node / 2; parent; parent /= 2)
        ancestors.push_back(parent);
    return bbd_symbolic_boundary_stats_ancestors(stop, vertex_count, block_of, count, keys,
                                                static_cast<int>(ancestors.size()), ancestors.data(), cross_level);
}

int bbd_symbolic_boundary_stats_ancestors(int stop, BbdIndex vertex_count, const int *block_of,
                                         BbdIndex count, const BbdIndex *keys, int ancestor_count,
                                         const int *ancestors, BbdIndex *cross_level) {
    auto is_ancestor = [ancestor_count, ancestors](int target) {
        for (int i = 0; i < ancestor_count; ++i)
            if (ancestors[i] == target)
                return true;
        return false;
    };
    BbdIndex cross = 0;
    for (BbdIndex i = 0; i < count; ++i) {
        int row = row_of(keys[i]), col = col_of(keys[i]);
        if (row < stop || col < stop || static_cast<BbdIndex>(row) >= vertex_count ||
            static_cast<BbdIndex>(col) >= vertex_count)
            return -1;
        int row_node = block_of[row], col_node = block_of[col];
        if (!is_ancestor(row_node) || !is_ancestor(col_node))
            return -2;
        cross += row_node != col_node;
    }
    *cross_level = cross;
    return 0;
}

void bbd_symbolic_free(void *owner) {
    delete static_cast<Schedule *>(owner);
}

int bbd_symbolic_pack(void *owner, int start, int stop, BbdPackedView *view) {
    auto &schedule = *static_cast<Schedule *>(owner);
    try {
        int level_count = 0;
        BbdIndex supernodes = 0, peak = 0, products = 0;
        for (const auto &task : schedule.tasks)
            level_count = std::max(level_count, task.level + 1);
        schedule.levels.assign(static_cast<size_t>(level_count) + 1, 0);
        schedule.boundary_rows.clear();
        schedule.boundary_cols.clear();
        for (const auto &task : schedule.tasks) {
            ++schedule.levels[static_cast<size_t>(task.level) + 1];
            supernodes += task.width > 1;
            BbdIndex update_entries = static_cast<BbdIndex>(task.rows) * static_cast<BbdIndex>(task.cols);
            peak = std::max(peak, update_entries);
            products += update_entries * static_cast<BbdIndex>(task.width);
            for (int i = 0; i < task.rows; ++i) {
                int r = schedule.indices[static_cast<size_t>(task.indices) + static_cast<size_t>(i)];
                if (r >= stop)
                    schedule.boundary_rows.push_back(r);
            }
            for (int i = 0; i < task.cols; ++i) {
                int c = schedule.indices[static_cast<size_t>(task.indices) +
                                         static_cast<size_t>(task.rows) + static_cast<size_t>(i)];
                if (c >= stop)
                    schedule.boundary_cols.push_back(c);
            }
        }
        unique_sort_int(schedule.boundary_rows);
        unique_sort_int(schedule.boundary_cols);
        for (int level = 1; level <= level_count; ++level)
            schedule.levels[static_cast<size_t>(level)] += schedule.levels[static_cast<size_t>(level - 1)];
        auto cursor = schedule.levels;
        schedule.packed.resize(schedule.tasks.size());
        for (const auto &task : schedule.tasks) {
            schedule.packed[static_cast<size_t>(cursor[static_cast<size_t>(task.level)]++)] = {
                task.pivot - start, task.width, task.rows, task.cols,
                task.panel, task.target, task.indices
            };
        }
        schedule.update_products = products;
        *view = {
            schedule.packed.data(), schedule.levels.data(), schedule.boundary_rows.data(),
            schedule.boundary_cols.data(), static_cast<BbdIndex>(level_count),
            schedule.boundary_rows.size(), schedule.boundary_cols.size(), supernodes, peak
        };
        return 0;
    } catch (const std::bad_alloc &) {
        return -1;
    }
}

BbdIndex bbd_symbolic_update_products(const void *owner) {
    return static_cast<const Schedule *>(owner)->update_products;
}

const BbdIndex *bbd_symbolic_input_slots(const void *owner, BbdIndex *count) {
    const auto &slots = static_cast<const Schedule *>(owner)->input_slots;
    *count = slots.size();
    return slots.data();
}

} // extern "C"
