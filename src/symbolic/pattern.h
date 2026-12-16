#ifndef BBDLU_SYMBOLIC_PATTERN_H
#define BBDLU_SYMBOLIC_PATTERN_H

#include "row_words.h"
#include "slot_table.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bbd::symbolic {

using Neighbors = std::unordered_map<int, std::vector<int>>;

inline BbdIndex key(int row, int col)
{
    return static_cast<BbdIndex>(row) << 32 | static_cast<std::uint32_t>(col);
}

inline int row_of(BbdIndex pair) { return static_cast<int>(pair >> 32); }
inline int col_of(BbdIndex pair) { return static_cast<int>(static_cast<std::uint32_t>(pair)); }

inline const std::vector<int> &neighbors(const Neighbors &lists, int index)
{
    static const std::vector<int> empty;
    auto found = lists.find(index);
    return found == lists.end() ? empty : found->second;
}

class RegionNeighbors {
public:
    RegionNeighbors(int start, int stop) : start_(start), stop_(stop), interior_(stop - start) {}

    std::vector<int> &operator[](int index)
    {
        return inside(index) ? interior_[index - start_] : boundary_[index];
    }

    const std::vector<int> &get(int index) const
    {
        return inside(index) ? interior_[index - start_] : neighbors(boundary_, index);
    }

    const Neighbors &boundary() const { return boundary_; }

    std::vector<int> indices() const
    {
        std::vector<int> indices;
        indices.reserve(interior_.size() + boundary_.size());
        for (int index = start_; index < stop_; ++index)
            if (!interior_[index - start_].empty())
                indices.push_back(index);
        for (const auto &[index, values] : boundary_)
            if (!values.empty())
                indices.push_back(index);
        return indices;
    }

private:
    int start_, stop_;
    std::vector<std::vector<int>> interior_;
    Neighbors boundary_;

    bool inside(int index) const { return index >= start_ && index < stop_; }
};

inline const std::vector<int> &neighbors(const RegionNeighbors &lists, int index)
{
    return lists.get(index);
}

inline void append_after(std::vector<int> &values, const std::vector<int> &list, int first)
{
    for (int value : list)
        if (value >= first)
            values.push_back(value);
}

template <class Lists>
void append_after(std::vector<int> &values, const Lists &lists, int index, int first)
{
    append_after(values, neighbors(lists, index), first);
}

inline void unique_sort(std::vector<int> &values)
{
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

using ColumnWords = std::vector<std::pair<int, std::uint64_t>>;

inline ColumnWords column_words(const std::vector<int> &columns)
{
    ColumnWords words;
    for (int col : columns) {
        int word = col / 64;
        if (words.empty() || words.back().first != word)
            words.emplace_back(word, 0);
        words.back().second |= std::uint64_t{1} << (col % 64);
    }
    return words;
}

class Pattern {
public:
    Pattern(int start, int stop, BbdIndex inputs) : slots(inputs), rows(start, stop), cols(start, stop) {}

    BbdIndex insert(int row, int col)
    {
        auto [slot, added] = slots.insert(key(row, col));
        if (added) {
            append_neighbors(row, col, rows[row]);
            auto bitmap = row_bits.find(row);
            if (bitmap != row_bits.end())
                bitmap->second[col / 64] |= std::uint64_t{1} << (col % 64);
        }
        return slot;
    }

    bool contains(int row, int col) const { return slots.contains(key(row, col)); }

    void add_fill(int row, const ColumnWords &words)
    {
        auto &bits = row_bitmap(row);
        auto &row_columns = rows[row];
        for (auto [word, mask] : words) {
            std::uint64_t &occupied = bits[word];
            std::uint64_t missing = mask & ~occupied;
            occupied |= mask;
            while (missing) {
                int col = 64 * word + __builtin_ctzll(missing);
                if (slots.insert(key(row, col)).second)
                    append_neighbors(row, col, row_columns);
                missing &= missing - 1;
            }
        }
    }

    std::vector<BbdIndex> order_slots(BbdIndex prefix)
    {
        auto row_ids = rows.indices();
        std::sort(row_ids.begin(), row_ids.end());
        std::vector<BbdIndex> remap(slots.size() - prefix);
        BbdIndex next = prefix;
        for (int row : row_ids) {
            auto &columns = rows[row];
            std::sort(columns.begin(), columns.end());
            for (int col : columns) {
                BbdIndex &slot = slots.at(key(row, col));
                if (slot >= prefix) {
                    remap[slot - prefix] = next;
                    slot = next++;
                }
            }
        }
        return remap;
    }

    BbdIndex append_target_row(int row, int first, std::vector<BbdIndex> &target, bool ordered, bool packed) const
    {
        std::vector<int> columns;
        append_after(columns, rows, row, first);
        if (!ordered)
            std::sort(columns.begin(), columns.end());
        BbdIndex offset = target.size();
        const int begin = columns.front();
        const BbdIndex span = static_cast<BbdIndex>(columns.back() - begin) + 1;
        if (packed) {
            // A packed row stores its first value slot, followed by column
            // coordinates only when the row has holes.
            const bool consecutive = span == columns.size();
            BbdIndex layout = consecutive ? BBD_DENSE_TARGET_ROW | begin : columns.size();
            target.push_back(BBD_PACKED_TARGET_ROW | layout);
            target.push_back(slots.at(key(row, begin)));
            if (!consecutive)
                target.insert(target.end(), columns.begin(), columns.end());
            return offset;
        }
        const bool dense = span <= 2 * columns.size();
        target.push_back(dense ? BBD_DENSE_TARGET_ROW | static_cast<BbdIndex>(begin) : columns.size());
        if (ordered) {
            target[offset] |= BBD_TARGET_ROW_INTERVAL;
            target.resize(target.size() + 2);
        }
        const BbdIndex base = target.size();
        if (dense)
            target.resize(base + span, ~BbdIndex{0});
        int run_begin = 0, run_size = 0, best_size = 0;
        BbdIndex previous_slot = ~BbdIndex{1};
        for (int col : columns) {
            BbdIndex slot = slots.at(key(row, col));
            if (dense) {
                target[base + col - begin] = slot;
            } else {
                target.push_back(col);
                target.push_back(slot);
            }
            if (ordered) {
                if (slot != previous_slot + 1) {
                    run_begin = col;
                    run_size = 0;
                }
                if (++run_size > best_size) {
                    best_size = run_size;
                    target[offset + 1] = run_begin;
                    target[offset + 2] = static_cast<BbdIndex>(col) + 1;
                }
                previous_slot = slot;
            }
        }
        return offset;
    }

    void panels(int start, int stop, std::vector<int> &lower, std::vector<int> &upper) const
    {
        lower.clear();
        upper.clear();
        for (int pivot = start; pivot < stop; ++pivot) {
            append_after(lower, cols, pivot, stop);
            append_after(upper, rows, pivot, stop);
        }
        unique_sort(lower);
        unique_sort(upper);
    }

    void schur_keys(int stop, std::vector<BbdIndex> &keys) const
    {
        for (const auto &[row, columns] : rows.boundary()) {
            if (row >= stop)
                for (int col : columns)
                    if (col >= stop)
                        keys.push_back(key(row, col));
        }
        std::sort(keys.begin(), keys.end());
    }

    int width(int start, int bound, double extra, BbdIndex cap,
              std::vector<int> &lower, std::vector<int> &upper)
    {
        int end = start + 1;
        panels(start, end, lower, upper);
        BbdIndex scalar_bound = 1 + lower.size() + upper.size();
        BbdIndex simulated_bound = 0;
        const double tolerance = 1 + extra;
        BbdIndex missing = 0;
        bool previous_large = false;
        while (end < bound) {
            if (!adjacent_columns(end - 1, end, start))
                break;
            const BbdIndex lower_count = extend_panel(lower, cols, end, adjacent, next_lower);
            const BbdIndex upper_count = extend_panel(upper, rows, end, adjacent, next_upper);
            const BbdIndex original_cost = 1 + lower_count + upper_count;
            scalar_bound += original_cost;
            if (simulated_bound)
                // The preceding simulation only charged original factors for
                // earlier pivots and counted new fill in originally empty slots.
                simulated_bound += original_cost;
            BbdIndex update_entries = static_cast<BbdIndex>(next_lower.size()) * next_upper.size();
            if (update_entries > cap)
                break;
            const bool large = update_entries >= 4096 && next_upper.size() >= 32;
            if (large && previous_large) {
                // Remove the consumed pivot from the old rectangle, then
                // count only the strips added by the expanded panels.
                auto retained_rows = lower.cbegin();
                if (*retained_rows == end) {
                    ++retained_rows;
                    missing -= missing_entries(lower.cbegin(), retained_rows, upper);
                }
                if (upper.front() == end)
                    for (auto row = retained_rows; row != lower.cend(); ++row)
                        missing -= !contains(*row, end);
                added_lower.clear();
                added_upper.clear();
                std::set_difference(next_lower.begin(), next_lower.end(), lower.begin(), lower.end(),
                                    std::back_inserter(added_lower));
                std::set_difference(next_upper.begin(), next_upper.end(), upper.begin(), upper.end(),
                                    std::back_inserter(added_upper));
                missing += missing_entries(added_lower.cbegin(), added_lower.cend(), next_upper)
                         + missing_entries(retained_rows, lower.cend(), added_upper);
            } else {
                missing = missing_entries(next_lower.cbegin(), next_lower.cend(), next_upper);
            }
            BbdIndex width = end + 1 - start;
            BbdIndex dense = width * (width + next_lower.size() + next_upper.size()) + missing;
            const bool within_scalar_bound = scalar_bound * tolerance >= dense;
            if (!within_scalar_bound && simulated_bound * tolerance < dense) {
                simulated_bound = scalar_cost_until(start, end + 1, dense, tolerance);
                if (simulated_bound * tolerance < dense)
                    break;
            }
            lower.swap(next_lower);
            upper.swap(next_upper);
            previous_large = large;
            ++end;
        }
        return end;
    }

    SlotTable slots;
    std::vector<int> writer;

private:
    RegionNeighbors rows, cols;
    std::unordered_map<int, RowWords> row_bits;
    std::vector<int> adjacent, next_lower, next_upper, added_lower, added_upper;
    std::vector<std::vector<int>> simulated_rows, simulated_cols;
    std::vector<int> simulated_lower, simulated_upper;

    static size_t extend_panel(const std::vector<int> &panel, const RegionNeighbors &neighbors, int pivot,
                               std::vector<int> &adjacent, std::vector<int> &merged)
    {
        // Expanding the block consumes the next pivot and adds its neighbors.
        auto first = panel.begin();
        if (first != panel.end() && *first == pivot)
            ++first;
        adjacent.clear();
        append_after(adjacent, neighbors, pivot, pivot + 1);
        unique_sort(adjacent);
        merged.clear();
        std::set_union(first, panel.end(), adjacent.begin(), adjacent.end(), std::back_inserter(merged));
        return adjacent.size();
    }

    BbdIndex missing_entries(std::vector<int>::const_iterator begin, std::vector<int>::const_iterator end,
                             const std::vector<int> &upper)
    {
        BbdIndex missing = 0;
        if (static_cast<BbdIndex>(end - begin) * upper.size() >= 4096 && upper.size() >= 32) {
            const auto words = column_words(upper);
            for (auto row = begin; row != end; ++row) {
                const auto &bits = row_bitmap(*row);
                for (auto [word, mask] : words)
                    missing += __builtin_popcountll(mask & ~bits.bits(word));
            }
        } else {
            for (auto row = begin; row != end; ++row)
                for (int col : upper)
                    missing += !contains(*row, col);
        }
        return missing;
    }

    RowWords &row_bitmap(int row)
    {
        auto [bitmap, added] = row_bits.try_emplace(row);
        if (added)
            for (int col : neighbors(rows, row))
                bitmap->second[col / 64] |= std::uint64_t{1} << (col % 64);
        return bitmap->second;
    }

    void append_neighbors(int row, int col, std::vector<int> &row_columns)
    {
        row_columns.push_back(col);
        cols[col].push_back(row);
        writer.push_back(-1);
    }

    bool adjacent_columns(int left, int right, int first) const
    {
        const auto &low_row = neighbors(rows, left), &high_row = neighbors(rows, right);
        const auto &low_col = neighbors(cols, left), &high_col = neighbors(cols, right);
        if (low_row.size() <= high_row.size()) {
            for (int col : low_row)
                if (col >= first && contains(right, col))
                    return true;
        } else {
            for (int col : high_row)
                if (col >= first && contains(left, col))
                    return true;
        }
        if (low_col.size() <= high_col.size()) {
            for (int row : low_col)
                if (row >= first && contains(row, right))
                    return true;
        } else {
            for (int row : high_col)
                if (row >= first && contains(row, left))
                    return true;
        }
        return false;
    }

    BbdIndex scalar_cost_until(int start, int stop, BbdIndex dense, double tolerance)
    {
        std::unordered_map<int, RowWords> fill;
        const auto count = static_cast<size_t>(stop - start);
        if (simulated_rows.size() < count) {
            simulated_rows.resize(count);
            simulated_cols.resize(count);
        }
        for (size_t i = 0; i < count; ++i) {
            simulated_rows[i].clear();
            simulated_cols[i].clear();
        }
        auto &lower = simulated_lower;
        auto &upper = simulated_upper;
        auto remember = [&](int row, int col) {
            if (row < stop)
                simulated_rows[row - start].push_back(col);
            if (col < stop)
                simulated_cols[col - start].push_back(row);
        };
        BbdIndex cost = 0;
        for (int pivot = start; pivot < stop; ++pivot) {
            lower.clear();
            upper.clear();
            append_after(lower, cols, pivot, pivot + 1);
            append_after(lower, simulated_cols[pivot - start], pivot + 1);
            append_after(upper, rows, pivot, pivot + 1);
            append_after(upper, simulated_rows[pivot - start], pivot + 1);
            cost += 1 + lower.size() + upper.size();
            if (cost * tolerance >= dense)
                return cost;
            if (static_cast<BbdIndex>(lower.size()) * upper.size() >= 4096 && upper.size() >= 32) {
                std::sort(upper.begin(), upper.end());
                auto words = column_words(upper);
                for (int row : lower) {
                    const auto &active = row_bitmap(row);
                    auto &simulation = fill[row];
                    for (auto [word, mask] : words) {
                        std::uint64_t missing = mask & ~active.bits(word);
                        if (!missing)
                            continue;
                        auto &already_filled = simulation[word];
                        missing &= ~already_filled;
                        already_filled |= missing;
                        cost += __builtin_popcountll(missing);
                        if (cost * tolerance >= dense)
                            return cost;
                        // Only the remaining candidate pivots read adjacency.
                        // The bitmap above still tracks every new coordinate.
                        if (row >= stop) {
                            if (word > stop / 64)
                                continue;
                            if (word == stop / 64)
                                missing &= (std::uint64_t{1} << (stop % 64)) - 1;
                        }
                        while (missing) {
                            int col = 64 * word + __builtin_ctzll(missing);
                            remember(row, col);
                            missing &= missing - 1;
                        }
                    }
                }
                continue;
            }
            for (int i : lower) {
                RowWords *row_fill = nullptr;
                for (int j : upper) {
                    if (contains(i, j))
                        continue;
                    if (!row_fill)
                        row_fill = &fill[i];
                    auto &bits = (*row_fill)[j / 64];
                    std::uint64_t mask = std::uint64_t{1} << (j % 64);
                    if (bits & mask)
                        continue;
                    bits |= mask;
                    ++cost;
                    if (cost * tolerance >= dense)
                        return cost;
                    remember(i, j);
                }
            }
        }
        return cost;
    }
};

}  // namespace bbd::symbolic

#endif
