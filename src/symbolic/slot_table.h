#ifndef BBDLU_SYMBOLIC_SLOT_TABLE_H
#define BBDLU_SYMBOLIC_SLOT_TABLE_H

#include "bbdlu_symbolic.h"

#include <cstddef>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bbd::symbolic {

// A symbolic region assigns each discovered coordinate a stable slot. Keep the
// hash entries in one allocation so that probes do not chase per-entry pointers.
class SlotTable {
public:
    static constexpr BbdIndex empty_key = ~BbdIndex{0};

    struct Entry {
        BbdIndex key = empty_key;
        BbdIndex slot = 0;
    };

    explicit SlotTable(BbdIndex expected)
    {
        size_t capacity = 16;
        while (expected > load_limit(capacity))
            capacity = grow(capacity);
        entries_.resize(capacity);
    }

    BbdIndex size() const { return used_; }
    const std::vector<Entry> &entries() const { return entries_; }

    bool contains(BbdIndex key) const { return entries_[position(entries_, key)].key == key; }

    std::pair<BbdIndex, bool> insert(BbdIndex key)
    {
        size_t index = position(entries_, key);
        if (entries_[index].key == key)
            return {entries_[index].slot, false};
        if (used_ == load_limit(entries_.size())) {
            std::vector<Entry> expanded(grow(entries_.size()));
            for (const auto &entry : entries_)
                if (entry.key != empty_key)
                    expanded[position(expanded, entry.key)] = entry;
            entries_.swap(expanded);
            index = position(entries_, key);
        }
        entries_[index] = {key, used_++};
        return {entries_[index].slot, true};
    }

    BbdIndex &at(BbdIndex key) { return entries_[existing_position(key)].slot; }
    BbdIndex at(BbdIndex key) const { return entries_[existing_position(key)].slot; }

private:
    std::vector<Entry> entries_;
    BbdIndex used_ = 0;

    static size_t load_limit(size_t capacity) { return capacity - capacity / 4; }

    size_t grow(size_t capacity) const
    {
        if (capacity > entries_.max_size() / 2)
            throw std::bad_alloc();
        return 2 * capacity;
    }

    static size_t position(const std::vector<Entry> &table, BbdIndex key)
    {
        // Mix both global coordinates before masking to a power of two.
        BbdIndex hash = key ^ (key >> 30);
        hash *= 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
        hash ^= hash >> 31;
        const size_t mask = table.size() - 1;
        size_t index = static_cast<size_t>(hash) & mask;
        while (table[index].key != empty_key && table[index].key != key)
            index = (index + 1) & mask;
        return index;
    }

    size_t existing_position(BbdIndex key) const
    {
        const size_t index = position(entries_, key);
        if (entries_[index].key == empty_key)
            throw std::out_of_range("missing symbolic slot");
        return index;
    }
};

}  // namespace bbd::symbolic

#endif
