#ifndef BBDLU_SYMBOLIC_SCHEDULE_H
#define BBDLU_SYMBOLIC_SCHEDULE_H

#include "pattern.h"

namespace bbd::symbolic {

struct Schedule {
    std::vector<BbdSymbolicTask> tasks;
    std::vector<BbdIndex> panels, targets, out_keys, out_slots, input_slots;
    std::vector<int> indices;
    std::vector<BbdTask> packed;
    std::vector<int> levels, boundary_rows, boundary_cols;
    BbdIndex update_products = 0;
};

inline std::vector<BbdIndex> reorder_slots(Schedule &schedule, Pattern &pattern, BbdIndex prefix, bool packed_rows)
{
    auto remap = pattern.order_slots(prefix);
    auto value_slot = [&](BbdIndex slot) {
        return slot < prefix ? slot : remap[slot - prefix];
    };
    for (BbdIndex &slot : schedule.panels)
        slot = value_slot(slot);

    const auto old_targets = std::move(schedule.targets);
    schedule.targets.clear();
    schedule.targets.reserve(old_targets.size());
    std::vector<BbdIndex> runs;
    for (auto &task : schedule.tasks) {
        BbdIndex flags = task.target & BBD_UPDATE_FLAGS;
        auto first = old_targets.begin() + (task.target & ~flags);
        task.target = schedule.targets.size();
        BbdIndex entries = static_cast<BbdIndex>(task.rows) * task.cols;
        if (flags & BBD_SHARED_TARGETS) {
            task.target |= flags | (packed_rows ? BBD_PACKED_UPDATES : BBD_ORDERED_UPDATES);
            schedule.targets.insert(schedule.targets.end(), first, first + task.rows + task.cols);
        } else if (flags & BBD_COMPRESSED_TARGETS) {
            runs.clear();
            for (BbdIndex remaining = entries; remaining;) {
                BbdIndex slot = *first++, count = *first++;
                remaining -= count;
                for (BbdIndex k = 0; k < count; ++k) {
                    BbdIndex mapped = value_slot(slot + k);
                    if (!runs.empty() && mapped == runs[runs.size() - 2] + runs.back()) {
                        ++runs.back();
                    } else {
                        runs.push_back(mapped);
                        runs.push_back(1);
                    }
                }
            }
            if (runs.size() < entries) {
                task.target |= BBD_COMPRESSED_TARGETS;
                schedule.targets.insert(schedule.targets.end(), runs.begin(), runs.end());
            } else {
                for (size_t k = 0; k < runs.size(); k += 2)
                    for (BbdIndex j = 0; j < runs[k + 1]; ++j)
                        schedule.targets.push_back(runs[k] + j);
            }
        } else {
            for (BbdIndex k = 0; k < entries; ++k)
                schedule.targets.push_back(value_slot(first[k]));
        }
    }
    return remap;
}

}  // namespace bbd::symbolic

#endif
