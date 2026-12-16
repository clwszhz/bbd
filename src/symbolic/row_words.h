#ifndef BBDLU_SYMBOLIC_ROW_WORDS_H
#define BBDLU_SYMBOLIC_ROW_WORDS_H

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace bbd::symbolic {

// Rows usually occupy only a few bitmap words. Store those words together
// so testing a rectangle does not allocate or traverse one object per word.
class RowWords {
public:
    std::uint64_t bits(int word) const
    {
        if (words_.empty())
            return 0;
        return words_[position(words_, word)].bits;
    }

    std::uint64_t &operator[](int word)
    {
        if (words_.empty())
            words_.resize(4);
        size_t index = position(words_, word);
        if (words_[index].word == word)
            return words_[index].bits;
        if (size_ == words_.size() - words_.size() / 4) {
            if (words_.size() > words_.max_size() / 2)
                throw std::bad_alloc();
            std::vector<Entry> expanded(2 * words_.size());
            for (const auto &entry : words_)
                if (entry.word >= 0)
                    expanded[position(expanded, entry.word)] = entry;
            words_.swap(expanded);
            index = position(words_, word);
        }
        words_[index].word = word;
        ++size_;
        return words_[index].bits;
    }

private:
    struct Entry {
        int word = -1;
        std::uint64_t bits = 0;
    };

    std::vector<Entry> words_;
    size_t size_ = 0;

    static size_t position(const std::vector<Entry> &table, int word)
    {
        std::uint32_t hash = static_cast<std::uint32_t>(word) * 0x9e3779b9U;
        hash ^= hash >> 16;
        const size_t mask = table.size() - 1;
        size_t index = hash & mask;
        while (table[index].word >= 0 && table[index].word != word)
            index = (index + 1) & mask;
        return index;
    }
};

}  // namespace bbd::symbolic

#endif
