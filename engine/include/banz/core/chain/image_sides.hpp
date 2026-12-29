// Two forms of one compiled chain in one staged image (core): a switch that changes only what single words say, such as a
// launch's kernel text, takes turns by writing its side's words where the step writes its patches, while the chain is
// idle. No second image, no other launch path; words both forms share are left to the step.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::chain {

class ImageSides {
public:
    // The words in which image `b` differs from image `a`. False with `err` when the two are not one size (a side with more
    // commands needs its own chain) or do not differ (both sides would run the same).
    static bool between(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, ImageSides& out, std::string& err) {
        out.words_.clear();
        if (a.size() != b.size() || a.size() % sizeof(uint32_t) != 0u) {
            return (err = "image sides: " + std::to_string(a.size()) + " and " + std::to_string(b.size()) + " bytes", false);
        }
        for (size_t at = 0u; at < a.size(); at += sizeof(uint32_t)) {
            Word w{at, {0u, 0u}};
            std::memcpy(&w.value[0], a.data() + at, sizeof(uint32_t));
            std::memcpy(&w.value[1], b.data() + at, sizeof(uint32_t));
            if (w.value[0] != w.value[1]) out.words_.push_back(w);
        }
        return out.words_.empty() ? (err = "image sides: the two forms are the same", false) : true;
    }

    // Writes side `second` into `image`, the staged copy of either form.
    void put(uint8_t* image, bool second) const noexcept {
        for (const Word& w : words_) std::memcpy(image + w.at, &w.value[second ? 1 : 0], sizeof(uint32_t));
    }

    bool   empty() const noexcept { return words_.empty(); }
    size_t words() const noexcept { return words_.size(); }

private:
    struct Word {
        size_t   at;
        uint32_t value[2];
    };
    std::vector<Word> words_;
};

}  // namespace banz::core::chain
