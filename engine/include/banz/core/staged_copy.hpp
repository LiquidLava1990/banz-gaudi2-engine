// Staged host to card copy: the one rotation of staging slots every weight loader streams through. A slot is taken
// (its last copy waited for), filled on the host, then sent (the copy started) and the next slot becomes current
// (0, 1, ..., slots - 1, 0, ...). With two or more slots the fill of one overlaps the copies of the others; with one
// slot every send is the whole copy. The card part stays with the caller as three hooks (staging buffer, start a
// copy, wait for a slot's last copy), so this file knows no card, no pack and no model. Header only.
#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>

namespace banz::core {

struct StagedCopyHooks {
    std::function<uint8_t*(int slot)>                                host; // staging buffer of a slot
    std::function<bool(int slot, uint64_t dst_va, uint64_t bytes)> fire; // starts the copy of a filled slot
    std::function<bool(int slot)>                                    wait; // waits for the slot's last copy
    int                                                              slots = 2; // in rotation (below 1 counts as 1)
};

class StagedCopy {
public:
    explicit StagedCopy(StagedCopyHooks hooks) : h_(std::move(hooks)) {
        if (h_.slots < 1) h_.slots = 1;
    }

    int slot() const noexcept { return cur_; }

    // The current slot's staging buffer once its last copy is done; nullptr when the wait failed or the slot has
    // no buffer (waited() tells the two apart).
    uint8_t* acquire() {
        waited_ = h_.wait && h_.host && h_.wait(cur_);
        return waited_ ? h_.host(cur_) : nullptr;
    }

    // True when the last acquire() got past its wait.
    bool waited() const noexcept { return waited_; }

    // Starts the copy of the current slot's first `bytes` bytes to `dst_va`, then rotates.
    bool send(uint64_t dst_va, uint64_t bytes) {
        if (!h_.fire || !h_.fire(cur_, dst_va, bytes)) return false;
        cur_ = (cur_ + 1) % h_.slots;
        return true;
    }

    // `bytes` host bytes from `src` to `dst_va` in one slot (bytes must fit a staging buffer).
    bool put(const void* src, uint64_t dst_va, uint64_t bytes) {
        uint8_t* buf = acquire();
        if (buf == nullptr) return false;
        std::memcpy(buf, src, static_cast<size_t>(bytes));
        return send(dst_va, bytes);
    }

    // `bytes` host bytes from `src` to `dst_va` in pieces of at most `chunk` bytes, one slot a piece.
    bool put_chunked(const uint8_t* src, uint64_t dst_va, uint64_t bytes, uint64_t chunk) {
        if (chunk == 0u) return bytes == 0u;
        for (uint64_t pos = 0; pos < bytes; pos += chunk) {
            const uint64_t n = bytes - pos < chunk ? bytes - pos : chunk;
            if (!put(src + pos, dst_va + pos, n)) return false;
        }
        return true;
    }

    // Waits for every slot, slot 0 first; the current slot is kept.
    bool drain() {
        if (!h_.wait) return false;
        for (int s = 0; s < h_.slots; ++s) {
            if (!h_.wait(s)) return false;
        }
        return true;
    }

private:
    StagedCopyHooks h_;
    int             cur_    = 0;
    bool            waited_ = false;
};

} // namespace banz::core
