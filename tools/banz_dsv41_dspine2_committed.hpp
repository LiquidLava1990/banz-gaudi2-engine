// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz_dsv41_dspine2_producer.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <vector>

// Included after target.hpp. The crew serializes commit, reset and pin.
namespace banz::dsv41::dspine2 {
struct OwnedVA {
    Bytes va{}, bytes{};
    std::shared_ptr<const void> owner;
    bool fits(Bytes n, unsigned alignment) const {
        return owner && va && va % alignment == 0 && bytes >= n && bytes <= UINT64_MAX - va;
    }
};

// Window keys with the drafter's residual on them. A row stays until the window has moved 128 rows past it.
class AdjustedWindow {
    std::array<int32_t, 128> positions{};  // position + 1 of the row each place holds, 0 for none
    std::vector<uint16_t> keys;            // 3 stages, 128 places, 512 channels, made with the first row

public:
    static constexpr size_t width = 512, stages = 3, row_keys = stages * width;
    bool holds(int32_t p) const { return p >= 0 && positions[size_t(p) % 128] == p + 1; }
    const uint16_t* at(unsigned stage, int32_t p) const {
        return keys.data() + (stage * size_t(128) + size_t(p) % 128) * width;
    }
    void put(int32_t p, std::span<const uint16_t, row_keys> row) {
        keys.resize(128 * row_keys);
        for (size_t stage = 0; stage < stages; ++stage)
            std::copy_n(row.data() + stage * width, width,
                        keys.data() + (stage * 128 + size_t(p) % 128) * width);
        positions[size_t(p) % 128] = p + 1;
    }
};

template<class Device>
class CommittedStore {
    static constexpr Bytes hidden = 5120 * 2, ring = 128 * 1024, list = 512 * 4;
    static constexpr int32_t window = 128;
    // A prompt may stage its whole last window, a verify step nine rows more.
    static constexpr size_t most_staged = size_t(window) + 9;
    static constexpr Bytes limit_at = 5 * hidden + 2 * list;
    static constexpr Bytes phase_at = limit_at + 256, tokens_at = phase_at + 256;
    struct Row {
        uint64_t generation;
        int32_t end;
        OwnedVA data, global, pages;
    };
    // A kept row whose window keys still lack the residual, with the target's own keys as the last pin read them.
    struct Unadjusted {
        producer::Capture capture;
        std::vector<uint16_t> raw;
    };
    struct Slot {
        std::shared_ptr<const Row> live;
        std::map<int32_t, producer::Capture> staged;
        std::map<int32_t, Unadjusted> owed;
        AdjustedWindow adjusted;
    };
    struct Lease {
        OwnedVA slab;
        std::vector<std::shared_ptr<const Row>> rows;
    };
    Device& dev;
    std::vector<Slot> slots;
    const Bytes embed, head;
    const unsigned vocab;

    // The captures of the kept rows move on to `owed`, those of refused rows are dropped.
    static void keep_captures(Slot& s, int32_t end) {
        for (auto& [p, capture] : s.staged)
            if (p < end) s.owed.insert_or_assign(p, Unadjusted{std::move(capture), {}});
        s.staged.clear();
        s.owed.erase(s.owed.begin(), s.owed.lower_bound(end - window));
    }
    // `rows` holds one stage's window as the target wrote it. Rows before the newest one take their adjusted keys. One
    // that is still owed them stays raw, with a copy for the residual. The graph itself adjusts the newest row.
    static void adjust(Slot& s, unsigned stage, int32_t newest, std::vector<unsigned char>& rows) {
        for (int32_t p = std::max(0, newest - window + 1); p < newest; ++p) {
            auto* row = rows.data() + size_t(p % window) * 1024;
            if (s.adjusted.holds(p)) {
                std::memcpy(row, s.adjusted.at(stage, p), 1024);
            } else if (const auto it = s.owed.find(p); it != s.owed.end()) {
                it->second.raw.resize(AdjustedWindow::row_keys);
                std::memcpy(it->second.raw.data() + stage * AdjustedWindow::width, row, 1024);
            }
        }
    }

public:
    // One row the last pin of a chat left raw: what its residual is made from, and the keys to add it to.
    struct Owed {
        int32_t position{};
        const producer::Capture* capture{};
        const std::vector<uint16_t>* raw{};
    };

    CommittedStore(Device& d, unsigned n, Bytes e, Bytes h, unsigned v)
        : dev(d), slots(n), embed(e), head(h), vocab(v) {}

    bool stage(unsigned slot, int32_t p, producer::Capture row, std::string& err) {
        if (slot >= slots.size() || p < 0 || row.taps.size() != 4 * 5120)
            return detail::fail(err, "invalid four-tap launch row");
        auto& pending = slots[slot].staged;
        pending.insert_or_assign(p, std::move(row));
        while (pending.size() > most_staged) pending.erase(pending.begin());
        return true;
    }
    void reset(unsigned slot) {
        if (slot < slots.size()) slots[slot] = {};
    }
    void clear() { for (auto& s : slots) s = {}; }
    void rollback(unsigned slot, uint64_t kept) {
        if (slot >= slots.size()) return;
        auto& s = slots[slot];
        if (s.live && uint64_t(s.live->end) > kept) {
            // A prefix restore needs a new snapshot. Never relabel a newer row.
            s = {};
            return;
        }
        if (kept <= INT32_MAX) s.staged.erase(s.staged.lower_bound(int32_t(kept)), s.staged.end());
    }

    bool commit(unsigned slot, uint64_t generation, uint32_t first, std::span<const int32_t> history,
                const producer::Directory& src, std::string& err) {
        if (!generation || slot >= slots.size() || history.empty() || history.size() > INT32_MAX || first >= history.size())
            return detail::fail(err, "invalid committed range");
        auto& s = slots[slot];
        const int32_t end = int32_t(history.size());
        auto tap = s.staged.find(end - 1);
        if ((s.live && (s.live->generation != generation || uint32_t(s.live->end) != first)) ||
            tap == s.staged.end())
            return detail::fail(err, "stale commit or missing kept tap");
        const auto& row = tap->second;
        if (!producer::compression(src.ratio) || row.limit != end/int32_t(src.ratio) || src.leaves.size() != size_t(row.limit) ||
            src.pages.size() != (history.size()+127)/128)
            return detail::fail(err,"directory does not cover the kept prefix");
        const Bytes global_at = producer::aligned(tokens_at + history.size_bytes());
        const Bytes pages_at = global_at + producer::aligned(std::max<Bytes>(8,src.leaves.size()*8));
        std::vector<unsigned char> data(producer::snapshot_bytes(history.size(),src.ratio));
        std::memcpy(data.data(), row.taps.data(), 4*hidden);
        std::memcpy(data.data()+4*hidden, row.final_hidden.data(), hidden);
        std::memcpy(data.data()+5*hidden, row.lists[0].data(), list);
        std::memcpy(data.data()+5*hidden+list, row.lists[1].data(), list);
        std::memcpy(data.data()+limit_at, &row.limit, 4);
        std::memcpy(data.data()+phase_at, row.phase.data(), 256);
        if (!src.leaves.empty())
            std::memcpy(data.data()+global_at,src.leaves.data(),src.leaves.size()*8);
        std::memcpy(data.data()+pages_at,src.pages.data(),src.pages.size()*4);
        if (s.live) {
            const Bytes n = Bytes(first)*4;
            if (!dev.read(s.live->data.va + tokens_at, data.data() + tokens_at, n, err)) return false;
            if (std::memcmp(data.data() + tokens_at, history.data(), n) != 0)
                return detail::fail(err, "committed history prefix changed");
        }
        for (auto id : history)
            if (id < 0 || unsigned(id) >= vocab) return detail::fail(err, "invalid history token");
        std::memcpy(data.data() + tokens_at, history.data(), history.size_bytes());
        auto dst = dev.allocate(data.size(), err);
        if (!dst.fits(data.size(), 8) || !dev.write(dst.va, data.data(), data.size(), err)) return false;
        OwnedVA global{dst.va+global_at,pages_at-global_at,dst.owner};
        OwnedVA pages{dst.va+pages_at,data.size()-pages_at,dst.owner};
        s.live = std::make_shared<Row>(Row{generation,end,std::move(dst),std::move(global),std::move(pages)});
        keep_captures(s, end);
        return true;
    }

    // Rows of a pinned chat before its newest one that the gather still shows without the residual, oldest first.
    std::vector<Owed> owed(const sp::Chat& c) const {
        std::vector<Owed> out;
        if (c.slot >= slots.size()) return out;
        for (const auto& [p, row] : slots[c.slot].owed)
            if (p < c.position - 1 && p >= c.position - window && row.raw.size() == AdjustedWindow::row_keys)
                out.push_back({p, &row.capture, &row.raw});
        return out;
    }
    // Takes the adjusted keys of one owed row, stage by stage. Later gathers show them.
    bool settle(const sp::Chat& c, int32_t p, std::span<const uint16_t, AdjustedWindow::row_keys> keys,
                std::string& err) {
        if (c.slot >= slots.size()) return detail::fail(err, "invalid adjusted slot");
        auto& s = slots[c.slot];
        const auto row = s.owed.find(p);
        if (row == s.owed.end() || p >= c.position - 1 || !s.live || s.live->generation != c.generation)
            return detail::fail(err, "adjusted keys for a row that is not owed them");
        s.adjusted.put(p, keys);
        s.owed.erase(row);
        return true;
    }

    template<class Rank>
    bool pin(const Rank& r, std::span<const sp::Chat> chats, CommittedInputs& out,
             std::shared_ptr<void>& lease, std::string& err) {
        if (lease || !embed || !head || (embed | head) % 2 || !vocab || vocab % 4 ||
            chats.empty() || chats.size() > 16)
            return detail::fail(err, "invalid committed pin");
        auto hold = std::make_shared<Lease>();
        for (const auto& c : chats) {
            if (c.slot >= slots.size() || c.position <= 0 || c.anchor < 0 || unsigned(c.anchor) >= vocab)
                return detail::fail(err, "invalid committed slot");
            auto row = slots[c.slot].live;
            if (!row || row->generation != c.generation || row->end != c.position ||
                std::find(hold->rows.begin(),hold->rows.end(),row) != hold->rows.end())
                return detail::fail(err, "stale or duplicate committed slot");
            hold->rows.push_back(std::move(row));
        }
        const auto extent = [&](Bytes width) { return (width * chats.size() + 255) & ~Bytes(255); };
        const Bytes size = 3 * extent(8) + 5 * extent(hidden) + 3 * extent(ring) +
                           2 * extent(list) + extent(4) + extent(256);
        hold->slab = dev.allocate(size, err);
        if (!hold->slab.fits(size, 256)) return detail::fail(err, "invalid gather slab");
        CommittedInputs v{};
        v.embed = embed;
        v.head = head;
        Bytes cursor = hold->slab.va;
        auto field = [&](Bytes width) { auto va = cursor; cursor += extent(width); return va; };
        v.global20 = field(8);
        v.pages = field(8);
        v.final_hidden = field(hidden);
        for (auto& a : v.taps) a = field(hidden);
        for (auto& a : v.windows) a = field(ring);
        for (auto& a : v.indices) a = field(list);
        v.limits = field(4);
        v.phase = field(256);
        v.history = field(8);
        std::vector<unsigned char> buf(ring);
        for (size_t i = 0; i < chats.size(); ++i) {
            const auto& row = *hold->rows[i];
            const auto& c = chats[i];
            auto pointer = [&](Bytes dst, Bytes va) { return dev.write(dst + i*8, &va, 8, err); };
            auto copy = [&](Bytes dst, Bytes offset, Bytes width) {
                return dev.read(row.data.va + offset, buf.data(), width, err) &&
                       dev.write(dst + i*width, buf.data(), width, err);
            };
            if (!pointer(v.global20, row.global.va) || !pointer(v.pages, row.pages.va) ||
                !pointer(v.history, row.data.va + tokens_at) ||
                !copy(v.final_hidden, 4*hidden, hidden) || !copy(v.limits, limit_at, 4) ||
                !copy(v.phase, phase_at, 256)) return false;
            for (unsigned j = 0; j < 4; ++j)
                if (!copy(v.taps[j], j*hidden, hidden)) return false;
            for (unsigned j = 0; j < 2; ++j)
                if (!copy(v.indices[j], 5*hidden + j*list, list)) return false;
            for (unsigned j = 0; j < 3; ++j) {
                bool found = false;
                for (const auto& kv : r.views.kv) {
                    if (kv.layer != int(37+j)) continue;
                    if (found || kv.kv_row != 512 || kv.window != 128 || (kv.ring < 136) ||
                        c.slot >= kv.slots || !kv.cache_va || kv.cache_va % 2 ||
                        (kv.cache_va < r.pool_va) || !r.slot_bytes || r.pool_bytes > UINT64_MAX-r.pool_va ||
                        kv.cache_va-r.pool_va > r.slot_bytes ||
                        Bytes(kv.ring)*1024 > r.slot_bytes-(kv.cache_va-r.pool_va) ||
                        r.pool_bytes/r.slot_bytes <= c.slot)
                        return detail::fail(err, "invalid live window geometry");
                    found = true;
                    const Bytes base = kv.cache_va + Bytes(c.slot)*r.slot_bytes;
                    std::fill(buf.begin(), buf.end(), 0);
                    const unsigned end = unsigned(c.position);
                    for (unsigned p = end > 128 ? end - 128 : 0; p < end;) {
                        const unsigned n = std::min({end-p,kv.ring-p%kv.ring,128u-p%128u});
                        if (!dev.read(base + Bytes(p%kv.ring)*1024, buf.data() + (p%128)*1024,
                                      Bytes(n)*1024, err)) return false;
                        p += n;
                    }
                }
                if (!found) return detail::fail(err, "missing live window");
                adjust(slots[c.slot], j, c.position - 1, buf);
                if (!dev.write(v.windows[j] + i*ring, buf.data(), ring, err)) return false;
            }
        }
        lease = std::move(hold);
        out = v;
        return true;
    }
};
} // namespace banz::dsv41::dspine2
