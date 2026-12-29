// One card's weight load for a runner that keeps its own allocations (banz/load/pack_load.hpp).
#include "banz/load/pack_load.hpp"

#include "banz/bnzw_loader.hpp"

#include <atomic>
#include <cstdio>
#include <memory>

namespace banz::load {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "pack load: " + why;
    return false;
}

// The staging slots of a card: a started copy is waited for when its slot is needed again.
class CardSlots {
public:
    CardSlots(ge::DirectScalCard& card, const StagePair& stage) : card_(card), stage_(stage) {
        paired_ = stage.host[0] != nullptr && stage.host[1] != nullptr;
    }

    int      slots() const noexcept { return paired_ ? 2 : 1; }
    uint8_t* host(int slot) { return paired_ ? stage_.host[slot] : static_cast<uint8_t*>(card_.scratch_host_ptr()); }

    bool fire(int slot, uint64_t dst_va, uint64_t bytes) {
        std::atomic_thread_fence(std::memory_order_release);
        std::string why;
        const bool  ok = paired_ ? card_.submit_pdma_async(ge::kPdmaHost2Dev, dst_va, stage_.va[slot], bytes, &target_[slot], &why)
                                 : card_.memcpy_h2d(dst_va, card_.scratch_dev_va(), bytes, nullptr, &why);
        flying_[slot] = ok && paired_;
        return ok || said("copy to the card", why);
    }

    bool wait(int slot) {
        std::string why;
        if (flying_[slot] && !card_.wait_pdma_cg(ge::kPdmaHost2Dev, target_[slot], 30000.0, &why)) return said("wait for a copy", why);
        flying_[slot] = false;
        return true;
    }

private:
    static bool said(const char* what, const std::string& why) {
        std::fprintf(stderr, "[FAIL] [LOAD] %s: %s\n", what, why.c_str());
        return false;
    }

    ge::DirectScalCard& card_;
    StagePair           stage_;
    bool                paired_    = false;
    uint64_t            target_[2] = {0u, 0u};
    bool                flying_[2] = {false, false};
};

} // namespace

LoadPort card_port(ge::DirectScalCard& card, const StagePair& stage) {
    auto     slots = std::make_shared<CardSlots>(card, stage);
    LoadPort p;
    p.alloc       = [&card](uint64_t bytes, std::string* err) { return card.alloc_hbm(bytes, err); };
    p.release     = [&card](ge::HbmAlloc& a) { card.free_hbm(a); };
    p.slots.host  = [slots](int s) { return slots->host(s); };
    p.slots.fire  = [slots](int s, uint64_t va, uint64_t bytes) { return slots->fire(s, va, bytes); };
    p.slots.wait  = [slots](int s) { return slots->wait(s); };
    p.slots.slots = slots->slots();
    return p;
}

bool PackLoad::open(const PlanInput& in, std::string* err) {
    if (!plan_card_image(in, plan_, err) || !files_.open(plan_, err)) return false;
    base_.assign(plan_.regions.size(), 0u);
    index_.reserve(plan_.blocks.size());
    for (size_t i = 0; i < plan_.blocks.size(); ++i) {
        index_.emplace(plan_.regions[plan_.blocks[i].region].name + "/" + plan_.blocks[i].name, i);
    }
    return true;
}

uint64_t PackLoad::region_bytes(const std::string& region) const {
    const uint32_t r = region_index(plan_, region);
    return r < plan_.regions.size() ? plan_.regions[r].bytes : 0u;
}

bool PackLoad::place(const std::string& region, ge::HbmAlloc& arena, std::string* err) {
    const uint32_t r = region_index(plan_, region);
    if (r >= plan_.regions.size() || plan_.regions[r].bytes == 0u) return fail(err, "region " + region + " is not planned");
    std::string why;
    arena = port_.alloc(plan_.regions[r].bytes, &why);
    if (!arena.valid()) return fail(err, "no card memory for the " + std::to_string(plan_.regions[r].bytes) + " bytes of region " + region + ": " + why);
    base_[r] = arena.dev_va;
    return true;
}

bool PackLoad::check_blocks(uint32_t region, std::string* err) const {
    for (const Block& b : plan_.blocks) {
        if (b.region != region) continue;
        for (const Source& s : b.srcs) {
            if (!s.has_crc) continue;
            const uint8_t* p = files_.at(s.file, s.offset, s.bytes);
            if (p == nullptr) return fail(err, b.name + " lies outside the pack");
            if (ge::bnzw_crc32_update(0u, p, static_cast<size_t>(s.bytes)) != s.crc) {
                return fail(err, "CRC32 mismatch on " + b.name + ": the pack is damaged; recopy it");
            }
        }
    }
    return true;
}

bool PackLoad::fill(const std::string& region, const StreamOptions& opt, std::string* err, bool check_crc) {
    const uint32_t r = region_index(plan_, region);
    if (r >= plan_.regions.size() || base_[r] == 0u) return fail(err, "region " + region + " has no card memory yet");
    if (check_crc && !check_blocks(r, err)) return false;
    if (!stream_region(plan_, r, files_, opt, stage_, base_[r], err)) return false;
    return stage_.drain() || fail(err, "region " + region + ": the last staged copies did not finish");
}

bool PackLoad::fill_mapped(const std::string& region, const uint8_t* table, StreamOptions opt, std::string* err) {
    opt.computed_any_order = true;
    opt.computed = [this, table](const Block& b, uint64_t from, uint64_t bytes, uint8_t* out, std::string* why) {
        return map16_range(files_, b, table, from, bytes, out, why);
    };
    return fill(region, opt, err);
}

void PackLoad::drop(const std::string& region, ge::HbmAlloc& arena) {
    const uint32_t r = region_index(plan_, region);
    if (r < plan_.regions.size()) base_[r] = 0u;
    port_.release(arena);
}

const Block* PackLoad::block(std::string_view region, std::string_view name) const {
    const auto it = index_.find(std::string(region) + "/" + std::string(name));
    return it == index_.end() ? nullptr : &plan_.blocks[it->second];
}

uint64_t PackLoad::va(std::string_view region, std::string_view name) const {
    const Block* b = block(region, name);
    return b == nullptr || base_[b->region] == 0u ? 0u : base_[b->region] + b->offset;
}

} // namespace banz::load
