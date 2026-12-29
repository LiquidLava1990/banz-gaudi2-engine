// SPDX-License-Identifier: Apache-2.0
// DSpine2-b8 port for banz_dsv41_runner (W41A adapter, W47 integration): the runner's plain Port contract (Counters,
// PortAsk, Port, bind_dsv41_dspine2_port(crew, ask, err)) over the template PortCore<Crew, Backend, Api> of
// banz_dsv41_dspine2_port_core.hpp, with the concrete Dsv41DSpine2Backend behind it.
//
// The one header a model file includes for the sidecar; it brings the whole package in a fixed order:
//   banz_dsv41_dspine2_port_core.hpp  the template port (stage runner, Gaudi device API)
//   banz_dsv41_dspine2_backend.hpp    the TP4 backend and the Lowering seam type
//   banz_dsv41_dspine2_target.hpp     the target hooks (dspine2_live, _resolve, _write_set, _private_step)
//   banz_dsv41_dspine2_compile.hpp    the lowering (dspine2_compile, kLoweringElfs, dspine2_bind_lowering)
// A new compile.hpp (Wave 45B) drops in unchanged as long as it keeps kLoweringElfs and dspine2_bind_lowering.
//
// What the adapter adds over the template: it uploads each rank's checked payload (from header.data_offset) and one
// 256 B aligned arena per rank, binds the lowering and charges its HBM, keeps its own copy of the four checked states
// for the port's lifetime (the stage runner keeps pointers into them), builds sp::Settings, and caps the chats a step:
//   BANZ_CORE_DSPINE2_MAX_CHATS unset or empty: min(ask.capacity, 8)
//   BANZ_CORE_DSPINE2_MAX_CHATS=8 .. 16       : min(ask.capacity, value)
//   anything else                             : the bind refuses, naming the value
// The loop verifies capacity() chats a call (BatchLoop::set_sidecar_chats, set by the runner from this port).
#pragma once

#include "banz_dsv41_dspine2_port_core.hpp"
#include "banz_dsv41_dspine2_backend.hpp"
#include "banz_dsv41_dspine2_target.hpp"
#include "banz_dsv41_dspine2_compile.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace banz::dsv41::dspine2 {

inline constexpr char     kMaxChatsSwitch[] = "BANZ_CORE_DSPINE2_MAX_CHATS";
inline constexpr uint32_t kDefaultChats     = 8u;   // chats a step unless the switch says more
inline constexpr uint32_t kLeastSetChats    = 8u;   // the loop's default verify group (sidecar_route::kChats)
inline constexpr uint32_t kMostChats        = 16u;  // the stage runner's arena plans 1 .. 16 chats
inline constexpr unsigned kRanks            = 4u;   // the sidecar group is TP4

// The runner's ask (it fills it in this field order).
struct PortAsk {
    std::span<const State> states;  // checked by sidecar::load_sidecar, one per rank
    std::string tpc_dir;
    uint32_t    capacity;  // chats, min(max_slots, 16)
    int32_t     vocab, eos;
};

// The runner's port: owns the template port, the backend, the lowering, the uploads and the states.
class Port {
public:
    Port()                       = default;
    Port(const Port&)            = delete;
    Port& operator=(const Port&) = delete;
    virtual ~Port()              = default;
    virtual sp::Session* session() noexcept = 0;  // non-null only once bound
    virtual Counters counters() const noexcept = 0;
    virtual unsigned capacity() const noexcept = 0;  // chats of one sidecar step (for BatchLoop::set_sidecar_chats)
    virtual void     fallback(unsigned chats) noexcept = 0;  // writer steps a caller kept on the target
};

// The chats a step: true with `out`, or false with `err` naming the switch's value.
[[nodiscard]] inline bool port_chats(uint32_t asked, const char* text, uint32_t& out, std::string& err) {
    if (asked == 0u) return detail::fail(err, "the runner asked for 0 chats a step");
    if (text == nullptr || text[0] == '\0') return (out = std::min(asked, kDefaultChats), true);
    char*               end = nullptr;
    errno                   = 0;
    const unsigned long v   = std::strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || v < kLeastSetChats || v > kMostChats) {
        return detail::fail(err, std::string(kMaxChatsSwitch) + "=" + text +
                                     ": set 8 to 16 or unset it (8); for fewer chats a step lower --max-seqs");
    }
    out = std::min(asked, uint32_t(v));
    return true;
}

// The target facts the chain rows are checked against: the sidecar's mask token, the target's KV storage block
// rows and its compression group. Model side, so the backend states them.
template <class Backend>
concept StatesTargetFacts = requires {
    { Backend::kMaskToken } -> std::convertible_to<Token>;
    { Backend::kKvBlockRows } -> std::convertible_to<unsigned>;
    { Backend::kCompressRatio } -> std::convertible_to<unsigned>;
};

// Designated: a field order that differs from sp::Settings stops the build instead of swapping two values.
template <class Backend>
    requires StatesTargetFacts<Backend>
[[nodiscard]] sp::Settings target_settings(const PortAsk& ask, unsigned chats) {
    return sp::Settings{.vocab       = ask.vocab,
                        .mask        = Token(Backend::kMaskToken),
                        .eos         = ask.eos,
                        .block_rows  = unsigned(Backend::kKvBlockRows),
                        .compression = unsigned(Backend::kCompressRatio),
                        .capacity    = chats};
}

// HBM the backend holds outside the arena at `chats` (private verify pages, graph pools); 0 when it states none.
template <class Backend>
[[nodiscard]] Bytes other_peak(unsigned chats) {
    if constexpr (requires { { Backend::other_peak_bytes(chats) } -> std::convertible_to<Bytes>; }) {
        return Bytes(Backend::other_peak_bytes(chats));
    } else {
        return 0;
    }
}

namespace adapter {

// `s`'s payload (data_offset .. + data_bytes of its rank file) through the card's DMA staging to `dst`. The file
// was checked whole (SHA-256) at the runner's start; its size is checked again here.
template <class Dev>
bool upload_payload(Dev& dev, const State& s, Bytes dst, std::string& err) {
    const auto*     entry = s.manifest.rank_entry(s.rank);
    std::error_code ec;
    const auto      size = std::filesystem::file_size(s.rank_path, ec);
    if (entry == nullptr || ec || size != static_cast<std::uintmax_t>(entry->file_bytes))
        return detail::fail(err, s.rank_path + " changed after its check (size), refusing the upload");
    std::ifstream in(s.rank_path, std::ios::binary);
    if (!in.seekg(std::streamoff(s.header.data_offset)))
        return detail::fail(err, "cannot read " + s.rank_path + " from byte " + std::to_string(s.header.data_offset));
    const Bytes total = Bytes(s.header.data_bytes);
    for (Bytes off = 0; off < total;) {
        const Bytes n = std::min<Bytes>(dev.scratch_bytes(), total - off);
        if (!in.read(reinterpret_cast<char*>(dev.scratch_host_ptr()), std::streamsize(n)))
            return detail::fail(err, "short read of " + s.rank_path + " at payload byte " + std::to_string(off));
        if (!dev.memcpy_h2d(dst + off, dev.scratch_dev_va(), n, nullptr, &err)) return false;
        off += n;
    }
    return true;
}

// One 256 B aligned HBM block of at least `bytes` on `dev`, or false naming `what` and the rank.
template <class Dev, class Block>
bool alloc_block(Dev& dev, Bytes bytes, Block& out, const char* what, unsigned rank, std::string& err) {
    out = dev.alloc_hbm(bytes, &err);
    if (out.valid() && out.bytes >= bytes && out.dev_va % 256 == 0) return true;
    if (out.valid()) dev.free_hbm(out);
    return detail::fail(err, std::string(what) + " of " + std::to_string(bytes) + " B on rank " + std::to_string(rank) +
                                 " not allocated 256 B aligned" + (err.empty() ? "" : ": " + err));
}

}  // namespace adapter

// The port the runner holds: the template port over `Backend`, plus what that port expects to exist.
template <class Crew, class Backend, class Api>
class BoundPort final : public Port {
    using Core  = PortCore<Crew, Backend, Api>;
    using Dev   = std::remove_reference_t<decltype(std::declval<Crew&>().ranks()[0]->card.dev())>;
    using Block = typename Api::Block;

public:
    BoundPort(const PortAsk& ask, sp::Settings settings) : settings_(settings) {
        for (unsigned i = 0; i < kRanks; ++i) states_[i] = ask.states[i];
    }
    // Teardown runs against binding order: template port, backend, lowering, then the arenas and payloads.
    ~BoundPort() override {
        core_.reset();
        backend_.reset();
        lowering_ = Lowering{};
        for (unsigned i = 0; i < kRanks; ++i) {
            if (devs_[i] == nullptr) continue;
            if (arena_[i].valid()) devs_[i]->free_hbm(arena_[i]);
            if (payload_[i].valid()) devs_[i]->free_hbm(payload_[i]);
        }
    }

    // Uploads, arenas, backend, lowering and template port, in that order; false with `err` leaves nothing bound.
    bool bind(Crew& crew, const std::string& tpc_dir, std::string& err) {
        std::array<Allocation, kRanks> alloc{};
        if (crew.ranks().size() != kRanks) return detail::fail(err, "expected four ranks");
        for (unsigned i = 0; i < kRanks; ++i) {
            if (!crew.ranks()[i]) return detail::fail(err, "rank " + std::to_string(i) + " is missing");
            devs_[i] = &crew.ranks()[i]->card.dev();
            if (!place_rank(i, alloc[i], err)) return false;
        }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        for (unsigned i = 0; i < kRanks; ++i) {
            const auto& r = *crew.ranks()[i];
            if constexpr (requires { r.committed; r.cfg->max_slots; r.cfg->positions; }) {
                if (r.committed) {
                    // All slots plus one replacement, and a chat-major gather slab.
                    const auto* kv = producer::layer20(r.views);
                    if (!kv || !producer::compression(kv->ratio))
                        return detail::fail(err,"invalid layer 20 storage ratio");
                    const Bytes row = producer::snapshot_bytes(r.cfg->positions,kv->ratio);
                    if (Bytes(r.cfg->max_slots)+1 > (UINT64_MAX-448768ull*settings_.capacity-1024)/row)
                        return detail::fail(err, "committed slot budget overflow");
                    const Bytes peak = (Bytes(r.cfg->max_slots)+1)*row + 448768ull*settings_.capacity + 1024;
                    if (alloc[i].memory.other_peak > UINT64_MAX - peak)
                        return detail::fail(err, "committed HBM budget overflow");
                    alloc[i].memory.other_peak += peak;
                }
            }
        }
#endif
        backend_  = std::make_unique<Backend>(settings_);
        lowering_ = dspine2_bind_lowering(crew, Path(tpc_dir), states_, alloc, settings_, err);
        if (lowering_.owner == nullptr) return err.empty() ? detail::fail(err, "lowering bind failed") : false;
        for (unsigned i = 0; i < kRanks; ++i) alloc[i].memory.other_peak += lowering_.resident[i];
        core_ = Core::create(crew, *backend_, tpc_dir, states_, alloc, settings_, err);
        if (core_ == nullptr) return err.empty() ? detail::fail(err, "template port bind failed") : false;
        say(alloc[0]);
        return true;
    }

    sp::Session* session() noexcept override {
        return core_ != nullptr && core_->session().runner.bound() ? &core_->session() : nullptr;
    }
    Counters counters() const noexcept override { return core_ != nullptr ? core_->counters() : Counters{}; }
    unsigned capacity() const noexcept override { return settings_.capacity; }
    void     fallback(unsigned chats) noexcept override {
        if (core_ != nullptr) core_->fallback(chats);
    }

private:
    // Rank `i`'s payload uploaded and its arena allocated; its memory charged whole against the HBM the built-in
    // drafter freed (free_before 0: the card has no public free HBM gauge, and the sidecar must never grow a card).
    bool place_rank(unsigned i, Allocation& a, std::string& err) {
        const State& s     = states_[i];
        const Bytes  pack  = std::max<Bytes>(Bytes(s.header.data_bytes), Bytes(s.summary.aligned_bytes));
        const Bytes  arena = sp::Scratch::plan(settings_.capacity).bytes;
        if (!adapter::alloc_block(*devs_[i], pack, payload_[i], "payload", i, err)) return false;
        if (!adapter::upload_payload(*devs_[i], s, payload_[i].dev_va, err)) return false;
        if (!adapter::alloc_block(*devs_[i], arena, arena_[i], "arena", i, err)) return false;
        a.payload            = payload_[i].dev_va;
        a.arena              = arena_[i].dev_va;
        a.arena_bytes        = arena;
        a.memory.free_before = 0;
        a.memory.reclaimed   = s.hbm.replaced_aligned_bytes;
        a.memory.pack        = payload_[i].bytes;
        a.memory.other_peak  = other_peak<Backend>(settings_.capacity);
        a.memory.reserve     = 0;
        return true;
    }

    void say(const Allocation& a) const {
        const char* set = std::getenv(kMaxChatsSwitch);
        std::fprintf(stderr,
                     "[DSPINE2] port: %u chats a step (%s), arena %llu B, payload %llu B, lowering %llu B and "
                     "other_peak %llu B a rank\n",
                     settings_.capacity, set != nullptr && set[0] != '\0' ? kMaxChatsSwitch : "default 8",
                     static_cast<unsigned long long>(a.arena_bytes), static_cast<unsigned long long>(a.memory.pack),
                     static_cast<unsigned long long>(lowering_.resident[0]),
                     static_cast<unsigned long long>(a.memory.other_peak));
    }

    sp::Settings              settings_;
    std::array<State, kRanks> states_{};  // the stage runner points into these: they live as long as the port
    std::array<Dev*, kRanks>  devs_{};
    std::array<Block, kRanks> payload_{};
    std::array<Block, kRanks> arena_{};
    Lowering                  lowering_;  // outlives the backend and the template port (their chains borrow it)
    std::unique_ptr<Backend>  backend_;
    std::unique_ptr<Core>     core_;  // last: destroyed first, before the backend it holds
};

// The runner's bind. Null with `err` on any failure; nothing stays allocated then.
template <class Crew, class Backend = Dsv41DSpine2Backend, class Api = Gaudi>
[[nodiscard]] std::unique_ptr<Port> bind_dsv41_dspine2_port(Crew& crew, const PortAsk& ask, std::string& err) {
    static_assert(std::is_constructible_v<Backend, sp::Settings>, "[DSPINE2] the backend is built from sp::Settings");
    static_assert(StatesTargetFacts<Backend>,
                  "[DSPINE2] the backend must state static constexpr kMaskToken, kKvBlockRows and kCompressRatio");
    err.clear();
    const auto refuse = [&err](std::string why) {
        detail::fail(err, std::move(why));
        return std::unique_ptr<Port>{};
    };
    uint32_t chats = 0u;
    if (ask.states.size() != kRanks) return refuse("expected four checked rank states");
    for (const State& s : ask.states)
        if (!s.loaded) return refuse("rank " + std::to_string(s.rank) + " state was never checked");
    if (ask.vocab <= 0) return refuse("vocab " + std::to_string(ask.vocab));
    if (!port_chats(ask.capacity, std::getenv(kMaxChatsSwitch), chats, err)) return nullptr;
    try {
        auto port = std::make_unique<BoundPort<Crew, Backend, Api>>(ask, target_settings<Backend>(ask, chats));
        if (port->bind(crew, ask.tpc_dir, err)) return port;
    } catch (const std::exception& e) {
        detail::fail(err, e.what());
    }
    return nullptr;
}

}  // namespace banz::dsv41::dspine2
