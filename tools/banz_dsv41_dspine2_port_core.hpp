// SPDX-License-Identifier: Apache-2.0
// DSpine2-b8 TP4 port core (Astra 40A): the template PortCore<Crew, Backend, Api> that drives the stage runner's
// LaunchPort and TargetPort over one backend. The runner never names it; it holds the plain Port of
// banz_dsv41_dspine2_port.hpp (W41A adapter), which owns one PortCore. W47: the class is named PortCore here (no
// macro rename in the adapter), every header it needs is included here, and the unused seven argument free bind is
// gone (the adapter calls PortCore::create).
#pragma once

#if __has_include(<banz/core/drafts/dspine2_stage_runner.hpp>)
#include <banz/core/drafts/dspine2_stage_runner.hpp>
#else
#include "dspine2_stage_runner.hpp"
#endif

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1 && \
    __has_include(<banz/hw_direct_scal.hpp>) && __has_include(<banz/tpc_elf.hpp>)
#include <banz/hw_direct_scal.hpp>
#include <banz/tpc_elf.hpp>
#define BANZ_DSPINE2_HAS_GAUDI 1
#else
#define BANZ_DSPINE2_HAS_GAUDI 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace banz::dsv41::dspine2 {
namespace sp = ::banz::core::drafts::spine;
namespace dc = ::banz::core::drafts::direct_chain;
using State = sp::sc::DSpine2SidecarState;
using sp::Bytes;
using sp::Op;
using sp::Token;
using sp::Tokens;
using Path = std::filesystem::path;

struct Allocation {
    Bytes payload, arena, arena_bytes;
    sp::Memory memory;
};

struct Counters {
    std::uint64_t checks{}, drafts{}, accepted{};
    double card_ms{};
    std::uint64_t fallbacks{}, total_tpc_launches{}, total_core_calls{};
};

// The port owns only the executable slab. Charge the allocator's actual size,
// including padding. Without a count of the free memory only the bytes the
// built-in drafter gave back are proven, and this much of them must be left.
inline constexpr Bytes minimum_saving = 18'100'000;
inline Bytes net_saving(const State& s, const Allocation& a, Bytes code) noexcept {
    Bytes left = std::min(s.hbm.replaced_aligned_bytes, a.memory.reclaimed);
    for (Bytes n : {a.memory.pack, a.arena_bytes, code, a.memory.other_peak}) {
        if (n > left) return 0;
        left -= n;
    }
    return left;
}

// What must stay free of a card's memory by the crew's own count, the margin the matrix lowering keeps as well.
inline constexpr Bytes least_free_hbm = Bytes(4) << 30;

// The crew's count of the least free memory of its cards, read at its start: the built-in drafter is gone by then and
// nothing of this one is placed yet. Nothing where a crew keeps no count.
template<class Crew>
std::optional<Bytes> counted_free(Crew& crew) {
    if constexpr (requires { { crew.free_hbm_bytes() } -> std::convertible_to<Bytes>; }) return Bytes(crew.free_hbm_bytes());
    else return std::nullopt;
}
// The budget the drafter is held to. The bytes the built-in drafter gave back are a part of the counted ones. With a
// count the drafter may take more than it replaces, as long as the margin stays. Without one the old rule holds.
inline sp::Memory budget(sp::Memory m, std::optional<Bytes> free) noexcept {
    if (!free) return m;
    m.reclaimed = std::min(m.reclaimed, *free);
    m.free_before = *free - m.reclaimed;
    m.reserve = std::max(m.reserve, least_free_hbm);
    return m;
}
inline bool admits(const State& s, const Allocation& a, Bytes code, bool counted) noexcept {
    return a.memory.fits(a.arena_bytes + code) && (counted || net_saving(s, a, code) >= minimum_saving);
}
inline std::string budget_text(const State& s, const Allocation& a, Bytes code, bool counted) {
    const auto& m = a.memory;
    const auto n = [](Bytes b) { return std::to_string(b) + " B"; };
    return (counted ? "counted free " + n(m.free_before + m.reclaimed) : "given back " + n(m.reclaimed) + ", no free count") +
           ", payload " + n(m.pack) + ", arena " + n(a.arena_bytes) + ", other " + n(m.other_peak) + ", code " + n(code) +
           ", margin " + n(m.reserve) + ", net saving " + n(net_saving(s, a, code));
}

// One page can be a persistent directory. Clone only the pages reachable
// for writing by this transition, including the inherited compressor tail.
enum class Region : unsigned {
    kv_pages, partial_groups, global20, window37, window38, window39,
    index36, index32, tap21, tap37, tap38, tap39, final_hidden, history, metadata, count
};
inline constexpr unsigned regions = unsigned(Region::count);
template<class Page>
struct Root {
    std::uint64_t generation{};
    std::int64_t position{};
    std::array<std::array<std::shared_ptr<const Page>, regions>, 4> pages{};

    bool matches(const sp::Chat& x) const noexcept {
        if (generation != x.generation || position != x.position) return false;
        for (const auto& rank : pages)
            for (const auto& page : rank)
                if (!page) return false;
        return true;
    }
};
template<class Page>
using Writes = std::array<std::array<Page*, regions>, 4>;

// Keep SDK names out of the host instantiation. Same checked text, shape
// conversion, register order and launch path for the test device and Gaudi.
enum class Type { bf16, fp32, i32 };
#if BANZ_DSPINE2_HAS_GAUDI
struct Gaudi {
    using Block = ge::HbmAlloc;
    using Params = ge::TpcLaunchParams;
    static auto load(const Path& path, const std::string& symbol) {
        return ge::load_tpc_elf_text(path.string(), symbol, true);
    }
    static auto tensor(const sp::View& v, Type type) {
        auto dt = type == Type::i32 ? ge::kTpcDtInt32 :
                  type == Type::fp32 ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
        return ge::make_tpc_tensor_2d(v.address, dt, v.shape.width, v.shape.height);
    }
};
#else
struct Gaudi; // Host callers explicitly supply their device API.
#endif

namespace detail {
inline bool fail(std::string& err, std::string message) {
    err = "[DSPINE2] " + message;
    return false;
}

// Instantiate the backend for every Core graph, including all collective
// boundaries. Never send one rank through a TP collective at a time.
template<class F>
bool core_call(Op op, F&& invoke, std::string& err) {
#define BANZ_DSPINE2_GRAPH(name) case Op::name: return invoke.template operator()<Op::name>()
    switch (op) {
        BANZ_DSPINE2_GRAPH(gather);
        BANZ_DSPINE2_GRAPH(aux_mme);
        BANZ_DSPINE2_GRAPH(aux_reduce);
        BANZ_DSPINE2_GRAPH(context);
        BANZ_DSPINE2_GRAPH(fusion);
        BANZ_DSPINE2_GRAPH(expand);
        BANZ_DSPINE2_GRAPH(decode_window);
        BANZ_DSPINE2_GRAPH(swa_mme_gather);
        BANZ_DSPINE2_GRAPH(ring_update);
        BANZ_DSPINE2_GRAPH(mla);
        BANZ_DSPINE2_GRAPH(translate);
        BANZ_DSPINE2_GRAPH(prefix_top16);
        BANZ_DSPINE2_GRAPH(expectation);
        BANZ_DSPINE2_GRAPH(qkv);
        BANZ_DSPINE2_GRAPH(write_reduce);
        BANZ_DSPINE2_GRAPH(lift);
        BANZ_DSPINE2_GRAPH(moe);
        BANZ_DSPINE2_GRAPH(collapse);
        BANZ_DSPINE2_GRAPH(head_top1024);
        BANZ_DSPINE2_GRAPH(first);
        BANZ_DSPINE2_GRAPH(tail_hidden);
        BANZ_DSPINE2_GRAPH(predecessor);
        BANZ_DSPINE2_GRAPH(tail_reduce);
        BANZ_DSPINE2_GRAPH(rescore);
        default: return fail(err, "unknown Core operation");
    }
#undef BANZ_DSPINE2_GRAPH
}

struct Images {
    std::array<Bytes, std::size(sp::kernels)> offset{};
    std::vector<std::uint8_t> text;

    template<class Api>
    bool resolve(const Path& dir, std::string& err) {
        for (const auto& k : sp::kernels) {
            const std::string name(k.symbol);
            const Path file = dir / (name + ".o");
            std::error_code ec;
            if (!std::filesystem::is_regular_file(file, ec))
                return fail(err, "missing TPC ELF " + file.string());
            auto image = Api::load(file, name);
            if (!image || !image->raw_size || image->raw_size >= 65536 ||
                !image->has_metadata || image->special_function_used ||
                image->rodata_size || image->small_vlm ||
                image->text_bytes.size() != ((image->raw_size + 255u) & ~size_t(255)))
                return fail(err, "unsupported TPC ELF " + file.string());
            const auto start = text.size();
            offset[&k - sp::kernels] = start;
            text.resize(start + image->text_bytes.size());
            std::memcpy(text.data() + start, image->text_bytes.data(), text.size() - start);
        }
        return true;
    }
};
} // namespace detail

// Crew is the runner's ChatCrew<CrewModel>. Its ranks() owns session::Rank.
// The scheduler holds every participating slot lock until step returns.
template<class Crew, class Backend, class Api = Gaudi>
class PortCore final : public sp::LaunchPort, public sp::TargetPort {
    using Page = typename Backend::Page;
    using Slot = Root<Page>;
    using Rank = std::remove_reference_t<decltype(*std::declval<Crew&>().ranks()[0])>;
    using Device = std::remove_reference_t<decltype(std::declval<Rank&>().card.dev())>;
    using Clock = std::chrono::steady_clock;
    struct Candidate final : sp::Snapshot {
        PortCore* owner;
        Slot* live;
        sp::Chat chat;
        Slot state;
        unsigned depth{};
        bool writable{}, terminal{};
        mutable bool approved{};
        Candidate(PortCore* p, Slot* s, sp::Chat x) : owner(p), live(s), chat(x), state(*s) {}
    };

    Crew& crew;
    Backend& backend;
    sp::Settings settings;
    std::array<Rank*, 4> ranks{};
    std::array<typename Api::Block, 4> code{};
    std::array<Bytes, std::size(sp::kernels)> offsets{};
    Bytes code_bytes{};
    bool counted{};  // the crew counts its free memory
    bool pinned{}, pending{};
    Clock::time_point started{};
    sp::DSpine2StageRunner runner;
    sp::Session session_{runner, *this};
    Counters stats{};

    bool fence(std::string& err) {
        if (!pending) return true;
        if (!backend.fence(crew, err)) return false;
        pending = false;
        return true;
    }

    // The count is the crew's arithmetic, the allocator has the last word: what the drafter places later (committed rows,
    // gather slabs) must fit now, on top of all that is placed. `other_peak` holds the lowering too, so this asks for
    // more than is still to come.
    static bool room_later(Device& dev, Bytes bytes, unsigned rank, std::string& err) {
        if (bytes == 0) return true;
        std::string why;
        auto block = dev.alloc_hbm(bytes, &why);
        const bool fits = block.valid() && block.bytes >= bytes;
        if (block.valid()) dev.free_hbm(block);
        return fits || detail::fail(err, "no room for " + std::to_string(bytes) + " B of rows and slabs on rank " +
                                             std::to_string(rank) + (why.empty() ? "" : ": " + why));
    }

    bool install(const detail::Images& images, const std::array<State, 4>& states,
                 const std::array<Allocation, 4>& alloc, std::string& err) {
        for (unsigned i = 0; i < 4; ++i) {
            auto& dev = ranks[i]->card.dev();
            auto& block = code[i];
            block = dev.alloc_hbm(images.text.size(), &err);
            if (!block.valid() || !block.dev_va || (block.bytes) < images.text.size() || block.dev_va % 256 ||
                block.dev_va > UINT64_MAX - block.bytes)
                return detail::fail(err, "invalid TPC code allocation on rank " + std::to_string(i));
            code_bytes = std::max<Bytes>(code_bytes, block.bytes);
            const auto& a = alloc[i];
            const auto overlaps = [&](Bytes base, Bytes size) {
                return block.dev_va < base + size && base < block.dev_va + block.bytes;
            };
            if (overlaps(a.payload, a.memory.pack) || overlaps(a.arena, a.arena_bytes))
                return detail::fail(err, "TPC code overlaps payload or arena on rank " + std::to_string(i));
            if (!admits(states[i], a, block.bytes, counted))
                return detail::fail(err, "allocator padding exceeds HBM budget on rank " + std::to_string(i) + ": " +
                                             budget_text(states[i], a, block.bytes, counted));
            if (!room_later(dev, a.memory.other_peak, i, err)) return false;
            for (size_t off = 0; off < images.text.size();) {
                auto n = std::min<size_t>(dev.scratch_bytes(), images.text.size() - off);
                std::memcpy(dev.scratch_host_ptr(), images.text.data() + off, n);
                if (!dev.memcpy_h2d(block.dev_va + off, dev.scratch_dev_va(), n, nullptr, &err))
                    return false;
                off += n;
            }
        }
        return true;
    }

    bool bind(const Path& dir, const std::array<State, 4>& states,
              std::array<Allocation, 4> alloc, std::string& err) {
        detail::Images images;
        if (!images.template resolve<Api>(dir, err)) return false;
        offsets = images.offset;
        code_bytes = images.text.size();
        if (crew.ranks().size() != 4) return detail::fail(err, "expected four ranks");
        std::array<sp::Rank, 4> loaded{};
        const auto plan = sp::Scratch::plan(settings.capacity);
        const auto free = counted_free(crew);
        counted = free.has_value();
        for (unsigned i = 0; i < 4; ++i) {
            const auto& r = crew.ranks()[i];
            if (!r || r->rank != i || r->mtp)
                return detail::fail(err, "wrong rank order or built-in draft still resident");
            ranks[i] = &*r;
            auto& dev = r->card.dev();
            if (!dev.is_open() || !dev.scratch_bytes() || !dev.scratch_host_ptr() || !dev.scratch_dev_va())
                return detail::fail(err, "device or DMA staging unavailable on rank " + std::to_string(i));
            for (unsigned j = 0; j < i; ++j)
                if (ranks[j]->card.dev().module_id() == dev.module_id())
                    return detail::fail(err, "duplicate TP device");
            auto& a = alloc[i];
            a.memory = budget(a.memory, free);
            if (a.arena_bytes != plan.bytes)
                return detail::fail(err, "expected exact capacity arena on rank " + std::to_string(i));
            const auto figures = "rank " + std::to_string(i) + " hbm: " + budget_text(states[i], a, code_bytes, counted);
            if (!admits(states[i], a, code_bytes, counted)) return detail::fail(err, figures + ": does not fit");
            std::fprintf(stderr, "[DSPINE2] %s\n", figures.c_str());
            loaded[i] = sp::Rank::loaded(states[i], a.payload, a.arena, a.arena_bytes, a.memory);
        }
        return runner.bind(loaded, settings, *this, err) && install(images, states, alloc, err);
    }

    PortCore(Crew& c, Backend& b, sp::Settings s) : crew(c), backend(b), settings(s) {}
public:
    PortCore(const PortCore&) = delete;
    PortCore& operator=(const PortCore&) = delete;
    ~PortCore() override {
        release();
        for (unsigned i = 0; i < 4; ++i)
            if (code[i].valid()) ranks[i]->card.dev().free_hbm(code[i]);
    }
    static std::unique_ptr<PortCore> create(Crew& c, Backend& b, const Path& dir,
                                           const std::array<State, 4>& states,
                                           const std::array<Allocation, 4>& alloc,
                                           sp::Settings s, std::string& err) {
        err.clear();
        try {
            auto out = std::unique_ptr<PortCore>(new PortCore(c, b, s));
            if (out->bind(dir, states, alloc, err)) return out;
            if (err.empty()) detail::fail(err, "backend bind failed");
        } catch (const std::exception& e) {
            detail::fail(err, e.what());
        }
        return {};
    }
    sp::Session& session() noexcept { return session_; }
    const Counters& counters() const noexcept { return stats; }
    void fallback(unsigned chats) noexcept { stats.fallbacks += chats; }
    Bytes additional_bytes() const noexcept override { return code_bytes; }

    bool prepare(const sp::Quad& q, std::string& err) override {
        const auto* k = q.front().kernel();
        for (unsigned i = 0; i < 4; ++i) {
            const auto& a = q[i];
            if (a.rank != i || a.op != q[0].op || a.chats != q[0].chats ||
                a.stage != q[0].stage || a.hop != q[0].hop || a.slot != q[0].slot)
                return detail::fail(err, "inconsistent TP dispatch");
            if (k && (a.inputs.size() + 1 != k->arity || a.outputs.size() != 1 ||
                      a.params.magic != k->tag || a.params.rows != int(a.outputs[0].shape.height)))
                return detail::fail(err, "invalid scalar or tensor ABI");
        }
        if (k) return true;
        return detail::core_call(q[0].op, [&]<Op op> {
            return backend.template prepare<op>(crew, q, err);
        }, err);
    }

    bool pin(std::span<const sp::Chat> chats, Token mask, sp::BatchViews& out, std::string& err) override {
        if (pinned || chats.empty() || chats.size() > settings.capacity)
            return detail::fail(err, "invalid pin");
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if constexpr (requires { backend.pin_linear(crew, chats, mask, out, err); }) {
            started = Clock::now();
            pinned = true;  // the runner's lease drains partial pins too
            return backend.pin_linear(crew, chats, mask, out, err);
        }
#endif

        std::array<const Slot*, 16> roots{};
        for (size_t i = 0; i < chats.size(); ++i) {
            roots[i] = backend.live(crew, chats[i].slot);
            if (!roots[i] || !roots[i]->matches(chats[i]) ||
                std::find(roots.begin(), roots.begin() + i, roots[i]) != roots.begin() + i)
                return detail::fail(err, "stale, aliased or incomplete target slot");
        }
        started = Clock::now();
        pinned = true;
        return backend.pin(crew, chats, std::span<const Slot* const>(roots.data(), chats.size()), mask, out, err);
    }

    bool launch(const sp::Quad& q, const sp::BatchViews& views, std::string& err) override {
        if (!pinned) return detail::fail(err, "launch without pin");
        const auto* k = q[0].kernel();
        if (!k) {
            pending = true;
            if (!detail::core_call(q[0].op, [&]<Op op> {
                    return backend.template run<op>(crew, q, views, err);
                }, err)) return false;
            ++stats.total_core_calls;
            return true;
        }
        if (!fence(err)) return false;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (!crew.dspine2_cards([&](unsigned i, std::string& err) {
            const auto& a = q[i];
            if (a.rank != i) return detail::fail(err, "TPC dispatch on wrong rank");
#else
        for (const auto& a : q) {
#endif
            typename Api::Params p{};
            p.kernel_text_hbm_va = code[a.rank].dev_va + offsets[k - sp::kernels];
            p.grid_size[0] = 24;
            p.box_size[0] = 1;
            p.srfs = {unsigned(a.params.magic), unsigned(a.params.mode),
                      unsigned(a.params.rows), unsigned(a.params.arg)};
            auto add = [&](const sp::View& v) {
                Type type = a.op == Op::sparse_union ? Type::i32 :
                            v.shape.element_bytes == 4 ? Type::fp32 : Type::bf16;
                p.tensors.push_back(Api::tensor(v, type));
            };
            for (const auto& v : a.inputs) add(v);
            add(a.outputs.front());
            if (!ranks[a.rank]->card.dev().launch_tpc_sync(p, nullptr, &err)) return false;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
            return true;
        },err)) return false;
#else
        }
#endif
        ++stats.total_tpc_launches;
        return true;
    }

    bool collect(const std::array<sp::View, 4>& src, std::span<Tokens> out, std::string& err) override {
        if (!fence(err)) return false;
        std::array<Tokens, 16> buf{};
        if (!pinned || out.empty() || out.size() > buf.size()) return detail::fail(err, "invalid collect");
        for (unsigned i = 0; i < 4; ++i) {
            auto rows = std::span(buf).first(out.size());
            for (auto& row : rows) row.fill(-1);
            if (src[i].name != "tokens" || src[i].shape.width != 8 ||
                src[i].shape.height != out.size() || src[i].shape.element_bytes != sizeof(Token))
                return detail::fail(err, "invalid draft readback shape");
            // Same synchronous DMA helper used by session::finite_finder_hook.
            using Cache = std::remove_cvref_t<decltype(ranks[i]->compact_moe)>;
            if (!Cache::copy_d2h(ranks[i]->card.dev(), src[i].address, rows.data(),
                                 rows.size_bytes(), &err)) return false;
            if (i == 0) std::copy(rows.begin(), rows.end(), out.begin());
            else if (!std::equal(rows.begin(), rows.end(), out.begin()))
                return detail::fail(err, "TP draft disagreement");
        }
        return true;
    }

    void release() noexcept override {
        if (!pinned) return;
        backend.release(crew); // Drain even on partial pin or failed enqueue.
        pending = pinned = false;
        stats.card_ms += std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    }

    sp::Handle snapshot(const sp::Chat& x, std::string& err) override {
        auto* live = backend.live(crew, x.slot);
        if (!live || !live->matches(x)) {
            detail::fail(err, "target changed after pin");
            return {};
        }
        return std::make_unique<Candidate>(this, live, x);
    }

    sp::Handle fork(const sp::Snapshot& parent, std::string& err) override {
        const auto& p = static_cast<const Candidate&>(parent);
        if (p.owner != this || p.depth >= 9 || p.terminal || p.writable || p.approved) {
            detail::fail(err, "invalid chain parent");
            return {};
        }
        auto child = std::make_unique<Candidate>(p); // Only immutable references shared.
        child->writable = true;
        return child;
    }

    bool append_direct(sp::Snapshot& snap, dc::Row row, Token& next,
                       std::vector<float>* logits, std::string& err) override {
        auto& c = static_cast<Candidate&>(snap);
        const auto pos = unsigned(row.position);
        if (c.owner != this || !c.writable || row.node != c.depth || !sp::sv::row_in_chain(row) ||
            row.position != c.state.position || row.token < 0 || row.token >= settings.vocab ||
            (!row.node && row.token != c.chat.anchor) || row.terminal != (row.token == settings.eos) ||
            row.block_begin != pos - pos % settings.block_rows ||
            row.group_begin != pos - pos % settings.compression ||
            row.closes_group != (pos % settings.compression == settings.compression - 1))
            return detail::fail(err, "invalid direct chain row");

        // Never give the target a writable reference to a parent descriptor.
        // Keep the complete parent alive until all private DMA has drained.
        Slot child = c.state;
        Writes<Page> dst{};
        struct Drain {
            Backend& backend;
            Crew& crew;
            bool armed = true;
            ~Drain() { if (armed) backend.drain(crew); }
        } drain{backend, crew};
        for (unsigned i = 0; i < 4; ++i) {
            for (unsigned j = 0; j < regions; ++j) {
                std::unique_ptr<Page> page = backend.clone(*ranks[i], Region(j),
                                                          *c.state.pages[i][j], row, err);
                if (!page) return detail::fail(err, "private page clone failed: " + err);
                dst[i][j] = page.get();
                child.pages[i][j] = std::move(page);
            }
        }
        next = -1;
        if (!backend.append(crew, c.chat.slot, dst, row, next, logits, err) ||
            !backend.fence(crew, err)) return false;
        drain.armed = false;
        ++child.position;
        c.state = std::move(child);
        c.writable = false;
        c.terminal = row.terminal;
        ++c.depth;
        return true;
    }

    bool ready(const sp::Snapshot& snap, const dc::Result& path, std::string& err) override {
        const auto& c = static_cast<const Candidate&>(snap);
        if (c.owner != this || c.writable || c.approved || !c.depth || path.count != c.depth ||
            !c.live->matches(c.chat) || c.state.position != std::int64_t(c.chat.position) + c.depth ||
            (c.terminal ? !path.stopped || path.bonus != -1 :
             path.bonus < 0 || path.bonus >= settings.vocab || path.stopped != (path.bonus == settings.eos)))
            return detail::fail(err, "invalid or stale target winner");
        for (unsigned j = 0; j < path.count; ++j)
            if (path.kept[j] != j) return detail::fail(err, "non-contiguous winner");
        for (unsigned i = 0; i < 4; ++i)
            if (!backend.vote(*ranks[i], c.chat, c.state, path, err)) return false;
        c.approved = true;
        return true;
    }

    // StageRunner calls this once, after every ready vote, under all slot locks.
    // Retired roots stay in the handles until the last swap has completed.
    void publish(std::span<const sp::Chat> chats, std::span<sp::Handle> winners) noexcept override {
        static_assert(std::is_nothrow_swappable_v<Slot>);
        if (chats.size() != winners.size()) std::terminate();
        for (size_t i = 0; i < chats.size(); ++i) {
            const auto& c = static_cast<const Candidate&>(*winners[i]);
            if (c.owner != this || !c.approved || c.chat.slot != chats[i].slot ||
                !c.live->matches(chats[i])) std::terminate();
        }
        for (auto& winner : winners) {
            auto& c = static_cast<Candidate&>(*winner);
            std::swap(*c.live, c.state);
            c.approved = false;
            ++stats.checks;
            stats.drafts += 8;
            stats.accepted += c.depth - 1;
        }
    }

    // Direct chain rolls back implicitly via unique_ptr on all abort paths.
    static void rollback(sp::Handle& candidate) noexcept { candidate.reset(); }
};
} // namespace banz::dsv41::dspine2
