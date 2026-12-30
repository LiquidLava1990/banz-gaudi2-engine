// SPDX-License-Identifier: Apache-2.0
#pragma once

// W47: the core directly, never the adapter (banz_dsv41_dspine2_port.hpp includes this file, target and compile).
#include "banz_dsv41_dspine2_port_core.hpp"
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz_dsv41_dspine2_producer.hpp"
#include "banz_dsv41_dspine2_read.hpp"
#endif

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace banz::dsv41::dspine2 {

// The lowering's hold on the crew for the port's lifetime (the integration seam every
// banz_dsv41_dspine2_compile.hpp revision provides, Wave 45B included):
//   kLoweringElfs                        a range of const char*: the objects (no .o) the lowering loads from --tpc-dir
//   dspine2_bind_lowering(crew, dir, states, alloc, settings, err) -> Lowering
// `owner` keeps the lowering's code and tables alive (null with `err` on failure); `resident` is the HBM it holds on
// each rank, charged against the bytes the built-in drafter freed before the template port binds.
struct Lowering {
    std::shared_ptr<void>   owner;
    std::array<Bytes, 4>    resident{};
};

// One backend per serialized TP group. The five unqualified calls below are
// required model integration points, found by ADL. See MISSING_ENGINE_HOOKS.md.
// There is deliberately no default implementation for an unbound engine.
//   dspine2_compile                   banz_dsv41_dspine2_compile.hpp (ADL through Lane)
//   dspine2_live, dspine2_private_step banz_dsv41_dspine2_target.hpp (ADL through ChatCrew: banz::core::session)
//   dspine2_resolve, dspine2_write_set banz_dsv41_dspine2_target.hpp (ADL through Rank: banz::dsv41::session)
class Dsv41DSpine2Backend final {
public:
    // Model constants w41_port_adapter.hpp reads from the backend: the mask
    // token of a draft block, rows of one KV page, and the KV compress ratio.
    static constexpr std::uint32_t kMaskToken = 128799u;
    static constexpr std::uint32_t kKvBlockRows = 128u;
    static constexpr std::uint32_t kCompressRatio = 2u;

    // A node describes a device allocation or an owned slice of one. Edges
    // are offsets of 64-bit child VAs in this directory, never host pointers.
    struct Node {
        Bytes va{}, bytes{};
        std::shared_ptr<void> owner;
        std::map<Bytes, std::shared_ptr<const Node>> children;
    };
    struct Edit {
        std::map<Bytes, Edit> children; // union of paths that may be written
        // Template for a previously unmapped child, e.g. the first row of
        // a fresh block. Never substitute a template for inherited state.
        std::shared_ptr<const Node> initial;
    };
    struct Page {
        std::shared_ptr<const Node> tree;
        unsigned rank{}, slot{};
        Region region{};
        std::uint64_t generation{};
        std::int64_t position{};
    private:
        friend class Dsv41DSpine2Backend;
        const Dsv41DSpine2Backend* writer{};
        dc::Row row{};
        Token prediction{-1};
        bool done{};
    };
    using Slot = Root<Page>;
    using Roots = std::span<const Slot* const>;
    using Chats = std::span<const sp::Chat>;
    using Destinations = std::array<std::array<Bytes, regions>, 4>;
    using Predictions = std::array<Token, 4>;

    // A boundary binds dynamic inputs or performs a TP collective as a gang.
    // Each local chain is independent of peer progress. Its weights stay in
    // the pack. Only the compiled descriptors survive prepare().
    using Boundary = std::function<bool(const sp::Quad&, const sp::BatchViews&,
                                        Chats, Token, std::string&)>;
    template<class Chain, class Spec, class Options>
    struct Program {
        using Descriptor = Chain;
        struct Recipe {
            std::vector<Spec> ops;
            Options options{};
        };
        using Local = std::array<Recipe, 4>;
        std::vector<std::variant<Local, Boundary>> steps;
    };
    template<class Rank>
    struct Lane {
        Rank& rank;
        decltype(std::declval<Rank&>().card.dev()) device;
        decltype((std::declval<Rank&>().driver)) driver;
        decltype((std::declval<Rank&>().mtp_compact_moe)) experts;
        decltype(*std::declval<Rank&>().reduce) reduce;
    };

    struct Frozen {
        Bytes embed{}, head{}, limits{}, phase{};
        std::array<Bytes, regions> address{};
        // Install ownership before any operation which can partially fail.
        std::shared_ptr<void> lease;
        sp::TargetViews views() const {
            auto at = [&](Region r) { return address[unsigned(r)]; };
            return {embed, head, at(Region::global20), at(Region::kv_pages), at(Region::final_hidden),
                    {at(Region::tap21), at(Region::tap37), at(Region::tap38), at(Region::tap39)},
                    {at(Region::window37), at(Region::window38), at(Region::window39)},
                    {at(Region::index36), at(Region::index32)}, limits, phase, at(Region::history)};
        }
    };

    explicit Dsv41DSpine2Backend(sp::Settings settings) : cfg(settings) {}
    Dsv41DSpine2Backend(const Dsv41DSpine2Backend&) = delete;
    Dsv41DSpine2Backend& operator=(const Dsv41DSpine2Backend&) = delete;

private:
    using Key = std::tuple<unsigned, Op, int, int, int>;
    struct Prepared {
        const sp::Quad* dispatch;
        Boundary execute;
    };
    sp::Settings cfg;
    std::map<Key, Prepared> plans;
    const void* group{};
    std::array<const void*, 4> members{};
    std::array<Frozen, 4> frozen{};
    Chats batch{};
    Token mask_id{-1};
    bool pinned{}, failed{};
    std::uint64_t lost_lists{};

    static Key key(const sp::Call& c) { return {c.chats, c.op, c.stage, c.hop, c.slot}; }
    static bool same_row(const dc::Row& a, const dc::Row& b) {
        return a.node == b.node && a.token == b.token && a.mask == b.mask &&
               a.position == b.position && a.block_begin == b.block_begin &&
               a.group_begin == b.group_begin && a.closes_group == b.closes_group &&
               a.terminal == b.terminal;
    }
    static bool complete(const Page& p, unsigned i, unsigned j, unsigned slot,
                         std::uint64_t gen, std::int64_t pos) {
        return p.rank == i && p.region == Region(j) && p.slot == slot &&
               p.generation == gen && p.position == pos && p.tree && p.tree->owner &&
               p.tree->va && p.tree->bytes && p.tree->va <= UINT64_MAX - p.tree->bytes;
    }
    template<class Crew>
    bool check(Crew& crew, std::string& err) {
        if (failed || (group && group != &crew) || crew.ranks().size() != 4)
            return detail::fail(err, "unavailable TP4 group");
        for (unsigned i = 0; i < 4; ++i) {
            auto& r = crew.ranks()[i];
            if (!r || r->rank != i || !r->reduce || r->reduce != crew.ranks()[0]->reduce ||
                (group && members[i] != &*r) || !r->card.dev().is_open() || r->card.dev().poisoned())
                return detail::fail(err, "unavailable device or reducer on rank " + std::to_string(i));
            members[i] = &*r;
        }
        group = &crew;
        return true;
    }

    template<class Rank>
    static Lane<Rank> lane(Rank& r) {
        return {r, r.card.dev(), r.driver, r.mtp_compact_moe, *r.reduce};
    }

    // DirectScalCard exposes synchronous PDMA but no public HBM-to-HBM copy.
    // Copy inherited bytes through pinned scratch, then rebase edited links.
    template<class Dev>
    struct Storage {
        Dev& dev;
        decltype(dev.alloc_hbm(Bytes{}, nullptr)) block;
        Storage(Dev& d, Bytes n, std::string& err) : dev(d), block(d.alloc_hbm(n, &err)) {}
        ~Storage() {
            // A timed out device owns its outstanding allocations until close.
            if (block.valid() && dev.is_open() && !dev.poisoned()) dev.free_hbm(block);
        }
    };
    template<class Dev, class Chain>
    struct PreparedChain {
        Dev& dev;
        Chain chain{};
        explicit PreparedChain(Dev& d) : dev(d) {}
        ~PreparedChain() {
            if (dev.is_open() && !dev.poisoned()) dev.free_prepared_chain(chain);
        }
    };
    template<class Dev>
    static std::shared_ptr<const Node> duplicate(Dev& dev, const Node& src, const Edit& edit,
                                                 std::string& err) {
        if (!src.owner || !src.bytes || !src.va || src.va > UINT64_MAX - src.bytes ||
            !dev.scratch_bytes() || !dev.scratch_dev_va() || !dev.scratch_host_ptr()) {
            detail::fail(err, "invalid inherited page or DMA scratch");
            return {};
        }
        auto mem = std::make_shared<Storage<Dev>>(dev, src.bytes, err);
        auto& b = mem->block;
        if (!b.valid() || (b.bytes) < src.bytes || b.dev_va > UINT64_MAX - b.bytes ||
            (b.dev_va < src.va + src.bytes && src.va < b.dev_va + b.bytes)) {
            if (err.empty()) detail::fail(err, "invalid private allocation");
            return {};
        }
        auto dst = std::make_shared<Node>(Node{b.dev_va, src.bytes, mem, src.children});
        const auto scratch = dev.scratch_dev_va();
        for (Bytes off = 0; off < src.bytes;) {
            auto n = std::min<Bytes>(src.bytes - off, dev.scratch_bytes());
            if (!dev.memcpy_d2h(scratch, src.va + off, n, nullptr, &err) ||
                !dev.memcpy_h2d(dst->va + off, scratch, n, nullptr, &err)) return {};
            off += n;
        }
        for (const auto& [offset, change] : edit.children) {
            auto it = src.children.find(offset);
            bool fresh = it == src.children.end();
            if (fresh != bool(change.initial) || (!fresh && !it->second) || offset % sizeof(Bytes) ||
                offset > src.bytes || src.bytes - offset < sizeof(Bytes) || dev.scratch_bytes() < sizeof(Bytes)) {
                detail::fail(err, "invalid private directory path");
                return {};
            }
            if (!dev.memcpy_d2h(scratch, src.va + offset, sizeof(Bytes), nullptr, &err)) return {};
            Bytes link{};
            std::memcpy(&link, dev.scratch_host_ptr(), sizeof(Bytes));
            if (link != (fresh ? 0 : it->second->va)) {
                detail::fail(err, "stale inherited directory link");
                return {};
            }
            auto child = duplicate(dev, fresh ? *change.initial : *it->second, change, err);
            if (!child) return {};
            std::memcpy(dev.scratch_host_ptr(), &child->va, sizeof(Bytes));
            if (!dev.memcpy_h2d(dst->va + offset, scratch, sizeof(Bytes), nullptr, &err)) return {};
            dst->children[offset] = std::move(child);
        }
        return dst;
    }

public:
    template<Op op, class Crew>
    bool prepare(Crew& crew, const sp::Quad& q, std::string& err) {
        if (!check(crew, err)) return false;
        if (pinned || !q[0].chats || q[0].chats > cfg.capacity || q[0].kernel())
            return detail::fail(err, "invalid Core prepare");
        for (unsigned i = 0; i < 4; ++i) {
            const auto& c = q[i];
            if (c.rank != i || c.op != op || key(c) != key(q[0]) || c.outputs.empty())
                return detail::fail(err, "inconsistent Core dispatch");
            Bytes base = 0;
            for (const auto& v : c.inputs) {
                if (!v.address) return detail::fail(err, "null Core operand");
                if (const auto* t = v.weight) {
                    if (v.name != t->name || v.address <= t->offset ||
                        v.address > UINT64_MAX - t->nbytes || (v.address % 256) ||
                        (base && base != v.address - t->offset))
                        return detail::fail(err, "inconsistent borrowed payload");
                    base = v.address - t->offset;
                }
            }
            for (const auto& v : c.outputs)
                if (!v.address || v.weight) return detail::fail(err, "invalid Core destination");
        }
        auto&& ranks = crew.ranks();
        const std::array lanes{lane(*ranks[0]), lane(*ranks[1]), lane(*ranks[2]), lane(*ranks[3])};
        auto id = key(q[0]);
        plans.erase(id);
        auto program = dspine2_compile(crew, lanes, q, err);
        if (program.steps.empty()) return err.empty() ? detail::fail(err, "Core graph unavailable") : false;
        using Device = std::remove_reference_t<decltype(lanes[0].device)>;
        using Kept = PreparedChain<Device, typename decltype(program)::Descriptor>;
        using Local = std::array<std::shared_ptr<Kept>, 4>;
        std::vector<std::variant<Local, Boundary>> steps;
        for (auto& step : program.steps) {
            if (auto* bind = std::get_if<Boundary>(&step)) {
                if (!*bind) return detail::fail(err, "empty TP boundary");
                steps.emplace_back(std::move(*bind));
            } else {
                Local local{};
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
                if (!crew.dspine2_cards([&](unsigned i, std::string& err) {
#else
                for (unsigned i = 0; i < 4; ++i) {
#endif
                    const auto& recipe = std::get<0>(step)[i];
                    auto& dev = lanes[i].device;
                    if (recipe.ops.empty()) return detail::fail(err, "missing local chain");
                    auto kept = std::make_shared<Kept>(dev);
                    if (!dev.prepare_chain(recipe.ops, kept->chain, recipe.options, &err)) return false;
                    if (!kept->chain.valid()) return detail::fail(err, "invalid prepared rank chain");
                    local[i] = std::move(kept);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
                    return true;
                },err)) return false;
#else
                }
#endif
                steps.emplace_back(std::move(local));
            }
        }
        Boundary execute = [this, &crew, steps = std::move(steps)](
                const sp::Quad& dispatch, const sp::BatchViews& views, Chats chats,
                Token mask, std::string& why) {
            for (const auto& step : steps) {
                if (auto* bind = std::get_if<Boundary>(&step)) {
                    if (!fence(crew, why) || !(*bind)(dispatch, views, chats, mask, why)) return false;
                    continue;
                }
                const auto& local = std::get<0>(step);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
                if (!crew.dspine2_cards([&](unsigned i, std::string& why) {
                    auto& dev = crew.ranks()[i]->card.dev();
                    return dev.wait_chain(&why) && dev.launch_chain_sync(local[i]->chain,nullptr,&why);
                },why)) return false;
#else
                for (unsigned i = 0; i < 4; ++i) {
                    auto& dev = crew.ranks()[i]->card.dev();
                    const auto& chain = local[i]->chain;
                    if (chain.in_chain_sob_reset && dev.has_async_chain()) {
                        if (!dev.launch_chain_async(chain, &why)) return false;
                    } else if (!dev.wait_chain(&why) || !dev.launch_chain_sync(chain, nullptr, &why)) {
                        return false;
                    }
                }
#endif
            }
            return true;
        };
        plans.emplace(id, Prepared{&q, std::move(execute)});
        return true;
    }

    template<Op op, class Crew>
    bool run(Crew& crew, const sp::Quad& q, const sp::BatchViews& views, std::string& err) {
        auto it = plans.find(key(q[0]));
        if (!pinned || failed || &crew != group || q[0].op != op || batch.size() != q[0].chats ||
            it == plans.end() || it->second.dispatch != &q)
            return detail::fail(err, "unprepared or unpinned Core dispatch");
        return it->second.execute(q, views, batch, mask_id, err);
    }


#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // Index lists of a cut prompt launch are complete on one rank only (see producer::settle_list). Every rank reads
    // back its lists, the coordinator settles them, and every rank stores the same result before the drafter runs.
    template<class Crew>
    bool settle_lists(Crew& crew, const sp::BatchViews& views, size_t chats, std::string& err) {
        namespace pr = producer;
        const Bytes size = chats * sizeof(pr::IndexList);
        std::array<std::array<std::vector<pr::IndexList>, 2>, 4> held;
        if (!crew.dspine2_cards([&](unsigned i, std::string& why) {
            for (unsigned j = 0; j < 2; ++j) {
                held[i][j].resize(chats);
                if (!crew.ranks()[i]->committed_device.read(views[i].indices[j], held[i][j].data(), size, why))
                    return false;
            }
            return true;
        }, err)) return false;
        std::array<bool, 2> changed{};
        for (unsigned j = 0; j < 2; ++j)
            for (size_t k = 0; k < chats; ++k) {
                pr::IndexList settled{};
                pr::Settled how{};
                if (!pr::settle_list({std::span<const int32_t, 512>(held[0][j][k]), std::span<const int32_t, 512>(held[1][j][k]),
                                      std::span<const int32_t, 512>(held[2][j][k]), std::span<const int32_t, 512>(held[3][j][k])},
                                     settled, how, err)) return false;
                if (how == pr::Settled::untouched) continue;
                changed[j] = true;
                if (how == pr::Settled::lost && lost_lists++ % 64 == 0)
                    std::fprintf(stderr, "[WARN] DSpine2: no agreed index list for chat %zu (%llu dropped so far)\n",
                                 k, static_cast<unsigned long long>(lost_lists));
                for (auto& rank : held) rank[j][k] = settled;
            }
        if (!changed[0] && !changed[1]) return true;
        return crew.dspine2_cards([&](unsigned i, std::string& why) {
            for (unsigned j = 0; j < 2; ++j)
                if (changed[j] && !crew.ranks()[i]->committed_device.write(views[i].indices[j], held[i][j].data(), size, why))
                    return false;
            return true;
        }, err);
    }
    // Lists dropped because the ranks held different candidates; each one costs a round its long range context.
    std::uint64_t dropped_lists() const noexcept { return lost_lists; }

    template<class Crew>
    bool pin_linear(Crew& crew, Chats chats, Token mask, sp::BatchViews& out, std::string& err) {
        if (!check(crew, err)) return false;
        if (pinned || chats.empty() || chats.size() > cfg.capacity || mask != cfg.mask)
            return detail::fail(err, "invalid linear lease");
        pinned = true;
        sp::BatchViews pending{};
        // The coordinator holds the group guard across this barrier. The
        // four rank threads touch only their own slab and DMA scratch.
        auto* owner = crew.ranks()[0]->dspine2_target.group;
        if (!owner || !owner->locked()) return detail::fail(err,"linear pin outside group guard");
        if (!crew.dspine2_cards([&](unsigned i, std::string& why) {
            const auto& r = *crew.ranks()[i];
            return r.dspine2_target.group == owner &&
                   resolve_linear(r,chats,pending[i],frozen[i].lease,why);
        },err)) return false;
        if (producer::lists_may_be_cut() && !settle_lists(crew,pending,chats.size(),err)) return false;
        batch = chats;
        mask_id = mask;
        out = pending;
        return true;
    }
#endif
    template<class Crew>
    Slot* live(Crew& crew, unsigned slot) {
        if (!group) {
            std::string why;
            if (!check(crew, why)) return nullptr;
        }
        if (failed || group != &crew) return nullptr;
        return dspine2_live(crew, slot);
    }

    template<class Crew>
    bool pin(Crew& crew, Chats chats, Roots roots, Token mask, sp::BatchViews& out, std::string& err) {
        if (!check(crew, err)) return false;
        if (pinned || chats.empty() || chats.size() > cfg.capacity || roots.size() != chats.size() ||
            mask != cfg.mask) return detail::fail(err, "invalid target lease");
        for (size_t k = 0; k < chats.size(); ++k) {
            const auto& x = chats[k];
            if (!roots[k] || roots[k] != live(crew, x.slot) || !roots[k]->matches(x))
                return detail::fail(err, "stale target root");
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned j = 0; j < regions; ++j)
                    if (!complete(*roots[k]->pages[i][j], i, j, x.slot, x.generation, x.position))
                        return detail::fail(err, "invalid target region");
        }
        pinned = true;
        sp::BatchViews pending{};
        for (unsigned i = 0; i < 4; ++i) {
            if (!dspine2_resolve(*crew.ranks()[i], chats, roots, frozen[i], err)) return false;
            pending[i] = frozen[i].views();
            if (!pending[i].complete()) return detail::fail(err, "incomplete target views");
        }
        batch = chats;
        mask_id = mask;
        out = pending;
        return true;
    }

    template<class Rank>
    std::unique_ptr<Page> clone(Rank& r, Region region, const Page& parent,
                                dc::Row row, std::string& err) {
        if (pinned || failed || r.rank >= 4 || members[r.rank] != &r || unsigned(region) >= regions ||
            !sp::sv::row_in_chain(row) || !complete(parent, r.rank, unsigned(region), parent.slot,
                                                   parent.generation, row.position)) {
            detail::fail(err, "incorrect private page source");
            return {};
        }
        Edit edit;
        if (!dspine2_write_set(r, region, parent, row, edit, err)) return {};
        auto tree = duplicate(r.card.dev(), *parent.tree, edit, err);
        if (!tree) return {};
        auto dst = std::make_unique<Page>(parent);
        dst->tree = std::move(tree);
        dst->writer = this;
        dst->row = row;
        dst->done = false;
        dst->prediction = -1;
        return dst;
    }

    template<class Crew>
    bool append(Crew& crew, unsigned slot, const Writes<Page>& writes, dc::Row row,
                Token& next, std::vector<float>* logits, std::string& err) {
        next = -1;
        const auto* root = live(crew, slot);
        if (pinned || !root || !sp::sv::row_in_chain(row) || row.node >= sp::Geometry::verify ||
            root->position != std::int64_t(row.position) - row.node || row.token < 0 ||
            row.token >= cfg.vocab || row.terminal != (row.token == cfg.eos))
            return detail::fail(err, "invalid private target transition");
        Destinations va{};
        for (unsigned i = 0; i < 4; ++i) {
            for (unsigned j = 0; j < regions; ++j) {
                const auto* p = writes[i][j];
                if (!p || p->writer != this || p->done || !same_row(p->row, row) ||
                    !complete(*p, i, j, slot, root->generation, row.position) ||
                    p == root->pages[i][j].get() || !root->pages[i][j] ||
                    p->tree->va == root->pages[i][j]->tree->va)
                    return detail::fail(err, "non-private target destination");
                va[i][j] = p->tree->va;
            }
        }
        Predictions ids{};
        ids.fill(-1);
        std::vector<float> scores;
        // Deliberately omit the live slot number and all writable parent views.
        if (!dspine2_private_step(crew, std::as_const(va), row, ids, logits ? &scores : nullptr, err))
            return false;
        if (!row.terminal && (ids[0] < 0 || ids[0] >= cfg.vocab ||
            !std::all_of(ids.begin(), ids.end(), [&](Token t) { return t == ids[0]; }) ||
            (logits && scores.size() != size_t(cfg.vocab))))
            return detail::fail(err, "target predictions disagree or logits incomplete");
        next = row.terminal ? -1 : ids[0];
        if (logits) logits->swap(scores);
        for (const auto& rank : writes)
            for (auto* p : rank) {
                ++p->position;
                p->prediction = next;
                p->done = true;
            }
        return true;
    }

    template<class Crew>
    bool fence(Crew& crew, std::string& err) {
        if (&crew != group || crew.ranks().size() != 4)
            return detail::fail(err, "wrong fence group");
        bool ok = true;
        for (unsigned i = 0; i < 4; ++i) {
            auto& r = crew.ranks()[i];
            if (!r || members[i] != &*r) { ok = false; continue; }
            auto& dev = r->card.dev();
            std::string why;
            bool ready = dev.is_open() && !dev.poisoned();
            if (ready) {
                const auto target = dev.compute_cg_target();
                const bool chains = dev.wait_chain(&why);
                ready = (!target || dev.wait_compute_cg(target, 5000.0, &why)) && chains && !dev.poisoned();
            }
            if (!ready) {
                ok = false;
                if (err.empty()) detail::fail(err, "rank " + std::to_string(i) + " fence failed: " + why);
            }
        }
        if (!ok && err.empty()) detail::fail(err, "missing fence member");
        return ok;
    }

    template<class Rank>
    bool vote(Rank& r, const sp::Chat& x, const Slot& candidate, const dc::Result& path, std::string& err) {
        if (failed || pinned || r.rank >= 4 || members[r.rank] != &r || !path.count ||
            path.count > sp::Geometry::verify || candidate.generation != x.generation ||
            candidate.position != std::int64_t(x.position) + path.count)
            return detail::fail(err, "invalid target vote");
        for (unsigned k = 0; k < path.count; ++k)
            if (path.kept[k] != k) return detail::fail(err, "nonlinear target vote");
        for (unsigned j = 0; j < regions; ++j) {
            const auto& p = candidate.pages[r.rank][j];
            if (!p || p->writer != this || !p->done ||
                !complete(*p, r.rank, j, x.slot, x.generation, candidate.position) ||
                p->row.node + 1 != path.count || p->prediction != path.bonus ||
                path.stopped != (p->row.terminal || (cfg.eos >= 0 && path.bonus == cfg.eos)))
                return detail::fail(err, "unready target region");
        }
        auto& dev = r.card.dev();
        return (dev.is_open() && !dev.poisoned() && dev.compute_done(dev.compute_cg_target())) ||
               detail::fail(err, "target rank has unfinished work");
    }

    template<class Crew>
    void drain(Crew& crew) noexcept {
        if (!group) return;
        try {
            std::string why;
            if (fence(crew, why)) return;
        } catch (...) {}
        // Never submit against an uncertain completion target again.
        failed = true;
        for (auto& r : crew.ranks())
            if (r) r->card.dev().mark_poisoned();
    }

    template<class Crew>
    void release(Crew& crew) noexcept {
        drain(crew);
        batch = {};
        mask_id = -1;
        pinned = false;
        frozen = {};
    }
};
} // namespace banz::dsv41::dspine2
