// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz_dsv41_dspine2_backend.hpp"
#ifndef BANZ_W42_HOST_TEST
#include <banz/hw_direct_scal.hpp>
#include <banz/native_mme_desc.hpp>
#include <banz/tpc_elf.hpp>
#include <banz/core/exchange_host_sum.hpp>
#endif
#include "w44_emit.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace banz::dsv41::session { struct Rank; }
namespace banz::dsv41::dspine2::lower {
using Backend = Dsv41DSpine2Backend;
using Plan = Backend::Program<ge::PreparedChain, ge::ChainOpSpec, ge::ChainBuildOptions>;
using View = sp::View;
using Call = sp::Call;
using Name = sp::Name;
using Lanes = std::array<Backend::Lane<session::Rank>, 4>;
inline constexpr auto symbols=w44::names;
inline constexpr unsigned magic = 0x44534231;
enum class Phase : unsigned {
    gather = 1, concat, expand, decode_window, ring_update,
    attention_pre, query_kv, sparse_attention, attention_out, attention_post,
    gated_read, read_residual, prefix_top16, expectation, message_bf16, lift,
    route, shared, expert, ffn_post, collapse, head_top1024, first,
    hidden_half, predecessor, rescore
};
enum class Exchange { sum, join, top, winner };
inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
inline std::string label(const Call& c) {
    static constexpr Name names[]{"aux", "sparse_union", "swa", "bridge", "tail",
        "gather", "aux_mme", "aux_reduce", "context", "fusion", "expand", "decode_window",
        "swa_mme_gather", "ring_update", "mla", "translate", "prefix_top16", "expectation",
        "qkv", "write_reduce", "lift", "moe", "collapse", "head_top1024", "first",
        "tail_hidden", "predecessor", "tail_reduce", "rescore"};
    static_assert(std::size(names) == unsigned(Op::rescore) + 1);
    const unsigned id = unsigned(c.op);
    auto name = id < std::size(names) ? std::string(names[id]) : "unknown op " + std::to_string(id);
    return name + " stage " + std::to_string(c.stage)
         + " hop " + std::to_string(c.hop) + " slot " + std::to_string(c.slot);
}
inline Bytes size_of(const View& v) {
    return Bytes(v.shape.width) * v.shape.height * v.shape.element_bytes;
}

// Derive the wire order from Core itself, including the bank swap after a hop
// and the six column-major lists of local experts. This owns metadata only.
struct Schema {
    std::vector<sp::Quad> calls;
    void load(const std::array<State, 4>& states, const std::array<Allocation, 4>& alloc, unsigned capacity) {
        auto layout = sp::Scratch::plan(capacity);
        calls.clear();
        for (unsigned r = 0; r != 4; ++r) {
            const auto& a = alloc[r];
            require(a.payload && a.arena && !(a.payload % 256) && !(a.arena % 256) &&
                    a.arena_bytes == layout.bytes && a.memory.pack >= states[r].header.data_bytes &&
                    a.payload <= UINT64_MAX - a.memory.pack && a.arena <= UINT64_MAX - a.arena_bytes &&
                    (a.payload + a.memory.pack <= a.arena || a.arena + a.arena_bytes <= a.payload),
                    "invalid payload or arena on rank " + std::to_string(r));
            auto rank = sp::Rank::loaded(states[r], a.payload, a.arena, a.arena_bytes, a.memory);
            sp::detail::Graph graph(calls, rank, r, layout, 1);
        }
    }
    const sp::Quad& lookup(const Call& c) const {
        for (auto& q : calls) {
            auto& a = q[0];
            if (!a.kernel() && a.op == c.op && a.stage == c.stage &&
                a.hop == c.hop && a.slot == c.slot) return q;
        }
        throw std::runtime_error("unknown Core specialization");
    }
};

inline void validate(const Call& c, const Call& expected, unsigned chats) {
    require(c.rank == expected.rank && c.chats == chats && c.op == expected.op &&
            c.stage == expected.stage && c.hop == expected.hop && c.slot == expected.slot,
            "TP4 dispatch mismatch");
    Bytes payload = 0;
    std::map<Bytes, Bytes> ranges;
    auto check = [&](const auto& actual, const auto& want, std::string side) {
        require(actual.size() == want.size(), side + " count " + std::to_string(actual.size()) +
                ", expected " + std::to_string(want.size()));
        for (size_t i = 0; i < want.size(); ++i) {
            const auto& a = actual[i];
            const auto& w = want[i];
            auto where = side + " " + std::to_string(i) + " " + std::string(w.name);
            require(a.name == w.name, where + " got " + std::string(a.name));
            require(a.address != 0, where + " missing VA");
            require(!(a.address % 256), where + " misaligned VA (256 bytes required)");
            require(a.shape.width == w.shape.width && a.shape.element_bytes == w.shape.element_bytes &&
                    a.shape.height == w.shape.height * (w.weight ? 1 : chats), where + " invalid shape");
            require(a.address <= UINT64_MAX - size_of(a), where + " VA overflow");
            require(a.address == w.address, where + " inconsistent borrowed VA");
            require(a.weight == w.weight, where + " wrong weight ownership");
            if (const auto* t = a.weight) {
                require(t->name == w.name && t->nbytes == w.weight->nbytes &&
                        (t->dtype == w.weight->dtype || (w.weight->dtype == "I8" && t->dtype == "U8")),
                        where + " invalid TOC entry");
                require(!(t->offset % 256) && t->offset < a.address, where + " invalid payload offset");
                if (!payload) payload = a.address - t->offset;
                require(payload == a.address - t->offset, where + " inconsistent borrowed VA");
            }
            auto next = ranges.lower_bound(a.address);
            require((next == ranges.end() || next->first >= a.address + size_of(a)) &&
                    (next == ranges.begin() || std::prev(next)->second <= a.address),
                    where + " overlapping VA range");
            ranges.emplace(a.address, a.address + size_of(a));
        }
    };
    check(c.inputs, expected.inputs, "input");
    check(c.outputs, expected.outputs, "output");
}

template<class Dev>
void transfer(Dev& d, Bytes va, void* data, Bytes n, bool upload) {
    auto* bytes = static_cast<unsigned char*>(data);
    const auto host = d.scratch_dev_va();
    require(va && n && va <= UINT64_MAX - n && host && d.scratch_host_ptr() && d.scratch_bytes(),
            "invalid PDMA buffer");
    while (n) {
        std::string why;
        const auto part = std::min<Bytes>(n, d.scratch_bytes());
        if (upload) std::memcpy(d.scratch_host_ptr(), bytes, part);
        bool ok = upload ? d.memcpy_h2d(va, host, part, nullptr, &why)
                         : d.memcpy_d2h(host, va, part, nullptr, &why);
        require(ok, std::string(upload ? "H2D failed " : "D2H failed ") + why);
        if (!upload) std::memcpy(bytes, d.scratch_host_ptr(), part);
        va += part;
        bytes += part;
        n -= part;
    }
}

// One binding per serialized crew on its owning thread. Compiled chains borrow
// code, workspace and templates. The binding must outlive the backend.
template<class Crew>
class Binding {
    using Device = std::remove_reference_t<decltype(std::declval<Crew&>().ranks()[0]->card.dev())>;
    struct Storage {
        Device* dev{};
        ge::HbmAlloc mem{};
        w44::Slab slab{};
        ~Storage() {
            if (mem.valid() && dev->is_open() && !dev->poisoned()) dev->free_hbm(mem);
        }
    };
    inline static thread_local std::map<Crew*, Binding*> live;
    std::array<Storage, 4> storage{};

    Crew* owner{};
    Schema schema;
public:
    w44::Matrices matrices;
    static constexpr Bytes image_bytes = 65536, code_bytes = symbols.size() * image_bytes, table_bytes = 1024;
    static constexpr Bytes row_bytes = 65536;
    unsigned capacity{}, vocab{};
    Binding() = default;
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
    ~Binding() { if (owner) live.erase(owner); }
    static Bytes bytes(unsigned capacity,unsigned vocab_size=0) {
        return code_bytes + table_bytes + row_bytes * 8 * capacity + w44::workspace(8*capacity,vocab_size);
    }
    Bytes transient(unsigned i) const { return work(i)+row_bytes*8*capacity; }
    static Binding& get(Crew& crew) {
        auto it = live.find(&crew);
        require(it != live.end(), "missing owner-thread binding for DSpine2 b8");
        return *it->second;
    }
    w44::Slab slab(unsigned i) const { return storage[i].slab; }
    Bytes code(unsigned i) const { return storage[i].mem.dev_va; }
    Bytes table(unsigned i) const { return code(i) + code_bytes; }
    Bytes work(unsigned i) const { return table(i) + table_bytes; }
    bool matches(unsigned i, Device& d) const { return storage[i].dev == &d; }

    const sp::Quad& lookup(const Call& c) const { return schema.lookup(c); }
    Bytes resident(unsigned i) const { return storage.at(i).mem.bytes; }
    bool install(Crew& crew, const Path& dir, const std::array<State, 4>& states,
                 const std::array<Allocation, 4>& alloc, sp::Settings cfg, std::string& err,
                 const std::array<w44::Slab,4>& reserved = {}) {
        err.clear();
        unsigned r = 0;
        try {
            require(!owner && !live.contains(&crew) && !storage[0].dev, "binding already used");
            require(crew.ranks().size() == 4 && cfg.capacity && cfg.capacity <= 16 &&
                    cfg.vocab > 0 && cfg.vocab % 4 == 0, "invalid TP4 settings");
            std::array<std::vector<uint8_t>, symbols.size()> code_images;
            for (unsigned part = 0; part < symbols.size(); ++part) {
                const auto* symbol = symbols[part];
                auto path = dir / (std::string(symbol) + ".o");
                auto image = ge::load_tpc_elf_text(path.string(), symbol, true);
                require(image && image->has_metadata && image->raw_size && image->raw_size < image_bytes &&
                        !image->rodata_size && !image->special_function_used && !image->small_vlm &&
                        image->text_bytes.size() == ((image->raw_size + 255u) & ~255u),
                        "missing or incompatible ELF " + path.string());
                code_images[part] = std::move(image->text_bytes);
            }
            capacity = cfg.capacity;
            vocab = unsigned(cfg.vocab);
            schema.load(states, alloc, capacity);
            for (; r < 4; ++r) {
                auto& rank = crew.ranks()[r];
                require(rank && rank->rank == r, "missing TP4 member");
                auto& d = rank->card.dev();
                require(d.is_open() && !d.poisoned(), "unavailable card");
                for (unsigned j = 0; j < r; ++j)
                    require(storage[j].dev->module_id() != d.module_id(), "duplicate TP4 card");
                auto& s = storage[r];
                s.dev = &d;
                std::string why;
                s.mem = d.alloc_hbm(bytes(capacity,vocab), &why);
                require(s.mem.valid() && s.mem.bytes >= bytes(capacity,vocab) && !(code(r) % 256) &&
                        code(r) <= UINT64_MAX - s.mem.bytes, "invalid code/work allocation " + why);
                const auto& a = alloc[r];
                // Borrow only a region reserved for the lifetime of this binding.
                s.slab=reserved[r];
                s.slab.validate();
                require(s.slab.clear(code(r),s.mem.bytes) && s.slab.clear(a.payload,a.memory.pack) &&
                        s.slab.clear(a.arena,a.arena_bytes),"reserved SRAM aliases rank memory");
                auto clear = [&](Bytes va, Bytes n) {
                    return va + n <= code(r) || code(r) + s.mem.bytes <= va;
                };
                require(clear(a.payload, a.memory.pack) && clear(a.arena, a.arena_bytes),
                        "code/work allocation overlaps rank data");
                for (unsigned part = 0; part < symbols.size(); ++part) {
                    auto& text = code_images[part];
                    transfer(d, code(r) + part * image_bytes, text.data(), text.size(), true);
                }
            }
            live.emplace(&crew, this);
            owner = &crew;
            return true;
        } catch (const std::exception& e) {
            return detail::fail(err, "binding rank " + std::to_string(r) + " " + e.what());
        }
    }

};

// The launch table is overwritten at the gather fence on every pin.
// All fields are 64-bit words, in the order below, followed by chat tuples.
template<class Crew>
void bind_batch(Crew& crew, const sp::BatchViews& views, Backend::Chats chats, Token mask) {
    auto& binding = Binding<Crew>::get(crew);
    require(mask >= 0 && unsigned(mask) < binding.vocab, "invalid mask token");
    for (auto& x : chats)
        require(x.position >= 0 && x.position <= INT32_MAX - 8 && x.anchor >= 0 &&
                unsigned(x.anchor) < binding.vocab, "invalid anchor or position");
    for (unsigned r = 0; r < 4; ++r) {
        auto& v = views[r];
        std::array<Bytes, Binding<Crew>::table_bytes / 8> words{
            v.embed, v.head, v.global, v.pages, v.final_hidden,
            v.taps[0], v.taps[1], v.taps[2], v.taps[3],
            v.windows[0], v.windows[1], v.windows[2], v.indices[0], v.indices[1],
            v.limits, v.phase, v.history, unsigned(mask), binding.vocab, chats.size()
        };
        for (unsigned i = 0; i < 17; ++i)
            require(words[i] && !(words[i] % (i == 3 ? 8 : (i >= 12 ? 4 : 2))),
                    "rank " + std::to_string(r) + " invalid frozen VA " + std::to_string(i));
        size_t j = 20;
        for (auto& x : chats) {
            words[j++] = x.slot;
            words[j++] = unsigned(x.position);
            words[j++] = unsigned(x.anchor);
            words[j++] = x.generation;
        }
        transfer(crew.ranks()[r]->card.dev(), binding.table(r), words.data(), sizeof(words), true);
    }
}

struct Candidate { int32_t id; float score; };
static_assert(sizeof(Candidate) == 8);

template<class T, class Crew>
std::vector<T> read(Crew& crew, unsigned r, Bytes va, size_t n) {
    std::vector<T> data(n);
    try {
        transfer(crew.ranks()[r]->card.dev(), va, data.data(), n * sizeof(T), false);
    } catch (const std::exception& e) {
        throw std::runtime_error("rank " + std::to_string(r) + " " + e.what());
    }
    return data;
}

template<class Crew>
void exchange(Crew& crew, const sp::Quad& q, Exchange kind, const std::array<Bytes, 4>& src,
              unsigned width, unsigned rows) {
    auto& binding = Binding<Crew>::get(crew);
    auto put = [&](unsigned r, void* p, Bytes n, Bytes offset = 0) {
        try {
            transfer(crew.ranks()[r]->card.dev(), q[r].outputs[0].address + offset, p, n, true);
        } catch (const std::exception& e) {
            throw std::runtime_error("rank " + std::to_string(r) + " " + e.what());
        }
    };
    const size_t count = size_t(rows) * width;
    if (kind == Exchange::sum || kind == Exchange::join) {
        std::array<std::vector<uint16_t>, 4> data;
        std::array<const uint16_t*, 4> parts{};
        std::vector<uint16_t> out(count);
        for (unsigned r = 0; r < 4; ++r) {
            data[r] = read<uint16_t>(crew, r, src[r], kind == Exchange::join ? count / 4 : count);
            parts[r] = data[r].data();
        }
        if (kind == Exchange::sum) {
#if defined(__MINGW64__) && !defined(__OPTIMIZE__)
            // The unoptimized Win64 vector helper faults even on a standalone
            // 16-element sum. Keep the same staged scalar arithmetic here.
            banz::core::host_sum_detail::sum_bf16_scalar(parts.data(), 4, 0, count, out.data());
#else
            require(banz::core::host_sum_bf16(parts.data(), 4, count, out.data()), "TP4 BF16 sum failed");
#endif
        } else {
            for (unsigned j = 0; j < rows; ++j)
                for (unsigned r = 0; r < 4; ++r)
                    std::copy_n(parts[r] + j * (width / 4), width / 4,
                                out.data() + j * width + r * (width / 4));
        }
        for (unsigned r = 0; r < 4; ++r) {
            if (q[0].op == Op::mla || q[0].op == Op::moe)
                transfer(crew.ranks()[r]->card.dev(), src[r], out.data(), count * 2, true);
            else put(r, out.data(), count * 2);
        }
        return;
    }
    std::array<std::vector<Candidate>, 4> shards;
    for (unsigned r = 0; r < 4; ++r) shards[r] = read<Candidate>(crew, r, src[r], count);
    std::vector<Candidate> result(count);
    std::vector<Candidate> pool;
    pool.reserve(4 * width);
    for (unsigned row = 0; row < rows; ++row) {
        pool.clear();
        std::unordered_set<int32_t> ids;
        for (auto& shard : shards) {
            for (unsigned j = 0; j < width; ++j) {
                auto item = shard[row * width + j];
                if (item.id == -1 && item.score == -std::numeric_limits<float>::infinity()) continue;
                require(item.id >= 0 && unsigned(item.id) < binding.vocab && std::isfinite(item.score)
                        && ids.insert(item.id).second, "invalid or duplicate TP4 candidate row " + std::to_string(row));
                pool.push_back(item);
            }
        }
        require(pool.size() >= width, "short TP4 candidate row " + std::to_string(row));
        std::partial_sort_copy(pool.begin(), pool.end(), result.begin() + row * width,
                               result.begin() + (row + 1) * width, [](auto a, auto b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
    }
    for (unsigned r = 0; r < 4; ++r) {
        if (kind == Exchange::top) put(r, result.data(), count * sizeof(Candidate));
        else for (unsigned j = 0; j < rows; ++j)
            put(r, &result[j].id, sizeof(int32_t), (j * 8 + unsigned(q[0].slot)) * sizeof(int32_t));
    }
}

// Each scratch slice is packed by row. Space is reused between Core calls
// with a separate transient region for expanded weights and intermediates.
template<class Crew>
class Builder {
    Binding<Crew>& binding;
    const Call& c;
    const std::vector<View>& x;
    const std::vector<View>& y;
    unsigned r, batch, rows;
    Bytes cursor;
    Plan::Recipe* recipe;
    Plan::Recipe& post;
    View tmp(unsigned w, unsigned h, unsigned e = 2) {
        View v{"workspace", cursor, {w, h, e}};
        cursor += (size_of(v) + 255) & ~Bytes(255);
        require(cursor <= binding.transient(r), "workspace exhausted");
        return v;
    }
    View table() const { return {"batch", binding.table(r), {256, 1, 4}}; }
    void tpc(Phase phase, unsigned grid, std::initializer_list<View> args, unsigned extra = 0) {
        require(grid && args.size() <= 16, "invalid TPC launch");
        std::vector<w44::Tensor> inputs;
        for (auto& v : args) {
            auto s = v.shape;
            const bool raw = s.element_bytes != 2 && (!v.weight || v.weight->dtype != "F32")
                          && v.name != "mix" && v.name != "msg0" && v.name != "msg1";
            auto type = raw ? w44::word : s.element_bytes == 2 ? w44::bf : w44::fp;
            // The shared W2 scale has 18 bytes per row. Preserve its dense
            // stride by describing two consecutive rows as nine raw words.
            unsigned pitch = s.width * s.element_bytes;
            unsigned group = !raw || pitch % 4 == 0 ? 1 : pitch % 2 == 0 ? 2 : 4;
            require(s.height % group == 0, "incomplete packed word for " + std::string(v.name));
            unsigned width = raw ? pitch * group / 4 : s.width;
            inputs.push_back({v.address, width, unsigned(s.height / group), type});
        }
        w44::Schedule plan(binding.transient(r),
                           binding.code(r)+binding.bytes(binding.capacity,binding.vocab), binding.vocab, binding.slab(r));
        plan.build(unsigned(phase),grid,inputs,extra);
        // w44::Matrices compiles and validates each native descriptor once per binding.
        w44::emit(plan,recipe->ops,binding.matrices,binding.code(r),
                  {magic,unsigned(phase),r,batch,unsigned(c.stage),unsigned(c.hop),
                   unsigned(c.slot),extra,binding.vocab});
    }
    void gemm(View a, View b, View out, unsigned stride_a = 0, unsigned stride_c = 0) {
        require(a.shape.element_bytes == 2 && b.shape.element_bytes == 2 && out.shape.element_bytes == 2 &&
                a.shape.width == b.shape.width && b.shape.height == out.shape.width &&
                a.shape.height == out.shape.height, "invalid BF16 MME dimensions for " + std::string(b.name));
        auto& op = recipe->ops.emplace_back();
        op.engine_group = ge::kScalGroupMme;
        op.mme_tmpl = binding.matrices.get(a.shape.height, a.shape.width, b.shape.height, stride_a, stride_c);
        op.mme_addr_a = a.address;
        op.mme_addr_b = b.address;
        op.mme_addr_c = out.address;
    }
    void reduce(View v) {
        partial = v;
        kind = Exchange::sum;
        recipe = &post;
    }
    void attention() {
        auto norm = tmp(5120, rows), hc = tmp(24, rows, 4);
        auto query = tmp(8192, rows), kv = tmp(512, rows), heads = tmp(8192, rows);
        auto part = tmp(5120, rows);
        // x[4..20] is the schema's MLA group in pack-independent order.
        tpc(Phase::attention_pre, rows, {x[0], x[17], x[18], x[19], x[20], norm, hc});
        tpc(Phase::query_kv, rows, {norm, x[1], x[5], x[6], x[7], x[8],
                                   x[13], x[14], x[15], x[16], query, kv});
        tpc(Phase::sparse_attention, rows, {table(), query, kv, x[1], x[2], x[3], x[4], heads});
        tpc(Phase::attention_out, rows, {heads, x[9], x[10], x[11], x[12], part});
        reduce(part);
        tpc(Phase::attention_post, rows, {x[0], hc, part, y[0], y[1], y[2]});
    }
    struct MoeViews { View norm, hc, routes, part; };
    MoeViews moe_views() {
        return {tmp(5120, rows), tmp(24, rows, 4), tmp(6, rows, 4), tmp(5120, rows)};
    }
    void experts() {
        auto [norm, hc, routes, part] = moe_views();
        tpc(Phase::route, rows, {x[0], x[193], x[194], x[201], x[202], x[203], x[204], norm, hc, routes});
        tpc(Phase::shared, rows, {norm, x[195], x[196], x[197], x[198], x[199], x[200], part});
        // The boundary runs after these two producers, before the TP sum.
        reduce(part);
        tpc(Phase::ffn_post, rows, {x[0], hc, part, y[0]});
    }
public:
    // A fresh builder reconstructs exactly the same workspace views on replay.
    void routed(Crew& crew) {
        const auto v = moe_views();
        const auto wire = read<uint32_t>(crew, r, v.routes.address, 6 * rows);
        w44::LocalRoutes(wire, rows, r).dispatch([&](unsigned id) {
            const unsigned j = 1 + id / 4;
            tpc(Phase::expert, rows, {v.norm, v.routes, x[j], x[j+32], x[j+64],
                                      x[j+96], x[j+128], x[j+160], v.part}, id);
        });
        w44::launch_active(crew.ranks()[r]->card.dev(), recipe->ops);
    }
    std::optional<Exchange> kind;
    View partial{};
    Builder(Binding<Crew>& b, const Call& call, Plan::Recipe& before, Plan::Recipe& after)
        : binding(b), c(call), x(c.inputs), y(c.outputs), r(c.rank), batch(c.chats),
          rows(8 * batch), cursor(b.work(r)), recipe(&before), post(after) {
        before.options.in_chain_sob_reset = after.options.in_chain_sob_reset = true;
    }
    void build() {
        switch (c.op) {
        case Op::gather:
            tpc(Phase::gather, batch, {table(), y[0], y[1], y[2], y[3], y[4], y[5], y[6],
                y[7], y[8], y[9], y[10], y[11], y[12], y[13], y[14]});
            break;
        case Op::aux_mme: {
            auto cat = tmp(20480, batch);
            tpc(Phase::concat, batch, {x[0], x[1], x[2], x[3], cat}, 4);
            gemm(cat, x[5], y[0]);
            gemm(x[4], x[6], y[1]);
            break;
        }
        case Op::aux_reduce:
        case Op::tail_reduce:
            gemm(x[0], x[1], y[0]);
            reduce(y[0]);
            break;
        case Op::context: {
            auto cat = tmp(10240, batch), down = tmp(896, batch);
            tpc(Phase::concat, batch, {x[0], x[1], cat}, 2);
            gemm(cat, x[2], down);
            for (unsigned j = 0; j < 7; ++j) {
                View a{"stripe", down.address + j * 256, {128, batch, 2}};
                View dst{"slot", y[0].address + j * 10240, {5120, batch, 2}};
                gemm(a, x[3+j], dst, 896, 7 * 5120);
            }
            reduce(y[0]);
            break;
        }
        case Op::fusion:
        case Op::swa_mme_gather: {
            auto a = x[0];
            if (c.op == Op::fusion) {
                a = tmp(10240, batch);
                tpc(Phase::concat, batch, {x[0], x[1], a}, 2);
            }
            partial = tmp(y[0].shape.width / 4, batch);
            gemm(a, x.back(), partial);
            kind = Exchange::join;
            break;
        }
        case Op::expand: tpc(Phase::expand, rows, {x[0], x[1], y[0]}); break;
        case Op::decode_window: tpc(Phase::decode_window, batch, {table(), x[0], y[0]}); break;
        case Op::ring_update: tpc(Phase::ring_update, batch, {x[0], x[1], y[0]}); break;
        case Op::mla: attention(); break;
        case Op::translate: {
            auto gate = tmp(128, rows), down = tmp(128, rows);
            gemm(x[1], x[2], gate);
            gemm(x[1], x[3], down);
            tpc(Phase::gated_read, rows, {gate, down});
            gemm(down, x[4], y[0]);
            reduce(y[0]);
            tpc(Phase::read_residual, rows, {x[0], x[5], y[0]});
            break;
        }
        case Op::prefix_top16:
            tpc(Phase::prefix_top16, 7 * batch, {table(), x[0], x[1], y[0]});
            partial = y[0];
            kind = Exchange::top;
            break;
        case Op::expectation:
            tpc(Phase::expectation, rows, {table(), x[0], x[1], x[2], y[0]});
            reduce(y[0]);
            break;
        case Op::qkv:
            gemm(x[0], x[2], y[0]);
            gemm(x[1], x[3], y[1]);
            gemm(x[1], x[4], y[2]);
            break;
        case Op::write_reduce: {
            auto message = tmp(128, rows);
            tpc(Phase::message_bf16, rows, {x[0], message});
            gemm(message, x[1], y[0]);
            reduce(y[0]);
            break;
        }
        case Op::lift: tpc(Phase::lift, rows, {x[0], x[1], x[2], x[3], y[0]}); break;
        case Op::moe: experts(); break;
        case Op::collapse: tpc(Phase::collapse, rows, {x[0], y[0]}); break;
        case Op::head_top1024:
            tpc(Phase::head_top1024, rows, {table(), x[0], y[0]});
            partial = y[0];
            kind = Exchange::top;
            break;
        case Op::first: tpc(Phase::first, batch, {x[0], y[0]}); break;
        case Op::tail_hidden: {
            auto cat = tmp(10240, rows);
            tpc(Phase::hidden_half, rows, {x[0], cat});
            gemm(cat, x[1], y[0]);
            gemm(cat, x[2], y[1]);
            break;
        }
        case Op::predecessor: {
            auto cat = tmp(10240, batch);
            tpc(Phase::predecessor, batch, {table(), x[0], x[1], x[2], x[3], x[4], y[0], y[1], y[2], cat});
            gemm(cat, x[5], y[3]);
            gemm(cat, x[6], y[4]);
            break;
        }
        case Op::rescore:
            partial = tmp(2, batch, 4);
            tpc(Phase::rescore, batch, {table(), x[0], x[1], partial});
            kind = Exchange::winner;
            break;
        default: throw std::runtime_error("unsupported Core op");
        }
    }
};

template<class Crew>
void check_crew(Crew& crew, Binding<Crew>& binding) {
    auto&& ranks = crew.ranks();
    require(ranks.size() == 4, "expected four TP ranks");
    for (unsigned i = 0; i < 4; ++i) {
        auto& rank = ranks[i];
        auto where = "rank " + std::to_string(i);
        require(rank && rank->rank == i && rank->reduce && rank->reduce == ranks[0]->reduce,
                where + " missing member or mismatched TP4 reducer");
        auto& d = rank->card.dev();
        require(binding.matches(i, d) && d.is_open() && !d.poisoned(), where + " unavailable card");
        require(d.scratch_host_ptr() && d.scratch_dev_va() && d.scratch_bytes(), where + " missing PDMA scratch");
    }
}

template<class Crew, class Action>
Backend::Boundary boundary(Crew& crew, const sp::Quad& q, Action action) {
    return [&crew, dispatch = &q, action](const sp::Quad& live, const sp::BatchViews& views,
                                       Backend::Chats chats, Token mask, std::string& err) {
        try {
            err.clear();
            require(&live == dispatch && chats.size() == live[0].chats, "stale dispatch or wrong batch");
            check_crew(crew, Binding<Crew>::get(crew));
            action(crew, live, views, chats, mask);
            return true;
        } catch (const std::exception& e) {
            return detail::fail(err, label(live[0]) + " boundary " + e.what());
        }
    };
}
} // namespace banz::dsv41::dspine2::lower

namespace banz::dsv41::dspine2 {
// Found by ADL through Backend::Lane, including for the anonymous runner CrewModel.
template<class Crew>
inline lower::Plan dspine2_compile(Crew& crew, const lower::Lanes& lanes,
                                   const sp::Quad& q, std::string& err) {
    using namespace lower;
    err.clear();
    std::string where;
    try {
        auto& binding = Binding<Crew>::get(crew);
        check_crew(crew, binding);
        const auto& expected = binding.lookup(q[0]);
        require(q[0].chats && q[0].chats <= binding.capacity, "invalid chat count");
        Plan result;
        Plan::Local before{}, after{};
        std::array<Bytes, 4> src{};
        std::optional<Exchange> kind;
        unsigned width = 0, rows = 0;
        for (unsigned i = 0; i < 4; ++i) {
            where = " rank " + std::to_string(i);
            auto& rank = *crew.ranks()[i];
            auto& lane = lanes[i];
            require(&lane.rank == &rank && &lane.device == &rank.card.dev() &&
                    &lane.driver == &rank.driver && &lane.experts == &rank.mtp_compact_moe &&
                    &lane.reduce == rank.reduce, "lane does not belong to crew");
            validate(q[i], expected[i], q[0].chats);
            Builder<Crew> b(binding, q[i], before[i], after[i]);
            b.build();
            require(!before[i].ops.empty() && (!i || (b.kind == kind &&
                    before[i].ops.size() == before[0].ops.size() && after[i].ops.size() == after[0].ops.size())),
                    "inconsistent TP4 phases");
            kind = b.kind;
            if (kind) {
                src[i] = b.partial.address;
                auto s = b.partial.shape;
                unsigned w = s.width;
                if (*kind == Exchange::join) w *= 4;
                if (*kind == Exchange::top || *kind == Exchange::winner) w /= 2;
                require(src[i] && w && s.height && (!i || (width == w && rows == s.height)),
                        "invalid collective geometry");
                width = w;
                rows = s.height;
            }
        }
        if (q[0].op == Op::gather)
            result.steps.emplace_back(boundary(crew, q, [](auto& group, const auto&, const auto& views,
                                                            auto chats, auto mask) {
                bind_batch(group, views, chats, mask);
            }));
        result.steps.emplace_back(std::move(before));
        if (q[0].op == Op::moe)
            result.steps.emplace_back(boundary(crew, q, [](auto& group, const auto& call,
                                                           const auto&, auto, auto) {
                auto& owner = Binding<Crew>::get(group);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
                std::string why;
                if (!group.dspine2_cards([&](unsigned i, std::string&) {
#else
                for (unsigned i = 0; i < 4; ++i) {
#endif
                    Plan::Recipe active{}, unused{};
                    Builder<Crew> stage(owner, call[i], active, unused);
                    stage.routed(group);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
                    return true;
                },why)) throw std::runtime_error("DSpine2 expert launch: "+why);
#else
                }
#endif
            }));
        if (kind) {
            result.steps.emplace_back(boundary(crew, q, [src, width, rows, k = *kind](
                    auto& group, const auto& call, const auto&, auto, auto) {
                exchange(group, call, k, src, width, rows);
            }));
        }
        if (!after[0].ops.empty()) result.steps.emplace_back(std::move(after));
        return result;
    } catch (const std::exception& e) {
        detail::fail(err, label(q[0]) + where + " " + e.what());
        return {};
    }
}
} // namespace banz::dsv41::dspine2
