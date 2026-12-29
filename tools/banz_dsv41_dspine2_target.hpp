// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz_dsv41_dspine2_backend.hpp"
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz_dsv41_dspine2_producer.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace banz::dsv41::dspine2::target {
using B = Dsv41DSpine2Backend;
using Node = std::shared_ptr<const B::Node>;
using detail::fail;
constexpr unsigned index(Region r) { return static_cast<unsigned>(r); }
constexpr Bytes word = sizeof(Bytes);
constexpr Bytes phase_offset = 256;
constexpr Bytes phase_bytes = 64 * sizeof(float);
constexpr Bytes hidden_bytes = sp::Geometry::hidden * 2;
constexpr Bytes ring_bytes = sp::Geometry::window * sp::Geometry::spine_dim * 2;
constexpr Bytes list_bytes = DS_INDEX * sizeof(std::int32_t);

inline bool valid(const Node& n, Bytes bytes = 1) {
    return n && n->owner && n->va && n->bytes >= bytes && n->va <= UINT64_MAX - n->bytes;
}
inline bool valid_row(const sp::Settings& s, dc::Row x) {
    const unsigned p = unsigned(x.position);
    return sp::sv::row_in_chain(x) && x.node < sp::Geometry::verify && p >= x.node &&
           x.position < INT32_MAX && x.token >= 0 && x.token < s.vocab &&
           x.terminal == (x.token == s.eos) && x.block_begin == p - p % s.block_rows &&
           x.group_begin == p - p % s.compression &&
           x.closes_group == (p % s.compression == s.compression - 1);
}

// Protect full VA intervals, including interior slices and shared descendants.
class Protected {
    std::map<Bytes,Bytes> ranges;
    std::set<const B::Node*> visited;
public:
    bool add(const Node& n, unsigned depth = 0) {
        if (!valid(n) || depth > 32) return false;
        if (!visited.insert(n.get()).second) return true;
        Bytes lo = n->va, hi = lo + n->bytes;
        auto it = ranges.lower_bound(lo);
        if (it != ranges.begin() && std::prev(it)->second >= lo) --it;
        while (it != ranges.end() && it->first <= hi) {
            lo = std::min(lo, it->first);
            hi = std::max(hi, it->second);
            it = ranges.erase(it);
        }
        ranges.emplace_hint(it, lo, hi);
        for (const auto& kv : n->children)
            if (!add(kv.second, depth + 1)) return false;
        return true;
    }
    bool overlaps(Bytes va, Bytes size) const {
        auto it = ranges.upper_bound(va);
        return (it != ranges.end() && it->first < va + size) ||
               (it != ranges.begin() && std::prev(it)->second > va);
    }
};

// A single serialized owner also protects the device scratch and the backend.
// Only this thread may borrow a stable root address while holding Guard.
class Group {
    struct Entry { B::Slot root{}; bool ready{}; };
    std::vector<Entry> slots;
    std::mutex mutex;
    inline static thread_local Group* held{};
public:
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // The linear path publishes immutable rows directly. The private-tree
    // install rules below still apply only to the forked verifier.
    producer::Epochs epochs{slots.size()};
#endif
    const sp::Settings cfg;
    explicit Group(sp::Settings s, unsigned count) : slots(count), cfg(s) {
        if (!count || !s.capacity || s.capacity > 16 || s.vocab <= 0 || s.vocab % 4 ||
            !s.block_rows || !s.compression || s.eos < -1 || s.eos >= s.vocab ||
            s.mask < 0 || s.mask >= s.vocab) throw std::invalid_argument("invalid TP4 geometry");
    }
    class Guard {
        std::unique_lock<std::mutex> lock;
    public:
        explicit Guard(Group& g) : lock(g.mutex, std::defer_lock) {
            if (held) throw std::logic_error("nested target group lock");
            lock.lock();
            held = &g;
        }
        Guard(const Guard&) = delete;
        ~Guard() { held = nullptr; }
    };
    bool locked() const { return held == this; }
    B::Slot* live(unsigned slot) {
        return locked() && slot < slots.size() && slots[slot].ready ? &slots[slot].root : nullptr;
    }
    bool protect(unsigned rank, Protected& ranges) const {
        if (!locked() || rank >= 4) return false;
        for (const auto& entry : slots)
            if (entry.ready)
                for (const auto& p : entry.root.pages[rank])
                    if (!p || !ranges.add(p->tree)) return false;
        return true;
    }
    using Trees = std::array<std::array<Node,regions>,4>;
    bool install(unsigned slot, std::uint64_t generation, std::int32_t position,
                 const Trees& trees, std::string& err) {
        B::Slot root{};
        root.generation = generation;
        root.position = position;
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = 0; j < regions; ++j) {
                auto p = std::make_shared<B::Page>();
                p->tree = trees[i][j];
                p->rank = i;
                p->region = Region(j);
                p->slot = slot;
                p->generation = generation;
                p->position = position;
                root.pages[i][j] = std::move(p);
            }
        return install(slot, std::move(root), err);
    }
    bool install(unsigned slot, B::Slot root, std::string& err) {
        if (!locked() || slot >= slots.size() || root.position < 0 || root.position > INT32_MAX ||
            (slots[slot].ready && root.generation <= slots[slot].root.generation))
            return fail(err, "unlocked, stale or invalid slot replacement");
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = 0; j < regions; ++j) {
                const auto& p = root.pages[i][j];
                if (!p || p->rank != i || p->slot != slot || p->region != Region(j) ||
                    p->generation != root.generation || p->position != root.position || !valid(p->tree))
                    return fail(err, "incomplete slot replacement");
            }
        std::swap(slots[slot].root, root);
        slots[slot].ready = true;
        return true;
    }
};

template<class Crew>
Group* group_of(Crew& c) {
    auto&& ranks = c.ranks();
    if (ranks.size() != 4 || !ranks[0]) return nullptr;
    auto* g = ranks[0]->dspine2_target.group;
    if (!g || !g->locked()) return nullptr;
    for (unsigned i = 0; i < 4; ++i)
        if (!ranks[i] || ranks[i]->rank != i || ranks[i]->dspine2_target.group != g) return nullptr;
    return g;
}
template<class Crew>
B::Slot* dspine2_live(Crew& c, unsigned slot) {
    auto* g = group_of(c);
    return g ? g->live(slot) : nullptr;
}

// Direct-SCAL scratch is shared with the backend. All transfers are synchronous.
template<class Dev>
bool transfer(Dev& d, Bytes va, void* data, Bytes size, bool upload, std::string& err) {
    auto* p = static_cast<unsigned char*>(data);
    auto* host = d.scratch_host_ptr();
    const Bytes scratch = d.scratch_dev_va();
    if (!va || !data || !size || size > UINT64_MAX - va || !host || !scratch ||
        !d.scratch_bytes() || !d.is_open() || d.poisoned()) return fail(err, "invalid target DMA");
    while (size) {
        const Bytes n = std::min<Bytes>(size, d.scratch_bytes());
        if (upload) {
            std::memcpy(host, p, n);
            if (!d.memcpy_h2d(va, scratch, n, nullptr, &err)) return fail(err, "target upload: " + err);
        } else {
            if (!d.memcpy_d2h(scratch, va, n, nullptr, &err)) return fail(err, "target download: " + err);
            std::memcpy(p, host, n);
        }
        va += n;
        p += n;
        size -= n;
    }
    return true;
}

template<class Dev>
struct Allocation {
    Dev& dev;
    decltype(dev.alloc_hbm(Bytes{}, nullptr)) block{};
    explicit Allocation(Dev& d) : dev(d) {}
    Allocation(const Allocation&) = delete;
    ~Allocation() {
        if (block.valid() && dev.is_open() && !dev.poisoned()) dev.free_hbm(block);
    }
    bool create(Bytes n, std::string& err) {
        if (!n || block.valid() || !dev.is_open() || dev.poisoned()) return fail(err, "bad target allocation");
        block = dev.alloc_hbm(n, &err);
        if (!block.valid() || !block.dev_va || (block.bytes) < n || block.dev_va > UINT64_MAX - n)
            return fail(err, "target HBM allocation failed: " + err);
        return true;
    }
};

template<class Dev>
struct Lease {
    Allocation<Dev> slab;
    std::vector<Node> keep;
    explicit Lease(Dev& d) : slab(d) {}
};

// Small tensors are dense and chat-major. Variable-length objects are
// chat-major vectors of device pointers, even for a one-chat batch.
template<class Rank>
bool dspine2_resolve(Rank& r, B::Chats chats, B::Roots roots, B::Frozen& out, std::string& err) {
    if (out.lease) return fail(err, "target already pinned");
    auto& d = r.card.dev();
    auto& lane = r.dspine2_target;
    auto lease = std::make_shared<Lease<std::remove_reference_t<decltype(d)>>>(d);
    out = {};
    out.lease = lease;
    auto* g = lane.group;
    if (!g || !g->locked() || r.rank >= 4 || chats.empty() || chats.size() > g->cfg.capacity ||
        roots.size() != chats.size() || !valid(lane.embed) || !valid(lane.head))
        return fail(err, "invalid batch or missing embedding/head");
    lease->keep = {lane.embed, lane.head};
    std::set<unsigned> seen;
    for (size_t k = 0; k < chats.size(); ++k) {
        const auto& x = chats[k];
        if (!roots[k] || roots[k] != g->live(x.slot) || !roots[k]->matches(x) ||
            !seen.insert(x.slot).second) return fail(err, "stale or duplicate batch root");
        for (unsigned j = 0; j < regions; ++j) {
            const auto& p = roots[k]->pages[r.rank][j];
            if (p->rank != r.rank || p->region != Region(j) || p->slot != x.slot ||
                p->generation != x.generation || p->position != x.position || !valid(p->tree))
                return fail(err, "inconsistent batch page");
            lease->keep.push_back(p->tree);
        }
    }
    struct Field { Region region; Bytes width; Bytes offset; bool indirect; };
    constexpr Field fields[] = {
        {Region::global20,word,0,true}, {Region::kv_pages,word,0,true}, {Region::history,word,0,true},
        {Region::window37,ring_bytes,0,false}, {Region::window38,ring_bytes,0,false},
        {Region::window39,ring_bytes,0,false}, {Region::index36,list_bytes,0,false},
        {Region::index32,list_bytes,0,false}, {Region::tap21,hidden_bytes,0,false},
        {Region::tap37,hidden_bytes,0,false}, {Region::tap38,hidden_bytes,0,false},
        {Region::tap39,hidden_bytes,0,false}, {Region::final_hidden,hidden_bytes,0,false},
        {Region::metadata,4,0,false}, {Region::metadata,phase_bytes,phase_offset,false}
    };
    auto extent = [&](Bytes width) { return (width * chats.size() + 255) & ~Bytes(255); };
    Bytes total = 0;
    for (auto f : fields) total += extent(f.width);
    if (!lease->slab.create(total, err)) return false;
    Bytes cursor = lease->slab.block.dev_va;
    B::Frozen done{};
    done.embed = lane.embed->va;
    done.head = lane.head->va;
    std::vector<unsigned char> bytes;
    for (auto f : fields) {
        bytes.resize(f.width * chats.size());
        for (size_t k = 0; k < chats.size(); ++k) {
            const auto& n = roots[k]->pages[r.rank][index(f.region)]->tree;
            auto* dst = bytes.data() + k * f.width;
            if (f.indirect) std::memcpy(dst, &n->va, word);
            else if (!valid(n, f.offset + f.width)) return fail(err, "short target tensor");
            else if (!transfer(d, n->va + f.offset, dst, f.width, false, err)) return false;
        }
        if (!transfer(d, cursor, bytes.data(), bytes.size(), true, err)) return false;
        if (f.region != Region::metadata) done.address[index(f.region)] = cursor;
        else if (f.offset) done.phase = cursor;
        else done.limits = cursor;
        cursor += extent(f.width);
    }
    done.lease = lease;
    out = std::move(done);
    return true;
}


// A mapped directory has fixed child offsets followed by one logical index.
// All offsets are byte offsets of device VA fields. Only cold block/group
// siblings may be shared. Tail directories are always cloned in full.
enum class Axis { fixed, block, group, ring };
struct Path {
    std::vector<Bytes> prefix;
    Axis axis{Axis::fixed};
    Bytes base{};
    std::vector<Bytes> offsets(dc::Row x, const sp::Settings& s) const {
        auto result = prefix;
        if (axis == Axis::fixed) return result;
        unsigned item = unsigned(x.position) % sp::Geometry::window;
        if (axis == Axis::block) item = x.block_begin / s.block_rows;
        if (axis == Axis::group) item = x.group_begin / s.compression;
        result.push_back(base > UINT64_MAX - word * item ? UINT64_MAX : base + word * item);
        return result;
    }
};
struct Mapping {
    Path path;
    Node initial;
    bool close_only{};
};
struct Source {
    std::weak_ptr<const B::Node> parent;
    B::Edit edit;
    dc::Row row{};
    unsigned slot{};
    std::uint64_t generation{};
};
inline bool field(const B::Node& n, Bytes off) {
    return !(off % word) && off <= n.bytes && n.bytes - off >= word;
}
inline bool inherit(const Node& n, B::Edit& e, unsigned depth, std::string& err) {
    if (!valid(n) || depth > 32) return fail(err, "invalid or cyclic writable tree");
    for (const auto& [off, child] : n->children) {
        if (!field(*n, off)) return fail(err, "bad child field");
        if (!inherit(child, e.children[off], depth + 1, err)) return false;
    }
    return true;
}

template<class Rank>
bool dspine2_write_set(Rank& r, Region region, const B::Page& parent, dc::Row row,
                       B::Edit& out, std::string& err) {
    auto& lane = r.dspine2_target;
    auto* g = lane.group;
    const auto j = index(region);
    if (!g || j >= regions || r.rank >= 4 || parent.rank != r.rank || parent.region != region ||
        !valid(parent.tree) || !valid_row(g->cfg, row) || parent.position != row.position)
        return fail(err, "bad write-set source");
    auto* root = g->live(parent.slot);
    if (!root || root->generation != parent.generation || root->position + row.node != row.position ||
        (!row.node && root->pages[r.rank][j].get() != &parent))
        return fail(err, "stale write-set root");
    auto& saved = lane.sources[j];
    saved = {};
    B::Edit edit;
    const auto& rules = lane.mappings[j];
    if (rules.empty() || (region != Region::kv_pages && region != Region::global20)) {
        if (!inherit(parent.tree, edit, 0, err)) return false;
    }
    for (const auto& rule : rules) {
        if (rule.close_only && !row.closes_group) continue;
        auto path = rule.path.offsets(row, g->cfg);
        if (path.empty() || path.size() > 32) return fail(err, "invalid mapping path");
        auto src = parent.tree;
        auto* dst = &edit;
        for (size_t k = 0; k < path.size(); ++k) {
            const auto off = path[k];
            if (!field(*src, off)) return fail(err, "mapping outside directory");
            auto it = src->children.find(off);
            const bool fresh = it == src->children.end();
            Bytes link{};
            if (!transfer(r.card.dev(), src->va + off, &link, word, false, err)) return false;
            dst = &dst->children[off];
            if (fresh) {
                if (link || k + 1 != path.size() || !valid(rule.initial) ||
                    (dst->initial && dst->initial != rule.initial) ||
                    (rule.path.axis == Axis::block && unsigned(row.position) != row.block_begin) ||
                    (rule.path.axis == Axis::group && !rule.close_only &&
                     unsigned(row.position) != row.group_begin))
                    return fail(err, "nonzero, uninitialized or missing inherited mapping");
                src = dst->initial = rule.initial;
            } else {
                if (!valid(it->second) || it->second->va != link)
                    return fail(err, "stale directory VA");
                src = it->second;
            }
        }
        if (!inherit(src, *dst, unsigned(path.size()), err)) return false;
    }
    saved = {parent.tree, edit, row, parent.slot, parent.generation};
    out = std::move(edit);
    return true;
}

// One-row recipes use only relative operands. No cached live tensor or MME
// binding survives relocation. Model coefficients remain on the rank.
enum class Space { page, arena, weight };
struct Operand {
    Space space{};
    Region region{};
    Path path{};
    Bytes offset{};
    DsShape shape{};
    Type type{};
    Node weight{};
    bool ring_row{};
};
enum class Collective { none, sum, gather };
struct Exchange {
    Collective kind{};
    Bytes offset{};
    unsigned floats{}; // per rank, in place at offset
    bool operator==(const Exchange&) const = default;
};
enum class When { always, closing, partial };
template<class Api>
struct Instruction {
    typename Api::Spec op{};
    std::vector<Operand> args;
    When when{};
};
template<class Api>
struct Segment {
    std::vector<Instruction<Api>> local;
    typename Api::Options options{};
    Exchange after{};
};
template<class Api>
struct Lane {
    using Transport = Api;
    Group* group{};
    Node embed, head;
    std::array<std::vector<Mapping>, regions> mappings{};
    std::array<Source, regions> sources{};
    std::vector<Segment<Api>> program;
    Bytes arena_bytes{}, logits_offset{};
};
#if BANZ_DSPINE2_HAS_GAUDI  // banz_dsv41_dspine2_port_core.hpp: the Gaudi headers are in
struct Direct : Gaudi {
    using Spec = ge::ChainOpSpec;
    using Options = ge::ChainBuildOptions;
    static bool normal(const Spec& op) { return op.kind == ge::ChainOpKind::kNormal; }
    static bool tpc(const Spec& op) { return op.engine_group == ge::kScalGroupTpc; }
    static bool mme(const Spec& op) { return op.engine_group == ge::kScalGroupMme; }
};
using DirectLane = Lane<Direct>;
#endif

struct Slice { Bytes va, bytes; };
using Paths = std::map<std::vector<Bytes>, Slice>;
using Private = std::array<Paths, regions>;

// Recover the selected descendants after Backend::duplicate has rebased
// them. The backend passes only root VAs, never writable parent descriptors.
template<class Dev>
bool collect(Dev& dev, const Node& src, const B::Edit& edit, Bytes va,
             std::vector<Bytes>& path, Paths& out, const Protected& protected_va, std::string& err) {
    if (!valid(src) || !va || va > UINT64_MAX - src->bytes ||
        protected_va.overlaps(va, src->bytes))
        return fail(err, "uncloned destination");
    out.emplace(path, Slice{va, src->bytes});
    for (const auto& [off, child] : edit.children) {
        Bytes link{};
        if (!field(*src, off) || !transfer(dev, va + off, &link, word, false, err)) return false;
        const auto& original = child.initial ? child.initial : src->children.at(off);
        path.push_back(off);
        if (!collect(dev, original, child, link, path, out, protected_va, err)) return false;
        path.pop_back();
    }
    return true;
}

inline bool fits(Slice s, Bytes offset, Bytes n) {
    return s.va && n && offset <= s.bytes && n <= s.bytes - offset;
}
inline bool address(const Operand& a, const Private& pages, Slice arena, const sp::Settings& cfg,
                    dc::Row row, Bytes& va, std::string& err) {
    Slice s{};
    if (a.space == Space::arena) s = arena;
    else if (a.space == Space::weight) {
        if (!valid(a.weight)) return fail(err, "missing row weight");
        s = {a.weight->va, a.weight->bytes};
    } else {
        if (index(a.region) >= regions) return fail(err, "unknown row region");
        const auto& paths = pages[index(a.region)];
        auto it = paths.find(a.path.offsets(row, cfg));
        if (it == paths.end()) return fail(err, "operand outside private write set");
        s = it->second;
    }
    const auto [w,h,b] = a.shape;
    if (!w || !h || b != (a.type == Type::bf16 ? 2u : 4u) || Bytes(w)*h > UINT64_MAX / b)
        return fail(err, "invalid row tensor shape");
    const Bytes n = Bytes(w)*h*b;
    const Bytes ring = a.ring_row ? unsigned(row.position) % sp::Geometry::window : 0;
    if (!fits(s, a.offset, n) || ring > (s.bytes - a.offset - n) / n)
        return fail(err, "row operand exceeds storage");
    va = s.va + a.offset + ring*n;
    return true;
}

template<class Api>
bool relocate(const Segment<Api>& segment, const Private& pages, Slice arena,
              const sp::Settings& cfg, dc::Row row, std::vector<typename Api::Spec>& ops,
              std::string& err) {
    for (const auto& ins : segment.local) {
        if ((ins.when == When::closing && !row.closes_group) ||
            (ins.when == When::partial && row.closes_group)) continue;
        auto op = ins.op;
        if (!Api::normal(op) || ins.args.empty() || !op.tpc.tensors.empty() ||
            op.mme_addr_a || op.mme_addr_b || op.mme_addr_c || op.mme_addr_cout1)
            return fail(err, "prebound or unsupported row operation");
        const bool tpc = Api::tpc(op);
        if (tpc ? !op.tpc.kernel_text_hbm_va :
            (!Api::mme(op) || !op.mme_tmpl || ins.args.size() < 3 || ins.args.size() > 4))
            return fail(err, "missing row kernel or MME template");
        std::array<Bytes,4> mme{};
        for (size_t k = 0; k < ins.args.size(); ++k) {
            const auto& a = ins.args[k];
            Bytes va{};
            if (!address(a, pages, arena, cfg, row, va, err)) return false;
            if (tpc) op.tpc.tensors.push_back(Api::tensor(sp::View{"row", va, a.shape}, a.type));
            else {
                if (k >= 2 && a.space == Space::weight) return fail(err, "MME weight destination");
                mme[k] = va;
            }
        }
        if (!tpc) {
            op.mme_addr_a = mme[0];
            op.mme_addr_b = mme[1];
            op.mme_addr_c = mme[2];
            op.mme_addr_cout1 = mme[3];
            op.mme_b2b_footprint_valid = false;
        }
        ops.push_back(std::move(op));
    }
    return !ops.empty() || fail(err, "empty private segment");
}


template<class Crew>
bool exchange(Crew& c, const std::array<Slice,4>& arena, Exchange ex, std::string& err) {
    if (ex.kind == Collective::none) return true;
    const bool gather = ex.kind == Collective::gather;
    const Bytes n = Bytes(ex.floats) * sizeof(float);
    for (auto s : arena)
        if (ex.offset < 256 || !fits(s, ex.offset, gather ? 4*n : n))
            return fail(err, "invalid private TP4 exchange");
    std::vector<float> result(size_t(ex.floats) * (gather ? 4 : 1)), part(ex.floats);
    for (unsigned i = 0; i < 4; ++i) {
        auto& dev = c.ranks()[i]->card.dev();
        if (!transfer(dev, arena[i].va + ex.offset, part.data(), n, false, err)) return false;
        if (gather) std::copy(part.begin(), part.end(), result.begin() + size_t(i)*ex.floats);
        else if (!i) result = part;
        else for (unsigned k = 0; k < ex.floats; ++k) result[k] += part[k];
    }
    for (unsigned i = 0; i < 4; ++i)
        if (!transfer(c.ranks()[i]->card.dev(), arena[i].va + ex.offset, result.data(),
                      result.size()*sizeof(float), true, err)) return false;
    return true;
}

template<class Rank>
bool private_pages(Rank& r, const std::array<Bytes,regions>& va, dc::Row row,
                   Private& pages, unsigned slot, std::string& err) {
    auto& lane = r.dspine2_target;
    std::vector<Bytes> path;
    Protected protected_va;
    if (!lane.group->protect(r.rank, protected_va)) return fail(err, "invalid live tree");
    for (const auto& seg : lane.program)
        for (const auto& ins : seg.local)
            for (const auto& a : ins.args)
                if (a.space == Space::weight && (!valid(a.weight) ||
                    protected_va.overlaps(a.weight->va, a.weight->bytes)))
                    return fail(err, "missing weight or weight aliases live state");
    for (const auto& source : lane.sources)
        if (!protected_va.add(source.parent.lock())) return fail(err, "expired private source");
    for (const auto& rules : lane.mappings)
        for (const auto& rule : rules)
            if (rule.initial && !protected_va.add(rule.initial)) return fail(err, "bad mapping template");
    std::map<Bytes,Bytes> spans;
    for (unsigned j = 0; j < regions; ++j) {
        const auto& source = lane.sources[j];
        auto* live = lane.group->live(slot);
        const auto& x = source.row;
        if (!live || source.slot != slot || source.generation != live->generation ||
            x.token != row.token || x.position != row.position || x.node != row.node ||
            !va[j] || va[j] == live->pages[r.rank][j]->tree->va)
            return fail(err, "private row source mismatch");
        if (!collect(r.card.dev(), source.parent.lock(), source.edit, va[j], path, pages[j], protected_va, err))
            return false;
        for (const auto& kv : pages[j]) {
            const auto s = kv.second;
            auto it = spans.lower_bound(s.va);
            if ((it != spans.end() && it->first < s.va + s.bytes) ||
                (it != spans.begin() && std::prev(it)->second > s.va))
                return fail(err, "overlapping private bindings");
            spans.emplace_hint(it, s.va, s.va + s.bytes);
        }
    }
    return true;
}

// The first 256 arena bytes are reserved for the one-row input. The plan
// writes the full FP32 head, using a final all-gather for vocabulary shards.
struct Input {
    Token token;
    std::int32_t position;
    unsigned block_begin, group_begin, ring_row, closes_group;
};
static_assert(sizeof(Input) == 24);

template<class Crew>
bool dspine2_private_step(Crew& c, const B::Destinations& dest, dc::Row row,
                          B::Predictions& ids, std::vector<float>* logits, std::string& err) try {
    ids.fill(-1);
    if (logits) logits->clear();
    auto* g = group_of(c);
    if (!g || !valid_row(g->cfg, row)) return fail(err, "bad private TP4 row");
    auto&& ranks = c.ranks();
    auto& first = ranks[0]->dspine2_target;
    using Api = typename std::remove_reference_t<decltype(first)>::Transport;
    using Dev = std::remove_reference_t<decltype(ranks[0]->card.dev())>;
    const auto count = first.program.size();
    const auto& cfg = g->cfg;
    if (!count) return fail(err, "one-row backbone not installed");
    std::array<Private,4> pages;
    std::array<Slice,4> arena{};
    std::array<std::unique_ptr<Allocation<Dev>>,4> allocations;
    const unsigned slot = first.sources.front().slot;
    Input input{row.token,row.position,row.block_begin,row.group_begin,
                unsigned(row.position) % sp::Geometry::window,unsigned(row.closes_group)};
    const Bytes score_bytes = Bytes(cfg.vocab) * sizeof(float);
    std::vector<float> scores(cfg.vocab, std::numeric_limits<float>::quiet_NaN());
    for (unsigned i = 0; i < 4; ++i) {
        auto& r = *ranks[i];
        auto& lane = r.dspine2_target;
        auto& d = r.card.dev();
        if (!d.is_open() || d.poisoned() || lane.program.size() != count || lane.logits_offset < 256 ||
            !fits({1,lane.arena_bytes}, lane.logits_offset, score_bytes))
            return fail(err, "invalid private rank plan " + std::to_string(i));
        if (!private_pages(r, dest[i], row, pages[i], slot, err)) return false;
        allocations[i] = std::make_unique<Allocation<Dev>>(d);
        if (!allocations[i]->create(lane.arena_bytes, err)) return false;
        arena[i] = {allocations[i]->block.dev_va, lane.arena_bytes};
        if (!transfer(d, arena[i].va, &input, sizeof(input), true, err) ||
            !transfer(d, arena[i].va + lane.logits_offset, scores.data(), score_bytes, true, err))
            return false;
    }
    // Transient synchronous chains have no outstanding descriptors to free.
    // Never enter a peer-dependent kernel. Do TP work only between chains.
    for (size_t k = 0; k < count; ++k) {
        std::array<std::vector<typename Api::Spec>,4> ops;
        const auto ex = first.program[k].after;
        for (unsigned i = 0; i < 4; ++i) {
            const auto& seg = ranks[i]->dspine2_target.program[k];
            if (seg.after != ex) return fail(err, "inconsistent TP4 boundary");
            if (!relocate(seg, pages[i], arena[i], cfg, row, ops[i], err)) return false;
        }
        for (unsigned i = 0; i < 4; ++i) {
            auto& d = ranks[i]->card.dev();
            const auto& opt = ranks[i]->dspine2_target.program[k].options;
            if (!d.launch_temp_chain_sync(ops[i], opt, &err, 5000.0) || d.poisoned() ||
                !d.compute_done(d.compute_cg_target())) {
                std::string why;
                const auto target = d.compute_cg_target();
                if (!d.poisoned() && target && !d.wait_compute_cg(target, 5000.0, &why))
                    d.mark_poisoned();
                return fail(err, "private segment " + std::to_string(k) + " rank " +
                            std::to_string(i) + " failed: " + err + " " + why);
            }
        }
        if (!exchange(c, arena, ex, err)) return false;
    }
    if (row.terminal) return true;
    B::Predictions pending{};
    std::vector<float> merged;
    for (unsigned i = 0; i < 4; ++i) {
        auto& r = *ranks[i];
        if (!transfer(r.card.dev(), arena[i].va + r.dspine2_target.logits_offset,
                      scores.data(), score_bytes, false, err)) return false;
        if (std::any_of(scores.begin(), scores.end(), [](float v) { return std::isnan(v); }))
            return fail(err, "incomplete or NaN target logits");
        pending[i] = dc::greedy(scores);
        if (pending[i] < 0 || pending[i] != pending[0])
            return fail(err, "invalid or disagreeing target prediction on rank " + std::to_string(i));
        if (!i && logits) merged = scores;
    }
    ids = pending;
    if (logits) logits->swap(merged);
    return true;
} catch (const std::exception& e) {
    return fail(err, std::string("private row exception: ") + e.what());
}

// Ordinary decode and prefill append with exactly the same bindings and vote
// as verification. The caller already owns the group lock through the swap.
template<class Crew>
bool decode(Crew& c, B& backend, const sp::Chat& chat, Token& next,
            std::vector<float>* logits, std::string& err) {
    next = -1;
    if (logits) logits->clear();
    auto* live = backend.live(c, chat.slot);
    if (!live || !live->matches(chat)) return fail(err, "stale decode root");
    const auto& cfg = group_of(c)->cfg;
    const auto p = unsigned(chat.position);
    dc::Row row{0,chat.anchor,1,chat.position,p - p % cfg.block_rows,p - p % cfg.compression,
                p % cfg.compression == cfg.compression - 1,chat.anchor == cfg.eos};
    B::Slot child = *live;
    Writes<B::Page> writes{};
    struct Drain {
        Crew& c;
        B& b;
        bool armed{true};
        ~Drain() { if (armed) b.drain(c); }
    } drain{c,backend};
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < regions; ++j) {
            auto q = backend.clone(*c.ranks()[i], Region(j), *live->pages[i][j], row, err);
            if (!q) return false;
            writes[i][j] = q.get();
            child.pages[i][j] = std::move(q);
        }
    Token id = -1;
    std::vector<float> scores;
    if (!backend.append(c, chat.slot, writes, row, id, logits ? &scores : nullptr, err) ||
        !backend.fence(c, err)) return false;
    drain.armed = false;
    ++child.position;
    dc::Result path{};
    path.count = 1;
    path.bonus = id;
    path.stopped = row.terminal || id == cfg.eos;
    for (auto& r : c.ranks())
        if (!backend.vote(*r, chat, child, path, err)) return false;
    std::swap(*live, child);
    next = id;
    if (logits) logits->swap(scores);
    return true;
}
} // namespace banz::dsv41::dspine2::target

// The backend's hooks reach these by ADL only (it is defined before this file). The two that take a Rank are found
// through session::Rank; the two that take only the crew through ChatCrew's namespace. Fully qualified, so no nested
// namespace of the same name in either one can capture the lookup.
namespace banz::dsv41::session {
using ::banz::dsv41::dspine2::target::dspine2_resolve;
using ::banz::dsv41::dspine2::target::dspine2_write_set;
} // namespace banz::dsv41::session

namespace banz::core::session {
using ::banz::dsv41::dspine2::target::dspine2_live;
using ::banz::dsv41::dspine2::target::dspine2_private_step;
} // namespace banz::core::session

