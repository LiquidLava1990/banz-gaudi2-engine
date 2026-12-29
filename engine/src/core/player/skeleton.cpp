// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/skeleton.hpp"

#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <sstream>

namespace banz::core::player {
namespace {

constexpr uint32_t kMostLaunches = 100000u;

struct Buffer {
    uint64_t va = 0u, bytes = 0u;
    bool     chip = false;
};

bool count_of(const std::string& text, uint64_t most, uint64_t& out) {
    if (text.empty() || text.size() > 12u || text.find_first_not_of("0123456789") != std::string::npos) return false;
    return (out = std::strtoull(text.c_str(), nullptr, 10)) <= most;
}

// "4,1" or "6656x256": up to five numbers above 0.
bool counts_of(const std::string& text, char at, std::array<uint32_t, 5>& out, size_t& n) {
    std::istringstream in(text);
    n = 0u;
    for (std::string one; std::getline(in, one, at); ++n) {
        uint64_t v = 0u;
        if (n == out.size() || !count_of(one, UINT32_MAX, v) || v == 0u) return false;
        out[n] = static_cast<uint32_t>(v);
    }
    return n > 0u;
}

bool matrix_type(const std::string& name, ge::MmeDType& out) {
    static const std::map<std::string, ge::MmeDType> all{{"bf16", ge::MmeDType::BF16}, {"fp8", ge::MmeDType::FP8_143}, {"fp32", ge::MmeDType::FP32}};
    const auto it = all.find(name);
    return it != all.end() && (out = it->second, true);
}

bool tensor_type(const std::string& name, ge::TpcTensorDataType& out) {
    static const std::map<std::string, ge::TpcTensorDataType> all{{"bf16", ge::kTpcDtBf16}, {"fp8", ge::kTpcDtFp8_143}, {"fp32", ge::kTpcDtFp32},
        {"i32", ge::kTpcDtInt32}, {"u32", ge::kTpcDtUint32}, {"u16", ge::kTpcDtUint16}, {"u8", ge::kTpcDtUint8}, {"i8", ge::kTpcDtInt8}};
    const auto it = all.find(name);
    return it != all.end() && (out = it->second, true);
}

// "3" or "m1" as a bit of the wait mask; 0 for no slot.
uint32_t slot_bit(const std::string& text) {
    const bool matrix = !text.empty() && text[0] == 'm';
    uint64_t   n      = 0u;
    if (!count_of(text.substr(matrix ? 1u : 0u), matrix ? 7u : 15u, n)) return 0u;
    return 1u << (n + (matrix ? ge::ChainSyncConfig::kNumTpcSobs : 0u));
}

void name_waits(ge::ChainOpSpec& op, uint32_t slot, uint32_t waits) {
    constexpr uint32_t vector_slots = (1u << ge::ChainSyncConfig::kNumTpcSobs) - 1u;
    using Wait                      = ge::ChainBarrierMode;
    op.flags                        = static_cast<uint8_t>(op.flags | ge::kChainOpExplicitSobSlots);
    op.signal_sob_slot              = static_cast<uint8_t>(slot), op.wait_sob_mask = waits;
    op.wait_before = waits == 0u ? Wait::kNone : (waits & vector_slots) == 0u ? Wait::kWaitMme : waits <= vector_slots ? Wait::kWaitTpc : Wait::kWaitAll;
}

class Reader {
public:
    Reader(const SkeletonHost& host, Skeleton& out) : host_(host), out_(out) {}

    bool read(const std::string& text, std::string* err) {
        std::vector<std::string> lines;
        std::istringstream       in(text);
        for (std::string line; std::getline(in, line);) lines.push_back(line.substr(0u, line.find('#')));
        size_t     at = 0u;
        const bool ok = head(lines, at) && block(lines, at, false) && (out_.launches > 0u || no("no launch")) && (out_.own_waits == 0u || out_.own_waits == out_.launches || no("some launches name their waits, others do not"));
        if (!ok && err != nullptr) *err = "skeleton line " + std::to_string(std::min(at, lines.size() - 1u) + 1u) + ": " + why_;
        return ok;
    }

private:
    bool no(const std::string& why) { return why_ = why, false; }

    static std::vector<std::string> words_of(const std::string& line) {
        std::vector<std::string> w;
        std::istringstream       in(line);
        for (std::string one; in >> one;) w.push_back(one);
        return w;
    }

    bool head(const std::vector<std::string>& lines, size_t& at) {
        while (at < lines.size() && words_of(lines[at]).empty()) ++at;
        if (lines.empty() || at == lines.size() || words_of(lines[at]) != std::vector<std::string>{"skeleton", "1"}) return no("the first line is 'skeleton 1'");
        return ++at, true;
    }

    // Lines up to the end of the text, or up to "end" inside a repeat; `at` stays on a line that is refused.
    bool block(const std::vector<std::string>& lines, size_t& at, bool inside) {
        for (; at < lines.size(); ++at) {
            const std::vector<std::string> w = words_of(lines[at]);
            if (w.empty()) continue;
            if (w[0] == "end" && w.size() == 1u) return inside || no("'end' without 'repeat'");
            if (w[0] != "repeat") {
                if (!line(w)) return false;
                continue;
            }
            uint64_t times = 0u;
            if (w.size() != 2u || !count_of(w[1], kMostLaunches, times) || times == 0u) return no("repeat <N>");
            const size_t first = ++at;
            for (uint64_t i = 0u; i < times; ++i) {
                at = first;
                if (!block(lines, at, true)) return false;
            }
        }
        return !inside || no("a 'repeat' without its 'end'");
    }

    bool line(std::vector<std::string> w) {
        const bool beside = w[0] == "+";
        if (beside) w.erase(w.begin());
        if (w.empty()) return no("a + without a launch");
        if (w[0] == "buffer" && !beside) return buffer(w);
        ge::ChainOpSpec   op{};
        const std::string sync = w.back()[0] == '@' ? w.back() : "";
        if (!sync.empty()) w.pop_back();
        if (w.empty()) return no("waits without a launch");
        if (w[0] == "matrix" ? !matrix(w, op) : w[0] == "kernel" ? !kernel(w, op) : !no("'" + w[0] + "' is no line of a skeleton")) return false;
        if (!sync.empty() && !own_waits(sync.substr(1u), op)) return no("'" + sync + "' is not @<slot>[<<slot>,..] of its engine");
        if (beside && out_.groups.empty()) return no("a + before any launch");
        if (++out_.launches > kMostLaunches) return no("more than " + std::to_string(kMostLaunches) + " launches");
        if (!beside) out_.groups.emplace_back();
        out_.groups.back().push_back(std::move(op));
        return true;
    }

    bool own_waits(const std::string& text, ge::ChainOpSpec& op) {
        const size_t       at    = text.find('<');
        const uint32_t     mine  = slot_bit(text.substr(0u, at));
        const uint32_t     first = op.engine_group == ge::kScalGroupMme ? ge::ChainSyncConfig::kNumTpcSobs : 0u;
        uint32_t           waits = 0u;
        std::istringstream in(at == std::string::npos ? "" : text.substr(at + 1u));
        for (std::string one; std::getline(in, one, ',');) {
            if (slot_bit(one) == 0u) return false;
            waits |= slot_bit(one);
        }
        if (mine == 0u || (mine >> first) == 0u || (first == 0u && mine >= 1u << ge::ChainSyncConfig::kNumTpcSobs)) return false;
        return ++out_.own_waits, name_waits(op, static_cast<uint32_t>(std::countr_zero(mine)) - first, waits), true;
    }

    bool buffer(const std::vector<std::string>& w) {
        Buffer b;
        if (w.size() < 4u || w.size() > 5u || !count_of(w[2], 1ull << 36u, b.bytes) || b.bytes == 0u || (w[3] != "card" && w[3] != "chip")) return no("buffer <name> <bytes> card|chip [<filling>]");
        b.chip = w[3] == "chip";
        const auto [it, fresh] = buffers_.try_emplace(w[1], b);
        if (!fresh) return no("a second buffer " + w[1]);
        if (!host_.place(b.chip, b.bytes, it->second.va, &why_)) return false;
        if (w.size() == 4u) return true;
        return host_.fill && !b.chip ? host_.fill(it->second.va, b.bytes, w[4], &why_) : no("nothing can fill " + w[1]);
    }

    bool place_of(const std::string& text, const Buffer*& b, uint64_t& va) {
        const size_t plus = text.find('+');
        const auto   it   = buffers_.find(text.substr(0u, plus));
        uint64_t     off  = 0u;
        if (it == buffers_.end()) return no("no buffer " + text.substr(0u, plus));
        if (plus != std::string::npos && !count_of(text.substr(plus + 1u), it->second.bytes, off)) return no("no place " + text);
        return b = &it->second, va = it->second.va + off, true;
    }

    bool inside(const Buffer& b, uint64_t lo, uint64_t hi, const std::string& what) {
        return (lo >= b.va && hi <= b.va + b.bytes) || no(what + " lies past its buffer");
    }

    bool matrix(const std::vector<std::string>& w, ge::ChainOpSpec& op) {
        std::array<uint32_t, 5> n{1u, 1u, 1u, 1u, 1u};
        size_t                  dims = 0u;
        ge::MmeShapeKey         key;
        std::string             kind = w.size() == 7u ? w[2] : "";
        if (kind.ends_with('t')) key.trans_b = 1u, kind.pop_back();
        if (w.size() != 7u || !counts_of(w[1], 'x', n, dims) || dims < 3u || dims > 4u || !matrix_type(kind, key.dtype) || !matrix_type(w[3], key.out_dtype)) {
            return no("matrix <M>x<K>x<N>[x<batch>] <in> <out> <A> <B> <C>");
        }
        key.m = n[0], key.k = n[1], key.n = n[2], key.batch = n[3];
        std::array<const Buffer*, 3> in{};
        std::array<uint64_t, 3>      va{};
        for (size_t i = 0u; i < 3u; ++i) {
            if (!place_of(w[4u + i], in[i], va[i])) return false;
        }
        const ge::MmeDescriptorTemplate* t = made(key);
        if (t == nullptr) return false;
        op           = chain::mme_op(t, va[0], va[1], va[2], 0u, -1);
        const auto f = ge::mme_footprint::footprint(*t, va[0], va[1], va[2]);
        const auto fits = [&](uint64_t lo, uint64_t hi) {
            return std::any_of(in.begin(), in.end(), [&](const Buffer* b) { return lo >= b->va && hi <= b->va + b->bytes; });
        };
        for (const auto* spans : {&f.reads, &f.writes}) {
            for (const auto& s : *spans) {
                if (!fits(s.lo, s.hi)) return no("the product lies past its buffers");
            }
        }
        return f.unknown.empty() || no("the product does not tell its memory");
    }

    const ge::MmeDescriptorTemplate* made(const ge::MmeShapeKey& key) {
        const auto kept = shapes_.find(key);
        if (kept != shapes_.end()) return kept->second;
        ge::NativeMmeCompileResult r = ge::compile_gaudi2_mme_descriptor(key);
        if (!r.ok || !ge::validate_gaudi2_mme_desc(r.tmpl, &why_)) return no("no such product: " + r.error + why_), nullptr;
        return shapes_[key] = &out_.templates.emplace_back(std::move(r.tmpl));
    }

    bool kernel(const std::vector<std::string>& w, ge::ChainOpSpec& op) {
        std::array<uint32_t, 5> grid{1u, 1u, 1u, 1u, 1u}, box = grid;
        size_t                  g = 0u, b = 0u;
        KernelAt                at;
        if (w.size() < 6u || w[2] != "grid" || w[4] != "box" || !counts_of(w[3], ',', grid, g) || !counts_of(w[5], ',', box, b) || g != b) {
            return no("kernel <name> grid <n,..> box <n,..> <arg>=<value> ...");
        }
        const binders::KernelArgLayout* layout = binders::LayoutRegistry::builtin().find(w[1]);
        if (layout == nullptr || !host_.kernel(w[1], at)) return no("no kernel " + w[1]);
        op.engine_group           = ge::kScalGroupTpc;
        op.tpc.kernel_text_hbm_va = at.va;
        op.tpc.code_hash          = at.hash;
        op.tpc.small_vlm          = at.small_vlm;
        for (size_t d = 0u; d < 5u; ++d) {
            if (box[d] > grid[d]) return no("a box larger than its grid");
            op.tpc.grid_size[d] = grid[d], op.tpc.box_size[d] = box[d];
        }
        return arguments(*layout, {w.begin() + 6, w.end()}, op.tpc);
    }

    bool arguments(const binders::KernelArgLayout& layout, const std::vector<std::string>& words, ge::TpcLaunchParams& p) {
        std::map<std::string, std::string> given;
        for (const std::string& word : words) {
            const size_t eq = word.find('=');
            if (eq == std::string::npos || !given.emplace(word.substr(0u, eq), word.substr(eq + 1u)).second) return no("'" + word + "' is not <arg>=<value>, once");
        }
        std::string absent;  // tensors may be left out at the end only
        for (const binders::KernelArg& arg : layout.args) {
            const auto it = given.find(arg.name);
            const bool is_tensor = arg.type == binders::ArgType::Tensor;
            if (it == given.end() && !is_tensor) return no(layout.kernel + " wants " + arg.name);
            if (it == given.end()) {
                absent = arg.name;
                continue;
            }
            if (is_tensor && !absent.empty()) return no(layout.kernel + " wants " + absent + " before " + arg.name);
            if (is_tensor ? !tensor(it->second, p) : !scalar(arg.type, it->second, p)) return why_ = arg.name + ": " + why_, false;
            given.erase(it);
        }
        return given.empty() || no(layout.kernel + " has no argument " + given.begin()->first);
    }

    bool scalar(binders::ArgType type, const std::string& text, ge::TpcLaunchParams& p) {
        char* end = nullptr;
        if (type == binders::ArgType::Float) p.srfs.push_back(std::bit_cast<uint32_t>(std::strtof(text.c_str(), &end)));
        else p.srfs.push_back(static_cast<uint32_t>(std::strtoll(text.c_str(), &end, 0)));
        return (!text.empty() && *end == '\0') || no("'" + text + "' is no number");
    }

    bool tensor(const std::string& text, ge::TpcLaunchParams& p) {
        const size_t            one = text.find(':'), two = text.find(':', one + 1u);
        std::array<uint32_t, 5> n{1u, 1u, 1u, 1u, 1u}, step{1u, 0u, 0u, 0u, 0u};
        size_t                  dims = 0u;
        ge::TpcTensorDataType   type{};
        const Buffer*           b  = nullptr;
        uint64_t                va = 0u;
        if (one == std::string::npos || two == std::string::npos || !tensor_type(text.substr(one + 1u, two - one - 1u), type) || !counts_of(text.substr(two + 1u), 'x', n, dims)) {
            return no("<buffer>[+<bytes>]:<type>:<n0>x<n1>..");
        }
        if (!place_of(text.substr(0u, one), b, va)) return false;
        if (b->chip && (type == ge::kTpcDtInt32 || type == ge::kTpcDtUint32)) return no("a tensor of indices has to lie in card memory");
        for (size_t d = 1u; d < dims; ++d) step[d] = step[d - 1u] * n[d - 1u];
        if (dims == 1u) step[1] = n[0];
        p.tensors.push_back(binders::to_block(binders::tensor_nd(va, type, static_cast<uint32_t>(dims - 1u), n, step)));
        uint64_t lo = 0u, hi = 0u;
        if (!ge::chain_record::tpc_tensor_span(p.tensors.back(), lo, hi)) return no("the tensor does not tell its memory");
        return inside(*b, lo, hi, "the tensor");
    }

    const SkeletonHost&                                          host_;
    Skeleton&                                                    out_;
    std::map<std::string, Buffer>                                buffers_;
    std::map<ge::MmeShapeKey, const ge::MmeDescriptorTemplate*> shapes_;
    std::string                                                  why_;
};

}  // namespace

bool read_skeleton(const std::string& text, const SkeletonHost& host, Skeleton& out, std::string* err) {
    out.groups.clear(), out.templates.clear(), out.launches = out.own_waits = 0u;
    return Reader(host, out).read(text, err);
}

std::vector<ge::ChainOpSpec> skeleton_chain(const Skeleton& list) {
    constexpr uint32_t           first_matrix = ge::ChainSyncConfig::kNumTpcSobs;
    std::vector<ge::ChainOpSpec> ops;
    uint32_t                     before = 0u;  // the slots of the group before; groups take turns in two halves of the slots
    for (size_t g = 0u; g < list.groups.size(); ++g) {
        uint32_t here = 0u, vectors = 0u, matrices = 0u;
        for (ge::ChainOpSpec op : list.groups[g]) {
            if (list.own_waits == 0u) {
                const bool     matrix = op.engine_group == ge::kScalGroupMme;
                const uint32_t half   = matrix ? 4u : 8u;
                const uint32_t slot   = uint32_t(g % 2u) * half + (matrix ? matrices : vectors)++ % half;
                name_waits(op, slot, before);
                here |= 1u << (slot + (matrix ? first_matrix : 0u));
            }
            ops.push_back(std::move(op));
        }
        before = here;
    }
    return ops;
}

}  // namespace banz::core::player
