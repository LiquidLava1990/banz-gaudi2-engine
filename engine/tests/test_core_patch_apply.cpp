// Core patch writer (engine/include/banz/core/chain/patch_apply.hpp) against the frozen patch writers of the two
// step chains it replaces (copied below as they were at 21f1bf0):
//   dd:   DeepSeek decode chain, flat tags, expert slot tables, the direct RX flags word (addend | value).
//   q4:   Qwen4 decode chain, global and per-layer values, delta patching against the last values.
// Every case: random sites (unset and past-the-end offsets, tags with and without a value, bad expert slots) and
// random values, the same image patched by the frozen writer and by the chain's table; the bytes, the result and
// (when the patch went through) the count must be equal. A refused patch counts nothing in the core form (the
// frozen DeepSeek writers had added the sites of the image before the refused one); checked as its own line.
// Control: one site written one more time with a changed value differs, so the comparison sees a change.
#include "banz/core/chain/patch_apply.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"
#include "qwen4_patch_resolve.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    if (!ok) std::printf("[FAIL] %s\n", what.c_str());
}

struct Rng {
    uint64_t s;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t below(uint32_t n) noexcept { return n == 0u ? 0u : static_cast<uint32_t>(next() % n); }
    bool     one_in(uint32_t n) noexcept { return below(n) == 0u; }
};

constexpr size_t   kImg     = 512u;
constexpr uint32_t kBad     = 0xFFFFFFFFu;
constexpr int      kRounds  = 400;

uint32_t rand_off(Rng& r) {
    if (r.one_in(97u)) return kBad;
    if (r.one_in(89u)) return static_cast<uint32_t>(kImg - 2u + r.below(8u));  // past the end
    return r.below(static_cast<uint32_t>(kImg / 4u)) * 4u;
}

template <class Site>
void rand_common(Rng& r, Site& s, uint16_t tag_count) {
    s.tag       = static_cast<decltype(s.tag)>(r.below(tag_count));
    s.offset_lo = rand_off(r);
    s.offset_hi = rand_off(r);
    s.addend    = static_cast<int64_t>(r.below(1u << 20u)) - (1 << 19);
}

std::vector<uint8_t> rand_img(Rng& r) {
    std::vector<uint8_t> img(kImg);
    for (auto& b : img) b = static_cast<uint8_t>(r.next());
    return img;
}

// ---- frozen writers (21f1bf0), one per step chain ----

namespace ds = ::banz::dsv41;

// (the image __restrict__, so the speed check below has the faster form to beat)
bool frozen_dd_image(uint8_t* __restrict__ img, size_t img_bytes, const std::vector<ds::EcbPatchSite>& sites,
                     const ds::EcbPatchValues& vals, size_t* patched_count) noexcept {
    size_t cnt = 0u;
    for (const ds::EcbPatchSite& site : sites) {
        const size_t tidx = static_cast<size_t>(site.tag);
        if (tidx >= ds::EcbPatchValues::kN || !vals.has[tidx]) continue;
        if (site.is_srf) {
            if (site.offset_lo == kBad || static_cast<size_t>(site.offset_lo) + 4u > img_bytes) return false;
            const uint32_t w = vals.srf[tidx];
            std::memcpy(img + site.offset_lo, &w, sizeof(w));
            ++cnt;
        } else {
            if (site.offset_lo == kBad || site.offset_hi == kBad ||
                static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                return false;
            }
            uint64_t base_va = vals.va[tidx];
            if (site.tag == ds::EcbPatchTag::kPerExpertFp4) {
                if (site.exp_slot >= vals.num_slot_eids || site.exp_kind >= ds::EcbPatchValues::kKinds ||
                    vals.per_expert_vas[site.exp_kind] == nullptr) {
                    return false;
                }
                const int32_t eid = vals.slot_eids[site.exp_slot];
                if (eid < 0 || static_cast<uint32_t>(eid) >= vals.per_expert_count) return false;
                base_va = vals.per_expert_vas[site.exp_kind][static_cast<uint32_t>(eid)];
                if (base_va == 0ULL) return false;
            }
            const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base_va) + site.addend);
            const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
            const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
            std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
            std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
            ++cnt;
        }
    }
    if (patched_count != nullptr) *patched_count += cnt;
    return true;
}

namespace q4 = ::banz::qwen4;

bool frozen_q4_image(uint8_t* img, size_t img_bytes, const std::vector<q4::Qwen4PatchSite>& sites,
                     const q4::Qwen4PatchValues& vals, size_t* patched_count,
                     const q4::Qwen4PatchValues* prev) noexcept {
    size_t cnt = 0u;
    for (const q4::Qwen4PatchSite& site : sites) {
        if (site.is_srf) {
            uint32_t w = 0u;
            if (!q4::resolve_srf(vals, site.tag, w)) continue;
            if (prev != nullptr) {
                uint32_t pw = 0u;
                if (q4::resolve_srf(*prev, site.tag, pw) && pw == w) continue;
            }
            if (site.offset_lo == kBad || static_cast<size_t>(site.offset_lo) + 4u > img_bytes) return false;
            std::memcpy(img + site.offset_lo, &w, sizeof(w));
            ++cnt;
        } else {
            uint64_t base_va = 0ULL;
            if (!q4::resolve_va(vals, site.tag, site.layer_idx, base_va)) continue;
            if (prev != nullptr) {
                uint64_t pva = 0ULL;
                if (q4::resolve_va(*prev, site.tag, site.layer_idx, pva) && pva == base_va) continue;
            }
            if (site.offset_lo == kBad || site.offset_hi == kBad ||
                static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                return false;
            }
            const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base_va) + site.addend);
            const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
            const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
            std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
            std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
            ++cnt;
        }
    }
    if (patched_count != nullptr) *patched_count += cnt;
    return true;
}

// The frozen two image wrapper (DeepSeek form): count added per image, fence always.
template <class Site, class Img>
bool frozen_two(uint8_t* tpc, size_t tb, const std::vector<Site>& ts, uint8_t* mme, size_t mb,
                const std::vector<Site>& ms, size_t* count, Img img_fn) {
    if (tpc != nullptr && !ts.empty() && !img_fn(tpc, tb, ts, count)) return false;
    if (mme != nullptr && !ms.empty() && !img_fn(mme, mb, ms, count)) return false;
    return true;
}

// ---- comparison of one case ----

struct Tally {
    int cases = 0, ok = 0, refused = 0, refused_count_diff = 0;
};

template <class Table, class Old, class New>
void compare_case(const char* name, Rng& r, const Table& table, Old old_apply, New new_apply, Tally& t) {
    std::vector<uint8_t> tpc_a = rand_img(r), mme_a = rand_img(r);
    std::vector<uint8_t> tpc_b = tpc_a, mme_b = mme_a;
    const bool with_mme = !r.one_in(5u);
    size_t     ca = 7u, cb = 7u;
    const bool ra = old_apply(tpc_a.data(), tpc_a.size(), table, with_mme ? mme_a.data() : nullptr, mme_a.size(), &ca);
    const bool rb = new_apply(tpc_b.data(), tpc_b.size(), table, with_mme ? mme_b.data() : nullptr, mme_b.size(), &cb);
    ++t.cases;
    const bool same_bytes = tpc_a == tpc_b && mme_a == mme_b;
    check(ra == rb, std::string(name) + ": same result, case " + std::to_string(t.cases));
    check(same_bytes, std::string(name) + ": same bytes, case " + std::to_string(t.cases));
    if (ra && rb) {
        check(ca == cb, std::string(name) + ": same count, case " + std::to_string(t.cases));
        ++t.ok;
    } else {
        ++t.refused;
        check(cb == 7u, std::string(name) + ": a refused patch counts nothing, case " + std::to_string(t.cases));
        t.refused_count_diff += (ca != cb) ? 1 : 0;
    }
}

void report(const char* name, const Tally& t) {
    std::printf("[info] %s: %d cases, %d patched, %d refused (frozen count differed on %d refused)\n", name, t.cases,
                t.ok, t.refused, t.refused_count_diff);
    check(t.ok > kRounds / 4 && t.refused > 0, std::string(name) + ": both patched and refused cases seen");
}

// ---- per chain random tables and values ----

void run_dd(Rng& r) {
    Tally                 t;
    std::vector<uint64_t> tabs[ds::EcbPatchValues::kKinds];
    for (int round = 0; round < kRounds; ++round) {
        ds::EcbPatchTable  table;
        ds::EcbPatchValues v;
        const uint16_t     ntag = static_cast<uint16_t>(ds::EcbPatchTag::kCount) + 1u;
        for (int i = 0, n = 1 + static_cast<int>(r.below(24u)); i < n; ++i) {
            ds::EcbPatchSite s;
            rand_common(r, s, ntag);
            s.is_srf   = r.one_in(4u);
            s.exp_slot = static_cast<uint8_t>(r.below(static_cast<uint32_t>(v.slot_eids.size()) + 2u));
            s.exp_kind = static_cast<uint8_t>(r.below(ds::EcbPatchValues::kKinds + 1u));
            (r.one_in(3u) ? table.mme_sites : table.tpc_sites).push_back(s);
        }
        for (size_t k = 0; k < ds::EcbPatchValues::kN; ++k) {
            v.has[k] = !r.one_in(4u);
            v.va[k]  = r.next();
            v.srf[k] = static_cast<uint32_t>(r.next());
        }
        const uint32_t nexp = 1u + r.below(8u);
        for (auto& tab : tabs) {
            tab.assign(nexp, 0ULL);
            for (auto& a : tab) a = r.one_in(15u) ? 0ULL : r.next();
        }
        for (size_t k = 0; k < ds::EcbPatchValues::kKinds; ++k) v.per_expert_vas[k] = r.one_in(20u) ? nullptr : tabs[k].data();
        v.per_expert_count = nexp;
        v.num_slot_eids    = r.below(static_cast<uint32_t>(v.slot_eids.size()) + 1u);
        for (auto& e : v.slot_eids) e = static_cast<int32_t>(r.below(nexp + 2u)) - 1;
        auto old_apply = [&](uint8_t* a, size_t ab, const ds::EcbPatchTable& tb, uint8_t* m, size_t mb, size_t* c) {
            return frozen_two(a, ab, tb.tpc_sites, m, mb, tb.mme_sites, c,
                              [&](uint8_t* i, size_t b, const auto& s, size_t* cc) { return frozen_dd_image(i, b, s, v, cc); });
        };
        auto new_apply = [&](uint8_t* a, size_t ab, const ds::EcbPatchTable& tb, uint8_t* m, size_t mb, size_t* c) {
            return tb.apply(a, ab, m, mb, v, c);
        };
        compare_case("dd", r, table, old_apply, new_apply, t);
    }
    report("dd", t);
}

q4::Qwen4PatchValues rand_q4_values(Rng& r) {
    q4::Qwen4PatchValues v;
    for (uint16_t k = 1u; k < static_cast<uint16_t>(q4::Qwen4PatchTag::kCount); ++k) {
        if (r.one_in(4u)) continue;
        const auto tag = static_cast<q4::Qwen4PatchTag>(k);
        if (r.one_in(2u)) v.set_va(tag, r.next());
        if (r.one_in(2u)) v.set_srf(tag, static_cast<uint32_t>(r.next()));
    }
    for (uint32_t l = 0; l < q4::kQwen4DirectNumLayers; ++l) {
        if (r.one_in(3u)) v.set_gdn_conv(l, r.one_in(9u) ? 0ULL : r.next(), r.next());
        if (r.one_in(3u)) v.set_qsa_kv(l, r.next(), r.one_in(9u) ? 0ULL : r.next(), r.next(), r.next());
        if (r.one_in(3u)) v.set_qsa_idx_kv(l, r.next(), r.next());
    }
    return v;
}

void run_q4(Rng& r) {
    Tally t;
    for (int round = 0; round < kRounds; ++round) {
        q4::Qwen4PatchTable table;
        const uint16_t      ntag = static_cast<uint16_t>(q4::Qwen4PatchTag::kCount);
        for (int i = 0, n = 1 + static_cast<int>(r.below(24u)); i < n; ++i) {
            q4::Qwen4PatchSite s;
            rand_common(r, s, ntag);
            s.is_srf    = r.one_in(4u);
            s.layer_idx = r.one_in(4u) ? q4::kQwen4DirectGlobalPatchLayer
                                       : static_cast<uint16_t>(r.below(q4::kQwen4DirectNumLayers + 2u));
            (r.one_in(3u) ? table.mme_sites : table.tpc_sites).push_back(s);
        }
        const q4::Qwen4PatchValues v = rand_q4_values(r);
        q4::Qwen4PatchValues       p = r.one_in(2u) ? v : rand_q4_values(r);
        if (r.one_in(2u)) p.set_va(static_cast<q4::Qwen4PatchTag>(1u + r.below(ntag - 1u)), r.next());
        const q4::Qwen4PatchValues* prev = r.one_in(3u) ? nullptr : &p;
        // The frozen Qwen4 wrapper: local count added at the end, fence when something was written.
        auto old_apply = [&](uint8_t* a, size_t ab, const q4::Qwen4PatchTable& tb, uint8_t* m, size_t mb, size_t* c) {
            size_t local = 0u;
            if (a != nullptr && !tb.tpc_sites.empty() && !frozen_q4_image(a, ab, tb.tpc_sites, v, &local, prev)) return false;
            if (m != nullptr && !tb.mme_sites.empty() && !frozen_q4_image(m, mb, tb.mme_sites, v, &local, prev)) return false;
            *c += local;
            return true;
        };
        auto new_apply = [&](uint8_t* a, size_t ab, const q4::Qwen4PatchTable& tb, uint8_t* m, size_t mb, size_t* c) {
            return tb.apply(a, ab, m, mb, v, c, prev);
        };
        compare_case("q4", r, table, old_apply, new_apply, t);
    }
    report("q4", t);
}

// Control: the comparison sees one changed word.
void run_control(Rng& r) {
    ds::EcbPatchTable  table;
    ds::EcbPatchValues v;
    ds::EcbPatchSite   s;
    s.tag       = static_cast<ds::EcbPatchTag>(1u);
    s.offset_lo = 8u;
    s.offset_hi = 12u;
    table.tpc_sites.push_back(s);
    v.set_va(s.tag, 0x1122334455667788ULL);
    std::vector<uint8_t> a = rand_img(r), b = a;
    size_t               ca = 0u, cb = 0u;
    const bool           ok = table.apply(a.data(), a.size(), nullptr, 0u, v, &ca);
    v.set_va(s.tag, 0x1122334455667789ULL);
    (void)table.apply(b.data(), b.size(), nullptr, 0u, v, &cb);
    check(ok && ca == 1u && a != b, "control: a changed value changes the bytes");
}

template <class Fn>
double apply_ns(Fn fn) {
    double best = 1e30;
    for (int round = 0; round < 9; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) fn();
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        best            = std::min(best, ns / 2000.0);
    }
    return best;
}

// Speed: the core writer is no slower than the frozen decode writer (which takes the image __restrict__) on one full
// table (510 address sites, every tag set, every expert slot resolved): best of 9 rounds of 2000 applies; at most
// 1.25x (12-24: 3.07 against 1.54 us, the image written without restrict made every site and value field reload
// after each 4 byte write).
void run_dd_speed(Rng& r) {
    ds::EcbPatchTable     table;
    ds::EcbPatchValues    v;
    constexpr uint32_t    kExperts = 8u;
    const uint32_t        kinds    = static_cast<uint32_t>(ds::EcbPatchValues::kKinds);
    const uint32_t        slots    = static_cast<uint32_t>(v.slot_eids.size());
    std::vector<uint8_t>  tpc(64u * 1024u), mme(64u * 1024u);
    std::vector<uint64_t> vas(size_t(kinds) * kExperts);
    for (int i = 0; i < 510; ++i) {
        ds::EcbPatchSite s;
        s.tag       = static_cast<ds::EcbPatchTag>(1u + r.below(static_cast<uint32_t>(ds::EcbPatchTag::kCount) - 1u));
        s.offset_lo = r.below(static_cast<uint32_t>(tpc.size() / 8u)) * 8u;
        s.offset_hi = s.offset_lo + 4u;
        s.addend    = static_cast<int64_t>(r.below(4096u));
        s.exp_slot  = static_cast<uint8_t>(r.below(slots));
        s.exp_kind  = static_cast<uint8_t>(r.below(kinds));
        (i % 4 == 0 ? table.mme_sites : table.tpc_sites).push_back(s);
    }
    for (size_t k = 0; k < ds::EcbPatchValues::kN; ++k) {
        v.has[k] = true;
        v.va[k]  = r.next() | 1u;
    }
    for (auto& a : vas) a = r.next() | 1u;
    for (uint32_t k = 0; k < kinds; ++k) v.per_expert_vas[k] = &vas[size_t(k) * kExperts];
    for (auto& e : v.slot_eids) e = static_cast<int32_t>(r.below(kExperts));
    v.per_expert_count  = kExperts;
    v.num_slot_eids     = slots;
    size_t       c      = 0u;
    const double old_ns = apply_ns([&] {
        (void)frozen_dd_image(tpc.data(), tpc.size(), table.tpc_sites, v, &c);
        (void)frozen_dd_image(mme.data(), mme.size(), table.mme_sites, v, &c);
        std::atomic_thread_fence(std::memory_order_release);
    });
    const double new_ns = apply_ns([&] { (void)table.apply(tpc.data(), tpc.size(), mme.data(), mme.size(), v, &c); });
    std::printf("[info] dd speed: frozen %.0f ns, core %.0f ns an apply (510 sites, %zu written)\n", old_ns, new_ns, c);
    check(c > 0u && new_ns <= old_ns * 1.25, "dd speed: the core writer within 1.25x of the frozen one");
}

}  // namespace

int main() {
    Rng r{0xC0E5A11ULL};
    run_dd(r);
    run_q4(r);
    run_control(r);
    run_dd_speed(r);
    std::printf("core_patch_apply: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
