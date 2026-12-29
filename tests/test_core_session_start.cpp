// SPDX-License-Identifier: Apache-2.0
// What banz/core/session does with a made up card around its weights (card_start.hpp, sum_cast.hpp): the chain sync and
// its slab room, blocks of FP8 made plain, nibble tiles turned once each, and the half width sum's casts.
#include "banz/core/session/card_start.hpp"
#include "banz/core/session/sum_cast.hpp"
#include "core_session_host_card.hpp"
#include "core_session_toy.hpp"

#include <cstdlib>
#include <map>

namespace cs = banz::core::session;
using toy::check;

namespace starttoy {

using hosttoy::at, hosttoy::va_of;

uint64_t base_of(const ge::BlockTpcTensor& t) { return uint64_t(t.base_addr_high) << 32u | t.base_addr_low; }

// Every launch is kept; a two way cast (first word 1: to BF16) runs on the host.
struct Dev : hosttoy::Dev {
    bool                             chains_ready = false, sync_ok = true, slabs_ok = true, prepares = true;
    uint64_t                         slab_bytes = 0u, epoch = 1u;
    int                              fail_at = -1;
    std::vector<ge::TpcLaunchParams> ran, kept;
    uint32_t                         prepared = 0u, freed = 0u;

    bool has_qman_chain_sync() const { return chains_ready; }
    bool init_chain_sync(std::string* err) { return sync_ok ? (chains_ready = true) : (*err = "toy sync", false); }
    bool reserve_chain_slabs(uint64_t bytes, uint64_t, std::string* err) {
        return slabs_ok ? (slab_bytes = bytes, true) : (*err = "toy slabs", false);
    }
    uint64_t kernel_epoch() const { return epoch; }
    bool     launch_tpc_sync(const ge::TpcLaunchParams& p, std::nullptr_t, std::string* err) {
        if (int(ran.size()) == fail_at) return (*err = "toy launch", false);
        ran.push_back(p);
        if (p.srfs.size() != 2u) return true;
        const size_t n    = size_t(p.tensors[3].dim_0_size) * p.tensors[3].dim_1_size;
        auto*        wide = reinterpret_cast<float*>(at(base_of(p.tensors[3])));
        auto*        half = reinterpret_cast<uint16_t*>(at(base_of(p.tensors[0])));
        for (size_t i = 0; i < n; ++i) {
            if (p.srfs[0] == 1u) half[i] = banz::core::scalar::f32_to_bf16_rne(wide[i]);
            else wide[i] = banz::core::scalar::bf16_to_f32(half[i]);
        }
        return true;
    }
    bool prepare_tpc_launch(const ge::TpcLaunchParams& p, ge::PreparedLaunch& pl, std::string* err, bool) {
        if (!prepares) return (*err = "toy prepare", false);
        kept.push_back(p), ++prepared;
        pl.exec_dev_va = kept.size(), pl.image_bytes = 256u;
        return true;
    }
    bool launch_prepared_sync(const ge::PreparedLaunch& pl, std::nullptr_t, std::string* err, uint64_t) {
        return launch_tpc_sync(kept[size_t(pl.exec_dev_va) - 1u], nullptr, err);
    }
    void free_prepared_launch(ge::PreparedLaunch& pl) { pl = {}, ++freed; }
};

struct Card {
    Dev  d;
    bool full = false;
    Dev&     dev() { return d; }
    uint64_t alloc(uint64_t bytes, std::string& err) {
        return full ? (err = "toy card full", 0u) : d.alloc_hbm(bytes, &err).dev_va;
    }
    bool put(uint64_t va, const void* src, uint64_t n, std::string&) { return (std::memcpy(at(va), src, n), true); }
};

struct Rank {
    Card     card;
    uint32_t rank = 1u;
    struct {
        std::map<std::string, uint64_t> sources, op_weight_vas;
    } addrs;
};

struct Piece {
    std::string weight, scale;
    int64_t     row = 0, col = 0, rows = 0, cols = 0;
};
struct Matrix {
    std::string        key;
    int64_t            n = 0, k = 0;
    std::vector<Piece> pieces;
};

void chains() {
    Rank        r;
    std::string err;
    check(cs::start_chains(r, false, "TOY_SLABS", err) && !r.card.d.chains_ready, "not wanted");
    r.card.d.sync_ok = false;
    check(!cs::start_chains(r, true, "TOY_SLABS", err) && err == "rank 1 init_chain_sync: toy sync", "refused: " + err);
    r.card.d.sync_ok = true;
    check(cs::start_chains(r, true, "TOY_SLABS", err) && r.card.d.chains_ready && r.card.d.slab_bytes == 0u, "ready");
    setenv("TOY_SLABS", "3", 1);
    check(cs::start_chains(r, true, "TOY_SLABS", err) && r.card.d.slab_bytes == 0u, "once");
    r.card.d.chains_ready = false;
    check(cs::start_chains(r, true, "TOY_SLABS", err) && r.card.d.slab_bytes == 3u << 20u, "3 MiB of slabs");
    r.card.d.chains_ready = r.card.d.slabs_ok = false;
    check(!cs::start_chains(r, true, "TOY_SLABS", err) && err == "rank 1 reserve_chain_slabs(3 MiB): toy slabs", err);
    unsetenv("TOY_SLABS");
}

bool wanted(const Matrix& m) { return cs::op_of(m.key) == "up"; }
bool even(uint32_t cols) { return cols % 64u == 0u; }

std::vector<Matrix> matrices() {
    return {{"L0.up", 64, 512, {{"a", "as", 0, 0, 64, 256}, {"b", "bs", 0, 256, 64, 256}}},
            {"L0.down", 64, 256, {{"c", "cs", 0, 0, 64, 256}}},
            {"L1.up", 96, 512, {{"a", "as", 0, 0, 64, 256}, {"d", "ds", 32, 256, 64, 256}}}};
}
void fill(Rank& r) {
    for (const char* n
         : {"a", "as", "b", "bs", "c", "cs", "d", "ds"}) r.addrs.sources[n] = 0x1000u * (r.addrs.sources.size() + 1u);
}

void expand() {
    Rank          r;
    std::string   err;
    cs::PassCount n;
    hosttoy::Slot kernel;
    kernel.hbm_va = 0x70u, kernel.code_hash = 5u;
    fill(r);
    check(cs::expand_matrices(r, kernel, matrices(), wanted, "TOY_EXPAND", n, err), "expand: " + err);
    check(n.matrices == 2u && n.launches == 4u && n.bytes == (64u + 96u) * 512u * 2u, "its counts");
    check(r.addrs.op_weight_vas.size() == 2u && r.addrs.op_weight_vas.contains("L1.up"), "the plan reads the new ones");
    const auto& p = r.card.d.ran.at(3u);  // L1.up's second piece: row 32, value 256
    check(base_of(p.tensors[0]) == r.addrs.sources["d"] && base_of(p.tensors[1]) == r.addrs.sources["ds"] &&
              base_of(p.tensors[2]) == r.addrs.op_weight_vas["L1.up"] + (32u * 512u + 256u) * 2u, "a piece's places");
    check(p.tensors[2].dim_1_stride == 512u, "rows of the whole matrix");
    check(p.grid_size[0] == 2u && p.grid_size[1] == 2u && p.box_size[0] == 1u && p.kernel_text_hbm_va == 0x70u &&
              p.code_hash == 5u, "its grid and kernel");
    r.card.d.fail_at = 5;
    check(!cs::expand_matrices(r, kernel, matrices(), wanted, "TOY_EXPAND", n, err) &&
              err == "TOY_EXPAND expand L0.up: toy launch", "a launch fails: " + err);
    r.card.full = true;
    check(!cs::expand_matrices(r, kernel, matrices(), wanted, "TOY_EXPAND", n, err) &&
              err == "TOY_EXPAND alloc L0.up: toy card full", "no room: " + err);
    r.card.full = false, r.addrs.sources.erase("as");
    check(!cs::expand_matrices(r, kernel, matrices(), wanted, "TOY_EXPAND", n, err) &&
              err == "TOY_EXPAND: missing source for L0.up", "no scales: " + err);
}

void swizzle() {
    Rank                         r;
    std::string                  err;
    cs::PassCount                n;
    std::unordered_set<uint64_t> seen;
    hosttoy::Kernel              kernel;
    fill(r);
    auto list = matrices();
    const auto pass = [&] { return cs::swizzle_matrices(r, kernel, list, wanted, even, "n x 64", "TOY_TURN", seen, n,
                                                        err); };
    check(pass() && n.matrices == 2u && n.launches == 3u && n.bytes == 3u * 128u * 64u, "each piece once: " + err);
    check(r.card.d.ran[0].grid_size[1] == 64u && r.card.d.ran[0].box_size[1] == 3u, "its grid");
    check(pass() && n.launches == 3u, "and not again");
    seen.clear();
    check(cs::keep_pieces(r, list, wanted, seen) == 3u && pass() && n.launches == 3u, "the ones that stay");
    seen.clear(), list[0].pieces[1].cols = 250;
    check(!pass() && err == "TOY_TURN: piece of L0.up is 250 wide, not n x 64", "a bad width: " + err);
    seen.clear(), r.card.d.fail_at = int(r.card.d.ran.size());
    check(!pass() && err == "TOY_TURN swizzle L0.up: toy launch", "a launch fails: " + err);
    check(cs::op_of("plain") == "plain" && cs::op_of("L3.a.b") == "b" && cs::op_of("end.") == "end.",
          "the op of a key");
}

void casts() {
    constexpr uint32_t kWide = 256u, kRows = 30u;
    Card               card;
    hosttoy::Slot      kernel;
    cs::SumCast        c;
    std::string        err;
    std::vector<float> rows(size_t(kWide) * kRows);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = float(i) * 0.37f - 100.0f;
    std::vector<float> want = rows;
    for (float& f : want) f = banz::core::scalar::bf16_to_f32(banz::core::scalar::f32_to_bf16_rne(f));
    check(c.ensure_buffers(card, rows.size() * 2u, kRows, &err), "buffers: " + err);
    const uint64_t half = c.bf16_buf.dev_va;
    const auto     both = [&] {
        return c.run_cast(card.d, kernel, va_of(rows.data()), kWide, kRows, true, &err) &&
               c.run_cast(card.d, kernel, va_of(rows.data()), kWide, kRows, false, &err);
    };
    check(both() && rows == want, "there and back: " + err);
    check(reinterpret_cast<const int32_t*>(at(c.id_va))[kRows - 1u] == int32_t(kRows) - 1 &&
              reinterpret_cast<const int32_t*>(at(c.zero_va))[0] == 0, "the id and zero tables");
    check(both() && card.d.prepared == 2u, "prepared once a way");
    ++card.d.epoch;
    check(both() && card.d.prepared == 4u, "and again for a new kernel epoch");
    check(c.ensure_buffers(card, rows.size() * 2u, kRows, &err) && c.bf16_buf.dev_va == half && card.d.freed == 0u,
          "kept");
    check(c.ensure_buffers(card, rows.size() * 8u, kRows * 2u, &err) && c.id_rows == kRows * 2u && c.launches.empty() &&
              card.d.freed == 4u, "larger buffers drop the launches that read the old ones");
    card.d.prepares = false;
    check(both() && c.launches.empty(), "a card that prepares nothing launches at once");
    c.clear(card.d);
    check(!c.bf16_buf.valid() && c.id_rows == 0u, "given back");
}

}  // namespace starttoy

int main() {
    starttoy::chains();
    starttoy::expand();
    starttoy::swizzle();
    starttoy::casts();
    return toy::done("core session start");
}
