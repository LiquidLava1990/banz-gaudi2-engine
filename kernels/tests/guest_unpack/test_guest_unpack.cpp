// Simulator test of the live unpack of the joined few row program (banz_dsv4_ep4_join6_lu_f8, mode 0) on a second copy
// that lies behind a layer's own expert records (banz/core/experts/guest_records.hpp), at the real distances of the
// layout: a card holds 384 / cards own records, 18,800,640 bytes apart, w3 12,533,760 behind w1, and copy k is record
// n_local + k of the same tensor. Arm A unpacks the expert as an own one (record 0 or 1), arm B unpacks the same bytes from the
// copies' records; every SRAM byte must match, no access may leave its region, and A must write. The weights and their
// scales lie in one region as in a card's record; between record 1 and the copies there is no memory, so a wrong
// address is a violation. 1 card holds no second copies: its case reads own record 1 in the copy's place.
// usage: test_guest_unpack <libtpcsim.so> <program.o> <cards> <copy> <up|down> [shift]   shift: arm B reads that many records too early
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

using tsim::Dt;

constexpr uint64_t kRecord = 18800640u;  // an expert's stored bytes (weights and scales of w1, w2, w3)
constexpr uint64_t kPart3  = 12533760u;  // w3 behind w1
constexpr uint32_t kH = 5120u, kI = 2304u, kExperts = 384u, kCopies = 5u;

struct Pass {  // one unpack launch: K to N columns in `parts` matrices, `batch` experts
    uint32_t k, n, parts, cols, batch;
};

Pass pass_of(bool up) { return up ? Pass{kH, 2u * kI, 2u, kI, 1u} : Pass{kI, kH, 1u, kH, 2u}; }

// The record's bytes the pass reads: packed codes, then the scales behind them, a part.
struct Record {
    std::vector<uint8_t> pk, sc, cc;
};

Record random_record(const Pass& p, std::mt19937& r) {
    Record o;
    o.pk.resize(size_t(p.k / 2u) * p.cols * p.parts);
    o.sc.resize(size_t(p.k / 32u) * p.cols * p.parts);
    o.cc.resize(p.n);
    for (auto& b : o.pk) b = uint8_t(r() & 0xffu);
    for (auto& b : o.cc) b = uint8_t(120u + r() % 21u);
    for (size_t i = 0u; i < o.sc.size(); ++i) {
        const uint8_t cc = o.cc[(i / (p.k / 32u)) % p.n];
        o.sc[i]          = r() % 100u < 80u ? uint8_t(int(cc) - int(r() % 21u)) : uint8_t(r() & 0xffu);
    }
    return o;
}

struct Rows {  // the layer on one card
    uint32_t own, rows;
    uint64_t sc_at;  // the scales behind a part's packed codes
};

tsim::Tensor window(int region, uint64_t off, uint32_t d0, const Pass& p, uint32_t rows) {
    tsim::Tensor t;
    t.dt     = Dt::U8;
    t.region = region;
    t.offset = off;
    t.rank   = 4u;
    t.size   = {d0, p.cols, p.parts, rows, 1u};
    t.stride = {1u, d0, p.parts > 1u ? uint32_t(kPart3) : d0 * p.cols, uint32_t(kRecord), 0u};
    return t;
}

void build(simab::Bench& b, const Pass& p, const Rows& w, const std::vector<Record>& recs, const std::vector<uint32_t>& at,
           const std::vector<int32_t>& meta) {
    const uint64_t base   = b.mem.next_va;
    const int      region = b.mem.add(size_t(kRecord) * 2u, false, 0);  // own records 0 and 1
    b.mem.next_va         = base + kRecord * w.own;
    const int      copies = b.mem.add(size_t(kRecord) * kCopies, false, 0);
    std::vector<uint8_t> codes(size_t(p.n) * w.rows + 256u, 0u);
    for (size_t i = 0u; i < recs.size(); ++i) {
        const size_t pk = recs[i].pk.size() / p.parts, sc = recs[i].sc.size() / p.parts;
        for (uint32_t part = 0u; part < p.parts; ++part) {
            const bool own = at[i] < w.own;
            uint8_t*   to  = b.mem.regions[size_t(own ? region : copies)].data() + kRecord * (own ? at[i] : at[i] - w.own) + kPart3 * part;
            std::memcpy(to, recs[i].pk.data() + pk * part, pk);
            std::memcpy(to + w.sc_at, recs[i].sc.data() + sc * part, sc);
        }
        std::copy(recs[i].cc.begin(), recs[i].cc.end(), codes.begin() + long(size_t(p.n) * at[i]));
    }
    std::vector<int32_t> m(128u, -1);
    std::copy(meta.begin(), meta.end(), m.begin());
    const int r_codes = simab::add_vec(b, codes, false), r_meta = simab::add_vec(b, m, false);
    const int r_out   = simab::add_out(b, size_t(p.k) * p.n * p.batch);
    b.launch.tensors  = {window(region, 0u, p.k / 2u, p, w.rows), window(region, w.sc_at, p.k / 32u, p, w.rows),
                         simab::ten(r_codes, Dt::U8, {p.n, w.rows}), simab::ten(r_meta, Dt::I32, {64u, 2u}),
                         simab::ten(r_out, Dt::F8_143, {p.k, p.n, p.batch})};
    b.launch.srfs = {0u, 0u, p.batch};  // mode 0, slot base, batch
    b.launch.grid = {24, 1, 1, 1, 1};
}

int run(char** argv) {
    tsim::Api api;
    api.load(argv[1]);
    const auto     text  = tsim::elf_text(argv[2]);
    const uint32_t cards = uint32_t(std::atoi(argv[3])), copy = uint32_t(std::atoi(argv[4]));
    const bool     up    = std::string(argv[5]) == "up";
    const uint32_t shift = argv[6] != nullptr ? uint32_t(std::atoi(argv[6])) : 0u;
    if ((cards != 1u && cards != 2u && cards != 4u && cards != 8u) || copy + 1u >= kCopies) return 2;
    const Pass     p = pass_of(up);
    const Rows     w{kExperts / cards, kExperts / cards + kCopies, uint64_t(p.k / 2u) * p.cols};
    std::mt19937   r(cards * 100u + copy);
    std::vector<Record> recs;
    for (uint32_t i = 0u; i < p.batch; ++i) recs.push_back(random_record(p, r));
    // Up: one expert a launch. Down: two, so a copy and an own expert share the launch.
    const uint32_t             first = cards == 1u ? 1u : w.own + copy;
    std::vector<uint32_t>      own = {0u, 1u}, there = {first, 0u};
    std::vector<int32_t>       own_meta = {0, 1}, meta = {int32_t(first - shift), 0};
    for (auto* v : {&own, &there}) v->resize(p.batch);
    for (auto* v : {&own_meta, &meta}) v->resize(p.batch);
    simab::Bench a, b;
    build(a, p, w, recs, own, own_meta);
    build(b, p, w, recs, there, meta);
    const uint64_t ca = simab::run_box(api, a, text, 0u, 24u), cb = simab::run_box(api, b, text, 0u, 24u);
    size_t         at = 0u;
    const size_t   n = simab::diff_bytes(a, b, &at), wrote = simab::written_bytes(a);
    const bool     ok = n == 0u && wrote > 0u && simab::clean(a) && simab::clean(b);
    std::printf("case %s_c%u_copy%u record %u at byte %llu diff_bytes=%zu written=%zu cycles own=%llu copy=%llu  %s\n", argv[5], cards, copy,
                first, (unsigned long long)(kRecord * first), n, wrote, (unsigned long long)ca, (unsigned long long)cb, ok ? "EQUAL" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) return std::fprintf(stderr, "usage: test_guest_unpack <libtpcsim.so> <program.o> <cards> <copy> <up|down> [shift]\n"), 2;
    return run(argv);
}
