// Runs a whole decode step of the matrix form for grouped heads of 128 (banz/core/attention/grouped_mme_attn.hpp) on the
// inputs of ../ring_attn/ref_ring_attn.py and writes out.bin for its check: the plan's own launch list in order, every
// box of every vector launch in the TPC simulator, the matrix jobs on the host by their shape keys. The scratch starts
// as NaN, so a value read before it was written shows.
//
// usage: test_grouped_mme <libtpcsim.so> <gather and merge .o> <softmax .o> <folder> <scratch MiB> [stale | <share> | piece]
//   stale: the plan is made for rows 600 keys shorter than they are; it prints the case line itself: a row that outgrew
//   its tiles gives NaN, every other row gives none
//   piece: all rows are one piece of a chat (piece_mme_attn.hpp), its kernels' .o in PIECE_KERNEL and PAIRS_KERNEL; SHORT=1 plans it for 600
//   keys less, and every row whose keys pass the tiles must give NaN
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>

#include "../sim_ab.hpp"
#include "banz/core/attention/piece_mme_attn.hpp"

namespace {

namespace at = banz::core::attention;

constexpr uint64_t kPieceCode = 3u, kPairsCode = 4u;

struct Shape {
    uint32_t heads, kv, rows, blocks, cols, window, ring, longest;
};

Shape read_shape(const std::string& folder) {
    Shape         s{};
    std::ifstream f(folder + "/shape.txt");
    f >> s.heads >> s.kv >> s.rows >> s.blocks >> s.cols >> s.window >> s.ring >> s.longest;
    if (!f) throw std::runtime_error("bad shape.txt in " + folder);
    return s;
}

struct Sim {
    tsim::Api                                  api;
    tsim::Memory                               mem;
    std::map<uint64_t, std::vector<uint8_t>>   text;  // by the launch's code address
    std::map<std::string, std::vector<uint64_t>> cycles;

    uint64_t input(const std::vector<uint8_t>& bytes) {
        const int r = mem.add(bytes.size(), false, 0);
        std::memcpy(mem.regions[size_t(r)].data(), bytes.data(), bytes.size());
        return mem.regions[size_t(r)].va;
    }
    uint64_t input(const std::vector<int32_t>& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        return input(std::vector<uint8_t>(p, p + v.size() * 4u));
    }
    uint64_t output(size_t bytes) { return mem.regions[size_t(mem.add(bytes, true, 0xFF))].va; }

    uint8_t* host(uint64_t va, uint64_t bytes) {
        auto* r = mem.find(va, bytes);
        if (r == nullptr) throw std::runtime_error("a matrix job leaves its memory: VIOLATION");
        return r->data() + (va - r->va);
    }
};

tsim::Tensor bound(Sim& sim, const ge::BlockTpcTensor& t) {
    const uint64_t va = uint64_t(t.base_addr_low) | uint64_t(t.base_addr_high) << 32u;
    tsim::Tensor   o;
    o.dt   = static_cast<tsim::Dt>(t.tensor_config & 0xFu);
    o.rank = 4u;
    o.size = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, 1u};
    for (size_t i = 0; i < sim.mem.regions.size(); ++i) {
        const auto& r = sim.mem.regions[i];
        if (va < r.va || va >= r.va + r.bytes) continue;
        o.region = int(i);
        o.offset = va - r.va;
        return o;
    }
    throw std::runtime_error("a tensor outside every region: VIOLATION");
}

std::string kind(const ge::TpcLaunchParams& l, uint64_t softmax) {
    if (l.kernel_text_hbm_va == softmax) return "softmax";
    if (l.kernel_text_hbm_va == kPieceCode) return l.srfs[0] == 0u ? "queries" : l.srfs[0] == 1u ? "weigh" : "join";
    if (l.kernel_text_hbm_va == kPairsCode) return "gather_pairs";
    return l.srfs[0] != 0u ? "merge" : l.srfs[1] == 1u ? "gather_v" : "gather_k";
}

void run_vector(Sim& sim, const ge::TpcLaunchParams& p, uint64_t softmax) {
    tsim::Launch l;
    for (const auto& t : p.tensors) l.tensors.push_back(bound(sim, t));
    l.srfs           = p.srfs;
    const auto& text = sim.text.at(p.kernel_text_hbm_va);
    sim.mem.text     = &text;
    std::vector<uint64_t> core(24u, 0u);
    size_t                box = 0u;
    for (uint32_t y = 0; y < std::max(1u, p.grid_size[1]); y += p.box_size[1])
        for (uint32_t x = 0; x < p.grid_size[0]; x += p.box_size[0])
            core[box++ % 24u] += tsim::run_box(sim.api, sim.mem, text, l, {int(x), int(y), 0, 0, 0},
                                               {int(std::min(p.box_size[0], p.grid_size[0] - x)), int(p.box_size[1]), 1, 1, 1}, nullptr);
    sim.mem.text = nullptr;
    sim.cycles[kind(p, softmax)].push_back(*std::max_element(core.begin(), core.end()));
}

std::vector<float> widen(const uint8_t* p, size_t n) {
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, p + 2u * i, 2u);
        const uint32_t u = uint32_t(h) << 16u;
        std::memcpy(&f[i], &u, 4u);
    }
    return f;
}

// C [batch][m][n] FP32 = A [batch][m][k] BF16 x B, [batch][k][n] or with trans_b [batch][n][k].
void run_matrix(Sim& sim, const ge::ChainOpSpec& op) {
    const auto&  s = op.mme_tmpl->key;
    const size_t m = s.m, k = s.k, n = s.n;
    for (size_t i = 0; i < s.batch; ++i) {
        const auto a = widen(sim.host(op.mme_addr_a + 2u * i * m * k, 2u * m * k), m * k);
        const auto b = widen(sim.host(op.mme_addr_b + 2u * i * k * n, 2u * k * n), k * n);
        std::vector<float> c(m * n, 0.0f);
        for (size_t r = 0; r < m; ++r) {
            for (size_t x = 0; x < (s.trans_b ? n : k); ++x) {
                const float* line = &b[x * (s.trans_b ? k : n)];
                if (s.trans_b) {
                    for (size_t j = 0; j < k; ++j) c[r * n + x] += a[r * k + j] * line[j];
                } else {
                    for (size_t j = 0; j < n; ++j) c[r * n + j] += a[r * k + x] * line[j];
                }
            }
        }
        std::memcpy(sim.host(op.mme_addr_c + 4u * i * m * n, 4u * m * n), c.data(), 4u * m * n);
    }
}

at::GroupedMmeStep step_of(const Shape& s, const std::vector<int32_t>& meta, uint32_t mib, bool stale, uint32_t share) {
    at::GroupedMmeStep st{};
    st.heads      = s.heads;
    st.kv_heads   = s.kv;
    st.head_dim   = 128u;
    st.scale      = 1.0f / std::sqrt(128.0f);
    st.ring       = at::make_window_ring(s.window, 1u, 128u);
    st.sram_bytes = uint64_t(mib) << 20u;
    st.share      = share;
    st.window_tile = std::getenv("WINDOW_TILE") != nullptr;
    st.merge_lines = std::getenv("LINES_MERGE") != nullptr;
    st.merge_spread = share > 1u;  // small boxes of a merge; whole units a box are the other cases
    for (uint32_t r = 0; r < s.rows; ++r) {
        const uint32_t keys = uint32_t(meta[4u * r + 1u] + 1);
        st.row_keys.push_back(s.window > 0u ? std::min(keys, s.window) : stale && keys > 600u ? keys - 600u : keys);
    }
    return st;
}

std::vector<int32_t> ints(const std::vector<uint8_t>& b) {
    std::vector<int32_t> v(b.size() / 4u);
    std::memcpy(v.data(), b.data(), v.size() * 4u);
    return v;
}

// Rows whose plan is too short must be all NaN, every other row must hold none.
bool stale_rows_show(const Shape& s, const at::GroupedMmePlan& plan, const std::vector<int32_t>& meta, const uint8_t* out) {
    uint32_t outgrown = 0u;
    bool     ok       = true;
    for (uint32_t r = 0; r < s.rows; ++r) {
        const auto     v    = widen(out + size_t(256u) * s.heads * r, size_t(128u) * s.heads);
        const auto     nans = size_t(std::count_if(v.begin(), v.end(), [](float x) { return std::isnan(x); }));
        const uint32_t need = uint32_t(meta[4u * r + 1u] + 1 + 127) / 128u;
        const bool     over = need > plan.covered[size_t(r) * s.kv];
        outgrown += over ? 1u : 0u;
        ok = ok && nans == (over ? v.size() : 0u);
    }
    return ok && outgrown > 0u && outgrown < s.rows;
}

void print_cycles(const Sim& sim, const at::GroupedMmePlan& plan) {  // the slowest launch of each kind
    std::printf("cycles tile %u waves %u units %u", plan.tile_keys, plan.waves, plan.units);
    if (plan.lines) std::printf(" by lines");
    for (const auto& [name, c] : sim.cycles) std::printf(" %s %llu", name.c_str(), (unsigned long long)*std::max_element(c.begin(), c.end()));
    std::printf("\n");
}

// The memory a launch list runs over; the scratch and the results are made by the caller.
at::GroupedMmeBuffers buffers(Sim& sim, const std::string& dir, const Shape& s, const std::vector<uint8_t>& meta) {
    const auto            file = [&](const char* name) { return tsim::read_file(dir + "/" + name + ".bin"); };
    at::GroupedMmeBuffers b{};
    b.q        = sim.input(file("q_bits"));
    b.pages    = std::ifstream(dir + "/k_after.bin").good();  // the 4 bit form
    b.k        = sim.input(file(b.pages ? "k_after" : "kf"));
    b.k_scales = sim.input(file("ks"));
    b.v        = sim.input(file(b.pages ? "v_after" : "vf"));
    b.v_scales = sim.input(file("vs"));
    b.table    = sim.input(file("table"));
    b.meta     = sim.input(meta);
    b.blocks   = s.blocks;
    b.cols     = s.cols;
    b.out      = sim.output(size_t(256u) * s.heads * s.rows);
    b.code     = 1u;
    return b;
}

bool clean(const Sim& sim) {
    bool ok = sim.mem.violations.empty();
    for (const auto& r : sim.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : sim.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return ok;
}

void write_out(Sim& sim, const std::string& dir, const Shape& s, uint64_t va) {
    const uint64_t bytes = uint64_t(256u) * s.heads * s.rows;
    std::ofstream(dir + "/out.bin", std::ios::binary).write(reinterpret_cast<const char*>(sim.host(va, bytes)), std::streamsize(bytes));
}

// The rows whose keys pass the plan's tiles are NaN, the others hold none.
bool short_plan_shows(Sim& sim, const Shape& s, const at::PieceMmePlan& p, const std::vector<int32_t>& meta, uint64_t out) {
    uint32_t over = 0u;
    bool     ok   = true;
    for (uint32_t r = 0; r < s.rows; ++r) {
        const auto v    = widen(sim.host(out + uint64_t(256u) * s.heads * r, 256u * s.heads), size_t(128u) * s.heads);
        const auto nans = size_t(std::count_if(v.begin(), v.end(), [](float x) { return std::isnan(x); }));
        const bool past = uint32_t(meta[4u * r + 1u]) / 128u >= p.covered;
        over += past ? 1u : 0u;
        ok = ok && nans == (past ? v.size() : 0u);
    }
    return ok && over > 0u;
}

int run_piece(char** argv, bool cut) {
    const std::string dir  = argv[4];
    const Shape       s    = read_shape(dir);
    const auto        meta = tsim::read_file(dir + "/meta.bin");
    const auto        step = step_of(s, ints(meta), uint32_t(std::atoi(argv[5])), cut, s.rows);
    const auto        plan = at::piece_mme_plan(step);
    at::GroupedMmeTemplates t;
    std::string             err;
    if (!at::piece_mme_templates(plan, t, err)) throw std::runtime_error("no plan or template: " + err);
    Sim sim;
    sim.api.load(argv[1]);
    at::GroupedMmeBuffers b = buffers(sim, dir, s, meta);
    b.items  = sim.input(plan.item_rows);
    b.sram   = sim.output(plan.sram_bytes);
    sim.text[b.code]     = tsim::elf_text(argv[2]);
    sim.text[kPieceCode] = tsim::elf_text(std::getenv("PIECE_KERNEL"));
    sim.text[kPairsCode] = tsim::elf_text(std::getenv("PAIRS_KERNEL"));
    for (auto& ops : at::piece_mme_ops(plan, step, b, t, {kPairsCode, kPieceCode}))
        for (auto& op : ops) {
            if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va != kPieceCode) op.tpc.srfs[4] = s.ring;  // the memory's own ring
            op.engine_group == ge::kScalGroupTpc ? run_vector(sim, op.tpc, 0u) : run_matrix(sim, op);
        }
    std::printf("cycles tile %u x %u, %u rows a block x %u, scratch %.1f MiB", plan.tile_keys, plan.tiles, plan.block_rows, plan.blocks, double(plan.sram_bytes) / 1048576.0);
    for (const auto& [name, c] : sim.cycles) std::printf(" %s %llu", name.c_str(), (unsigned long long)*std::max_element(c.begin(), c.end()));
    std::printf("\n");
    write_out(sim, dir, s, b.out);
    if (cut) std::printf("case short_plan seed 0 rows %u %s\n", s.rows, short_plan_shows(sim, s, plan, ints(meta), b.out) ? "EQUAL" : "DIFF");
    return clean(sim) ? 0 : 1;
}

int run(char** argv, bool stale, uint32_t share) {
    const std::string dir  = argv[4];
    const Shape       s    = read_shape(dir);
    const auto        meta = tsim::read_file(dir + "/meta.bin");
    const auto        step = step_of(s, ints(meta), uint32_t(std::atoi(argv[5])), stale, share);
    const auto        plan = at::grouped_mme_plan(step);
    at::GroupedMmeTemplates t;
    std::string             err;
    if (!at::grouped_mme_templates(plan, t, err)) throw std::runtime_error("no plan or template: " + err);
    Sim sim;
    sim.api.load(argv[1]);
    at::GroupedMmeBuffers b = buffers(sim, dir, s, meta);
    b.items    = sim.input(plan.item_rows);
    b.units    = sim.input(plan.unit_rows);
    b.sram     = sim.output(plan.sram_bytes);
    b.softmax_code   = 2u;
    sim.text[1u]     = tsim::elf_text(argv[2]);
    sim.text[2u]     = tsim::elf_text(argv[3]);
    for (auto& ops : at::grouped_mme_ops(plan, step, b, t))
        for (auto& op : ops) {
            // The memory's own ring, also one the plan would refuse: the kernel must refuse it by itself.
            if (op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == b.code) op.tpc.srfs[4] = s.ring;
            op.engine_group == ge::kScalGroupTpc ? run_vector(sim, op.tpc, b.softmax_code) : run_matrix(sim, op);
        }
    print_cycles(sim, plan);
    write_out(sim, dir, s, b.out);
    if (stale) {
        const bool shown = stale_rows_show(s, plan, ints(meta), sim.host(b.out, 256u * s.heads * s.rows));
        std::printf("case stale_plan seed 0 rows %u %s\n", s.rows, shown ? "EQUAL" : "DIFF");
    }
    return clean(sim) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    try {
        if (argc > 6 && std::string(argv[6]) == "piece") return run_piece(argv, std::getenv("SHORT") != nullptr);
        const uint32_t share = argc > 6 ? uint32_t(std::atoi(argv[6])) : 1u;
        return run(argv, share == 0u, std::max(1u, share));
    } catch (const std::exception& e) {
        std::printf("Error %s\n", e.what());
        return 1;
    }
}
