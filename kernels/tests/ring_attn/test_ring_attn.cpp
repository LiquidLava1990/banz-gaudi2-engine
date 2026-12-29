// Runs one launch of the grouped head ring attention in the TPC simulator on the inputs of ref_ring_attn.py, planned
// by the core (banz/core/attention/ring_attn_plan.hpp), and writes out.bin for its check.
//
// usage: test_ring_attn <libtpcsim.so> <kernel.o> <folder> <splits, 0: the plan's own> [writer.o]
// With a writer the keys and values are 4 bit pages: the writer puts the step's rows in first, then the attention runs.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "../sim_ab.hpp"
#include "banz/core/attention/ring_attn_plan.hpp"

namespace {

namespace at = banz::core::attention;
using simab::ten;
using tsim::Dt;

struct Shape {
    uint32_t heads, kv, rows, blocks, cols, window, ring, longest;
};

struct Files {
    simab::Bench& b;
    std::string   folder;
    int input(const char* name) {
        return simab::add_vec(b, tsim::read_file(folder + "/" + name + ".bin"), false);
    }
};

Shape read_shape(const std::string& folder) {
    Shape         s{};
    std::ifstream f(folder + "/shape.txt");
    f >> s.heads >> s.kv >> s.rows >> s.blocks >> s.cols >> s.window >> s.ring >> s.longest;
    if (!f) throw std::runtime_error("bad shape.txt in " + folder);
    return s;
}

// The 4 bit pages of `tag` after the step's rows went through the writer, one box a row; also kept as <tag>_out.bin.
std::vector<uint8_t> written_pages(const tsim::Api& api, const std::string& writer, const std::string& folder, const std::string& tag,
                                   uint32_t page_count, bool& clean) {
    const auto     text = tsim::elf_text(writer);
    simab::Bench   b;
    Files          in{b, folder};
    const int      src = in.input((tag + "_src").c_str()), at = in.input("w_at");
    const int      dst  = simab::add_vec(b, tsim::read_file(folder + "/" + tag + "f.bin"), true);
    const uint32_t rows = uint32_t(tsim::read_file(folder + "/w_at.bin").size() / 8u);  // a region's own size is padded
    b.launch.tensors    = {ten(src, Dt::BF16, {128u, rows}), ten(at, Dt::I32, {2u, rows}),
                           ten(dst, Dt::U8, {256u, 34u, 1u, page_count})};
    b.mem.text          = &text;
    for (uint32_t r = 0; r < rows; ++r) tsim::run_box(api, b.mem, text, b.launch, {int(r), 0, 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
    b.mem.text = nullptr;
    clean      = clean && simab::clean(b);
    const auto&          r = b.mem.regions[size_t(dst)];
    std::vector<uint8_t> out(r.data(), r.data() + r.bytes);
    std::ofstream(folder + "/" + tag + "_out.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    return out;
}

// The launch's tensors in the kernel's order; returns the region of the result. `k4` and `v4`: 4 bit pages, else empty.
int bind(simab::Bench& b, const std::string& folder, const Shape& s, const at::RingAttnPlan& p,
         const std::vector<uint8_t>& k4, const std::vector<uint8_t>& v4) {
    Files     in{b, folder};
    const int q = in.input("q_bits"), k = in.input("kf"), ks = in.input("ks"), v = in.input("vf"), vs = in.input("vs");
    const int table = in.input("table"), meta = in.input("meta");
    const int part = simab::add_out(b, p.part_bytes), stat = simab::add_out(b, p.stat_bytes);
    const int out = simab::add_out(b, size_t(128u) * 2u * s.heads * s.rows);
    b.launch.tensors = {ten(q, Dt::BF16, {128u, s.heads, s.rows}),
                        ten(k, Dt::F8_143, {128u, 128u, s.kv, s.blocks}), ten(ks, Dt::F32, {128u, s.kv, s.blocks}),
                        ten(v, Dt::F8_143, {128u, 128u, s.kv, s.blocks}), ten(vs, Dt::F32, {128u, s.kv, s.blocks}),
                        ten(table, Dt::I32, {s.cols, s.rows}), ten(meta, Dt::I32, {4u, s.rows}),
                        ten(part, Dt::F32, {128u, s.heads, s.rows, p.splits}),
                        ten(stat, Dt::F32, {128u, s.heads / 4u, s.rows, p.splits}),
                        ten(out, Dt::BF16, {128u, s.heads, s.rows})};
    if (!k4.empty()) {
        b.launch.tensors[1] = ten(simab::add_vec(b, k4, false), Dt::U8, {256u, 34u, 1u, s.kv * s.blocks});
        b.launch.tensors[3] = ten(simab::add_vec(b, v4, false), Dt::U8, {256u, 34u, 1u, s.kv * s.blocks});
    }
    return out;
}

// Every box of one pass; returns the cycles of the busiest core when the boxes go round the cores in order.
uint64_t run_pass(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const at::RingAttnPass& pass) {
    b.launch.srfs.assign(pass.srfs.begin(), pass.srfs.end());
    b.mem.text = &text;
    std::vector<uint64_t> core(24u, 0u);
    size_t                box = 0u;
    for (uint32_t s = 0; s < pass.grid[2]; ++s)
        for (uint32_t r = 0; r < pass.grid[1]; ++r)
            for (uint32_t h = 0; h < pass.grid[0]; h += pass.box_heads)
                core[box++ % core.size()] += tsim::run_box(api, b.mem, text, b.launch, {int(h), int(r), int(s), 0, 0},
                                                           {int(pass.box_heads), 1, 1, 1, 1}, nullptr);
    b.mem.text = nullptr;
    return *std::max_element(core.begin(), core.end());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) return 2;
    const std::string folder = argv[3];
    const Shape       s      = read_shape(folder);
    at::RingAttnStep  step{};
    step.heads       = s.heads;
    step.kv_heads    = s.kv;
    step.head_dim    = 128u;
    step.rows        = s.rows;
    step.longest     = s.longest;
    step.ring        = at::make_window_ring(s.window, 1u, 128u);
    step.scale       = 1.0f / std::sqrt(128.0f);
    step.splits      = uint32_t(std::atoi(argv[4]));
    auto plan        = at::ring_attn_plan(step);
    // The memory's own ring, also one the plan would refuse: the kernel must refuse it by itself.
    plan.keys.srfs[3] = plan.merge.srfs[3] = s.ring;
    tsim::Api  api;
    api.load(argv[1]);
    const auto   text = tsim::elf_text(argv[2]);
    simab::Bench b;
    bool                 written = true;
    std::vector<uint8_t> k4, v4;
    if (argc == 6) {
        k4 = written_pages(api, argv[5], folder, "k", s.kv * s.blocks, written);
        v4 = written_pages(api, argv[5], folder, "v", s.kv * s.blocks, written);
    }
    const int    out   = bind(b, folder, s, plan, k4, v4);
    const auto   keys  = run_pass(api, b, text, plan.keys);
    const auto   merge = plan.splits > 1u ? run_pass(api, b, text, plan.merge) : 0u;
    std::printf("cycles splits %u keys %llu merge %llu\n", plan.splits, (unsigned long long)keys, (unsigned long long)merge);
    std::ofstream f(folder + "/out.bin", std::ios::binary);
    const auto&   r = b.mem.regions[size_t(out)];
    f.write(reinterpret_cast<const char*>(r.data()), std::streamsize(size_t(256u) * s.heads * s.rows));
    return simab::clean(b) && written ? 0 : 1;
}
