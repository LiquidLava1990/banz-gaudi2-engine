// One launch of a built kernel in the simulator, described by a text file: kernels/tests/meaning/meaning.py writes the
// inputs and holds the result against the model's own reference code. This program knows no model and judges nothing.
//
// usage: test_meaning <libtpcsim.so> <folder of the .o files> <case folder>
// <case folder>/launch.txt, a line each:
//   kernel <name>                      or "softcap": the host's own cap (core/sampling/logit_softcap.hpp), no kernel
//   pairs                              tensor 0 and the output hold head rows: laid out by core/attention/rope_order.hpp
//   tensor <file | out | out1 ... | none> <bf16 | f32 | i32 | u8> <size>...
//   srf <bits as a whole number>
//   grid <size>...
//   workers <count>                    the grid's largest size is cut among this many processes (1)
// The outputs go to <case folder>/got.bin, got1.bin ... in their order.
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

#include "../../../engine/include/banz/core/attention/rope_order.hpp"
#include "../../../engine/include/banz/core/sampling/logit_softcap.hpp"
#include "../sim_ab.hpp"

namespace {

struct Case {
    simab::Bench b;
    std::string  dir, kernel;
    bool         pairs   = false;
    uint32_t     workers = 1u;
    std::vector<std::pair<int, size_t>> outs;  // region and bytes; the first is the one that is reordered
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

// BF16 rows of whole heads between the order they are stored in and the order of the card.
std::vector<uint8_t> reorder(const std::vector<uint8_t>& in, bool to_card) {
    std::vector<uint8_t> out(in.size());
    for (size_t i = 0u; i < in.size() / 2u; ++i) {
        const size_t stored = banz::core::paired_row(i), from = to_card ? stored : i, to = to_card ? i : stored;
        std::memcpy(out.data() + to * 2u, in.data() + from * 2u, 2u);
    }
    return out;
}

void add_tensor(Case& c, std::istringstream& line) {
    std::string  file, type;
    tsim::Tensor t;
    line >> file >> type;
    const bool half = type == "bf16", byte = type == "u8";
    t.dt         = half ? tsim::Dt::BF16 : (byte ? tsim::Dt::U8 : (type == "f32" ? tsim::Dt::F32 : tsim::Dt::I32));
    size_t bytes = half ? 2u : (byte ? 1u : 4u);
    t.rank       = 0u;
    for (uint32_t d = 0u; line >> d && t.rank < 5u;) t.size[t.rank++] = d, bytes *= d;
    if (file.rfind("out", 0) == 0) {
        t.region = simab::add_out(c.b, bytes);
        c.outs.emplace_back(t.region, bytes);
    } else {
        std::vector<uint8_t> v = file == "none" ? std::vector<uint8_t>(bytes) : read_file(c.dir + "/" + file);
        if (v.size() != bytes) throw std::runtime_error(file + ": not the size of its tensor");
        if (c.pairs && c.b.launch.tensors.empty()) v = reorder(v, true);
        t.region = simab::add_vec(c.b, v, false);
    }
    c.b.launch.tensors.push_back(t);
}

Case read_case(const std::string& dir) {
    Case          c;
    std::ifstream in(dir + "/launch.txt");
    c.dir = dir;
    for (std::string text; std::getline(in, text);) {
        std::istringstream line(text);
        std::string        word;
        line >> word;
        uint32_t v = 0u;
        if (word == "kernel") line >> c.kernel;
        else if (word == "pairs") c.pairs = true;
        else if (word == "tensor") add_tensor(c, line);
        else if (word == "workers") line >> c.workers;
        else if (word == "srf" && line >> v) c.b.launch.srfs.push_back(v);
        else if (word == "grid") for (size_t i = 0u; i < 5u && line >> v; ++i) c.b.launch.grid[i] = v;
        else throw std::runtime_error(dir + ": unknown line " + text);
    }
    if (c.kernel.empty() || c.outs.empty()) throw std::runtime_error(dir + ": no kernel or no output");
    return c;
}

// The cap the serve loop puts on every draw, draft and check.
void host_softcap(Case& c) {
    float cap = 0.0f;
    std::memcpy(&cap, c.b.launch.srfs.data(), 4u);
    const auto& in  = c.b.mem.regions[size_t(c.b.launch.tensors[0].region)];
    auto&       out = c.b.mem.regions[size_t(c.outs[0].first)];
    const float inv = banz::core::softcap_inverse(cap);
    for (size_t i = 0u; i < c.outs[0].second / 4u; ++i) {
        float x = 0.0f;
        std::memcpy(&x, in.data() + i * 4u, 4u);
        if (banz::core::softcap_on(cap)) x = banz::core::softcap_fp32(x, cap, inv);
        std::memcpy(out.data() + i * 4u, &x, 4u);
    }
}

// A worker's box [part, part + 1) of `parts` along the grid's largest size; false when it left its tensors.
bool run_part(Case& c, const tsim::Api& api, const std::vector<uint8_t>& text, uint32_t part, uint32_t parts) {
    const auto         g   = c.b.launch.grid;
    const size_t       dim = size_t(std::max_element(g.begin(), g.end()) - g.begin());
    std::array<int, 5> off{}, size{};
    for (size_t i = 0u; i < 5u; ++i) size[i] = int(g[i]);
    off[dim]  = int(uint64_t(g[dim]) * part / parts);
    size[dim] = int(uint64_t(g[dim]) * (part + 1u) / parts) - off[dim];
    if (size[dim] == 0) return true;
    c.b.mem.text = &text;
    (void)tsim::run_box(api, c.b.mem, text, c.b.launch, off, size, nullptr);
    c.b.mem.text = nullptr;
    return simab::clean(c.b);
}

// Workers write apart from each other, as the card's cores do. An output starts as 0x5A bytes, so what a worker changed
// is its share, and a byte it wrote as 0x5A is right already.
void in_parts(Case& c, const tsim::Api& api, const std::vector<uint8_t>& text) {
    size_t total = 0u;
    for (const auto& o : c.outs) total += o.second;
    auto* shared = static_cast<uint8_t*>(mmap(nullptr, total * c.workers, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    if (shared == MAP_FAILED) throw std::runtime_error("no shared memory");
    for (uint32_t w = 0u; w < c.workers; ++w) {
        if (fork() != 0) continue;
        const bool ok = run_part(c, api, text, w, c.workers);
        uint8_t*   to = shared + total * w;
        for (const auto& o : c.outs) to = std::copy_n(c.b.mem.regions[size_t(o.first)].data(), o.second, to);
        std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    int state = 0, failed = 0;
    while (wait(&state) > 0) failed += state != 0 ? 1 : 0;
    if (failed != 0) throw std::runtime_error(std::to_string(failed) + " workers failed");
    for (uint32_t w = 0u; w < c.workers; ++w) {
        const uint8_t* from = shared + total * w;
        for (const auto& o : c.outs) {
            uint8_t* to = c.b.mem.regions[size_t(o.first)].data();
            for (size_t i = 0u; i < o.second; ++i, ++from) to[i] = *from != 0x5A ? *from : to[i];
        }
    }
}

void on_simulator(Case& c, const char* library, const std::string& elfs) {
    tsim::Api api;
    api.load(library);
    const auto text = tsim::elf_text(elfs + "/" + c.kernel + ".o");
    if (c.workers < 2u) return void(tsim::run_grid(api, c.b.mem, text, c.b.launch, 1u));
    in_parts(c, api, text);
}

void write_outputs(const Case& c) {
    for (size_t i = 0u; i < c.outs.size(); ++i) {
        const uint8_t*       at = c.b.mem.regions[size_t(c.outs[i].first)].data();
        std::vector<uint8_t> got(at, at + c.outs[i].second);
        if (c.pairs && i == 0u) got = reorder(got, false);
        std::ofstream(c.dir + "/got" + (i == 0u ? "" : std::to_string(i)) + ".bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(got.data()), std::streamsize(got.size()));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return std::fprintf(stderr, "usage: test_meaning <libtpcsim.so> <elf folder> <case folder>\n"), 2;
    try {
        Case c = read_case(argv[3]);
        if (c.kernel == "softcap") host_softcap(c);
        else on_simulator(c, argv[1], argv[2]);
        write_outputs(c);
        return simab::clean(c.b) ? 0 : 1;
    } catch (const std::exception& e) {
        return std::fprintf(stderr, "[FAIL] %s\n", e.what()), 1;
    }
}
