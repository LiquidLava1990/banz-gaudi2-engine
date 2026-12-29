// The start check of 4 bit pages (banz/core/attention/kv_page_check.hpp) as a card start runs it, in the vendor TPC
// simulator: the same rows, sources and launches, with the kernel files of a build or of a stage. One process is one rank.
// Control: one code byte of every written page is flipped, the check must see it.
// usage: test_page_check <libtpcsim.so> <kv_write_fp4.o> <latent gather.o> <key gather.o> <rank> <layer:ratio,...> [control]
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "banz/core/attention/kv_page_check.hpp"
#include "page_launches.hpp"

namespace pc = banz::core::attention::page_check;

namespace {

std::vector<pc::Source> parse_sources(const std::string& text) {
    std::vector<pc::Source> out;
    std::stringstream list(text);
    for (std::string one; std::getline(list, one, ',');) {
        const size_t colon = one.find(':');
        if (colon == std::string::npos) return {};
        out.push_back({std::stoi(one.substr(0, colon)), uint32_t(std::stoul(one.substr(colon + 1)))});
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<pc::Source> sources = argc > 6 ? parse_sources(argv[6]) : std::vector<pc::Source>{};
    if (sources.empty()) return (std::fprintf(stderr, "usage: see the head of this file\n"), 2);
    const bool control = argc > 7 && std::strcmp(argv[7], "control") == 0;
    const uint32_t rank = uint32_t(std::stoul(argv[5]));
    tsim::Api api;
    api.load(argv[1]);
    const auto write = tsim::elf_text(argv[2]), latents = tsim::elf_text(argv[3]), keys = tsim::elf_text(argv[4]);
    size_t bad = 0u;
    pc::Tally t;
    pc::run(rank, sources, [&](const pc::Part& part, const std::vector<uint16_t>& in, std::vector<uint16_t>& back) {
        tsim::Memory mem;
        const int src = page_sim::add_vec(mem, in, false);
        const page_sim::Block b = page_sim::add_block(mem, part.width(), part.rows(), part.lines());
        const int out = mem.add(back.size() * 2u, true, 0x5A);
        page_sim::run(api, mem, write, page_sim::write_launch(b, src));
        if (control) mem.regions[size_t(b.page)].data()[37] ^= 0x11u;
        page_sim::run(api, mem, part.keys ? keys : latents, page_sim::gather_launch(b, out));
        std::memcpy(back.data(), mem.regions[size_t(out)].data(), back.size() * 2u);
        for (const auto& v : mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
        bad += page_sim::clean(mem) ? 0u : 1u;
        return true;
    }, t);
    for (const std::string& line : t.parts) std::printf("  diff rank %u %s\n", rank, line.c_str());
    const bool equal = t.wrong == 0u && bad == 0u;
    std::printf("case check rank%u%s: %zu of %zu BF16 values differ %s\n", rank, control ? " control" : "", t.wrong,
                t.total, equal ? "EQUAL" : "DIFFER");
    return equal != control ? 0 : 1;
}
