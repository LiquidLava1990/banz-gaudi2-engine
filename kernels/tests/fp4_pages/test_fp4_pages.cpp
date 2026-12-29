// FP4 chat pages give back every BF16 bit of the graph's own rounding, in the vendor TPC simulator with the kernel files
// of a stage (lane fp4gate, 12-25). One process runs one case of 128 tokens through the four launches the card runs
// under BANZ_DSV41_KV_QUANT=1, shaped as tools/banz_dsv41_kv_oracle.hpp shapes them on the card:
//   banz_dsv4_fp4_fake_quant_bf16 (mode 1: latent rows, blocks of 16, E4M3; mode 0: index keys, blocks of 32, E8M0)
//   -> banz_dsv41_kv_write_fp4 (mode 1 into one FP4 page block) -> banz_dsv4_kv_gather_fp4 (latents) or
//   banz_dsv41_idx_k_gather_fp4 (keys) -> the gathered BF16 rows must equal the fake quant's output rows bit for bit.
// Inputs walk every positive BF16 block maximum: block g of the walk peaks at BF16 bits 1 + g (with the peak at lane
// g % block, its sign alternating), its other values the peak times fixed fractions with mixed signs, so the fake
// quant itself picks every scale and every peak code it can leave. Latents: 32,639 maxima in 8 cases of 128 rows x 32
// blocks; keys: 0x0001 to 0x7F3F (from 0x7F41 on the fake quant's own output is Inf) in 64 cases of 128 rows x 4 blocks.
// Control: one code byte of the written page is flipped, the gather must differ.
// usage: test_fp4_pages <libtpcsim.so> <fake_quant.o> <kv_write_fp4.o> <gather.o> <latent|key> <ratio 1|2> <case>
//        [control]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "page_launches.hpp"

namespace {

using page_sim::add_vec;
using page_sim::kTokens;
using page_sim::run;
using page_sim::ten;

constexpr float kFrac[16] = {1.0f, 0.93f, 0.81f, 0.74f, 0.66f, 0.58f, 0.49f, 0.41f,
                             0.36f, 0.29f, 0.22f, 0.17f, 0.12f, 0.083f, 0.04f, 0.011f};

uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float f32_of(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Rows of the walk: case k holds blocks k * per_case .. ; blocks past `last_bits` repeat the last one.
std::vector<uint16_t> walk_rows(uint32_t width, uint32_t block, uint32_t kcase, uint32_t last_bits) {
    std::vector<uint16_t> out(size_t(width) * kTokens);
    const uint32_t per_case = width / block * kTokens;
    for (uint32_t b = 0u; b < per_case; ++b) {
        const uint32_t g = kcase * per_case + b;
        const uint32_t bits = std::min(1u + g, last_bits);
        const float amax = f32_of(uint16_t(bits));
        const uint32_t peak = g % block;
        for (uint32_t i = 0u; i < block; ++i) {
            const uint32_t k = (i + block - peak) % block;  // 0 at the peak lane
            const float sign = ((i + g) % 3u == 0u) ? -1.0f : 1.0f;
            out[size_t(b) * block + i] = bf16_of(sign * amax * kFrac[k % 16u] * (k >= 16u ? 0.5f : 1.0f));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        for (uint32_t k = 0; k < 8u; ++k) std::printf("latent 1 %u\n", k);
        for (uint32_t k = 0; k < 64u; ++k) std::printf("key 1 %u\n", k);
        std::printf("latent 2 3\nkey 2 7\n");
        return 0;
    }
    const std::string kind = argv[5];
    const uint32_t ratio = uint32_t(std::stoul(argv[6])), kcase = uint32_t(std::stoul(argv[7]));
    const bool control = argc > 8 && std::string(argv[8]) == "control";
    const bool latent = kind == "latent";
    const uint32_t width = latent ? 512u : 128u, block = latent ? 16u : 32u, rows = kTokens / ratio;
    const uint32_t lines = latent ? rows + rows / 8u : rows / 4u + rows / 64u;
    const uint32_t last_bits = latent ? 0x7F7Fu : 0x7F3Fu;
    tsim::Api api;
    api.load(argv[1]);
    const auto fq = tsim::elf_text(argv[2]), wr = tsim::elf_text(argv[3]), ga = tsim::elf_text(argv[4]);

    tsim::Memory mem;
    const std::vector<uint16_t> in = walk_rows(width, block, kcase, last_bits);
    const int r_in = add_vec(mem, in, false);
    const int r_q = mem.add(in.size() * 2u, true, 0x5A);
    const page_sim::Block block_at = page_sim::add_block(mem, width, rows, lines);
    const int r_page = block_at.page;
    const int r_out = mem.add(size_t(width) * rows * 2u, true, 0x5A);

    tsim::Launch lq;  // the graph's fake quant (csa_kv_fp4 or idx_k_fp4)
    lq.tensors = {ten(r_in, tsim::Dt::BF16, {width, kTokens}), ten(r_q, tsim::Dt::BF16, {width, kTokens})};
    lq.srfs = {latent ? 1u : 0u};
    lq.grid = {width / 128u, kTokens, 1, 1, 1};
    const uint64_t n_q = run(api, mem, fq, lq);

    // csa_kv_write / idx_k_write into one FP4 page block, then the gather
    const uint64_t n_w = run(api, mem, wr, page_sim::write_launch(block_at, r_q));
    if (control) mem.regions[size_t(r_page)].data()[37] ^= 0x11u;

    const uint64_t n_g = run(api, mem, ga, page_sim::gather_launch(block_at, r_out));

    const auto* q = reinterpret_cast<const uint16_t*>(mem.regions[size_t(r_q)].data());
    const auto* got = reinterpret_cast<const uint16_t*>(mem.regions[size_t(r_out)].data());
    size_t differ = 0, values = 0, unwritten = 0, nonzero = 0, shown = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t src_row = r * ratio + ratio - 1u;
        const uint16_t* want = q + size_t(width) * src_row;
        for (uint32_t i = 0; i < width; ++i, ++values) {
            const bool bad = want[i] != got[size_t(width) * r + i];
            differ += bad ? 1u : 0u;
            if (bad && !control && shown < 12u) {  // the block: its input peak, its stored peak, the value
                const size_t b0 = size_t(width) * src_row + i / block * block;
                uint16_t in_peak = 0, q_peak = 0;
                for (uint32_t j = 0; j < block; ++j) {
                    in_peak = std::max<uint16_t>(in_peak, in[b0 + j] & 0x7FFFu);
                    q_peak = std::max<uint16_t>(q_peak, q[b0 + j] & 0x7FFFu);
                }
                std::printf("  diff row %u value %u: input peak 0x%04X (%g), stored peak 0x%04X (%g), want 0x%04X (%g) "
                            "got 0x%04X (%g)\n", src_row, i, in_peak, f32_of(in_peak), q_peak, f32_of(q_peak), want[i],
                            f32_of(want[i]), got[size_t(width) * r + i], f32_of(got[size_t(width) * r + i]));
                ++shown;
            }
            unwritten += want[i] == 0x5A5Au ? 1u : 0u;
            nonzero += (want[i] & 0x7FFFu) != 0u ? 1u : 0u;
        }
    }
    const bool clean = page_sim::clean(mem);
    for (const auto& v : mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    const bool ok = control ? differ > 0u : (differ == 0u && unwritten == 0u && clean);
    if (!ok && !control && std::getenv("FP4_DUMP") != nullptr) {  // the four buffers, for a host look at the layout
        const std::string stem = std::string(std::getenv("FP4_DUMP")) + "/" + kind + "_r" + argv[6] + "_" + argv[7];
        const std::pair<const char*, int> parts[] = {{"in", r_in}, {"q", r_q}, {"page", r_page}, {"out", r_out}};
        for (const auto& [tag, reg] : parts) {
            FILE* f = std::fopen((stem + "." + tag).c_str(), "wb");
            if (f == nullptr) continue;
            std::fwrite(mem.regions[size_t(reg)].data(), 1, mem.regions[size_t(reg)].bytes, f);
            std::fclose(f);
        }
    }
    // sim_common.sh's verdicts count lines ending " EQUAL": a plain case wants it, a control wants it missing.
    const bool equal = differ == 0u && unwritten == 0u && clean;
    std::printf("case %s r%u %u%s: %zu values (%zu nonzero), %zu differ, %zu unwritten, bundles fq %llu write %llu "
                "gather %llu %s\n", kind.c_str(), ratio, kcase, control ? " control" : "", values, nonzero, differ,
                unwritten, (unsigned long long)n_q, (unsigned long long)n_w, (unsigned long long)n_g,
                equal ? "EQUAL" : "DIFFER");
    return ok ? 0 : 1;
}
