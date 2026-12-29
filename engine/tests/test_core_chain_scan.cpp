// Core step chain image scanner (engine/include/banz/core/chain/ecb_scan.hpp) with a model free sentinel codec:
//   types:   both model step chains scan through the core scanner (their forwarders hand their codec to it).
//   wreg32:  an address written as two WREG32 packets, an SRF word, a pair broken by another register.
//   bulk:    an address pair inside a WREG_BULK, an SRF word inside it, a low word alone before a bulk that starts
//            with its high word.
//   mme:     an MME base address pair is a site only in an MME image, a TPC tensor pair only in a TPC image.
//   image:   static lists of two engines naming the same block scan it once; a recipe base 1 block is skipped when
//            asked; a bad list header is refused with its reason.
#include "banz/core/chain/ecb_scan.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"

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
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}

struct ToySite {
    uint32_t off_lo = 0u;
    uint32_t off_hi = 0u;
    uint64_t value  = 0u;
    bool     is_srf = false;
};

// Sentinels: an address whose high word is 0xABCD, an SRF word whose high half is 0x5E00.
struct ToyCodec {
    using Site = ToySite;
    bool srf(uint32_t word, uint32_t off, Site& out) const noexcept {
        if ((word >> 16u) != 0x5E00u) return false;
        out = Site{off, banz::core::kChainInvalidOffset, word, true};
        return true;
    }
    bool va(uint64_t va, uint32_t off_lo, uint32_t off_hi, Site& out) const noexcept {
        if ((va >> 32u) != 0xABCDu) return false;
        out = Site{off_lo, off_hi, va, false};
        return true;
    }
};

constexpr uint16_t kTensorLo = ::ge::kRegTpcTensor0Base;
constexpr uint16_t kSrf0     = banz::core::chain_scan::kRegTpcSrf0;
constexpr uint16_t kMmeLo    = ::ge::kRegMmeBaseAddrCout1Lo;

void put(std::vector<uint8_t>& b, uint32_t w) {
    const size_t at = b.size();
    b.resize(at + 4u);
    std::memcpy(b.data() + at, &w, 4u);
}

void wreg32(std::vector<uint8_t>& b, uint16_t reg, uint32_t val) {
    put(b, val);
    put(b, (static_cast<uint32_t>(::ge::kQmanWreg32) << 24u) | (static_cast<uint32_t>(reg) << 8u));
}

void bulk(std::vector<uint8_t>& b, uint16_t reg, const std::vector<uint32_t>& dws) {
    put(b, static_cast<uint32_t>(dws.size() / 2u));
    put(b, (static_cast<uint32_t>(::ge::kQmanWregBulk) << 24u) | (static_cast<uint32_t>(reg) << 8u));
    for (uint32_t w : dws) put(b, w);
}

std::vector<ToySite> scan(const std::vector<uint8_t>& b, bool is_mme) {
    std::vector<ToySite> out;
    std::string          err;
    const bool ok = banz::core::scan_qman_payload_block(b.data(), b.size(), 0u, static_cast<uint32_t>(b.size()),
                                                        is_mme, ToyCodec{}, out, &err);
    if (!ok) out.push_back(ToySite{0u, 0u, 0u, false});
    return out;
}

void test_types() {
    std::vector<banz::dsv41::EcbPatchSite>  ds;
    std::vector<banz::qwen4::Qwen4PatchSite> q4;
    const std::vector<uint8_t>              empty;
    check(banz::dsv41::detail_ecb::scan_ecb_image_for_patches(empty, 0u, 0u, 1u, true, false, ds) && ds.empty(),
          "types: first model forwarder scans through the core");
    check(banz::qwen4::detail_ecb::scan_ecb_image_for_patches(empty, 0u, 0u, 1u, true, false, q4) && q4.empty(),
          "types: second model forwarder scans through the core");
}

void test_wreg32() {
    std::vector<uint8_t> b;
    wreg32(b, kTensorLo, 0x1000u);
    wreg32(b, kTensorLo + 4u, 0xABCDu);
    wreg32(b, kSrf0 + 8u, 0x5E000007u);
    wreg32(b, kTensorLo, 0x2000u);
    wreg32(b, 0x1234u, 0u);
    wreg32(b, kTensorLo + 4u, 0xABCDu);
    const auto s = scan(b, false);
    check(s.size() == 2u, "wreg32: two sites (the broken pair is none)");
    check(s.size() == 2u && s[0].off_lo == 0u && s[0].off_hi == 8u && s[0].value == 0x0000ABCD00001000ULL,
          "wreg32: address pair from two packets, both offsets");
    check(s.size() == 2u && s[1].is_srf && s[1].off_lo == 16u && s[1].value == 0x5E000007u, "wreg32: SRF word");
}

void test_bulk() {
    std::vector<uint8_t> b;
    wreg32(b, kTensorLo, 0x3000u);
    bulk(b, kTensorLo + 4u, {0xABCDu, 0u});
    bulk(b, kTensorLo, {0x4000u, 0xABCDu, 0u, 0u});
    bulk(b, kSrf0, {0x5E000001u, 0x11u});
    const auto s = scan(b, false);
    check(s.size() == 3u, "bulk: three sites");
    check(s.size() == 3u && s[0].off_lo == 0u && s[0].off_hi == 16u && s[0].value == 0x0000ABCD00003000ULL,
          "bulk: low word alone, high word first in the bulk");
    check(s.size() == 3u && s[1].off_lo == 32u && s[1].off_hi == 36u, "bulk: pair inside the bulk");
    check(s.size() == 3u && s[2].is_srf && s[2].off_lo == 56u, "bulk: SRF word inside the bulk");
}

void test_mme() {
    std::vector<uint8_t> b;
    bulk(b, kMmeLo, {0x5000u, 0xABCDu});
    bulk(b, kTensorLo, {0x6000u, 0xABCDu});
    const auto m = scan(b, true);
    const auto t = scan(b, false);
    check(m.size() == 1u && m[0].off_lo == 8u, "mme: base address pair in an MME image");
    check(t.size() == 1u && t[0].off_lo == 24u, "mme: tensor pair in a TPC image only");
}

// One static list per engine (64 chunks apart), each naming block `blk` and a recipe base 1 block of the same span.
std::vector<uint8_t> image(const std::vector<uint8_t>& blk) {
    const uint32_t chunk = ::ge::kEcbChunkBytes;
    std::vector<uint8_t> img(chunk * 3u, 0u);
    const uint32_t blk_off = chunk * 2u;
    for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t at = chunk * e;
        ::ge::EngCmdListSize hdr{};
        hdr.cmd_type  = ::ge::kEcbListSize;
        hdr.list_size = 4u + 2u * sizeof(::ge::EngCmdStaticDescV2);
        std::memcpy(img.data() + at, &hdr, 4u);
        for (uint32_t k = 0u; k < 2u; ++k) {
            ::ge::EngCmdStaticDescV2 sd{};
            sd.cmd_type    = ::ge::kEcbStaticDescV2;
            sd.size        = static_cast<uint32_t>(blk.size());
            sd.addr_index  = k == 0u ? 0u : ::ge::kDynHbmQmanRecipeBaseIndex;
            sd.addr_offset = k == 0u ? blk_off : blk_off + 8u;
            std::memcpy(img.data() + at + 4u + k * sizeof(sd), &sd, sizeof(sd));
        }
    }
    img.insert(img.begin() + blk_off, blk.begin(), blk.end());
    img.resize(blk_off + blk.size() + 8u, 0u);
    return img;
}

void test_image() {
    std::vector<uint8_t> blk;
    bulk(blk, kTensorLo, {0x7000u, 0xABCDu});
    const std::vector<uint8_t> img = image(blk);
    std::vector<ToySite>       s;
    std::string                err;
    check(banz::core::scan_ecb_image_for_patches(img, 0u, 1u, 2u, false, ToyCodec{}, s, &err) && s.size() == 1u,
          "image: the block two engines name is scanned once, the base 1 block read in the image is empty");
    check(banz::core::scan_ecb_image_for_patches(img, 0u, 1u, 2u, false, ToyCodec{}, s, &err, true) && s.size() == 1u,
          "image: skipping recipe base 1 blocks keeps the image block");
    std::vector<uint8_t> bad = img;
    bad[0] = 0x0Fu;
    check(!banz::core::scan_ecb_image_for_patches(bad, 0u, 1u, 2u, false, ToyCodec{}, s, &err) &&
              err == "Malformed EngCmdListSize header in Static ECB",
          "image: a bad list header is refused with the reason");
}

}  // namespace

int main() {
    test_types();
    test_wreg32();
    test_bulk();
    test_mme();
    test_image();
    std::printf("test_core_chain_scan: %d of %d\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
