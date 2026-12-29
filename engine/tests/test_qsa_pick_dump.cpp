// Host test for the dump of the prompt's pick vectors (banz/qsa_pick_dump.hpp). No card needed.
#include "banz/qsa_pick_dump.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using banz::qwen4::QsaPickDump;
int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

// Row r, column c of the projection of the piece that starts at `pos0`: every value tells where it came from.
uint16_t value_at(uint32_t pos, uint32_t col) { return static_cast<uint16_t>(pos * 641u + col); }

std::vector<uint16_t> piece(uint32_t pos0, uint32_t rows) {
    std::vector<uint16_t> qk(size_t(rows) * QsaPickDump::kWidth);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < QsaPickDump::kWidth; ++c) qk[size_t(r) * QsaPickDump::kWidth + c] = value_at(pos0 + r, c);
    return qk;
}

std::vector<uint16_t> read_all(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<uint16_t> out(raw.size() / 2u);
    std::memcpy(out.data(), raw.data(), out.size() * 2u);
    return out;
}

void test_off_unless_asked() {
    check(!QsaPickDump("", "").on(), "no folder: off");
    check(!QsaPickDump("", "").wants(4096u), "off wants nothing");
    const QsaPickDump one("x", "");
    check(one.wants(4096u) && !one.wants(1u), "a prompt piece is saved, a written token is not");
}

void test_keys_of_all_pieces_and_rows_of_one(const fs::path& dir) {
    QsaPickDump d(dir.string(), "6");
    const std::vector<uint16_t> qn(128u, 7u), kn(128u, 9u);
    check(d.write(3u, 0u, 5u, piece(0u, 5u).data(), qn.data(), kn.data()), "first piece written");
    check(d.write(3u, 5u, 4u, piece(5u, 4u).data(), qn.data(), kn.data()), "second piece written");
    const auto keys = read_all(dir / "qs3_keys.bf16");
    check(keys.size() == 9u * 128u, "keys of nine tokens");
    bool same = keys.size() == 9u * 128u;
    for (uint32_t t = 0; same && t < 9u; ++t)
        for (uint32_t c = 0; same && c < 128u; ++c) same = keys[t * 128u + c] == value_at(t, 512u + c);
    check(same, "every key sits at its own token");
    check(!fs::exists(dir / "qs3_rows_0.bf16"), "the piece without the wanted token keeps no rows");
    check(read_all(dir / "qs3_rows_5.bf16") == piece(5u, 4u), "the piece with token 6 keeps its rows");
    const auto norms = read_all(dir / "qs3_norms.bf16");
    check(norms.size() == 256u && norms[0] == 7u && norms[128] == 9u, "both norm weights, query first");
    std::ifstream list(dir / "pieces.txt");
    const std::string text((std::istreambuf_iterator<char>(list)), std::istreambuf_iterator<char>());
    check(text == "3 0 5\n3 5 4\n", "the list names layer, start and rows");
}

void test_steps_follow_one_another(const fs::path& dir) {
    QsaPickDump d(dir.string(), "");
    check(d.write_step(4303u, 8u, 2112u, true, std::vector<uint8_t>(6u, 1u)) && d.write_step(4306u, 1u, 2112u, false, std::vector<uint8_t>(2u, 2u)),
          "two steps written");
    const auto raw = read_all(dir / "steps.bin");
    check(raw.size() == 8u + 3u + 8u + 1u && raw[0] == 4303u && raw[2] == 8u && raw[4] == 2112u && raw[6] == 1u, "first step's head");
    check(raw.size() == 20u && raw[8] == 0x0101u && raw[11] == 4306u && raw[17] == 0u && raw[19] == 0x0202u, "second step right behind it");
}

void test_a_failed_write_is_reported_and_stops(const fs::path& dir) {
    QsaPickDump d((dir / "missing").string(), "0");
    const std::vector<uint16_t> n(128u, 0u);
    check(!d.write(0u, 0u, 2u, piece(0u, 2u).data(), n.data(), n.data()), "a missing folder is an error");
    check(!d.on(), "no further tries after an error");
}

}  // namespace

int main() {
    const char* base = std::getenv("BANZ_TEST_TMP");
    const fs::path dir = fs::path(base ? base : ".") / "qsa_pick_dump_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    test_off_unless_asked();
    test_keys_of_all_pieces_and_rows_of_one(dir);
    test_steps_follow_one_another(dir);
    test_a_failed_write_is_reported_and_stops(dir);
    fs::remove_all(dir);
    if (g_failures == 0) std::printf("[PASS] test_qsa_pick_dump\n");
    return g_failures == 0 ? 0 : 1;
}
