// One parse of a pack file's table of contents (banz/load/pack_table.hpp): held, let go, asked for by several threads,
// of a file written anew, of a file that is none; and the planners that read a pack parse it once between them.
#include "banz/load/pack_load.hpp"
#include "banz/load/pack_table.hpp"
#include "mini_pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace minipack;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

// Parses `act` costs.
template <typename F>
uint64_t parses(F&& act) {
    const uint64_t before = bl::pack_table_parses();
    act();
    return bl::pack_table_parses() - before;
}

void check_holders(const Fixture& f) {
    std::string err;
    check(parses([&] { bl::pack_table(f.file, &err); bl::pack_table(f.file, &err); }) == 2u, "nobody holds the table: it is freed and parsed again");
    check(parses([&] {
              const bl::PackTable a = bl::pack_table(f.file, &err), b = bl::pack_table(f.file, &err);
              check(a != nullptr && a == b && a->find_entry("lm_head.weight") != nullptr, "a held table is the one given out: " + err);
          }) == 1u, "one parse while a caller holds the table");
    check(parses([&] {
              const bl::PackTableHold outer;
              bl::pack_table(f.file, &err);
              { const bl::PackTableHold inner; bl::pack_table(f.file, &err); }
              bl::pack_table(f.file, &err);
          }) == 1u, "one parse under a hold, also after a nested hold went");
    check(parses([&] { bl::pack_table(f.file, &err); }) == 1u, "the last hold freed the tables");
}

void check_threads(const Fixture& f) {
    const bl::PackTableHold    hold;
    std::vector<bl::PackTable> got(8);
    const uint64_t             n = parses([&] {
        std::vector<std::thread> pool;
        for (bl::PackTable& t : got) pool.emplace_back([&t, &f] { t = bl::pack_table(f.file, nullptr); });
        for (std::thread& t : pool) t.join();
    });
    bool same = got[0] != nullptr;
    for (const bl::PackTable& t : got) same = same && t == got[0];
    check(n == 1u && same, "8 threads wait for one parse and get one table, parses " + std::to_string(n));
}

void check_changed_file(const std::string& root) {
    const bl::PackTableHold hold;
    Fixture                 f = make_fixture(root + "/changed");
    std::string             err;
    const bl::PackTable     old = bl::pack_table(f.file, &err);
    f.pack.add("one.more", "BF16", {4}, 8);
    fs::remove(f.file);
    write_pack(f.file, f.pack.ts);
    const bl::PackTable now = bl::pack_table(f.file, &err);
    check(old != nullptr && now != nullptr && old->find_entry("one.more") == nullptr && now->find_entry("one.more") != nullptr,
          "a file written anew is parsed anew, the old holder keeps the old table");
    fs::remove(f.file);
    check(bl::pack_table(f.file, &err) == nullptr && err.find("rank0.bnzw") != std::string::npos, "a file that is gone is refused by name: " + err);
}

void check_bf16(const Fixture& f) {
    std::string           err;
    std::vector<float>    got;
    const bl::PackTable   t = bl::pack_table(f.file, &err);
    const auto&           raw = f.pack.get("lm_head.weight").data;
    check(t != nullptr && bl::read_bf16(*t, "lm_head.weight", {16, 8}, got, &err) && got.size() == 128u, "a BF16 table reads: " + err);
    bool same = got.size() * 2u == raw.size();
    for (size_t i = 0; same && i < got.size(); ++i) {
        const uint32_t want = uint32_t(raw[i * 2u]) << 16u | uint32_t(raw[i * 2u + 1u]) << 24u;
        same = std::memcmp(&got[i], &want, 4u) == 0;
    }
    check(same, "each value is widened, sign and all");
    const std::vector<std::pair<std::string, std::vector<int64_t>>> refused = {
        {"lm_head.weight", {8, 16}}, {"none", {16, 8}}, {kM + "layers.0.linear_attn.dt_bias", {32}}};
    for (const auto& [name, shape] : refused) {
        check(!bl::read_bf16(*t, name, shape, got, &err) && err.find(name) != std::string::npos, "refused by name: " + err);
    }
    fs::resize_file(f.file, t->header().data_offset + 8u);
    check(!bl::read_bf16(*t, "lm_head.weight", {16, 8}, got, &err) && err.find("short read") != std::string::npos, "a file cut short is said: " + err);
}

// The upload planner and the image planner behind it, and a second load of the same pack (the draft layer).
void check_planners(const Fixture& f) {
    std::string err;
    bl::ImagePlan first, second;
    check(parses([&] { check(bl::plan_card_image(mini_input(f.file), first, &err), "the pack plans: " + err); }) == 1u, "one image plan parses the table once");
    check(parses([&] {
              const bl::PackTableHold hold;
              const bool ok = bl::plan_card_image(mini_input(f.file), first, &err) && bl::plan_card_image(mini_input(f.file), second, &err);
              check(ok && first.blocks.size() == second.blocks.size(), "both plans stand: " + err);
          }) == 1u, "two loads of one pack under a hold parse it once");
}

} // namespace

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "pack_table_scratch";
    fs::remove_all(root);
    const Fixture f = make_fixture(root);
    check_holders(f);
    check_threads(f);
    check_changed_file(root);
    check_planners(f);
    check_bf16(make_fixture(root + "/bf16"));
    std::printf("test_pack_table: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
