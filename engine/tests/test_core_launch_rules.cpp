// SPDX-License-Identifier: Apache-2.0
// Launch lists from a search (core/player/skeleton.hpp, launch_rules.hpp): waits written in the list, waits of groups, and
// each rule broken once: a lost wait, a read before its write, a launch outside its memory. Host code only.
#include "banz/core/player/launch_rules.hpp"
#include "banz/core/player/skeleton.hpp"

#include <cstdio>

namespace pl = banz::core::player;

namespace {

int g_bad = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_bad;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

constexpr uint64_t kGather = 0x77000u, kCard = 1ull << 40u, kChip = 1ull << 41u, kRoom = 1ull << 30u;
constexpr const char* kHead = "skeleton 1\nbuffer w 4194304 card noise\nbuffer l 65536 card\nbuffer x 4194304 card\nbuffer y 4194304 card\nbuffer c 4194304 chip\n";
constexpr const char* kPack = "kernel banz_dsv4_kv_gather_bf16 grid 1024 box 43 k_cache=w:bf16:512x128x1x8 win_cache=w:bf16:512x64 u_pb=l:i32:1024x1 u_sl=l+4096:i32:1024x1 k_out=c:bf16:512x1024 count=1024 mode=0";
constexpr const char* kMul  = "matrix 256x512x512 bf16 bf16 x c y";

struct Listed {
    pl::Skeleton    list;
    pl::LaunchRules rules;
    std::string     err, filled;
    bool            read = false;

    explicit Listed(const std::string& body) {
        uint64_t         card = kCard, chip = kChip;
        pl::SkeletonHost h;
        h.place  = [&](bool on_chip, uint64_t bytes, uint64_t& va, std::string*) { return va = on_chip ? chip : card, (on_chip ? chip : card) += bytes, true; };
        h.kernel = [](const std::string&, pl::KernelAt& at) { return at.va = kGather, at.hash = 1u, true; };
        h.fill   = [&](uint64_t, uint64_t, const std::string& with, std::string*) { return filled = with, true; };
        read     = pl::read_skeleton(kHead + body, h, list, &err);
        rules.writes  = {{kGather, 1u << 4u}};
        rules.memory  = {{kCard, card}, {kChip, chip}};
        rules.scratch = {{kChip, kChip + kRoom}};
    }
    std::string fault() { return rules.fault(pl::skeleton_chain(list)); }
};

std::string lines(std::initializer_list<std::string> all) {
    std::string s;
    for (const std::string& one : all) s += one + "\n";
    return s;
}

void good_lists_pass() {
    const std::string pack = kPack, mul = kMul;
    for (const std::string& body : {lines({pack, mul, pack, mul}), lines({pack + " @0", mul + " @m0<0", pack + " @1<m0", mul + " @m1<1"}), lines({"repeat 40", pack, mul, "end"})}) {
        Listed l(body);
        check(l.read && l.filled == "noise", "a good list is refused: " + l.err);
        const std::string why = l.fault();
        check(why.empty(), "a good list breaks a rule: " + why);
    }
}

void broken_lists_fail() {
    const std::string pack = kPack, mul = kMul;
    const std::pair<std::string, const char*> cases[] = {
        {lines({pack, "+ " + mul}), "does not wait"},                                         // beside what fills its input
        {lines({pack + " @0", mul + " @m0<0", pack + " @1<0"}), "does not wait"},             // overwrites what the product still reads
        {lines({pack + " @0", mul + " @m0"}), "does not wait"},                               // a lost wait
        {lines({mul, pack}), "reads what no launch has written"},
    };
    for (const auto& [body, want] : cases) {
        Listed l(body);
        check(l.read, "a list is not read: " + l.err);
        const std::string why = l.fault();
        check(why.find(want) != std::string::npos, std::string("'") + want + "' is not found, but '" + why + "'");
    }
    Listed out(lines({pack, mul}));
    out.rules.memory.pop_back();
    check(out.fault().find("outside") != std::string::npos, "a launch outside its memory passes");
    Listed dumb(lines({pack, mul}));
    dumb.rules.writes.clear();
    check(!dumb.fault().empty(), "a kernel nobody described passes");
}

void bad_words_are_refused() {
    const std::string pack = kPack, mul = kMul;
    for (const std::string& body : {lines({pack + " @m0"}), lines({mul + " @0"}), lines({pack + " @16"}), lines({pack + " @0", mul}), lines({pack + " @0<x"}), std::string("@0\n")})
        check(!Listed(body).read, "read: " + body);
}

// A t behind the input type: B lies as rows of K. Without it nothing changes.
void a_turned_matrix_is_named() {
    const std::string at = "matrix 256x512x512 fp8";
    for (const auto& [t, want] : {std::pair{std::string("t"), 1u}, {std::string(), 0u}}) {
        Listed l(lines({kPack, at + t + " bf16 x c y"}));
        check(l.read && pl::skeleton_chain(l.list).back().mme_tmpl->key.trans_b == want, "the matrix type fp8" + t + " is read wrong: " + l.err);
    }
    check(!Listed(lines({at + "tt bf16 x c y"})).read, "a type that does not exist is read");
}

// Two chains share the memory: what the first wrote is there for the second.
void chains_follow() {
    Listed first(lines({kPack})), second(lines({kMul}));
    check(second.fault().find("written") != std::string::npos, "the second chain alone passes");
    check(first.fault().empty() && first.rules.fault(pl::skeleton_chain(second.list)).empty(), "the second chain does not see the first");
}

}  // namespace

int main() {
    good_lists_pass();
    broken_lists_fail();
    bad_words_are_refused();
    chains_follow();
    a_turned_matrix_is_named();
    std::printf("%s\n", g_bad == 0 ? "PASS" : "FAIL");
    return g_bad == 0 ? 0 : 1;
}
