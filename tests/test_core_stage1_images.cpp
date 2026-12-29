// SPDX-License-Identifier: Apache-2.0
// CPU unit test: stage 1 launched from prepared images (banz/core/experts/stage1_images.hpp) against a stand in card.
//
//   1. a miss is left to the caller, prepare() builds, the next launch goes out from the image with the bytes the
//      compiler gives, after the table copy, and its target guards the image;
//   2. a busy image is left to the caller, never waited for;
//   3. compare mode (and the first hits of mode 1): a kernel program that no longer gives the image's bytes is caught and not launched;
//   4. a failed launch never writes the image again; a kernel loaded anew or a card opened anew drops all images;
//   5. no card memory: off, said once, no image; key 0: untouched;
//   6. the switch: unset and unknown text are off, both sides take turns under BANZ_CORE_AB.

#include "banz/core/experts/stage1_images.hpp"
#include "stage1_ops.hpp"

#include <cstdlib>

namespace fake {

// Records what the card would have read at each launch.
struct Card {
    uint64_t               instance = 5u, epoch = 1u, target = 0u, reached = 0u;
    bool                   memory = true, launch_ok = true, copied = false, other_compiler = false;
    uint32_t               opens = 0u;
    banz::core::HostEcbSlice mem;
    std::vector<uint8_t>   read;
    bool                   copied_before_launch = false;

    void*    scal_handle() const { return nullptr; }
    uint64_t scal_instance_id() const { return instance; }
    uint64_t kernel_epoch() const { return epoch; }
    uint32_t module_id() const { return 2u; }
    bool     compute_done(uint64_t t) const { return t <= reached; }
    uint64_t last_async_chain_target() const { return target; }
    bool     wait_pdma_cg(uint8_t, uint64_t, double, std::string*) { return copied = true; }
    bool     compile_temp_images(const stage1_ops::Ops& ops, const ge::ChainBuildOptions&, ge::CompiledChainImages& out,
                                 std::string* err) const {
        if (!stage1_ops::compile(ops, out, err)) return false;
        if (other_compiler) out.tpc_img[out.tpc_img.size() / 2u] ^= 1u;
        return true;
    }
    bool launch_chain_async(const ge::PreparedChain& p, std::string*) {
        const uint8_t* at    = mem.host_ptr + (p.tpc_exec_dev_va - mem.dev_va);
        read                 = {at, at + p.tpc_image_bytes};
        copied_before_launch = copied;
        if (launch_ok) ++target;
        return launch_ok;
    }
};

bool open_image_memory(Card& c, banz::core::HostEcbArena& a, size_t slab, size_t max, std::string* err) {
    ++c.opens;
    if (!c.memory) return *err = "no memory", false;
    if (!a.init_cpu(slab, 0x0000100080000000ULL, 0x50000000u, max)) return false;
    c.mem = a.alloc(256u);
    return true;
}

}  // namespace fake

namespace {

using namespace stage1_ops;
using banz::core::experts::g_patched_stage1;
using banz::core::experts::patched_stage1_mode;
using Kept = ex::Stage1Images<fake::Card>;

void set_modes(const char* a, const char* b) {
    std::string why;
    check(g_patched_stage1.open(a, b, why), "modes " + why);
}

bool launch(Kept& k, fake::Card& c, const Ops& ops, uint64_t copy = 0u, uint64_t key = 9u) {
    return k.launch(c, key, ops, ge::ChainBuildOptions{}, copy);
}

std::vector<uint8_t> fresh(const Ops& ops) {
    Images i;
    check(compile(ops, i, nullptr), "compile");
    return i.tpc_img;
}

void test_miss_prepare_hit_busy() {
    const Ops  a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    fake::Card c;
    Kept       k;
    check(!launch(k, c, a) && c.target == 0u, "a miss is the caller's");
    k.prepare(c);
    uint64_t copy = 44u;
    check(k.launch(c, 9u, b, ge::ChainBuildOptions{}, copy) && copy == 0u && c.copied_before_launch, "hit after the copy");
    check(c.read == fresh(b), "the card reads what the compiler gives");
    check(!launch(k, c, a) && c.target == 1u && k.stats()->busy == 1u, "busy: the caller's, no wait");
    c.reached = 1u;
    check(launch(k, c, a) && c.read == fresh(a) && k.stats()->hits == 2u, "done: written again");
    check(!launch(k, c, a, 0u, 0u) && k.stats()->misses == 1u, "key 0 asks for nothing");
}

void test_compare_mode() {
    const Ops a = list_at(3u, 0u, 1u);
    set_modes("2", "1");
    fake::Card c;
    Kept       k;
    launch(k, c, a);
    k.prepare(c);
    check(launch(k, c, a) && k.wrong() == 0u && k.checked() == 1u, "equal: launched");
    c.reached        = c.target;
    c.other_compiler = true;
    check(!launch(k, c, a) && k.wrong() == 1u && c.target == 1u, "a planted difference is caught, not launched");
    c.other_compiler = false;
    check(launch(k, c, a), "and the image is still idle");
    set_modes("1", "0");
    for (int i = 0; i < 2100; ++i) {
        c.reached = c.target;
        launch(k, c, a);
    }
    check(k.checked() == 2000u && k.wrong() == 1u, "mode 1 compares the first 2,000 hits of a start");
}

void test_failure_epoch_instance() {
    const Ops  a = list_at(3u, 0u, 1u);
    fake::Card c;
    Kept       k;
    launch(k, c, a);
    k.prepare(c);
    c.launch_ok = false;
    check(!launch(k, c, a), "a failed launch is the caller's");
    c.launch_ok = true;
    c.reached   = 100u;
    check(!launch(k, c, a) && k.stats()->busy == 1u, "the card may have seen it: never written again");
    c.epoch = 2u;
    check(!launch(k, c, a) && k.stats()->misses == 2u, "kernels loaded anew: no old image");
    c.instance = 6u;
    check(!launch(k, c, a) && k.stats()->misses == 1u, "a card opened anew: a new store");
    k.prepare(c);
    check(c.opens == 2u && launch(k, c, a), "with memory of its own");
    k.clear();
    check(k.stats() == nullptr && !launch(k, c, a), "clear drops everything");
}

void test_no_memory() {
    const Ops  a = list_at(3u, 0u, 1u);
    fake::Card c;
    c.memory = false;
    Kept k;
    for (int i = 0; i < 3; ++i) {
        check(!launch(k, c, a), "no memory: the caller's");
        k.prepare(c);
    }
    check(c.opens == 1u, "asked for once");
}

void test_switch() {
    g_patched_stage1.close();
    check(patched_stage1_mode() == 0u, "unset is off");
    uint32_t v = 7u;
    check(!ex::parse_patched_stage1("3", v) && !ex::parse_patched_stage1("on", v) && !ex::parse_patched_stage1("", v),
          "unknown text is no value");
    set_modes("0", "1");
    check(patched_stage1_mode() == 0u, "first side");
    g_patched_stage1.turn(1u);
    check(patched_stage1_mode() == 1u, "second side");
    g_patched_stage1.turn(0u);
}

}  // namespace

int main() {
    unsetenv(ex::kPatchedStage1Env);
    test_switch();
    set_modes("1", "0");
    test_miss_prepare_hit_busy();
    test_compare_mode();
    test_failure_epoch_instance();
    test_no_memory();
    std::printf("test_core_stage1_images: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
