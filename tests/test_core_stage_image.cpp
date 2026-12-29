// SPDX-License-Identifier: Apache-2.0
// CPU unit test: prepared images of a short lived chain (banz/core/chain/stage_image.hpp) on stage 1 of the many row
// expert loop (the gather, then the up jobs of the plan's head, then the next chain's first unpack).
//
//   1. an image built from one list and patched to another list of the same shape is, byte for byte, what the compiler
//      gives for that other list, TPC and matrix engine image and every count;
//   2. a planted wrong patch place is caught by that very comparison;
//   3. any other difference between the lists (a height, a wait, a scalar, a kernel, a matrix address or range, the
//      content of a matrix template) is no match;
//   4. operators with images or callbacks of their own, and compilers that put an address anywhere but in whole words
//      of the TPC image, are refused, and nothing is served for them.

#include "stage1_ops.hpp"

namespace {

using namespace stage1_ops;

void test_patched_is_compiled() {
    const Ops      a = list_at(3u, 0u, 1u), b = list_at(31u, 40u, 5u);
    cc::StageImage img;
    std::string    why;
    check(img.build(a, compile, &why), "stage 1 builds: " + why);
    check(img.matches(b), "the same shape at other experts and another layer matches");
    Images fresh;
    check(compile(b, fresh, &why) && same_images(img.patch(b), fresh), "patched is compiled, byte for byte");
    check(compile(a, fresh, &why) && same_images(img.patch(a), fresh), "patched back is compiled, byte for byte");
    std::printf("[info] %zu jobs, image %zu bytes, %zu patch places\n", a.size(), img.bytes(), img.sites().size());
    bool caught = true;
    for (size_t s = 0u; s < img.sites().size(); ++s) {
        cc::StageImage bad = img;
        bad.plant_wrong_site(s);
        compile(b, fresh, &why);
        const auto h = [&](uint32_t i) { std::vector<uint32_t> v; cc::stage_detail::read_inputs(b, v); return v[i]; };
        const bool differs = h(img.sites()[s].half) != h(bad.sites()[s].half);
        caught = caught && same_images(bad.patch(b), fresh) != differs;
    }
    check(caught, "every wrong patch place that writes another word is caught");
    cc::StageImage bad = img;
    bad.plant_wrong_site(img.sites().size() - 2u);
    check(!same_images(bad.patch(b), fresh), "a planted wrong patch is caught");
}

void test_other_shapes_do_not_match() {
    const Ops      a = list_at(3u, 0u, 1u);
    cc::StageImage img;
    check(img.build(a, compile, nullptr), "builds");
    const auto no = [&](const char* what, auto&& change) {
        Ops b = a;
        change(b);
        check(!img.matches(b), std::string("no match: ") + what);
    };
    no("a job less", [](Ops& o) { o.pop_back(); });
    no("wait mask", [](Ops& o) { o[1].wait_sob_mask ^= 2u; });
    no("signal slot", [](Ops& o) { o[2].signal_sob_slot ^= 1u; });
    no("flags", [](Ops& o) { o[1].flags |= ge::kChainOpSkipDcacheInv; });
    no("scalar", [](Ops& o) { o[0].tpc.srfs[2] += 1u; });
    no("tensor size", [](Ops& o) { o[1].tpc.tensors[0].dim_1_size += 1u; });
    no("box", [](Ops& o) { o[1].tpc.box_size[1] += 1u; });
    no("kernel", [](Ops& o) { o[1].tpc.kernel_text_hbm_va += 256u; });
    no("matrix address", [](Ops& o) { o[2].mme_addr_c += 256u; });
    no("matrix range", [](Ops& o) { o[2].mme_b2b_writes[0].hi += 1u; });
    no("dynamic trigger", [](Ops& o) { o[1].flags |= ge::kChainOpDynHbmTpcTrigger; });
    ge::MmeDescriptorTemplate t = *a[2].mme_tmpl;
    Ops                       c = a;
    for (auto& op : c) op.mme_tmpl = op.mme_tmpl == a[2].mme_tmpl ? &t : op.mme_tmpl;
    check(img.build(c, compile, nullptr) && img.matches(c), "builds on a template of its own");
    t.descs.front().dwords[20] ^= 1u;
    check(!img.matches(c), "no match: the template's content changed in place");
}

void refused(const char* what, const Ops& ops, bool (*comp)(const Ops&, Images&, std::string*)) {
    cc::StageImage img;
    std::string    why;
    check(!img.build(ops, comp, &why) && !why.empty() && !img.ready() && !img.matches(ops),
          std::string("refused: ") + what);
}

void test_refusals() {
    const Ops a = list_at(3u, 0u, 1u);
    Ops       b = a;
    b[2].kind   = ge::ChainOpKind::kWaveMmeOp9;
    refused("an op9 wave", b, compile);
    refused("an empty list", Ops{}, compile);
    refused("a compiler that fails", a, [](const Ops&, Images&, std::string* e) { return *e = "x", false; });
    refused("a word mixed of an address", a, [](const Ops& o, Images& i, std::string* e) {
        if (!compile(o, i, e)) return false;
        i.tpc_img[i.tpc_img.size() - 64u] = static_cast<uint8_t>(o[1].tpc.tensors[0].base_addr_low >> 8u);
        return true;
    });
    refused("an address in the matrix image", a, [](const Ops& o, Images& i, std::string* e) {
        if (!compile(o, i, e)) return false;
        std::memcpy(i.mme_img.data(), &o[1].tpc.tensors[0].base_addr_low, 4u);
        return true;
    });
    refused("a frame that follows an address", a, [](const Ops& o, Images& i, std::string* e) {
        if (!compile(o, i, e)) return false;
        i.barrier_count = o[1].tpc.tensors[0].base_addr_low;
        return true;
    });
}

}  // namespace

int main() {
    test_patched_is_compiled();
    test_other_shapes_do_not_match();
    test_refusals();
    std::printf("test_core_stage_image: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
