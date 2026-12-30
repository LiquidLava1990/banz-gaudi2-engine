// SPDX-License-Identifier: Apache-2.0
// The DSpine2-b8 drafter's matrix engine work as the hardware is told to do it, on a CPU. The simulated cards multiply from
// a descriptor's shape key and never read its 182 words, so a wrong address word passes every replay. Here the words
// themselves are decoded and walked. The simulated cards and the made-up pack are those of test_dspine2_5bug_fixes.cpp.
//   descriptors  every shape the drafter compiles, at 1 to 16 chats: which elements each engine reads and writes
//   chains       every chain the graph prepares, the experts and the head scans: barriers, sync objects, operand types
//   checker      descriptors and chains made wrong on purpose are caught
#include <ds53_l18a_cards.hpp>  // that test without its main, see cmake/ds53_l18a.cmake

#include <set>

namespace {
namespace w44 = ds::w44;
namespace ml = ds::mme_lower;
using Ops = std::vector<ge::ChainOpSpec>;
constexpr unsigned kMostChats = 16;

struct Shape {
    unsigned m, k, n, lda, ldc;
    bool fp32;
    auto operator<=>(const Shape&) const = default;
};
std::string text(const Shape& s) {
    return std::to_string(s.m) + "x" + std::to_string(s.k) + "x" + std::to_string(s.n) + " pitch " + std::to_string(s.lda) + "/" +
           std::to_string(s.ldc) + (s.fp32 ? " FP32" : " BF16");
}
Shape shape_of(const ge::MmeShapeKey& k) {
    return {k.m, k.k, k.n, k.a_row_stride, k.c_row_stride, k.out_dtype == ge::MmeDType::FP32};
}

// ---------------------------------------------------------------- one descriptor, read back from its words

// Walks every address generator of `made` and returns what is wrong for the product `want`, or nothing. A = [m, k] rows,
// B = [n, k] rows (one row an output column), C = [m, n] rows. An offset past the valid elements of its dimension is
// padding on a read and dropped on a write, which is how a lane without work stays idle.
std::string walk(const ge::MmeDescriptorTemplate& made, const Shape& want) {
    const int64_t K = want.k, pitch_a = want.lda ? want.lda : want.k, pitch_c = want.ldc ? want.ldc : want.n;
    using Lines = std::vector<uint8_t>;
    struct Tile {
        Lines rows, columns;
        int64_t next_k = 0;
        bool open = false;
    };
    std::array<Tile, 2> tiles;
    std::array<unsigned, 2> stores{};
    std::vector<uint8_t> written(size_t(want.m) * want.n);

    for (const auto& one : made.descs) {
        const auto d = ge::decode_gaudi2_mme_desc(one.dwords);
        if (one.engine_id > 1) return "engine id";
        if (!d.trans_a_hw || !d.trans_b_hw) return "transpose flags";
        if (d.dtype_in_hw != 9 || d.dtype_out_hw != (want.fp32 ? 10 : 9)) return "data types";
        // Dimensions of A, B and C, three bits each, 5 for none: loop 0 steps the columns (B 1, C 0), loop 1 the rows (A 1, C 1).
        if (d.conv_assoc[0] != (5 | 1 << 3 | 0 << 6) || d.conv_assoc[1] != (1 | 5 << 3 | 1 << 6)) return "loop dimensions";
        const int64_t column_steps = d.conv_size_m1[0] + 1, row_steps = d.conv_size_m1[1] + 1;
        if (d.conv_size_m1[2] || d.conv_size_m1[3] || d.outer_size_m1 || d.num_iterations_m1) return "loops beyond rows and columns";
        // An operand that stays while the other one steps is replayed from its buffer: once a step, and by the port that says so.
        if (d.sb_repeat != uint32_t((column_steps - 1) | (row_steps - 1) << 8) || d.brain_agu_a != (column_steps > 1 ? 0xc1 : 0xc0) ||
            d.brain_agu_b != (row_steps > 1 ? 0xc2 : 0xc0) || (d.header_hi & ~0x400u) != 0x01020000u) return "operand reuse";

        // The lines a side reads through its ports, each at most once.
        const auto lines = [&](const ge::DecodedMmeTensor& t, uint8_t ports, int64_t steps, int64_t last, int64_t pitch,
                               unsigned count, Lines& out) -> const char* {
            out.assign(count, 0);
            for (unsigned p = 0; p < 5; ++p) {
                if (!(ports >> p & 1)) continue;
                for (const auto& at : d.agu_in[p]) {
                    if (at[2] >= int64_t(t.valid_elements[2])) continue;
                    if (at[2] || at[0] != d.agu_in[p][0][0]) return "input lane";
                    for (int64_t i = 0; i < steps; ++i)
                        for (int64_t j = 0; j <= last; ++j) {
                            const int64_t v = int64_t(t.start_offset[0]) + at[1] + i * t.loop_stride[1] + j * t.spatial_strides[0];
                            if (v < 0) return "negative input offset";
                            if (v >= int64_t(t.valid_elements[1])) continue;
                            if (v % pitch || v / pitch >= count) return "input row off its pitch";
                            if (out[size_t(v / pitch)]++) return "input row read twice";
                        }
                }
            }
            return nullptr;
        };
        Lines rows, columns;
        if (const char* why = lines(d.tensor_a, d.agu_reads_a, row_steps, d.spatial_m1_a, pitch_a, want.m, rows)) return std::string("A: ") + why;
        if (const char* why = lines(d.tensor_b, d.agu_reads_b, column_steps, d.spatial_m1_b, K, want.n, columns)) return std::string("B: ") + why;

        // Slices of the common dimension follow each other without a gap, for the same tile.
        const auto first_port = [](uint8_t ports) { return unsigned(std::countr_zero(unsigned(ports))); };
        const int64_t k_first = d.agu_in[first_port(d.agu_reads_a)][0][0], k_count = d.tensor_a.roi_size[0];
        if (d.agu_in[first_port(d.agu_reads_b)][0][0] != k_first || int64_t(d.tensor_b.roi_size[0]) != k_count ||
            d.tensor_a.valid_elements[0] != want.k || d.tensor_b.valid_elements[0] != want.k) return "A and B common dimension";
        Tile& tile = tiles[one.engine_id];
        if (!d.accum_en) {
            if (tile.open) return "sums dropped before they were stored";
            tile = {rows, columns, 0, true};
        } else if (!tile.open || rows != tile.rows || columns != tile.columns) {
            return "accumulates another tile";
        }
        if (k_first != tile.next_k) return "gap in the common dimension";
        tile.next_k += k_count;
        // The sums of a tile take two of eight accumulators, so a slice must come back to the first one.
        if ((d.accum_en || !d.store_en0) && (2 * column_steps * row_steps + d.roll_accums) % 8) return "accumulator ring";
        // Only a store counts at the sync object, and the chain waits for every one of them.
        if (bool(d.sync_obj[0] >> 6 & 1) != d.store_en0 || d.sync_obj[2] != 0x80000001u) return "sync object";
        if (!d.store_en0) continue;
        if (tile.next_k != K) return "stored before the common dimension ended";
        tile.open = false;
        ++stores[one.engine_id];

        const auto& c = d.tensor_c;
        if (c.roi_size[0] % 2 || d.brain_agu_out0 != 0xc0 || d.brain_agu_out1 != 0xc0) return "output ports";
        for (unsigned side = 0; side < 2; ++side) {
            const bool split = d.agu_out[0][side][0] != d.agu_out[1][side][0];  // the ports share the columns, else the rows
            const int64_t width = split ? c.roi_size[0] / 2 : c.roi_size[0];
            for (unsigned p = 0; p < 2; ++p) {
                const auto& at = d.agu_out[p][side];
                if (at[2] >= int64_t(c.valid_elements[2])) continue;
                if (at[2]) return "output lane";
                for (int64_t i = 0; i < column_steps; ++i)
                    for (int64_t j = 0; j < row_steps; ++j)
                        for (int64_t s = 0; s <= int64_t(d.spatial_m1_cout); ++s) {
                            const int64_t v = int64_t(c.start_offset[0]) + at[1] + j * c.loop_stride[1] + s * c.spatial_strides[0];
                            const int64_t from = at[0] + i * c.loop_stride[0];
                            if (v < 0 || from < 0) return "negative output offset";
                            if (v >= int64_t(c.valid_elements[1])) continue;
                            if (v % pitch_c || v / pitch_c >= want.m) return "output row off its pitch";
                            const auto row = size_t(v / pitch_c);
                            if (c.valid_elements[0] != want.n) return "output width";
                            for (int64_t x = from; x < std::min<int64_t>(from + width, want.n); ++x) {
                                if (!rows[row] || !columns[size_t(x)]) return "stores an element it did not compute";
                                if (written[row * want.n + size_t(x)]++) return "element stored twice";
                            }
                        }
            }
        }
    }
    if (tiles[0].open || tiles[1].open) return "sums never stored";
    if (!stores[0] || stores[0] != stores[1]) return "engines store unequally often";
    if (std::ranges::count(written, uint8_t(1)) != std::ssize(written)) return "elements missing";
    return {};
}

ge::MmeDescriptorTemplate compiled(const Shape& s, unsigned trans_b = 1) {
    ge::MmeShapeKey key{};
    key.m = s.m, key.k = s.k, key.n = s.n;
    key.trans_b = uint8_t(trans_b);
    key.a_row_stride = s.lda, key.c_row_stride = s.ldc;
    key.out_dtype = s.fp32 ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
    auto made = ge::compile_gaudi2_mme_descriptor(key);
    demand(made.ok, made.error);
    return std::move(made.tmpl);
}

// ---------------------------------------------------------------- chains

uint64_t base(const ge::BlockTpcTensor& t) { return uint64_t(t.base_addr_high) << 32 | t.base_addr_low; }

// What is wrong with the order or the operands of a chain, or nothing.
std::string chain_fault(const Ops& ops) {
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& op = ops[i];
        const std::string at = " at step " + std::to_string(i);
        // Each step waits for all earlier ones and is seen by all later ones: no write is still under way when it is read.
        if (op.wait_before != ge::ChainBarrierMode::kWaitAll || !op.signal_after || op.flags || op.wait_sob_mask ||
            op.mme_b2b_footprint_valid || op.kind != ge::ChainOpKind::kNormal) return "no full barrier" + at;
        if (op.engine_group != ge::kScalGroupMme) continue;
        if (!op.mme_tmpl || !op.mme_addr_a || !op.mme_addr_b || !op.mme_addr_c || (op.mme_addr_a | op.mme_addr_b | op.mme_addr_c) % 256)
            return "matrix operand address" + at;
        const auto& key = op.mme_tmpl->key;
        const auto span = [](uint64_t rows, uint64_t pitch, uint64_t width, uint64_t size) { return ((rows - 1) * pitch + width) * size; };
        const uint64_t size = key.out_dtype == ge::MmeDType::FP32 ? 4 : 2, c_end = op.mme_addr_c + span(key.m, key.c_pitch(), key.n, size);
        const auto apart = [&](uint64_t va, uint64_t bytes) { return c_end <= va || va + bytes <= op.mme_addr_c; };
        if (!apart(op.mme_addr_a, span(key.m, key.a_pitch(), key.k, 2)) || !apart(op.mme_addr_b, uint64_t(key.n) * key.k * 2))
            return "output over an operand" + at;
        // The next step that names the output must take it as it was written: same type, same row pitch.
        bool taken = false;
        for (size_t j = i + 1; j < ops.size() && !taken; ++j) {
            if (ops[j].engine_group == ge::kScalGroupMme) {
                if (ops[j].mme_addr_a != op.mme_addr_c) continue;
                taken = true;
                if (size != 2 || ops[j].mme_tmpl->key.a_pitch() != key.c_pitch()) return "output type or pitch into a product" + at;
                continue;
            }
            for (const auto& t : ops[j].tpc.tensors) {
                if (base(t) != op.mme_addr_c) continue;
                taken = true;
                if ((t.tensor_config & 0xfu) != unsigned(size == 4 ? ge::kTpcDtFp32 : ge::kTpcDtBf16) || t.dim_1_stride != key.c_pitch())
                    return "output type or pitch into a kernel" + at;
            }
        }
    }
    return {};
}
ge::CompiledChainImages images_of(const Ops& ops) {
    ge::ChainBuildOptions options{};
    options.in_chain_sob_reset = true;
    ge::CompiledChainImages images{};
    std::string why;
    demand(ge::compile_chain_images(ops, ge::ChainSyncConfig{}, options, images, &why), why);
    return images;
}
void check_chain(const Ops& ops, const std::string& what, std::set<Shape>& shapes) {
    const auto fault = chain_fault(ops);
    CHECK_OK(fault.empty(), what + ": " + fault);
    const auto images = images_of(ops);
    CHECK_OK(images.op_count == ops.size() && images.barrier_count + 1 >= ops.size() && images.in_chain_sob_reset, what);
    for (const auto& op : ops)
        if (op.engine_group == ge::kScalGroupMme) shapes.insert(shape_of(op.mme_tmpl->key));
}

// The chains that are only built at a launch: one expert, both head scans and the rescore.
struct LaunchChains {
    static constexpr Bytes code = Bytes(1) << 40, work = Bytes(2) << 40, data = Bytes(3) << 40;
    w44::Matrices matrices;
    Bytes next = data;

    w44::Tensor tensor(unsigned w, unsigned h, w44::Type type) {
        const w44::Tensor t{next, w, h, type};
        next += (t.bytes() + 255) & ~Bytes(255);
        return t;
    }
    template<class Build> Ops chain(unsigned chats, Build build) {
        w44::Schedule plan(work, work + w44::workspace(8 * chats, kVocab), kVocab);
        build(plan);
        Ops ops;
        w44::emit(plan, ops, matrices, code, {ds::lower::magic, 0, 0, chats, 0, 0, 1, 0, kVocab});
        return ops;
    }
    std::vector<std::pair<std::string, Ops>> all(unsigned chats) {
        const unsigned rows = 8 * chats, span = kVocab / 4;
        const auto x = tensor(kHidden, rows, w44::bf), first = tensor(kHidden, chats, w44::bf), head = tensor(kHidden, span, w44::bf);
        const auto keep = tensor(span, 1, w44::word), top = tensor(2 * 1024, rows, w44::word), few = tensor(2 * 16, 7 * chats, w44::word);
        const auto up = [&] { return tensor(640, 2304, w44::word); };
        const auto up_scale = [&] { return tensor(40, 2304, w44::word); };
        const std::vector<w44::Tensor> expert{x, tensor(6, rows, w44::word), up(), up_scale(), tensor(288, kHidden, w44::word),
                                              tensor(18, kHidden, w44::word), up(), up_scale(), tensor(kHidden, rows, w44::bf)};
        std::vector<std::pair<std::string, Ops>> out;
        out.emplace_back("expert", chain(chats, [&](auto& p) { p.build(19, rows, expert, 5); }));
        out.emplace_back("top 1024", chain(chats, [&](auto& p) { p.best_ids(x, head, top, 1024); }));
        out.emplace_back("prefix top 16", chain(chats, [&](auto& p) { p.best_ids(x, head, few, 16, &keep); }));
        out.emplace_back("rescore", chain(chats, [&](auto& p) { p.all_scores(first, head); }));
        return out;
    }
};

// Checks every chain and returns the shapes in them, for the batch each was built for.
std::set<Shape> drafter_shapes(const std::filesystem::path& scratch) {
    const auto objects = scratch / "objects";
    write_objects(objects);
    Scene scene(objects);
    std::set<Shape> prepared, all;
    size_t chains = 0;
    for (const auto& [id, ops] : scene.crew.dev(0).chains) {
        check_chain(ops, "graph chain " + std::to_string(id), prepared);
        ++chains;
    }
    CHECK(chains > 20 && prepared.size() > 15);
    // The graph was prepared for Scene::capacity chats. A height is one row a chat, eight rows a chat, or one chat's 128
    // attention rows.
    for (const auto& s : prepared) {
        CHECK_OK(s.m == Scene::capacity || s.m == 8 * Scene::capacity || s.m == 128, text(s));
        for (unsigned chats = 1; chats <= kMostChats; ++chats) {
            Shape at = s;
            if (s.m != 128) at.m = s.m / Scene::capacity * chats;
            all.insert(at);
        }
    }
    for (unsigned chats = 1; chats <= kMostChats; ++chats) {
        LaunchChains launch;
        for (const auto& [what, ops] : launch.all(chats)) check_chain(ops, what + " of " + std::to_string(chats) + " chats", all);
        // The window residual, whose passes are rounded up to eight rows.
        for (const auto& [k, n] : {std::pair{4 * kHidden, 256u}, {kHidden, 256u}, {256u, kHidden}, {kHidden, 128u}})
            all.insert({8 * chats, k, n, 0, 0, false});
    }
    std::printf("%zu graph chains, %zu shapes in them, %zu shapes at 1 to %u chats\n", chains, prepared.size(), all.size(), kMostChats);
    return all;
}

void descriptors(const std::filesystem::path& scratch) {
    w44::Matrices compile_path;
    ml::Matrices lower_path;
    for (const auto& s : drafter_shapes(scratch)) {
        const auto* made = compile_path.get(s.m, s.k, s.n, s.lda, s.ldc, s.fp32);
        std::string why;
        CHECK_OK(ge::validate_gaudi2_mme_desc(*made, &why, false), text(s) + ": " + why);
        const auto fault = walk(*made, s);
        CHECK_OK(fault.empty(), text(s) + ": " + fault);
        // Both lowerings ask for the same words.
        const ml::Gemm same{s.m, s.k, s.n, s.lda, s.ldc, s.fp32};
        lower_path.compile(same);
        CHECK_OK(std::ranges::equal(lower_path.find(same)->descs, made->descs, {}, &ge::MmeEngineDesc::dwords, &ge::MmeEngineDesc::dwords),
                 text(s));
    }
}

// ---------------------------------------------------------------- the checks catch what they are for

void checker() {
    const Shape query{8, 1280, 8192, 1792, 0, false}, grouped{8, 4096, 1024, 8192, 2048, false}, head{8, kHidden, kVocab / 4, 0, 0, true};
    for (const auto& s : {query, grouped, head}) CHECK_OK(walk(compiled(s), s).empty(), text(s));
    const auto caught = [](const Shape& made, const Shape& want) { return !walk(compiled(made), want).empty(); };
    auto wrong = query;
    wrong.lda = 0;
    CHECK(caught(wrong, query));
    wrong = grouped;
    wrong.ldc = 0;
    CHECK(caught(wrong, grouped));
    wrong = head;
    wrong.fp32 = false;
    CHECK(caught(wrong, head));
    CHECK(walk(compiled(query, 0), query) == "transpose flags");
    // One wrong word at a time, of those that say something for this shape (four activations, several column steps each):
    // the header, a buffer's routing, then for A its length and row stride, for B the row stride of a step and of a port, for
    // C the column stride of a step, the width and the row stride, the sync value, an output port, the loops and the reuse.
    for (const unsigned word : {8u, 10u, 11u, 24u, 28u, 42u, 50u, 63u, 68u, 72u, 82u, 142u, 158u, 159u, 162u, 163u}) {
        auto made = compiled(query);
        made.descs[0].dwords[word] += 1;
        CHECK_OK(!walk(made, query).empty(), "word " + std::to_string(word));
    }
    auto short_of_one = compiled(head);
    short_of_one.descs.pop_back();
    CHECK(!walk(short_of_one, head).empty());

    LaunchChains launch;
    const auto chains = launch.all(1);
    const Ops& scan = chains[1].second;
    CHECK(chain_fault(scan).empty());
    auto loose = scan;
    for (auto& op : loose) op.wait_before = ge::ChainBarrierMode::kNone;
    CHECK(!chain_fault(loose).empty() && images_of(loose).barrier_count < images_of(scan).barrier_count);
    auto half = scan;  // the scores written as BF16 under a kernel that reads FP32
    half[0].mme_tmpl = launch.matrices.get(8, kHidden, kVocab / 4, 0, 0, false);
    CHECK(!chain_fault(half).empty());
    auto onto = scan;
    onto[0].mme_addr_c = onto[0].mme_addr_a;
    CHECK(!chain_fault(onto).empty());
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    bool known = true;
    try {
        if (mode == "descriptors" && argc == 3) descriptors(argv[2]);
        else if (mode == "chains" && argc == 3) drafter_shapes(argv[2]);
        else if (mode == "checker" && argc == 2) checker();
        else known = false;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_failures;
    }
    if (!known) return (std::fprintf(stderr, "usage: %s descriptors <scratch> | chains <scratch> | checker\n", argv[0]), 2);
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
    return g_failures ? 1 : 0;
}
