// SPDX-License-Identifier: Apache-2.0
// The vocabulary scans of the DSpine2-b8 drafter (head_top1024 and prefix_top16) on the matrix engine, and the boot check
// of the card memory, all on a CPU. Four simulated ranks run the op streams the lowering really emits through the real
// kernel source. Card timing, the matrix engine's own order of additions and TPC code generation are not under test, so
// the parity runs use two orders of additions: the scalar kernel's, where every bit must agree, and another one.
//   descriptors               every batch size: native descriptor, alignment, workspace, command bytes
//   select                    the two selection kernels on rows made to be hard, against a sort and the scalar kernel
//   merge                     the four card merge against a sort, and the rows it must refuse
//   boot <scratch>            the port's memory check on the live figures of 2026-12-27, and on too little memory
//   parity <chats> <scratch>  both scans through dspine2_compile against the scalar kernels and a plain sort
#include "../../tools/banz_dsv41_dspine2_port_core.hpp"
#include "synthetic_tpc_elf.hpp"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <numeric>
#include <random>
#include <sys/mman.h>
#include <thread>

namespace ds = banz::dsv41::dspine2;
namespace sp = banz::core::drafts::spine;
namespace sc = banz::core::drafts::sidecar;
using ds::Bytes;
using sp::Op;

namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what, int line, const std::string& note = {}) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s %s\n", line, what, note.c_str());
}
#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)
#define CHECK_NOTE(cond, note) check(static_cast<bool>(cond), #cond, __LINE__, note)
void demand(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
// Why `job` refused, or nothing where it went through.
template<class Job>
std::string refusal(const Job& job) {
    try {
        job();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}
bool has(const std::string& text, const char* part) { return text.find(part) != text.npos; }

float from_bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

// Runs job(first, last) on `workers` even parts of 0 .. n - 1.
template<class Job>
void split(unsigned n, unsigned workers, const Job& job) {
    std::vector<std::string> why(workers);
    {
        std::vector<std::jthread> threads;
        for (unsigned w = 0; w < workers; ++w)
            threads.emplace_back([&, w] { why[w] = refusal([&] { job(w * n / workers, (w + 1) * n / workers); }); });
    }
    for (const auto& text : why) demand(text.empty(), text);
}

}  // namespace

// ---------------------------------------------------------------- a simulated card

namespace sim {
struct Tensor {
    Bytes va;
    unsigned type, width, height;
};

// Separate zeroed regions with gaps between them. An access outside a region throws, as a stray DMA would fault.
// Untouched pages cost no host memory. Reads and writes may come from several threads, new regions from one.
class Memory {
    struct Region {
        Bytes va, bytes;
        unsigned char* data;
    };
    std::vector<Region> regions;
    Bytes next;

public:
    Bytes held = 0;
    explicit Memory(Bytes base) : next(base) {}
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    ~Memory() { for (auto& r : regions) munmap(r.data, r.bytes); }

    Bytes make(Bytes n) {
        void* data = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        demand(data != MAP_FAILED, "cannot map simulated memory");
        regions.push_back({next, n, static_cast<unsigned char*>(data)});
        next += ((n + 0xffff) & ~Bytes(0xffff)) + 0x10000;
        held += n;
        return regions.back().va;
    }
    void drop(Bytes va) {
        const auto it = std::find_if(regions.begin(), regions.end(), [&](const Region& r) { return r.va == va; });
        demand(it != regions.end(), "free of an unknown region");
        munmap(it->data, it->bytes);
        held -= it->bytes;
        regions.erase(it);
    }
    unsigned char* at(Bytes va, Bytes n) const {
        for (const auto& r : regions)
            if (va >= r.va && va - r.va < r.bytes && n <= r.bytes - (va - r.va)) return r.data + (va - r.va);
        throw std::runtime_error("access outside simulated memory at " + std::to_string(va));
    }
    template<class T> T* view(Bytes va, size_t n) const { return reinterpret_cast<T*>(at(va, n * sizeof(T))); }
};

// Host threads a card may use. Four cards run at the same time.
constexpr unsigned kWorkers = 2;

// Phase scalars[1] of the kernel source below, over `grid` boxes.
void run_kernel(const Memory& m, std::span<const Tensor> args, const std::vector<uint32_t>& scalars, unsigned grid);

// The order in which the simulated matrix engine adds the products of a dot.
enum class Order { scalar_kernel, interleaved };
std::atomic<Order> g_order = Order::scalar_kernel;

// Dots of `rows` vectors with weight rows [first, last), each `inner` long: out[(j - first) * rows + i].
void dots(const uint16_t* x, unsigned rows, const uint16_t* weight, unsigned inner, unsigned first, unsigned last, Order order,
          float* out) {
    constexpr unsigned kLanes = 32;
    const unsigned lanes = order == Order::interleaved ? kLanes : 1;
    std::vector<float> left(size_t(inner) * rows), sums(size_t(lanes) * rows);
    for (size_t i = 0; i < rows; ++i)
        for (size_t k = 0; k < inner; ++k) left[k * rows + i] = from_bf16(x[i * inner + k]);
    for (size_t j = first; j < last; ++j) {
        std::fill(sums.begin(), sums.end(), 0.f);
        for (size_t k = 0; k < inner; ++k) {
            const float w = from_bf16(weight[j * inner + k]);
            const float* a = &left[k * rows];
            float* sum = &sums[k % lanes * rows];
            for (size_t i = 0; i < rows; ++i) sum[i] += a[i] * w;
        }
        for (size_t half = lanes / 2; half; half /= 2)
            for (size_t i = 0; i < half * rows; ++i) sums[i] += sums[half * rows + i];
        std::copy_n(sums.begin(), rows, out + (j - first) * rows);
    }
}

// The card class the lowering and the port are written against.
struct Device {
    Memory memory;
    unsigned id;
    Bytes room = ~Bytes(0);  // what alloc_hbm may hand out in all
    std::vector<unsigned char> dma = std::vector<unsigned char>(1 << 20);
    std::map<Bytes, std::vector<ge::ChainOpSpec>> chains;
    Bytes next_chain = 1;
    unsigned prepared = 0, matrix_ops = 0;

    explicit Device(unsigned i) : memory(Bytes(i + 1) << 40), id(i) {}
    bool is_open() const { return true; }
    bool poisoned() const { return false; }
    unsigned module_id() const { return id; }
    Bytes scratch_dev_va() const { return 0x1000; }
    Bytes scratch_bytes() const { return dma.size(); }
    void* scratch_host_ptr() { return dma.data(); }

    ge::HbmAlloc alloc_hbm(Bytes n, std::string* why) {
        ge::HbmAlloc a{};
        if (memory.held > room || n > room - memory.held) {
            if (why) *why = "simulated card is full";
            return a;
        }
        a.dev_va = memory.make(n);
        a.bytes = n;
        return a;
    }
    void free_hbm(ge::HbmAlloc& a) {
        memory.drop(a.dev_va);
        a = {};
    }
    bool memcpy_h2d(Bytes va, Bytes host, Bytes n, double*, std::string*) {
        demand(host == scratch_dev_va() && n <= dma.size(), "bad upload");
        std::memcpy(memory.at(va, n), dma.data(), n);
        return true;
    }
    bool memcpy_d2h(Bytes host, Bytes va, Bytes n, double*, std::string*) {
        demand(host == scratch_dev_va() && n <= dma.size(), "bad readback");
        std::memcpy(dma.data(), memory.at(va, n), n);
        return true;
    }
    bool launch_tpc_sync(const ge::TpcLaunchParams&, double*, std::string*) { return false; }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& chain, const ge::ChainBuildOptions& options,
                       std::string*) {
        demand(!ops.empty() && options.in_chain_sob_reset, "bad chain");
        ++prepared;
        chain.op_count = uint32_t(ops.size());
        chain.tpc_exec_dev_va = next_chain;
        chain.tpc_image_bytes = 1;
        chains.emplace(next_chain++, ops);
        return true;
    }
    void free_prepared_chain(ge::PreparedChain& chain) {
        chains.erase(chain.tpc_exec_dev_va);
        chain = {};
    }
    bool launch_chain_sync(const ge::PreparedChain& chain, double*, std::string*) {
        for (const auto& op : chains.at(chain.tpc_exec_dev_va)) run(op);
        return true;
    }
    bool wait_chain(std::string*) { return true; }

private:
    static Tensor decode(const ge::BlockTpcTensor& t) {
        demand(t.dim_0_stride == 1 && t.dim_1_stride == t.dim_0_size, "only dense tensors are simulated");
        return {(Bytes(t.base_addr_high) << 32) | t.base_addr_low, t.tensor_config & 0xfu, t.dim_0_size, t.dim_1_size};
    }
    void run(const ge::ChainOpSpec& op) {
        if (op.engine_group == ge::kScalGroupMme) {
            demand(op.mme_tmpl != nullptr, "matrix op without a descriptor");
            return run_matrix(op.mme_tmpl->key, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        }
        // Each made-up object starts with its own name, so the code address decides which kernel runs.
        const std::string name(memory.view<char>(op.tpc.kernel_text_hbm_va, 64));
        demand(name.ends_with("_b8_p3"), "only the scoring kernels are simulated, not " + name);
        std::vector<Tensor> args;
        for (const auto& t : op.tpc.tensors) args.push_back(decode(t));
        run_kernel(memory, args, op.tpc.srfs, op.tpc.grid_size[0]);
    }
    void run_matrix(const ge::MmeShapeKey& key, Bytes a, Bytes b, Bytes c) {
        demand(!key.a_row_stride && !key.c_row_stride && key.trans_b && key.dtype == ge::MmeDType::BF16 &&
                   key.out_dtype == ge::MmeDType::FP32,
               "not a vocabulary scan");
        ++matrix_ops;
        const unsigned rows = key.m, inner = key.k, columns = key.n;
        const auto* x = memory.view<uint16_t>(a, size_t(rows) * inner);
        const auto* weight = memory.view<uint16_t>(b, size_t(columns) * inner);
        auto* out = memory.view<float>(c, size_t(rows) * columns);
        split(columns, kWorkers, [&](unsigned first, unsigned last) {
            std::vector<float> part(size_t(last - first) * rows);
            dots(x, rows, weight, inner, first, last, g_order, part.data());
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = first; j < last; ++j) out[i * columns + j] = part[(j - first) * rows + i];
        });
    }
};
}  // namespace sim

// ---------------------------------------------------------------- four ranks

namespace banz::dsv41::session {
struct Rank {
    struct Card {
        sim::Device device;
        sim::Device& dev() { return device; }
    } card;
    struct Cache {
        static bool copy_d2h(sim::Device&, Bytes, void*, size_t, std::string*) { return false; }
    } compact_moe;
    unsigned rank;
    int driver = 0, mtp_compact_moe = 0;
    int* reduce;
    const void* mtp = nullptr;

    Rank(unsigned i, int* group) : card{sim::Device(i)}, compact_moe{}, rank(i), reduce(group) {}
};
}  // namespace banz::dsv41::session
#include "../../tools/banz_dsv41_dspine2_compile.hpp"

namespace {
namespace w44 = ds::w44;
using banz::dsv41::session::Rank;
using ds::lower::Candidate;
using namespace sim;
constexpr unsigned kVocab = 129280, kHidden = 5120, kTop = 1024, kPrefixTop = 16;

struct Crew {
    int group = 0;
    std::vector<std::unique_ptr<Rank>> all;
    Crew() { for (unsigned i = 0; i < 4; ++i) all.push_back(std::make_unique<Rank>(i, &group)); }
    const std::vector<std::unique_ptr<Rank>>& ranks() const { return all; }
    Device& dev(unsigned r) { return all[r]->card.device; }
    // One thread a rank at the same time, as the runner's crew does.
    template<class Job> bool dspine2_cards(const Job& job, std::string& err) {
        std::array<std::string, 4> why;
        std::array<bool, 4> ok{};
        {
            std::vector<std::jthread> threads;
            for (unsigned i = 0; i < 4; ++i)
                threads.emplace_back([&, i] {
                    try { ok[i] = job(i, why[i]); } catch (const std::exception& e) { why[i] = e.what(); }
                });
        }
        for (unsigned i = 0; i < 4; ++i)
            if (!ok[i]) return (err = why[i], false);
        return true;
    }
};

// Objects that hold only their own name, `bytes` of text each: the loader sees real files.
void write_object(const std::filesystem::path& folder, const std::string& name, size_t bytes = 128) {
    std::filesystem::create_directories(folder);
    std::vector<uint8_t> text(bytes);
    std::copy(name.begin(), name.end(), text.begin());
    const auto elf = banz_test::make_synthetic_tpc_elf64(text, false);
    std::ofstream(folder / (name + ".o"), std::ios::binary)
        .write(reinterpret_cast<const char*>(elf.data()), std::streamsize(elf.size()));
}

// A rank's table of contents as the pack lays it out, without the payload.
ds::State made_state(unsigned rank) {
    ds::State s{};
    s.config = sc::DSpine2Config::from("1", "made-up");
    s.loaded = true;
    s.rank = s.header.rank = rank;
    s.header.world = s.manifest.world_size = 4;
    s.manifest.replaces_card_bytes = 2174086536;
    s.manifest.replaces_aligned_bytes = 2174091264;
    sp::for_each_weight(rank, [&](const std::string& key, const sp::Spec& spec, unsigned) {
        s.tensors.push_back({key, std::string(spec.dtype), s.header.data_bytes, spec.size()});
        s.header.data_bytes = (s.header.data_bytes + spec.size() + 255) & ~Bytes(255);
    });
    s.header.count = unsigned(s.tensors.size());
    std::string err;
    demand(sc::summarize(s.tensors, s.summary, &err), err);
    s.hbm = sc::hbm_ledger(s.summary, s.manifest, true);
    return s;
}

// ---------------------------------------------------------------- a plain reference

bool better(const Candidate& a, const Candidate& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; }
bool same(const Candidate& a, const Candidate& b) {
    return a.id == b.id && std::bit_cast<uint32_t>(a.score) == std::bit_cast<uint32_t>(b.score);
}
const Candidate kNone{-1, -std::numeric_limits<float>::infinity()};

// The `want` best finite scores by a sort, short rows filled up with kNone. `tied` tells whether a tie ran over the cut.
std::vector<Candidate> best(std::vector<Candidate> all, unsigned want, bool* tied = nullptr) {
    std::erase_if(all, [](const Candidate& c) { return !std::isfinite(c.score); });
    const size_t n = std::min<size_t>(want + 1, all.size());
    std::partial_sort(all.begin(), all.begin() + long(n), all.end(), better);
    if (tied) *tied = n > want && all[want - 1].score == all[want].score;
    all.resize(want, kNone);
    return all;
}

// ---------------------------------------------------------------- descriptors

// Every step of a scan stays inside the workspace, aligned, and no two of its tensors share a byte.
void check_layout(const w44::Schedule& plan, Bytes work, Bytes end) {
    std::map<Bytes, Bytes> ranges;
    unsigned inside = 0;
    for (const auto& step : plan.steps)
        for (const auto& t : step.args) {
            CHECK(t.va % 256 == 0);
            const auto [it, fresh] = ranges.emplace(t.va, t.bytes());
            CHECK(fresh || it->second == t.bytes());
            if (fresh && t.va >= work && t.va < end) ++inside, CHECK(t.bytes() <= end - t.va);
        }
    CHECK(inside == 2);  // the scores and the marks
    for (auto it = ranges.begin(); it != ranges.end() && std::next(it) != ranges.end(); ++it)
        CHECK(it->first + it->second <= std::next(it)->first);
}

void descriptors() {
    using Binding = ds::lower::Binding<Crew>;
    constexpr double kMib = 1024. * 1024.;
    constexpr Bytes hidden = Bytes(1) << 40, out = Bytes(2) << 40, head = Bytes(3) << 40, keep = Bytes(4) << 40, code = Bytes(5) << 40;
    constexpr unsigned span = kVocab / 4;
    w44::Matrices matrices;
    Bytes all = 0, scalar_all = 0;
    double most = 0;
    for (unsigned chats = 1; chats <= 16; ++chats) {
        const unsigned rows = 8 * chats;
        const Bytes work = Bytes(6) << 40, end = work + w44::workspace(rows, kVocab);
        const w44::Tensor x{hidden, kHidden, rows, w44::bf}, weight{head, kHidden, span, w44::bf}, list{keep, span, 1, w44::word};
        const auto bytes = [&](const w44::Schedule& plan) {
            std::vector<ge::ChainOpSpec> ops;
            w44::emit(plan, ops, matrices, code, {ds::lower::magic, 0, 0, chats, 0, 0, 0, 0, kVocab});
            return ds::mme_lower::chain_bytes(ops);
        };
        const auto scan = [&](unsigned want, bool prefix) {
            w44::Schedule plan(work, end, kVocab);
            const w44::Tensor to{out, 2 * want, prefix ? 7 * chats : rows, w44::word};
            plan.best_ids(x, weight, to, want, prefix ? &list : nullptr);
            CHECK(plan.steps.size() == 3 && plan.steps[0].k == kHidden);
            check_layout(plan, work, end);
            return bytes(plan);
        };
        const auto scalar = [&](unsigned phase, unsigned want, unsigned lines) {
            w44::Schedule plan(work, end, kVocab);
            const w44::Tensor table{code, 256, 1, w44::word}, to{out, 2 * want, lines, w44::word}, ids{keep, 2 * 8192, 1, w44::word};
            phase == 13 ? plan.build(phase, lines, {table, x, ids, to}, 0) : plan.build(phase, lines, {table, x, to}, 0);
            return bytes(plan);
        };
        const Bytes scans = scan(kTop, false) + 2 * scan(kPrefixTop, true);
        const Bytes old = scalar(22, kTop, rows) + 2 * scalar(13, kPrefixTop, 7 * chats);
        all += scans;
        scalar_all += old;
        most = std::max(most, (double(scans) - double(old)) / kMib);

        const auto* made = matrices.get(rows, kHidden, span, 0, 0, true);
        std::string why;
        CHECK_NOTE(ge::validate_gaudi2_mme_desc(*made, &why, false), why);
        CHECK(!made->descs.empty() && made->key.m == rows && made->key.k == kHidden && made->key.n == span &&
              made->key.dtype == ge::MmeDType::BF16 && made->key.out_dtype == ge::MmeDType::FP32);
    }
    CHECK(matrices.cache.size() == 16);
    CHECK(all <= ds::mme_lower::kHbmSharedCap);

    // What the binding adds to the card for the prefix list, at every batch size.
    CHECK(Binding::keep_bytes(kVocab) == Bytes(span) * 4);
    CHECK(Binding::bytes(16, kVocab) >= Binding::code_bytes + Binding::keep_bytes(kVocab) + w44::workspace(128, kVocab));

    // Shapes the scan must refuse rather than launch.
    const auto refused = [&](unsigned vocab, Bytes at, unsigned rows, unsigned want) {
        return refusal([&] {
            w44::Schedule plan(Bytes(6) << 40, (Bytes(6) << 40) + w44::workspace(rows, vocab), vocab);
            plan.best_ids({hidden, kHidden, rows, w44::bf}, {at, kHidden, vocab / 4, w44::bf}, {out, 2 * want, rows, w44::word}, want);
        });
    };
    CHECK(refused(kVocab, head, 8, kTop).empty());
    CHECK(has(refused(kVocab, head + 128, 8, kTop), "vocabulary head shape"));
    CHECK(has(refused(kVocab, head, 7, kTop), "vocabulary head shape"));
    CHECK(has(refused(kVocab, head, 8, kTop + 1), "vocabulary head shape"));
    CHECK(has(refused(kVocab + 4, head, 8, kTop), "vocabulary head shape"));
    CHECK(has(refused(2048, head, 8, kTop), "vocabulary head shape"));

    std::printf("descriptors: %zu validated, commands of all 16 batch sizes %.3f MiB (scalar kernels %.3f MiB), at most %.3f MiB more "
                "a batch size, prefix list %llu B a card\n",
                matrices.cache.size(), double(all) / kMib, double(scalar_all) / kMib, most,
                static_cast<unsigned long long>(Binding::keep_bytes(kVocab)));
}

// ---------------------------------------------------------------- the selection kernels

using Fill = std::function<float(std::mt19937&)>;

// One set of rows through phases 45 and 46, and through the scalar pick where it serves the same question.
void select_rows(unsigned span, unsigned want, bool prefix, const Fill& fill, const std::string& what) {
    constexpr unsigned rank = 1, rows = 16;
    const unsigned lines = prefix ? 14 : rows;
    Memory memory(Bytes(1) << 40);
    std::mt19937 random(span * 31 + want + prefix);
    const auto tensor = [&](unsigned type, unsigned w, unsigned h) { return Tensor{memory.make(Bytes(w) * h * 4), type, w, h}; };
    const auto logits = tensor(ge::kTpcDtFp32, span, rows), marks = tensor(ge::kTpcDtInt32, w44::mark_words(span), lines),
               keep = tensor(ge::kTpcDtInt32, span, 1), out = tensor(ge::kTpcDtInt32, 2 * want, lines),
               old = tensor(ge::kTpcDtInt32, 2 * want, lines);
    auto* score = memory.view<float>(logits.va, size_t(span) * rows);
    auto* mask = memory.view<uint32_t>(keep.va, span);
    for (size_t i = 0; i < size_t(span) * rows; ++i) score[i] = fill(random);
    for (unsigned i = 0; i < span; ++i) mask[i] = random() % 4 ? 0xffffffffu : 0u;

    const auto launch = [&](unsigned phase, std::vector<Tensor> args, unsigned extra) {
        run_kernel(memory, args, {ds::lower::magic, phase, rank, rows / 8, 0, 0, 0, extra, 4 * span}, lines);
    };
    const unsigned form = want | (prefix ? 1u << 16 : 0u);
    launch(45, prefix ? std::vector{logits, marks, keep} : std::vector{logits, marks}, form);
    launch(46, {logits, marks, out}, form);
    const bool compared = !prefix && want == kTop;
    if (compared) launch(37, {logits, old, old}, 22);

    for (unsigned r = 0; r < lines; ++r) {
        const float* row = score + size_t(prefix ? r + r / 7 : r) * span;
        std::vector<Candidate> listed;
        for (unsigned i = 0; i < span; ++i)
            if (!prefix || !mask[i]) listed.push_back({int32_t(rank * span + i), row[i]});
        const auto expected = best(std::move(listed), want);
        const auto* from = memory.view<Candidate>(out.va + Bytes(r) * want * 8, want);
        std::vector<Candidate> got(from, from + want);
        const auto taken = std::find_if(got.begin(), got.end(), [](const Candidate& c) { return c.id == -1; });
        CHECK_NOTE(std::is_sorted(got.begin(), taken, [](const auto& a, const auto& b) { return a.id < b.id; }), what);
        CHECK_NOTE(std::all_of(taken, got.end(), [](const Candidate& c) { return same(c, kNone); }), what);
        std::sort(got.begin(), taken, better);
        CHECK_NOTE(std::equal(got.begin(), got.end(), expected.begin(), same), what + " row " + std::to_string(r));
        if (compared) {
            const auto* scalar = memory.view<Candidate>(old.va + Bytes(r) * want * 8, want);
            CHECK_NOTE(std::equal(got.begin(), got.end(), scalar, same), what + " against the scalar pick, row " + std::to_string(r));
        }
    }
}

void select() {
    constexpr float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const auto uniform = [](std::mt19937& r) { return float(int32_t(r())) / 2147483648.f; };
    const std::vector<std::pair<std::string, Fill>> kinds{
        {"spread", [=](std::mt19937& r) { return 40.f * uniform(r); }},
        {"every size", [](std::mt19937& r) {  // any normal number, either sign
             return std::bit_cast<float>(uint32_t((r() & 0x807fffffu) | ((1 + r() % 254) << 23))); }},
        {"many ties", [](std::mt19937& r) { return float(r() % 7) - 3.f; }},
        {"ties near the cut", [](std::mt19937& r) { return r() % 100 ? .25f * float(r() % 3) : 8.f; }},
        {"all equal", [](std::mt19937&) { return -2.5f; }},
        {"both zeros", [](std::mt19937& r) { return r() % 2 ? 0.f : -0.f; }},
        {"holes", [=](std::mt19937& r) { return r() % 3 == 0 ? nan : r() % 3 == 0 ? inf : r() % 3 == 0 ? -inf : uniform(r); }},
        {"few finite", [=](std::mt19937& r) { return r() % 500 ? nan : uniform(r); }},
        {"none finite", [=](std::mt19937& r) { return r() % 2 ? -inf : nan; }},
        {"below zero", [=](std::mt19937& r) { return -100.f - 50.f * uniform(r); }},
    };
    for (unsigned span : {1024u, 1088u, 2048u, 32320u})
        for (const auto& [name, fill] : kinds)
            for (bool prefix : {false, true})
                select_rows(span, prefix ? kPrefixTop : kTop, prefix, fill,
                            name + (prefix ? ", prefix, " : ", ") + std::to_string(span) + " ids");
}

// ---------------------------------------------------------------- the merge

void merge() {
    constexpr unsigned vocab = 4096, width = 64, rows = 40;
    std::mt19937 random(5);
    ds::lower::Shards shards;
    std::vector<Candidate> expected;
    for (auto& s : shards) s.assign(size_t(rows) * width, kNone);
    for (unsigned row = 0; row < rows; ++row) {
        std::vector<Candidate> pool;
        for (unsigned r = 0; r < 4; ++r) {
            std::vector<int32_t> ids(vocab / 4);
            std::iota(ids.begin(), ids.end(), int32_t(r * vocab / 4));
            std::shuffle(ids.begin(), ids.end(), random);
            const unsigned listed = 16 + random() % (width - 15);
            for (unsigned j = 0; j < listed; ++j) {
                shards[r][size_t(row) * width + j] = {ids[j], float(random() % 9)};
                pool.push_back(shards[r][size_t(row) * width + j]);
            }
        }
        const auto top = best(std::move(pool), width);
        expected.insert(expected.end(), top.begin(), top.end());
    }
    const auto merged = [&](const ds::lower::Shards& from) {
        std::vector<Candidate> out(size_t(rows) * width);
        for (unsigned part = 0; part < 4; ++part)
            ds::lower::merge_candidates(from, part * rows / 4, (part + 1) * rows / 4, width, vocab, out);
        return out;
    };
    const auto got = merged(shards);
    CHECK(std::equal(got.begin(), got.end(), expected.begin(), expected.end(), same));

    const auto refused = [&](const std::function<void(ds::lower::Shards&)>& spoil) {
        auto bad = shards;
        spoil(bad);
        return refusal([&] { merged(bad); });
    };
    const size_t at = size_t(7) * width;
    CHECK(has(refused([&](auto& s) { s[1][at + 1].id = s[1][at].id; }), "invalid or duplicate TP4 candidate row 7"));
    CHECK(has(refused([&](auto& s) { s[2][at].id = s[0][at].id; }), "invalid or duplicate TP4 candidate row 7"));
    CHECK(has(refused([&](auto& s) { s[0][at].id = int32_t(vocab); }), "invalid or duplicate TP4 candidate row 7"));
    CHECK(has(refused([&](auto& s) { s[0][at].id = -2; }), "invalid or duplicate TP4 candidate row 7"));
    CHECK(has(refused([&](auto& s) { s[3][at].score = std::nanf(""); }), "invalid or duplicate TP4 candidate row 7"));
    CHECK(has(refused([&](auto& s) { for (auto& one : s) std::fill_n(one.begin() + long(at), width, kNone); }),
              "short TP4 candidate row 7"));
}

// ---------------------------------------------------------------- the boot check

struct Page {};
// The port's backend, with everything but the bind left out.
struct IdleBackend {
    using Page = ::Page;
    template<Op, class... Args> bool prepare(Args&&...) { return true; }
    template<Op, class... Args> bool run(Args&&...) { return false; }
    template<class... Args> bool fence(Args&&...) { return true; }
    template<class... Args> bool pin(Args&&...) { return false; }
    template<class... Args> bool append(Args&&...) { return false; }
    template<class... Args> bool vote(Args&&...) { return false; }
    template<class... Args> std::unique_ptr<Page> clone(Args&&...) { return {}; }
    template<class Group> ds::Root<Page>* live(Group&, unsigned) { return nullptr; }
    template<class Group> void release(Group&) noexcept {}
    template<class Group> void drain(Group&) noexcept {}
};
struct CountingCrew : Crew {
    Bytes free = 0;
    Bytes free_hbm_bytes() const { return free; }
};

// The figures the drafter printed at its live start on 2026-12-27, a rank.
struct Live {
    static constexpr Bytes reclaimed = 2174091264, pack = 2116685824, arena = 19639552, other_peak = 143889920, code = 114944;
    static constexpr Bytes placed = pack + arena + other_peak + code;
    // The crew's own count on the release before, with the built-in drafter still loaded.
    static constexpr Bytes counted = 7263899648;
};

struct Boot {
    std::filesystem::path objects;
    std::array<ds::State, 4> states;
    IdleBackend backend;

    explicit Boot(const std::filesystem::path& folder) : objects(folder) {
        // Five objects whose padded texts add up to the live code size.
        size_t left = Live::code;
        for (const auto& k : sp::kernels) {
            const size_t bytes = &k == std::end(sp::kernels) - 1 ? left : 23040;
            write_object(objects, std::string(k.symbol), bytes);
            left -= bytes;
        }
        for (unsigned r = 0; r < 4; ++r) states[r] = made_state(r);
    }
    // Binds the port and tells why not. Whatever happens, nothing stays on a card.
    template<class Group>
    std::string bind(Group& crew, Bytes other_peak = Live::other_peak) {
        std::array<ds::Allocation, 4> alloc;
        for (unsigned r = 0; r < 4; ++r)
            alloc[r] = {(Bytes(r) + 100) << 40, (Bytes(r) + 200) << 40, Live::arena, {0, Live::reclaimed, Live::pack, other_peak, 0}};
        std::string err;
        auto port = ds::PortCore<Group, IdleBackend>::create(crew, backend, objects, states, alloc, {int(kVocab), 128799, 1, 128, 1, 8}, err);
        if (port) {
            CHECK(err.empty() && port->additional_bytes() == Live::code);
            for (unsigned r = 0; r < 4; ++r) CHECK(crew.dev(r).memory.held == Live::code);
        }
        const bool bound = port != nullptr;
        port.reset();
        for (unsigned r = 0; r < 4; ++r) CHECK(crew.dev(r).memory.held == 0);
        CHECK(bound == err.empty());
        return err;
    }
};

void boot(const std::filesystem::path& scratch) {
    Boot start(scratch / "boot_objects");
    CHECK(sp::Scratch::plan(8).bytes == Live::arena);
    const auto counted = [&](Bytes free, Bytes room = ~Bytes(0), unsigned small_card = 0) {
        CountingCrew crew;
        crew.free = free;
        crew.dev(small_card).room = room;
        return start.bind(crew);
    };
    // The live start: the drafter takes more than the built-in one gave back, so its net saving is zero.
    const ds::Allocation live{0, 0, Live::arena, {0, Live::reclaimed, Live::pack, Live::other_peak, 0}};
    CHECK(ds::net_saving(start.states[0], live, Live::code) == 0);
    const std::string admitted = counted(Live::counted);
    CHECK_NOTE(admitted.empty(), admitted);

    // The margin of 4 GiB, to the byte.
    CHECK(ds::least_free_hbm == Bytes(4) << 30);
    const Bytes edge = Live::placed + ds::least_free_hbm;
    CHECK(counted(edge + 1).empty());
    const std::string low = counted(edge);
    CHECK_NOTE(has(low, "does not fit") && has(low, "rank 0") && has(low, "net saving 0 B"), low);
    CHECK(has(counted(Live::placed), "does not fit"));
    CHECK(has(counted(0), "does not fit"));

    // The count says yes and the card has no room: for the rows and slabs that come later, or for the code itself.
    CHECK(counted(Live::counted, Live::code + Live::other_peak).empty());
    const std::string full = counted(Live::counted, Live::code + Live::other_peak - 1, 2);
    CHECK_NOTE(has(full, "no room for 143889920 B") && has(full, "rank 2") && has(full, "simulated card is full"), full);
    const std::string none = counted(Live::counted, Live::code - 1, 3);
    CHECK_NOTE(has(none, "invalid TPC code allocation on rank 3"), none);

    // A crew that keeps no count is held to the proven net saving, as before.
    const auto uncounted = [&](Bytes other_peak) {
        Crew crew;
        return start.bind(crew, other_peak);
    };
    const Bytes given_back = Live::reclaimed - Live::pack - Live::arena - Live::code;
    CHECK(has(uncounted(Live::other_peak), "does not fit"));
    CHECK(uncounted(given_back - ds::minimum_saving).empty());
    CHECK(has(uncounted(given_back - ds::minimum_saving + 1), "does not fit"));
}

// ---------------------------------------------------------------- parity

// A BF16 of either sign from 2^-9 up to 1/2.
uint16_t small_half(uint32_t bits) { return uint16_t((bits & 0x807fu) | ((118 + (bits >> 8 & 7)) << 7)); }
void fill_row(uint16_t* out, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 17u;
    for (unsigned k = 0; k < kHidden; ++k) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[k] = small_half(s >> 8);
    }
}

// The drafter's lowering over four cards, with a head whose rows repeat: about three ids share a row, on one card or on
// several, so exact ties run over most cuts.
class Rig {
    std::array<ds::State, 4> states;
    std::array<ds::Allocation, 4> alloc{};
    std::array<Bytes, 4> heads{};

public:
    const unsigned vocab, chats;
    Crew crew;
    ds::lower::Binding<Crew> binding;
    std::vector<sp::Quad> graph;
    std::vector<int32_t> listed;  // the prefix ids of the pack

    Rig(unsigned vocab_size, unsigned batch, const std::filesystem::path& objects) : vocab(vocab_size), chats(batch) {
        for (const auto& name : ds::lower::images) write_object(objects, std::string(name));
        const auto scratch = sp::Scratch::plan(16);
        for (unsigned r = 0; r < 4; ++r) {
            states[r] = made_state(r);
            auto& memory = crew.dev(r).memory;
            alloc[r] = {memory.make(states[r].header.data_bytes), memory.make(scratch.bytes), scratch.bytes, {}};
            alloc[r].memory.pack = states[r].header.data_bytes;
            sp::detail::Graph(graph, sp::Rank::loaded(states[r], alloc[r].payload, alloc[r].arena, scratch.bytes, alloc[r].memory), r,
                              scratch, chats);
        }
        std::string err;
        demand(binding.install(crew, objects, states, alloc, {int(vocab), 5, 1, 16, 4, 16}, err), err);
        for (unsigned r = 0; r < 4; ++r) heads[r] = crew.dev(r).memory.make(head_bytes() + 256);
        split(4, 4, [&](unsigned r, unsigned) {
            split(vocab / 4, kWorkers, [&](unsigned first, unsigned last) {
                for (unsigned i = first; i < last; ++i) fill_row(head_row(r * vocab / 4 + i), shared_row(r * vocab / 4 + i));
            });
        });
        list_prefix();
        for (const Op op : {Op::head_top1024, Op::prefix_top16})
            for (unsigned r = 0; r < 4; ++r) {
                const Bytes at = find(op, op == Op::head_top1024 ? -1 : 0)[r].inputs[0].address;
                auto* x = crew.dev(r).memory.view<uint16_t>(at, size_t(rows()) * kHidden);
                for (unsigned i = 0; i < rows(); ++i) fill_row(x + size_t(i) * kHidden, 900000000u + i);
            }
    }
    unsigned rows() const { return 8 * chats; }
    Bytes head_bytes() const { return Bytes(vocab / 4) * kHidden * 2; }
    const uint16_t* head_part(unsigned r) const { return crew.all[r]->card.device.memory.view<uint16_t>(heads[r], head_bytes() / 2); }
    // The same rows for every op.
    const uint16_t* hidden() const {
        return crew.all[0]->card.device.memory.view<uint16_t>(find(Op::head_top1024)[0].inputs[0].address, size_t(rows()) * kHidden);
    }
    const sp::Quad& find(Op op, int hop = -1) const {
        for (const auto& q : graph)
            if (q[0].op == op && (hop < 0 || q[0].hop == hop)) return q;
        throw std::runtime_error("no such call");
    }
    // Moves the head by `offset` bytes on every card, as a new pack placement would.
    void move_heads(Bytes offset) {
        for (unsigned r = 0; r < 4; ++r) {
            auto* from = crew.dev(r).memory.view<unsigned char>(heads[r], head_bytes() + offset);
            std::memmove(from + offset, from, head_bytes());
            heads[r] += offset;
        }
    }

    ds::lower::Plan compile(const sp::Quad& q, bool matrix) {
        binding.matrix_head = matrix;
        const auto lane = [&](unsigned r) {
            Rank& m = *crew.all[r];
            return ds::lower::Backend::Lane<Rank>{m, m.card.device, m.driver, m.mtp_compact_moe, *m.reduce};
        };
        std::string err;
        auto plan = ds::dspine2_compile(crew, {lane(0), lane(1), lane(2), lane(3)}, q, err);
        demand(!plan.steps.empty(), err);
        return plan;
    }
    // The rows every rank ends up with, after a launch over an output full of rubbish.
    std::vector<Candidate> run(const sp::Quad& q, const ds::lower::Plan& plan) {
        const auto& out = q[0].outputs[0];
        const size_t n = size_t(out.shape.width) * out.shape.height * out.shape.element_bytes / sizeof(Candidate);
        for (unsigned r = 0; r < 4; ++r) std::memset(crew.dev(r).memory.view<Candidate>(q[r].outputs[0].address, n), 0x5a, n * 8);
        // The scalar kernel finds the head through the launch table, the matrix engine through the pinned views.
        sp::BatchViews views{};
        for (unsigned r = 0; r < 4; ++r) {
            views[r].head = heads[r];
            crew.dev(r).memory.view<Bytes>(binding.table(r), 2)[1] = heads[r];
        }
        const std::vector<sp::Chat> live(chats);
        for (const auto& step : plan.steps) {
            std::string err;
            if (const auto* local = std::get_if<ds::lower::Plan::Local>(&step)) {
                demand(crew.dspine2_cards([&](unsigned r, std::string& why) {
                    ge::PreparedChain chain{};
                    auto& dev = crew.dev(r);
                    return dev.prepare_chain((*local)[r].ops, chain, (*local)[r].options, &why) && dev.launch_chain_sync(chain, nullptr, &why);
                }, err), err);
            } else {
                demand(std::get<ds::lower::Backend::Boundary>(step)(q, views, live, 5, err), err);
            }
        }
        std::vector<Candidate> got(n);
        for (unsigned r = 0; r < 4; ++r) {
            const auto* from = crew.dev(r).memory.view<Candidate>(q[r].outputs[0].address, n);
            if (r == 0) got.assign(from, from + n);
            CHECK(std::equal(got.begin(), got.end(), from, same));
        }
        return got;
    }
    std::vector<Candidate> run(const sp::Quad& q, bool matrix) { return run(q, compile(q, matrix)); }

private:
    uint32_t shared_row(unsigned id) const { return (id * 2654435761u >> 7) % (vocab / 3); }
    uint16_t* head_row(unsigned id) {
        const unsigned r = id / (vocab / 4);
        return crew.dev(r).memory.view<uint16_t>(heads[r] + Bytes(id % (vocab / 4)) * kHidden * 2, kHidden);
    }
    // 8192 prefix ids. A small vocabulary leaves two of three outside of it, and lists some twice.
    void list_prefix() {
        std::mt19937 random(11);
        std::vector<uint64_t> ids(sp::Geometry::core_k);
        for (auto& id : ids) id = random() % std::max(vocab, 3u * 8192);
        for (unsigned r = 0; r < 4; ++r)
            std::memcpy(crew.dev(r).memory.view<uint64_t>(find(Op::prefix_top16)[r].inputs[1].address, ids.size()), ids.data(), ids.size() * 8);
        for (const auto id : ids)
            if (id < vocab) listed.push_back(int32_t(id));
        std::ranges::sort(listed);
        listed.erase(std::unique(listed.begin(), listed.end()), listed.end());
    }
};

// How close two rankings of the same rows are.
struct Closeness {
    size_t rows = 0, exact = 0, ids = 0, shared = 0, broken = 0, moved = 0;
    double cosine = 1;

    void add(const std::vector<Candidate>& got, const std::vector<Candidate>& want, unsigned width) {
        demand(got.size() == want.size(), "compared rankings differ in size");
        for (size_t at = 0; at < want.size(); at += width) {
            std::map<int32_t, float> known;
            double ab = 0, aa = 0, bb = 0;
            for (size_t j = at; j < at + width; ++j) {
                known.emplace(want[j].id, want[j].score);
                broken += got[j].id < 0 || !std::isfinite(got[j].score);
                ab += double(got[j].score) * want[j].score;
                aa += double(got[j].score) * got[j].score;
                bb += double(want[j].score) * want[j].score;
            }
            size_t common = 0;
            for (size_t j = at; j < at + width; ++j) {
                const auto it = known.find(got[j].id);
                if (it == known.end()) continue;
                ++common;
                moved += it->second != got[j].score;
            }
            ++rows;
            ids += width;
            shared += common;
            exact += common == width;
            cosine = std::min(cosine, ab / std::sqrt(aa * bb));
        }
    }
    double overlap() const { return 100. * double(shared) / double(ids); }
};
struct Totals {
    size_t rows = 0, tied = 0;
    Closeness top16, top1024;
};

// Rows of the best ids by a plain sort over all scores, for the whole vocabulary or for the prefix ids of slots 0 to 6.
std::vector<Candidate> sorted_rows(const Rig& rig, const std::vector<float>& scores, bool prefix, Totals& totals) {
    const unsigned want = prefix ? kPrefixTop : kTop;
    std::vector<std::vector<Candidate>> rows(rig.rows());
    std::atomic<size_t> tied = 0;
    split(rig.rows(), 4 * kWorkers, [&](unsigned first, unsigned last) {
        for (unsigned row = first; row < last; ++row) {
            if (prefix && row % 8 == 7) continue;
            std::vector<Candidate> all;
            const auto add = [&](int32_t id) { all.push_back({id, scores[size_t(id) * rig.rows() + row]}); };
            if (prefix) for (const int32_t id : rig.listed) add(id);
            else for (unsigned id = 0; id < rig.vocab; ++id) add(int32_t(id));
            bool over = false;
            rows[row] = best(std::move(all), want, &over);
            tied += over;
        }
    });
    std::vector<Candidate> out;
    for (const auto& row : rows) out.insert(out.end(), row.begin(), row.end());
    totals.rows += out.size() / want;
    totals.tied += tied;
    return out;
}
std::vector<float> all_scores(const Rig& rig) {
    const unsigned span = rig.vocab / 4, rows = rig.rows();
    std::vector<float> out(size_t(rig.vocab) * rows);
    split(rig.vocab, 4 * kWorkers, [&](unsigned first, unsigned last) {
        for (unsigned r = 0; r < 4; ++r) {
            const unsigned from = std::max(first, r * span), to = std::min(last, (r + 1) * span);
            if (from < to) dots(rig.hidden(), rows, rig.head_part(r), kHidden, from - r * span, to - r * span, Order::scalar_kernel, &out[size_t(from) * rows]);
        }
    });
    return out;
}

void compare(Rig& rig, bool scalar_too, Totals& totals) {
    const auto scores = all_scores(rig);
    for (const auto& [op, hop] : {std::pair{Op::head_top1024, -1}, {Op::prefix_top16, 0}, {Op::prefix_top16, 1}}) {
        const auto& q = rig.find(op, hop);
        const bool prefix = op == Op::prefix_top16;
        const std::string what = ds::lower::label(q[0]) + ", vocabulary " + std::to_string(rig.vocab);
        const auto expected = sorted_rows(rig, scores, prefix, totals);
        const auto equal = [&](const std::vector<Candidate>& got) { return std::equal(got.begin(), got.end(), expected.begin(), expected.end(), same); };
        if (scalar_too) CHECK_NOTE(equal(rig.run(q, false)), what + ", scalar kernels");
        g_order = Order::scalar_kernel;
        if (hop != 1) CHECK_NOTE(equal(rig.run(q, true)), what + ", matrix engine");
        // Another order of additions moves the last bits of a score, so only near ties may change places.
        g_order = Order::interleaved;
        const auto other = rig.run(q, true);
        (prefix ? totals.top16 : totals.top1024).add(other, expected, prefix ? kPrefixTop : kTop);
        if (!prefix) {  // the sixteen best of the whole vocabulary as well
            const auto first16 = [](const std::vector<Candidate>& from) {
                std::vector<Candidate> out;
                for (size_t at = 0; at < from.size(); at += kTop) out.insert(out.end(), from.begin() + long(at), from.begin() + long(at + kPrefixTop));
                return out;
            };
            totals.top16.add(first16(other), first16(expected), kPrefixTop);
        }
        g_order = Order::scalar_kernel;
    }
}

// The chain of a scan is built once a card, again when the head moves, and a head the engine cannot read is scanned by
// the scalar kernel.
void kept_chains(Rig& rig) {
    const auto& q = rig.find(Op::head_top1024);
    const auto plan = rig.compile(q, true);
    auto& dev = rig.crew.dev(3);
    const unsigned prepared = dev.prepared, gemms = dev.matrix_ops;
    const auto first = rig.run(q, plan);
    const auto equal = [&](const std::vector<Candidate>& got) { return std::equal(got.begin(), got.end(), first.begin(), first.end(), same); };
    CHECK(equal(rig.run(q, plan)));
    CHECK(dev.prepared == prepared + 1 && dev.matrix_ops == gemms + 2);
    rig.move_heads(256);
    CHECK(equal(rig.run(q, plan)));
    CHECK(dev.prepared == prepared + 2 && dev.matrix_ops == gemms + 3);
    rig.move_heads(0);
    CHECK(equal(rig.run(q, plan)));
    CHECK(dev.prepared == prepared + 2);
}
void unaligned_head(Rig& rig) {
    const auto& q = rig.find(Op::head_top1024);
    const auto expected = rig.run(q, true);
    auto& dev = rig.crew.dev(0);
    const unsigned gemms = dev.matrix_ops;
    rig.move_heads(128);
    const auto got = rig.run(q, true);
    CHECK(dev.matrix_ops == gemms);
    CHECK(std::equal(got.begin(), got.end(), expected.begin(), expected.end(), same));
}

void parity(unsigned chats, const std::filesystem::path& scratch) {
    demand(chats >= 1 && chats <= 16, "1 to 16 chats");
    const auto objects = scratch / ("objects_" + std::to_string(chats));
    Totals totals;
    {  // a small vocabulary, so that the scalar kernels can run at every batch size
        Rig rig(8192, chats, objects);
        compare(rig, true, totals);
        if (chats == 1) kept_chains(rig);
    }
    if (chats == 1) {
        Rig rig(8192, chats, objects);
        unaligned_head(rig);
    }
    {
        Rig rig(kVocab, chats, objects);
        compare(rig, chats == 1, totals);
    }
    CHECK(totals.tied * 4 > totals.rows);  // the rows do test ties at the cut
    for (const auto* c : {&totals.top16, &totals.top1024}) {
        CHECK(c->broken == 0);
        CHECK(c->moved * 2 > c->ids);  // the other order does change the scores
        CHECK_NOTE(c->cosine >= 0.9999, std::to_string(c->cosine));
        CHECK_NOTE(c->overlap() >= 99.9, std::to_string(c->overlap()));
    }
    std::printf("parity %u chats: %zu rows, a tie over the cut in %zu, bit identical in the scalar order of additions; in another order "
                "cosine %.9f, top 16 overlap %.4f %% (%zu of %zu rows the same ids), top 1024 overlap %.4f %%, %.1f %% of the scores moved\n",
                chats, totals.rows, totals.tied, std::min(totals.top16.cosine, totals.top1024.cosine), totals.top16.overlap(),
                totals.top16.exact, totals.top16.rows, totals.top1024.overlap(), 100. * double(totals.top1024.moved) / double(totals.top1024.ids));
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    bool known = true;
    const std::string failed = refusal([&] {
        if (mode == "descriptors" && argc == 2) descriptors();
        else if (mode == "select" && argc == 2) select();
        else if (mode == "merge" && argc == 2) merge();
        else if (mode == "boot" && argc == 3) boot(argv[2]);
        else if (mode == "parity" && argc == 4) parity(unsigned(std::atoi(argv[2])), argv[3]);
        else known = false;
    });
    if (!known) {
        std::fprintf(stderr, "usage: %s descriptors | select | merge | boot <scratch> | parity <chats> <scratch>\n", argv[0]);
        return 2;
    }
    if (!failed.empty()) {
        std::fprintf(stderr, "FAIL: %s\n", failed.c_str());
        ++g_failures;
    }
    std::printf("%s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------- the kernel source on the host

// Last in the file, because the kernel's short macro names stay defined after it.
namespace sim {
thread_local const Memory* memory = nullptr;
thread_local std::array<Tensor, 16> tensors;
thread_local int first_box = 0, boxes = 0;

using tensor = int;
struct int5 { int x = 0, y = 0, z = 0, w = 0, v = 0; };
template<class T, int N> struct Vec {
    T lane[N];
    Vec() = default;
    Vec(T v) { std::fill_n(lane, N, v); }
    template<class S, int M> explicit Vec(const Vec<S, M>& src) {
        static_assert(sizeof(src) == sizeof(lane));
        std::memcpy(lane, src.lane, sizeof(lane));
    }
#define SIM_OP(op) friend Vec operator op(const Vec& a, const Vec& b) { \
        Vec r; for (int i = 0; i < N; ++i) r.lane[i] = T(a.lane[i] op b.lane[i]); return r; }
    SIM_OP(+) SIM_OP(-) SIM_OP(*) SIM_OP(>>) SIM_OP(<<) SIM_OP(&) SIM_OP(|) SIM_OP(^)
#undef SIM_OP
    Vec& operator+=(const Vec& b) { return *this = *this + b; }
};
using float64 = Vec<float, 64>;
using uint64 = Vec<unsigned, 64>;
using int64 = Vec<int, 64>;
using bfloat128 = Vec<uint16_t, 128>;
using uchar256 = Vec<unsigned char, 256>;
struct float128 { float64 v1, v2; };
constexpr int SW_LINEAR = 0, SW_RZ = 1, SW_RHNE = 2;
constexpr int SW_GROUP0_EN = 0, SW_GROUP1_EN = 0, SW_DUAL_GROUP0_EN = 0, SW_DUAL_GROUP1_EN = 0, SW_DUAL_GROUP2_EN = 0,
              SW_DUAL_GROUP3_EN = 0;

uint16_t to_bf16(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return std::isnan(x) ? uint16_t((u >> 16) | 64u) : uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
int to_int(float x, int mode) { return int(mode == SW_RZ ? x : std::nearbyint(x)); }
int s_convert_f32_to_i32(float x, int mode) { return to_int(x, mode); }
float s_convert_bf16_to_f32(uint16_t x) { return from_bf16(x); }
uint16_t s_convert_f32_to_bf16(float x, int) { return to_bf16(x); }
uint64 as_uint64(const int64& a) { return uint64(a); }
uint64 as_uint64(const float64& a) { return uint64(a); }
int64 as_int64(const uint64& a) { return int64(a); }
float64 as_float64(const uint64& a) { return float64(a); }
uint64 read_lane_id_4b_b() {
    uint64 a;
    std::iota(a.lane, a.lane + 64, 0u);
    return a;
}
#define SIM_SELECT(name, C, R, op) R name(const C& a, const C& b, const R& x, const R& y) { \
        R r; for (int i = 0; i < 64; ++i) r.lane[i] = a.lane[i] op b.lane[i] ? x.lane[i] : y.lane[i]; return r; }
SIM_SELECT(v_f32_sel_geq_u32_b, uint64, float64, >=)
SIM_SELECT(v_u32_sel_less_u32_b, uint64, uint64, <)
SIM_SELECT(v_u32_sel_eq_u32_b, uint64, uint64, ==)
SIM_SELECT(v_i32_sel_eq_i32_b, int64, int64, ==)
#undef SIM_SELECT
float64 v_convert_i32_to_f32_b(const int64& x) {
    float64 y;
    std::copy_n(x.lane, 64, y.lane);
    return y;
}
int64 v_convert_f32_to_i32_b(const float64& x, int mode) {
    int64 y;
    for (int i = 0; i < 64; ++i) y.lane[i] = to_int(x.lane[i], mode);
    return y;
}
float128 convert_bfloat128_to_float128(const bfloat128& x, int) {
    float128 y;
    for (int i = 0; i < 64; ++i) y.v1.lane[i] = from_bf16(x.lane[i]);
    for (int i = 0; i < 64; ++i) y.v2.lane[i] = from_bf16(x.lane[i + 64]);
    return y;
}
bfloat128 convert_float128_to_bfloat128(const float128& x, int) {
    bfloat128 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = to_bf16(x.v1.lane[i]);
    for (int i = 0; i < 64; ++i) r.lane[i + 64] = to_bf16(x.v2.lane[i]);
    return r;
}
float64 v_f32_mov_group_b(const float64& x, unsigned, int, const float64&) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[i ^ 8];
    return r;
}
struct Quarters { int from[4]; };
float64 mov_quarters(const float64& x, const Quarters& q) {
    float64 r;
    for (int i = 0; i < 64; ++i) r.lane[i] = x.lane[16 * q.from[i / 16] + i % 16];
    return r;
}
// Index bits 0 to 2 pick one of 8 lanes and bit 5 the group of 8 they are in, of the lane's own 16.
float64 v_f32_shuffle_b(const float64& x, const uchar256& pick, int, const float64&) {
    const int from = (pick.lane[0] & 7) + ((pick.lane[0] & 32) >> 2);
    float64 r;
    for (int g = 0; g < 64; g += 16)
        for (int i = 0; i < 16; ++i) r.lane[g + i] = x.lane[g + from];
    return r;
}

std::array<int, 1> get_index_space_offset() { return {first_box}; }
std::array<int, 1> get_index_space_size() { return {boxes}; }
unsigned get_tensor_base_addr_low(int t) { return unsigned(tensors[size_t(t)].va); }
unsigned get_tensor_base_addr_high(int t) { return unsigned(tensors[size_t(t)].va >> 32); }
void set_tensor_base_addr_low(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (va & ~Bytes(0xffffffffu)) | v;
}
void set_tensor_base_addr_high(int t, unsigned v) {
    auto& va = tensors[size_t(t)].va;
    va = (Bytes(v) << 32) | unsigned(va);
}
void set_dim_size(int t, int, unsigned n) { tensors[size_t(t)].width = n; }
unsigned char* gen_addr(int5 p, int t, int count = 1) {
    const auto& a = tensors[size_t(t)];
    if (p.x < 0 || p.y < 0 || unsigned(p.x + count) > a.width || unsigned(p.y) >= a.height)
        throw std::runtime_error("tensor " + std::to_string(t) + " read or written at " + std::to_string(p.x) + "," +
                                 std::to_string(p.y) + " of " + std::to_string(a.width) + "x" + std::to_string(a.height));
    const unsigned size = a.type == ge::kTpcDtBf16 ? 2u : 4u;
    return memory->at(a.va + (Bytes(p.y) * a.width + unsigned(p.x)) * size, Bytes(count) * size);
}
#define SIM_SCALAR(name, T) \
    T s_##name##_ld_g(const unsigned char* p) { T v; std::memcpy(&v, p, sizeof v); return v; } \
    void s_##name##_st_g(unsigned char* p, T v) { std::memcpy(p, &v, sizeof v); }
SIM_SCALAR(i32, int)
SIM_SCALAR(bf16, uint16_t)
SIM_SCALAR(f32, float)
#undef SIM_SCALAR
#define SIM_VECTOR(name, V, N) \
    V v_##name##_ld_tnsr_b(int5 p, int t) { \
        V r; std::memcpy(r.lane, gen_addr(p, t, N), sizeof r.lane); return r; } \
    void v_##name##_st_tnsr_partial(int5 p, int t, const V& v, int last, int off) { \
        std::memcpy(gen_addr(p, t, last + 1), v.lane + off, size_t(last + 1) * sizeof v.lane[0]); } \
    void v_##name##_st_tnsr(int5 p, int t, const V& v) { v_##name##_st_tnsr_partial(p, t, v, N - 1, 0); }
SIM_VECTOR(i32, int64, 64)
SIM_VECTOR(bf16, bfloat128, 128)
SIM_VECTOR(f32, float64, 64)
#undef SIM_VECTOR

// An engine's local memory is its thread's here.
#define MkWrA(...) 0
#define __local__ thread_local
#define v_f32_mov_dual_group_all_b(x, mask, a, b, c, d, write, old) mov_quarters(x, Quarters{{a, b, c, d}})
#define main run
#include <banz_dsv41_dspine2_b8_p3.c>
#undef main

void run_kernel(const Memory& m, std::span<const Tensor> args, const std::vector<uint32_t>& scalars, unsigned grid) {
    demand(args.size() <= tensors.size() && scalars.size() == 9, "not a scoring launch");
    split(grid, kWorkers, [&](unsigned first, unsigned last) {
        memory = &m;
        tensors = {};
        std::copy(args.begin(), args.end(), tensors.begin());
        first_box = int(first);
        boxes = int(last - first);
        const auto s = [&](size_t i) { return int(scalars[i]); };
        run(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7), s(8));
    });
}
}  // namespace sim
