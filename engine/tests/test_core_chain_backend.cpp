// CTest core_chain_backend: the core card side of a step chain engine (banz/core/chain/chain_backend.hpp) binds a card
// the way both step chains' own binders did before the move (kept below word for word as the oracle, renamed
// old_dd_bind for the four card step chain and old_q4_bind for the other): the same card facts, and every call
// (compile, launch, async launch, wait, HBM staging, free, live kernel epoch) reaches the same card call with the same
// arguments and answer, on a card with an async ring and without; a card type without the async, wait, HBM or pool
// calls keeps the old fallbacks. Host only, fake cards.
#include "banz/core/chain/chain_backend.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace cc = banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    if (g_failures <= 20) std::printf("FAIL %s\n", what.c_str());
}

// A card with every call the binders use; each call writes one line to the log and answers from `answer`.
struct FullCard {
    std::vector<std::string> log;
    bool async     = false;
    bool answer    = true;
    uint64_t epoch = 7ULL;

    bool init_chain_sync(std::string*) { log.emplace_back("init"); return true; }
    void* scal_handle() const noexcept { return reinterpret_cast<void*>(uintptr_t{0x5CA1}); }
    uint64_t scal_instance_id() const noexcept { return 0x1D; }
    uint64_t kernel_epoch() const noexcept { return epoch; }
    uint32_t chain_num_tpc() const noexcept { return 23u; }
    uint32_t chain_num_mme() const noexcept { return 2u; }
    uint64_t sram_base_addr() const noexcept { return 0x1000FFFFFD100000ULL; }
    uint32_t sram_size_bytes() const noexcept { return 40000000u; }
    ::banz::core::ChainPoolBudget* chain_pool_budget() const noexcept {
        return reinterpret_cast<::banz::core::ChainPoolBudget*>(uintptr_t{0xB0D6});
    }
    bool compile_chain_images(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions&,
                              ::ge::CompiledChainImages& out, std::string*) {
        log.emplace_back("compile " + std::to_string(ops.size()));
        out.op_count = static_cast<uint32_t>(ops.size());
        return answer;
    }
    bool launch_chain_sync(const ::ge::PreparedChain& ch, void* timing, std::string*, double timeout_ms) {
        log.emplace_back("sync " + std::to_string(ch.op_count) + " " + std::to_string(timing == nullptr) + " " +
                         std::to_string(timeout_ms));
        return answer;
    }
    bool launch_chain_async(const ::ge::PreparedChain& ch, std::string*) {
        log.emplace_back("async " + std::to_string(ch.op_count));
        return answer;
    }
    bool wait_chain(std::string*, double timeout_ms) {
        log.emplace_back("wait " + std::to_string(timeout_ms));
        return answer;
    }
    bool has_async_chain() const noexcept { return async; }
    bool stage_hbm_mme_chain_image(const std::vector<uint8_t>& img, ::ge::PreparedChain& out, std::string*) {
        log.emplace_back("stage mme " + std::to_string(img.size()));
        out.mme_image_bytes = static_cast<uint32_t>(img.size());
        return answer;
    }
    bool stage_hbm_tpc_chain_image(const std::vector<uint8_t>& img, ::ge::PreparedChain& out, std::string*) {
        log.emplace_back("stage tpc " + std::to_string(img.size()));
        out.tpc_image_bytes = static_cast<uint32_t>(img.size());
        return answer;
    }
    void free_prepared_chain(::ge::PreparedChain& ch) noexcept { log.emplace_back("free " + std::to_string(ch.op_count)); }
};

// A card with only the facts and the synchronous launch.
struct MinimalCard {
    std::vector<std::string> log;
    bool answer = true;

    bool init_chain_sync(std::string*) { log.emplace_back("init"); return true; }
    void* scal_handle() const noexcept { return nullptr; }
    uint64_t scal_instance_id() const noexcept { return 3u; }
    uint64_t kernel_epoch() const noexcept { return 2u; }
    uint32_t chain_num_tpc() const noexcept { return 8u; }
    uint32_t chain_num_mme() const noexcept { return 1u; }
    uint64_t sram_base_addr() const noexcept { return 0x1000ULL; }
    uint32_t sram_size_bytes() const noexcept { return 4096u; }
    bool get_chain_sync_config(::ge::ChainSyncConfig&, std::string*) { log.emplace_back("cfg"); return false; }
    bool launch_chain_sync(const ::ge::PreparedChain& ch, void* timing, std::string*, double timeout_ms) {
        log.emplace_back("sync " + std::to_string(ch.op_count) + " " + std::to_string(timing == nullptr) + " " +
                         std::to_string(timeout_ms));
        return answer;
    }
};

struct OldDdBackend {
    using CompileFn = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops,
                                         const ::ge::ChainBuildOptions& opts,
                                         ::ge::CompiledChainImages& out,
                                         std::string* err)>;
    using LaunchSyncFn    = std::function<bool(const ::ge::PreparedChain& ch, double timeout_ms, std::string* err)>;
    using LaunchAsyncFn   = std::function<bool(const ::ge::PreparedChain& ch, std::string* err)>;
    using WaitChainFn     = std::function<bool(double timeout_ms, std::string* err)>;
    using StageHbmMmeFn =
        std::function<bool(const std::vector<uint8_t>& mme_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using StageHbmTpcFn =
        std::function<bool(const std::vector<uint8_t>& tpc_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using FreeHbmChainFn    = std::function<void(::ge::PreparedChain& ch)>;
    using LiveKernelEpochFn = std::function<uint64_t()>;

    void*           owner_scal        = nullptr;
    uint64_t        owner_instance_id = 0ULL;
    uint64_t        kernel_epoch      = 1ULL;
    uint32_t        num_tpc           = 24u;
    uint32_t        num_mme           = 2u;
    uint64_t        sram_base         = 0x1000FFFFFD000000ULL;
    uint64_t        sram_bytes        = 50329600ULL;
    bool            use_scal_host_ecb = false;
    ::banz::core::ChainPoolBudget* chain_pool_budget = nullptr;
    bool            collective_orders_after_chains = false;
    CompileFn       compile_fn;
    LaunchSyncFn    launch_sync_fn;
    LaunchAsyncFn   launch_async_fn;
    WaitChainFn     wait_chain_fn;
    StageHbmMmeFn   stage_hbm_mme_fn;
    StageHbmTpcFn   stage_hbm_tpc_fn;
    FreeHbmChainFn    free_hbm_chain_fn;
    LiveKernelEpochFn live_kernel_epoch_fn;
};

template <typename CardT>
static OldDdBackend old_dd_bind(CardT& card) {
        std::string init_err;
        (void)card.init_chain_sync(&init_err);
        OldDdBackend b{};
        b.owner_scal        = card.scal_handle();
        b.owner_instance_id = card.scal_instance_id();
        b.kernel_epoch      = card.kernel_epoch();
        b.live_kernel_epoch_fn = [&card]() noexcept -> uint64_t { return card.kernel_epoch(); };
        b.num_tpc           = card.chain_num_tpc();
        b.num_mme           = card.chain_num_mme();
        b.sram_base         = card.sram_base_addr();
        b.sram_bytes        = card.sram_size_bytes();
        b.use_scal_host_ecb = true;
        b.chain_pool_budget = card.chain_pool_budget();
        b.compile_fn        = [&card](const std::vector<::ge::ChainOpSpec>& ops,
                               const ::ge::ChainBuildOptions& opts,
                               ::ge::CompiledChainImages& out,
                               std::string* err) -> bool {
            if constexpr (requires { card.compile_chain_images(ops, opts, out, err); }) {
                return card.compile_chain_images(ops, opts, out, err);
            } else {
                ::ge::ChainSyncConfig sync_cfg{};
                if (!card.get_chain_sync_config(sync_cfg, err)) return false;
                return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
            }
        };
        b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
            return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
        };
        b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
            return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                          : card.launch_chain_sync(ch, nullptr, err, 5000.0);
        };
        b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
            return card.wait_chain(err, timeout_ms);
        };
        b.stage_hbm_mme_fn = [&card](const std::vector<uint8_t>& mme_img,
                                     ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_mme_chain_image(mme_img, io_chain, err);
        };
        b.stage_hbm_tpc_fn = [&card](const std::vector<uint8_t>& tpc_img,
                                     ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_tpc_chain_image(tpc_img, io_chain, err);
        };
        b.free_hbm_chain_fn = [&card](::ge::PreparedChain& ch) noexcept {
            card.free_prepared_chain(ch);
        };
        return b;
}

struct OldQ4Backend {
    using CompileFn = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops,
                                         const ::ge::ChainBuildOptions& opts,
                                         ::ge::CompiledChainImages& out,
                                         std::string* err)>;
    using LaunchSyncFn  = std::function<bool(const ::ge::PreparedChain& ch, double timeout_ms, std::string* err)>;
    using LaunchAsyncFn = std::function<bool(const ::ge::PreparedChain& ch, std::string* err)>;
    using WaitChainFn   = std::function<bool(double timeout_ms, std::string* err)>;

    void*         owner_scal        = nullptr;
    uint64_t      owner_instance_id = 0ULL;
    uint64_t      kernel_epoch      = 1ULL;
    uint32_t      num_tpc           = 24u;
    uint32_t      num_mme           = 2u;
    uint64_t      sram_base         = 0x1000FFFFFD000000ULL;
    uint64_t      sram_bytes        = 50329600ULL;
    uint64_t      first_free        = 0ULL;
    bool          use_scal_host_ecb = false;
    CompileFn     compile_fn;
    LaunchSyncFn  launch_sync_fn;
    LaunchAsyncFn launch_async_fn;
    WaitChainFn   wait_chain_fn;
    bool ordered_async = false;
};

template <typename CardT>
static OldQ4Backend old_q4_bind(CardT& card) {
        std::string init_err;
        (void)card.init_chain_sync(&init_err);
        OldQ4Backend b{};
        b.owner_scal        = card.scal_handle();
        b.owner_instance_id = card.scal_instance_id();
        b.kernel_epoch      = card.kernel_epoch();
        b.num_tpc           = card.chain_num_tpc();
        b.num_mme           = card.chain_num_mme();
        b.sram_base         = card.sram_base_addr();
        b.sram_bytes        = card.sram_size_bytes();
        b.use_scal_host_ecb = true;
        b.compile_fn        = [&card](const std::vector<::ge::ChainOpSpec>& ops,
                               const ::ge::ChainBuildOptions& opts,
                               ::ge::CompiledChainImages& out,
                               std::string* err) -> bool {
            if constexpr (requires { card.compile_chain_images(ops, opts, out, err); }) {
                return card.compile_chain_images(ops, opts, out, err);
            } else {
                ::ge::ChainSyncConfig sync_cfg{};
                if (!card.get_chain_sync_config(sync_cfg, err)) return false;
                return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
            }
        };
        b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
            return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
        };
        if constexpr (requires { card.has_async_chain(); card.launch_chain_async(
                std::declval<const ::ge::PreparedChain&>(), &init_err); card.wait_chain(&init_err, 5000.0); })
            b.ordered_async = card.has_async_chain();
        b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
            if constexpr (requires { card.has_async_chain(); card.launch_chain_async(ch, err); }) {
                return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                              : card.launch_chain_sync(ch, nullptr, err, 5000.0);
            } else {
                return card.launch_chain_sync(ch, nullptr, err, 5000.0);
            }
        };
        b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
            if constexpr (requires { card.wait_chain(err, timeout_ms); }) {
                return card.wait_chain(err, timeout_ms);
            } else {
                (void)timeout_ms;
                (void)err;
                return true;
            }
        };
        return b;
}

template <typename A, typename B>
void same_facts(const A& a, const B& b, const std::string& tag) {
    expect(a.owner_scal == b.owner_scal && a.owner_instance_id == b.owner_instance_id &&
               a.kernel_epoch == b.kernel_epoch && a.num_tpc == b.num_tpc && a.num_mme == b.num_mme &&
               a.sram_base == b.sram_base && a.sram_bytes == b.sram_bytes && a.use_scal_host_ecb == b.use_scal_host_ecb,
           tag + " card facts");
}

// Runs the common calls of a backend on its card and returns the card's log plus the answers.
template <typename Backend, typename CardT>
std::vector<std::string> run_common(const Backend& b, CardT& card) {
    card.log.clear();
    ::ge::PreparedChain ch{};
    ch.op_count = 5u;
    std::string err;
    std::vector<std::string> out;
    out.push_back(std::to_string(b.launch_sync_fn(ch, 12.5, &err)));
    out.push_back(std::to_string(b.launch_async_fn(ch, &err)));
    out.push_back(std::to_string(b.wait_chain_fn(33.0, &err)));
    out.insert(out.end(), card.log.begin(), card.log.end());
    return out;
}

template <typename Backend>
std::vector<std::string> run_hbm(const Backend& b, FullCard& card) {
    card.log.clear();
    std::vector<::ge::ChainOpSpec> ops(3u);
    ::ge::CompiledChainImages compiled{};
    ::ge::PreparedChain ch{};
    ch.op_count = 9u;
    std::string err;
    std::vector<std::string> out;
    out.push_back(std::to_string(b.compile_fn(ops, ::ge::ChainBuildOptions{}, compiled, &err)) + " " +
                  std::to_string(compiled.op_count));
    out.push_back(std::to_string(b.stage_hbm_mme_fn(std::vector<uint8_t>(40u), ch, &err)) + " " +
                  std::to_string(ch.mme_image_bytes));
    out.push_back(std::to_string(b.stage_hbm_tpc_fn(std::vector<uint8_t>(56u), ch, &err)) + " " +
                  std::to_string(ch.tpc_image_bytes));
    b.free_hbm_chain_fn(ch);
    card.epoch = 11ULL;
    out.push_back(std::to_string(b.live_kernel_epoch_fn()));
    out.insert(out.end(), card.log.begin(), card.log.end());
    return out;
}

void check_full_card() {
    for (const bool async : {false, true}) {
        for (const bool answer : {false, true}) {
            const std::string tag = std::string("full async ") + std::to_string(async) + " answer " +
                                    std::to_string(answer);
            FullCard cc_card;
            FullCard dd_card;
            FullCard q4_card;
            for (FullCard* c : {&cc_card, &dd_card, &q4_card}) {
                c->async  = async;
                c->answer = answer;
            }
            cc::ChainBackend core{};
            cc::bind_direct_scal_card(cc_card, core);
            const OldDdBackend dd = old_dd_bind(dd_card);
            const OldQ4Backend q4 = old_q4_bind(q4_card);
            expect(cc_card.log == dd_card.log && cc_card.log == q4_card.log, tag + " init call");
            same_facts(core, dd, tag + " dd");
            same_facts(core, q4, tag + " q4");
            expect(core.chain_pool_budget == dd.chain_pool_budget, tag + " pool budget");
            expect(core.ordered_async == q4.ordered_async && core.ordered_async == async, tag + " ordered async");
            const auto c_run = run_common(core, cc_card);
            expect(c_run == run_common(dd, dd_card), tag + " dd calls");
            expect(c_run == run_common(q4, q4_card), tag + " q4 calls");
            expect(run_hbm(core, cc_card) == run_hbm(dd, dd_card), tag + " dd compile, HBM, free, epoch");
        }
    }
}

void check_minimal_card() {
    for (const bool answer : {false, true}) {
        const std::string tag = std::string("minimal answer ") + std::to_string(answer);
        MinimalCard cc_card;
        MinimalCard q4_card;
        cc_card.answer = answer;
        q4_card.answer = answer;
        cc::ChainBackend core{};
        cc::bind_direct_scal_card(cc_card, core);
        const OldQ4Backend q4 = old_q4_bind(q4_card);
        same_facts(core, q4, tag);
        expect(!core.ordered_async && !q4.ordered_async, tag + " no ordered async");
        expect(core.chain_pool_budget == nullptr, tag + " no pool budget");
        expect(!core.stage_hbm_mme_fn && !core.stage_hbm_tpc_fn && !core.free_hbm_chain_fn, tag + " no HBM staging");
        expect(run_common(core, cc_card) == run_common(q4, q4_card), tag + " q4 calls");
        cc_card.log.clear();
        q4_card.log.clear();
        std::vector<::ge::ChainOpSpec> ops;
        ::ge::CompiledChainImages out{};
        const bool a = core.compile_fn(ops, ::ge::ChainBuildOptions{}, out, nullptr);
        const bool b = q4.compile_fn(ops, ::ge::ChainBuildOptions{}, out, nullptr);
        expect(a == b && cc_card.log == q4_card.log, tag + " compile through the sync config");
    }
}

void check_defaults() {
    const cc::ChainBackend core{};
    const OldDdBackend dd{};
    const OldQ4Backend q4{};
    same_facts(core, dd, "defaults dd");
    same_facts(core, q4, "defaults q4");
    expect(core.chain_pool_budget == nullptr && !core.ordered_async && !core.compile_fn, "defaults empty");
}

}  // namespace

int main() {
    check_defaults();
    check_full_card();
    check_minimal_card();
    std::printf("core_chain_backend: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
