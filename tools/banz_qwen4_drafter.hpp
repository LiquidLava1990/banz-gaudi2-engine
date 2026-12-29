// Qwen4's block drafter (5 layers, a ring of 18 key blocks a sequence), one copy for the one card runner and the TP
// runner: its weights, rooms and tables, its launches, and its two passes (context in, block out). A pass is written
// once and handed to a sink: GroupSink (one barrier a group), ChainSink (signal slots, each launch names what it waits
// for) or a runner's own that launches one by one. What only the one card runner has is asked for by kWideDrafter.
#pragma once

#include "banz/core/host_rows.hpp"
#include "banz/core/room_list.hpp"
#include "banz/core/staged_copy.hpp"
#include "banz_qwen4_p3_drafter_fp8kv.hpp"
#include "banz_qwen4_step_launches.hpp"

#include <array>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace banz::qwen4 {

// One more word in a kept chain's key: a step makes these keys anew, so they go word by word, not byte by byte.
inline uint64_t mix_word(uint64_t h, uint64_t word) noexcept {
    h = (h ^ word) * 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 32u);
}

struct DrafterLayer {
    uint64_t attn_base_k = 0, attn_conv_kp = 0;                        // BF16 [2, 2, 2048], [512, 2048]
    uint64_t in_norm = 0, q_norm = 0, k_norm = 0, post_norm = 0;       // BF16, plain w (no +1)
    uint64_t q_proj = 0, k_proj = 0, v_proj = 0, o_proj = 0;           // BF16 [2048 | 256 | 256 | 2048, 2048]
    uint64_t kv_proj = 0, qkv_proj = 0;                                // BF16 [K; V] and [Q; K; V] side by side
    uint64_t mlp_base_k = 0, mlp_conv_kp = 0;                          // BF16 [2, 2, 2048], [512, 2048]
    uint64_t gate_up_proj = 0, down_proj = 0;                          // BF16 [12288, 2048] without a gap, [2048, 6144]
    // FP8_143 with one scale a 128 rows (`df2_draft_fp8`); q, k and v lie in qkv.
    uint64_t qkv_f8 = 0, q_f8 = 0, k_f8 = 0, v_f8 = 0, o_f8 = 0, gate_up_f8 = 0, down_f8 = 0;
    uint64_t qkv_sc = 0, q_sc = 0, k_sc = 0, v_sc = 0, o_sc = 0, gate_up_sc = 0, down_sc = 0;
};

// A weight file mapped for reading, with its table of tensors.
class MappedTensors {
  public:
    MappedTensors() = default;
    MappedTensors(const MappedTensors&)            = delete;
    MappedTensors& operator=(const MappedTensors&) = delete;
    ~MappedTensors() {
        if (map_ != nullptr) ::munmap(map_, bytes_);
    }
    bool open(const std::string& path) {
        const int   fd = ::open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0) return false;
        const bool sized = ::fstat(fd, &st) == 0 && st.st_size >= 16;
        void*      map   = sized ? ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        ::close(fd);
        if (map == MAP_FAILED) return false;
        map_   = map;
        bytes_ = size_t(st.st_size);
        uint64_t head = 0u;
        std::memcpy(&head, map_, 8u);
        if (8u + head >= bytes_ || head > 1024u * 1024u) return false;
        head_.assign(static_cast<const char*>(map_) + 8u, size_t(head));
        return true;
    }
    const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(map_) + 8u + head_.size(); }
    uint64_t       data_bytes() const noexcept { return bytes_ - 8u - head_.size(); }
    // The tensor's offset in the data, or false when it is missing or of another size.
    bool find(const std::string& name, uint64_t bytes, uint64_t& at) const {
        uint64_t end = 0u;
        if (core::host_rows::parse_safetensors_offset(head_, name, at, end) && end - at == bytes) return true;
        std::fprintf(stderr, "[FAIL] DFlash2 safetensors tensor %s: not there with %llu bytes\n", name.c_str(), (unsigned long long)bytes);
        return false;
    }

  private:
    void*       map_   = nullptr;
    size_t      bytes_ = 0u;
    std::string head_;
};

// One matrix product of a pass: [rows, in] times [in, out].
struct DrafterMul {
    uint32_t          rows, in, out;
    uint64_t          x, w, y;
    ::ge::MmeDType    dt = ::ge::MmeDType::BF16;
};

// What one block pass runs.
struct DrafterPass {
    uint32_t seqs = 1u, block = 8u, rows = 8u;
    uint32_t head_rows = 7u, vocab = 0u;      // rows and ids the head scores
    uint64_t head_in   = 0ULL;
    bool     one_seq = true, compact = true;  // compact: no head row for the anchor
    bool     ids_ready = false;               // block ids and positions came with the upload
    bool     joined    = false;               // norm, turn, store in one launch; convolution, sum, norm in one
    bool     overlap   = false;               // same launches, stores and turns side by side
    bool     box8      = false;               // the FP8 form's attention boxes
    bool     q8 = false, kv8 = false, o8 = false, gate8 = false, down8 = false, head8 = false; // FP8 products
    bool     head = true, project = true, pick = true; // this card scores, projects and picks
    uint64_t pack_to = 0ULL;                  // several sequences: the head's rows packed here
    const ::banz_qwen4_p3_phase3::Df2TopkShardPlan* split = nullptr; // best scores by vocabulary shard
    bool     merge_on_card = false;
    bool     qkv_in_one = false, last_quant = false; // chain only: one product for q, k, v; the last norm quantizes too
    const void* shard_kernel = nullptr;       // chain only: all shards in one launch of this kernel
    uint32_t shard_best = 64u;
};

// Stages a pass's launches in the runner's stream: `close` puts the group behind one barrier.
template <class E>
struct GroupSink {
    static constexpr bool kWaits = false;
    E&                                       e;
    std::vector<const ::ge::PreparedLaunch*> group{};
    bool                                     ok = true;

    uint32_t add(const ::ge::PreparedLaunch* p) {
        ok = ok && p != nullptr;
        group.push_back(p);
        return 0u;
    }
    uint32_t tpc(const char*, const ::ge::TpcLaunchParams& p, uint32_t, core::chain::RowPlace = {}) { return ok ? add(e.get_or_prep_tpc(p)) : 0u; }
    uint32_t mme(const DrafterMul& m, uint32_t) { return ok ? add(e.get_or_prep_mme(m.rows, m.in, m.out, m.x, m.w, m.y, m.dt)) : 0u; }
    void     close() {
        if (ok && !group.empty()) ok = e.async_stream.enqueue_barrier_ops(group.data(), group.size());
        group.clear();
    }
    int32_t slot() const noexcept { return core::chain::kRowNextSlot; }
};

// Writes a pass into a running chain; groups mean nothing here.
template <class E>
struct ChainSink {
    static constexpr bool kWaits = true;
    E&                    e;
    core::chain::StepRows rows;
    bool                  ok = true;

    uint32_t tpc(const char*, ::ge::TpcLaunchParams&& p, uint32_t after, const core::chain::RowPlace& at = {}) {
        ok = ok && p.kernel_text_hbm_va != 0ULL;
        return ok ? rows.launch(std::move(p), after, at) : 0u;
    }
    uint32_t mme(const DrafterMul& m, uint32_t after) {
        const auto* tmpl = ok ? e.get_or_compile_df2_mme_tmpl(m.rows, m.in, m.out, m.dt) : nullptr;
        ok = tmpl != nullptr;
        return ok ? rows.mme(*tmpl, m.x, m.w, m.y, after) : 0u;
    }
    void    close() const noexcept {}
    int32_t slot() noexcept { return rows.ring().alloc_tpc(); }
};

template <class E>
class Drafter : public StepLaunches<E> {
    using Base = StepLaunches<E>;

  public:
    using Launch = typename Base::Launch;
    using Grid   = typename Base::Grid;
    using Base::bf16;
    using Base::fp32;
    using Base::i32;
    using Base::launch;
    using Base::none;
    using Base::over;
    using Base::self;
    using Base::spread;
    using Base::u8;

    static constexpr uint32_t kDf2Layers       = 5u;
    static constexpr uint32_t kDf2BlockSize    = 8u;
    static constexpr uint32_t kDf2MaxBlockSize = 16u;
    static constexpr uint32_t kDf2DraftK       = 7u;
    static constexpr int32_t  kDf2MaskId       = 248077;
    static constexpr uint32_t kDf2RingBlocks   = 18u;  // 18 * 128 = 2304 >= 2048 + 16 + 128
    static constexpr uint32_t kDf2RingCap      = kDf2RingBlocks * 128u;
    static constexpr uint32_t kDf2SelRank      = 256u;
    static constexpr uint32_t kDf2TopkIn       = 64u;  // the fast bitmap path of the top k kernel
    static constexpr uint32_t kDf2TopkSel      = 16u;
    static constexpr double   kDf2RopeTheta    = 10000000.0;
    static constexpr uint32_t kDf2TapWidth     = 5u * shape::kHidden;
    static constexpr uint32_t kDf2SplitMaxOps    = 32u;    // 7 * 3, 12 * 2 and 16 * 2 shards
    static constexpr uint64_t kDf2SplitSlotBytes = 256ULL; // 64 ids or 64 scores
    static constexpr uint64_t kDf2SplitHfScOff   = 2ULL * kDf2SplitMaxOps * kDf2SplitSlotBytes;
    static constexpr uint64_t kDf2MergedScOff    = 1024ULL; // 16 rows of 16 ids

    ::ge::HbmAlloc df2_weight_arena{}, df2_state_arena{}, df2_scratch_arena{};
    bool     df2_ready = false;
    uint32_t df2_max_pos = 4096u, df2_attn_bt_cols = kDf2RingBlocks;
    uint64_t df2_w_fc = 0, df2_w_hnorm = 0, df2_w_fnorm = 0, df2_w_hproj = 0, df2_w_pred = 0, df2_w_succ = 0;
    std::array<DrafterLayer, kDf2Layers> df2_layers{};
    uint64_t df2_cos_tab = 0, df2_sin_tab = 0;                         // FP32 [64, df2_max_pos]
    uint64_t df2_k_cache[kDf2Layers]{}, df2_v_cache[kDf2Layers]{};     // BF16 [128, 128, 2, 18 * sequences]
    uint64_t df2_bt_2d = 0, df2_bt_attn = 0;                           // INT32 [18, sequences], [cols, rows]
    uint64_t s_df2_fc_out = 0, s_df2_ctx_norm = 0, s_df2_ctx_pos = 0, s_df2_ctx_seq = 0;
    uint64_t s_df2_ck[kDf2Layers]{}, s_df2_cv[kDf2Layers]{}, s_df2_ckv[kDf2Layers]{};
    uint64_t s_df2_bonus = 0, s_df2_cur_pos = 0, s_df2_blk_ids = 0, s_df2_blk_pos = 0, s_df2_blk_seq = 0, s_df2_meta = 0, s_df2_mask = 0;
    uint64_t s_df2_x = 0, s_df2_h = 0, s_df2_cf = 0, s_df2_hc = 0, s_df2_q = 0, s_df2_k = 0, s_df2_v = 0;
    uint64_t s_df2_ao = 0, s_df2_ao2 = 0, s_df2_lse = 0, s_df2_gu = 0, s_df2_act = 0, s_df2_hf = 0, s_df2_hf_f8 = 0, s_df2_hf_sc = 0;
    uint64_t s_df2_hproj = 0, s_df2_logits = 0, s_df2_tk_lim = 0, s_df2_tk_ids = 0, s_df2_tk_sc = 0, s_df2_tk_sc_raw = 0, s_df2_tk_sc2 = 0;
    uint64_t s_df2_next_ids = 0, s_df2_tk_split_slab = 0;
    double   df2_load_s = 0.0;

    // ---- weights, rooms, tables ----
    // Maps the weight file, puts it on the card and names every tensor.
    bool load_drafter_weights(const std::string& path, MappedTensors& file) {
        if (!file.open(path)) return false;
        std::string err;
        df2_weight_arena = self_().card.alloc_hbm(core::scalar::align_up(file.data_bytes(), 4096ULL), &err);
        if (!df2_weight_arena.valid()) {
            std::fprintf(stderr, "[FAIL] alloc df2_weight_arena: %s\n", err.c_str());
            return false;
        }
        return upload_drafter(file.data(), file.data_bytes()) && name_drafter_weights(file);
    }

    // The matrix products' templates. Launches prepared before may name templates of other caches: the runner drops them.
    bool open_drafter_products(const std::string& path) {
        E& e = self_();
        if (!e.has_df2_conv || !e.has_df2_sel || !e.has_res_rmsnorm || !e.has_topk) {
            std::fprintf(stderr, "[R%u FAIL] DFlash2 missing TPC ELF(s): conv=%d sel=%d resnorm=%d topk=%d\n", e.geom.rank,
                         int(e.has_df2_conv), int(e.has_df2_sel), int(e.has_res_rmsnorm), int(e.has_topk));
            return false;
        }
        const std::string from = path.empty() ? "/data/banz-packs/qwen4_35b_a3b_tp1/mme_dflash2_tp1.bzf1" : path;
        e.has_df2_mme = e.df2_mme_cache.load_binary(from);
        if (!e.has_df2_mme) std::fprintf(stderr, "[R%u FAIL] load DFlash2 MME cache %s\n", e.geom.rank, from.c_str());
        return e.has_df2_mme;
    }
    void say_drafter_loaded(uint64_t weights, uint64_t rings, uint64_t scratch, double seconds) {
        constexpr double MiB = 1024.0 * 1024.0;
        df2_load_s = seconds;
        if (self().geom.rank != 0u) return;
        std::printf("[DF2] Loaded Qwen4-35B-A3B-Dflash2 on TP%u (%.2f MiB weights + %.2f MiB ring KV + %.2f MiB scratch) in %.3fs!\n",
                    self().geom.tp_size, double(weights) / MiB, double(rings) / MiB, double(scratch) / MiB, df2_load_s);
        std::fflush(stdout);
    }

    // The smallest row count the drafter's products are baked for that holds `rows`.
    static uint32_t pick_df2_m_bucket(uint32_t rows) noexcept {
        for (const uint32_t b : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 128u, 256u, 512u, 1024u})
            if (b >= rows) return b;
        return 2048u;
    }

    struct DrafterContextRows {
        uint32_t rows = 0u, padded = 0u;  // rows taken (the last 2048 at most) and rows the products run on
        uint64_t tap  = 0ULL;             // the first of them
    };
    // Positions (and sequences) of new context rows on the card, the padding behind them zeroed.
    bool stage_drafter_context(uint32_t rows, const int32_t* pos, const int32_t* seq, uint32_t tap_row, DrafterContextRows& c) {
        E& e = self_();
        for (uint32_t i = 0; i < rows; ++i)
            if (pos[i] < 0 || uint32_t(pos[i]) >= df2_max_pos) {
                std::fprintf(stderr, "[FATAL] df2_ingest_ctx C3: pos[%u]=%d OOB [0,%u)\n", i, pos[i], df2_max_pos);
                return false;
            }
        const uint32_t first = rows > 2048u ? rows - 2048u : 0u;
        c.rows   = rows - first;
        c.padded = pick_df2_m_bucket(c.rows);
        if (E::kWideDrafter && uint64_t(tap_row) + first + c.padded > e.max_m) return false;
        c.tap = e.s_df2_tap_cat + uint64_t(tap_row + first) * kDf2TapWidth * 2ULL;
        if (!e.h2d(s_df2_ctx_pos, pos + first, c.rows * 4u) || (seq != nullptr && !e.h2d(s_df2_ctx_seq, seq + first, c.rows * 4u))) return false;
        if (c.padded > c.rows) {
            const uint64_t more = c.padded - c.rows;
            (void)e.zero_hbm(c.tap + uint64_t(c.rows) * kDf2TapWidth * 2ULL, more * kDf2TapWidth * 2ULL);
            (void)e.zero_hbm(s_df2_ctx_norm + uint64_t(c.rows) * shape::kHidden * 2ULL, more * shape::kHidden * 2ULL);
        }
        return true;
    }
    // [keys in the ring, own position, 0, 0] for every row of `seqs` blocks.
    static void fill_drafter_meta(int32_t* meta, uint32_t seqs, uint32_t block, const int32_t* pos) noexcept {
        for (uint32_t s = 0; s < seqs; ++s)
            for (uint32_t r = 0; r < block; ++r, meta += 4) {
                meta[0] = pos[s] + int32_t(block);
                meta[1] = pos[s] + int32_t(r);
                meta[2] = meta[3] = 0;
            }
    }

    // The rings of `seqs` sequences and the tables for blocks of up to `block` rows, computed and on the card.
    bool init_drafter_state(uint32_t seqs, uint32_t block, uint64_t& bytes) {
        df2_max_pos      = std::max(self().max_seq + 64u, 4096u);
        df2_attn_bt_cols = std::max(kDf2RingBlocks, (df2_max_pos + 127u) / 128u);
        core::RoomList rooms;
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            rooms.add(drafter_ring_bytes(seqs), df2_k_cache[l]);
            rooms.add(drafter_ring_bytes(seqs), df2_v_cache[l]);
        }
        rooms.add(uint64_t(df2_max_pos) * 64ULL * 4ULL, df2_cos_tab);
        rooms.add(uint64_t(df2_max_pos) * 64ULL * 4ULL, df2_sin_tab);
        rooms.add(uint64_t(kDf2RingBlocks) * seqs * 4ULL, df2_bt_2d);
        rooms.add(uint64_t(df2_attn_bt_cols) * block * seqs * 4ULL, df2_bt_attn);
        bytes = rooms.bytes();
        return take_rooms(rooms, df2_state_arena) && upload_drafter_tables(seqs, block);
    }
    static constexpr uint64_t drafter_ring_bytes(uint32_t seqs) noexcept { return 128ULL * 128ULL * 2ULL * kDf2RingBlocks * seqs * 2ULL; }

    // Buffers of a pass: `ctx` context rows, `rows` block rows. `extra` adds the runner's own between the shared ones.
    template <class Small, class Late>
    bool init_drafter_scratch(uint64_t ctx, uint64_t rows, uint64_t& bytes, const Small& small, const Late& late) {
        constexpr uint64_t H = shape::kHidden;
        core::RoomList r;
        r.add(ctx * H * 2ULL, s_df2_fc_out);
        r.add(ctx * H * 2ULL, s_df2_ctx_norm);
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            r.add(ctx * 256ULL * 2ULL, s_df2_ck[l]);
            r.add(ctx * 256ULL * 2ULL, s_df2_cv[l]);
            if constexpr (E::kWideDrafter) r.add(ctx * 512ULL * 2ULL, s_df2_ckv[l]);
        }
        r.add(ctx * 4ULL, s_df2_ctx_pos);
        r.add(ctx * 4ULL, s_df2_ctx_seq);
        small(r);
        const std::pair<uint64_t, uint64_t*> body[] = {
            {H, &s_df2_x}, {H, &s_df2_h}, {512u, &s_df2_cf}, {H, &s_df2_hc}, {2048u, &s_df2_q}, {256u, &s_df2_k}, {256u, &s_df2_v},
            {2048u, &s_df2_ao}, {2048u, &s_df2_ao2}, {32u, &s_df2_lse}, {12288u, &s_df2_gu}, {6144u, &s_df2_act}, {H, &s_df2_hf}};
        for (const auto& [width, va] : body) r.add(rows * width * 2ULL, *va);
        late(r);
        bytes = r.bytes();
        return take_rooms(r, df2_scratch_arena);
    }

    // ---- launches ----
    // Two taps' mix over a block. The output never lies on the input: later rows read earlier ones.
    Launch p_df2_conv2(uint64_t x, uint64_t kproj, uint64_t base_k, uint64_t out, uint32_t side, uint32_t rows,
                       uint32_t block = kDf2BlockSize) const {
        if (out == x) Base::refuse("p_df2_conv2", "the output lies on the input");
        return launch(self().k_df2_conv, {bf16(x, shape::kHidden, rows), bf16(kproj, 512u, rows), bf16(base_k, shape::kHidden, 4u), none(),
                                          bf16(out, shape::kHidden, rows)},
                      {0u, side, block}, spread(shape::kHidden / 128u, rows));
    }
    Launch p_df2_rope128(uint64_t x, uint64_t pos, uint32_t heads, uint32_t rows) const {
        const auto t = bf16(x, 128u, heads, rows);
        return launch(self().k_df2_conv, {t, i32(pos, rows), fp32(df2_cos_tab, 64u, df2_max_pos), fp32(df2_sin_tab, 64u, df2_max_pos), t},
                      {1u, 0u, 128u}, spread(heads, rows));
    }
    Launch p_df2_kv_scatter(uint64_t x, uint64_t pos, uint64_t seq, uint64_t ring, uint32_t rows, bool one_seq) const {
        if (rows == 0u || rows > kDf2RingCap) Base::refuse("p_df2_kv_scatter", std::to_string(rows) + " rows for a ring of " + std::to_string(kDf2RingCap));
        const uint32_t seqs = self().drafter_seqs();
        return launch(self().k_df2_conv, {bf16(x, 128u, 2u, rows), i32(pos, rows), i32(df2_bt_2d, kDf2RingBlocks, seqs), i32(seq, rows),
                                          bf16(ring, 128u, 128u, 2u, kDf2RingBlocks * seqs)},
                      {2u, kDf2RingBlocks, one_seq}, spread(2u, rows));
    }
    // Query heads a box of the drafter's attention, and its kernel; the one card runner has other forms.
    uint32_t df2_attn_heads_per_box(uint32_t, bool) const noexcept { return 4u; }
    const auto& df2_attn_kernel() const noexcept { return self().k_attn; }
    // Causal attention of layer `l` over the last 2048 tokens of the ring, s_df2_q to s_df2_ao.
    Launch p_df2_attn(uint32_t l, uint32_t rows, bool box8) const {
        const uint32_t blocks = kDf2RingBlocks * self().drafter_seqs();
        return launch(self().df2_attn_kernel(),
                      {bf16(s_df2_q, 128u, 16u, rows), bf16(df2_k_cache[l], 128u, 128u, 2u, blocks), bf16(df2_v_cache[l], 128u, 128u, 2u, blocks),
                       i32(df2_bt_attn, df2_attn_bt_cols, rows), i32(s_df2_meta, 4u, rows), i32(s_df2_mask, 4u, rows),
                       bf16(s_df2_ao, 128u, 16u, rows), fp32(s_df2_lse, 16u, rows)},
                      {1.0f / std::sqrt(128.0f), 0u, 2048u, 0u, 2u, 0u, 0u, 0.0f},
                      Grid{{16u, rows, 1u}, {self().df2_attn_heads_per_box(rows, box8), std::max(1u, (rows + 5u) / 6u), 1u}});
    }
    // Every norm of the drafter takes its weight as it is (no +1).
    Launch p_df2_rmsnorm(uint64_t x, uint64_t w, uint64_t y, uint32_t width, uint32_t rows) const { return Base::p_rms_norm(x, w, y, width, rows, 0.0f); }
    Launch p_df2_res_rmsnorm(uint64_t delta, uint64_t res, uint64_t gamma, uint64_t res_out, uint64_t norm_out, uint32_t rows) const {
        constexpr uint32_t H = shape::kHidden;
        return launch(self().k_res_rmsnorm, {bf16(delta, H, rows), bf16(res, H, rows), bf16(gamma, H), bf16(res_out, H, rows), bf16(norm_out, H, rows)},
                      {shape::kRmsEps, 0.0f}, Grid{{rows, 1u, 1u}, {std::max(1u, (rows + 23u) / 24u), 1u, 1u}});
    }
    // A block's ids (the anchor, then masks) and positions.
    Launch p_df2_sel_build(uint32_t seqs, uint32_t block = kDf2BlockSize) const {
        const auto d = none();
        return launch(self().k_df2_sel, {i32(s_df2_bonus, seqs), i32(s_df2_cur_pos, seqs), d, d, d, d, i32(s_df2_blk_ids, seqs * block),
                                         i32(s_df2_blk_pos, seqs * block)},
                      {0u, block, kDf2MaskId, 0u, 0u, 0u, 0u}, Grid::each(seqs));
    }
    // The block's tokens, one after the other: best of `best` ids a row by score and the two codebooks.
    Launch p_df2_sel_walk(uint32_t seqs, bool compact, uint32_t best = kDf2TopkIn, uint64_t ids = 0ULL, uint64_t scores = 0ULL,
                          uint32_t block = kDf2BlockSize) const {
        const uint32_t rows = seqs * (compact ? std::max(1u, block - 1u) : block);
        return launch(self().k_df2_sel,
                      {i32(s_df2_bonus, seqs), i32(ids != 0ULL ? ids : s_df2_tk_ids, best, rows), bf16(scores != 0ULL ? scores : s_df2_tk_sc, best, rows),
                       bf16(s_df2_hproj, kDf2SelRank, seqs * block), bf16(df2_w_pred, kDf2SelRank, shape::kVocabGlobal),
                       bf16(df2_w_succ, kDf2SelRank, shape::kVocabGlobal), i32(s_df2_next_ids, block, seqs), none()},
                      {1u, block, kDf2TopkSel, 0u, !compact, block, 1u}, Grid::each(seqs));
    }
    // The 64 best of `vocab` scores a row.
    Launch df2_topk_params(uint32_t rows, uint32_t vocab, uint64_t scores) const {
        return launch(self().k_topk, {bf16(s_df2_logits, vocab, rows), i32(s_df2_tk_lim, rows), i32(s_df2_tk_ids, kDf2TopkIn, rows), bf16(scores, kDf2TopkIn, rows)},
                      {1u, 0u, kDf2TopkIn}, Grid{{rows, 1u, 1u}, {std::max(1u, (rows + 23u) / 24u), 1u, 1u}});
    }
    // The same over one shard of one row; result `n` of the split slab.
    Launch p_df2_topk_shard(uint32_t row, uint32_t vocab, const ::banz_qwen4_p3_phase3::Df2TopkShard& shard, uint32_t n) const {
        return launch(self().k_topk, {bf16(s_df2_logits + (uint64_t(row) * vocab + shard.col_start) * 2ULL, shard.col_len, 1u), i32(s_df2_tk_lim, 1u),
                                      i32(s_df2_tk_split_slab + uint64_t(n) * kDf2SplitSlotBytes, kDf2TopkIn, 1u),
                                      bf16(s_df2_tk_split_slab + uint64_t(kDf2SplitMaxOps + n) * kDf2SplitSlotBytes, kDf2TopkIn, 1u)},
                      {1u, 0u, kDf2TopkIn}, Grid::each(1u));
    }

    // ---- passes ----
    // `rows` tapped context rows at `tap` into the rings; products run on `padded` rows.
    template <class S>
    bool drafter_context(S& s, uint32_t rows, uint32_t padded, uint64_t tap, bool one_seq, bool joined, bool overlap) const {
        constexpr uint32_t H = shape::kHidden;
        s.mme({padded, kDf2TapWidth, H, tap, df2_w_fc, s_df2_fc_out}, 0u); s.close();
        s.tpc("df2_hnorm", p_df2_rmsnorm(s_df2_fc_out, df2_w_hnorm, s_df2_ctx_norm, H, rows), 0u); s.close();
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            s.mme({padded, H, 256u, s_df2_ctx_norm, df2_layers[l].k_proj, s_df2_ck[l]}, 0u);
            s.mme({padded, H, 256u, s_df2_ctx_norm, df2_layers[l].v_proj, s_df2_cv[l]}, 0u);
        }
        s.close();
        const auto store = [&](uint32_t l, bool keys) {
            s.tpc(keys ? "df2_sk" : "df2_sv", p_df2_kv_scatter(keys ? s_df2_ck[l] : s_df2_cv[l], s_df2_ctx_pos, s_df2_ctx_seq,
                                                              keys ? df2_k_cache[l] : df2_v_cache[l], rows, one_seq), 0u);
        };
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            if (joined) { join_store(s, l, rows, one_seq); continue; }
            s.tpc("df2_ckn", p_df2_rmsnorm(s_df2_ck[l], df2_layers[l].k_norm, s_df2_ck[l], 128u, 2u * rows), 0u);
            if (overlap) store(l, false);
        }
        s.close();
        if (joined) return s.ok;
        for (uint32_t l = 0; l < kDf2Layers; ++l) s.tpc("df2_crp", p_df2_rope128(s_df2_ck[l], s_df2_ctx_pos, 2u, rows), 0u);
        s.close();
        for (uint32_t l = 0; l < kDf2Layers; ++l) {
            store(l, true);
            if (!overlap) store(l, false);
        }
        s.close();
        return s.ok;
    }

    // One block for every sequence. In a chain the ids wait for `after_ids`, the first norm for `after_other` too.
    template <class S>
    bool drafter_block(S& s, const DrafterPass& p, uint32_t after_ids = 0u, uint32_t after_other = 0u) const {
        constexpr uint32_t H = shape::kHidden;
        if (!p.ids_ready) { after_ids |= s.tpc("df2_bbuild", p_df2_sel_build(p.seqs, p.block), after_ids); s.close(); }
        uint32_t t = s.tpc("df2_emb", Base::p_embed(s_df2_blk_ids, s_df2_x, p.rows, 2u), after_ids); s.close();
        t = s.tpc("df2_in0", p_df2_rmsnorm(s_df2_x, df2_layers[0].in_norm, s_df2_h, H, p.rows), t | after_other); s.close();
        for (uint32_t l = 0; l < kDf2Layers && s.ok; ++l) t = drafter_layer(s, p, l, t);
        if (!s.ok) return false;
        if (p.pack_to != 0ULL) {
            s.tpc("df2_pack", Base::p_copy(s_df2_hf + uint64_t(H) * 2ULL, p.pack_to, (p.block - 1u) * H, p.seqs, p.block * H, 0u), t); s.close();
        }
        if (p.head) drafter_head(s, p, t);
        return s.ok;
    }

  private:
    E& self_() noexcept { return static_cast<E&>(*this); }

    bool take_rooms(const core::RoomList& rooms, ::ge::HbmAlloc& arena) {
        std::string err;
        arena = self_().card.alloc_hbm(core::scalar::align_up(rooms.bytes(), 4096ULL), &err);
        if (!arena.valid()) return false;
        rooms.place(arena.dev_va);
        return self_().zero_hbm(arena.dev_va, rooms.bytes());
    }

    // 4 MiB pieces through the stream's two staging buffers, or through the card's one.
    bool upload_drafter(const uint8_t* from, uint64_t bytes) {
        auto& card   = self_().card;
        auto& stream = self_().async_stream;
        const bool  two = stream.stage_host[0] && stream.stage_host[1];
        std::string err;
        uint64_t    target[2]{};
        bool        flying[2]{};
        const auto  va = [&](int i) { return stream.stage_va[i] ? stream.stage_va[i] : card.scratch_dev_va(); };
        core::StagedCopy copy({[&](int i) { return stream.stage_host[i] ? stream.stage_host[i] : static_cast<uint8_t*>(card.scratch_host_ptr()); },
                               [&](int i, uint64_t to, uint64_t n) {
                                   __atomic_thread_fence(__ATOMIC_RELEASE);
                                   if (!two) return card.memcpy_h2d(to, va(i), n, nullptr, &err);
                                   return flying[i] = card.submit_pdma_async(::ge::kPdmaHost2Dev, to, va(i), n, &target[i], &err);
                               },
                               [&](int i) { return !std::exchange(flying[i], false) || card.wait_pdma_cg(::ge::kPdmaHost2Dev, target[i], 15000.0, &err); },
                               two ? 2 : 1});
        return copy.put_chunked(from, df2_weight_arena.dev_va, bytes, 4ULL * 1024ULL * 1024ULL) && copy.drain();
    }

    bool name_drafter_weights(const MappedTensors& file) {
        struct Named { const char* name; uint32_t rows, cols; uint64_t* va; };
        bool ok = true;
        const auto take = [&](const std::string& prefix, const Named& n) {
            uint64_t at = 0u;
            ok = ok && file.find(prefix + n.name + ".weight", uint64_t(n.rows) * n.cols * 2ULL, at);
            *n.va = ok ? df2_weight_arena.dev_va + at : 0ULL;
        };
        constexpr uint32_t H = shape::kHidden;
        for (const Named& n : {Named{"candidate_selector.hidden_projection", 256u, H, &df2_w_hproj}, Named{"fc", H, kDf2TapWidth, &df2_w_fc},
                               Named{"hidden_norm", 1u, H, &df2_w_hnorm}, Named{"norm", 1u, H, &df2_w_fnorm}}) take("", n);
        const auto plain = [&](const std::string& name, uint64_t bytes, uint64_t& va) {
            uint64_t at = 0u;
            ok = ok && file.find(name, bytes, at);
            va = ok ? df2_weight_arena.dev_va + at : 0ULL;
        };
        plain("candidate_selector.predecessor_codebook", uint64_t(shape::kVocabGlobal) * 512ULL, df2_w_pred);
        plain("candidate_selector.successor_codebook", uint64_t(shape::kVocabGlobal) * 512ULL, df2_w_succ);
        for (uint32_t l = 0; l < kDf2Layers && ok; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            DrafterLayer&     d = df2_layers[l];
            uint64_t          up = 0u;
            plain(p + "attention_conv.base_kernel", 4ULL * H * 2ULL, d.attn_base_k);
            plain(p + "mlp_conv.base_kernel", 4ULL * H * 2ULL, d.mlp_base_k);
            for (const Named& n : {Named{"attention_conv.kernel_projection", 512u, H, &d.attn_conv_kp}, Named{"input_layernorm", 1u, H, &d.in_norm},
                                   Named{"self_attn.q_proj", H, H, &d.q_proj}, Named{"self_attn.k_proj", 256u, H, &d.k_proj},
                                   Named{"self_attn.v_proj", 256u, H, &d.v_proj}, Named{"self_attn.o_proj", H, H, &d.o_proj},
                                   Named{"self_attn.q_norm", 1u, 128u, &d.q_norm}, Named{"self_attn.k_norm", 1u, 128u, &d.k_norm},
                                   Named{"post_attention_layernorm", 1u, H, &d.post_norm}, Named{"mlp_conv.kernel_projection", 512u, H, &d.mlp_conv_kp},
                                   Named{"mlp.gate_proj", 6144u, H, &d.gate_up_proj}, Named{"mlp.up_proj", 6144u, H, &up},
                                   Named{"mlp.down_proj", H, 6144u, &d.down_proj}}) take(p, n);
            if (ok && up != d.gate_up_proj + 6144ULL * H * 2ULL) {
                std::fprintf(stderr, "[FAIL] DFlash2 L%u gate+up not contiguous!\n", l);
                ok = false;
            }
        }
        return ok;
    }

    // Position turns of 128 wide heads, each sequence's ring blocks, and for every block row the blocks it reads.
    bool upload_drafter_tables(uint32_t seqs, uint32_t block) {
        std::vector<float> cosines(size_t(df2_max_pos) * 64u), sines(size_t(df2_max_pos) * 64u);
        for (uint32_t i = 0; i < 64u; ++i) {
            const double step = 1.0 / std::pow(kDf2RopeTheta, double(2u * i) / 128.0);
            for (uint32_t p = 0; p < df2_max_pos; ++p) {
                cosines[size_t(p) * 64u + i] = float(std::cos(double(p) * step));
                sines[size_t(p) * 64u + i]   = float(std::sin(double(p) * step));
            }
        }
        std::vector<int32_t> ring(size_t(kDf2RingBlocks) * seqs), reads(size_t(df2_attn_bt_cols) * block * seqs);
        for (size_t i = 0; i < ring.size(); ++i) ring[i] = int32_t(i);
        for (size_t i = 0; i < reads.size(); ++i) {
            const size_t row = i / df2_attn_bt_cols, col = i % df2_attn_bt_cols;
            reads[i] = int32_t(row / block * kDf2RingBlocks + col % kDf2RingBlocks);
        }
        const auto put = [&](uint64_t va, const auto& v) { return self_().h2d(va, v.data(), v.size() * 4u); };
        return put(df2_cos_tab, cosines) && put(df2_sin_tab, sines) && put(df2_bt_2d, ring) && put(df2_bt_attn, reads);
    }

    // Norm, turn and store of a layer's context keys and values in one launch (one card runner).
    template <class S>
    void join_store(S& s, uint32_t l, uint32_t rows, bool one_seq) const {
        if constexpr (E::kWideDrafter)
            s.tpc("df2_ctx_fused", self().p_df2_fused_qknorm_rope_scatter(0ULL, s_df2_ck[l], s_df2_cv[l], 0ULL, df2_layers[l].k_norm, s_df2_ctx_pos,
                                                                          s_df2_ctx_seq, df2_k_cache[l], df2_v_cache[l], 0u, 2u, rows, one_seq, true, true), 0u);
    }

    template <class S>
    uint32_t drafter_layer(S& s, const DrafterPass& p, uint32_t l, uint32_t t) const {
        constexpr uint32_t H = shape::kHidden;
        const auto&        d = df2_layers[l];
        const bool         last = l + 1u == kDf2Layers;
        const auto conv_in = [&](uint64_t kp, uint64_t base_k, uint32_t after) {
            const uint32_t m = s.mme({p.rows, H, 512u, s_df2_h, kp, s_df2_cf}, after); s.close();
            const uint32_t c = s.tpc("df2_c0", p_df2_conv2(s_df2_h, s_df2_cf, base_k, s_df2_hc, 0u, p.rows, p.block), m); s.close();
            return c;
        };
        t = conv_in(d.attn_conv_kp, d.attn_base_k, t);
        t = drafter_qkv(s, p, l, t);
        t = s.tpc("df2_attn", p_df2_attn(l, p.rows, p.box8), t); s.close();
        t = drafter_mul(s, p.o8, {p.rows, 2048u, 2048u, s_df2_ao, d.o_proj, s_df2_ao}, d.o_f8, d.o_sc, t);
        t = drafter_sum(s, p, d.attn_base_k, d.post_norm, s_df2_h, false, t);
        t = conv_in(d.mlp_conv_kp, d.mlp_base_k, t);
        t = drafter_mul(s, p.gate8, {p.rows, H, 12288u, s_df2_hc, d.gate_up_proj, s_df2_gu}, d.gate_up_f8, d.gate_up_sc, t);
        t = s.tpc("df2_sw", Base::p_swiglu(s_df2_gu, s_df2_act, 6144u, p.rows), t); s.close();
        t = drafter_mul(s, p.down8, {p.rows, 6144u, H, s_df2_act, d.down_proj, s_df2_ao}, d.down_f8, d.down_sc, t);
        t = drafter_sum(s, p, d.mlp_base_k, last ? df2_w_fnorm : df2_layers[l + 1u].in_norm, last ? s_df2_hf : s_df2_h, last && p.last_quant, t);
        return t;
    }

    template <class S>
    uint32_t drafter_quant(S& s, uint64_t from, uint32_t width, uint32_t rows, uint32_t after) const {
        if constexpr (E::kWideDrafter) return s.tpc("df2_f8q", self().p_f8_quant_only(from, self().s_dense_act_f8, self().s_dense_act_f8_sc, width, rows), after);
        return after;
    }
    template <class S>
    uint32_t drafter_scale(S& s, uint64_t out, uint64_t scales, uint32_t width, uint32_t rows, uint32_t after) const {
        if constexpr (E::kWideDrafter) return s.tpc("df2_f8s", self().p_df2_fp8_post_scale(out, scales, self().s_dense_act_f8_sc, width, rows), after);
        return after;
    }
    // One product as it is, or with its input quantized before and its scales put back after.
    template <class S>
    uint32_t drafter_mul(S& s, bool fp8, DrafterMul m, uint64_t w8, uint64_t scales, uint32_t t) const {
        if constexpr (E::kWideDrafter) {
            if (fp8) {
                t = drafter_quant(s, m.x, m.in, m.rows, t); s.close();
                t = s.mme({m.rows, m.in, m.out, self().s_dense_act_f8, w8, m.y, ::ge::MmeDType::FP8_143}, t); s.close();
                t = drafter_scale(s, m.y, scales, m.out, m.rows, t); s.close();
                return t;
            }
        }
        t = s.mme(m, t); s.close();
        return t;
    }

    // Queries, keys and values: products, norms, turns, and keys and values into the ring. Returns what attention waits for.
    template <class S>
    uint32_t drafter_qkv(S& s, const DrafterPass& p, uint32_t l, uint32_t t) const {
        constexpr uint32_t H = shape::kHidden, V = 2048u;
        const auto&        d = df2_layers[l];
        if constexpr (E::kWideDrafter) {
            if (p.qkv_in_one && d.qkv_proj != 0ULL) {
                t = s.mme({p.rows, H, 2560u, s_df2_hc, d.qkv_proj, s_df2_gu}, t);
                return s.tpc("df2_m0_qkv", self().p_df2_fused_qknorm_rope_scatter(
                    s_df2_gu, s_df2_gu + V * 2ULL, s_df2_gu + (V + 256u) * 2ULL, d.q_norm, d.k_norm, s_df2_blk_pos, s_df2_blk_seq, df2_k_cache[l], df2_v_cache[l],
                    16u, 2u, p.rows, p.one_seq, false, true, 2560u, 2560u, s_df2_q), t);
            }
        }
        struct Part { bool fp8; uint32_t width; uint64_t w, w8, scales, out; };
        const Part parts[3] = {{p.q8, V, d.q_proj, d.q_f8, d.q_sc, s_df2_q}, {p.kv8, 256u, d.k_proj, d.k_f8, d.k_sc, s_df2_k}, {p.kv8, 256u, d.v_proj, d.v_f8, d.v_sc, s_df2_v}};
        uint64_t act8 = 0ULL;
        if constexpr (E::kWideDrafter) act8 = self().s_dense_act_f8;
        if (p.q8 || p.kv8) { t = drafter_quant(s, s_df2_hc, H, p.rows, t); s.close(); }
        uint32_t done[3];
        for (uint32_t i = 0; i < 3u; ++i)
            done[i] = parts[i].fp8 ? s.mme({p.rows, H, parts[i].width, act8, parts[i].w8, parts[i].out, ::ge::MmeDType::FP8_143}, t)
                                   : s.mme({p.rows, H, parts[i].width, s_df2_hc, parts[i].w, parts[i].out}, t);
        s.close();
        for (uint32_t i = 0; i < 3u; ++i)
            if (parts[i].fp8) done[i] = drafter_scale(s, parts[i].out, parts[i].scales, parts[i].width, p.rows, done[i]);
        s.close();
        return drafter_store(s, p, l, done[0], done[1], done[2]);
    }

    template <class S>
    uint32_t drafter_store(S& s, const DrafterPass& p, uint32_t l, uint32_t q, uint32_t k, uint32_t v) const {
        const auto&    d = df2_layers[l];
        const uint32_t n = p.rows;
        if constexpr (E::kWideDrafter) {
            if (p.joined) {
                const uint32_t t = s.tpc("df2_m0_qkr", self().p_df2_fused_qknorm_rope_scatter(
                    s_df2_q, s_df2_k, s_df2_v, d.q_norm, d.k_norm, s_df2_blk_pos, s_df2_blk_seq, df2_k_cache[l], df2_v_cache[l], 16u, 2u, n, p.one_seq, false, true), q | k | v);
                s.close();
                return t;
            }
        }
        const auto turn_q = [&] { q = s.tpc("df2_rq", p_df2_rope128(s_df2_q, s_df2_blk_pos, 16u, n), q); };
        const auto turn_k = [&] { k = s.tpc("df2_rk", p_df2_rope128(s_df2_k, s_df2_blk_pos, 2u, n), k); };
        const auto keep_k = [&] { k = s.tpc("df2_bsk", p_df2_kv_scatter(s_df2_k, s_df2_blk_pos, s_df2_blk_seq, df2_k_cache[l], n, p.one_seq), k); };
        const auto keep_v = [&] { v = s.tpc("df2_bsv", p_df2_kv_scatter(s_df2_v, s_df2_blk_pos, s_df2_blk_seq, df2_v_cache[l], n, p.one_seq), v); };
        q = s.tpc("df2_qn", p_df2_rmsnorm(s_df2_q, d.q_norm, s_df2_q, 128u, 16u * n), q);
        k = s.tpc("df2_kn", p_df2_rmsnorm(s_df2_k, d.k_norm, s_df2_k, 128u, 2u * n), k);
        if (S::kWaits) {
            keep_v(); turn_k(); turn_q(); keep_k();
        } else if (p.overlap) {  // the 16 heads of k turn first, their store runs beside the 128 heads of q
            keep_v(); s.close(); turn_k(); s.close(); keep_k(); turn_q(); s.close();
        } else {
            s.close(); turn_q(); turn_k(); keep_v(); s.close(); keep_k(); s.close();
        }
        return q | k | v;
    }

    // The second mix, the sum with the stream and the next norm.
    template <class S>
    uint32_t drafter_sum(S& s, const DrafterPass& p, uint64_t base_k, uint64_t gamma, uint64_t out, bool quant, uint32_t t) const {
        constexpr uint32_t H = shape::kHidden;
        const uint32_t     n = p.rows;
        if constexpr (E::kWideDrafter) {
            if (quant) {
                return s.tpc("df2_m1_q", launch(self().k_q4_df2_conv_res_norm_f8,
                    {bf16(s_df2_ao, H, n), bf16(s_df2_cf, 512u, n), bf16(base_k, H, 4u), bf16(s_df2_x, H, n), bf16(gamma, H), bf16(s_df2_x, H, n), bf16(out, H, n),
                     u8(s_df2_hf_f8, H, p.head_rows), fp32(s_df2_hf_sc, p.head_rows)},
                    {1u, p.block, shape::kRmsEps, 0.0f, n}, Grid{{n, 1u, 1u}, {std::max(1u, (n + 23u) / 24u), 1u, 1u}}, true), t);
            }
            if (p.joined) {
                t = s.tpc("df2_m1", self().p_df2_fused_conv2_res_norm(s_df2_ao, s_df2_cf, base_k, s_df2_x, gamma, s_df2_x, out, 1u, n, p.block), t); s.close();
                return t;
            }
        }
        t = s.tpc("df2_c1", p_df2_conv2(s_df2_ao, s_df2_cf, base_k, s_df2_ao2, 1u, n, p.block), t); s.close();
        t = s.tpc("df2_rn", p_df2_res_rmsnorm(s_df2_ao2, s_df2_x, gamma, s_df2_x, out, n), t); s.close();
        return t;
    }

    // Scores, the projection for the codebooks, the best ids and the walk over them.
    template <class S>
    void drafter_head(S& s, const DrafterPass& p, uint32_t hf) const {
        constexpr uint32_t H = shape::kHidden;
        const E&   e = self();
        const bool late = p.split != nullptr && p.overlap && !S::kWaits;  // behind the shards, so the scores do not wait for it
        uint32_t   hp = 0u, lm = hf;
        const auto project = [&] { if (p.project) hp = s.mme({p.rows, H, kDf2SelRank, s_df2_hf, df2_w_hproj, s_df2_hproj}, hf); };
        if (S::kWaits || (p.head8 && !late)) project();
        if constexpr (E::kWideDrafter) {
            if (p.head8) {
                if (!p.last_quant) lm = s.tpc("df2_f8q_lm", e.p_f8_quant_only(p.head_in, s_df2_hf_f8, s_df2_hf_sc, H, p.head_rows), hf);
                s.close();
                lm = s.mme({p.head_rows, H, p.vocab, s_df2_hf_f8, e.lm_head_w_f8, s_df2_logits, ::ge::MmeDType::FP8_143}, lm);
            }
        }
        if (!p.head8) {
            lm = s.mme({p.head_rows, H, p.vocab, p.head_in, e.lm_head_w, s_df2_logits}, hf);
            if (!S::kWaits && !late) project();
        }
        s.close();
        if (p.split != nullptr) {
            const uint32_t best = drafter_shards(s, p, lm);
            if (late) project();
            s.close();
            if constexpr (E::kWideDrafter)
                if (p.merge_on_card) s.tpc("df2_merge", e.p_df2_topk_merge_sel_walk(p.seqs, p.compact, p.head8, p.vocab, *p.split, p.block, p.shard_best), best | hp);
            s.close();
            return;
        }
        uint32_t best = s.tpc("df2_topk", df2_topk_params(p.head_rows, p.vocab, p.head8 ? s_df2_tk_sc_raw : s_df2_tk_sc), lm); s.close();
        if constexpr (E::kWideDrafter) {
            if (p.head8) {
                const uint32_t n = p.head_rows;
                best = s.tpc("df2_sc_x", launch(e.k_hc_ops, {bf16(s_df2_tk_sc_raw, kDf2TopkIn, 1u, n), fp32(s_df2_hf_sc, 1u, n), none(), bf16(s_df2_tk_sc2, kDf2TopkIn, n)},
                                                {6u, 1u, 1.0f}, Grid{{1u, n, 1u}, {1u, std::max(1u, (n + 23u) / 24u), 1u}}), best); s.close();
                best = s.tpc("df2_sc_w", Base::p_table_rows(s_df2_tk_sc2, kDf2TopkIn, n, e.s_samp_r2s, s_df2_tk_sc, n, 1u, e.lm_head_w_f8_scale), best); s.close();
            }
        }
        if (p.pick) { s.tpc("df2_sel", p_df2_sel_walk(p.seqs, p.compact, kDf2TopkIn, 0ULL, 0ULL, p.block), best | hp); s.close(); }
    }

    // The best scores of every shard of every row, spread over the engines behind one signal; or all in one launch.
    template <class S>
    uint32_t drafter_shards(S& s, const DrafterPass& p, uint32_t lm) const {
        const auto& shards = p.split->shards;
        if constexpr (E::kWideDrafter && S::kWaits) {
            if (p.shard_kernel != nullptr) {
                const auto& kernel = *static_cast<const std::remove_cvref_t<decltype(self().k_topk)>*>(p.shard_kernel);
                return s.tpc("df2_topk_2d", launch(kernel, {bf16(s_df2_logits, p.vocab, p.head_rows), i32.step(s_df2_tk_split_slab, kDf2TopkIn, kDf2SplitMaxOps, 64u),
                                                            bf16.step(s_df2_tk_split_slab + uint64_t(kDf2SplitMaxOps) * kDf2SplitSlotBytes, kDf2TopkIn, kDf2SplitMaxOps, 128u)},
                                                   {p.split->splits_per_row, shards[0].col_len, p.vocab, p.shard_best, p.head_rows},
                                                   Grid::each(p.split->splits_per_row, p.head_rows)), lm);
            }
        }
        const int32_t slot = s.slot();
        uint32_t      best = 0u;
        for (uint32_t r = 0, n = 0; r < p.head_rows; ++r)
            for (uint32_t i = 0; i < p.split->splits_per_row; ++i, ++n)
                best |= s.tpc("df2_topk", p_df2_topk_shard(r, p.vocab, shards[i], n), lm, {slot, int32_t(n % 24u)});
        return best;
    }
};

}  // namespace banz::qwen4
