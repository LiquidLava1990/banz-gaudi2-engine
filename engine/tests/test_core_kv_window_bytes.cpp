// SPDX-License-Identifier: Apache-2.0
// CPU test of the window aware KV bytes (engine/include/banz/core/kv_window_bytes.hpp): window layers keep a ring of
// their window (plus the rows a step writes) as fixed bytes a slot, full layers keep pages; a spec without a window
// gives exactly the core formula (kv_token_bytes, kv_page_shape).
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include engine/tests/test_core_kv_window_bytes.cpp

#include "../include/banz/core/kv_window_bytes.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

// 8 layers, window on 6 of them (3 window then 1 full, twice), 2 KV heads x 128, BF16 KV.
ge::ModelGraphSpec window_spec(uint32_t window) {
    ge::ModelGraphSpec s{};
    s.attention.num_key_value_heads = 2u;
    s.attention.head_dim            = 128u;
    s.attention.sliding_window_size = window;
    s.layer_schedule.attention_layers         = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    s.layer_schedule.sliding_attention_layers = {0u, 1u, 2u, 4u, 5u, 6u};
    s.kv_cache.dtype       = "bf16";
    s.kv_cache.scale_dtype = "fp32";
    return s;
}

constexpr uint64_t kLayerToken = 2u * 2u * 128u * 2u;  // K and V, 2 heads x 128, 2 bytes

void test_split_counts_layers_and_bytes() {
    banz::core::KvWindowSplit w{};
    std::string err;
    CHECK(banz::core::kv_window_split(window_spec(2048u), w, err), err.c_str());
    CHECK(w.full.layers == 2u && w.window_layers == 6u && w.window_tokens == 2048u, "2 full and 6 window layers");
    CHECK(w.full.per_token() == 2u * kLayerToken, "full layers bytes a token");
    CHECK(w.window_layer_token == kLayerToken, "one window layer's bytes a token");
}

void test_chat_bytes_keep_only_the_window() {
    banz::core::KvWindowSplit w{};
    std::string err;
    CHECK(banz::core::kv_window_split(window_spec(2048u), w, err), err.c_str());
    // the ring a slot holds: window plus 6 rows a step less one, whole pages of 128 = 2,176 rows, short chat or long
    CHECK(banz::core::kv_window_chat_bytes(w, 1000u, 6u, 128u) == 2u * kLayerToken * 1000u + 6u * kLayerToken * 2176u,
          "short chat: full layers its tokens, window layers their whole ring");
    CHECK(banz::core::kv_window_chat_bytes(w, 100000u, 6u, 128u) == 2u * kLayerToken * 100000u + 6u * kLayerToken * 2176u,
          "long chat: window layers stop at their ring rows");
    CHECK(banz::core::kv_window_chat_bytes(w, 100000u, 1u, 1u) == 2u * kLayerToken * 100000u + 6u * kLayerToken * 2048u,
          "one row a step, no page rounding: the ring is the window");
}

void test_page_shape_puts_the_ring_in_the_slot() {
    banz::core::KvWindowSplit w{};
    std::string err;
    CHECK(banz::core::kv_window_split(window_spec(2048u), w, err), err.c_str());
    // ring = window + 6 rows a step written ahead (drafts), rounded up to whole pages of 128
    const banz::core::KvShape s = banz::core::kv_window_page_shape(w, 128u, 6u, 0u);
    CHECK(s.page_bytes == 2u * kLayerToken * 128u, "pages hold the full layers only");
    CHECK(s.slot_fixed_bytes == 6u * kLayerToken * (17u * 128u), "ring of 17 pages a window layer in the slot");
    CHECK(s.kv_heads == 2u, "heads kept for the card split");
}

void test_no_window_is_the_core_formula() {
    for (uint32_t window : {0u, 2048u}) {
        ge::ModelGraphSpec spec = window_spec(window);
        if (window != 0u) spec.layer_schedule.sliding_attention_layers.clear();
        banz::core::KvWindowSplit w{};
        banz::core::KvTokenBytes  t{};
        std::string err;
        CHECK(banz::core::kv_window_split(spec, w, err) && banz::core::kv_token_bytes(spec, t, err), err.c_str());
        CHECK(w.window_layers == 0u && w.full.per_token() == t.per_token(), "no window: same bytes a token");
        const banz::core::KvShape a = banz::core::kv_window_page_shape(w, 128u, 6u, 4096u);
        const banz::core::KvShape b = banz::core::kv_page_shape(t, 128u, 4096u);
        CHECK(a.page_bytes == b.page_bytes && a.slot_fixed_bytes == b.slot_fixed_bytes && a.kv_heads == b.kv_heads,
              "no window: same page shape");
    }
}

void test_refusals_name_the_cause() {
    std::string err;
    banz::core::KvWindowSplit w{};
    ge::ModelGraphSpec bad = window_spec(2048u);
    bad.layer_schedule.sliding_attention_layers.push_back(9u);
    CHECK(!banz::core::kv_window_split(bad, w, err) && err.find("not an attention layer") != std::string::npos,
          "a window layer outside the attention layers is refused");
    ge::ModelGraphSpec dup = window_spec(2048u);
    dup.layer_schedule.sliding_attention_layers.push_back(0u);
    CHECK(!banz::core::kv_window_split(dup, w, err) && err.find("twice") != std::string::npos, "a layer twice is refused");
    ge::ModelGraphSpec dt = window_spec(2048u);
    dt.kv_cache.dtype = "fp6";
    CHECK(!banz::core::kv_window_split(dt, w, err) && err.find("kv_cache.dtype") != std::string::npos,
          "the core formula's refusal passes through");
}

}  // namespace

int main() {
    test_split_counts_layers_and_bytes();
    test_chat_bytes_keep_only_the_window();
    test_page_shape_puts_the_ring_in_the_slot();
    test_no_window_is_the_core_formula();
    test_refusals_name_the_cause();
    std::printf("test_core_kv_window_bytes: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
