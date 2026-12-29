// SPDX-License-Identifier: Apache-2.0
// CTest core_block_drafter_spec: decode_loop.speculation.block_drafter, the facts of a drafter that fills a block of
// tokens in one pass, from the spec text to ge::BlockDrafterSpec. A spec without the block has none, every key is read
// (a strict compile stays silent), and a value no part of the core takes is refused by its key.
#include "banz/layer_graph.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

const std::string kBlock =
    "{\"num_layers\": 5, \"num_attention_heads\": 32, \"num_key_value_heads\": 8, \"head_dim\": 128, "
    "\"dense_intermediate_size\": 1024, \"norm_eps\": 1e-05, \"rope_theta\": 500000.0, \"sliding_window_size\": 2048, "
    "\"block_size\": 16, \"mask_token_id\": 90, \"target_layer_ids\": [1, 3, 5], \"conv_taps\": 2, \"conv_group\": 16, "
    "\"selector_rank\": 256, \"selector_top_k\": 16}";

std::string spec_text(const std::string& block) {
    return "{\"schema_version\": 1, \"model_id\": \"made-up\", \"family\": \"dense\", \"architecture\": {\"hidden_size\": 512, "
           "\"num_hidden_layers\": 8, \"vocab_size\": 300}, \"dimensions\": {}, \"decode_loop\": {\"kind\": \"Speculative\"" +
           (block.empty() ? std::string() : ", \"speculation\": {\"block_drafter\": " + block + "}") + "}}";
}

ge::ModelGraphSpec parsed(const std::string& text) {
    ge::ModelGraphSpec s;
    std::string        err;
    const bool ok = ge::ModelGraphSpec::parse_json(text, s, &err);
    check(ok, "the spec parses: " + err);
    return s;
}

void test_facts() {
    const ge::ModelGraphSpec   s = parsed(spec_text(kBlock));
    const ge::BlockDrafterSpec d = s.decode_loop.speculation.block_drafter;
    check(d.enabled(), "a spec with the block has a drafter");
    check(d.num_layers == 5u && d.num_attention_heads == 32u && d.num_key_value_heads == 8u && d.head_dim == 128u, "sizes");
    check(d.dense_intermediate_size == 1024u && d.norm_eps == 1e-5 && d.rope_theta == 5e5, "ffn, eps, theta");
    check(d.sliding_window_size == 2048u && d.block_size == 16u && d.mask_token_id == 90, "window and block");
    check(d.target_layer_ids == std::vector<uint32_t>{1u, 3u, 5u}, "the layers it reads");
    check(d.conv_taps == 2u && d.conv_group == 16u && d.selector_rank == 256u && d.selector_top_k == 16u, "conv, selector");
    check(d.drafts() == 15u, "a block of 16 holds 15 drafts");
    check(ge::block_drafter_refusal(s).empty(), "taken: " + ge::block_drafter_refusal(s));
    for (const std::string& key : s.unhandled_keys) check(key.find("block_drafter") == std::string::npos, "unread " + key);
}

void test_none() {
    const ge::ModelGraphSpec s = parsed(spec_text(""));
    check(!s.decode_loop.speculation.block_drafter.enabled(), "no block, no drafter");
    check(ge::block_drafter_refusal(s).empty(), "no block, nothing to refuse");
}

void test_refusals() {
    using D = ge::BlockDrafterSpec;
    const std::vector<std::pair<std::string, std::function<void(D&)>>> bad{
        {"head_dim", [](D& d) { d.head_dim = 64u; }},
        {"num_key_value_heads", [](D& d) { d.num_key_value_heads = 5u; }},
        {"num_key_value_heads", [](D& d) { d.num_key_value_heads = 16u; }},  // the attention takes 4 query heads a box
        {"dense_intermediate_size", [](D& d) { d.dense_intermediate_size = 1000u; }},
        {"norm_eps", [](D& d) { d.norm_eps = 0.0; }},
        {"rope_theta", [](D& d) { d.rope_theta = 0.0; }},
        {"sliding_window_size", [](D& d) { d.sliding_window_size = 0u; }},
        {"block_size", [](D& d) { d.block_size = 1u; }},
        {"block_size", [](D& d) { d.block_size = 17u; }},
        {"mask_token_id", [](D& d) { d.mask_token_id = 300; }},
        {"target_layer_ids", [](D& d) { d.target_layer_ids.clear(); }},
        {"target_layer_ids", [](D& d) { d.target_layer_ids = {1u, 8u}; }},
        {"target_layer_ids", [](D& d) { d.target_layer_ids = {3u, 1u}; }},
        {"conv_taps", [](D& d) { d.conv_taps = 3u; }},
        {"conv_group", [](D& d) { d.conv_group = 8u; }},
        {"selector_rank", [](D& d) { d.selector_rank = 100u; }},
        {"selector_top_k", [](D& d) { d.selector_top_k = 17u; }},
    };
    for (const auto& [key, change] : bad) {
        ge::ModelGraphSpec s = parsed(spec_text(kBlock));
        change(s.decode_loop.speculation.block_drafter);
        const std::string why = ge::block_drafter_refusal(s);
        check(why.find("block_drafter." + key) != std::string::npos, "a wrong " + key + " is refused by its key, got: " + why);
    }
    ge::ModelGraphSpec narrow = parsed(spec_text(kBlock));
    narrow.hidden_size        = 256u;
    const std::string why     = ge::block_drafter_refusal(narrow);
    check(why.find("multiple of 512") != std::string::npos, "a stream of 256 is refused, got: " + why);
}

}  // namespace

int main() {
    test_facts();
    test_none();
    test_refusals();
    std::printf("core_block_drafter_spec: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
