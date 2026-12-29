// Banz F1 Engine: the DeepSeek V4.1 Flash 1214 engram host side (banz/dsv41_engram.hpp).
#include "banz/dsv41_engram.hpp"

namespace banz::dsv41 {
namespace {

constexpr core::ngram_gate::TableFormat kEngramFormat{
    "BZEG0001",
    1u,
    kEngramDead,
    "engram",
};

}  // namespace

bool load_engram_tables(const std::string& path, EngramTables& out, std::string* err) {
    return core::ngram_gate::load_hash_tables(path, kEngramFormat, out, err);
}

bool engram_hash(const EngramTables& t, NgramState& state, const int64_t* tokens, const uint8_t* keep, size_t n,
                 int64_t* out, std::string* err) {
    return core::ngram_gate::hash_tokens(t, kEngramFormat, state, tokens, keep, n, out, err);
}

bool engram_state_at(const EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n, NgramState& out,
                     std::string* err) {
    return core::ngram_gate::state_at(t, kEngramFormat, tokens, keep, n, out, err);
}

bool EngramHost::open(const std::string& tables_path, std::string* err, const std::string& table_path) {
    return core_.open(tables_path, kEngramFormat, err, table_path);
}

bool EngramHost::warm(uint32_t threads, std::string* err) const {
    return core_.warm(threads, kEngramFormat.label, err);
}

bool EngramHost::gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                        std::string* err) const {
    return core_.gather(li, ids, n, world, threads, out, kEngramFormat.label, err);
}

void engram_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept {
    core::ngram_gate::decode_e4m3_block(codes, e8m0, plus_zero, out);
}

float engram_e4m3_value(uint8_t code) noexcept {
    return core::ngram_gate::e4m3_value(code);
}

float engram_e8m0_value(uint8_t code) noexcept {
    return core::ngram_gate::e8m0_value(code);
}

uint16_t engram_bf16(float v) noexcept {
    return core::ngram_gate::float_to_bf16(v);
}

}  // namespace banz::dsv41
