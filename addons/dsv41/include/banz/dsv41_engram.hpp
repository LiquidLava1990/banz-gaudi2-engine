// Banz F1 Engine: the DeepSeek V4.1 Flash 1214 engram host side.
// Thin model binding over banz/core/session/ngram_gate.hpp.
#pragma once

#include "banz/core/session/ngram_gate.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace banz::dsv41 {

inline constexpr uint32_t kEngramMaxNgram = core::ngram_gate::kMaxNgram;
inline constexpr int64_t  kEngramDead     = core::ngram_gate::kDeadToken;

using EngramLayerTable = core::ngram_gate::LayerTable;
using EngramTables     = core::ngram_gate::HashTables;
using NgramState       = core::ngram_gate::NgramState;

bool load_engram_tables(const std::string& path, EngramTables& out, std::string* err);

bool engram_hash(const EngramTables& t, NgramState& state, const int64_t* tokens, const uint8_t* keep, size_t n,
                 int64_t* out, std::string* err);

bool engram_state_at(const EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n, NgramState& out,
                     std::string* err);

class EngramHost {
public:
    EngramHost() = default;
    EngramHost(const EngramHost&)            = delete;
    EngramHost& operator=(const EngramHost&) = delete;

    bool                open(const std::string& tables_path, std::string* err, const std::string& table_path = {});
    const EngramTables& tables() const noexcept { return core_.tables(); }
    bool                warm(uint32_t threads, std::string* err) const;
    uint64_t            lock(uint64_t reserve) const { return core_.lock(reserve); }
    uint64_t            table_bytes() const noexcept { return core_.table_bytes(); }
    bool                gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads,
                               uint16_t* out, std::string* err) const;

private:
    core::ngram_gate::HostLookup core_;
};

void     engram_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept;
float    engram_e4m3_value(uint8_t code) noexcept;
float    engram_e8m0_value(uint8_t code) noexcept;
uint16_t engram_bf16(float v) noexcept;

}  // namespace banz::dsv41
