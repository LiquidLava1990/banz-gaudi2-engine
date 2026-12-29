// SPDX-License-Identifier: Apache-2.0
// Model-agnostic host-side n-gram hash table loader, look-back state, mapped row gather,
// and E4M3/E8M0 block decode for gated n-gram embedding layers.
#pragma once

#include "banz/core/ngram_table.hpp"
#include "banz/core/session/ngram_residency.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::ngram_gate {

inline constexpr uint32_t kMaxNgram  = 8u;
inline constexpr int64_t  kDeadToken = -1;

struct LayerTable {
    uint32_t layer_id = 0u;
    uint64_t offset   = 0u;
    uint64_t rows     = 0u;
};

struct HashTables {
    std::vector<uint32_t>   layer_ids;
    uint32_t                max_ngram = 0u, heads = 0u, compressed_vocab = 0u;
    int64_t                 pad       = 0;
    std::vector<uint32_t>   token_map;
    std::vector<int64_t>    multipliers;
    std::vector<int64_t>    primes;
    std::vector<int64_t>    offsets;
    uint32_t                row_bytes = 0u, head_dim = 0u;
    std::string             table_file;
    std::vector<LayerTable> tables;

    uint32_t layers() const noexcept { return static_cast<uint32_t>(layer_ids.size()); }
    uint32_t cols() const noexcept { return (max_ngram - 1u) * heads; }
    uint32_t width() const noexcept { return cols() * head_dim; }
    int      layer_index(uint32_t layer_id) const noexcept;
};

struct TableFormat {
    const char* magic      = nullptr;  // 8-byte magic header
    uint32_t    version    = 1u;
    int64_t     dead_token = kDeadToken;
    const char* label      = "ngram";
};

bool load_hash_tables(const std::string& path, const TableFormat& fmt, HashTables& out, std::string* err);

struct NgramState {
    std::array<int64_t, kMaxNgram> recent{};
    uint64_t                       seen = 0u;
};

bool hash_tokens(const HashTables& t, const TableFormat& fmt, NgramState& state, const int64_t* tokens,
                 const uint8_t* keep, size_t n, int64_t* out, std::string* err);

bool state_at(const HashTables& t, const TableFormat& fmt, const int64_t* tokens, const uint8_t* keep, size_t n,
              NgramState& out, std::string* err);

class HostLookup {
public:
    HostLookup() = default;
    HostLookup(const HostLookup&)            = delete;
    HostLookup& operator=(const HostLookup&) = delete;

    bool open(const std::string& tables_path, const TableFormat& fmt, std::string* err,
              const std::string& table_path = {});
    const HashTables& tables() const noexcept { return t_; }
    bool     warm(uint32_t threads, const char* label, std::string* err) const;
    uint64_t lock(uint64_t reserve) const { return map_.lock(reserve, banz::core::ngram::free_memory_bytes); }
    uint64_t table_bytes() const noexcept { return map_.size(); }
    bool     gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                    const char* label, std::string* err) const;

private:
    HashTables                      t_;
    banz::core::ngram::HostTableMap map_;
};

void     decode_e4m3_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept;
float    e4m3_value(uint8_t code) noexcept;
float    e8m0_value(uint8_t code) noexcept;
uint16_t float_to_bf16(float v) noexcept;

}  // namespace banz::core::ngram_gate
