// SPDX-License-Identifier: Apache-2.0
// The weights of the row decoder lowering (decoder_routes.hpp): for every GEMM's B matrix and every TPC weight
// parameter of a compiled graph, the stored tensors it is built from, and their upload.
//
// Every weight lies on the card as it is stored, byte for byte: FP8_143 values with one FP32 scale a 128 rows in a table
// of their own, or BF16; there is no way to expand one here. A GEMM reads B as [out, in] (trans_b), the order the
// checkpoint and the pack store, so nothing is transposed: a fused gate and up projection is the gate's rows followed
// by the up rows. A rank of a split takes its rows or columns out of the whole tensor (core/dense_split.hpp names its
// heads), whole scale blocks of them, so one pack made for one card serves every card count.
//
// The rope kernel turns value 2i of a head with value 2i + 1. A model that turns value i with value i + 64 (the spec's
// rope.interleaved is false) gets the rows of its query and key matrices in that order, head by head: both change their
// order alike, so every dot product, head norm and scale of 128 rows stays, and no launch is added.
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::decoder {

enum class Stored : uint8_t { Bf16 = 0u, Fp8, Fp32 };  // Fp32: the scales of an FP8 weight
constexpr uint64_t stored_bytes(Stored s) noexcept { return s == Stored::Bf16 ? 2u : s == Stored::Fp8 ? 1u : 4u; }
const char* stored_name(Stored s) noexcept;

// Whole stored tensors by name. A vector is one row.
class TensorSource {
public:
    virtual ~TensorSource()                                                                          = default;
    virtual std::vector<std::string> names() const                                                   = 0;
    virtual bool shape(const std::string& name, uint64_t& rows, uint64_t& cols, Stored& as) const    = 0;
    // Rows [row, row + rows) and columns [col, col + cols), as stored, into packed `out`. Called from several threads at
    // once, as is scales().
    virtual bool read(const std::string& name, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols, uint8_t* out,
                      std::string* err) const                                                        = 0;
    // The scales of rows [128 block, 128 (block + blocks)) of an FP8 tensor.
    virtual bool scales(const std::string& name, uint64_t block, uint64_t blocks, float* out, std::string* err) const = 0;
};

// A pack written for one card (rank0.bnzw of world_size 1): BF16 tensors, or FP8_143 values with FP32 scales [rows / 128,
// 1] under "<name>_scale_inv". Any other shape of the scales is refused: a GEMM cannot apply it after the product.
class PackSource final : public TensorSource {
public:
    PackSource() = default;
    ~PackSource() override;
    PackSource(const PackSource&)            = delete;
    PackSource& operator=(const PackSource&) = delete;

    bool open(const std::string& rank_file, std::string* err);

    std::vector<std::string> names() const override;
    bool shape(const std::string& name, uint64_t& rows, uint64_t& cols, Stored& as) const override;
    bool read(const std::string& name, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols, uint8_t* out,
              std::string* err) const override;
    bool scales(const std::string& name, uint64_t block, uint64_t blocks, float* out, std::string* err) const override;

private:
    bool pread_at(const ge::BnzwTensorEntry& e, uint64_t offset, void* dst, uint64_t bytes, std::string* err) const;

    ge::BnzwLoader loader_;
    int            fd_ = -1;
};

// Rows [row, row + rows) and columns [col, col + cols) of a stored tensor.
struct WeightPart {
    std::string tensor;
    uint64_t    row = 0u, rows = 0u, col = 0u, cols = 0u;
    bool        paired = false;  // the rows of each 128 in the order 0, 64, 1, 65, ... (core/attention/rope_order.hpp)
    bool        paired_values = false;  // the values of a row in that order: the weight of a head norm before the rope
};

// One weight on the card: its parts' rows one after another; without parts, ones (the norm of a tensor without a
// stored weight). As Fp32 it holds the scales of its parts instead of their values: a row a 128 rows, one column.
struct BuiltWeight {
    std::string             key;            // "L<n>.<op>" or "<op>" for a GEMM; with "|<param>" for a TPC parameter
    uint64_t                rows = 0u, cols = 0u;
    std::vector<WeightPart> parts;
    Stored                  as = Stored::Bf16;

    uint64_t row_bytes() const noexcept { return cols * stored_bytes(as); }
    uint64_t bytes() const noexcept { return rows * row_bytes(); }
};

// The name prefix of the decoder's tensors in `source`: what stands before "embed_tokens.weight". Refuses none or two.
bool find_prefix(const TensorSource& source, std::string& prefix, std::string* err);

// The weights of every op of a compiled row decoder graph at its rank and world.
bool decoder_weights(const ge::LayerGraph& graph, uint32_t rank, const std::string& prefix, std::vector<BuiltWeight>& out,
                     std::string* err);

// Whether `source` holds every part of `w`, in its shape and stored as `w` is.
bool check_parts(const BuiltWeight& w, const TensorSource& source, std::string* err);

// Fills rows [row, row + rows) of `w` into `out`.
bool build_rows(const BuiltWeight& w, const TensorSource& source, uint64_t row, uint64_t rows, uint8_t* out,
                std::string* err);

struct PlacedWeights {
    std::unordered_map<std::string, uint64_t> vas;  // BuiltWeight::key to its device address
    uint64_t                                  region_va = 0u;
    uint64_t                                  bytes     = 0u;
};

// Checks every part against `source`, then uploads all weights into one region, `threads` host threads filling each
// staging chunk. The region belongs to the DmaOps backend, also after a failure.
bool upload_weights(const std::vector<BuiltWeight>& weights, const TensorSource& source, weights::DmaOps& ops,
                    uint32_t threads, PlacedWeights& out, std::string* err);

// The plan provider's address of a record's weight parameter: 0 when none is placed.
act::WeightVa weight_param_va(const PlacedWeights& placed);

}  // namespace banz::core::decoder
