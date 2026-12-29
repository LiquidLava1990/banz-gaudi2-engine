// SPDX-License-Identifier: Apache-2.0
#pragma once
// A chain of banz_core_method_bench as a job list to read, and as a skeleton file of the step player (core/player,
// skeleton 1): a buffer a line, then a launch a line with its shape and places. A line with + may run beside the line
// before; the real waits, finer than that, stand in the comment (signal slot, awaited slots; m: matrix engine).
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"

#include <bit>
#include <cstdint>
#include <map>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace banz::bench {

struct NamedRegion {
    std::string name;
    uint64_t    va = 0u, bytes = 0u;
    bool        chip = false;
};

struct NamedKernel {
    std::string              name;
    std::vector<std::string> tensors, scalars;
    int                      float_scalar = -1;  // the scalar that is a float
};

class JobList {
public:
    JobList(std::vector<NamedRegion> regions, std::map<uint64_t, NamedKernel> kernels) : regions_(std::move(regions)), kernels_(std::move(kernels)) {}

    void write(std::ostream& out, const std::string& title, const std::vector<std::vector<ge::ChainOpSpec>>& chains) {
        std::ostringstream jobs;
        for (const auto& ops : chains) {
            uint32_t open = 0u;  // slots signalled in the group at hand
            for (size_t i = 0u; i < ops.size(); ++i) {
                const bool beside = i != 0u && (ops[i].wait_sob_mask & open) == 0u;
                open              = (beside ? open : 0u) | slot_bit(ops[i]);
                jobs << (beside ? "+ " : "") << (ops[i].engine_group == ge::kScalGroupMme ? matrix(ops[i]) : kernel(ops[i])) << "  # " << waits(ops[i]) << "\n";
            }
        }
        out << "# " << title << "\nskeleton 1\n";
        for (const NamedRegion& r : regions_)
            if (used_.contains(r.name)) out << "buffer " << r.name << " " << r.bytes << (r.chip ? " chip\n" : " card\n");
        out << jobs.str();
    }

private:
    static uint32_t slot_bit(const ge::ChainOpSpec& op) {
        return 1u << (op.signal_sob_slot + (op.engine_group == ge::kScalGroupMme ? ge::ChainSyncConfig::kNumTpcSobs : 0u));
    }

    static std::string slots(uint32_t mask) {
        std::string s;
        for (uint32_t b = 0u; b < 32u; ++b)
            if (mask >> b & 1u) s += (s.empty() ? "" : ",") + (b < ge::ChainSyncConfig::kNumTpcSobs ? std::to_string(b) : "m" + std::to_string(b - ge::ChainSyncConfig::kNumTpcSobs));
        return s.empty() ? "none" : s;
    }
    static std::string waits(const ge::ChainOpSpec& op) { return "signals " + slots(slot_bit(op)) + " waits " + slots(op.wait_sob_mask); }

    std::string place(uint64_t va) {
        for (const NamedRegion& r : regions_)
            if (va >= r.va && va < r.va + r.bytes) return used_[r.name] = true, r.name + (va == r.va ? "" : "+" + std::to_string(va - r.va));
        return "nowhere";
    }

    std::string matrix(const ge::ChainOpSpec& op) {
        const auto&        k = op.mme_tmpl->key;
        std::ostringstream s;
        s << "matrix " << k.m << "x" << k.k << "x" << k.n << "x" << k.batch << " bf16 fp32 " << place(op.mme_addr_a) << " " << place(op.mme_addr_b) << " " << place(op.mme_addr_c);
        return s.str();
    }

    std::string tensor(const ge::BlockTpcTensor& t) {
        const uint32_t    type = t.tensor_config & 0xFu;
        const char*       name = type == ge::kTpcDtBf16 ? "bf16" : type == ge::kTpcDtInt32 ? "i32" : type == ge::kTpcDtUint32 ? "u32" : "fp32";
        std::string       s    = place(core::chain::tpc_tensor_va(t)) + ":" + name + ":" + std::to_string(t.dim_0_size);
        const uint32_t    n[]  = {t.dim_1_size, t.dim_2_size, t.dim_3_size};
        const int         last = n[2] > 1u ? 3 : n[1] > 1u ? 2 : 1;
        for (int d = 0; d < last; ++d) s += "x" + std::to_string(n[d]);
        return s;
    }

    std::string kernel(const ge::ChainOpSpec& op) {
        const NamedKernel& k = kernels_.at(op.tpc.kernel_text_hbm_va);
        std::ostringstream s;
        s << "kernel " << k.name << " grid " << op.tpc.grid_size[0] << " box " << op.tpc.box_size[0];
        for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) s << " " << k.tensors.at(i) << "=" << tensor(op.tpc.tensors[i]);
        for (size_t i = 0u; i < op.tpc.srfs.size(); ++i) {
            s << " " << k.scalars.at(i) << "=";
            if (int(i) == k.float_scalar) s << std::bit_cast<float>(op.tpc.srfs[i]);
            else s << op.tpc.srfs[i];
        }
        return s.str();
    }

    std::vector<NamedRegion>        regions_;
    std::map<uint64_t, NamedKernel> kernels_;
    std::map<std::string, bool>     used_;
};

}  // namespace banz::bench
