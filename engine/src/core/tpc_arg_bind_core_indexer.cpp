// SPDX-License-Identifier: Apache-2.0
// Model-agnostic banz::binders op rules for sparse indexer score, select, and emit kernels.
#include "../tpc_arg_bind_rule.hpp"

#include "banz/core/attention/kv_page_fp4.hpp"

#include <string>

namespace banz::binders::detail {
namespace {

std::string dims_text(const TensorArg& t) {
    std::string s = t.dtype == kBf16 ? "BF16 [" : (t.dtype == kI32 ? "I32 [" : "another dtype [");
    for (size_t i = 0; i < t.size.size(); ++i) s += (i ? ", " : "") + std::to_string(t.size[i]);
    return s + "]";
}

void dense(Rule& r, const char* name, const TensorArg& canon) {
    const TensorArg* v = r.peek(name);
    if (v != nullptr && !(v->dtype == canon.dtype && v->size == canon.size)) {
        return r.fail(std::string("view '") + name + "' is " + dims_text(*v) + "; the kernel needs " + dims_text(canon));
    }
    r.t(name, canon);
}

void provided(Rule& r, const char* name, ge::TpcTensorDataType dtype, uint32_t dim0, bool exact, uint32_t rows) {
    const TensorArg* v = r.peek(name);
    if (v == nullptr) return r.fail(std::string("tensor '") + name + "' needs a view (the provider owns its layout)");
    const bool dim0_ok = exact ? v->size[0] == dim0 : v->size[0] >= dim0;
    if (v->dtype != dtype || !dim0_ok || v->size[1] < rows) {
        return r.fail(std::string("view '") + name + "' is " + dims_text(*v) + "; the kernel needs " +
                      (dtype == kI32 ? "I32 [" : "BF16 [") + (exact ? "" : ">= ") + std::to_string(dim0) +
                      ", rows >= " + std::to_string(rows) + "]");
    }
    r.view(name);
}

const ge::OpIndexerPayload* indexer(Rule& r) {
    const auto* ip = r.payload<ge::OpIndexerPayload>();
    if (ip == nullptr) {
        r.fail("the indexer binds OpIndexer nodes only (the node carries the slots, heads and ratio)");
    } else if (ip->slots == 0u || ip->slots % 128u != 0u || ip->ratio == 0u || ip->use_cand > 1u || ip->mode > 1u) {
        r.fail("indexer node: " + std::to_string(ip->slots) + " slots (a positive multiple of 128), ratio " +
               std::to_string(ip->ratio) + ", use_cand " + std::to_string(ip->use_cand) + ", mode " +
               std::to_string(ip->mode));
        ip = nullptr;
    }
    return ip;
}

void key_views(Rule& r, uint32_t t) {
    const TensorArg* k = r.peek("keys");
    if (k == nullptr) return r.fail("tensor 'keys' needs a view (BF16 [128, B, 1, N] index key blocks)");
    const bool fp4 =
        k->dtype == kU8 && k->size[0] == core::attention::kKvqLine && core::attention::kvq_key_rows(k->size[1]) > 0u;
    const bool bf16 = k->dtype == kBf16 && k->size[0] == 128u && k->size[1] >= 8u && k->size[1] % 8u == 0u;
    if ((!fp4 && !bf16) || k->size[2] != 1u) {
        return r.fail("view 'keys' is " + dims_text(*k) + "; the kernel needs BF16 [128, B (a multiple of 8), 1, N]");
    }
    r.view("keys");
    provided(r, "block_tables", kI32, 1u, false, t);
}

void cand_view(Rule& r, const ge::OpIndexerPayload& ip, uint32_t t) {
    if (ip.use_cand == 0u) return provided(r, "cand", kI32, 1u, false, t);
    if (ip.cand == 0u || ip.cand % 16u != 0u) {
        return r.fail("candidate blocks " + std::to_string(ip.cand) + " are not a positive multiple of 16");
    }
    provided(r, "cand", kI32, ip.cand, true, t);
}

void select_state(Rule& r, uint32_t slots, uint32_t t) {
    dense(r, "bits", tensor_2d(0, kI32, 64u * ceil_div(slots, 1024u), t));
    dense(r, "summ", tensor_2d(0, kI32, 64u * ceil_div(slots, 16384u), t));
    dense(r, "meta", tensor_2d(0, kI32, 64u, t));
}

}  // namespace

void bind_core_idx_score(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    if (ip->head_dim != 128u || ip->heads_local == 0u || ip->heads_local > 32u) {
        return r.fail("index heads " + std::to_string(ip->heads_local) + " of " + std::to_string(ip->head_dim) +
                      ": the kernel takes 1 to 32 heads of 128");
    }
    const uint32_t t = r.in.rows;
    dense(r, "q", tensor_3d(0, kBf16, 128u, ip->heads_local, t));
    dense(r, "w", tensor_2d(0, kBf16, ip->heads_local, t));
    dense(r, "positions", tensor_1d(0, kI32, t));
    key_views(r, t);
    cand_view(r, *ip, t);
    dense(r, "scores", tensor_2d(0, kBf16, ip->slots, t));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.f32_fixed("w_scale", ip->w_scale);
    r.space2(ip->slots / 128u, t);
}

void bind_core_idx_select(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    if (ip->topk == 0u) return r.fail("the selection needs a top-k of at least 1");
    const uint32_t t = r.in.rows;
    dense(r, "scores", tensor_2d(0, kBf16, ip->slots, t));
    dense(r, "positions", tensor_1d(0, kI32, t));
    select_state(r, ip->slots, t);
    r.i32_fixed("mode", static_cast<int32_t>(ip->mode));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.i32_fixed("topk", static_cast<int32_t>(ip->topk));
    r.i32_fixed("mc", static_cast<int32_t>(ip->cand));
    r.space({1u, t, 1u}, {1u, row_box(t), 1u});
}

void bind_core_idx_emit(Rule& r) {
    const ge::OpIndexerPayload* ip = indexer(r);
    if (ip == nullptr) return;
    const uint32_t t = r.in.rows;
    dense(r, "positions", tensor_1d(0, kI32, t));
    select_state(r, ip->slots, t);
    cand_view(r, *ip, t);
    if (ip->mode == 1u) {
        provided(r, "list", kI32, ip->cand, true, t);
    } else {
        provided(r, "list", kI32, ip->entry0 + 1u, false, t);
    }
    r.i32_fixed("mode", static_cast<int32_t>(ip->mode));
    r.i32_fixed("ratio", static_cast<int32_t>(ip->ratio));
    r.i32_fixed("use_cand", static_cast<int32_t>(ip->use_cand));
    r.i32_fixed("entry0", static_cast<int32_t>(ip->entry0));
    r.i32_fixed("voff", static_cast<int32_t>(ip->voff));
    r.space({1u, t, 1u}, {1u, row_box(t), 1u});
}

}  // namespace banz::binders::detail
