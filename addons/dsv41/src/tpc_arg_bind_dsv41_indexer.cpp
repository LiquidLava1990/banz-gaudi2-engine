// banz::binders op rules for the DeepSeek V4.1 1214 indexer kernels.
// Thin registration wrapper over engine/src/core/tpc_arg_bind_core_indexer.cpp.
#include "tpc_arg_bind_rule.hpp"

namespace banz::binders::detail {

void bind_core_idx_score(Rule& r);
void bind_core_idx_select(Rule& r);
void bind_core_idx_emit(Rule& r);

void register_dsv41_indexer_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["banz_dsv41_idx_score_bf16"]  = bind_core_idx_score;
    t["banz_dsv41_idx_select_bf16"] = bind_core_idx_select;
    t["banz_dsv41_idx_emit_i32"]    = bind_core_idx_emit;
}

}  // namespace banz::binders::detail
