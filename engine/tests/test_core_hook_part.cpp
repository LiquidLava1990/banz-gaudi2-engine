// The one hook wrapper of the fused parts (core/chain/hook_part.hpp) against the two hand forms it replaces: the part
// asked after the earlier hooks (kv_prep, mhc_pre) and before them (shared_mid, dense skip quant). Every mix of earlier
// hooks, owned records and results is compared: answers, ops, signature, last group, error text, order of the calls.
#include "banz/core/chain/hook_part.hpp"

#include <cstdio>

namespace {

using banz::OpDispatchRecord;
using banz::StepOpHooks;
using Tmpls = std::vector<::ge::MmeDescriptorTemplate>;
using Ops   = std::vector<::ge::ChainOpSpec>;

int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_failures < 20) std::fprintf(stderr, "[FAIL] %s\n", what);
}

std::string g_calls;  // every call in order: p/f/r earlier pred, expand, run; F/E/R the part's find, expand, run

struct Part {
    uint32_t owns = 0u;  // bit per dispatch index
    bool     ok   = true;
    uint32_t find(const OpDispatchRecord& rec) const { return (owns >> rec.dispatch_idx) & 1u; }
    bool     expand(uint8_t prev, Ops& ops, uint64_t& sig, uint8_t& last, std::string* err) const {
        g_calls += 'E';
        ops.emplace_back();
        sig  = sig * 31u + prev;
        last = 5u;
        if (!ok && err != nullptr) *err = "part failed";
        return ok;
    }
    bool run(std::string* err) const {
        g_calls += 'R';
        if (!ok && err != nullptr) *err = "part run failed";
        return ok;
    }
};

// The hand form, with the order as a flag: the bodies of kv_prep_fused and shared_mid_fused at ed2572d.
void old_install(StepOpHooks& h, const Part* pi, bool part_first) {
    auto orig_ep = std::move(h.expand_pred);
    auto orig_ef = std::move(h.expand_fn);
    auto orig_rp = std::move(h.replace_pred);
    auto orig_rf = std::move(h.replace_fn);
    h.expand_pred = [=](const OpDispatchRecord& rec) -> bool {
        if (part_first) {
            if (pi->find(rec) != 0u) return true;
            return orig_ep ? orig_ep(rec) : false;
        }
        if (orig_ep && orig_ep(rec)) return true;
        return pi->find(rec) != 0u;
    };
    h.expand_fn = [=](const OpDispatchRecord& rec, uint8_t prev_group, Tmpls& owned, Ops& out_ops, uint64_t& seg_sig,
                      uint8_t& out_last_group, std::string* err) -> bool {
        if (part_first) {
            if (pi->find(rec) == 0u) {
                if (orig_ep && orig_ef && orig_ep(rec)) {
                    return orig_ef(rec, prev_group, owned, out_ops, seg_sig, out_last_group, err);
                }
                if (err != nullptr) *err = "some_part: unexpected op in expand_fn: " + rec.op_name;
                return false;
            }
            return pi->expand(prev_group, out_ops, seg_sig, out_last_group, err);
        }
        if (orig_ep && orig_ef && orig_ep(rec)) {
            return orig_ef(rec, prev_group, owned, out_ops, seg_sig, out_last_group, err);
        }
        if (pi->find(rec) == 0u) {
            if (err != nullptr) *err = "some_part: unexpected op in expand_fn: " + rec.op_name;
            return false;
        }
        return pi->expand(prev_group, out_ops, seg_sig, out_last_group, err);
    };
    h.replace_pred = [=](const OpDispatchRecord& rec) -> bool {
        if (part_first) {
            if (pi->find(rec) != 0u) return true;
            return orig_rp ? orig_rp(rec) : false;
        }
        if (orig_rp && orig_rp(rec)) return true;
        return pi->find(rec) != 0u;
    };
    h.replace_fn = [=](const OpDispatchRecord& rec, std::string* err) -> bool {
        const bool own = pi->find(rec) != 0u;
        if (!(part_first && own) && orig_rp && orig_rf && orig_rp(rec)) return orig_rf(rec, err);
        if (!own) {
            if (err != nullptr) *err = "some_part: unexpected op in replace_fn: " + rec.op_name;
            return false;
        }
        return pi->run(err);
    };
}

template <banz::core::HookOrder Order>
void new_install(StepOpHooks& h, const Part* pi) {
    banz::core::add_part_hooks<Order>(
        h, "some_part", [pi](const OpDispatchRecord& rec) { return pi->find(rec); },
        [pi](uint32_t found, const OpDispatchRecord&, const banz::core::HookChainOut& out, std::string* err) {
            check(found == 1u, "expand gets what find gave");
            return pi->expand(out.prev_group, out.ops, out.seg_sig, out.last_group, err);
        },
        [pi](uint32_t found, const OpDispatchRecord&, std::string* err) {
            check(found == 1u, "run gets what find gave");
            return pi->run(err);
        });
}

// The hooks before the part: bit 0 expand_pred, 1 expand_fn, 2 replace_pred, 3 replace_fn; they own records 1 and 2.
StepOpHooks earlier(uint32_t have) {
    StepOpHooks h;
    const auto  pred = [](const OpDispatchRecord& rec) {
        g_calls += 'p';
        return rec.dispatch_idx == 1u || rec.dispatch_idx == 2u;
    };
    if ((have & 1u) != 0u) h.expand_pred = pred;
    if ((have & 2u) != 0u) {
        h.expand_fn = [](const OpDispatchRecord&, uint8_t, Tmpls& owned, Ops&, uint64_t& sig, uint8_t& last,
                         std::string* err) {
            g_calls += 'f';
            owned.emplace_back();
            sig += 7u;
            last = 9u;
            if (err != nullptr) *err = "earlier";
            return false;
        };
    }
    if ((have & 4u) != 0u) h.replace_pred = pred;
    if ((have & 8u) != 0u) {
        h.replace_fn = [](const OpDispatchRecord&, std::string*) {
            g_calls += 'r';
            return true;
        };
    }
    return h;
}

// All answers of `h` for the record as one text.
std::string answers(const StepOpHooks& h, uint32_t idx, bool with_err) {
    OpDispatchRecord rec{};
    rec.dispatch_idx = idx;
    rec.op_name      = "op" + std::to_string(idx);
    std::string  e1, e2;
    Tmpls        owned;
    Ops          ops;
    uint64_t     sig  = 1000u + idx;
    uint8_t      last = 77u;
    std::string  s;
    const auto   mark = [&](bool v) {
        s += v ? "+" : "-";
        s += g_calls + ";";
        g_calls.clear();
    };
    g_calls.clear();
    mark(h.expand_pred(rec));
    mark(h.expand_fn(rec, 3u, owned, ops, sig, last, with_err ? &e1 : nullptr));
    mark(h.replace_pred(rec));
    mark(h.replace_fn(rec, with_err ? &e2 : nullptr));
    return s + e1 + "|" + e2 + "|" + std::to_string(owned.size()) + "," + std::to_string(ops.size()) + "," +
           std::to_string(sig) + "," + std::to_string(last);
}

void compare(uint32_t have, const Part& part, bool part_first) {
    StepOpHooks was = earlier(have), is = earlier(have);
    old_install(was, &part, part_first);
    if (part_first) {
        new_install<banz::core::HookOrder::kPartFirst>(is, &part);
    } else {
        new_install<banz::core::HookOrder::kEarlierFirst>(is, &part);
    }
    for (uint32_t idx = 0u; idx < 4u; ++idx) {
        for (const bool with_err : {false, true}) {
            const std::string a = answers(was, idx, with_err), b = answers(is, idx, with_err);
            check(a == b, (a + " / " + b).c_str());
        }
    }
}

void test_saved_once() {
    StepOpHooks hooks = earlier(1u), saved;
    bool        wrapped = false;
    banz::core::save_hooks_once(hooks, saved, wrapped);
    check(wrapped && static_cast<bool>(saved.expand_pred), "first part saves the hooks");
    hooks.expand_pred = nullptr;
    banz::core::save_hooks_once(hooks, saved, wrapped);
    check(static_cast<bool>(saved.expand_pred), "second part keeps the first copy");
}

}  // namespace

int main() {
    for (uint32_t have = 0u; have < 16u; ++have) {
        for (uint32_t owns = 0u; owns < 16u; ++owns) {
            for (const bool ok : {true, false}) {
                for (const bool part_first : {true, false}) compare(have, Part{owns, ok}, part_first);
            }
        }
    }
    test_saved_once();
    std::printf("core_hook_part: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
