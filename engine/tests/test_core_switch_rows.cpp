// Switches as rows (banz/core/switch_rows.hpp): set by name, from the environment, and printed, from one table.
#include "banz/core/switch_rows.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

struct Engine {
    bool        fast = false, trial = false, open = false, base = false;
    uint32_t    piece = 256u;
    float       floor = 0.5f;
    std::string mode = "off";
    bool        ready() const noexcept { return fast || base; }
};
using Row = banz::core::SwitchRow<Engine>;

const Row kRows[] = {
    {"fast", &Engine::fast},
    {"trial", &Engine::trial, 0, 0, "", banz::core::SwitchUse::Both, false, &Engine::open, &Engine::base},
    {"piece", &Engine::piece, 64, 4096, "piece must be 0 or 64 to 4096", banz::core::SwitchUse::Both, true},
    {"floor", &Engine::floor, 0, 1, "floor must be 0 to 1"},
    {"mode", &Engine::mode, 0, 0, "off|on|auto"},
    {"ready", &Engine::ready},
    {"kind", +[](const Engine& e) { return std::string(e.fast ? "quick" : "plain"); }},
    {"base", &Engine::base, 0, 0, "", banz::core::SwitchUse::SetOnly},
    {"fast_too", &Engine::fast, 0, 0, "", banz::core::SwitchUse::ShowOnly},
};
const std::span<const Row> kAll(kRows);

int g_bad = 0;

void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++g_bad;
}

// Sets `name` to `v`; the text is what was said when it was refused, "ok" else.
std::string set(Engine& e, const char* name, const char* v) {
    std::string err = "silent";
    const Row* r = banz::core::find_switch(kAll, name);
    return !r ? "no row" : banz::core::set_switch_row(e, *r, v, &err) ? "ok" : err;
}

void by_name() {
    Engine e;
    check(set(e, "fast", "yes") == "ok" && e.fast, "bool on");
    check(set(e, "fast", "maybe") == "invalid bool for fast: maybe" && e.fast, "bad bool keeps the field");
    check(set(e, "trial", "on").starts_with("trial=on requires") && !e.trial && !e.base, "closed gate");
    check(set(e, "trial", "off") == "ok", "off passes a closed gate");
    e.open = true;
    check(set(e, "trial", "on") == "ok" && e.trial && e.base, "open gate, and the switch it brings");
    check(set(e, "piece", "0") == "ok" && e.piece == 0u && set(e, "piece", "64") == "ok" && set(e, "piece", "4096") == "ok", "range ends");
    check(set(e, "piece", "63") == "piece must be 0 or 64 to 4096" && set(e, "piece", "4097") != "ok" && e.piece == 4096u, "out of range");
    for (const char* v : {"", "-1", " 5", "5 ", "x", "4294967296", "99999999999999999999999"})
        check(set(e, "piece", v) == std::string("invalid integer for piece: ") + v, "no number");
    check(set(e, "floor", "0.25") == "ok" && e.floor == 0.25f && set(e, "floor", "1.5") == "floor must be 0 to 1", "float");
    check(set(e, "floor", " 0.5") != "ok" && set(e, "floor", "nan") != "ok" && set(e, "floor", "0.5x") != "ok", "no float");
    check(set(e, "mode", "auto") == "ok" && e.mode == "auto" && set(e, "mode", "aut") == "invalid mode: aut" && set(e, "mode", "") != "ok", "words");
    check(set(e, "ready", "on") == "not a setting: ready" && set(e, "fast_too", "on") == "no row", "read only rows");
}

bool env(Engine& e, const char* name, const char* v, std::string* err = nullptr) {
    setenv(name, v, 1);
    const bool ok = banz::core::env_switch(e, kAll, "T_", name, err);
    unsetenv(name);
    return ok && banz::core::env_switch(e, kAll, "T_", name, err);
}

void by_env() {
    Engine      e;
    std::string err;
    check(env(e, "T_FAST", "ON") && e.fast && env(e, "T_FAST", "maybe") && e.fast && env(e, "T_FAST", "") && e.fast, "env bool");
    check(env(e, "T_PIECE", "128") && e.piece == 128u && env(e, "T_PIECE", "7") && e.piece == 128u, "env number, bad one ignored");
    check(!env(e, "T_TRIAL", "True", &err) && err.starts_with("T_TRIAL=1 requires") && !e.trial, "env closed gate");
    check(!env(e, "T_NONE", "1", &err) && err == "no row for T_NONE", "env without a row");
}

}  // namespace

int main() {
    by_name();
    by_env();
    check(banz::core::switches_json(Engine{}, kAll) ==
              "{\"fast\":false,\"trial\":false,\"piece\":256,\"floor\":0.5,\"mode\":\"off\",\"ready\":false,\"kind\":\"plain\",\"fast_too\":false}", "printed line");
    check(banz::core::switches_json(Engine{}, std::span<const Row>()) == "{}", "empty table");
    std::printf("%s\n", g_bad ? "FAILED" : "OK");
    return g_bad ? 1 : 0;
}
