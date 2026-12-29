// SPDX-License-Identifier: Apache-2.0
// CTest core_fused_rq_binders: the arguments of the two fused FP8 row quant kernels (BANZ_CORE_FUSED_ROW_QUANT_F8,
// banz/kernel_binders.hpp). The switch text; the engine's own registry with the switch off and on, each in a process of its
// own since it is made once; names, types and order; the packed launch; planted faults. No card.
#include "banz/kernel_binders.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace kb = banz::binders;

namespace {

constexpr const char* kSwitch = "BANZ_CORE_FUSED_ROW_QUANT_F8";
constexpr uint32_t    kW = 1024u, kR = 48u;
const std::string     kSig = kb::kFusedSigmoidMulRowQuantKernel, kNorm = kb::kFusedScaleNormRowQuantKernel;

int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures, std::printf("[FAIL] %s\n", what.c_str());
}

// Written out by hand from the kernels' void main(...), not taken from the engine's table.
struct Want {
    const char*           name;
    kb::ArgType           type;
    ge::TpcTensorDataType dtype;
    uint32_t              d0, d1;
};
constexpr auto kT = kb::ArgType::Tensor, kF = kb::ArgType::Float;
const std::vector<Want> kSigArgs{{"x", kT, ge::kTpcDtBf16, kW, kR}, {"gate", kT, ge::kTpcDtBf16, kW, kR}, {"codes", kT, ge::kTpcDtUint8, kW, kR}, {"scales", kT, ge::kTpcDtFp32, kR, 1u}};
const std::vector<Want> kNormArgs{{"x", kT, ge::kTpcDtBf16, kW, kR}, {"block_scale", kT, ge::kTpcDtFp32, kR, 1u}, {"res_in", kT, ge::kTpcDtBf16, kW, kR},
                                  {"gamma", kT, ge::kTpcDtBf16, kW, 1u}, {"res_out", kT, ge::kTpcDtBf16, kW, kR}, {"codes", kT, ge::kTpcDtUint8, kW, kR},
                                  {"scales", kT, ge::kTpcDtFp32, kR, 1u}, {"epsilon", kF, {}, 0u, 0u}, {"weight_offset", kF, {}, 0u, 0u}};
const std::vector<Want>& args_of(const std::string& kernel) { return kernel == kSig ? kSigArgs : kNormArgs; }

uint64_t va_of(size_t slot) { return 0x1000000ull * (slot + 1u); }

// A launch of the kernel; `twist` changes one argument before it is set, or drops it by giving it no name.
kb::ArgTable table(const std::string& kernel, const std::function<void(Want&)>& twist = {}, uint32_t members = kR) {
    kb::ArgTable a;
    size_t       slot = 0u;
    for (Want w : args_of(kernel)) {
        if (twist) twist(w);
        const uint64_t va = va_of(slot++);
        if (w.name == nullptr) continue;
        if (w.type == kT) a.tensor(w.name, w.d1 > 1u ? kb::tensor_2d(va, w.dtype, w.d0, w.d1) : kb::tensor_1d(va, w.dtype, w.d0));
        if (w.type == kF) a.f32(w.name, std::string(w.name) == "epsilon" ? 1e-6f : 1.0f);
        if (w.type == kb::ArgType::Int) a.i32(w.name, 1);
    }
    return a.space(kb::space3({members, 1u, 1u}));
}

const kb::KernelImage kImage{0x5000ull, 7ull, false};

void switch_text() {
    unsetenv(kSwitch);
    check(!kb::fused_row_quant_f8_from_env(), "off by default");
    for (const char* v : {"1", "on"}) setenv(kSwitch, v, 1), check(kb::fused_row_quant_f8_from_env(), std::string("on: ") + v);
    for (const char* v : {"", "0", "off", "ON", "true", "2", "1 "}) setenv(kSwitch, v, 1), check(!kb::fused_row_quant_f8_from_env(), std::string("off: '") + v + "'");
    unsetenv(kSwitch);
}

// Runs `body` in a process whose engine registry is made with the switch at `value` (null: unset).
void with_switch(const char* value, const std::function<void()>& body) {
    std::fflush(stdout);
    const pid_t child = fork();
    if (child == 0) {
        value != nullptr ? setenv(kSwitch, value, 1) : unsetenv(kSwitch);
        g_failures = 0;
        body();
        std::fflush(stdout);
        _exit(g_failures == 0 ? 0 : 1);
    }
    int status = 0;
    check(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, std::string("the registry with the switch ") + (value != nullptr ? value : "unset"));
}

void registry_off(size_t& generated) {
    int pipe_ends[2] = {-1, -1};
    if (pipe(pipe_ends) != 0) return check(false, "a pipe");
    for (const char* value : {static_cast<const char*>(nullptr), "0"}) {
        with_switch(value, [&] {
            const auto&         reg = kb::LayoutRegistry::builtin();
            ge::TpcLaunchParams p{};
            std::string         err;
            const size_t        n = reg.size();
            check(reg.find("rms_norm_bf16") != nullptr, "off: the generated table is there");
            for (const std::string& k : {kSig, kNorm}) {
                check(reg.find(k) == nullptr, "off: no layout of " + k);
                check(!kb::bind_named(k, table(k), kImage, p, &err) && !kb::bind_fused_row_quant_f8(k, table(k), kImage, p, &err), "off: no launch of " + k);
            }
            check(write(pipe_ends[1], &n, sizeof(n)) == ssize_t(sizeof(n)), "off: its size is told");
        });
        size_t n = 0u;
        check(read(pipe_ends[0], &n, sizeof(n)) == ssize_t(sizeof(n)) && n > 0u && (generated == 0u || n == generated), "off: unset and 0 are the same table");
        generated = n;
    }
    close(pipe_ends[0]), close(pipe_ends[1]);
}

void registry_on(size_t generated) {
    for (const char* value : {"1", "on"}) {
        with_switch(value, [&] {
            const auto& reg = kb::LayoutRegistry::builtin();
            check(reg.size() == generated + 2u, "on: two kernels more than off");
            for (const std::string& k : {kSig, kNorm}) {
                const kb::KernelArgLayout* l    = reg.find(k + ".o");
                const auto&                want = args_of(k);
                check(l != nullptr && l->args.size() == want.size(), "on: as many arguments as " + k + " takes");
                for (size_t i = 0u; l != nullptr && i < want.size() && i < l->args.size(); ++i) check(l->args[i].name == want[i].name && l->args[i].type == want[i].type, k + ": argument " + want[i].name);
                ge::TpcLaunchParams plain{}, held{};
                std::string         err;
                check(kb::bind_named(k, table(k), kImage, plain, &err) && kb::bind_fused_row_quant_f8(k, table(k), kImage, held, &err), k + " binds: " + err);
                check(kb::packed_blob(plain) == kb::packed_blob(held), k + ": the same launch either way");
            }
            check(reg.find(kSig)->tensor_count() == 4u && reg.find(kSig)->scalar_count() == 0u, "4 tensors, no scalars");
            check(reg.find(kNorm)->tensor_count() == 7u && reg.find(kNorm)->scalar_count() == 2u, "7 tensors, 2 scalars");
        });
    }
}

kb::LayoutRegistry fused_only() {
    kb::LayoutRegistry reg;
    kb::add_fused_row_quant_f8(reg);
    return reg;
}

void packed_launch() {
    const kb::LayoutRegistry reg = fused_only();
    for (const std::string& k : {kSig, kNorm}) {
        ge::TpcLaunchParams p{};
        std::string         err;
        check(kb::bind_fused_row_quant_f8(k, table(k), kImage, p, &err, &reg), k + ": " + err);
        size_t slot = 0u;
        for (const Want& w : args_of(k)) {
            if (w.type != kT) continue;
            check(slot < p.tensors.size() && p.tensors[slot].base_addr_low == uint32_t(va_of(slot)), k + ": " + w.name + " sits in slot " + std::to_string(slot));
            ++slot;
        }
        check(p.tensors.size() == slot && p.grid_size[0] == kR && p.grid_size[1] == 1u && p.kernel_text_hbm_va == kImage.text_va, k + ": nothing else, one member a row");
        check(p.srfs == (k == kSig ? std::vector<uint32_t>{} : std::vector<uint32_t>{0x358637bdu, 0x3f800000u}), k + ": the scalars' bits");
    }
}

void planted() {
    const kb::LayoutRegistry reg = fused_only();
    struct Fault {
        std::string  what, kernel;
        kb::ArgTable args;
        std::string  says;
    };
    const auto at = [](const char* name, const std::function<void(Want&)>& f) {
        return [name, f](Want& w) { if (w.name != nullptr && std::string(w.name) == name) f(w); };
    };
    std::vector<Fault> faults;
    for (const std::string& k : {kSig, kNorm}) {
        for (const Want& w : args_of(k)) {
            faults.push_back({std::string(w.name) + " missing", k, table(k, at(w.name, [](Want& x) { x.name = nullptr; })), w.name});
            if (w.type != kT) continue;
            faults.push_back({std::string(w.name) + " of another type", k, table(k, at(w.name, [](Want& x) { x.dtype = x.dtype == ge::kTpcDtFp32 ? ge::kTpcDtBf16 : ge::kTpcDtFp32; })), std::string(w.name) + " has another data type"});
            if (std::string(w.name) != "x") faults.push_back({std::string(w.name) + " too short", k, table(k, at(w.name, [](Want& x) { x.d0 -= 1u; })), std::string(w.name) + " has another shape"});
        }
        faults.push_back({"a name the kernel does not have", k, table(k, at("codes", [](Want& x) { x.name = "code"; })), "code"});
        faults.push_back({"rows that are no whole 128s", k, table(k, [](Want& x) { if (x.d0 == kW) x.d0 = kW - 64u; }), "whole 128s"});
        faults.push_back({"a member too many", k, table(k, {}, kR + 1u), "index space"});
        faults.push_back({"the last argument left out on purpose", k, k == kSig ? table(k).max_tensors(3u) : table(k).max_scalars(1u), ""});
    }
    faults.push_back({"an int in place of a float", kNorm, table(kNorm, at("epsilon", [](Want& x) { x.type = kb::ArgType::Int; })), "epsilon"});
    faults.push_back({"the arguments of the other kernel", kSig, table(kNorm), ""});
    faults.push_back({"a kernel that is none of the two", "rms_norm_bf16", table(kSig), "not a fused"});
    uint32_t called = 0u;
    for (const Fault& f : faults) {
        ge::TpcLaunchParams p{};
        p.code_hash = 99u;
        std::string err;
        const bool  caught = !kb::bind_fused_row_quant_f8(f.kernel, f.args, kImage, p, &err, &reg) && err.find(f.says) != std::string::npos && p.code_hash == 99u;
        check(caught, "planted: " + f.kernel + ", " + f.what + ": '" + err + "'"), called += caught ? 1u : 0u;
    }
    std::printf("[INFO] %u of %zu planted faults called\n", called, faults.size());
}

}  // namespace

int main() {
    size_t generated = 0u;
    switch_text(), registry_off(generated), registry_on(generated), packed_launch(), planted();
    std::printf("%s test_core_fused_rq_binders: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
