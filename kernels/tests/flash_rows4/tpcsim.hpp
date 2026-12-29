// Gaudi 2 TPC functional simulator driver (vendor libtpcsim_shared.so, no card).
// Runs the real compiled .text of a TPC kernel over a list of TPC index slices and
// serves global memory from host regions guarded by canaries.
#pragma once

#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tsim {

struct HwDesc {  // 0x38-byte tensor descriptor taken by tpc_loadTensorDescriptor
    uint64_t base;
    uint32_t pad_value;
    uint32_t config;
    struct { uint32_t size, stride; } dim[5];
};
static_assert(sizeof(HwDesc) == 0x38, "descriptor must be 56 bytes");

using ReadCb  = void (*)(void*, unsigned long, void*, unsigned long, void*);
using WriteCb = void (*)(void*, unsigned long, const void*, unsigned long, void*);

struct Api {
    void* lib = nullptr;
    void* (*create)(uint8_t, uint8_t, ReadCb, WriteCb, void*, void*, void*) = nullptr;
    void (*destruct)(void*) = nullptr;
    void (*init)(void*) = nullptr;
    void (*run)(void*) = nullptr;
    void (*load_prog)(void*, void*, uint32_t) = nullptr;
    void (*load_desc)(void*, uint32_t, const HwDesc*) = nullptr;
    void (*set_srf)(void*, int, uint32_t, uint32_t, int) = nullptr;
    void (*set_irf)(void*, int, int, int, int) = nullptr;
    void (*set_irf32)(void*, bool) = nullptr;
    void (*set_slm_kb)(void*, uint32_t) = nullptr;
    void (*set_vlm_kb)(void*, uint32_t) = nullptr;
    uint32_t (*stat_size)(void*) = nullptr;
    void (*stat_read)(void*, uint32_t*, uint32_t) = nullptr;

    template <typename F>
    void bind(F& dst, const char* sym) {
        void* p = dlsym(lib, sym);
        if (p == nullptr) throw std::runtime_error(std::string("tpcsim: missing symbol ") + sym);
        dst = reinterpret_cast<F>(p);
    }
    void load(const char* path) {
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) throw std::runtime_error(std::string("tpcsim: dlopen failed: ") + dlerror());
        bind(create, "tpc_createWithMemCB");
        bind(destruct, "tpc_destruct");
        bind(init, "tpc_init");
        bind(run, "tpc_runFullKernel");
        bind(load_prog, "tpc_loadVpeProgramInSize");
        bind(load_desc, "tpc_loadTensorDescriptor");
        bind(set_srf, "tpc_setSRF");
        bind(set_irf, "tpc_setIRF");
        bind(set_irf32, "tpc_setIRF32mode");
        bind(set_slm_kb, "tpc_setSlmSizeInKBytes");
        bind(set_vlm_kb, "tpc_setVlmSizeInKBytes");
        bind(stat_size, "tpc_getSupportedStatBufferSize");
        bind(stat_read, "tpc_getVpeStatisticsInBuffer");
    }
};

inline std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

// Returns the .text section of a TPC ELF (32 or 64 bit), padded to 32 bytes.
inline std::vector<uint8_t> elf_text(const std::string& path) {
    const std::vector<uint8_t> e = read_file(path);
    auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, e.data() + o, 2); return v; };
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, e.data() + o, 4); return uint64_t(v); };
    auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, e.data() + o, 8); return v; };
    if (e.size() < 52 || e[0] != 0x7f || e[1] != 'E' || (e[4] != 1 && e[4] != 2)) throw std::runtime_error("not ELF: " + path);
    const bool is64 = e[4] == 2;
    auto word = [&](size_t o32, size_t o64) { return is64 ? u64(o64) : u32(o32); };
    const uint64_t shoff = word(32, 40);
    const uint16_t shent = u16(is64 ? 58 : 46), shnum = u16(is64 ? 60 : 48), shstr = u16(is64 ? 62 : 50);
    if (shstr >= shnum || shoff + uint64_t(shnum) * shent > e.size()) throw std::runtime_error("bad sections: " + path);
    const size_t strh = shoff + size_t(shstr) * shent;
    const uint64_t str_off = word(strh + 16, strh + 24);
    for (uint16_t i = 0; i < shnum; ++i) {
        const size_t h = shoff + size_t(i) * shent;
        uint32_t name = 0;
        std::memcpy(&name, e.data() + h, 4);
        if (std::strcmp(reinterpret_cast<const char*>(e.data() + str_off + name), ".text") != 0) continue;
        const uint64_t off = word(h + 16, h + 24), sz = word(h + 20, h + 32);
        if (sz == 0 || off + sz > e.size()) throw std::runtime_error("bad .text: " + path);
        std::vector<uint8_t> t(e.begin() + ptrdiff_t(off), e.begin() + ptrdiff_t(off + sz));
        while (t.size() % 32u != 0u) t.push_back(0);
        return t;
    }
    throw std::runtime_error("no .text in " + path);
}

struct Region {
    static constexpr size_t kGuard = 4096;
    static constexpr uint8_t kCanary = 0xA5;
    uint64_t va = 0;
    size_t bytes = 0;
    bool writable = true;
    std::vector<uint8_t> raw;
    uint8_t* data() { return raw.data() + kGuard; }
    const uint8_t* data() const { return raw.data() + kGuard; }
    bool guards_ok() const {
        for (size_t i = 0; i < kGuard; ++i) {
            if (raw[i] != kCanary || raw[kGuard + bytes + i] != kCanary) return false;
        }
        return true;
    }
};

struct Memory {
    const std::vector<uint8_t>* text = nullptr;
    std::vector<Region> regions;
    uint64_t next_va = 0x10000000ull;
    std::vector<std::string> violations;

    int add(size_t bytes, bool writable, uint8_t fill) {
        Region r;
        r.va = next_va;
        r.bytes = bytes < 64 ? 64 : bytes;
        r.writable = writable;
        r.raw.assign(Region::kGuard * 2 + r.bytes, Region::kCanary);
        std::memset(r.data(), fill, r.bytes);
        next_va += (r.bytes + Region::kGuard + 0xffffull) & ~0xffffull;
        regions.push_back(std::move(r));
        return int(regions.size()) - 1;
    }
    Region* find(unsigned long addr, unsigned long size) {
        for (auto& r : regions) {
            if (addr >= r.va && addr + size <= r.va + r.bytes) return &r;
        }
        return nullptr;
    }
    void note(const char* what, unsigned long addr, unsigned long size) {
        std::ostringstream os;
        os << what << " addr=0x" << std::hex << addr << std::dec << " size=" << size;
        if (violations.size() < 16) violations.push_back(os.str());
    }
    static void on_read(void* ctx, unsigned long addr, void* dst, unsigned long size, void*) {
        auto* m = static_cast<Memory*>(ctx);
        if (m->text != nullptr && addr + size <= m->text->size()) {
            std::memcpy(dst, m->text->data() + addr, size);
            return;
        }
        Region* r = m->find(addr, size);
        if (r == nullptr) { m->note("OOB read", addr, size); std::memset(dst, 0, size); return; }
        std::memcpy(dst, r->data() + (addr - r->va), size);
    }
    static void on_write(void* ctx, unsigned long addr, const void* src, unsigned long size, void*) {
        auto* m = static_cast<Memory*>(ctx);
        Region* r = m->find(addr, size);
        if (r == nullptr) { m->note("OOB write", addr, size); return; }
        if (!r->writable) { m->note("write to read-only", addr, size); return; }
        std::memcpy(r->data() + (addr - r->va), src, size);
    }
};

enum class Dt : uint32_t { I8 = 0, I16 = 1, I32 = 2, U8 = 3, BF16 = 6, F32 = 7, F16 = 8, F8_152 = 9, F8_143 = 10 };

struct Tensor {
    int region = -1;
    Dt dt = Dt::U8;
    uint32_t rank = 1;
    std::array<uint32_t, 5> size{1, 1, 1, 1, 1};
    std::array<uint32_t, 5> stride{0, 0, 0, 0, 0};  // elements; 0 = dense
    uint32_t pad = 0;                                // value loads return outside the tensor
    uint64_t offset = 0;                             // bytes from the start of the region (a view inside it)
};

inline HwDesc make_desc(const Tensor& t, uint64_t va) {
    HwDesc d{};
    d.base = va;
    d.pad_value = t.pad;
    d.config = uint32_t(t.dt) | (0x1fu << 8) | ((t.rank - 1u) << 16);
    uint32_t dense = 1;
    for (uint32_t i = 0; i < 5; ++i) {
        const uint32_t st = t.stride[i] != 0 ? t.stride[i] : dense;
        d.dim[i] = {t.size[i], (i < t.rank) ? st : 0u};
        dense = st * t.size[i];
    }
    return d;
}

struct RunStats {
    uint64_t sum_instr = 0;   // bundles executed over all TPC slices
    uint64_t max_instr = 0;   // longest single TPC slice
    std::vector<uint32_t> first_raw;  // raw stat buffer of slice 0 (layout probe)
};

// The 1.24 simulator reads 0x50-byte descriptors from its local config vector while
// tpc_loadTensorDescriptor writes 0x38-byte ones; serve a patched vector through the VPE vtable.
struct LcfgPatch {
    std::vector<uint8_t> vec;
};
inline thread_local LcfgPatch* g_patch = nullptr;
inline const std::vector<uint8_t>& patched_lcfg(void* vpe) {
    const auto* orig = *reinterpret_cast<const std::vector<uint8_t>* const*>(static_cast<const char*>(vpe) + 0x170);
    if (orig != nullptr && orig->size() > 0x500 && g_patch->vec.size() >= orig->size()) {
        std::memcpy(g_patch->vec.data() + 0x500, orig->data() + 0x500, orig->size() - 0x500);
    }
    return g_patch->vec;
}

struct Launch {
    std::vector<Tensor> tensors;
    std::vector<uint32_t> srfs;
    std::array<uint32_t, 5> grid{1, 1, 1, 1, 1};
};

inline void* make_tpc(const Api& api, Memory& mem, const std::vector<uint8_t>& text, const Launch& l, LcfgPatch& patch) {
    void* tpc = api.create(4 /* ISA gen 4 = Gaudi 2 (3 is Goya 2) */, 0, &Memory::on_read, &Memory::on_write, nullptr, nullptr, &mem);
    if (tpc == nullptr) throw std::runtime_error("tpc_createWithMemCB returned null");
    api.set_slm_kb(tpc, 16u);
    api.set_vlm_kb(tpc, 80u);
    api.init(tpc);
    api.set_irf32(tpc, true);
    api.load_prog(tpc, const_cast<uint8_t*>(text.data()), uint32_t(text.size()));
    patch.vec.assign(4096, 0);
    for (size_t i = 0; i < l.tensors.size(); ++i) {
        const HwDesc d = make_desc(l.tensors[i], mem.regions[size_t(l.tensors[i].region)].va + l.tensors[i].offset);
        api.load_desc(tpc, uint32_t(i), &d);
        if (i < 16) std::memcpy(patch.vec.data() + i * 0x50, &d, sizeof(d));
    }
    for (size_t k = 0; k < l.srfs.size(); ++k) api.set_srf(tpc, int(k), l.srfs[k], 4u, 0);
    return tpc;
}

// Runs one TPC over the index-space box [off, off + size) (IRF 0 = offset, IRF 1 = size per dim).
inline uint64_t run_box(const Api& api, Memory& mem, const std::vector<uint8_t>& text, const Launch& l,
                        const std::array<int, 5>& off, const std::array<int, 5>& size,
                        std::vector<uint32_t>* raw) {
    LcfgPatch patch;
    void* tpc = make_tpc(api, mem, text, l, patch);
    for (int dim = 0; dim < 5; ++dim) {
        api.set_irf(tpc, 0, dim, off[size_t(dim)], 0);
        api.set_irf(tpc, 1, dim, size[size_t(dim)], 0);
    }
    void** vpe_arr = *reinterpret_cast<void***>(static_cast<char*>(tpc) + 0x40);
    void* vpe = vpe_arr[0];
    void** orig_vtbl = *reinterpret_cast<void***>(vpe);
    std::vector<void*> vtbl(orig_vtbl, orig_vtbl + 160);
    vtbl[0xa8 / 8] = reinterpret_cast<void*>(&patched_lcfg);
    *reinterpret_cast<void***>(vpe) = vtbl.data();
    g_patch = &patch;
    api.run(tpc);
    *reinterpret_cast<void***>(vpe) = orig_vtbl;
    g_patch = nullptr;
    std::vector<uint32_t> buf(api.stat_size(tpc), 0u);
    if (!buf.empty()) api.stat_read(tpc, buf.data(), uint32_t(buf.size()));
    api.destruct(tpc);
    if (raw != nullptr) *raw = buf;
    return buf.empty() ? 0u : buf[0];
}

// One TPC slice [first, first + count) along dim 0, the whole grid on the other dims.
inline uint64_t run_slice(const Api& api, Memory& mem, const std::vector<uint8_t>& text, const Launch& l,
                          uint32_t first, uint32_t count, std::vector<uint32_t>* raw) {
    std::array<int, 5> off{int(first), 0, 0, 0, 0};
    std::array<int, 5> size{int(count), int(l.grid[1]), int(l.grid[2]), int(l.grid[3]), int(l.grid[4])};
    return run_box(api, mem, text, l, off, size, raw);
}

// One index per TPC along dim 0 (the engine's 24-member launch); slices run one after another.
inline RunStats run_grid(const Api& api, Memory& mem, const std::vector<uint8_t>& text, const Launch& l, uint32_t tpcs) {
    RunStats st;
    mem.text = &text;
    mem.violations.clear();
    const uint32_t total = l.grid[0];
    const uint32_t active = tpcs < total ? tpcs : total;
    for (uint32_t i = 0; i < active; ++i) {
        const uint32_t first = total * i / active;
        const uint32_t count = total * (i + 1) / active - first;
        std::vector<uint32_t> raw;
        const uint64_t n = run_slice(api, mem, text, l, first, count, &raw);
        if (i == 0) st.first_raw = raw;
        st.sum_instr += n;
        if (n > st.max_instr) st.max_instr = n;
    }
    mem.text = nullptr;
    return st;
}

}  // namespace tsim
