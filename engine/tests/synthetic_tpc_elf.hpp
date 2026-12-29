// A minimal valid ELF64 relocatable `.o` for CPU-only kernel load tests (shared by the step executor and TPC variant
// tests): `.text` holds the given payload, `.tpc_metadata` version 0x14 with specialFunctionUsed = small_vlm.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace banz_test {

inline std::vector<uint8_t> make_synthetic_tpc_elf64(const std::vector<uint8_t>& text_payload,
                                                     bool small_vlm) {
    #pragma pack(push, 1)
    struct Ehdr64 {
        uint8_t  e_ident[16];
        uint16_t e_type;
        uint16_t e_machine;
        uint32_t e_version;
        uint64_t e_entry;
        uint64_t e_phoff;
        uint64_t e_shoff;
        uint32_t e_flags;
        uint16_t e_ehsize;
        uint16_t e_phentsize;
        uint16_t e_phnum;
        uint16_t e_shentsize;
        uint16_t e_shnum;
        uint16_t e_shstrndx;
    };
    struct Shdr64 {
        uint32_t sh_name;
        uint32_t sh_type;
        uint64_t sh_flags;
        uint64_t sh_addr;
        uint64_t sh_offset;
        uint64_t sh_size;
        uint32_t sh_link;
        uint32_t sh_info;
        uint64_t sh_addralign;
        uint64_t sh_entsize;
    };
    #pragma pack(pop)

    const char shstr[] = "\0.shstrtab\0.text\0.tpc_metadata\0";
    const uint32_t off_shstr_name = 1u;
    const uint32_t off_text_name  = 11u;
    const uint32_t off_meta_name  = 17u;
    const size_t shstr_sz = sizeof(shstr);

    uint8_t meta[8] = {0x14u, 0x00u, 0x00u, 0x00u, static_cast<uint8_t>(small_vlm ? 1u : 0u), 0u, 0u, 0u};

    const uint64_t text_off  = sizeof(Ehdr64);
    const uint64_t meta_off  = text_off + text_payload.size();
    const uint64_t shstr_off = meta_off + sizeof(meta);
    const uint64_t shdr_off  = shstr_off + shstr_sz;

    std::vector<uint8_t> out(static_cast<size_t>(shdr_off + 4u * sizeof(Shdr64)), 0u);
    Ehdr64 eh{};
    eh.e_ident[0] = 0x7Fu;
    eh.e_ident[1] = 'E';
    eh.e_ident[2] = 'L';
    eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2u; // ELF64
    eh.e_ident[5] = 1u; // little-endian
    eh.e_ident[6] = 1u;
    eh.e_type     = 1u; // ET_REL
    eh.e_machine  = 0x101u;
    eh.e_version  = 1u;
    eh.e_shoff    = shdr_off;
    eh.e_ehsize   = sizeof(Ehdr64);
    eh.e_shentsize = sizeof(Shdr64);
    eh.e_shnum    = 4u;
    eh.e_shstrndx = 3u;
    std::memcpy(out.data(), &eh, sizeof(eh));
    std::memcpy(out.data() + text_off, text_payload.data(), text_payload.size());
    std::memcpy(out.data() + meta_off, meta, sizeof(meta));
    std::memcpy(out.data() + shstr_off, shstr, shstr_sz);

    Shdr64 sh[4]{};
    sh[1].sh_name   = off_text_name;
    sh[1].sh_type   = 1u;
    sh[1].sh_offset = text_off;
    sh[1].sh_size   = text_payload.size();
    sh[2].sh_name   = off_meta_name;
    sh[2].sh_type   = 1u;
    sh[2].sh_offset = meta_off;
    sh[2].sh_size   = sizeof(meta);
    sh[3].sh_name   = off_shstr_name;
    sh[3].sh_type   = 3u;
    sh[3].sh_offset = shstr_off;
    sh[3].sh_size   = shstr_sz;
    std::memcpy(out.data() + shdr_off, sh, sizeof(sh));
    return out;
}

} // namespace banz_test
