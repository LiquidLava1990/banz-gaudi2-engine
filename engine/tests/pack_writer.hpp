// Synthetic .bnzw v2 packs for CPU tests: PackTensor rows written as a 64 B header, the 8 B extension (TOC CRC32), a
// JSON TOC and 256 B aligned tensor data. Shared by the weight upload and the card image plan tests.
#pragma once

#include "banz/bnzw_loader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace banz::testing {

struct PackTensor {
    std::string          name, dtype;
    std::vector<int64_t> shape, global;
    std::vector<uint8_t> data;
    std::string          mode    = "rep";
    int                  axis    = -1;
    int                  index   = -1; // shard_index; -1 leaves it out of the TOC
    bool                 bad_crc = false;
};

struct PackInfo {
    uint32_t toc_crc    = 0u;
    uint64_t data_bytes = 0u;
    uint64_t file_bytes = 0u;
    uint32_t count      = 0u;
};

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

std::string dims(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
}

std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return buf;
}

std::string toc_entry(const PackTensor& t, uint64_t off) {
    const uint32_t crc = ge::bnzw_crc32_update(0u, t.data.data(), t.data.size()) ^ (t.bad_crc ? 1u : 0u);
    return "{\"name\":\"" + t.name + "\",\"dtype\":\"" + t.dtype + "\",\"shape\":" + dims(t.shape) +
           ",\"global_shape\":" + dims(t.global.empty() ? t.shape : t.global) + ",\"offset\":" + std::to_string(off) +
           ",\"nbytes\":" + std::to_string(t.data.size()) + ",\"shard_mode\":\"" + t.mode +
           "\",\"shard_axis\":" + std::to_string(t.axis) +
           (t.index >= 0 ? ",\"shard_index\":" + std::to_string(t.index) : std::string()) +
           ",\"crc32\":\"" + hex32(crc) + "\"}";
}

std::string toc_json(const std::vector<PackTensor>& ts, const std::vector<uint64_t>& offs, uint32_t rank,
                     uint32_t world, bool ep) {
    std::string j = "{\"format\":\"bnzw\",\"version\":2,\"model_id\":\"b8-test\",\"rank\":" + std::to_string(rank) +
                    ",\"world_size\":" + std::to_string(world) + ",\"ep\":" + (ep ? "true" : "false") +
                    ",\"align_bytes\":256,\"tensors\":[";
    for (size_t i = 0; i < ts.size(); ++i) j += (i ? "," : "") + toc_entry(ts[i], offs[i]);
    return j + "]}";
}

ge::BnzwHeader pack_header(uint32_t rank, uint32_t world, size_t count, size_t toc_len, uint64_t end) {
    ge::BnzwHeader h{};
    std::memcpy(h.magic, ge::kBnzwMagic, 8);
    h.version      = 2u;
    h.rank         = rank;
    h.world_size   = world;
    h.align_bytes  = 256u;
    h.tensor_count = static_cast<uint32_t>(count);
    h.toc_offset   = 72u;
    h.toc_len      = toc_len;
    h.data_offset  = align_up(72u + toc_len, 256u);
    h.data_bytes   = align_up(end, 256u);
    return h;
}

// v2 pack: 64 B header, 8 B extension (TOC CRC32), JSON TOC, 256 B aligned tensor data.
PackInfo write_pack(const std::string& path, const std::vector<PackTensor>& ts, uint32_t rank = 0u,
                    uint32_t world = 1u, bool ep = false) {
    std::vector<uint64_t> offs;
    uint64_t              end = 0u;
    for (const auto& t : ts) {
        offs.push_back(align_up(end, 256u));
        end = offs.back() + t.data.size();
    }
    const std::string         toc = toc_json(ts, offs, rank, world, ep);
    const ge::BnzwHeader      h   = pack_header(rank, world, ts.size(), toc.size(), end);
    const ge::BnzwHeaderV2Ext ext{ge::bnzw_crc32_update(0u, reinterpret_cast<const uint8_t*>(toc.data()), toc.size()), 0u};
    std::vector<uint8_t> file(h.data_offset + h.data_bytes, 0u);
    std::memcpy(file.data(), &h, sizeof(h));
    std::memcpy(file.data() + 64, &ext, sizeof(ext));
    std::memcpy(file.data() + 72, toc.data(), toc.size());
    for (size_t i = 0; i < ts.size(); ++i) std::memcpy(file.data() + h.data_offset + offs[i], ts[i].data.data(), ts[i].data.size());
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return {ext.toc_crc32, h.data_bytes, file.size(), h.tensor_count};
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
    std::mt19937         rng(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(rng());
    return v;
}

PackTensor tensor(const std::string& name, const std::string& dt, std::vector<int64_t> shape, size_t bytes,
                  uint32_t seed) {
    PackTensor t;
    t.name  = name;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.data  = random_bytes(bytes, seed);
    return t;
}

}  // namespace banz::testing
