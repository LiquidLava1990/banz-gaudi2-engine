// Core SHA-256 (sha256.hpp).
#include "banz/core/sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace banz::core {

namespace {

constexpr std::array<uint32_t, 64> kK = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

}  // namespace

Sha256::Sha256() noexcept
    : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

void Sha256::block(const uint8_t* p) noexcept {
    std::array<uint32_t, 64> w{};
    for (uint32_t i = 0u; i < 16u; ++i) {
        w[i] = (uint32_t(p[4u * i]) << 24u) | (uint32_t(p[4u * i + 1u]) << 16u) | (uint32_t(p[4u * i + 2u]) << 8u) |
               uint32_t(p[4u * i + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i]              = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    std::array<uint32_t, 8> v = h_;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t s1 = rotr(v[4], 6u) ^ rotr(v[4], 11u) ^ rotr(v[4], 25u);
        const uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + kK[i] + w[i];
        const uint32_t s0 = rotr(v[0], 2u) ^ rotr(v[0], 13u) ^ rotr(v[0], 22u);
        const uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        v                 = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (uint32_t i = 0u; i < 8u; ++i) h_[i] += v[i];
}

void Sha256::update(const void* data, size_t size) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    total_ += size;
    while (size > 0u) {
        const size_t take = std::min(size, buf_.size() - fill_);
        std::memcpy(buf_.data() + fill_, p, take);
        fill_ += take, p += take, size -= take;
        if (fill_ == buf_.size()) {
            block(buf_.data());
            fill_ = 0u;
        }
    }
}

std::string Sha256::hex() noexcept {
    const uint64_t bits = total_ * 8u;
    const uint8_t  one  = 0x80u;
    update(&one, 1u);
    const uint8_t zero = 0u;
    while (fill_ != 56u) update(&zero, 1u);
    std::array<uint8_t, 8> len{};
    for (uint32_t i = 0u; i < 8u; ++i) len[i] = uint8_t(bits >> (56u - 8u * i));
    update(len.data(), len.size());
    std::string out(64u, '0');
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint8_t b = uint8_t(h_[i / 4u] >> (24u - 8u * (i % 4u)));
        out[2u * i]      = "0123456789abcdef"[b >> 4u];
        out[2u * i + 1u] = "0123456789abcdef"[b & 15u];
    }
    return out;
}

std::string sha256_hex(std::string_view data) {
    Sha256 s;
    s.update(data.data(), data.size());
    return s.hex();
}

bool sha256_file(const std::string& path, std::string& hex, std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        if (err != nullptr) *err = "cannot read " + path;
        return false;
    }
    Sha256               s;
    std::vector<uint8_t> chunk(1u << 20u);
    size_t               n = 0u;
    while ((n = std::fread(chunk.data(), 1u, chunk.size(), f)) > 0u) s.update(chunk.data(), n);
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) {
        if (err != nullptr) *err = "read error in " + path;
        return false;
    }
    hex = s.hex();
    return true;
}

}  // namespace banz::core
