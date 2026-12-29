// Core SHA-256 (FIPS 180-4): the firmware folder check of the engine front compares each file with its manifest line.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace banz::core {

class Sha256 {
public:
    Sha256() noexcept;
    void        update(const void* data, size_t size) noexcept;
    std::string hex() noexcept;  // ends the hash: lower case, 64 characters

private:
    void block(const uint8_t* p) noexcept;

    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t                  fill_  = 0u;
    uint64_t                total_ = 0u;
};

std::string sha256_hex(std::string_view data);

// The hash of a file's bytes into `hex`; false with the reason when it cannot be read.
bool sha256_file(const std::string& path, std::string& hex, std::string* err);

}  // namespace banz::core
