#pragma once
// Saves the index projection of a prompt (4 query heads and 1 key head of 128 values per token) as the model produced it, so
// that a host script can compute which key groups every row of a prompt piece may read. Debug only, off by default:
//   BANZ_QSA_PICK_DUMP=<existing folder>       saves the keys of every token, in the prompts of one chat at a time
//   BANZ_QSA_PICK_DUMP_ROWS_AT=<token>,...     also saves all rows of the pieces that hold these tokens
// Writing steps are saved too: steps.bin holds, per step, {pos, rows, table width, picked} and for each of the 10 layers the
// rows' projections and pick tables.
// Files per layer: qs<n>_keys.bf16, qs<n>_rows_<start>.bf16, qs<n>_norms.bf16; pieces.txt lists "layer start rows".
// The vectors come from the text of the chat: use it with test prompts only.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::qwen4 {

class QsaPickDump {
public:
    static constexpr uint32_t kHeadDim = 128u;
    static constexpr uint32_t kKeyAt   = 4u * kHeadDim;
    static constexpr uint32_t kWidth   = 5u * kHeadDim;

    static constexpr uint32_t kLayers = 10u, kStepRows = 32u, kStepTableWidth = 2112u;
    static constexpr uint64_t kStepTableAt = uint64_t(kStepRows) * kWidth * 2u;
    static constexpr uint64_t kStepLayerBytes = kStepTableAt + uint64_t(kStepRows) * kStepTableWidth * 4u;

    QsaPickDump(std::string folder, const std::string& rows_at) : folder_(std::move(folder)) {
        const char* at = rows_at.c_str();
        char*       end = nullptr;
        for (unsigned long v = std::strtoul(at, &end, 10); end != at; v = std::strtoul(at, &end, 10)) {
            rows_at_.push_back(static_cast<uint32_t>(v));
            at = *end == ',' ? end + 1 : end;
        }
    }
    static QsaPickDump from_env() { return QsaPickDump(env("BANZ_QSA_PICK_DUMP"), env("BANZ_QSA_PICK_DUMP_ROWS_AT")); }

    bool on() const noexcept { return !folder_.empty(); }
    bool wants(uint32_t rows) const noexcept { return on() && rows > 1u; }

    void stop(const char* why) {
        std::fprintf(stderr, "[QSA-PICK-DUMP] stopped, the files in %s are not complete: %s\n", folder_.c_str(), why);
        folder_.clear();
    }

    // `qk`: rows x kWidth values. False, logged and switched off after the first file error.
    bool write(uint32_t layer, uint32_t pos0, uint32_t rows, const uint16_t* qk, const uint16_t* q_norm, const uint16_t* k_norm) {
        const std::string base = folder_ + "/qs" + std::to_string(layer);
        std::vector<uint16_t> keys(size_t(rows) * kHeadDim);
        for (size_t r = 0; r < rows; ++r) std::copy_n(qk + r * kWidth + kKeyAt, kHeadDim, keys.data() + r * kHeadDim);
        std::vector<uint16_t> norms(q_norm, q_norm + kHeadDim);
        norms.insert(norms.end(), k_norm, k_norm + kHeadDim);
        const std::string line = std::to_string(layer) + " " + std::to_string(pos0) + " " + std::to_string(rows) + "\n";
        const bool ok = put(base + "_keys.bf16", 0, off_t(pos0) * kHeadDim * 2, keys.data(), keys.size() * 2u) &&
                        put(base + "_norms.bf16", O_TRUNC, 0, norms.data(), norms.size() * 2u) &&
                        (!keeps_rows(pos0, rows) || put(base + "_rows_" + std::to_string(pos0) + ".bf16", O_TRUNC, 0, qk,
                                                        size_t(rows) * kWidth * 2u)) &&
                        put(folder_ + "/pieces.txt", O_APPEND, 0, line.data(), line.size());
        if (!ok) stop(std::strerror(errno));
        return ok;
    }

    // One writing step: `layers` holds kLayers blocks of rows x kWidth BF16 values, then rows x width table entries.
    bool write_step(uint32_t pos, uint32_t rows, uint32_t width, bool picked, const std::vector<uint8_t>& layers) {
        const uint32_t head[4] = {pos, rows, width, picked ? 1u : 0u};
        const bool ok = put(folder_ + "/steps.bin", O_APPEND, 0, head, sizeof(head)) &&
                        put(folder_ + "/steps.bin", O_APPEND, 0, layers.data(), layers.size());
        if (!ok) stop(std::strerror(errno));
        return ok;
    }

private:
    static std::string env(const char* name) {
        const char* v = std::getenv(name);
        return v ? v : "";
    }
    bool keeps_rows(uint32_t pos0, uint32_t rows) const noexcept {
        return std::any_of(rows_at_.begin(), rows_at_.end(), [&](uint32_t t) { return t >= pos0 && t - pos0 < rows; });
    }
    static bool put(const std::string& path, int flags, off_t at, const void* data, size_t bytes) {
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | flags, 0644);
        if (fd < 0) return false;
        const char* p = static_cast<const char*>(data);
        bool ok = true;
        while (ok && bytes > 0u) {
            const ssize_t n = ::pwrite(fd, p, bytes, at);
            ok = n > 0;
            if (ok) { p += n; at += n; bytes -= size_t(n); }
        }
        return (::close(fd) == 0) && ok;
    }

    std::string           folder_;
    std::vector<uint32_t> rows_at_;
};

}  // namespace banz::qwen4
