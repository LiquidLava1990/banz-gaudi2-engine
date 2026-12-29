// Pack ranges read ahead of the copy (read_window.hpp).
#include "read_window.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>

namespace banz::load {
namespace {

constexpr uint64_t kPage = core::FileReads::kAlign;
constexpr uint64_t kJoin = 64u << 10; // ranges closer than this are one read

} // namespace

void ReadWindow::Free::operator()(uint8_t* p) const noexcept { std::free(p); }

bool ReadWindow::start(Range& r, std::string* err) {
    const int id = reads_.open(paths_[r.file], err);
    if (id < 0) return false;
    std::error_code ec;
    const uint64_t  size = std::filesystem::file_size(paths_[r.file], ec);
    const uint64_t  lo = r.offset / kPage * kPage, hi = std::min<uint64_t>(size, (r.offset + r.bytes + kPage - 1u) / kPage * kPage);
    if (ec || hi <= lo || reads_.mostly_resident(id, lo, hi - lo)) return true; // the mapped file serves it
    const uint64_t cap = (hi - lo + kPage - 1u) / kPage * kPage;
    r.data.reset(static_cast<uint8_t*>(std::aligned_alloc(kPage, cap)));
    if (!r.data) {
        if (err != nullptr) *err = "no host memory for a read of " + std::to_string(cap) + " bytes";
        return false;
    }
    r.offset = lo;
    r.bytes  = hi - lo;
    r.ticket = reads_.post(id, lo, hi - lo, r.data.get(), cap);
    return true;
}

bool ReadWindow::post(std::vector<Source> ranges, std::string* err) {
    std::sort(ranges.begin(), ranges.end(), [](const Source& a, const Source& b) {
        return a.file != b.file ? a.file < b.file : a.offset < b.offset;
    });
    Chunk chunk;
    for (const Source& s : ranges) {
        Range* last = chunk.empty() ? nullptr : &chunk.back();
        if (last != nullptr && last->file == s.file && s.offset <= last->offset + last->bytes + kJoin) {
            last->bytes = std::max(last->bytes, s.offset + s.bytes - last->offset);
            continue;
        }
        chunk.emplace_back();
        chunk.back().file   = s.file;
        chunk.back().offset = s.offset;
        chunk.back().bytes  = s.bytes;
    }
    ahead_.push_back(std::move(chunk)); // held first: a failed start leaves the reads before it their buffers
    for (Range& r : ahead_.back()) {
        if (!start(r, err)) return false;
    }
    return true;
}

bool ReadWindow::take(std::string* err) {
    now_ = std::move(ahead_.front());
    ahead_.pop_front();
    bool ok = true;
    for (const Range& r : now_) ok = (r.ticket == 0u || reads_.wait(r.ticket, ok ? err : nullptr)) && ok;
    return ok;
}

const uint8_t* ReadWindow::at(uint32_t file, uint64_t offset, uint64_t bytes) const noexcept {
    auto it = std::upper_bound(now_.begin(), now_.end(), offset, [&](uint64_t off, const Range& r) {
        return file != r.file ? file < r.file : off < r.offset;
    });
    if (it != now_.begin()) {
        --it;
        const bool inside = it->file == file && offset >= it->offset && offset + bytes <= it->offset + it->bytes;
        if (inside && it->data) return it->data.get() + (offset - it->offset);
    }
    return files_.at(file, offset, bytes);
}

} // namespace banz::load
