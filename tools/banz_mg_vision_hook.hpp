// SPDX-License-Identifier: Apache-2.0
// Pictures for the row decoder tools (banz_decoder_serve, banz_decoder_runner) behind BANZ_CORE_MG_VISION=1, off by
// default. Off: nothing here runs on a step, and a request line that carries a picture is refused by name.
//
//   switch_from_env      BANZ_CORE_MG_VISION: unset or "0" off, "1" on, any other value refused at start
//   VisionHook           the sidecar tower (tools/banz_mg_vision.hpp), the encoded rows of staged requests, the rows
//                        seated on each chat, and the layer -1 stream callback that writes them over the token
//                        embedding of a step's picture positions before layer 0 reads them
//   read_request_stage   the Inbox stage reader: refuses a picture while off, encodes it on the reader thread while on
//
// The stage file and the tower's geometry belong to banz_mg_vision.hpp (vit.cfg, manifest.tsv, weights.bf16 to BF16
// rows [N, lm_dim]); this file only moves rows, and lm_dim must equal the spec's hidden size. Contract of that header,
// in namespace banz::mg_vision (the names of banz_dsv41_vision.hpp):
//   class VisionTower   bool init(dir, std::string* err); Config config() const (.lm_dim);
//                       bool encode_stage_file(path, OverrideRows*, std::vector<int8_t>* types, std::string* err)
//   struct OverrideRows uint32_t n_tokens, lm_dim; const uint16_t* find(uint32_t position) const (nullptr on text)
//   bool stage_path_from_request(std::string_view line, std::string* path, std::string* err)
// A step with no picture row costs one relaxed atomic load; a process with the switch off never seats a chat.
//
// W46: the encoded rows of the last kMostStaged stages are kept by the SHA-256 of their stage file bytes, so a
// picture sent again is read and hashed but not encoded again. No lock of the hook is held while a stage is read,
// hashed or encoded: seats, steps and other readers go on meanwhile (the cache lock covers only its map).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if __has_include("banz_mg_vision.hpp")
#include "banz_mg_vision.hpp"
#define BANZ_MG_VISION_TOWER 1
#else
#define BANZ_MG_VISION_TOWER 0
#endif

namespace banz::mg_vision_hook {

#if BANZ_MG_VISION_TOWER
using Tower = ::banz::mg_vision::VisionTower;
using Rows  = ::banz::mg_vision::OverrideRows;
inline bool stage_path(std::string_view line, std::string* path, std::string* err) {
    return ::banz::mg_vision::stage_path_from_request(line, path, err);
}
inline bool read_stage_bytes(const std::string& path, std::vector<uint8_t>* bytes, std::string* err) {
    return ::banz::mg_vision::read_stage_bytes(path, bytes, err);
}
// The cache key of a stage: the SHA-256 of its bytes, lowercase hex.
inline std::string stage_digest(std::span<const uint8_t> bytes) { return ::mg_vision::detail::sha256(bytes); }
#else
// Built without tools/banz_mg_vision.hpp: the same names, and a tower that refuses to load.
inline constexpr const char* kNoTower =
    "this binary was built without tools/banz_mg_vision.hpp; put it beside the runner sources and rebuild";
struct Rows {
    uint32_t        n_tokens = 0u, lm_dim = 0u;
    const uint16_t* find(uint32_t) const { return nullptr; }
};
struct Tower {
    struct Config {
        uint32_t lm_dim = 0u;
    };
    bool   init(const std::string&, std::string* err) { return (*err = kNoTower, false); }
    Config config() const { return {}; }
    bool   encode_stage_file(const std::string&, Rows*, std::vector<int8_t>*, std::string* err) {
        return (*err = kNoTower, false);
    }
};
inline bool stage_path(std::string_view, std::string* path, std::string* err) {
    path->clear();
    return (*err = kNoTower, false);
}
inline bool read_stage_bytes(const std::string&, std::vector<uint8_t>* bytes, std::string* err) {
    bytes->clear();
    return (*err = kNoTower, false);
}
inline std::string stage_digest(std::span<const uint8_t>) { return {}; }  // empty: never cached
#endif

using PutFn      = std::function<bool(uint64_t va, const void* host, uint64_t bytes, std::string* err)>;
using StreamFn   = std::function<bool(int32_t layer, uint64_t va, uint64_t bytes, std::string* err)>;
using SeatFn     = std::function<bool(int32_t slot, const std::string& stage_path, std::string* err)>;
template <class Watch>
using MakeWatch = std::function<Watch(const PutFn& put)>;

inline constexpr size_t kMostStaged = 64u;  // encoded pictures waiting for their chat; the oldest go first

enum class Switch { kOff, kOn };

inline bool fail(std::string* err, const std::string& what) {
    if (err != nullptr) *err = what;
    return false;
}

inline bool switch_from_env(Switch* out, std::string* err) {
    const char*       raw = std::getenv("BANZ_CORE_MG_VISION");
    const std::string v   = raw != nullptr ? raw : "";
    if (v.empty() || v == "0") return (*out = Switch::kOff, true);
    if (v == "1") return (*out = Switch::kOn, true);
    return fail(err, "BANZ_CORE_MG_VISION=" + v + ": use 0 (off, the default) or 1 (pictures on)");
}

// The spec's hidden size where its type names one, else 0 (the stream check at layer -1 still holds the rows).
template <class Spec>
uint32_t spec_hidden(const Spec& spec) {
    if constexpr (requires { spec.hidden_size; }) {
        return static_cast<uint32_t>(spec.hidden_size);
    } else {
        return 0u;
    }
}

// True when `line` has a "vision_stage" key: an unescaped quoted name followed by a colon. Only read while off, so a
// picture is refused instead of read as its placeholder tokens.
inline bool names_picture(std::string_view line) {
    constexpr std::string_view key = "\"vision_stage\"";
    for (size_t at = line.find(key); at != std::string_view::npos; at = line.find(key, at + 1u)) {
        if (at > 0u && line[at - 1u] == '\\') continue;
        size_t next = at + key.size();
        while (next < line.size() && (line[next] == ' ' || line[next] == '\t')) ++next;
        if (next < line.size() && line[next] == ':') return true;
    }
    return false;
}

// Stream rows [at, at + count) of a step take `count` BF16 rows from `src`.
struct Write {
    uint32_t        at = 0u, count = 0u;
    const uint16_t* src = nullptr;
};

inline void add_write(std::vector<Write>& writes, uint32_t at, const uint16_t* src, uint32_t lm_dim) {
    if (!writes.empty()) {
        Write& last = writes.back();
        if (last.at + last.count == at && last.src + size_t(last.count) * lm_dim == src) return void(++last.count);
    }
    writes.push_back({at, 1u, src});
}

// Writes the picture rows over the step's embedding stream {rows, lm_dim} BF16 at `va`.
inline bool splice(const std::vector<Write>& writes, uint32_t lm_dim, const PutFn& put, uint64_t va, uint64_t bytes,
                   std::string* err) {
    const uint64_t row_bytes = uint64_t(lm_dim) * 2u;
    uint64_t       need      = 0u;
    for (const Write& w : writes) need = std::max<uint64_t>(need, (uint64_t(w.at) + w.count) * row_bytes);
    if (bytes % row_bytes != 0u || need > bytes) {
        return fail(err, "picture splice: the embedding stream holds " + std::to_string(bytes) + " bytes, rows of " +
                             std::to_string(lm_dim) + " BF16 values need " + std::to_string(need) +
                             " (is the sidecar's lm_dim the model's hidden size?)");
    }
    for (const Write& w : writes) {
        std::string why;
        if (!put(va + uint64_t(w.at) * row_bytes, w.src, uint64_t(w.count) * row_bytes, &why)) {
            return fail(err, "picture splice: writing " + std::to_string(w.count) + " rows at stream row " +
                                 std::to_string(w.at) + ": " + why);
        }
    }
    return true;
}

// `first`, then `then` when there is one: a splice before a dump of the same stream.
inline StreamFn before(StreamFn first, StreamFn then) {
    if (!then) return first;
    return [first = std::move(first), then = std::move(then)](int32_t layer, uint64_t va, uint64_t bytes, std::string* e) {
        return first(layer, va, bytes, e) && then(layer, va, bytes, e);
    };
}

// The newest `capacity` values by key (a stage digest); a hit becomes the newest. One lock, held only for the map.
template <class Value>
class DigestLru {
public:
    explicit DigestLru(size_t capacity) : capacity_(capacity) {}

    // The value of `key`, empty when it is not kept (or the key is empty).
    Value find(const std::string& key) {
        if (key.empty()) return {};
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = index_.find(key);
        if (it == index_.end()) return {};
        order_.splice(order_.begin(), order_, it->second);
        return it->second->second;
    }

    void put(const std::string& key, Value value) {
        if (key.empty() || capacity_ == 0u) return;
        const std::lock_guard<std::mutex> lock(mu_);
        if (const auto it = index_.find(key); it != index_.end()) {
            it->second->second = std::move(value);
            order_.splice(order_.begin(), order_, it->second);
            return;
        }
        order_.emplace_front(key, std::move(value));
        index_.emplace(key, order_.begin());
        while (order_.size() > capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
    }

    size_t size() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return order_.size();
    }

private:
    using Entries = std::list<std::pair<std::string, Value>>;
    const size_t                                            capacity_;
    mutable std::mutex                                      mu_;
    Entries                                                 order_;  // newest first
    std::unordered_map<std::string, typename Entries::iterator> index_;
};

// Encodes stage bytes with the tower's bytes entry when it has one, else from the path (read a second time).
template <class TowerT, class RowsT>
bool encode_with(TowerT& tower, std::span<const uint8_t> bytes, const std::string& path, RowsT* rows, std::string* why) {
    std::vector<int8_t> types;
    if constexpr (requires { tower.encode_stage_bytes(bytes, path, rows, &types, why); }) {
        return tower.encode_stage_bytes(bytes, path, rows, &types, why);
    } else {
        return tower.encode_stage_file(path, rows, &types, why);
    }
}

// The hook over any tower of the contract above; VisionHook is the one over this build's tower.
template <class TowerT, class RowsT>
class BasicVisionHook {
public:
    // Off: nothing loads. On without a folder: every picture is refused. On with one: the tower loads or start fails.
    bool start(const std::string& vision_dir, uint32_t hidden, std::string* err);
    bool on() const noexcept { return tower_ != nullptr; }
    // Whether pictures can reach a step (the runner splices itself; the serve needs the core's carriers).
    void carry(bool carried);
    // The Inbox stage reader of one request line (read_request_stage).
    bool read_stage(std::string_view line, std::string* path, std::string* err);
    // Encodes a stage file now (or finds its bytes in the cache) and keeps its rows for seat(); *n_tokens gets the
    // prompt length it covers.
    bool stage_file(const std::string& path, uint32_t* n_tokens, std::string* err);
    // The chat in `slot` reads the pictures of `path` from now on; an empty path ends its pictures.
    bool seat(int32_t slot, const std::string& path, std::string* err);
    // Fast check: whether any row in `rows` is a picture position of a currently seated chat.
    template <class Row>
    bool has_picture_rows(std::span<const Row> rows) const;
    // Splices picture rows using the actual laid-out/padded row slice run on the card.
    template <class Row>
    bool splice_step_rows(int32_t layer, uint64_t va, uint64_t bytes, std::span<const Row> laid_rows,
                          const PutFn& put, std::string* err) const;
    // Stages answered from the cache of encoded pictures, and the pictures it holds now.
    uint64_t cache_hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    size_t   cached() const { return cache_.size(); }

private:
    using Held = std::shared_ptr<const RowsT>;
    bool encode(const std::string& path, Held* out, std::string* err);
    void keep(const std::string& path, Held rows);

    std::unique_ptr<TowerT>                  tower_;
    uint32_t                                 lm_dim_  = 0u;
    bool                                     carried_ = false;
    std::string                              off_why_ = "this runner was started without BANZ_CORE_MG_VISION=1";
    mutable std::mutex                       mu_;
    std::deque<std::pair<std::string, Held>> staged_;
    std::map<int32_t, Held>                  seats_;
    std::atomic<size_t>                      seated_{0u};
    DigestLru<Held>                          cache_{kMostStaged};
    std::atomic<uint64_t>                    hits_{0u};
};

// A named class rather than an alias, so a forward declaration of VisionHook keeps compiling.
class VisionHook : public BasicVisionHook<Tower, Rows> {};

template <class TowerT, class RowsT>
inline bool BasicVisionHook<TowerT, RowsT>::start(const std::string& vision_dir, uint32_t hidden, std::string* err) {
    Switch sw = Switch::kOff;
    if (!switch_from_env(&sw, err)) return false;
    if (sw == Switch::kOff) {
        if (!vision_dir.empty()) std::fprintf(stderr, "[INFO] --vision-dir %s read; BANZ_CORE_MG_VISION=1 turns pictures on\n", vision_dir.c_str());
        return true;
    }
    if (vision_dir.empty()) {
        off_why_ = "BANZ_CORE_MG_VISION=1 but the runner was started without --vision-dir";
        std::fprintf(stderr, "[WARN] %s: every picture is refused\n", off_why_.c_str());
        return true;
    }
    auto        tower = std::make_unique<TowerT>();
    std::string why;
    if (!tower->init(vision_dir, &why)) return fail(err, "vision sidecar " + vision_dir + ": " + why);
    const uint32_t lm = tower->config().lm_dim;
    if (lm == 0u || (hidden != 0u && lm != hidden)) {
        return fail(err, "vision sidecar " + vision_dir + " makes rows of " + std::to_string(lm) +
                             " values, the spec's hidden size is " + std::to_string(hidden));
    }
    tower_  = std::move(tower);
    lm_dim_ = lm;
    std::fprintf(stderr, "[INFO] pictures: sidecar %s ready, rows of %u values\n", vision_dir.c_str(), lm);
    return true;
}

template <class TowerT, class RowsT>
inline void BasicVisionHook<TowerT, RowsT>::carry(bool carried) {
    carried_ = carried;
    if (!on()) return;
    if (carried) std::fprintf(stderr, "[INFO] pictures: their rows replace the token embedding before layer 0\n");
    else std::fprintf(stderr, "[WARN] pictures: the core has no carriers for them (seat hook, watched crew step); every picture is refused\n");
}

template <class TowerT, class RowsT>
inline bool BasicVisionHook<TowerT, RowsT>::read_stage(std::string_view line, std::string* path, std::string* err) {
    path->clear();
    if (!on()) return !names_picture(line) || fail(err, "picture refused: " + off_why_);
    if (!stage_path(line, path, err)) return false;
    if (path->empty()) return true;
    if (!carried_) {
        return fail(err, "picture refused: this core cannot carry picture rows to its steps yet (see the "
                         "w42 vision README, core carriers)");
    }
    Held rows;
    if (!encode(*path, &rows, err)) return false;
    keep(*path, std::move(rows));
    return true;
}

template <class TowerT, class RowsT>
inline bool BasicVisionHook<TowerT, RowsT>::stage_file(const std::string& path, uint32_t* n_tokens, std::string* err) {
    if (!on()) return fail(err, "--vision-stage needs BANZ_CORE_MG_VISION=1 and --vision-dir");
    Held rows;
    if (!encode(path, &rows, err)) return false;
    *n_tokens = rows->n_tokens;
    keep(path, std::move(rows));
    return true;
}

// Runs without the hook's lock: the read, the SHA-256 and the tower take as long as they take while seats and steps
// go on. Two readers of the same new picture may both encode it; the later one replaces the cached rows, both right.
template <class TowerT, class RowsT>
inline bool BasicVisionHook<TowerT, RowsT>::encode(const std::string& path, Held* out, std::string* err) {
    std::vector<uint8_t> bytes;
    std::string          why;
    if (!read_stage_bytes(path, &bytes, &why)) return fail(err, "picture refused: " + why);
    const std::string key = stage_digest(bytes);
    if (Held hit = cache_.find(key)) {
        hits_.fetch_add(1u, std::memory_order_relaxed);
        std::fprintf(stderr, "[INFO] pictures: stage %s has the bytes of an encoded picture (sha256 %.12s), not encoded again\n",
                     path.c_str(), key.c_str());
        *out = std::move(hit);
        return true;
    }
    auto rows = std::make_shared<RowsT>();
    if (!encode_with(*tower_, std::span<const uint8_t>(bytes), path, rows.get(), &why)) return fail(err, "picture refused: " + why);
    if (rows->lm_dim != lm_dim_) {
        return fail(err, "picture refused: stage " + path + " gave rows of " + std::to_string(rows->lm_dim) +
                             " values, want " + std::to_string(lm_dim_));
    }
    cache_.put(key, rows);
    *out = std::move(rows);
    return true;
}

template <class TowerT, class RowsT>
inline void BasicVisionHook<TowerT, RowsT>::keep(const std::string& path, Held rows) {
    const std::lock_guard<std::mutex> lock(mu_);
    std::erase_if(staged_, [&path](const auto& entry) { return entry.first == path; });
    staged_.emplace_back(path, std::move(rows));
    while (staged_.size() > kMostStaged) {
        std::fprintf(stderr, "[WARN] pictures: %s was never seated, dropped\n", staged_.front().first.c_str());
        staged_.pop_front();
    }
}

template <class TowerT, class RowsT>
inline bool BasicVisionHook<TowerT, RowsT>::seat(int32_t slot, const std::string& path, std::string* err) {
    const std::lock_guard<std::mutex> lock(mu_);
    seats_.erase(slot);
    if (!path.empty()) {
        const auto it = std::find_if(staged_.begin(), staged_.end(), [&path](const auto& e) { return e.first == path; });
        if (it == staged_.end()) {
            seated_.store(seats_.size(), std::memory_order_relaxed);
            return fail(err, "picture refused: chat " + std::to_string(slot) + " names stage " + path +
                                 ", which was never read or was dropped");
        }
        seats_[slot] = std::move(it->second);
        staged_.erase(it);
    }
    seated_.store(seats_.size(), std::memory_order_relaxed);
    return true;
}

template <class TowerT, class RowsT>
template <class Row>
bool BasicVisionHook<TowerT, RowsT>::has_picture_rows(std::span<const Row> rows) const {
    if (seated_.load(std::memory_order_relaxed) == 0u) return false;
    const std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0u; i < rows.size(); ++i) {
        [[maybe_unused]] const auto& [token, position, slot] = rows[i];
        const auto seat = seats_.find(static_cast<int32_t>(slot));
        if (seat == seats_.end() || position < 0) continue;
        if (seat->second->find(static_cast<uint32_t>(position)) != nullptr) return true;
    }
    return false;
}

template <class TowerT, class RowsT>
template <class Row>
bool BasicVisionHook<TowerT, RowsT>::splice_step_rows(int32_t layer, uint64_t va, uint64_t bytes,
                                                      std::span<const Row> laid_rows, const PutFn& put,
                                                      std::string* err) const {
    if (layer != -1) return true;
    if (seated_.load(std::memory_order_relaxed) == 0u) return true;
    std::vector<Write> writes;
    std::vector<Held>  held;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0u; i < laid_rows.size(); ++i) {
            [[maybe_unused]] const auto& [token, position, slot] = laid_rows[i];
            const auto seat = seats_.find(static_cast<int32_t>(slot));
            if (seat == seats_.end() || position < 0) continue;
            const uint16_t* src = seat->second->find(static_cast<uint32_t>(position));
            if (src == nullptr) continue;
            add_write(writes, static_cast<uint32_t>(i), src, lm_dim_);
            if (held.empty() || held.back() != seat->second) held.push_back(seat->second);
        }
    }
    if (writes.empty()) return true;
    return splice(writes, lm_dim_, put, va, bytes, err);
}

// The one hook of a process, and the captureless reader the core Inbox takes.
inline VisionHook& process_hook() {
    static VisionHook hook;
    return hook;
}

inline bool read_request_stage(std::string_view line, std::string* path, std::string* err) {
    return process_hook().read_stage(line, path, err);
}

}  // namespace banz::mg_vision_hook
