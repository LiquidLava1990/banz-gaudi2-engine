// SPDX-License-Identifier: Apache-2.0
// A recording stand in of Qwen4's TP cluster (Qwen4TpCluster in banz_qwen4_tp_runner.cpp) for host tests: the same
// names and arguments, no card. A chat's reply is a function of its first prompt token and its length, every row is
// checked against the seat's history, and rank 0 writes one line a call (the launches of a start in order).
#pragma once

#include "banz/core/scalar.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <streambuf>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <linux/sockios.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace fake_tp {

inline constexpr size_t  kVocab = banz_qwen4_p3::kQwen4VocabSize;
inline constexpr int32_t kEnd   = banz_qwen4_p3::kQwen4ImEndTokId;

struct Levers {
    std::string drafter_mode              = "dflash2";
    uint32_t    prefill_chunk             = 0u;
    bool        prefix_prefill_skip       = true;
    bool        dflash2_early_tap_overlap = true;
    bool        adaptive_spec_depth       = true;
    uint32_t    mtp_draft_k               = 2u;
    float       mtp_conf_threshold        = 0.5f;
    std::string effective_drafter_mode() const { return drafter_mode; }
    std::string to_json() const { return "{\"fake\":1}"; }
};

// The chat's reply after `len` tokens in all, `plen` of them its prompt: a run of 16 tokens that repeats, then the end
// token once `key % 50 + 30` tokens are sent.
inline int32_t reply(int32_t key, size_t len, size_t plen) {
    if (len - plen >= size_t(key % 50) + 30u) return kEnd;
    return 100 + int32_t((uint32_t(key) * 7u + uint32_t(len % 16u) * 11u) % 170u);
}

struct Saved {
    std::vector<int32_t> toks;
    bool                 ring = false;
};

struct Rank {
    static constexpr uint32_t kDf2BlockSize = 8u;
    struct { uint32_t rank = 0u; } geom;
    Levers   levers;
    uint32_t max_seq = 16384u, max_m = 2048u, max_spec_batch = 4u, max_batch = 4u, df2_max_pos = 16384u, cur_seq_pos = 0u;
    bool     df2_ready = true, has_mtp_weights = false, capture_prefill_taps = false;
    banz_qwen4_p3::SamplingParams active_sampling{};
    std::vector<std::string>*     log = nullptr;
    std::string                   step_why{};         // why the last step was refused
    uint32_t                      refuse_rows = 0u;  // the next step of so many rows is refused, once
    uint64_t                      bad = 0u;  // rows at a wrong place, a seat read before its reset, a ring out of step
    std::vector<int>              step_plans = std::vector<int>(6);
    struct {
        Rank* r = nullptr;
        void  clear_ecb_cache() { r->say("trim templates"); }
    } moe_mme_ctx;
    struct {
        Rank* r = nullptr;
        void  invalidate_slot(uint32_t s) { r->say("index off s" + std::to_string(s)); }
    } idx_arena;
    struct {
        std::map<std::string, Saved> saved;
        uint64_t                     next = 0u;
        uint64_t alloc_checkpoint_id(uint64_t) { return ++next; }
        size_t   evict_by_id(std::string_view id) { return saved.erase(std::string(id)); }
    } prefix_cache;

    explicit Rank(uint32_t rank, std::vector<std::string>* out) : log(rank == 0u ? out : nullptr) {
        geom.rank     = rank;
        moe_mme_ctx.r = idx_arena.r = this;
    }
    void say(const std::string& s) {
        if (log != nullptr) log->push_back(s);
    }

    bool evict_oldest_step_plan() {
        say("trim plan");
        step_plans.pop_back();
        return true;
    }
    uint64_t estimate_free_hbm_bytes() const { return 1ULL << 30; }
    bool     reset_mtp_slot_kv(uint32_t s) { return (say("mtp off s" + std::to_string(s)), true); }
    bool     reset_single_slot(uint32_t s, bool) {
        say("reset s" + std::to_string(s));
        hist_[s].clear();
        clean_[s] = true;
        if (s == 0u) cur_seq_pos = 0u;
        return true;
    }

    bool forward_prefill(const std::vector<int32_t>& toks, int32_t& next, std::vector<uint16_t>* full, void*, bool gather,
                         bool last, uint32_t s, uint32_t pos) {
        say("read s" + std::to_string(s) + " @" + std::to_string(pos) + " +" + std::to_string(toks.size()) +
            (last ? " last" : "") + (gather ? " row" : "") + (capture_prefill_taps ? " taps" : ""));
        bad += pos != hist_[s].size() || (pos == 0u && !clean_[s]) ? 1u : 0u;
        clean_[s] = false;
        taps_.clear();
        note_taps(s, pos, uint32_t(toks.size()), capture_prefill_taps);
        hist_[s].insert(hist_[s].end(), toks.begin(), toks.end());
        if (s == 0u) cur_seq_pos = uint32_t(hist_[s].size());
        if (!last) return true;
        plen_[s] = hist_[s].size();
        next     = reply_of(s);
        if (full != nullptr) *full = row_of(next);
        return true;
    }
    bool forward_decode_batch(const int32_t* in, uint32_t b, int32_t* out, bool row, const uint32_t* pos,
                              const uint32_t* seats) {
        step_why.clear();
        if (refuse_rows == b) {
            refuse_rows = 0u;
            return (step_why = "no room for a launch", false);
        }
        std::string line = "write";
        for (uint32_t i = 0u; i < b; ++i) {
            const uint32_t s = seats[i];
            line += " s" + std::to_string(s) + " @" + std::to_string(pos[i]);
            bad += pos[i] != hist_[s].size() ? 1u : 0u;
            hist_[s].push_back(in[i]);
            out[i] = reply_of(s);
        }
        row_ = out[0];
        say(line + (row ? " row" : ""));
        return true;
    }
    bool gather_row0_logits_to_rank0(std::vector<uint16_t>& own, float& scale, bool) {
        scale = 1.0f;
        own   = row_of(row_);
        return true;
    }

    bool df2_draft_block(uint32_t b, const int32_t* anchors, const int32_t* pos, int32_t* out, bool) {
        std::string line = "draft";
        for (uint32_t s = 0u; s < b; ++s) {
            line += " @" + std::to_string(pos[s]);
            bad += uint32_t(pos[s]) != hist_[s].size() ? 1u : 0u;
            const uint32_t right = uint32_t(pos[s]) % 8u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const int32_t t = j == 0u ? anchors[s] : reply(hist_[s][0], hist_[s].size() + j, plen_[s]);
                out[s * 8u + j] = j <= right ? t : 9;
            }
        }
        say(line);
        return true;
    }
    bool forward_verify_block(const int32_t* ids, uint32_t b, const uint32_t* pos, int32_t* out, bool taps, bool early,
                              uint32_t rows) {
        say("check " + std::to_string(b) + "x" + std::to_string(rows) + " @" + std::to_string(pos[0]) +
            (taps ? " taps" : "") + (early ? " reads" : ""));
        taps_.clear();  // one capture a call, all its seats
        for (uint32_t s = 0u; s < b; ++s) {
            bad += pos[s] != hist_[s].size() ? 1u : 0u;
            note_taps(s, pos[s], rows, taps);
            for (uint32_t r = 0u; r < rows; ++r) out[s * rows + r] = reply(hist_[s][0], pos[s] + r + 1u, plen_[s]);
        }
        (void)ids;
        return true;
    }
    bool df2_ingest_ctx(uint32_t n, const int32_t* pos, const int32_t* seq, bool one) {
        say("ring +" + std::to_string(n) + " @" + std::to_string(pos[0]));
        for (uint32_t i = 0u; i < n; ++i) {
            bad += taps_.count({one ? 0u : uint32_t(seq[i]), uint32_t(pos[i])}) == 0u ? 1u : 0u;
        }
        return true;
    }
    bool commit_verify_rollback(uint32_t b, uint32_t* pos, const uint32_t* kept, const int32_t* ids, uint32_t rows) {
        for (uint32_t s = 0u; s < b; ++s) {
            say("keep " + std::to_string(kept[s]) + "/" + std::to_string(rows) + " @" + std::to_string(pos[s]));
            hist_[s].insert(hist_[s].end(), ids + s * rows, ids + s * rows + kept[s]);
            pos[s] += kept[s];
        }
        return true;
    }

    bool load_native_mtp() const { return has_mtp_weights; }
    // Two drafts, the first right.
    bool native_mtp_propose(uint32_t, const int32_t* anchor, const uint32_t* pos, uint32_t k, float,
                            banz_qwen4_p3::RaggedVerifyBatch& rag, std::vector<int32_t>& ids, uint32_t& stride) {
        say("mtp @" + std::to_string(*pos));
        rag.seq_len = {1u + k};
        ids         = {*anchor, reply(hist_[0][0], hist_[0].size() + 1u, plen_[0])};
        ids.resize(1u + k, 9);
        stride = 1u + k;
        return true;
    }

    uint32_t probe_prefix_checkpoint_len(const std::vector<int32_t>& ids, bool ring, std::string_view) {
        const Saved* s = find(ids);
        return s == nullptr || (ring && !s->ring) ? 0u : uint32_t(s->toks.size());
    }
    bool restore_prefix_checkpoint_exact(const std::vector<int32_t>& ids, uint32_t n, bool ring, std::string_view) {
        say("restore " + std::to_string(n) + (ring ? " ring" : ""));
        hist_[0].assign(ids.begin(), ids.begin() + std::ptrdiff_t(n));
        cur_seq_pos = n;
        return true;
    }
    bool save_prefix_checkpoint(const std::vector<int32_t>& ids, bool ring, const std::string& id, uint64_t* bytes,
                                bool* spec, bool) {
        if (cur_seq_pos != ids.size()) return false;
        say("save " + std::to_string(ids.size()) + (ring ? " ring" : ""));
        prefix_cache.saved[id] = {ids, ring};
        *bytes                 = ids.size() * 4u;
        *spec                  = ring;
        return true;
    }

private:
    const Saved* find(const std::vector<int32_t>& ids) const {
        const Saved* best = nullptr;
        for (const auto& [id, s] : prefix_cache.saved) {
            const bool fits = s.toks.size() < ids.size() && std::equal(s.toks.begin(), s.toks.end(), ids.begin());
            if (fits && (best == nullptr || s.toks.size() > best->toks.size())) best = &s;
        }
        return best;
    }
    int32_t reply_of(uint32_t s) const { return reply(hist_[s][0], hist_[s].size(), plen_[s]); }
    // A row whose draw is `tok` at any temperature: every other token far below it.
    static std::vector<uint16_t> row_of(int32_t tok) {
        std::vector<uint16_t> r(kVocab, 0xC348u);  // -200
        r[size_t(tok)] = 0x4348u;                  // 200
        return r;
    }
    void note_taps(uint32_t s, uint32_t pos, uint32_t n, bool on) {
        for (uint32_t i = 0u; on && i < n; ++i) taps_.insert({s, pos + i});
    }

    std::vector<int32_t>                    hist_[16];
    size_t                                  plen_[16]{};
    bool                                    clean_[16]{};
    int32_t                                 row_ = 0;
    std::set<std::pair<uint32_t, uint32_t>> taps_;
};

struct Cluster {
    uint32_t                           tp_size = 1u;
    std::vector<std::string>           calls;
    std::vector<std::unique_ptr<Rank>> ranks;
    bool                               poisoned = false;
    std::function<void()>              before_first{};  // once, before the first launch
    struct {
        std::vector<uint16_t> shared_oracle_logits;
    } comm;

    explicit Cluster(uint32_t tp) : tp_size(tp) {
        for (uint32_t r = 0u; r < tp; ++r) ranks.push_back(std::make_unique<Rank>(r, &calls));
    }
    bool any_rank_poisoned() const noexcept { return poisoned; }
    bool run_all(const std::function<bool(Rank&)>& fn) {
        if (const auto first = std::exchange(before_first, nullptr)) first();
        bool ok = true;
        for (auto& r : ranks) ok = fn(*r) && ok;
        if (tp_size > 1u) comm.shared_oracle_logits.resize(kVocab);
        return ok;
    }
    uint64_t bad() const {
        uint64_t n = 0u;
        for (const auto& r : ranks) n += r->bad;
        return n;
    }
};

struct Chat {
    uint64_t             id = 0u;
    std::vector<int32_t> prompt;
    uint32_t             max_tokens  = 400u;
    float                temperature = 0.0f;
    std::string          extra{};  // more request fields
};

// A prompt of `n` tokens whose chat replies as `key` (at least 1000).
inline std::vector<int32_t> prompt(int32_t key, size_t n) {
    std::vector<int32_t> p(n, key);
    for (size_t i = 1u; i < n; ++i) p[i] = int32_t(300u + (i * 7u + uint32_t(key) * 13u) % 900u);
    return p;
}
inline std::vector<int32_t> reply_all(const Chat& c) {
    std::vector<int32_t> out;
    while (out.size() < c.max_tokens && (out.empty() || out.back() != kEnd)) {
        out.push_back(reply(c.prompt[0], c.prompt.size() + out.size(), c.prompt.size()));
    }
    return out;
}
inline std::string line_of(const Chat& c) {
    std::string ids;
    for (const int32_t t : c.prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    std::string heat = c.temperature > 0.0f ? ",\"temperature\":" + std::to_string(c.temperature) + ",\"seed\":7" : "";
    return "{\"cmd\":\"enqueue\",\"id\":" + std::to_string(c.id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(c.max_tokens) + heat + c.extra + "}";
}

// The chats of the launch list, one after the other.
inline std::vector<Chat> lone_chats() {
    std::vector<Chat> c;
    c.push_back({1u, prompt(1010, 3000u)});
    c.push_back({2u, c[0].prompt});
    for (const int32_t t : reply_all(c[0])) c[1].prompt.push_back(t);
    for (const int32_t t : {301, 302, 303}) c[1].prompt.push_back(t);
    c.push_back({3u, prompt(1023, 9000u)});
    c.push_back({4u, prompt(1031, 600u), 400u, 0.8f});
    c.push_back({5u, prompt(1044, 100u), 1u});
    c.push_back({6u, prompt(1047, 1u)});
    return c;
}

// Input lines handed over as the client gives them; end of input after close().
class Lines final : public std::streambuf {
public:
    void give(const std::string& s) {
        const std::lock_guard<std::mutex> lk(m_);
        text_.push_back(s + "\n");
        cv_.notify_all();
    }
    void close() {
        const std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
        cv_.notify_all();
    }
    bool drained() {
        const std::lock_guard<std::mutex> lk(m_);
        return text_.empty();
    }

protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !text_.empty() || closed_; });
        if (text_.empty()) return traits_type::eof();
        cur_ = std::move(text_.front());
        text_.pop_front();
        setg(cur_.data(), cur_.data(), cur_.data() + cur_.size());
        return traits_type::to_int_type(cur_[0]);
    }

private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::deque<std::string> text_;
    std::string             cur_;
    bool                    closed_ = false;
};

// `lines` as the process's stdin while it lives (the loop's reader takes the descriptor, not std::cin).
class AsStdin {
public:
    // `first_alone`: the lines behind the first one go when rest() asks for them, or after half a second.
    explicit AsStdin(Lines& lines, bool first_alone = false) : lines_(lines), was_(::dup(STDIN_FILENO)), hold_(first_alone) {
        int ends[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) std::abort();
        ::dup2(ends[0], STDIN_FILENO);
        ::close(ends[0]);
        to_     = ::dup(ends[1]);
        feeder_ = std::thread([this, to = ends[1]] { feed(to); });
    }
    ~AsStdin() {
        ::close(to_);
        ::dup2(was_, STDIN_FILENO);  // closes the reading end: a feeder that still sends stops
        ::close(was_);
        lines_.close();
        feeder_.join();
    }
    // Lets the held lines go and returns once the loop's reader has taken `n` lines, after two seconds in any case.
    void rest(size_t n) {
        hold_ = false;
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        const auto on  = [&end] { return std::chrono::steady_clock::now() < end; };
        for (int left = 1; on() && (sent_.load() < n || (::ioctl(to_, SIOCOUTQ, &left) == 0 && left > 0));) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));  // from the socket into the loop's queue
    }
    AsStdin(const AsStdin&)            = delete;
    AsStdin& operator=(const AsStdin&) = delete;

private:
    void feed(int to) {
        std::istream in(&lines_);
        bool         taken = true;
        for (std::string l; taken && std::getline(in, l);) {
            l.push_back('\n');
            for (int i = 0; sent_.load() > 0u && hold_.load() && i < 5000; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            for (size_t at = 0u; taken && at < l.size();) {
                const ssize_t n = ::send(to, l.data() + at, l.size() - at, MSG_NOSIGNAL);
                taken           = n > 0;
                at += taken ? size_t(n) : 0u;
            }
            ++sent_;
        }
        ::shutdown(to, SHUT_WR);  // the end of the input, although to_ is still open
        ::close(to);
    }

    Lines&      lines_;
    int         was_;
    int         to_ = -1;  // the feeder's end, to ask what is still unread
    std::atomic<bool>   hold_;
    std::atomic<size_t> sent_{0u};
    std::thread feeder_;
};

using Waves = std::vector<std::vector<std::string>>;  // lines given together; the next wave once each line is answered

// Runs `serve(channel, input)` for the waves; every frame it sent.
inline std::vector<std::string> run_waves(const Waves& waves,
                                          const std::function<void(banz_qwen4_p3::StdioJsonlChannel&, Lines&)>& serve) {
    int fd[2] = {-1, -1};
    if (::pipe(fd) != 0) return {};
    FILE* const              in  = ::fdopen(fd[0], "r");
    FILE* const              out = ::fdopen(fd[1], "w");
    Lines                    lines;
    std::vector<std::string> frames;
    std::thread client([&] {
        size_t     wave = 0u, left = 0u;
        const auto next = [&] {
            if (wave == waves.size()) return lines.close();
            left = waves[wave].size();
            for (const std::string& l : waves[wave]) lines.give(l);
            ++wave;
        };
        next();
        std::string cur;
        for (int c = std::fgetc(in); c != EOF; c = std::fgetc(in)) {
            if (c != '\n') {
                cur.push_back(char(c));
                continue;
            }
            const auto has = [&cur](const char* k) { return cur.find(k) != std::string::npos; };
            frames.push_back(cur);
            const bool answer = has("\"finish_reason\"") || has("\"event\":\"error\"") || has("\"event\":\"levers\"") ||
                                has("\"event\":\"slot_evicted\"");
            cur.clear();
            if (answer && left > 0u && --left == 0u) next();
        }
    });
    banz_qwen4_p3::StdioJsonlChannel ch{};
    ch.bind_file(out, false);
    serve(ch, lines);
    std::fflush(out);
    std::fclose(out);
    client.join();
    std::fclose(in);
    return frames;
}

}  // namespace fake_tp
