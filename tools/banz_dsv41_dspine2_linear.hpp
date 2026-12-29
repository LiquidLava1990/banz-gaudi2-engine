// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included after spec_decoder.hpp and the DSpine2 port, only in a sidecar build.
namespace banz::core::serve {
class DSpine2Linear final : public DraftSource {
    using Runner = drafts::spine::DSpine2StageRunner;
    using Group = ::banz::dsv41::dspine2::target::Group;
    Runner& runner_;
    std::shared_ptr<Group> owner_;
    const uint32_t capacity_, row_limit_;
    uint64_t target_only_{}, checks_{}, accepted_{};
public:
    DSpine2Linear(Runner& runner, uint32_t capacity, uint32_t row_limit, std::shared_ptr<Group> owner)
        : runner_(runner), owner_(std::move(owner)), capacity_(capacity), row_limit_(row_limit) {}

    bool linear_b8() const noexcept override { return true; }
    // Keep sidecar_enabled() false. The loop owns the only target step.
    bool plan_depths(const DepthAsk& ask, std::vector<uint32_t>& depths) override {
        const size_t n = ask.slots.size();
        depths.assign(n, 0u);
        const bool masked = std::any_of(ask.masked.begin(), ask.masked.end(), [](auto m) { return m != 0; });
        if (!ask.mixed && !ask.plain && !masked && n <= capacity_ && n <= row_limit_ / 9u &&
            ask.rooms.size() == n && ask.greedy.size() == n) {
            for (size_t i = 0; i < n; ++i)
                if (ask.greedy[i] && ask.rooms[i] >= 8u) depths[i] = 8u;
        }
        target_only_ += std::count(depths.begin(), depths.end(), 0u);
        return true;
    }

    bool draft_batch(const std::vector<DraftReq>& reqs, std::vector<DraftOut>& outs,
                     std::string& err) override {
        outs.clear();
        err.clear();
        if (reqs.empty()) return true;
        if (reqs.size() > capacity_ || reqs.size() > row_limit_ / 9u)
            return (err = "DSpine2 verify exceeds one batch", false);
        Group::Guard guard(*owner_);
        std::vector<drafts::spine::Chat> chats;
        chats.reserve(reqs.size());
        for (const auto& r : reqs) {
            if (!r.shape.greedy() || r.allow_tree || r.depth != 8u ||
                (r.draft_cap && r.draft_cap < 8u) || (r.max_depth && r.max_depth < 8u))
                return (err = "DSpine2 requires eight greedy chain rows", false);
            uint64_t epoch{};
            if (!owner_->epochs.resolve(r.slot,r.chat_id,r.p,epoch,err)) return false;
            chats.push_back({r.slot,r.p,r.anchor,epoch});
        }
        std::vector<drafts::spine::Tokens> proposals;
        if (!runner_.propose(chats, proposals, err)) return false;
        if (proposals.size() != reqs.size()) return (err = "DSpine2 proposal count", false);
        std::vector<DraftOut> pending(reqs.size());
        for (size_t i = 0; i < proposals.size(); ++i)
            pending[i].tokens.assign(proposals[i].begin(), proposals[i].end());
        outs.swap(pending);
        return true;
    }

    // No private KV or recurrent draft state. The live target owns its position-indexed
    // rings. settle_batch has already restored history for all surviving rejected lanes.
    bool commit_batch(const std::vector<CommitReq>& reqs, std::string& err) override {
        uint64_t accepted = 0;
        if (reqs.size() > capacity_) return (err = "DSpine2 commit count", false);
        for (size_t i = 0; i < reqs.size(); ++i) {
            const auto& r = reqs[i];
            if (r.p < 0 || r.p > INT32_MAX - 8 || !r.kept || r.kept > 9u ||
                r.from_suffix || !r.kv_copies.empty())
                return (err = "invalid DSpine2 linear commit", false);
            for (size_t j = 0; j < i; ++j)
                if (reqs[j].slot == r.slot) return (err = "duplicate DSpine2 commit", false);
            accepted += r.kept - 1u;
        }
        checks_ += reqs.size();
        accepted_ += accepted;
        return true;
    }
    bool draft(uint32_t, int32_t, int32_t, uint32_t, std::vector<int32_t>& out,
               std::string& err) override {
        out.clear();
        return (err = "DSpine2 requires draft_batch with chat identity", false);
    }
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
        return commit_batch({CommitReq{slot, p, kept, false, {}}}, err);
    }
    uint64_t target_only() const noexcept { return target_only_; }
    uint64_t checks() const noexcept { return checks_; }
    uint64_t accepted() const noexcept { return accepted_; }
};
} // namespace banz::core::serve
