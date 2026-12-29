// Core swap set: see banz/core/exchange_swap.hpp.
#include "banz/core/exchange_swap.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace banz::core {

namespace {

constexpr uint64_t kAlign     = 128u;
constexpr int      kMaxQpScan = 4096;
constexpr double   kRingMs    = 2000.0;

bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

bool world_ok(uint32_t w) { return w == 2u || w == 4u || w == 8u; }

uint64_t stride_of(const SwapItem& it) { return it.stride == 0u ? it.bytes : it.stride; }

const char* form_name(SwapForm f) {
    switch (f) {
        case SwapForm::kGather: return "gather";
        case SwapForm::kSeam: return "seam";
        case SwapForm::kBcast: return "bcast";
        case SwapForm::kSum: return "sum";
    }
    return "?";
}

bool item_ok(const SwapItem& it, uint32_t world, std::string* err) {
    const std::string at = std::string("swap plan refused: ") + form_name(it.form) + " of " +
                           std::to_string(it.bytes) + " B: ";
    if (it.bytes == 0u) return refuse(err, at + "size 0");
    if (it.form == SwapForm::kSum && it.bytes % 2u != 0u) return refuse(err, at + "a BF16 sum needs an even size");
    if (it.stride != 0u && it.stride < it.bytes) {
        return refuse(err, at + "stride " + std::to_string(it.stride) + " below the size");
    }
    if (it.form == SwapForm::kSeam && (it.reach == 0u || it.reach >= world)) {
        return refuse(err, at + "seam reach " + std::to_string(it.reach) + " outside 1.." + std::to_string(world - 1u));
    }
    if (it.form == SwapForm::kBcast && it.root >= world) {
        return refuse(err, at + "root " + std::to_string(it.root) + " outside the group");
    }
    return true;
}

// Whether `src` sends item `it` to `dst`, with that pair part's offsets from the item's src and dst bases.
bool pair_part(const SwapItem& it, uint32_t src, uint32_t dst, uint64_t& src_off, uint64_t& dst_off) {
    const uint64_t st = stride_of(it);
    src_off           = 0u;
    dst_off           = 0u;
    switch (it.form) {
        case SwapForm::kGather: dst_off = src * st; return true;
        case SwapForm::kSeam:
            if (dst <= src || dst - src > it.reach) return false;
            dst_off = uint64_t(dst - src - 1u) * st;
            return true;
        case SwapForm::kBcast: return src == it.root;
        case SwapForm::kSum:
            src_off = dst * st;
            dst_off = src * st;
            return true;
    }
    return false;
}

// Appends the pieces of one pair part; false when a link queue passes kSwapMaxCqesPerLink.
bool cut_part(SwapPlan& p, const SwapCut& cut, uint32_t item, uint32_t src, uint32_t dst, uint64_t src_off,
              uint64_t dst_off) {
    const uint64_t bytes  = p.items[item].bytes;
    const bool     one    = bytes <= cut.one_link_bytes;
    const uint64_t lanes  = one ? 1u : p.links;
    const uint64_t stripe = std::min(bytes, ((bytes + lanes - 1u) / lanes + kAlign - 1u) / kAlign * kAlign);
    const uint64_t most   = std::max(kAlign, uint64_t(cut.max_piece) / kAlign * kAlign);
    for (uint64_t l = 0u; l < lanes && l * stripe < bytes; ++l) {
        const uint64_t end  = std::min(bytes, (l + 1u) * stripe);
        const uint32_t link = one ? item % p.links : static_cast<uint32_t>(l);
        for (uint64_t o = l * stripe; o < end; o += most) {
            uint16_t& n = p.count[src][dst][link];
            if (n >= kSwapMaxCqesPerLink) return false;
            SwapPiece pc{};
            pc.item    = static_cast<uint8_t>(item);
            pc.src     = static_cast<uint8_t>(src);
            pc.dst     = static_cast<uint8_t>(dst);
            pc.link    = static_cast<uint8_t>(link);
            pc.round   = n++;
            pc.bytes   = static_cast<uint32_t>(std::min(most, end - o));
            pc.src_off = src_off + o;
            pc.dst_off = dst_off + o;
            p.bytes_out[src] += pc.bytes;
            p.pieces.push_back(pc);
        }
    }
    return true;
}

// Every part `src` sends of item `item`, peers in turn from src + 1, so ranks start on different peers.
bool cut_sender(SwapPlan& p, const SwapCut& cut, uint32_t item, uint32_t src, uint64_t pairs, std::string* err) {
    for (uint32_t k = 1u; k < p.world; ++k) {
        const uint32_t dst = (src + k) % p.world;
        uint64_t       so = 0u, dof = 0u;
        if ((pairs & swap_pair_bit(src, dst)) == 0u || !pair_part(p.items[item], src, dst, so, dof)) continue;
        if (!cut_part(p, cut, item, src, dst, so, dof)) {
            return refuse(err, "swap plan refused: more than " + std::to_string(kSwapMaxCqesPerLink) +
                                   " pieces on a link from rank " + std::to_string(src) + " to " +
                                   std::to_string(dst) + " (raise the piece size or split the set)");
        }
    }
    return true;
}

// Sends plus landings on every link of every rank fit the completion ring.
bool cqes_ok(const SwapPlan& p, std::string* err) {
    const uint32_t per_rank = p.world * p.links;
    for (uint32_t i = 0u; i < p.world * per_rank; ++i) {
        const uint32_t r = i / per_rank, q = (i / p.links) % p.world, l = i % p.links;
        const uint32_t n = uint32_t(p.count[r][q][l]) + p.count[q][r][l];
        if (n > kSwapMaxCqesPerLink) {
            return refuse(err, "swap plan refused: " + std::to_string(n) + " completions on link " +
                                   std::to_string(l) + " of ranks " + std::to_string(r) + " and " +
                                   std::to_string(q) + ", more than " + std::to_string(kSwapMaxCqesPerLink));
        }
    }
    return true;
}

int find_qp(const DirectRoceCard& card, uint32_t nic, uint32_t qpn) {
    for (int i = 0; i < kMaxQpScan && qpn != 0u; ++i) {
        const DirectRoceQpState* q = card.qp_state(i);
        if (q == nullptr) return -1;
        if (q->qp_num == qpn && q->hw_nic == nic) return i;
    }
    return -1;
}

G2NicCqeCheckSpec expect(uint32_t tx, uint32_t rx, uint32_t qpn, uint32_t tag) {
    G2NicCqeCheckSpec s{};
    s.expected_req_cqes = tx;
    s.expected_res_cqes = rx;
    s.check_qpn         = true;
    s.expected_qpn      = qpn;
    s.check_res_tag     = rx > 0u;
    s.expected_res_tag  = tag;
    s.res_tag_mask      = 0x7FFFFFFFu;
    return s;
}

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    size_t                   pos = 0u;
    for (;;) {
        const size_t end = text.find(sep, pos);
        out.push_back(text.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
        if (end == std::string::npos) return out;
        pos = end + 1u;
    }
}

bool parse_count(const std::string& s, uint64_t& v) {
    v = 0u;
    if (s.empty() || s.size() > 10u) return false;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + uint64_t(ch - '0');
    }
    return true;
}

// FORM[N]: gather and sum take no N; seam N is the reach (default 1), bcast N the root (default 0).
bool parse_form(const std::string& head, SwapItem& it) {
    static const std::pair<const char*, SwapForm> kForms[] = {
        {"gather", SwapForm::kGather}, {"seam", SwapForm::kSeam}, {"bcast", SwapForm::kBcast}, {"sum", SwapForm::kSum}};
    for (const auto& [name, form] : kForms) {
        const size_t n = std::strlen(name);
        if (head.compare(0, n, name) != 0) continue;
        it.form = form;
        uint64_t k = 0u;
        if (head.size() == n) return true;
        if (!parse_count(head.substr(n), k) || k > 7u || form == SwapForm::kGather || form == SwapForm::kSum) return false;
        (form == SwapForm::kSeam ? it.reach : it.root) = static_cast<uint32_t>(k);
        return true;
    }
    return false;
}

bool parse_item(const std::string& tok, uint32_t rows, SwapItem& it, std::string* err) {
    const size_t      colon   = tok.find(':');
    const std::string size    = colon == std::string::npos ? std::string() : tok.substr(colon + 1u);
    const bool        per_row = !size.empty() && size[0] == 'r';
    uint64_t          v       = 0u;
    const bool        ok      = colon != std::string::npos && parse_form(tok.substr(0, colon), it) &&
                    parse_count(per_row ? size.substr(1u) : size, v);
    const uint64_t bytes = per_row ? v * rows : v;
    if (!ok || bytes == 0u || bytes > 0xFFFFFFFFull) {
        return refuse(err, "swap sets: item \"" + tok + "\" is not FORM[N]:SIZE (FORM gather, seam, bcast or sum; "
                                                        "SIZE in bytes or rM bytes a row; 1 B to 4 GiB)");
    }
    it.bytes = static_cast<uint32_t>(bytes);
    return true;
}

}  // namespace

bool core_swap_on() {
    const char* v = std::getenv("BANZ_CORE_SWAP");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint64_t swap_pair_bit(uint32_t src, uint32_t dst) {
    return (src < kSwapMaxWorld && dst < kSwapMaxWorld) ? (uint64_t(1) << (src * kSwapMaxWorld + dst)) : 0u;
}

uint64_t swap_all_pairs(uint32_t world) {
    uint64_t bits = 0u;
    for (uint32_t i = 0u; i < world * world && world <= kSwapMaxWorld; ++i) {
        if (i / world != i % world) bits |= swap_pair_bit(i / world, i % world);
    }
    return bits;
}

std::vector<uint64_t> swap_phases(uint32_t world) {
    std::vector<uint64_t> out;
    if (!world_ok(world)) return out;
    for (uint32_t d = 1u; d < world; ++d) {
        uint64_t fwd = 0u, back = 0u;
        for (uint32_t i = 0u; i < world; ++i) {
            if (i < (i ^ d)) fwd |= swap_pair_bit(i, i ^ d), back |= swap_pair_bit(i ^ d, i);
        }
        out.push_back(fwd);
        out.push_back(back);
    }
    return out;
}

bool plan_swap(const std::vector<SwapItem>& items, uint32_t world, uint32_t links, const SwapCut& cut,
               uint64_t pairs, SwapPlan& out, std::string* err) {
    out = SwapPlan{};
    if (!world_ok(world)) return refuse(err, "swap plan refused: a group of " + std::to_string(world) + " cards (2, 4 or 8)");
    if (links == 0u || links > kSwapMaxLinks) {
        return refuse(err, "swap plan refused: " + std::to_string(links) + " links a peer (1 to 3)");
    }
    if (items.empty() || items.size() > 64u) {
        return refuse(err, "swap plan refused: " + std::to_string(items.size()) + " items (1 to 64)");
    }
    for (const SwapItem& it : items) {
        if (!item_ok(it, world, err)) return false;
    }
    out.world = world;
    out.links = links;
    out.items = items;
    for (uint32_t i = 0u; i < items.size(); ++i) {
        for (uint32_t s = 0u; s < world; ++s) {
            if (!cut_sender(out, cut, i, s, pairs, err)) return false;
        }
    }
    std::stable_sort(out.pieces.begin(), out.pieces.end(),
                     [](const SwapPiece& a, const SwapPiece& b) { return a.round < b.round; });
    return cqes_ok(out, err);
}

SwapItemBytes swap_item_bytes(const SwapItem& item, uint32_t world) {
    const uint64_t st = stride_of(item);
    SwapItemBytes  b{};
    b.src = item.form == SwapForm::kSum ? world * st : item.bytes;
    switch (item.form) {
        case SwapForm::kGather: b.dst = world * st; break;
        case SwapForm::kSeam: b.dst = uint64_t(item.reach) * st; break;
        case SwapForm::kBcast: b.dst = item.bytes; break;
        case SwapForm::kSum: b.dst = world * st; b.out = item.bytes; break;
    }
    return b;
}

void apply_swap_on_host(const SwapPlan& plan, const SwapAddrs& at) {
    for (const SwapPiece& p : plan.pieces) {
        std::memcpy(reinterpret_cast<void*>(at.dst[p.item][p.dst] + p.dst_off),
                    reinterpret_cast<const void*>(at.src[p.item][p.src] + p.src_off), p.bytes);
    }
}

DeterministicReduceDesc swap_sum_desc(const SwapPlan& plan, uint32_t item, const SwapAddrs& at, uint32_t rank) {
    const SwapItem&         it = plan.items[item];
    const uint64_t          st = stride_of(it);
    DeterministicReduceDesc d{};
    d.world_size           = plan.world;
    d.local_rank           = rank;
    d.numel                = it.bytes / 2u;
    d.global_elem_offset   = 0u;
    d.dst_hbm_va           = at.out[item][rank];
    d.rx_scratch_base_va   = at.dst[item][rank];
    d.rx_slot_stride_bytes = st;
    d.self_copied_to_slot  = false;
    d.algorithm            = DeterministicArAlgorithm::DirectFullMesh;
    d.elem_bytes           = 2u;
    for (uint32_t s = 0u; s < plan.world; ++s) {
        d.slot_hbm_vas[s] = s == rank ? at.src[item][rank] + rank * st : at.dst[item][rank] + s * st;
    }
    return d;
}

bool SwapGate::pass(double timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    if (aborted_) return false;
    const uint64_t g = gen_;
    if (++arrived_ == ways_) {
        arrived_ = 0u;
        ++gen_;
        cv_.notify_all();
        return true;
    }
    cv_.wait_for(l, std::chrono::duration<double, std::milli>(timeout_ms), [&] { return gen_ != g || aborted_; });
    if (gen_ != g) return true;
    aborted_ = true;
    cv_.notify_all();
    return false;
}

void SwapGate::abort() {
    std::lock_guard<std::mutex> l(mu_);
    aborted_ = true;
    cv_.notify_all();
}

bool SwapRunner::bind(RoceOrShmCollective& coll, std::string* err) {
    coll_  = nullptr;
    world_ = coll.world_size();
    links_ = coll.active_links_per_peer();
    if (!world_ok(world_) || links_ == 0u || links_ > kSwapMaxLinks) {
        return refuse(err, "swap bind: a group of " + std::to_string(world_) + " cards with " +
                               std::to_string(links_) + " links a peer (2, 4 or 8 cards, 1 to 3 links)");
    }
    for (uint32_t s = 0u; s < world_; ++s) {
        if (!bind_sender(coll, s, err)) return false;
    }
    coll_ = &coll;
    return true;
}

bool SwapRunner::bind_sender(RoceOrShmCollective& coll, uint32_t src, std::string* err) {
    const DirectRoceCard* card = coll.roce_card(src);
    if (card == nullptr) return refuse(err, "swap bind: rank " + std::to_string(src) + " has no RoCE card");
    for (uint32_t i = 0u; i < world_ * links_; ++i) {
        const uint32_t dst = i / links_, l = i % links_;
        if (dst == src) continue;
        qp_[src][dst][l] = find_qp(*card, coll.peer_hw_nic(src, dst, l), coll.peer_local_qpn(src, dst, l));
        if (qp_[src][dst][l] < 0) {
            return refuse(err, "swap bind: no QP from rank " + std::to_string(src) + " to " + std::to_string(dst) +
                                   " on link " + std::to_string(l));
        }
    }
    return true;
}

bool SwapRunner::fits(uint32_t rank, const SwapPlan& plan, const SwapAddrs* at, std::string* err) const {
    const bool addrs = at == nullptr || (at->src.size() >= plan.items.size() && at->dst.size() >= plan.items.size());
    if (coll_ != nullptr && rank < world_ && plan.world == world_ && plan.links <= links_ && addrs) return true;
    return refuse(err, "swap: rank " + std::to_string(rank) + " and a plan of " + std::to_string(plan.world) +
                           " cards, " + std::to_string(plan.links) + " links do not fit the bound group of " +
                           std::to_string(world_) + " cards, " + std::to_string(links_) + " links");
}

bool SwapRunner::post(uint32_t rank, const SwapPlan& plan, const SwapAddrs& at, uint8_t seq, std::string* err) {
    if (!fits(rank, plan, &at, err)) return false;
    DirectRoceCard* card = coll_->roce_card(rank);
    int             burst[kSwapMaxWorld * kSwapMaxLinks]{};
    size_t          n     = 0u;
    uint32_t        round = 0u;
    for (const SwapPiece& p : plan.pieces) {
        if (p.src != rank) continue;
        if (p.round != round) {
            if (n > 0u && !card->ring_doorbell_batch(burst, n, kRingMs, err)) return false;
            n     = 0u;
            round = p.round;
        }
        const uint32_t tag = g2_encode_det_cqe_tag(seq, static_cast<uint8_t>(rank), kSwapPhaseByte, p.link);
        const int      qp  = qp_[rank][p.dst][p.link];
        if (!card->post_rdma_write(qp, at.src[p.item][rank] + p.src_off, at.dst[p.item][p.dst] + p.dst_off, p.bytes,
                                   0u, G2NicCmplMode::kCqUsr, 0u, 0u, tag, true, err)) {
            return false;
        }
        burst[n++] = qp;
    }
    return n == 0u || card->ring_doorbell_batch(burst, n, kRingMs, err);
}

bool SwapRunner::wait(uint32_t rank, const SwapPlan& plan, uint8_t seq, double timeout_ms, std::string* err) {
    if (!fits(rank, plan, nullptr, err)) return false;
    uint32_t          nics[kSwapMaxWorld * kSwapMaxLinks]{};
    G2NicCqeCheckSpec specs[kSwapMaxWorld * kSwapMaxLinks]{};
    size_t            n = 0u;
    for (uint32_t i = 0u; i < world_ * plan.links; ++i) {
        const uint32_t q = i / plan.links, l = i % plan.links;
        const uint32_t tx = q == rank ? 0u : plan.count[rank][q][l], rx = q == rank ? 0u : plan.count[q][rank][l];
        if (tx + rx == 0u) continue;
        nics[n]  = coll_->peer_hw_nic(rank, q, l);
        specs[n] = expect(tx, rx, coll_->peer_local_qpn(rank, q, l),
                          g2_encode_det_cqe_tag(seq, static_cast<uint8_t>(q), kSwapPhaseByte, static_cast<uint8_t>(l)));
        ++n;
    }
    if (n == 0u || coll_->roce_card(rank)->poll_cq_batch_spin_checked(nics, specs, n, timeout_ms, err)) return true;
    (void)coll_->drain_rank_cqs_nonblocking(rank);
    return false;
}

bool run_swap_set(SwapRunner& runner, SwapGate& gate, uint32_t rank, const SwapPlan& plan, const SwapAddrs& at,
                  uint8_t seq, double timeout_ms, const SwapReduceFn& reduce,
                  const std::function<bool(std::string*)>& between, std::string* err) {
    const bool ready  = gate.pass(timeout_ms) || refuse(err, "swap set: a rank missed the gate in time");
    const bool posted = ready && runner.post(rank, plan, at, seq, err);
    bool       ok     = posted && (!between || between(err));
    const bool landed = posted && runner.wait(rank, plan, seq, timeout_ms, ok ? err : nullptr);
    ok                = ok && landed;
    for (uint32_t i = 0u; ok && i < plan.items.size(); ++i) {
        if (plan.items[i].form != SwapForm::kSum) continue;
        ok = (reduce || refuse(err, "swap set: a sum item needs a reduce")) &&
             reduce(swap_sum_desc(plan, i, at, rank), err);
    }
    if (!ok) gate.abort();
    return ok;
}

bool parse_swap_sets(const std::string& text, uint32_t rows, std::vector<std::vector<SwapItem>>& out,
                     std::string* err) {
    out.clear();
    if (text.empty() || rows == 0u) return refuse(err, "swap sets: empty text or 0 rows");
    for (const std::string& set : split(text, ';')) {
        out.emplace_back();
        for (const std::string& tok : split(set, ',')) {
            SwapItem it{};
            if (parse_item(tok, rows, it, err)) {
                out.back().push_back(it);
                continue;
            }
            out.clear();
            return false;
        }
    }
    return true;
}

}  // namespace banz::core
