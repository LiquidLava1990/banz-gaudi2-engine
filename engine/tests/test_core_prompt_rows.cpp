// The rows of one prompt step (engine/include/banz/core/prompt_rows.hpp): packing and its refusals, a row's chat, each
// chat's last row, the kept copy's reach, the token log and launches side by side.
#include "banz/core/prompt_rows.hpp"

#include <cstdio>
#include <string>

using namespace banz::core;

namespace {
int failed = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failed;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
}

constexpr PromptRoom kRoom{4u, 100u, 32u};

void packs() {
    const auto r = PromptRows::pack({{2u, 10u, 5u}, {0u, 0u, 1u}, {3u, 90u, 10u}}, kRoom);
    check(r && r->rows() == 16u && r->chats() == 3u && !r->one(), "three chats pack chat after chat");
    if (!r) return;
    const auto& p = r->pieces();
    check(p[0].first == 0u && p[1].first == 5u && p[2].first == 6u, "each chat begins where the last one ended");
    check(p[0].last_row() == 4u && p[1].last_row() == 5u && p[2].last_row() == 15u, "a chat's next word comes from its last row");
    check(p[0].end() == 15u && p[2].end() == 100u && p[1].fresh() && !p[0].fresh(), "where a piece ends in its chat");
    check(r->piece_of(0u).seat == 2u && r->piece_of(4u).seat == 2u && r->piece_of(5u).seat == 0u &&
              r->piece_of(6u).seat == 3u && r->piece_of(15u).seat == 3u, "a row's chat");
    const auto pos = r->positions();
    check(pos.size() == 16u && pos[0] == 10 && pos[4] == 14 && pos[5] == 0 && pos[6] == 90 && pos[15] == 99, "a row's position");
    const auto one = PromptRows::pack({{1u, 7u, 32u}}, kRoom);
    check(one && one->one() && one->rows() == 32u, "one chat may fill the step");
}

void refuses() {
    check(!PromptRows::pack({}, kRoom), "no chat");
    check(!PromptRows::pack({{0u, 0u, 0u}}, kRoom), "an empty piece");
    check(!PromptRows::pack({{4u, 0u, 1u}}, kRoom), "a seat there is not");
    check(!PromptRows::pack({{1u, 0u, 1u}, {1u, 1u, 1u}}, kRoom), "a seat twice");
    check(!PromptRows::pack({{0u, 99u, 2u}}, kRoom), "past the chat's positions");
    check(!PromptRows::pack({{0u, 0xFFFFFFFFu, 2u}}, kRoom), "past them with a carry");
    check(!PromptRows::pack({{0u, 0u, 20u}, {1u, 0u, 13u}}, kRoom), "more rows than the step holds");
}

void keeps() {
    const PromptPiece fresh{0u, 0u, 8u, 0u}, next{0u, 8u, 4u, 0u};
    check(kept_after(0u, fresh, true) == 8u && kept_after(8u, next, true) == 12u, "a copy grows with the pieces");
    check(kept_after(20u, next, true) == 20u, "a copy that is further stays there");
    check(kept_after(7u, next, true) == 0u && !kept_reaches(7u, next), "a gap loses the copy");
    check(kept_after(8u, next, false) == 0u, "rows that were not written lose it");
}

void logs() {
    const std::vector<int32_t> step = {1, 2, 3, 4, 5};
    std::vector<int32_t>       log  = {9, 9};
    check(log_piece(log, {0u, 2u, 2u, 3u}, step) && log == std::vector<int32_t>({9, 9, 4, 5}), "the chat's own tokens are logged");
    check(!log_piece(log, {0u, 2u, 2u, 0u}, step) && log.size() == 4u, "a log that ends elsewhere stays as it is");
}

void side_by_side() {
    std::string said;
    const auto  group = [&](const std::vector<int>& v) { said += "g" + std::to_string(v.size()); return true; };
    const auto  one   = [&](int v) { said += std::to_string(v); return v != 2; };
    check(run_side_by_side(std::vector<int>{1, 3}, true, group, one) && said == "g2", "one group");
    said.clear();
    check(run_side_by_side(std::vector<int>{1, 3}, false, group, one) && said == "13", "one after another in order");
    said.clear();
    check(!run_side_by_side(std::vector<int>{1, 2, 3}, false, group, one) && said == "12", "the first failure ends it");
    said.clear();
    check(run_side_by_side(std::vector<int>{}, true, group, one) && said.empty(), "nothing to run is no group");
}
}  // namespace

int main() {
    packs();
    refuses();
    keeps();
    logs();
    side_by_side();
    std::printf("%s\n", failed == 0 ? "ALL PASS" : "FAILED");
    return failed == 0 ? 0 : 1;
}
