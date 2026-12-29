// The stand-in of a card for rehearsals (engine/include/banz/core/serve/stand_in.hpp): which files it takes, which
// reply a chat gets, that greedy and top 64 rows come through the BatchStepper defaults, and that a row at a wrong
// position is refused. No card.
#include "banz/core/serve/stand_in.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

namespace {

namespace cs = banz::core::serve;
namespace si = banz::core::serve::stand_in;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

std::string load(const char* text, si::Replies& out) {
    const std::string path = (std::filesystem::temp_directory_path() / "test_core_stand_in.txt").string();
    std::ofstream(path) << text;
    return out.load(path, 100u);
}

void check_files() {
    si::Replies a, b, c, d, e, f;
    check(load("7 ; 1 2\n ; 3 4\n", a).empty(), "needles and an empty needle are taken");
    check(!load("1 2 3\n", b).empty(), "a line without ';' is refused");
    check(!load("7 ;\n", c).empty(), "an empty reply is refused");
    check(!load(" ; 100\n", d).empty(), "an id past the vocabulary is refused");
    check(!load(" ; 1 x 2\n", e).empty(), "a word that is no id is refused");
    check(!f.load("/nonexistent/replies", 100u).empty(), "a missing file is refused");
}

cs::BatchRow row(uint32_t slot, int32_t position, int32_t token, bool greedy) {
    cs::BatchRow r;
    r.slot_id = slot, r.position = position, r.token = token, r.want_greedy = greedy;
    return r;
}

void check_chats() {
    si::Replies replies;
    (void)load("7 ; 1 2 3\n ; 4 5\n", replies);
    si::Stepper                     card(replies, 100u, 10ull << 30u);
    std::vector<std::vector<float>> logits;
    std::vector<int32_t>            greedy;
    std::string                     err;
    check(card.free_hbm_bytes() == 84ull << 30u, "the free memory is the card's less the pack's");
    const std::vector<cs::BatchRow> prompts{row(0, 0, 7, false), row(0, 1, 9, true), row(1, 0, 8, true)};
    check(card.step_batch_greedy(prompts, 0u, false, logits, greedy, err) && greedy == std::vector<int32_t>({-1, 1, 4}),
          "two chats in one step, each its own reply, no token for a row that asks none");
    check(card.step_batch_greedy({row(0, 2, 1, true), row(1, 1, 4, true)}, 0u, false, logits, greedy, err) &&
              greedy == std::vector<int32_t>({2, 5}), "both go on where their text stands");
    check(!card.step_batch_greedy({row(1, 5, 4, true)}, 0u, false, logits, greedy, err) && !err.empty(),
          "a row past the chat's text is refused");
    check(card.reset_slot(0u, err) && !card.step_batch_greedy({row(0, 3, 2, true)}, 0u, false, logits, greedy, err),
          "a reset slot holds no text");
}

void check_top() {
    si::Replies replies;
    (void)load(" ; 42\n", replies);
    si::Stepper                     card(replies, 100u, 0u);
    std::vector<std::vector<float>> logits;
    std::vector<int32_t>            greedy;
    std::vector<cs::TopkRow>        top;
    std::string                     err;
    cs::BatchRow                    r = row(0, 0, 1, false);
    r.want_topk                       = true;
    check(card.step_batch_reduced({r}, 0u, false, logits, greedy, top, err) && top[0].valid && top[0].cands[0].token_id == 42,
          "a sampled row has the reply's token on top");
}

}  // namespace

int main() {
    check_files();
    check_chats();
    check_top();
    std::printf("%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
