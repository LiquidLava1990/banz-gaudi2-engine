// Hook point test of the second expert copies' one place (BANZ_CORE_HOLDER_LIST): the session asks the weight loader for
// room behind each layer's own records, checks the list before it reads weights, hands the loops the addresses, and the
// hot set's order counts nothing for them. Reads the sources (tools/banz_dsv41_session.hpp, tools/banz_dsv41_runner.cpp,
// the core's loop and direct decode start), so a base update that drops a hook fails here.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

std::string read(const std::string& rel) {
    std::ifstream      in(std::string(BANZ_SOURCE_DIR) + "/" + rel, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

// The body of `name` from its signature line to the next line that closes a top level block.
std::string body(const std::string& src, const std::string& sig) {
    const size_t at = src.find(sig);
    if (at == std::string::npos) return "";
    const size_t end = src.find("\n}\n", at);
    return src.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

bool in_order(const std::string& text, std::initializer_list<const char*> parts) {
    size_t at = 0u;
    for (const char* p : parts) {
        at = text.find(p, at);
        if (at == std::string::npos) return false;
    }
    return true;
}

void test_session_asks_for_room() {
    const std::string src = read("tools/banz_dsv41_session.hpp");
    check(body(src, "inline dw::CardUpload upload_of(").find("up.rooms = guest_rooms(r);") != std::string::npos, "the upload has the rooms");
    check(body(src, "guest_rooms(const Rank& r) {").find("experts::guests_of(*table, l, r.rank)") != std::string::npos, "a layer's guests from the list");
    check(body(src, "holder_table_of(const Rank& r) {").find("eplb_applies(r.moe_layout.tp_sharded_moe") != std::string::npos, "never on a sharded pack");
    check(in_order(body(src, "inline bool setup_rank("), {"holder_list_ok(r, err)", "upload_weights(r, o, err)"}), "a bad list is refused before the weights");
    check(in_order(body(src, "inline bool upload_weights("), {"add_guest_slots(", "upload_card_weights(", "find_guests(r, err)"}), "slots, upload, addresses");
    check(body(src, "inline bool find_guests(").find("r.compact_moe.guests = r.guests;") != std::string::npos, "the loop gets them");
    check(in_order(body(src, "inline bool swizzle_routed_fp4_weights("), {"seen.insert({g.w1_weight_va", "r.guests != nullptr"}), "swizzled as the experts they copy");
    const std::string start = read("engine/include/banz/core/session/direct_start.hpp");
    check(start.find("add_guest_scales(*r.guests") != std::string::npos, "rows in the chain's scale table");
}

void test_one_place() {
    const std::string hot = body(read("tools/banz_dsv41_session.hpp"), "inline bool hot_chat_first(Rank& r, std::string& err) {");
    check(!hot.empty() && hot.find("copies") == std::string::npos, "the hot set's order counts no copies again");
    const std::string bank = read("engine/include/banz/core/experts/holder_bank.hpp");
    check(bank.find("alloc_hbm") == std::string::npos && bank.find("memcpy_") == std::string::npos, "the bank takes no memory and moves nothing");
    const std::string loop = read("engine/include/banz/core/experts/compact_loop.hpp");
    check(loop.find("eplb_bank.install(") != std::string::npos && loop.find("add_guest_scales(*guests") != std::string::npos, "the loop takes them where they lie");
    const std::string dry = body(read("tools/banz_dsv41_runner.cpp"), "bool print_dry_holder_room(");
    check(dry.find("[DRYRUN] holder room rank=") != std::string::npos && dry.find("copies_on(r.rank)") != std::string::npos, "the dry line");
}

}  // namespace

int main() {
    test_session_asks_for_room();
    test_one_place();
    std::printf("test_core_holdroom_hook: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
