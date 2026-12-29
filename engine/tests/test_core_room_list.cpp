// Room list: rooms lie one behind the other on the step, a second name points inside a room, place writes every address.
#include "banz/core/room_list.hpp"

#include <cstdio>

namespace {
int bad = 0;
void want(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++bad; }
}
}  // namespace

int main() {
    uint64_t a = 1u, b = 2u, c = 3u, inside = 4u;
    banz::core::RoomList rooms;
    want(rooms.bytes() == 0u, "an empty list takes nothing");
    want(rooms.add(1u, a) == 0u, "the first room starts the buffer");
    const uint64_t at = rooms.add(256u, b);
    want(at == 256u, "a room of 1 byte takes a whole step");
    rooms.name(at + 128u, inside);
    want(rooms.bytes() == 512u, "a second name takes no room");
    want(rooms.take(257u) == 512u, "a room without a field");
    want(rooms.add(0u, c) == 1024u && rooms.bytes() == 1024u, "a room of 0 bytes takes nothing");
    want(a == 1u && b == 2u && c == 3u && inside == 4u, "no address before the buffer is placed");
    rooms.place(0x1000u);
    want(a == 0x1000u && b == 0x1100u && inside == 0x1180u && c == 0x1400u, "every address after place");
    rooms.place(0x9000u);
    want(a == 0x9000u && c == 0x9400u, "a buffer placed again");
    uint64_t d = 0u, e = 0u;
    banz::core::RoomList pages(4096u);
    pages.add(4097u, d);
    want(pages.add(1u, e) == 8192u && pages.bytes() == 12288u, "another step");
    uint64_t none = 0u, next = 0u;
    banz::core::RoomList least(256u, 256u);
    least.add_all({{0u, &none}, {1u, &next}});
    least.place(0x1000u);
    want(none == 0x1000u && next == 0x1100u && least.bytes() == 512u, "with a least size a room of 0 bytes has its own place");
    uint64_t f = 0u, g = 0u;
    banz::core::RoomList two;
    two.add_all({{3u, &f}, {300u, &g}});
    two.place(0x100u);
    want(f == 0x100u && g == 0x200u && two.bytes() == 768u, "several rooms in one line each");
    std::printf(bad == 0 ? "test_core_room_list OK\n" : "test_core_room_list: %d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
