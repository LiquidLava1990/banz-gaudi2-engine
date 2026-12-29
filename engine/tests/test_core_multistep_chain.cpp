// BEGIN HOST TEST
#include "banz/core/chain/multistep_chain_core.hpp"
#include "banz/core/chain/multistep_chain_core.hpp"
#include <cassert>
#include <cstdio>
#include <type_traits>
using namespace banz::core::chain::multistep;
static_assert(!std::is_copy_constructible_v<Replay>);
static_assert(parse(nullptr).steps == 1 && parse("").valid && parse("0").steps == 1);
static_assert(!parse("08").valid && parse("8").steps == 8);
#ifdef NDEBUG
#error assertions required
#endif

int main() {
    assert(from_env().valid && from_env().steps == 8);
    for (auto s : {"-1", "+2", "01", "9", "10", " 4", "4 ", "on", "2x", "1.0", "999999999999"})
        assert(!parse(s).valid && parse(s).steps == 1);
    std::uint32_t ids[]{91, 92, 0};
    Request r{10, 18, 8, 8, 100, 0, ids, false, true};
    for (unsigned n = 1; n <= 8; ++n) {
        char s[]{static_cast<char>('0' + n), 0};
        assert(parse(s).valid && parse(s).steps == n);
        for (unsigned room = 0; room <= 9; ++room)
            for (unsigned left = 0; left <= 9; ++left)
                for (unsigned slots = 0; slots <= 9; ++slots) {
                    auto q = r;
                    q.limit = q.position + room;
                    q.remaining = left;
                    q.reserved = slots;
                    auto p = plan(parse(s), q);
                    unsigned k = std::min({n, room, left, slots});
                    if (!room || !left) assert(p.route == Route::done && !p.count);
                    else if (k < 2) assert(p.route == Route::single && p.count == 1);
                    else assert(p.route == Route::chain && p.count == k);
                }
    }
    constexpr Setting cfg{8};
    for (auto s : {parse(nullptr), parse("junk"), Setting{0}, Setting{9}, Setting{8,false}})
        assert(plan(s,r).route == Route::single);
    auto q = r;
    q.eligible = false;
    assert(plan(cfg,q).route == Route::single);
    q.terminal = true;
    assert(plan(cfg,q).route == Route::done);
    q = r;
    q.position = 19;
    assert(plan(cfg,q).route == Route::invalid);
    q = r;
    q.limit = UINT32_MAX;
    assert(plan(cfg,q).route == Route::invalid);
    q = r;
    q.eos = 100;
    assert(plan(cfg,q).route == Route::invalid);
    q = r;
    std::uint32_t many[33]{};
    q.stops = many;
    assert(plan(cfg,q).route == Route::single);
    many[32] = 100;
    assert(plan(cfg,q).route == Route::invalid);

    Replay stream(42);
    assert(!Replay(0).begin(cfg,r));
    auto old = stream.begin(cfg,r).value();
    assert(!stream.append(old,1) && stream.append(old,0));
    assert(!stream.arm(old,10) && stream.cancel(old) && !stream.cursor());
    std::uint64_t target = 10;
    for (unsigned n = 2; n <= 8; ++n) {
        for (auto end : {End::full, End::eos, End::stop}) {
            for (unsigned k = end == End::full ? n : 1; k <= n; ++k) {
                auto t = stream.begin({n},r).value();
                assert(t != old && !stream.append(old,0) && !stream.begin(cfg,r));
                assert(!stream.single_allowed() && !stream.cursor());
                for (unsigned i = 0; i < n; ++i) assert(stream.append(t,i));
                assert(!stream.append(t,n) && !stream.arm(t,UINT64_MAX));
                assert(stream.arm(t,target) && !stream.arm(t,target) && !stream.cancel(t));
                ++target;
                std::uint32_t a[8]{1,2,3,4,5,6,7,8};
                if (end != End::full) a[k-1] = end == End::eos ? 0 : 92;
                Result z{t,{a,k},10+k,end,true};
                assert(!stream.verify(old,target,z) && !stream.commit(t));
                assert(stream.verify(t,target,z) && !stream.verify(t,target,z));
                assert(!stream.begin(cfg,r) && !stream.single_allowed());
                auto c = stream.commit(t).value();
                assert(c.count == k && c.next_position == 10+k && c.end == end);
                assert(!stream.commit(t) && stream.single_allowed() && !stream.cursor());
                old = t;
            }
        }
    }
    for (unsigned i = 0; i < 12; ++i) {
        Replay bad(100+i);
        auto t = bad.begin({2},r).value();
        assert(bad.append(t,0) && bad.append(t,1) && bad.arm(t,20));
        std::uint32_t a[]{1,2,3};
        Result z{t,{a,2},12,End::full,true};
        switch (i) {
            case 0: z.parity_ok = false; break;
            case 1: ++z.stamp.sequence; break;
            case 2: ++z.next_position; break;
            case 3: a[0] = 0; break;
            case 4: a[0] = 91; break;
            case 5: a[1] = 100; break;
            case 6: z.end = End::stop; break;
            case 7: z.tokens = {a,1}; z.next_position = 11; break;
            case 8: z.tokens = a; z.next_position = 13; break;
            case 9: z.tokens = {}; z.next_position = 10; break;
            case 10: assert(bad.abort(t)); break;
            case 11: assert(bad.verify(t,21,z) && bad.abort(t)); break;
        }
        assert(!bad.verify(t,21,z) && bad.phase() == Phase::fault);
        assert(!bad.single_allowed() && !bad.commit(t) && !bad.begin(cfg,r));
        assert(!bad.recover(t,Restore::unknown) && !bad.recover(old,Restore::idle_and_restored));
        assert(bad.recover(t,Restore::idle_and_restored) && bad.single_allowed());
        assert(!bad.cursor() && !bad.begin(cfg,r));
    }
    Replay wrong(99);
    auto t = wrong.begin({2},r).value();
    assert(wrong.append(t,0) && wrong.append(t,1) && wrong.arm(t,20));
    std::uint32_t a[]{1,2};
    assert(!wrong.verify(t,22,{t,a,12,End::full,true}) && !wrong.single_allowed());
    std::puts("PASS planner, terminal prefixes, replay, quarantine");
}
// END HOST TEST
