#!/usr/bin/env bash
# The pair walk part kernel then the slot kernel in the vendor TPC simulator, in the current folder: one position of the
# whole vocabulary drafter walk on one card, byte for byte against the core host form (core drafts/full_walk), seeds 0
# (one box) and 1 (a box a part), every case its own process, JOBS side by side. No card.
# sim_check.sh [walk|fp8|wide|control|widecontrol|widetiecontrol|fp8control|tiecontrol|fp8tiecontrol|fp8subcontrol]
#   walk: banz_pair_walk_part_f32 and banz_pair_walk_slot_f32 on BF16 tables, every case EQUAL;
#   fp8: banz_pair_walk_part_fp8 and banz_pair_walk_slot_fp8 on FP8_143 tables with a scale a word, every case EQUAL;
#   wide: banz_pair_walk_part_wide (words across the lanes) and banz_pair_walk_slot_fp8, every case EQUAL;
#   The flat cases (logits 0) show the last bits of the pair sums; the other cases round them away in a score near 9.
#   controls: the part kernel built with a planted fault (banz_pair_walk.h PW_NEG_CONTROL) must differ in at least MIN
#   cases: 1 the 4 terms of a lane in reverse order (control, fp8control: rounding only, so few cases move), 2 ties to
#   the higher id (tiecontrol, fp8tiecontrol: the twin words, every case), 3 the FP8 subnormal without its x 2
#   (fp8subcontrol, half the cases; 13 of 16 seen 12-24)
set -euo pipefail
KIND="${1:-walk}"
case "$KIND" in
  walk) DEFS=""; FORM=bf16; MIN=0 ;;
  fp8) DEFS=""; FORM=fp8; MIN=0 ;;
  wide) DEFS=""; FORM=wide; MIN=0 ;;
  widecontrol) DEFS="-DPW_NEG_CONTROL=1"; FORM=wide; MIN=4 ;;
  widetiecontrol) DEFS="-DPW_NEG_CONTROL=2"; FORM=wide; MIN=16 ;;
  control) DEFS="-DPW_NEG_CONTROL=1"; FORM=bf16; MIN=1 ;;
  fp8control) DEFS="-DPW_NEG_CONTROL=1"; FORM=fp8; MIN=1 ;;
  tiecontrol) DEFS="-DPW_NEG_CONTROL=2"; FORM=bf16; MIN=16 ;;
  fp8tiecontrol) DEFS="-DPW_NEG_CONTROL=2"; FORM=fp8; MIN=16 ;;
  fp8subcontrol) DEFS="-DPW_NEG_CONTROL=3"; FORM=fp8; MIN=8 ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;;
esac
if [ "$FORM" = wide ]; then PART=banz_pair_walk_part_wide; SLOT=banz_pair_walk_slot_fp8
elif [ "$FORM" = fp8 ]; then PART=banz_pair_walk_part_fp8; SLOT=banz_pair_walk_slot_fp8
else PART=banz_pair_walk_part_f32; SLOT=banz_pair_walk_slot_f32; fi
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"; R="$(cd "$K/.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "pair_walk $KIND"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/$PART.c" -o part.o
$CC -c "$K/src/$SLOT.c" -o slot.o
g++ -O2 -std=c++20 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -I"$R/engine/include" -o test_pair_walk \
  "$T/test_pair_walk.cpp" "$R/engine/src/core/drafts/full_walk.cpp" -ldl
export LD_LIBRARY_PATH="$NUMERICS" SIM FORM
rm -f case.*
for s in 0 1; do for c in $(./test_pair_walk); do echo "$s $c"; done; done |
  xargs -P "${JOBS:-8}" -L 1 sh -c './test_pair_walk "$SIM" part.o slot.o $1 $0 "$FORM" > case.$1.s$0 2>&1 || true'
cat case.* | grep -E "^case|^    |VIOLATION|terminate|abort" | sort
[ "$MIN" -eq 0 ] && { sim_verdict "pair_walk $KIND" all; exit; }
sim_verdict_some_diff "pair_walk $KIND"
differ=$(( $(cat case.* | grep -c "^case") - $(cat case.* | grep -c " EQUAL$" || true) ))
echo "CONTROL pair_walk $KIND differ=$differ want_at_least=$MIN"
[ "$differ" -ge "$MIN" ]
