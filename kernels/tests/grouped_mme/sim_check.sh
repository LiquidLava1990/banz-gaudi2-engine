#!/usr/bin/env bash
# Decode attention on the matrix engine for grouped heads of 128 (banz_grouped_mme_tile_bf16 around the core softmax
# banz_mme_dsa_softmax_bf16) against the numpy reference of ../ring_attn, in the current folder: the launch list of the
# plan itself, vector launches in the vendor TPC simulator, matrix jobs on the host. No card, no devices.
# sim_check.sh [f16|edge_control|merge_control|fp4|fp4_edge_control|share|share2|share4|share8|share_control|wide|lines_wide|lines_share|lines_share2|lines_share4|lines_share8|lines_share_control|lines_merge_control|piece|piece_edge_control|piece_join_control|lines_piece]   the fp4 kinds read keys and values from 4 bit pages
# (banz_grouped_mme_tile_fp4_bf16). f16, fp4: every case inside the bar; edge_control: a gather that loses the
# newest key; share: prompt pieces, 16 rows of a chat a unit, over the pages; share2, 4, 8: as many rows a unit; share_control: every row of a unit gets the
# last row's mask; wide: a whole window in one tile, over the pages; merge_control: a merge that joins items without a common maximum: each must miss in at least one case;
# lines_share, lines_share2, 4, 8, lines_share_control, lines_merge_control: pieces of 16 query heads a key head through the merge by lines
# (banz_grouped_mme_lines_fp4_bf16), 16, 2, 4 and 8 rows a unit; lines_wide: a row a unit, a whole window in one tile, through the same
# piece: a whole prompt piece on one copy of its keys (banz_piece_attn_bf16), piece_edge_control: its rows lose their newest key;
# piece_join_control: tiles joined without their common top; lines_piece: its values from the build that merges by lines
set -euo pipefail
KIND="${1:-f16}"
TILE=banz_grouped_mme_tile_bf16; FORM=bf16; ALL=0
LIST="$KIND"; LINES=""
case "$KIND" in lines_*) LINES=1; KIND="${KIND#lines_}" ;; esac
case "$KIND" in f16 | fp4) DEFS=""; ALL=1 ;; edge_control | fp4_edge_control) DEFS="-DGM_FAULT_EDGE" ;; merge_control) DEFS="-DGM_FAULT_MERGE" ;;
  share | share2 | share4 | share8 | wide) DEFS=""; ALL=1 ;; share_control) DEFS="-DGM_FAULT_SHARE" ;;
  piece) DEFS=""; ALL=1 ;; piece_edge_control) DEFS="-DPA_FAULT_EDGE" ;; piece_join_control) DEFS="-DPA_FAULT_JOIN" ;;
  *) echo "unknown kind $KIND" >&2; exit 2 ;; esac
case "$KIND" in fp4* | share* | wide | piece*) TILE=banz_grouped_mme_tile_fp4_bf16; FORM=fp4_read ;; esac
[ -z "$LINES" ] || { TILE=banz_grouped_mme_lines_fp4_bf16; FORM=fp4_read; export LINES_MERGE=1; }
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "grouped_mme $LIST"
CC="$TPC_CLANG -march=gaudi2 -O2 -Wall -Wextra -Werror -I$K/src -I$K/common"
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/$TILE.c" -o tile.o &
$CC -c "$K/src/banz_mme_dsa_softmax_bf16.c" -o softmax.o &
# shellcheck disable=SC2086
$CC $DEFS -c "$K/src/banz_piece_attn_bf16.c" -o piece.o &
$CC -c "$K/src/banz_grouped_mme_pairs_fp4_bf16.c" -o pairs.o &
CXX="g++ -O2 -std=c++20 -Wall -Wextra -Werror -I$K/tests/flash_rows4 -I$K/../engine/include"
$CXX -c "$K/../engine/src/native_mme_desc.cpp" -o desc.o &
$CXX -c "$K/../engine/src/mme_cache.cpp" -o cache.o &
$CXX -c "$T/test_grouped_mme.cpp" -o test.o
for job in $(jobs -p); do wait "$job"; done
g++ -o test_grouped_mme test.o desc.o cache.o -ldl
[ "$KIND" != wide ] || export WINDOW_TILE=1
ROWS=""; case "$LIST" in lines_wide) ;; *piece*) ROWS=piece ;; *share[248]) ROWS="${LIST##*share}" ;; share* | lines_*) ROWS=16 ;; esac; export ROWS PIECE_KERNEL=piece.o PAIRS_KERNEL=pairs.o
export LD_LIBRARY_PATH="$NUMERICS" SIM FORM REF="$K/tests/ring_attn/ref_ring_attn.py"
rm -rf case.* data.*
one() {  # <seed> <scratch MiB> <case>
  local d="data.$3.$1.$2"; mkdir -p "$d"
  python3 -I "$REF" make "$3" "$1" "$d" "$FORM"
  if [ "$2" = short ]; then SHORT=1 ./test_grouped_mme "$SIM" tile.o softmax.o "$d" 46 piece
  elif [ "$2" = stale ]; then ./test_grouped_mme "$SIM" tile.o softmax.o "$d" 40 stale
  else ./test_grouped_mme "$SIM" tile.o softmax.o "$d" "$2" ${ROWS:+"$ROWS"} && python3 -I "$REF" check "$3" "$1" "$d" "$FORM"; fi
  rm -rf "$d"
}
export -f one
# Seed 0 with room for the plan's own tiles, seed 1 with room for the smallest ones only.
python3 -I "$REF" list "$LIST" | awk '{print $3}' | sort -u |
  awk -v all="$ALL" -v least="${ROWS:+40}${WINDOW_TILE:+40}" '{print 0, 40, $1} all {print 1, least ? least : 9, $1}' > lines
[ "$KIND" != piece ] || printf '%s\n' "0 short whole_full" >> lines
# The longest chat, and a plan made for shorter rows than the launch finds.
[ "$ALL" = 0 ] || [ -n "$ROWS" ] || [ "$KIND" = wide ] || printf '%s\n' "0 40 full_4cards_131072" "0 stale full_1card_mixed" >> lines
# The fp4 list holds the longest chat already: one line a case, two would share a folder and a case file.
sort -u -o lines lines
SIM_RAN=$(wc -l < lines)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P "${JOBS:-8}" -L 1 bash -c 'one "$0" "$1" "$2" > "case.$2.$0.$1" 2>&1 || true' < lines
grep -HE "^case|^cycles|VIOLATION|terminate|abort|Error" case.* | sort
if [ "$ALL" = 1 ]; then sim_verdict "grouped_mme $LIST" all; else sim_verdict_some_diff "grouped_mme $LIST"; fi
