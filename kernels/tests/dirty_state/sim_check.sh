#!/usr/bin/env bash
# Another check of this folder's neighbours, unchanged, on a machine that is not clean (dirty_sim.cpp): registers and local
# memories hold what a launch before could have left. For programs that join several steps or stay warm over launches of
# other sizes. In the current folder (CTest: dirty_state_sim_<check>.<kind>). No card, no devices.
# sim_check.sh leak | leak_clean | <check>.<kind> [<shard> <of>]
#   <check>.<kind>  what ../<check>/sim_check.sh <kind> says, with the dirty machine: every case EQUAL
#   leak            a kernel that uses leftovers (leak.c): its 3 kinds must differ, the one that uses none must not
#   leak_clean      the same on the vendor's clean machine: all 4 EQUAL, which is why no other check could see such a fault
set -euo pipefail
KIND="${1:?kind}"
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; K="$(cd "$T/../.." && pwd)"
# shellcheck source=../sim_common.sh
. "$K/tests/sim_common.sh"
sim_require "dirty_state $KIND"
g++ -O2 -std=c++17 -Wall -Wextra -Werror -shared -fPIC -o libdirty_sim.so "$T/dirty_sim.cpp" -ldl
export DIRTY_SIM_REAL="$SIM" DIRTY_SIM_SEED="${DIRTY_SIM_SEED:-1}"

leak() {  # <seed of the machine> <EQUAL lines wanted>
  local b c
  "$TPC_CLANG" -march=gaudi2 -O2 -DDIRTY_LEAK_CLEAN -c "$T/leak.c" -o clean.o
  "$TPC_CLANG" -march=gaudi2 -O2 -Wno-uninitialized -c "$T/leak.c" -o leak.o
  "$TPC_CLANG" -march=gaudi2 -O2 -Wno-uninitialized -DDIRTY_LEAK_REGISTER -c "$T/leak.c" -o leak_register.o
  g++ -O2 -std=c++17 -Wall -Wextra -Werror -I"$K/tests/flash_rows4" -o test_leak "$T/test_leak.cpp" -ldl
  for c in $(./test_leak); do
    b=leak.o; [ "$c" != register ] || b=leak_register.o
    DIRTY_SIM_SEED="$1" LD_LIBRARY_PATH="$NUMERICS" ./test_leak ./libdirty_sim.so clean.o "$b" "$c" 0 > "case.$c" 2>&1 || true
  done
  cat case.*
  sim_verdict "dirty_state $KIND" "$2" && grep -q " EQUAL$" case.nothing
}
case "$KIND" in leak) leak 1 1; exit ;; leak_clean) leak 0 4; exit ;; esac

# The neighbour's script finds its files from its own place: a copy of the test folder beside links to the sources, in
# which only the simulator's path is another.
if [ "${SIM_BUILD_DIR:-}" != "$PWD" ]; then  # the cover entry lists its shards in the build folder itself: it is kept
  rm -rf tree run; mkdir -p tree/kernels run
  ln -s "$K/src" "$K/common" tree/kernels/; ln -s "$K/../engine" tree/engine; ln -s "$K/../tools" tree/tools; ln -s "$K/../tpc_kernels" tree/tpc_kernels
  cp -r "$K/tests" tree/kernels/tests
  sed -i "s|^SIM=.*|SIM=$PWD/libdirty_sim.so|" tree/kernels/tests/sim_common.sh
  grep -q "^SIM=$PWD/libdirty_sim.so$" tree/kernels/tests/sim_common.sh
fi
S="$PWD/tree/kernels/tests/${KIND%.*}/sim_check.sh"; cd run
[ -z "${SIM_BUILD_DIR:-}" ] || export SIM_BUILD_DIR="$SIM_BUILD_DIR/run"  # a shard: the build entry's own run folder
# 13,224 cases take hours: here every row, list and query size of its control's forms, once.
[ "$KIND" != key_score_reduce.v2 ] || export FILTER="${FILTER:-_q2_(dense|outer|nvalid)_(norm|spec)$}" SEEDS="${SEEDS:-0}"
# The rows, budgets and cuts of the key lists once, chats up to 131,072 tokens: registers do not depend on more of them.
[ "$KIND" != key_list_squeeze.equal ] || export FILTER="${FILTER:-_(1100|14336|131072)_(1|2|3|6|48|50)_}" SEEDS="${SEEDS:-0}"
exec bash "$S" "${KIND##*.}" "${@:2}"  # a shard: <i> <of>
