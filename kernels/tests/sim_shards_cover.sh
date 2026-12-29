#!/usr/bin/env bash
# The sharded kernel simulator checks must run exactly the cases the whole check runs: none missing, none twice, no empty
# shard. No simulator, no card: it only lists the case lines.
#   sim_shards_cover.sh <check> <kind> <of>   lists "sim_check.sh <kind>" (every case) and "sim_check.sh <kind> <i> <of>" for
#       i = 1 .. of (SIM_LIST=1: the lines that shard would run, nothing runs) and compares them
#   sim_shards_cover.sh control               the comparison itself: a case dropped from a shard, a case in two shards and an
#       empty shard must each be refused, a whole cover must pass (the verdict can see what it is there for)
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# sim_cover_verdict <full list> <shard list>...: 0 when the shard lists together hold every line of the full list exactly once
# and every shard holds one; else prints what is wrong and returns 1.
sim_cover_verdict() {
  local full="$1" shard n=0 bad=0 report; shift
  cat "$@" | sort > cover.all.sorted
  sort "$full" > cover.full.sorted
  for shard in "$@"; do
    n=$((n + 1))
    [ -s "$shard" ] || { echo "COVER shard $n is empty"; bad=1; }
  done
  [ -s "$full" ] || { echo "COVER the whole check lists no case"; bad=1; }
  report="$({
    comm -23 cover.full.sorted cover.all.sorted | awk 'NR <= 5 {print "COVER missing: " $0}'
    uniq -d cover.all.sorted | awk 'NR <= 5 {print "COVER run twice: " $0}'
    comm -13 cover.full.sorted cover.all.sorted | uniq | awk 'NR <= 5 {print "COVER not in the whole check: " $0}'
  })"
  rm -f cover.all.sorted cover.full.sorted
  [ -z "$report" ] || { echo "$report"; bad=1; }
  return "$bad"
}

# A cover of 12 lines in 3 shards, then three plants; each plant must be refused.
sim_cover_control() {
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do echo "0 case_$i"; done > full.txt
  awk '(NR - 1) % 3 == 0' full.txt > s1.txt; awk '(NR - 1) % 3 == 1' full.txt > s2.txt; awk '(NR - 1) % 3 == 2' full.txt > s3.txt
  sim_cover_verdict full.txt s1.txt s2.txt s3.txt > /dev/null || { echo "COVER control: a whole cover was refused"; return 1; }
  sed 1d s2.txt > s2_short.txt
  ! sim_cover_verdict full.txt s1.txt s2_short.txt s3.txt > /dev/null || { echo "COVER control: a missing case passed"; return 1; }
  { cat s3.txt; head -1 s1.txt; } > s3_twice.txt
  ! sim_cover_verdict full.txt s1.txt s2.txt s3_twice.txt > /dev/null || { echo "COVER control: a case run twice passed"; return 1; }
  : > s3_empty.txt; cat s3.txt >> s1.txt
  ! sim_cover_verdict full.txt s1.txt s2.txt s3_empty.txt > /dev/null || { echo "COVER control: an empty shard passed"; return 1; }
  echo "COVER control: a missing case, a case twice and an empty shard are refused, a whole cover passes"
}

# The verdict wants as many case lines as lines ran, so a case that died without a line fails it. sim_run_cases tells the verdict
# how many ran through SIM_RAN, a variable: it must run in the shell that calls the verdict, never as the end of a pipeline.
sim_run_guard_control() {
  local bad
  bad="$(grep -n '| *sim_run_cases' "$T"/*/sim_check.sh || true)"
  [ -z "$bad" ] || { echo "GUARD sim_run_cases at the end of a pipeline loses SIM_RAN: $bad"; return 1; }
  # shellcheck source=sim_common.sh
  . "$T/sim_common.sh"
  mkdir -p guard; ( cd guard
    rm -f case.*; SIM_PHASE=run; SIM_SHARD=1; SIM_OF=1; JOBS=2
    sim_run_cases 'echo "case $0 EQUAL" > case.$0' < <(printf 'a\nb\nc\n')
    [ "$SIM_RAN" -eq 3 ] || { echo "GUARD sim_run_cases ran $SIM_RAN lines of 3"; exit 1; }
    sim_verdict guard all > /dev/null || { echo "GUARD a run with every case line failed"; exit 1; }
    rm -f case.b
    ! sim_verdict guard all > /dev/null || { echo "GUARD a case without a case line passed"; exit 1; }
  ) || return 1
  echo "GUARD a case that printed no case line fails the verdict; no sim_check.sh ends a pipeline in sim_run_cases"
}

if [ "${1:-}" = control ]; then sim_cover_control && sim_run_guard_control; exit $?; fi
CHECK="${1:?usage: sim_shards_cover.sh <check> <kind> <of> | control}"; KIND="${2:?kind}"; OF="${3:?of}"
[[ "$OF" =~ ^[0-9]+$ ]] && [ "$OF" -ge 2 ] || { echo "of must be 2 or more, got $OF" >&2; exit 2; }
SCRIPT="$T/$CHECK/sim_check.sh"
COSTS_OF="$CHECK"; [[ "$KIND" != *.* ]] || COSTS_OF="${KIND%.*}"  # dirty_state runs <check>.<kind>: that check's seconds
[ -f "$SCRIPT" ] || { echo "no $SCRIPT" >&2; exit 2; }
unset SIM_BUILD_DIR
SIM_LIST=1 bash "$SCRIPT" "$KIND" > full.txt   # builds the test binary here, once; the shards below list with it
shards=()
for i in $(seq 1 "$OF"); do
  SIM_LIST=1 SIM_BUILD_DIR="$PWD" bash "$SCRIPT" "$KIND" "$i" "$OF" > "shard.$i.txt"
  shards+=("shard.$i.txt")
done
sim_cover_verdict full.txt "${shards[@]}"
# Packed by the seconds of sim_costs.tsv (a case not in it counts 5, as in sim_shard_lines), the heaviest shard is at most the
# longest single case above the lightest: the shards are about equally long.
read -r lightest heaviest longest < <(awk -v costs="$T/sim_costs.tsv" -v check="$COSTS_OF" '
  BEGIN { while ((getline row < costs) > 0) { split(row, f, "\t"); if (f[1] == check) sec[f[2]] = f[3] + 0 } }
  { n = split($0, w, " "); c = (w[n] in sec) ? sec[w[n]] : 5; load[FILENAME] += c; if (c > top) top = c }
  END { lo = -1; hi = 0; for (s in load) { if (lo < 0 || load[s] < lo) lo = load[s]; if (load[s] > hi) hi = load[s] }
        print lo, hi, top }' "${shards[@]}")
[ $((heaviest - lightest)) -le "$longest" ] ||
  { echo "COVER $CHECK $KIND: shards are uneven: $lightest to $heaviest s, the longest case is $longest s"; exit 1; }
echo "COVER $CHECK $KIND: $(wc -l < full.txt) cases in $OF shards of $lightest to $heaviest s (longest case $longest s), every case once"
