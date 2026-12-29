#!/usr/bin/env bash
# The desk's tests without a card, in parts side by side: about 15 s.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
out="$(mktemp -d)"; n=0
part() { n=$((n + 1)); nice -n 10 taskset -c 80-83 timeout 60 python3 -B -m pytest -q -p no:cacheprovider "$@" > "$out/$n" 2>&1 < /dev/null & }
part tests/test_seat.py -k "gives or running"; part tests/test_seat.py -k "hang or kills"; part tests/test_seat.py -k "operational or live"; part tests/test_search.py; part tests/test_launch_list.py
bad=0; for j in $(jobs -p); do wait "$j" || bad=1; done
for f in "$out"/*; do /usr/bin/tail -n "${1:-12}" "$f"; done; rm -r "$out"; [ $bad = 0 ] && echo "ALL GREEN" || echo RED; exit $bad
