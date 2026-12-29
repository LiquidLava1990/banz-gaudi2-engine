#!/usr/bin/env bash
# price_test.sh <build folder> <ctest log> <out file>: writes down that core_decoder_together_price was green on this build, with the sums of the build's engine;
# go_mg6.sh holds them against the release's. The build must be up to date (ninja: no work to do) before the test runs.
set -euo pipefail
B="${1:?}"; LOG="${2:?}"; OUT="${3:?}"; T=core_decoder_together_price
no() { echo "refuse: $*" >&2; exit 1; }
grep -qE "Test +#[0-9]+: $T \.+ +Passed" "$LOG" && grep -q "^100% tests passed" "$LOG" || no "$T is not green in $LOG"
[[ "$LOG" -nt "$B/test_core_decoder_together" ]] || no "the test was built after $LOG"
{ echo "$T: GREEN"; grep -E "#[0-9]+: $T " "$LOG" | tail -n 1; echo "source: $(git -C "$(dirname "$0")" rev-parse HEAD)"
  for n in banz_decoder_serve libbanz_f1.so; do echo "$(sha256sum < "$B/$n" | cut -c1-64)  ./runner/$n"; done; } > "$OUT"
cat "$OUT"
