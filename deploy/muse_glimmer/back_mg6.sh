#!/usr/bin/env bash
# back_mg6.sh [--mg5 | --mg4 | --mg3 | --mg2 | --mg1 | --qwen4 | --fault]: Muse-Glimmer's release mg6 off its cards, and back what ran before it.
#   (none), --fault  starts what ran when go_mg6.sh began: release mg5 (or an older one) with its router, or Qwen4's copies on these cards (nothing ran: nothing starts)
#   --qwen4          starts Qwen4's copies on these cards, also when Qwen4 is parked (speed4-orch/qwen4_parked, Beau 12-26 12:06 AM)
#   --mg5, --mg4, --mg3, --mg2, --mg1  starts that release's kept containers
# The kept containers start with their own settings. One whose card somebody else holds stays off and is named. Exit: 0 done, 2 a person must look.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/mg_lib.sh"
WHAT="${1:-}"; case "$WHAT" in ""|--fault|--qwen4|--mg1|--mg2|--mg3|--mg4|--mg5) ;; *) echo "usage: $0 [--mg5 | --mg4 | --mg3 | --mg2 | --mg1 | --qwen4]" >&2; exit 2;; esac
mkdir -p "$LOGS"; bad=0; trap '' HUP
drop_ours || bad=1
back=(); [[ -s "$WAS" ]] && mapfile -t back < <(grep . "$WAS")
[[ "$WHAT" == --qwen4 ]] && read -ra back <<< "$(of_old Qwen4 names)"
[[ "$WHAT" == --mg[12345] ]] && read -ra back <<< "$(of_old "${WHAT#--}" names)"
if (( ${#back[@]} == 0 )); then
  echo "BACK: mg6 is off; nothing ran before$([[ -e "$PARKED" ]] && echo " (Qwen4 is parked)"), none started; --mg5, --mg4, --mg3, --mg2, --mg1 or --qwen4 starts one"; exit $(( bad * 2 ))
fi
cards_empty 120 || { loud "THE CARDS ARE NOT FREE, nothing started"; exit 2; }
started=()
for n in "${back[@]}"; do
  running "$n" && { started+=("$n"); continue; }
  there "$n" || { loud "$n IS GONE"; bad=1; continue; }
  card="${n##*-m}"; if [[ "$card" =~ ^[0-9]+$ ]]; then
    cards_empty 5 "$card" || { loud "CARD $card IS HELD, $n stays off"; bad=1; continue; }
    room || echo "no memory blocks made, starting all the same" >&2
  fi
  docker start "$n" > /dev/null && started+=("$n") || { loud "$n DID NOT START"; bad=1; }
done
for i in "${!OLD[@]}"; do
  [[ " ${started[*]:-} " == *" ${OLD[i]} "* ]] || continue
  if wait_ready "${OLD[i]}" "${OLD_PORTS[i]}" 360; then echo "${OLD[i]} is ready"; else loud "${OLD[i]} IS NOT READY"; bad=1; fi
done
(( bad == 0 )) && { : > "$WAS"; echo "BACK: serves again: ${started[*]}"; exit 0; }
exit 2
