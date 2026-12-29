#!/usr/bin/env bash
# go_mg6.sh <check|go>: Muse-Glimmer serves on the cards of mg6.json (5, 6, 7), one copy a card, behind one address of its own (release mg6-20261226).
#   check  looks at everything a switch needs and changes nothing.
# Both need session mb7 (this engine and these settings on a card, against mg5) PASS with each of its five rules;
#          PRICE_TEST.txt (price_test.sh): core_decoder_together_price green on a build with this engine's bytes; mm1 PASS (drafts beside a prompt piece change no word), mc4 and mr2 PASS (mg4's own), and ROUNDING as the first word of results/MUSESAME_RESULT.md.
#   go     stops what runs of Qwen4's copies on these cards and of releases mg1 to mg5 (kept, not removed; they hand their address over, mg1 card 4 too),
#          starts the copies one after another and proves each: /r is this folder, its engine process has every setting and no other core switch,
#          its log shows every switch on, a right first answer, a stream, a tool call. Then the router, and the same through it.
#          Any fault: back_mg6.sh puts back what ran before.
# Exit: 0 it serves, 1 a fault and back, 2 a fault and back failed: a person must look, 3 refused, nothing changed.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$H/mg_lib.sh"
MODE="${1:-}"; [[ ("$MODE" == check || "$MODE" == go) && $# == 1 ]] || { echo "usage: $0 <check|go>" >&2; exit 3; }
no() { echo "NOT STARTED, nothing changed: $*" >&2; exit 3; }
mapfile -t SHOWN < <(plan shown)

RULES="speed pause writers loops sizes"  # of session mb7, in the order it says them
price_test() {  # the test is green, and it ran on a build whose engine is this release's
  local f n; f="$(fact price_test)"
  [[ "$(head -n 1 "$f" 2>/dev/null)" == "core_decoder_together_price: GREEN" ]] || no "core_decoder_together_price is not green"
  for n in banz_decoder_serve libbanz_f1.so; do grep -qxF -- "$(grep -F "  ./runner/$n" "$R/SHA256SUMS")" "$f" || no "core_decoder_together_price ran on another build's $n"; done
}
allowed() {  # the verdicts this release needs
  local s f
  price_test
  [[ "$(sed -n 's/^\[RULE\] \([a-z]*\): PASS, .*/\1/p' "$(fact verdicts.mb7)" 2>/dev/null | xargs)" == "$RULES" ]] || no "session mb7 did not pass each of its rules"
  for s in mb7 mm1 mc4 mr2; do f="$(fact "verdicts.$s")"; { grep -qs "^VERDICT $s: PASS" "$f" && ! grep -q "^VERDICT $s: FAIL" "$f"; } || no "session $s has no PASS"; done
  [[ "$(head -n 1 "$(fact verdicts.same)" 2>/dev/null)" == ROUNDING* ]] || no "results/MUSESAME_RESULT.md does not begin with ROUNDING"
}
checks() {
  local p n
  allowed
  ( cd "$R" && sha256sum --quiet -c SHA256SUMS ) || no "$R does not match its SHA256SUMS"
  docker image inspect --format x "$(fact image)" > /dev/null 2>&1 || no "the image is missing"
  for p in pack draft; do [[ -s "$(fact $p)/rank0.bnzw" ]] || no "no weights in $(fact $p)"; done
  grep -q '^BANZ_VERIFY_OK.*"crc32_mode": "full"' "$(fact pack).verify.log" || no "the pack has no full verify"
  [[ -s "$(fact model_dir)/tokenizer.json" ]] || no "no tokenizer"
  for n in "$NAME-router" "${MODULES[@]/#/$NAME-m}"; do there "$n" && no "$n exists: back_mg6.sh first"; done
  for p in "${PORTS[@]}" "$FRONT"; do [[ " $(gives) " == *" $p "* ]] || { ss -Hltn "sport = :$p" | grep -q . && no "port $p is taken"; }; done
  awk '/MemAvailable/ {exit !($2 >= 150*1048576)}' /proc/meminfo || no "under 150 GiB of memory available"
  operational || no "a card is not Operational"
  mkdir -p "$LOGS" || no "no log folder"
}
gives() {  # the ports of the old containers that run: go stops those
  local i; for i in "${!OLD[@]}"; do running "${OLD[i]}" && echo -n "${OLD_PORTS[i]} "; done
}
locks() {  # the cards' locks, as the pair lanes take them; held until this script ends
  local m fd; [[ "$CARDS" == True ]] || return 0
  for m in "${MODULES[@]}"; do exec {fd}>>"$(fact locks)/card$m.lock"; flock -n "$fd" || no "a test session holds card $m"; done
}
quiet() {  # quiet <port>...: no client on the old addresses for 6 s, at most 300 s
  local n p busy still=0
  for n in $(seq 150); do
    busy=""; for p in "$@"; do ss -Htn state established "sport = :$p" | grep -q . && busy="$p"; done
    if [[ -n "$busy" ]]; then still=0; else still=$((still + 1)); fi
    (( still >= 3 )) && return 0; sleep 2
  done; return 1
}
fault() {
  trap '' INT TERM HUP; loud "FAULT: $*"
  docker logs --tail 25 "$NAME-m${AT:-x}" 2>&1 | cut -c1-300 >&2
  bash "$H/back_mg6.sh" --fault && exit 1; exit 2
}
engine() { docker exec "$1" bash -c 'for p in /proc/[0-9]*; do [[ "$(readlink $p/exe)" == /r/runner/banz_decoder_serve ]] && cat "$p/$1"; done | tr "\0" "\n"' x "$2"; }
folder() {  # folder <container>: its /r is this release's folder, read only, and what it reads there are this folder's sums
  local at; at="$(docker inspect "$1" --format '{{range .Mounts}}{{if eq .Destination "/r"}}{{.Source}} {{.RW}}{{end}}{{end}}')"
  [[ "$at" == "$R false" && "$(docker exec "$1" sha256sum /r/SHA256SUMS | cut -c1-64)" == "$(sha256sum < "$R/SHA256SUMS" | cut -c1-64)" ]] ||
    { echo "$1 runs from '$at', not from $R" >&2; return 1; }
  echo "$1: /r is $R"
}
settings() {  # settings <container> <module>: the engine process itself has each line of mg.env, no other core switch, its card, and the config's length
  local have want line bad=0
  have="$(engine "$1" environ | grep -E '^(BANZ_|SCAL_|HABANA_VISIBLE)')"
  want="$(grep -E '^[A-Z]' "$R/mg.env"; echo "BANZ_ALLOWED_MODULES=$2"; echo "HABANA_VISIBLE_MODULES=$2")"
  while read -r line; do grep -qFx -- "$line" <<< "$have" || { echo "the engine of $1 lacks $line" >&2; bad=1; }; done <<< "$want"
  line="$(grep '^BANZ_CORE_' <<< "$have" | grep -vxF -- "$want" | xargs)"; [[ -z "$line" ]] || { echo "the engine of $1 has more: $line" >&2; bad=1; }
  line="$(engine "$1" cmdline)"; grep -qFx -- "$(fact context)" <<< "$line" || { echo "the engine of $1 has another context" >&2; bad=1; }
  (( bad == 0 )) && echo "$1: the engine process has all $(wc -l <<< "$want") settings"; return "$bad"
}
switches() {  # a setting counts as on only when the log says so
  local line bad=0; [[ "$CARDS" == True ]] || { echo "$1: no card, switches not looked at"; return 0; }
  for line in "${SHOWN[@]}"; do grep -qE "$line" "$LOGS/$1.log" || { echo "$1: no log line '$line'" >&2; bad=1; }; done
  (( bad == 0 )) && echo "$1: all ${#SHOWN[@]} switches show in its log"; return "$bad"
}
start_copy() {  # start_copy <module> <port>
  local n="$NAME-m$1" t0=$SECONDS args; AT="$1"
  room || { echo "no memory blocks for card $1" >&2; return 1; }
  : > "$LOGS/$n.log" || return 1
  mapfile -t args < <(plan copy "$1"); (( ${#args[@]} > 30 )) || return 1
  docker run "${args[@]}" > /dev/null && wait_ready "$n" "$2" 300 "$LOGS/$n.log" || return 1
  echo "$n ready on port $2 after $((SECONDS - t0)) s"
  folder "$n" && settings "$n" "$1" && python3 -I "$R/tools/mg_prove.py" "http://127.0.0.1:$2" "$MODEL" < /dev/null && switches "$n"
}
start_router() {
  local args; AT=""; mapfile -t args < <(plan router); (( ${#args[@]} > 20 )) || return 1
  docker run "${args[@]}" > /dev/null && wait_ready "$NAME-router" "$FRONT" 60 || return 1
  folder "$NAME-router" || return 1; sleep 3
  local up; up="$(curl -s -m 3 "http://127.0.0.1:$FRONT/metrics" | sed -n 's/^banz_dp4_router_healthy_backends[^ ]* //p')"
  [[ "$up" == "${#MODULES[@]}" ]] || { echo "the router sees '$up' of ${#MODULES[@]} copies" >&2; return 1; }
  python3 -I "$R/tools/mg_prove.py" "http://127.0.0.1:$FRONT" "$MODEL" < /dev/null
}

checks
running_old=(); for n in "${OLD[@]}"; do running "$n" && running_old+=("$n"); done
echo "checked: $R, cards ${MODULES[*]}, copies on ports ${PORTS[*]}, address port $FRONT; of Qwen4 and mg1 to mg5 run now: ${running_old[*]:-none}"
[[ "$MODE" == check ]] && { [[ -z "$(cards_empty 0 2>&1)" ]] || echo "NOTE: cards $(used_cards) are in use now"; exit 0; }
locks
fronts=(); for what in Qwen4 mg1 mg2 mg3 mg4 mg5; do for n in $(of_old "$what" names); do running "$n" && { fronts+=("$(of_old "$what" front)"); break; }; done; done
if (( ${#fronts[@]} )); then quiet "${fronts[@]}" || no "clients on port ${fronts[*]} for 300 s"; elif ! cards_empty 5; then no "somebody uses the cards"; fi
printf '%s\n' "${running_old[@]}" > "$WAS"
AT=""; trap 'fault "a signal"' INT TERM HUP
for n in "${running_old[@]}"; do stop_box "$n" || fault "$n does not stop"; done
cards_empty 120 || fault "the cards are not free"
for i in "${!MODULES[@]}"; do start_copy "${MODULES[i]}" "${PORTS[i]}" || fault "copy on card ${MODULES[i]}"; done
start_router || fault "the router"
for n in "${MODULES[@]/#/$NAME-m}" "$NAME-router"; do docker update --restart unless-stopped "$n" > /dev/null || fault "restart rule of $n"; done
echo "MUSE-GLIMMER SERVES: port $FRONT, ${#MODULES[@]} copies, after $SECONDS s. Way back: $H/back_mg6.sh"
