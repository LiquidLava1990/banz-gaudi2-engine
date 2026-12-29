#!/usr/bin/env bash
# What go_mg6.sh and back_mg6.sh share. MG_RELEASE and MG_CONF: another folder and config (the rehearsal).
R="${MG_RELEASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"; CONF="${MG_CONF:-$R/mg6.json}"  # the folder these scripts lie in
MEM_ROOM="${MG_MEM_ROOM:-/opt/banz-work}"  # another one: the test of room
plan() { python3 -I "$R/tools/mg_plan.py" "$CONF" "$R" "$@" < /dev/null; }
fact() { plan fact "$1"; }
loud() { { echo "!!!!!!!!!!!!!!!!!!!!"; echo "!!! $*"; echo "!!!!!!!!!!!!!!!!!!!!"; } >&2; }
there() { docker inspect "$1" --format x > /dev/null 2>&1; }
running() { [[ "$(docker inspect "$1" --format '{{.State.Running}}' 2>/dev/null)" == true ]]; }
[[ -s "$CONF" ]] || { echo "refuse: no config $CONF" >&2; exit 3; }
NAME="$(fact name)"; read -ra MODULES <<< "$(fact copies.module)"; read -ra PORTS <<< "$(fact copies.port)"
CARDS="$(fact cards)"; LOGS="$(fact logs)"; MODEL="$(fact model)"; FRONT="$(fact router.port)"
read -ra OLD <<< "$(fact before.names)"; read -ra OLD_PORTS <<< "$(fact before.ports)"; PARKED="$(fact before.parked)"  # Qwen4's copies, and releases mg1 to mg5 with their routers
WAS="$LOGS/before.txt"  # the old containers that ran when go began
of_old() {  # of_old <what> <names|ports|front>: one group of the old ones
  python3 -I -c 'import json, sys
for g in json.load(open(sys.argv[1]))["before"]:
    if g["what"] == sys.argv[2]: v = g[sys.argv[3]]; print(*(v if isinstance(v, list) else [v]))' "$CONF" "$1" "$2" < /dev/null
}

wait_ready() {  # wait_ready <container> <port> <seconds> [<runner log>]: a runner that says [FAIL] would be started again and again
  local end=$(( SECONDS + $3 ))
  while (( SECONDS < end )); do
    running "$1" || { echo "$1 ended before it was ready" >&2; return 1; }
    [[ -n "${4:-}" ]] && grep -a -m1 "^\[FAIL\]" "$4" >&2 && return 1
    curl -sf -m 3 "http://127.0.0.1:$2/ready" > /dev/null 2>&1 && return 0
    sleep 1
  done
  echo "$1 was not ready after $3 s" >&2; return 1
}
stop_box() {  # a copy ends within 60 s, or our own container is killed
  running "$1" || return 0
  docker stop -t 60 "$1" > /dev/null 2>&1
  running "$1" && docker kill "$1" > /dev/null 2>&1
  running "$1" && { loud "$1 STILL RUNS AFTER A KILL"; return 1; }; return 0
}
used_cards() { hl-smi -Q module_id,memory.used -f csv,noheader,nounits < /dev/null | awk -F', *' -v w=" ${*:-${MODULES[*]}} " 'index(w, " " $1 " ") && $2 > 2000 {print $1}' | xargs; }
cards_empty() {  # cards_empty <seconds> [<module>]: ours, or that one
  [[ "$CARDS" == True ]] || return 0
  local end=$(( SECONDS + $1 )); shift
  until [[ -z "$(used_cards "$@")" ]]; do (( SECONDS < end )) || { echo "cards $(used_cards "$@") still hold memory" >&2; return 1; }; sleep 1; done
}
operational() {  # every card of ours says Operational
  [[ "$CARDS" == True ]] || return 0
  local d m bus st
  for m in "${MODULES[@]}"; do
    for d in /sys/class/accel/accel[0-9]*; do [[ "$(cat "$d/device/module_id")" == "$m" ]] && bus="$(basename "$(readlink -f "$d/device")")"; done
    st="$(hl-smi -q -i "$bus" 2>/dev/null < /dev/null | awk -F: '/Module status/ {gsub(/ /, "", $2); print $2}')"
    [[ "$st" == Operational ]] || { echo "card $m ($bus) is '$st', not Operational" >&2; return 1; }
  done
}
no_locks() (  # no_locks <command...>: runs it without this shell's open files past 2: what it leaves behind must not keep a card's lock
  local f n; for f in /proc/"$BASHPID"/fd/*; do n="${f##*/}"; (( n > 2 && n < 255 )) && eval "exec $n>&-"; done
  exec "$@"
)
room() {  # whole memory blocks for the card driver on node 1, where cards 4 to 7 are; a child holds them for 60 s, while the card opens
  [[ "$CARDS" == True ]] || return 0
  no_locks timeout 150 python3 -I "$MEM_ROOM" --strict --hold 60 3 1 < /dev/null
}
drop_ours() {  # stops the copies and the router of this release and removes them, their logs kept
  local n bad=0
  for n in "$NAME-router" "${MODULES[@]/#/$NAME-m}"; do
    there "$n" || continue
    stop_box "$n" || { bad=1; continue; }
    docker logs "$n" > "$LOGS/$n.$(date +%m%d_%H%M%S).server.log" 2>&1; docker rm "$n" > /dev/null || bad=1
  done; return "$bad"
}
