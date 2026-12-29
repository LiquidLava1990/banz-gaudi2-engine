#!/usr/bin/env bash
# rehearse_go.sh <release folder> <session folder> <new work folder> [a|b|c|d]: without a letter its four parts side by side; go_mg6.sh and back_mg6.sh as they are,
# on real containers without a card. The release's own server and runner answer from written replies; small containers stand in for release mg5 and its router on
# the very address mg6 takes over (d: for mg2 and mg1 too). Every name and port is the rehearsal's own.
set -uo pipefail
R="$(realpath "${1:?}")"; S="$(realpath "${2:?}")"; W="$(realpath -m "${3:?}")"; [[ -e "$W" ]] && { echo "refuse: $W exists" >&2; exit 3; }
if [[ -z "${4:-}" ]]; then
  mkdir -p "$W"; bad=0; pids=(); for x in a b c d; do bash "$0" "$R" "$S" "$W/$x" "$x" > "$W/$x.txt" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || bad=1; done; cat "$W"/[abcd].txt; (( bad == 0 )) && echo "GO REHEARSAL PASS" || echo "GO REHEARSAL FAILS"; exit "$bad"
fi
X="$4"; case "$X" in a) K=314;; b) K=315;; c) K=316;; d) K=317;; *) exit 3;; esac  # the part's own names and ports
mkdir -p "$W/old" "$W/logs"; touch "$W/old/ready"; TOK=/mnt/data1/models/Muse-Glimmer-1.5-30B/tokenizer.json; bad=0
cat > "$W/conf.py" <<'P'
"""The release's config with the rehearsal's names, ports and cores."""
import json, pathlib, sys
release, work, session, x, k = sys.argv[1:6]
k = int(k) * 100
c = json.loads(pathlib.Path(release, "mg6.json").read_text())
c |= {"name": f"musesix-rh{x}", "logs": f"{work}/logs", "cards": False, "memory": "6g", "runner": "/s/mc_standin_runner.sh", "more_env": {"MG_REPLIES": "/log/replies.txt"},
      "more_mounts": ["-v", f"{session}:/s:ro"]}
c["copies"] = [{"module": m["module"], "port": k + 60 + m["module"], "cores": "0-13"} for m in c["copies"]]
c["router"] = {"host": "127.0.0.1", "port": k + 76, "cores": "0-13"}
for g in c["before"]:  # each old release on the address the new one takes, as on the server; Qwen4 on its own
    short = {"Qwen4": "rq", "mg1": "r1", "mg2": "r2", "mg3": "r3", "mg4": "r4", "mg5": "r5"}[g["what"]]
    move = 20 if g["what"] == "Qwen4" else 0
    g["names"] = [f"musesix-{short}{x}-{n.rsplit('-', 1)[1]}" for n in g["names"]]
    g["ports"] = [k + 76 if n.endswith("router") else k + 60 + move + int(n[-1]) for n in g["names"]]
    g["front"] = k + 74 if move else k + 76
c["before"][0]["parked"] = f"{work}/parked"
c["verdicts"] = {"mb7": f"{work}/mb7.out", "mm1": f"{work}/mm1.out", "mc4": f"{work}/mc4.out", "mr2": f"{work}/mr2.out", "same": f"{work}/same.md"}
c |= {"price_test": f"{work}/price.txt"}
pathlib.Path(work, "conf.json").write_text(json.dumps(c, indent=1))
P
python3 -I "$W/conf.py" "$R" "$W" "$S" "$X" "$K" < /dev/null || exit 1
export MG_RELEASE="$R" MG_CONF="$W/conf.json"; IMG="$(python3 -I "$R/tools/mg_plan.py" "$MG_CONF" "$R" fact image < /dev/null)"
replies() { python3 -I "$S/mc_replies.py" "$TOK" "$@" < /dev/null > /dev/null; }
replies "$W/logs/replies.txt" || exit 1
verdicts() {  # every session this release needs, passed
  local s; for s in mm1 mc4 mr2; do echo "VERDICT $s: PASS" > "$W/$s.out"; done; echo "ROUNDING (rehearsal)" > "$W/same.md"
  { for s in speed pause writers loops sizes; do echo "[RULE] $s: PASS, x"; done; echo "VERDICT mb7: PASS"; } > "$W/mb7.out"
  { echo "core_decoder_together_price: GREEN"; grep "  ./runner/" "$R/SHA256SUMS"; } > "$W/price.txt"
}
verdicts
names() { docker ps -a --format '{{.Names}}' | grep "^musesix-$1$X-"; }
up() { local n; for n in $(names "$1"); do docker inspect "$n" --format '{{.State.Running}}'; done | grep -c true; }  # one the quiet guard froze runs too
clean() { local n; for n in $(docker ps -a --format '{{.Names}}' | grep -E "^musesix-r[hq12345]$X-"); do docker rm -f "$n" > /dev/null; done; }
trap clean EXIT
stand_in() {  # stand_in <name> <port> [create]: a container that answers /ready
  local how=(run -d); [[ -n "${3:-}" ]] && how=(create)
  docker "${how[@]}" --init --name "$1" --pull never --network host --memory 1g --cpuset-cpus 0-13 --user "$(id -u):$(id -g)" -v "$W/old:/o:ro" -w /o \
    --entrypoint python3 "$IMG" -m http.server "$2" --bind 127.0.0.1 > /dev/null
}
release_of() { local m; for m in ${3:-5 6 7}; do stand_in "musesix-$1$X-m$m" "${K}6$m" "${2:-}" || exit 1; done; stand_in "musesix-$1$X-router" "${K}76" "${2:-}" || exit 1; }
want() { if [[ "$2" == "$3" ]]; then echo "ok   $1"; else echo "BAD  $1: got $2, want $3"; bad=1; fi; }
part() { local name="$1" log="$W/$1.txt"; shift; "$@" > "$log" 2>&1; rc=$?; }
state() { echo "$rc $(names rh | wc -l) $(up r5)"; }  # exit, boxes of mg6 there, boxes of mg5 that run
release_of r5

if [[ "$X" == a ]]; then
for s in mb7 mm1 mc4 mr2; do
  : > "$W/$s.out"; part gate_none bash "$R/go_mg6.sh" go;                   want "no $s: refused" "$(state)" "3 0 4"
  echo "VERDICT $s: FAIL: exit 5" > "$W/$s.out"; part gate_fail bash "$R/go_mg6.sh" go; want "$s FAIL: refused" "$(state)" "3 0 4"; verdicts
done
echo FAULT > "$W/same.md"; part gate_word bash "$R/go_mg6.sh" go;           want "musesame FAULT: refused" "$(state)" "3 0 4"; verdicts
refused() { part "gate_$1" bash "$R/go_mg6.sh" go; want "$2: refused" "$(state) $(grep -c "^NOT STARTED.*$3" "$W/gate_$1.txt")" "3 0 4 1"; verdicts; }  # refused <name> <what is planted> <the reason it must give>
sed -i 's/pause: PASS/pause: FAIL/' "$W/mb7.out";                           refused rule_failed "a rule that failed under a PASS" "did not pass each"
sed -i '/loops/d' "$W/mb7.out";                                             refused rule_short "a rule that was not judged" "did not pass each"
sed -i 's/VERDICT mb7: PASS/VERDICT mb7: FAIL: exit 124/' "$W/mb7.out";     refused rule_exit "a session that ended otherwise" "session mb7 has no PASS"
rm "$W/price.txt";                                                          refused test_none "no word of the price test" "is not green"
sed -i '1s/GREEN/RED/' "$W/price.txt";                                      refused test_red "a red price test" "is not green"
sed -i '/libbanz_f1/s/^./x/' "$W/price.txt";                                refused test_lib "a price test on another library" "another build's libbanz_f1.so"
sed -i '/banz_decoder_serve/s/^./x/' "$W/price.txt";                        refused test_serve "a price test on another engine" "another build's banz_decoder_serve"
part gate_slow bash "$R/go_mg6.sh" go --slow;                               want "a second word is refused" "$(state)" "3 0 4"
part check bash "$R/go_mg6.sh" check;                                       want "check says yes and starts nothing" "$(state)" "0 0 4"
part go bash "$R/go_mg6.sh" go;                                             want "go serves on mg5's address, mg5 off and kept" "$(state) $(names r5 | wc -l)" "0 4 0 4"
want "the restart rule is set" "$(docker inspect musesix-rh$X-m6 --format '{{.HostConfig.RestartPolicy.Name}}')" unless-stopped
want "three engine processes have the settings and no more" "$(grep -c 'engine process has all' "$W/go.txt")" 3
want "/r of three copies and the router is the release" "$(grep -cF ": /r is $R" "$W/go.txt")" 4
want "the two switches are set in the copy" "$(docker inspect musesix-rh$X-m7 --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -cE '^BANZ_CORE_(DECODER_WHOLE_WAVES|DRAFTER_SEAT_SIZES)=1$')" 2
want "answer, stream, tool call: three copies and the router" "$(grep -cE '^\[PROVE\] (answer|stream|tool call): right' "$W/go.txt")" 12
part again bash "$R/go_mg6.sh" go;                                          want "a second go is refused and changes nothing" "$(state)" "3 4 0"
part back bash "$R/back_mg6.sh";                                            want "back by hand: mg5 and its router" "$(state)" "0 0 4"
elif [[ "$X" == b ]]; then
replies "$W/logs/replies.txt.6" "I do not know."
part wrong bash "$R/go_mg6.sh" go;                                          want "a wrong answer on card 6: mg5 serves again" "$(state)" "1 0 4"
echo "no reply file" > "$W/logs/replies.txt.6"
part dead bash "$R/go_mg6.sh" go;                                           want "a runner that does not start: mg5 serves again" "$(state)" "1 0 4"
elif [[ "$X" == c ]]; then
bash "$R/go_mg6.sh" go > "$W/signal.txt" 2>&1 & pid=$!
until grep -q "m5 ready" "$W/signal.txt" || ! kill -0 "$pid" 2>/dev/null; do sleep 0.3; done; kill -TERM "$pid"; wait "$pid"; rc=$?
want "a signal in the middle: mg5 serves again" "$(state)" "1 0 4"
mkdir -p "$W/other"; { cat "$R/mg.env"; echo "BANZ_CORE_DECODER_NOT_THERE=1"; } > "$W/other/mg.env"; cp "$R/STAGE.txt" "$W/other/SHA256SUMS"; cp -r "$R/tools" "$W/other/"  # another folder
sed "s|^R=[^;]*;|R=\"$W/other\";|" "$R/mg_lib.sh" > "$W/lib.sh"; sed -n '/^folder()/,/^}/p; /^engine()/p; /^settings()/,/^}/p' "$R/go_mg6.sh" > "$W/proofs.sh"
part went bash "$R/go_mg6.sh" go;                                           want "go serves" "$(state)" "0 4 0"
ask() { bash -c 'source "$1/lib.sh"; source "$1/proofs.sh"; "${@:2}"' x "$W" "$@"; }
part folder ask folder "musesix-rh$X-m5";                                  want "a copy of another folder is seen" "$rc $(grep -c 'not from' "$W/folder.txt")" "1 1"
part env ask settings "musesix-rh$X-m5" 5;                                 want "an engine that lacks a setting is seen" "$rc $(grep -c 'lacks BANZ_CORE_DECODER_NOT_THERE=1' "$W/env.txt")" "1 1"
grep -v WHOLE_STEPS "$R/mg.env" > "$W/other/mg.env"
part more ask settings "musesix-rh$X-m5" 5;                                want "an engine with a switch too many is seen" "$rc $(grep -c 'has more: BANZ_CORE_DECODER_WHOLE_STEPS=1' "$W/more.txt")" "1 1"
part end bash "$R/back_mg6.sh" --mg5;                                       want "--mg5 by hand" "$(state)" "0 0 4"
else
release_of r2 create; release_of r1 create "4 5 6 7"
part go bash "$R/go_mg6.sh" go;                                             want "go serves" "$(state)" "0 4 0"
part mg2 bash "$R/back_mg6.sh" --mg2;                                       want "--mg2 starts mg2 alone" "$(state) $(up r2)" "0 0 0 4"
for n in $(names r2); do docker stop -t 1 "$n" > /dev/null; done
part mg1 bash "$R/back_mg6.sh" --mg1;                                       want "--mg1 starts mg1 alone" "$(state) $(up r1)" "0 0 0 5"
fi
exit "$bad"
