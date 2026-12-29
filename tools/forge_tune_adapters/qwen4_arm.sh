#!/usr/bin/env bash
# qwen4_arm.sh <card> <port> <stage> <out> <tag> <steps> [NAME=value ...]: one arm of the forge tuner (banz_forge.py
# tune) on a one card Qwen4 copy. The tuner starts it inside the card frame of queue_card<card>.sh (live down, card
# empty). The engine runs live's container settings and live's release wrapper with runner, library and kernel folders
# moved to the stage, plus the arm's switches. Steps, comma separated: speed:<context>:<answer tokens> (q4eight speed
# client, 1 to 8 chats) and long:<chats> (the 36 long cases at that many chats at once, q4eight long client).
# Results: <out>/<tag>/speed.json, <out>/<tag>/long_<chats>/summary.json, logs in <out>/<tag>/logs.
# Boot, stop and live's command come from eight_lib.sh (sourced, not changed); q4cl_check.py reads the runner log.
# Exit 3: a hang, a client past its time, or a card that keeps memory (live stays down; the queue script brings it back
# checked). 4: the log does not confirm a switch. 1: any other fault. 0: every step ran. 143: SIGTERM from the tuner
# (the client is ended and the EXIT trap stops the container). Client limits: FORGE_SPEED_S, FORGE_LONG_S (the tuner).
set -uo pipefail
ROOT="/opt/banz-work"
Q4E="${ROOT}/speed4-q4eight"
CHECK="${ROOT}/speed4-ds8u/core_l3/q4cl_check.py"
# shellcheck source=/dev/null
source "${Q4E}/eight_lib.sh"
[ "$#" -ge 6 ] || { echo "usage: qwen4_arm.sh <card> <port> <stage> <out> <tag> <steps> [NAME=value ...]"; exit 1; }
N="$1"; PORT="$2"; STAGE="$3"; OUT="$4"; TAG="$5"; STEPS="$6"; shift 6
LIVE="banz-f1-qwen4-m${N}"; LIVE_PORT=$((18280 + N)); NAME="speed4-card${N}-test"; URL="http://127.0.0.1:${PORT}"
HERE="${ROOT}"  # eight_lib mounts HERE read only: the stage, the wrapper copy and the clients lie under it
WRAP="${OUT}/wrap_stage.sh"
KDIR="tpc_elfs_q4"
REL=""

write_wrap() {  # live's release wrapper with runner, library folder and kernel folder moved to the stage: 4 lines
  REL="$(docker inspect "${LIVE}" --format '{{json .Config.Cmd}}' | grep -oE '/opt/banz-f1/releases/[^"]+/rc_wrap\.sh' | head -1)"
  [ -f "${REL}" ] || { echo "no release wrapper in the command of ${LIVE}"; return 1; }
  [ -f "${STAGE}/bin/banz_engine" ] && [ -d "${STAGE}/${KDIR}" ] || { echo "stage ${STAGE} lacks bin/banz_engine or ${KDIR}"; return 1; }
  # Written again for every arm from today's release wrapper, so an old copy never outlives a live release change.
  sed -e "s#^export BANZ_QWEN4_RUNNER_BIN=.*#export BANZ_QWEN4_RUNNER_BIN=\"${STAGE}/bin/banz_engine\"#" \
      -e "s#^export BANZ_QWEN4_LIB_DIR=.*#export BANZ_QWEN4_LIB_DIR=\"${STAGE}/bin\"#" \
      -e "s#^export LD_LIBRARY_PATH=\"#&${STAGE}/bin:#" \
      -e "s#\${RC_DIR}/tpc_elfs#${STAGE}/${KDIR}#g" "${REL}" > "${WRAP}"
  chmod +x "${WRAP}"
  [ "$(diff "${REL}" "${WRAP}" | grep -c '^>')" = 4 ] || { echo "the wrapper copy changed other than 4 lines"; rm -f "${WRAP}"; return 1; }
}

check_release() {  # live's version, read from its container, must be the release the tuner took as its base
  [ -n "${FORGE_BASE_RELEASE:-}" ] || { echo "FORGE_BASE_RELEASE is not set"; return 1; }
  [[ "${REL}" == */releases/"${FORGE_BASE_RELEASE}"/rc_wrap.sh ]] \
    || { echo "live ${LIVE} runs ${REL}, the tuner's base is ${FORGE_BASE_RELEASE}"; return 1; }
}

named_paths() {  # every /mnt path in live's command and env, the arm's changes, the wrapper copy and the wrapper it calls
  local deploy
  deploy="$(grep -oE '/opt/banz-f1/deploy/[A-Za-z0-9_.-]+\.sh' "${WRAP}" | sort -u)"
  { docker inspect "${LIVE}" --format '{{range .Config.Cmd}}{{println .}}{{end}}{{range .Config.Env}}{{println .}}{{end}}'
    printf '%s\n' "$@"; cat "${WRAP}" ${deploy}; } \
    | grep -oE "${ROOT}/[^\"'\$ :,;){}]+|/mnt/[^\"'\$ :,;){}]+" | sed 's#/$##' | sort -u
}

check_named_paths() {  # a folder that is missing or not mounted fails here, before the card is used
  local p bad=0
  while IFS= read -r p; do
    case "${p}" in
      /data/models/*|"${ROOT}"/*) [ -e "${p}" ] || { echo "missing: ${p}"; bad=1; } ;;
      *) echo "not mounted in the arm: ${p}"; bad=1 ;;
    esac
  done < <(named_paths "$@")
  return "${bad}"
}

CHILD=""
term() {  # SIGTERM from the tuner (arm past its limit): end the client too, then the EXIT trap stops the container
  [ -n "${CHILD}" ] && kill -TERM "${CHILD}" 2>/dev/null
  exit 143
}
trap term TERM

run_step() {  # run_step <kind> <a> <b>: 0 fine, 3 past its time, 1 fault; clients in the background so TERM reaches them
  local kind="$1" a="$2" b="$3" rc
  case "${kind}" in
    speed) timeout "${FORGE_SPEED_S}" python3 -I "${Q4E}/speed_client.py" "${URL}" "${OUT}/${TAG}/speed.json" \
             "${a}" "${b}" </dev/null > "${OUT}/${TAG}/speed.txt" 2>&1 & ;;
    long) timeout "${FORGE_LONG_S}" python3 -I "${Q4E}/eight_client.py" "${GATE}" "${TOOLS}" "${URL}" "${a}" all \
            "${OUT}/${TAG}/long_${a}" </dev/null > "${OUT}/${TAG}/long_${a}.txt" 2>&1 & ;;
    *) echo "unknown step ${kind}"; return 1 ;;
  esac
  CHILD=$!; wait "${CHILD}"; rc=$?; CHILD=""
  echo "--- ${TAG} ${kind} ${a} code ${rc} at $(date '+%H:%M:%S')"
  [ "${rc}" = 124 ] && return 3
  [ "${rc}" = 0 ] || return 1
}

run_steps() {
  local step kind a b rc list
  IFS=, read -r -a list <<< "${STEPS}"
  for step in "${list[@]}"; do
    IFS=: read -r kind a b <<< "${step}"
    run_step "${kind}" "${a}" "${b:-}"; rc=$?
    [ "${rc}" = 0 ] || return "${rc}"
  done
}

mkdir -p "${OUT}/${TAG}"
write_wrap || exit 1
check_release || exit 1
check_named_paths "$@" || exit 1
if [ "${FORGE_ARM_DRY:-0}" = 1 ]; then  # no card: the wrapper copy and live's command with the arm's changes, nothing started
  diff "${REL}" "${WRAP}"
  cmd=(); live_command "word:${REL}|${WRAP}" "$@" || exit 1
  echo "DRY ${TAG}: ${#cmd[@]} command words, port ${PORT}, steps ${STEPS}, changes: $*"
  exit 0
fi
: "${FORGE_SPEED_S:?set by the tuner (qwen4.py STEP_S)}" "${FORGE_LONG_S:?set by the tuner (qwen4.py STEP_S)}"
trap '[ -n "$(docker ps -aq -f "name=^${NAME}$")" ] && stop_test' EXIT
boot "${TAG}" "word:${REL}|${WRAP}" "$@" || { echo "=== ${TAG} did not come up"; exit 1; }
run_steps; code=$?
docker logs "${NAME}" > "${OUT}/${TAG}/server_stdout.txt" 2>&1
stop_test
trap - EXIT
LOG="$(ls "${OUT}/${TAG}/logs/"*runner*.log 2>/dev/null | head -1)"
python3 -I -B "${CHECK}" "${LOG}" "$@" "RUNNER_BIN=${STAGE}/bin/banz_engine" </dev/null > "${OUT}/${TAG}/check.txt" 2>&1
check=$?
echo "=== ${TAG}: steps ${code}, check ${check}: $(tail -1 "${OUT}/${TAG}/check.txt")"
if [ "${check}" = 3 ] || [ "${code}" = 3 ]; then exit 3; fi
[ "${code}" = 0 ] || exit 1
[ "${check}" = 0 ] || exit 4
exit 0
