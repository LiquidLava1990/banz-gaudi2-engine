#!/usr/bin/env bash
# mg_arm.sh <module> <port> <stage> <out> <tag> <steps> [NAME=value ...]
# Runs one tuning arm for Muse-Glimmer-1.5-30B on a single released card copy (TP1).
# Strictly restricted to Modules 4, 5, 6, and 7. Module 6 receives BANZ_OWNER_RELEASE_CARD6=1.
# Reads /opt/banz-f1/release read-only; never modifies it.
# Steps (comma separated): speed:<context>:<tokens> and long:<chats>.
# Exit codes: 0 ok, 1 fault, 3 hang or card retaining memory, 4 unconfirmed switch, 143 SIGTERM.
# Set FORGE_ARM_DRY=1 to validate arguments and print the docker run plan without touching any card.
set -uo pipefail

REL="${MG_RELEASE:-/opt/banz-f1/release}"
CONF="${MG_CONF:-${REL}/mg6.json}"
BASE_NAME="mg6-abl-20261226"

[ "$#" -ge 6 ] || { echo "usage: mg_arm.sh <module> <port> <stage> <out> <tag> <steps> [NAME=value ...]" >&2; exit 1; }
N="$1"; PORT="$2"; STAGE="$3"; OUT="$4"; TAG="$5"; STEPS="$6"; shift 6

case "${N}" in
  4|5|6|7) ;;
  *) echo "refused: module '${N}' is not allowed; allowed modules are 4, 5, 6, 7" >&2; exit 1 ;;
esac

if [ -n "${FORGE_CARD:-}" ] && [ "${FORGE_CARD}" != "${N}" ]; then
  echo "refused: FORGE_CARD='${FORGE_CARD}' does not match module '${N}'" >&2
  exit 1
fi

case "${PORT}" in
  ''|*[!0-9]*) echo "refused: port '${PORT}' must be numeric" >&2; exit 1 ;;
esac

if [ -n "${FORGE_BASE_RELEASE:-}" ] && [ "${FORGE_BASE_RELEASE}" != "${BASE_NAME}" ]; then
  echo "refused: FORGE_BASE_RELEASE='${FORGE_BASE_RELEASE}' does not match '${BASE_NAME}'" >&2
  exit 1
fi

for kv in "$@"; do
  case "${kv}" in
    BANZ_ALLOWED_MODULES=*|HABANA_VISIBLE_MODULES=*|BANZ_OWNER_RELEASE_CARD6=*)
      echo "refused: locked switch cannot be overridden: ${kv}" >&2
      exit 1
      ;;
    [A-Z]*=*)
      key="${kv%%=*}"
      case "${key}" in
        *[!A-Z0-9_]*) echo "refused: invalid switch name in '${kv}'" >&2; exit 1 ;;
      esac
      ;;
    *) echo "refused: override must be NAME=value, got '${kv}'" >&2; exit 1 ;;
  esac
done

[ -f "${CONF}" ] || { echo "missing release config: ${CONF}" >&2; exit 1; }
[ -f "${REL}/mg.env" ] || { echo "missing release env: ${REL}/mg.env" >&2; exit 1; }
[ -f "${REL}/mg_lib.sh" ] || { echo "missing release lib: ${REL}/mg_lib.sh" >&2; exit 1; }
[ -d "${STAGE}" ] || { echo "missing stage directory: ${STAGE}" >&2; exit 1; }

NAME="banz-f1-muse6-m${N}-test"
URL="http://127.0.0.1:${PORT}"
DRY="${FORGE_ARM_DRY:-0}"
ARM_DIR="${OUT}/${TAG}"
LOG_DIR="${ARM_DIR}/logs"
RUNNER_LOG="${LOG_DIR}/${NAME}.log"
STAGE_RUNNER="${ARM_DIR}/stage_runner.sh"

# Write a read-only runner trampoline when staging a custom banz_decoder_serve binary.
USE_STAGE_RUNNER=0
USE_STAGE_ELFS=0
STAGE_ABS="$(cd "${STAGE}" && pwd)"
REL_ABS="$(cd "${REL}" && pwd)"
if [ "${STAGE_ABS}" != "${REL_ABS}" ]; then
  if [ -x "${STAGE_ABS}/runner/banz_decoder_serve" ]; then
    USE_STAGE_RUNNER=1
  fi
  if [ -d "${STAGE_ABS}/tpc_elfs" ]; then
    USE_STAGE_ELFS=1
  fi
fi

mkdir -p "${LOG_DIR}"
if [ "${USE_STAGE_RUNNER}" = 1 ]; then
  cat > "${STAGE_RUNNER}" <<'EOF'
#!/usr/bin/env bash
exec /stage/runner/banz_decoder_serve "$@" 2> >(tee -a "${MG_LOG:?}" >&2)
EOF
  chmod +x "${STAGE_RUNNER}"
fi

# Build docker run argv from the read-only mg6.json without modifying release files.
DOCKER_ARGS=()
while IFS= read -r line; do
  DOCKER_ARGS+=("${line}")
done < <(python3 -I - "${CONF}" "${REL_ABS}" "${STAGE_ABS}" "${ARM_DIR}" "${LOG_DIR}" "${N}" "${PORT}" "${NAME}" "${USE_STAGE_RUNNER}" "${USE_STAGE_ELFS}" "${DRY}" "$@" <<'PY'
import json
import pathlib
import sys

(conf_path, rel, stage, arm_dir, log_dir, mod_s, port_s, name,
 use_stage_runner, use_stage_elfs, dry_s, *overrides) = sys.argv[1:]

mod = int(mod_s)
if mod not in (4, 5, 6, 7):
    raise SystemExit(f"refused: module {mod} not in (4, 5, 6, 7)")
port = int(port_s)
dry = dry_s == "1"

conf = json.loads(pathlib.Path(conf_path).read_text(encoding="utf-8"))
copy_cfg = next((c for c in conf["copies"] if int(c["module"]) == mod), None)
if copy_cfg is None:
    raise SystemExit(f"module {mod} missing from {conf_path}")

fw_check = (
    'cd /opt/habanalabs/engines_fw && sha256sum --quiet -c /r/fw/normal_fw.sha256 '
    '&& echo "ENV OK: normal firmware" || { echo "refuse: not the normal firmware"; exit 2; }; '
    'exec "$@"'
)

elfs_in_box = "/stage/tpc_elfs" if use_stage_elfs == "1" else "/r/tpc_elfs"
runner_in_box = "/arm/stage_runner.sh" if use_stage_runner == "1" else conf["runner"]
ld_path = "/stage/runner:/r/runner:/usr/lib/habanalabs" if use_stage_runner == "1" else "/r/runner:/usr/lib/habanalabs"

runner_kv = {
    "--spec": "/r/spec.json",
    "--pack": "/pack",
    "--elfs": elfs_in_box,
    "--tp": 1,
    "--context": conf["context"],
    "--rows": conf["rows"],
    "--chats": conf["chats"],
    "--draft-pack": "/draft",
    "--prompt-rows": conf["prompt_rows"],
}
if conf.get("keep_rows"):
    runner_kv["--keep-rows"] = conf["keep_rows"]
runner_args = ["--strict-spec", *(str(w) for pair in runner_kv.items() for w in pair)]

devs = []
found_dev = False
accel_root = pathlib.Path("/sys/class/accel")
if not dry and accel_root.is_dir():
    for card in sorted(accel_root.glob("accel[0-9]*")):
        mid_file = card / "device/module_id"
        if mid_file.is_file() and int(mid_file.read_text(encoding="utf-8").strip()) == mod:
            verbs = next(card.glob("device/infiniband/*/device/infiniband_verbs/uverbs*")).name
            devs = [
                f"--device=/dev/accel/{card.name}",
                f"--device=/dev/accel/accel_controlD{card.name[5:]}",
                f"--device=/dev/infiniband/{verbs}",
            ]
            found_dev = True
            break
if not found_dev:
    if not dry:
        raise SystemExit(f"module {mod} device files not found under /sys/class/accel")
    devs = [f"--device=/dev/accel/accel_m{mod}_dry"]

args = [
    "-d", "--init", "--name", name, "--pull", "never", "--network", "host",
    "--security-opt", "label=disable", "--cpuset-cpus", str(copy_cfg["cores"]),
    "--memory", str(conf["memory"]), "--memory-swap", str(conf["memory"]),
    "--log-opt", "max-size=50m", "--log-opt", "max-file=4",
    "--ipc", "private", *devs, "--ulimit", "memlock=-1:-1",
    "--env-file", f"{rel}/mg.env",
    "-e", f"HABANA_VISIBLE_MODULES={mod}",
    "-e", f"BANZ_ALLOWED_MODULES={mod}",
    "-e", f"LD_LIBRARY_PATH={ld_path}",
    "-e", "BANZ_HANG_REPORT=1",
    "-e", "PYTHONDONTWRITEBYTECODE=1",
    "-e", f"MG_LOG=/log/{name}.log",
]
if mod == 6:
    args += ["-e", "BANZ_OWNER_RELEASE_CARD6=1"]
for kv in overrides:
    args += ["-e", kv]

args += [
    "-v", f"{rel}:/r:ro",
    "-v", f"{conf['pack']}:/pack:ro",
    "-v", f"{conf['draft']}:/draft:ro",
    "-v", f"{conf['model_dir']}:/model:ro",
]
if stage != rel:
    args += ["-v", f"{stage}:/stage:ro"]
if use_stage_runner == "1":
    args += ["-v", f"{arm_dir}:/arm:ro"]
args += [
    "-v", f"{log_dir}:/log",
    "--entrypoint", "/bin/bash", str(conf["image"]), "-c", fw_check, "copy",
    "/r/server/banz-f1-server", "--serve", "--live", "--backend", "runner",
    "--bind", f"127.0.0.1:{port}", "--model", str(conf["model"]),
    "--spec", "/r/spec.json", "--tokenizer", "/model/tokenizer.json",
    "--runner-bin", runner_in_box,
    "--runner-startup-timeout-secs", "300",
    "--runner-prefill-timeout-secs", "1800",
    "--runner-watchdog-timeout-secs", "120",
    "--tp", "1", "--runner-args", ",".join(runner_args),
    "--max-context-tokens", str(conf["context"]),
    "--max-batch", str(conf["chats"]),
    "--reasoning-effort", str(conf["effort"]),
    "--default-top-p", str(conf["top_p"]),
    "--default-top-k", str(conf["top_k"]),
    "--default-max-output-tokens", str(conf["max_output"]),
]
print("\n".join(args))
PY
) || exit 1

if [ "${DRY}" = 1 ]; then
  printf 'DRY %s: module=%s port=%s stage=%s steps=%s words=%s\n' \
    "${TAG}" "${N}" "${PORT}" "${STAGE_ABS}" "${STEPS}" "${#DOCKER_ARGS[@]}"
  printf '%s\n' "${DOCKER_ARGS[@]}"
  exit 0
fi

: "${FORGE_SPEED_S:?FORGE_SPEED_S must be set by muse_glimmer adapter}"
: "${FORGE_LONG_S:?FORGE_LONG_S must be set by muse_glimmer adapter}"

# Source read-only mg_lib.sh helpers for card checks, memory room, wait_ready, and stop_box.
# shellcheck source=/dev/null
MG_RELEASE="${REL}" MG_CONF="${CONF}" source "${REL}/mg_lib.sh"

CHILD=""
stop_test() {
  if there "${NAME}"; then
    stop_box "${NAME}" || true
    docker logs "${NAME}" > "${ARM_DIR}/server_stdout.txt" 2>&1 || true
    docker rm "${NAME}" > /dev/null 2>&1 || true
  fi
}

cleanup() {
  [ -n "${CHILD}" ] && kill -TERM "${CHILD}" 2>/dev/null || true
  stop_test
}

term() {
  [ -n "${CHILD}" ] && kill -TERM "${CHILD}" 2>/dev/null || true
  exit 143
}

trap term TERM
trap cleanup EXIT

cards_empty 5 "${N}" || { echo "refused: module ${N} is busy" >&2; exit 3; }
room || { echo "refused: insufficient memory blocks for module ${N}" >&2; exit 1; }

: > "${RUNNER_LOG}" || exit 1
docker run "${DOCKER_ARGS[@]}" > /dev/null || { echo "docker run failed for ${NAME}" >&2; exit 1; }
wait_ready "${NAME}" "${PORT}" 300 "${RUNNER_LOG}" || { echo "=== ${TAG} did not become ready" >&2; exit 1; }

python3 -I "${REL}/tools/mg_prove.py" "${URL}" "${MODEL}" < /dev/null > "${ARM_DIR}/prove.txt" 2>&1 || {
  echo "=== ${TAG} smoke prove failed" >&2
  exit 1
}

run_step() {
  local kind="$1" a="$2" b="$3" rc
  case "${kind}" in
    speed)
      if [ -z "${MG_SPEED_CLIENT:-}" ]; then
        echo "missing MG_SPEED_CLIENT for speed step (${a}:${b})" >&2
        return 1
      fi
      timeout "${FORGE_SPEED_S}" python3 -I "${MG_SPEED_CLIENT}" "${URL}" "${ARM_DIR}/speed.json" \
        "${a}" "${b}" </dev/null > "${ARM_DIR}/speed.txt" 2>&1 &
      ;;
    long)
      if [ -z "${MG_LONG_CLIENT:-}" ]; then
        echo "missing MG_LONG_CLIENT for long step (${a})" >&2
        return 1
      fi
      timeout "${FORGE_LONG_S}" python3 -I "${MG_LONG_CLIENT}" "${URL}" "${a}" \
        "${ARM_DIR}/long_${a}" </dev/null > "${ARM_DIR}/long_${a}.txt" 2>&1 &
      ;;
    *)
      echo "unknown step kind: ${kind}" >&2
      return 1
      ;;
  esac
  CHILD=$!; wait "${CHILD}"; rc=$?; CHILD=""
  echo "--- ${TAG} ${kind} ${a} exit ${rc} at $(date '+%H:%M:%S')"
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

run_steps; code=$?
stop_test
trap - EXIT
cards_empty 120 "${N}" || { echo "=== ${TAG}: module ${N} retained memory after stop" >&2; exit 3; }

check=0
if [ -s "${RUNNER_LOG}" ]; then
  while IFS= read -r pat; do
    [ -z "${pat}" ] && continue
    if ! grep -qE "${pat}" "${RUNNER_LOG}"; then
      echo "switch check missing log line: ${pat}" >> "${ARM_DIR}/check.txt"
      check=4
    fi
  done < <(python3 -I "${REL}/tools/mg_plan.py" "${CONF}" "${REL}" shown < /dev/null)
fi

echo "=== ${TAG}: steps ${code}, check ${check}"
[ "${code}" = 3 ] && exit 3
[ "${code}" = 0 ] || exit 1
[ "${check}" = 0 ] || exit 4
exit 0
