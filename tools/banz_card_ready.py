#!/usr/bin/env python3
"""Is a model ready for a card? One command, no card, no network: every part runs in the build image without a device.

    python3 -I tools/banz_card_ready.py models/card_ready/NAME.json [--only PART ...] [--cpus 9] [--plants]

    spec     the forge has no open question and its spec equals the one to be served, but for differences with a reason
    kernels  each staged kernel means what the model's own reference code means (rope, norms, activation, softcap)
    layers   the engine on the host with the real pack: every layer from the engine's own stream before it, limits from
             the model's own rounding; the card session's compare must be of that kind too. A model with experts: its
             router, one expert layer and one index attention, staged kernels on the pack against the reference code
    start    the real server starts the real runner with the session's arguments: it stops only at the missing card
    chat     a chat through the real server and the real runner's loop, only its step written (--stand-in); that runner
             must refuse an argument it does not know, else the rehearsal proves no arguments

Each part prints GREEN or RED and why; the last line is READY FOR A CARD or NOT READY, exit 0 or 1. --plants puts
known faults into the form, one at a time, and wants each one RED. Work and logs: --work.
What only a card shows (speed, memory of a real load, the matrix engine's own rounding) is in docs/NEW_MODEL.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge_fit as fit  # noqa: E402
import banz_forge_layouts as forge_layouts  # noqa: E402
import banz_forge_open as opened  # noqa: E402
import banz_forge_ready as ready  # noqa: E402
import card_ready_client as client  # noqa: E402

REPO = TOOLS_DIR.parent
OWN_STREAM = {"from": "own stream", "limits": "rounding"}
WALL_S = 900  # a stop for a box that hangs; far above any part, for boxes are paused while a card session runs
Result = Tuple[bool, str]
Plant = Callable[[Dict[str, Any], Path, Path], Path]


def reason(text: str) -> str:
    """The line that says why a program stopped: its FAIL line, else the first line it printed."""
    lines = [line for line in text.splitlines() if line.strip()]
    return next((line for line in lines if "FAIL" in line), lines[0] if lines else "it prints nothing")


class Rehearsal:
    def __init__(self, form: Dict[str, Any], folder: Path, work: Path, cpus: str) -> None:
        self.form, self.folder, self.work, self.cpus = form, folder, work, cpus

    def room(self, name: str) -> Path:
        path = self.work / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def box(self, name: str, command: Sequence[str], mounts: Dict[str, Path], wall: int = WALL_S, session: bool = False) -> subprocess.CompletedProcess:
        """One command in the build image: no device, no network; /work is the part's own folder. `session`: with the
        environment a card session gives the runner (form: env_file, env)."""
        room = self.room(name)
        places = {"/work": f"{room}:/work", "/src": f"{REPO}:/src:ro", **{at: f"{path}:{at}:ro" for at, path in mounts.items()}}
        given = self.form.get("env", {}) if session else {}
        env = {**given, "HOME": "/tmp", "OMP_NUM_THREADS": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "PYTHONDONTWRITEBYTECODE": "1",
               "LD_LIBRARY_PATH": f"{self.form.get('lib', '/stage')}:/numerics:/usr/lib/habanalabs"}
        args = ["docker", "run", "--rm", "--init", "--pull", "never", "--network", "none", "--memory", "16g", "--memory-swap", "16g",
                "--cpuset-cpus", self.cpus, "--user", f"{os.getuid()}:{os.getgid()}", "--name", f"card-ready-{name}-{os.getpid()}-{time.time_ns()}"]
        args += ["--env-file", self.form["env_file"]] if session and "env_file" in self.form else []
        args += [x for v in places.values() for x in ("-v", v)] + [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
        done = subprocess.run(["nice", "-n", "10", "timeout", "-k", "10", str(wall), *args, "--entrypoint", command[0],
                               self.form["image"], *command[1:]], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
        (room / "box.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        return done

    def path(self, key: str) -> Path:
        return Path(self.form[key])

    def served(self) -> Path:
        return (self.folder / self.form["spec"]).resolve()

    def inside(self, key: str) -> str:
        """Where a program of the form is in the box: a full path, or a name in the stage."""
        return str(Path("/stage") / self.form[key])

    def elfs(self) -> str:
        return self.form.get("elfs", "/stage/elfs")

    def spec(self) -> Result:
        rep = ready.build(self.path("model_dir"), {})
        if rep["open"]:
            return False, "open: " + "; ".join(f"{q['path']} (look: {q['look']})" for q in rep["open"])
        rest = opened.unexplained(rep["spec"], forge_layouts.load_spec(self.served()), self.form["kind"])
        return not rest, "; ".join(rest) or "no open question, no difference without a reason"

    def kernels(self) -> Result:
        args = {"facts": "/src/tools/forge_open_facts.json", "kind": self.form["kind"], "spec": f"/form/{self.served().name}",
                "model-dir": "/model", "library": "/library", "elfs": self.elfs(), "program": "/work/run", "work": "/work"}
        return self.simulated("kernels", "meaning.py", args, "MEANING PASS")

    def simulated(self, part: str, program: str, args: Dict[str, str], passed: str) -> Result:
        """A check of kernels/tests/meaning on the staged kernels in the simulator."""
        run = ("g++ -O2 -std=c++20 -Wall -Wextra -Werror -I/src/kernels/tests/flash_rows4 -o /work/run "
               f"/src/kernels/tests/meaning/test_meaning.cpp -ldl && exec python3 -I /src/kernels/tests/meaning/{program} \"$@\"")
        more = {at: Path(path) for at, path in self.form.get("mounts", {}).items()}
        done = self.box(part, ["bash", "-c", run, "x", *(x for k, v in args.items() for x in (f"--{k}", v))],
                        {"/form": self.served().parent, "/model": self.path("model_dir"), "/library": self.path("library"),
                         "/stage": self.path("stage"), "/numerics": self.path("numerics"), "/pack": self.path("pack"), **more})
        lines = done.stdout.strip().splitlines()
        wrong = [line for line in lines if "DIFFERS" in line]
        ok = done.returncode == 0 and bool(lines) and lines[-1] == passed
        return ok, "; ".join(wrong) or (f"{sum(" EQUAL " in line for line in lines)} forms equal to the reference code" if ok else (done.stdout + done.stderr)[-400:])

    def expert_layer(self) -> Result:
        """The engine's host stream runs no expert layer (docs/NEW_MODEL.md): router, experts and attention one by one."""
        room = self.room("layers")
        (room / "form.json").write_text(json.dumps(self.form), encoding="utf-8")
        shutil.rmtree(room / "cases", ignore_errors=True)  # this part's own launches of a run before
        args = {"form": "/work/form.json", "spec": f"/form/{self.served().name}", "program": "/work/run", "work": "/work/cases"}
        plant = self.form["layers"].get("plant")
        return self.simulated("layers", "expert_layer.py", {**args, **({"plant": plant} if plant else {})}, "EXPERT LAYER PASS")

    def layers(self) -> Result:
        want = self.form["layers"]
        if self.form["card_compare"].get("from") != OWN_STREAM["from"]:
            return False, "the card session compares with the reference's own stream: rounding adds up from layer to layer there " \
                          "(.79 on 52 right layers), compare from the engine's own stream"
        if "reference" in want:
            return self.expert_layer()
        room = self.room("layers")
        (room / "dump").mkdir(exist_ok=True)
        for old in (room / "dump").glob("*.*.*"):  # the engine adds to files that are there
            old.unlink()
        (room / "tokens.json").write_text(json.dumps([{"name": "text", "tokens": want["tokens"]}]), encoding="utf-8")
        (room / "tokens.i32").write_bytes(b"".join(int(t).to_bytes(4, "little") for t in want["tokens"]))
        ran = self.box("layers", ["/engine/test_core_decoder", f"/form/{self.served().name}", "/pack", "/work/tokens.i32", "/work/dump",
                                  str(want["prompt_rows"]), str(want["count"]), str(len(want["tokens"]))],
                       {"/engine": Path(want["engine"]), "/form": self.served().parent, "/pack": self.path("pack")})
        if ran.returncode != 0:
            return False, "the engine does not run this model on the host: " + (ran.stdout + ran.stderr).strip()[-300:]
        return self.step_check(room, want)

    def step_check(self, room: Path, want: Dict[str, Any]) -> Result:
        limits = self.form["card_compare"]["limits"]
        fixed = [] if limits == OWN_STREAM["limits"] else ["--step-limits", *map(str, limits)]
        fixed += ["--mean-times", str(want["mean_times"])] if "mean_times" in want else []
        command = ["taskset", "-c", self.cpus, sys.executable, "-I", str(TOOLS_DIR / "banz_ref_dense_window.py"), "--truth",
                   self.form["model_dir"], "--pack", self.form["pack"], "--tokens-json", str(room / "tokens.json"), "--forms",
                   *want["forms"], "--torch-threads", "1", "--step-layers", str(want["count"]), "--step-check", str(room / "dump"), *fixed]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MALLOC_MMAP_MAX_": "0",
               "MALLOC_TRIM_THRESHOLD_": "100000000000"}  # one buffer again and again
        done = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False, env=env)
        (room / "step_check.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        told = [line for line in done.stdout.splitlines() if "PAST" in line or line.startswith(("LIMIT", "mean"))]
        return done.returncode == 0, "; ".join(told) or done.stderr[-300:]

    def runner(self, room: Path, more: Sequence[str] = ()) -> List[str]:
        """The server's command line; its runner's prints go to a log the client reads. The runner's arguments come from the
        server, or (form: args_from_script, as a release's wrapper does it) from the script the server starts."""
        args, scripted = [*self.form["runner_args"], *more], bool(self.form.get("args_from_script"))
        self.script(room / "runner.sh", self.form.get("runner_command", self.inside("runner")), args if scripted else [], " 2>> /work/runner.log")
        (room / "runner.log").unlink(missing_ok=True)
        command = [self.inside("server"), *self.form["server_args"], "--runner-bin", "/work/runner.sh"]
        return command if scripted else [*command, "--runner-args", ",".join(args)]

    def script(self, path: Path, program: str, args: Sequence[str] = (), tail: str = "") -> None:
        """A program as a session starts it: the form's settings files first (`source`), then the arguments."""
        lines = ["#!/usr/bin/env bash", *(f"source {shlex.quote(name)}" for name in self.form.get("source", []))]
        path.write_text("\n".join([*lines, f'exec {program} {shlex.join(args)} "$@"{tail}']) + "\n", encoding="utf-8")
        path.chmod(0o755)

    def mounts(self) -> Dict[str, Path]:
        more = {at: Path(path) for at, path in self.form.get("mounts", {}).items()}
        return {"/form": self.served().parent, "/model": self.path("model_dir"), "/stage": self.path("stage"), "/pack": self.path("pack"), **more}

    def not_in_memory(self) -> str:
        """The form's big host tables (`resident`) that are not in memory now: a start would read them from disk."""
        for name in self.form.get("resident", []):
            held = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", name], capture_output=True, text=True, check=True)
            if int(held.stdout) < 0.99 * Path(name).stat().st_size:
                return f"{name} is not in memory: the start would read it from disk, not run"
        return ""

    def start(self) -> Result:
        if self.not_in_memory():
            return False, self.not_in_memory()
        self.script(self.room("dry") / "dry.sh", self.inside("dry_runner"))
        dry = self.box("dry", ["/work/dry.sh", *self.form["runner_args"], *self.form.get("dry_args", ["--dry-start"])], self.mounts(), session=True)
        said = dry.stdout + dry.stderr
        dry_why = "" if self.form.get("dry_pass", "DRY START PASS") in said else "; the strict dry start fails: " + reason(said)[:300]
        done = self.box("start", ["python3", "-I", "/src/tools/card_ready_client.py", "start", self.form.get("no_card", client.NO_CARD),
                                  "/work/runner.log", *self.runner(self.room("start"))], self.mounts(), session=True)
        return done.returncode == 0 and not dry_why, (done.stdout or done.stderr).strip()[-400:] + dry_why

    def chat(self) -> Result:
        room, chat = self.room("chat"), self.form["chat"]
        stand_in = ["--stand-in", "/work/replies.txt"]
        command = self.runner(room, stand_in)
        (room / "reply.txt").write_text(chat["reply"], encoding="utf-8")
        program = "/src/tools/card_ready_client.py"
        made = self.box("chat", ["python3", "-I", program, "replies", self.form.get("tokenizer", "/model/tokenizer.json"), "/work/reply.txt",
                                 "/work/replies.txt"], {**self.mounts(), "/library": self.path("library")})
        if made.returncode != 0:
            return False, "no reply for the stand-in: " + made.stderr.strip()[-300:]
        args = [] if self.form.get("args_from_script") else [*self.form["runner_args"], *stand_in]
        odd = self.box("chat", ["/work/runner.sh", *args, "--no-such-argument"], self.mounts(), session=True)
        if odd.returncode in (0, 124, 137):
            return False, "the stand-in takes an argument it does not know: a rehearsal with it proves nothing about the start"
        (room / "runner.log").unlink(missing_ok=True)
        done = self.box("chat", ["python3", "-I", program, "chat", "/work/runner.log", chat["ask"], chat["right"], *command],
                        self.mounts(), session=True)
        return done.returncode == 0, (done.stdout or done.stderr).strip()[-600:]


PARTS = ("spec", "kernels", "layers", "start", "chat")


def without(args: List[str], name: str) -> List[str]:
    at = args.index(name)
    return args[:at] + args[at + 2:]


def change_spec(*path: str, change: Callable[[Any], Any]) -> Plant:
    """The spec to be served says something else at one place."""
    def plant(form: Dict[str, Any], folder: Path, work: Path) -> Path:
        spec = json.loads((folder / form["spec"]).read_text(encoding="utf-8"))
        place = spec["dimensions"]
        for key in path[:-1]:
            place = place[key]
        place[path[-1]] = change(place[path[-1]])
        work.mkdir(parents=True, exist_ok=True)
        form["spec"] = Path(form["spec"]).name
        (work / form["spec"]).write_text(json.dumps(spec), encoding="utf-8")
        return work
    return plant


def plant_in_layers(name: str) -> Plant:
    """A fault on the engine's side of the expert layer check."""
    def plant(form: Dict[str, Any], folder: Path, _work: Path) -> Path:
        form["layers"]["plant"] = name
        return folder
    return plant


def spec_option(form: Dict[str, Any]) -> str:
    return next((a for a in form["runner_args"] if a in ("--spec", "--model-spec")), "")


def plant_no_spec(form: Dict[str, Any], folder: Path, _work: Path) -> Path:
    form["runner_args"] = without(form["runner_args"], spec_option(form))
    return folder


def plant_no_room(form: Dict[str, Any], folder: Path, _work: Path) -> Path:
    pipe = f"""{Path('/stage') / form['runner']} "$@" | sed -u "s/\\"free_hbm_bytes\\":[0-9]*/\\"free_hbm_bytes\\":0/\""""
    form["runner_command"] = f"bash -o pipefail -c '{pipe}' x"  # the runner's own exit code stays
    return folder


def plant_any_argument(form: Dict[str, Any], folder: Path, _work: Path) -> Path:
    form["runner_command"] = "/bin/true"
    return folder


def plant_tight_limit(form: Dict[str, Any], folder: Path, _work: Path) -> Path:
    form["card_compare"] = {"from": "own stream", "limits": [0.01, 0.004]}
    return folder


# The faults of the first models that came this way: what is planted, and the parts that must see it, each with words of the
# right reason (red for another reason is a miss).
PLANTS: Dict[str, Tuple[Plant, Dict[str, str]]] = {
    "rope order": (change_spec("attention", "rope", "interleaved", change=lambda v: not v),
                   {"spec": "rope.interleaved", "kernels": "rope ", "layers": "PAST THE LIMIT"}),
    "query scale 10 percent off": (change_spec("attention", "query_scale", change=lambda v: 1.1 * v), {"layers": "MEAN PAST ITS LIMIT"}),
    "server start without --spec": (plant_no_spec, {"start": "[FAIL] --spec"}),
    "0 free card memory reported": (plant_no_room, {"chat": "free HBM"}),
    "a stand-in that takes any argument": (plant_any_argument, {"chat": "argument it does not know"}),
    "a compare limit that rounding breaks": (plant_tight_limit, {"layers": "LIMIT UNDER THE ROUNDING"}),
}
MOE = ("ffn", "moe")
EXPERT_PLANTS: Dict[str, Tuple[Plant, Dict[str, str]]] = {
    "wrong router norm": (change_spec(*MOE, "norm_topk_prob", change=lambda v: not v), {"layers": "THE ROUTER NORM"}),
    "wrong expert scale": (change_spec(*MOE, "routed_scaling_factor", change=lambda v: 1.1 * v), {"layers": "THE EXPERT SCALE"}),
    "shared expert left out": (change_spec(*MOE, "n_shared_experts", change=lambda _v: 0), {"layers": "THE SHARED EXPERT IS MISSING"}),
    "experts swapped": (plant_in_layers("experts swapped"), {"layers": "THE EXPERTS' OWN PART"}),
    "chat memory read one row off": (plant_in_layers("memory row off"), {"layers": "attention"}),
    "0 free card memory reported": (plant_no_room, {"chat": "free HBM"}),
    "a stand-in that takes any argument": (plant_any_argument, {"chat": "argument it does not know"}),
}


def plants_of(form: Dict[str, Any]) -> Dict[str, Tuple[Plant, Dict[str, str]]]:
    return EXPERT_PLANTS if "reference" in form["layers"] else PLANTS


def check(rehearsal: Rehearsal, parts: Sequence[str]) -> Dict[str, Result]:
    """The parts side by side; a part that cannot run is red."""
    def one(name: str) -> Result:
        t0 = time.monotonic()
        try:
            ok, why = getattr(rehearsal, name)()
        except (Exception, SystemExit) as error:  # noqa: BLE001
            ok, why = False, f"{type(error).__name__}: {error}"
        print(f"{'GREEN' if ok else 'RED':6s}{name:9s}{time.monotonic() - t0:5.0f} s  {why}", flush=True)
        return ok, why
    with ThreadPoolExecutor(len(parts)) as pool:
        return dict(zip(parts, pool.map(one, parts)))


def try_plants(form: Dict[str, Any], folder: Path, work: Path, cpus: str) -> bool:
    good = True
    for n, (name, (plant, reasons)) in enumerate(plants_of(form).items(), 1):
        print(f"== planted: {name}", flush=True)
        mine, room = copy.deepcopy(form), work / f"plant{n}"
        got = check(Rehearsal(mine, plant(mine, folder, room / "form"), room, cpus), list(reasons))
        missed = [p for p, (ok, why) in got.items() if ok or reasons[p] not in why]
        print(f"   {'CAUGHT' if not missed else 'MISSED by ' + ', '.join(missed)}")
        good = good and not missed
    return good


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("form", type=Path)
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--cpus", default="0-7", help="cores of all parts together")
    ap.add_argument("--work", type=Path, help="a folder for logs (default: a new one in the temporary folder)")
    ap.add_argument("--plants", action="store_true", help="put in the known faults and want each one red")
    args = ap.parse_args(argv)
    form, work = fit.read_json(args.form), (args.work or Path(tempfile.mkdtemp(prefix="card_ready_"))).resolve()
    print(f"logs: {work}")
    if args.plants:
        good = try_plants(form, args.form.resolve().parent, work, args.cpus)
        print("EVERY PLANTED FAULT IS CAUGHT" if good else "A PLANTED FAULT IS MISSED")
        return 0 if good else 1
    got = check(Rehearsal(form, args.form.resolve().parent, work, args.cpus), args.only)
    red = [name for name, (ok, _why) in got.items() if not ok]
    left = [name for name in PARTS if name not in got]
    print("NOT READY: " + ", ".join(red) if red else f"NOT ALL PARTS RAN: {', '.join(left)}" if left else "READY FOR A CARD")
    return 1 if red or left else 0


if __name__ == "__main__":
    raise SystemExit(main())
