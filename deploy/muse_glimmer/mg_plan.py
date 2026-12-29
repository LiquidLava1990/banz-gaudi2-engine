#!/usr/bin/env python3
"""What one copy of Muse-Glimmer and the router in front of the copies are started with. go_mg6.sh and the card session read it, so both run the same.

  mg_plan.py <config> <release folder> copy <module>    docker run's arguments, one a line
  mg_plan.py <config> <release folder> router           the same for the router
  mg_plan.py <config> <release folder> fact <a.b.c>     one value of the config; lists with blanks between
  mg_plan.py <config> <release folder> shown [long]     what a runner's log says of each switch that mg.env sets, a pattern a line; long: after a prompt past 4,096 tokens too"""
import json
import os
import pathlib
import sys

FW = ('cd /opt/habanalabs/engines_fw && sha256sum --quiet -c /r/fw/normal_fw.sha256 && echo "ENV OK: normal firmware" || { echo "refuse: not the normal firmware"; exit 2; }; '
      'exec "$@"')
ROUTER = "/r/router/banz_dp4_router.py"
ENV = "mg.env"  # the one profile
# A switch counts as on only when the log says so: the switch, its value where that matters, and the line. "" is a setting of the config.
SHOWN = [("BANZ_CORE_TP_STEP_CHAIN", "steps run as chains"), ("BANZ_CORE_DECODER_MATRIX_ATTN", "decoder matrix attention: .*tiles of"),
         ("BANZ_CORE_FUSE_LAUNCHES", "launch fusions: [0-9]+ plain quants"), ("BANZ_CORE_FUSE_LAUNCHES", "decoder joins: rank 0, [0-9]"),
         ("BANZ_CORE_DECODER_STEP_LEVELS", "decoder step levels: rank 0, [0-9]"), ("BANZ_CORE_DECODER_WARM", "decoder warm: [1-9]"),
         ("BANZ_CORE_DRAFT_PRICE", r"\[DRAFT_PRICE\] on"), ("BANZ_CORE_DRAFT_ROWS", "draft chain"), ("BANZ_CORE_DRAFT_DRAWN", r"\[DRAFT_DRAWN\] on:"),
         ("BANZ_CORE_DECODER_SHARED_CHECKS", r"decoder matrix attention: .*, [0-9]+ rows: [0-9]+ rows \((2|4|8|16) a reader\)"),
         ("BANZ_CORE_DECODER_CARD_PICK", "decoder card pick: rank 0"), ("BANZ_CORE_DRAFTER_MATRIX_ATTN", "draft matrix attention: "),
         ("BANZ_CORE_DECODER_MERGE_LINES", "merges by lines"), ("BANZ_CORE_DECODER_PIECE_ATTN", "a piece of [0-9]+ rows over"),
         ("BANZ_CORE_DECODER_WHOLE_STEPS", "prompt steps while nobody writes: whole pieces"),
         ("BANZ_CORE_DRAFT_BESIDE", "DRAFT_BESIDE. on"), ("BANZ_CORE_PROMPT_OWED", "PROMPT_OWED. on"),
         ("BANZ_CORE_DECODER_WHOLE_WAVES", "decoder whole waves: rank 0, 1 row .* as 6$"), ("BANZ_CORE_DRAFTER_SEAT_SIZES", "draft sizes: rank 0, calls for 3, 6 and 12 blocks too")]
SHOWN_LONG = [("BANZ_CORE_DECODER_KEY_QUARTERS", "over (5120|6144|7168|10240|12288|14336) keys")]


def shown(conf: dict, release: str, after_long: bool = False) -> list:
    lines = pathlib.Path(release, ENV).read_text(encoding="utf-8").splitlines()
    on = {line.split("=")[0] for line in lines if "=" in line and not line.startswith("#")}
    spread = ["merges spread"] if "BANZ_CORE_DECODER_MERGE_SPREAD" in on and "BANZ_CORE_DECODER_MERGE_LINES" not in on else []
    return [text for name, text in SHOWN + (SHOWN_LONG if after_long else []) if name in on] + spread + (["ended chats keep their rows"] if conf["keep_rows"] else [])


def load(path: str) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def runner_args(conf: dict) -> list:
    given = {"--spec": "/r/spec.json", "--pack": "/pack", "--elfs": "/r/tpc_elfs", "--tp": 1, "--context": conf["context"], "--rows": conf["rows"],
             "--chats": conf["chats"], "--draft-pack": "/draft", "--prompt-rows": conf["prompt_rows"]}
    if conf["keep_rows"]:
        given["--keep-rows"] = conf["keep_rows"]
    return ["--strict-spec", *(str(word) for pair in given.items() for word in pair)]


def server_command(conf: dict, port: int) -> list:
    """The real server with its runner behind it; what a client leaves out is the makers' own sampling."""
    return ["/r/server/banz-f1-server", "--serve", "--live", "--backend", "runner", "--bind", f"127.0.0.1:{port}", "--model", conf["model"],
            "--spec", "/r/spec.json", "--tokenizer", "/model/tokenizer.json", "--runner-bin", conf["runner"], "--runner-startup-timeout-secs", "300",
            "--runner-prefill-timeout-secs", "1800", "--runner-watchdog-timeout-secs", "120",
            "--tp", "1", "--runner-args", ",".join(runner_args(conf)), "--max-context-tokens", str(conf["context"]), "--max-batch", str(conf["chats"]),
            "--reasoning-effort", conf["effort"], "--default-top-p", str(conf["top_p"]), "--default-top-k", str(conf["top_k"]),
            "--default-max-output-tokens", str(conf["max_output"])]


def copy_env(conf: dict, module: int) -> dict:
    env = {"HABANA_VISIBLE_MODULES": module, "BANZ_ALLOWED_MODULES": module, "LD_LIBRARY_PATH": "/r/runner:/usr/lib/habanalabs", "BANZ_HANG_REPORT": 1,
           "PYTHONDONTWRITEBYTECODE": 1}
    if module == 6:  # Beau, 12-26 12:02 AM: cards 4 to 7 are Muse-Glimmer's
        env["BANZ_OWNER_RELEASE_CARD6"] = 1
    return {k: str(v) for k, v in env.items()}


def mounts(conf: dict, release: str) -> list:
    pairs = {release: "/r:ro", conf["pack"]: "/pack:ro", conf["draft"]: "/draft:ro", conf["model_dir"]: "/model:ro"}
    return [word for host, inside in pairs.items() for word in ("-v", f"{host}:{inside}")]


def devices(module: int) -> list:
    """The three device files of the card with this module number."""
    for card in pathlib.Path("/sys/class/accel").glob("accel[0-9]*"):
        if int((card / "device/module_id").read_text()) == module:
            verbs = next(card.glob("device/infiniband/*/device/infiniband_verbs/uverbs*")).name
            return [f"--device=/dev/accel/{card.name}", f"--device=/dev/accel/accel_controlD{card.name[5:]}", f"--device=/dev/infiniband/{verbs}"]
    raise SystemExit(f"module {module} not found")


def box(conf: dict, name: str, cores: str, memory: str) -> list:
    """Restart is set to unless-stopped by go_mg6.sh only once the copy is proven: a failing start must not run again and again."""
    return ["-d", "--init", "--name", name, "--pull", "never", "--network", "host", "--security-opt", "label=disable", "--cpuset-cpus", cores,
            "--memory", memory, "--memory-swap", memory, "--log-opt", "max-size=50m", "--log-opt", "max-file=4"]


def copy(conf: dict, release: str, module: int) -> list:
    one = next(c for c in conf["copies"] if c["module"] == module)
    name = f"{conf['name']}-m{module}"
    env = copy_env(conf, module) | {"MG_LOG": f"/log/{name}.log"} | conf.get("more_env", {})
    card = [*devices(module), "--ulimit", "memlock=-1:-1"] if conf["cards"] else ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    return [*box(conf, name, one["cores"], conf["memory"]), "--ipc", "private", *card, "--env-file", f"{release}/{ENV}",
            *(word for k, v in env.items() for word in ("-e", f"{k}={v}")), *mounts(conf, release), "-v", f"{conf['logs']}:/log",
            *conf.get("more_mounts", []), "--entrypoint", "/bin/bash", conf["image"], "-c", FW, "copy", *server_command(conf, one["port"])]


def router_command(conf: dict) -> list:
    """Live's router line; a chat goes back to the card that has its prompt."""
    r = conf["router"]
    return ["python3", "-B", ROUTER, "--host", r["host"], "--port", str(r["port"]),
            "--backends", ",".join(f"http://127.0.0.1:{c['port']}" for c in conf["copies"]), "--settings", "/r/router/settings.json", "--read-timeout", "1800",
            "--health-interval", "2.0", "--sticky-allow-colocate-over-idle-for-full-hit", "--sticky-large-slack", "3", "--read-bucket-kib", "16",
            "--prefix-max-entries", "8192"]


def router(conf: dict, release: str) -> list:
    return [*box(conf, f"{conf['name']}-router", conf["router"]["cores"], "4g"), "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{release}:/r:ro",
            "--entrypoint", "python3", conf["image"], *router_command(conf)[1:]]


def fact(conf: dict, path: str) -> str:
    value = conf
    for key in path.split("."):
        value = [v[key] for v in value if key in v] if isinstance(value, list) else value[key]
    flat = [x for part in value for x in (part if isinstance(part, list) else [part])] if isinstance(value, list) else [value]
    return " ".join(map(str, flat))


def main(argv: list) -> int:
    conf, release, what, *more = load(argv[0]), *argv[1:]
    if what == "fact":
        print(fact(conf, more[0]))
    elif what == "shown":
        print("\n".join(shown(conf, release, more == ["long"])))
    else:
        print("\n".join(copy(conf, release, int(more[0])) if what == "copy" else router(conf, release)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
