#!/usr/bin/env python3
"""rehearse.py <server> <spec> <tokenizer> <work folder> [run.py arguments]: the real server on the stand-in runner, then every case."""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402

PORT = 18497


def start(server: str, spec: str, tokenizer: str, work: pathlib.Path, cards: str, port: int = PORT) -> subprocess.Popen:
    (work / "scripts.json").write_text(json.dumps(cases.SCRIPTS), encoding="utf-8")
    (work / "prompts.jsonl").write_text("", encoding="utf-8")
    env = {**os.environ, "STAND_IN_TOKENIZER": tokenizer, "STAND_IN_SCRIPTS": str(work / "scripts.json"), "STAND_IN_LOG": str(work / "prompts.jsonl")}
    model = json.loads(pathlib.Path(spec).read_text(encoding="utf-8"))["model_id"]
    args = [server, "--serve", "--live", "--backend", "runner", "--bind", f"127.0.0.1:{port}", "--model", model, "--spec", spec, "--tokenizer", tokenizer,
            "--runner-bin", str(HERE / "stand_in.py"), "--tp", cards, "--max-context-tokens", "32768", "--max-batch", "16", "--reasoning-effort", "high"]
    return subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=open(work / "server.log", "w"), stderr=subprocess.STDOUT)


def why_not_ready(child: subprocess.Popen, limit_s: float = 25, port: int = PORT) -> str | None:
    """None once the server is ready, else what it said last."""
    said, until = "nothing", time.time() + limit_s
    while time.time() < until and child.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2):
                return None
        except urllib.error.HTTPError as e:
            said = e.read().decode()
        except OSError as e:
            said = repr(e)
        time.sleep(0.2)
    return said


def main() -> int:
    server, spec, tokenizer, folder, *more = sys.argv[1:]
    work = pathlib.Path(folder)
    work.mkdir(parents=True, exist_ok=True)
    child = start(server, spec, tokenizer, work, os.environ.get("REHEARSE_CARDS", "1"))
    try:
        if said := why_not_ready(child):
            print("the server did not come up:", said[:900], (work / "server.log").read_text()[-900:])
            return 2
        return subprocess.run([sys.executable, "-I", str(HERE / "run.py"), f"http://127.0.0.1:{PORT}", "--log", str(work / "prompts.jsonl"), *more], check=False).returncode
    finally:
        child.terminate()
        child.wait(20)


if __name__ == "__main__":
    sys.exit(main())
