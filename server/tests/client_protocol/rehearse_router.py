#!/usr/bin/env python3
"""rehearse_router.py <server> <work folder> <spec>=<tokenizer>=<cards> ...: a real server for each spec on the stand-in
runner, the router in front of all of them, then every client case for every model through the router's address."""
import json
import pathlib
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rehearse  # noqa: E402

ROUTER, ROUTER_PORT, FIRST_PORT = HERE.parents[2] / "tools" / "banz_dp4_router.py", 18590, 18591


def cases_of(entry: dict, port: int, work: pathlib.Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-I", str(HERE / "run.py"), f"http://127.0.0.1:{ROUTER_PORT}", "--log", str(work / "prompts.jsonl"),
                           "--model", entry["id"], "--server", f"http://127.0.0.1:{port}"], stdout=subprocess.PIPE, text=True)


def main() -> int:
    server, folder, *specs = sys.argv[1:]
    children, works = [], []
    try:
        for i, given in enumerate(specs):
            spec, tokenizer, cards = given.split("=")
            works.append(pathlib.Path(folder) / str(i))
            works[-1].mkdir(parents=True, exist_ok=True)
            children.append(rehearse.start(server, spec, tokenizer, works[-1], cards, FIRST_PORT + i))
        for i, child in enumerate(children):
            if said := rehearse.why_not_ready(child, 60, FIRST_PORT + i):
                print("a server did not come up:", said[:900], (works[i] / "server.log").read_text()[-900:])
                return 2
        backends = ",".join(f"http://127.0.0.1:{FIRST_PORT + i}" for i in range(len(specs)))
        children.append(subprocess.Popen([sys.executable, str(ROUTER), "--port", str(ROUTER_PORT), "--backends", backends], stdin=subprocess.DEVNULL))
        if said := rehearse.why_not_ready(children[-1], 25, ROUTER_PORT):
            print("the router did not come up:", said[:900])
            return 2
        with urllib.request.urlopen(f"http://127.0.0.1:{ROUTER_PORT}/v1/models", timeout=5) as r:
            listed = json.loads(r.read())["data"]
        runs = [cases_of(entry, FIRST_PORT + i, works[i]) for i, entry in enumerate(listed)]
        for entry, run in zip(listed, runs):  # all models at once, told one after the other
            print(json.dumps(entry), run.communicate()[0], sep="\n")
        return max(run.returncode for run in runs)
    finally:
        for child in children:
            child.terminate()
        for child in children:
            child.wait(20)


if __name__ == "__main__":
    sys.exit(main())
