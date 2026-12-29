"""Stands in for the desk's box: answers jobs of a folder from a formula. A form with a=9 hangs, one with a=8 kills it."""
import json
import os
import pathlib
import sys
import time

jobs = pathlib.Path(sys.argv[1])
print("desk open", flush=True)
while not (jobs / "CLOSE").exists():
    waiting = sorted((jobs / "in").glob("*.job"))
    if not waiting:
        time.sleep(0.002)
        continue
    os.replace(waiting[0], jobs / "trying")
    job = dict(line.split("=", 1) for line in (jobs / "trying").read_text().splitlines())
    form = dict(x.split("=") for x in job["form"].split(","))
    row = {"id": job["id"], "state": "timed", "why": "", "ms": 10.0 + abs(int(form["a"]) - 5) + abs(int(form["b"]) - 3), "ms10": 1, "ms90": 2, "runs": 20,
           "control": 47.6, "order_ms": 0.0, "plan_ms": 0.0, "seconds": 0.0}
    if "plant" in job:
        row |= {"state": "refused", "why": "planted"}
    if form["a"] == "8":
        sys.exit(137)
    if form["a"] == "9":
        row |= {"state": "hung", "why": "never ended"}
    if job.get("broken"):
        row |= {"state": "no method", "why": "no key list"}
    with (jobs / "results.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    (jobs / "trying").unlink()
    if row["state"] == "hung":
        sys.exit(3)
