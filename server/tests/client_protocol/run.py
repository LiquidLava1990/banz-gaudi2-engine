#!/usr/bin/env python3
"""run.py <base url> [--only a,b] [--live] [--log FILE] [--model NAME --server URL]: every client case against one server,
one request at a time. --model and --server: the address is a router; the cases ask for NAME, whose own server is URL.
--live: a real model answers, so cases that need a scripted reply are left out. --log: the stand-in's prompts."""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cases  # noqa: E402
import wire  # noqa: E402


class Target(wire.Server):
    log: str | None = None
    own: wire.Server | None = None

    def get(self, path: str) -> wire.Reply:
        r = super().get(path)
        if self.own and path == "/v1/models":  # the cases read the first entry
            r.body["data"].sort(key=lambda m: m["id"] != self.model)
        return r

    def busy(self):
        """Chats the runner still holds."""
        return ((self.own or self).get("/v1/engine/status").body.get("runner_bridge") or {}).get("inflight", 0)

    def last_prompt(self) -> str | None:
        if not self.log:
            return None
        lines = [json.loads(x) for x in pathlib.Path(self.log).read_text(encoding="utf-8").splitlines()]
        return next((x["prompt"] for x in reversed(lines) if "prompt" in x), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base")
    ap.add_argument("--only", default="")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--model")
    ap.add_argument("--server")
    a = ap.parse_args()
    server, failed, ran = Target(a.base, a.model, limit_s=300 if a.live else 40), [], 0
    server.log, server.own = a.log, wire.Server(a.server, a.model) if a.server else None
    only = [x for x in a.only.split(",") if x]
    for name, live, run in cases.CASES:
        if (only and name not in only) or (a.live and not live):
            continue
        t, ran = time.time(), ran + 1
        try:
            faults = run(server)
        except Exception as e:  # a case that breaks is a failed case, the others still run
            faults = [f"the case broke: {e!r}"]
        failed += [name] if faults else []
        print(f"{'FAIL' if faults else 'ok  '} {name} {time.time() - t:.1f} s", *[f"\n     - {f[:700]}" for f in faults], flush=True)
    print(f"{server.model}: {ran - len(failed)} of {ran} cases right, {server.sent} generating requests; wrong: {', '.join(failed) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
