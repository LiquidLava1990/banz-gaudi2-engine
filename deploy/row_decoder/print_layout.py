#!/usr/bin/env python3
"""The docker lines of a serving layout of a row decoder model. TEST FORM: it prints and starts nothing.

  python3 -I deploy/row_decoder/print_layout.py <layouts/NAME.json>

A layout names the programs, the model's files, its copies (cards, port, cores, chats) and the router's port, which is
the one clients use. Refused (exit 2): a missing file, a module or port used twice, a port of a live server. The engine's
owner switch for module 6 is passed on from the caller's environment and never set here; without it a copy on that
module refuses to open its card."""
import json
import pathlib
import shlex
import sys

FILES = ("spec", "tokenizer")
# The ring of single launches takes 16 MiB of a card's 128 MiB of shared host memory, not 64: the chains need the rest.
CHAIN = ("BANZ_CORE_TP_STEP_CHAIN=1", "BANZ_CHAIN_POOL_BUDGET=1", "BANZ_TEMP_ECB_MIB=16")
SUMS = "BANZ_CORE_KSOB_SUMS=1"  # card to card sums, for four cards


def load(path: pathlib.Path) -> dict:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def problems(lay: dict) -> list:
    """Why this layout cannot be served, in words; [] when it can."""
    modules = [m for c in lay["copies"] for m in c["modules"]]
    ports = [c["port"] for c in lay["copies"]] + [lay["router_port"]]
    out = [f"module {m} twice" for m in sorted(set(modules)) if modules.count(m) > 1]
    out += [f"port {p} twice" for p in sorted(set(ports)) if ports.count(p) > 1]
    out += [f"port {p} belongs to a live server" for p in ports if p in lay["live_ports"]]
    programs = [pathlib.Path(lay["programs"], n) for n in ("banz-f1-server", "banz_decoder_serve", "banz_dp4_router.py", "elfs")]
    out += [f"missing {p}" for p in programs if not p.exists()]
    out += [f"missing {k} {lay[k]}" for k in FILES if not pathlib.Path(lay[k]).is_file()]
    return out + ([] if pathlib.Path(lay["pack"], "rank0.bnzw").is_file() else [f"missing pack {lay['pack']}"])


def module_devices(sysfs: pathlib.Path = pathlib.Path("/sys/class/accel")) -> dict:
    """The device files of each module on this host: a module's number is not its accel number."""
    out = {}
    for card in sysfs.glob("accel[0-9]*"):
        n, verbs = card.name[5:], sorted(p.name for p in (card / "device/infiniband_verbs").glob("uverbs*"))
        out[int((card / "device/module_id").read_text())] = [f"/dev/accel/accel{n}", f"/dev/accel/accel_controlD{n}",
                                                             *(f"/dev/infiniband/{v}" for v in verbs)]
    return out


def base(lay: dict, name: str, cores: str) -> list:
    folders = {str(pathlib.Path(p)) for p in (lay["programs"], lay["pack"], *(pathlib.Path(lay[k]).parent for k in FILES))}
    mounts = [a for f in sorted(folders) for a in ("-v", f"{f}:{f}:ro")]
    return ["docker", "run", "-d", "--name", f"{lay['name']}-{name}", "--restart", "no", "--network", "host", "--pull", "never",
            "--security-opt", "label=disable", "--cpuset-cpus", cores, *mounts]


def server(lay: dict, copy: dict, devices: dict) -> list:
    modules, tp = ",".join(map(str, copy["modules"])), str(len(copy["modules"]))
    programs = lay["programs"]
    env = [f"HABANA_VISIBLE_MODULES={modules}", f"BANZ_ALLOWED_MODULES={modules}", "BANZ_OWNER_RELEASE_CARD6",
           f"LD_LIBRARY_PATH={programs}:/usr/lib/habanalabs", *CHAIN, *([SUMS] if tp == "4" else [])]
    runner = ["--spec", lay["spec"], "--strict-spec", "--pack", lay["pack"], "--elfs", f"{programs}/elfs", "--tp", tp, "--context", str(lay["context"]),
              "--rows", str(lay["rows"]), "--chats", str(copy["chats"])]
    return [*base(lay, copy["name"], copy["cores"]), "--ipc", "host", "--cap-add=SYS_NICE", "--cap-add=IPC_LOCK", "--ulimit", "memlock=-1:-1",
            *(f"--device={d}" for m in copy["modules"] for d in devices[m]), *(a for e in env for a in ("-e", e)), lay["image"],
            f"{programs}/banz-f1-server", "--serve", "--live", "--backend", "runner", "--bind", f"127.0.0.1:{copy['port']}",
            "--model", lay["model"], "--spec", lay["spec"], "--tokenizer", lay["tokenizer"], "--tp", tp,
            "--runner-bin", f"{programs}/banz_decoder_serve", "--runner-startup-timeout-secs", "300", "--runner-args", ",".join(runner),
            "--max-context-tokens", str(lay["context"]), "--max-batch", str(copy["chats"]), "--reasoning-effort", "high"]


def router(lay: dict) -> list:
    """No chat is tied to a copy (--prefix-bytes 0): this runner keeps nothing of an earlier turn, so a tie would only
    make the copies uneven."""
    backends = ",".join(f"http://127.0.0.1:{c['port']}" for c in lay["copies"])
    return [*base(lay, "router", lay["router_cores"]), lay["image"], "python3", f"{lay['programs']}/banz_dp4_router.py", "--host", "127.0.0.1",
            "--port", str(lay["router_port"]), "--backends", backends, "--prefix-bytes", "0", "--read-bucket-kib", "0", "--read-timeout", "600"]


def commands(lay: dict, devices: dict) -> list:
    return [server(lay, c, devices) for c in lay["copies"]] + [router(lay)]


def main(argv: list) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    lay = load(argv[0])
    if bad := problems(lay):
        print("REFUSED: " + "; ".join(bad), file=sys.stderr)
        return 2
    print("\n".join("TEST FORM, NOT STARTED: " + shlex.join(line) for line in commands(lay, module_devices())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
