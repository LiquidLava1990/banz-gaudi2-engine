# SPDX-License-Identifier: Apache-2.0
"""Built but unused speed parts: kernel files that no loader names and proven switches that no release sets.

  banz_unused_parts.py --src <tree> --kernels <dir> [--kernels <dir> ...] --release <env> [...] --web <web.md>

Kernels: a .o in a kernel folder counts as loaded when its name is a string literal of a loader source (.cpp and
.hpp under tools/ and engine/, test files and comment lines left out) or a release value names it (a path, or a
BANZ_TPC_VARIANTS target). Every other one prints as `kernel <folder> <name>`, with `(newer than <base>)` when a
loaded kernel of the same folder is its prefix. A name in a generated table or the forge catalog does not count.
Switches: a BANZ_ name that a loader source reads, that a web row states a gain for (ms, percent or tok/s, with a
proof mark in its status), whose newest row is not negative and that no release sets to anything but off, prints as
`switch <name> <row ids>`. --judged names kernels and switches judged off on purpose (first word a line, then the
reason); they are left out. Exit 1 when anything printed, else 0. Reads files only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

OFF = {"", "0", "off", "false", "no"}
GAIN = re.compile(r"\d[\d.,]*\s*(ms|percent|%|tok/s)\b|faster", re.I)
PROOF = re.compile(r"MEASURED|ESTIMATE|SIM EXACT|SIMULATOR")
NEGATIVE = re.compile(r"NO GAIN|NO GO|DEAD|REJECTED|SLOWER|NOT KEPT|SUPERSEDED|WRONG TEXT")
WORD = re.compile(r"[A-Za-z0-9_]+")


def loader_literals(src: Path) -> Set[str]:
    """Every word inside a string literal of the loader sources."""
    words: Set[str] = set()
    for sub in ("tools", "engine", "addons"):
        for path in sorted((src / sub).rglob("*")):
            if path.suffix not in (".cpp", ".hpp") or "test" in path.name:
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lstrip().startswith(("//", "*", "/*")):
                    continue
                for literal in re.findall(r'"([^"\n]*)"', line.split(" // ")[0]):
                    words.update(WORD.findall(literal))
    return words


def read_env(paths: Iterable[Path]) -> Dict[str, str]:
    """NAME=value lines of env files and shell wraps; `${NAME:-x}` gives x; later files win."""
    env: Dict[str, str] = {}
    pattern = re.compile(r'^(?:export\s+)?([A-Z][A-Z0-9_]*)="?([^"#]*?)"?\s*(?:#.*)?$')
    for path in paths:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pattern.match(line.strip())
            if not m:
                continue
            fallback = re.fullmatch(r"\$\{[A-Z0-9_]+:-(.*)\}", m.group(2))
            env[m.group(1)] = fallback.group(1) if fallback else m.group(2)
    return env


def unused_kernels(folders: List[Path], named: Set[str]) -> List[str]:
    out: List[str] = []
    for folder in folders:
        stems = sorted(p.stem for p in folder.glob("*.o"))
        loaded = [s for s in stems if s in named]
        for stem in (s for s in stems if s not in named):
            bases = [b for b in loaded if stem.startswith(b + "_")]
            note = f" (newer than {max(bases, key=len)})" if bases else ""
            out.append(f"kernel {folder.name} {stem}{note}")
    return out


def web_rows(web: Path) -> List[List[str]]:
    rows = []
    for line in web.read_bytes().decode("utf-8", errors="replace").splitlines():
        if line.startswith("| `GW_"):
            rows.append([c.strip() for c in line.rstrip("\r\n").split(" | ")])
    return rows


def unset_switches(rows: List[List[str]], read: Set[str], env: Dict[str, str]) -> List[str]:
    mentions: Dict[str, List[List[str]]] = {}
    for cells in rows:
        for name in sorted(set(re.findall(r"BANZ_[A-Z0-9_]+", " ".join(cells[:3])))):
            mentions.setdefault(name, []).append(cells)
    out: List[str] = []
    for name, found in sorted(mentions.items()):
        if name not in read or env.get(name, "").strip().lower() not in OFF:
            continue
        status = [c[2] if len(c) > 2 else "" for c in found]
        if NEGATIVE.search(status[-1]):
            continue
        gains = [c[0].strip("| `") for c, s in zip(found, status) if PROOF.search(s) and GAIN.search(" ".join(c[1:3]))]
        if gains:
            out.append(f"switch {name} {' '.join(gains)}")
    return out


def read_judged(path: Path) -> Set[str]:
    """First word of each line of a judged list (`<kernel or switch> <why it stays off>`), # lines left out."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {line.split()[0] for line in lines if line.strip() and not line.lstrip().startswith("#")}


def report(src: Path, kernels: List[Path], releases: List[Path], web: Path,
           judged: Set[str] = frozenset()) -> List[str]:
    literals = loader_literals(src)
    env = read_env(releases)
    named = literals | {w for value in env.values() for w in WORD.findall(value)}
    read = {w for w in literals if w.startswith("BANZ_")}
    found = unused_kernels(kernels, named) + unset_switches(web_rows(web), read, env)
    return [line for line in found if line.split()[1 if line.startswith("switch") else 2] not in judged]


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--kernels", type=Path, action="append", required=True)
    ap.add_argument("--release", type=Path, action="append", required=True)
    ap.add_argument("--web", type=Path, required=True)
    ap.add_argument("--judged", type=Path, help="kernels and switches judged off, one a line with the reason")
    args = ap.parse_args(argv)
    paths = [args.src, args.web, *args.kernels, *args.release, *([args.judged] if args.judged else [])]
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"refuse: missing {', '.join(map(str, missing))}", file=sys.stderr)
        return 2
    judged = read_judged(args.judged) if args.judged else set()
    lines = report(args.src, args.kernels, args.release, args.web, judged)
    print("\n".join(lines) if lines else "none: every staged kernel is loaded and every proven switch is set")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
