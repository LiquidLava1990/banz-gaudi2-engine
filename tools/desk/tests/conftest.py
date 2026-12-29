"""A room with stand-in docker and hl-smi programs and a queue of its own, so that the seat is walked without a card."""
import os
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DOCKER = f'''#!/bin/bash
echo "docker $*" >> "$ROOM/calls"
[ "$1" = run ] || exit 0
for a in "$@"; do case "$a" in *:/jobs) j="${{a%:/jobs}}";; esac; done
touch "$ROOM/card4"; {sys.executable} -B "{HERE}/fake_desk.py" "$j"; rc=$?; rm -f "$ROOM/card4"; exit $rc
'''
HLSMI = '''#!/bin/bash
case "$*" in *-q*) echo "Module status : $(cat "$ROOM/status")"; exit;; esac
for m in 0 1 2 3 5 6 7; do echo "$m, 98304 MiB"; done
if [ -e "$ROOM/card4" ] || [ -e "$ROOM/busy4" ]; then echo "4, 98304 MiB"; else echo "4, 700 MiB"; fi
'''


@pytest.fixture(name="room")
def _room(tmp_path, monkeypatch):
    base = tmp_path / "a room"
    for sub in ("programs", "orch/pairlane/state", "work", "kit"):
        (base / sub).mkdir(parents=True)
    for name, text in (("docker", DOCKER), ("hl-smi", HLSMI)):
        (base / "programs" / name).write_text(text)
        (base / "programs" / name).chmod(0o755)
    (base / "status").write_text("Operational")
    (base / "orch/pairlane/queue_pairs.txt").write_text("")
    monkeypatch.setenv("ROOM", str(base))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{base}/no.sock")
    monkeypatch.setenv("PATH", f"{base}/programs:{os.environ['PATH']}")
    return base
