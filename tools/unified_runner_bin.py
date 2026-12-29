"""Where the tests find banz_unified_runner: BANZ_UNIFIED_RUNNER_BIN, else the newest build/<folder>/banz_unified_runner
(CMake builds it in its build folder, for example build/linux-x86_64 as QUICKSTART configures)."""
from __future__ import annotations

import os
from pathlib import Path

NAME = "banz_unified_runner"


def find(repo_root: Path) -> Path:
    """The runner to test; when none is built, a path under build/ that names what to build."""
    given = os.environ.get("BANZ_UNIFIED_RUNNER_BIN")
    if given:
        return Path(given)
    built = [p for p in (repo_root / "build").glob(f"*/{NAME}") if p.is_file()]
    if not built:
        return repo_root / "build" / "<build folder>" / NAME
    return max(built, key=lambda p: p.stat().st_mtime)
