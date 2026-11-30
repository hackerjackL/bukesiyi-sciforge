#!/usr/bin/env python3
"""Locate the repository root that hosts the Qwen3.5-Ascend inference path.

The Skill is meant to be relocatable. Depending on where it is checked out it
can sit at any depth, for example:

    <repo>/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py
    <repo>/01_official/harness-challenge-2026/<Team>/<Skill>/scripts/migrate.py

A hard-coded ``parents[N]`` is therefore wrong in general: it silently points
at the wrong directory and every downstream path (``server.py``,
``evaluation/``, ``tests/``) breaks. Walk up from this file instead and pick
the first directory that actually looks like this repository.

Resolution order:
  1. ``--repo-root`` / ``QWEN35_REPO_ROOT`` (explicit wins)
  2. the nearest ancestor containing both ``server.py`` and ``mindspeed_mm/``
  3. an ancestor containing ``server.py`` alone (partial checkout)

Nothing here touches the network or the NPU.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# A directory is "the repo" when it carries the server entry point. Requiring
# mindspeed_mm/ as well catches the real repo and rejects a directory that
# merely happens to contain an unrelated server.py.
_MARKERS = ("server.py",)
_STRONG_MARKERS = ("server.py", "mindspeed_mm")


def find_repo_root(start: Path | None = None) -> Path:
    """Return the repository root, or raise with an actionable message."""
    override = os.environ.get("QWEN35_REPO_ROOT", "").strip()
    if override:
        p = Path(override).expanduser().resolve()
        if (p / "server.py").is_file():
            return p
        raise SystemExit(
            f"QWEN35_REPO_ROOT={p} does not contain server.py; "
            "point it at the Qwen3.5-Ascend repository root.")

    here = (start or HERE).resolve()
    # start may be this file's directory; begin from its parent chain.
    chain = [here, *here.parents]

    for candidate in chain:
        if all((candidate / m).exists() for m in _STRONG_MARKERS):
            return candidate
    for candidate in chain:
        if all((candidate / m).exists() for m in _MARKERS):
            return candidate

    searched = "\n  ".join(str(p) for p in chain[:8])
    raise SystemExit(
        "Could not locate the Qwen3.5-Ascend repository root.\n"
        "The Skill needs the repository that provides server.py, mindspeed_mm/, "
        "evaluation/ and tests/ next to it.\n"
        f"Searched upward from {here}:\n  {searched}\n"
        "Fix: pass --repo-root /path/to/repo (or set QWEN35_REPO_ROOT), or run "
        "the Skill from inside a full checkout of this repository.")


def server_path(repo_root: Path | None = None) -> Path:
    root = repo_root or find_repo_root()
    server = root / "server.py"
    if not server.is_file():
        raise SystemExit(f"server.py not found under {root}")
    return server


if __name__ == "__main__":
    print(find_repo_root())
