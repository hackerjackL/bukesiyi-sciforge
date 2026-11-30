#!/usr/bin/env python3
"""Locate the code the Skill drives: the Qwen3.5-Ascend inference path.

The Skill is relocatable. Depending on where it is checked out it can sit at
any depth, for example:

    <repo>/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py
    <repo>/01_official/harness-challenge-2026/<Team>/<Skill>/scripts/migrate.py

A hard-coded ``parents[N]`` is therefore wrong in general: it silently points
at the wrong directory and every downstream path (``server.py``,
``evaluation/``, ``tests/``) breaks.

Resolution order:
  1. ``--repo-root`` / ``QWEN35_REPO_ROOT`` (explicit wins)
  2. the **vendored copy** shipped with this Skill (``assets/repo/``) — this is
     what makes the Skill self-contained, and it is version-locked to the Skill
  3. the nearest ancestor containing both ``server.py`` and ``mindspeed_mm/``
  4. an ancestor containing ``server.py`` alone (partial checkout)

The vendored copy wins over an enclosing checkout on purpose: the Skill then
always runs the code it shipped with, so its behaviour cannot drift when the
surrounding repository moves. Point ``--repo-root`` at a newer tree to opt out.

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

# The Skill directory is the parent of scripts/.
_SKILL_DIR = HERE.parent
_VENDORED = _SKILL_DIR / "assets" / "repo"


def _looks_like_repo(p: Path, markers: tuple[str, ...]) -> bool:
    return all((p / m).exists() for m in markers)


def vendored_root() -> Path | None:
    """The copy of the runtime code shipped inside this Skill, if present."""
    if _looks_like_repo(_VENDORED, _STRONG_MARKERS):
        return _VENDORED
    return None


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

    # 2. the copy this Skill ships with
    vendored = vendored_root()
    if vendored is not None:
        return vendored

    here = (start or HERE).resolve()
    chain = [here, *here.parents]

    # 3. / 4. an enclosing checkout
    for candidate in chain:
        if _looks_like_repo(candidate, _STRONG_MARKERS):
            return candidate
    for candidate in chain:
        if _looks_like_repo(candidate, _MARKERS):
            return candidate

    searched = "\n  ".join(str(p) for p in chain[:8])
    raise SystemExit(
        "Could not locate the Qwen3.5-Ascend inference code.\n"
        "Expected either the copy vendored in this Skill at "
        f"{_VENDORED} (server.py + mindspeed_mm/), or a full checkout of the "
        "open-source repository next to it.\n"
        f"Searched upward from {here}:\n  {searched}\n"
        "Fix: pass --repo-root /path/to/repo (or set QWEN35_REPO_ROOT), or run "
        "the Skill from inside a full checkout of the open-source repository.")


def server_path(repo_root: Path | None = None) -> Path:
    root = repo_root or find_repo_root()
    server = root / "server.py"
    if not server.is_file():
        raise SystemExit(f"server.py not found under {root}")
    return server


if __name__ == "__main__":
    print(find_repo_root())
