"""Check inputs before a long run, and fail with something actionable.

A city solve takes about two hours. Discovering at minute 90 that a results
file was missing, or at second 1 via a bare FileNotFoundError traceback, are
both avoidable. These helpers say what is missing, where it was expected, and
what to do about it.
"""
from __future__ import annotations

import sys
from pathlib import Path


class InputError(Exception):
    """A missing or unusable input. Printed plainly, not as a traceback."""


def require_scene(data_dir: Path) -> None:
    """The three digital-cousin files city mode needs."""
    wanted = {
        "scene.glb": "LoD2 buildings and terrain",
        "scene.json": "per-building metadata (address, year, centre lat/lon)",
        "trees.json": "lidar tree crowns",
    }
    missing = [(n, w) for n, w in wanted.items() if not (data_dir / n).is_file()]
    if not missing:
        return
    lines = [f"Scene data not found in {data_dir}", ""]
    lines += [f"  missing: {n:<12} {w}" for n, w in missing]
    lines += [
        "",
        "These come from the digital-cousin build for the AOI and are not in",
        "the repository -- the imagery they derive from is licensed.",
        "Copy them into that folder, then run this again.",
        "VIEW_THE_3D_MAP.md has the full six steps.",
    ]
    raise InputError("\n".join(lines))


def require_results(results_dir: Path, *names: str) -> None:
    """Outputs of an earlier stage that this stage reads."""
    missing = [n for n in names if not (results_dir / n).is_file()]
    if not missing:
        return
    raise InputError(
        f"Expected results not found in {results_dir}\n\n"
        + "\n".join(f"  missing: {n}" for n in missing)
        + "\n\nRun the solver first:\n"
          "  python rf_solve.py --patch 2.5 --buildings all --roofs-only")


def guard(fn):
    """Wrap a main() so an InputError prints a message and exits 2."""
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except InputError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
    wrapped.__name__ = getattr(fn, "__name__", "main")
    wrapped.__doc__ = fn.__doc__
    return wrapped
