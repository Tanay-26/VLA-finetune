"""Delete generated datasets, runs and caches (used by `make clean`).

Written in Python rather than shell so it behaves the same on Windows and so
the set of deletable paths is an explicit, reviewable allow-list: only the
directories named below, and only inside this repository.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = [
    "data",
    "runs",
    "wandb",
    ".pytest_cache",
    ".ruff_cache",
]


def main() -> int:
    removed = []
    for name in TARGETS:
        path = (ROOT / name).resolve()
        if ROOT not in path.parents:
            raise SystemExit(f"refusing to touch {path}: outside the repository")
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(name)
    for cache in ROOT.rglob("__pycache__"):
        if ROOT in cache.resolve().parents:
            shutil.rmtree(cache, ignore_errors=True)
    print("cleaned: " + (", ".join(removed) if removed else "nothing to do"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
