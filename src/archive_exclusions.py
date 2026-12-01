"""Experiment archives that must never be selected, listed in excluded_archives.csv.

Archives are never deleted or overwritten, so a run that is known to be wrong
stays on disk beside its replacement. Selection rules such as "largest N wins"
or "newest wins" would then keep picking it whenever no newer run at the same
sample size exists - e.g. an N=32768 run made before a bug fix, when only the
N=8192 run was redone. Listing such an archive in excluded_archives.csv (repo
root, tracked, one file name per row with a reason) removes it from every
selector; the file itself stays where it is.

Matching is on the file name alone: archive names carry a timestamp, so they
are unique, and the same list then works on Windows and on the cluster.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from .paths import PROJECT_ROOT

EXCLUSIONS_FILE = PROJECT_ROOT / "excluded_archives.csv"


@lru_cache(maxsize=1)
def excluded_archives() -> dict[str, str]:
    """{archive file name: reason}. Empty if the list does not exist.

    Lines starting with '#' are comments. Whitespace and Windows line ends are
    stripped, so the file can be edited on either side.
    """
    if not EXCLUSIONS_FILE.exists():
        return {}
    with open(EXCLUSIONS_FILE, newline="", encoding="utf-8") as fh:
        rows = [line for line in fh if line.strip() and not line.lstrip().startswith("#")]
    out: dict[str, str] = {}
    for row in csv.DictReader(rows):
        name = (row.get("archive") or "").strip()
        if name:
            out[name] = (row.get("reason") or "").strip()
    return out


def is_excluded(path: str | Path) -> bool:
    return Path(path).name in excluded_archives()


def usable(paths):
    """The archives in `paths` that are not excluded, in the same order."""
    return [p for p in paths if not is_excluded(p)]
