"""Check that every certified result still matches what was certified.

A certification records the SHA-256 of the bytes a reviewer approved. If a file
in docs/results/ is later edited, regenerated, or replaced without going back
through review, the hash stops matching and this fails. That is the point: the
folder is only authoritative if its contents cannot drift after approval.

Exit codes:
    0  every file matches its manifest entry
    1  a file is unregistered, altered, or missing

Run directly, or let the stop hook run it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "results"
MANIFEST = RESULTS / "MANIFEST.json"
EXEMPT = {"MANIFEST.json", "README.md"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not RESULTS.exists():
        return 0
    entries = {}
    if MANIFEST.exists():
        entries = json.loads(MANIFEST.read_text()).get("entries", {})

    problems: list[str] = []
    on_disk = {p.name for p in RESULTS.iterdir() if p.is_file() and p.name not in EXEMPT}

    for name in sorted(on_disk):
        rec = entries.get(name)
        if rec is None:
            problems.append(
                f"{name}: present in docs/results/ but never certified. "
                "Copy it in with scripts/certify_results.py after a reviewer certifies it."
            )
            continue
        actual = sha256(RESULTS / name)
        if actual != rec.get("sha256"):
            problems.append(
                f"{name}: contents changed since certification "
                f"(certified {rec.get('sha256', '')[:12]}, now {actual[:12]}). "
                "Re-certify it or restore the approved copy."
            )

    for name in sorted(set(entries) - on_disk):
        problems.append(f"{name}: certified in the manifest but missing from docs/results/.")

    if problems:
        print("Certified-results check FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"certified-results check passed ({len(on_disk)} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
