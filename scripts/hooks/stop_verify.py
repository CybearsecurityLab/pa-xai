"""Stop hook: block finishing while certified results are inconsistent.

Runs the certified-results integrity check when a turn ends. If an artifact in
docs/results/ is unregistered or has drifted from what was certified, the turn
is blocked and the reason is handed back, so the problem is fixed at the point
it was introduced rather than discovered when the paper is assembled.

The check is cheap (a hash per certified file) and touches nothing else, so it
adds no meaningful latency to a normal turn.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERIFY = REPO / "scripts" / "verify_certified_results.py"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        payload = {}

    # The hook fires again on the turn it blocks; without this it would loop.
    if payload.get("stop_hook_active"):
        return 0

    # An unverified bibliography blocks finishing. A fabricated or misattributed
    # reference compiles cleanly, so nothing else catches it.
    #
    # This hashes the file on disk rather than trusting a marker written when an
    # editing TOOL ran: a shell redirect, an editor or a patch would never have
    # set such a marker, so the guard it offered was narrower than it looked.
    bibcheck = REPO / "scripts" / "check_bib_verified.py"
    if bibcheck.exists():
        proc = subprocess.run(
            [sys.executable, str(bibcheck)], capture_output=True, text=True, cwd=str(REPO)
        )
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            return 2

    if not VERIFY.exists():
        return 0

    proc = subprocess.run(
        [sys.executable, str(VERIFY)], capture_output=True, text=True, cwd=str(REPO)
    )
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
