"""Post-tool hook: a written bibliography must be independently verified.

Every edit to a `.bib` file marks it unverified. A fabricated or misattributed
reference is among the most damaging errors a paper can ship, and it is not
catchable by compiling: a wrong venue, a wrong year, a real title bolted to the
wrong authors, or a citation that does not support the sentence citing it all
build cleanly.

The marker is cleared only by `scripts/verify_bib.py`, which requires a written
verification record naming, for each entry, the source that was checked. The stop
hook refuses to finish while the marker is present, so an unverified bibliography
cannot quietly ship.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MARKER = REPO / "docs" / "paper" / ".bib_unverified.json"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0

    tool_input = payload.get("tool_input") or {}
    raw = tool_input.get("file_path") or ""
    if not raw.endswith(".bib"):
        return 0

    target = Path(raw)
    if not target.is_absolute():
        target = REPO / target
    if not target.exists():
        return 0

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"bib": str(target), "sha256": digest}, indent=2))

    print(
        f"{target.name} was modified and is now marked UNVERIFIED.\n"
        "A bibliography edit requires an independent verification pass before "
        "this turn can finish:\n"
        "  1. Run the citation verifier (a Fable reviewer) with web search. For "
        "every entry it must confirm the authors, exact title, venue, year, and "
        "that the work actually supports the claim citing it.\n"
        "  2. It must fetch the paper itself. If a paper cannot be obtained, that "
        "entry is ESCALATED to the user rather than assumed correct.\n"
        "  3. Record the result and clear the marker with:\n"
        "     uv run --no-sync python scripts/verify_bib.py --record <verification file>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
