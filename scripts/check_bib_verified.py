"""Is every bibliography currently on disk one that was actually verified?

This asks the question the right way round. An earlier design set a marker when
the Write or Edit tool touched a `.bib`, which only ever guaranteed "no
unverified bibliography written BY THOSE TOOLS". A shell redirect, an editor, a
script, or a patch all slipped past it.

Here the file itself is the evidence: hash whatever is on disk now and look for
that exact hash in the verification ledger. Nothing about HOW the bytes got there
matters, which is the property a guard like this needs.

Exit codes:
    0  every bibliography on disk matches a recorded verification
    1  some bibliography is unverified or has changed since it was verified
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "docs" / "paper"
LEDGER = PAPER / ".bib_verification_log.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_hashes() -> set[str]:
    if not LEDGER.exists():
        return set()
    try:
        data = json.loads(LEDGER.read_text())
    except json.JSONDecodeError:
        return set()
    return {v.get("sha256", "") for v in data.get("verifications", [])}


def main() -> int:
    if not PAPER.exists():
        return 0
    bibs = sorted(PAPER.glob("*.bib"))
    if not bibs:
        return 0

    known = verified_hashes()
    problems = []
    for bib in bibs:
        digest = sha256(bib)
        if digest not in known:
            problems.append(
                f"{bib.name}: current contents ({digest[:12]}) do not match any "
                "recorded verification."
            )

    if problems:
        print("Bibliography verification check FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print(
            "\nA bibliography must be checked by an independent verifier (web "
            "search: authors, exact title, venue, year, and that each work "
            "supports the claim citing it; escalate anything unobtainable) "
            "before it can ship. Record the result with:\n"
            "  uv run --no-sync python scripts/verify_bib.py --record <report>",
            file=sys.stderr,
        )
        return 1

    print(f"bibliography check passed ({len(bibs)} file(s) verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
