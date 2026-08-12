"""Record that a bibliography has been independently verified.

Verification is recorded against the SHA-256 of the bytes on disk at the moment
of recording. That is what lets the stop-time check ask the only question that
matters: is the bibliography sitting here right now one that somebody actually
checked? A later edit changes the hash and the answer becomes no, whether the
edit came from a tool, a shell redirect, an editor, or a patch.

Run:
    uv run --no-sync python scripts/verify_bib.py --record <path to the verifier's report>
    uv run --no-sync python scripts/verify_bib.py --status
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "docs" / "paper"
LEDGER = PAPER / ".bib_verification_log.json"
MARKER = PAPER / ".bib_unverified.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", help="file holding the verifier's written report")
    ap.add_argument("--bib", help="bibliography to record (default: every .bib in docs/paper)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    bibs = [Path(args.bib)] if args.bib else sorted(PAPER.glob("*.bib"))
    bibs = [b if b.is_absolute() else REPO / b for b in bibs]

    if args.status:
        from check_bib_verified import verified_hashes  # noqa: E402
        known = verified_hashes()
        for b in bibs:
            state = "verified" if sha256(b) in known else "PENDING VERIFICATION"
            print(f"{b.name}: {state}")
        return 0

    if not args.record:
        print("error: --record is required (the verifier's written report)", file=sys.stderr)
        return 1

    rec = Path(args.record)
    if not rec.is_absolute():
        rec = REPO / rec
    if not rec.exists():
        print(f"error: verification record not found: {rec}", file=sys.stderr)
        return 1

    text = rec.read_text()
    upper = text.upper()
    if "ESCALATE" in upper and "NO ESCALATIONS" not in upper:
        print(
            "error: the report contains an unresolved ESCALATION. Entries that "
            "could not be confirmed must be settled with the user before the "
            "bibliography counts as verified.",
            file=sys.stderr,
        )
        return 1

    entries = []
    if LEDGER.exists():
        entries = json.loads(LEDGER.read_text()).get("verifications", [])

    for bib in bibs:
        if not bib.exists():
            print(f"error: bibliography missing: {bib}", file=sys.stderr)
            return 1
        digest = sha256(bib)
        entries.append({
            "bib": str(bib.relative_to(REPO)),
            "sha256": digest,
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "record": text.strip()[:8000],
        })
        print(f"recorded {bib.name} @ {digest[:12]}")

    LEDGER.write_text(json.dumps({"verifications": entries}, indent=2))
    MARKER.unlink(missing_ok=True)
    print(f"bibliography verified ({len(entries)} verification(s) on file)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
