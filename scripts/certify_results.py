"""Copy a certified artifact into docs/results/ and record its provenance.

Only artifacts in docs/results/ may supply numbers to the paper. This script is
the only supported way in, because it is what records WHAT the artifact was
certified for. A file copied by hand has no scope attached to it, and a scope is
the whole point: it is what stops a single-dataset artifact being cited for a
five-dataset claim.

Run:
    uv run --no-sync python scripts/certify_results.py \
        --source experiments/1/results/leakage_safe/rra_udp_multiattack.json \
        --claim "RRA@15 across 8 UDP attack populations" \
        --certified-by <agent-id> --review /path/to/review.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs" / "results"
MANIFEST = RESULTS / "MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"entries": {}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="artifact to certify")
    ap.add_argument("--claim", required=True,
                    help="what this artifact is used to assert in the paper")
    ap.add_argument("--scope", default="",
                    help="the exact scope the reviewer certified it for")
    ap.add_argument("--certified-by", required=True,
                    help="the certifying reviewer's agent id")
    ap.add_argument("--review", required=True,
                    help="file holding the reviewer's verdict text")
    ap.add_argument("--supersedes", default="",
                    help="name of a certified entry this replaces; it is removed")
    ap.add_argument("--name", default="", help="destination name (default: source name)")
    args = ap.parse_args()

    src = Path(args.source)
    if not src.is_absolute():
        src = REPO / src
    if not src.exists():
        print(f"error: source does not exist: {src}", file=sys.stderr)
        return 1

    review = Path(args.review)
    if not review.is_absolute():
        review = REPO / review
    if not review.exists():
        print(f"error: review file does not exist: {review}", file=sys.stderr)
        print("certification requires the reviewer's written verdict", file=sys.stderr)
        return 1
    verdict = review.read_text()
    if "CERTIFIED" not in verdict:
        print("error: the review does not contain a CERTIFIED verdict", file=sys.stderr)
        return 1

    RESULTS.mkdir(parents=True, exist_ok=True)
    dest_name = args.name or src.name
    dest = RESULTS / dest_name

    manifest = load_manifest()

    if args.supersedes:
        old = RESULTS / args.supersedes
        if old.exists():
            old.unlink()
        manifest["entries"].pop(args.supersedes, None)
        print(f"superseded and deleted: {args.supersedes}")

    shutil.copy2(src, dest)
    manifest["entries"][dest_name] = {
        "sha256": sha256(dest),
        "source": str(src.relative_to(REPO)),
        "claim": args.claim,
        "scope": args.scope,
        "certified_by": args.certified_by,
        "certified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "review": verdict.strip()[:4000],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"certified {dest_name}\n  claim: {args.claim}\n  scope: {args.scope or '(none given)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
