"""Pre-tool hook: refuse direct writes into docs/results/.

The certified-results folder is append-only through scripts/certify_results.py,
because that is what attaches a reviewer verdict and a scope to each artifact. A
direct write would place a file there with no provenance, which is exactly the
state the folder exists to prevent.

Blocking here rather than in a written instruction is deliberate: an instruction
can be skipped, and this cannot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUARDED = REPO / "docs" / "results"
ALLOWED = {"README.md"}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0

    tool_input = payload.get("tool_input") or {}
    raw = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not raw:
        return 0

    target = Path(raw)
    if not target.is_absolute():
        target = REPO / target
    try:
        rel = target.resolve().relative_to(GUARDED.resolve())
    except (ValueError, OSError):
        return 0

    if rel.name in ALLOWED:
        return 0

    print(
        f"Blocked: {rel} is in the certified-results folder, which cannot be "
        "written directly.\n"
        "An artifact enters docs/results/ only after a Fable reviewer "
        "(results-certifier) certifies it, via:\n"
        "  uv run --no-sync python scripts/certify_results.py --source <artifact> "
        "--claim <claim> --certified-by <agent-id> --review <verdict file>\n"
        "That records the reviewer's verdict, the certified scope, and a hash, "
        "none of which a direct write would attach.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
