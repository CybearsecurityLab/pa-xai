"""Every generated macro the paper cites must exist before the paper is shared.

A missing macro does not degrade gracefully: the compile stops, and whoever is
holding the file sees an undefined control sequence rather than a number. That
happened once because macros were emitted by the generator but the regenerated
file was never copied into the paper, so the two drifted silently.

This compares the macros the paper (and its generated figure and table inputs)
cites against the macros the macro file defines, and fails loudly on any it
cannot resolve. Run it after regenerating the macro file and before any push.

Run:
    uv run --no-sync python scripts/check_paper_macros.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Generated macros end in "est" (a point estimate) or "ci" (an interval); the
# pattern deliberately ignores LaTeX's own control words, which do not.
GENERATED = re.compile(r"\\([a-z][A-Za-z]*(?:est|ci))\b")
DEFINED = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="docs/paper/ndss.tex")
    ap.add_argument("--macros", default="docs/paper/cis_macros.tex")
    ap.add_argument("--figures", default="docs/paper/figures")
    args = ap.parse_args()

    paper = Path(args.paper)
    if not paper.exists():
        print(f"paper not found: {paper}", file=sys.stderr)
        return 2

    text = paper.read_text()
    inputs = sorted(Path(args.figures).glob("*.tex")) if Path(args.figures).is_dir() else []
    for f in inputs:
        text += f.read_text()

    defined = set(DEFINED.findall(Path(args.macros).read_text()))
    used = set(GENERATED.findall(text))
    missing = sorted(used - defined)

    print(f"{len(defined)} macros defined, {len(used)} cited across "
          f"{1 + len(inputs)} files")
    if missing:
        print(f"MISSING {len(missing)}:", file=sys.stderr)
        for m in missing:
            print(f"  \\{m}", file=sys.stderr)
        print("\nRegenerate with compute_cis.py and copy the file into the paper.",
              file=sys.stderr)
        return 1
    print("every cited macro resolves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
