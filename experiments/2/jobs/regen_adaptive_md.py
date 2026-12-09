#!/usr/bin/env python3
"""Regenerate the adaptive-attack summary markdown from the saved JSON.

Used when write_markdown was improved after a long GPU run: instead of re-running
the attacks, reload the results JSON and re-render the markdown with the current
write_markdown. Run from the repo root.
"""
import importlib.util as ilu
import json
import os
import sys

exp2_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
exp2_dir = os.path.abspath(exp2_dir)
sys.path.insert(0, os.path.join(exp2_dir, "..", "commons"))
sys.path.insert(0, os.path.join(exp2_dir, "..", "1"))
sys.path.insert(0, exp2_dir)

spec = ilu.spec_from_file_location(
    "exp_adaptive_attack", os.path.join(exp2_dir, "exp_adaptive_attack.py"))
mod = ilu.module_from_spec(spec)
spec.loader.exec_module(mod)

from pathlib import Path

results_dir = Path(exp2_dir) / "results" / "adaptive"
with open(results_dir / "adaptive_attack_results.json") as f:
    all_results = json.load(f)
mod.write_markdown(all_results, results_dir / "adaptive_attack_summary.md")
print(f"Regenerated {results_dir / 'adaptive_attack_summary.md'}")
