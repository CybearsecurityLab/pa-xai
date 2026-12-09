#!/usr/bin/env python3
"""Assemble SUMMARY.md for the three Table-1 validation experiments.

Reads whatever of exp3/exp4/exp5 JSON outputs are present and writes a single
markdown summary with the three required tables:
  * Exp 3 — medoid k-sweep agreement (per dataset/model) + k=32 verdict
  * Exp 4 — Std vs PA optimized latency with overhead ratios
  * Exp 5 — hardware-confound before/after

Missing pieces are marked "pending" (their jobs may still be queued).

Usage:
    uv run --no-sync python experiments/1/table1_validation/build_summary.py
"""

import json
from pathlib import Path

VDIR = Path(__file__).resolve().parent.parent / "results/table1_validation"


def _load(name):
    p = VDIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def exp3_section(d):
    if not d:
        return "### Exp 3 — Medoid-SHAP quality\n\n_pending: exp3_medoid_quality.json not found_\n"
    lines = ["### Exp 3 — Medoid-SHAP quality preservation (k-sweep)\n"]
    meta = d.get("meta", {})
    lines.append(f"Full background = {meta.get('n_background_full')} benign rows; "
                 f"reference = k=None (full). Acceptance: mean rho >= {meta.get('accept_rho_mean')} "
                 f"AND top-5 Jaccard >= {meta.get('accept_jaccard5_mean')}. "
                 f"n_instances={meta.get('n_instances_requested')}, host={meta.get('host')}.\n")
    lines.append("| Dataset | Model | k | rho mean | rho p5 | J@5 | J@10 | sign@10 | lat ms/s | pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    verdicts = []
    for ds, models in d["results"].items():
        for mname, r in models.items():
            for k, a in r["k_sweep"].items():
                lines.append(
                    f"| {ds} | {mname} | {k} | "
                    f"{a['spearman_rho']['mean']:.4f} | {a['spearman_rho']['p5']:.3f} | "
                    f"{a['jaccard_top5']['mean']:.3f} | {a['jaccard_top10']['mean']:.3f} | "
                    f"{a['sign_agreement_top10']['mean']:.3f} | {a['latency_ms_per_sample']:.1f} | "
                    f"{'YES' if a['passes'] else 'no'} |"
                )
            verdicts.append((ds, mname, r["k32_passes"], r["first_passing_k"]))
    lines.append("\n**Verdict per (dataset, model):**\n")
    lines.append("| Dataset | Model | k=32 passes? | first passing k |")
    lines.append("|---|---|---|---|")
    for ds, mname, k32, fpk in verdicts:
        lines.append(f"| {ds} | {mname} | {'YES' if k32 else 'NO'} | {fpk} |")
    all_pass32 = all(v[2] for v in verdicts)
    max_fpk = max((v[3] for v in verdicts if v[3] is not None), default=None)
    lines.append(
        f"\n**Overall:** k=32 {'passes for all tested (dataset,model)' if all_pass32 else 'does NOT pass for all'}. "
        f"Smallest k that passes across ALL tested configs: **k={max_fpk}**.\n"
    )
    return "\n".join(lines)


def exp4_section(d):
    if not d:
        return "### Exp 4 — Std vs PA latency\n\n_pending: exp4_latency_compare.json not found (jobs queued)_\n"
    lines = ["### Exp 4 — Latency comparability (Std vs PA, same optimized code)\n"]
    lines.append(f"Std datasets present: {d['datasets_present']['std'] or 'NONE (queued)'}; "
                 f"PA datasets present: {d['datasets_present']['pa']}.\n")
    lines.append("| Method | Std range (ms) | PA range (ms) | PA/Std ratio range |")
    lines.append("|---|---|---|---|")
    for m, dd in d["per_method"].items():
        def fmt(r):
            return f"{r['min']:.1f}–{r['max']:.1f}" if r else "pending"
        rr = dd["ratio_range"]
        rrs = f"{rr['min']:.2f}–{rr['max']:.2f}x" if rr else "pending"
        lines.append(f"| {m} | {fmt(dd['std_range'])} | {fmt(dd['pa_range'])} | {rrs} |")
    return "\n".join(lines)


def exp5_section(d):
    if not d:
        return "### Exp 5 — Hardware confound\n\n_pending: exp5_hardware_confound.json not found (job running/queued)_\n"
    lines = ["### Exp 5 — Hardware confound (old code on current HW)\n"]
    lines.append(f"Datasets present: {d['datasets_present'] or 'NONE (running/queued)'}. "
                 f"Acceptance: re-measured within {d['within_factor']}x of paper.\n")
    lines.append("| Config | Paper PA (ms) | Re-measured old-code (ms) | ratio | Optimized (ms) | verdict |")
    lines.append("|---|---|---|---|---|---|")
    for cfg, r in d["per_config"].items():
        rm = r["remeasured_oldcode_ms"]
        ratio = r["ratio_remeasured_over_paper"]
        lines.append(
            f"| {cfg} | {r['paper_pa_ms']:.1f} | "
            f"{('%.1f' % rm) if rm is not None else 'pending'} | "
            f"{('%.2f' % ratio) if ratio is not None else '-'} | "
            f"{r['optimized_pa_ms']:.1f} | {r['verdict']} |"
        )
    return "\n".join(lines)


def main():
    exp3 = _load("exp3_medoid_quality.json")
    exp4 = _load("exp4_latency_compare.json")
    exp5 = _load("exp5_hardware_confound.json")

    md = [
        "# Table-1 Validation — Blocking Pre-conditions (Exp 3/4/5)\n",
        "Auto-generated by `build_summary.py`. Re-run after jobs land to refresh.\n",
        exp3_section(exp3),
        "\n---\n",
        exp4_section(exp4),
        "\n---\n",
        exp5_section(exp5),
    ]
    out = VDIR / "SUMMARY.md"
    out.write_text("\n".join(md) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
