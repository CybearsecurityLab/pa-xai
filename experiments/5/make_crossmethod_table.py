"""Render the cross-method table from the benchmark artifact.

The table earlier carried six distinct footnote symbols, and every one of them
except "this method has no reference point" marked a quantity the harness had
failed to measure rather than a quantity that does not exist: a method whose
evaluation points were never assembled, a row scored on 69 flows while its
neighbours were scored on 500, a count-valued attribution declared to have no
magnitude, a background proxied instead of read. Those were fixed in the harness,
not in the table. What remains is one legitimate dash, for a method that
contrasts against no reference at all.

Columns are the same question asked of every method: where the model was
evaluated, whether the rows it contrasts against are realizable flows, whether an
impossible feature reaches the top ten, and whether a zero survives being probed.

Run (after run_benchmark.py and exp_zero_provenance.py):
    uv run --no-sync python experiments/5/make_crossmethod_table.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = [
    ("__group__", "Protocol-aware (ours)"),
    ("PA-LIME", None), ("PA-SHAP", None), ("PA-IG", None), ("PA-DeepLIFT", None),
    ("__group__", "Baselines"),
    ("std-LIME", None), ("std-SHAP", None), ("std-IG", None), ("std-DeepLIFT", None),
    ("CHILLI", None), ("TRUSTEE", None), ("DeepAID", None), ("LEMNA", None),
    ("xNIDS", None),
]


def val(cell, digits=3):
    """A measured value, or the one legitimate dash with its reason."""
    if not isinstance(cell, dict):
        return "---"
    if cell.get("na") is not None or cell.get("value") is None:
        return "---"
    v = cell["value"]
    v = v.get("value") if isinstance(v, dict) else v
    if v is None:
        return "---"
    return f"{float(v):.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="experiments/5/results/unsw-nb15/benchmark_metrics.json")
    ap.add_argument("--probe", default="experiments/5/results/zero_provenance.json")
    ap.add_argument("--out", default="docs/paper/figures/crossmethod_table.tex")
    args = ap.parse_args()

    records = {r["method"]: r for r in json.loads(Path(args.metrics).read_text())}
    probe, probe_n = {}, []
    pf = Path(args.probe)
    if pf.exists():
        _pm = json.loads(pf.read_text())["methods"]
        probe = {k: v["impossible_mass_under_probe"] for k, v in _pm.items()}
        # The probe is scored on its own per-method samples, not on the
        # explained set the other columns share; stating one flow count for
        # the whole table would be false for this column.
        probe_n = sorted({int(v["n_flows_scored"]) for v in _pm.values()
                          if v.get("n_flows_scored")})

    n_explained = next((r.get("n_explained") for r in records.values()), None)
    rows, no_ref = [], []
    for name, group in ORDER:
        if name == "__group__":
            rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\")
            continue
        r = records.get(name)
        if r is None:
            continue
        rv = val(r.get("reference_validity_full"))
        if rv == "---":
            no_ref.append(name)
        p = probe.get(name)
        rows.append(
            f"\\quad {name} & {val(r.get('query_validity_full'))} & {rv} & "
            f"{val(r.get('top10_impossible'))} & "
            f"{'---' if p is None else f'{p:.3f}'} \\\\"
        )

    body = "\n".join(rows)
    probe_lo = f"{probe_n[0]:,}".replace(",", "{,}") if probe_n else "?"
    probe_hi = f"{probe_n[-1]:,}".replace(",", "{,}") if probe_n else "?"
    note = (f"The first three columns are measured on one shared set of "
            f"{n_explained:,} flows: the union, under a frozen seed, of a "
            "class-stratified sample of the test split and a top-up to 500 "
            "protocol-mismatched flows. ".replace(",", "{,}")
            + "E-val (a fraction, not a percentage): share of the points at which the model was "
            "evaluated that pass the "
            "FULL feature-vector check, over the union of the explained flow, the points "
            "the method synthesized for it and the rows it contrasts against, weighted by "
            "how many of each it generates per flow. Those counts differ by orders of "
            "magnitude between families (about 2{,}000 for a perturbation neighborhood, "
            "200 for an integration path, two for a two-point method), and the explained "
            "flow is always among them, which sets a floor for the sparse families. Standard "
            "IG, for instance, averages 1 valid flow, 0 valid references and 200 path "
            "points of which 0.7\\% pass, giving 2.4 valid of 202. Read down a family, "
            "not across all of them. R-val: reference rows alone, same check. "
            "Imp@10: protocol-mismatched flows with an impossible feature in the top "
            "ten. Probe: impossible mass once those coordinates carry real values, on "
            "counterfactual rows and diagnostic only. It is scored on its own "
            f"per-method samples rather than the shared set, {probe_lo} to {probe_hi} "
            "flows, each drawn until the interval half-width met the stopping rule; "
            "the gradient and protocol-aware cells use the full protocol-mismatched "
            f"population of {probe_hi}. DeepAID selects five coordinates per flow, "
            "which makes its value saturate rather than grade. A dash marks a "
            "quantity the method lacks: no reference, or no per-flow attribution.")

    tex = f"""% Generated by experiments/5/make_crossmethod_table.py -- do not edit by hand.
\\begin{{table}}[t]
\\centering
\\caption{{Cross-method evaluation-point validity on UNSW-NB15.}}
\\label{{tab:crossmethod}}
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{@{{}}l cccc@{{}}}}
\\toprule
\\textbf{{Method}} & E-val & R-val & Imp@10 & Probe \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\vspace{{2pt}}
\\begin{{minipage}}{{\\columnwidth}}
\\footnotesize {note}
\\end{{minipage}}
\\end{{table}}
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(f"wrote {out}: {len(records)} methods, dashes only for {no_ref or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
