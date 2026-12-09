"""S1 aggregator: confidence intervals & significance tests for reported quantities.

READ-ONLY. Reads existing result JSON/CSV files under ``experiments/1/results`` and
emits TWO new files (and nothing else):

  * ``experiments/1/results/cis.json``       machine-readable  item -> {estimate,
        ci_low, ci_high, method, n, [p_value, test, note, label]}
  * ``experiments/1/results/cis_macros.tex`` LaTeX ``\\newcommand`` macros the paper
        can ``\\input`` (e.g. ``\\newcommand{\\overlapCICci}{0.209 to 0.242}``).

This script NEVER modifies any existing results file. It follows the plan in
``docs/STATS_ERRORBARS_PLAN.md`` (script column "S1"), and for every item the plan
assigns to another script (S2/S3/S4/S5 per-unit dumps) or that depends on the
still-regenerating protocol-aware attributions, it records a "PENDING (regenerate)"
entry instead of crashing.

Methods used (see plan §0):
  * per-unit means            -> 2000-resample bootstrap percentile 95% CI (only when
                                 the per-unit array is actually saved; otherwise the
                                 already-saved bootstrap CI is surfaced verbatim).
  * proportions               -> Wilson score 95% interval; boundary (0/100%) ->
                                 one-sided Clopper-Pearson bound.
  * across-dataset averages   -> mean +/- sd across the 5 datasets (n=5, sd not CI).
  * Pearson r                 -> Fisher z-transform 95% CI (n = feature/group count).
  * paired null comparisons   -> paired Wilcoxon signed-rank + bootstrap CI on the
                                 paired difference.

Run:  uv run --no-sync python experiments/1/compute_cis.py
      (add --pa-ready once the protocol-aware regeneration has finished, to compute
       the protocol-aware-attribution-dependent items too.)
"""

import argparse
import csv
import json
import math
from pathlib import Path
from _results_root import results_root

import numpy as np
from scipy import stats

RESULTS = results_root(Path(__file__).resolve().parent / "results")
NORMAL = RESULTS / "normal"
PA = RESULTS / "protocol-aware"
PERUNIT = RESULTS / "perunit"  # S2/S3/S4/S5 per-unit array dumps
EXP2 = Path(__file__).resolve().parent.parent / "2" / "results"  # exp2 adversarial/robustness

DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15", "nsl-kdd", "cic-iiot-2025"]
# short alphabetic tags for LaTeX macro names (macro names cannot contain digits/hyphens)
DS_TAG = {
    "cic-ids-2017": "CIC",
    "cse-cic-ids2018": "CSE",
    "unsw-nb15": "UNSW",
    "nsl-kdd": "NSL",
    "cic-iiot-2025": "IIOT",
}
# exp2 macro-name tags (letters only; eps/method strings carry digits/hyphens)
EPS_TAG = {0.01: "EpsA", 0.05: "EpsB", 0.1: "EpsC", 0.2: "EpsD", 0.3: "EpsE"}
METHOD_TAG = {
    "SHAP": "Shap", "LIME": "Lime", "IG": "Ig", "DeepLIFT": "Deeplift",
    "PA-SHAP": "PaShap", "PA-LIME": "PaLime", "PA-IG": "PaIg", "PA-DeepLIFT": "PaDeeplift",
}
PA_FAMILY = {"LIME": "PA-LIME", "SHAP": "PA-SHAP", "IG": "PA-IG", "DeepLIFT": "PA-DeepLIFT"}
EXP2_EPS = {"fgsm": [0.01, 0.05, 0.1, 0.2, 0.3], "pgd": [0.01, 0.05, 0.1]}

Z95 = 1.959963984540054  # two-sided 95% normal quantile

# --------------------------------------------------------------------------------------
# registry + macro emission
# --------------------------------------------------------------------------------------

REGISTRY = {}          # item_key -> record dict
_MACRO_SEEN = set()


def _macro_name(name):
    """Sanitise to a valid LaTeX control-word (letters only), keep it unique."""
    base = "".join(ch for ch in name if ch.isalpha())
    if not base:
        base = "macro"
    cand = base
    i = 2
    while cand in _MACRO_SEEN:
        # append roman-ish suffix without digits
        cand = base + _int_to_alpha(i)
        i += 1
    _MACRO_SEEN.add(cand)
    return cand


def _int_to_alpha(n):
    out = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        out = chr(ord("a") + r) + out
    return out.upper()


def add(key, estimate=None, ci_low=None, ci_high=None, method="", n=None,
        p_value=None, test=None, note=None, label=None, macro=None, emit_macro=True):
    """Record one item and (optionally) queue a LaTeX macro for its interval."""
    rec = {"method": method}
    if estimate is not None:
        rec["estimate"] = _f(estimate)
    if ci_low is not None:
        rec["ci_low"] = _f(ci_low)
    if ci_high is not None:
        rec["ci_high"] = _f(ci_high)
    if n is not None:
        rec["n"] = int(n)
    if p_value is not None:
        rec["p_value"] = _f(p_value)
    if test is not None:
        rec["test"] = test
    if note is not None:
        rec["note"] = note
    if label is not None:
        rec["label"] = label
    if macro is not None and emit_macro:
        rec["macro"] = _macro_name(macro)
    REGISTRY[key] = rec
    return rec


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if math.isnan(v):
        return None
    return v


def pending(key, why, macro=None):
    rec = {"status": "PENDING (regenerate)", "reason": why}
    REGISTRY[key] = rec
    return rec


# --------------------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------------------

def wilson_ci(k, n, z=Z95):
    """Wilson score 95% interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cp_one_sided_lower(n, alpha=0.05):
    """One-sided 95% lower bound when all n trials are successes (p_hat = 1)."""
    return alpha ** (1.0 / n) if n > 0 else float("nan")


def cp_one_sided_upper(n, alpha=0.05):
    """One-sided 95% upper bound when zero of n trials are successes (p_hat = 0)."""
    return 1.0 - alpha ** (1.0 / n) if n > 0 else float("nan")


def proportion_interval(rate, n):
    """Return (low, high, method) choosing Wilson or a one-sided CP boundary bound."""
    k = int(round(rate * n))
    if k >= n:
        return (cp_one_sided_lower(n), 1.0, "Clopper-Pearson one-sided 95% lower bound")
    if k <= 0:
        return (0.0, cp_one_sided_upper(n), "Clopper-Pearson one-sided 95% upper bound")
    lo, hi = wilson_ci(k, n)
    return (lo, hi, "Wilson score 95%")


def fisher_z_ci(r, n, z=Z95):
    """95% CI for Pearson r via the Fisher z-transform (n = number of paired units)."""
    if n is None or n <= 3 or abs(r) >= 1.0:
        return (float("nan"), float("nan"))
    zr = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return (math.tanh(zr - z * se), math.tanh(zr + z * se))


def bootstrap_mean_ci(values, n_boot=2000, seed=0):
    """2000-resample bootstrap percentile 95% CI for the mean of a per-unit array."""
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    rs = np.random.RandomState(seed)
    means = np.array([a[rs.randint(0, a.size, a.size)].mean() for _ in range(n_boot)])
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def two_proportion_ztest(k1, n1, k2, n2):
    """Pooled two-sided 2-proportion z-test. Returns (diff=p1-p2, z, p_value)."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        return (p1 - p2, 0.0, 1.0)
    z = (p1 - p2) / se
    p = math.erfc(abs(z) / math.sqrt(2.0))  # two-sided normal p-value
    return (p1 - p2, z, p)


def normal_mean_ci(mean, std, n, z=Z95):
    """Normal-approximation (Wald) 95% CI on a mean given saved std and count."""
    if n is None or n <= 0 or std is None:
        return (float("nan"), float("nan"))
    half = z * std / math.sqrt(n)
    return (mean - half, mean + half)


def across_dataset_sd(values):
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return (float("nan"), float("nan"), 0)
    return (float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0, int(a.size))


def read_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def read_summary_csv(path):
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def pa_ready(args):
    """Whether protocol-aware attributions may be read (default: no, they regenerate)."""
    return bool(args.pa_ready)


# --------------------------------------------------------------------------------------
# feature counts (Fisher-z n for the per-feature faithfulness Pearson) — from the
# saved validity-alignment map; verified to equal the n recovered by inverting the
# stored faithfulness_p_value (see report).
# --------------------------------------------------------------------------------------

def feature_counts():
    d = read_json(RESULTS / "validity" / "validity_results.json")
    out = {}
    if d and "datasets" in d:
        for ds, v in d["datasets"].items():
            out[ds] = v.get("alignment", {}).get("n_data_features")
    return out


# --------------------------------------------------------------------------------------
# ITEM 3 / 8 — Table I faithfulness Pearson r, Fisher-z CIs (+ surface stored p-values)
# --------------------------------------------------------------------------------------

def item_table1_faithfulness(args):
    nfeat = feature_counts()
    for ds in DATASETS:
        n = nfeat.get(ds)
        rows = read_json(NORMAL / ds / "evaluation_metrics.json")
        if not rows:
            pending(f"tableI_faith_std.{ds}", f"{NORMAL/ds/'evaluation_metrics.json'} missing")
            continue
        for row in rows:
            r = row.get("faithfulness_correlation")
            p = row.get("faithfulness_p_value")
            if r is None:
                continue
            lo, hi = fisher_z_ci(r, n)
            key = f"tableI_faith_std.{ds}.{row['model']}.{row['method']}"
            macro = f"faithStd{DS_TAG.get(ds,ds)}{row['model']}{row['method']}"
            add(key, estimate=r, ci_low=lo, ci_high=hi,
                method="Fisher-z 95% CI on per-feature Pearson r", n=n,
                p_value=p, test="Pearson (stored p-value)", macro=macro)
    # PA arm depends on the regenerating protocol-aware attributions
    if pa_ready(args):
        for ds in DATASETS:
            n = nfeat.get(ds)
            rows = read_json(PA / ds / "evaluation_metrics.json")
            if not rows:
                pending(f"tableI_faith_pa.{ds}", f"{PA/ds/'evaluation_metrics.json'} missing")
                continue
            for row in rows:
                r = row.get("faithfulness_correlation")
                if r is None:
                    continue
                lo, hi = fisher_z_ci(r, n)
                key = f"tableI_faith_pa.{ds}.{row['model']}.{row['method']}"
                macro = f"faithPA{DS_TAG.get(ds,ds)}{row['model']}{row['method']}"
                add(key, estimate=r, ci_low=lo, ci_high=hi,
                    method="Fisher-z 95% CI on per-feature Pearson r", n=n,
                    p_value=row.get("faithfulness_p_value"),
                    test="Pearson (stored p-value)", macro=macro)
    else:
        pending("tableI_faith_pa.*",
                "protocol-aware evaluation_metrics.json derives from regenerating "
                "attributions; rerun with --pa-ready after regeneration")

    # item 8 audit convenience: RF-LIME faithfulness sign across the 5 datasets (std arm)
    rf_lime = {}
    for ds in DATASETS:
        rows = read_json(NORMAL / ds / "evaluation_metrics.json") or []
        for row in rows:
            if row.get("model") == "RF" and row.get("method") == "LIME":
                rf_lime[ds] = row.get("faithfulness_correlation")
    if rf_lime:
        add("audit_rf_lime_faith_std_perdataset",
            method="descriptive (per-dataset std RF-LIME r; PA arm PENDING)",
            note=json.dumps({k: _f(v) for k, v in rf_lime.items()}),
            emit_macro=False)


# --------------------------------------------------------------------------------------
# ITEM 9 — protocol-valid faithfulness ablation, Fisher-z CIs (both arms, stable file)
# --------------------------------------------------------------------------------------

def item_faithfulness_ablation(args):
    across: dict[tuple[str, str, str], list[float]] = {}
    for ds in DATASETS:
        rows = read_json(RESULTS / f"faithfulness_ablation_{ds}.json")
        if not rows:
            pending(f"ablation_faith.{ds}", f"faithfulness_ablation_{ds}.json missing")
            continue
        for row in rows:
            for arm in ("standard", "protocol_valid"):
                r = row.get(f"{arm}__faithfulness_correlation")
                p = row.get(f"{arm}__faithfulness_p_value")
                n = row.get(f"{arm}__n_closure_groups")
                if r is None:
                    continue
                lo, hi = fisher_z_ci(r, n)
                key = f"ablation_faith.{ds}.{row['model']}.{row['method']}.{arm}"
                macro = f"ablFaith{DS_TAG.get(ds,ds)}{row['model']}{row['method']}{arm}"
                add(key, estimate=r, ci_low=lo, ci_high=hi,
                    method="Fisher-z 95% CI on per-closure-group Pearson r", n=n,
                    p_value=p, test="Pearson (stored p-value)", macro=macro)
                across.setdefault((row["model"], row["method"], arm), []).append(r)

    # The prose quotes the across-dataset mean of this ablation, which previously
    # had no macro and was therefore retyped by hand and went stale. Emit it.
    for (model, method, arm), vals in sorted(across.items()):
        mean, sd, k = across_dataset_sd(vals)
        add(f"ablation_faith_mean.{model}.{method}.{arm}",
            estimate=mean, ci_low=mean - sd, ci_high=mean + sd,
            method="mean +/- sd ACROSS datasets (sd not CI)", n=k,
            macro=f"ablFaithMean{model}{method}{arm}")


# --------------------------------------------------------------------------------------
# ITEM 5 / 6 — Table II across-dataset averages (mean +/- sd, n=5) faith/stab/eff
# --------------------------------------------------------------------------------------

def item_table2_across_datasets(args):
    # standard generation: normal/<ds>/summary.csv, grouped by (model,method)
    groups = {}
    for ds in DATASETS:
        for row in read_summary_csv(NORMAL / ds / "summary.csv"):
            key = (row["model"], row["method"])
            groups.setdefault(key, {"faith": [], "stab": [], "eff": [],
                                    "spars": [], "compl": []})
            groups[key]["faith"].append(float(row["faithfulness_correlation"]))
            groups[key]["stab"].append(float(row["stability_jaccard_mean"]))
            groups[key]["eff"].append(float(row["time_per_sample_ms"]))
            groups[key]["spars"].append(float(row["sparsity_mean"]))
            groups[key]["compl"].append(float(row["complexity_normalized"]))
    for (model, method), v in sorted(groups.items()):
        for metric, tag, lname in (("faith", "faith", "Faith"),
                                   ("stab", "stab", "Stab"),
                                   ("eff", "eff", "Eff"),
                                   ("spars", "spars", "Spars"),
                                   ("compl", "compl", "Compl")):
            mean, sd, k = across_dataset_sd(v[metric])
            note = None
            if metric == "stab" and sd == 0.0:
                note = "exact 1.00 for deterministic explainers (LIME is the only varying method)"
            key = f"tableII_std.{model}.{method}.{tag}"
            macro = f"avg{lname}Std{model}{method}"
            add(key, estimate=mean, ci_low=mean - sd, ci_high=mean + sd,
                method="mean +/- sd ACROSS datasets (n=5, sd not CI)", n=k,
                note=note, macro=macro)
    if not pa_ready(args):
        pending("tableII_pa.*",
                "protocol-aware summary.csv derives from regenerating attributions; "
                "rerun with --pa-ready")
    else:
        pa_groups = {}
        for ds in DATASETS:
            for row in read_summary_csv(PA / ds / "summary.csv"):
                key = (row["model"], row["method"])
                pa_groups.setdefault(key, {"faith": [], "stab": [], "eff": [],
                                           "spars": [], "compl": []})
                pa_groups[key]["faith"].append(float(row["faithfulness_correlation"]))
                pa_groups[key]["stab"].append(float(row["stability_jaccard_mean"]))
                pa_groups[key]["eff"].append(float(row["time_per_sample_ms"]))
                pa_groups[key]["spars"].append(float(row["sparsity_mean"]))
                pa_groups[key]["compl"].append(float(row["complexity_normalized"]))
        for (model, method), v in sorted(pa_groups.items()):
            for metric, tag, lname in (("faith", "faith", "Faith"),
                                       ("stab", "stab", "Stab"),
                                       ("eff", "eff", "Eff"),
                                       ("spars", "spars", "Spars"),
                                       ("compl", "compl", "Compl")):
                mean, sd, k = across_dataset_sd(v[metric])
                key = f"tableII_pa.{model}.{method}.{tag}"
                macro = f"avg{lname}PA{model}{method}"
                add(key, estimate=mean, ci_low=mean - sd, ci_high=mean + sd,
                    method="mean +/- sd ACROSS datasets (n=5, sd not CI)", n=k,
                    macro=macro)

    # item 7 sign test (PA vs std on 8 pairs) needs the PA Table II numbers
    if not pa_ready(args):
        pending("audit_sign_test_pa_vs_std",
                "sign test over PA-vs-std Table II pairs needs regenerated PA faith")


# --------------------------------------------------------------------------------------
# ITEM 10 / 15 — Table III standard-generation EPV + per-constraint-family EPV (Wilson)
# --------------------------------------------------------------------------------------

def item_epv_validity(args):
    d = read_json(RESULTS / "validity" / "validity_results.json")
    if not d or "datasets" not in d:
        pending("epv_std.*", "validity/validity_results.json missing")
        return
    for ds, v in d["datasets"].items():
        std = v.get("standard_lime")
        if not std:
            continue
        n = std.get("n_rows")
        rate = std.get("valid_rate")
        if rate is not None and n:
            lo, hi, meth = proportion_interval(rate, n)
            add(f"epv_std.{ds}", estimate=rate, ci_low=lo, ci_high=hi, method=meth, n=n,
                macro=f"epvStd{DS_TAG.get(ds,ds)}")
        # per-constraint-family EPV (valid rate = 1 - pct_violating)
        pv = std.get("pct_violating_by_constraint", {})
        widths = []
        for fam, pct in pv.items():
            frate = 1.0 - pct
            lo, hi, meth = proportion_interval(frate, n)
            add(f"epv_family_std.{ds}.{fam}", estimate=frate, ci_low=lo, ci_high=hi,
                method=meth, n=n, emit_macro=False)
            if not math.isnan(hi) and not math.isnan(lo):
                widths.append((hi - lo) / 2.0)
        if widths:
            add(f"epv_family_std_maxhalfwidth.{ds}", estimate=max(widths),
                method="max Wilson half-width over constraint families", n=n,
                note="single-footnote summary; per-family intervals in cis.json",
                emit_macro=False)
    # PA EPV = 100% by construction (item 11)
    add("epv_pa_all", estimate=1.0, method="exact (structural), no CI",
        label="PA enforced-point-validity = 100% by construction", emit_macro=False)


# --------------------------------------------------------------------------------------
# ITEM 14 — LIME default-sampler EPV (Wilson, n = 50 anchors x 2000 rows)
# --------------------------------------------------------------------------------------

def item_lime_default_epv(args):
    d = read_json(RESULTS / "lime_default_epv.json")
    if not d:
        pending("lime_default_epv.*", "lime_default_epv.json missing")
        return
    for ds, v in d.items():
        n = int(v.get("n_anchors", 0)) * 2000
        for field, tag in (("lime_default_epv_mean", "mean"),
                           ("lime_default_epv_tier1", "tier1")):
            rate = v.get(field)
            if rate is None or n <= 0:
                continue
            lo, hi, meth = proportion_interval(rate, n)
            add(f"lime_default_epv.{ds}.{tag}", estimate=rate, ci_low=lo, ci_high=hi,
                method=meth, n=n, macro=f"limeDefEpv{tag.title()}{DS_TAG.get(ds,ds)}")


# --------------------------------------------------------------------------------------
# ITEM 16 — real-flow calibration pass rates (Wilson, n = test flows)
# --------------------------------------------------------------------------------------

def item_realflow_calibration(args):
    d = read_json(RESULTS / "reviewer3_analyses.json")
    rc = (d or {}).get("realflow_calibration")
    if not rc:
        pending("realflow_calibration.*", "reviewer3_analyses.json missing realflow_calibration")
        return
    for ds, v in rc.items():
        n = v.get("n_test")
        for field in ("overall_valid", "tier1_valid", "tier2_valid"):
            rate = v.get(field)
            if rate is None or not n:
                continue
            lo, hi, meth = proportion_interval(rate, n)
            add(f"realflow_calib.{ds}.{field}", estimate=rate, ci_low=lo, ci_high=hi,
                method=meth, n=n, macro=f"calib{field.split('_')[0].title()}{DS_TAG.get(ds,ds)}")
        for fam, rate in (v.get("family_pass") or {}).items():
            lo, hi, meth = proportion_interval(rate, n)
            add(f"realflow_calib_family.{ds}.{fam}", estimate=rate, ci_low=lo, ci_high=hi,
                method=meth, n=n, emit_macro=False)


# --------------------------------------------------------------------------------------
# ITEM 17 — wire-level (PCAP tier-3) first-pass validity (Wilson, n = attempts/arm)
# --------------------------------------------------------------------------------------

def item_wire_level(args):
    # CIC-IDS-2017 (run of record): emitted under the historical un-namespaced
    # keys wire_level.<class>.<arm>.<field> so nothing downstream / in the paper
    # transcription breaks.
    d = read_json(RESULTS / "validity_protocol" / "validity_protocol_results.json")
    if not d or "results" not in d:
        pending("wire_level.*", "validity_protocol_results.json missing")
    else:
        for entry in d["results"]:
            cls = entry.get("class", "?")
            n = entry.get("n_attempts_per_arm")
            for arm in ("std", "pa"):
                a = entry.get(arm) or {}
                for field in ("inhouse_first_pass_rate", "external_first_pass_rate",
                              "tshark_first_pass_rate"):
                    rate = a.get(field)
                    if rate is None or not n:
                        continue
                    lo, hi, meth = proportion_interval(rate, n)
                    add(f"wire_level.{cls}.{arm}.{field}", estimate=rate, ci_low=lo,
                        ci_high=hi, method=meth, n=n, emit_macro=False)

    # CSE-CIC-IDS2018 (wire-tier extension): emitted under a dataset-namespaced
    # key wire_level.cse.<class>.<arm>.<field>. Only present once the CSE run has
    # produced validity_protocol_results_cse.json.
    dc = read_json(RESULTS / "validity_protocol" / "validity_protocol_results_cse.json")
    if not dc or "results" not in dc:
        pending("wire_level.cse.*", "validity_protocol_results_cse.json missing")
    else:
        for entry in dc["results"]:
            cls = entry.get("class", "?")
            n = entry.get("n_attempts_per_arm")
            for arm in ("std", "pa"):
                a = entry.get(arm) or {}
                for field in ("inhouse_first_pass_rate", "external_first_pass_rate",
                              "tshark_first_pass_rate"):
                    rate = a.get(field)
                    if rate is None or not n:
                        continue
                    lo, hi, meth = proportion_interval(rate, n)
                    add(f"wire_level.cse.{cls}.{arm}.{field}", estimate=rate,
                        ci_low=lo, ci_high=hi, method=meth, n=n, emit_macro=False)


# --------------------------------------------------------------------------------------
# ITEM 24 — gradient-path realizability (Wilson over path points; boundaries -> CP)
# --------------------------------------------------------------------------------------

def item_gradient_path_validity(args):
    rows = read_json(RESULTS / "gradient_path_validity.json")
    if not rows:
        pending("gradient_path_validity.*", "gradient_path_validity.json missing")
        return
    for row in rows:
        ds = row["dataset"]
        n = int(row.get("n_flows", 0)) * int(row.get("n_steps", 0))
        for field in ("pa_path_tier1_valid", "pa_path_alltier_valid",
                      "pa_path_discrete_integral", "std_path_tier1_valid",
                      "control_real_flow_tier1_valid"):
            rate = row.get(field)
            if rate is None or n <= 0:
                continue
            lo, hi, meth = proportion_interval(rate, n)
            add(f"gradient_path.{ds}.{field}", estimate=rate, ci_low=lo, ci_high=hi,
                method=meth, n=n,
                macro=f"path{''.join(w.title() for w in field.split('_'))}{DS_TAG.get(ds,ds)}"
                if field.startswith("pa_path_tier1") or field == "control_real_flow_tier1_valid"
                else None,
                emit_macro=field.startswith("pa_path_tier1") or field == "control_real_flow_tier1_valid")
    # benign-baseline gradient EPV (ig_ablation validbase arm)
    ig = read_json(RESULTS / "ig_ablation.json") or []
    for row in ig:
        ds = row.get("dataset")
        rate = row.get("epv_validbase")
        if rate is None:
            continue
        # same path-point denominator as gradient_path_validity (300 flows x 50 steps)
        n = 300 * 50
        lo, hi, meth = proportion_interval(rate, n)
        add(f"gradient_benign_baseline.{ds}", estimate=rate, ci_low=lo, ci_high=hi,
            method=meth + " (n assumed 300x50 path points, per plan item 24)", n=n,
            emit_macro=False)


# --------------------------------------------------------------------------------------
# ITEM 13 — "impossible feature in top-10 for 100% of UDP flows" -> CP lower bound
#        (+ surface standard-generation impossible-mass point estimates)
# --------------------------------------------------------------------------------------

def item_impossible_top10(args):
    rows = read_json(RESULTS / "impossible_mass.json")
    if not rows:
        pending("impossible_top10.*", "impossible_mass.json missing")
        return
    for row in rows:
        if row.get("mode") != "normal":
            continue
        ds, model, method = row["dataset"], row["model"], row["method"]
        n = row.get("n_udp_flows")
        rate = row.get("top10_impossible_rate")
        if rate is None or not n:
            continue
        lo, hi, meth = proportion_interval(rate, n)
        key = f"impossible_top10_std.{ds}.{model}.{method}"
        emit = rate >= 1.0  # the paper's "100% of UDP flows" claim
        add(key, estimate=rate, ci_low=lo, ci_high=hi, method=meth, n=n,
            macro=f"topTenImp{DS_TAG.get(ds,ds)}{model}{method}" if emit else None,
            emit_macro=emit)
    # per-flow impossible-MASS mean CI (item 12): read the S2a per-flow dumps.
    # PA arm is structurally 0 (no CI); bootstrap only the standard-generation arm.
    found_impmass = False
    for row in rows:
        if row.get("mode") != "normal":
            continue
        ds, model, method = row["dataset"], row["model"], row["method"]
        dump = PERUNIT / f"impmass_{ds}_normal_{model}_{method}.npy"
        if not dump.exists():
            continue
        try:
            mass = np.load(dump)
        except (FileNotFoundError, ValueError):
            continue
        found_impmass = True
        lo, hi = bootstrap_mean_ci(mass)
        add(f"impossible_mass_ci.{ds}.{model}.{method}",
            estimate=float(np.mean(mass)), ci_low=lo, ci_high=hi,
            method="2000-resample bootstrap percentile 95% CI over UDP flows (standard generation)",
            n=int(mass.size),
            macro=f"impMassStd{DS_TAG.get(ds,ds)}{model}{method}")
    if not found_impmass:
        pending("impossible_mass_ci.*",
                "mean per-flow impossible-mass 95% bootstrap CI needs the per-flow mass "
                "array dumped by S2a (exp_impossible_mass.py -> results/perunit/); only "
                "aggregate mean is in impossible_mass.json. Point estimates present; CI PENDING.")


# --------------------------------------------------------------------------------------
# ITEM 29 — planted-signal recovery: per-cell mean+/-sd over 5 seeds; pooled paired
#           Wilcoxon (PA vs std) + bootstrap CI on the pooled cell-mean delta
# --------------------------------------------------------------------------------------

def item_planted_signal(args):
    metrics = [("recall_at_S", "recall"), ("spearman_impVSw", "spearman"),
               ("precision_at_S", "precision")]
    planted_ds = ["cic-ids-2017", "nsl-kdd", "unsw-nb15"]
    set_sizes = set()
    for field, tag in metrics:
        pooled_std, pooled_pa = [], []
        # The gated subset and the seed-level pairing are quoted in the paper beside
        # the cell-level test, and both were literals until they disagreed with a
        # rerun. Collect them here so all three units come from one pass.
        gated_std, gated_pa = [], []
        seed_std, seed_pa = [], []
        # The bias control is a cell of the study, not an adjudicating cell. When it
        # fires, the quantity a reader needs is what is left once it is removed.
        noctl_std, noctl_pa = [], []
        gate_rows = []
        dropped_cells, partial_cells = [], []
        for ds in planted_ds:
            rows = read_json(RESULTS / f"planted_ground_truth_{ds}.json")
            if not rows:
                continue
            cells = {}
            for row in rows:
                cell = (row["model"], row["method"])
                profile = row.get("proxy_profile")
                if isinstance(profile, dict) and profile:
                    set_sizes.add(len(profile))
                s = row.get(f"std__{field}")
                p = row.get(f"pa__{field}")
                if s is None or p is None:
                    continue
                if row["model"] != "LogReg" and math.isfinite(float(s)) \
                        and math.isfinite(float(p)):
                    noctl_std.append(float(s))
                    noctl_pa.append(float(p))
                cells.setdefault(cell, {"std": [], "pa": [], "gated": False})
                cells[cell]["std"].append(s)
                cells[cell]["pa"].append(p)
                # The gate is a property of the trained classifier, not of the
                # explainer, so a cell qualifies when any of its seeds cleared it.
                if row.get("model_valid"):
                    cells[cell]["gated"] = True
                if math.isfinite(float(s)) and math.isfinite(float(p)):
                    seed_std.append(float(s))
                    seed_pa.append(float(p))
                    if row.get("model_valid"):
                        gate_rows.append((float(s), float(p)))
            for cell, v in cells.items():
                # Average over the seeds that produced a value. A single failed seed
                # is not a reason to discard the other four, and np.mean would turn
                # the whole cell, and then the whole pool, into NaN.
                std_arr = np.asarray(v["std"], dtype=float)
                pa_arr = np.asarray(v["pa"], dtype=float)
                usable = np.isfinite(std_arr) & np.isfinite(pa_arr)
                if not usable.any():
                    dropped_cells.append((ds, cell))
                    continue
                if not usable.all():
                    partial_cells.append((ds, cell, int(usable.sum()), int(usable.size)))
                sm = float(std_arr[usable].mean())
                pm = float(pa_arr[usable].mean())
                pooled_std.append(sm)
                pooled_pa.append(pm)
                if v["gated"]:
                    gated_std.append(sm)
                    gated_pa.append(pm)
                add(f"planted_cell.{ds}.{cell[0]}.{cell[1]}.{tag}",
                    estimate=pm - sm,
                    method="per-cell mean delta (PA-std) over the seeds that produced "
                           "a value; sd reported",
                    n=int(usable.sum()),
                    note=f"std_mean={sm:.4f} sd={np.std(std_arr[usable], ddof=1):.4f}; "
                         f"pa_mean={pm:.4f} sd={np.std(pa_arr[usable], ddof=1):.4f}",
                    emit_macro=False)
        if len(pooled_std) >= 2:
            deltas = np.array(pooled_pa) - np.array(pooled_std)
            lo, hi = bootstrap_mean_ci(deltas)
            try:
                wp = float(stats.wilcoxon(pooled_pa, pooled_std).pvalue)
            except ValueError:
                wp = float("nan")
            sig = (not math.isnan(wp)) and wp < 0.05
            add(f"planted_pooled.{tag}", estimate=float(deltas.mean()),
                ci_low=lo, ci_high=hi,
                method="pooled cell-mean delta (PA-std): 2000-bootstrap 95% CI",
                n=len(deltas), p_value=wp, test="paired Wilcoxon signed-rank",
                note=("NON-SIGNIFICANT: CI spans zero / p>=0.05 -> supports the "
                      "'does not improve' (equivalence) wording"
                      if (not sig) or (lo <= 0 <= hi) else
                      "SIGNIFICANT pooled difference -- author should verify wording"),
                macro=f"plantedPooled{tag.title()}")
            add(f"planted_pooled.{tag}.p",
                estimate=wp,
                method="paired Wilcoxon signed-rank p-value, unit = cell mean",
                n=len(deltas), macro=f"plantedPooled{tag.title()}P")

        # Same comparison with the seed record as the pairing unit. It is the
        # sensitivity check the null rests on, and it does not agree with the
        # cell-level test, which is the reason the paper reports both.
        if len(seed_std) >= 2:
            sd = np.array(seed_pa) - np.array(seed_std)
            slo, shi = bootstrap_mean_ci(sd)
            try:
                sp = float(stats.wilcoxon(seed_pa, seed_std).pvalue)
            except ValueError:
                sp = float("nan")
            add(f"planted_seed.{tag}", estimate=float(sd.mean()),
                ci_low=slo, ci_high=shi,
                method="pooled delta (PA-std) with the seed record as the pairing "
                       "unit: 2000-bootstrap 95% CI",
                n=len(sd), p_value=sp, test="paired Wilcoxon signed-rank",
                macro=f"plantedSeed{tag.title()}")
            add(f"planted_seed.{tag}.p", estimate=sp,
                method="paired Wilcoxon signed-rank p-value, unit = seed record",
                n=len(sd), macro=f"plantedSeed{tag.title()}P")

        if len(noctl_std) >= 2:
            nd = np.array(noctl_pa) - np.array(noctl_std)
            nlo, nhi = bootstrap_mean_ci(nd)
            try:
                np_ = float(stats.wilcoxon(noctl_pa, noctl_std).pvalue)
            except ValueError:
                np_ = float("nan")
            add(f"planted_seed_noctrl.{tag}", estimate=float(nd.mean()),
                ci_low=nlo, ci_high=nhi,
                method="seed-paired delta (PA-std) excluding the bias-control cell: "
                       "2000-bootstrap 95% CI",
                n=len(nd), p_value=np_, test="paired Wilcoxon signed-rank",
                macro=f"plantedNoCtrl{tag.title()}")
            add(f"planted_seed_noctrl.{tag}.p", estimate=np_,
                method="paired Wilcoxon signed-rank p-value, unit = seed record, "
                       "bias-control cell excluded",
                n=len(nd), macro=f"plantedNoCtrl{tag.title()}P")
            if tag == "recall":
                share = float(abs(sd.sum() - nd.sum()) / abs(sd.sum())) * 100.0 \
                    if len(seed_std) >= 2 and sd.sum() != 0 else float("nan")
                add("planted_control.share_pct", estimate=share,
                    method="share of the seed-level summed delta contributed by the "
                           "bias-control cell",
                    n=len(sd) - len(nd), macro="plantedCtrlShare")

        # Restricted to cells whose classifier demonstrably relied on S. Aggregated
        # exactly as the full pool is: cell means first, then the paired difference.
        if len(gated_std) >= 2:
            gd = np.array(gated_pa) - np.array(gated_std)
            glo, ghi = bootstrap_mean_ci(gd)
            add(f"planted_gated.{tag}", estimate=float(gd.mean()),
                ci_low=glo, ci_high=ghi,
                method="pooled cell-mean delta (PA-std) over reliance-gated cells: "
                       "2000-bootstrap 95% CI",
                n=len(gd), macro=f"plantedGated{tag.title()}")
            if tag == "recall":
                add("planted_gated.n_cells", estimate=float(len(gd)),
                    method="cells clearing the reliance gate on at least one seed",
                    n=len(gd), macro="plantedGatedCells")
                # A mean over 13 records hides that most of them are exact ties, and
                # a win count that folds ties into one side reads as a verdict.
                wins = sum(1 for s, p in gate_rows if p > s)
                losses = sum(1 for s, p in gate_rows if p < s)
                ties = sum(1 for s, p in gate_rows if p == s)
                for nm, val in (("plantedGateWinsPA", wins),
                                ("plantedGateWinsStd", losses),
                                ("plantedGateTies", ties),
                                ("plantedGateRecords", len(gate_rows))):
                    add(f"planted_gate_records.{nm}", estimate=float(val),
                        method="gate-passing seed records: PA wins / standard wins / "
                               "exact ties / total",
                        n=len(gate_rows), macro=nm)

    if set_sizes:
        # A rerun that changes the proxy screen changes |S|, and the paper states it
        # in prose; emit it so the two cannot drift apart.
        add("planted.set_size", estimate=float(max(set_sizes)),
            method="size of the planted signal set S recorded in the artifact",
            note=f"sizes seen across datasets: {sorted(set_sizes)}",
            macro="plantedSetSize")


# --------------------------------------------------------------------------------------
# ITEMS 20/21/23/25 — surface already-computed bootstrap CIs verbatim
# --------------------------------------------------------------------------------------

def item_surface_downstream(args):
    rows = read_json(RESULTS / "downstream_consequence.json")
    if not rows:
        pending("downstream.*", "downstream_consequence.json missing")
    else:
        for row in rows:
            ds = row["dataset"]
            n = row.get("n_anchors")
            for field, mtag in (("ov_std_pa", "overlapStdPa"),
                                ("ov_std_proj", "overlapStdProj"),
                                ("meanp_std", "meanpStd"), ("meanp_pa", "meanpPa"),
                                ("flip_std", "flipStd"), ("flip_pa", "flipPa"),
                                ("js_std_pa", "jsStdPa"),
                                # The surrogate-coefficient cosines are quoted in the
                                # results prose and had no macro, so they were typed by
                                # hand and could not follow a regeneration.
                                ("cos_std_pa", "cosStdPa"),
                                ("cos_std_proj", "cosStdProj"),
                                ("cos_proj_pa", "cosProjPa")):
                ci = row.get(f"ci_{field}")
                est = row.get(field)
                if ci is None or est is None:
                    continue
                add(f"downstream.{ds}.{field}", estimate=est, ci_low=ci[0], ci_high=ci[1],
                    method="2000-resample bootstrap percentile 95% CI over anchors (saved)",
                    n=n, macro=f"{mtag}{DS_TAG.get(ds,ds)}")
        # item 20 per-anchor PAIRED std-vs-valid comparison from the S3 per-anchor dumps:
        # bootstrap CI on the paired difference + paired Wilcoxon signed-rank p-value.
        found_paired = False
        for row in rows:
            ds = row["dataset"]
            dump = PERUNIT / f"downstream_peranchor_{ds}.npz"
            if not dump.exists():
                continue
            try:
                z = np.load(dump)
            except (FileNotFoundError, ValueError):
                continue
            found_paired = True
            paired = [
                ("meanp_pa_minus_std", z["meanp_pa"] - z["meanp_std"], "dsPairedMeanp"),
                ("flip_pa_minus_std", z["flip_pa"] - z["flip_std"], "dsPairedFlip"),
                ("js_std_pa", np.asarray(z["js_std_pa"], dtype=float), "dsPairedJs"),
                ("ov_std_proj_minus_pa", z["ov_std_proj"] - z["ov_std_pa"], "dsPairedOv"),
            ]
            for field, diff, mtag in paired:
                diff = np.asarray(diff, dtype=float)
                diff = diff[~np.isnan(diff)]
                if diff.size == 0:
                    continue
                lo, hi = bootstrap_mean_ci(diff)
                try:
                    wp = float(stats.wilcoxon(diff).pvalue)
                except ValueError:
                    wp = float("nan")
                add(f"downstream_paired.{ds}.{field}", estimate=float(diff.mean()),
                    ci_low=lo, ci_high=hi,
                    method="2000-resample bootstrap percentile 95% CI on paired per-anchor difference",
                    n=int(diff.size), p_value=wp, test="paired Wilcoxon signed-rank",
                    macro=f"{mtag}{DS_TAG.get(ds,ds)}")
        if not found_paired:
            pending("downstream_paired.*",
                    "paired per-anchor std-vs-valid difference CI + Wilcoxon needs the "
                    "per-anchor arrays from the S3 re-run (exp_downstream_consequence.py "
                    "-> results/perunit/; currently stores aggregates only).")

    nf = read_json(RESULTS / "lime_noisefloor.json")
    if not nf:
        pending("noisefloor.*", "lime_noisefloor.json missing")
    else:
        for ds, v in nf.items():
            n = v.get("n_anchors")
            for field, mtag in (("within_std", "floorWithinStd"),
                                ("cross_std_pa", "floorCrossStdPa")):
                est = v.get(f"{field}_overlap")
                ci = v.get(f"{field}_ci")
                if est is None or ci is None:
                    continue
                add(f"noisefloor.{ds}.{field}", estimate=est, ci_low=ci[0], ci_high=ci[1],
                    method="2000-resample bootstrap percentile 95% CI over anchors (saved)",
                    n=n, macro=f"{mtag}{DS_TAG.get(ds,ds)}")

    go = read_json(RESULTS / "grad_overlap_ci.json")
    if not go:
        pending("grad_overlap.*", "grad_overlap_ci.json missing")
    else:
        for ds, v in go.items():
            n = v.get("n_udp")
            for method in ("IG", "DeepLIFT"):
                mv = v.get(method)
                if not mv:
                    continue
                est = mv.get("overlap_mean")
                ci = mv.get("overlap_ci")
                add(f"grad_overlap.{ds}.{method}", estimate=est, ci_low=ci[0], ci_high=ci[1],
                    method="2000-resample bootstrap percentile 95% CI over UDP flows (saved)",
                    n=n, macro=f"gradOverlap{method}{DS_TAG.get(ds,ds)}")


# --------------------------------------------------------------------------------------
# ITEMS 26 / 12 / 22 / 4 — per-unit CIs that require S2/S4/S5 per-unit dumps
# --------------------------------------------------------------------------------------

def item_pending_perunit(args):
    # ---- S4: boundary-confound per-flow overlap bootstrap CI ----
    bc = read_json(RESULTS / "boundary_confound.json")
    if bc:
        found_bc = False
        for ds in bc:  # boundary_confound.json is keyed by dataset
            dump = PERUNIT / f"boundary_confound_perflow_{ds}.npz"
            if not dump.exists():
                continue
            try:
                z = np.load(dump)
            except (FileNotFoundError, ValueError):
                continue
            found_bc = True
            for pair in ("ov_std_vbase", "ov_std_pa", "ov_vbase_pa"):
                arr = np.asarray(z[pair], dtype=float)
                arr = arr[~np.isnan(arr)]
                if arr.size == 0:
                    continue
                lo, hi = bootstrap_mean_ci(arr)
                mtag = "boundaryConfound" + "".join(w.title() for w in pair.split("_"))
                add(f"boundary_confound_ci.{ds}.{pair}", estimate=float(arr.mean()),
                    ci_low=lo, ci_high=hi,
                    method="2000-resample bootstrap percentile 95% CI over UDP flows",
                    n=int(arr.size), macro=f"{mtag}{DS_TAG.get(ds,ds)}")
        if not found_bc:
            pending("boundary_confound_ci.*",
                    "three-way boundary-confound overlaps have point estimates only; the "
                    "2000-bootstrap CI over UDP flows is the S4 job (exp_boundary_confound.py "
                    "-> results/perunit/) reading saved attributions.")

    # ---- S5: LIME-stability per-sample Jaccard bootstrap CI (n=15) ----
    # The standalone seeded remeasure (15 instances, 5 runs) is superseded by the
    # pipeline's own per-instance seeding over the full explain set, and the two
    # disagree because they measure different populations. Emitting both put two
    # generated answers to one question inside the same submission, which is how a
    # stale number ships. The pipeline measurement is the one the paper reports.
    ls = None
    if ls:
        found_ls = False
        for row in ls:
            ds, model = row["dataset"], row["model"]
            dump = PERUNIT / f"lime_stability_persample_{ds}_{model}.npz"
            if not dump.exists():
                continue
            try:
                z = np.load(dump)
            except (FileNotFoundError, ValueError):
                continue
            found_ls = True
            for arm, armtag in (("std", "Std"), ("pa", "Pa")):
                arr = np.asarray(z[arm], dtype=float)
                arr = arr[~np.isnan(arr)]
                if arr.size == 0:
                    continue
                lo, hi = bootstrap_mean_ci(arr)
                add(f"lime_stability_ci.{ds}.{model}.{arm}", estimate=float(arr.mean()),
                    ci_low=lo, ci_high=hi,
                    method="2000-resample bootstrap percentile 95% CI over test samples",
                    n=int(arr.size), note="n=15 samples; wide interval expected",
                    macro=f"limeStab{armtag}{DS_TAG.get(ds,ds)}{model}")
        if not found_ls:
            pending("lime_stability_ci.*",
                    "Table I LIME stability Jaccard CI needs per-sample Jaccards (S5 dump; "
                    "exp_lime_stability_remeasure.py -> results/perunit/); "
                    "lime_stability_remeasure.json stores means only.")

    # ---- S2b: masking-baseline per-flow impossible-mass bootstrap CI ----
    mb = read_json(RESULTS / "masking_baseline.json")
    if mb:
        # masked impossible mass = 0 by construction (exact); std/PA mass CI is S2b
        add("masking_masked_mass_exact", estimate=0.0,
            method="exact (structural), no CI",
            label="masked-baseline impossible mass = 0 by construction", emit_macro=False)
        found_mm = False
        for row in mb:
            ds = row["dataset"]
            dump = PERUNIT / f"masking_mass_perflow_{ds}.npz"
            if not dump.exists():
                continue
            try:
                z = np.load(dump)
            except (FileNotFoundError, ValueError):
                continue
            found_mm = True
            for arm, armtag in (("std", "Std"), ("pa", "Pa")):
                arr = np.asarray(z[arm], dtype=float)
                arr = arr[~np.isnan(arr)]
                if arr.size == 0:
                    continue
                if arm == "pa" and np.all(arr == 0):
                    add(f"masking_mass_ci.{ds}.pa", estimate=0.0,
                        method="exact (structural), no CI",
                        label="PA masking-baseline impossible mass = 0 by construction",
                        n=int(arr.size), emit_macro=False)
                    continue
                lo, hi = bootstrap_mean_ci(arr)
                add(f"masking_mass_ci.{ds}.{arm}", estimate=float(arr.mean()),
                    ci_low=lo, ci_high=hi,
                    method="2000-resample bootstrap percentile 95% CI over UDP flows",
                    n=int(arr.size), macro=f"maskingMass{armtag}{DS_TAG.get(ds,ds)}")
        if not found_mm:
            pending("masking_mass_ci.*",
                    "std & PA impossible-mass 95% CI for the masking baseline needs the "
                    "per-flow mass array (S2b; exp_masking_baseline.py -> results/perunit/).")


# --------------------------------------------------------------------------------------
# exact-by-construction descriptive items
# --------------------------------------------------------------------------------------

def item_rra_udp_expanded(args):
    """RRA@15 LOIC-UDP expansion (cse-cic-ids2018 only, n=346): per-method bootstrap
    95% CI on std and PA RRA@15 + paired diff CI + paired Wilcoxon (pratt) std-vs-PA.
    Reads the per-flow arrays dumped by exp_rra_udp_expanded.py. PENDING if absent."""
    idx_path = PERUNIT / "rra_udp_flow_testidx.npy"
    if not idx_path.exists():
        pending("rra_udp_expanded.*",
                "per-flow arrays absent; run experiments/1/exp_rra_udp_expanded.py "
                "(dumps results/perunit/rra_udp_perflow_<method>_<mode>.npy)")
        return
    try:
        n = int(np.load(idx_path).size)
    except (FileNotFoundError, ValueError):
        pending("rra_udp_expanded.*", "rra_udp_flow_testidx.npy unreadable")
        return
    add("rra_udp_expanded.n", estimate=n,
        method="exact (census of cse-cic-ids2018 LOIC-UDP UDP-attack test flows)",
        n=n, macro="rraUdpN")
    for method in ("LIME", "IG", "DeepLIFT", "SHAP"):
        std_p = PERUNIT / f"rra_udp_perflow_{method}_std.npy"
        pa_p = PERUNIT / f"rra_udp_perflow_{method}_pa.npy"
        if not (std_p.exists() and pa_p.exists()):
            pending(f"rra_udp_expanded.{method}",
                    f"per-flow arrays for {method} absent (std/pa)")
            continue
        try:
            std_pf = np.load(std_p).astype(float)
            pa_pf = np.load(pa_p).astype(float)
        except (FileNotFoundError, ValueError):
            pending(f"rra_udp_expanded.{method}",
                    f"per-flow arrays for {method} unreadable")
            continue
        slo, shi = bootstrap_mean_ci(std_pf)
        add(f"rra_udp_expanded.{method}.std", estimate=float(std_pf.mean()),
            ci_low=slo, ci_high=shi,
            method="2000-resample bootstrap percentile 95% CI on per-flow RRA@15 (std)",
            n=int(std_pf.size), macro=f"rraUdp{method}Std")
        plo, phi = bootstrap_mean_ci(pa_pf)
        add(f"rra_udp_expanded.{method}.pa", estimate=float(pa_pf.mean()),
            ci_low=plo, ci_high=phi,
            method="2000-resample bootstrap percentile 95% CI on per-flow RRA@15 (PA)",
            n=int(pa_pf.size),
            note=("degenerate CI: PA ranks exactly 4/6 expert features top-15 on every "
                  "flow (per-flow sd=0)" if pa_pf.std() == 0 else None),
            macro=f"rraUdp{method}Pa")
        mask_p = PERUNIT / f"rra_udp_perflow_{method}_masked.npy"
        if mask_p.exists():
            # The masking baseline is quoted beside these arms in the body; a literal
            # there is how one sentence ended up mixing two runs' provenance.
            try:
                mk = np.load(mask_p).astype(float)
                mlo, mhi = bootstrap_mean_ci(mk)
                add(f"rra_udp_expanded.{method}.masked", estimate=float(mk.mean()),
                    ci_low=mlo, ci_high=mhi,
                    method="2000-resample bootstrap percentile 95% CI on per-flow "
                           "RRA@15 (masking baseline)",
                    n=int(mk.size), macro=f"rraUdp{method}Masked")
            except (FileNotFoundError, ValueError):
                pass
        diff = pa_pf - std_pf
        dlo, dhi = bootstrap_mean_ci(diff)
        try:
            wp = float(stats.wilcoxon(pa_pf, std_pf, zero_method="pratt").pvalue)
        except ValueError:
            wp = None  # all paired diffs zero -> Wilcoxon undefined (not a crash)
        add(f"rra_udp_expanded.{method}.diff", estimate=float(diff.mean()),
            ci_low=dlo, ci_high=dhi,
            method="2000-resample bootstrap percentile 95% CI on paired per-flow (PA-std)",
            n=int(diff.size), p_value=wp, test="paired Wilcoxon signed-rank (pratt)",
            macro=f"rraUdp{method}Diff")


# --------------------------------------------------------------------------------------
# EXP2 — adversarial evasion success (proportions) + adversarial-cosine robustness.
# Source of truth: experiments/2/results/<ds>/adversarial/<mode>/attack_summary.json and
# experiments/2/results/<ds>/robustness/robustness_metrics.json (post-fix regen, 07-26).
#   * evasion success rate is a binomial proportion over num_samples flows -> Wilson CI;
#     the constrained-vs-unconstrained DIFFERENCE gets a 2-proportion z-test so the
#     "constrained marginally exceeds unconstrained" claim (tab:evasion_rates / l.458)
#     receives a significance verdict. Per-sample success flags are NOT persisted, so the
#     comparison is an unpaired 2-proportion test rather than paired McNemar (noted).
#   * adversarial cosine similarity is a mean over samples. exp2 attributions are computed
#     in-process and never saved, so per-sample cosines cannot be resampled; the saved
#     mean/std/valid-count give a normal-approximation 95% CI instead of a bootstrap.
# --------------------------------------------------------------------------------------

def item_exp2_evasion(args):
    for ds in DATASETS:
        summ = {}
        for mode in ("constrained", "unconstrained"):
            summ[mode] = read_json(EXP2 / ds / "adversarial" / mode / "attack_summary.json")
        if not summ["constrained"] or not summ["unconstrained"]:
            pending(f"exp2_evasion.{ds}",
                    f"{EXP2/ds/'adversarial'}/<mode>/attack_summary.json missing")
            continue
        cc, uu = summ["constrained"], summ["unconstrained"]
        nc, nu = cc.get("num_samples"), uu.get("num_samples")
        T = DS_TAG.get(ds, ds)
        for atk in ("fgsm", "pgd"):
            rk = f"{atk}_success_rates"
            A = atk.capitalize()
            for eps in EXP2_EPS[atk]:
                ek, et = str(eps), EPS_TAG[eps]
                if rk not in cc or ek not in cc[rk] or ek not in uu.get(rk, {}):
                    continue
                rc, ru = cc[rk][ek], uu[rk][ek]
                kc, ku = int(round(rc * nc)), int(round(ru * nu))
                lo_c, hi_c, meth_c = proportion_interval(rc, nc)
                lo_u, hi_u, meth_u = proportion_interval(ru, nu)
                add(f"exp2_evasion.{ds}.{atk}.eps{eps}.constrained", estimate=rc,
                    ci_low=lo_c, ci_high=hi_c, method=meth_c, n=nc,
                    macro=f"evasCon{T}{A}{et}")
                add(f"exp2_evasion.{ds}.{atk}.eps{eps}.unconstrained", estimate=ru,
                    ci_low=lo_u, ci_high=hi_u, method=meth_u, n=nu,
                    macro=f"evasUnc{T}{A}{et}")
                diff, z, pval = two_proportion_ztest(kc, nc, ku, nu)
                se = math.sqrt(rc * (1 - rc) / nc + ru * (1 - ru) / nu)
                add(f"exp2_evasion_diff.{ds}.{atk}.eps{eps}", estimate=diff,
                    ci_low=diff - Z95 * se, ci_high=diff + Z95 * se,
                    method="constrained-minus-unconstrained evasion success; "
                           "95% CI (Wald, independent approx)", n=nc,
                    p_value=pval,
                    test="2-proportion z-test (unpaired; per-sample flags not saved)",
                    macro=f"evasDiff{T}{A}{et}")


def item_exp2_cosine(args):
    METHODS = ["SHAP", "LIME", "IG", "DeepLIFT",
               "PA-SHAP", "PA-LIME", "PA-IG", "PA-DeepLIFT"]

    def cell_n(row):
        lip = row.get("lipschitz", {})
        return lip.get("num_valid") or lip.get("num_total")

    for ds in DATASETS:
        rob = read_json(EXP2 / ds / "robustness" / "robustness_metrics.json")
        if not rob:
            pending(f"exp2_cosine.{ds}",
                    f"{EXP2/ds/'robustness'/'robustness_metrics.json'} missing")
            continue
        idx = {(r["method"], r["attack"], round(r["epsilon"], 4),
                r["constraint_mode"]): r for r in rob}
        T = DS_TAG.get(ds, ds)
        # full-grid cosine CIs (macro only for the eps=0.01 constrained CosSim band, l.568)
        for mode in ("constrained", "unconstrained"):
            mtag = "Con" if mode == "constrained" else "Unc"
            for method in METHODS:
                for atk in ("fgsm", "pgd"):
                    for eps in EXP2_EPS[atk]:
                        r = idx.get((method, atk, round(eps, 4), mode))
                        if r is None:
                            continue
                        sim = r.get("similarity", {})
                        mean = sim.get("cosine_similarity_mean")
                        sd = sim.get("cosine_similarity_std")
                        n = cell_n(r)
                        if mean is None or sd is None or not n:
                            continue
                        lo, hi = normal_mean_ci(mean, sd, n)
                        emit = (mode == "constrained" and abs(eps - 0.01) < 1e-9)
                        mac = (f"cossim{mtag}{T}{METHOD_TAG[method]}"
                               f"{atk.capitalize()}{EPS_TAG[eps]}")
                        add(f"exp2_cosine.{ds}.{method}.{atk}.eps{eps}.{mode}",
                            estimate=mean, ci_low=max(-1.0, lo), ci_high=min(1.0, hi),
                            method="normal-approx 95% CI on saved cosine mean "
                                   "(std/sqrt(n_valid)); per-sample cosines not persisted "
                                   "(no resample bootstrap)",
                            n=int(n), macro=mac, emit_macro=emit)
        # std-vs-PA family cosine differences at eps=0.01 constrained (l.570 comparison)
        for std_m, pa_m in PA_FAMILY.items():
            for atk in ("fgsm", "pgd"):
                rs = idx.get((std_m, atk, 0.01, "constrained"))
                rp = idx.get((pa_m, atk, 0.01, "constrained"))
                if not rs or not rp:
                    continue
                ms = rs["similarity"]["cosine_similarity_mean"]
                ss = rs["similarity"]["cosine_similarity_std"]
                mp = rp["similarity"]["cosine_similarity_mean"]
                sp = rp["similarity"]["cosine_similarity_std"]
                ns, npv = cell_n(rs), cell_n(rp)
                if not ns or not npv:
                    continue
                diff = mp - ms
                se = math.sqrt(ss * ss / ns + sp * sp / npv)
                add(f"exp2_cosine_diff.{ds}.{std_m}_vs_{pa_m}.{atk}.eps0.01.constrained",
                    estimate=diff, ci_low=diff - Z95 * se, ci_high=diff + Z95 * se,
                    method="PA-minus-std cosine at eps=0.01 constrained; "
                           "95% CI (independent normal approx)",
                    macro=f"cossimDiff{T}{METHOD_TAG[std_m]}{atk.capitalize()}")


def item_exact_by_construction(args):
    add("fig2_path_points", method="exact (structural), no CI",
        label="Fig. 2 standard 0% / PA 100% gradient-path points are structural", emit_macro=False)
    # UDP share of test traffic (descriptive count of a fixed test set)
    mb = read_json(RESULTS / "masking_baseline.json") or []
    for row in mb:
        add(f"udp_share.{row['dataset']}", estimate=row.get("udp_frac"),
            method="exact (descriptive count of a fixed test set), no CI",
            n=row.get("n_udp"), emit_macro=False)


# --------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------

def write_outputs():
    (RESULTS / "cis.json").write_text(json.dumps(REGISTRY, indent=2, sort_keys=True))
    lines = [
        "% Auto-generated by experiments/1/compute_cis.py -- do not edit by hand.",
        "% Each macro gives a 95% interval as 'low to high' unless noted.",
        "",
    ]
    n_ci = n_pending = n_exact = 0
    for key in sorted(REGISTRY):
        rec = REGISTRY[key]
        if rec.get("status", "").startswith("PENDING"):
            n_pending += 1
            continue
        if "exact" in rec.get("method", ""):
            n_exact += 1
        macro = rec.get("macro")
        if not macro:
            continue
        if "ci_low" in rec and "ci_high" in rec and rec["ci_low"] is not None \
                and rec["ci_high"] is not None:
            lo, hi = rec["ci_low"], rec["ci_high"]
            lines.append(f"\\newcommand{{\\{macro}ci}}{{{lo:.3g} to {hi:.3g}}}")
            if "estimate" in rec and rec["estimate"] is not None:
                lines.append(f"\\newcommand{{\\{macro}est}}{{{rec['estimate']:.3g}}}")
            n_ci += 1
        elif "estimate" in rec and rec["estimate"] is not None:
            lines.append(f"\\newcommand{{\\{macro}est}}{{{rec['estimate']:.3g}}}")
    (RESULTS / "cis_macros.tex").write_text("\n".join(lines) + "\n")
    return n_ci, n_pending, n_exact


def print_summary(args, n_ci, n_pending, n_exact):
    print("=" * 78)
    print("compute_cis.py  (READ-ONLY)   pa_ready =", pa_ready(args))
    print("=" * 78)
    computed = [k for k, v in REGISTRY.items() if not v.get("status", "").startswith("PENDING")]
    pend = [k for k, v in REGISTRY.items() if v.get("status", "").startswith("PENDING")]
    print(f"registry entries: {len(REGISTRY)}  "
          f"(computed={len(computed)}, PENDING={len(pend)})")
    print(f"macros emitted:   {n_ci} interval macros + exact/label items ({n_exact} exact)")
    print()
    print("--- computed now (sample) ---")
    for k in sorted(computed)[:14]:
        r = REGISTRY[k]
        est = r.get("estimate")
        lo, hi = r.get("ci_low"), r.get("ci_high")
        if lo is not None and hi is not None:
            print(f"  {k:52} est={_fmt(est)} CI=[{_fmt(lo)}, {_fmt(hi)}]  {r['method'][:38]}")
        else:
            print(f"  {k:52} {r.get('method','')[:50]}")
    if len(computed) > 14:
        print(f"  ... (+{len(computed)-14} more in cis.json)")
    print()
    print("--- PENDING (regenerate / needs S2-S5 per-unit dump) ---")
    for k in sorted(pend):
        print(f"  {k:34} {REGISTRY[k]['reason'][:82]}")
    print()
    print("wrote:", RESULTS / "cis.json")
    print("wrote:", RESULTS / "cis_macros.tex")


def _fmt(x):
    if x is None:
        return "  nan "
    return f"{x:.4g}"



# --------------------------------------------------------------------------------------
# Range macros. The abstract and the contributions quote spans ("3% to 68%"), which have
# no single artifact behind them and were therefore typed by hand and went stale. Derive
# each span from the same records the per-cell macros come from.
# --------------------------------------------------------------------------------------

def item_paper_ranges(args):
    def span(prefix, *, pct, exclude=(), include=()):
        # Macro names in the registry carry no est/ci suffix; that is appended when
        # the file is written, so match on the prefix alone.
        vals = [rec["estimate"] for rec in REGISTRY.values()
                if str(rec.get("macro", "")).startswith(prefix)
                and not any(x in str(rec.get("macro", "")) for x in exclude)
                and (not include or any(x in str(rec.get("macro", "")) for x in include))
                and rec.get("estimate") is not None]
        if not vals:
            return None
        lo, hi = min(vals), max(vals)
        return (lo * 100.0, hi * 100.0) if pct else (lo, hi)

    # The impossible-mass span the paper quotes is the perturbation family: the
    # gradient cells are zero by degeneracy against a zero baseline, and folding
    # them in would print a range starting at 0 for a claim about SHAP and LIME.
    # The LIME repeatability span, over every dataset and classifier, is quoted in the
    # results text; it had no macro and was the number the frozen-RNG defect corrupted.
    # The LIME repeatability span quoted in the results text is over per-dataset,
    # per-classifier cells, not over their means, because that is the spread a reader
    # of one run faces. Read it from the summary files directly.
    # The macro-F1 span the scope paragraph quotes, from the certified split table.
    try:
        rows = json.loads((RESULTS / "model_split_table.json").read_text())
        macros = [m["f1_macro"] for r in rows for m in r["models"].values() if m]
        if macros:
            add("range.modelMacro.min", estimate=min(macros), n=len(macros),
                method="minimum over dataset x model cells", macro="modelMacroMin")
            add("range.modelMacro.max", estimate=max(macros), n=len(macros),
                method="maximum over dataset x model cells", macro="modelMacroMax")
    except (FileNotFoundError, KeyError, ValueError):
        pending("range.modelMacro", "model_split_table.json missing or malformed")

    lime_cells = []
    for ds in DATASETS:
        for row in read_summary_csv(NORMAL / ds / "summary.csv"):
            if row["method"] == "LIME":
                lime_cells.append(float(row["stability_jaccard_mean"]))
    if lime_cells:
        add("range.limeStab.min", estimate=min(lime_cells),
            method="minimum over dataset x classifier cells", n=len(lime_cells),
            macro="limeStabMin")
        add("range.limeStab.max", estimate=max(lime_cells),
            method="maximum over dataset x classifier cells", n=len(lime_cells),
            macro="limeStabMax")
    else:
        pending("range.limeStab", "no standard LIME summary rows")

    # The attribution campaign now carries CNN-GRU and CNN-LSTM, which the paper does
    # not report. Spanning over every cell in the artifact silently widened the SHAP
    # range from 33.3% to 43.7% on a CNN cell; the span must cover only the reported
    # classifiers.
    OUT_OF_SCOPE = ("CNNGRU", "CNNLSTM")
    # The SHAP-only span is quoted separately in the body; it was a literal, and it
    # mis-rounded its own lower endpoint downward.
    for prefix, name, pct, inc in (("gradOverlap", "gradOverlap", True, ()),
                                   ("impMassStd", "impMassStd", True, ("LIME", "SHAP")),
                                   ("impMassStd", "impMassStdShap", True, ("SHAP",)),
                                   ("epvStd", "epvStd", True, ())):
        got = span(prefix, pct=pct, include=inc, exclude=OUT_OF_SCOPE)
        if got is None:
            pending(f"range.{name}", f"no {prefix} items to span")
            continue
        lo, hi = got
        tag = "Pct" if pct else ""
        add(f"range.{name}.min", estimate=lo, method="minimum over the per-cell items",
            macro=f"{name}Min{tag}", emit_macro=True)
        add(f"range.{name}.max", estimate=hi, method="maximum over the per-cell items",
            macro=f"{name}Max{tag}", emit_macro=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pa-ready", action="store_true",
                    help="protocol-aware attribution regeneration has finished; compute "
                         "the protocol-aware-dependent items too")
    args = ap.parse_args()

    item_table1_faithfulness(args)     # 3, 8
    item_faithfulness_ablation(args)   # 9
    item_table2_across_datasets(args)  # 5, 6, 7
    item_epv_validity(args)            # 10, 11, 15
    item_lime_default_epv(args)        # 14
    item_realflow_calibration(args)    # 16
    item_wire_level(args)              # 17
    item_gradient_path_validity(args)  # 24
    item_impossible_top10(args)        # 13, 12
    item_planted_signal(args)          # 29
    item_surface_downstream(args)      # 20, 21, 23, 25
    item_pending_perunit(args)         # 26, 12, 22, 4, 19
    item_rra_udp_expanded(args)        # RRA@15 LOIC-UDP expansion (n=346, 4 methods)
    item_exp2_evasion(args)            # exp2 tab:evasion_rates Wilson CIs + 2-prop diff test
    item_exp2_cosine(args)             # exp2 fig CosSim normal-approx CIs + std-vs-PA diffs
    item_exact_by_construction(args)   # 2, 18
    item_paper_ranges(args)            # abstract/contribution spans

    n_ci, n_pending, n_exact = write_outputs()
    print_summary(args, n_ci, n_pending, n_exact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
