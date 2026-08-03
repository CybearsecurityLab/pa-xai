"""Experiment D1.2 — FEATURE-TIER protocol-validity rate: standard LIME vs PA.

Answers the reviewer criticism that PA-XAI's protocol validity is *asserted, not
measured*.  For each tabular NIDS dataset we generate two LIME neighborhoods per
query instance and count how many generated rows are physically-valid packets
under the dataset schema (via ``pa_xai.core.validity.validity_report``):

  (a) STANDARD  — classic unconstrained Gaussian LIME (perturb every feature).
  (b) PA        — ``DomainConstraintFuzzer`` (the deployed PA-LIME generator).

Methodology notes
-----------------
* **Sigma / neighborhood size** are the paper's exact PA-LIME settings, taken
  from the code, NOT invented:
    - sigma = 0.1   (``DomainConstraintFuzzer.generate`` / ``explain_batch``
      default; ``pa_explainers.pa_explain_lime`` never overrides it)
    - num_samples = 2000  (``ExplainerConfig.lime_num_samples``)

* **Space.** The exp-1 latency pipeline runs the fuzzer in the model's
  MinMax-normalized space (values in ~[0,1]) purely for host<->GPU transfer
  efficiency.  Protocol validity, however, is defined in *physical* (raw)
  units — max>=mean>=min, integer packet counts, Flow Bytes/s = (fwd+bwd)/dur —
  and MinMax scaling does not commute with these cross-feature relations.  We
  therefore MEASURE validity in raw units.  This costs no fidelity to the
  paper's noise setting: perturbing a raw feature by ``0.1 * (train_max -
  train_min)`` is algebraically identical to perturbing its MinMax-scaled value
  by 0.1 and inverse-transforming.  We pass exactly that per-feature sigma
  vector to the same fuzzer.

* **Sanity gate.** Before comparing, we validate REAL held-out rows.  They must
  score ~>=99% valid; otherwise the predicate/tolerance is wrong.

* **Schema alignment.** Schemas are aligned to each bundle's actual column
  layout BY NAME (``_align_schema``), so a dataset whose preprocessing reorders
  or one-hot-encodes columns (NSL-KDD) still maps constraints to the right
  features; constraints referencing absent columns are dropped.  NSL-KDD has no
  hierarchical/std/cross-feature constraints and, after one-hot encoding, no
  single protocol column — so its standard-LIME validity is dominated by
  non-negativity/bounded-range/discreteness only.  A high NSL-KDD standard rate
  is expected, not a bug.

Run:
    uv run --no-sync python experiments/1/exp_validity_rate.py \
        --datasets nsl-kdd --n-instances 200          # quick sanity
    uv run --no-sync python experiments/1/exp_validity_rate.py   # all 4 (PBS)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np

# Make experiments/1 importable (data_loader, config) when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.constraints import ConstraintEnforcer  # noqa: E402
from pa_xai.core.schemas import DatasetSchema  # noqa: E402
from pa_xai.core.alignment import align_schema as _align_schema  # noqa: E402
from pa_xai.core.alignment import alignment_diagnostics as _alignment_diagnostics  # noqa: E402
from pa_xai.lime.fuzzer import DomainConstraintFuzzer  # noqa: E402
from pa_xai.core.validity import (  # noqa: E402
    validity_report,
    ValidityReport,
    ALL_CATEGORIES,
    TIER1_CATEGORIES,
    TIER2_CATEGORIES,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp_validity")

SIGMA = 0.1          # paper's PA-LIME sigma (normalized-space)
NUM_SAMPLES = 2000   # paper's lime_num_samples
SEED = 42

RESULTS_DIR = results_root(Path(__file__).resolve().parent / "results") / "validity"


# Schema alignment is provided by ``pa_xai.core.alignment`` (imported above as
# ``_align_schema`` / ``_alignment_diagnostics``) so the experiment, the deployed
# explainers, and the WS2 projector all align schemas the same way.


# ---------------------------------------------------------------------------
# Neighborhood generation (raw / physical units)
# ---------------------------------------------------------------------------

def _standard_lime_neighborhood(
    x_raw: np.ndarray, num_samples: int, sigma_vec: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Classic unconstrained Gaussian LIME: perturb EVERY feature; row 0 = query.

    Uses float32 to match the PA fuzzer's dtype so both baselines share float
    precision.  sigma_vec is the per-feature raw std (== 0.1 * train range).
    """
    d = x_raw.shape[0]
    nb = np.tile(x_raw, (num_samples, 1)).astype(np.float32)
    noise = rng.normal(0.0, 1.0, size=(num_samples, d)).astype(np.float32) * sigma_vec.astype(np.float32)
    nb[1:] += noise[1:]
    nb[0] = x_raw
    return nb


def _enforce_all(enforcer: ConstraintEnforcer, schema: DatasetSchema,
                 nb: np.ndarray, encoding: str) -> np.ndarray:
    """Run the enforcer per-protocol-group (mirrors fuzzer.generate)."""
    nb = nb.copy()
    if schema.protocol_index is not None:
        for proto in np.unique(nb[:, schema.protocol_index]):
            mask = nb[:, schema.protocol_index] == proto
            group = nb[mask]
            enforcer.enforce(group, protocol_value=float(proto), protocol_encoding=encoding)
            nb[mask] = group
    else:
        enforcer.enforce(nb, protocol_value=None, protocol_encoding=encoding)
    return nb


# ---------------------------------------------------------------------------
# Report aggregation
# ---------------------------------------------------------------------------

def _summarize(rep: ValidityReport) -> dict:
    n = rep.n_rows
    dist = rep.per_row_violations
    return {
        "n_rows": int(n),
        "valid_rate": rep.valid_rate,
        "tier1_valid_rate": rep.tier1_rate,
        "tier2_valid_rate": rep.tier2_rate,
        "pct_violating_by_constraint": rep.category_rates(),
        "n_rows_violating_by_constraint": dict(rep.per_constraint_violation_counts),
        "n_constraint_instances": dict(rep.per_constraint_instances),
        "violations_per_sample": {
            "mean": float(dist.mean()),
            "std": float(dist.std()),
            "max": int(dist.max()) if n else 0,
            "p50": float(np.percentile(dist, 50)) if n else 0.0,
            "p90": float(np.percentile(dist, 90)) if n else 0.0,
            "p99": float(np.percentile(dist, 99)) if n else 0.0,
            "pct_rows_zero_violations": float((dist == 0).mean()) if n else float("nan"),
        },
    }


def run_dataset(name: str, n_instances: int, control_rows: int) -> dict:
    logger.info("=" * 70)
    logger.info("DATASET: %s", name)
    cfg = load_config()
    bundle = load_dataset(name, cfg.data)

    schema = get_schema(DATASET_SCHEMA_MAP[name])
    align = _alignment_diagnostics(schema, bundle.feature_names)
    logger.info("  alignment: identical_order=%s schema_features=%d data_features=%d "
                "protocol_present=%s", align["identical_order"],
                align["n_schema_features"], align["n_data_features"], align["protocol_present"])
    if align["schema_only"]:
        logger.info("  schema-only features (dropped): %s", align["schema_only"])
    schema = _align_schema(schema, bundle.feature_names)
    encoding = schema.protocol_encoding

    # --- Raw (physical) space via inverse-transform ---
    scaler = bundle.scaler
    X_train_raw = scaler.inverse_transform(bundle.X_train).astype(np.float64)
    X_test_raw = scaler.inverse_transform(bundle.X_test).astype(np.float64)

    # Per-feature raw sigma == 0.1 * training range  (≡ 0.1 in MinMax space)
    feat_range = X_train_raw.max(axis=0) - X_train_raw.min(axis=0)
    sigma_vec = SIGMA * feat_range

    # ---------------- SANITY GATE: real held-out BENIGN rows ----------------
    # The calibration standard is "real *benign* traffic must pass >=99%" (the
    # M3 schema priors are validated on benign windows).  Sample the control
    # from the benign/normal class only: some schemas carry benign-specific
    # statistical priors (e.g. CIC-IIoT-2025's window-size all-or-nothing group,
    # a per-window TCP-window-size prior) that real *attack* traffic legitimately
    # violates (attacks use TCP zero-window packets -> min==0 while avg,max>0).
    # Mixing attack rows into the "benign control" spuriously fails the gate for
    # such priors; for the per-flow datasets (class-agnostic protocol invariants)
    # this is a no-op.
    rng = np.random.default_rng(SEED)
    _benign_aliases = {"benign", "normal"}
    _classes = [str(c).strip().lower() for c in bundle.label_encoder.classes_]
    _benign_ids = [i for i, c in enumerate(_classes) if c in _benign_aliases]
    if _benign_ids:
        _ctrl_pool = np.where(np.isin(bundle.y_test, _benign_ids))[0]
        logger.info("  control restricted to benign class(es) %s: %d benign test rows",
                    [bundle.label_encoder.classes_[i] for i in _benign_ids], len(_ctrl_pool))
    else:
        _ctrl_pool = np.arange(len(X_test_raw))
        logger.warning("  no benign/normal class found in label encoder; control uses all classes")
    n_ctrl = min(control_rows, len(_ctrl_pool))
    ctrl_idx = rng.choice(_ctrl_pool, size=n_ctrl, replace=False)
    ctrl_rep = validity_report(X_test_raw[ctrl_idx], schema, protocol_encoding=encoding)
    control = _summarize(ctrl_rep)
    logger.info("  CONTROL (real rows) valid rate = %.4f  (tier1=%.4f tier2=%.4f) on %d rows",
                control["valid_rate"], control["tier1_valid_rate"],
                control["tier2_valid_rate"], n_ctrl)
    # HARD per-dataset gate: real benign traffic must satisfy the schema's
    # tier-1 (hard/exact) invariants at >=99%.  A miscalibrated schema (bounds
    # real benign traffic fails, wrong protocol gating, misaligned columns)
    # must NEVER silently ship, so this raises instead of warning.
    if control["tier1_valid_rate"] < 0.99:
        offenders = {
            k: round(v, 4)
            for k, v in control["pct_violating_by_constraint"].items()
            if v > 0.005
        }
        raise RuntimeError(
            f"{name}: real-benign TIER-1 control validity "
            f"{control['tier1_valid_rate']:.4f} < 0.99 — schema is miscalibrated. "
            f"Offending constraints (fraction of benign rows violating): {offenders}"
        )
    if control["valid_rate"] < 0.99:
        offenders = {k: round(v, 4) for k, v in control["pct_violating_by_constraint"].items() if v > 0.005}
        logger.warning("  CONTROL tier-2 pulls full validity below 99%%; offending: %s", offenders)

    # ---------------- Std vs PA neighborhoods ----------------
    n_inst = min(n_instances, len(X_test_raw))
    inst_idx = rng.choice(len(X_test_raw), size=n_inst, replace=False)

    # PA fuzzer in RAW space (exact deployed generator, physical units).
    fuzzer = DomainConstraintFuzzer(schema, X_train=X_train_raw)
    enforcer = ConstraintEnforcer(schema)

    std_parts, pa_parts = [], []
    idem_max_abs = 0.0
    for j, i in enumerate(inst_idx):
        x = X_test_raw[i]
        std_nb = _standard_lime_neighborhood(x, NUM_SAMPLES, sigma_vec, rng)
        pa_nb = fuzzer.generate(x.astype(np.float64), NUM_SAMPLES, sigma_vec)
        std_parts.append(std_nb.astype(np.float64))
        pa_parts.append(pa_nb.astype(np.float64))
        # idempotence: enforcing the PA neighborhood again must not move it.
        if j < 32:  # cheap subsample
            re = _enforce_all(enforcer, schema, pa_nb.astype(np.float64), encoding)
            idem_max_abs = max(idem_max_abs, float(np.max(np.abs(re - pa_nb.astype(np.float64)))))

    std_X = np.concatenate(std_parts, axis=0)
    pa_X = np.concatenate(pa_parts, axis=0)
    logger.info("  generated std=%s pa=%s rows", std_X.shape, pa_X.shape)

    std_rep = validity_report(std_X, schema, protocol_encoding=encoding)
    pa_rep = validity_report(pa_X, schema, protocol_encoding=encoding)
    std = _summarize(std_rep)
    pa = _summarize(pa_rep)

    logger.info("  STANDARD valid rate = %.4f   PA valid rate = %.4f", std["valid_rate"], pa["valid_rate"])
    logger.info("  PA idempotence max|Δ| after re-enforce = %.3e", idem_max_abs)

    return {
        "dataset": name,
        "schema": schema.name,
        "sigma": SIGMA,
        "num_samples": NUM_SAMPLES,
        "n_instances": int(n_inst),
        "measurement_space": "raw_physical (inverse MinMax; per-feature sigma=0.1*train_range)",
        "protocol_encoding": encoding,
        "alignment": align,
        "control": control,
        "standard_lime": std,
        "pa_lime": pa,
        "pa_idempotence_max_abs_delta": idem_max_abs,
    }


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def write_markdown(all_results: dict, path: Path) -> None:
    lines: list[str] = []
    lines.append("# D1.2 — Feature-Tier Protocol-Validity Rate: Standard LIME vs PA\n")
    lines.append(
        "Fraction of generated LIME neighborhood rows that are physically-valid "
        "packets under each dataset schema, measured in **raw (physical) units**. "
        f"Settings: sigma={SIGMA} (paper PA-LIME default), num_samples={NUM_SAMPLES}. "
        "PA uses the deployed `DomainConstraintFuzzer`; per-feature raw "
        "sigma = 0.1·(train range) is algebraically identical to sigma=0.1 in "
        "MinMax space.\n"
    )

    # --- Headline: valid-row rate ---
    lines.append("## Valid-row rate (higher = more physically valid)\n")
    lines.append("| Dataset | Control (real rows) | Standard LIME | PA-LIME | PA idempotence max|Δ| |")
    lines.append("|---|---|---|---|---|")
    for name, r in all_results.items():
        lines.append(
            f"| {name} | {_fmt_pct(r['control']['valid_rate'])} "
            f"| {_fmt_pct(r['standard_lime']['valid_rate'])} "
            f"| {_fmt_pct(r['pa_lime']['valid_rate'])} "
            f"| {r['pa_idempotence_max_abs_delta']:.2e} |"
        )
    lines.append("")

    # --- Tier breakdown ---
    lines.append("## Tier rates (Standard / PA)\n")
    lines.append("Tier 1 = hard invariants (non-negativity, bounded range, discreteness, "
                 "protocol-gated zeroing, duplicate equality). "
                 "Tier 2 = derived relations (hierarchical order, std≤range, cross-feature arithmetic).\n")
    lines.append("| Dataset | Std Tier-1 | PA Tier-1 | Std Tier-2 | PA Tier-2 |")
    lines.append("|---|---|---|---|---|")
    for name, r in all_results.items():
        lines.append(
            f"| {name} | {_fmt_pct(r['standard_lime']['tier1_valid_rate'])} "
            f"| {_fmt_pct(r['pa_lime']['tier1_valid_rate'])} "
            f"| {_fmt_pct(r['standard_lime']['tier2_valid_rate'])} "
            f"| {_fmt_pct(r['pa_lime']['tier2_valid_rate'])} |"
        )
    lines.append("")

    # --- Per-constraint violation breakdown (Standard LIME) ---
    lines.append("## Per-constraint violation rate — STANDARD LIME (% of rows violating)\n")
    cats = list(ALL_CATEGORIES)
    header = "| Dataset | " + " | ".join(cats) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(cats) + 1))
    for name, r in all_results.items():
        rates = r["standard_lime"]["pct_violating_by_constraint"]
        inst = r["standard_lime"]["n_constraint_instances"]
        cells = []
        for c in cats:
            if inst.get(c, 0) == 0:
                cells.append("—")          # constraint not present in this schema
            else:
                cells.append(_fmt_pct(rates.get(c, 0.0)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- Per-constraint violation breakdown (PA) ---
    lines.append("## Per-constraint violation rate — PA-LIME (% of rows violating)\n")
    lines.append(header)
    lines.append("|" + "---|" * (len(cats) + 1))
    for name, r in all_results.items():
        rates = r["pa_lime"]["pct_violating_by_constraint"]
        inst = r["pa_lime"]["n_constraint_instances"]
        cells = []
        for c in cats:
            if inst.get(c, 0) == 0:
                cells.append("—")
            else:
                cells.append(_fmt_pct(rates.get(c, 0.0)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- Violations-per-sample distribution ---
    lines.append("## Violations-per-sample distribution (Standard LIME)\n")
    lines.append("| Dataset | mean | p50 | p90 | p99 | max | % rows with 0 violations |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, r in all_results.items():
        v = r["standard_lime"]["violations_per_sample"]
        lines.append(
            f"| {name} | {v['mean']:.2f} | {v['p50']:.0f} | {v['p90']:.0f} "
            f"| {v['p99']:.0f} | {v['max']} | {_fmt_pct(v['pct_rows_zero_violations'])} |"
        )
    lines.append("")

    lines.append("## Notes / caveats\n")
    lines.append("- **Measurement space.** Validity is a property of physical packet units; "
                 "we inverse-transform out of the model's MinMax space before checking. "
                 "This is faithful to the deployed sigma (0.1 in MinMax space == "
                 "0.1·range in raw). The exp-1 latency pipeline itself runs the fuzzer in "
                 "MinMax space for GPU-transfer efficiency; that is an optimization, not "
                 "the validity claim.\n")
    lines.append("- **PA is not framed as a discovery.** Tier-1 validity holds *by "
                 "construction* (the enforcer guarantees it); the PA columns simply verify "
                 "the implementation and its **idempotence** (re-enforcing a PA neighborhood "
                 "moves it by < the reported max|Δ|).\n")
    lines.append("- **NSL-KDD** has 0 hierarchical/std/cross-feature constraints and, after "
                 "one-hot encoding, no single protocol column; its constraint set reduces to "
                 "non-negativity / bounded-range / discreteness, so a comparatively high "
                 "standard-LIME rate is expected and reported honestly.\n")
    lines.append("- **Derived-arithmetic tolerance** rtol=1e-3 (relative) absorbs "
                 "CICFlowMeter float precision and the enforcer's div-by-zero convention "
                 "(den≤1e-10 → 0.0); hard constraints use atol=1e-6.\n")

    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+",
                    default=["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018"])
    ap.add_argument("--n-instances", type=int, default=500,
                    help="query instances per dataset (each -> num_samples neighborhood rows)")
    ap.add_argument("--control-rows", type=int, default=20000,
                    help="real held-out rows for the sanity gate")
    ap.add_argument("--out", type=str, default=str(RESULTS_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, dict] = {}
    # Merge with any existing results so per-dataset PBS fan-out accumulates.
    json_path = out_dir / "validity_results.json"
    if json_path.exists():
        try:
            existing = json.loads(json_path.read_text())
            all_results.update(existing.get("datasets", {}))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("could not read existing results (%s); starting fresh", e)

    for name in args.datasets:
        try:
            all_results[name] = run_dataset(name, args.n_instances, args.control_rows)
        except Exception as e:  # noqa: BLE001 - report per-dataset failure, continue
            logger.exception("dataset %s failed: %s", name, e)

    payload = {
        "experiment": "D1.2 feature-tier protocol-validity rate (std vs PA)",
        "sigma": SIGMA,
        "num_samples": NUM_SAMPLES,
        "seed": SEED,
        "tier1_categories": list(TIER1_CATEGORIES),
        "tier2_categories": list(TIER2_CATEGORIES),
        "datasets": all_results,
    }
    json_path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote %s", json_path)

    md_path = out_dir / "validity_summary.md"
    # Order datasets canonically in the markdown.
    canonical = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018"]
    ordered = {k: all_results[k] for k in canonical if k in all_results}
    for k in all_results:
        if k not in ordered:
            ordered[k] = all_results[k]
    write_markdown(ordered, md_path)
    logger.info("wrote %s", md_path)


if __name__ == "__main__":
    main()
