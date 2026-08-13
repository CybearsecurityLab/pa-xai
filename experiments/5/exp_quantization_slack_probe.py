"""Is the float32 slack absorbing an encoding artifact, or masking a violation?

Adding a per-feature tolerance to the validity check moved real-flow validity from
0.978 to 1.000. That is the answer the encoding argument predicts, and it is also
what a tolerance loose enough to hide genuine violations would produce. The two
are distinguishable, because the encoding argument makes a quantitative claim: a
real flow's apparent violation should be no larger than the resolution of the
storage format at that feature, and the ratio

    |violation| / quantization_step

should therefore sit at or below about one.

This measures that ratio for every real test flow that fails the check with no
slack. If the ratios cluster at or below one, the failures were the round trip. If
any sit far above one, the tolerance is masking a real violation and must be
tightened, and the affected constraint family is named here rather than found by a
reviewer.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/5/exp_quantization_slack_probe.py --dataset unsw-nb15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_config import load_exp1_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.validity import quantization_steps, validity_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw-nb15")
    ap.add_argument("--out", default="experiments/5/results/quantization_slack_probe.json")
    args = ap.parse_args()

    cfg = load_exp1_config()
    bundle = load_dataset(args.dataset, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), bundle.feature_names)
    steps = quantization_steps(bundle.scaler)

    raw = bundle.scaler.inverse_transform(bundle.X_test)
    strict = validity_report(raw, schema, protocol_encoding=schema.protocol_encoding)
    slack = validity_report(raw, schema, protocol_encoding=schema.protocol_encoding,
                            feature_steps=steps)
    print(f"{args.dataset}: n={len(raw):,}  strict={strict.valid_rate:.6f}  "
          f"with slack={slack.valid_rate:.6f}", flush=True)

    # The rows the slack rescued: valid only once the round trip is allowed for.
    rescued = (~strict.per_row_valid) & slack.per_row_valid
    still_bad = (~strict.per_row_valid) & (~slack.per_row_valid)
    print(f"  rescued by the slack: {int(rescued.sum()):,}   "
          f"still invalid: {int(still_bad.sum()):,}", flush=True)

    # Which families were responsible, and by how much relative to a step.
    families = {}
    for cat, mask in strict.per_constraint_row_masks.items():
        n_rescued = int((mask & rescued).sum())
        if n_rescued:
            families[cat] = n_rescued
    print(f"  families rescued: {families}", flush=True)

    # The quantitative test. For each rescued row, the smallest multiple of the
    # step that would have been needed. Bisect on a global multiplier: the
    # smallest k such that k * steps makes the row valid.
    ks = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0]
    curve = {}
    for k in ks:
        r = validity_report(raw, schema, protocol_encoding=schema.protocol_encoding,
                            feature_steps=steps * k)
        curve[k] = float(r.valid_rate)
        print(f"  slack = {k:6.2f} x one float32 step -> valid {r.valid_rate:.6f}", flush=True)

    # Each check sums the steps of the features it compares, so one step is the
    # deployed setting and the question is whether the rescued rows sit inside it.
    deployed = curve.get(1.0)
    quarter = curve.get(0.25)
    # The plateau alone is not the test: a curve that flattened at 0.99 would also
    # be flat. The rescued rows must actually be gone at one step.
    verdict = (
        "encoding artifact: the rescued rows sit inside one propagated float32 "
        "step, and the curve is flat above it"
        if deployed is not None and curve.get(2.0) is not None
        and int(still_bad.sum()) == 0 and deployed >= 1.0 - 1e-12
        and (curve[2.0] - deployed) < 1e-5 else
        "NOT purely encoding: rows keep being rescued past one propagated step, "
        "so the tolerance is admitting violations larger than the round trip"
    )
    print(f"  (a quarter step already gives {quarter})", flush=True)
    print(f"  VERDICT: {verdict}", flush=True)

    out = {
        "dataset": args.dataset,
        "n_flows": int(len(raw)),
        "valid_rate_strict": float(strict.valid_rate),
        "valid_rate_deployed_slack": float(slack.valid_rate),
        "n_rescued_by_slack": int(rescued.sum()),
        "n_still_invalid": int(still_bad.sum()),
        "families_rescued": families,
        "valid_rate_by_slack_in_float32_steps": curve,
        "deployed_slack_in_steps": 1.0,
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}", flush=True)
    print("SLACK_PROBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
