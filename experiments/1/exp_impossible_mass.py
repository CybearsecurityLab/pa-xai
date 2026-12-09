"""THE GAIN metric: protocol-impossible attribution mass.

Standard perturbation-based XAI attributes importance to features that CANNOT be
present in a given flow (e.g. TCP handshake-flag features on a UDP flow). Such an
attribution is wrong by construction and misleads an analyst. This quantifies, for
protocol-mismatched flows, the fraction of |attribution| mass that lands on
protocol-impossible features, and the fraction of flows with an impossible feature
in the top-10, for STANDARD vs PROTOCOL-AWARE generation, per method per dataset.

This is the operational gain PA delivers that domain-blind metrics (faithfulness,
stability) cannot show. Reports honestly per method (expected strongest for the
perturbation-based explainers; gradient methods with a zero baseline already give
~0 impossible mass, so PA cannot improve them there).
"""

import argparse
import json
import sys
from pathlib import Path
from _results_root import results_root

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from pa_xai.core.schemas import get_schema           # noqa: E402
from pa_xai.core.alignment import align_schema       # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP         # noqa: E402
from pa_xai.core.schemas import _is_tcp              # noqa: E402

RESULTS = results_root()
PERUNIT = RESULTS / "perunit"
TOP_K = 10


def impossible_mass(attrs, impossible_idx):
    """Per-row fraction of |attr| mass on impossible features, and top-10 hit rate.

    Returns the aggregate means AND the per-row vectors (mass float64 shape
    ``(n_rows,)`` and boolean top_hit) so callers can dump the per-flow arrays
    used by compute_cis.py for the bootstrap CI (S2a).
    """
    a = np.abs(attrs)
    total = a.sum(axis=1)
    total[total == 0] = 1.0
    mass = (a[:, impossible_idx].sum(axis=1) / total).astype(np.float64)
    imp_set = set(impossible_idx)
    top_hit = np.array([len(set(np.argsort(row)[::-1][:TOP_K]) & imp_set) > 0 for row in a])
    return float(np.mean(mass)), float(np.mean(top_hit)), mass, top_hit


def run(ds, cfg, notes=None):
    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    if schema.protocol_index is None or not schema.tcp_only_indices:
        # The metric is mass on TCP-only features carried by non-TCP flows. Without
        # a protocol split or without TCP-only features it is undefined, which is a
        # property of the schema and not a failed run; record which of the two.
        why = ("schema has no protocol identifier" if schema.protocol_index is None
               else "schema declares no TCP-only features after alignment")
        print(f"[{ds}] {why} -> impossible mass undefined")
        if notes is not None:
            notes.append({"dataset": ds, "reason": why})
        return []
    pidx = schema.protocol_index
    tcp_only = schema.tcp_only_indices
    out_rows = []
    for mode in ("normal", "protocol-aware"):
        expl = RESULTS / mode / ds / "explanations"
        idx_path = expl / "explain_indices.npy"
        if not idx_path.exists():
            continue
        idx = np.load(idx_path)
        X = bundle.X_test[idx]
        # UDP flows: protocol is NOT tcp (so TCP-only handshake features are impossible)
        raw_proto = bundle.scaler.inverse_transform(X)[:, pidx]
        is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
        udp_mask = ~is_tcp
        n_udp = int(udp_mask.sum())
        for npy in sorted(expl.glob("*_attributions.npy")):
            model, method = npy.stem.replace("_attributions", "").split("_", 1)
            attrs = np.load(npy)
            if attrs.shape[0] != len(idx):
                if notes is not None:
                    notes.append({"dataset": ds, "mode": mode, "file": npy.name,
                                  "reason": f"attribution rows {attrs.shape[0]} do not "
                                            f"match {len(idx)} explained flows"})
                continue
            if n_udp == 0:
                if notes is not None:
                    notes.append({"dataset": ds, "mode": mode,
                                  "reason": "no non-TCP flows among the explained set, "
                                            "so the metric has no population"})
                break
            mass, tophit, mass_vec, _top_hit = impossible_mass(attrs[udp_mask], tcp_only)
            # S2a: per-flow mass vector (shape (n_udp,)) for compute_cis bootstrap CI.
            # PA arm is structurally 0 (dumped anyway as a zero-verification artifact).
            PERUNIT.mkdir(parents=True, exist_ok=True)
            np.save(PERUNIT / f"impmass_{ds}_{mode}_{model}_{method}.npy", mass_vec)
            out_rows.append({"dataset": ds, "mode": mode, "model": model, "method": method,
                             "n_udp_flows": n_udp, "n_tcp_only_feats": len(tcp_only),
                             "impossible_mass_frac": mass, "top10_impossible_rate": tophit})
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15", "nsl-kdd"])
    args = ap.parse_args()
    cfg = load_config()
    rows, skipped = [], []
    for ds in args.datasets:
        try:
            notes = []
            got = run(ds, cfg, notes)
            # A dataset that raises is recorded below; one that simply yields nothing
            # is the more dangerous case, because the run looks clean.
            skipped.extend(notes)
            if not got and not notes:
                skipped.append({"dataset": ds, "reason": "no rows and no recorded "
                                                         "cause; investigate"})
            rows.extend(got)
        except (FileNotFoundError, KeyError, ValueError) as e:
            # A dataset that cannot be scored is recorded, not printed and lost: a
            # silent skip is indistinguishable from a dataset with nothing to report.
            print(f"[{ds}] FAILED: {type(e).__name__}: {e}")
            skipped.append({"dataset": ds, "reason": f"{type(e).__name__}: {e}"})
    (RESULTS / "impossible_mass.json").write_text(json.dumps(rows, indent=2))
    (RESULTS / "impossible_mass_skipped.json").write_text(
        json.dumps({"requested": list(args.datasets), "skipped": skipped}, indent=2))

    # paired std-vs-PA view per dataset/model/method
    print("\n===== PROTOCOL-IMPOSSIBLE ATTRIBUTION MASS on UDP flows (std -> PA) =====")
    print(f"{'dataset':16} {'model/method':16} {'n_udp':>6} {'std_mass':>8} {'PA_mass':>8} {'std_top10':>9} {'PA_top10':>9}")
    key = lambda r: (r["dataset"], r["model"], r["method"])
    byk = {}
    for r in rows:
        byk.setdefault(key(r), {})[r["mode"]] = r
    for (dsn, m, me), d in sorted(byk.items()):
        s, p = d.get("normal"), d.get("protocol-aware")
        if not s or not p:
            continue
        print(f"{dsn:16} {m+'/'+me:16} {s['n_udp_flows']:6d} "
              f"{s['impossible_mass_frac']:8.3f} {p['impossible_mass_frac']:8.3f} "
              f"{s['top10_impossible_rate']:9.3f} {p['top10_impossible_rate']:9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
