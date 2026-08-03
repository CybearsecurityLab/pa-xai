"""Schema completeness audit for protocol-only features (informational).

Secondary deliverable of the PA-LIME task (plan §2.3).  The PRIMARY guarantee is
structural (the subspace surrogate zeros whatever ``schema.tcp_only_indices`` /
``impossible_indices_for`` declare); this audit only checks whether the *declared*
tcp_only / udp_only / icmp_only lists are COMPLETE, so the standard-vs-PA impossible
mass comparison measures the honest set.

For each dataset it splits benign TRAINING rows (raw units, via
``bundle.scaler.inverse_transform``) by protocol and, for every feature, computes:

  * ``frac_zero_offproto`` — fraction of OFF-protocol benign rows whose raw value is
    exactly 0 (atol 1e-9).  A hard 100.0000% gate is required to nominate a feature
    as protocol-only (the Init_Win_bytes -1-sentinel lesson: 99.x% must NOT be added).
  * ``support_onproto`` — fraction of ON-protocol benign rows where the value is
    nonzero (a genuine protocol-only feature must actually be used on its protocol).

Nominations are ONLY printed/persisted — this script does NOT edit schemas.py.  Any
addition changes the metric denominator for the standard methods too, so it must be
PI-reviewed before merging (plan §2.3 PI flag).

Run:  uv run --no-sync python experiments/1/audit_protocol_only_features.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                           # noqa: E402
from data_loader import load_dataset                     # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP             # noqa: E402
from pa_xai import get_schema                            # noqa: E402
from pa_xai.core.alignment import align_schema           # noqa: E402
from pa_xai.core.schemas import (                        # noqa: E402
    TCP_PROTOCOL_INT, UDP_PROTOCOL_INT, ICMP_PROTOCOL_INT, _is_tcp,
)

DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]
ZERO_ATOL = 1e-9
GATE = 100.0  # percent; hard gate — only features 100.0000% zero off-protocol qualify
OUT = Path("experiments/1/results/protocol_only_feature_audit.json")


def _proto_label(raw_p, encoding):
    """Coarse TCP/UDP/ICMP/other label for a raw protocol value."""
    if _is_tcp(float(raw_p), encoding):
        return "tcp"
    p = int(round(float(raw_p)))
    if encoding == "string":
        # string encodings label-encode to small ints; we only reliably know TCP
        # (via tcp_label_value baked into _is_tcp defaults per schema); treat the
        # rest as "non-tcp" buckets keyed by raw int.
        return f"proto_{p}"
    if p == UDP_PROTOCOL_INT:
        return "udp"
    if p == ICMP_PROTOCOL_INT:
        return "icmp"
    return f"proto_{p}"


def audit_dataset(ds, cfg):
    print(f"\n=== {ds} ===")
    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    if schema.protocol_index is None:
        print(f"[{ds}] no protocol column post-alignment -> skip")
        return None

    names = list(bundle.feature_names)
    pidx = schema.protocol_index
    enc = schema.protocol_encoding

    # Benign training rows in RAW units.  Benign label id = the label whose encoded
    # class maps to a benign name if available; otherwise use class 0 heuristically.
    X_raw = bundle.scaler.inverse_transform(bundle.X_train)
    y = bundle.y_train
    benign_id = _benign_class_id(bundle)
    if benign_id is not None:
        X_raw = X_raw[y == benign_id]
    labels = np.array([_proto_label(p, enc) for p in X_raw[:, pidx]])

    declared = {
        "tcp": set(schema.tcp_only_indices),
        "udp": set(schema.udp_only_indices),
        "icmp": set(schema.icmp_only_indices),
    }

    nominations = {"tcp_only": [], "udp_only": [], "icmp_only": []}
    for proto in ("tcp", "udp", "icmp"):
        on_mask = labels == proto
        off_mask = ~on_mask
        n_on, n_off = int(on_mask.sum()), int(off_mask.sum())
        if n_on == 0 or n_off == 0:
            print(f"  [{proto}] on={n_on} off={n_off} -> not both present, skip")
            continue
        on = X_raw[on_mask]
        off = X_raw[off_mask]
        frac_zero_off = np.mean(np.abs(off) <= ZERO_ATOL, axis=0) * 100.0
        support_on = np.mean(np.abs(on) > ZERO_ATOL, axis=0) * 100.0
        for j, name in enumerate(names):
            if j == pidx:
                continue
            if frac_zero_off[j] >= GATE and support_on[j] > 0.0 and j not in declared[proto]:
                nominations[f"{proto}_only"].append({
                    "index": j, "feature": name,
                    "frac_zero_offproto_pct": round(float(frac_zero_off[j]), 6),
                    "support_onproto_pct": round(float(support_on[j]), 4),
                    "already_declared": False,
                })
        n_decl = len(declared[proto])
        n_nom = len(nominations[f"{proto}_only"])
        print(f"  [{proto}] on={n_on} off={n_off}  declared={n_decl}  "
              f"NEW nominations (100.0000% off-proto zero)={n_nom}")
        for nom in nominations[f"{proto}_only"]:
            print(f"      + {nom['feature']!r} (idx {nom['index']}) "
                  f"off-zero={nom['frac_zero_offproto_pct']}%  "
                  f"on-support={nom['support_onproto_pct']}%")

    return {"dataset": ds, "nominations": nominations,
            "declared": {k: sorted(v) for k, v in declared.items()}}


def _benign_class_id(bundle):
    """Best-effort benign class id via the label encoder, else None (use all rows)."""
    le = getattr(bundle, "label_encoder", None)
    if le is None or not hasattr(le, "classes_"):
        return None
    for i, c in enumerate(le.classes_):
        if str(c).strip().lower() in {"benign", "normal", "0"}:
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()
    cfg = load_config()
    out = []
    for ds in args.datasets:
        try:
            r = audit_dataset(ds, cfg)
            if r is not None:
                out.append(r)
        except Exception as e:  # noqa: BLE001 - audit tool: report per-dataset, keep going
            import traceback
            print(f"[{ds}] FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    total = sum(len(v) for r in out for v in r["nominations"].values())
    print(f"\nWrote {OUT}.  Total NEW nominations across datasets: {total}")
    print("NOTE: schemas.py NOT modified — additions are PI-gated (they move the "
          "standard-method metric denominator in the paper).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
