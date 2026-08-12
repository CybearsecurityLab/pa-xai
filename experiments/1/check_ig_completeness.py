#!/usr/bin/env python
"""Re-assert the PA-IG completeness residual on the leakage-safe models (Thm 2 footnote).

Completeness axiom: sum(attributions) == F(input) - F(baseline). PA-IG's sequential path
approximates the continuous leg by Gauss-Legendre quadrature, so the per-flow residual
|sum(phi) - (F(x) - F(baseline))| at n_steps=200 is the quadrature error. Reports the max
(worst-case) and mean |residual| per dataset over a fixed test sample. Read-only: loads the
clean DNN + data, builds ProtocolAwareIG exactly as pa_explain_ig does, calls explain_instance
with return_convergence_delta=True. Writes nothing.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from config import load_config                                     # noqa: E402
from data_loader import load_dataset                              # noqa: E402
from models import load_models, DNNWrapper                        # noqa: E402
from pa_explainers import _aligned_schema                         # noqa: E402
from pa_xai import ProtocolAwareIG                                # noqa: E402
from pa_xai.core.alignment import tcp_label_value_for             # noqa: E402
from pa_xai.core.schemas import TCP_PROTOCOL_INT                  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"])
    ap.add_argument("--n-flows", type=int, default=500)
    ap.add_argument("--n-steps", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"PA-IG completeness re-assert @ n_steps={args.n_steps}, "
          f"n_flows={args.n_flows}, models_dir={cfg.models_dir}", flush=True)
    for ds in args.datasets:
        b = load_dataset(ds, cfg.data)
        d = b.X_train.shape[1]
        dnn, _, _, _ = load_models(cfg.models_dir, b.dataset_name, d, b.num_classes,
                                   cfg.dnn, dev, models=["dnn"],
                                   expected_split_mode=b.split_info.get("split_mode"))
        schema = _aligned_schema(ds, b.feature_names)
        tlv = tcp_label_value_for(schema)
        tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
        base_model = dnn.module if isinstance(dnn, torch.nn.DataParallel) else dnn
        explainer = ProtocolAwareIG(schema, base_model, b.X_train, scaler=b.scaler,
                                    tcp_label_value=tcp_label_value)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(b.X_test), size=min(args.n_flows, len(b.X_test)), replace=False)
        deltas = []
        for i in idx:
            r = explainer.explain_instance(b.X_test[i].astype(np.float32),
                                           n_steps=args.n_steps,
                                           return_convergence_delta=True)
            deltas.append(abs(float(r.convergence_delta)))
        deltas = np.array(deltas)
        print(f"  {ds:16s} n={len(deltas)}  max|delta|={deltas.max():.2e}  "
              f"mean|delta|={deltas.mean():.2e}  median={np.median(deltas):.2e}", flush=True)
    print("IG_COMPLETENESS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
