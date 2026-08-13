"""The split and model-quality summary the benchmark cannot be read without.

An audit of explanations is only interpretable if the classifiers being explained
are accurate and the split does not put related flows on both sides. Both facts
were scattered: split sizes in one manifest, class counts in another, and model
quality reported only as weighted F1, which on these class distributions is
carried by the majority class and says little about the attack classes an
explanation is asked about. Macro F1 was never computed at all.

This loads each dataset and its stored models (no retraining) and writes one
record per dataset: train and test flow counts, feature count, class count, the
split unit, and accuracy, weighted F1 and macro F1 for every stored classifier.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/1/exp_model_split_table.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import DNNWrapper, RFWrapper, XGBWrapper, load_models  # noqa: E402

ALL_DATASETS = ("cic-ids-2017", "cse-cic-ids2018", "nsl-kdd", "unsw-nb15",
                "cic-iiot-2025")


def score(wrapper, X, y) -> dict:
    pred = wrapper.predict(X)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS))
    ap.add_argument("--out", default="experiments/1/results/leakage_safe/model_split_table.json")
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []

    for ds in args.datasets:
        print(f"[{ds}] loading ...", flush=True)
        bundle = load_dataset(ds, cfg.data)
        split = dict(bundle.split_info or {})
        dnn, rf, xgb, _ = load_models(
            cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
            bundle.num_classes, cfg.dnn, device, models=["dnn", "rf", "xgb"],
            expected_split_mode=split.get("split_mode"),
        )

        per_model = {}
        wrappers = (
            ("DNN", DNNWrapper(dnn, device) if dnn is not None else None),
            ("RF", RFWrapper(rf, num_classes=bundle.num_classes) if rf is not None else None),
            ("XGB", XGBWrapper(xgb, num_classes=bundle.num_classes) if xgb is not None else None),
        )
        for name, wrapper in wrappers:
            if wrapper is None:
                print(f"  {name}: MISSING (no stored model)", flush=True)
                per_model[name] = None
                continue
            per_model[name] = score(wrapper, bundle.X_test, bundle.y_test)
            m = per_model[name]
            print(f"  {name}: acc={m['accuracy']:.4f} f1_w={m['f1_weighted']:.4f} "
                  f"f1_macro={m['f1_macro']:.4f}", flush=True)

        rec = {
            "dataset": bundle.dataset_name,
            "n_train": int(len(bundle.X_train)),
            "n_test": int(len(bundle.X_test)),
            "n_features": int(bundle.X_train.shape[1]),
            "n_classes": int(bundle.num_classes),
            "n_classes_present_in_test": int(len(np.unique(bundle.y_test))),
            "split_mode": split.get("split_mode"),
            "split_unit": split.get("split_unit") or split.get("group_key"),
            "models": per_model,
        }
        records.append(rec)
        Path(args.out).write_text(json.dumps(records, indent=2))
        print(f"  wrote {args.out} ({len(records)} datasets)", flush=True)

    print("MODEL_SPLIT_TABLE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
