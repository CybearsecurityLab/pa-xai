"""Targeted IG-only regeneration at ig_n_steps=200 (GLOBAL convergence campaign).

Regenerates ONLY the existing ``*_IG_attributions.npy`` arrays in
``results/{normal,protocol-aware}/<ds>/explanations/`` (22 total: 7 normal +
15 PA). Every other method's arrays (SHAP/LIME/DeepLIFT/GradInput/Occlusion)
are left byte-identical — this script never touches them.

Key correctness points vs the older ``regen_pa_gradients.py`` (which had BUG-1):
  * PA calls THREAD ``feature_names=bundle.feature_names`` and
    ``scaler=bundle.scaler`` (scaler=None silently mis-hardens the baseline).
  * ``checkpoint_dir=None`` everywhere (no stale ig_*.npz resume; timing covers
    the full 5000-sample set).
  * Backup-then-write: old array -> ``<name>.pre200_<ts>`` (os.replace) BEFORE
    np.save of the new one; skips backup if one already exists.
  * Per-array old->new diagnostics (Spearman rho + top-15 Jaccard) printed and
    appended to scratchpad/ig200/regen_diffs.jsonl.

ORDERING SAFETY: this MUST NOT run while the exp4 adapter
(``regen_pa_selections_from_exp1.py``) is alive — it reads PA DNN_IG arrays live.
The caller is responsible for gating on ``ADAPTER DONE``.
"""
import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path
from _results_root import results_root

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from explainers import explain_ig                    # noqa: E402
from models import (                                 # noqa: E402
    FlatCNNGRU,
    FlatCNNLSTM,
    load_cnn_models,
    load_models,
)
from pa_explainers import pa_explain_ig              # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS = results_root(REPO / "experiments/1/results")
SCRATCH = Path(
    "/tmp/claude-1000/-home-resbears-Downloads-pa-xai/"
    "be1cbe04-f23b-401b-84dd-223e968b9ba3/scratchpad"
)
DIFFS_PATH = SCRATCH / "ig200" / "regen_diffs.jsonl"
ALL_DATASETS = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cse-cic-ids2018", "cic-iiot-2025"]
TS = _dt.datetime.now().strftime("%Y%m%d")


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def _row_ranks(a):
    """Average-tie-free ordinal ranks per row (argsort of argsort)."""
    return np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float64)


def _rowwise_spearman(old, new):
    """Per-sample Spearman rho on the signed attribution vectors."""
    ro = _row_ranks(old)
    rn = _row_ranks(new)
    ro -= ro.mean(axis=1, keepdims=True)
    rn -= rn.mean(axis=1, keepdims=True)
    num = (ro * rn).sum(axis=1)
    den = np.sqrt((ro ** 2).sum(axis=1) * (rn ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(den > 0, num / den, np.nan)
    return rho


def _topk_jaccard(old, new, k=15):
    """Per-sample Jaccard of the top-k features by |attr|."""
    ko = min(k, old.shape[1])
    to = np.argpartition(-np.abs(old), ko - 1, axis=1)[:, :ko]
    tn = np.argpartition(-np.abs(new), ko - 1, axis=1)[:, :ko]
    out = np.empty(len(old), dtype=np.float64)
    for i in range(len(old)):
        so, sn = set(to[i].tolist()), set(tn[i].tolist())
        out[i] = len(so & sn) / len(so | sn)
    return out


def _mean_abs_rank_corr(old, new):
    """Single Spearman over the feature ranking by mean|attr| across samples."""
    mo = np.abs(old).mean(axis=0)
    mn = np.abs(new).mean(axis=0)
    ro = np.argsort(np.argsort(mo))
    rn = np.argsort(np.argsort(mn))
    ro = ro - ro.mean()
    rn = rn - rn.mean()
    den = np.sqrt((ro ** 2).sum() * (rn ** 2).sum())
    return float((ro * rn).sum() / den) if den > 0 else float("nan")


def _diff_record(mode, ds, model, old, new):
    rho = _rowwise_spearman(old, new)
    jac = _topk_jaccard(old, new, 15)
    rec = {
        "mode": mode,
        "dataset": ds,
        "model": model,
        "shape": list(new.shape),
        "spearman_rho_mean": float(np.nanmean(rho)),
        "spearman_rho_min": float(np.nanmin(rho)),
        "top15_jaccard_mean": float(jac.mean()),
        "top15_jaccard_min": float(jac.min()),
        "meanabs_rank_corr": _mean_abs_rank_corr(old, new),
        "impossible_mass_new": float(np.nan),  # filled by caller when relevant
    }
    return rec


# --------------------------------------------------------------------------- #
# RAM gate
# --------------------------------------------------------------------------- #
def _mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def wait_ram(min_gb, poll=30):
    while True:
        avail = _mem_available_gb()
        if avail >= min_gb:
            return avail
        print(f"  [ram-gate] {avail:.1f} GB available < {min_gb} GB; waiting {poll}s...",
              flush=True)
        time.sleep(poll)


# --------------------------------------------------------------------------- #
# Timing sink
# --------------------------------------------------------------------------- #
def _deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def _write_timing(expl_dir, timing, how):
    if not timing:
        return
    if how == "merge":
        tp = expl_dir / "timing.json"
        existing = {}
        if tp.exists():
            try:
                with open(tp) as f:
                    existing = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"  [timing] could not read {tp} ({e}); starting fresh", flush=True)
        # snapshot before overwrite
        if tp.exists():
            snap = expl_dir / f"timing.json.pre_ig200_{TS}"
            if not snap.exists():
                snap.write_text(tp.read_text())
        _deep_merge(existing, timing)
        with open(tp, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"  [timing] merged into {tp}", flush=True)
    else:  # quarantine
        tp = expl_dir / f"timing_ig200_contended_{TS}.json"
        with open(tp, "w") as f:
            json.dump(timing, f, indent=2)
        print(f"  [timing] quarantined to {tp}", flush=True)


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def _discover_ig(mode, ds):
    """Return list of (model_name, path) for existing IG arrays in this dir only
    (NOT nested pre-l40regen backup dirs)."""
    expl = RESULTS / mode / ds / "explanations"
    if not expl.is_dir():
        return expl, []
    out = []
    for p in sorted(expl.glob("*_IG_attributions.npy")):
        model = p.name[: -len("_IG_attributions.npy")]
        out.append((model, p))
    return expl, out


def _regen_one(mode, ds, model, path, X, device, cfg, bundle, flats, diffs_fp):
    old = np.load(path)
    if mode == "normal":
        if model == "DNN":
            r = explain_ig(flats["dnn"], X, device, cfg.explainer)
        else:
            r = explain_ig(flats[model], X, device, cfg.explainer)
    else:  # protocol-aware
        model_obj = flats["dnn"] if model == "DNN" else flats[model]
        r = pa_explain_ig(
            model_obj, X, bundle.X_train, bundle.y_train, ds, device,
            cfg.explainer, model,
            checkpoint_dir=None,
            feature_names=bundle.feature_names,
            scaler=bundle.scaler,
        )
    new = np.asarray(r.attributions)
    if new.shape != old.shape:
        raise ValueError(
            f"shape mismatch {mode}/{ds}/{model}: old {old.shape} new {new.shape}"
        )
    rec = _diff_record(mode, ds, model, old, new)
    rec["time_per_sample_ms"] = float(r.time_per_sample_ms)
    rec["total_time_s"] = float(r.total_time_s)
    # backup-then-write
    backup = path.with_name(path.name + f".pre200_{TS}")
    if not backup.exists():
        import os
        os.replace(path, backup)
    np.save(path, new)
    diffs_fp.write(json.dumps(rec) + "\n")
    diffs_fp.flush()
    print(
        f"  [{mode}/{ds}/{model}] rho mean={rec['spearman_rho_mean']:.4f} "
        f"min={rec['spearman_rho_min']:.4f} | jac15 mean={rec['top15_jaccard_mean']:.4f} "
        f"min={rec['top15_jaccard_min']:.4f} | meanabsRankCorr={rec['meanabs_rank_corr']:.4f} "
        f"| {rec['time_per_sample_ms']:.3f} ms/sample",
        flush=True,
    )
    if rec["spearman_rho_mean"] < 0.9:
        print(
            f"  !!! ALARM: mean rho {rec['spearman_rho_mean']:.4f} < 0.9 for "
            f"{mode}/{ds}/{model} — investigate before trusting this array",
            flush=True,
        )
    return f"{model}_IG", {
        "time_per_sample_ms": rec["time_per_sample_ms"],
        "total_time_s": rec["total_time_s"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--modes", nargs="+", default=["normal", "protocol-aware"])
    ap.add_argument("--timing", choices=["merge", "quarantine"], default="quarantine")
    ap.add_argument("--ram-gate-gb", type=float, default=60.0)
    ap.add_argument(
        "--models", nargs="+", default=None,
        help="Restrict regen to these model names (e.g. DNN). Default: all discovered. "
             "Use 'DNN' to exclude CNN-LSTM/CNN-GRU (RNN IG code-drift under investigation).",
    )
    args = ap.parse_args()

    cfg = load_config()
    assert cfg.explainer.ig_n_steps == 200, (
        f"ig_n_steps is {cfg.explainer.ig_n_steps}, expected 200 — config not applied"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} ig_n_steps={cfg.explainer.ig_n_steps} "
          f"ig_internal_batch_size={cfg.explainer.ig_internal_batch_size} "
          f"timing={args.timing}", flush=True)

    DIFFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    diffs_fp = open(DIFFS_PATH, "a")

    for ds in args.datasets:
        # figure out which arrays exist across the requested modes
        per_mode = {}
        needed_models = set()
        for mode in args.modes:
            expl, arrays = _discover_ig(mode, ds)
            if args.models is not None:
                arrays = [(m, p) for (m, p) in arrays if m in args.models]
            if arrays:
                per_mode[mode] = (expl, arrays)
                for m, _ in arrays:
                    needed_models.add(m)
        if not per_mode:
            print(f"[{ds}] no IG arrays in requested modes — skipping", flush=True)
            continue

        avail = wait_ram(args.ram_gate_gb)
        print(f"[{ds}] RAM ok ({avail:.1f} GB); loading bundle...", flush=True)
        bundle = load_dataset(ds, cfg.data)

        flats = {}
        if "DNN" in needed_models:
            dnn, _, _, _ = load_models(
                cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
                bundle.num_classes, cfg.dnn, device, models=["dnn"], expected_split_mode=bundle.split_info.get("split_mode"),
            )
            flats["dnn"] = dnn
        if needed_models & {"CNN-LSTM", "CNN-GRU"}:
            cnn_lstm_raw, cnn_lstm_cfg, cnn_gru_raw, cnn_gru_cfg = load_cnn_models(
                cfg.models_dir, bundle.dataset_name, bundle.num_classes, device,
            )
            if "CNN-LSTM" in needed_models and cnn_lstm_raw is not None:
                flats["CNN-LSTM"] = FlatCNNLSTM(cnn_lstm_raw, cnn_lstm_cfg.grid_size)
            if "CNN-GRU" in needed_models and cnn_gru_raw is not None:
                flats["CNN-GRU"] = FlatCNNGRU(cnn_gru_raw, cnn_gru_cfg.input_spatial_size)

        for mode, (expl, arrays) in per_mode.items():
            idx = np.load(expl / "explain_indices.npy")
            X = bundle.X_test[idx]
            timing = {}
            for model, path in arrays:
                if model not in flats and not (model == "DNN" and "dnn" in flats):
                    print(f"  [{mode}/{ds}/{model}] model not loaded — SKIP", flush=True)
                    continue
                key, t = _regen_one(mode, ds, model, path, X, device, cfg,
                                    bundle, flats, diffs_fp)
                timing[key] = t
            _write_timing(expl, timing, args.timing)

        del bundle, flats
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"IG200_REGEN_DONE {ds}", flush=True)

    diffs_fp.close()
    print("IG200_REGEN_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
