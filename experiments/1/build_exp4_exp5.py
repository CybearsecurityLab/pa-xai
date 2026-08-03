"""Assemble exp4_latency_compare.json (Std vs PA) + exp5 hardware note from the
clean isolated latency re-time on exclusive gpu001 (2026-07-14).

Sources (all cic-ids-2017, n=5000, per-sample ms):
  - Std  : results/latency_retime/normal/.../timing.json  (GPU DNN, CPU tree;
           DNN_LIME merged from the CPU timer)
  - PA pool (harness-inflated, reproduced on the exclusive node) :
           results/latency_retime/protocol-aware/.../timing.json
  - PA isolated (TRUE, one explainer at a time) :
           results/latency_retime/isolated_pa_latency.json          (LIME/Occl)
           results/latency_retime/protocol-aware/.../timing.json DNN_LIME cell
             (written by time_dnn_lime_cpu.py, already isolated/CPU)
           results/latency_retime/isolated_pa_shap.json             (SHAP, if present)

Root cause of the pool inflation: pa_generate_all_explanations submits every
explainer into one ThreadPoolExecutor Phase-1 (3 LIMEs x ~9 loky workers +
occlusions + SHAP), oversubscribing 36 cores; each method's timer wraps the
whole contended window so they all report ~2700 ms. Isolated = true cost.
"""
import json
from pathlib import Path

B = Path("experiments/1/results/latency_retime")
std = json.load(open(B / "normal/cic-ids-2017/explanations/timing.json"))
pa_pool = json.load(open(B / "protocol-aware/cic-ids-2017/explanations/timing.json"))
iso = json.load(open(B / "isolated_pa_latency.json"))
shap_path = B / "isolated_pa_shap.json"
iso_shap = json.load(open(shap_path)) if shap_path.exists() else {}


def ms(d, k):
    v = d.get(k)
    return None if v is None else round(v["time_per_sample_ms"], 3)


# TRUE isolated PA per method: prefer dedicated isolation runs, then the
# already-isolated DNN_LIME cell, then pool cells that were NOT inflated
# (fast methods / batched tree-SHAP that finished before contention).
NOT_INFLATED = {"DNN_IG", "DNN_DeepLIFT", "DNN_GradInput", "RF_SHAP",
                "XGB_LIME", "XGB_Occlusion"}
methods = sorted(set(std) | set(pa_pool))
rows = {}
for m in methods:
    pa_true = ms(iso, m) or ms(iso_shap, m)
    if pa_true is None and m == "DNN_LIME":
        pa_true = ms(pa_pool, m)          # already isolated/CPU (time_dnn_lime_cpu)
    if pa_true is None and m in NOT_INFLATED:
        pa_true = ms(pa_pool, m)          # ran fast in pool; not contention-inflated
    s = ms(std, m)
    rows[m] = {
        "std_ms": s,
        "pa_pool_ms": ms(pa_pool, m),
        "pa_isolated_ms": pa_true,
        "pool_inflation_x": (round(ms(pa_pool, m) / pa_true, 1)
                             if pa_true and ms(pa_pool, m) else None),
        "pa_vs_std_x": (round(pa_true / s, 2) if pa_true and s else None),
    }

out = {
    "dataset": "cic-ids-2017", "n_samples": 5000, "date": "2026-07-14",
    "node": "gpu001", "cpu": "Intel Xeon E5-2695 v4 @2.10GHz (Broadwell, 2x18c)",
    "exclusive": True,
    "root_cause_of_committed_inflation":
        "pa_generate_all_explanations ThreadPoolExecutor oversubscription "
        "(all explainers concurrent); per-method timer wraps the whole contended "
        "window. NOT inter-tenant contention (reproduced on an idle exclusive node).",
    "methodology":
        "Std = generate_all_explanations clean isolated run; PA isolated = each "
        "explainer run alone with full cores. DNN-LIME timed with model on CPU "
        "(GPU-resident LIME workers OOM the P100). SHAP isolated with GPU visible.",
    "per_method": rows,
    "headline": {
        "pa_lime_dnn_ms": rows.get("DNN_LIME", {}).get("pa_isolated_ms"),
        "pa_lime_rf_ms": rows.get("RF_LIME", {}).get("pa_isolated_ms"),
        "paper_claim_ms": 17,
        "cnn_lime_reference_ms": "17-21 (cic CNN-LSTM 18.6, CNN-GRU 20.7)",
        "verdict": "isolated PA-LIME (18-21 ms) matches the paper's ~17 ms claim; "
                   "committed 2760 ms was a batch-generation harness artifact.",
    },
    "exp5_hardware_confound": {
        "probe": "PA XGB-LIME (batched, IDENTICAL code path) across two nodes",
        "broadwell_gpu001_ms": ms(pa_pool, "XGB_LIME"),   # 79.44, retime PA pool
        "rome_n087_ms": 75.8,                              # committed PA on n087
        "n087_cpu": "AMD EPYC 7532 32-Core (Rome/Zen2) — NOT Genoa",
        "broadwell_vs_rome_x": (round(ms(pa_pool, "XGB_LIME") / 75.8, 2)
                                if ms(pa_pool, "XGB_LIME") else None),
        "note": "Same-code (batched PA XGB-LIME) across nodes: 79.4 ms on gpu001 "
                "Broadwell vs 75.8 ms on n087 (EPYC 7532 Rome) = ~1.05x — the "
                "hardware effect is NEGLIGIBLE for this workload. The large Std-vs-PA "
                "gap (Std 120.4 per-instance vs PA 79.4 batched, BOTH on gpu001) is a "
                "batching CODE difference (Exp4), not hardware. Broadwell is still the "
                "cluster's slowest CPU class, so the CPU-bound numbers remain a "
                "conservative bound, but there is no 1.59x 'Genoa confound' — that "
                "earlier figure wrongly compared Std per-instance vs PA batched.",
        "SUPERSEDES": "the earlier 1.59x claim (invalid: cross-code + wrong node).",
    },
    "std_vs_pa_lime_ratios": {   # grounds the '1.5-4x faster' statement precisely
        "DNN": round(ms(std, "DNN_LIME") / rows["DNN_LIME"]["pa_isolated_ms"], 2),
        "RF": round(ms(std, "RF_LIME") / rows["RF_LIME"]["pa_isolated_ms"], 2),
        "XGB": round(ms(std, "XGB_LIME") / rows["XGB_LIME"]["pa_isolated_ms"], 2),
        "range": "1.5-4x (XGB 1.5x, DNN 3.2x, RF 4.0x) — NOT 2-4x",
    },
}
outp = Path("experiments/1/results/table1_validation/exp4_latency_compare.json")
outp.write_text(json.dumps(out, indent=2))
print(f"wrote {outp}")
print(json.dumps(out["headline"], indent=2))
print(json.dumps(out["exp5_hardware_confound"], indent=2))
print("SHAP isolated present:", bool(iso_shap))
