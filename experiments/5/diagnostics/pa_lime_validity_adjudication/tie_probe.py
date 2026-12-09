"""Mechanism probe: fraction of enforced PA-LIME rows sitting EXACTLY on the
std==max-min constraint boundary (UNSW), i.e. maximally fragile to float32
quantization; compared with real rows' near-boundary rate."""
import os, sys
from pathlib import Path
import numpy as np

REPO = Path("/home/resbears/Downloads/pa-xai")
os.environ.setdefault("PA_EXP1_RESULTS_ROOT", "experiments/1/results/leakage_safe")
sys.path.insert(0, str(REPO / "experiments" / "5"))
import bench_config  # noqa
from modelbank import load_bundle
from scoring import schema_for
from pa_xai import ProtocolAwareLIME
from pa_xai.core.alignment import tcp_label_value_for

dataset = "unsw-nb15"
bundle, cfg = load_bundle(dataset)
schema = schema_for(dataset, bundle)
explainer = ProtocolAwareLIME(schema, X_train=bundle.X_train,
                              tcp_label_value=tcp_label_value_for(schema),
                              scaler=bundle.scaler)
fz = explainer.fuzzer
captured = []
orig = fz._enforce_grouped
fz._enforce_grouped = lambda nb, *a, **k: (orig(nb, *a, **k), captured.append(nb.copy()))[0]

idxf = np.load(REPO / "experiments/5/results" / dataset / "benchmark_indices.npz")
explained = np.asarray(idxf["explained"])[:50]
np.random.seed(0)
raws = []
for ei in explained:
    captured.clear()
    fz.generate(bundle.X_test[int(ei)], 2000, 0.1)
    raws.append(np.concatenate(captured, axis=0) if len(captured) > 1 else captured[0])
R = np.concatenate(raws, axis=0)

real = bundle.scaler.inverse_transform(np.asarray(bundle.X_test[np.asarray(idxf["explained"])],
                                                  dtype=np.float64))
rng_step = (bundle.scaler.data_max_ - bundle.scaler.data_min_).astype(np.float64) \
           * np.finfo(np.float32).eps

print(f"{'triple (std,max,min)':<45} {'PA exact-tie':>12} {'real |gap|<f32step':>18}")
for std_i, max_i, min_i in schema.std_range_index_triples:
    gap_pa = np.abs(R[:, std_i] - (R[:, max_i] - R[:, min_i]))
    tie_pa = float((gap_pa < 1e-9).mean())
    # a real row is fragile if its slack is below the local quantization step
    step = max(rng_step[std_i], rng_step[max_i], rng_step[min_i])
    gap_real = np.abs(real[:, std_i] - (real[:, max_i] - real[:, min_i]))
    slack_real = np.minimum(real[:, std_i], (real[:, max_i]-real[:, min_i]) - real[:, std_i])
    frag_real = float((np.abs(slack_real) < step).mean())
    names = schema.feature_names
    print(f"{names[std_i][:44]:<45} {tie_pa:>12.3f} {frag_real:>18.3f}")
