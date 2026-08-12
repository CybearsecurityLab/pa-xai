"""RRA@15 across EVERY protocol-mismatched (UDP) attack population, not one flood.

The expert-alignment result previously rested on a single attack, DDoS-LOIC-UDP on
CSE-CIC-IDS2018. One homogeneous flood cannot tell you whether the effect is a
property of protocol-aware generation or of that attack, so this script computes
the same per-flow RRA@15 on every (dataset, attack) pair that has both a curated
expert feature set and a usable population of UDP flows.

Design points that matter for the comparison:

* **Attributions are generated once per dataset** over the union of the selected
  UDP flows and then sliced per attack. Regenerating per attack would break the
  pairing guarantee and waste compute.
* **Modes are paired on identical flows**: standard, masked (TCP-only zeroed post
  hoc) and protocol-aware all score the same rows.
* **Results are reported per (dataset, attack), never pooled.** Pooling across
  attacks of different sizes would let one large flood dominate, which is the
  very criticism this script answers.

Run:
    uv run --no-sync python experiments/1/exp_rra_udp_multiattack.py
    uv run --no-sync python experiments/1/exp_rra_udp_multiattack.py --datasets unsw-nb15
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _results_root import results_root  # noqa: E402
from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import load_models, DNNWrapper  # noqa: E402
from explainers import (  # noqa: E402
    explain_deeplift,
    explain_ig,
    explain_lime,
    explain_shap_dnn,
)
from pa_explainers import (  # noqa: E402
    DATASET_SCHEMA_MAP,
    pa_explain_deeplift,
    pa_explain_ig,
    pa_explain_lime,
    pa_explain_shap_dnn,
)
from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.schemas import _is_tcp  # noqa: E402

from exp_rra_udp_expanded import (  # noqa: E402
    boot_ci,
    cuda_preflight,
    resolve_idx,
    rra_per_flow,
)

K = 15
SEED = 42
MIN_FLOWS = 30  # below this a per-attack interval is not worth reporting
METHODS = ("LIME", "IG", "DeepLIFT", "SHAP")
MODES = ("std", "masked", "pa")
DATASETS = ("cic-ids-2017", "cse-cic-ids2018", "unsw-nb15")


def protocol_mask(bundle, schema, arm: str) -> np.ndarray:
    """Test-split mask selecting one protocol arm.

    ``udp`` is the protocol-mismatched population the claim is about: TCP-only
    features cannot take meaningful values there, so protocol-aware generation
    pins them and the standard reference is at its most pathological.

    ``tcp`` is the control. On a TCP flow those same features ARE expressible, so
    there is no impossible set to pin and the masked arm is a no-op. If
    protocol-aware generation moves alignment here too, the effect is not about
    protocol mismatch; if it moves only on the UDP arm, the scoped claim holds.
    """
    raw_proto = bundle.scaler.inverse_transform(bundle.X_test)[:, schema.protocol_index]
    is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    return is_tcp if arm == "tcp" else ~is_tcp


def _load_expert_sets() -> dict:
    """Import exp3's expert ground truth without letting its ``config`` win.

    Both experiment trees ship a module named ``config``; exp3's ``alignment``
    imports ``AlignmentConfig`` from its own. Importing it with exp3 merely
    appended to the path resolves ``config`` to exp1's and fails, so exp3 is put
    FIRST only for the duration of this import and the path is then restored.
    """
    import importlib

    exp3 = str(Path(__file__).resolve().parents[1] / "3")
    saved = list(sys.path)
    saved_config = sys.modules.pop("config", None)
    try:
        sys.path.insert(0, exp3)
        importlib.invalidate_caches()
        alignment = importlib.import_module("alignment")
        return dict(alignment.EXPERT_GROUND_TRUTH_BY_DATASET)
    finally:
        sys.path[:] = saved
        sys.modules.pop("config", None)
        if saved_config is not None:
            sys.modules["config"] = saved_config
        importlib.invalidate_caches()


# The CIC re-extraction of UNSW-NB15 ships integer labels, not category names, so
# the expert sets (keyed by name) match nothing without this. The mapping is the
# dataset's own Readme.txt, and the label frequencies corroborate it independently:
# Worms is rarest (0.05%), then Analysis (0.09%) and Backdoor (0.10%), matching the
# documented rarity ordering of UNSW-NB15's categories.
UNSW_LABEL_NAMES = {
    "0": "Benign", "1": "Analysis", "2": "Backdoor", "3": "DoS", "4": "Exploits",
    "5": "Fuzzers", "6": "Generic", "7": "Reconnaissance", "8": "Shellcode",
    "9": "Worms",
}
CLASS_ALIASES = {"unsw-nb15": UNSW_LABEL_NAMES}


def class_lookup(ds: str, classes: list) -> dict:
    """Map an expert-set key to its position in ``label_encoder.classes_``.

    Returns {attack_name: class_id}. Datasets whose classes are already names map
    identity; UNSW's integer labels are resolved through the dataset's README.
    """
    alias = CLASS_ALIASES.get(ds, {})
    out = {}
    for i, c in enumerate(classes):
        name = alias.get(str(c), str(c))
        out[name] = i
        out.setdefault(name + "s", i)   # expert dicts carry some plural variants
    return out


def run_dataset(ds: str, cfg, device, expert_sets: dict, max_per_attack: int,
                perunit: Path, arm: str, lime_seeds: int = 1) -> list[dict]:
    experts = expert_sets.get(ds, {})
    if not experts:
        print(f"[{ds}] no expert sets; skipped", flush=True)
        return []

    bundle = load_dataset(ds, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
    if schema.protocol_index is None:
        print(f"[{ds}] no protocol column; skipped", flush=True)
        return []

    names = list(bundle.feature_names)
    classes = list(bundle.label_encoder.classes_)
    in_arm = protocol_mask(bundle, schema, arm)

    # Which (attack, expert-set) pairs have enough protocol-mismatched flows?
    selected: dict[str, np.ndarray] = {}
    populations: dict[str, int] = {}
    claimed_classes: dict[int, str] = {}
    lookup = class_lookup(ds, classes)
    print(f"[{ds}] class vocabulary: {[str(c) for c in classes][:12]}", flush=True)
    if ds in CLASS_ALIASES:
        print(f"[{ds}] integer labels resolved via the dataset README: "
              f"{ {k: v for k, v in sorted(lookup.items())[:6]} }", flush=True)
    unmatched = [a for a in experts if a not in lookup]
    if unmatched:
        print(f"[{ds}] expert sets with no matching class: {unmatched}", flush=True)
    for attack, feats in experts.items():
        if attack not in lookup:
            continue
        cls_id = lookup[attack]
        # The class vocabulary carries plural aliases, so two expert-set keys can
        # resolve to ONE class ("Backdoor" and "Backdoors"). Scoring both counts
        # the same population twice and inflates any population-count claim built
        # on this output. Keep the first key that resolves to a class.
        if cls_id in claimed_classes:
            print(f"[{ds}/{attack}] duplicate of {claimed_classes[cls_id]} "
                  f"(same class {cls_id}); skipped", flush=True)
            continue
        rows = np.where(in_arm & (bundle.y_test == cls_id))[0]
        if len(rows) < MIN_FLOWS:
            continue
        eidx = resolve_idx(feats, names)
        if len(eidx) != len(feats):
            print(f"[{ds}/{attack}] expert features unresolved; skipped", flush=True)
            continue
        population = len(rows)
        if population > max_per_attack:
            rows = np.random.default_rng(SEED).choice(rows, max_per_attack, replace=False)
            rows.sort()
        selected[attack] = rows
        populations[attack] = population
        claimed_classes[cls_id] = attack
    if not selected:
        print(f"[{ds}] no attack meets the UDP-population threshold", flush=True)
        return []

    order = sorted(selected)
    union = np.concatenate([selected[a] for a in order])
    print(f"[{ds}/{arm}] {len(selected)} attack(s), {len(union)} {arm.upper()} flows: "
          + ", ".join(f"{a}={len(selected[a])}" for a in order), flush=True)

    X = bundle.X_test[union]
    d = bundle.X_train.shape[1]
    dnn, _, _, _ = load_models(
        cfg.models_dir, bundle.dataset_name, d, bundle.num_classes, cfg.dnn, device,
        models=["dnn"], expected_split_mode=bundle.split_info.get("split_mode"),
    )
    wrapper = DNNWrapper(dnn, device)

    rng = np.random.RandomState(SEED)
    bg = bundle.X_train[rng.choice(len(bundle.X_train),
                                   size=cfg.explainer.shap_background_samples,
                                   replace=False)]

    # One generation pass over the union; every attack is a slice of it.
    attrs: dict[tuple[str, str], np.ndarray] = {}
    # Every seeded draw of a stochastic arm, kept so each can be scored on its
    # own rather than collapsed into one averaged attribution matrix.
    seed_runs: dict[tuple[str, str], list[np.ndarray]] = {}
    print(f"[{ds}] IG...", flush=True)
    attrs[("IG", "std")] = explain_ig(dnn, X, device, cfg.explainer).attributions
    attrs[("IG", "pa")] = pa_explain_ig(
        dnn, X, bundle.X_train, bundle.y_train, ds, device, cfg.explainer,
        model_name="DNN").attributions
    print(f"[{ds}] DeepLIFT...", flush=True)
    attrs[("DeepLIFT", "std")] = explain_deeplift(dnn, X, device, cfg.explainer).attributions
    attrs[("DeepLIFT", "pa")] = pa_explain_deeplift(
        dnn, X, bundle.X_train, bundle.y_train, ds, device, cfg.explainer,
        model_name="DNN").attributions
    print(f"[{ds}] LIME...", flush=True)
    # PA-LIME writes its checkpoint into this directory rather than creating it.
    ckpt = perunit / f"palime_ckpt_{ds}"
    ckpt.mkdir(parents=True, exist_ok=True)
    # std-LIME is the one stochastic arm, and a single draw is not an estimate of
    # it (see the seeding note in explainers.explain_lime). Average over seeds.
    lime_runs = []
    for s in range(max(lime_seeds, 1)):
        lime_cfg = replace(cfg.explainer, lime_num_features=len(names), lime_seed=s)
        lime_runs.append(explain_lime(
            wrapper.predict_proba, X, bundle.X_train, names, bundle.num_classes,
            "DNN", lime_cfg).attributions)
    # Each seeded run is SCORED separately and the scores are averaged. Averaging
    # the attributions first and scoring once would denoise them, which measures
    # an ensemble explainer nobody deploys and gives the standard arm a
    # variance-reduction advantage the single-draw protocol-aware arm does not
    # get. The quantity wanted here is the expected alignment of one LIME run.
    seed_runs[("LIME", "std")] = lime_runs
    attrs[("LIME", "std")] = lime_runs[0]
    print(f"[{ds}/{arm}] std-LIME scored over {len(lime_runs)} seed(s), scores averaged",
          flush=True)
    attrs[("LIME", "pa")] = pa_explain_lime(
        wrapper.predict_proba, X, bundle.X_train, ds, "DNN", cfg.explainer,
        str(ckpt), None,
        feature_names=names, scaler=bundle.scaler).attributions
    print(f"[{ds}] SHAP...", flush=True)
    attrs[("SHAP", "std")] = explain_shap_dnn(dnn, X, bg, device, cfg.explainer).attributions
    attrs[("SHAP", "pa")] = pa_explain_shap_dnn(
        dnn, X, bundle.X_train, bundle.y_train, ds, device, cfg.explainer, None,
        feature_names=names, scaler=bundle.scaler).attributions

    tcp_only = list(schema.tcp_only_indices) if arm == 'udp' else []
    out = []
    start = 0
    for attack in order:
        n = len(selected[attack])
        sl = slice(start, start + n)
        start += n
        eidx = resolve_idx(experts[attack], names)
        in_tcp_only = [j for j in eidx if j in set(tcp_only)]
        rec = {"dataset": ds, "arm": arm, "attack": attack, "n_flows": int(n),
               "n_population": int(populations.get(attack, n)), "k": K,
               "expert_features": experts[attack],
               # Expert features that are TCP-only cannot appear in a top-15 on a
               # non-TCP flow: the masked arm zeroes them and the protocol-aware
               # arm never assigns them mass. That puts a hard ceiling below 1 on
               # both arms, so a per-attack delta must be read against it.
               "n_expert_in_tcp_only": int(len(in_tcp_only)),
               # Recorded so the artifact describes its own protocol: the
               # standard LIME arm is an average over this many scored draws,
               # while the protocol-aware arm is a single fixed stream.
               "lime_seeds": int(lime_seeds),
               "lime_seed_averaging": "per-seed scores averaged",
               "achievable_ceiling": float((len(eidx) - len(in_tcp_only)) / len(eidx)),
               "methods": {}}
        for m in METHODS:
            std = attrs[(m, "std")][sl]
            pa = attrs[(m, "pa")][sl]
            masked = std.copy()
            if tcp_only:
                masked[:, tcp_only] = 0.0
            runs = seed_runs.get((m, "std"))

            def _per_flow(mode, A, runs=runs, sl=sl, eidx=eidx, tcp_only=tcp_only):
                """Per-flow scores, averaged across seeds for the stochastic arm."""
                if runs is None or mode == "pa":
                    return rra_per_flow(A, eidx)
                acc = []
                for run in runs:
                    B = run[sl]
                    if mode == "masked" and tcp_only:
                        B = B.copy()
                        B[:, tcp_only] = 0.0
                    acc.append(rra_per_flow(B, eidx))
                return np.mean(acc, axis=0)

            per_mode = {}
            for mode, A in (("std", std), ("masked", masked), ("pa", pa)):
                pf = _per_flow(mode, A)
                lo, hi = boot_ci(pf)
                per_mode[mode] = {"mean": float(pf.mean()), "ci": [float(lo), float(hi)],
                                  "sd": float(pf.std())}
            per_mode["pa_minus_std"] = float(
                per_mode["pa"]["mean"] - per_mode["std"]["mean"])
            # Saved per-flow scores must be the ones reported above, seed
            # averaging included, or the artifact and the summary disagree.
            np.save(perunit / f"rra_ma_{arm}_{ds}_{attack.replace('/', '_')}_{m}_perflow.npy",
                    np.vstack([_per_flow(mode, A) for mode, A in
                               (("std", std), ("masked", masked), ("pa", pa))]))
            rec["methods"][m] = per_mode
        out.append(rec)
        print(f"  [{ds}/{attack}] n={n} "
              + " ".join(f"{m}:{rec['methods'][m]['std']['mean']:.3f}->"
                         f"{rec['methods'][m]['pa']['mean']:.3f}" for m in METHODS),
              flush=True)
    del bundle
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--lime-seeds", type=int, default=1,
                    help="average std-LIME over this many seeded runs; 1 keeps the "
                         "single-draw behaviour, 5 is the recommended protocol")
    ap.add_argument("--arm", choices=("udp", "tcp"), default="udp",
                    help="udp = the protocol-mismatched population; tcp = the control")
    ap.add_argument("--max-per-attack", type=int, default=1500,
                    help="seeded cap per attack; UNSW UDP populations are unbounded")
    args = ap.parse_args()

    cfg = load_config()
    expert_sets = _load_expert_sets()
    print(f"expert sets for: {sorted(expert_sets)}", flush=True)
    device = torch.device("cuda" if cuda_preflight() else "cpu")
    print(f"device={device}", flush=True)

    out = args.out or str(results_root() / "rra_udp_multiattack.json")
    perunit = Path(results_root()) / "perunit"
    perunit.mkdir(parents=True, exist_ok=True)

    results = []
    for ds in args.datasets.split(","):
        results.extend(run_dataset(ds.strip(), cfg, device, expert_sets,
                                   args.max_per_attack, perunit, args.arm,
                                   args.lime_seeds))
        # Written after EVERY dataset: a crash in the last one must not discard
        # the hours spent on the earlier ones.
        Path(out).write_text(json.dumps(results, indent=2))
        print(f"[checkpoint] wrote {len(results)} record(s) to {out}", flush=True)
    print(f"wrote {out}", flush=True)
    print("RRA_UDP_MULTIATTACK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
