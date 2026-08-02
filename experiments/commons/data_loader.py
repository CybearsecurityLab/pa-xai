"""Data loading and preprocessing for all NIDS benchmark datasets.

Split protocol (``DataConfig.split_mode``, read defensively via ``getattr`` so
older configs default to leakage-safe):
  * ``leakage_safe`` (default) — global exact-duplicate removal followed by a
    per-class temporally-disjoint split; every test record post-dates all
    same-class training records and no record appears on both sides. See
    ``docs/LEAKAGE_FIX_PLAN.md``.
  * ``legacy_random`` — the historical random stratified split, kept only for
    the leakage-inflation A/B and the disclosed UNSW fallback.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from config import DataConfig

logger = logging.getLogger(__name__)


def _split_mode(config: DataConfig) -> str:
    """Read split_mode defensively (older DataConfigs may lack the field)."""
    return getattr(config, "split_mode", "leakage_safe")


# ---------------------------------------------------------------------------
# Leakage-safe split helpers (deterministic; no RNG in the partitioning).
# ---------------------------------------------------------------------------

def _dedup_rows(
    X: np.ndarray, y: np.ndarray, ts: np.ndarray | None
) -> tuple[np.ndarray, int]:
    """Exact-row dedup on ``(X, y)`` keeping the earliest-timestamp instance.

    Comparison is byte-exact on the unscaled feature matrix plus the integer
    label. When ``ts`` is given, rows are ordered by timestamp first so the
    retained instance of every duplicate group is the earliest one.

    Returns ``(kept_indices, removed_count)`` where ``kept_indices`` indexes
    into the original arrays (sorted ascending).
    """
    n = len(X)
    if n == 0:
        return np.arange(0), 0
    order = np.argsort(ts, kind="stable") if ts is not None else np.arange(n)
    Xo = np.ascontiguousarray(X[order].astype(np.float32))
    yo = np.ascontiguousarray(y[order].astype(np.int64))
    x_bytes = Xo.view(np.uint8).reshape(n, -1)
    y_bytes = yo.view(np.uint8).reshape(n, -1)
    combined = np.ascontiguousarray(np.hstack([x_bytes, y_bytes]))
    void = combined.view(np.dtype((np.void, combined.shape[1])))
    _, first = np.unique(void, return_index=True)
    kept = np.sort(order[first])
    return kept, int(n - len(kept))


def _temporal_per_class_split(
    ts: np.ndarray, y: np.ndarray, test_size: float, val_split: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Per-class temporally-disjoint split.

    Within each class, order records by ``ts``; the earliest
    ``(1-test_size)*(1-val_split)`` fraction becomes train, the next
    ``(1-test_size)*val_split`` validation, and the latest ``test_size`` test.
    Asserts per class ``max(ts_train) <= min(ts_val) <= min(ts_test)`` (ties
    permitted at boundaries only). Returns the three index arrays plus a
    per-class boundary/proportion record for the manifest.
    """
    n = len(y)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    boundaries: dict[str, dict] = {}

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        order = idx[np.argsort(ts[idx], kind="stable")]
        m = len(order)
        n_test = int(round(m * test_size))
        n_trainval = m - n_test
        n_val = int(round(n_trainval * val_split))
        n_train = n_trainval - n_val
        tr = order[:n_train]
        va = order[n_train:n_train + n_val]
        te = order[n_train + n_val:]
        train_mask[tr] = True
        val_mask[va] = True
        test_mask[te] = True

        # Temporal-disjointness checks (sorted slices → guaranteed, but we
        # check to catch any upstream desync between ts and y). Raise rather
        # than assert so the guard survives ``python -O``.
        if len(tr) and len(va) and ts[tr].max() > ts[va].min():
            raise ValueError(f"class {c}: train/val ts overlap")
        if len(va) and len(te) and ts[va].max() > ts[te].min():
            raise ValueError(f"class {c}: val/test ts overlap")
        if len(tr) and len(te) and not len(va) and ts[tr].max() > ts[te].min():
            raise ValueError(f"class {c}: train/test ts overlap")

        def _mm(a: np.ndarray):
            return [int(ts[a].min()), int(ts[a].max())] if len(a) else None

        boundaries[str(int(c))] = {
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "ts_train": _mm(tr), "ts_val": _mm(va), "ts_test": _mm(te),
        }

    return (
        np.where(train_mask)[0],
        np.where(val_mask)[0],
        np.where(test_mask)[0],
        boundaries,
    )


def _flow_id_closure(
    train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray,
    flow_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Move every Flow ID entirely into the earliest partition it appears in.

    Handles re-captured flows that share a 5-tuple Flow ID but straddle a
    temporal boundary (the Lanvin duplicate mechanism). Only ever moves records
    to an *earlier* partition, so it can never introduce test->train leakage.
    Returns the closed index arrays plus the number of records moved.
    """
    n = len(flow_ids)
    part = np.full(n, -1, dtype=np.int8)
    part[train_idx] = 0
    part[val_idx] = 1
    part[test_idx] = 2
    df = pd.DataFrame({"fid": flow_ids, "part": part})
    minp = df.groupby("fid")["part"].transform("min").to_numpy()
    moved = int((minp != part).sum())
    return (
        np.where(minp == 0)[0],
        np.where(minp == 1)[0],
        np.where(minp == 2)[0],
        moved,
    )


def _temporal_per_class_group_split(
    ts: np.ndarray, y: np.ndarray, group_ids: np.ndarray,
    test_size: float, val_split: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Per-class temporal split over identity GROUPS (CIC-2017 Flow IDs).

    Record-level temporal splitting followed by Flow-ID closure emptied 9 of 15
    CIC classes from the test set (every short-attack test window shares a
    Flow ID with a train window and is pulled back into train). This splits by
    GROUP instead: within each class, records are grouped by ``group_ids``, the
    groups are ordered by their earliest timestamp, and whole groups are
    allocated to train / val / test by cumulative record count (earliest
    ~1-test_size-val to train, next to val, latest ~test_size to test).

    Because every group lands entirely in one partition, no Flow ID straddles a
    boundary (the downstream closure becomes a no-op) *and* per-class test
    coverage is preserved for every class that has >= 2 groups. Group
    assignment is monotone in group-min timestamp, so all train groups precede
    all val groups precede all test groups in first-seen-time order.

    A class with a single group is inherently unsplittable without breaking the
    group; it is placed train-only and recorded in
    ``diag['train_only_classes']`` for honest disclosure (e.g. CIC Heartbleed:
    1 Flow ID / 11 records).

    Returns ``(train_idx, val_idx, test_idx, diag)`` with ``diag`` carrying
    per-class group counts and the train-only disclosure list.
    """
    n = len(y)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    diag: dict = {"per_class_groups": {}, "train_only_classes": []}

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        gids = group_ids[idx]
        tsc = ts[idx].astype(np.int64)
        uniq, inv = np.unique(gids, return_inverse=True)
        inv = inv.ravel()
        k = len(uniq)
        diag["per_class_groups"][str(int(c))] = int(k)

        if k == 1:
            # Single Flow ID -> cannot split without breaking the group.
            train_mask[idx] = True
            diag["train_only_classes"].append(int(c))
            continue

        gmin = np.full(k, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(gmin, inv, tsc)
        gsize = np.bincount(inv, minlength=k).astype(np.int64)
        # Deterministic temporal order over groups (min ts, tie-break on label).
        order = np.lexsort((uniq, gmin))

        sizes = gsize[order]
        m = int(sizes.sum())
        n_test_t = int(round(m * test_size))
        n_val_t = int(round((m - n_test_t) * val_split))
        train_end = m - n_test_t - n_val_t
        val_end = m - n_test_t
        # Assign each group by its cumulative-record midpoint. Midpoint is
        # strictly increasing over the temporally-ordered groups, so the
        # partition labels come out non-decreasing (train...val...test).
        cum = np.cumsum(sizes)
        mid = (cum - sizes) + sizes / 2.0
        part = np.where(mid < train_end, 0, np.where(mid < val_end, 1, 2))
        # Guarantee train & test coverage for every multi-group class (val may
        # legitimately be empty for tiny classes, matching the record path).
        if not (part == 2).any():
            part[-1] = 2
        if not (part == 0).any():
            part[0] = 0

        part_by_group = np.empty(k, dtype=np.int8)
        part_by_group[order] = part.astype(np.int8)
        rec_part = part_by_group[inv]
        train_mask[idx[rec_part == 0]] = True
        val_mask[idx[rec_part == 1]] = True
        test_mask[idx[rec_part == 2]] = True

    return (
        np.where(train_mask)[0],
        np.where(val_mask)[0],
        np.where(test_mask)[0],
        diag,
    )


def _boundaries_from_indices(
    ts: np.ndarray, y: np.ndarray,
    train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray,
) -> dict:
    """Per-class split sizes + ts min/max computed from the FINAL indices.

    Recorded after any closure so ``temporal_boundaries`` can never contradict
    ``class_counts`` (Fable fix #4). Same schema as the split helpers.
    """
    out: dict[str, dict] = {}
    parts = {"train": train_idx, "val": val_idx, "test": test_idx}
    for c in np.unique(y):
        rec: dict = {}
        for name, arr in parts.items():
            sel = arr[y[arr] == c]
            rec[f"n_{name}"] = int(len(sel))
            rec[f"ts_{name}"] = (
                [int(ts[sel].min()), int(ts[sel].max())] if len(sel) else None
            )
        out[str(int(c))] = rec
    return out


def _row_hashes(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """64-bit hash per ``(X, y)`` row (for cross-partition overlap audits)."""
    Xo = np.ascontiguousarray(X.astype(np.float32))
    frame = pd.DataFrame(Xo)
    frame["__y__"] = np.asarray(y).astype(np.int64)
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def _manifest_json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _write_split_manifest(path: Path, dataset: str, entry: dict) -> None:
    """Merge-on-write a per-dataset entry into ``split_manifest.json``.

    Never clobbers other datasets' entries (append-only results rule).
    """
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize the read-modify-write so a parallel dataset fan-out cannot lose
    # entries (Fable fix #7). A sidecar lock file holds an advisory flock for
    # the whole critical section.
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            existing: dict = {}
            if path.exists():
                with open(path) as f:
                    existing = json.load(f)
            existing[dataset] = entry
            with open(path, "w") as f:
                json.dump(existing, f, indent=2, default=_manifest_json_default)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    logger.info(f"  Split manifest updated: {path} [{dataset}]")


def _finalize_leakage_safe(
    X: np.ndarray, y_raw: np.ndarray, ts: np.ndarray,
    flow_ids: np.ndarray | None, feature_names: list[str],
    dataset_name: str, config: DataConfig, manifest: dict,
    aux_keys: np.ndarray | None = None, aux_key_name: str = "aux_key",
) -> DatasetBundle:
    """Shared leakage-safe pipeline: encode -> dedup -> temporal split ->
    Flow-ID closure -> scale (train-fit) -> SMOTE (train-only). Fills
    ``manifest`` in place.

    ``ts`` is int64 nanoseconds since epoch, aligned row-for-row with ``X``.
    """
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    logger.info(f"  Classes ({len(le.classes_)}): {le.classes_[:10]}...")

    manifest["split_mode"] = "leakage_safe"
    manifest["n_before_dedup"] = int(len(X))

    # Global exact-duplicate removal (earliest ts kept).
    kept, removed = _dedup_rows(X, y, ts)
    X, y, ts = X[kept], y[kept], ts[kept]
    if flow_ids is not None:
        flow_ids = flow_ids[kept]
    if aux_keys is not None:
        aux_keys = aux_keys[kept]
    manifest["dedup_removed"] = int(removed)
    manifest["n_after_dedup"] = int(len(X))
    logger.info(f"  Dedup removed {removed} exact rows; {len(X)} remain")

    # Per-class split.
    if flow_ids is not None:
        # CIC-2017: group-aware temporal split over Flow-ID groups. Whole groups
        # are allocated so no Flow ID straddles a partition (the closure below
        # is a no-op verification) AND per-class test coverage is preserved.
        train_idx, val_idx, test_idx, group_diag = _temporal_per_class_group_split(
            ts, y, flow_ids, config.test_size, config.val_split
        )
        manifest["group_split_per_class_groups"] = group_diag["per_class_groups"]
        train_only = group_diag["train_only_classes"]
        if train_only:
            manifest["train_only_disclosed"] = {
                str(int(c)): str(le.classes_[c]) for c in train_only
            }
            names = [str(le.classes_[c]) for c in train_only]
            logger.warning(
                f"  {dataset_name}: single-Flow-ID classes {names} are "
                f"train-only (unsplittable by any ID-respecting protocol; "
                f"disclosed in manifest)"
            )
        # Per-class Flow-ID disjointness (guaranteed by the group split): no
        # (class, Flow ID) key straddles a partition. We do NOT run a global
        # cross-class closure here: a 5-tuple Flow ID re-used across classes at
        # different times carries different labels, so it is label-noise, not
        # same-label near-duplicate leakage (Fable R1), and a global closure
        # would silently re-empty minority classes from the test set. We check
        # the meaningful within-class invariant and disclose cross-class reuse.
        ckey = np.char.add(np.char.add(y.astype(str), "|"), flow_ids.astype(str))
        s_tr = set(ckey[train_idx].tolist())
        s_va = set(ckey[val_idx].tolist())
        s_te = set(ckey[test_idx].tolist())
        class_flow_shared = len(s_tr & s_va) + len(s_tr & s_te) + len(s_va & s_te)
        manifest["flow_id_closure_moved"] = 0
        manifest["class_flow_shared_across_partitions"] = int(class_flow_shared)
        # Cross-class Flow-ID reuse (disclosed; not leakage).
        fdf = pd.DataFrame({"fid": flow_ids, "y": y})
        cross_class_fids = int(
            (fdf.groupby("fid")["y"].nunique() > 1).sum()
        )
        manifest["flow_id_reused_across_classes"] = cross_class_fids
        logger.info(
            f"  CIC group split: within-class Flow-ID straddle="
            f"{class_flow_shared}; Flow IDs reused across classes="
            f"{cross_class_fids} (disclosed, kept as label-noise)"
        )
        if class_flow_shared != 0:
            raise ValueError(
                f"{dataset_name}: {class_flow_shared} (class, Flow ID) keys "
                f"straddle partitions after the group split - NOT leakage-safe"
            )
    else:
        train_idx, val_idx, test_idx, _ = _temporal_per_class_split(
            ts, y, config.test_size, config.val_split
        )

    # Identity-key closure: move every record sharing an identity key entirely
    # into the earliest partition that key appears in, so no identity (IIoT
    # device_mac+timestamp_start) straddles a boundary. Only ever moves records
    # earlier, so it cannot introduce test->train leakage. (CIC-2017 Flow-ID
    # disjointness is handled by the group split above, not here.)
    for key_arr, key_name in [(aux_keys, aux_key_name)]:
        if key_arr is None:
            continue
        train_idx, val_idx, test_idx, moved = _flow_id_closure(
            train_idx, val_idx, test_idx, key_arr
        )
        s_tr = set(key_arr[train_idx].tolist())
        s_va = set(key_arr[val_idx].tolist())
        s_te = set(key_arr[test_idx].tolist())
        shared = len(s_tr & s_va) + len(s_tr & s_te) + len(s_va & s_te)
        manifest[f"{key_name}_closure_moved"] = int(moved)
        manifest[f"{key_name}_shared_across_partitions"] = int(shared)
        logger.info(
            f"  {key_name} closure moved {moved} records; shared after={shared}"
        )
        if shared != 0:
            raise ValueError(
                f"{dataset_name}: {shared} {key_name} keys shared across "
                f"partitions after closure - NOT leakage-safe"
            )

    # Exact-duplicate crossover audit (0 by construction after global dedup).
    h = _row_hashes(X, y)
    h_tr, h_va, h_te = set(h[train_idx].tolist()), set(h[val_idx].tolist()), set(h[test_idx].tolist())
    overlap = len(h_tr & h_te) + len(h_tr & h_va) + len(h_va & h_te)
    manifest["exact_dup_crossover_after"] = int(overlap)
    if overlap != 0:
        raise ValueError(
            f"{dataset_name}: {overlap} exact (features,label) rows shared "
            f"across partitions after dedup - NOT leakage-safe"
        )

    # Per-class boundaries recomputed from the FINAL indices (post-closure) so
    # they can never contradict class_counts (Fable fix #4).
    manifest["temporal_boundaries"] = _boundaries_from_indices(
        ts, y, train_idx, val_idx, test_idx
    )
    manifest["split_sizes"] = {
        "train": int(len(train_idx)), "val": int(len(val_idx)),
        "test": int(len(test_idx)),
    }
    manifest["realized_proportions"] = {
        "train": round(len(train_idx) / len(X), 4),
        "val": round(len(val_idx) / len(X), 4),
        "test": round(len(test_idx) / len(X), 4),
    }
    manifest["class_counts"] = {
        "train": {str(int(c)): int(n) for c, n in
                  zip(*np.unique(y[train_idx], return_counts=True))},
        "test": {str(int(c)): int(n) for c, n in
                 zip(*np.unique(y[test_idx], return_counts=True))},
    }

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    logger.info(
        f"  Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}"
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if config.apply_smote:
        logger.info("  Applying SMOTE (batched per-class)...")
        X_train, y_train = _apply_smote_batched(X_train, y_train, config.random_state)

    return DatasetBundle(
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        label_encoder=le,
        scaler=scaler,
        dataset_name=dataset_name,
        num_classes=len(le.classes_),
        split_info=manifest,
    )


def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """No-op: keep full float64/int64 precision (1TB RAM available)."""
    return df


NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

NSL_KDD_CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard 5-class mapping: attack type -> category
NSL_KDD_ATTACK_CATEGORY = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "named": "R2L", "sendmail": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_encoder: LabelEncoder
    scaler: MinMaxScaler
    dataset_name: str
    num_classes: int
    # Leakage-safe split manifest (dedup counts, temporal boundaries, closure,
    # realized proportions). Empty for the legacy_random path. Additive default
    # so downstream consumers that ignore it are unaffected.
    split_info: dict = field(default_factory=dict)


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute NaN/Inf in numeric columns, drop duplicates."""
    # Replace inf in-place to avoid full copy
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        mask = ~np.isfinite(df[col].values)
        if mask.any():
            df.loc[mask, col] = np.nan

    # Median imputation for numeric columns (per roadmap specification)
    n_missing = df[numeric_cols].isna().sum().sum()
    if n_missing > 0:
        logger.info(f"  Median-imputing {n_missing} missing numeric values")
        medians = df[numeric_cols].median()
        df[numeric_cols] = df[numeric_cols].fillna(medians)

    # Drop any remaining rows with NaN in non-numeric columns, then duplicates
    n_before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    n_after = len(df)
    if n_before != n_after:
        logger.info(f"  Cleaned {n_before - n_after} rows (remaining NaN/duplicates)")
    df.reset_index(drop=True, inplace=True)
    return df


def _apply_smote_batched(
    X: np.ndarray, y: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE one minority class at a time.

    Caps each class target at the *median* class count.  Classes already
    above the median are left alone.

    For each minority class we build a working set (minority samples +
    all other classes) and run SMOTE only on that subset.  Synthetic samples
    are collected and appended to the original data.
    """
    classes, counts = np.unique(y, return_counts=True)
    median_count = int(np.median(counts))
    target_count = median_count
    logger.info(
        f"  SMOTE target per class: {target_count} "
        f"(median of class counts; majority={int(counts.max())})"
    )

    synthetic_X_parts: list[np.ndarray] = []
    synthetic_y_parts: list[np.ndarray] = []

    for cls, cnt in zip(classes, counts):
        if cnt >= target_count:
            continue  # already at or above the target
        target = target_count

        # Minority samples for this class
        cls_mask = y == cls
        X_cls = X[cls_mask]

        # Background: all other classes (no subsampling)
        bg_mask = ~cls_mask
        X_bg = X[bg_mask]
        y_bg = y[bg_mask]

        # Combine into working set
        X_work = np.concatenate([X_cls, X_bg])
        y_work = np.concatenate([np.full(len(X_cls), cls), y_bg])

        k = min(5, cnt - 1) if cnt > 1 else 0
        if k < 1:
            logger.warning(
                f"  SMOTE: class {cls} has {cnt} sample(s), skipping"
            )
            continue

        try:
            smote = SMOTE(
                sampling_strategy={cls: target},
                random_state=random_state,
                k_neighbors=k,
            )
            X_res, y_res = smote.fit_resample(X_work, y_work)
            # Extract only the newly generated synthetic samples
            new_mask = np.arange(len(X_work), len(X_res))
            synthetic_X_parts.append(X_res[new_mask])
            synthetic_y_parts.append(y_res[new_mask])
            logger.info(
                f"  SMOTE: class {cls} ({cnt} -> {target}, "
                f"+{len(new_mask)} synthetic)"
            )
        except ValueError as e:
            logger.warning(f"  SMOTE failed for class {cls}: {e}")

    if synthetic_X_parts:
        X_out = np.concatenate([X] + synthetic_X_parts)
        y_out = np.concatenate([y] + synthetic_y_parts)
    else:
        X_out, y_out = X, y

    logger.info(f"  Post-SMOTE train shape: {X_out.shape}")
    return X_out, y_out


def _load_nsl_kdd(config: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load NSL-KDD train/test splits with predefined column names."""
    base = config.data_root / config.nsl_kdd_dir
    train_path = base / "KDDTrain+.txt"
    test_path = base / "KDDTest+.txt"

    logger.info(f"Loading NSL-KDD from {base}")
    df_train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    df_test = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)

    # Drop difficulty_level column
    df_train = df_train.drop(columns=["difficulty_level"])
    df_test = df_test.drop(columns=["difficulty_level"])

    return df_train, df_test


def _derive_cic2017_protocol(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy heuristic Protocol column for the MachineLearningCVE CSVs.

    TCP=6: any TCP flag > 0 or Init_Win_bytes_forward >= 0.
    ICMP=1: Destination Port == 0 and not TCP.  UDP=17: everything else.
    """
    if "Protocol" in df.columns:
        return df
    tcp_flag_cols = [
        "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
        "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
        "CWE Flag Count", "ECE Flag Count",
    ]
    is_tcp = (df[tcp_flag_cols] > 0).any(axis=1) | (df["Init_Win_bytes_forward"] >= 0)
    is_icmp = ~is_tcp & (df["Destination Port"] == 0)
    protocol = pd.Series(17, index=df.index, dtype="int8")  # default UDP
    protocol[is_tcp] = 6
    protocol[is_icmp] = 1
    dst_pos = df.columns.get_loc("Destination Port") + 1
    df.insert(dst_pos, "Protocol", protocol)
    logger.info(
        f"  Derived Protocol column (TCP={is_tcp.sum()}, "
        f"UDP={(~is_tcp & ~is_icmp).sum()}, ICMP={is_icmp.sum()})"
    )
    return df


def _parse_cic2017_timestamps(raw: pd.Series) -> pd.Series:
    """Parse CIC-2017 TrafficLabelling Timestamps to tz-naive datetime.

    Two on-disk formats coexist: ``dd/mm/YYYY HH:MM:SS`` (Monday) and
    ``d/m/YYYY H:MM`` (other days). Both are a 12-hour clock **without AM/PM**;
    captures run ~08:00-17:00, so a parsed hour in 1-7 is the afternoon and is
    shifted by +12h. Unparseable rows become NaT (dropped + counted upstream).
    """
    raw = raw.astype(str).str.strip()
    ts = pd.to_datetime(raw, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    mask = ts.isna()
    if mask.any():
        ts.loc[mask] = pd.to_datetime(
            raw[mask], format="%d/%m/%Y %H:%M", errors="coerce"
        )
    hr = ts.dt.hour
    add_afternoon = hr.between(1, 7, inclusive="both").fillna(False)
    ts = ts + pd.to_timedelta(add_afternoon.astype("int64") * 12, unit="h")
    return ts


def _load_cic_ids_2017(config: DataConfig):
    """Load CIC-IDS-2017.

    Returns ``(df, ts, flow_ids, diag)``.
      * legacy_random: MachineLearningCVE CSVs, derived Protocol; ts/flow_ids
        are None.
      * leakage_safe: GeneratedLabelledFlows/TrafficLabelling CSVs (real
        Protocol, Flow ID, Timestamp), 12h-corrected int64-ns timestamps and
        Flow IDs aligned row-for-row with ``df``.
    """
    mode = _split_mode(config)
    root = config.data_root / config.cic_ids_2017_dir

    if mode == "legacy_random":
        base = root / "csv" / "MachineLearningCVE"
        logger.info(f"Loading CIC-IDS-2017 (legacy_random) from {base}")
        csv_files = sorted(base.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {base}")
        parts = []
        for f in csv_files:
            logger.info(f"  Reading {f.name}")
            chunk = pd.read_csv(f, encoding="utf-8", low_memory=False)
            chunk.columns = chunk.columns.str.strip()
            parts.append(chunk)
        df = pd.concat(parts, ignore_index=True)
        logger.info(f"  Combined shape: {df.shape}")
        df = _derive_cic2017_protocol(df)
        return df, None, None, {}

    # leakage_safe
    base = root / "csv" / "TrafficLabelling"
    logger.info(f"Loading CIC-IDS-2017 (leakage_safe) from {base}")
    csv_files = sorted(base.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No TrafficLabelling CSVs in {base}. Unzip GeneratedLabelledFlows.zip "
            f"into {root / 'csv'} first."
        )

    parts = []
    ts_parts = []
    fid_parts = []
    diag = {"nat_dropped": 0, "per_file_inversion_rate": {}, "n_raw": 0}
    for f in csv_files:
        logger.info(f"  Reading {f.name}")
        # Thursday/Friday files contain non-UTF8 label bytes -> latin1 explicitly.
        chunk = pd.read_csv(f, encoding="latin1", low_memory=False)
        chunk.columns = chunk.columns.str.strip()
        diag["n_raw"] += len(chunk)

        ts = _parse_cic2017_timestamps(chunk["Timestamp"])
        keep = ts.notna().to_numpy()
        n_nat = int((~keep).sum())
        diag["nat_dropped"] += n_nat
        chunk = chunk.loc[keep].reset_index(drop=True)
        ts = ts.loc[keep].reset_index(drop=True)

        # Per-file inversion rate of corrected ts vs row (capture) order.
        ts_ns = ts.values.astype("datetime64[ns]").astype(np.int64)
        if len(ts_ns) > 1:
            inv = float(np.mean(ts_ns[1:] < ts_ns[:-1]))
        else:
            inv = 0.0
        diag["per_file_inversion_rate"][f.name] = round(inv, 6)
        logger.info(f"    dropped {n_nat} NaT ts; inversion_rate={inv:.4g}")

        fid = chunk["Flow ID"].astype(str).to_numpy()
        parts.append(chunk)
        ts_parts.append(ts_ns)
        fid_parts.append(fid)

    df = pd.concat(parts, ignore_index=True)
    ts_all = np.concatenate(ts_parts)
    fid_all = np.concatenate(fid_parts)
    logger.info(f"  Combined shape: {df.shape}; dropped {diag['nat_dropped']} NaT ts total")
    return df, ts_all, fid_all, diag


def _derive_unsw_protocol(df_data: pd.DataFrame) -> pd.DataFrame:
    """Legacy heuristic Protocol column for UNSW (schema-stable, inserted at 0)."""
    if "Protocol" in df_data.columns:
        return df_data
    tcp_flag_cols = [
        "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
        "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
        "CWR Flag Count", "ECE Flag Count",
    ]
    present = [c for c in tcp_flag_cols if c in df_data.columns]
    if present:
        is_tcp = (df_data[present] > 0).any(axis=1) | (df_data["FWD Init Win Bytes"] > 0)
        is_icmp = ~is_tcp & (df_data["FWD Init Win Bytes"] == 0)
        protocol = pd.Series(17, index=df_data.index, dtype="int8")  # default UDP
        protocol[is_tcp] = 6
        protocol[is_icmp] = 1
        df_data.insert(0, "Protocol", protocol)
        logger.info(
            f"  Derived Protocol column (TCP={is_tcp.sum()}, "
            f"UDP={(~is_tcp & ~is_icmp).sum()}, ICMP={is_icmp.sum()})"
        )
    return df_data


def _unsw_feature_hash(df: pd.DataFrame, feat_cols: list[str]) -> np.ndarray:
    """Deterministic 64-bit hash of the exact float feature vector per row."""
    arr = np.ascontiguousarray(df[feat_cols].to_numpy(dtype=np.float64))
    return pd.util.hash_pandas_object(
        pd.DataFrame(arr, columns=feat_cols), index=False
    ).to_numpy()


def _load_unsw_nb15(config: DataConfig):
    """Load UNSW (CIC-UNSW re-extraction: Data.csv + Label.csv).

    Returns ``(df, ts, flow_ids, diag)``.
      * legacy_random: ts/flow_ids None.
      * leakage_safe: recover per-flow Timestamps by an exact feature-vector
        join against CICFlowMeter_out.csv. Gate at >=99% match; below that,
        ``diag['unsw_fallback']`` is set and ts is None (disclosed
        deduped-random fallback handled by the caller).
    """
    base = config.data_root / config.unsw_nb15_dir
    logger.info(f"Loading UNSW-NB15 from {base}")

    df_data = pd.read_csv(base / "Data.csv", low_memory=False)
    df_labels = pd.read_csv(base / "Label.csv")
    feat_cols = df_data.columns.tolist()  # Data.csv is all-features (no Label)
    df_data["Label"] = df_labels["Label"].values
    logger.info(f"  Shape: {df_data.shape}")

    if _split_mode(config) == "legacy_random":
        df_data = _derive_unsw_protocol(df_data)
        return df_data, None, None, {}

    # leakage_safe: recover timestamps by exact feature-vector join.
    cfm_path = base / "CICFlowMeter_out.csv"
    if not cfm_path.exists():
        raise FileNotFoundError(f"CICFlowMeter_out.csv not found for UNSW join: {cfm_path}")
    missing = [c for c in feat_cols if c not in pd.read_csv(cfm_path, nrows=1).columns]
    if missing:
        raise ValueError(f"UNSW join: {len(missing)} feature cols absent from CFM: {missing[:5]}")

    logger.info("  Recovering UNSW timestamps via CICFlowMeter_out.csv feature join")
    key_to_ts: dict[int, int] = {}
    usecols = feat_cols + ["Timestamp"]
    for chunk in pd.read_csv(cfm_path, usecols=usecols, chunksize=500000, low_memory=False):
        k = _unsw_feature_hash(chunk, feat_cols)
        ts = pd.to_datetime(
            chunk["Timestamp"].astype(str).str.strip(),
            format="%d/%m/%Y %I:%M:%S %p", errors="coerce",
        )
        tvals = ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        valid = ts.notna().to_numpy()
        for kk, tv, ok in zip(k, tvals, valid):
            if not ok:
                continue
            old = key_to_ts.get(kk)
            if old is None or tv < old:
                key_to_ts[kk] = int(tv)

    dkey = _unsw_feature_hash(df_data, feat_cols)
    matched = np.array([kk in key_to_ts for kk in dkey])
    match_rate = float(matched.mean())
    logger.info(f"  UNSW feature-join match rate: {match_rate:.4f} ({matched.sum()}/{len(dkey)})")

    diag = {"unsw_join_match_rate": round(match_rate, 6),
            "unsw_join_matched": int(matched.sum()),
            "unsw_join_total": int(len(dkey))}

    if match_rate < 0.99:
        logger.warning(
            f"  UNSW join match rate {match_rate:.4f} < 0.99 -> disclosed "
            f"deduped-random fallback"
        )
        diag["unsw_fallback"] = True
        df_data = _derive_unsw_protocol(df_data)
        return df_data, None, None, diag

    # Drop the <1% unmatched rows, attach recovered timestamps.
    df_data = df_data.loc[matched].reset_index(drop=True)
    ts_all = np.array([key_to_ts[kk] for kk in dkey[matched]], dtype=np.int64)
    diag["unsw_unmatched_dropped"] = int((~matched).sum())
    df_data = _derive_unsw_protocol(df_data)
    return df_data, ts_all, None, diag


def _load_cse_cic_ids2018(config: DataConfig) -> pd.DataFrame:
    """Load all CSE-CIC-IDS2018 processed CSV files.

    Returns None — this dataset is too large for a single DataFrame.
    Use _load_cse_cic_ids2018_streaming() instead.
    """
    raise NotImplementedError("Use streaming loader for CSE-CIC-IDS2018")


def _load_and_preprocess_cse_cic_ids2018_streaming(
    config: DataConfig, dataset_name: str
) -> DatasetBundle:
    """Load + preprocess CSE-CIC-IDS2018 in a streaming fashion.

    Each CSV is read, cleaned, and converted to numpy individually so we
    never hold the full 16M-row DataFrame in memory at once.
    """
    base = config.data_root / config.cse_cic_ids2018_dir / "Processed Traffic Data for ML Algorithms"
    logger.info(f"Loading CSE-CIC-IDS2018 (streaming) from {base}")

    csv_files = sorted(base.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {base}")

    leakage_safe = _split_mode(config) != "legacy_random"

    # Metadata columns to drop from the feature matrix. Timestamp is retained
    # for the leakage_safe split, then dropped from features below.
    meta_cols = {"Timestamp", "timestamp", "Flow ID", "Src IP", "Dst IP", "Src Port"}

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    feature_names = None
    nat_dropped = 0

    for f in csv_files:
        logger.info(f"  Reading {f.name}")
        chunk = pd.read_csv(f, encoding="utf-8", low_memory=False)
        chunk.columns = chunk.columns.str.strip()

        # Identify label column
        label_col = None
        for candidate in ["Label", "label", " Label"]:
            if candidate in chunk.columns:
                label_col = candidate
                break
        if label_col is None:
            raise ValueError(f"No label column in {f.name}")

        y_chunk = chunk[label_col].astype(str).str.strip().values

        # Parse Timestamp BEFORE dropping metadata. dd/mm/YYYY HH:MM:SS (24h).
        # Repeated embedded header rows (e.g. Thursday-01-03) coerce to NaT and
        # are dropped here, replacing the old silent to_numeric path.
        if leakage_safe:
            ts_chunk = pd.to_datetime(
                chunk["Timestamp"].astype(str).str.strip(),
                format="%d/%m/%Y %H:%M:%S", errors="coerce",
            )
            ts_keep = ts_chunk.notna().to_numpy()
            n_nat = int((~ts_keep).sum())
            nat_dropped += n_nat
            if n_nat:
                logger.info(f"    dropped {n_nat} rows with unparseable Timestamp")
            ts_ns = ts_chunk.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        else:
            ts_keep = np.ones(len(chunk), dtype=bool)
            ts_ns = None

        # Drop label + metadata columns
        drop = [c for c in chunk.columns if c == label_col or c in meta_cols]
        chunk.drop(columns=drop, inplace=True)

        for col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        chunk = _downcast_numeric(chunk)

        numeric_cols = chunk.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            vals = chunk[col].values
            inf_mask = ~np.isfinite(vals)
            if inf_mask.any():
                chunk.loc[inf_mask, col] = np.nan

        n_missing = chunk.isna().sum().sum()
        if n_missing > 0:
            chunk.fillna(chunk.median(), inplace=True)

        # Drop rows still NaN (non-numeric remnants) AND rows with bad ts.
        valid_mask = chunk.notna().all(axis=1).to_numpy() & ts_keep
        chunk = chunk.loc[valid_mask]
        y_chunk = y_chunk[valid_mask]

        if feature_names is None:
            feature_names = chunk.columns.tolist()

        X_parts.append(chunk.values.astype(np.float32))
        y_parts.append(y_chunk)
        if leakage_safe:
            ts_parts.append(ts_ns[valid_mask])

        logger.info(f"    Done: {sum(p.shape[0] for p in X_parts)} total rows so far")

    X = np.concatenate(X_parts)
    y_raw = np.concatenate(y_parts)
    logger.info(f"  Combined: {X.shape[0]} rows, {X.shape[1]} features")

    if leakage_safe:
        ts = np.concatenate(ts_parts)
        manifest = {"dataset": dataset_name, "nat_ts_dropped": int(nat_dropped)}
        return _finalize_leakage_safe(
            X, y_raw, ts, None, feature_names, dataset_name, config, manifest
        )

    # ----- legacy_random -----
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    logger.info(f"  Classes ({len(le.classes_)}): {le.classes_[:10]}...")

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=config.val_split,
        random_state=config.random_state, stratify=y_trainval,
    )
    logger.info(f"  Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if config.apply_smote:
        logger.info("  Applying SMOTE (batched per-class)...")
        X_train, y_train = _apply_smote_batched(X_train, y_train, config.random_state)

    return DatasetBundle(
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        label_encoder=le,
        scaler=scaler,
        dataset_name=dataset_name,
        num_classes=len(le.classes_),
        split_info={"split_mode": "legacy_random",
                    "split_sizes": {"train": int(len(X_train)),
                                    "val": int(len(X_val)),
                                    "test": int(len(X_test))}},
    )


# CIC-IIoT-2025: per-device windowed traffic/log aggregate. Each row mixes
# metadata/label columns and list-valued identifier columns (IPs/MACs/ports/
# protocols) that are NOT numeric features. We select only the 71 numeric
# window-aggregate features + the multiclass label ("label2": benign + 7 attack
# families) via usecols so the 3.3 GB file's large string columns are never
# materialised.
CIC_IIOT_2025_LABEL = "label2"

CIC_IIOT_2025_FEATURES = [
    "log_data-ranges_avg", "log_data-ranges_max", "log_data-ranges_min", "log_data-ranges_std_deviation",
    "log_data-types_count", "log_interval-messages", "log_messages_count",
    "network_fragmentation-score", "network_fragmented-packets",
    "network_header-length_avg", "network_header-length_max", "network_header-length_min", "network_header-length_std_deviation",
    "network_interval-packets",
    "network_ip-flags_avg", "network_ip-flags_max", "network_ip-flags_min", "network_ip-flags_std_deviation",
    "network_ip-length_avg", "network_ip-length_max", "network_ip-length_min", "network_ip-length_std_deviation",
    "network_ips_all_count", "network_ips_dst_count", "network_ips_src_count",
    "network_macs_all_count", "network_macs_dst_count", "network_macs_src_count",
    "network_mss_avg", "network_mss_max", "network_mss_min", "network_mss_std_deviation",
    "network_packet-size_avg", "network_packet-size_max", "network_packet-size_min", "network_packet-size_std_deviation",
    "network_packets_all_count", "network_packets_dst_count", "network_packets_src_count",
    "network_payload-length_avg", "network_payload-length_max", "network_payload-length_min", "network_payload-length_std_deviation",
    "network_ports_all_count", "network_ports_dst_count", "network_ports_src_count",
    "network_protocols_all_count", "network_protocols_dst_count", "network_protocols_src_count",
    "network_tcp-flags-ack_count", "network_tcp-flags-fin_count", "network_tcp-flags-psh_count",
    "network_tcp-flags-rst_count", "network_tcp-flags-syn_count", "network_tcp-flags-urg_count",
    "network_tcp-flags_avg", "network_tcp-flags_max", "network_tcp-flags_min", "network_tcp-flags_std_deviation",
    "network_time-delta_avg", "network_time-delta_max", "network_time-delta_min", "network_time-delta_std_deviation",
    "network_ttl_avg", "network_ttl_max", "network_ttl_min", "network_ttl_std_deviation",
    "network_window-size_avg", "network_window-size_max", "network_window-size_min", "network_window-size_std_deviation",
]


def _load_and_preprocess_cic_iiot_2025_streaming(
    config: DataConfig, dataset_name: str, subsample: int | None = None
) -> DatasetBundle:
    """Load + preprocess CIC-IIoT-2025 in a streaming fashion.

    The combined CSV is 3.3 GB, dominated by list-valued identifier columns we
    do not use. We read it in chunks with ``usecols`` restricted to the 71
    numeric window-aggregate features plus the multiclass label, so the large
    string columns are never parsed into memory. Mirrors the CSE-CIC-IDS2018
    streaming loader's clean/split/scale/SMOTE contract.

    Args:
        config: Data configuration.
        dataset_name: Name to stamp on the returned bundle.
        subsample: If set, keep at most this many rows total (stratification is
            approximate — used for smoke tests). None loads the full file.
    """
    path = config.data_root / config.cic_iiot_2025_dir / "combined_dataset.csv"
    logger.info(f"Loading CIC-IIoT-2025 (streaming) from {path}")
    if not path.exists():
        raise FileNotFoundError(f"CIC-IIoT-2025 file not found: {path}")

    leakage_safe = _split_mode(config) != "legacy_random"
    # timestamp_start drives the temporal split; device_mac feeds the identity
    # disjointness audit. Neither is a model feature.
    extra_cols = ["timestamp_start", "device_mac"] if leakage_safe else []
    usecols = CIC_IIOT_2025_FEATURES + [CIC_IIOT_2025_LABEL] + extra_cols

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    dev_parts: list[np.ndarray] = []
    feature_names = CIC_IIOT_2025_FEATURES
    nat_dropped = 0
    total = 0

    for chunk in pd.read_csv(
        path, usecols=usecols, chunksize=200000, low_memory=False
    ):
        y_chunk = chunk[CIC_IIOT_2025_LABEL].astype(str).str.strip().values
        feats = chunk[CIC_IIOT_2025_FEATURES]

        # Coerce to numeric (identifier-free features are already numeric)
        feats = feats.apply(pd.to_numeric, errors="coerce")

        # Replace inf with NaN, then median-impute per chunk
        for col in feats.columns:
            vals = feats[col].values
            inf_mask = ~np.isfinite(vals)
            if inf_mask.any():
                feats.loc[inf_mask, col] = np.nan
        n_missing = feats.isna().sum().sum()
        if n_missing > 0:
            feats = feats.fillna(feats.median())

        if leakage_safe:
            ts_chunk = pd.to_datetime(
                chunk["timestamp_start"], errors="coerce", utc=True
            )
            ts_keep = ts_chunk.notna().to_numpy()
            nat_dropped += int((~ts_keep).sum())
            ts_ns = ts_chunk.astype("int64").to_numpy()  # ns since epoch (UTC)
            dev_chunk = chunk["device_mac"].astype(str).to_numpy()
        else:
            ts_keep = np.ones(len(chunk), dtype=bool)

        # Drop rows still NaN (a column entirely NaN in this chunk) + bad ts
        valid_mask = feats.notna().all(axis=1).to_numpy() & ts_keep
        feats = feats[valid_mask]
        y_chunk = y_chunk[valid_mask]

        X_parts.append(feats.values.astype(np.float32))
        y_parts.append(y_chunk)
        if leakage_safe:
            ts_parts.append(ts_ns[valid_mask])
            dev_parts.append(dev_chunk[valid_mask])
        total += len(feats)
        logger.info(f"    ...{total} rows so far")
        if subsample is not None and total >= subsample:
            break

    X = np.concatenate(X_parts)
    y_raw = np.concatenate(y_parts)
    ts = np.concatenate(ts_parts) if leakage_safe else None
    dev = np.concatenate(dev_parts) if leakage_safe else None

    if subsample is not None and len(X) > subsample:
        if leakage_safe:
            # Timestamp-stratified head per class (representative, not random).
            keep_idx = []
            per_class = max(1, subsample // len(np.unique(y_raw)))
            for c in np.unique(y_raw):
                ci = np.where(y_raw == c)[0]
                ci = ci[np.argsort(ts[ci], kind="stable")][:per_class]
                keep_idx.append(ci)
            keep = np.sort(np.concatenate(keep_idx))
            X, y_raw, ts, dev = X[keep], y_raw[keep], ts[keep], dev[keep]
        else:
            rng = np.random.default_rng(config.random_state)
            keep = rng.choice(len(X), size=subsample, replace=False)
            X, y_raw = X[keep], y_raw[keep]

    logger.info(f"  Combined: {X.shape[0]} rows, {X.shape[1]} features")

    if leakage_safe:
        # Composite identity key: device_mac | timestamp_start(ns).
        aux = np.char.add(np.char.add(dev.astype(str), "|"), ts.astype(str))
        manifest = {"dataset": dataset_name, "nat_ts_dropped": int(nat_dropped)}
        return _finalize_leakage_safe(
            X, y_raw, ts, None, feature_names, dataset_name, config, manifest,
            aux_keys=aux, aux_key_name="device_ts",
        )

    # ----- legacy_random -----
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    logger.info(f"  Classes ({len(le.classes_)}): {le.classes_.tolist()}")

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=config.val_split,
        random_state=config.random_state, stratify=y_trainval,
    )
    logger.info(f"  Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if config.apply_smote:
        logger.info("  Applying SMOTE (batched per-class)...")
        X_train, y_train = _apply_smote_batched(X_train, y_train, config.random_state)

    return DatasetBundle(
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        label_encoder=le,
        scaler=scaler,
        dataset_name=dataset_name,
        num_classes=len(le.classes_),
        split_info={"split_mode": "legacy_random",
                    "split_sizes": {"train": int(len(X_train)),
                                    "val": int(len(X_val)),
                                    "test": int(len(X_test))}},
    )


def _preprocess_nsl_kdd(
    df_train: pd.DataFrame, df_test: pd.DataFrame, config: DataConfig
) -> DatasetBundle:
    """Preprocess NSL-KDD: one-hot encode categoricals, scale, SMOTE."""
    # One-hot encode categorical features
    df_train = pd.get_dummies(df_train, columns=NSL_KDD_CATEGORICAL)
    df_test = pd.get_dummies(df_test, columns=NSL_KDD_CATEGORICAL)

    # Align columns (test might have categories not in train and vice versa)
    train_cols = set(df_train.columns) - {"label"}
    test_cols = set(df_test.columns) - {"label"}
    all_cols = sorted(train_cols | test_cols)

    for col in all_cols:
        if col not in df_train.columns:
            df_train[col] = 0
        if col not in df_test.columns:
            df_test[col] = 0

    feature_names = [c for c in all_cols if c != "label"]

    X_train = df_train[feature_names].values.astype(np.float32)
    X_test = df_test[feature_names].values.astype(np.float32)
    y_train_raw = df_train["label"].values
    y_test_raw = df_test["label"].values

    # Map 39 attack types to 5 classes (Normal, DoS, Probe, R2L, U2R)
    def _map_to_category(labels):
        mapped = []
        for lbl in labels:
            lbl_str = str(lbl).strip().lower()
            cat = NSL_KDD_ATTACK_CATEGORY.get(lbl_str)
            if cat is None:
                logger.warning(f"  Unknown NSL-KDD label '{lbl}', mapping to 'Normal'")
                cat = "Normal"
            mapped.append(cat)
        return np.array(mapped)

    y_train_raw = _map_to_category(y_train_raw)
    y_test_raw = _map_to_category(y_test_raw)
    logger.info(f"  Mapped to 5-class: {dict(zip(*np.unique(y_train_raw, return_counts=True)))}")
    logger.info(f"  Test distribution: {dict(zip(*np.unique(y_test_raw, return_counts=True)))}")

    # Encode labels
    le = LabelEncoder()
    le.fit(np.concatenate([y_train_raw, y_test_raw]))
    y_train = le.transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    # Split off validation set from training data (avoid test set leakage)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=config.val_split,
        random_state=config.random_state, stratify=y_train,
    )
    logger.info(f"  Train/Val split: {X_train.shape[0]} train, {X_val.shape[0]} val")

    # Scale features (fit on train only)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if config.apply_smote:
        logger.info("  Applying SMOTE (batched per-class)...")
        X_train, y_train = _apply_smote_batched(X_train, y_train, config.random_state)

    return DatasetBundle(
        X_train=X_train.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        label_encoder=le,
        scaler=scaler,
        dataset_name="nsl-kdd",
        num_classes=len(le.classes_),
    )


# Metadata columns that are never features (both CIC-2017 TrafficLabelling and
# CSE/CICFlowMeter naming variants). "Destination Port"/"Dst Port"/"Protocol"
# are kept as features on purpose.
_FLOW_META_COLS = [
    "Timestamp", "timestamp", "Flow ID",
    "Src IP", "Dst IP", "Src Port",
    "Source IP", "Destination IP", "Source Port",
]


def _preprocess_flow_dataset(
    df: pd.DataFrame, dataset_name: str, config: DataConfig,
    ts: np.ndarray | None = None, flow_ids: np.ndarray | None = None,
    diag: dict | None = None,
) -> DatasetBundle:
    """Generic preprocessing for CICFlowMeter-style datasets.

    ``ts`` (int64 ns) and ``flow_ids`` are aligned row-for-row with ``df`` and
    used only by the leakage_safe path.
    """
    diag = diag or {}
    # Identify label column
    label_col = None
    for candidate in ["Label", "label", " Label"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(f"Could not find label column in {dataset_name}. Columns: {df.columns.tolist()}")

    drop_cols = [label_col] + [c for c in _FLOW_META_COLS if c in df.columns]
    y_raw = df[label_col].astype(str).str.strip()
    X_df = df.drop(columns=drop_cols)

    # Coerce all feature columns to numeric
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = _downcast_numeric(X_df)

    use_legacy = _split_mode(config) == "legacy_random" or diag.get("unsw_fallback", False)
    if use_legacy:
        # ----- historical behaviour (verbatim; also the disclosed UNSW
        # deduped-random fallback when the feature-join gate fails) -----
        X_df["__label__"] = y_raw.values
        X_df = _clean_dataframe(X_df)
        y_raw_c = X_df["__label__"].values
        X_df = X_df.drop(columns=["__label__"])
        feature_names = X_df.columns.tolist()
        X = X_df.values.astype(np.float32)

        le = LabelEncoder()
        y = le.fit_transform(y_raw_c)
        logger.info(f"  Classes ({len(le.classes_)}): {le.classes_[:10]}...")

        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=config.val_split,
            random_state=config.random_state, stratify=y_trainval,
        )
        logger.info(f"  Train/Val/Test split: {len(X_train)}/{len(X_val)}/{len(X_test)}")

        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        if config.apply_smote:
            logger.info("  Applying SMOTE (batched per-class)...")
            X_train, y_train = _apply_smote_batched(X_train, y_train, config.random_state)

        return DatasetBundle(
            X_train=X_train.astype(np.float32),
            X_val=X_val.astype(np.float32),
            X_test=X_test.astype(np.float32),
            y_train=y_train, y_val=y_val, y_test=y_test,
            feature_names=feature_names, label_encoder=le, scaler=scaler,
            dataset_name=dataset_name, num_classes=len(le.classes_),
            split_info={
                "split_mode": ("legacy_random_unsw_fallback"
                               if diag.get("unsw_fallback") else "legacy_random"),
                **{k: v for k, v in diag.items()},
                "split_sizes": {"train": int(len(X_train)),
                                "val": int(len(X_val)),
                                "test": int(len(X_test))},
            },
        )

    # ----- leakage_safe path -----
    # Impute inf/NaN by column median (keeping row order & ts/flow_id alignment;
    # exact-duplicate removal is deferred to the ts-aware dedup in _finalize).
    for col in X_df.columns:
        vals = X_df[col].to_numpy()
        m = ~np.isfinite(vals)
        if m.any():
            X_df.loc[m, col] = np.nan
    n_missing = int(X_df.isna().sum().sum())
    if n_missing > 0:
        logger.info(f"  Median-imputing {n_missing} missing numeric values")
        X_df = X_df.fillna(X_df.median())
    valid = X_df.notna().all(axis=1).to_numpy()
    n_dropped = int((~valid).sum())
    if n_dropped:
        logger.info(f"  Dropped {n_dropped} rows with unimputable NaN")

    feature_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=np.float32)[valid]
    y_arr = y_raw.to_numpy()[valid]
    ts_v = ts[valid] if ts is not None else None
    fid_v = flow_ids[valid] if flow_ids is not None else None

    if ts_v is None:
        raise ValueError(
            f"{dataset_name}: leakage_safe split requires timestamps but none "
            f"were recovered (diag={diag})"
        )

    manifest = {"dataset": dataset_name}
    manifest.update(diag)
    manifest["nan_rows_dropped"] = n_dropped
    return _finalize_leakage_safe(
        X, y_arr, ts_v, fid_v, feature_names, dataset_name, config, manifest
    )


def load_dataset(name: str, config: DataConfig) -> DatasetBundle:
    """Load and preprocess a single dataset by name."""
    logger.info(f"=== Loading dataset: {name} ===")

    if name == "nsl-kdd":
        # Official cross-distribution split — unchanged. Measure the (expected
        # ~0) exact-duplicate overlap between KDDTrain+ and KDDTest+ for the
        # manifest.
        df_train, df_test = _load_nsl_kdd(config)
        overlap = int(pd.merge(
            df_train.drop_duplicates(), df_test.drop_duplicates(), how="inner"
        ).shape[0])
        df_train = _clean_dataframe(df_train)
        df_test = _clean_dataframe(df_test)
        bundle = _preprocess_nsl_kdd(df_train, df_test, config)
        bundle.split_info = {
            "dataset": name, "split_mode": "official_cross_distribution",
            "train_test_exact_overlap": overlap,
            "split_sizes": {"train": int(len(bundle.X_train)),
                            "val": int(len(bundle.X_val)),
                            "test": int(len(bundle.X_test))},
        }

    elif name == "cic-ids-2017":
        df, ts, flow_ids, diag = _load_cic_ids_2017(config)
        bundle = _preprocess_flow_dataset(df, name, config, ts, flow_ids, diag)

    elif name == "unsw-nb15":
        df, ts, flow_ids, diag = _load_unsw_nb15(config)
        bundle = _preprocess_flow_dataset(df, name, config, ts, flow_ids, diag)

    elif name == "cse-cic-ids2018":
        bundle = _load_and_preprocess_cse_cic_ids2018_streaming(config, name)

    elif name == "cic-iiot-2025":
        bundle = _load_and_preprocess_cic_iiot_2025_streaming(config, name)

    else:
        raise ValueError(f"Unknown dataset: {name}")

    # Merge-safe split manifest (append-only; never clobbers other datasets).
    manifest_path = getattr(config, "manifest_path", None)
    if manifest_path is not None and bundle.split_info:
        _write_split_manifest(Path(manifest_path), name, bundle.split_info)

    logger.info(
        f"  Train: {bundle.X_train.shape}, Test: {bundle.X_test.shape}, "
        f"Classes: {bundle.num_classes}"
    )
    return bundle
