"""Bit-identity test for the D1 UNSW CICFlowMeter timestamp-join vectorization.

The leakage-safe UNSW loader recovers per-flow Timestamps by an exact
feature-vector join against CICFlowMeter_out.csv, keeping the *earliest* ts per
key. D1 (EFFICIENCY_PASS §D1) replaces the per-row Python loop that built the
``key_to_ts`` dict with a single pandas ``groupby(key)["ts"].min()``.

This test reconstructs BOTH the old loop logic and the new vectorized logic on a
synthetic (k, tvals, valid) set with:
  * duplicate keys with different ts  (min-per-key must be kept)
  * an invalid row carrying a SMALLER ts for a matched key
    (must be ignored -> proves ``valid`` filtering is honored)
  * exact ties
  * a dkey with both matched and unmatched keys
  * multiple chunks (the loader concatenates per-chunk pairs before one groupby)
and asserts array-equality of the ``matched`` mask and ``ts_all`` values plus
dict-equality of the derived diagnostic counts.

CRITICAL: ns timestamps (~1.5e18) exceed 2**53, so any float64 intermediate
would silently lose precision. The vectorized lookup below routes ts values
through int64 only (reindex on the matched-only keys). This test uses such
large values on purpose so a float-coercion regression would fail here.

Run: uv run --no-sync python experiments/commons/test_unsw_join_vectorization.py
"""
import numpy as np
import pandas as pd


def _old_join(chunks, dkey):
    """Verbatim pre-D1 logic: per-row dict insert keeping min ts per key."""
    key_to_ts: dict[int, int] = {}
    for k, tvals, valid in chunks:
        for kk, tv, ok in zip(k, tvals, valid):
            if not ok:
                continue
            old = key_to_ts.get(kk)
            if old is None or tv < old:
                key_to_ts[kk] = int(tv)
    matched = np.array([kk in key_to_ts for kk in dkey])
    ts_all = np.array([key_to_ts[kk] for kk in dkey[matched]], dtype=np.int64)
    diag = {
        "unsw_join_matched": int(matched.sum()),
        "unsw_join_total": int(len(dkey)),
        "unsw_join_match_rate": round(float(matched.mean()), 6),
    }
    return matched, ts_all, diag


def _new_join(chunks, dkey):
    """D1 vectorized logic (mirrors _load_unsw_nb15)."""
    key_parts, ts_parts = [], []
    for k, tvals, valid in chunks:
        if valid.any():
            key_parts.append(k[valid])
            ts_parts.append(tvals[valid])
    if key_parts:
        pair_df = pd.DataFrame(
            {"k": np.concatenate(key_parts), "ts": np.concatenate(ts_parts)}
        )
        min_ts_by_key = pair_df.groupby("k")["ts"].min()
    else:
        min_ts_by_key = pd.Series([], dtype=np.int64, name="ts")
    min_ts_by_key.index = min_ts_by_key.index.astype(np.uint64, copy=False)

    matched = np.isin(dkey, min_ts_by_key.index.to_numpy())
    ts_all = min_ts_by_key.reindex(dkey[matched]).to_numpy(dtype=np.int64)
    diag = {
        "unsw_join_matched": int(matched.sum()),
        "unsw_join_total": int(len(dkey)),
        "unsw_join_match_rate": round(float(matched.mean()), 6),
    }
    return matched, ts_all, diag


def _make_synthetic():
    # uint64 feature-hash keys (as pd.util.hash_pandas_object emits).
    kA = np.uint64(18363580356309091949)
    kB = np.uint64(16643135206751698929)
    kC = np.uint64(18200089973427547679)
    kD = np.uint64(9999999999999999991)   # matched, single occurrence
    kMISS = np.uint64(11111111111111111111)  # only in dkey -> unmatched

    # int64 ns timestamps (> 2**53 -> exercises the float-precision trap).
    base = np.int64(1_500_000_000_000_000_000)
    T = lambda d: np.int64(base + d)

    # chunk 1
    k1 = np.array([kA, kB, kA, kC], dtype=np.uint64)
    t1 = np.array([T(500), T(300), T(200), T(700)], dtype=np.int64)  # kA dup: 200<500
    v1 = np.array([True, True, True, True])
    # chunk 2: kB tie (300==300 -> strict-less keeps first); kC earlier (700->400);
    #          an INVALID row giving kA a smaller ts that must be IGNORED; kD once.
    k2 = np.array([kB, kC, kA, kD], dtype=np.uint64)
    t2 = np.array([T(300), T(400), T(1), T(900)], dtype=np.int64)
    v2 = np.array([True, True, False, True])   # kA@T(1) invalid -> ignored

    chunks = [(k1, t1, v1), (k2, t2, v2)]
    # dkey: matched (kA,kB,kC,kD) in a scrambled order + an unmatched key.
    dkey = np.array([kC, kMISS, kA, kD, kB, kMISS], dtype=np.uint64)
    return chunks, dkey


def test_unsw_join_vectorization_bit_identical():
    chunks, dkey = _make_synthetic()
    m_old, ts_old, d_old = _old_join(chunks, dkey)
    m_new, ts_new, d_new = _new_join(chunks, dkey)

    assert np.array_equal(m_old, m_new), (m_old, m_new)
    assert m_old.dtype == m_new.dtype == np.bool_
    assert np.array_equal(ts_old, ts_new), (ts_old, ts_new)
    assert ts_old.dtype == ts_new.dtype == np.int64
    assert d_old == d_new, (d_old, d_new)

    # Sanity on the expected earliest-ts-per-key result.
    base = np.int64(1_500_000_000_000_000_000)
    expected = {
        # order follows dkey[matched] = [kC, kA, kD, kB]
        0: base + 400,   # kC min(700,400)
        1: base + 200,   # kA min(500,200), invalid T(1) ignored
        2: base + 900,   # kD
        3: base + 300,   # kB tie kept
    }
    assert ts_old.tolist() == [expected[i] for i in range(4)], ts_old.tolist()
    return m_new, ts_new, d_new


if __name__ == "__main__":
    m, ts, d = test_unsw_join_vectorization_bit_identical()
    print("PASS: old and new UNSW join are bit-identical")
    print("  matched      :", m.tolist())
    print("  ts_all (int64):", ts.tolist())
    print("  diag         :", d)
