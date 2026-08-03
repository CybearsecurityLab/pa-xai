"""Unified metric-table generator + mechanical prereg honesty gate (spec §2.7, §3.3).

Rows = methods (+ the real-data calibration row); columns = {query validity, reference
validity, impossible mass, top-10 impossible, exact-zero guarantee, locality, RRA@15,
faithfulness, latency}.  Cells that don't apply print ``n/a`` with the reason (the
applicability matrix), never blank.  ``diff_prereg`` maps measured rates onto the frozen
prediction bands and flags reversals — printed as findings, never used to drop a cell.
"""

from __future__ import annotations

import json
from pathlib import Path

from bench_config import RESULTS
from prereg import PREREG

# (header, record-key).  guarantee/locality are pulled straight off the record.
COLUMNS = [
    ("query-val", "query_validity_full"),
    ("ref-val", "reference_validity_full"),
    ("imp-mass", "impossible_mass"),
    ("top10", "top10_impossible"),
    ("exact-0", "_guarantee"),
    ("locality", "_locality"),
    ("RRA@15", "rra15"),
    ("faith", "faithfulness_corr"),
    ("latency", "latency"),
]


def _fmt(cell) -> str:
    if cell is None:
        return "-"
    if isinstance(cell, str):
        return cell
    if not isinstance(cell, dict):
        return str(cell)
    if cell.get("na"):
        ctx = cell.get("context_value")
        tag = f"n/a[{ctx:.3f}]" if isinstance(ctx, (int, float)) else "n/a"
        return tag
    v = cell.get("value")
    if isinstance(v, dict):  # latency
        if "distill_s" in v:
            return f"{v['distill_s']:.0f}s+{v['per_sample_ms']:.2f}ms"
        pm = v.get("per_sample_ms")
        return f"{pm:.2f}ms" if pm == pm else "nan"
    if isinstance(v, (int, float)):
        return f"{v:.3f}"
    return str(v)


def _cell(rec, key):
    if key == "_guarantee":
        return rec.get("guarantee", "?")
    if key == "_locality":
        return {"per-flow": "flow", "global-surrogate": "global"}.get(rec.get("locality"), rec.get("locality"))
    return rec.get(key)


def render(records: list[dict], calibration: dict | None = None) -> str:
    headers = ["method", "model"] + [h for h, _ in COLUMNS]
    widths = [max(len(h), 11) for h in headers]
    rows = []
    for rec in records:
        cells = [rec["method"], rec.get("model", "")]
        for _h, key in COLUMNS:
            cells.append(_fmt(_cell(rec, key)))
        rows.append(cells)
    if calibration is not None:
        cal = ["real-data", calibration.get("dataset", "")]
        for _h, key in COLUMNS:
            if key == "query_validity_full":
                cal.append(f"{calibration['full']:.3f}")
            elif key == "ref_validity_full" or key == "reference_validity_full":
                cal.append(f"{calibration['full']:.3f}")
            else:
                cal.append("--")
        rows.append(cal)
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(str(c)))
    def line(cells):
        return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))
    out = [line(headers), "  ".join("-" * w for w in widths)]
    out += [line(r) for r in rows]
    out.append("")
    out.append("n/a = metric does not apply (reason in benchmark_metrics.json); "
               "n/a[x] = printed for context only (path-count/difference semantics).")
    out.append("exact-0 guarantee: proof (PA) | empirical (zero-baseline gradient) | none.")
    return "\n".join(out)


def _band_of(value: float, bands: dict) -> str:
    for name, (lo, hi) in bands.items():
        if lo <= value < hi:
            return name
    return "HIGH"


# Which record cells the gate checks, and the band ladder each uses (B4: mass has its OWN
# ladder — an impossible-MASS value must never be scored on the validity-rate bands).
_BAND_KEYS = {
    "query_validity_full": "_bands",
    "reference_validity": "_bands",
    "impossible_mass": "_mass_bands",
}

# The prereg token key can differ from the key the table/records store a cell under.
# reference validity is predicted per-method under "reference_validity" (prereg.py) but the
# record cell is rendered under "reference_validity_full" (COLUMNS) — map the prereg token to
# the record cell so the DeepAID headline cell actually reaches the gate (R2 fix).
_REC_CELL_KEY = {
    "reference_validity": "reference_validity_full",
}


def diff_prereg(records: list[dict], calibration: dict | None = None) -> dict:
    """Map measured cells onto their band ladder and flag reversals / ceiling-misses.

    B4 gate fixes:
      * impossible_mass uses ``_mass_bands`` (not the validity-rate ``_bands``) — no false
        reversal from "HIGH mass (>0.15)" landing in the validity "HIGH (>0.9)" band.
      * a CEILING/TIE prediction (TRUSTEE) is checkable: measured within ``_ceiling_eps`` of
        the real-data ceiling is a credited tie; measured BELOW it is a flagged finding, so a
        bandless "TIE" can no longer escape the gate silently.
    """
    ceiling = calibration.get("full") if calibration else None
    eps = PREREG.get("_ceiling_eps", 0.02)
    diffs = []
    for rec in records:
        pred = PREREG["methods"].get(rec["method"])
        if not pred:
            continue
        for rkey, bands_name in _BAND_KEYS.items():
            cell = rec.get(_REC_CELL_KEY.get(rkey, rkey))
            if not isinstance(cell, dict) or cell.get("na") or cell.get("value") is None:
                continue
            val = cell["value"]
            if not isinstance(val, (int, float)):
                continue
            val = float(val)
            predicted = pred.get(rkey, "")
            bands = PREREG[bands_name]
            measured_band = _band_of(val, bands)

            # Ceiling-relative predictions (validity ties) — checkable, no LOW/MID/HIGH token.
            if rkey == "query_validity_full" and ("ceiling" in predicted.lower()
                                                  or "CEILING" in predicted or "TIE" in predicted):
                if ceiling is None:
                    pred_band, reversed_flag = "CEILING?", False
                else:
                    tie = val >= ceiling - eps
                    pred_band = "CEILING"
                    measured_band = "TIE" if tie else "BELOW-CEILING"
                    reversed_flag = not tie
                diffs.append({
                    "method": rec["method"], "model": rec.get("model"), "metric": rkey,
                    "predicted": predicted, "measured_value": val,
                    "measured_band": measured_band, "predicted_band": pred_band,
                    "ceiling": ceiling, "reversed": bool(reversed_flag),
                })
                continue

            pred_band = next((b for b in ("HIGH", "MID", "LOW") if b in predicted), None)
            reversed_flag = pred_band is not None and pred_band != measured_band
            diffs.append({
                "method": rec["method"], "model": rec.get("model"), "metric": rkey,
                "predicted": predicted, "measured_value": val,
                "measured_band": measured_band, "predicted_band": pred_band,
                "reversed": bool(reversed_flag),
            })
    return {"note": "A reversal is a RESULT (§3.3), printed, never a reason to drop a cell.",
            "diffs": diffs}


def _record_key(rec: dict) -> tuple:
    return (rec.get("dataset"), rec.get("model"), rec.get("method"))


def merge_records(existing: list[dict], new: list[dict]) -> list[dict]:
    """APPEND-safe merge (memory rule): keep every prior (dataset, model, method) record; a
    re-run of the same key UPDATES it in place; new keys are appended.  A phased campaign
    never clobbers earlier records by overwriting the whole file."""
    by_key = {_record_key(r): r for r in existing}
    order = [_record_key(r) for r in existing]
    for r in new:
        k = _record_key(r)
        if k not in by_key:
            order.append(k)
        by_key[k] = r
    return [by_key[k] for k in order]


def write_outputs(records, calibration=None, out_dir: Path | None = None,
                  append: bool = True) -> dict:
    out_dir = out_dir or RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "benchmark_metrics.json"
    if append and metrics_path.exists():
        try:
            prior = json.loads(metrics_path.read_text())
        except (json.JSONDecodeError, ValueError):
            prior = []
        merged = merge_records(prior if isinstance(prior, list) else [], records)
    else:
        merged = records
    metrics_path.write_text(json.dumps(merged, indent=2, default=str))
    diff = diff_prereg(merged, calibration=calibration)
    (out_dir / "prereg_vs_measured.json").write_text(json.dumps(diff, indent=2))
    table = render(merged, calibration)
    (out_dir / "benchmark_table.txt").write_text(table)
    return {"table": table, "diff": diff, "records": merged}
