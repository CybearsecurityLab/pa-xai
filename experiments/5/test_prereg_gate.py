"""R2 prereg-gate regression test (P0.7).

Verifies the mechanical reversal gate now covers the DeepAID ``reference_validity``
headline cell: with ``reference_validity`` added to ``_BAND_KEYS`` (and the record-cell
alias to ``reference_validity_full``), a measured 0.000 reference validity for DeepAID is
mapped onto the validity band ladder and surfaced in the gate output — previously this cell
escaped the gate entirely.

Run from ``experiments/5``:  ``uv run --no-sync python -m pytest test_prereg_gate.py -q``
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from assemble_table import _BAND_KEYS, _REC_CELL_KEY, diff_prereg  # noqa: E402


def _deepaid_record(ref_val: float) -> dict:
    # Records store reference validity under 'reference_validity_full' (COLUMNS), while the
    # prereg predicts it under 'reference_validity' — the alias must bridge the two.
    return {
        "method": "DeepAID",
        "model": "dnn",
        "dataset": "cse-cic-ids2018",
        "reference_validity_full": {"value": ref_val},
    }


def test_reference_validity_in_band_keys():
    assert _BAND_KEYS.get("reference_validity") == "_bands"
    assert _REC_CELL_KEY["reference_validity"] == "reference_validity_full"


def test_deepaid_reference_validity_reaches_gate():
    """Measured 0.000 -> mapped to the LOW validity band and present in the diff."""
    out = diff_prereg([_deepaid_record(0.0)])
    ref_diffs = [d for d in out["diffs"]
                 if d["method"] == "DeepAID" and d["metric"] == "reference_validity"]
    assert len(ref_diffs) == 1, "DeepAID reference_validity cell did not reach the gate"
    d = ref_diffs[0]
    assert d["measured_value"] == 0.0
    assert d["measured_band"] == "LOW"


def test_band_ladder_flags_reversal_when_predicted_high():
    """The validity ladder itself flags a HIGH-predicted cell measured LOW as reversed.

    (Uses query_validity_full, whose prereg tokens carry HIGH/MID/LOW, to prove the ladder
    wiring; DeepAID's reference_validity prediction text carries no band token, so its
    auto-reversal requires a disclosed prediction-text amendment — see report.)
    """
    rec = {"method": "std-LIME", "model": "dnn",
           "query_validity_full": {"value": 0.95}}  # predicted LOW -> measured HIGH
    out = diff_prereg([rec])
    qv = [x for x in out["diffs"] if x["metric"] == "query_validity_full"]
    assert qv and qv[0]["measured_band"] == "HIGH" and qv[0]["predicted_band"] == "LOW"
    assert qv[0]["reversed"] is True


if __name__ == "__main__":
    test_reference_validity_in_band_keys()
    test_deepaid_reference_validity_reaches_gate()
    test_band_ladder_flags_reversal_when_predicted_high()
    print("OK: prereg gate reference_validity wiring verified")
