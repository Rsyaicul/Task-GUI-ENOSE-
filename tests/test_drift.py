"""Unit tests untuk silhouette_analysis, drift_compensation, dan anti-leakage (Phase W1 & W3)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import classification as CLF
import drift_compensation as DC
import silhouette_analysis as SIL


def test_silhouette_manual_matches_sklearn():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0.0, 0.5, (15, 4)), rng.normal(3.0, 0.5, (15, 4))])
    labels = np.array([1] * 15 + [2] * 15)
    s_man = SIL.silhouette_samples_manual(X, labels)
    s_sk = silhouette_samples(X, labels)
    assert np.allclose(s_man, s_sk, atol=1e-12)
    assert np.isclose(SIL.silhouette_score_manual(X, labels), silhouette_score(X, labels), atol=1e-12)


def test_synthetic_drift_compensation_known_scaling():
    # Batch 2 fitur dikali 0.5 dibanding Batch 1; ratio compensation harus mengembalikan faktor ~2.0
    rows = []
    for b, scale in [(1, 1.0), (2, 0.5)]:
        for chem, lbl, base in [("ref", 1, 10.0), ("gasA", 2, 20.0), ("gasB", 3, 40.0)]:
            for rep in range(1, 6):
                rows.append({
                    "recording_id": f"b{b}_{chem}_{rep}",
                    "batch": b, "chemical_key": chem, "chemical": chem,
                    "label": lbl, "concentration": 50, "repetition": rep,
                    "duplicate_group": "",
                    "G01__mean_response": base * scale,
                    "G02__mean_response": (base * 2.0) * scale,
                })
    df = pd.DataFrame(rows)
    sp = DC.split_target_honest(df, calibration_reps=[1, 2])
    assert set(sp["target_cal"]["recording_id"]).isdisjoint(set(sp["target_eval"]["recording_id"]))

    mod = DC.fit_compensation(sp["source"], sp["target_cal"], "ref", method="ratio",
                              feature_cols=["G01__mean_response", "G02__mean_response"])
    comp = DC.apply_compensation(sp["target_eval"], mod)
    # Nilai batch 2 setelah kompensasi harus kembali sama dengan batch 1 (20.0 & 40.0)
    gasA = comp[comp["chemical_key"] == "gasA"]
    assert np.allclose(gasA["G01__mean_response"], 20.0, atol=1e-10)
    assert np.allclose(gasA["G02__mean_response"], 40.0, atol=1e-10)


def test_leakage_prevention_duplicate_groups_never_cross_splits():
    # Jika rep 1 & rep 4 adalah duplikat identik, split_target_honest harus menaruh keduanya di split yang sama
    rows = []
    for rep in range(1, 6):
        rows.append({
            "recording_id": f"b2_g1_{rep}", "batch": 2, "chemical_key": "g1", "chemical": "g1",
            "label": 1, "concentration": 50, "repetition": rep,
            "duplicate_group": "DUP-001" if rep in (1, 4) else "",
            "G01__mean_response": float(rep),
        })
    df = pd.DataFrame(rows)
    sp = DC.split_target_honest(df, calibration_reps=[1, 2])
    cal_ids = set(sp["target_cal"]["recording_id"])
    eval_ids = set(sp["target_eval"]["recording_id"])
    assert "b2_g1_1" in cal_ids and "b2_g1_4" in cal_ids
    assert cal_ids.isdisjoint(eval_ids)

    # Within-batch CV juga tidak boleh memisahkan grup duplikat
    df1 = df.copy()
    df1["batch"] = 1
    df1["label"] = [1, 1, 2, 1, 2]
    df1["G02__mean_response"] = [1.0, 1.2, 5.0, 1.0, 5.2]
    res = CLF.within_batch_cv(df1, batch=1, model_name="knn", k=1, n_splits=2)
    assert res["n_eval"] == 5
