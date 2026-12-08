"""Unit tests untuk feature_extraction dan pca_analysis (Phase W1 & W3)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import feature_extraction as FE
import pca_analysis as PCA_MOD
import preprocessing as PP


def test_channel_features_known_step():
    # Sinyal langkah sederhana: baseline 0..60 = 0, exposure 60..160 = +10
    s = np.zeros(200)
    s[60:160] = 10.0
    seg = PP.Segments((0, 0), (0, 60), (60, 160), (160, 200), "synthetic")
    feats = FE.channel_features(s, seg, Ts=1.0, steady_tail=40, feature_list=FE.TIME_FEATURES)
    assert np.isclose(feats["mean_response"], 10.0)
    assert np.isclose(feats["max_response"], 10.0)
    assert np.isclose(feats["steady_state"], 10.0)
    assert np.isclose(feats["auc"], 990.0)  # np.trapezoid pada 100 titik nilai 10 -> 99*10
    assert np.isclose(feats["rms"], 10.0)


def test_feature_columns_exclude_metadata():
    df = pd.DataFrame({
        "recording_id": ["r1", "r2"], "batch": [1, 2], "label": [1, 2],
        "G01__mean_response": [1.0, 2.0], "G01__auc": [10.0, 20.0],
    })
    cols = FE.feature_columns(df)
    assert cols == ["G01__mean_response", "G01__auc"]


def test_predictive_pca_no_test_leakage():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(0.0, 1.0, size=(30, 5))
    X_te = rng.normal(100.0, 10.0, size=(10, 5))
    Z_tr, Z_te, _, scaler = PCA_MOD.fit_predictive_pca(X_tr, X_te, n_components=2, scale=True)
    # Scaler hanya di-fit pada X_tr (mean dekat 0, bukan ~25)
    assert np.all(np.abs(scaler.mean_) < 1.0)
    assert Z_tr.shape == (30, 2) and Z_te.shape == (10, 2)
