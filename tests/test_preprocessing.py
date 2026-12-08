"""Unit tests untuk preprocessing (Phase W2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import preprocessing as PP


def test_timestamp_audit_uniform_and_nonuniform():
    u = PP.check_timestamps(np.arange(0, 100, 1.0))
    assert u["uniform"] and u["n_gap"] == 0 and u["n_dup"] == 0 and u["n_backward"] == 0

    t_bad = np.array([0.0, 1.0, 1.0, 5.0, 3.0])
    b = PP.check_timestamps(t_bad)
    assert not b["uniform"]
    assert b["n_dup"] == 1
    assert b["n_gap"] == 1
    assert b["n_backward"] == 1


def test_nan_inf_and_saturation_distinction():
    x = np.array([10.0, 11.0, -5000.0, 13.0, -5.0, -10.0])
    # -5000 terdeteksi sebagai kode gangguan; nilai negatif sah (-5, -10) TIDAK ditandai
    m = PP.code_mask(x)
    assert m.tolist() == [False, False, True, False, False, False]

    # Dropout singkat (len 1 <= max_gap 10) diperbaiki; saturasi panjang (> 10) tetap NaN
    y = np.ones(50) * 100.0
    y[5] = -5000.0
    y[20:35] = -5000.0
    bad = PP.code_mask(y) | (~np.isfinite(y))
    cls = PP.classify_invalid_runs(bad, long_run_min=10)
    assert cls["short_runs"] == [(5, 1)]
    assert cls["long_runs"] == [(20, 15)]

    xc, rep, rem = PP.interpolate_invalid(y, bad, max_gap=10)
    assert 5 in rep
    assert np.isfinite(xc[5]) and np.isclose(xc[5], 100.0)
    assert np.all(np.isnan(xc[20:35]))
    assert np.all(rem[20:35])


def test_baseline_zero_and_constant_channel():
    x = np.zeros(100)
    r = PP.baseline_correct(x, (10, 20), method="relative")
    assert not r["valid"]
    assert np.all(np.isnan(r["y"]))

    rz = PP.baseline_correct(x, (10, 20), method="zscore")
    assert not rz["valid"]
    assert np.all(np.isnan(rz["y"]))


def test_short_recording_segmentation():
    seg = PP.segments_from_config(50)
    assert seg.exposure[1] == 50
    assert len(seg.warnings) > 0


def test_clean_signal_stage_raw_to_cleaned_audit():
    x = np.linspace(100.0, 120.0, 60)
    x[10] = -5000.0
    x[11] = np.nan
    x[30] = 450.0  # impulse spike
    out = PP.clean_signal_stage(
        x,
        invalid_policy="interpolate_short",
        despike_method="hampel",
        despike_window=7,
        despike_k=4.0,
        baseline_method="none",
        linear_detrend=False,
        handle_saturation_code=True,
    )
    rep = out["report"]
    assert rep["n_invalid_repaired"] == 2
    assert rep["n_spikes_removed"] >= 1
    assert 30 in rep["spike_indices"]
    assert np.all(np.isfinite(out["cleaned"]))
    assert abs(out["cleaned"][30] - 110.0) < 3.0
    assert abs(out["raw"][10] - (-5000.0)) < 1e-6
