"""Unit tests untuk mesin kapabilitas, filter ekstensi HP/BP, spektrum V2, & rekomendasi filter."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import data_loader as DL
import dataset_capabilities as CAP
import digital_filters as DF
import filter_recommendation as FREC
import spectral_analysis as SA
import validation as VAL


def test_capability_boundaries_match_scientific_rules():
    res = VAL.verify_capability_boundaries()
    assert res["all_passed"] is True


def test_mathematical_ground_truth_suite():
    res = VAL.verify_mathematical_ground_truth()
    assert res["all_passed"] is True


def test_extended_fir_and_butter_highpass_bandpass():
    fs = 10.0
    t = np.arange(400) / fs
    low = 2.0 * np.sin(2 * np.pi * 0.1 * t)
    mid = 1.5 * np.sin(2 * np.pi * 1.2 * t)
    high = 1.5 * np.sin(2 * np.pi * 3.8 * t)
    x = low + mid + high

    y_hp = DF.butter_highpass(x, order=4, cutoff_hz=0.5, fs=fs, zero_phase=True)
    # Komponen DC/low 0.1 Hz diredam; mid+high tersisa
    assert np.std(y_hp[40:-40]) > 1.0 * np.std(mid)

    y_bp_fir = DF.fir_bandpass(x, numtaps=51, lowcut_hz=0.7, highcut_hz=2.0, fs=fs)
    assert np.corrcoef(y_bp_fir[40:-40], mid[40:-40])[0, 1] > 0.90

    y_bp_but = DF.butter_bandpass(x, order=4, lowcut_hz=0.7, highcut_hz=2.0, fs=fs, zero_phase=True)
    assert np.corrcoef(y_bp_but[40:-40], mid[40:-40])[0, 1] > 0.95

    y_det = DF.detrend_linear(3.0 + 0.5 * t)
    assert np.max(np.abs(y_det)) < 1e-10


def test_capability_guard_blocks_hz_filters_and_fft_on_invalid_axes():
    nh3 = DL.load_dataset("nh3_h2").recordings[0]
    with pytest.raises(DF.FilterError):
        DF.run_filter_checked(nh3, nh3.values[:, 0], "butterworth", {"cutoff_hz": 0.1})
    # Index-domain filter tetap diizinkan
    ok_res = DF.run_filter_checked(nh3, nh3.values[:, 0], "savgol", {"window": 11, "polyorder": 2})
    assert ok_res["y"].size == nh3.n_samples

    fruit = DL.load_dataset("fruit").recordings[0]
    with pytest.raises(ValueError):
        SA.compute_spectrum_v2(fruit.values[:, 0], fruit.spectral_fs, fruit.frequency_unit)


def test_staircase_voltage_spectrum_and_filter_recommendation():
    st = DL.load_dataset("staircase").recordings[0]
    sp = SA.compute_spectrum_v2(st.values[:, 0], st.spectral_fs, st.frequency_unit, window="hann")
    assert sp["frequency_unit"] == "cycles/V"
    assert abs(sp["nyquist"] - 2.5) < 1e-9  # 1 / (2 * 0.2 V) = 2.5 cycles/V

    beef = DL.load_dataset("beef").recordings[0]
    rec_frec = FREC.recommend_filters(beef, channel="MQ135")
    assert rec_frec["recommended_method"] != "raw"
    assert len(rec_frec["candidates"]) >= 4
