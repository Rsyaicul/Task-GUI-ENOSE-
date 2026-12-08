"""Unit tests untuk digital_filters (Phase W1)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as sp_sig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import convolution as CV
import digital_filters as DF


def test_moving_average_constant_signal():
    x = np.full(100, 42.5)
    y = DF.moving_average(x, window=11, boundary="reflect")
    assert np.allclose(y, 42.5)


def test_median_and_hampel_spike_removal():
    x = np.full(60, 10.0)
    x = x + np.linspace(0, 1, 60) * 0.1
    x_sp = x.copy()
    x_sp[25] = 500.0
    ym = DF.median_filter(x_sp, window=5)
    assert abs(ym[25] - x[25]) < 1.0

    # Uji Hampel dengan sinyal bervariasi sedikit (MAD > 0) + 1 spike besar
    rng = np.random.default_rng(7)
    x2 = 20.0 + rng.normal(0, 0.2, size=80)
    x2_sp = x2.copy()
    x2_sp[40] = 200.0
    hr = DF.hampel_filter(x2_sp, window=11, n_sigma=3.0)
    assert 40 in hr.indices
    assert abs(hr.y[40] - 20.0) < 1.0

    # Uji kasus MAD = 0 (konstan) tidak crash / tidak menghasilkan NaN
    x_const = np.full(40, 5.0)
    hc = DF.hampel_filter(x_const, window=9, n_sigma=3.0)
    assert np.all(np.isfinite(hc.y))
    assert hc.n_degenerate > 0


def test_savgol_polynomial_preservation_and_scipy_match():
    t = np.arange(100, dtype=float)
    poly2 = 3.0 * t ** 2 - 2.0 * t + 5.0
    y = DF.savgol_filter(poly2, window=21, polyorder=2, boundary="odd")
    assert np.allclose(y[15:-15], poly2[15:-15], atol=1e-8)

    # Cocokkan koefisien dengan SciPy
    c_mine = CV.savgol_coeffs(11, 3, deriv=0)
    c_scipy = sp_sig.savgol_coeffs(11, 3, deriv=0, use="conv")
    assert np.allclose(c_mine, c_scipy, atol=1e-11)

    c_d1_mine = CV.savgol_coeffs(11, 2, deriv=1, delta=1.0)
    c_d1_scipy = sp_sig.savgol_coeffs(11, 2, deriv=1, delta=1.0, use="conv")
    assert np.allclose(c_d1_mine, c_d1_scipy, atol=1e-11)


def test_fir_and_butterworth_response_and_validation():
    h = DF.fir_lowpass_coeffs(61, 0.05, fs=1.0, window="hamming")
    h_sp = sp_sig.firwin(61, 0.05, fs=1.0, window="hamming")
    assert np.allclose(h, h_sp, atol=1e-12)

    # Butterworth cutoff -3 dB pada fc
    resp = DF.frequency_response("butterworth", {"order": 4, "cutoff_hz": 0.05, "zero_phase": False}, fs=1.0, n_points=1001)
    idx_fc = int(np.argmin(np.abs(resp["freq_hz"] - 0.05)))
    assert np.isclose(resp["magnitude_db"][idx_fc], -3.0103, atol=0.1)

    # Validasi cutoff >= Nyquist ditolak
    with pytest.raises(DF.FilterError):
        DF.butter_sos(4, 0.5, fs=1.0)

    # Filter non-linear tidak memiliki frequency response
    assert DF.frequency_response("median", {"window": 5}) is None
    assert DF.frequency_response("hampel", {"window": 11}) is None
