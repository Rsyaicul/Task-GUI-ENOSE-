"""Unit tests untuk spectral_analysis (Phase W1)."""
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp_sig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import spectral_analysis as SA


def test_dft_manual_vs_numpy_and_idft_reconstruction():
    rng = np.random.default_rng(123)
    x = rng.normal(size=64)
    X_man = SA.dft_manual(x)
    X_np = np.fft.fft(x)
    assert np.allclose(X_man, X_np, atol=1e-10)

    x_rec = SA.idft_manual(X_man)
    assert np.allclose(x_rec.real, x, atol=1e-10)
    assert np.allclose(x_rec.imag, 0.0, atol=1e-10)


def test_fft_radix2_vs_numpy():
    rng = np.random.default_rng(9)
    x = rng.normal(size=128)
    assert np.allclose(SA.fft_radix2(x), np.fft.fft(x), atol=1e-10)


def test_parseval_theorem():
    rng = np.random.default_rng(5)
    x = rng.normal(size=200)
    p = SA.parseval_check(x)
    assert p["rel_diff"] < 1e-12


def test_known_5hz_sine_amplitude_dc_and_nyquist():
    # Sinus 5 Hz amplitudo 2, fs = 100 Hz, durasi 2 s -> N = 200, df = 0.5 Hz (koheren di bin k=10)
    fs = 100.0
    T = 2.0
    N = int(fs * T)
    t = np.arange(N) / fs
    x = 1.5 + 2.0 * np.sin(2 * np.pi * 5.0 * t) + 0.8 * np.cos(2 * np.pi * 50.0 * t)
    sp = SA.amplitude_spectrum(x, fs=fs, window="rectangular", detrend=None)
    assert np.isclose(sp["df_resolution_hz"], 0.5)
    assert np.isclose(sp["amplitude"][0], 1.5, atol=1e-10)       # DC tidak digandakan
    k5 = int(np.argmin(np.abs(sp["freq_hz"] - 5.0)))
    assert np.isclose(sp["amplitude"][k5], 2.0, atol=1e-10)      # bin interior dikali 2
    assert np.isclose(sp["amplitude"][-1], 0.8, atol=1e-10)      # Nyquist tidak digandakan


def test_welch_psd_matches_scipy():
    rng = np.random.default_rng(11)
    x = rng.normal(size=1024)
    mine = SA.welch_psd(x, fs=1.0, nperseg=256, overlap=0.5, window="hann", detrend="constant")
    f_sp, p_sp = sp_sig.welch(x, fs=1.0, window="hann", nperseg=256, noverlap=128, detrend="constant")
    assert np.allclose(mine["freq_hz"], f_sp)
    assert np.allclose(mine["psd"], p_sp, rtol=1e-10, atol=1e-12)
