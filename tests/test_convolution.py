"""Unit tests untuk signal_operations dan convolution (Phase W1)."""
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp_sig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import convolution as CV
import signal_operations as SO


def test_basic_signal_operations_exact():
    x = [1, 2, 3]
    z = [3, 1, -1]
    assert np.allclose(SO.add(x, z), [4, 3, 2])
    assert np.allclose(SO.subtract(x, z), [-2, 1, 4])
    assert np.allclose(SO.multiply(x, z), [3, 2, -3])
    assert np.allclose(SO.weighted(x, z, 2.0, -1.0), [-1, 3, 7])
    assert np.allclose(SO.temporal_difference(x, pad="none"), [1, 1])


def test_convolution_manual_exact_and_vs_numpy_scipy():
    x = [1, 2, 3]
    h = [1, -1, 2]
    expected_full = [1, 1, 3, 1, 6]
    assert np.allclose(CV.convolve_shift_add(x, h, "full"), expected_full)
    assert np.allclose(CV.convolve_nested(x, h, "full"), expected_full)
    assert np.allclose(CV.convolve_fft(x, h, "full"), expected_full)

    rng = np.random.default_rng(42)
    xr = rng.normal(size=53)
    hr = rng.normal(size=11)
    for mode in ("full", "same", "valid"):
        y_sa = CV.convolve_shift_add(xr, hr, mode)
        y_ne = CV.convolve_nested(xr, hr, mode)
        y_ff = CV.convolve_fft(xr, hr, mode)
        y_sp = sp_sig.convolve(xr, hr, mode=mode, method="direct")
        assert y_sa.size == CV.output_length(xr.size, hr.size, mode)
        assert np.allclose(y_sa, y_sp, atol=1e-10)
        assert np.allclose(y_ne, y_sp, atol=1e-10)
        assert np.allclose(y_ff, y_sp, atol=1e-10)


def test_impulse_and_delay_and_kernel_norm():
    x = np.array([1.0, 4.0, -2.0, 5.0, 3.0])
    delta = np.array([1.0])
    assert np.allclose(CV.convolve(x, delta, "full"), x)

    delta_d3 = np.array([0.0, 0.0, 0.0, 1.0])
    y_del = CV.convolve(x, delta_d3, "full")
    assert np.allclose(y_del[:3], 0.0)
    assert np.allclose(y_del[3:3 + x.size], x)

    assert np.isclose(CV.moving_average_kernel(11).sum(), 1.0)
    assert np.isclose(CV.gaussian_kernel(3.5).sum(), 1.0)
