"""Konvolusi diskret dari definisi (Materi SPS slide 45-79; Modul Bab 2.1, hal. cetak 6-7).

    y[n] = sum_m x[m] h[n-m],   panjang full = N + M - 1

Implementasi manual (shift-and-add dan nested loop) lalu divalidasi terhadap NumPy/SciPy pada pytest.
Mode ``same`` yang berpusat (indeks awal s = floor((M-1)/2)) BUKAN otomatis filter kausal.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

# ---------------------------------------------------------------------------------------
# Konvolusi manual
# ---------------------------------------------------------------------------------------


def _check(x, h):
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("x dan h harus 1-D")
    if x.size == 0 or h.size == 0:
        raise ValueError("x dan h tidak boleh kosong")
    return x, h


def _crop(y_full: np.ndarray, n: int, m: int, mode: str) -> np.ndarray:
    if mode == "full":
        return y_full
    if mode == "same":
        # Konvensi sama dengan scipy.signal.convolve(mode='same') dan modul Bab 2.1:
        # potong 'full' berpusat, mulai dari s = floor((M-1)/2); panjang = N.
        s = (m - 1) // 2
        return y_full[s:s + n]
    if mode == "valid":
        if n < m:
            raise ValueError("mode 'valid' memerlukan N >= M (panjang sinyal >= panjang kernel)")
        return y_full[m - 1:n]
    raise ValueError("mode harus 'full', 'same', atau 'valid'")


def convolve_shift_add(x, h, mode: str = "full") -> np.ndarray:
    """Shift-and-add (sisi masukan): tiap h[k] menambahkan salinan x yang digeser k sampel."""
    x, h = _check(x, h)
    n, m = x.size, h.size
    y = np.zeros(n + m - 1)
    for k in range(m):
        y[k:k + n] += h[k] * x
    return _crop(y, n, m, mode)


def convolve_nested(x, h, mode: str = "full") -> np.ndarray:
    """Nested loop murni dari definisi y[n] = sum_m x[m] h[n-m] (untuk pembuktian manual)."""
    x, h = _check(x, h)
    n, m = x.size, h.size
    y = np.zeros(n + m - 1)
    for i in range(n + m - 1):
        acc = 0.0
        for j in range(n):
            k = i - j
            if 0 <= k < m:
                acc += x[j] * h[k]
        y[i] = acc
    return _crop(y, n, m, mode)


def convolve(x, h, mode: str = "full") -> np.ndarray:
    """Konvolusi langsung (implementasi manual shift-and-add)."""
    return convolve_shift_add(x, h, mode)


def convolve_fft(x, h, mode: str = "full") -> np.ndarray:
    """Konvolusi linear via FFT. Panjang transformasi L >= N + M - 1 (slide 105; Modul Latihan 2.2).

    L yang lebih kecil menghasilkan konvolusi SIRKULAR (ekor melipat ke awal), bukan linear.
    """
    x, h = _check(x, h)
    n, m = x.size, h.size
    L = sfft.next_fast_len(n + m - 1)
    y = sfft.irfft(sfft.rfft(x, L) * sfft.rfft(h, L), L)[: n + m - 1]
    return _crop(y, n, m, mode)


def output_length(n: int, m: int, mode: str) -> int:
    if mode == "full":
        return n + m - 1
    if mode == "same":
        return n
    if mode == "valid":
        return max(n - m + 1, 0)
    raise ValueError(mode)


# ---------------------------------------------------------------------------------------
# Batas (boundary) / efek tepi
# ---------------------------------------------------------------------------------------

BOUNDARY_MODES = ("zero", "reflect", "edge", "odd")


def pad_signal(x, left: int, right: int, boundary: str) -> np.ndarray:
    """Perpanjang sinyal.

    zero    : x[-k] = 0
    reflect : x[-k] = x[k]          (simetri genap tanpa mengulang tepi)
    edge    : x[-k] = x[0]
    odd     : x[-k] = 2 x[0] - x[k] (simetri ganjil; Modul Bab 2.1.1 butir iii)
    """
    x = np.asarray(x, float)
    n = x.size
    if boundary not in BOUNDARY_MODES:
        raise ValueError(f"boundary harus salah satu dari {BOUNDARY_MODES}")
    if left < 0 or right < 0:
        raise ValueError("padding negatif")
    if left == 0 and right == 0:
        return x.copy()
    if boundary == "zero":
        return np.concatenate([np.zeros(left), x, np.zeros(right)])
    if boundary == "edge":
        return np.concatenate([np.full(left, x[0]), x, np.full(right, x[-1])])
    # reflect / odd memerlukan n > padding; jika tidak, ulangi secara bertahap
    def ext(arr, k, side):
        for _ in range(0, 1000):
            if k <= 0:
                break
            cur = arr.size
            take = min(k, cur - 1)
            if take <= 0:
                raise ValueError("sinyal terlalu pendek untuk padding refleksi")
            if side == "left":
                seg = arr[1:take + 1][::-1]
                seg = seg if boundary == "reflect" else 2 * arr[0] - seg
                arr = np.concatenate([seg, arr])
            else:
                seg = arr[-take - 1:-1][::-1]
                seg = seg if boundary == "reflect" else 2 * arr[-1] - seg
                arr = np.concatenate([arr, seg])
            k -= take
        return arr
    xl = ext(x.copy(), left, "left")
    xr = ext(xl, right, "right")
    return xr


def convolve_same_boundary(x, h, boundary: str = "zero") -> np.ndarray:
    """Konvolusi 'same' berpusat dengan boundary tertentu.

    Panjang keluaran = N. Untuk boundary='zero' hasil identik dengan mode='same'.
    Padding kiri L = M-1-s dan kanan R = s dengan s = floor((M-1)/2).
    """
    x, h = _check(x, h)
    n, m = x.size, h.size
    s = (m - 1) // 2
    left, right = m - 1 - s, s
    xp = pad_signal(x, left, right, boundary)
    return convolve_shift_add(xp, h, "valid")


def causal_filter(x, h, boundary: str = "edge") -> np.ndarray:
    """Filtering FIR KAUSAL: y[n] bergantung hanya x[n], x[n-1], ... x[n-M+1].

    Sampel sebelum n=0 diisi menurut boundary (default 'edge' = nilai awal, seperti kondisi awal tunak).
    Panjang keluaran = N. Group delay filter simetris = (M-1)/2 sampel.
    """
    x, h = _check(x, h)
    m = h.size
    xp = pad_signal(x, m - 1, 0, boundary)
    return convolve_shift_add(xp, h, "valid")


# ---------------------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------------------


def moving_average_kernel(M: int) -> np.ndarray:
    """h[k] = 1/M  (slide 62; Modul 2.2)."""
    if int(M) < 1:
        raise ValueError("M >= 1")
    M = int(M)
    return np.full(M, 1.0 / M)


def gaussian_kernel(sigma: float, M: int | None = None) -> np.ndarray:
    """h[k] ~ exp(-k^2 / (2 sigma^2)), k = -(M-1)/2..(M-1)/2, dinormalisasi sum(h) = 1 (Modul 2.2)."""
    if not sigma > 0:
        raise ValueError("sigma harus > 0")
    if M is None:
        M = int(2 * np.ceil(4 * sigma) + 1)      # +-4 sigma
    M = int(M)
    if M < 1:
        raise ValueError("M >= 1")
    k = np.arange(M) - (M - 1) / 2.0
    h = np.exp(-(k ** 2) / (2.0 * sigma ** 2))
    return h / h.sum()


def savgol_coeffs(window_length: int, polyorder: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Koefisien Savitzky-Golay dari persamaan (2.3)-(2.4) Modul: h = d!/(Ts^d) * baris-d dari A^+.

    A_ij = k_i^j, k_i = -m..m (window ganjil 2m+1). Dikembalikan dalam urutan KONVOLUSI
    (sudah dibalik) sehingga ``np.convolve(x, h, 'valid')`` memberi hasil SG.
    Validasi terhadap scipy.signal.savgol_coeffs dilakukan di tests/test_filters.py.
    """
    w, p = int(window_length), int(polyorder)
    if w < 1 or w % 2 == 0:
        raise ValueError("window_length harus bilangan ganjil positif")
    if p < 0 or p >= w:
        raise ValueError("polyorder harus 0 <= polyorder < window_length")
    if deriv < 0 or deriv > p:
        raise ValueError("deriv harus 0 <= deriv <= polyorder")
    if not delta > 0:
        raise ValueError("delta (Ts) harus > 0")
    mhalf = (w - 1) // 2
    k = np.arange(-mhalf, mhalf + 1, dtype=float)
    A = np.vander(k, p + 1, increasing=True)      # kolom j: k^j
    Aplus = np.linalg.pinv(A)
    from math import factorial
    row = Aplus[deriv] * factorial(deriv) / (delta ** deriv)
    return row[::-1].copy()


def first_derivative_kernel(Ts: float = 1.0) -> np.ndarray:
    """Turunan pusat: h = [1, 0, -1]/(2 Ts) (dalam urutan konvolusi; Modul 2.4)."""
    if not Ts > 0:
        raise ValueError("Ts > 0")
    return np.array([1.0, 0.0, -1.0]) / (2.0 * Ts)


def backward_difference_kernel() -> np.ndarray:
    """h = [1, -1] -> y[n] = x[n] - x[n-1] (slide 28)."""
    return np.array([1.0, -1.0])


# ---------------------------------------------------------------------------------------
# Respons frekuensi kernel
# ---------------------------------------------------------------------------------------


def kernel_frequency_response(h, fs: float = 1.0, n_points: int = 1024) -> dict:
    """H(e^{jw}) = sum h[k] e^{-jwk}; kembalikan frekuensi (Hz), |H|, dB, fase, group delay (sampel)."""
    h = np.asarray(h, float)
    if not fs > 0:
        raise ValueError("fs > 0")
    w = np.linspace(0, np.pi, int(n_points))
    k = np.arange(h.size)
    H = (h[None, :] * np.exp(-1j * w[:, None] * k[None, :])).sum(axis=1)
    mag = np.abs(H)
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(np.maximum(mag, 1e-300))
    phase = np.unwrap(np.angle(H))
    gd = -np.gradient(phase, w)
    gd[mag < 1e-6 * max(mag.max(), 1e-300)] = np.nan
    return {"freq_hz": w * fs / (2 * np.pi), "magnitude": mag, "magnitude_db": db,
            "phase_rad": phase, "group_delay_samples": gd, "dc_gain": float(h.sum())}


def energy_decay_ratio(h) -> float:
    return float(np.sum(np.asarray(h) ** 2))
