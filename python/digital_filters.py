"""Filter digital (Materi SPS slide 62-72 untuk MA/FIR; Modul Bab 2.2-2.4 dan Bab 4).

Metode (7 inti + pembanding):
    moving_average, gaussian, median, hampel, savgol, fir_lowpass (windowed sinc), butterworth,
    trimmed_mean (filter asli dataset - BUKAN median).

Konvensi: x 1-D float; keluaran selalu panjang sama dengan x. NaN tidak diperbolehkan pada masukan
(tangani dahulu di preprocessing). Filter non-linear (median, Hampel, trimmed mean) TIDAK memiliki
respons frekuensi LTI dan ``frequency_response`` mengembalikan None untuk keduanya.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

import convolution as cv

LINEAR_METHODS = (
    "moving_average", "gaussian", "savgol", "fir_lowpass", "fir_highpass",
    "fir_bandpass", "butterworth", "butter_highpass", "butter_bandpass", "detrend",
)
NONLINEAR_METHODS = ("median", "hampel", "trimmed_mean")
ALL_METHODS = (
    "moving_average", "gaussian", "median", "hampel", "savgol",
    "fir_lowpass", "fir_highpass", "fir_bandpass",
    "butterworth", "butter_highpass", "butter_bandpass",
    "detrend", "trimmed_mean",
)

MAD_TO_SIGMA = 1.4826   # Modul persamaan (4.9); slide/prompt K4


class FilterError(ValueError):
    """Parameter filter tidak valid."""


def _prep(x) -> np.ndarray:
    x = np.asarray(x, float)
    if x.ndim != 1:
        raise FilterError("sinyal harus 1-D")
    if x.size == 0:
        raise FilterError("sinyal kosong")
    if not np.all(np.isfinite(x)):
        raise FilterError("sinyal mengandung NaN/Inf; tangani nilai tidak valid pada preprocessing terlebih dahulu")
    return x


def _odd_window(w, name="window"):
    w = int(w)
    if w < 1:
        raise FilterError(f"{name} harus >= 1")
    return w


# ---------------------------------------------------------------------------------------
# K1 / K2 : filter linear berbasis konvolusi kernel
# ---------------------------------------------------------------------------------------


def apply_kernel(x, h, causal: bool = False, boundary: str = "reflect") -> np.ndarray:
    """Terapkan kernel FIR. causal=False: berpusat (delay 0, mode same). causal=True: kausal (delay (M-1)/2)."""
    x = _prep(x)
    h = np.asarray(h, float)
    if h.size > x.size and boundary in ("reflect", "odd"):
        raise FilterError(f"kernel (M={h.size}) lebih panjang dari sinyal (N={x.size})")
    if causal:
        return cv.causal_filter(x, h, boundary="edge" if boundary == "reflect" else boundary)
    return cv.convolve_same_boundary(x, h, boundary)


def moving_average(x, window: int = 11, causal: bool = False, boundary: str = "reflect") -> np.ndarray:
    return apply_kernel(x, cv.moving_average_kernel(_odd_window(window)), causal, boundary)


def gaussian_filter(x, sigma: float = 3.0, length: int | None = None, causal: bool = False,
                    boundary: str = "reflect") -> np.ndarray:
    h = cv.gaussian_kernel(sigma, length)
    return apply_kernel(x, h, causal, boundary)


# ---------------------------------------------------------------------------------------
# K3 / K8 : median dan trimmed mean (non-linear)
# ---------------------------------------------------------------------------------------


def median_filter(x, window: int = 5) -> np.ndarray:
    """Median bergeser berpusat; jendela ganjil; tepi diperpanjang secara refleksi."""
    x = _prep(x)
    w = _odd_window(window)
    if w % 2 == 0:
        raise FilterError("window median harus ganjil")
    if w > x.size:
        raise FilterError("window lebih panjang dari sinyal")
    h = w // 2
    xp = cv.pad_signal(x, h, h, "reflect") if h else x
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(xp, w), axis=1)


def trimmed_mean_filter(x, window: int = 5, trim: int = 1, causal: bool = True) -> np.ndarray:
    """Rata-rata terpangkas: buang `trim` nilai terkecil & terbesar lalu rata-ratakan.

    Replikasi fungsi ``filter`` di Class_test.py (t=5: (sum-max-min)/(t-2), kausal; t-1 sampel awal
    dibiarkan tidak berubah seperti pada kode asli). Ini TRIMMED MEAN, bukan median.
    """
    x = _prep(x)
    w = int(window)
    if w < 3 or w - 2 * trim < 1:
        raise FilterError("window terlalu kecil untuk trimmed mean")
    if w > x.size:
        raise FilterError("window lebih panjang dari sinyal")
    from numpy.lib.stride_tricks import sliding_window_view
    win = np.sort(sliding_window_view(x, w), axis=1)
    tm = win[:, trim:w - trim].mean(axis=1)           # len N-w+1; tm[i] untuk jendela x[i:i+w]
    y = x.copy()
    if causal:
        y[w - 1:] = tm                                # y[j] memakai x[j-w+1..j]
    else:
        h = w // 2
        y[h:h + tm.size] = tm
    return y


# ---------------------------------------------------------------------------------------
# K4 : Hampel
# ---------------------------------------------------------------------------------------


@dataclass
class HampelResult:
    y: np.ndarray
    indices: np.ndarray                 # indeks sampel yang dikoreksi
    n_degenerate: int = 0               # jumlah jendela dengan MAD = 0 (ditangani eksplisit)
    notes: list = field(default_factory=list)


def hampel_filter(x, window: int = 11, n_sigma: float = 3.0) -> HampelResult:
    """Filter Hampel: |x[n]-med_n| > n_sigma * 1.4826 * MAD_n  -> ganti dengan med_n.

    Penanganan MAD = 0 (sering terjadi pada sinyal sample-and-hold/terkuantisasi):
      1. gunakan estimator cadangan  sigma = 1.2533 * mean|x - med|  (konsisten untuk Gaussian);
      2. jika estimator cadangan juga 0 (jendela benar-benar konstan) sampel TIDAK ditandai
         (skala tidak dapat ditaksir) dan jendela dihitung pada ``n_degenerate``.
    """
    x = _prep(x)
    w = _odd_window(window)
    if w % 2 == 0 or w < 3:
        raise FilterError("window Hampel harus ganjil >= 3")
    if not n_sigma > 0:
        raise FilterError("n_sigma > 0")
    if w > x.size:
        raise FilterError("window lebih panjang dari sinyal")
    from numpy.lib.stride_tricks import sliding_window_view
    h = w // 2
    xp = cv.pad_signal(x, h, h, "reflect")
    win = sliding_window_view(xp, w)
    med = np.median(win, axis=1)
    mad = np.median(np.abs(win - med[:, None]), axis=1)
    sigma = MAD_TO_SIGMA * mad
    zero = mad == 0
    if zero.any():
        meanad = np.mean(np.abs(win - med[:, None]), axis=1)
        sigma = np.where(zero, 1.2533 * meanad, sigma)
    degenerate = sigma == 0
    dev = np.abs(x - med)
    flag = (dev > n_sigma * sigma) & (~degenerate)
    y = np.where(flag, med, x)
    notes = []
    if degenerate.any():
        notes.append(f"{int(degenerate.sum())} jendela konstan (MAD=0 dan deviasi rata-rata=0): skala tak dapat ditaksir")
    return HampelResult(y=y, indices=np.flatnonzero(flag), n_degenerate=int(degenerate.sum()), notes=notes)


# ---------------------------------------------------------------------------------------
# K5 : Savitzky-Golay
# ---------------------------------------------------------------------------------------


def savgol_filter(x, window: int = 21, polyorder: int = 2, deriv: int = 0, delta: float = 1.0,
                  boundary: str = "odd") -> np.ndarray:
    """Savitzky-Golay via konvolusi dengan koefisien dari ``convolution.savgol_coeffs``.

    Validasi: panjang window <= N, window ganjil, polyorder < window.
    Tepi diperpanjang simetris ganjil (Modul 2.1.1 butir iii) sehingga polinomial/tren linear terjaga di tepi.
    """
    x = _prep(x)
    w = _odd_window(window)
    if w % 2 == 0:
        raise FilterError("window Savitzky-Golay harus ganjil")
    if polyorder >= w:
        raise FilterError("polyorder harus lebih kecil daripada window_length")
    if w > x.size:
        raise FilterError(f"window_length ({w}) melebihi panjang data ({x.size})")
    h = cv.savgol_coeffs(w, polyorder, deriv, delta)
    return cv.convolve_same_boundary(x, h, boundary)


# ---------------------------------------------------------------------------------------
# K6 : FIR low-pass windowed sinc
# ---------------------------------------------------------------------------------------


def fir_lowpass_coeffs(numtaps: int, cutoff_hz: float, fs: float = 1.0, window: str = "hamming") -> np.ndarray:
    """h[n] = (2 fc/fs) sinc(2 fc/fs (n - (M-1)/2)) * w[n], dinormalisasi sum(h)=1 (slide/Modul 4.2).

    numtaps = M (jumlah koefisien). Group delay = (M-1)/2 sampel.
    """
    M = int(numtaps)
    if M < 3:
        raise FilterError("numtaps >= 3")
    if not fs > 0:
        raise FilterError("fs > 0")
    nyq = fs / 2.0
    if not (0 < cutoff_hz < nyq):
        raise FilterError(f"cutoff ({cutoff_hz} Hz) harus 0 < fc < Nyquist ({nyq} Hz)")
    n = np.arange(M) - (M - 1) / 2.0
    wc = 2.0 * cutoff_hz / fs
    hd = wc * np.sinc(wc * n)
    w = signal.windows.get_window(window, M, fftbins=False)     # simetris untuk desain FIR
    h = hd * w
    return h / h.sum()


def fir_lowpass(x, numtaps: int = 61, cutoff_hz: float = 0.05, fs: float = 1.0, window: str = "hamming",
                causal: bool = False) -> np.ndarray:
    x = _prep(x)
    h = fir_lowpass_coeffs(numtaps, cutoff_hz, fs, window)
    if h.size > x.size:
        raise FilterError(f"numtaps ({h.size}) lebih panjang dari sinyal ({x.size})")
    return apply_kernel(x, h, causal=causal, boundary="odd" if not causal else "edge")


def fir_highpass_coeffs(numtaps: int, cutoff_hz: float, fs: float = 1.0, window: str = "hamming") -> np.ndarray:
    """Inversi spektral dari FIR low-pass simetris berfase linear (numtaps ganjil wajib)."""
    M = int(numtaps)
    if M < 3 or M % 2 == 0:
        raise FilterError("fir_highpass membutuhkan numtaps ganjil >= 3 untuk inversi spektral berpusat")
    hlp = fir_lowpass_coeffs(M, cutoff_hz, fs, window)
    hhp = -hlp
    hhp[M // 2] += 1.0
    return hhp


def fir_bandpass_coeffs(numtaps: int, lowcut_hz: float, highcut_hz: float, fs: float = 1.0,
                        window: str = "hamming") -> np.ndarray:
    """Selisih dua FIR low-pass windowed sinc (numtaps ganjil)."""
    M = int(numtaps)
    if M < 3 or M % 2 == 0:
        raise FilterError("fir_bandpass membutuhkan numtaps ganjil >= 3")
    if not (0 < lowcut_hz < highcut_hz < fs / 2.0):
        raise FilterError(f"bandpass butuh 0 < lowcut ({lowcut_hz}) < highcut ({highcut_hz}) < Nyquist ({fs / 2.0})")
    return fir_lowpass_coeffs(M, highcut_hz, fs, window) - fir_lowpass_coeffs(M, lowcut_hz, fs, window)


def fir_highpass(x, numtaps: int = 61, cutoff_hz: float = 0.05, fs: float = 1.0, window: str = "hamming",
                 causal: bool = False) -> np.ndarray:
    x = _prep(x)
    h = fir_highpass_coeffs(numtaps, cutoff_hz, fs, window)
    if h.size > x.size:
        raise FilterError(f"numtaps ({h.size}) lebih panjang dari sinyal ({x.size})")
    return apply_kernel(x, h, causal=causal, boundary="odd" if not causal else "edge")


def fir_bandpass(x, numtaps: int = 61, lowcut_hz: float = 0.01, highcut_hz: float = 0.1, fs: float = 1.0,
                 window: str = "hamming", causal: bool = False) -> np.ndarray:
    x = _prep(x)
    h = fir_bandpass_coeffs(numtaps, lowcut_hz, highcut_hz, fs, window)
    if h.size > x.size:
        raise FilterError(f"numtaps ({h.size}) lebih panjang dari sinyal ({x.size})")
    return apply_kernel(x, h, causal=causal, boundary="odd" if not causal else "edge")


# ---------------------------------------------------------------------------------------
# K7 : Butterworth IIR
# ---------------------------------------------------------------------------------------


def butter_sos(order: int, cutoff_hz: float, fs: float = 1.0) -> np.ndarray:
    order = int(order)
    if order < 1:
        raise FilterError("orde >= 1")
    if not fs > 0:
        raise FilterError("fs > 0")
    nyq = fs / 2.0
    if not (0 < cutoff_hz < nyq):
        raise FilterError(f"cutoff ({cutoff_hz} Hz) harus < frekuensi Nyquist ({nyq} Hz)")
    return signal.butter(order, cutoff_hz, btype="low", fs=fs, output="sos")


def butterworth(x, order: int = 4, cutoff_hz: float = 0.03, fs: float = 1.0, zero_phase: bool = False) -> np.ndarray:
    """Butterworth low-pass dalam second-order sections.

    Kausal : ``sosfilt`` dengan kondisi awal tunak zi = sosfilt_zi * x[0] (menghindari transien awal
             karena sinyal sensor tidak berpusat di nol; Modul 4.4).
    Zero-phase (OFFLINE, non-kausal): ``sosfiltfilt`` - TIDAK dapat dipakai sebagai filter streaming.
    """
    x = _prep(x)
    sos = butter_sos(order, cutoff_hz, fs)
    if zero_phase:
        padlen = 3 * (2 * sos.shape[0] + 1)
        if x.size <= padlen:
            raise FilterError(f"sinyal terlalu pendek ({x.size}) untuk sosfiltfilt (butuh > {padlen})")
        return signal.sosfiltfilt(sos, x)
    zi = signal.sosfilt_zi(sos) * x[0]
    y, _ = signal.sosfilt(sos, x, zi=zi)
    return y


def _butter_sos_btype(order: int, btype: str, wn, fs: float) -> np.ndarray:
    order = int(order)
    if order < 1:
        raise FilterError("orde >= 1")
    if not fs > 0:
        raise FilterError("fs > 0")
    nyq = fs / 2.0
    if btype == "bandpass":
        lo, hi = float(wn[0]), float(wn[1])
        if not (0 < lo < hi < nyq):
            raise FilterError(f"bandpass butuh 0 < lo ({lo}) < hi ({hi}) < Nyquist ({nyq})")
        return signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    fc = float(wn)
    if not (0 < fc < nyq):
        raise FilterError(f"cutoff ({fc} Hz) harus < frekuensi Nyquist ({nyq} Hz)")
    return signal.butter(order, fc, btype=btype, fs=fs, output="sos")


def butter_highpass(x, order: int = 4, cutoff_hz: float = 0.02, fs: float = 1.0, zero_phase: bool = False) -> np.ndarray:
    x = _prep(x)
    sos = _butter_sos_btype(order, "high", cutoff_hz, fs)
    if zero_phase:
        padlen = 3 * (2 * sos.shape[0] + 1)
        if x.size <= padlen:
            raise FilterError(f"sinyal terlalu pendek ({x.size}) untuk sosfiltfilt (butuh > {padlen})")
        return signal.sosfiltfilt(sos, x)
    zi = signal.sosfilt_zi(sos) * x[0]
    y, _ = signal.sosfilt(sos, x, zi=zi)
    return y


def butter_bandpass(x, order: int = 4, lowcut_hz: float = 0.01, highcut_hz: float = 0.1,
                    fs: float = 1.0, zero_phase: bool = False) -> np.ndarray:
    x = _prep(x)
    sos = _butter_sos_btype(order, "bandpass", (lowcut_hz, highcut_hz), fs)
    if zero_phase:
        padlen = 3 * (2 * sos.shape[0] + 1)
        if x.size <= padlen:
            raise FilterError(f"sinyal terlalu pendek ({x.size}) untuk sosfiltfilt (butuh > {padlen})")
        return signal.sosfiltfilt(sos, x)
    zi = signal.sosfilt_zi(sos) * x[0]
    y, _ = signal.sosfilt(sos, x, zi=zi)
    return y


def detrend_linear(x) -> np.ndarray:
    x = _prep(x)
    if x.size < 2:
        raise FilterError("sinyal minimal 2 sampel untuk detrend")
    return signal.detrend(x, type="linear")


# ---------------------------------------------------------------------------------------
# Respons frekuensi (hanya filter linear)
# ---------------------------------------------------------------------------------------


def _resp_from_H(w, H, fs, zero_phase=False):
    mag = np.abs(H)
    if zero_phase:                     # filtfilt -> |H|^2, fase nol
        mag = mag ** 2
        phase = np.zeros_like(w)
        gd = np.zeros_like(w)
    else:
        phase = np.unwrap(np.angle(H))
        gd = -np.gradient(phase, w)
        gd[mag < 1e-6] = np.nan
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(np.maximum(mag, 1e-300))
    return {"freq_hz": (w * fs / (2 * np.pi)), "magnitude": mag, "magnitude_db": db, "phase_rad": phase,
            "group_delay_samples": gd}


def frequency_response(method: str, params: dict, fs: float = 1.0, n_points: int = 1024) -> dict | None:
    """Respons frekuensi untuk filter linear; None untuk non-linear (tidak ada H(e^jw) LTI)."""
    if method in NONLINEAR_METHODS:
        return None
    w = np.linspace(0, np.pi, int(n_points))
    if method == "moving_average":
        h = cv.moving_average_kernel(int(params.get("window", 11)))
    elif method == "gaussian":
        h = cv.gaussian_kernel(float(params.get("sigma", 3.0)), params.get("length"))
    elif method == "savgol":
        h = cv.savgol_coeffs(int(params.get("window", 21)), int(params.get("polyorder", 2)),
                             int(params.get("deriv", 0)), float(params.get("delta", 1.0)))
    elif method == "fir_lowpass":
        h = fir_lowpass_coeffs(int(params.get("numtaps", 61)), float(params.get("cutoff_hz", 0.05)), fs,
                               params.get("window", "hamming"))
    elif method == "fir_highpass":
        h = fir_highpass_coeffs(int(params.get("numtaps", 61)), float(params.get("cutoff_hz", 0.05)), fs,
                                params.get("window", "hamming"))
    elif method == "fir_bandpass":
        h = fir_bandpass_coeffs(int(params.get("numtaps", 61)), float(params.get("lowcut_hz", 0.01)),
                                float(params.get("highcut_hz", 0.1)), fs, params.get("window", "hamming"))
    elif method == "butterworth":
        sos = butter_sos(int(params.get("order", 4)), float(params.get("cutoff_hz", 0.03)), fs)
        _, H = signal.sosfreqz(sos, worN=w)
        out = _resp_from_H(w, H, fs, zero_phase=bool(params.get("zero_phase", False)))
        out["dc_gain"] = float(abs(H[0]))
        return out
    elif method in ("butter_highpass", "butter_bandpass"):
        btype = "high" if method == "butter_highpass" else "bandpass"
        wn = float(params.get("cutoff_hz", 0.02)) if btype == "high" else (
            float(params.get("lowcut_hz", 0.01)), float(params.get("highcut_hz", 0.1))
        )
        sos = _butter_sos_btype(int(params.get("order", 4)), btype, wn, fs)
        _, H = signal.sosfreqz(sos, worN=w)
        out = _resp_from_H(w, H, fs, zero_phase=bool(params.get("zero_phase", False)))
        out["dc_gain"] = float(abs(H[0]))
        return out
    elif method == "detrend":
        return None
    else:
        raise FilterError(f"metode tidak dikenal: {method}")
    k = np.arange(h.size)
    H = (h[None, :] * np.exp(-1j * w[:, None] * k[None, :])).sum(axis=1)
    out = _resp_from_H(w, H, fs)
    out["dc_gain"] = float(h.sum())
    return out


def nominal_delay_samples(method: str, params: dict, causal: bool = False) -> float | None:
    """Delay nominal (sampel) pada frekuensi rendah untuk filter linear; None bila tidak berlaku."""
    if method in ("moving_average",):
        return (int(params.get("window", 11)) - 1) / 2.0 if causal else 0.0
    if method == "gaussian":
        h = cv.gaussian_kernel(float(params.get("sigma", 3.0)), params.get("length"))
        return (h.size - 1) / 2.0 if causal else 0.0
    if method == "savgol":
        return (int(params.get("window", 21)) - 1) / 2.0 if causal else 0.0
    if method in ("fir_lowpass", "fir_highpass", "fir_bandpass"):
        return (int(params.get("numtaps", 61)) - 1) / 2.0 if causal else 0.0
    if method in ("butterworth", "butter_highpass", "butter_bandpass"):
        if params.get("zero_phase"):
            return 0.0
        r = frequency_response(method, params, 1.0, 512)
        gd = r["group_delay_samples"]
        return float(gd[1]) if np.isfinite(gd[1]) else None
    if method == "detrend":
        return 0.0
    return None


# ---------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------

DEFAULT_PARAMS = {
    "moving_average": {"window": 11, "causal": False, "boundary": "reflect"},
    "gaussian": {"sigma": 3.0, "length": None, "causal": False, "boundary": "reflect"},
    "median": {"window": 5},
    "hampel": {"window": 11, "n_sigma": 3.0},
    "savgol": {"window": 21, "polyorder": 2, "boundary": "odd"},
    "fir_lowpass": {"numtaps": 61, "cutoff_hz": 0.05, "window": "hamming", "causal": False},
    "fir_highpass": {"numtaps": 61, "cutoff_hz": 0.02, "window": "hamming", "causal": False},
    "fir_bandpass": {"numtaps": 61, "lowcut_hz": 0.01, "highcut_hz": 0.1, "window": "hamming", "causal": False},
    "butterworth": {"order": 4, "cutoff_hz": 0.03, "zero_phase": False},
    "butter_highpass": {"order": 4, "cutoff_hz": 0.02, "zero_phase": False},
    "butter_bandpass": {"order": 4, "lowcut_hz": 0.01, "highcut_hz": 0.1, "zero_phase": False},
    "detrend": {},
    "trimmed_mean": {"window": 5, "trim": 1, "causal": True},
}


def run_filter(x, method: str, params: dict | None = None, fs: float = 1.0) -> dict:
    """Jalankan filter dan kembalikan {'y', 'indices_corrected', 'linear', 'delay_samples', 'time_ms', 'params', 'notes'}."""
    if method not in ALL_METHODS:
        raise FilterError(f"metode tidak dikenal: {method} (tersedia: {', '.join(ALL_METHODS)})")
    p = dict(DEFAULT_PARAMS[method])
    p.update(params or {})
    x = _prep(x)
    idx = np.array([], dtype=int)
    notes: list[str] = []
    t0 = time.perf_counter()
    if method == "moving_average":
        y = moving_average(x, p["window"], p.get("causal", False), p.get("boundary", "reflect"))
    elif method == "gaussian":
        y = gaussian_filter(x, p["sigma"], p.get("length"), p.get("causal", False), p.get("boundary", "reflect"))
    elif method == "median":
        y = median_filter(x, p["window"])
        idx = np.flatnonzero(y != x)
        notes.append("Median menangani spike impulsif singkat; TIDAK memulihkan saturasi berkepanjangan.")
    elif method == "hampel":
        r = hampel_filter(x, p["window"], p["n_sigma"])
        y, idx = r.y, r.indices
        notes += r.notes
    elif method == "savgol":
        y = savgol_filter(x, p["window"], p["polyorder"], 0, 1.0 / fs, p.get("boundary", "odd"))
    elif method == "fir_lowpass":
        y = fir_lowpass(x, p["numtaps"], p["cutoff_hz"], fs, p.get("window", "hamming"), p.get("causal", False))
        if p.get("causal"):
            notes.append(f"FIR kausal: group delay = (numtaps-1)/2 = {(p['numtaps'] - 1) / 2:g} sampel.")
    elif method == "fir_highpass":
        y = fir_highpass(x, p["numtaps"], p["cutoff_hz"], fs, p.get("window", "hamming"), p.get("causal", False))
    elif method == "fir_bandpass":
        y = fir_bandpass(x, p["numtaps"], p["lowcut_hz"], p["highcut_hz"], fs, p.get("window", "hamming"), p.get("causal", False))
    elif method == "butterworth":
        y = butterworth(x, p["order"], p["cutoff_hz"], fs, p.get("zero_phase", False))
        if p.get("zero_phase"):
            notes.append("sosfiltfilt adalah operasi OFFLINE non-kausal; bukan filter streaming real-time.")
    elif method == "butter_highpass":
        y = butter_highpass(x, p["order"], p["cutoff_hz"], fs, p.get("zero_phase", False))
    elif method == "butter_bandpass":
        y = butter_bandpass(x, p["order"], p["lowcut_hz"], p["highcut_hz"], fs, p.get("zero_phase", False))
    elif method == "detrend":
        y = detrend_linear(x)
        notes.append("Linear detrend menghapus tren linier global; tidak memakai batas Hz.")
    else:   # trimmed_mean
        y = trimmed_mean_filter(x, p["window"], p.get("trim", 1), p.get("causal", True))
        idx = np.flatnonzero(y != x)
        notes.append("Trimmed mean (replikasi fungsi `filter` di Class_test.py); bukan median murni.")
    dt_ms = (time.perf_counter() - t0) * 1e3
    return {"y": y, "indices_corrected": idx, "linear": method in LINEAR_METHODS,
            "delay_samples": nominal_delay_samples(method, p, bool(p.get("causal", False))),
            "time_ms": dt_ms, "params": p, "notes": notes, "method": method}


TEMPORAL_HZ_METHODS = (
    "fir_lowpass", "fir_highpass", "fir_bandpass",
    "butterworth", "butter_highpass", "butter_bandpass",
)


def run_filter_checked(recording_or_cap_target, x, method: str, params: dict | None = None, fs: float | None = None) -> dict:
    """Jalankan filter dengan penjagaan kapabilitas V2 (menolak filter Hz bila sumbu non-waktu/asinkron)."""
    from dataset_capabilities import check_capability
    from recording_model import RecordingV2

    if method in TEMPORAL_HZ_METHODS:
        ok, reason = check_capability(recording_or_cap_target, "temporal_filtering")
        if not ok:
            raise FilterError(f"Filter '{method}' ditolak untuk rekaman ini: {reason}")
    else:
        ok, reason = check_capability(recording_or_cap_target, "index_domain_filtering")
        if not ok:
            raise FilterError(f"Filter '{method}' ditolak: {reason}")
    eff_fs = fs
    if eff_fs is None and isinstance(recording_or_cap_target, RecordingV2):
        eff_fs = recording_or_cap_target.sampling_frequency_hz or 1.0
    return run_filter(x, method, params=params, fs=float(eff_fs or 1.0))
