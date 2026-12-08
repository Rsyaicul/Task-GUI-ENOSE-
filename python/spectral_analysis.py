"""Analisis domain frekuensi (Materi SPS slide 84-122; Modul Bab 3, hal. cetak 11-15).

Seluruh perhitungan inti ditulis dari definisi lalu divalidasi terhadap NumPy/SciPy pada pytest:
    DFT manual O(N^2), IDFT, FFT radix-2 edukatif, spektrum amplitudo satu sisi, jendela,
    periodogram dan Welch PSD, analisis sample-and-hold, STFT sederhana.

Frekuensi fisik (Hz) hanya valid bila periode cuplik Ts diverifikasi (audit: dt nominal 1,0 s).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

WINDOW_NAMES = ("rectangular", "hann", "hamming", "blackman")


# ---------------------------------------------------------------------------------------
# DFT / IDFT / FFT
# ---------------------------------------------------------------------------------------


def dft_manual(x) -> np.ndarray:
    """X[k] = sum_n x[n] exp(-j 2 pi k n / N)  (slide 88; Modul 3.1 persamaan 3.1).

    O(N^2). Sudut dihitung dengan (k*n mod N) agar argumen trigonometri tetap kecil (Modul 3.1).
    Dibatasi N <= 4096 agar waktu komputasi wajar.
    """
    x = np.asarray(x, dtype=complex)
    N = x.size
    if N == 0:
        raise ValueError("sinyal kosong")
    if N > 4096:
        raise ValueError("DFT manual dibatasi N <= 4096 (gunakan FFT untuk sinyal lebih panjang)")
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(-2j * np.pi * ((k * n) % N) / N)
    return W @ x


def idft_manual(X) -> np.ndarray:
    """x[n] = (1/N) sum_k X[k] exp(+j 2 pi k n / N)  (slide 89)."""
    X = np.asarray(X, dtype=complex)
    N = X.size
    if N == 0:
        raise ValueError("spektrum kosong")
    if N > 4096:
        raise ValueError("IDFT manual dibatasi N <= 4096")
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(2j * np.pi * ((k * n) % N) / N)
    return (W @ X) / N


def next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length() if n > 1 else 1


def fft_radix2(x, pad_to_pow2: bool = True) -> np.ndarray:
    """FFT radix-2 decimation-in-time iteratif (Modul Algoritma 2, hal. cetak 12; slide 117).

    Jika N bukan pangkat dua dan pad_to_pow2=True, sinyal di-zero-pad (panjang FFT != panjang data asli).
    """
    a = np.asarray(x, dtype=complex).copy()
    n0 = a.size
    if n0 == 0:
        raise ValueError("sinyal kosong")
    N = n0
    if N & (N - 1):
        if not pad_to_pow2:
            raise ValueError("N bukan pangkat dua")
        N = next_pow2(N)
        a = np.concatenate([a, np.zeros(N - n0, dtype=complex)])
    # bit reversal
    bits = N.bit_length() - 1
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    size = 2
    while size <= N:
        half = size // 2
        k = np.arange(half)
        w = np.exp(-2j * np.pi * k / size)       # dihitung langsung (tanpa akumulasi galat)
        for start in range(0, N, size):
            u = a[start:start + half].copy()
            t = w * a[start + half:start + size]
            a[start:start + half] = u + t
            a[start + half:start + size] = u - t
        size *= 2
    return a


def fft(x, nfft: int | None = None) -> np.ndarray:
    """FFT produksi (NumPy). nfft > N -> zero padding."""
    x = np.asarray(x, float)
    return np.fft.fft(x, n=nfft)


# ---------------------------------------------------------------------------------------
# Jendela
# ---------------------------------------------------------------------------------------


def get_window(name: str, N: int, periodic: bool = True) -> np.ndarray:
    """Jendela rectangular/hann/hamming/blackman (Modul 3.3 pers. 3.6-3.8).

    periodic=True : penyebut N   (dipakai analisis spektral; sama dengan scipy get_window fftbins=True)
    periodic=False: penyebut N-1 (simetris; dipakai desain FIR dan rumus Modul)
    """
    name = name.lower()
    if name in ("rect", "rectangular", "boxcar"):
        return np.ones(N)
    if N < 1:
        raise ValueError("N >= 1")
    if N == 1:
        return np.ones(1)
    D = N if periodic else N - 1
    n = np.arange(N)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * n / D)
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / D)
    if name == "blackman":
        return 0.42 - 0.5 * np.cos(2 * np.pi * n / D) + 0.08 * np.cos(4 * np.pi * n / D)
    raise ValueError(f"jendela tidak dikenal: {name}")


def coherent_gain(w: np.ndarray) -> float:
    """G_c = (1/N) sum w[n]  (slide 108)."""
    return float(np.sum(w) / w.size)


# ---------------------------------------------------------------------------------------
# Spektrum amplitudo satu sisi
# ---------------------------------------------------------------------------------------


def freq_axis(nfft: int, fs: float) -> np.ndarray:
    return np.arange(nfft // 2 + 1) * fs / nfft


def amplitude_spectrum(x, fs: float = 1.0, window: str = "rectangular", nfft: int | None = None,
                       detrend: str | None = None) -> dict:
    """Spektrum amplitudo satu sisi A[k] (slide 99, 108).

        A[k] = c_k |X_w[k]| / sum(w),   c_k = 1 untuk k=0 (DC) dan k=NFFT/2 (Nyquist, bila NFFT genap), 2 untuk bin interior.

    sum(w) = N * G_c dihitung dari panjang DATA ASLI N (bukan NFFT) sehingga zero padding tidak
    mengubah skala amplitudo. Hasil: sinusoida amplitudo A koheren (tepat pada bin) menghasilkan A.
    """
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("minimal 2 sampel")
    if not fs > 0:
        raise ValueError("fs > 0")
    N = x.size
    xd = x.copy()
    if detrend == "constant":
        xd = xd - xd.mean()
    elif detrend == "linear":
        xd = signal.detrend(xd, type="linear")
    elif detrend not in (None, "none"):
        raise ValueError("detrend harus None/'constant'/'linear'")
    w = get_window(window, N, periodic=True)
    nfft = int(nfft) if nfft else N
    if nfft < N:
        raise ValueError("nfft harus >= panjang data (nfft < N memotong data)")
    X = np.fft.rfft(xd * w, n=nfft)
    A = np.abs(X) / np.sum(w)
    c = np.full(A.shape, 2.0)
    c[0] = 1.0
    if nfft % 2 == 0:
        c[-1] = 1.0
    A = A * c
    return {"freq_hz": freq_axis(nfft, fs), "amplitude": A, "n_data": N, "nfft": nfft,
            "df_resolution_hz": fs / N, "df_bin_spacing_hz": fs / nfft, "nyquist_hz": fs / 2,
            "coherent_gain": coherent_gain(w), "window": window, "detrend": detrend or "none",
            "zero_padded": nfft > N,
            "note": ("Resolusi frekuensi informasi fisik = fs/N (durasi rekaman); jarak bin fs/NFFT akibat zero padding "
                     "hanya merapatkan grid interpolasi, bukan menambah informasi." if nfft > N else
                     "Tanpa zero padding: jarak bin = resolusi = fs/N.")}


def parseval_check(x) -> dict:
    """sum |x[n]|^2 = (1/N) sum |X[k]|^2  (DFT tak-ternormalisasi maju, 1/N pada invers; slide 100)."""
    x = np.asarray(x, float)
    X = np.fft.fft(x)
    e_t = float(np.sum(np.abs(x) ** 2))
    e_f = float(np.sum(np.abs(X) ** 2) / x.size)
    return {"energy_time": e_t, "energy_freq": e_f, "rel_diff": abs(e_t - e_f) / max(e_t, 1e-300)}


def spectral_leakage_metrics(x, fs: float = 1.0, windows=WINDOW_NAMES) -> list[dict]:
    """Bandingkan jendela: puncak, rasio energi di luar bin puncak (leakage index), lebar mainlobe ~ ENBW."""
    out = []
    x = np.asarray(x, float)
    x0 = x - x.mean()
    for wn in windows:
        sp = amplitude_spectrum(x0, fs, wn)
        A = sp["amplitude"]
        k = int(np.argmax(A[1:]) + 1)
        p = A ** 2
        lo, hi = max(k - 2, 0), min(k + 3, p.size)
        leak = 1.0 - p[lo:hi].sum() / max(p.sum(), 1e-300)
        w = get_window(wn, x.size)
        enbw = x.size * np.sum(w ** 2) / (np.sum(w) ** 2)
        out.append({"window": wn, "peak_freq_hz": float(sp["freq_hz"][k]), "peak_amplitude": float(A[k]),
                    "leakage_fraction_outside_peak_bins": float(leak), "enbw_bins": float(enbw)})
    return out


# ---------------------------------------------------------------------------------------
# Periodogram / Welch
# ---------------------------------------------------------------------------------------


def _detrend_segment(seg: np.ndarray, kind: str | None) -> np.ndarray:
    if kind in (None, "none"):
        return seg
    if kind == "constant":
        return seg - seg.mean()
    if kind == "linear":
        return signal.detrend(seg, type="linear")
    raise ValueError("detrend harus None/'constant'/'linear'")


def periodogram(x, fs: float = 1.0, window: str = "hann", detrend: str | None = "constant", nfft: int | None = None):
    """PSD satu sisi (satuan: (satuan sinyal)^2/Hz) - persamaan (3.9) Modul."""
    x = np.asarray(x, float)
    N = x.size
    w = get_window(window, N, periodic=True)
    xd = _detrend_segment(x, detrend)
    nfft = int(nfft) if nfft else N
    X = np.fft.rfft(xd * w, n=nfft)
    P = (np.abs(X) ** 2) / (fs * np.sum(w ** 2))
    c = np.full(P.shape, 2.0)
    c[0] = 1.0
    if nfft % 2 == 0:
        c[-1] = 1.0
    return freq_axis(nfft, fs), P * c


def welch_psd(x, fs: float = 1.0, nperseg: int = 256, overlap: float = 0.5, window: str = "hann",
              detrend: str | None = "constant", nfft: int | None = None) -> dict:
    """PSD Welch (Modul 3.4, slide 112): rata-rata periodogram berjendela dari segmen tumpang tindih.

    Parameter disesuaikan dengan panjang data: nperseg > N -> nperseg = N (dilaporkan pada 'adjusted').
    Tidak ada padding sinyal di akhir (segmen sisa dibuang), sama dengan scipy.signal.welch.
    Satuan: (satuan sinyal)^2/Hz bila fs dalam Hz.
    """
    x = np.asarray(x, float)
    N = x.size
    if N < 4:
        raise ValueError("sinyal terlalu pendek untuk Welch")
    if not (0 <= overlap < 1):
        raise ValueError("overlap harus 0 <= overlap < 1")
    adjusted = False
    nperseg = int(nperseg)
    if nperseg > N:
        nperseg = N
        adjusted = True
    noverlap = int(np.floor(nperseg * overlap))
    step = nperseg - noverlap
    nfft = int(nfft) if nfft else nperseg
    if nfft < nperseg:
        raise ValueError("nfft >= nperseg")
    w = get_window(window, nperseg, periodic=True)
    scale = 1.0 / (fs * np.sum(w ** 2))
    starts = np.arange(0, N - nperseg + 1, step)
    acc = np.zeros(nfft // 2 + 1)
    for s in starts:
        seg = _detrend_segment(x[s:s + nperseg], detrend)
        X = np.fft.rfft(seg * w, n=nfft)
        acc += np.abs(X) ** 2
    P = acc / len(starts) * scale
    c = np.full(P.shape, 2.0)
    c[0] = 1.0
    if nfft % 2 == 0:
        c[-1] = 1.0
    P = P * c
    return {"freq_hz": freq_axis(nfft, fs), "psd": P, "n_segments": int(len(starts)), "nperseg": nperseg,
            "noverlap": noverlap, "window": window, "detrend": detrend or "none", "adjusted_nperseg": adjusted,
            "df_resolution_hz": fs / nperseg, "unit": "(satuan kanal)^2 / Hz  [Hz valid: Ts nominal 1 s terverifikasi]"}


# ---------------------------------------------------------------------------------------
# Sample-and-hold
# ---------------------------------------------------------------------------------------


def hold_statistics(x) -> dict:
    """Persentase pasangan sampel berurutan yang bernilai identik + distribusi panjang run (sample-and-hold)."""
    x = np.asarray(x, float)
    if x.size < 2:
        return {"repeat_fraction": float("nan"), "n_pairs": 0, "mean_run_length": float("nan"), "max_run_length": 0}
    eq = np.diff(x) == 0
    frac = float(eq.mean())
    # run length nilai identik
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate([[-1], change, [x.size - 1]])
    runs = np.diff(edges)
    return {"repeat_fraction": frac, "n_pairs": int(eq.size), "mean_run_length": float(runs.mean()),
            "max_run_length": int(runs.max()), "run_length_hist": np.bincount(np.minimum(runs, 10))[1:].tolist()}


def hold_attenuation(f_hz, L: int, fs: float = 1.0) -> np.ndarray:
    """Redaman teoretis sample-and-hold L sampel: |sin(pi f L / fs) / (L sin(pi f / fs))| (Modul 3.4 temuan)."""
    f = np.asarray(f_hz, float)
    num = np.sin(np.pi * f * L / fs)
    den = L * np.sin(np.pi * f / fs)
    out = np.ones_like(f)
    nz = np.abs(den) > 1e-12
    out[nz] = np.abs(num[nz] / den[nz])
    return out


# ---------------------------------------------------------------------------------------
# STFT sederhana (fitur lanjutan)
# ---------------------------------------------------------------------------------------


def stft_magnitude(x, fs: float = 1.0, nperseg: int = 128, overlap: float = 0.875, window: str = "hann"):
    """S[m,k] = sum_n w[n] x[n + mR] e^{-j2pi kn/L}  (persamaan 3.10). Mengembalikan (t_s, f_hz, |S|)."""
    x = np.asarray(x, float)
    L = min(int(nperseg), x.size)
    R = max(1, int(L * (1 - overlap)))
    w = get_window(window, L)
    starts = np.arange(0, x.size - L + 1, R)
    S = np.array([np.abs(np.fft.rfft((x[s:s + L] - x[s:s + L].mean()) * w)) for s in starts])
    t = (starts + L / 2) / fs
    return t, freq_axis(L, fs), S


def spectral_features(x, fs: float = 1.0, n_bins: int = 5, band: tuple[float, float] | None = None) -> dict:
    """Fitur frekuensi per sinyal: |X[k]|/N untuk k=0..n_bins-1, spectral centroid, band power, dominant non-DC frequency.

    - magnitudo bin: |X[k]|/N (DFT rect; k=0 sebanding rerata/luas, Modul 3.6).
    - centroid  : sum f A^2 / sum A^2  (tanpa DC)       [Hz]
    - band power: jumlah |X[k]|^2/N^2 pada bin dengan f dalam `band` (default 0.005-0.1 Hz, parameter eksplisit)
    - dominant  : frekuensi bin non-DC dengan amplitudo terbesar (hanya diinterpretasi jika puncak > 3x median spektrum)
    """
    x = np.asarray(x, float)
    N = x.size
    X = np.fft.rfft(x)
    mag = np.abs(X) / N
    f = np.arange(X.size) * fs / N
    out = {}
    for k in range(min(n_bins, mag.size)):
        out[f"dft_mag_{k}"] = float(mag[k])
    nd = slice(1, None)
    p = mag[nd] ** 2
    out["spectral_centroid_hz"] = float((f[nd] * p).sum() / p.sum()) if p.sum() > 0 else float("nan")
    lo, hi = band if band else (0.005, 0.1)
    m = (f >= lo) & (f <= hi)
    out["band_power"] = float((mag[m] ** 2).sum())
    kd = int(np.argmax(mag[nd]) + 1) if mag.size > 1 else 0
    out["dominant_freq_hz"] = float(f[kd]) if mag[kd] > 3 * np.median(mag[nd]) else float("nan")
    return out


def compute_spectrum_v2(
    x,
    fs_equiv: float | None,
    frequency_unit: str | None,
    window: str = "hann",
    nfft: int | None = None,
    detrend: str | None = "constant",
    n_bins: int = 5,
) -> dict:
    """Spektrum unit-aware V2 (Hz / cycles/sample / cycles/V).

    Menolak transformasi Fourier bila frequency_unit None (mis. aliran asinkron tanpa grid seragam).
    Mengembalikan amplitudo satu sisi, power spectrum, Welch-compatible/periodogram PSD, dan fitur.
    """
    if frequency_unit is None or fs_equiv is None or not (fs_equiv > 0):
        raise ValueError(
            "Spektrum Fourier tidak tersedia untuk rekaman ini karena tidak memiliki grid sumbu seragam atau satuan frekuensi terdefinisi."
        )
    sp = amplitude_spectrum(x, fs=float(fs_equiv), window=window, nfft=nfft, detrend=detrend)
    f_per, p_per = periodogram(x, fs=float(fs_equiv), window=window, detrend=detrend, nfft=nfft)
    # Power spectrum A_rms^2: |c_k X_w / sum(w)|^2 / 2 untuk bin interior
    A = sp["amplitude"]
    ps = A ** 2
    if ps.size > 2:
        ps = ps.copy()
        ps[1:-1] *= 0.5
        if (sp["nfft"] % 2) != 0:
            ps[-1] = (A[-1] ** 2) * 0.5

    feats = spectral_features(x, fs=float(fs_equiv), n_bins=n_bins, band=(0.02 * fs_equiv, 0.2 * fs_equiv))
    return {
        "freq": sp["freq_hz"],
        "frequency_unit": frequency_unit,
        "amplitude": A,
        "power_spectrum": ps,
        "periodogram_freq": f_per,
        "periodogram_psd": p_per,
        "n_data": sp["n_data"],
        "nfft": sp["nfft"],
        "df_resolution": sp["df_resolution_hz"],
        "df_bin_spacing": sp["df_bin_spacing_hz"],
        "nyquist": sp["nyquist_hz"],
        "coherent_gain": sp["coherent_gain"],
        "window": window,
        "detrend": sp["detrend"],
        "zero_padded": sp["zero_padded"],
        "parseval_rel_diff": parseval_check(np.asarray(x, float))["rel_diff"],
        "features": feats,
        "note": f"Satuan frekuensi = {frequency_unit} (e.g. fs_equiv={fs_equiv:.6g}). {sp['note']}",
    }
