"""Operasi dasar kombinasi sinyal (Materi SPS: slide 15-44).

Semua operasi bekerja pada indeks yang sama: y[n] = f(x[n], z[n]).
Panjang array sama BUKAN bukti kesamaan basis waktu/satuan (slide 14) - fungsi pemeriksa
``check_compatible`` hanya memeriksa panjang dan nilai finit; kesesuaian satuan menjadi
tanggung jawab pemanggil dan dilaporkan sebagai peringatan oleh backend.
"""
from __future__ import annotations

import numpy as np


def _as_1d(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError("sinyal harus 1-D")
    return a


def check_compatible(x, z) -> tuple[np.ndarray, np.ndarray]:
    x, z = _as_1d(x), _as_1d(z)
    if x.size != z.size:
        raise ValueError(f"panjang sinyal berbeda: {x.size} vs {z.size}")
    if x.size == 0:
        raise ValueError("sinyal kosong")
    return x, z


def add(x, z) -> np.ndarray:
    """y[n] = x[n] + z[n]  (slide 15-16)."""
    x, z = check_compatible(x, z)
    return x + z


def subtract(x, z) -> np.ndarray:
    """y[n] = x[n] - z[n]  (slide 26-27)."""
    x, z = check_compatible(x, z)
    return x - z


def multiply(x, z) -> np.ndarray:
    """y[n] = x[n] * z[n]  (pointwise, slide 35). BUKAN konvolusi."""
    x, z = check_compatible(x, z)
    return x * z


def weighted(x, z, a: float, b: float) -> np.ndarray:
    """y[n] = a x[n] + b z[n]  (slide 16)."""
    x, z = check_compatible(x, z)
    return float(a) * x + float(b) * z


def temporal_difference(x, pad: str = "nan") -> np.ndarray:
    """y[n] = x[n] - x[n-1] (slide 28; setara konvolusi dengan h = [1, -1]).

    pad='nan'  : panjang N, y[0] tidak terdefinisi -> NaN.
    pad='none' : panjang N-1 (hanya selisih yang terdefinisi).
    """
    x = _as_1d(x)
    if x.size < 2:
        raise ValueError("minimal 2 sampel untuk selisih temporal")
    d = np.diff(x)
    if pad == "none":
        return d
    if pad == "nan":
        return np.concatenate([[np.nan], d])
    raise ValueError("pad harus 'nan' atau 'none'")


def standardize(x, ddof: int = 0) -> np.ndarray:
    """z[n] = (x[n] - mean) / std  (slide 32). Hasil tak berdimensi."""
    x = _as_1d(x)
    s = np.nanstd(x, ddof=ddof)
    if not np.isfinite(s) or s == 0:
        raise ValueError("standar deviasi nol/tidak valid - standardisasi tidak terdefinisi")
    return (x - np.nanmean(x)) / s


def minmax(x) -> np.ndarray:
    x = _as_1d(x)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi == lo:
        raise ValueError("rentang nol - min-max tidak terdefinisi")
    return (x - lo) / (hi - lo)


def pearson(x, z) -> float:
    """Koefisien korelasi Pearson (slide 33). Mengembalikan NaN bila salah satu konstan."""
    x, z = check_compatible(x, z)
    m = np.isfinite(x) & np.isfinite(z)
    if m.sum() < 2:
        return float("nan")
    xm, zm = x[m] - x[m].mean(), z[m] - z[m].mean()
    den = np.sqrt((xm ** 2).sum() * (zm ** 2).sum())
    if den == 0:
        return float("nan")
    return float((xm * zm).sum() / den)


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Korelasi Pearson antar-kolom (kanal)."""
    X = np.asarray(X, float)
    return np.corrcoef(X, rowvar=False)


OPERATIONS = {
    "addition": "y[n] = x[n] + z[n]",
    "subtraction": "y[n] = x[n] - z[n]",
    "multiplication": "y[n] = x[n] * z[n]  (pointwise)",
    "weighted": "y[n] = a*x[n] + b*z[n]",
    "temporal_difference": "y[n] = x[n] - x[n-1]  (channel A only)",
}


def run_operation(op: str, x, z=None, a: float = 1.0, b: float = 1.0, standardize_inputs: bool = False) -> dict:
    """Jalankan satu operasi dan kembalikan hasil + metadata (termasuk peringatan satuan)."""
    warnings: list[str] = []
    x = _as_1d(x)
    zz = None if z is None else _as_1d(z)
    if standardize_inputs:
        x = standardize(x)
        zz = None if zz is None else standardize(zz)
        warnings.append("Input distandardisasi (z-score): hasil tak berdimensi, hanya untuk membandingkan bentuk kurva.")
    else:
        warnings.append("Kanal bersatuan/skala berbeda tidak boleh ditafsirkan sebagai besaran fisik hasil kombinasi langsung "
                        "(satuan kanal tidak terdokumentasi pada dataset).")
    if op == "addition":
        y = add(x, zz)
    elif op == "subtraction":
        y = subtract(x, zz)
    elif op == "multiplication":
        y = multiply(x, zz)
    elif op == "weighted":
        y = weighted(x, zz, a, b)
    elif op == "temporal_difference":
        y = temporal_difference(x)
    else:
        raise ValueError(f"operasi tidak dikenal: {op}")
    corr = float("nan") if zz is None else pearson(x, zz)
    return {"y": y, "x": x, "z": zz, "correlation": corr, "equation": OPERATIONS[op],
            "dimensionless": bool(standardize_inputs), "warnings": warnings}
