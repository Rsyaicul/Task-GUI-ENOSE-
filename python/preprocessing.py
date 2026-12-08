"""Preprocessing sinyal e-nose (Modul Bab 1.2, persamaan 1.1-1.2, hal. cetak 2).

Model:  y[n] = (c*h)[n] + d[n] + v[n] + s[n]

Tahap: pemilihan kanal -> penanganan nilai tidak valid (-5000 / NaN / Inf) -> pemeriksaan timestamp ->
deteksi spike/dropout -> segmentasi fase (baseline/paparan/pemulihan) -> koreksi baseline -> normalisasi.

Prinsip audit trail: data mentah TIDAK pernah diubah. Tiap fungsi bekerja pada salinan dan
mengembalikan masker/indeks perubahan. Versi mentah, bersih, dan terkoreksi disimpan terpisah.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import medfilt

import config as C

# Kode keadaan perangkat pada kolom ke-5 berkas mentah (diverifikasi pada audit: urutan P13->P14->P15->P18
# pada seluruh rekaman). Pemetaan makna fase mengikuti ptime=[2,1,6,0,15] menit pada Class_test.py baris 183.
STATE_TO_PHASE = {"P13": "preparation", "P14": "baseline", "P15": "exposure", "P18": "recovery"}

BASELINE_METHODS = ("none", "difference", "relative", "zscore")

SATURATION_CODE = -5000.0


@dataclass
class Segments:
    """Batas fase sebagai pasangan indeks [start, stop) pada deret sampel."""
    preparation: tuple[int, int]
    baseline: tuple[int, int]
    exposure: tuple[int, int]
    recovery: tuple[int, int]
    source: str                      # 'state_codes' | 'config'
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"preparation": list(self.preparation), "baseline": list(self.baseline),
                "exposure": list(self.exposure), "recovery": list(self.recovery),
                "source": self.source, "warnings": self.warnings}


# ---------------------------------------------------------------------------------------
# Segmentasi fase
# ---------------------------------------------------------------------------------------


def segments_from_config(n: int, cfg: dict | None = None) -> Segments:
    """Batas fase berbasis indeks sampel dari config.toml ([phases]); Ts nominal 1 s -> detik == indeks."""
    cfg = cfg or C.load_config()
    ph = cfg["phases"]
    b0, b1 = int(ph["baseline_start"]), int(ph["baseline_end"])
    e0, e1 = int(ph["exposure_start"]), int(ph["exposure_end"])
    w = []
    if e1 > n:
        w.append(f"rekaman (N={n}) lebih pendek dari akhir paparan terkonfigurasi ({e1}); dipotong")
    e1 = min(e1, n)
    return Segments((0, b0), (b0, min(b1, n)), (e0 if e0 < e1 else e1, e1), (e1, n), "config", w)


def segments_from_states(states: list[str], n: int | None = None) -> Segments | None:
    """Segmentasi dari kode keadaan P13/P14/P15/P18. Mengembalikan None bila urutan tidak lengkap."""
    if not states:
        return None
    n = n or len(states)
    first: dict[str, int] = {}
    for i, s in enumerate(states):
        first.setdefault(s, i)
    need = ["P13", "P14", "P15", "P18"]
    if any(k not in first for k in need):
        return None
    i13, i14, i15, i18 = (first[k] for k in need)
    if not (i13 <= i14 < i15 < i18 <= n):
        return None
    return Segments((i13, i14), (i14, i15), (i15, i18), (i18, n), "state_codes")


def get_segments(states: list[str] | None, n: int, mode: str = "state", cfg: dict | None = None) -> Segments:
    """mode='state' (default): dari kode keadaan, fallback ke config. mode='config': indeks dari config.toml."""
    if mode == "state":
        s = segments_from_states(states or [], n)
        if s is not None:
            return s
        s = segments_from_config(n, cfg)
        s.warnings.append("kode keadaan tidak lengkap - memakai batas fase dari config.toml")
        return s
    if mode == "config":
        return segments_from_config(n, cfg)
    raise ValueError("mode segmentasi harus 'state' atau 'config'")


# ---------------------------------------------------------------------------------------
# Nilai tidak valid, dropout, saturasi
# ---------------------------------------------------------------------------------------


def saturation_row_mask(X: np.ndarray, gas_slice: slice = slice(C.N_ENV, None), tol: float = 1.0) -> np.ndarray:
    """Baris di mana SELURUH kanal gas bernilai sekitar -5000 (kode gangguan komunikasi/sensor tak terbaca)."""
    X = np.asarray(X, float)
    return (np.abs(X[:, gas_slice] - SATURATION_CODE) <= tol).all(axis=1)


def code_mask(X: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """Masker per-elemen kandidat kode gangguan (|x + 5000| <= tol). Nilai negatif lain TIDAK dianggap tidak valid."""
    return np.abs(np.asarray(X, float) - SATURATION_CODE) <= tol


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Daftar (start, length) run True pada masker 1-D."""
    m = np.asarray(mask, bool)
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return [(int(a), int(b - a)) for a, b in zip(s, e)]


def classify_invalid_runs(mask: np.ndarray, long_run_min: int = 10) -> dict:
    """Bedakan dropout impulsif singkat (run < long_run_min; dapat diperbaiki) dari saturasi berkepanjangan."""
    rr = runs(mask)
    short = [(s, l) for s, l in rr if l < long_run_min]
    long_ = [(s, l) for s, l in rr if l >= long_run_min]
    return {"short_runs": short, "long_runs": long_, "n_short_samples": int(sum(l for _, l in short)),
            "n_long_samples": int(sum(l for _, l in long_))}


def interpolate_invalid(x: np.ndarray, bad: np.ndarray, max_gap: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolasi linear untuk run tak valid dengan panjang <= max_gap.

    Return (x_clean, repaired_idx, remaining_bad_mask). Run lebih panjang dibiarkan NaN (tidak diperbaiki).
    Run di tepi (tanpa tetangga valid pada satu sisi) diisi nilai valid terdekat bila pendek.
    """
    x = np.asarray(x, float).copy()
    bad = np.asarray(bad, bool).copy()
    repaired = []
    remaining = np.zeros_like(bad)
    n = x.size
    for s, l in runs(bad):
        if l > max_gap:
            x[s:s + l] = np.nan
            remaining[s:s + l] = True
            continue
        lo, hi = s - 1, s + l
        if lo >= 0 and hi < n and not bad[lo] and not bad[hi]:
            x[s:s + l] = np.interp(np.arange(s, s + l), [lo, hi], [x[lo], x[hi]])
        elif lo >= 0 and not bad[lo]:
            x[s:s + l] = x[lo]
        elif hi < n and not bad[hi]:
            x[s:s + l] = x[hi]
        else:
            x[s:s + l] = np.nan
            remaining[s:s + l] = True
            continue
        repaired.extend(range(s, s + l))
    return x, np.asarray(repaired, int), remaining


def detect_spikes(x: np.ndarray, window: int = 7, k: float = 10.0, valid: np.ndarray | None = None,
                  min_frac_range: float = 0.0) -> dict:
    """Deteksi spike impulsif: |x - median_w(x)| > max(k * sigma_d, min_frac_range * rentang_p5_p95).

    sigma_d = 1,4826*MAD(diff)/sqrt(2), diestimasi dari selisih orde-1 (stabil terhadap sample-and-hold dan
    tren/langkah lambat), bukan dari residual median (yang bisa nol pada sinyal berulang).
    min_frac_range > 0 menambah syarat amplitudo relatif terhadap rentang sinyal (membedakan dropout
    besar dari kelebihan derau statistik). Sampel tidak valid dilewati.
    """
    x = np.asarray(x, float)
    ok = np.isfinite(x) if valid is None else (np.asarray(valid, bool) & np.isfinite(x))
    idx_ok = np.flatnonzero(ok)
    if idx_ok.size < window + 3:
        return {"indices": np.array([], int), "sigma_d": float("nan"), "n": 0}
    xs = x[idx_ok]
    med = medfilt(xs, window)
    d = np.diff(xs)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)
    if sigma == 0:
        sigma = 1.2533 * np.mean(np.abs(d - np.mean(d))) / np.sqrt(2.0)
    if not sigma > 0:
        return {"indices": np.array([], int), "sigma_d": 0.0, "n": 0}
    half = window // 2
    thr = k * sigma
    if min_frac_range > 0:
        thr = max(thr, min_frac_range * float(np.percentile(xs, 95) - np.percentile(xs, 5)))
    flag = np.abs(xs - med) > thr
    flag[:half] = False          # tepi: medfilt zero-padded -> tidak dapat dipercaya
    flag[-half:] = False
    return {"indices": idx_ok[flag], "sigma_d": float(sigma), "n": int(flag.sum())}


# ---------------------------------------------------------------------------------------
# Timestamp
# ---------------------------------------------------------------------------------------


def check_timestamps(time_s: np.ndarray, nominal: float = 1.0) -> dict:
    """Periksa keseragaman timestamp (resolusi 1 s pada berkas). Mengembalikan statistik dan jumlah anomali."""
    t = np.asarray(time_s, float)
    if t.size < 2 or not np.all(np.isfinite(t)):
        return {"ok": False, "reason": "timestamp tidak lengkap", "n_dup": 0, "n_gap": 0, "n_backward": 0,
                "dt_median": float("nan"), "dt_mean": float("nan")}
    d = np.diff(t)
    return {"ok": True, "dt_median": float(np.median(d)), "dt_mean": float(np.mean(d)),
            "n_dup": int((d == 0).sum()), "n_gap": int((d > nominal * 1.5).sum()),
            "n_backward": int((d < 0).sum()), "max_gap_s": float(d.max()),
            "span_s": float(t[-1] - t[0]),
            "uniform": bool(np.all(d == nominal))}


# ---------------------------------------------------------------------------------------
# Koreksi baseline dan normalisasi
# ---------------------------------------------------------------------------------------


def baseline_value(x: np.ndarray, seg: tuple[int, int]) -> float:
    """y0 = rata-rata sinyal dalam interval baseline [start, stop). NaN bila tidak tersedia."""
    s, e = seg
    if e <= s or s < 0 or e > x.size:
        return float("nan")
    v = x[s:e]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def baseline_correct(x, seg: tuple[int, int], method: str = "difference", min_abs_baseline: float = 1e-6) -> dict:
    """Koreksi baseline (Modul pers. 1.2).

    none       : y
    difference : y[n] - y0
    relative   : (y[n] - y0)/y0   -- tidak valid bila |y0| < min_abs_baseline (kembalikan NaN + peringatan)
    zscore     : (y - mean(y)) / std(y) atas seluruh rekaman (tak berdimensi; hanya untuk analisis bentuk)
    """
    x = np.asarray(x, float)
    if method not in BASELINE_METHODS:
        raise ValueError(f"metode baseline harus salah satu dari {BASELINE_METHODS}")
    warnings: list[str] = []
    y0 = baseline_value(x, seg)
    valid = True
    if method == "none":
        y = x.copy()
    elif method == "zscore":
        s = np.nanstd(x)
        if not np.isfinite(s) or s == 0:
            y = np.full_like(x, np.nan)
            valid = False
            warnings.append("std nol/tidak valid - z-score tidak terdefinisi")
        else:
            y = (x - np.nanmean(x)) / s
    else:
        if not np.isfinite(y0):
            y = np.full_like(x, np.nan)
            valid = False
            warnings.append("baseline tidak tersedia (interval kosong/NaN)")
        elif method == "difference":
            y = x - y0
        else:
            if abs(y0) < min_abs_baseline:
                y = np.full_like(x, np.nan)
                valid = False
                warnings.append(f"|y0|={abs(y0):.3g} < {min_abs_baseline:g}: koreksi relatif tidak valid (pembagian ~0)")
            else:
                y = (x - y0) / y0
                if y0 < 0:
                    warnings.append("y0 negatif: tanda respons relatif terbalik (interpretasi hati-hati)")
    return {"y": y, "y0": y0, "valid": valid, "method": method, "warnings": warnings}


# ---------------------------------------------------------------------------------------
# Pipeline satu rekaman
# ---------------------------------------------------------------------------------------


@dataclass
class ProcessedRecording:
    recording_id: str
    raw: np.ndarray                  # (N, C) tidak diubah
    clean: np.ndarray                # (N, C) kode -5000 pendek diinterpolasi; run panjang = NaN
    corrected: np.ndarray            # (N, C) setelah koreksi baseline
    segments: Segments
    sat_mask: np.ndarray             # (N,) baris saturasi/dropout kode
    sat_info: dict
    repaired_rows: np.ndarray
    spikes: dict                     # channel_index -> indeks spike
    baseline_values: np.ndarray      # y0 per kanal
    channel_valid: np.ndarray        # (C,) bool: kanal valid untuk rekaman ini
    invalid_reason: str
    warnings: list
    dropouts: dict = field(default_factory=dict)   # spike besar (>=25% rentang p5-p95 dan >10 sigma_d)


def process_recording(rec, baseline_method: str = "difference", seg_mode: str = "state",
                      long_run_min: int = 10, max_gap: int = 10, cfg: dict | None = None,
                      detect: bool = True) -> ProcessedRecording:
    cfg = cfg or C.load_config()
    X = np.asarray(rec.data, float)
    n, c = X.shape
    seg = get_segments(rec.states, n, seg_mode, cfg)
    warns = list(seg.warnings)
    nonfinite = ~np.isfinite(X)
    sat = saturation_row_mask(X, tol=float(cfg["dataset"]["saturation_tol"]))
    cls = classify_invalid_runs(sat, long_run_min)
    clean = X.copy()
    repaired_rows = np.array([], int)
    channel_valid = np.ones(c, bool)
    reason = ""
    bad_total = sat[:, None] | nonfinite
    for j in range(c):
        xj, rep, remaining = interpolate_invalid(X[:, j], bad_total[:, j] if j >= C.N_ENV else nonfinite[:, j], max_gap=max_gap)
        clean[:, j] = xj
        if j == C.N_ENV:
            repaired_rows = rep
    # Kanal E (lingkungan) tidak ikut saturasi gas: baris saturasi pada E tetap nilai asli
    if cls["long_runs"]:
        reason = f"saturasi/dropout kode -5000 panjang: {cls['long_runs']}"
        warns.append(reason)
    # Validitas: kanal tidak valid bila terdapat NaN pada interval baseline/paparan setelah perbaikan
    s0, s1 = seg.baseline[0], seg.exposure[1]
    for j in range(c):
        if not np.all(np.isfinite(clean[s0:s1, j])):
            channel_valid[j] = False
    spikes = {}
    dropouts = {}
    if detect:
        for j in range(C.N_ENV, c):
            ok = np.isfinite(clean[:, j])
            r = detect_spikes(clean[:, j], valid=ok)
            if r["n"]:
                spikes[j] = r["indices"].tolist()
            r2 = detect_spikes(clean[:, j], valid=ok, min_frac_range=0.25)
            if r2["n"]:
                dropouts[j] = r2["indices"].tolist()
    corrected = np.full_like(clean, np.nan)
    y0s = np.full(c, np.nan)
    for j in range(c):
        r = baseline_correct(clean[:, j], seg.baseline, baseline_method,
                             float(cfg["preprocessing"]["relative_min_abs_baseline"]))
        corrected[:, j] = r["y"]
        y0s[j] = r["y0"]
        if not r["valid"]:
            channel_valid[j] = False
    return ProcessedRecording(rec.recording_id, X, clean, corrected, seg, sat, cls, repaired_rows, spikes, y0s,
                              channel_valid, reason, warns, dropouts)


def selected_gas_columns(exclude: list[int] | None = None) -> list[int]:
    """Indeks kolom gas (7..45) kecuali yang dikecualikan secara eksplisit (dan terdokumentasi)."""
    ex = set(exclude or [])
    return [j for j in range(C.N_ENV, C.N_NUMERIC) if j not in ex]


def clean_signal_stage(
    raw_values: np.ndarray,
    invalid_policy: str = "interpolate_short",
    despike_method: str = "none",
    despike_window: int = 7,
    despike_k: float = 6.0,
    despike_min_frac: float = 0.03,
    baseline_method: str = "none",
    baseline_seg: tuple[int, int] | None = None,
    linear_detrend: bool = False,
    max_gap: int = 10,
    handle_saturation_code: bool = True,
) -> dict:
    """Tahap 2 eksplisit: Raw -> Cleaned (audit & perbaikan sebelum filter digital).

    Urutan ilmiah wajib:
      1. Deteksi & perbaikan nilai tidak valid (-5000 / NaN / Inf) pada salinan mentah.
      2. Deteksi & pembersihan spike impulsif (mad_spike / hampel / median) sebelum filter LTI.
      3. Opsional detrend linear & koreksi baseline (difference / relative / zscore).
    Mengembalikan jejak audit lengkap tanpa pernah menimpa nilai mentah asli.
    """
    import pandas as pd
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy import signal

    x_orig = np.asarray(raw_values, dtype=np.float64).copy()
    if x_orig.ndim != 1 or x_orig.size < 2:
        raise ValueError("Sinyal minimal 2 sampel 1-D untuk tahap cleaning.")

    n = x_orig.size
    nonfinite_mask = ~np.isfinite(x_orig)
    sat_mask = code_mask(x_orig, tol=1.0) if handle_saturation_code else np.zeros(n, dtype=bool)
    bad_mask = nonfinite_mask | sat_mask
    invalid_idx = np.flatnonzero(bad_mask)
    warnings: list[str] = []

    if np.all(nonfinite_mask):
        raise ValueError("Seluruh sampel kanal bernilai non-finit (NaN/Inf).")

    # Sinyal tampilan mentah: pertahankan nilai saturasi (-5000) & spike agar terlihat jelas,
    # hanya isi NaN/Inf sementara untuk serialisasi grafik yang aman.
    raw_display = x_orig.copy()
    if np.any(nonfinite_mask):
        raw_display = pd.Series(raw_display).ffill().bfill().to_numpy(dtype=np.float64)
        warnings.append(f"{int(nonfinite_mask.sum())} sampel NaN/Inf terdeteksi pada sinyal mentah.")
    if np.any(sat_mask):
        warnings.append(f"{int(sat_mask.sum())} sampel kode gangguan/saturasi (-5000) terdeteksi.")

    inv_policy = str(invalid_policy or "interpolate_short").lower()
    repaired_inv_idx: list[int] = []
    remaining_long_bad = 0
    if inv_policy == "interpolate_short":
        x_inv, rep_arr, rem_mask = interpolate_invalid(x_orig, bad_mask, max_gap=max_gap)
        repaired_inv_idx = [int(i) for i in rep_arr]
        remaining_long_bad = int(rem_mask.sum())
        if np.any(~np.isfinite(x_inv)):
            x_inv = pd.Series(x_inv).ffill().bfill().to_numpy(dtype=np.float64)
            warnings.append(
                f"{remaining_long_bad} sampel gangguan panjang (> {max_gap}) diisi ffill/bfill agar tahap filter tetap stabil."
            )
    elif inv_policy == "ffill_bfill":
        x_tmp = x_orig.copy()
        x_tmp[bad_mask] = np.nan
        repaired_inv_idx = [int(i) for i in invalid_idx]
        x_inv = pd.Series(x_tmp).ffill().bfill().to_numpy(dtype=np.float64)
    elif inv_policy == "none":
        x_inv = raw_display.copy()
    else:
        raise ValueError(f"invalid_policy tidak dikenal: {invalid_policy}")

    # Tahap 2B: Pembersihan spike impulsif sebelum filter linear
    dsp_method = str(despike_method or "none").lower()
    w_odd = int(despike_window)
    if w_odd % 2 == 0:
        w_odd = max(3, w_odd - 1)
    w_odd = min(w_odd, n if n % 2 == 1 else max(3, n - 1))
    x_despiked = x_inv.copy()
    spike_idx: list[int] = []

    if dsp_method != "none" and w_odd >= 3 and n >= 5:
        half = w_odd // 2
        xp = np.pad(x_inv, (half, half), mode="reflect")
        wins = sliding_window_view(xp, w_odd)
        loc_med = np.median(wins, axis=1)

        if dsp_method == "mad_spike":
            res_sp = detect_spikes(
                x_inv, window=w_odd, k=float(despike_k),
                min_frac_range=float(despike_min_frac),
            )
            idx_sp = res_sp["indices"]
            if idx_sp.size > 0:
                x_despiked[idx_sp] = loc_med[idx_sp]
                spike_idx = [int(i) for i in idx_sp]
        elif dsp_method == "hampel":
            mad = np.median(np.abs(wins - loc_med[:, None]), axis=1)
            sigma = 1.4826 * mad
            zero_mad = sigma <= 1e-12
            if np.any(zero_mad):
                sigma[zero_mad] = 1.2533 * np.mean(np.abs(wins[zero_mad] - loc_med[zero_mad, None]), axis=1)
            valid_sig = sigma > 1e-12
            flag = valid_sig & (np.abs(x_inv - loc_med) > float(despike_k) * sigma)
            if np.any(flag):
                x_despiked[flag] = loc_med[flag]
                spike_idx = [int(i) for i in np.flatnonzero(flag)]
        elif dsp_method == "median":
            diff_flag = np.abs(x_inv - loc_med) > 1e-12
            x_despiked = loc_med.copy()
            spike_idx = [int(i) for i in np.flatnonzero(diff_flag)]
        else:
            raise ValueError(f"despike_method tidak dikenal: {despike_method}")

    # Tahap 2C: Opsional detrend linear & koreksi baseline
    x_cleaned = x_despiked.copy()
    active_steps: list[str] = []
    if len(repaired_inv_idx) > 0:
        active_steps.append(f"invalid:{inv_policy}({len(repaired_inv_idx)})")
    if dsp_method != "none":
        active_steps.append(f"despike:{dsp_method}({len(spike_idx)})")

    if bool(linear_detrend) and n >= 3:
        x_cleaned = signal.detrend(x_cleaned, type="linear")
        active_steps.append("detrend:linear")

    bm = str(baseline_method or "none").lower()
    if bm != "none":
        seg_use = baseline_seg if baseline_seg is not None else (0, min(n, max(5, n // 10)))
        bc = baseline_correct(x_cleaned, seg_use, method=bm)
        warnings.extend(bc["warnings"])
        if bc["valid"] and np.all(np.isfinite(bc["y"])):
            x_cleaned = bc["y"]
            active_steps.append(f"baseline:{bm}")

    cleaning_delta = raw_display - x_cleaned
    rms_raw = float(np.sqrt(np.mean(raw_display ** 2)))
    rms_cleaned = float(np.sqrt(np.mean(x_cleaned ** 2)))
    rms_removed = float(np.sqrt(np.mean(cleaning_delta ** 2)))

    if n >= 3:
        rough_raw = float(np.std(np.diff(raw_display, n=2))) + 1e-12
        rough_clean = float(np.std(np.diff(x_cleaned, n=2)))
        clean_rough_ratio = float(rough_clean / rough_raw)
    else:
        clean_rough_ratio = 1.0

    ref0 = float(raw_display[0])
    pk_raw = float(np.max(np.abs(raw_display - ref0))) + 1e-12
    pk_clean = float(np.max(np.abs(x_despiked - float(x_despiked[0]))))
    clean_pk_change_pct = float(100.0 * (pk_clean - pk_raw) / pk_raw)

    all_repaired = sorted(set(repaired_inv_idx) | set(spike_idx))
    return {
        "raw": raw_display,
        "cleaned": x_cleaned,
        "cleaned_physical": x_despiked,
        "cleaning_residual": cleaning_delta,
        "warnings": warnings,
        "report": {
            "invalid_policy": inv_policy,
            "despike_method": dsp_method,
            "baseline_method": bm,
            "linear_detrend": bool(linear_detrend),
            "n_nonfinite": int(nonfinite_mask.sum()),
            "n_saturation": int(sat_mask.sum()),
            "n_invalid_repaired": int(len(repaired_inv_idx)),
            "remaining_long_bad": int(remaining_long_bad),
            "n_spikes_removed": int(len(spike_idx)),
            "n_total_cleaned": int(len(all_repaired)),
            "invalid_indices": [int(i) for i in invalid_idx[:300]],
            "spike_indices": [int(i) for i in spike_idx[:300]],
            "repaired_indices": [int(i) for i in all_repaired[:300]],
            "rms_raw": rms_raw,
            "rms_cleaned": rms_cleaned,
            "rms_cleaning_removed": rms_removed,
            "cleaning_roughness_ratio": round(clean_rough_ratio, 4),
            "cleaned_peak_change_pct": round(clean_pk_change_pct, 3),
            "active_steps": active_steps if active_steps else ["passthrough"],
        },
    }
