"""Ekstraksi fitur respons per rekaman dan per kanal (Modul Bab 5.1 hal. cetak 22; Bab 3.6 hal. cetak 15).

Fitur dihitung dari SINYAL ANALISIS s[n] (sinyal setelah koreksi baseline) pada segmen paparan
(fase P15). Satu rekaman = satu sampel eksperimen; baris waktu BUKAN sampel independen.

Definisi relatif baseline: base_ref = mean(s di interval baseline) (~0 untuk koreksi 'difference'/'relative').
"Energi" adalah energi matematis sum(s^2)*Ts, bukan energi fisik (joule).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import digital_filters as DF
import preprocessing as P
import spectral_analysis as SA

# ---------------------------------------------------------------------------------------
# Kamus fitur
# ---------------------------------------------------------------------------------------

TIME_FEATURES = ["mean_response", "max_response", "min_response", "positive_peak", "negative_peak",
                 "absolute_peak", "peak_time_s", "steady_state", "auc", "max_slope", "min_slope", "rms",
                 "std", "energy", "rise_time_10_90_s"]
CORE_FEATURES = ["mean_response", "max_response", "min_response", "auc", "max_slope"]

# nama alias pada config.toml
_ALIAS = {"mean": "mean_response", "delta_max": "max_response", "delta_min": "min_response",
          "auc": "auc", "max_slope": "max_slope"}


def freq_feature_names(n_bins: int) -> list[str]:
    return [f"dft_mag_{k}" for k in range(n_bins)] + ["spectral_centroid_hz", "band_power", "dominant_freq_hz"]


FEATURE_INFO = {
    "mean_response": ("Rata-rata respons selama paparan relatif baseline", "satuan kanal", "time", True),
    "max_response": ("Perubahan maksimum terhadap baseline (max s di paparan - base_ref)", "satuan kanal", "time", True),
    "min_response": ("Perubahan minimum terhadap baseline (min s di paparan - base_ref)", "satuan kanal", "time", True),
    "positive_peak": ("max(0, max_response)", "satuan kanal", "time", True),
    "negative_peak": ("min(0, min_response)", "satuan kanal", "time", True),
    "absolute_peak": ("max |s - base_ref| di paparan", "satuan kanal", "time", True),
    "peak_time_s": ("Waktu puncak mutlak sejak awal paparan", "s", "time", False),
    "steady_state": ("Rata-rata N sampel terakhir fase paparan - base_ref (Class_test.py baris 192-193)", "satuan kanal", "time", True),
    "auc": ("Luas di bawah kurva (s - base_ref) selama paparan, aturan trapesium", "satuan kanal x s", "time", True),
    "max_slope": ("Maksimum np.gradient(s)/Ts di paparan", "satuan kanal / s", "time", True),
    "min_slope": ("Minimum np.gradient(s)/Ts di paparan", "satuan kanal / s", "time", True),
    "rms": ("sqrt(mean((s-base_ref)^2)) di paparan", "satuan kanal", "time", True),
    "std": ("Simpangan baku s di paparan", "satuan kanal", "time", True),
    "energy": ("sum((s-base_ref)^2)*Ts - energi MATEMATIS, bukan joule", "satuan kanal^2 x s", "time", False),
    "rise_time_10_90_s": ("Waktu naik 10-90% puncak (hanya bila respons cukup monoton & puncak >> derau baseline)", "s", "time", False),
    "spectral_centroid_hz": ("Pusat massa spektrum (tanpa DC)", "Hz", "frequency", False),
    "band_power": ("Daya pita 0,005-0,1 Hz dari |X|^2/N^2", "satuan kanal^2", "frequency", False),
    "dominant_freq_hz": ("Frekuensi non-DC dominan (NaN bila tidak menonjol >3x median)", "Hz", "frequency", False),
}


def feature_dictionary(n_bins: int = 5) -> pd.DataFrame:
    rows = []
    for k, (d, u, dom, ratio) in FEATURE_INFO.items():
        rows.append(dict(feature=k, definition=d, unit=u, domain=dom, core=k in CORE_FEATURES,
                         suitable_for_ratio_scaling=ratio))
    for k in range(n_bins):
        rows.append(dict(feature=f"dft_mag_{k}", definition=f"|X[{k}]|/N dari DFT rect pada (s-base_ref) segmen paparan",
                         unit="satuan kanal", domain="frequency", core=False, suitable_for_ratio_scaling=True))
    return pd.DataFrame(rows)


def resolve_feature_list(feature_set: str = "core", n_bins: int = 5) -> list[str]:
    if feature_set == "core":
        return list(CORE_FEATURES)
    if feature_set == "time":
        return list(TIME_FEATURES)
    if feature_set == "frequency":
        return freq_feature_names(n_bins)
    if feature_set == "combined":
        return list(TIME_FEATURES) + freq_feature_names(n_bins)
    raise ValueError("feature_set harus 'core', 'time', 'frequency', atau 'combined'")


# ---------------------------------------------------------------------------------------
# Rise time
# ---------------------------------------------------------------------------------------


def rise_time_10_90(resp: np.ndarray, Ts: float, baseline_noise_std: float, min_snr: float = 5.0,
                    monotone_tol: float = 0.2) -> float:
    """Waktu naik 10-90% menuju puncak mutlak. NaN bila definisinya tidak valid:
    - puncak < min_snr x derau baseline (ambang tak bermakna),
    - ambang 10%/90% tidak tercapai sebelum puncak,
    - respons tidak monoton (penurunan > monotone_tol x |puncak| antara t10 dan t90).
    resp = s - base_ref pada segmen paparan.
    """
    resp = np.asarray(resp, float)
    if resp.size < 5 or not np.all(np.isfinite(resp)):
        return float("nan")
    kp = int(np.argmax(np.abs(resp)))
    peak = resp[kp]
    if peak == 0 or not np.isfinite(baseline_noise_std) or abs(peak) < min_snr * max(baseline_noise_std, 1e-12):
        return float("nan")
    z = resp / peak                               # puncak -> +1
    pre = z[:kp + 1]
    i10 = np.flatnonzero(pre >= 0.1)
    i90 = np.flatnonzero(pre >= 0.9)
    if i10.size == 0 or i90.size == 0:
        return float("nan")
    a, b = int(i10[0]), int(i90[0])
    if b <= a:
        return float("nan")
    seg = z[a:b + 1]
    if np.any(np.maximum.accumulate(seg) - seg > monotone_tol):
        return float("nan")
    return float((b - a) * Ts)


# ---------------------------------------------------------------------------------------
# Fitur satu kanal
# ---------------------------------------------------------------------------------------


def channel_features(s: np.ndarray, seg: P.Segments, Ts: float = 1.0, steady_tail: int = 40,
                     feature_list: list[str] | None = None, n_bins: int = 5) -> dict:
    """Hitung fitur dari sinyal analisis s (panjang N). Kembalikan dict fitur (NaN bila tidak valid)."""
    feature_list = feature_list or list(CORE_FEATURES)
    s = np.asarray(s, float)
    b0, b1 = seg.baseline
    e0, e1 = seg.exposure
    out = {f: float("nan") for f in feature_list}
    if e1 - e0 < 5 or b1 - b0 < 2:
        return out
    bseg, ex = s[b0:b1], s[e0:e1]
    if not (np.all(np.isfinite(bseg)) and np.all(np.isfinite(ex))):
        return out
    base_ref = float(bseg.mean())
    r = ex - base_ref
    need = set(feature_list)
    t = np.arange(r.size) * Ts
    grad = np.gradient(ex, Ts)
    vals = {}
    vals["mean_response"] = float(r.mean())
    vals["max_response"] = float(r.max())
    vals["min_response"] = float(r.min())
    vals["positive_peak"] = float(max(0.0, r.max()))
    vals["negative_peak"] = float(min(0.0, r.min()))
    kabs = int(np.argmax(np.abs(r)))
    vals["absolute_peak"] = float(abs(r[kabs]))
    vals["peak_time_s"] = float(t[kabs])
    tail = max(1, min(int(steady_tail), r.size))
    vals["steady_state"] = float(r[-tail:].mean())
    vals["auc"] = float(np.trapezoid(r, dx=Ts))
    vals["max_slope"] = float(grad.max())
    vals["min_slope"] = float(grad.min())
    vals["rms"] = float(np.sqrt(np.mean(r ** 2)))
    vals["std"] = float(ex.std(ddof=1)) if ex.size > 1 else float("nan")
    vals["energy"] = float(np.sum(r ** 2) * Ts)
    if "rise_time_10_90_s" in need:
        noise = float(np.std(np.diff(bseg)) / np.sqrt(2)) if bseg.size > 2 else float("nan")
        vals["rise_time_10_90_s"] = rise_time_10_90(r, Ts, noise)
    if any(f.startswith("dft_mag") or f in ("spectral_centroid_hz", "band_power", "dominant_freq_hz") for f in need):
        vals.update(SA.spectral_features(r, 1.0 / Ts, n_bins=n_bins))
    for f in feature_list:
        if f in vals:
            out[f] = vals[f]
    return out


# ---------------------------------------------------------------------------------------
# Tabel fitur seluruh rekaman
# ---------------------------------------------------------------------------------------


def apply_filter_chain(x: np.ndarray, chain: list[dict] | None, fs: float = 1.0) -> np.ndarray:
    """Terapkan rantai filter berurutan, mis. [{'method':'median','window':5},{'method':'savgol',...}]."""
    y = np.asarray(x, float)
    for step in chain or []:
        p = {k: v for k, v in step.items() if k != "method"}
        y = DF.run_filter(y, step["method"], p, fs)["y"]
    return y


def recording_feature_row(proc: P.ProcessedRecording, rec, channels: list[int], feature_list: list[str],
                          Ts: float = 1.0, steady_tail: int = 40, n_bins: int = 5,
                          filter_chain: list[dict] | None = None, baseline_method: str = "difference",
                          cfg: dict | None = None) -> dict:
    """Satu baris fitur untuk satu rekaman. Filter diterapkan pada sinyal 'clean' SEBELUM koreksi baseline."""
    cfg = cfg or C.load_config()
    row: dict = {}
    for j in channels:
        name = C.channel_name(j)
        x = proc.clean[:, j]
        if not np.all(np.isfinite(x[proc.segments.baseline[0]:proc.segments.exposure[1]])):
            for f in feature_list:
                row[f"{name}__{f}"] = float("nan")
            continue
        if filter_chain:
            xf = x.copy()
            ok = np.isfinite(xf)
            if not ok.all():            # NaN pada pemulihan: isi sementara dengan nilai terakhir valid agar filter jalan
                xf = pd.Series(xf).ffill().bfill().to_numpy()
            xf = apply_filter_chain(xf, filter_chain, 1.0 / Ts)
            xf[~ok] = np.nan
        else:
            xf = x
        bc = P.baseline_correct(xf, proc.segments.baseline, baseline_method,
                                float(cfg["preprocessing"]["relative_min_abs_baseline"]))
        feats = channel_features(bc["y"], proc.segments, Ts, steady_tail, feature_list, n_bins)
        for f, v in feats.items():
            row[f"{name}__{f}"] = v
    return row


def metadata_row(rec, proc: P.ProcessedRecording) -> dict:
    return {
        "recording_id": rec.recording_id, "batch": rec.batch, "chemical_key": rec.chemical_key,
        "chemical": rec.chemical, "label": rec.label, "concentration": rec.concentration,
        "repetition": rec.repetition, "n_samples": rec.n_samples,
        "n_saturated_rows": int(proc.sat_mask.sum()),
        "n_long_saturation_runs": len(proc.sat_info["long_runs"]),
        "n_gas_channels_valid": int(proc.channel_valid[C.N_ENV:].sum()),
        "n_spikes_detected": int(sum(len(v) for v in proc.spikes.values())),
    }


def build_feature_table(recs, procs: list[P.ProcessedRecording], channels: list[int], feature_set: str = "core",
                        filter_chain: list[dict] | None = None, baseline_method: str = "difference",
                        Ts: float = 1.0, cfg: dict | None = None, include_ids: set | None = None) -> pd.DataFrame:
    cfg = cfg or C.load_config()
    n_bins = int(cfg["features"]["dft_bins"])
    tail = int(cfg["phases"]["steady_state_tail"])
    flist = resolve_feature_list(feature_set, n_bins)
    rows = []
    for rec, proc in zip(recs, procs):
        if include_ids is not None and rec.recording_id not in include_ids:
            continue
        r = metadata_row(rec, proc)
        r.update(recording_feature_row(proc, rec, channels, flist, Ts, tail, n_bins, filter_chain,
                                       baseline_method, cfg))
        rows.append(r)
    return pd.DataFrame(rows)


METADATA_COLUMNS = ["recording_id", "batch", "chemical_key", "chemical", "label", "concentration", "repetition",
                    "n_samples", "n_saturated_rows", "n_long_saturation_runs", "n_gas_channels_valid",
                    "n_spikes_detected"]
EXTRA_META_COLUMNS = ["included_in_modeling", "exclusion_reason", "duplicate_group"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Kolom prediktor = kolom bernama KANAL__FITUR. Metadata TIDAK pernah dianggap fitur."""
    return [c for c in df.columns if "__" in c]
