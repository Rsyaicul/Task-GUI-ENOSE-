"""Evaluasi filter digital & perbandingan kuantitatif (Phase K9).

Catatan integritas ilmiah:
- Pada data nyata, ground truth sinyal bersih TIDAK diketahui. Metrik selisih terhadap sinyal mentah
  mengukur perubahan sinyal (bukan error terhadap nilai benar).
- ``estimated_snr_db`` memakai asumsi bahwa residual (raw - filtered) adalah derau; asumsi ini
  TIDAK berlaku bila filter mengaburkan tepi/puncak sah.
- Untuk uji kuantitatif terhadap ground truth sejati, gunakan ``synthetic_filter_benchmark`` yang
  terpisah total dari data eksperimen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import digital_filters as DF
import preprocessing as P


def roughness(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size < 2:
        return float("nan")
    return float(np.std(np.diff(x), ddof=1))


def evaluate_filter(raw: np.ndarray, filtered: np.ndarray, seg: P.Segments,
                    Ts: float = 1.0, time_ms: float = 0.0,
                    n_spikes_corrected: int = 0) -> dict:
    """Hitung seluruh metrik perbandingan filter pada satu sinyal."""
    raw = np.asarray(raw, float)
    filt = np.asarray(filtered, float)
    b0, b1 = seg.baseline
    e0, e1 = seg.exposure

    base_raw = raw[b0:b1]
    base_filt = filt[b0:b1]
    y0_raw = float(np.mean(base_raw))
    y0_filt = float(np.mean(base_filt))

    exp_raw = raw[e0:e1] - y0_raw
    exp_filt = filt[e0:e1] - y0_filt

    k_raw = int(np.argmax(np.abs(exp_raw)))
    k_filt = int(np.argmax(np.abs(exp_filt)))
    peak_raw = float(exp_raw[k_raw])
    peak_filt = float(exp_filt[k_filt])

    auc_raw = float(np.trapezoid(exp_raw, dx=Ts))
    auc_filt = float(np.trapezoid(exp_filt, dx=Ts))

    slope_raw = float(np.max(np.gradient(raw[e0:e1], Ts)))
    slope_filt = float(np.max(np.gradient(filt[e0:e1], Ts)))

    r_raw = roughness(raw)
    r_filt = roughness(filt)

    residual = raw - filt
    res_power = float(np.mean(residual ** 2))
    sig_power = float(np.mean((filt - np.mean(filt)) ** 2))
    est_snr = float(10.0 * np.log10(sig_power / res_power)) if res_power > 1e-24 and sig_power > 0 else float("nan")

    return {
        "mean": float(np.mean(filt)),
        "baseline_std_raw": float(np.std(base_raw, ddof=1)) if base_raw.size > 1 else float("nan"),
        "baseline_std_filtered": float(np.std(base_filt, ddof=1)) if base_filt.size > 1 else float("nan"),
        "exposure_rms": float(np.sqrt(np.mean(exp_filt ** 2))),
        "roughness_ratio": float(r_filt / r_raw) if r_raw > 0 else float("nan"),
        "peak_amplitude_raw": peak_raw,
        "peak_amplitude_filtered": peak_filt,
        "peak_amplitude_change": float(peak_filt - peak_raw),
        "peak_amplitude_change_pct": float(100.0 * (peak_filt - peak_raw) / abs(peak_raw)) if abs(peak_raw) > 1e-12 else float("nan"),
        "peak_time_raw_s": float(k_raw * Ts),
        "peak_time_filtered_s": float(k_filt * Ts),
        "peak_time_shift_s": float((k_filt - k_raw) * Ts),
        "auc_raw": auc_raw,
        "auc_filtered": auc_filt,
        "auc_change": float(auc_filt - auc_raw),
        "auc_change_pct": float(100.0 * (auc_filt - auc_raw) / abs(auc_raw)) if abs(auc_raw) > 1e-12 else float("nan"),
        "max_slope_raw": slope_raw,
        "max_slope_filtered": slope_filt,
        "max_slope_change": float(slope_filt - slope_raw),
        "rmsd_vs_raw": float(np.sqrt(res_power)),
        "estimated_snr_db": est_snr,
        "n_spikes_corrected": int(n_spikes_corrected),
        "time_ms": float(time_ms),
    }


def compare_filters(x: np.ndarray, seg: P.Segments, methods: list[dict] | None = None,
                    fs: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Bandingkan beberapa konfigurasi filter pada sinyal yang sama."""
    if methods is None:
        methods = [
            {"label": "MA (w=11)", "method": "moving_average", "params": {"window": 11}},
            {"label": "Gaussian (sigma=3)", "method": "gaussian", "params": {"sigma": 3.0}},
            {"label": "Median (w=5)", "method": "median", "params": {"window": 5}},
            {"label": "Hampel (w=11, 3s)", "method": "hampel", "params": {"window": 11, "n_sigma": 3.0}},
            {"label": "Savitzky-Golay (21,2)", "method": "savgol", "params": {"window": 21, "polyorder": 2}},
            {"label": "FIR Hamming (61, 0.05Hz)", "method": "fir_lowpass", "params": {"numtaps": 61, "cutoff_hz": 0.05}},
            {"label": "Butterworth (4, 0.03Hz, zp)", "method": "butterworth", "params": {"order": 4, "cutoff_hz": 0.03, "zero_phase": True}},
            {"label": "Trimmed Mean (w=5, kausal)", "method": "trimmed_mean", "params": {"window": 5, "trim": 1, "causal": True}},
        ]
    rows = []
    signals = {}
    for item in methods:
        label = item.get("label", item["method"])
        res = DF.run_filter(x, item["method"], item.get("params"), fs=fs)
        m = evaluate_filter(x, res["y"], seg, Ts=1.0 / fs, time_ms=res["time_ms"],
                            n_spikes_corrected=int(res["indices_corrected"].size))
        m["label"] = label
        m["method"] = item["method"]
        m["linear"] = res["linear"]
        m["delay_samples"] = res["delay_samples"]
        rows.append(m)
        signals[label] = res["y"]
    return pd.DataFrame(rows), signals


def synthetic_filter_benchmark(seed: int = 42) -> pd.DataFrame:
    """Uji kuantitatif filter pada sinyal sintetis dengan ground truth diketahui (terpisah dari data nyata)."""
    rng = np.random.default_rng(seed)
    N = 1000
    t = np.arange(N, dtype=float)
    clean = np.zeros(N)
    # Respons eksponensial orde satu pada t=180..540 lalu pulih
    on = (t >= 180) & (t < 540)
    clean[on] = 100.0 * (1.0 - np.exp(-(t[on] - 180.0) / 25.0))
    off = t >= 540
    clean[off] = clean[539] * np.exp(-(t[off] - 539.0) / 60.0)

    noise = rng.normal(0.0, 2.0, size=N)
    spikes = np.zeros(N)
    spike_idx = [100, 300, 450, 700]
    spikes[spike_idx] = [80.0, -90.0, 120.0, -75.0]
    noisy = clean + noise + spikes

    configs = [
        ("Moving Average (11)", "moving_average", {"window": 11}),
        ("Gaussian (sigma=3)", "gaussian", {"sigma": 3.0}),
        ("Median (5)", "median", {"window": 5}),
        ("Hampel (11, 3s)", "hampel", {"window": 11, "n_sigma": 3.0}),
        ("Savitzky-Golay (21, 2)", "savgol", {"window": 21, "polyorder": 2}),
        ("Butterworth (4, 0.05Hz, zp)", "butterworth", {"order": 4, "cutoff_hz": 0.05, "zero_phase": True}),
    ]
    rows = []
    for label, method, params in configs:
        y = DF.run_filter(noisy, method, params, fs=1.0)["y"]
        rmse_true = float(np.sqrt(np.mean((y - clean) ** 2)))
        mae_spikes = float(np.mean(np.abs(y[spike_idx] - clean[spike_idx])))
        rows.append({
            "label": label, "method": method,
            "rmse_vs_ground_truth": rmse_true,
            "mae_at_spike_positions": mae_spikes,
            "max_abs_error": float(np.max(np.abs(y - clean))),
        })
    return pd.DataFrame(rows)
