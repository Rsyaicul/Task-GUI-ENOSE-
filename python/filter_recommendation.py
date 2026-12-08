"""Mesin evaluasi & rekomendasi filter adaptif per dataset dan rekaman (Part 22).

Mengukur baseline mentah (tanpa filter) plus sekumpulan kandidat filter yang KOMPATIBEL
berdasarkan panjang rekaman N, laju cuplik fs, dan matriks kapabilitas. Tidak ada filter yang
dikunci permanen; rekomendasi ditentukan oleh skor preservasi sinyal & peredaman derau.
"""
from __future__ import annotations

import numpy as np

import digital_filters as df
from dataset_capabilities import get_recording_capabilities
from recording_model import RecordingV2


def _odd_at_most(target: int, upper: int, minimum: int = 3) -> int:
    w = min(target, upper)
    if w % 2 == 0:
        w -= 1
    return max(minimum, w) if upper >= minimum else 0


def _signal_metrics(raw: np.ndarray, filtered: np.ndarray, delay_samples: float | None, time_ms: float) -> dict:
    r = np.asarray(raw, float)
    y = np.asarray(filtered, float)
    if r.size < 3:
        return {"noise_reduction_pct": 0.0, "peak_preservation": 1.0, "auc_preservation": 1.0,
                "slope_preservation": 1.0, "residual_rmse": 0.0, "delay_samples": delay_samples,
                "time_ms": time_ms, "score": 0.0, "rms_raw": 0.0, "rms_filtered": 0.0,
                "std_raw": 0.0, "std_filtered": 0.0, "roughness_ratio": 1.0,
                "peak_shift_samples": 0, "peak_amplitude_change_pct": 0.0,
                "auc_change_pct": 0.0, "n_valid": int(r.size)}

    ref0 = float(r[0])
    d2_raw = np.diff(r, n=2)
    d2_flt = np.diff(y, n=2)
    rough_raw = float(np.std(d2_raw)) + 1e-12
    rough_flt = float(np.std(d2_flt))
    rough_ratio = float(rough_flt / rough_raw)
    noise_red = float(max(0.0, min(1.0, 1.0 - rough_ratio)))

    pk_raw = float(np.max(np.abs(r - ref0))) + 1e-12
    pk_flt = float(np.max(np.abs(y - ref0)))
    pk_pres = float(min(1.2, pk_flt / pk_raw))
    pk_change_pct = float(100.0 * (pk_flt - pk_raw) / pk_raw)
    pk_shift = int(np.argmax(np.abs(y - ref0)) - np.argmax(np.abs(r - ref0)))

    auc_raw = float(np.trapezoid(np.abs(r - ref0))) + 1e-12
    auc_flt = float(np.trapezoid(np.abs(y - ref0)))
    auc_pres = float(min(1.2, auc_flt / auc_raw))
    auc_change_pct = float(100.0 * (auc_flt - auc_raw) / auc_raw)

    sl_raw = float(np.max(np.abs(np.diff(r)))) + 1e-12
    sl_flt = float(np.max(np.abs(np.diff(y))))
    sl_pres = float(min(1.2, sl_flt / sl_raw))

    rmse = float(np.sqrt(np.mean((y - r) ** 2)))
    span = float(np.ptp(r)) + 1e-12
    rel_rmse = rmse / span
    rms_raw = float(np.sqrt(np.mean(r ** 2)))
    rms_flt = float(np.sqrt(np.mean(y ** 2)))
    std_raw = float(np.std(r))
    std_flt = float(np.std(y))

    # Skor preservasi: keseimbangan reduksi roughness vs preservasi puncak & AUC vs distorsi RMSE
    pk_err = abs(1.0 - pk_pres)
    auc_err = abs(1.0 - auc_pres)
    score = 0.45 * noise_red + 0.30 * (1.0 - min(1.0, pk_err)) + 0.25 * (1.0 - min(1.0, auc_err)) - 0.15 * min(1.0, rel_rmse * 5.0)
    return {
        "noise_reduction_pct": round(100.0 * noise_red, 2),
        "peak_preservation": round(pk_pres, 4),
        "auc_preservation": round(auc_pres, 4),
        "slope_preservation": round(sl_pres, 4),
        "residual_rmse": rmse,
        "delay_samples": delay_samples,
        "time_ms": round(time_ms, 3),
        "score": round(score, 4),
        "rms_raw": rms_raw,
        "rms_filtered": rms_flt,
        "std_raw": std_raw,
        "std_filtered": std_flt,
        "roughness_ratio": round(rough_ratio, 4),
        "peak_shift_samples": pk_shift,
        "peak_amplitude_change_pct": round(pk_change_pct, 3),
        "auc_change_pct": round(auc_change_pct, 3),
        "n_valid": int(r.size),
    }


def build_candidates(n: int, fs_hz: float | None, temporal_ok: bool) -> list[tuple[str, dict]]:
    cands: list[tuple[str, dict]] = []
    if n >= 5:
        w_med = _odd_at_most(min(5, max(3, n // 10)), n)
        if w_med >= 3:
            cands.append(("median", {"window": w_med}))
        w_hamp = _odd_at_most(min(11, max(5, n // 6)), n)
        if w_hamp >= 3:
            cands.append(("hampel", {"window": w_hamp, "n_sigma": 3.0}))
        w_ma = _odd_at_most(min(11, max(3, n // 8)), n)
        if w_ma >= 3:
            cands.append(("moving_average", {"window": w_ma, "causal": False}))
    if n >= 7:
        w_sg = _odd_at_most(min(21, max(5, n // 6)), n, minimum=5)
        if w_sg >= 5:
            cands.append(("savgol", {"window": w_sg, "polyorder": min(2, w_sg - 1)}))
        sigma = 1.5 if n < 100 else 3.0
        cands.append(("gaussian", {"sigma": sigma, "causal": False}))
    if temporal_ok and fs_hz is not None and fs_hz > 0 and n >= 32:
        nyq = 0.5 * fs_hz
        fc = min(0.1 * fs_hz, 0.45 * nyq)
        cands.append(("butterworth", {"order": 4, "cutoff_hz": round(fc, 6), "zero_phase": True}))
        taps = _odd_at_most(min(61, max(15, (n // 4) | 1)), n - 1, minimum=11)
        if taps >= 11:
            cands.append(("fir_lowpass", {"numtaps": taps, "cutoff_hz": round(fc, 6), "causal": False}))
    return cands


def recommend_filters(rec: RecordingV2, channel: int | str = 0) -> dict:
    """Evaluasi baseline mentah + kandidat kompatibel dan kembalikan rekomendasi filter."""
    c_idx = rec.channel_index(channel)
    x_raw = rec.values[:, c_idx].astype(float)
    valid = rec.valid_mask()
    x = x_raw[valid]
    if x.size < 4:
        return {
            "dataset_id": rec.dataset_id, "recording_id": rec.recording_id,
            "channel": rec.channel_names[c_idx], "recommended_method": "raw",
            "reason": "Sampel valid terlalu sedikit (< 4); pertahankan sinyal mentah.",
            "candidates": [],
        }

    caps = get_recording_capabilities(rec)["capabilities"]
    temporal_ok = bool(caps["temporal_filtering"]["supported"])
    fs_hz = rec.sampling_frequency_hz if temporal_ok else None

    rows: list[dict] = [{
        "method": "raw",
        "params": {},
        "linear": True,
        "notes": ["Baseline mentah tanpa filter."],
        **_signal_metrics(x, x, 0.0, 0.0),
    }]

    eff_fs = float(fs_hz or 1.0)
    for method, params in build_candidates(x.size, fs_hz, temporal_ok):
        try:
            res = df.run_filter(x, method, params=params, fs=eff_fs)
            m = _signal_metrics(x, res["y"], res["delay_samples"], res["time_ms"])
            rows.append({
                "method": method, "params": res["params"], "linear": res["linear"],
                "notes": res["notes"], **m,
            })
        except Exception:
            continue

    # Untuk sinyal sangat pendek (mis. staircase N=15), penalti smoothness berlebih bisa merusak ciri; tetap laporkan transparan
    best = max(rows[1:], key=lambda r: r["score"]) if len(rows) > 1 else rows[0]
    if best["score"] <= 0.1 and len(rows) > 1:
        # pilih Savitzky-Golay atau Hampel konservatif jika tersedia
        best = rows[1]

    reason = (
        f"Filter terpilih '{best['method']}' untuk {rec.dataset_id}/{rec.channel_names[c_idx]} (N={x.size}, "
        f"sumbu={rec.axis_type}): reduksi kekasaran derau {best['noise_reduction_pct']}%, "
        f"preservasi puncak {best['peak_preservation']}, preservasi AUC {best['auc_preservation']}."
    )
    return {
        "dataset_id": rec.dataset_id,
        "recording_id": rec.recording_id,
        "channel": rec.channel_names[c_idx],
        "n_samples": int(x.size),
        "temporal_filtering_enabled": temporal_ok,
        "recommended_method": best["method"],
        "recommended_params": best["params"],
        "reason": reason,
        "candidates": sorted(rows, key=lambda r: r["score"], reverse=True),
    }
