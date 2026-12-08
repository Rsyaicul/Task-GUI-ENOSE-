"""Visualisasi ilmiah E-NOSE SIGNAL LAB (Phase V: 26 grafik laporan).

Ketentuan wajib:
- Background putih bersih (``facecolor='white'``).
- Resolusi minimal 300 DPI untuk PNG.
- Label sumbu jelas dengan satuan terverifikasi (atau 'raw units' jika satuan fisik tidak terdokumentasi).
- Legend, grid halus, judul dan caption informatif.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import convolution as CV
import digital_filters as DF
import preprocessing as PP
import spectral_analysis as SA

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
})

DPI = 300


def _save(fig, out_dir: Path, filename: str, caption: str = ""):
    if caption:
        fig.text(0.5, 0.01, caption, ha="center", fontsize=7.5, color="#475569")
        fig.tight_layout(rect=[0, 0.035, 1, 1])
    else:
        fig.tight_layout()
    p = out_dir / filename
    fig.savefig(p, dpi=DPI, format="png")
    plt.close(fig)
    return p


def fig01_dataset_quality(inv_df: pd.DataFrame, cqual_df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    b_counts = inv_df.groupby(["batch", "valid_for_modeling"]).size().unstack(fill_value=0)
    b_counts.plot(kind="bar", stacked=True, ax=axes[0], color=["#EF4444", "#0284C7"])
    axes[0].set_title("Recording Validity by Batch")
    axes[0].set_xlabel("Batch")
    axes[0].set_ylabel("Number of Recordings")
    axes[0].legend(["Excluded", "Valid for modeling"], frameon=True)
    axes[0].grid(True, axis="y", alpha=0.25)

    gas = cqual_df[cqual_df["category"] == "gas_sensor"]
    axes[1].bar(gas["channel_id"], gas["sample_and_hold_frac"] * 100, color="#0D9488", width=0.75)
    axes[1].set_title("Consecutive Identical Samples (Sample-and-Hold) per Gas Channel")
    axes[1].set_xlabel("Gas Channel")
    axes[1].set_ylabel("Repeated Pairs (%)")
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    axes[1].grid(True, axis="y", alpha=0.25)
    return _save(fig, out_dir, "01_dataset_quality_overview.png",
                 f"Source: {len(inv_df)} recordings | 39 gas channels (G01-G39)")


def fig02_raw_sensor_response(rec, proc: PP.ProcessedRecording, out_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for j, col in [(7, "#0284C7"), (12, "#0D9488"), (27, "#D97706")]:
        ax.plot(rec.time_s, rec.data[:, j], label=C.channel_name(j), color=col, linewidth=1.2)
    seg = proc.segments
    ax.axvspan(seg.baseline[0], seg.baseline[1], color="#94A3B8", alpha=0.18, label="Baseline (P14)")
    ax.axvspan(seg.exposure[0], seg.exposure[1], color="#38BDF8", alpha=0.12, label="Exposure (P15)")
    ax.set_title(f"Raw Sensor Response with Measurement Phases — {rec.recording_id}")
    ax.set_xlabel("Time (s) [nominal Ts = 1 s]")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(ncol=3, frameon=True)
    ax.grid(True, alpha=0.25)
    return _save(fig, out_dir, "02_raw_sensor_response.png",
                 f"Source: {rec.recording_id} | Phases from device state codes P13/P14/P15/P18")


def fig03_baseline_comparison(rec, ch_idx: int, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
    methods = ["none", "difference", "relative", "zscore"]
    titles = ["None (Clean)", "Difference: y[n] - y0", "Relative: (y[n] - y0) / y0", "Z-score (dimensionless)"]
    for ax, m, t in zip(axes.flat, methods, titles):
        pr = PP.process_recording(rec, baseline_method=m, detect=False)
        ax.plot(rec.time_s, pr.corrected[:, ch_idx], color="#0284C7", linewidth=1.2)
        ax.axvspan(pr.segments.baseline[0], pr.segments.baseline[1], color="#94A3B8", alpha=0.2)
        ax.set_title(t)
        ax.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Value (raw / normalized)")
    axes[1, 0].set_ylabel("Value (raw / normalized)")
    fig.suptitle(f"Baseline Correction Comparison — {rec.recording_id} ({C.channel_name(ch_idx)})", fontweight="bold")
    return _save(fig, out_dir, "03_baseline_correction_comparison.png",
                 f"Source: {rec.recording_id} | Channel: {C.channel_name(ch_idx)}")


def fig04_signal_operations(rec, ch_a: int, ch_b: int, out_dir: Path):
    import signal_operations as SO
    xa = PP.process_recording(rec, baseline_method="none", detect=False).clean[:, ch_a]
    xb = PP.process_recording(rec, baseline_method="none", detect=False).clean[:, ch_b]
    za, zb = SO.standardize(xa), SO.standardize(xb)
    r = SO.pearson(za, zb)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
    axes[0, 0].plot(rec.time_s, za, label=f"{C.channel_name(ch_a)} (z)", color="#475569")
    axes[0, 0].plot(rec.time_s, zb, label=f"{C.channel_name(ch_b)} (z)", color="#0284C7", alpha=0.85)
    axes[0, 0].set_title(f"Standardized Inputs (Pearson r = {r:.3f})")
    axes[0, 0].legend(frameon=True)
    axes[0, 1].plot(rec.time_s, SO.add(za, zb), color="#0D9488")
    axes[0, 1].set_title("Addition: zA[n] + zB[n]")
    axes[1, 0].plot(rec.time_s, SO.subtract(za, zb), color="#D97706")
    axes[1, 0].set_title("Subtraction: zA[n] - zB[n]")
    axes[1, 1].plot(rec.time_s, SO.multiply(za, zb), color="#7C3AED")
    axes[1, 1].set_title("Pointwise Multiplication: zA[n] * zB[n]")
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    fig.suptitle(f"Basic Signal Operations (Dimensionless) — {rec.recording_id}", fontweight="bold")
    return _save(fig, out_dir, "04_signal_operations.png",
                 f"Source: {rec.recording_id} | Channels: {C.channel_name(ch_a)}, {C.channel_name(ch_b)}")


def fig05_06_convolution(rec, ch_idx: int, out_dir: Path):
    x = PP.process_recording(rec, baseline_method="none", detect=False).clean[:, ch_idx]
    kernels = {
        "MA (M=15)": CV.moving_average_kernel(15),
        "MA (M=41)": CV.moving_average_kernel(41),
        "Gaussian (sigma=5)": CV.gaussian_kernel(5.0),
        "SavGol (21, p=2)": CV.savgol_coeffs(21, 2),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for lbl, h in kernels.items():
        axes[0].plot(np.arange(h.size) - (h.size - 1) / 2, h, label=lbl, linewidth=1.3)
        resp = CV.kernel_frequency_response(h, fs=1.0, n_points=512)
        axes[1].plot(resp["freq_hz"], np.maximum(resp["magnitude_db"], -80), label=lbl, linewidth=1.3)
    axes[0].set_title("Convolution Kernels (Time Domain)")
    axes[0].set_xlabel("Sample Offset k")
    axes[0].set_ylabel("Weight h[k]")
    axes[0].legend(frameon=True)
    axes[0].grid(True, alpha=0.25)
    axes[1].set_title("Kernel Magnitude Response |H(f)|")
    axes[1].set_xlabel("Frequency (Hz, fs = 1 Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].legend(frameon=True)
    axes[1].grid(True, alpha=0.25)
    p5 = _save(fig, out_dir, "05_convolution_kernel_comparison.png", "Linear-phase symmetric kernels")

    # Fig 06: convolution output + edge effect
    fig2, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rec.time_s, x, label="Raw/Clean", color="#94A3B8", linewidth=1.0)
    ax.plot(rec.time_s, CV.convolve_same_boundary(x, kernels["MA (M=41)"], "zero"),
            label="MA (M=41, zero-pad edge drop)", color="#EF4444", linewidth=1.3, linestyle="--")
    ax.plot(rec.time_s, CV.convolve_same_boundary(x, kernels["MA (M=41)"], "reflect"),
            label="MA (M=41, reflect-pad)", color="#0284C7", linewidth=1.4)
    ax.plot(rec.time_s, CV.convolve_same_boundary(x, kernels["SavGol (21, p=2)"], "odd"),
            label="SavGol (21, p=2, odd-pad)", color="#0D9488", linewidth=1.4)
    ax.set_title(f"Convolution Output & Edge Padding Comparison — {rec.recording_id} ({C.channel_name(ch_idx)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    p6 = _save(fig2, out_dir, "06_convolution_output.png",
               f"Source: {rec.recording_id} | Zero-padding pulls edges toward 0")
    return p5, p6


def fig07_14_filters(rec_spike, ch_spike: int, rec_std, ch_std: int, cmp_df: pd.DataFrame, out_dir: Path):
    # 07: Spike removal on recording with impulsive dropout (20220419-siqingfunan-100ppm-1, G31)
    x_sp = PP.process_recording(rec_spike, baseline_method="none", detect=False).clean[:, ch_spike]
    t_sp = rec_spike.time_s
    win = slice(80, 220)
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(t_sp[win], x_sp[win], label="Raw (with impulsive dropout)", color="#64748B", linewidth=1.1)
    ax.plot(t_sp[win], DF.median_filter(x_sp, 7)[win], label="Median (w=7)", color="#0284C7", linewidth=1.5)
    ax.plot(t_sp[win], DF.hampel_filter(x_sp, 11, 3.0).y[win], label="Hampel (w=11, 3 sigma)", color="#D97706", linewidth=1.3, linestyle="--")
    ax.set_title(f"Impulsive Dropout Removal — {rec_spike.recording_id} ({C.channel_name(ch_spike)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "07_spike_removal.png", f"Source: {rec_spike.recording_id} | Zoom t=80..220 s")

    # 08: Moving average comparison
    x = PP.process_recording(rec_std, baseline_method="none", detect=False).clean[:, ch_std]
    t = rec_std.time_s
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(t, x, label="Raw/Clean", color="#94A3B8", linewidth=1.0)
    for w, c in [(5, "#0284C7"), (11, "#0D9488"), (21, "#D97706"), (41, "#DC2626")]:
        ax.plot(t, DF.moving_average(x, w), label=f"MA w={w}", color=c, linewidth=1.2)
    ax.set_title(f"Moving Average Window Comparison — {rec_std.recording_id} ({C.channel_name(ch_std)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "08_moving_average_comparison.png")

    # 09: Median vs Hampel vs Trimmed Mean
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(t_sp[win], x_sp[win], label="Raw", color="#94A3B8", linewidth=1.0)
    ax.plot(t_sp[win], DF.median_filter(x_sp, 5)[win], label="Median (w=5)", color="#0284C7", linewidth=1.4)
    ax.plot(t_sp[win], DF.hampel_filter(x_sp, 9, 3.0).y[win], label="Hampel (w=9, 3s)", color="#0D9488", linewidth=1.4)
    ax.plot(t_sp[win], DF.trimmed_mean_filter(x_sp, 5, 1, True)[win], label="Trimmed Mean (w=5, Class_test)", color="#D97706", linewidth=1.3, linestyle=":")
    ax.set_title(f"Non-Linear Filter Comparison — {rec_spike.recording_id} ({C.channel_name(ch_spike)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "09_median_hampel_comparison.png", "Non-linear filters: no LTI frequency response")

    # 10: Savitzky-Golay comparison
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(t, x, label="Raw/Clean", color="#94A3B8", linewidth=1.0)
    for w, p, c in [(11, 2, "#0284C7"), (21, 2, "#0D9488"), (31, 3, "#D97706")]:
        ax.plot(t, DF.savgol_filter(x, w, p), label=f"SG (w={w}, p={p})", color=c, linewidth=1.3)
    ax.set_title(f"Savitzky-Golay Smoothing Comparison — {rec_std.recording_id} ({C.channel_name(ch_std)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "10_savgol_comparison.png")

    # 11: FIR response (magnitude, phase, group delay)
    r_fir = DF.frequency_response("fir_lowpass", {"numtaps": 61, "cutoff_hz": 0.05, "window": "hamming"}, fs=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].plot(r_fir["freq_hz"], np.maximum(r_fir["magnitude_db"], -100), color="#0284C7")
    axes[0].set_title("FIR Magnitude (dB)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("|H| (dB)")
    axes[1].plot(r_fir["freq_hz"], r_fir["phase_rad"], color="#0D9488")
    axes[1].set_title("FIR Phase (rad)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[2].plot(r_fir["freq_hz"], r_fir["group_delay_samples"], color="#D97706")
    axes[2].set_title("Group Delay (samples)")
    axes[2].set_xlabel("Frequency (Hz)")
    for a in axes:
        a.grid(True, alpha=0.25)
    fig.suptitle("FIR Windowed-Sinc Low-Pass (Hamming, M=61, fc=0.05 Hz)", fontweight="bold")
    _save(fig, out_dir, "11_fir_response.png", "Constant group delay = (M-1)/2 = 30 samples")

    # 12: Butterworth response
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for order, c in [(2, "#0284C7"), (4, "#0D9488"), (6, "#DC2626")]:
        rb = DF.frequency_response("butterworth", {"order": order, "cutoff_hz": 0.05, "zero_phase": False}, fs=1.0)
        axes[0].plot(rb["freq_hz"], np.maximum(rb["magnitude_db"], -100), label=f"Order {order}", color=c)
        axes[1].plot(rb["freq_hz"], rb["group_delay_samples"], label=f"Order {order}", color=c)
    axes[0].set_title("Butterworth Magnitude (fc = 0.05 Hz)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("|H| (dB)")
    axes[0].legend(frameon=True)
    axes[1].set_title("Butterworth Group Delay")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Group Delay (samples)")
    axes[1].legend(frameon=True)
    for a in axes:
        a.grid(True, alpha=0.25)
    _save(fig, out_dir, "12_butterworth_response.png")

    # 13: Causal vs zero-phase
    y_causal = DF.butterworth(x, order=4, cutoff_hz=0.02, fs=1.0, zero_phase=False)
    y_zp = DF.butterworth(x, order=4, cutoff_hz=0.02, fs=1.0, zero_phase=True)
    fig, ax = plt.subplots(figsize=(10, 4.3))
    zwin = slice(160, 420)
    ax.plot(t[zwin], x[zwin], label="Raw/Clean", color="#94A3B8", linewidth=1.0)
    ax.plot(t[zwin], y_causal[zwin], label="Causal sosfilt (delayed)", color="#EF4444", linewidth=1.4)
    ax.plot(t[zwin], y_zp[zwin], label="Offline Zero-Phase sosfiltfilt", color="#0284C7", linewidth=1.4)
    ax.set_title(f"Causal vs Zero-Phase Butterworth (order=4, fc=0.02 Hz) — {rec_std.recording_id}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sensor Output (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "13_causal_vs_zero_phase.png", "sosfiltfilt is offline non-causal (zero phase shift)")

    # 14: Filter performance comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].barh(cmp_df["label"], cmp_df["roughness_ratio"], color="#0284C7")
    axes[0].set_title("Roughness Ratio (lower = smoother)")
    axes[0].set_xlabel("std(diff(filtered)) / std(diff(raw))")
    axes[0].grid(True, axis="x", alpha=0.25)
    axes[1].barh(cmp_df["label"], cmp_df["peak_amplitude_change_pct"].abs(), color="#0D9488")
    axes[1].set_title("|Peak Amplitude Change| (%)")
    axes[1].set_xlabel("|Delta Peak| (%)")
    axes[1].grid(True, axis="x", alpha=0.25)
    fig.suptitle(f"Filter Performance Comparison — {rec_std.recording_id} ({C.channel_name(ch_std)})", fontweight="bold")
    _save(fig, out_dir, "14_filter_performance_comparison.png")


def fig15_18_spectral(rec, ch_idx: int, out_dir: Path):
    x = PP.process_recording(rec, baseline_method="none", detect=False).clean[:, ch_idx]
    xf = DF.savgol_filter(x, 21, 2)
    sp_r = SA.amplitude_spectrum(x, fs=1.0, window="hann", detrend="constant")
    sp_f = SA.amplitude_spectrum(xf, fs=1.0, window="hann", detrend="constant")

    # 15: FFT raw vs filtered
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.semilogy(sp_r["freq_hz"], np.maximum(sp_r["amplitude"], 1e-6), label="Raw (Hann)", color="#64748B", linewidth=1.1)
    ax.semilogy(sp_f["freq_hz"], np.maximum(sp_f["amplitude"], 1e-6), label="Filtered SavGol (21,2)", color="#0284C7", linewidth=1.3)
    ax.set_title(f"One-Sided FFT Amplitude Spectrum — {rec.recording_id} ({C.channel_name(ch_idx)})")
    ax.set_xlabel("Frequency (Hz, fs = 1 Hz)")
    ax.set_ylabel("Amplitude (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "15_fft_raw_vs_filtered.png", f"N={sp_r['n_data']}, df={sp_r['df_resolution_hz']:.5f} Hz")

    # 16: Window comparison
    fig, ax = plt.subplots(figsize=(10, 4.3))
    for wn, c in [("rectangular", "#64748B"), ("hann", "#0284C7"), ("hamming", "#0D9488"), ("blackman", "#D97706")]:
        sp = SA.amplitude_spectrum(x, fs=1.0, window=wn, detrend="constant")
        ax.semilogy(sp["freq_hz"], np.maximum(sp["amplitude"], 1e-6), label=wn.capitalize(), color=c, linewidth=1.1)
    ax.set_title(f"Windowing & Spectral Leakage Comparison — {rec.recording_id} ({C.channel_name(ch_idx)})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (raw units)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "16_window_comparison.png", "Pointwise windowing reduces sidelobe leakage")

    # 17: Welch PSD
    pw_r = SA.welch_psd(x, fs=1.0, nperseg=256, overlap=0.5, window="hann")
    pw_f = SA.welch_psd(xf, fs=1.0, nperseg=256, overlap=0.5, window="hann")
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.semilogy(pw_r["freq_hz"], np.maximum(pw_r["psd"], 1e-9), label="Raw Welch PSD", color="#64748B")
    ax.semilogy(pw_f["freq_hz"], np.maximum(pw_f["psd"], 1e-9), label="SavGol (21,2) Welch PSD", color="#0284C7")
    ax.set_title(f"Welch Power Spectral Density (nperseg=256, 50% overlap) — {rec.recording_id}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (raw units^2 / Hz)")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "17_welch_psd.png")

    # 18: Sample-and-hold analysis
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].step(rec.time_s[:60], x[:60], where="post", color="#0284C7", linewidth=1.4)
    hs = SA.hold_statistics(x)
    axes[0].set_title(f"First 60 Samples ({hs['repeat_fraction']*100:.1f}% consecutive repeats)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Sensor Output (raw units)")
    axes[0].grid(True, alpha=0.25)
    f_grid = np.linspace(0, 0.5, 256)
    for L, c in [(2, "#0284C7"), (3, "#0D9488"), (4, "#D97706")]:
        axes[1].plot(f_grid, SA.hold_attenuation(f_grid, L, 1.0), label=f"Hold L={L}", color=c)
    axes[1].set_title("Theoretical Sample-and-Hold Sinc Attenuation")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("|H_hold(f)|")
    axes[1].legend(frameon=True)
    axes[1].grid(True, alpha=0.25)
    _save(fig, out_dir, "18_sample_and_hold_analysis.png")


def fig19_feature_illustration(rec, ch_idx: int, out_dir: Path):
    pr = PP.process_recording(rec, baseline_method="difference", detect=False)
    y = DF.savgol_filter(pr.corrected[:, ch_idx], 21, 2)
    seg = pr.segments
    e0, e1 = seg.exposure
    ex = y[e0:e1]
    k_pk = int(np.argmax(np.abs(ex)))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rec.time_s, y, color="#0284C7", linewidth=1.5, label="Baseline-corrected + SavGol")
    ax.axvspan(seg.baseline[0], seg.baseline[1], color="#94A3B8", alpha=0.2, label="Baseline (P14)")
    ax.axvspan(e0, e1, color="#38BDF8", alpha=0.1, label="Exposure (P15)")
    ax.axvspan(max(e0, e1 - 40), e1, color="#0D9488", alpha=0.2, label="Steady-state tail (40 s)")
    ax.fill_between(rec.time_s[e0:e1], 0, ex, color="#38BDF8", alpha=0.18, label="AUC")
    ax.scatter([rec.time_s[e0 + k_pk]], [ex[k_pk]], color="#EF4444", zorder=5, s=60, label="Absolute Peak")
    ax.set_title(f"Feature Extraction Illustration — {rec.recording_id} ({C.channel_name(ch_idx)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Delta Response (raw units)")
    ax.legend(ncol=2, frameon=True)
    ax.grid(True, alpha=0.25)
    return _save(fig, out_dir, "19_feature_extraction_illustration.png")


def fig20_22_pca(pca_raw: dict, pca_filt: dict, pca_comp: dict, out_dir: Path):
    def _plot_pca(res, fname, title, caption=""):
        pts = pd.DataFrame(res["points"])
        fig, ax = plt.subplots(figsize=(9.5, 6.0))
        chems = sorted(pts["chemical"].unique())
        cmap = plt.get_cmap("tab20", len(chems))
        for i, ch in enumerate(chems):
            for b, mk in [(1, "o"), (2, "^")]:
                sub = pts[(pts["chemical"] == ch) & (pts["batch"] == b)]
                if sub.empty:
                    continue
                lbl = f"{ch} (B{b})" if b == 1 else None
                ax.scatter(sub["pc1"], sub["pc2"], color=cmap(i), marker=mk, s=34, alpha=0.8,
                           edgecolors="white" if b == 1 else "black", linewidths=0.4, label=lbl)
        ev = res["explained_variance_ratio"]
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.5, title="Chemicals (o=B1, ^=B2)")
        return _save(fig, out_dir, fname, caption)

    _plot_pca(pca_raw, "20_pca_before_filtering.png", "PCA Before Filtering (Raw Baseline-Corrected Features)",
              f"n={pca_raw['n_samples']}, features={pca_raw['n_features']}")
    _plot_pca(pca_filt, "21_pca_after_filtering.png", "PCA After Savitzky-Golay Filtering",
              f"n={pca_filt['n_samples']}, features={pca_filt['n_features']}")
    _plot_pca(pca_comp, "22_pca_after_drift_compensation.png", "PCA After Ratio Drift Compensation",
              f"n={pca_comp['n_samples']}, features={pca_comp['n_features']}")


def fig23_24_silhouette(sil_before: pd.DataFrame, sil_after: pd.DataFrame, out_dir: Path):
    df_s = sil_before[sil_before["silhouette"].notna()].sort_values("silhouette", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    colors = ["#0D9488" if v < 0.15 else ("#F59E0B" if v < 0.35 else "#EF4444") for v in df_s["silhouette"]]
    ax.barh(df_s["chemical"], df_s["silhouette"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Cross-Batch Silhouette Coefficient Ranking per Chemical (Filtered Features)")
    ax.set_xlabel("Silhouette Coefficient (Batch 1 vs Batch 2)")
    ax.grid(True, axis="x", alpha=0.25)
    _save(fig, out_dir, "23_silhouette_ranking.png",
          "Higher silhouette = stronger batch separation (larger drift), NOT better sensor performance")

    merged = pd.merge(
        sil_before[["chemical", "silhouette"]].rename(columns={"silhouette": "before"}),
        sil_after[["chemical", "silhouette"]].rename(columns={"silhouette": "after"}),
        on="chemical",
    ).dropna().sort_values("before", ascending=True)
    y = np.arange(len(merged))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(y - h / 2, merged["before"], height=h, label="Before Compensation", color="#EF4444", alpha=0.85)
    ax.barh(y + h / 2, merged["after"], height=h, label="After Compensation", color="#0284C7", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["chemical"])
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_title("Cross-Batch Silhouette: Before vs After Drift Compensation")
    ax.legend(frameon=True)
    ax.grid(True, axis="x", alpha=0.25)
    _save(fig, out_dir, "24_silhouette_before_after.png")


def fig25_26_classification(clf_res: dict, out_dir: Path):
    exps = clf_res["experiments"]
    labels = [e["experiment"].replace("batch1_to_batch2_", "B1->B2 ").replace("_", " ") for e in exps]
    accs = [e["accuracy"] * 100 for e in exps]
    f1s = [e["f1_macro"] * 100 for e in exps]
    y = np.arange(len(labels))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.barh(y - h / 2, accs, height=h, label="Accuracy (%)", color="#0284C7")
    ax.barh(y + h / 2, f1s, height=h, label="Macro F1 (%)", color="#0D9488")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Score (%)")
    ax.set_title(f"Classification Performance Across Drift Scenarios ({clf_res['model'].upper()})")
    ax.legend(frameon=True)
    ax.grid(True, axis="x", alpha=0.25)
    _save(fig, out_dir, "25_cross_batch_accuracy_comparison.png",
          f"Honest protocol: target_cal={clf_res['split_counts']['target_cal_b2']}, target_eval={clf_res['split_counts']['target_eval_b2']}")

    # 26: Confusion matrix (low-sil compensated)
    low_exp = next((e for e in exps if "low_sil" in e["experiment"]), exps[3])
    cm = np.asarray(low_exp["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    lbls = low_exp["labels"]
    ax.set_xticks(range(len(lbls)))
    ax.set_yticks(range(len(lbls)))
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_yticklabels(lbls, fontsize=8)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {low_exp['experiment']} (Acc={low_exp['accuracy']*100:.1f}%)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7.5)
    _save(fig, out_dir, "26_confusion_matrix.png")
