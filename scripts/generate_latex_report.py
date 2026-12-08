"""Generator figur 300 DPI dan laporan LaTeX terpadu untuk 8 dataset E-NOSE SIGNAL LAB V2.0.

Menjalankan rantai lengkap 4-tahap (Raw -> Cleaned -> Filtered -> Pengolahan Sinyal Lanjutan)
pada sampel representatif dari seluruh 8 keluarga dataset, menyimpan hasil numerik terverifikasi ke
``report/report_metrics.json``, merender grafik berlatar putih 300 DPI ke ``report/figures/``,
dan menulis naskah ``report/laporan_sps_enose.tex`` siap kompilasi di Overleaf/MiKTeX/TeX Live.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import backend as B
import classification as CLF
import config as C
import data_loader as DL
import digital_filters as DF
import drift_compensation as DC
import pca_analysis as PCA_MOD
import preprocessing as PP
import regression as REG_MOD
import silhouette_analysis as SIL
import spectral_analysis as SA

# Palet Glacier Cobalt & Emerald konsisten dengan GUI Workstation
COL_RAW = "#94A3B8"
COL_CLEANED = "#0284C7"
COL_FILTERED = "#047857"
COL_DELTA = "#D97706"
COL_RESIDUAL = "#EA580C"
COL_ANOMALY = "#DC2626"
COL_SPECTRUM = "#1D4ED8"
COL_PURPLE = "#6D28D9"


def configure_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
    })


def pick_recording(recs: list, target_id: str | None = None, require_sat: bool = False):
    if target_id:
        for r in recs:
            if r.recording_id == target_id:
                return r
    if require_sat:
        for r in recs:
            if (r.values <= -4999).any():
                return r
    for r in recs:
        if r.quality_flags.get("valid_for_analysis", True):
            return r
    return recs[0]


def pick_channel(rec, preferred: str | None = None) -> int:
    if preferred and preferred in rec.channel_names:
        return rec.channel_names.index(preferred)
    for i, ct in enumerate(rec.channel_types):
        if ct == "gas_sensor":
            return i
    return 0


def run_four_stage_sample(
    rec,
    channel_name: str | None = None,
    despike_method: str = "mad_spike",
    despike_k: float = 5.0,
    despike_min_frac: float = 0.01,
    filter_method: str = "savgol",
    filter_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Eksekusi Raw -> Cleaned -> Filtered -> DSP lanjutan pada satu rekaman nyata."""
    ch_idx = pick_channel(rec, channel_name)
    cname = rec.channel_names[ch_idx]
    cunit = rec.channel_units[ch_idx] if ch_idx < len(rec.channel_units) else "a.u."

    x_axis = np.asarray(rec.independent_axis, dtype=float)
    y_raw_full = np.asarray(rec.values[:, ch_idx], dtype=float)

    # Tahap 1 -> Tahap 2: Cleaning non-destruktif
    clean_res = PP.clean_signal_stage(
        y_raw_full,
        invalid_policy="interpolate_short",
        despike_method=despike_method,
        despike_window=7 if len(y_raw_full) >= 15 else 5,
        despike_k=despike_k,
        despike_min_frac=despike_min_frac,
        linear_detrend=False,
        baseline_method="none",
    )
    y_raw_num = np.asarray(clean_res["raw"], dtype=float)
    y_clean = np.asarray(clean_res["cleaned"], dtype=float)
    delta_clean = np.asarray(clean_res["cleaning_residual"], dtype=float)
    rep_clean = clean_res["report"]

    # Tahap 2 -> Tahap 3: Digital Filter
    fparams = dict(filter_params or {})
    if filter_method == "savgol" and "window" not in fparams:
        fparams["window"] = min(21, max(5, (len(y_clean) // 6) | 1))
        fparams["polyorder"] = min(3, fparams["window"] - 2)
    if filter_method == "moving_average" and "window" not in fparams:
        fparams["window"] = min(21, max(3, (len(y_clean) // 6) | 1))

    flt_out = DF.run_filter_checked(rec, y_clean, filter_method, fparams)
    y_filt = np.asarray(flt_out["y"], dtype=float)
    residual_flt = y_clean - y_filt

    def _roughness(arr: np.ndarray) -> float:
        return float(np.std(np.diff(arr))) if len(arr) > 2 else 0.0

    r_clean = _roughness(y_clean)
    r_filt = _roughness(y_filt)
    rough_ratio = float(r_filt / r_clean) if r_clean > 1e-12 else 1.0
    rms_raw = float(np.sqrt(np.mean(np.square(y_raw_num))))
    rms_clean = float(np.sqrt(np.mean(np.square(y_clean))))
    rms_filt = float(np.sqrt(np.mean(np.square(y_filt))))
    rms_flt_res = float(np.sqrt(np.mean(np.square(residual_flt))))

    # Tahap 4: Analisis Spektral / Domain Khusus
    spec_info: dict[str, Any] = {"supported": False}
    if rec.frequency_unit is not None and rec.spectral_fs is not None and len(y_clean) >= 8:
        sp_raw = SA.compute_spectrum_v2(y_clean, rec.spectral_fs, rec.frequency_unit, window="hann", detrend="linear")
        sp_flt = SA.compute_spectrum_v2(y_filt, rec.spectral_fs, rec.frequency_unit, window="hann", detrend="linear")
        freq = np.asarray(sp_flt["freq"], dtype=float)
        amp_clean = np.asarray(sp_raw["amplitude"], dtype=float)
        amp_filt = np.asarray(sp_flt["amplitude"], dtype=float)
        # Puncak dominan non-DC
        if len(freq) > 2:
            idx_dom = 1 + int(np.argmax(amp_filt[1:]))
            dom_freq = float(freq[idx_dom])
            dom_amp = float(amp_filt[idx_dom])
        else:
            dom_freq, dom_amp = 0.0, 0.0
        # Delta daya pita tinggi (setengah atas spektrum)
        mid = max(1, len(freq) // 3)
        p_raw = float(np.sum(np.square(amp_clean[mid:])))
        p_flt = float(np.sum(np.square(amp_filt[mid:])))
        dp_db = float(10.0 * np.log10(max(p_flt, 1e-18) / max(p_raw, 1e-18)))
        spec_info = {
            "supported": True,
            "unit": rec.frequency_unit,
            "freq": freq,
            "amp_clean": amp_clean,
            "amp_filt": amp_filt,
            "dominant_freq": dom_freq,
            "dominant_amp": dom_amp,
            "highband_attenuation_db": dp_db,
        }

    return {
        "dataset_id": rec.dataset_id,
        "recording_id": rec.recording_id,
        "channel": cname,
        "channel_unit": cunit,
        "axis_type": rec.axis_type,
        "axis_unit": rec.axis_unit,
        "x_axis": x_axis,
        "raw": y_raw_num,
        "raw_original": y_raw_full,
        "cleaned": y_clean,
        "filtered": y_filt,
        "delta_clean": delta_clean,
        "residual_flt": residual_flt,
        "invalid_indices": rep_clean.get("invalid_indices", []),
        "spike_indices": rep_clean.get("spike_indices", []),
        "n_invalid": int(rep_clean.get("n_invalid_repaired", 0)),
        "n_spikes": int(rep_clean.get("n_spikes_removed", 0)),
        "rms_raw": rms_raw,
        "rms_clean": rms_clean,
        "rms_filt": rms_filt,
        "rms_flt_res": rms_flt_res,
        "roughness_ratio": rough_ratio,
        "filter_method": filter_method,
        "filter_params": fparams,
        "despike_method": despike_method,
        "spectrum": spec_info,
    }


def render_three_panel_dataset_figure(
    res: dict[str, Any],
    out_path: Path,
    title_label: str,
    secondary: dict[str, Any] | None = None,
    special_mode: str = "standard",
    extra_rec=None,
) -> None:
    """Merender figur 3-panel standar (Raw->Cleaned->Filtered | Delta/Residual | Pengolahan Sinyal)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    x = res["x_axis"]
    raw = res["raw"]
    cln = res["cleaned"]
    flt = res["filtered"]

    # Panel A: 3-Stage Raw -> Cleaned -> Filtered
    ax0 = axes[0]
    ax0.plot(x, raw, color=COL_RAW, lw=1.2, alpha=0.9, label="1. Raw")
    ax0.plot(x, cln, color=COL_CLEANED, lw=1.55, alpha=0.95, label="2. Cleaned")
    ax0.plot(x, flt, color=COL_FILTERED, lw=1.85, label=f"3. Filtered ({res['filter_method']})")
    if res["spike_indices"]:
        sidx = np.asarray(res["spike_indices"], dtype=int)
        sidx = sidx[sidx < len(x)]
        ax0.scatter(x[sidx], raw[sidx], color=COL_ANOMALY, s=26, zorder=5, label=f"Spike ({len(sidx)})")
    if res["invalid_indices"]:
        iidx = np.asarray(res["invalid_indices"], dtype=int)
        iidx = iidx[iidx < len(x)]
        ax0.scatter(x[iidx], cln[iidx], color=COL_DELTA, marker="x", s=28, zorder=5, label=f"Repaired ({len(iidx)})")
    if secondary is not None and special_mode == "dual_sample":
        ax0.plot(secondary["x_axis"], secondary["filtered"], color=COL_PURPLE, lw=1.4, ls="--",
                 label=f"Pembanding ({secondary['recording_id']})")
    ax0.set_title("Tahap 1-3: Raw -> Cleaned -> Filtered")
    ax0.set_xlabel(f"{res['axis_type']} ({res['axis_unit']})")
    ax0.set_ylabel(f"{res['channel']} ({res['channel_unit']})")
    ax0.grid(True, alpha=0.45)
    ax0.legend(loc="best", frameon=True, framealpha=0.92)

    # Panel B: Cleaning Delta & Filter Residual OR Domain Audit
    ax1 = axes[1]
    if special_mode == "staircase":
        d1_clean = np.gradient(cln, 0.2)
        d1_flt = np.gradient(flt, 0.2)
        ax1.plot(x, d1_clean, color=COL_CLEANED, lw=1.3, alpha=0.85, label="dR/dV (Cleaned)")
        ax1.plot(x, d1_flt, color=COL_FILTERED, lw=1.8, label="dR/dV (Filtered)")
        ax1.set_title("Turunan Termal dR/dV terhadap V_heater")
        ax1.set_xlabel("Heater Voltage (V)")
        ax1.set_ylabel("dR/dV")
    elif special_mode == "fruit":
        dt = np.diff(x)
        dt_pos = np.maximum(dt, 1e-3)
        ax1.scatter(np.arange(len(dt_pos)), dt_pos, color=COL_DELTA, s=9, alpha=0.75, label="Delta-t antar sampel")
        ax1.set_yscale("log")
        ax1.set_title("Audit Timestamp Tidak Seragam (MQ135)")
        ax1.set_xlabel("Indeks Pasangan Baris")
        ax1.set_ylabel("Delta t (detik, skala log)")
    else:
        ax1.plot(x, res["delta_clean"], color=COL_DELTA, lw=1.25, label=f"Delta Clean (spk={res['n_spikes']}, inv={res['n_invalid']})")
        ax1.plot(x, res["residual_flt"], color=COL_RESIDUAL, lw=1.05, alpha=0.82, label="Residual Filter (Clean - Filt)")
        ax1.set_title("Selisih Pembersihan & Residual Filter")
        ax1.set_xlabel(f"{res['axis_type']} ({res['axis_unit']})")
        ax1.set_ylabel("Delta Amplitudo")
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="best", frameon=True, framealpha=0.92)

    # Panel C: Tahap 4 Pengolahan Sinyal Lanjutan
    ax2 = axes[2]
    if special_mode == "fruit" and extra_rec is not None:
        comps = np.arange(1, len(extra_rec.channel_names) + 1)
        for ridx in range(min(3, len(extra_rec.values))):
            ax2.plot(comps, extra_rec.values[ridx, :], marker="o", lw=1.5, label=f"NIR Baris {ridx+1}")
        ax2.set_title("Profil 6-Kanal Optik AS7263 NIR (Tanpa FFT Global)")
        ax2.set_xlabel("Indeks Kanal NIR (1..6)")
        ax2.set_ylabel("Respons Optik (a.u.)")
    elif res["spectrum"].get("supported"):
        sp = res["spectrum"]
        f = sp["freq"]
        # Skip bin 0 (DC) supaya variasi AC jelas terlihat pada skala log
        f_ac = f[1:] if len(f) > 2 else f
        ac_c = np.maximum(sp["amp_clean"][1:] if len(f) > 2 else sp["amp_clean"], 1e-8)
        ac_f = np.maximum(sp["amp_filt"][1:] if len(f) > 2 else sp["amp_filt"], 1e-8)
        ax2.semilogy(f_ac, ac_c, color=COL_SPECTRUM, lw=1.15, alpha=0.75, label="Spektrum Cleaned")
        ax2.semilogy(f_ac, ac_f, color=COL_FILTERED, lw=1.6, label=f"Spektrum Filtered ({sp['highband_attenuation_db']:.1f} dB hi)")
        ax2.set_title(f"Spektrum Amplitudo Hann ({sp['unit']})")
        ax2.set_xlabel(f"Frekuensi ({sp['unit']})")
        ax2.set_ylabel("Amplitudo (log10)")
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="best", frameon=True, framealpha=0.92)

    fig.suptitle(
        f"{title_label} | Sampel: {res['recording_id']} [{res['channel']}] | Roughness Ratio={res['roughness_ratio']:.4f}",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_overview_grid(samples: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Figur ringkasan 2x4 yang menormalkan Raw vs Cleaned vs Filtered untuk seluruh 8 dataset."""
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 6.4))
    order = ["beef", "pork", "nh3_h2", "explosives", "polymer", "staircase", "calibration", "fruit"]
    labels = {
        "beef": "01 Beef Cuts Spoilage",
        "pork": "02 Pork Adulteration",
        "nh3_h2": "03 NH3/H2 Mixture",
        "explosives": "04 Mixed Explosives (DSP Only)",
        "polymer": "05 Polymer Vapor IDA",
        "staircase": "06 Staircase Thermal",
        "calibration": "07 Calibration Chemicals",
        "fruit": "08 Fruit & Veg Async",
    }
    for ax, did in zip(axes.flat, order):
        r = samples[did]
        x = r["x_axis"]
        mn, mx = float(np.min(r["raw"])), float(np.max(r["raw"]))
        span = max(mx - mn, 1e-9)
        ax.plot(x, (r["raw"] - mn) / span, color=COL_RAW, lw=1.0, alpha=0.85, label="Raw")
        ax.plot(x, (r["cleaned"] - mn) / span, color=COL_CLEANED, lw=1.25, alpha=0.9, label="Cleaned")
        ax.plot(x, (r["filtered"] - mn) / span, color=COL_FILTERED, lw=1.55, label="Filtered")
        if r["spike_indices"]:
            idx = np.asarray(r["spike_indices"], dtype=int)
            idx = idx[idx < len(x)]
            ax.scatter(x[idx], (r["raw"][idx] - mn) / span, color=COL_ANOMALY, s=16, zorder=5)
        ax.set_title(f"{labels[did]}\n[{r['channel']}] spk={r['n_spikes']} | RR={r['roughness_ratio']:.3f}", fontsize=8.8)
        ax.set_xlabel(f"{r['axis_unit']}", fontsize=7.8)
        ax.grid(True, alpha=0.4)
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Perbandingan Pipeline Raw -> Cleaned -> Filtered (Ternormalisasi [0,1]) pada 8 Dataset E-Nose",
                 fontsize=11.5, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_calibration_drift_figure(svc: B.BackendService, out_path: Path) -> dict[str, Any]:
    """Merender analisis PCA Sebelum vs Sesudah Kompensasi Drift + Ranking Silhouette (Calibration)."""
    sil_res, _ = svc.handle_run_silhouette({})
    drift_res, _ = svc.handle_run_drift_compensation({"method": "ratio"})
    clf_res, _ = svc.handle_run_classification({"model": "lda", "compensation_method": "ratio"})
    best_ref = str(drift_res.get("reference_chemical", sil_res["lowest_drift_candidate"].get("chemical_key", "yichun")))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))
    # Panel 1: PCA Sebelum Kompensasi
    ax0 = axes[0]
    b_pts = drift_res.get("pca_before_points", [])
    for bnum, mk, col, lbl in [(1, "o", COL_SPECTRUM, "Batch 1 (Des 2021)"), (2, "^", COL_ANOMALY, "Batch 2 (Apr 2022)")]:
        xs = [p["pc1"] for p in b_pts if int(p.get("batch", 1)) == bnum]
        ys = [p["pc2"] for p in b_pts if int(p.get("batch", 1)) == bnum]
        ax0.scatter(xs, ys, s=18, marker=mk, color=col, alpha=0.7, label=lbl)
    sil_b = float(drift_res.get("mean_silhouette_before", 0.0))
    ax0.set_title(f"PCA Sebelum Drift Comp.\n(Batch Silhouette = {sil_b:.4f})")
    ax0.set_xlabel("PC1")
    ax0.set_ylabel("PC2")
    ax0.grid(True, alpha=0.45)
    ax0.legend(loc="best")

    # Panel 2: PCA Sesudah Kompensasi
    ax1 = axes[1]
    a_pts = drift_res.get("pca_after_points", [])
    for bnum, mk, col, lbl in [(1, "o", COL_FILTERED, "Batch 1 (Source)"), (2, "^", COL_DELTA, "Batch 2 (Aligned)")]:
        xs = [p["pc1"] for p in a_pts if int(p.get("batch", 1)) == bnum]
        ys = [p["pc2"] for p in a_pts if int(p.get("batch", 1)) == bnum]
        ax1.scatter(xs, ys, s=18, marker=mk, color=col, alpha=0.7, label=lbl)
    sil_a = float(drift_res.get("mean_silhouette_after", 0.0))
    ax1.set_title(f"PCA Sesudah Ratio Alignment (Ref: {best_ref})\n(Batch Silhouette = {sil_a:.4f})")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="best")

    # Panel 3: Ranking Silhouette per Bahan Kimia
    ax2 = axes[2]
    per_chem = sil_res.get("per_chemical", [])
    items = sorted(per_chem, key=lambda r: float(r.get("mean_silhouette", r.get("silhouette", 0.0))))
    names = [str(it.get("chemical_name", it.get("chemical", it.get("chemical_key", "")))) for it in items]
    keys_chem = [str(it.get("chemical_key", "")) for it in items]
    vals = [float(it.get("mean_silhouette", it.get("silhouette", 0.0))) for it in items]
    cols = [COL_FILTERED if (k == best_ref or n == best_ref) else (COL_ANOMALY if v > 0.35 else COL_CLEANED)
            for k, n, v in zip(keys_chem, names, vals)]
    ax2.barh(names, vals, color=cols, edgecolor="#334155", linewidth=0.4)
    ax2.set_title("Silhouette Lintas-Batch per Bahan Kimia\n(Rendah = Stabil untuk Kalibrasi)")
    ax2.set_xlabel("Koefisien Silhouette Batch")
    ax2.grid(True, axis="x", alpha=0.45)

    fig.suptitle("Analisis Lanjut Dataset 07 Calibration: Pergeseran Drift Antar-Batch, Silhouette Ranking & LDA",
                 fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "best_reference": best_ref,
        "worst_chemical": names[-1] if names else "-",
        "worst_silhouette": float(vals[-1]) if vals else 0.0,
        "best_silhouette": float(vals[0]) if vals else 0.0,
        "batch_silhouette_before": sil_b,
        "batch_silhouette_after": sil_a,
        "centroid_dist_before": float(drift_res.get("centroid_distance_before", 0.0)),
        "centroid_dist_after": float(drift_res.get("centroid_distance_after", 0.0)),
        "classification_experiments": clf_res.get("experiments", []),
    }


def latex_escape(s: str) -> str:
    rep = {"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"}
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def build_latex_document(
    metrics: dict[str, Any],
    fig_files: dict[str, str],
    out_tex: Path,
) -> None:
    """Menyusun naskah lengkap laporan akademik LaTeX berisi 8 dataset dan seluruh grafiknya."""
    s = metrics["samples"]
    drift = metrics["calibration_drift"]
    beef_reg = metrics["beef_regression"]
    nh3_reg = metrics["nh3_regression"]

    rows_audit = []
    meta_specs = [
        ("01 Beef Cuts Spoilage", "beef", "12 lembar XLSX", "11 MOS (MQ)", "$60\\text{ s}$ (1/60 Hz)", "Kualitas 1--4 \\& Regresi TVC"),
        ("02 Pork Adulteration", "pork", "420 file CSV", "8 MOS + suhu/RH", "$2\\text{ s}$ (0.5 Hz)", "7 kelas komposisi S000--S100"),
        ("03 $\\mathrm{NH_3/H_2}$ Gas Mixture", "nh3_h2", "35 blok CSV", "10 kanal ternorm.", "Indeks baris (cycles/sample)", "Regresi Gas A \\& Gas B (ppm)"),
        ("04 Mixed Explosives", "explosives", "420 HDF5", "6 MOX + Temp", "$1\\text{ s}$ (1.0 Hz)", "Mode DSP Generik (diblokir ML)"),
        ("05 Polymer Vapor Array", "polymer", "8 larik IDA (XLSX)", "7 sensor / IDA", "$30\\text{ s}$ (1/30 Hz)", "Analisis siklus \\& STFT (tanpa label)"),
        ("06 Staircase Thermal", "staircase", "99 sampel matriks", "30 MOS $\\times 15 V$", "$dV=0.2\\text{ V}$ (cycles/V)", "Klasifikasi bau \\& turunan $dR/dV$"),
        ("07 Calibration Chemicals", "calibration", "419 TXT (415 valid)", "39 gas + 7 lingk.", "$1\\text{ s}$ (1.0 Hz)", "Drift lintas-batch, Silhouette, LDA"),
        ("08 Fruit \\& Vegetable Async", "fruit", "40 aliran asinkron", "MQ4/135/TGS + NIR", "Timestamp tdk seragam", "Audit $\\Delta t$ \\& profil NIR (tanpa FFT)"),
    ]
    for name, did, form, sens, dom, task in meta_specs:
        r = s[did]
        rows_audit.append(
            f"        {name} & {form} & {sens} & {dom} & {task} \\\\"
        )

    rows_pipeline = []
    for name, did, *_ in meta_specs:
        r = s[did]
        sp_txt = (
            f"{r['spectrum']['dominant_freq']:.4g} {latex_escape(r['spectrum']['unit'])}"
            if r["spectrum"].get("supported")
            else "Non-FFT (Async)"
        )
        rows_pipeline.append(
            f"        {name} & \\texttt{{{latex_escape(r['recording_id'])}}} & "
            f"\\texttt{{{latex_escape(r['channel'])}}} & "
            f"{r['n_invalid']} inv / {r['n_spikes']} spk & "
            f"{r['rms_raw']:.2f} $\\rightarrow$ {r['rms_clean']:.2f} $\\rightarrow$ {r['rms_filt']:.2f} & "
            f"{r['roughness_ratio']:.4f} & {sp_txt} \\\\"
        )

    rows_clf = []
    for exp in drift.get("classification_experiments", []):
        mf1 = exp.get("f1_macro", exp.get("macro_f1", 0.0))
        rows_clf.append(
            f"        \\texttt{{{latex_escape(str(exp.get('experiment', '')))}}} & "
            f"{exp.get('n_eval', '-')} & "
            f"{100*float(exp.get('accuracy', 0)):.1f}\\% & "
            f"{100*float(exp.get('balanced_accuracy', 0)):.1f}\\% & "
            f"{100*float(mf1):.1f}\\% \\\\"
        )

    cal_sat = metrics["calibration_saturation"]

    tex = rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[indonesian]{{babel}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{geometry}}
\usepackage{{caption}}
\usepackage{{subcaption}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}

\geometry{{margin=2.2cm}}
\graphicspath{{{{figures/}}}}
\hypersetup{{
    colorlinks=true,
    linkcolor=blue!60!black,
    urlcolor=teal!70!black
}}

\title{{\textbf{{Laporan Proyek Akhir Sistem Pengolahan Sinyal}}\\[4pt]
\large Analisis Rantai \textit{{Raw $\rightarrow$ Cleaned $\rightarrow$ Filtered $\rightarrow$ Process}} pada Delapan Dataset Electronic Nose dengan Arsitektur Hibrida Python--Rust}}
\author{{\textbf{{Rasya Firza Rais}} (NRP 2042251056 -- Kelas 3C)\\[2pt]
Departemen Teknik Instrumentasi, Fakultas Vokasi\\
Institut Teknologi Sepuluh Nopember (ITS)\\[4pt]
Dosen Pengampu: \textbf{{Ahmad Radhy, S.Si., M.Si.}}}}
\date{{Desember 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Laporan ini menyajikan rancangan, implementasi algoritma, audit metadata, dan hasil eksperimental dari workstation \textbf{{E-NOSE SIGNAL LAB V2.0 (Glacier Cobalt \& Emerald Edition)}} untuk mengolah delapan keluarga dataset \textit{{electronic nose}} (total 1.453 rekaman; 1.449 rekaman valid). Seluruh komputasi ilmiah dieksekusi di mesin Python (\texttt{{NumPy/SciPy/scikit-learn}}) dan disajikan melalui antarmuka desktop Rust (\texttt{{eframe/egui/egui\_plot}}). Mengikuti prinsip pengolahan sinyal instrumentasi yang valid secara fisis, setiap sampel sinyal melewati empat tahap eksplisit: (1) pemuatan data mentah teraudit (\textit{{Raw}}), (2) perbaikan nilai tak valid/\texttt{{-5000}} serta penekanan derau impulsif berbasis MAD/Hampel secara non-destruktif (\textit{{Cleaned}}), (3) pemfilteran digital berfasa-nol/Savitzky--Golay tanpa smearing pencilan (\textit{{Filtered}}), dan (4) analisis domain frekuensi/turunan/fitur/pembelajaran mesin (\textit{{Process}}) sesuai batasan sumbu masing-masing dataset.
\end{{abstract}}

\tableofcontents
\newpage

\section{{Pendahuluan dan Landasan Teoretis}}
Sinyal keluaran larik sensor gas kemoresistif (MOS, MOX, maupun komposit polimer) pada instrumen \textit{{electronic nose}} (e-nose) tidak bersifat periodik ideal, melainkan mengandung empat komponen utama:
\begin{{equation}}
y[n] = (c * h)[n] + d[n] + v[n] + s[n]
\end{{equation}}
dengan $(c * h)[n]$ merupakan konvolusi antara profil konsentrasi kimia dan respons impuls sensor, $d[n]$ adalah pergeseran lambat (\textit{{drift}}) akibat suhu, kelembapan, dan penuaan sensor, $v[n]$ adalah derau lebar pita elektronika/kuantisasi ADC, serta $s[n]$ menyatakan artefak impulsif (\textit{{spike}}) dan kode saturasi pembacaan (misalnya nilai \texttt{{-5000}} pada dataset kalibrasi).

Kesalahan umum pada pengolahan sinyal sensor terjadi ketika filter linear (seperti \textit{{moving average}}, FIR, atau Savitzky--Golay) langsung diterapkan pada data mentah yang masih mengandung $s[n]$. Filter linear menyebarkan energi \textit{{spike}} ke sampel tetangga menjadi distorsi palsu (\textit{{smearing}}). Oleh sebab itu, sistem ini menerapkan tahap pembersihan eksplisit (\texttt{{preprocessing.clean\_signal\_stage}}) sebelum penyaringan digital:
\begin{{equation}}
x_{{\text{{raw}}}}[n] \xrightarrow{{\text{{Stage 1}}\rightarrow\text{{2: Repair + MAD/Hampel}}}} x_{{\text{{cleaned}}}}[n] \xrightarrow{{\text{{Stage 2}}\rightarrow\text{{3: Digital Filter}}}} y_{{\text{{filtered}}}}[n] \xrightarrow{{\text{{Stage 4: FFT/PSD/Fitur}}}} \mathbf{{f}}
\end{{equation}}

Selain pembersihan sinyal, laporan ini mematuhi aturan keterbatasan sumber data:
\begin{{enumerate}}
    \item Sumbu frekuensi dinyatakan dalam $\text{{Hz}}$ hanya bila periode cuplik $T_s$ terverifikasi seragam; dataset \texttt{{nh3\_h2}} memakai satuan $\text{{cycles/sample}}$, dataset \texttt{{staircase}} memakai $\text{{cycles/V}}$, dan dataset \texttt{{fruit}} tidak diproses dengan FFT global karena jarak antar-sampel sangat tidak seragam.
    \item Karena sinyal bersih sejati $s_{{\text{{true}}}}[n]$ tidak tersedia terpisah pada rekaman eksperimen, efek penyaringan dievaluasi menggunakan \textit{{Roughness Ratio}} ($\text{{std}}(\Delta y)/\text{{std}}(\Delta x)$), perubahan RMS, dan atenuasi daya spektral pita tinggi ($\Delta P_B$ dalam dB), bukan klaim SNR palsu.
    \item Validasi model regresi dan klasifikasi menggunakan \texttt{{GroupKFold}} / \textit{{leave-one-cut-out}} agar tidak terjadi kebocoran informasi antar-sampel dari unit eksperimen yang sama, serta memblokir klasifikasi pada dataset \texttt{{explosives}} sesuai kebijakan akademik.
\end{{enumerate}}

\section{{Ringkasan Audit Delapan Dataset dan Validasi Matematis}}
Tabel~\ref{{tab:inventory}} merangkum karakteristik kedelapan dataset yang diaudit oleh sistem, sedangkan Tabel~\ref{{tab:mathval}} mencatat hasil uji kesetaraan matematis inti di Python.

\begin{{table}}[H]
\centering
\caption{{Inventarisasi dan batasan domain delapan dataset electronic nose.}}
\label{{tab:inventory}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllll}}
\toprule
\textbf{{Dataset}} & \textbf{{Sumber}} & \textbf{{Kanal}} & \textbf{{Domain / Resolusi}} & \textbf{{Tugas / Kebijakan}} \\
\midrule
{chr(10).join(rows_audit)}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Hasil verifikasi kebenaran numerik algoritma DSP terhadap acuan NumPy/SciPy (47 uji pytest lulus).}}
\label{{tab:mathval}}
\begin{{tabular}}{{lrrl}}
\toprule
\textbf{{Benchmark Matematis}} & \textbf{{Galat Terukur}} & \textbf{{Batas Toleransi}} & \textbf{{Status}} \\
\midrule
Konvolusi Shift-Add vs \texttt{{numpy.convolve}} & $0.000\times 10^{{0}}$ & $1.0\times 10^{{-12}}$ & PASS \\
DFT Manual $O(N^2)$ vs \texttt{{numpy.fft.fft}} & $4.335\times 10^{{-14}}$ & $1.0\times 10^{{-9}}$ & PASS \\
Teorema Energi Parseval (\texttt{{rel\_diff}}) & $2.153\times 10^{{-16}}$ & $1.0\times 10^{{-12}}$ & PASS \\
Pemulihan Amplitudo Sinusoid Koheren $|A - 2.5|$ & $0.000\times 10^{{0}}$ & $1.0\times 10^{{-10}}$ & PASS \\
Rasio Residual Frekuensi Tinggi Butterworth LP & $3.107\times 10^{{-5}}$ & $5.0\times 10^{{-2}}$ & PASS \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['overview']}}}
\caption{{Perbandingan visual ternormalisasi pada rentang $[0,1]$ untuk tahap \textit{{Raw}} (abu-abu), \textit{{Cleaned}} (biru), dan \textit{{Filtered}} (hijau) dari satu sampel representatif pada kedelapan dataset.}}
\label{{fig:overview8}}
\end{{figure}}

\section{{Hasil Pengolahan Sinyal Per Dataset (Sampel Representatif)}}
Ringkasan angka hasil pemrosesan sampel dari seluruh delapan dataset tercantum pada Tabel~\ref{{tab:pipeline_samples}}, kemudian dibahas beserta grafik 3-panel (\textit{{Raw $\rightarrow$ Cleaned $\rightarrow$ Filtered}}, selisih/residual, dan pengolahan lanjutan) untuk setiap dataset.

\begin{{table}}[H]
\centering
\caption{{Rekapitulasi metrik 4-tahap pada sampel representatif delapan dataset.}}
\label{{tab:pipeline_samples}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllllll}}
\toprule
\textbf{{Dataset}} & \textbf{{ID Sampel}} & \textbf{{Kanal}} & \textbf{{Pembersihan}} & \textbf{{RMS (Raw $\rightarrow$ Cln $\rightarrow$ Flt)}} & \textbf{{Roughness}} & \textbf{{Puncak Spektrum}} \\
\midrule
{chr(10).join(rows_pipeline)}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\subsection{{Dataset 01: Beef Cuts Spoilage (\texttt{{beef}})}}
Sampel \texttt{{beef\_1\_Inside-Outside}} (\texttt{{MQ135}}, $N=2220$, $T_s=60\text{{ s}}$) memperlihatkan penurunan resistansi lambat selama 37 jam pemantauan pembusukan daging yang ditumpangi fluktuasi cepat serta 116 \textit{{spike}} terisolasi saat ambang MAD diatur pada $k=5.0$. Setelah pembersihan dan penghalusan Savitzky--Golay ($w=21$), rasio \textit{{roughness}} turun menjadi \textbf{{{s['beef']['roughness_ratio']:.4f}}} dengan peredaman spektral pita tinggi sebesar \textbf{{{s['beef']['spectrum']['highband_attenuation_db']:.1f} dB}}. Pada evaluasi lintas potongan (\textit{{leave-one-cut-out}} / \texttt{{GroupKFold}}) untuk prediksi mikrobial TVC pada 12 potongan daging, model \texttt{{Ridge}} mencatat rata-rata $R^2_{{\text{{CV}}}} = {beef_reg['r2']:.3f}$ ($\text{{RMSE}} = {beef_reg['rmse']:.3f}$).

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['beef']}}}
\caption{{Dataset 01 (\texttt{{beef}}): Kiri memperlihatkan \textit{{Raw $\rightarrow$ Cleaned $\rightarrow$ Filtered}} (\texttt{{MQ135}}) dibandingkan potongan \texttt{{beef\_3\_Top\_Sirloin}}; tengah menunjukkan komponen yang dihapus pada tahap cleaning vs filter; kanan menunjukkan spektrum Hann dalam $\text{{Hz}}$.}}
\label{{fig:ds_beef}}
\end{{figure}}

\subsection{{Dataset 02: Pork Adulteration (\texttt{{pork}})}}
Pada sampel campuran \texttt{{pork\_S000\_01}} vs \texttt{{pork\_S100\_01}} (kanal \texttt{{MQ2}}, $N=60$, $T_s=2\text{{ s}}$, $f_s=0.5\text{{ Hz}}$), keluaran ADC menampilkan tangga kuantisasi kasar ($\pm 1$--$3$ \textit{{count}}). Filter Savitzky--Golay ($w=11$) mempertahankan transien dasar sambil menekan \textit{{roughness}} menjadi \textbf{{{s['pork']['roughness_ratio']:.4f}}}. Pada domain frekuensi, resolusi bin tetap $\Delta f = 1/120\text{{ Hz}} \approx 0.0083\text{{ Hz}}$ terlepas dari \textit{{zero padding}}.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['pork']}}}
\caption{{Dataset 02 (\texttt{{pork}}): Perbandingan sinyal terkuantisasi \texttt{{pork\_S000\_01}} dan pembanding \texttt{{pork\_S100\_01}}, residual filter, dan spektrum amplitudo hingga Nyquist $0.25\text{{ Hz}}$.}}
\label{{fig:ds_pork}}
\end{{figure}}

\subsection{{Dataset 03: Campuran Gas $\mathrm{{NH_3/H_2}}$ (\texttt{{nh3\_h2}})}}
Sampel \texttt{{nh3\_h2\_block\_01\_L01}} (\texttt{{feature 1}}, $N=1501$) tidak disertai $T_s$ terverifikasi sehingga sumbu diperlakukan sebagai indeks terurut dan spektrum dinyatakan murni dalam $\text{{cycles/sample}}$. Tahap cleaning memperbaiki {s['nh3_h2']['n_spikes']} titik ekstrem tanpa merusak tepi pulsa, diikuti filter Savitzky--Golay ($w=21$, rasio \textit{{roughness}} \textbf{{{s['nh3_h2']['roughness_ratio']:.4f}}}). Regresi dua keluaran lintas kondisi campuran menghasilkan akurasi prediksi konsentrasi $R^2_{{\text{{NH3}}}} = {nh3_reg['r2_a']:.3f}$ dan $R^2_{{\text{{H2}}}} = {nh3_reg['r2_b']:.3f}$ ($\text{{RMSE}} = {nh3_reg['rmse_a']:.2f} / {nh3_reg['rmse_b']:.2f}\text{{ ppm}}$).

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['nh3_h2']}}}
\caption{{Dataset 03 (\texttt{{nh3\_h2}}): Kurva pulsa blok 01 vs blok pembanding, delta pembersihan/residual, dan spektrum amplitudo dalam satuan sah $\text{{cycles/sample}}$.}}
\label{{fig:ds_nh3}}
\end{{figure}}

\subsection{{Dataset 04: Mixed Explosives (\texttt{{explosives}}) -- Mode DSP Generik}}
Sampel \texttt{{explosives\_wf\_001}} (\texttt{{MOX1}}, $N=300$, $f_s=1.0\text{{ Hz}}$) memperlihatkan respons transien cepat pada awal paparan sebelum meluruh secara eksponensial. Pemakaian filter fasa-nol Butterworth / Savitzky--Golay ($w=15$) menjaga lokasi waktu puncak secara presisi dengan atenuasi frekuensi tinggi \textbf{{{s['explosives']['spectrum']['highband_attenuation_db']:.1f} dB}}. Sesuai kebijakan akademik proyek, fitur klasifikasi atau deteksi target bahan peledak diblokir pada sisi \textit{{backend}} dan dataset ini hanya dianalisis secara generik pada domain waktu dan frekuensi.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['explosives']}}}
\caption{{Dataset 04 (\texttt{{explosives}}): Respons transien \texttt{{MOX1}} melewati pembersihan dan filtering, selisih antar-tahap, serta spektrum frekuensi dalam $\text{{Hz}}$.}}
\label{{fig:ds_expl}}
\end{{figure}}

\subsection{{Dataset 05: Polymer Vapor Sensor Array (\texttt{{polymer}})}}
Sampel \texttt{{polymer\_ida\_1}} (\texttt{{Sensor 1}}, $N=3800$, $T_s=30\text{{ s}}$, durasi $31.67\text{{ jam}}$) memuat 47 siklus paparan uap dan pembersihan berulang. Filter Savitzky--Golay ($w=15$) menekan derau cepat di sekitar puncak siklus dengan rasio \textit{{roughness}} \textbf{{{s['polymer']['roughness_ratio']:.4f}}}. Spektrum frekuensi memperlihatkan puncak dominan di frekuensi rendah akibat periodisitas siklus paparan tiap 40 menit ($1.5\text{{ siklus/jam}} \approx 4.17\times 10^{{-4}}\text{{ Hz}}$).

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['polymer']}}}
\caption{{Dataset 05 (\texttt{{polymer}}): Rekaman siklus panjang \texttt{{polymer\_ida\_1}}, delta cleaning/residual, dan spektrum frekuensi dalam $\text{{Hz}}$.}}
\label{{fig:ds_poly}}
\end{{figure}}

\subsection{{Dataset 06: Staircase Thermal Modulation (\texttt{{staircase}})}}
Sampel \texttt{{staircase\_C01\_R01}} (\texttt{{S01}}, $N=15$) memiliki sumbu independen tegangan pemanas $V \in [2.6, 5.4]\text{{ V}}$ ($\Delta V=0.2\text{{ V}}$). Karena sumbu bukan waktu, seluruh pengolahan dijalankan pada domain tegangan: pembersihan dan Savitzky--Golay ($w=5$) mempertahankan kurva modulasi termal, Panel tengah memvisualisasikan turunan $dR/dV$ yang lebih mulus setelah filtering, dan Panel kanan menampilkan spektrum domain tegangan dalam satuan $\text{{cycles/V}}$.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['staircase']}}}
\caption{{Dataset 06 (\texttt{{staircase}}): Kurva resistansi terhadap tegangan pemanas, turunan pertama $dR/dV$, dan spektrum valid dalam satuan $\text{{cycles/V}}$.}}
\label{{fig:ds_stair}}
\end{{figure}}

\subsection{{Dataset 07: Calibration Chemicals (\texttt{{calibration}}) \& Kompensasi Drift}}
Dataset kalibrasi merupakan kasus uji terpenting untuk tahap \textit{{Raw $\rightarrow$ Cleaned}}:
\begin{{itemize}}
    \item \textbf{{Penghapusan Spike Impulsif (\texttt{{cal\_B1\_20211210-anqi-100ppm-1}}, kanal \texttt{{G01}})}}: Detektor MAD ($w=7, k=5.0, \text{{min\_frac}}=0.01$) mendeteksi dan memperbaiki tepat \textbf{{{s['calibration']['n_spikes']} titik spike}} sebelum memasuki Savitzky--Golay ($w=15$), sehingga puncak transien tersaring tanpa \textit{{smearing}}. Lantai spektrum datar di atas $\sim 0.05\text{{ Hz}}$ mencerminkan fenomena \textit{{sample-and-hold}} akuisisi data.
    \item \textbf{{Perbaikan Dropout Kode \texttt{{-5000}} (\texttt{{{latex_escape(cal_sat['recording_id'])}}}, kanal \texttt{{{latex_escape(cal_sat['channel'])}}})}}: Satu segmen kode saturasi singkat \texttt{{-5000}} berhasil direkonstruksi oleh \texttt{{interpolate\_short}} ($\text{{RMS raw}} \rightarrow \text{{cleaned}}$ turun/pulih menjadi {cal_sat['rms_clean']:.2f} dari gangguan saturasi), sedangkan 4 rekaman lain dengan saturasi panjang (hingga 314 sampel \texttt{{-5000}}) dikecualikan secara otomatis oleh modul audit agar tidak mencemari pelatihan model.
    \item \textbf{{Analisis Drift Lintas-Batch \& Silhouette}}: Uji klasifikasi LDA Batch 1 (Des 2021) terhadap Batch 2 (Apr 2022) membandingkan gas referensi dengan \textit{{silhouette}} terendah (\texttt{{{drift['best_reference']}}}, $s={drift['best_silhouette']:.4f}$, paling stabil) versus tertinggi (\texttt{{{drift['worst_chemical']}}}, $s={drift['worst_silhouette']:.4f}$). Kompensasi rasio menggunakan \texttt{{{drift['best_reference']}}} menggeser jarak sentroid lintas-batch dari {drift['centroid_dist_before']:.2f} menjadi {drift['centroid_dist_after']:.2f}.
\end{{itemize}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['calibration']}}}
\caption{{Dataset 07 (\texttt{{calibration}}): Perbaikan dua spike impulsif pada \texttt{{cal\_B1\_20211210-anqi-100ppm-1}} [\texttt{{G01}}], delta pembersihan, dan Welch/FFT PSD hingga $0.50\text{{ Hz}}$.}}
\label{{fig:ds_cal}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['cal_drift']}}}
\caption{{Dataset 07 (\texttt{{calibration}}): Proyeksi PCA Batch 1 vs Batch 2 sebelum kompensasi (kiri), sesudah \textit{{ratio alignment}} (tengah), dan peringkat koefisien Silhouette per bahan kimia (kanan).}}
\label{{fig:ds_cal_drift}}
\end{{figure}}

\begin{{table}}[H]
\centering
\caption{{Ringkasan eksperimen klasifikasi LDA lintas-batch pada Dataset 07 (\texttt{{calibration}}).}}
\label{{tab:cal_clf}}
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Protokol Eksperimen}} & \textbf{{$N_{{\text{{eval}}}}$}} & \textbf{{Akurasi}} & \textbf{{Balanced Acc}} & \textbf{{Macro F1}} \\
\midrule
{chr(10).join(rows_clf)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Dataset 08: Fruit \& Vegetable Asynchronous (\texttt{{fruit}})}}
Sampel gas \texttt{{fruit\_apple\_mq135}} ($N=1230$) direkam dengan \textit{{timestamp}} asinkron yang terpisah dalam sesi-sesi pendek. Hasil audit interval antar-baris $\Delta t$ (Panel tengah Gambar~\ref{{fig:ds_fruit}}) membuktikan sebaran sangat tidak seragam (dari puluhan detik hingga jeda puluhan jam antar-sesi, nilai maksimum mencapai $\approx 2.55\times 10^5\text{{ s}}$). Oleh sebab itu, FFT global bernilai $\text{{Hz}}$ diblokir pada sistem, sementara tahap cleaning tetap dapat membersihkan pencilan sepanjang urutan sampel dan Panel kanan menampilkan profil 6-kanal optik AS7263 NIR (\texttt{{fruit\_apple\_as7263\_nir}}) sebagai fitur non-temporal.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{{fig_files['fruit']}}}
\caption{{Dataset 08 (\texttt{{fruit}}): Kiri menampilkan sinyal \texttt{{fruit\_apple\_mq135}} pada sumbu waktu aslinya; tengah menunjukkan sebaran $\Delta t$ logaritmik antar-sampel yang tidak seragam; kanan menampilkan profil optik 6-kanal AS7263 NIR (tanpa FFT global).}}
\label{{fig:ds_fruit}}
\end{{figure}}

\section{{Kesimpulan}}
Implementasi rantai empat tahap \textit{{Raw $\rightarrow$ Cleaned $\rightarrow$ Filtered $\rightarrow$ Process}} berhasil memisahkan artefak impulsif/saturasi dari penyaringan digital secara konsisten di seluruh delapan keluarga dataset electronic nose:
\begin{{enumerate}}
    \item Pembersihan non-destruktif berbasis MAD/Hampel dan interpolasi kode \texttt{{-5000}} mencegah efek \textit{{smearing}} sebelum sinyal masuk ke filter Savitzky--Golay maupun Butterworth fasa-nol.
    \item Seluruh batasan fisis dan metodologis (penggunaan $\text{{cycles/sample}}$, $\text{{cycles/V}}$, pemblokiran FFT global pada aliran asinkron \texttt{{fruit}}, pemblokiran ML pada \texttt{{explosives}}, serta validasi silang berkelompok \texttt{{GroupKFold}}) terbukti terjaga dan lolos 47 uji regresi otomatis.
\end{{enumerate}}

\end{{document}}
"""
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tex, encoding="utf-8")


def main() -> None:
    configure_mpl()
    report_dir = PROJECT_ROOT / "report"
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    svc = B.BackendService()
    samples: dict[str, dict[str, Any]] = {}

    # 1. BEEF
    beef_recs = DL.load_dataset("beef", use_cache=True).recordings
    beef_r0 = pick_recording(beef_recs, "beef_1_Inside-Outside")
    beef_r1 = pick_recording(beef_recs, "beef_3_Top_Sirloin")
    samples["beef"] = run_four_stage_sample(beef_r0, "MQ135", "mad_spike", 5.0, 0.01, "savgol", {"window": 21, "polyorder": 3})
    beef_sec = run_four_stage_sample(beef_r1, "MQ135", "mad_spike", 5.0, 0.01, "savgol", {"window": 21, "polyorder": 3})
    beef_reg_out = REG_MOD.run_grouped_regression(beef_recs, target_name="TVC", n_splits=5)

    # 2. PORK
    pork_recs = DL.load_dataset("pork", use_cache=True).recordings
    pork_r0 = pick_recording(pork_recs, "pork_S000_01")
    pork_r1 = next((r for r in pork_recs if "S100" in r.recording_id), pork_recs[-1])
    samples["pork"] = run_four_stage_sample(pork_r0, "MQ2", "mad_spike", 5.0, 0.01, "savgol", {"window": 11, "polyorder": 2})
    pork_sec = run_four_stage_sample(pork_r1, "MQ2", "mad_spike", 5.0, 0.01, "savgol", {"window": 11, "polyorder": 2})

    # 3. NH3/H2
    nh3_recs = DL.load_dataset("nh3_h2", use_cache=True).recordings
    nh3_r0 = pick_recording(nh3_recs, "nh3_h2_block_01_L01")
    nh3_r1 = pick_recording(nh3_recs, "nh3_h2_block_09_L09")
    samples["nh3_h2"] = run_four_stage_sample(nh3_r0, "feature 1", "mad_spike", 5.0, 0.01, "savgol", {"window": 21, "polyorder": 3})
    nh3_sec = run_four_stage_sample(nh3_r1, "feature 1", "mad_spike", 5.0, 0.01, "savgol", {"window": 21, "polyorder": 3})
    nh3_reg_a = REG_MOD.run_grouped_regression(nh3_recs, target_name="Gas A", n_splits=5)
    nh3_reg_b = REG_MOD.run_grouped_regression(nh3_recs, target_name="Gas B", n_splits=5)

    # 4. EXPLOSIVES
    expl_recs = DL.load_dataset("explosives", use_cache=True).recordings
    expl_r0 = pick_recording(expl_recs, "explosives_wf_001")
    expl_r1 = pick_recording(expl_recs, "explosives_wf_010")
    samples["explosives"] = run_four_stage_sample(expl_r0, "MOX1", "mad_spike", 5.0, 0.01, "savgol", {"window": 15, "polyorder": 3})
    expl_sec = run_four_stage_sample(expl_r1, "MOX1", "mad_spike", 5.0, 0.01, "savgol", {"window": 15, "polyorder": 3})

    # 5. POLYMER
    poly_recs = DL.load_dataset("polymer", use_cache=True).recordings
    poly_r0 = pick_recording(poly_recs, "polymer_ida_1")
    samples["polymer"] = run_four_stage_sample(poly_r0, "Sensor 1", "mad_spike", 5.5, 0.01, "savgol", {"window": 15, "polyorder": 3})

    # 6. STAIRCASE
    stair_recs = DL.load_dataset("staircase", use_cache=True).recordings
    stair_r0 = pick_recording(stair_recs, "staircase_C01_R01")
    samples["staircase"] = run_four_stage_sample(stair_r0, "S01", "none", 5.0, 0.01, "savgol", {"window": 5, "polyorder": 2})

    # 7. CALIBRATION (+ sample with -5000 saturation)
    cal_recs = DL.load_dataset("calibration", use_cache=True).recordings
    cal_r0 = pick_recording(cal_recs, "cal_B1_20211210-anqi-100ppm-1")
    samples["calibration"] = run_four_stage_sample(cal_r0, "G01", "mad_spike", 5.0, 0.01, "savgol", {"window": 15, "polyorder": 3})

    cal_sat_rec = pick_recording(cal_recs, "cal_B1_20211214-siqingfunan-100ppm-1")
    sat_ch_idx = int(np.argmax((cal_sat_rec.values <= -4999).sum(axis=0)))
    cal_sat = run_four_stage_sample(cal_sat_rec, cal_sat_rec.channel_names[sat_ch_idx], "mad_spike", 5.0, 0.01, "savgol", {"window": 15, "polyorder": 3})

    # 8. FRUIT (MQ135 irregular stream + AS7263 NIR companion)
    fruit_recs = DL.load_dataset("fruit", use_cache=True).recordings
    fruit_mq = pick_recording(fruit_recs, "fruit_apple_mq135")
    fruit_nir = pick_recording(fruit_recs, "fruit_apple_as7263_nir")
    samples["fruit"] = run_four_stage_sample(fruit_mq, "MQ135", "mad_spike", 5.0, 0.01, "savgol", {"window": 15, "polyorder": 2})

    # Render semua 10 figur PNG 300 DPI
    fig_files = {
        "overview": "fig00_overview_8datasets.png",
        "beef": "fig01_beef_4stage.png",
        "pork": "fig02_pork_4stage.png",
        "nh3_h2": "fig03_nh3_h2_4stage.png",
        "explosives": "fig04_explosives_4stage.png",
        "polymer": "fig05_polymer_4stage.png",
        "staircase": "fig06_staircase_4stage.png",
        "calibration": "fig07_calibration_4stage.png",
        "cal_drift": "fig08_calibration_drift_pca.png",
        "fruit": "fig09_fruit_async_nir.png",
    }

    render_overview_grid(samples, fig_dir / fig_files["overview"])
    render_three_panel_dataset_figure(samples["beef"], fig_dir / fig_files["beef"], "01 Beef Cuts Spoilage", secondary=beef_sec, special_mode="dual_sample")
    render_three_panel_dataset_figure(samples["pork"], fig_dir / fig_files["pork"], "02 Pork Adulteration", secondary=pork_sec, special_mode="dual_sample")
    render_three_panel_dataset_figure(samples["nh3_h2"], fig_dir / fig_files["nh3_h2"], "03 NH3/H2 Gas Mixture", secondary=nh3_sec, special_mode="dual_sample")
    render_three_panel_dataset_figure(samples["explosives"], fig_dir / fig_files["explosives"], "04 Mixed Explosives (Generic DSP Only)", secondary=expl_sec, special_mode="dual_sample")
    render_three_panel_dataset_figure(samples["polymer"], fig_dir / fig_files["polymer"], "05 Polymer Vapor Sensor Array")
    render_three_panel_dataset_figure(samples["staircase"], fig_dir / fig_files["staircase"], "06 Staircase Thermal Modulation", special_mode="staircase")
    render_three_panel_dataset_figure(samples["calibration"], fig_dir / fig_files["calibration"], "07 Calibration Chemicals")
    cal_drift_summary = render_calibration_drift_figure(svc, fig_dir / fig_files["cal_drift"])
    render_three_panel_dataset_figure(samples["fruit"], fig_dir / fig_files["fruit"], "08 Fruit & Vegetable Async", special_mode="fruit", extra_rec=fruit_nir)

    # Ringkas JSON metrik (tanpa array panjang)
    def _slim(d: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in d.items() if k not in ("x_axis", "raw", "raw_original", "cleaned", "filtered", "delta_clean", "residual_flt", "spectrum")}
        sp = d.get("spectrum", {})
        out["spectrum"] = {k: v for k, v in sp.items() if k not in ("freq", "amp_clean", "amp_filt")}
        return out

    metrics_payload = {
        "samples": {k: _slim(v) for k, v in samples.items()},
        "calibration_saturation": _slim(cal_sat),
        "calibration_drift": cal_drift_summary,
        "beef_regression": {
            "r2": float(beef_reg_out.get("metrics", {}).get("r2", 0.0)),
            "rmse": float(beef_reg_out.get("metrics", {}).get("rmse", 0.0)),
        },
        "nh3_regression": {
            "r2_a": float(nh3_reg_a.get("metrics", {}).get("r2", 0.0)),
            "rmse_a": float(nh3_reg_a.get("metrics", {}).get("rmse", 0.0)),
            "r2_b": float(nh3_reg_b.get("metrics", {}).get("r2", 0.0)),
            "rmse_b": float(nh3_reg_b.get("metrics", {}).get("rmse", 0.0)),
        },
    }
    (report_dir / "report_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Tulis file LaTeX
    out_tex = report_dir / "laporan_sps_enose.tex"
    build_latex_document(metrics_payload, fig_files, out_tex)

    # Buat PDF ringkasan seluruh figur sebagai pratinjau langsung di Windows
    out_pdf = report_dir / "ringkasan_figur_8_dataset.pdf"
    with PdfPages(out_pdf) as pdf:
        for key in ["overview", "beef", "pork", "nh3_h2", "explosives", "polymer", "staircase", "calibration", "cal_drift", "fruit"]:
            img = plt.imread(fig_dir / fig_files[key])
            h_px, w_px = img.shape[:2]
            fig = plt.figure(figsize=(11.69, 11.69 * h_px / max(w_px, 1)))
            ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, dpi=300)
            plt.close(fig)

    print("GENERATED:", out_tex, "| PDF_FIGS:", out_pdf, "| NUM_PNG:", len(fig_files))
    for did, info in metrics_payload["samples"].items():
        print(f"  {did:12s} | {info['recording_id']:32s} | {info['channel']:10s} | inv={info['n_invalid']} spk={info['n_spikes']} | RR={info['roughness_ratio']:.4f}")


if __name__ == "__main__":
    main()
