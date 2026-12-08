"""Pipeline analisis offline terpadu E-NOSE SIGNAL LAB V2.0 (8 keluarga dataset).

Menghasilkan tabel numerik, JSON validasi, laporan audit global, dan grafik ilmiah 300 DPI
berlatar putih ke ``results/<dataset_id>/``, ``results/audit/``, dan ``results/validation/``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backend_v2 as BV2
import classification as CLF
import config as C
import data_audit as DA
import data_loader as DL
import dataset_capabilities as CAP
import dataset_registry as REG
import digital_filters as DF
import filter_recommendation as FREC
import regression as REG_MOD
import scientific_export as SEX
import spectral_analysis as SA
import validation as VAL
from backend import BackendService


def run_v2_pipeline(root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    print("[1/4] Menjalankan audit terpadu 8 keluarga dataset...")
    audit_payload = DA.run_audit_v2(root=root, out_dir=C.results_dir("audit"), use_cache=True)

    svc = BackendService()
    filter_summary_rows: list[dict] = []
    dataset_summaries: dict[str, dict] = {}

    print("[2/4] Menjalankan filter adaptif, spektrum, PCA, & analisis spesifik per dataset...")
    for did in REG.DATASET_ORDER:
        res = DL.load_dataset(did, root=root, use_cache=True)
        caps = CAP.get_dataset_capabilities(did, root=root)
        ds_dir = SEX.dataset_results_dir(did)

        if res.status == "BLOCKED" or not res.recordings:
            blocked_info = {
                "dataset_id": did,
                "status": res.status,
                "status_reason": res.status_reason,
                "doc_info": res.doc_info,
                "warnings": res.warnings,
                "capabilities_summary": {k: v["supported"] for k, v in caps["capabilities"].items()},
            }
            SEX.export_v2_json(blocked_info, did, f"{did}_status_report")
            dataset_summaries[did] = blocked_info
            print(f"  - {did:12s}: BLOCKED ({res.status_reason})")
            continue

        valid_recs = [r for r in res.recordings if r.quality_flags.get("valid_for_analysis", True)]
        rep = valid_recs[0]
        # Pilih kanal gas pertama
        ch_idx = 0
        for i, ct in enumerate(rep.channel_types):
            if ct == "gas_sensor":
                ch_idx = i
                break
        if did == "nh3_h2":
            ch_idx = 0  # feature 1 (hindari feature 8/9 yang kuasi-konstan)

        cname = rep.channel_names[ch_idx]
        rec_frec = FREC.recommend_filters(rep, channel=ch_idx)
        for cand in rec_frec["candidates"]:
            filter_summary_rows.append({
                "dataset_id": did,
                "recording_id": rep.recording_id,
                "channel": cname,
                "n_samples": rep.n_samples,
                "axis_type": rep.axis_type,
                "method": cand["method"],
                "noise_reduction_pct": cand["noise_reduction_pct"],
                "peak_preservation": cand["peak_preservation"],
                "auc_preservation": cand["auc_preservation"],
                "slope_preservation": cand["slope_preservation"],
                "residual_rmse": cand["residual_rmse"],
                "score": cand["score"],
                "is_recommended": cand["method"] == rec_frec["recommended_method"],
            })

        # Ekspor grafik Raw vs Recommended Filter
        best_m = rec_frec["recommended_method"]
        x_raw = np.asarray(rep.values[rep.valid_mask(), ch_idx], float)
        ax_vals = np.asarray(rep.independent_axis[rep.valid_mask()], float)
        if best_m != "raw":
            yf = DF.run_filter_checked(rep, x_raw, best_m, rec_frec["recommended_params"])["y"]
            series_plot = {"Raw": x_raw, f"Recommended ({best_m})": yf}
        else:
            series_plot = {"Raw": x_raw}
        fig_filt = SEX.export_v2_signal_figure(
            ax_vals, series_plot,
            title=f"{did.upper()}: {rep.recording_id} [{cname}] — {best_m}",
            xlabel=f"{rep.axis_type} ({rep.axis_unit})",
            ylabel=rep.channel_units[ch_idx],
            dataset_id=did,
            filename_stem=f"{did}_signal_filter_comparison",
            caption=f"Filter terpilih: {best_m} | N={rep.n_samples}",
        )

        # Ekspor spektrum bila didukung
        fig_spec = []
        if rep.frequency_unit is not None and rep.spectral_fs is not None:
            sp = SA.compute_spectrum_v2(x_raw, rep.spectral_fs, rep.frequency_unit, window="hann", detrend="constant")
            fig_spec = SEX.export_v2_signal_figure(
                sp["freq"], {"Amplitude Spectrum": sp["amplitude"]},
                title=f"{did.upper()}: {rep.recording_id} [{cname}] Spectrum ({rep.frequency_unit})",
                xlabel=f"Frequency ({rep.frequency_unit})",
                ylabel="Amplitude",
                dataset_id=did,
                filename_stem=f"{did}_spectrum",
                caption=f"Satuan terverifikasi: {rep.frequency_unit} | fs_eq={rep.spectral_fs:.4g}",
            )

        # Analisis spesifik per dataset + PCA bila > 3 rekaman
        spec_out, _ = svc.handle_analyze_dataset_specific({"dataset_id": did})
        pca_out, _ = svc.handle_run_pca_v2({"dataset_id": did, "max_recordings": 420})
        fig_pca = SEX.export_v2_scatter(
            [p["pc1"] for p in pca_out["points"]],
            [p["pc2"] for p in pca_out["points"]],
            [p["label"] for p in pca_out["points"]],
            title=f"{did.upper()}: PCA Score Plot (Var={100*sum(pca_out['explained_variance_ratio'][:2]):.1f}%)",
            xlabel=f"PC1 ({100*pca_out['explained_variance_ratio'][0]:.1f}%)",
            ylabel=f"PC2 ({100*pca_out['explained_variance_ratio'][1]:.1f}%)" if len(pca_out["explained_variance_ratio"]) > 1 else "PC2",
            dataset_id=did,
            filename_stem=f"{did}_pca_scores",
        )

        # Ekstra figur khusus domain
        if did == "beef":
            cuts_df = pd.DataFrame(spec_out["cuts"])
            SEX.export_v2_table(cuts_df, did, "beef_cuts_tvc_summary")
            SEX.export_v2_bar(
                cuts_df["cut"].tolist(), cuts_df["tvc_mean"].tolist(),
                "Beef Cuts Mean TVC Comparison (12 Cuts)", "Cut", "Mean TVC", did, "beef_tvc_by_cut",
            )
        elif did == "staircase":
            d1 = np.gradient(x_raw, 0.2)
            SEX.export_v2_signal_figure(
                ax_vals, {"dR/dV": d1},
                title=f"STAIRCASE: Derivative dR/dV vs Heater Voltage ({rep.recording_id}, {cname})",
                xlabel="Heater Voltage (V)", ylabel="dR/dV", dataset_id=did, filename_stem="staircase_dR_dV",
            )
        elif did == "fruit":
            s_df = pd.DataFrame(spec_out["streams"])
            SEX.export_v2_table(s_df, did, "fruit_async_dt_summary")
        elif did == "nh3_h2":
            ch_df = pd.DataFrame(spec_out["channel_stats"])
            SEX.export_v2_table(ch_df, did, "nh3_h2_channel_stats")

        summary_obj = {
            "dataset_id": did,
            "status": res.status,
            "n_recordings": len(res.recordings),
            "n_valid": len(valid_recs),
            "recommended_filter": rec_frec["recommended_method"],
            "filter_reason": rec_frec["reason"],
            "pca_explained_variance": pca_out["explained_variance_ratio"],
            "specific_analysis": spec_out,
            "figures": [*fig_filt, *fig_spec, fig_pca],
        }
        SEX.export_v2_json(summary_obj, did, f"{did}_v2_analysis")
        dataset_summaries[did] = summary_obj
        print(f"  - {did:12s}: OK | n={len(valid_recs):3d} | rec_filter={best_m}")

    print("[3/4] Menyimpan tabel perbandingan filter & laporan validasi...")
    val_dir = C.results_dir("validation")
    df_flt = pd.DataFrame(filter_summary_rows)
    df_flt.to_csv(val_dir / "filter_comparison_all_datasets.csv", index=False)

    val_center, _ = svc.handle_run_validation_center({})
    val_payload = {
        **val_center,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dataset_overview": {k: {"status": v.get("status"), "n_recordings": v.get("n_recordings", 0)}
                             for k, v in dataset_summaries.items()},
    }
    SEX.EX.export_json_payload(val_payload, val_dir / "v2_pipeline_validation.json")
    print(f"[4/4] Pipeline V2 selesai dalam {time.perf_counter() - t0:.2f} s.")
    return val_payload


if __name__ == "__main__":
    run_v2_pipeline()
