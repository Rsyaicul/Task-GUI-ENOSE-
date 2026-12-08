"""Pipeline analisis utama E-NOSE SIGNAL LAB.

Menjalankan seluruh tahapan secara berurutan dan menyimpan hasil nyata ke ``results/``:
1. Audit dataset -> results/audit/
2. Preprocessing & perbandingan filter -> results/signals/ & results/metrics/
3. Analisis spektral (FFT & Welch PSD) -> results/spectra/
4. Ekstraksi fitur (raw, filtered, compensated, dictionary) -> results/features/
5. PCA -> results/pca/
6. Silhouette -> results/silhouette/
7. Drift compensation -> results/drift/
8. Klasifikasi (LDA & k-NN) -> results/classification/
9. 26 grafik ilmiah (300 DPI, background putih) -> results/figures/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

import classification as CLF
import config as C
import data_audit as DA
import data_loader as DL
import drift_compensation as DC
import evaluation as EV
import export_results as EX
import feature_extraction as FE
import pca_analysis as PCA_MOD
import preprocessing as PP
import silhouette_analysis as SIL
import spectral_analysis as SA
import visualization as VIZ


def run_full_pipeline() -> dict:
    t0 = time.perf_counter()
    cfg = C.load_config()

    # 1. Audit dataset
    print("[1/8] Running dataset audit...")
    audit_summary = DA.run_audit(use_cache=True)
    inv_df = pd.read_csv(C.results_dir("audit") / "dataset_inventory.csv")
    cqual_df = pd.read_csv(C.results_dir("audit") / "channel_quality.csv")

    recs = DL.load_all(use_cache=True)
    valid_ids = set(inv_df[inv_df["valid_for_modeling"] == True]["recording_id"].astype(str))
    dup_map = dict(zip(inv_df["recording_id"].astype(str), inv_df["duplicate_group"].fillna("").astype(str)))
    recs_valid = [r for r in recs if r.recording_id in valid_ids]
    rec_map = {r.recording_id: r for r in recs}

    # Rekaman representatif untuk demonstrasi grafik sinyal & filter
    rec_std = rec_map.get("20211210-anqi-100ppm-1", recs_valid[0])
    rec_spike = rec_map.get("20220419-siqingfunan-100ppm-1", recs_valid[0])
    ch_std = 7        # G01
    ch_spike = 7 + 30 # G31 (memuat dropout impulsif pada t~123s; Modul Gambar 4.3)

    # 2. Preprocessing & Filter comparison
    print("[2/8] Running preprocessing & filter comparison...")
    proc_std = PP.process_recording(rec_std, baseline_method="difference", cfg=cfg)
    x_clean = proc_std.clean[:, ch_std]
    cmp_df, _ = EV.compare_filters(x_clean, proc_std.segments, fs=1.0)
    cmp_df.to_csv(C.results_dir("metrics") / "filter_comparison.csv", index=False)
    synth_df = EV.synthetic_filter_benchmark(seed=int(cfg["project"]["random_seed"]))
    synth_df.to_csv(C.results_dir("metrics") / "synthetic_filter_benchmark.csv", index=False)

    # 3. Spectral summary
    print("[3/8] Running spectral analysis...")
    sp_raw = SA.amplitude_spectrum(x_clean, fs=1.0, window="hann", detrend="constant")
    pw_raw = SA.welch_psd(x_clean, fs=1.0, nperseg=256, overlap=0.5, window="hann")
    pd.DataFrame({"freq_hz": sp_raw["freq_hz"], "amplitude": sp_raw["amplitude"]}).to_csv(
        C.results_dir("spectra") / f"{rec_std.recording_id}_G01_fft.csv", index=False)
    pd.DataFrame({"freq_hz": pw_raw["freq_hz"], "psd": pw_raw["psd"]}).to_csv(
        C.results_dir("spectra") / f"{rec_std.recording_id}_G01_welch.csv", index=False)

    # 4. Feature extraction (raw & filtered)
    print("[4/8] Extracting features (raw & filtered, 418 valid recordings x 39 gas channels)...")
    procs = [PP.process_recording(r, baseline_method="difference", cfg=cfg, detect=False) for r in recs_valid]
    gas_cols = PP.selected_gas_columns()
    df_raw = FE.build_feature_table(recs_valid, procs, gas_cols, feature_set="core", filter_chain=None, cfg=cfg)
    df_raw["duplicate_group"] = df_raw["recording_id"].map(dup_map).fillna("")

    sg_chain = [{"method": "median", "window": 5}, {"method": "savgol", "window": 21, "polyorder": 2}]
    df_filt = FE.build_feature_table(recs_valid, procs, gas_cols, feature_set="core", filter_chain=sg_chain, cfg=cfg)
    df_filt["duplicate_group"] = df_filt["recording_id"].map(dup_map).fillna("")

    fdir = C.results_dir("features")
    df_raw.to_csv(fdir / "features_raw.csv", index=False)
    df_filt.to_csv(fdir / "features_filtered.csv", index=False)
    FE.feature_dictionary().to_csv(fdir / "feature_dictionary.csv", index=False)

    # 5. Silhouette & Drift Compensation (Honest Protocol)
    print("[5/8] Running Silhouette & Cross-Batch Drift Compensation...")
    fcols = FE.feature_columns(df_filt)
    sil_raw = SIL.compute_batch_silhouette(df_raw, fcols)
    sil_filt = SIL.compute_batch_silhouette(df_filt, fcols)

    sp = DC.split_target_honest(df_filt)
    sel = DC.select_reference_from_calibration(sp["source"], sp["target_cal"], fcols)
    low_chem = sel["lowest_silhouette"]["chemical_key"]
    high_chem = sel["highest_silhouette"]["chemical_key"]

    mod_ratio_low = DC.fit_compensation(sp["source"], sp["target_cal"], low_chem, method="ratio", feature_cols=fcols)
    mod_add_low = DC.fit_compensation(sp["source"], sp["target_cal"], low_chem, method="additive", feature_cols=fcols)
    mod_ratio_high = DC.fit_compensation(sp["source"], sp["target_cal"], high_chem, method="ratio", feature_cols=fcols)

    # Terapkan ke seluruh batch 2 untuk file features_compensated.csv (evaluasi ketat tetap memakai target_eval)
    b2_comp_all = DC.apply_compensation(df_filt[df_filt["batch"] == 2].copy(), mod_ratio_low)
    df_comp_all = pd.concat([df_filt[df_filt["batch"] == 1], b2_comp_all], ignore_index=True)
    df_comp_all.to_csv(fdir / "features_compensated.csv", index=False)

    # Evaluasi jujur pada (source + target_eval)
    before_eval = pd.concat([sp["source"], sp["target_eval"]], ignore_index=True)
    after_eval_low = pd.concat([sp["source"], DC.apply_compensation(sp["target_eval"], mod_ratio_low)], ignore_index=True)
    sil_eval_before = SIL.compute_batch_silhouette(before_eval, fcols)
    sil_eval_after = SIL.compute_batch_silhouette(after_eval_low, fcols)

    sdir = C.results_dir("silhouette")
    sil_raw["per_chemical"].to_csv(sdir / "silhouette_raw.csv", index=False)
    sil_filt["per_chemical"].to_csv(sdir / "silhouette_filtered.csv", index=False)
    sil_eval_before["per_chemical"].to_csv(sdir / "silhouette_eval_before.csv", index=False)
    sil_eval_after["per_chemical"].to_csv(sdir / "silhouette_eval_after.csv", index=False)

    ddir = C.results_dir("drift")
    mod_ratio_low["feature_status"].to_csv(ddir / "compensation_status_ratio_low.csv", index=False)
    mod_add_low["feature_status"].to_csv(ddir / "compensation_status_additive_low.csv", index=False)
    mod_ratio_high["feature_status"].to_csv(ddir / "compensation_status_ratio_high.csv", index=False)
    EX.export_json_payload({
        "calibration_selection": {
            "lowest_silhouette": sel["lowest_silhouette"],
            "highest_silhouette": sel["highest_silhouette"],
            "n_source": sel["n_source"],
            "n_target_cal": sel["n_target_cal"],
            "n_target_eval": int(len(sp["target_eval"])),
        },
        "mean_silhouette_eval_before": sil_eval_before["mean_silhouette"],
        "mean_silhouette_eval_after_ratio_low": sil_eval_after["mean_silhouette"],
        "centroid_before": DC.centroid_distance_summary(sp["source"], sp["target_eval"], fcols),
        "centroid_after_ratio_low": DC.centroid_distance_summary(
            sp["source"], DC.apply_compensation(sp["target_eval"], mod_ratio_low), fcols),
    }, ddir / "drift_summary.json")

    # 6. PCA
    print("[6/8] Running PCA...")
    pca_raw = PCA_MOD.run_pca(df_raw, n_components=3, feature_cols=FE.feature_columns(df_raw))
    pca_filt = PCA_MOD.run_pca(df_filt, n_components=3, feature_cols=fcols)
    pca_comp = PCA_MOD.run_pca(df_comp_all, n_components=3, feature_cols=fcols)
    pdir = C.results_dir("pca")
    pd.DataFrame(pca_filt["points"]).to_csv(pdir / "pca_filtered_scores.csv", index=False)
    pd.DataFrame(pca_comp["points"]).to_csv(pdir / "pca_compensated_scores.csv", index=False)

    # 7. Classification (LDA & k-NN)
    print("[7/8] Running Classification (LDA & k-NN)...")
    cdir = C.results_dir("classification")
    clf_lda_ratio = CLF.run_drift_experiments(df_raw, df_filt, model_name="lda", comp_method="ratio")
    clf_knn_ratio = CLF.run_drift_experiments(df_raw, df_filt, model_name="knn", k=5, comp_method="ratio")
    clf_lda_add = CLF.run_drift_experiments(df_raw, df_filt, model_name="lda", comp_method="additive")
    clf_lda_aff = CLF.run_drift_experiments(df_raw, df_filt, model_name="lda", comp_method="affine")

    summary_rows = []
    for res in [clf_lda_ratio, clf_knn_ratio, clf_lda_add, clf_lda_aff]:
        for e in res["experiments"]:
            nr = e.get("non_reference") or {}
            summary_rows.append({
                "model": res["model"], "comp_method": res["compensation_method"],
                "experiment": e["experiment"], "n_eval": e["n_eval"],
                "accuracy": e["accuracy"], "balanced_accuracy": e["balanced_accuracy"],
                "f1_macro": e["f1_macro"],
                "non_ref_accuracy": nr.get("accuracy"),
            })
    pd.DataFrame(summary_rows).to_csv(cdir / "classification_summary.csv", index=False)
    EX.export_json_payload({
        "lda_ratio": {k: v for k, v in clf_lda_ratio.items() if k not in ("comp_low_model", "comp_high_model", "tgt_eval_low", "tgt_eval_high")},
        "knn_ratio": {k: v for k, v in clf_knn_ratio.items() if k not in ("comp_low_model", "comp_high_model", "tgt_eval_low", "tgt_eval_high")},
    }, cdir / "classification_details.json")

    # 8. 26 Scientific Figures
    print("[8/8] Generating 26 scientific figures (300 DPI, white background)...")
    fig_dir = C.results_dir("figures")
    VIZ.fig01_dataset_quality(inv_df, cqual_df, fig_dir)
    VIZ.fig02_raw_sensor_response(rec_std, proc_std, fig_dir)
    VIZ.fig03_baseline_comparison(rec_std, ch_std, fig_dir)
    VIZ.fig04_signal_operations(rec_std, 7, 12, fig_dir)
    VIZ.fig05_06_convolution(rec_std, ch_std, fig_dir)
    VIZ.fig07_14_filters(rec_spike, ch_spike, rec_std, ch_std, cmp_df, fig_dir)
    VIZ.fig15_18_spectral(rec_std, ch_std, fig_dir)
    VIZ.fig19_feature_illustration(rec_std, ch_std, fig_dir)
    VIZ.fig20_22_pca(pca_raw, pca_filt, pca_comp, fig_dir)
    VIZ.fig23_24_silhouette(sil_eval_before["per_chemical"], sil_eval_after["per_chemical"], fig_dir)
    VIZ.fig25_26_classification(clf_lda_ratio, fig_dir)

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s! Generated {len(list(fig_dir.glob('*.png')))} figures.")
    return {"elapsed_s": elapsed, "audit": audit_summary, "n_figures": len(list(fig_dir.glob("*.png")))}


if __name__ == "__main__":
    run_full_pipeline()
