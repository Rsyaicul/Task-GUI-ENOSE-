"""Python computational backend untuk E-NOSE SIGNAL LAB (Phase 12).

Seluruh algoritma DSP dan analisis data dijalankan di sini.
Komunikasi JSON terstruktur melalui stdin/stdout (1 baris = 1 objek JSON) untuk worker persisten,
atau mode single-request via argumen CLI. Log diarahkan ke stderr dan ``results/logs/backend.log``
(JANGAN pernah menulis log biasa ke stdout).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import backend_v2 as BV2
import classification as CLF
import config as C
import convolution as CV
import data_audit as DA
import data_loader as DL
import digital_filters as DF
import drift_compensation as DC
import evaluation as EV
import export_results as EX
import feature_extraction as FE
import pca_analysis as PCA_MOD
import preprocessing as PP
import signal_operations as SO
import silhouette_analysis as SIL
import spectral_analysis as SA


def _setup_logger() -> logging.Logger:
    log_dir = C.results_dir("logs")
    logger = logging.getLogger("enose_backend")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_dir / "backend.log", encoding="utf-8")
        sh = logging.StreamHandler(sys.stderr)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


LOG = _setup_logger()


class BackendError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class BackendService(BV2.BackendV2Mixin):
    """State persisten backend Python agar pemanggilan berulang dari Rust GUI sangat cepat."""

    def __init__(self):
        self.cfg = C.load_config()
        self._recs: list[DL.Recording] | None = None
        self._rec_map: dict[str, DL.Recording] = {}
        self._audit_summary: dict | None = None
        self._inventory_df: pd.DataFrame | None = None
        self._feature_cache: dict[str, pd.DataFrame] = {}

    def _ensure_loaded(self):
        if self._recs is None:
            self._recs = DL.load_all(use_cache=True)
            self._rec_map = {r.recording_id: r for r in self._recs}
            LOG.info("Dataset dimuat: %d rekaman", len(self._recs))

    def _get_recording(self, recording_id: str) -> DL.Recording:
        self._ensure_loaded()
        if not recording_id:
            raise BackendError("INVALID_PARAM", "recording_id wajib diisi")
        rec = self._rec_map.get(recording_id)
        if rec is None:
            raise BackendError("NOT_FOUND", f"recording_id '{recording_id}' tidak ditemukan")
        if not rec.read_ok:
            raise BackendError("INVALID_RECORDING", f"rekaman '{recording_id}' gagal dibaca: {rec.error}")
        return rec

    def _channel_index(self, ch: str | int) -> int:
        names = C.channel_names()
        if isinstance(ch, int):
            if 0 <= ch < C.N_NUMERIC:
                return ch
            raise BackendError("INVALID_CHANNEL", f"indeks kanal {ch} di luar 0..{C.N_NUMERIC - 1}")
        ch_s = str(ch).strip()
        if ch_s in names:
            return names.index(ch_s)
        if ch_s.isdigit():
            return self._channel_index(int(ch_s))
        raise BackendError("INVALID_CHANNEL", f"kanal '{ch}' tidak dikenal (contoh valid: G01..G39, E01..E07)")

    def _ensure_audit(self) -> dict:
        audit_dir = C.results_dir("audit")
        sum_path = audit_dir / "audit_summary.json"
        inv_path = audit_dir / "dataset_inventory.csv"
        if sum_path.exists() and inv_path.exists():
            if self._audit_summary is None:
                with open(sum_path, "r", encoding="utf-8") as f:
                    self._audit_summary = json.load(f)
                self._inventory_df = pd.read_csv(inv_path)
            return self._audit_summary
        self._audit_summary = DA.run_audit(out_dir=audit_dir, use_cache=True)
        self._inventory_df = pd.read_csv(inv_path)
        return self._audit_summary

    def _get_features_df(self, mode: str = "filtered", feature_set: str = "core",
                         filter_method: str = "savgol", filter_params: dict | None = None,
                         baseline_method: str = "difference") -> pd.DataFrame:
        self._ensure_loaded()
        self._ensure_audit()
        key_blob = json.dumps({
            "mode": mode, "fs": feature_set, "fm": filter_method,
            "fp": filter_params or {}, "bm": baseline_method, "v": C.PIPELINE_VERSION,
        }, sort_keys=True)
        key = hashlib.sha256(key_blob.encode()).hexdigest()[:16]
        if key in self._feature_cache:
            return self._feature_cache[key]

        # Cek cache disk untuk konfigurasi default umum
        disk_path = C.results_dir("features") / f"features_{mode}_{feature_set}_{key[:8]}.csv"
        if disk_path.exists():
            df = pd.read_csv(disk_path)
            self._feature_cache[key] = df
            return df

        inv = self._inventory_df
        valid_ids = set(inv[inv["valid_for_modeling"] == True]["recording_id"].astype(str))
        dup_map = dict(zip(inv["recording_id"].astype(str), inv["duplicate_group"].fillna("").astype(str)))

        recs_valid = [r for r in self._recs if r.recording_id in valid_ids]
        procs = [PP.process_recording(r, baseline_method=baseline_method, cfg=self.cfg, detect=False) for r in recs_valid]
        gas_cols = PP.selected_gas_columns()
        chain = None if mode == "raw" else [{"method": filter_method, **(filter_params or {})}]
        df = FE.build_feature_table(recs_valid, procs, gas_cols, feature_set=feature_set,
                                    filter_chain=chain, baseline_method=baseline_method, cfg=self.cfg)
        df["duplicate_group"] = df["recording_id"].map(dup_map).fillna("")
        df.to_csv(disk_path, index=False)
        self._feature_cache[key] = df
        return df

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def handle_get_dataset_summary(self, params: dict) -> tuple[dict, list[str]]:
        if params.get("force_refresh"):
            self._audit_summary = None
        summary = self._ensure_audit()
        audit_dir = C.results_dir("audit")
        dup_df = pd.read_csv(audit_dir / "duplicate_report.csv") if (audit_dir / "duplicate_report.csv").exists() else pd.DataFrame()
        inval_df = pd.read_csv(audit_dir / "invalid_recordings.csv") if (audit_dir / "invalid_recordings.csv").exists() else pd.DataFrame()
        return {
            "summary": summary,
            "duplicates_preview": dup_df.head(20).to_dict(orient="records"),
            "invalid_recordings": inval_df.to_dict(orient="records"),
            "pipeline_version": C.PIPELINE_VERSION,
            "app_version": C.APP_VERSION,
        }, []

    def handle_list_recordings(self, params: dict) -> tuple[dict, list[str]]:
        self._ensure_audit()
        df = self._inventory_df.copy()
        if params.get("batch") is not None:
            df = df[df["batch"] == int(params["batch"])]
        if params.get("chemical_key"):
            df = df[df["chemical_key"] == str(params["chemical_key"])]
        if params.get("concentration") is not None:
            df = df[df["concentration"] == int(params["concentration"])]
        if params.get("valid_only"):
            df = df[df["valid_for_modeling"] == True]
        return {"recordings": df.to_dict(orient="records"), "total": int(len(df))}, []

    def handle_list_channels(self, params: dict) -> tuple[dict, list[str]]:
        self._ensure_audit()
        cqual = pd.read_csv(C.results_dir("audit") / "channel_quality.csv")
        return {"channels": cqual.to_dict(orient="records")}, []

    def handle_get_recording(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        proc = PP.process_recording(rec, baseline_method=params.get("baseline_method", "difference"), cfg=self.cfg)
        return {
            "metadata": FE.metadata_row(rec, proc),
            "segments": proc.segments.as_dict(),
            "warnings": proc.warnings,
            "invalid_reason": proc.invalid_reason,
            "channels": C.channel_names(),
        }, proc.warnings

    def handle_get_raw_signal(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        channels = params.get("channels") or [params.get("channel", "G01")]
        idxs = [self._channel_index(c) for c in channels]
        seg = PP.get_segments(rec.states, rec.n_samples, cfg=self.cfg)
        series = {C.channel_name(j): rec.data[:, j] for j in idxs}
        return {
            "recording_id": rec.recording_id,
            "time_s": rec.time_s,
            "series": series,
            "segments": seg.as_dict(),
            "n_samples": rec.n_samples,
        }, []

    def handle_get_preprocessed_signal(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        j = self._channel_index(params.get("channel", "G01"))
        bm = params.get("baseline_method", "difference")
        proc = PP.process_recording(rec, baseline_method=bm, cfg=self.cfg)
        return {
            "recording_id": rec.recording_id,
            "channel": C.channel_name(j),
            "time_s": rec.time_s,
            "raw": proc.raw[:, j],
            "clean": proc.clean[:, j],
            "corrected": proc.corrected[:, j],
            "y0": proc.baseline_values[j],
            "segments": proc.segments.as_dict(),
            "spikes": proc.spikes.get(j, []),
            "dropouts": proc.dropouts.get(j, []),
            "channel_valid": bool(proc.channel_valid[j]),
        }, proc.warnings

    def _clean_1d(self, rec: DL.Recording, j: int, baseline_method: str = "none") -> tuple[np.ndarray, PP.ProcessedRecording]:
        proc = PP.process_recording(rec, baseline_method=baseline_method, cfg=self.cfg, detect=False)
        x = proc.corrected[:, j] if baseline_method != "none" else proc.clean[:, j]
        if not np.all(np.isfinite(x)):
            x = pd.Series(x).ffill().bfill().to_numpy()
        if not np.all(np.isfinite(x)):
            raise BackendError("INVALID_SIGNAL", f"kanal {C.channel_name(j)} pada {rec.recording_id} tidak memiliki data finit")
        return x, proc

    def handle_run_signal_operation(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        ja = self._channel_index(params.get("channel_a", "G01"))
        jb = self._channel_index(params.get("channel_b", "G02"))
        xa, _ = self._clean_1d(rec, ja)
        xb, _ = self._clean_1d(rec, jb)
        res = SO.run_operation(
            op=params.get("operation", "addition"),
            x=xa, z=xb,
            a=float(params.get("a", 1.0)),
            b=float(params.get("b", 1.0)),
            standardize_inputs=bool(params.get("standardize", False)),
        )
        return {
            "recording_id": rec.recording_id,
            "channel_a": C.channel_name(ja),
            "channel_b": C.channel_name(jb),
            "time_s": rec.time_s,
            "x": res["x"],
            "z": res["z"],
            "y": res["y"],
            "correlation": res["correlation"],
            "equation": res["equation"],
            "dimensionless": res["dimensionless"],
        }, res["warnings"]

    def handle_run_convolution(self, params: dict) -> tuple[dict, list[str]]:
        kernel_type = params.get("kernel_type", "moving_average")
        mode = params.get("mode", "same")
        boundary = params.get("boundary", "reflect")
        m_len = int(params.get("kernel_length", 11))
        sigma = float(params.get("sigma", 3.0))
        poly = int(params.get("polyorder", 2))
        fs = float(params.get("fs", 1.0))

        if kernel_type == "moving_average":
            h = CV.moving_average_kernel(m_len)
        elif kernel_type == "gaussian":
            h = CV.gaussian_kernel(sigma, m_len if params.get("kernel_length") else None)
        elif kernel_type == "savgol_smooth":
            h = CV.savgol_coeffs(m_len if m_len % 2 == 1 else m_len + 1, poly, deriv=0, delta=1.0 / fs)
        elif kernel_type == "first_derivative":
            h = CV.first_derivative_kernel(1.0 / fs)
        elif kernel_type == "savgol_deriv":
            h = CV.savgol_coeffs(m_len if m_len % 2 == 1 else m_len + 1, poly, deriv=1, delta=1.0 / fs)
        elif kernel_type == "fir_lowpass":
            h = DF.fir_lowpass_coeffs(m_len, float(params.get("cutoff_hz", 0.05)), fs=fs)
        else:
            raise BackendError("INVALID_PARAM", f"kernel_type tidak dikenal: {kernel_type}")

        synthetic = params.get("synthetic_x")
        if synthetic is not None:
            x = np.asarray(synthetic, float)
            t_in = np.arange(x.size, dtype=float)
            rec_id = "synthetic"
            ch_name = "custom"
        else:
            rec = self._get_recording(params.get("recording_id", ""))
            j = self._channel_index(params.get("channel", "G01"))
            x, _ = self._clean_1d(rec, j)
            t_in = rec.time_s
            rec_id = rec.recording_id
            ch_name = C.channel_name(j)

        if mode == "same" and boundary != "zero":
            y = CV.convolve_same_boundary(x, h, boundary=boundary)
            t_out = t_in
        else:
            y = CV.convolve(x, h, mode=mode)
            if mode == "full":
                t_out = np.arange(y.size, dtype=float)
            elif mode == "valid":
                s = (h.size - 1) // 2
                t_out = t_in[s:s + y.size] if t_in.size >= s + y.size else np.arange(y.size, dtype=float)
            else:
                t_out = t_in

        resp = CV.kernel_frequency_response(h, fs=fs, n_points=512)
        warns = []
        if mode == "same":
            warns.append("Mode 'same' berpusat (delay nominal 0) BUKAN filter kausal.")
        return {
            "recording_id": rec_id, "channel": ch_name,
            "time_in": t_in, "x": x, "time_out": t_out, "y": y,
            "kernel": h, "kernel_length": int(h.size),
            "freq_response": resp,
            "delay_samples": float((h.size - 1) / 2.0),
        }, warns

    def handle_run_filter(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        j = self._channel_index(params.get("channel", "G01"))
        bm = str(params.get("baseline_method", "none"))
        raw_orig = np.asarray(rec.data[:, j], dtype=np.float64)
        seg = PP.get_segments(rec.states, raw_orig.size, cfg=self.cfg)
        cln = PP.clean_signal_stage(
            raw_orig,
            invalid_policy=str(params.get("invalid_policy", "interpolate_short")),
            despike_method=str(params.get("despike_method", "none")),
            despike_window=int(params.get("despike_window", 7)),
            despike_k=float(params.get("despike_k", 6.0)),
            despike_min_frac=float(params.get("despike_min_frac", 0.03)),
            baseline_method=bm,
            baseline_seg=seg.baseline,
            linear_detrend=bool(params.get("linear_detrend", False)),
            max_gap=int(self.cfg["preprocessing"].get("max_gap", 10)),
            handle_saturation_code=(j >= C.N_ENV),
        )
        x_clean = cln["cleaned"]
        method = params.get("method", "savgol")
        fp = dict(params.get("filter_params") or {})
        # Izinkan parameter langsung di top-level 'parameters' seperti pada contoh kontrak API
        for k in ("window", "window_length", "polyorder", "sigma", "length", "numtaps",
                  "cutoff_hz", "order", "zero_phase", "causal", "boundary", "n_sigma", "trim"):
            if k in params and k not in fp:
                fp["window" if k == "window_length" else k] = params[k]
        fs = float(params.get("fs", 1.0))
        res = DF.run_filter(x_clean, method=method, params=fp, fs=fs)
        metrics = EV.evaluate_filter(
            x_clean, res["y"], seg, Ts=1.0 / fs, time_ms=res["time_ms"],
            n_spikes_corrected=int(res["indices_corrected"].size),
        )
        metrics["rms_raw"] = cln["report"]["rms_raw"]
        metrics["rms_cleaned"] = cln["report"]["rms_cleaned"]
        metrics["rms_filtered"] = float(np.sqrt(np.mean(np.asarray(res["y"], float) ** 2)))
        metrics["n_invalid_repaired"] = cln["report"]["n_invalid_repaired"]
        metrics["n_spikes_cleaned"] = cln["report"]["n_spikes_removed"]
        resp = DF.frequency_response(method, res["params"], fs=fs, n_points=512)
        return {
            "recording_id": rec.recording_id,
            "channel": C.channel_name(j),
            "time": rec.time_s,
            "raw": cln["raw"],
            "cleaned": x_clean,
            "cleaning_residual": cln["cleaning_residual"],
            "cleaning_report": cln["report"],
            "filtered": res["y"],
            "residual": x_clean - res["y"],
            "linear": res["linear"],
            "delay_samples": res["delay_samples"],
            "indices_corrected": res["indices_corrected"],
            "frequency_response": resp,
            "metrics": metrics,
            "segments": seg.as_dict(),
            "metadata": {"method": method, "params": res["params"]},
        }, cln["warnings"] + res["notes"]

    def handle_get_filter_response(self, params: dict) -> tuple[dict, list[str]]:
        method = params.get("method", "savgol")
        fs = float(params.get("fs", 1.0))
        resp = DF.frequency_response(method, params.get("filter_params") or params, fs=fs, n_points=512)
        return {"method": method, "linear": resp is not None, "response": resp}, (
            ["Filter non-linear tidak memiliki respons frekuensi LTI."] if resp is None else []
        )

    def handle_compare_filters(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        j = self._channel_index(params.get("channel", "G01"))
        x, proc = self._clean_1d(rec, j, baseline_method=params.get("baseline_method", "none"))
        methods = params.get("methods")
        df_cmp, signals = EV.compare_filters(x, proc.segments, methods=methods, fs=float(params.get("fs", 1.0)))
        return {
            "recording_id": rec.recording_id,
            "channel": C.channel_name(j),
            "time": rec.time_s,
            "raw": x,
            "signals": signals,
            "metrics_table": df_cmp.to_dict(orient="records"),
        }, []

    def handle_run_fft(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        j = self._channel_index(params.get("channel", "G01"))
        x_raw, proc = self._clean_1d(rec, j, baseline_method=params.get("baseline_method", "none"))
        fs = float(params.get("fs", 1.0))
        win = params.get("window", "hann")
        nfft = params.get("nfft")
        detrend = params.get("detrend", "constant")

        # Opsional pemotongan segmen (all | baseline | exposure)
        seg_name = params.get("segment", "all")
        if seg_name == "baseline":
            s0, s1 = proc.segments.baseline
            x_raw = x_raw[s0:s1]
        elif seg_name == "exposure":
            s0, s1 = proc.segments.exposure
            x_raw = x_raw[s0:s1]

        sp_raw = SA.amplitude_spectrum(x_raw, fs=fs, window=win, nfft=nfft, detrend=detrend)
        out = {"recording_id": rec.recording_id, "channel": C.channel_name(j), "segment": seg_name,
               "raw_spectrum": sp_raw, "hold_stats": SA.hold_statistics(x_raw)}

        if params.get("filter_method"):
            x_filt = DF.run_filter(x_raw, params["filter_method"], params.get("filter_params"), fs=fs)["y"]
            out["filtered_spectrum"] = SA.amplitude_spectrum(x_filt, fs=fs, window=win, nfft=nfft, detrend=detrend)
        return out, [sp_raw["note"]]

    def handle_run_psd(self, params: dict) -> tuple[dict, list[str]]:
        rec = self._get_recording(params.get("recording_id", ""))
        j = self._channel_index(params.get("channel", "G01"))
        x_raw, proc = self._clean_1d(rec, j, baseline_method=params.get("baseline_method", "none"))
        fs = float(params.get("fs", 1.0))
        nperseg = int(params.get("nperseg", 256))
        overlap = float(params.get("overlap", 0.5))
        win = params.get("window", "hann")
        seg_name = params.get("segment", "all")
        if seg_name == "baseline":
            s0, s1 = proc.segments.baseline
            x_raw = x_raw[s0:s1]
        elif seg_name == "exposure":
            s0, s1 = proc.segments.exposure
            x_raw = x_raw[s0:s1]

        psd_raw = SA.welch_psd(x_raw, fs=fs, nperseg=nperseg, overlap=overlap, window=win)
        out = {"recording_id": rec.recording_id, "channel": C.channel_name(j), "segment": seg_name,
               "raw_psd": psd_raw, "hold_stats": SA.hold_statistics(x_raw)}
        if params.get("filter_method"):
            x_filt = DF.run_filter(x_raw, params["filter_method"], params.get("filter_params"), fs=fs)["y"]
            out["filtered_psd"] = SA.welch_psd(x_filt, fs=fs, nperseg=nperseg, overlap=overlap, window=win)
        return out, []

    def handle_extract_features(self, params: dict) -> tuple[dict, list[str]]:
        mode = params.get("mode", "filtered")
        fset = params.get("feature_set", "core")
        df = self._get_features_df(
            mode=mode, feature_set=fset,
            filter_method=params.get("filter_method", "savgol"),
            filter_params=params.get("filter_params"),
            baseline_method=params.get("baseline_method", "difference"),
        )
        rec_id = params.get("recording_id")
        ch = params.get("channel", "G01")
        preview_rows = []
        if rec_id:
            sub = df[df["recording_id"] == rec_id]
        else:
            sub = df.head(30)
        for _, r in sub.iterrows():
            item = {k: r[k] for k in FE.METADATA_COLUMNS if k in r}
            for col in FE.feature_columns(df):
                if ch == "ALL" or col.startswith(f"{ch}__"):
                    item[col] = r[col]
            preview_rows.append(item)
        return {
            "mode": mode, "feature_set": fset,
            "n_recordings": int(len(df)),
            "n_features": int(len(FE.feature_columns(df))),
            "rows": preview_rows,
            "feature_dictionary": FE.feature_dictionary().to_dict(orient="records"),
        }, []

    def handle_run_pca(self, params: dict) -> tuple[dict, list[str]]:
        mode = params.get("mode", "filtered")
        fset = params.get("feature_set", "core")
        df = self._get_features_df(
            mode=mode, feature_set=fset,
            filter_method=params.get("filter_method", "savgol"),
            filter_params=params.get("filter_params"),
            baseline_method=params.get("baseline_method", "difference"),
        )
        warns = []
        if mode == "compensated":
            ref = params.get("reference_chemical", "siqingfunan")
            cmethod = params.get("compensation_method", "ratio")
            sp = DC.split_target_honest(df)
            mod = DC.fit_compensation(sp["source"], sp["target_cal"], ref, method=cmethod)
            b2 = df[df["batch"] == 2].copy()
            b2_comp = DC.apply_compensation(b2, mod)
            df = pd.concat([df[df["batch"] == 1], b2_comp], ignore_index=True)
            warns.extend(mod["warnings"])

        concs = params.get("concentrations")
        res = PCA_MOD.run_pca(df, n_components=int(params.get("n_components", 3)),
                              concentrations=concs, scale=bool(params.get("scale", True)))
        return {
            "mode": mode, "feature_set": fset,
            "n_samples": res["n_samples"], "n_features": res["n_features"],
            "explained_variance_ratio": res["explained_variance_ratio"],
            "cumulative_variance_ratio": res["cumulative_variance_ratio"],
            "points": res["points"],
            "top_loadings": res["top_loadings"],
        }, warns

    def handle_run_silhouette(self, params: dict) -> tuple[dict, list[str]]:
        mode = params.get("mode", "filtered")
        fset = params.get("feature_set", "core")
        df = self._get_features_df(
            mode=mode, feature_set=fset,
            filter_method=params.get("filter_method", "savgol"),
            filter_params=params.get("filter_params"),
            baseline_method=params.get("baseline_method", "difference"),
        )
        warns = []
        if mode == "compensated":
            ref = params.get("reference_chemical", "siqingfunan")
            cmethod = params.get("compensation_method", "ratio")
            sp = DC.split_target_honest(df)
            mod = DC.fit_compensation(sp["source"], sp["target_cal"], ref, method=cmethod)
            b2_comp = DC.apply_compensation(df[df["batch"] == 2].copy(), mod)
            df = pd.concat([df[df["batch"] == 1], b2_comp], ignore_index=True)
            warns.extend(mod["warnings"])

        res = SIL.compute_batch_silhouette(
            df, concentrations=params.get("concentrations"),
            use_pca2d=bool(params.get("use_pca2d", False)),
        )
        return {
            "mode": mode,
            "space": res["space"],
            "mean_silhouette": res["mean_silhouette"],
            "lowest_drift_candidate": res["lowest_drift_candidate"],
            "highest_drift_candidate": res["highest_drift_candidate"],
            "per_chemical": res["per_chemical"].to_dict(orient="records"),
            "per_chemical_concentration": res["per_chemical_concentration"].to_dict(orient="records"),
            "note": "Silhouette antar-batch tinggi menandakan pemisahan batch (indikator drift), BUKAN performa sensor lebih baik.",
        }, warns

    def handle_run_drift_compensation(self, params: dict) -> tuple[dict, list[str]]:
        fset = params.get("feature_set", "core")
        df = self._get_features_df(
            mode="filtered", feature_set=fset,
            filter_method=params.get("filter_method", "savgol"),
            filter_params=params.get("filter_params"),
            baseline_method=params.get("baseline_method", "difference"),
        )
        cols = FE.feature_columns(df)
        sp = DC.split_target_honest(df, calibration_reps=params.get("calibration_repetitions"))
        sel = DC.select_reference_from_calibration(sp["source"], sp["target_cal"], cols)
        ref = params.get("reference_chemical") or sel["lowest_silhouette"]["chemical_key"]
        cmethod = params.get("method", "ratio")

        mod = DC.fit_compensation(sp["source"], sp["target_cal"], ref, method=cmethod, feature_cols=cols)
        eval_comp = DC.apply_compensation(sp["target_eval"], mod)

        # Before vs After pada (source + target_eval) — evaluasi jujur pada target_eval
        before_df = pd.concat([sp["source"], sp["target_eval"]], ignore_index=True)
        after_df = pd.concat([sp["source"], eval_comp], ignore_index=True)

        sil_before = SIL.compute_batch_silhouette(before_df, cols)
        sil_after = SIL.compute_batch_silhouette(after_df, cols)
        cd_before = DC.centroid_distance_summary(sp["source"], sp["target_eval"], cols)
        cd_after = DC.centroid_distance_summary(sp["source"], eval_comp, cols)

        # PCA bersama sebelum & sesudah (fit di source + target_eval sebelum, atau proyeksi bersama)
        pca_before = PCA_MOD.run_pca(before_df, n_components=2, feature_cols=cols)
        pca_after = PCA_MOD.run_pca(after_df, n_components=2, feature_cols=cols)

        return {
            "method": cmethod,
            "reference_chemical": ref,
            "calibration_selection": {
                "lowest_silhouette": sel["lowest_silhouette"],
                "highest_silhouette": sel["highest_silhouette"],
                "n_source": sel["n_source"],
                "n_target_cal": sel["n_target_cal"],
                "n_target_eval": int(len(sp["target_eval"])),
            },
            "mean_silhouette_before": sil_before["mean_silhouette"],
            "mean_silhouette_after": sil_after["mean_silhouette"],
            "centroid_distance_before": cd_before["global_centroid_distance"],
            "centroid_distance_after": cd_after["global_centroid_distance"],
            "silhouette_before": sil_before["per_chemical"].to_dict(orient="records"),
            "silhouette_after": sil_after["per_chemical"].to_dict(orient="records"),
            "feature_status": mod["feature_status"].head(60).to_dict(orient="records"),
            "pca_before_points": pca_before["points"],
            "pca_after_points": pca_after["points"],
        }, mod["warnings"]

    def handle_run_classification(self, params: dict) -> tuple[dict, list[str]]:
        fset = params.get("feature_set", "core")
        df_raw = self._get_features_df(mode="raw", feature_set=fset)
        df_filt = self._get_features_df(
            mode="filtered", feature_set=fset,
            filter_method=params.get("filter_method", "savgol"),
            filter_params=params.get("filter_params"),
            baseline_method=params.get("baseline_method", "difference"),
        )
        res = CLF.run_drift_experiments(
            df_raw, df_filt,
            model_name=params.get("model", "lda"),
            k=int(params.get("k", 5)),
            comp_method=params.get("compensation_method", "ratio"),
            calibration_reps=params.get("calibration_repetitions"),
        )
        return {
            "model": res["model"],
            "k": res["k"],
            "compensation_method": res["compensation_method"],
            "low_silhouette_ref": res["low_silhouette_ref"],
            "high_silhouette_ref": res["high_silhouette_ref"],
            "split_counts": res["split_counts"],
            "experiments": res["experiments"],
        }, []

    def handle_export_results(self, params: dict) -> tuple[dict, list[str]]:
        kind = params.get("kind", "summary")
        fmt = params.get("format", "json").lower()
        out_dir = C.results_dir("exports")
        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        if kind == "features":
            df = self._get_features_df(mode=params.get("mode", "filtered"),
                                       feature_set=params.get("feature_set", "core"))
            p = EX.export_dataframe_csv(df, out_dir / f"features_{ts}.csv",
                                        {"kind": "features", "mode": params.get("mode", "filtered")})
            return {"exported_path": str(p)}, []
        if kind == "signal_plot":
            rec = self._get_recording(params.get("recording_id", ""))
            j = self._channel_index(params.get("channel", "G01"))
            x, _ = self._clean_1d(rec, j)
            method = params.get("method", "savgol")
            y = DF.run_filter(x, method, params.get("filter_params"))["y"]
            ext = "svg" if fmt == "svg" else "png"
            p = EX.export_signal_figure(
                rec.time_s, {"Raw": x, f"Filtered ({method})": y},
                title=f"{rec.recording_id} — {C.channel_name(j)} ({method})",
                xlabel="Time (s)", ylabel="Sensor Response (raw units)",
                out_path=out_dir / f"{rec.recording_id}_{C.channel_name(j)}_{method}_{ts}.{ext}",
                fmt=ext, dpi=300,
                caption=f"Source: {rec.recording_id} | Method: {method} | Pipeline v{C.PIPELINE_VERSION}",
            )
            return {"exported_path": str(p)}, []
        # Default: analysis summary JSON
        summary = self._ensure_audit()
        p = EX.export_json_payload({"audit_summary": summary, "config": self.cfg},
                                   out_dir / f"analysis_summary_{ts}.json")
        return {"exported_path": str(p)}, []

    def dispatch(self, req: dict) -> dict:
        req_id = req.get("request_id", "unknown")
        action = req.get("action") or req.get("method")
        ds_gen = req.get("dataset_generation")
        params = req.get("parameters") or {}
        if req.get("dataset_id") and "dataset_id" not in params:
            params = {**params, "dataset_id": req["dataset_id"]}
        if req.get("recording_id") and "recording_id" not in params:
            params = {**params, "recording_id": req["recording_id"]}
        if not isinstance(params, dict):
            return {"request_id": req_id, "protocol_version": "2.0", "dataset_generation": ds_gen,
                    "status": "error", "error": {"code": "INVALID_PARAM", "message": "parameters harus objek JSON"}, "warnings": []}
        handlers = {
            # V1 Actions (100% dipertahankan)
            "get_dataset_summary": self.handle_get_dataset_summary,
            "list_recordings": self.handle_list_recordings,
            "list_channels": self.handle_list_channels,
            "get_recording": self.handle_get_recording,
            "get_raw_signal": self.handle_get_raw_signal,
            "get_preprocessed_signal": self.handle_get_preprocessed_signal,
            "run_signal_operation": self.handle_run_signal_operation,
            "run_convolution": self.handle_run_convolution,
            "run_filter": self.handle_run_filter,
            "get_filter_response": self.handle_get_filter_response,
            "compare_filters": self.handle_compare_filters,
            "run_fft": self.handle_run_fft,
            "run_psd": self.handle_run_psd,
            "extract_features": self.handle_extract_features,
            "run_pca": self.handle_run_pca,
            "run_silhouette": self.handle_run_silhouette,
            "run_drift_compensation": self.handle_run_drift_compensation,
            "run_classification": self.handle_run_classification,
            "export_results": self.handle_export_results,
            "ping": lambda _: ({"pong": True, "pipeline_version": C.PIPELINE_VERSION, "protocol_version": "2.0"}, []),
            # V2 Multi-Dataset Actions
            "get_system_status": self.handle_get_system_status,
            "list_datasets": self.handle_list_datasets,
            "get_dataset_capabilities": self.handle_get_dataset_capabilities,
            "list_recordings_v2": self.handle_list_recordings_v2,
            "get_recording_v2": self.handle_get_recording_v2,
            "get_signal_v2": self.handle_get_signal_v2,
            "run_signal_operation_v2": self.handle_run_signal_operation_v2,
            "run_convolution_v2": self.handle_run_convolution_v2,
            "get_recommended_filters": self.handle_get_recommended_filters,
            "apply_filter_v2": self.handle_apply_filter_v2,
            "compute_spectrum_v2": self.handle_compute_spectrum_v2,
            "compute_stft_v2": self.handle_compute_stft_v2,
            "extract_features_v2": self.handle_extract_features_v2,
            "run_pca_v2": self.handle_run_pca_v2,
            "run_classification_v2": self.handle_run_classification_v2,
            "run_regression_v2": self.handle_run_regression_v2,
            "get_data_quality_v2": self.handle_get_data_quality_v2,
            "analyze_dataset_specific": self.handle_analyze_dataset_specific,
            "run_validation_center": self.handle_run_validation_center,
            "export_results_v2": self.handle_export_results_v2,
        }
        fn = handlers.get(action)
        if fn is None:
            return {"request_id": req_id, "protocol_version": "2.0", "dataset_generation": ds_gen,
                    "status": "error", "error": {"code": "UNKNOWN_ACTION", "message": f"action tidak dikenal: {action}"}, "warnings": []}
        t0 = time.perf_counter()
        try:
            data, warns = fn(params)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return EX.sanitize_json({
                "request_id": req_id, "protocol_version": "2.0", "dataset_generation": ds_gen,
                "elapsed_ms": dt_ms, "status": "success", "data": data, "warnings": warns or [],
            })
        except (BackendError, BV2.CapabilityError, DL.DatasetError, DF.FilterError, ValueError, KeyError) as e:
            code = getattr(e, "code", "BAD_REQUEST")
            return {"request_id": req_id, "protocol_version": "2.0", "dataset_generation": ds_gen,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": "error", "error": {"code": code, "message": str(e)}, "warnings": []}
        except Exception as e:
            LOG.error("Unhandled error on action=%s: %s\n%s", action, e, traceback.format_exc())
            return {"request_id": req_id, "protocol_version": "2.0", "dataset_generation": ds_gen,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": "error", "error": {"code": "INTERNAL_ERROR", "message": str(e)}, "warnings": []}


def serve_worker():
    """Persistent stdin/stdout JSON-lines worker untuk Rust GUI."""
    svc = BackendService()
    LOG.info("Python backend worker siap menerima request JSON per baris di stdin.")
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            req = json.loads(s)
        except json.JSONDecodeError as e:
            resp = {"request_id": None, "status": "error",
                    "error": {"code": "INVALID_JSON", "message": str(e)}, "warnings": []}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = svc.dispatch(req)
        sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="E-NOSE SIGNAL LAB Python Backend")
    ap.add_argument("--worker", action="store_true", help="Jalankan persistent JSON stdin/stdout worker")
    ap.add_argument("--request", type=str, help="Eksekusi satu JSON request string dan keluar")
    args = ap.parse_args()
    if args.worker:
        serve_worker()
    elif args.request:
        svc = BackendService()
        req = json.loads(args.request)
        print(json.dumps(svc.dispatch(req), allow_nan=False, indent=2))
    else:
        serve_worker()


if __name__ == "__main__":
    main()
