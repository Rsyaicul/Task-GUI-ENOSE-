"""Handler V2 multi-dataset terpadu untuk Python Backend (E-NOSE SIGNAL LAB V2.0).

Seluruh operasi ilmiah, kapabilitas, filter, spektral, regresi, PCA, klasifikasi,
dan audit lintas 8 keluarga dataset dieksekusi di sini dan dipanggil oleh ``backend.py``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import classification as CLF
import config as C
import convolution as CV
import data_audit as DA
import data_loader as DL
import dataset_capabilities as CAP
import dataset_registry as REG
import digital_filters as DF
import filter_recommendation as FREC
import preprocessing as PP
import regression as REG_MOD
import scientific_export as SEX
import signal_operations as SO
import spectral_analysis as SA
import validation as VAL
from recording_model import LoadResult, RecordingV2


class CapabilityError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class BackendV2Mixin:
    """Mixin handler V2 yang menjaga kompatibilitas penuh dengan V1 ``BackendService``."""

    def _v2_load(self, dataset_id: str) -> LoadResult:
        REG.get_dataset_spec(dataset_id)
        res = DL.load_dataset(dataset_id, use_cache=True)
        return res

    def _v2_require_ok(self, dataset_id: str) -> LoadResult:
        res = self._v2_load(dataset_id)
        if res.status == "BLOCKED":
            raise CapabilityError("DATASET_BLOCKED", f"Dataset '{dataset_id}' berstatus BLOCKED: {res.status_reason}")
        return res

    def _v2_get_rec(self, dataset_id: str, recording_id: str = "") -> RecordingV2:
        res = self._v2_require_ok(dataset_id)
        if not res.recordings:
            raise CapabilityError("NOT_FOUND", f"Dataset '{dataset_id}' tidak memiliki rekaman.")
        if not recording_id:
            for r in res.recordings:
                if r.quality_flags.get("valid_for_analysis", True):
                    return r
            return res.recordings[0]
        for r in res.recordings:
            if r.recording_id == recording_id:
                return r
        raise CapabilityError("NOT_FOUND", f"recording_id '{recording_id}' tidak ditemukan pada '{dataset_id}'.")

    @staticmethod
    def _v2_clean_channel(rec: RecordingV2, ch: str | int, baseline_method: str = "none") -> tuple[np.ndarray, np.ndarray, int, list[str]]:
        idx = rec.channel_index(ch)
        x = np.asarray(rec.values[:, idx], dtype=np.float64).copy()
        ax = np.asarray(rec.independent_axis, dtype=np.float64)
        warns: list[str] = []
        mask = rec.valid_mask()
        if not np.all(mask):
            n_bad = int((~mask).sum())
            warns.append(f"{n_bad} sampel non-finit/tidak valid disaring atau diinterpolasi linear lokal.")
            good = np.isfinite(x)
            if good.sum() < 2:
                raise CapabilityError("INVALID_SIGNAL", f"Kanal '{rec.channel_names[idx]}' tidak cukup data finit.")
            if not np.all(good):
                x = np.interp(np.arange(x.size), np.flatnonzero(good), x[good])
        if baseline_method == "difference":
            b_end = min(len(x), max(5, len(x) // 10))
            if rec.dataset_id == "calibration" and "segments" in rec.metadata:
                b0, b1 = rec.metadata["segments"]["baseline"]
                if b1 > b0:
                    y0 = float(np.mean(x[b0:b1]))
                else:
                    y0 = float(np.mean(x[:b_end]))
            else:
                y0 = float(np.mean(x[:b_end]))
            x = x - y0
        elif baseline_method == "relative":
            b_end = min(len(x), max(5, len(x) // 10))
            y0 = float(np.mean(x[:b_end]))
            if abs(y0) > 1e-6:
                x = (x - y0) / y0
            else:
                warns.append("Baseline ~0; koreksi relatif dilewati untuk mencegah pembagian nol.")
        elif baseline_method == "zscore":
            sd = float(np.std(x))
            if sd > 1e-12:
                x = (x - float(np.mean(x))) / sd
        return ax, x, idx, warns

    # ------------------------------------------------------------------
    # Registry, status, dan kapabilitas
    # ------------------------------------------------------------------

    def handle_get_system_status(self, params: dict) -> tuple[dict, list[str]]:
        import platform
        entries = REG.list_registry_entries()
        return {
            "app_name": C.APP_NAME,
            "app_version": C.APP_VERSION,
            "protocol_version": "2.0",
            "python_version": platform.python_version(),
            "datasets_root": str(C.datasets_root()),
            "n_datasets_total": len(entries),
            "n_datasets_available": sum(1 for e in entries if e["status"] != "BLOCKED"),
            "blocked_datasets": [e["dataset_id"] for e in entries if e["status"] == "BLOCKED"],
        }, []

    def handle_list_datasets(self, params: dict) -> tuple[dict, list[str]]:
        entries = REG.list_registry_entries()
        audit_dir = C.results_dir("audit")
        rec_counts: dict[str, tuple[int, int]] = {}
        ch_counts: dict[str, int] = {}
        if (audit_dir / "data_quality_summary.csv").exists():
            try:
                qdf = pd.read_csv(audit_dir / "data_quality_summary.csv")
                for _, row in qdf.iterrows():
                    rec_counts[str(row["dataset_id"])] = (int(row["n_recordings"]), int(row["n_valid"]))
            except Exception:
                pass
        if (audit_dir / "channel_metadata.csv").exists():
            try:
                cdf = pd.read_csv(audit_dir / "channel_metadata.csv")
                for did_k, grp in cdf.groupby("dataset_id"):
                    ch_counts[str(did_k)] = int(len(grp))
            except Exception:
                pass
        out = []
        for e in entries:
            did = e["dataset_id"]
            caps = CAP.get_dataset_capabilities(did)
            n_tot, n_val = rec_counts.get(did, (0, 0))
            out.append({
                **e,
                "n_recordings": n_tot,
                "n_valid": n_val,
                "n_channels": ch_counts.get(did, 0),
                "capabilities": caps["capabilities"],
            })
        return {"datasets": out, "total": len(out)}, []

    def handle_get_dataset_capabilities(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        if rid:
            res = self._v2_load(did)
            if res.status != "BLOCKED":
                for r in res.recordings:
                    if r.recording_id == rid:
                        return CAP.get_recording_capabilities(r), list(res.warnings)
        return CAP.get_dataset_capabilities(did), []

    def handle_list_recordings_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        res = self._v2_load(did)
        recs = res.recordings
        if params.get("valid_only"):
            recs = [r for r in recs if r.quality_flags.get("valid_for_analysis", True)]
        search = str(params.get("search", "")).strip().lower()
        if search:
            recs = [r for r in recs if search in r.recording_id.lower() or search in r.recording_name.lower()
                    or search in str(r.class_label or "").lower()]
        limit = int(params.get("limit", 500))
        summaries = [r.summary_dict() for r in recs[:limit]]
        channels = recs[0].channel_names if recs else []
        return {
            "dataset_id": did,
            "status": res.status,
            "status_reason": res.status_reason,
            "total": len(recs),
            "returned": len(summaries),
            "channels": channels,
            "recordings": summaries,
            "doc_info": res.doc_info,
        }, list(res.warnings)

    def handle_get_recording_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        rec = self._v2_get_rec(did, rid)
        caps = CAP.get_recording_capabilities(rec)
        # Pilih kanal gas pertama jika ada, else indeks 0
        def_ch_idx = 0
        for i, ct in enumerate(rec.channel_types):
            if ct == "gas_sensor":
                def_ch_idx = i
                break
        return {
            "summary": rec.summary_dict(),
            "channel_names": rec.channel_names,
            "channel_units": rec.channel_units,
            "channel_types": rec.channel_types,
            "channel_metadata": rec.channel_metadata,
            "default_channel": rec.channel_names[def_ch_idx],
            "capabilities": caps["capabilities"],
            "metadata": rec.metadata,
            "quality_flags": rec.quality_flags,
            "axis": rec.independent_axis,
            "default_signal": rec.values[:, def_ch_idx],
        }, []

    def handle_get_signal_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        ch = params.get("channel", 0)
        bm = str(params.get("baseline_method", "none"))
        rec = self._v2_get_rec(did, rid)
        ax_raw, raw_y, idx, w = self._v2_clean_channel(rec, ch, baseline_method="none")
        _, corr_y, _, w2 = self._v2_clean_channel(rec, ch, baseline_method=bm)
        series_map: dict[str, Any] = {}
        req_chs = params.get("channels")
        if isinstance(req_chs, list) and req_chs:
            for c_item in req_chs[:12]:
                try:
                    _, cy, cidx, _ = self._v2_clean_channel(rec, c_item, baseline_method=bm)
                    series_map[rec.channel_names[cidx]] = cy
                except Exception:
                    continue
        else:
            series_map[rec.channel_names[idx]] = corr_y if bm != "none" else raw_y
        bad_indices = [int(i) for i in np.flatnonzero(~np.isfinite(rec.values[:, idx]))[:200]]
        return {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel": rec.channel_names[idx],
            "channel_unit": rec.channel_units[idx],
            "channel_names": rec.channel_names,
            "axis": ax_raw,
            "axis_type": rec.axis_type,
            "axis_unit": rec.axis_unit,
            "raw": raw_y,
            "corrected": corr_y,
            "series": series_map,
            "invalid_indices": bad_indices,
            "baseline_method": bm,
            "n_samples": rec.n_samples,
            "sampling_interval": rec.sampling_interval,
            "sampling_frequency_hz": rec.sampling_frequency_hz,
            "frequency_unit": rec.frequency_unit,
        }, w + w2

    # ------------------------------------------------------------------
    # DSP Lintas Dataset
    # ------------------------------------------------------------------

    def handle_run_signal_operation_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        rec = self._v2_get_rec(did, rid)
        ax, xa, ia, w1 = self._v2_clean_channel(rec, params.get("channel_a", 0))
        ch_b_param = params.get("channel_b", min(1, rec.n_channels - 1))
        _, xb, ib, w2 = self._v2_clean_channel(rec, ch_b_param)
        res = SO.run_operation(
            op=str(params.get("operation", "addition")),
            x=xa, z=xb,
            a=float(params.get("a", 1.0)),
            b=float(params.get("b", 1.0)),
            standardize_inputs=bool(params.get("standardize", False)),
        )
        return {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel_a": rec.channel_names[ia],
            "channel_b": rec.channel_names[ib],
            "axis": ax,
            "axis_unit": rec.axis_unit,
            "x": res["x"],
            "z": res["z"],
            "y": res["y"],
            "correlation": res["correlation"],
            "equation": res["equation"],
            "dimensionless": res["dimensionless"],
        }, w1 + w2 + res["warnings"]

    def handle_run_convolution_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        rec = self._v2_get_rec(did, rid)
        ax, x, idx, w = self._v2_clean_channel(rec, params.get("channel", 0))
        ktype = str(params.get("kernel_type", "moving_average"))
        mode = str(params.get("mode", "same"))
        boundary = str(params.get("boundary", "reflect"))
        m_len = int(params.get("kernel_length", 11))
        if m_len >= x.size and x.size >= 5:
            m_len = max(3, (x.size // 2) | 1)
            w.append(f"Panjang kernel disesuaikan ke {m_len} agar sesuai panjang rekaman N={x.size}.")
        sigma = float(params.get("sigma", 1.5 if x.size < 100 else 3.0))
        poly = min(int(params.get("polyorder", 2)), max(1, m_len - 1))
        delta = float(rec.sampling_interval or 1.0)
        fs_eq = float(rec.spectral_fs or 1.0)

        if ktype == "moving_average":
            h = CV.moving_average_kernel(m_len)
        elif ktype == "gaussian":
            h = CV.gaussian_kernel(sigma, m_len)
        elif ktype == "savgol_smooth":
            odd_m = m_len if m_len % 2 == 1 else max(3, m_len - 1)
            h = CV.savgol_coeffs(odd_m, min(poly, odd_m - 1), deriv=0, delta=delta)
        elif ktype == "first_derivative":
            h = CV.first_derivative_kernel(delta)
        elif ktype == "savgol_deriv":
            odd_m = m_len if m_len % 2 == 1 else max(3, m_len - 1)
            h = CV.savgol_coeffs(odd_m, min(poly, odd_m - 1), deriv=1, delta=delta)
        elif ktype == "fir_lowpass":
            ok, reason = CAP.check_capability(rec, "temporal_filtering")
            if not ok:
                raise CapabilityError("CAPABILITY_DISABLED", reason)
            fc = min(float(params.get("cutoff_hz", 0.05)), 0.45 * fs_eq)
            h = DF.fir_lowpass_coeffs(m_len, fc, fs=fs_eq)
        else:
            raise CapabilityError("INVALID_PARAM", f"kernel_type '{ktype}' tidak dikenal.")

        if mode == "same" and boundary != "zero":
            y = CV.convolve_same_boundary(x, h, boundary=boundary)
            t_out = ax
        else:
            y = CV.convolve(x, h, mode=mode)
            if mode == "full":
                t_out = np.arange(y.size, dtype=float)
            elif mode == "valid":
                s = (h.size - 1) // 2
                t_out = ax[s:s + y.size] if ax.size >= s + y.size else np.arange(y.size, dtype=float)
            else:
                t_out = ax

        resp = CV.kernel_frequency_response(h, fs=fs_eq, n_points=512) if rec.frequency_unit else None
        return {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel": rec.channel_names[idx],
            "axis_unit": rec.axis_unit,
            "frequency_unit": rec.frequency_unit,
            "time_in": ax,
            "x": x,
            "time_out": t_out,
            "y": y,
            "kernel": h,
            "kernel_length": int(h.size),
            "freq_response": resp,
            "delay_samples": float((h.size - 1) / 2.0),
        }, w

    def handle_get_recommended_filters(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        ch = params.get("channel", 0)
        rec = self._v2_get_rec(did, rid)
        out = FREC.recommend_filters(rec, channel=ch)
        return out, []

    def handle_apply_filter_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        ch = params.get("channel", 0)
        bm = str(params.get("baseline_method", "none"))
        method = str(params.get("method", "savgol"))
        rec = self._v2_get_rec(did, rid)
        idx = rec.channel_index(ch)
        ax = np.asarray(rec.independent_axis, dtype=np.float64)
        raw_orig = np.asarray(rec.values[:, idx], dtype=np.float64)

        b_seg = None
        if rec.dataset_id == "calibration" and "segments" in rec.metadata:
            b0, b1 = rec.metadata["segments"].get("baseline", [0, 0])
            if b1 > b0:
                b_seg = (int(b0), int(b1))

        cln = PP.clean_signal_stage(
            raw_orig,
            invalid_policy=str(params.get("invalid_policy", "interpolate_short")),
            despike_method=str(params.get("despike_method", "none")),
            despike_window=int(params.get("despike_window", 7)),
            despike_k=float(params.get("despike_k", 6.0)),
            despike_min_frac=float(params.get("despike_min_frac", 0.03)),
            baseline_method=bm,
            baseline_seg=b_seg,
            linear_detrend=bool(params.get("linear_detrend", False)),
            handle_saturation_code=(rec.channel_types[idx] == "gas_sensor" and rec.dataset_id == "calibration"),
        )
        x_clean = cln["cleaned"]

        fp = dict(params.get("filter_params") or {})
        for k in ("window", "window_length", "polyorder", "sigma", "length", "numtaps",
                  "cutoff_hz", "lowcut_hz", "highcut_hz", "order", "zero_phase", "causal", "boundary", "n_sigma", "trim"):
            if k in params and k not in fp:
                fp["window" if k == "window_length" else k] = params[k]

        res = DF.run_filter_checked(rec, x_clean, method=method, params=fp)
        fs_hz = float(rec.sampling_frequency_hz or 1.0)
        resp = DF.frequency_response(method, res["params"], fs=fs_hz, n_points=512) if rec.frequency_unit else None
        rec_eval = FREC._signal_metrics(x_clean, res["y"], res["delay_samples"], res["time_ms"])
        rec_eval["n_corrected"] = int(res["indices_corrected"].size)
        rec_eval["rms_raw_uncleaned"] = cln["report"]["rms_raw"]
        rec_eval["rms_cleaned"] = cln["report"]["rms_cleaned"]
        rec_eval["n_invalid_repaired"] = cln["report"]["n_invalid_repaired"]
        rec_eval["n_spikes_cleaned"] = cln["report"]["n_spikes_removed"]
        return {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel": rec.channel_names[idx],
            "channel_unit": rec.channel_units[idx],
            "n_samples": int(x_clean.size),
            "sampling_interval": rec.sampling_interval,
            "sampling_frequency_hz": rec.sampling_frequency_hz,
            "axis": ax,
            "axis_type": rec.axis_type,
            "axis_unit": rec.axis_unit,
            "frequency_unit": rec.frequency_unit,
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
            "metrics": rec_eval,
            "metadata": {"method": method, "params": res["params"]},
        }, cln["warnings"] + list(res["notes"])

    def handle_compute_spectrum_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        ch = params.get("channel", 0)
        rec = self._v2_get_rec(did, rid)

        if rec.frequency_unit is None or rec.spectral_fs is None:
            raise CapabilityError(
                "CAPABILITY_DISABLED",
                f"Spektrum Fourier tidak didukung untuk {did}/{rec.recording_id} (sumbu='{rec.axis_type}', regular={rec.sampling_regular})."
            )
        ax, x_raw, idx, w = self._v2_clean_channel(rec, ch, baseline_method=str(params.get("baseline_method", "none")))
        win = str(params.get("window", "hann"))
        nfft = params.get("nfft")
        detrend = str(params.get("detrend", "constant"))
        sp_raw = SA.compute_spectrum_v2(x_raw, rec.spectral_fs, rec.frequency_unit, window=win, nfft=nfft, detrend=detrend)

        out: dict[str, Any] = {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel": rec.channel_names[idx],
            "axis_type": rec.axis_type,
            "frequency_unit": rec.frequency_unit,
            "raw_spectrum": sp_raw,
            "hold_stats": SA.hold_statistics(x_raw),
        }
        if params.get("filter_method"):
            f_res = DF.run_filter_checked(rec, x_raw, str(params["filter_method"]), params.get("filter_params"))
            out["filtered_spectrum"] = SA.compute_spectrum_v2(
                f_res["y"], rec.spectral_fs, rec.frequency_unit, window=win, nfft=nfft, detrend=detrend
            )
        return out, w + [sp_raw["note"]]

    def handle_compute_stft_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        rid = str(params.get("recording_id", ""))
        ch = params.get("channel", 0)
        rec = self._v2_get_rec(did, rid)
        ok, reason = CAP.check_capability(rec, "stft")
        if not ok:
            raise CapabilityError("CAPABILITY_DISABLED", reason)
        _, x, idx, w = self._v2_clean_channel(rec, ch, baseline_method=str(params.get("baseline_method", "none")))
        fs = float(rec.sampling_frequency_hz)
        nperseg = min(int(params.get("nperseg", 128)), max(16, x.size // 3))
        overlap = float(params.get("overlap", 0.75))
        t_s, f_hz, mag = SA.stft_magnitude(x, fs=fs, nperseg=nperseg, overlap=overlap, window=str(params.get("window", "hann")))
        return {
            "dataset_id": did,
            "recording_id": rec.recording_id,
            "channel": rec.channel_names[idx],
            "time_s": t_s,
            "freq_hz": f_hz,
            "magnitude": mag,
            "nperseg": nperseg,
        }, w

    # ------------------------------------------------------------------
    # Fitur, PCA, Regresi, Klasifikasi, Kualitas, Analisis Spesifik
    # ------------------------------------------------------------------

    def handle_extract_features_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        res = self._v2_require_ok(did)
        recs = [r for r in res.recordings if r.quality_flags.get("valid_for_analysis", True)]
        max_recs = int(params.get("max_recordings", 120))
        ch_param = params.get("channel")
        rows = []
        for r in recs[:max_recs]:
            c_idx = r.channel_index(ch_param) if ch_param is not None else 0
            x = np.asarray(r.values[r.valid_mask(), c_idx], dtype=float)
            if x.size < 2:
                continue
            item = {
                "recording_id": r.recording_id,
                "class_label": str(r.class_label) if r.class_label is not None else "",
                "group": r.experimental_group_id,
                "channel": r.channel_names[c_idx],
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "delta": float(np.max(x) - np.min(x)),
                "auc": float(np.trapezoid(x - x[0], r.independent_axis[r.valid_mask()])),
            }
            if r.axis_type == "heater_voltage" and r.sampling_interval:
                dv = np.gradient(x, r.sampling_interval)
                item["max_dR_dV"] = float(np.max(np.abs(dv)))
            elif r.axis_type == "time" and r.sampling_interval:
                dt = np.gradient(x, r.sampling_interval)
                item["max_dR_dt"] = float(np.max(np.abs(dt)))
            if r.frequency_unit is not None and r.spectral_fs is not None and x.size >= 8:
                sp = SA.compute_spectrum_v2(x, r.spectral_fs, r.frequency_unit, detrend="constant")
                item["spectral_centroid"] = sp["features"].get("spectral_centroid_hz")
                item["band_power"] = sp["features"].get("band_power")
            rows.append(item)
        return {
            "dataset_id": did,
            "n_recordings_analyzed": len(rows),
            "frequency_unit": recs[0].frequency_unit if recs else None,
            "rows": rows,
        }, list(res.warnings)

    def handle_run_pca_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        res = self._v2_require_ok(did)
        recs = [r for r in res.recordings if r.quality_flags.get("valid_for_analysis", True)]
        max_recs = int(params.get("max_recordings", 420))
        warns = list(res.warnings)

        # Khusus dataset fruit: lakukan agregasi fitur level-sampel terverifikasi per (commodity, sample_id)
        # agar aliran asinkron 6-kanal AS7263 NIR dan 1-kanal MQ dapat dianalisis bersama tanpa interpolasi waktu.
        if did == "fruit":
            by_sample: dict[str, dict[str, Any]] = {}
            sensors_expected = ("AS7263_NIR", "MQ4", "MQ135", "TGS2602")
            for r in recs:
                comm = str(r.metadata.get("commodity", r.experimental_group_id))
                sensor = str(r.metadata.get("sensor", "UNKNOWN"))
                sids = r.metadata.get("sample_ids") or []
                rlbls = r.metadata.get("row_labels") or []
                for sid in set(sids):
                    idxs = [i for i, s in enumerate(sids) if s == sid]
                    if not idxs:
                        continue
                    key = f"{comm}::{sid}"
                    entry = by_sample.setdefault(key, {"commodity": comm, "sample_id": sid, "sensors": {}, "labels": set()})
                    entry["sensors"][sensor] = np.mean(r.values[idxs], axis=0)
                    for i in idxs:
                        if i < len(rlbls) and rlbls[i] != "UNLABELED":
                            entry["labels"].add(str(rlbls[i]))

            mat, meta = [], []
            for key, entry in sorted(by_sample.items()):
                if not all(s in entry["sensors"] for s in sensors_expected):
                    continue
                if len(entry["labels"]) > 1:
                    continue  # abaikan sampel dengan konflik label antar-sensor
                vec = np.concatenate([entry["sensors"][s] for s in sensors_expected])
                if np.all(np.isfinite(vec)):
                    mat.append(vec)
                    lbl = next(iter(entry["labels"]), "UNLABELED")
                    meta.append({
                        "recording_id": key,
                        "label": f"{entry['commodity']}:{lbl}",
                        "group": entry["commodity"],
                        "batch": 1,
                    })
            warns.append(f"PCA fruit memakai {len(mat)} sample_id dengan 4 aliran terverifikasi cocok (9 fitur level-sampel, tanpa interpolasi).")
        else:
            # Pilih kelompok dengan jumlah kanal dominan bila campuran
            from collections import Counter
            dom_c = Counter(r.n_channels for r in recs).most_common(1)[0][0]
            mat, meta = [], []
            for r in recs[:max_recs]:
                if r.n_channels != dom_c:
                    continue
                m = r.valid_mask()
                if m.sum() < 2:
                    continue
                vals = r.values[m]
                vec = np.concatenate([np.mean(vals, axis=0), np.std(vals, axis=0), np.max(vals, axis=0) - np.min(vals, axis=0)])
                if np.all(np.isfinite(vec)):
                    mat.append(vec)
                    meta.append({
                        "recording_id": r.recording_id,
                        "label": str(r.class_label) if r.class_label is not None else "unlabeled",
                        "group": r.experimental_group_id,
                        "batch": r.batch,
                    })

        if len(mat) < 3:
            raise CapabilityError("TOO_FEW_SAMPLES", "Sampel valid terlalu sedikit untuk PCA.")
        X = np.vstack(mat)
        Xs = StandardScaler().fit_transform(X)
        n_comp = min(int(params.get("n_components", 3)), Xs.shape[0], Xs.shape[1])
        pca = PCA(n_components=n_comp)
        scores = pca.fit_transform(Xs)
        points = []
        for idx, pt in enumerate(meta):
            points.append({
                **pt,
                "pc1": float(scores[idx, 0]),
                "pc2": float(scores[idx, 1]) if n_comp >= 2 else 0.0,
                "pc3": float(scores[idx, 2]) if n_comp >= 3 else 0.0,
            })
        return {
            "dataset_id": did,
            "n_points": len(points),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_).tolist(),
            "points": points,
        }, warns

    def handle_run_classification_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        res = self._v2_require_ok(did)
        out = CLF.run_grouped_classification_v2(
            res.recordings,
            model_name=str(params.get("model", "lda")),
            k=int(params.get("k", 5)),
            n_splits=int(params.get("n_splits", 5)),
            use_spectral=bool(params.get("use_spectral", False)),
        )
        return out, list(res.warnings)

    def handle_run_regression_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "beef"))
        res = self._v2_require_ok(did)
        default_target = "TVC" if did == "beef" else "Gas A"
        target = str(params.get("target", default_target))
        out = REG_MOD.run_grouped_regression(
            res.recordings,
            target_name=target,
            model_name=str(params.get("model", "ridge")),
            alpha=float(params.get("alpha", 1.0)),
            n_splits=int(params.get("n_splits", 5)),
            subsample_step=int(params.get("subsample_step", 20)),
        )
        return out, list(res.warnings)

    def handle_get_data_quality_v2(self, params: dict) -> tuple[dict, list[str]]:
        audit_dir = C.results_dir("audit")
        if not (audit_dir / "dataset_inventory.json").exists():
            DA.run_audit_v2(out_dir=audit_dir, use_cache=True)
        did = params.get("dataset_id")
        qdf = pd.read_csv(audit_dir / "data_quality_summary.csv")
        cdf = pd.read_csv(audit_dir / "channel_metadata.csv")
        edf = pd.read_csv(audit_dir / "excluded_recordings.csv")
        with open(audit_dir / "audit_warnings.json", "r", encoding="utf-8") as f:
            import json
            warns = json.load(f)
        if did:
            qdf = qdf[qdf["dataset_id"] == did]
            cdf = cdf[cdf["dataset_id"] == did]
            edf = edf[edf["dataset_id"] == did]
            warns_out = {did: warns.get(did, [])}
        else:
            warns_out = warns
        return {
            "dataset_id": did or "ALL",
            "quality_summary": qdf.to_dict(orient="records"),
            "channels": cdf.head(100).to_dict(orient="records"),
            "excluded_recordings": edf.head(100).to_dict(orient="records"),
            "warnings_by_dataset": warns_out,
        }, []

    def handle_analyze_dataset_specific(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        res = self._v2_load(did)
        if res.status == "BLOCKED":
            return {
                "dataset_id": did,
                "status": res.status,
                "status_reason": res.status_reason,
                "doc_info": res.doc_info,
                "message": "Dataset berstatus BLOCKED karena file mentah tidak tersedia.",
            }, list(res.warnings)

        recs = [r for r in res.recordings if r.quality_flags.get("valid_for_analysis", True)]
        if did == "polymer":
            ida_rows = []
            for r in recs:
                vals = np.asarray(r.values, float)
                ida_rows.append({
                    "array_id": r.recording_id,
                    "n_samples": r.n_samples,
                    "n_sensors": r.n_channels,
                    "s1_min_ohm": float(np.min(vals[:, 0])),
                    "s1_median_ohm": float(np.median(vals[:, 0])),
                    "s1_max_ohm": float(np.max(vals[:, 0])),
                    "mean_all_sensors": float(np.mean(vals)),
                })
            return {
                "dataset_id": "polymer",
                "summary_title": "Polymer Conductive Array Waveforms (8 IDA Devices x 7 Sensors x 3800 Steps)",
                "arrays": ida_rows,
                "label_mapping_status": recs[0].label_mapping_status if recs else "unknown",
                "note": "Sheet 'Raw Data' menyediakan 8 array resistansi mentah tanpa kolom analit/konsentrasi; klasifikasi & regresi dinonaktifkan.",
            }, list(res.warnings)
        if did == "beef":
            cut_rows = []
            for r in recs:
                tvc = r.continuous_targets["TVC"]
                lbls = r.continuous_targets["Label_series"]
                cut_rows.append({
                    "cut": r.sample_id,
                    "tvc_min": float(np.min(tvc)),
                    "tvc_mean": float(np.mean(tvc)),
                    "tvc_max": float(np.max(tvc)),
                    "mq135_mean": float(np.mean(r.values[:, r.channel_index("MQ135")])),
                    "mq2_mean": float(np.mean(r.values[:, r.channel_index("MQ2")])),
                    "transitions_label": int(np.sum(np.diff(lbls) != 0)),
                })
            reg_tvc = REG_MOD.run_grouped_regression(recs, "TVC", n_splits=6, subsample_step=30)
            return {
                "dataset_id": "beef",
                "summary_title": "Beef Cuts TVC Progression & GroupKFold Regression",
                "cuts": cut_rows,
                "tvc_regression": reg_tvc["metrics"],
                "permutation_baseline": reg_tvc["permutation_baseline"],
                "cv_protocol": reg_tvc["cv_protocol"],
            }, list(res.warnings)

        if did == "pork":
            codes = sorted({str(r.class_label) for r in recs})
            cls_time = CLF.run_grouped_classification_v2(recs, model_name="lda", use_spectral=False)
            cls_spec = CLF.run_grouped_classification_v2(recs, model_name="lda", use_spectral=True)
            return {
                "dataset_id": "pork",
                "summary_title": "Pork Adulteration S000..S100: Time vs Spectral Features",
                "composition_codes": codes,
                "label_mapping_status": "uncertain (doc vs module conflict preserved explicitly)",
                "time_only_cv": {"accuracy": cls_time["accuracy"], "f1_macro": cls_time["f1_macro"]},
                "time_plus_spectral_cv": {"accuracy": cls_spec["accuracy"], "f1_macro": cls_spec["f1_macro"]},
            }, list(res.warnings)

        if did == "nh3_h2":
            all_vals = np.vstack([r.values for r in recs])
            stds = np.std(all_vals, axis=0)
            means = np.mean(all_vals, axis=0)
            ch_stats = [
                {
                    "channel": recs[0].channel_names[j],
                    "mean": float(means[j]),
                    "std": float(stds[j]),
                    "quasi_constant": bool(stds[j] < 1e-6),
                }
                for j in range(len(recs[0].channel_names))
            ]
            reg_a = REG_MOD.run_grouped_regression(recs, "Gas A", n_splits=5, subsample_step=50)
            reg_b = REG_MOD.run_grouped_regression(recs, "Gas B", n_splits=5, subsample_step=50)
            return {
                "dataset_id": "nh3_h2",
                "summary_title": "NH3-H2 Mixture: Feature 8/9 Constant Condition & Gas A/B Regression",
                "channel_stats": ch_stats,
                "gas_a_regression": reg_a["metrics"],
                "gas_b_regression": reg_b["metrics"],
                "frequency_unit": "cycles/sample",
            }, list(res.warnings)

        if did == "explosives":
            # Strictly generic waveform statistics (NO classification!)
            snrs = []
            bws = []
            for r in recs[:60]:
                mox1 = r.values[:, 1]
                d2 = np.diff(mox1, n=2)
                rough = float(np.std(d2)) + 1e-9
                snrs.append(float(np.ptp(mox1) / rough))
                sp = SA.compute_spectrum_v2(mox1, 1.0, "Hz")
                bws.append(float(sp["features"].get("spectral_centroid_hz") or 0.0))
            return {
                "dataset_id": "explosives",
                "summary_title": "Mixed Explosives Waveforms (Restricted Generic DSP Mode Only)",
                "restriction_mode": "generic_dsp_only",
                "classification_enabled": False,
                "n_waveforms_inspected": min(60, len(recs)),
                "mox1_mean_pp_to_roughness_ratio": float(np.mean(snrs)),
                "mox1_mean_spectral_centroid_hz": float(np.mean(bws)),
            }, list(res.warnings)

        if did == "staircase":
            r0 = recs[0]
            v_axis = r0.independent_axis
            s0 = r0.values[:, 0]
            d1 = np.gradient(s0, 0.2)
            d2 = np.gradient(d1, 0.2)
            sp_v = SA.compute_spectrum_v2(s0, r0.spectral_fs, "cycles/V")
            cls_v = CLF.run_grouped_classification_v2(recs, model_name="lda", use_spectral=True)
            return {
                "dataset_id": "staircase",
                "summary_title": "Staircase Heater Voltage Modulation (dR/dV & cycles/V)",
                "voltage_grid_V": v_axis.tolist(),
                "sample_recording": r0.recording_id,
                "dR_dV_max_abs": float(np.max(np.abs(d1))),
                "d2R_dV2_max_abs": float(np.max(np.abs(d2))),
                "peak_cycle_per_V": float(sp_v["freq"][int(np.argmax(sp_v["amplitude"][1:]) + 1)]),
                "grouped_cv_11_classes": {"accuracy": cls_v["accuracy"], "f1_macro": cls_v["f1_macro"]},
            }, list(res.warnings)

        if did == "fruit":
            dt_summary = []
            for r in recs:
                st = r.metadata.get("dt_stats", {})
                dt_summary.append({
                    "recording_id": r.recording_id,
                    "commodity": r.metadata.get("commodity"),
                    "sensor": r.metadata.get("sensor"),
                    "n_samples": r.n_samples,
                    "median_dt_s": st.get("median_positive_s"),
                    "max_dt_s": st.get("max_s"),
                    "n_gaps_gt_1800s": st.get("n_gaps_gt_1800s"),
                })
            return {
                "dataset_id": "fruit",
                "summary_title": "Fruits & Vegetables Asynchronous Timestamp & Modality Alignment Audit",
                "doc_info": res.doc_info,
                "streams": dt_summary,
                "global_fft_enabled": False,
                "fusion_policy": "Feature-level fusion only on verified sample_id+label matches; zero raw timeline interpolation.",
            }, list(res.warnings)

        # calibration default
        return {
            "dataset_id": "calibration",
            "summary_title": "Calibration Chemicals Drift Audit & Class-Support Diagnosis",
            "doc_info": res.doc_info,
            "class_support_diagnosis": VAL.diagnose_calibration_class_support(),
        }, list(res.warnings)

    def handle_run_validation_center(self, params: dict) -> tuple[dict, list[str]]:
        from datetime import datetime, timezone
        math_res = VAL.verify_mathematical_ground_truth()
        cap_res = VAL.verify_capability_boundaries()
        diag = VAL.diagnose_calibration_class_support()
        inv_path = C.results_dir("audit") / "dataset_inventory.json"
        if not inv_path.exists():
            DA.run_audit_v2(out_dir=C.results_dir("audit"), use_cache=True)
        import json
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        return {
            "executed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "mathematical_verification": math_res,
            "capability_boundaries": cap_res,
            "calibration_class_support_diagnosis": diag,
            "dataset_inventory_summary": {
                "total_datasets": inv["total_datasets"],
                "available_datasets": inv["available_datasets"],
                "blocked_datasets": inv["blocked_datasets"],
                "total_recordings": inv["total_recordings"],
            },
        }, []

    def handle_export_results_v2(self, params: dict) -> tuple[dict, list[str]]:
        did = str(params.get("dataset_id", "calibration"))
        kind = str(params.get("kind", "figure_filtered"))
        fmt = str(params.get("format", "png")).lower()
        rec = self._v2_get_rec(did, str(params.get("recording_id", "")))
        ch = params.get("channel", 0)
        ax, x, idx, _ = self._v2_clean_channel(rec, ch)
        cname = rec.channel_names[idx]
        method = str(params.get("method", "savgol"))
        out_dir = C.results_dir(f"{did}/exports")
        stem = f"{rec.recording_id}_{cname}".replace(":", "_").replace("/", "_")

        if kind == "raw_csv":
            df_out = pd.DataFrame({f"{rec.axis_type}_{rec.axis_unit}": ax, cname: x})
            p = out_dir / f"{stem}_raw.csv"
            df_out.to_csv(p, index=False)
            if not p.exists():
                raise CapabilityError("EXPORT_FAILED", f"Gagal menulis {p}")
            return {"exported_path": str(p), "dataset_id": did, "kind": kind}, []

        if kind in ("filtered_csv", "residual_csv", "numerical_json"):
            cln = PP.clean_signal_stage(
                np.asarray(rec.values[:, idx], dtype=np.float64),
                invalid_policy=str(params.get("invalid_policy", "interpolate_short")),
                despike_method=str(params.get("despike_method", "none")),
                despike_window=int(params.get("despike_window", 7)),
                despike_k=float(params.get("despike_k", 6.0)),
                despike_min_frac=float(params.get("despike_min_frac", 0.03)),
                baseline_method=str(params.get("baseline_method", "none")),
                linear_detrend=bool(params.get("linear_detrend", False)),
                handle_saturation_code=(rec.channel_types[idx] == "gas_sensor" and rec.dataset_id == "calibration"),
            )
            x_cln = cln["cleaned"]
            res = DF.run_filter_checked(rec, x_cln, method=method, params=params.get("filter_params"))
            resid = x_cln - res["y"]
            if kind == "filtered_csv":
                p = out_dir / f"{stem}_{method}_processed.csv"
                pd.DataFrame({
                    f"{rec.axis_type}_{rec.axis_unit}": ax,
                    "raw": cln["raw"],
                    "cleaned": x_cln,
                    f"filtered_{method}": res["y"],
                    "cleaning_delta": cln["cleaning_residual"],
                    "residual": resid,
                }).to_csv(p, index=False)
            elif kind == "residual_csv":
                p = out_dir / f"{stem}_{method}_residual.csv"
                pd.DataFrame({
                    f"{rec.axis_type}_{rec.axis_unit}": ax,
                    "cleaning_delta": cln["cleaning_residual"],
                    "residual": resid,
                }).to_csv(p, index=False)
            else:
                metrics = FREC._signal_metrics(x_cln, res["y"], res["delay_samples"], res["time_ms"])
                p = Path(SEX.export_v2_json({
                    "dataset_id": did,
                    "recording_id": rec.recording_id,
                    "channel": cname,
                    "cleaning_report": cln["report"],
                    "method": method,
                    "params": res["params"],
                    "metrics": metrics,
                }, did, f"{stem}_{method}_numerical"))
            if not p.exists():
                raise CapabilityError("EXPORT_FAILED", f"Gagal menulis {p}")
            return {"exported_path": str(p), "dataset_id": did, "kind": kind}, []

        if kind == "features_csv":
            feat_out, _ = self.handle_extract_features_v2({"dataset_id": did, "channel": cname})
            p = out_dir / f"{did}_{cname}_features.csv"
            pd.DataFrame(feat_out["rows"]).to_csv(p, index=False)
            if not p.exists():
                raise CapabilityError("EXPORT_FAILED", f"Gagal menulis {p}")
            return {"exported_path": str(p), "dataset_id": did, "kind": kind}, []

        if kind == "figure_filtered":
            cln = PP.clean_signal_stage(
                np.asarray(rec.values[:, idx], dtype=np.float64),
                invalid_policy=str(params.get("invalid_policy", "interpolate_short")),
                despike_method=str(params.get("despike_method", "none")),
                despike_window=int(params.get("despike_window", 7)),
                despike_k=float(params.get("despike_k", 6.0)),
                despike_min_frac=float(params.get("despike_min_frac", 0.03)),
                baseline_method=str(params.get("baseline_method", "none")),
                linear_detrend=bool(params.get("linear_detrend", False)),
                handle_saturation_code=(rec.channel_types[idx] == "gas_sensor" and rec.dataset_id == "calibration"),
            )
            x_cln = cln["cleaned"]
            res = DF.run_filter_checked(rec, x_cln, method=method, params=params.get("filter_params"))
            series_plot = {"Raw": cln["raw"], "Cleaned": x_cln, f"Filtered ({method})": res["y"]}
            paths = SEX.export_v2_signal_figure(
                ax, series_plot,
                title=f"{did} | {rec.recording_id} : {cname} ({method})",
                xlabel=f"{rec.axis_type} ({rec.axis_unit})",
                ylabel=rec.channel_units[idx],
                dataset_id=did,
                filename_stem=f"{stem}_{method}",
                caption=f"Dataset: {did} | Recording: {rec.recording_id} | Cleaning: {cln['report']['despike_method']} | Filter: {method}",
                formats=(fmt,),
            )
            if not Path(paths[0]).exists():
                raise CapabilityError("EXPORT_FAILED", f"Gagal menulis gambar {paths[0]}")
            return {"exported_path": paths[0], "dataset_id": did, "kind": kind}, []

        if kind == "figure_spectrum":
            if rec.frequency_unit is None or rec.spectral_fs is None:
                raise CapabilityError("CAPABILITY_DISABLED", f"Spektrum tidak didukung untuk {did}.")
            sp = SA.compute_spectrum_v2(x, rec.spectral_fs, rec.frequency_unit)
            paths = SEX.export_v2_signal_figure(
                sp["freq"], {"Amplitude": sp["amplitude"]},
                title=f"{did} | {rec.recording_id} : {cname} Spectrum",
                xlabel=f"Frequency ({rec.frequency_unit})",
                ylabel="Amplitude",
                dataset_id=did,
                filename_stem=f"{stem}_spectrum",
                caption=f"Dataset: {did} | Unit: {rec.frequency_unit}",
                formats=(fmt,),
            )
            if not Path(paths[0]).exists():
                raise CapabilityError("EXPORT_FAILED", f"Gagal menulis gambar {paths[0]}")
            return {"exported_path": paths[0], "dataset_id": did, "kind": kind}, []

        spec_out, _ = self.handle_analyze_dataset_specific({"dataset_id": did})
        p = SEX.export_v2_json(spec_out, did, f"{did}_summary")
        if not Path(p).exists():
            raise CapabilityError("EXPORT_FAILED", f"Gagal menulis ringkasan {p}")
        return {"exported_path": p, "dataset_id": did, "kind": "summary"}, []
