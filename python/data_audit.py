"""Audit menyeluruh dataset e-nose (Phase 1).

Menghasilkan berkas audit di ``results/audit/``:
    - dataset_inventory.csv
    - channel_mapping.csv
    - duplicate_report.csv
    - invalid_recordings.csv
    - sampling_audit.csv
    - channel_quality.csv
    - audit_summary.json

Tidak ada angka yang di-hardcode: seluruh statistik dihitung langsung dari berkas mentah.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import data_loader as D
import preprocessing as P


def numeric_fingerprint(data: np.ndarray) -> str:
    """Hash SHA-256 dari array numerik (dibulatkan 1e-6) untuk mendeteksi duplikasi isi meski timestamp berbeda."""
    arr = np.round(np.asarray(data, float), 6)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def run_audit(raw_dir: Path | None = None, out_dir: Path | None = None, use_cache: bool = True) -> dict:
    """Jalankan audit dataset lengkap dan simpan seluruh tabel & ringkasan JSON."""
    cfg = C.load_config()
    recs = D.load_all(raw_dir=raw_dir, use_cache=use_cache)
    out = out_dir or C.results_dir("audit")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Periksa duplikasi file identik (SHA-256) & duplikasi isi numerik
    sha_groups: dict[str, list[str]] = defaultdict(list)
    num_groups: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        if r.sha256:
            sha_groups[r.sha256].append(r.recording_id)
        if r.read_ok and r.data.size > 0:
            num_groups[numeric_fingerprint(r.data)].append(r.recording_id)

    # Tetapkan duplicate_group per recording_id (gabungkan jika himpunan ID sama antara sha256 dan numeric)
    dup_group_map: dict[str, str] = {}
    dup_by_ids: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)
    for kind, groups in [("file_sha256", sha_groups), ("numeric_content", num_groups)]:
        for h, ids in groups.items():
            if len(ids) > 1:
                dup_by_ids[tuple(sorted(ids))].append((kind, h))

    dup_rows = []
    for gid, (ids_t, matches) in enumerate(sorted(dup_by_ids.items()), 1):
        gname = f"DUP-{gid:03d}"
        for rid in ids_t:
            dup_group_map[rid] = gname
        dup_rows.append({
            "duplicate_group": gname,
            "match_type": "+".join(k for k, _ in matches),
            "hash_prefix": matches[0][1][:16],
            "count": len(ids_t),
            "recording_ids": ";".join(ids_t),
        })

    # 2. Proses tiap rekaman untuk audit kualitas, sampling, dan invaliditas
    inv_rows = []
    samp_rows = []
    invalid_rows = []

    # Akumulasi statistik kanal per kanal (46 kolom)
    ch_names = C.channel_names()
    ch_nan = np.zeros(C.N_NUMERIC, dtype=int)
    ch_inf = np.zeros(C.N_NUMERIC, dtype=int)
    ch_sat = np.zeros(C.N_NUMERIC, dtype=int)
    ch_neg = np.zeros(C.N_NUMERIC, dtype=int)
    ch_const_rec = np.zeros(C.N_NUMERIC, dtype=int)
    ch_hold_pairs = np.zeros(C.N_NUMERIC, dtype=int)
    ch_total_pairs = np.zeros(C.N_NUMERIC, dtype=int)
    ch_spikes = np.zeros(C.N_NUMERIC, dtype=int)
    ch_dropouts = np.zeros(C.N_NUMERIC, dtype=int)
    ch_vals_sample: list[list[float]] = [[] for _ in range(C.N_NUMERIC)]
    total_samples = 0

    for r in recs:
        if not r.read_ok:
            invalid_rows.append({
                "recording_id": r.recording_id, "batch": r.batch, "chemical": r.chemical,
                "concentration": r.concentration, "repetition": r.repetition,
                "reason": r.error, "severity": "unreadable", "action": "excluded",
            })
            inv_rows.append({
                "recording_id": r.recording_id, "batch": r.batch, "folder": r.folder,
                "rel_path": r.rel_path, "date": r.date, "chemical_key": r.chemical_key,
                "chemical": r.chemical, "label": r.label, "concentration": r.concentration,
                "repetition": r.repetition, "encoding": r.encoding, "sha256": r.sha256[:16],
                "read_ok": False, "n_samples": 0, "n_bad_lines": r.n_bad_lines,
                "n_sat_rows": 0, "n_long_sat_runs": 0, "n_short_sat_runs": 0,
                "n_spikes_total": 0, "n_dropouts_total": 0,
                "valid_for_modeling": False, "exclusion_reason": r.error,
                "duplicate_group": dup_group_map.get(r.recording_id, ""),
            })
            continue

        X = r.data
        N = r.n_samples
        total_samples += N
        proc = P.process_recording(r, cfg=cfg, detect=True)
        ts_audit = P.check_timestamps(r.time_s, nominal=1.0)
        samp_rows.append({
            "recording_id": r.recording_id, "batch": r.batch, "n_samples": N,
            "dt_median_s": ts_audit["dt_median"], "dt_mean_s": ts_audit["dt_mean"],
            "n_dup_ts": ts_audit["n_dup"], "n_gap_ts": ts_audit["n_gap"],
            "n_backward_ts": ts_audit["n_backward"], "max_gap_s": ts_audit.get("max_gap_s", float("nan")),
            "span_s": ts_audit.get("span_s", float("nan")), "uniform_1hz": ts_audit.get("uniform", False),
            "prep_end": proc.segments.preparation[1], "base_start": proc.segments.baseline[0],
            "base_end": proc.segments.baseline[1], "exp_start": proc.segments.exposure[0],
            "exp_end": proc.segments.exposure[1], "seg_source": proc.segments.source,
        })

        # Statistik per kanal
        ch_nan += np.isnan(X).sum(axis=0)
        ch_inf += np.isinf(X).sum(axis=0)
        sat_m = P.code_mask(X, tol=float(cfg["dataset"]["saturation_tol"]))
        ch_sat += sat_m.sum(axis=0)
        ch_neg += (X < 0).sum(axis=0)

        valid_rows_m = ~proc.sat_mask
        for j in range(C.N_NUMERIC):
            col = X[valid_rows_m, j] if valid_rows_m.any() else X[:, j]
            fin = col[np.isfinite(col)]
            if fin.size == 0 or np.std(fin) == 0:
                ch_const_rec[j] += 1
            if fin.size > 1:
                ch_hold_pairs[j] += int((np.diff(fin) == 0).sum())
                ch_total_pairs[j] += int(fin.size - 1)
                # subsample untuk kuantil global
                step = max(1, fin.size // 30)
                ch_vals_sample[j].extend(fin[::step].tolist())
            if j in proc.spikes:
                ch_spikes[j] += len(proc.spikes[j])
            if j in proc.dropouts:
                ch_dropouts[j] += len(proc.dropouts[j])

        # Kelayakan modeling: minimal 10 kanal gas valid & tidak ada saturasi panjang di fase baseline/paparan
        has_long_sat_core = not proc.channel_valid[C.N_ENV:].all()
        valid_modeling = bool(proc.channel_valid[C.N_ENV:].sum() >= 30 and not has_long_sat_core)
        excl = ""
        if not valid_modeling:
            excl = proc.invalid_reason or "kanal gas tidak valid pada fase baseline/paparan"
            invalid_rows.append({
                "recording_id": r.recording_id, "batch": r.batch, "chemical": r.chemical,
                "concentration": r.concentration, "repetition": r.repetition,
                "reason": excl, "severity": "long_saturation", "action": "excluded_from_modeling",
            })
        elif proc.sat_info["long_runs"]:
            # Saturasi panjang hanya terjadi di fase pemulihan (recovery) -> dicatat, tetapi baseline+exposure utuh
            invalid_rows.append({
                "recording_id": r.recording_id, "batch": r.batch, "chemical": r.chemical,
                "concentration": r.concentration, "repetition": r.repetition,
                "reason": proc.invalid_reason + " (hanya di fase pemulihan/recovery)",
                "severity": "recovery_saturation", "action": "retained_with_warning",
            })

        inv_rows.append({
            "recording_id": r.recording_id, "batch": r.batch, "folder": r.folder,
            "rel_path": r.rel_path, "date": r.date, "chemical_key": r.chemical_key,
            "chemical": r.chemical, "label": r.label, "concentration": r.concentration,
            "repetition": r.repetition, "encoding": r.encoding, "sha256": r.sha256[:16],
            "read_ok": True, "n_samples": N, "n_bad_lines": r.n_bad_lines,
            "n_sat_rows": int(proc.sat_mask.sum()),
            "n_long_sat_runs": len(proc.sat_info["long_runs"]),
            "n_short_sat_runs": len(proc.sat_info["short_runs"]),
            "n_spikes_total": int(sum(len(v) for v in proc.spikes.values())),
            "n_dropouts_total": int(sum(len(v) for v in proc.dropouts.values())),
            "valid_for_modeling": valid_modeling, "exclusion_reason": excl,
            "duplicate_group": dup_group_map.get(r.recording_id, ""),
        })

    # 3. Channel mapping & channel quality
    cmap_rows = []
    cqual_rows = []
    for j in range(C.N_NUMERIC):
        name = ch_names[j]
        kind = "environment_inferred" if j < C.N_ENV else "gas_sensor"
        arr = np.asarray(ch_vals_sample[j], float)
        note = C.CLASS_TEST_DROPPED.get(j, "")
        cmap_rows.append({
            "numeric_index": j, "raw_token_index": C.TOKEN_NUM_START + j,
            "channel_id": name, "category": kind,
            "unit": "unknown (uncalibrated ADC/raw units; inferred env vs gas per modul)",
            "class_test_note": note,
        })
        cqual_rows.append({
            "channel_id": name, "numeric_index": j, "category": kind,
            "n_nan": int(ch_nan[j]), "n_inf": int(ch_inf[j]),
            "n_sat_minus5000": int(ch_sat[j]), "n_negative_total": int(ch_neg[j]),
            "n_records_constant": int(ch_const_rec[j]),
            "sample_and_hold_frac": float(ch_hold_pairs[j] / max(ch_total_pairs[j], 1)),
            "n_spikes_detected": int(ch_spikes[j]),
            "n_large_dropouts": int(ch_dropouts[j]),
            "median": float(np.median(arr)) if arr.size else float("nan"),
            "p05": float(np.percentile(arr, 5)) if arr.size else float("nan"),
            "p95": float(np.percentile(arr, 95)) if arr.size else float("nan"),
            "std": float(np.std(arr)) if arr.size else float("nan"),
        })

    df_inv = pd.DataFrame(inv_rows)
    df_cmap = pd.DataFrame(cmap_rows)
    df_dup = pd.DataFrame(dup_rows, columns=["duplicate_group", "match_type", "hash_prefix", "count", "recording_ids"])
    df_inval = pd.DataFrame(invalid_rows, columns=["recording_id", "batch", "chemical", "concentration",
                                                   "repetition", "reason", "severity", "action"])
    df_samp = pd.DataFrame(samp_rows)
    df_cqual = pd.DataFrame(cqual_rows)

    df_inv.to_csv(out / "dataset_inventory.csv", index=False)
    df_cmap.to_csv(out / "channel_mapping.csv", index=False)
    df_dup.to_csv(out / "duplicate_report.csv", index=False)
    df_inval.to_csv(out / "invalid_recordings.csv", index=False)
    df_samp.to_csv(out / "sampling_audit.csv", index=False)
    df_cqual.to_csv(out / "channel_quality.csv", index=False)

    # Ringkasan JSON
    ok_df = df_inv[df_inv["read_ok"]]
    summary = {
        "total_files": int(len(df_inv)),
        "readable_recordings": int(ok_df.shape[0]),
        "unreadable_recordings": int((~df_inv["read_ok"]).sum()),
        "valid_for_modeling": int(df_inv["valid_for_modeling"].sum()),
        "excluded_from_modeling": int((~df_inv["valid_for_modeling"]).sum()),
        "n_batches": int(ok_df["batch"].nunique()),
        "batch_counts": {str(k): int(v) for k, v in ok_df["batch"].value_counts().sort_index().items()},
        "batch_date_ranges": {
            str(b): {"min": str(g["date"].min()), "max": str(g["date"].max())}
            for b, g in ok_df.groupby("batch")
        },
        "n_chemicals": int(ok_df["chemical_key"].nunique()),
        "chemicals": sorted(ok_df["chemical"].unique().tolist()),
        "concentrations_ppm": sorted([int(c) for c in ok_df["concentration"].unique() if c > 0]),
        "n_numeric_columns": C.N_NUMERIC,
        "n_env_channels": C.N_ENV,
        "n_gas_channels": C.N_NUMERIC - C.N_ENV,
        "length_min": int(ok_df["n_samples"].min()) if len(ok_df) else 0,
        "length_median": float(ok_df["n_samples"].median()) if len(ok_df) else 0.0,
        "length_max": int(ok_df["n_samples"].max()) if len(ok_df) else 0,
        "total_samples": int(total_samples),
        "sampling_dt_median_s": float(df_samp["dt_median_s"].median()) if len(df_samp) else float("nan"),
        "nominal_fs_hz": 1.0,
        "n_duplicate_groups": int(len(df_dup)),
        "n_recordings_with_short_sat": int((ok_df["n_short_sat_runs"] > 0).sum()),
        "n_recordings_with_long_sat": int((ok_df["n_long_sat_runs"] > 0).sum()),
        "n_recordings_with_ts_anomalies": int(((df_samp["n_dup_ts"] > 0) | (df_samp["n_gap_ts"] > 0) |
                                               (df_samp["n_backward_ts"] > 0)).sum()) if len(df_samp) else 0,
        "mean_gas_hold_fraction": float(df_cqual[df_cqual["category"] == "gas_sensor"]["sample_and_hold_frac"].mean()),
        "constant_channels": df_cqual[df_cqual["n_records_constant"] == len(ok_df)]["channel_id"].tolist(),
        "encodings": {str(k): int(v) for k, v in ok_df["encoding"].value_counts().items()},
    }
    with open(out / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def run_audit_v2(root: Path | None = None, out_dir: Path | None = None, use_cache: bool = True) -> dict:
    """Audit menyeluruh V2 untuk kedelapan keluarga dataset (Part 34)."""
    from dataset_registry import DATASET_ORDER, evaluate_dataset_status, get_dataset_spec
    from data_loader import load_dataset
    from dataset_capabilities import get_dataset_capabilities

    out = out_dir or C.results_dir("audit")
    out.mkdir(parents=True, exist_ok=True)

    ds_rows: list[dict] = []
    manifest_rows: list[dict] = []
    ch_rows: list[dict] = []
    quality_rows: list[dict] = []
    excluded_rows: list[dict] = []
    all_warnings: dict[str, list[str]] = {}

    for did in DATASET_ORDER:
        spec = get_dataset_spec(did)
        res = load_dataset(did, root=root, use_cache=use_cache)
        caps = get_dataset_capabilities(did, root=root)
        st = evaluate_dataset_status(did, root=root)
        recs = res.recordings
        valid_recs = [r for r in recs if r.quality_flags.get("valid_for_analysis", True)]
        excl_recs = [r for r in recs if not r.quality_flags.get("valid_for_analysis", True)]

        all_warnings[did] = list(res.warnings)

        # Inventory ringkas per keluarga dataset
        n_total = len(recs)
        lengths = [r.n_samples for r in recs] if recs else [0]
        n_channels = recs[0].n_channels if recs else 0
        dup_groups = len({str(r.quality_flags.get("duplicate_group", "")) for r in recs if r.quality_flags.get("duplicate_group", "")})
        ds_rows.append({
            "dataset_id": did,
            "short_name": spec.short_name,
            "status": res.status,
            "status_reason": res.status_reason,
            "restriction_mode": spec.restriction_mode,
            "n_recordings": n_total,
            "n_valid": len(valid_recs),
            "n_excluded": len(excl_recs),
            "n_channels": n_channels,
            "min_samples": int(min(lengths)),
            "max_samples": int(max(lengths)),
            "axis_type": spec.axis_type,
            "axis_unit": spec.axis_unit,
            "frequency_unit": spec.frequency_unit or "",
            "sampling_regular": spec.sampling_regular,
            "default_sampling_hz": spec.default_sampling_hz if spec.default_sampling_hz is not None else "",
            "n_duplicate_groups": dup_groups,
            "resolved_folder": st.get("folder") or "",
            "capabilities_supported": ",".join(k for k, v in caps["capabilities"].items() if v["supported"]),
        })

        # Quality summary per dataset
        n_nan_total = int(sum(int(np.isnan(r.values).sum()) for r in recs))
        n_inf_total = int(sum(int(np.isinf(r.values).sum()) for r in recs))
        quality_rows.append({
            "dataset_id": did,
            "status": res.status,
            "n_recordings": n_total,
            "n_valid": len(valid_recs),
            "n_excluded": len(excl_recs),
            "total_nan_cells": n_nan_total,
            "total_inf_cells": n_inf_total,
            "n_duplicate_groups": dup_groups,
            "warning_count": len(res.warnings),
            "sampling_provenance": spec.sampling_provenance,
        })

        # Channel metadata (berdasarkan rekaman representatif pertama tiap pola kanal)
        seen_ch_sigs = set()
        for r in recs:
            sig = tuple(r.channel_names)
            if sig in seen_ch_sigs:
                continue
            seen_ch_sigs.add(sig)
            for idx_c, cname in enumerate(r.channel_names):
                vals_c = r.values[:, idx_c] if r.n_samples > 0 else np.empty(0)
                finite_c = vals_c[np.isfinite(vals_c)]
                ch_rows.append({
                    "dataset_id": did,
                    "sample_recording": r.recording_id,
                    "channel_index": idx_c,
                    "channel_name": cname,
                    "channel_type": r.channel_types[idx_c] if idx_c < len(r.channel_types) else "unknown",
                    "channel_unit": r.channel_units[idx_c] if idx_c < len(r.channel_units) else "unknown",
                    "min": float(np.min(finite_c)) if finite_c.size else float("nan"),
                    "median": float(np.median(finite_c)) if finite_c.size else float("nan"),
                    "max": float(np.max(finite_c)) if finite_c.size else float("nan"),
                    "std": float(np.std(finite_c)) if finite_c.size else float("nan"),
                    "is_quasi_constant": bool(finite_c.size > 1 and np.std(finite_c) < 1e-9),
                })

        # Manifest seluruh rekaman
        for r in recs:
            valid = bool(r.quality_flags.get("valid_for_analysis", True))
            manifest_rows.append({
                "dataset_id": did,
                "recording_id": r.recording_id,
                "recording_name": r.recording_name,
                "n_samples": r.n_samples,
                "n_channels": r.n_channels,
                "axis_type": r.axis_type,
                "axis_unit": r.axis_unit,
                "sampling_regular": r.sampling_regular,
                "sampling_frequency_hz": r.sampling_frequency_hz if r.sampling_frequency_hz is not None else "",
                "frequency_unit": r.frequency_unit or "",
                "class_label": str(r.class_label) if r.class_label is not None else "",
                "label_mapping_status": r.label_mapping_status,
                "batch": str(r.batch) if r.batch is not None else "",
                "group": r.experimental_group_id,
                "valid_for_analysis": valid,
                "duplicate_group": r.quality_flags.get("duplicate_group", ""),
                "source_file": r.source_file,
            })
            if not valid:
                excluded_rows.append({
                    "dataset_id": did,
                    "recording_id": r.recording_id,
                    "reason": r.quality_flags.get("exclusion_reason", "invalid"),
                    "source_file": r.source_file,
                })

    pd.DataFrame(ds_rows).to_csv(out / "dataset_inventory_v2.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(out / "recording_manifest.csv", index=False)
    pd.DataFrame(ch_rows).to_csv(out / "channel_metadata.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(out / "data_quality_summary.csv", index=False)
    pd.DataFrame(excluded_rows, columns=["dataset_id", "recording_id", "reason", "source_file"]).to_csv(
        out / "excluded_recordings.csv", index=False
    )
    payload = {
        "datasets": ds_rows,
        "total_datasets": len(ds_rows),
        "available_datasets": sum(1 for d in ds_rows if d["status"] != "BLOCKED"),
        "blocked_datasets": [d["dataset_id"] for d in ds_rows if d["status"] == "BLOCKED"],
        "total_recordings": len(manifest_rows),
        "total_valid_recordings": sum(d["n_valid"] for d in ds_rows),
        "total_excluded_recordings": len(excluded_rows),
    }
    with open(out / "dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(out / "audit_warnings.json", "w", encoding="utf-8") as f:
        json.dump(all_warnings, f, indent=2, ensure_ascii=False)
    return payload


if __name__ == "__main__":
    s = run_audit()
    print(json.dumps(s, indent=2, ensure_ascii=False))
