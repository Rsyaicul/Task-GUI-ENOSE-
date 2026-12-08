"""Loader V2 untuk dataset Fruits & Vegetables (aliran asinkron MOS Gas & AS7263 NIR)."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_registry import DATASET_SPECS, is_ignored_path, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

SESSION_GAP_THRESHOLD_S = 1800.0

SENSOR_MAP = {
    "as7263-nir": ("AS7263_NIR", "nir", ["NIR_B1", "NIR_B2", "NIR_B3", "NIR_B4", "NIR_B5", "NIR_B6"], ["spectral_raw"] * 6),
    "mq4-gas": ("MQ4", "gas_sensor", ["MQ4"], ["gas_raw"]),
    "mq135-gas": ("MQ135", "gas_sensor", ["MQ135"], ["gas_raw"]),
    "tgs2602-gas": ("TGS2602", "gas_sensor", ["TGS2602"], ["gas_raw"]),
}


def _detect_sensor_spec(filename: str):
    low = filename.lower()
    for prefix, spec in SENSOR_MAP.items():
        if low.startswith(prefix):
            return spec
    return ("UNKNOWN", "gas_sensor", ["Value"], ["raw"])


def _parse_value_cell(cell: str, expected_dim: int) -> tuple[str, list[float] | None]:
    s = str(cell).strip()
    if ":" not in s:
        return "", None
    sample_id, raw_vals = s.split(":", 1)
    parts = [p.strip() for p in raw_vals.split(",") if p.strip() != ""]
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return sample_id.strip(), None
    if len(nums) != expected_dim:
        return sample_id.strip(), None
    return sample_id.strip(), nums


def load_fruit(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["fruit"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("fruit", [], [], warnings=["Folder dataset fruit tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")

    ds_dir = folder / "Dataset"
    base_dir = ds_dir if ds_dir.exists() else folder
    csv_files = sorted(p for p in base_dir.rglob("*.csv") if p.is_file() and not is_ignored_path(p))
    if not csv_files:
        return LoadResult("fruit", [], [], warnings=["Tidak ada CSV di folder fruit."],
                          status="BLOCKED", status_reason="Tidak ada berkas CSV.")

    recordings: list[RecordingV2] = []
    warnings: list[str] = [
        "Aliran sensor MOS (MQ4, MQ135, TGS2602) & AS7263 NIR dicatat secara ASINKRON dengan timestamp tidak seragam; "
        "aliran dipertahankan terpisah dan TIDAK diinterpolasi lintas jeda panjang."
    ]
    sample_alignment: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    bad_rows_total = 0

    for p in csv_files:
        rel_parts = p.relative_to(base_dir).parts
        group_cat = rel_parts[0] if len(rel_parts) >= 3 else "Unknown"   # Fruits / Vegetables
        commodity = rel_parts[1] if len(rel_parts) >= 3 else p.parent.name
        sensor_name, ch_type, ch_names, ch_units = _detect_sensor_spec(p.name)

        df = pd.read_csv(p)
        if not {"value", "created_at"}.issubset(df.columns):
            warnings.append(f"Kolom wajib (value/created_at) hilang di {p.name}; dilewati.")
            continue
        if "label" in df.columns:
            label_series = df["label"]
            lbl_source = "label"
        elif "level" in df.columns:
            label_series = df["level"]
            lbl_source = "level_column_alias"
            warnings.append(f"{p.name} memakai kolom 'level' sebagai alias label.")
        else:
            label_series = pd.Series(["UNLABELED"] * len(df))
            lbl_source = "missing_label_column"
            warnings.append(f"{p.name} tidak memiliki kolom 'label'; baris ditandai UNLABELED.")

        ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        parsed_rows = []
        for idx in range(len(df)):
            if pd.isna(ts.iloc[idx]):
                bad_rows_total += 1
                continue
            sid, nums = _parse_value_cell(df["value"].iloc[idx], len(ch_names))
            if nums is None or not np.all(np.isfinite(nums)):
                bad_rows_total += 1
                continue
            lbl = str(label_series.iloc[idx]).strip()
            t_sec = float(ts.iloc[idx].timestamp())
            parsed_rows.append((t_sec, sid, lbl, nums))
            if lbl != "UNLABELED":
                sample_alignment[f"{commodity}/{sid}"][sensor_name].add(lbl)

        if not parsed_rows:
            warnings.append(f"Tidak ada baris valid pada {p.name}.")
            continue

        parsed_rows.sort(key=lambda row: row[0])
        t_epoch = np.array([r[0] for r in parsed_rows], dtype=np.float64)
        sids = [r[1] for r in parsed_rows]
        lbls = [r[2] for r in parsed_rows]
        vals = np.array([r[3] for r in parsed_rows], dtype=np.float64)

        t_rel = t_epoch - t_epoch[0]
        dts = np.diff(t_epoch)
        n_dup_ts = int(np.sum(dts == 0))
        pos_dts = dts[dts > 0]
        gap_indices = [int(i) for i in np.where(dts > SESSION_GAP_THRESHOLD_S)[0]]
        n_sessions = len(gap_indices) + 1
        dt_stats = {
            "min_s": float(np.min(dts)) if len(dts) else 0.0,
            "median_positive_s": float(np.median(pos_dts)) if len(pos_dts) else 0.0,
            "p95_s": float(np.percentile(dts, 95)) if len(dts) else 0.0,
            "max_s": float(np.max(dts)) if len(dts) else 0.0,
            "n_zero_dt": n_dup_ts,
            "n_gaps_gt_1800s": len(gap_indices),
            "n_sessions": n_sessions,
        }

        lbl_unique, lbl_counts = np.unique(lbls, return_counts=True)
        dom_lbl = str(lbl_unique[int(np.argmax(lbl_counts))])
        unique_sids = sorted(set(sids))
        fp = array_fingerprint(vals)
        src_hash = file_sha256(p)
        rec_id = f"fruit_{commodity.lower().replace(' ', '_')}_{sensor_name.lower()}"

        recordings.append(RecordingV2(
            dataset_id="fruit",
            recording_id=rec_id,
            source_file=str(p),
            source_hash=src_hash,
            recording_name=f"{commodity} [{sensor_name}] ({group_cat})",
            independent_axis=t_rel,
            axis_type="timestamp",
            axis_unit="s",
            sampling_interval=None,
            sampling_frequency_hz=None,
            sampling_regular=False,
            sampling_provenance=f"irregular_utc_timestamps (median_dt={dt_stats['median_positive_s']:.2f}s, max_dt={dt_stats['max_s']:.1f}s)",
            values=vals,
            channel_names=list(ch_names),
            channel_units=list(ch_units),
            channel_types=[ch_type] * len(ch_names),
            channel_metadata={"sensor_stream": sensor_name, "category": group_cat, "commodity": commodity},
            class_label=f"{commodity}:{dom_lbl}",
            label_mapping_status="verified_per_row_with_async_streams",
            continuous_targets={},
            batch=1,
            session=f"{commodity}_{n_sessions}sessions",
            repetition=1,
            experimental_group_id=commodity,
            sample_id=",".join(unique_sids[:4]) + ("..." if len(unique_sids) > 4 else ""),
            timestamps=t_epoch,
            quality_flags={
                "valid_for_analysis": True,
                "exclusion_reason": "",
                "irregular_sampling": True,
                "n_zero_dt": n_dup_ts,
                "n_gaps_gt_1800s": len(gap_indices),
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={
                "category": group_cat,
                "commodity": commodity,
                "sensor": sensor_name,
                "dt_stats": dt_stats,
                "gap_indices": gap_indices,
                "n_unique_samples": len(unique_sids),
                "sample_ids": sids,
                "row_labels": lbls,
                "label_counts": {str(k): int(v) for k, v in zip(lbl_unique, lbl_counts)},
            },
            provenance={"loader": "fruit_loader", "csv": p.name},
        ))

    # Audit kesesuaian sample_id & label lintas 4 sensor
    n_aligned = 0
    n_label_conflict = 0
    for key, sdict in sample_alignment.items():
        if len(sdict) >= 2:
            n_aligned += 1
            all_lbls = set().union(*sdict.values())
            if len(all_lbls) > 1:
                n_label_conflict += 1

    if bad_rows_total:
        warnings.append(f"Total {bad_rows_total} baris tidak valid/NaN diabaikan selama parsing.")
    if n_label_conflict:
        warnings.append(f"Terdeteksi {n_label_conflict} sample_id dengan perbedaan label antaraliran sensor.")

    return LoadResult(
        dataset_id="fruit",
        recordings=recordings,
        source_files=[r.source_file for r in recordings],
        warnings=warnings,
        doc_info={
            "n_streams": len(recordings),
            "n_commodities": len({r.experimental_group_id for r in recordings}),
            "n_shared_samples": n_aligned,
            "n_label_conflicts": n_label_conflict,
        },
        status="OK",
        status_reason=f"Dimuat {len(recordings)} aliran asinkron ({n_aligned} sample_id lintas sensor).",
        fingerprint=hashlib.sha256(str([r.source_hash for r in recordings]).encode()).hexdigest()[:16],
    )
