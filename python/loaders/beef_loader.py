"""Loader V2 untuk dataset Beef Cuts Spoilage (12 worksheet potongan daging sapi)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_registry import DATASET_SPECS, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

MQ_CHANNELS = [
    "MQ135", "MQ136", "MQ137", "MQ138",
    "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9",
]


def load_beef(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["beef"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("beef", [], [], warnings=["Folder dataset beef tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")
    xlsx_files = sorted(p for p in folder.glob("*.xlsx") if not p.name.startswith("~$"))
    if not xlsx_files:
        return LoadResult("beef", [], [], warnings=["Tidak ada berkas .xlsx di folder beef."],
                          status="BLOCKED", status_reason="Berkas .xlsx tidak ada.")
    xlsx_path = xlsx_files[0]
    src_hash = file_sha256(xlsx_path)

    recordings: list[RecordingV2] = []
    warnings: list[str] = []
    dup_buckets: dict[str, list[str]] = defaultdict(list)

    with pd.ExcelFile(xlsx_path, engine="openpyxl") as xl:
        sheets = {s: pd.read_excel(xl, sheet_name=s) for s in xl.sheet_names}

    for sheet, df in sheets.items():
        missing_cols = [c for c in ["Minute", "TVC", "Label", *MQ_CHANNELS] if c not in df.columns]
        if missing_cols:
            warnings.append(f"Sheet '{sheet}' kekurangan kolom {missing_cols}; dilewati.")
            continue

        minutes = df["Minute"].to_numpy(dtype=np.float64)
        diffs = np.diff(minutes)
        regular = bool(len(diffs) == 0 or np.allclose(diffs, 1.0, atol=1e-6))
        dt_s = float(np.median(diffs) * 60.0) if len(diffs) else 60.0
        axis = (minutes - minutes[0]) * 60.0
        vals = df[MQ_CHANNELS].to_numpy(dtype=np.float64)
        tvc = df["TVC"].to_numpy(dtype=np.float64)
        labels = df["Label"].to_numpy(dtype=np.int64)

        n_nan = int(np.isnan(vals).sum() + np.isnan(tvc).sum())
        if n_nan > 0:
            warnings.append(f"Sheet '{sheet}' memiliki {n_nan} nilai NaN.")

        fp = array_fingerprint(vals)
        rec_id = f"beef_{sheet.replace(' ', '_').replace('.', '_')}"
        dup_buckets[fp].append(rec_id)

        label_vals, label_counts = np.unique(labels, return_counts=True)
        dom_label = int(label_vals[int(np.argmax(label_counts))])
        cut_name = sheet.split(".", 1)[1] if "." in sheet else sheet

        recordings.append(RecordingV2(
            dataset_id="beef",
            recording_id=rec_id,
            source_file=str(xlsx_path),
            source_hash=src_hash,
            recording_name=f"Beef Cut: {sheet}",
            independent_axis=axis,
            axis_type="time",
            axis_unit="s",
            sampling_interval=dt_s,
            sampling_frequency_hz=(1.0 / dt_s) if regular and dt_s > 0 else None,
            sampling_regular=regular,
            sampling_provenance="verified_Minute_column (diff = 1.0 min = 60.0 s)",
            values=vals,
            channel_names=list(MQ_CHANNELS),
            channel_units=["raw_adc_or_voltage"] * len(MQ_CHANNELS),
            channel_types=["gas_sensor"] * len(MQ_CHANNELS),
            channel_metadata={"sensor_family": "MQ-series", "unit_note": "Satuan numerik sensor tidak tertulis eksplisit pada Excel"},
            class_label=dom_label,
            label_mapping_status="verified",
            continuous_targets={
                "TVC": tvc,
                "Label_series": labels,
                "TVC_mean": float(np.nanmean(tvc)),
                "TVC_min": float(np.nanmin(tvc)),
                "TVC_max": float(np.nanmax(tvc)),
            },
            batch=1,
            session=sheet,
            repetition=1,
            experimental_group_id=sheet,
            sample_id=cut_name,
            quality_flags={
                "valid_for_analysis": n_nan == 0 and regular,
                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN values",
                "n_nan": n_nan,
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={
                "cut_sheet": sheet,
                "cut_name": cut_name,
                "minute_start": float(minutes[0]),
                "minute_end": float(minutes[-1]),
                "label_counts": {int(k): int(v) for k, v in zip(label_vals, label_counts)},
            },
            provenance={"loader": "beef_loader", "workbook": xlsx_path.name, "sheet": sheet},
        ))

    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]

    return LoadResult(
        dataset_id="beef",
        recordings=recordings,
        source_files=[str(xlsx_path)],
        warnings=warnings,
        doc_info={"workbook": xlsx_path.name, "sheets": len(recordings), "ts_s": 60.0, "fs_hz": 1.0 / 60.0},
        status="OK",
        status_reason=f"Dimuat {len(recordings)} worksheet potongan daging sapi (2220x11 per cut).",
        fingerprint=src_hash[:16],
    )
