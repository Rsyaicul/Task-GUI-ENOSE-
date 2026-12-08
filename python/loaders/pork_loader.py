"""Loader V2 untuk dataset Pork Adulteration (420 CSV tanpa header, S000..S100)."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from dataset_registry import DATASET_SPECS, is_ignored_path, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

PORK_CHANNELS = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temperature", "Humidity"]
PORK_TYPES = ["gas_sensor"] * 8 + ["environment", "environment"]
PORK_UNITS = ["Rs_or_voltage_raw"] * 8 + ["degC_documented", "percent_RH_documented"]
_FNAME_RE = re.compile(r"^(S\d{3})_(\d+)\.csv$", re.IGNORECASE)


def _natural_key(p: Path):
    m = _FNAME_RE.match(p.name)
    if m:
        return (int(m.group(1)[1:]), int(m.group(2)), p.name)
    return (9999, 9999, p.name)


def load_pork(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["pork"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("pork", [], [], warnings=["Folder dataset pork tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")

    data_dir = folder / "Data_Pork_Adulteration"
    search_root = data_dir if data_dir.exists() else folder
    csv_files = [
        p for p in search_root.glob("*.csv")
        if p.is_file() and not is_ignored_path(p)
    ]
    csv_files.sort(key=_natural_key)
    if not csv_files:
        return LoadResult("pork", [], [], warnings=["Tidak ditemukan CSV pada folder Data_Pork_Adulteration."],
                          status="BLOCKED", status_reason="Tidak ada file CSV.")

    ts = 2.0
    fs = 0.5
    recordings: list[RecordingV2] = []
    warnings: list[str] = [
        "KONFLIK PEMETAAN LABEL: Documents.pdf menyebut S000=100% sapi & S100=100% babi, "
        "sedangkan modul kuliah menyebut S000..S100 sebagai % babi. Kode asli S000..S100 dipertahankan."
    ]
    dup_buckets: dict[str, list[str]] = defaultdict(list)

    for p in csv_files:
        m = _FNAME_RE.match(p.name)
        comp_code = m.group(1).upper() if m else p.stem
        rep = int(m.group(2)) if m else 1
        vals = np.loadtxt(p, delimiter=",", dtype=np.float64)
        if vals.ndim != 2 or vals.shape[1] != 10:
            warnings.append(f"Bentuk tidak terduga pada {p.name}: {vals.shape}; dilewati.")
            continue

        n = vals.shape[0]
        # S010 dan S090 memiliki 120 baris (vs 60 baris pada kode lain); doc menyebut durasi 120 detik.
        ts_rec = 120.0 / n if n > 0 else ts
        fs_rec = 1.0 / ts_rec
        axis = np.arange(n, dtype=np.float64) * ts_rec
        n_nan = int(np.isnan(vals).sum())
        fp = array_fingerprint(vals)
        rec_id = f"pork_{comp_code}_{rep:02d}"
        dup_buckets[fp].append(rec_id)

        comp_num = int(comp_code[1:]) if comp_code.startswith("S") and comp_code[1:].isdigit() else None
        recordings.append(RecordingV2(
            dataset_id="pork",
            recording_id=rec_id,
            source_file=str(p),
            source_hash=file_sha256(p),
            recording_name=f"{comp_code} rep {rep} (N={n})",
            independent_axis=axis,
            axis_type="time",
            axis_unit="s",
            sampling_interval=ts_rec,
            sampling_frequency_hz=fs_rec,
            sampling_regular=True,
            sampling_provenance=f"documented_120s_{n}_rows (Ts = {ts_rec:.2g} s, fs = {fs_rec:.3g} Hz); headerless CSV",
            values=vals,
            channel_names=list(PORK_CHANNELS),
            channel_units=list(PORK_UNITS),
            channel_types=list(PORK_TYPES),
            channel_metadata={
                "doc_conflict_note": "Documents.pdf: S000=100% beef..S100=100% pork vs Module: % pork.",
                "gas_channel_indices": list(range(8)),
            },
            class_label=comp_code,
            label_mapping_status="uncertain",
            continuous_targets={"composition_code_num": comp_num} if comp_num is not None else {},
            batch=1,
            session=comp_code,
            repetition=rep,
            experimental_group_id=f"{comp_code}_{rep:02d}",
            sample_id=f"{comp_code}_{rep:02d}",
            quality_flags={
                "valid_for_analysis": n_nan == 0 and n >= 10,
                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN values",
                "n_nan": n_nan,
                "row_count_variant": n,
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={"composition_code": comp_code, "composition_code_num": comp_num},
            provenance={"loader": "pork_loader", "ignored_nested_zip": True, "ignored_appledouble": True},
        ))

    n_dups = 0
    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            n_dups += 1
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]
    if n_dups:
        warnings.append(f"Terdeteksi {n_dups} kelompok rekaman identik berdasarkan fingerprint numerik.")

    return LoadResult(
        dataset_id="pork",
        recordings=recordings,
        source_files=[str(p) for p in csv_files],
        warnings=warnings,
        doc_info={"n_csv": len(recordings), "ts_s": ts, "fs_hz": fs, "label_status": "uncertain"},
        status="OK",
        status_reason=f"Dimuat {len(recordings)} rekaman CSV (7 kode komposisi x 60 ulangan, headerless).",
        fingerprint=array_fingerprint(np.array([len(recordings), n_dups], float))[:16],
    )
