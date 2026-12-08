"""Loader V2 untuk dataset Mixed Explosives (MODE AMAN: DSP gelombang generik saja).

BATASAN AKADEMIK KERAS:
Dataset ini HANYA dipakai sebagai gelombang deret waktu MOX 1 Hz untuk demonstrasi
smoothing, konvolusi, spektrum frekuensi, dan PCA eksploratif offline. Tidak ada model
klasifikasi bahan peledak, deteksi dini, atau identifikasi material.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from dataset_registry import DATASET_SPECS, is_ignored_path, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

EXPLOSIVES_CHANNELS = ["Temp", "MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6"]
EXPLOSIVES_TYPES = ["environment"] + ["gas_sensor"] * 6
EXPLOSIVES_UNITS = ["sensor_raw_temp"] + ["sensor_raw_mox"] * 6


def load_explosives(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["explosives"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("explosives", [], [], warnings=["Folder dataset explosives tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")

    h5_candidates = [p for p in folder.rglob("*.h5") if p.is_file() and not is_ignored_path(p)]
    if not h5_candidates:
        return LoadResult("explosives", [], [], warnings=["File .h5 tidak ditemukan di folder explosives."],
                          status="BLOCKED", status_reason="File .h5 tidak ada.")

    h5_path = h5_candidates[0]
    src_hash = file_sha256(h5_path)
    with h5py.File(h5_path, "r") as hf:
        key = "dataset_1" if "dataset_1" in hf else list(hf.keys())[0]
        raw = np.asarray(hf[key], dtype=np.float64)  # (420, 7, 300)

    # Baca label mentah hanya untuk pencatatan audit metadata, BUKAN untuk klasifikasi/deteksi.
    lbl_candidates = [p for p in h5_path.parent.glob("*labels*.txt") if not is_ignored_path(p)]
    raw_tags: list[str] = []
    if lbl_candidates:
        raw_tags = [line.strip() for line in lbl_candidates[0].read_text(encoding="utf-8").splitlines() if line.strip()]

    n_rec, n_ch, n_time = raw.shape
    ts = 1.0
    fs = 1.0
    axis = np.arange(n_time, dtype=np.float64) * ts
    recordings: list[RecordingV2] = []
    dup_buckets: dict[str, list[str]] = defaultdict(list)

    for idx in range(n_rec):
        vals = raw[idx].T.copy()  # (300, 7)
        n_nan = int(np.isnan(vals).sum())
        fp = array_fingerprint(vals)
        rec_id = f"explosives_wf_{idx + 1:03d}"
        dup_buckets[fp].append(rec_id)
        recordings.append(RecordingV2(
            dataset_id="explosives",
            recording_id=rec_id,
            source_file=str(h5_path),
            source_hash=src_hash,
            recording_name=f"MOX Waveform #{idx + 1:03d} (Generic DSP)",
            independent_axis=axis,
            axis_type="time",
            axis_unit="s",
            sampling_interval=ts,
            sampling_frequency_hz=fs,
            sampling_regular=True,
            sampling_provenance="documented_300s_1Hz (Ts = 1.0 s, fs = 1.0 Hz)",
            values=vals,
            channel_names=list(EXPLOSIVES_CHANNELS),
            channel_units=list(EXPLOSIVES_UNITS),
            channel_types=list(EXPLOSIVES_TYPES),
            channel_metadata={"index_0_note": "Dokumentasi HDF5: indeks 0 adalah sensor suhu, 1..6 sensor MOX"},
            class_label=None,  # Sengaja dinonaktifkan untuk mode generic_dsp_only
            label_mapping_status="restricted_generic_dsp_only",
            continuous_targets={},
            batch=1,
            session="augmented_h5",
            repetition=idx + 1,
            experimental_group_id=f"wf_{idx + 1:03d}",
            sample_id=f"wf_{idx + 1:03d}",
            quality_flags={
                "valid_for_analysis": n_nan == 0 and n_ch == 7,
                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN",
                "n_nan": n_nan,
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={
                "generic_dsp_only": True,
                "audit_tag_present": idx < len(raw_tags),
            },
            provenance={"loader": "explosives_loader", "h5_key": key, "safety_mode": "generic_dsp_only"},
        ))

    n_dups = 0
    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            n_dups += 1
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]

    warnings = [
        "MODE TERBATAS: Dataset ini dibatasi strictly pada DSP bentuk gelombang generik (klasifikasi & deteksi dini dinonaktifkan).",
        "File ZIP bersarang tidak dimuat dua kali; hanya sensors_data_augmented.h5 yang digunakan.",
    ]
    if n_dups:
        warnings.append(f"Terdeteksi {n_dups} kelompok rekaman duplikat identik (umum pada dataset teraugmentasi).")

    return LoadResult(
        dataset_id="explosives",
        recordings=recordings,
        source_files=[str(h5_path)],
        warnings=warnings,
        doc_info={"h5": h5_path.name, "n_waveforms": n_rec, "shape_per_rec": [n_time, n_ch], "ts_s": ts},
        status="OK",
        status_reason=f"Dimuat {n_rec} gelombang MOX (300x7) dalam mode DSP generik offline.",
        fingerprint=src_hash[:16],
    )
