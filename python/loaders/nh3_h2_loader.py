"""Loader V2 untuk dataset NH3-H2 Gas Mixture (35 blok berurutan, domain sample_index)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_registry import DATASET_SPECS, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

NH3H2_CHANNELS = [f"feature {i}" for i in range(1, 11)]


def load_nh3_h2(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["nh3_h2"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("nh3_h2", [], [], warnings=["Folder dataset nh3_h2 tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")

    csv_files = sorted(p for p in folder.glob("*.csv") if not p.name.startswith("._"))
    if not csv_files:
        return LoadResult("nh3_h2", [], [], warnings=["File CSV NH3-H2 tidak ditemukan."],
                          status="BLOCKED", status_reason="File CSV tidak ada.")

    csv_path = csv_files[0]
    src_hash = file_sha256(csv_path)
    df = pd.read_csv(csv_path)

    # Identifikasi blok kontigu berdasarkan perubahan Label (lebih aman dari groupby tidak terurut).
    labels_all = df["Label"].to_numpy(dtype=np.int64)
    block_ids = np.cumsum(np.r_[True, labels_all[1:] != labels_all[:-1]])
    n_exact_dups = int(df.duplicated().sum())

    warnings: list[str] = [
        "Laju cuplik waktu (Hz) & satuan konsentrasi Gas A/B tidak terdokumentasi; sumbu = sample_index (spektrum: cycles/sample)."
    ]
    if n_exact_dups > 0:
        warnings.append(f"Ditemukan {n_exact_dups} baris duplikat persis di CSV mentah.")

    recordings: list[RecordingV2] = []
    dup_buckets: dict[str, list[str]] = defaultdict(list)

    for bid in np.unique(block_ids):
        sub = df.loc[block_ids == bid]
        lbl = int(sub["Label"].iloc[0])
        vals = sub[NH3H2_CHANNELS].to_numpy(dtype=np.float64)
        gas_a = float(sub["Gas A"].iloc[0])
        gas_b = float(sub["Gas B"].iloc[0])
        gas_a_std = float(sub["Gas A"].std())
        gas_b_std = float(sub["Gas B"].std())
        n = vals.shape[0]
        axis = np.arange(n, dtype=np.float64)
        n_nan = int(np.isnan(vals).sum())
        fp = array_fingerprint(vals)
        rec_id = f"nh3_h2_block_{bid:02d}_L{lbl:02d}"
        dup_buckets[fp].append(rec_id)

        recordings.append(RecordingV2(
            dataset_id="nh3_h2",
            recording_id=rec_id,
            source_file=str(csv_path),
            source_hash=src_hash,
            recording_name=f"Block {bid:02d} (Label {lbl}, GasA={gas_a:g}, GasB={gas_b:g})",
            independent_axis=axis,
            axis_type="sample_index",
            axis_unit="sample",
            sampling_interval=1.0,
            sampling_frequency_hz=None,
            sampling_regular=True,
            sampling_provenance="sample_index_only (no timestamps or verified Hz)",
            values=vals,
            channel_names=list(NH3H2_CHANNELS),
            channel_units=["raw_feature_undocumented"] * 10,
            channel_types=["gas_sensor"] * 10,
            channel_metadata={
                "note_feature_8_9": "Feature 8 dan 9 bersifat kuasi-konstan (~75.0) di seluruh blok; periksa varians sebelum korelasi."
            },
            class_label=lbl,
            label_mapping_status="verified_block_id_concentration_units_undocumented",
            continuous_targets={
                "Gas A": gas_a,
                "Gas B": gas_b,
                "Gas A_series": sub["Gas A"].to_numpy(dtype=np.float64),
                "Gas B_series": sub["Gas B"].to_numpy(dtype=np.float64),
            },
            batch=1,
            session=f"block_{bid:02d}",
            repetition=1,
            experimental_group_id=f"L{lbl:02d}",
            sample_id=f"L{lbl:02d}",
            quality_flags={
                "valid_for_analysis": n_nan == 0 and n > 0,
                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN",
                "n_nan": n_nan,
                "gas_a_constant_within_block": gas_a_std < 1e-9,
                "gas_b_constant_within_block": gas_b_std < 1e-9,
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={"block_id": int(bid), "label": lbl, "gas_a": gas_a, "gas_b": gas_b},
            provenance={"loader": "nh3_h2_loader", "csv": csv_path.name},
        ))

    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]

    return LoadResult(
        dataset_id="nh3_h2",
        recordings=recordings,
        source_files=[str(csv_path)],
        warnings=warnings,
        doc_info={"csv": csv_path.name, "n_blocks": len(recordings), "n_rows": len(df), "exact_duplicate_rows": n_exact_dups},
        status="OK",
        status_reason=f"Dimuat {len(recordings)} blok NH3-H2 ({len(df)} baris total, sumbu sample_index).",
        fingerprint=src_hash[:16],
    )
