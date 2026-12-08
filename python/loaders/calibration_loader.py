"""Loader V2 pembungkus V1 untuk dataset Calibration Chemicals Multi-Batch."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

import config
import data_loader as v1_loader
import preprocessing as pp
from dataset_registry import DATASET_SPECS, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint


def load_calibration(root: Path | None = None) -> LoadResult:
    raw_dir = config.resolve(config.load_config()["paths"]["raw_dir"])
    if not raw_dir.exists() or not any(raw_dir.rglob("*.txt")):
        spec = DATASET_SPECS["calibration"]
        folder = resolve_dataset_folder(spec, root=root)
        if folder is not None:
            cand = folder / "data" / "dataset"
            raw_dir = cand if cand.exists() else folder

    v1_recs = v1_loader.load_all(raw_dir=raw_dir)
    ch_names = config.channel_names()
    ch_types = ["environment" if i < config.N_ENV else "gas_sensor" for i in range(len(ch_names))]
    ch_units = ["env_raw_unit" if i < config.N_ENV else "sensor_voltage_or_raw" for i in range(len(ch_names))]

    dup_buckets: dict[str, list[str]] = defaultdict(list)
    for r in v1_recs:
        dup_buckets[r.sha256].append(r.recording_id)

    recordings: list[RecordingV2] = []
    warnings: list[str] = []

    for r in v1_recs:
        vals = np.asarray(r.data, dtype=np.float64)
        pr = pp.process_recording(r, detect=False)
        valid = bool(r.read_ok and not pr.invalid_reason)
        n_sat = int(np.sum(pr.sat_mask))
        fp = array_fingerprint(vals) if vals.size else r.sha256
        dup_grp = r.sha256[:12] if len(dup_buckets[r.sha256]) > 1 else ""
        rec_id = f"cal_B{r.batch}_{r.recording_id}"
        recordings.append(RecordingV2(
            dataset_id="calibration",
            recording_id=rec_id,
            source_file=r.rel_path,
            source_hash=r.sha256,
            recording_name=f"{r.chemical} (B{r.batch}, {r.concentration}ppm, rep {r.repetition})",
            independent_axis=np.asarray(r.time_s, dtype=np.float64),
            axis_type="time",
            axis_unit="s",
            sampling_interval=1.0,
            sampling_frequency_hz=1.0,
            sampling_regular=True,
            sampling_provenance="verified_1Hz_timestamp_txt (Ts = 1.0 s)",
            values=vals,
            channel_names=list(ch_names),
            channel_units=ch_units,
            channel_types=ch_types,
            channel_metadata={
                "env_indices": list(range(config.N_ENV)),
                "gas_indices": list(range(config.N_ENV, len(ch_names))),
                "class_test_dropped_indices": dict(config.CLASS_TEST_DROPPED),
            },
            class_label=r.chemical,
            label_mapping_status="verified",
            continuous_targets={"chemical_id": int(r.label), "concentration_ppm": int(r.concentration)},
            batch=int(r.batch),
            session=r.folder,
            repetition=int(r.repetition),
            experimental_group_id=f"B{r.batch}_{r.chemical_key}_{r.repetition}",
            sample_id=r.recording_id,
            quality_flags={
                "valid_for_analysis": valid,
                "exclusion_reason": pr.invalid_reason or r.error,
                "n_saturation": n_sat,
                "duplicate_group": dup_grp,
                "content_fingerprint": fp[:16],
            },
            metadata={
                "v1_recording_id": r.recording_id,
                "chemical_key": r.chemical_key,
                "chemical_id": int(r.label),
                "concentration_ppm": int(r.concentration),
                "device_id": r.device,
                "date_str": r.date,
                "states": list(r.states),
                "segments": pr.segments.as_dict(),
                "baseline_values": np.nan_to_num(pr.baseline_values, nan=0.0).tolist(),
            },
            provenance={"loader": "calibration_loader_v1_wrapper", "raw_dir": str(raw_dir)},
        ))

    n_excluded = sum(1 for x in recordings if not x.quality_flags.get("valid_for_analysis", True))
    if n_excluded:
        warnings.append(f"{n_excluded} rekaman calibration dikecualikan pada audit kualitas (saturasi panjang -5000).")

    return LoadResult(
        dataset_id="calibration",
        recordings=recordings,
        source_files=[r.source_file for r in recordings],
        warnings=warnings,
        doc_info={"n_total": len(recordings), "n_valid": len(recordings) - n_excluded, "batches": [1, 2]},
        status="OK",
        status_reason=f"Dimuat {len(recordings)} rekaman calibration ({len(recordings) - n_excluded} valid, 2 batch).",
        fingerprint=array_fingerprint(np.array([len(recordings), n_excluded], float))[:16],
    )
