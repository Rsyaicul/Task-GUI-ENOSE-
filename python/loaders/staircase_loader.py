"""Loader V2 untuk dataset Staircase Thermal Modulation OB E-Nose.

Skema resmi dari 'dataset introduction.pdf':
- data.xlsx: 99 baris pengukuran x 450 kolom, tanpa header.
- 450 elemen mengikuti urutan sensor-major:
  30 sensor x 15 langkah tegangan heater (2.6 V s.d. 5.4 V, delta = 0.2 V).
- Reshape per baris: arr.reshape(30, 15).T -> matriks (N=15 langkah tegangan, C=30 sensor).
- label.xlsx: 99 label kelas 1..11 (9 ulangan per kelas).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_registry import DATASET_SPECS, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256

N_SENSORS = 30
N_VOLTAGE_STEPS = 15
V_START = 2.6
V_STEP = 0.2


def load_staircase(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["staircase"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult("staircase", [], [], warnings=["Folder dataset staircase tidak ditemukan."],
                          status="BLOCKED", status_reason="Folder dataset tidak ditemukan.")

    data_path = folder / "data.xlsx"
    label_path = folder / "label.xlsx"
    if not data_path.exists() or not label_path.exists():
        return LoadResult("staircase", [], [], warnings=["data.xlsx atau label.xlsx tidak ditemukan."],
                          status="BLOCKED", status_reason="Berkas Excel staircase tidak lengkap.")

    data_hash = file_sha256(data_path)
    df_x = pd.read_excel(data_path, header=None, engine="openpyxl")
    df_y = pd.read_excel(label_path, header=None, engine="openpyxl")

    x_raw = df_x.to_numpy(dtype=np.float64)
    y_raw = df_y.iloc[:, 0].to_numpy(dtype=np.int64)
    if x_raw.shape[0] != y_raw.shape[0] or x_raw.shape[1] != N_SENSORS * N_VOLTAGE_STEPS:
        return LoadResult(
            "staircase", [], [str(data_path), str(label_path)],
            warnings=[f"Dimensi tidak sesuai harapan: X={x_raw.shape}, y={y_raw.shape}"],
            status="PARTIAL",
            status_reason="Ketidakcocokan dimensi data.xlsx dan label.xlsx.",
        )

    voltages = np.round(V_START + np.arange(N_VOLTAGE_STEPS, dtype=np.float64) * V_STEP, 4)
    ch_names = [f"S{i + 1:02d}" for i in range(N_SENSORS)]
    rep_counter: dict[int, int] = defaultdict(int)
    dup_buckets: dict[str, list[str]] = defaultdict(list)
    recordings: list[RecordingV2] = []

    for idx in range(x_raw.shape[0]):
        lbl = int(y_raw[idx])
        rep_counter[lbl] += 1
        rep = rep_counter[lbl]
        # Sensor-major: [sensor0(15v), sensor1(15v), ...] -> (30, 15).T -> (15, 30)
        vals = x_raw[idx].reshape(N_SENSORS, N_VOLTAGE_STEPS).T.copy()
        n_nan = int(np.isnan(vals).sum())
        fp = array_fingerprint(vals)
        rec_id = f"staircase_C{lbl:02d}_R{rep:02d}"
        dup_buckets[fp].append(rec_id)

        recordings.append(RecordingV2(
            dataset_id="staircase",
            recording_id=rec_id,
            source_file=str(data_path),
            source_hash=data_hash,
            recording_name=f"Class {lbl:02d} Rep {rep:02d} (2.6–5.4 V)",
            independent_axis=voltages.copy(),
            axis_type="heater_voltage",
            axis_unit="V",
            sampling_interval=V_STEP,
            sampling_frequency_hz=None,
            sampling_regular=True,
            sampling_provenance="documented_sensor_major_reshape (30x15 -> 15x30; V = 2.6..5.4 V, dV = 0.2 V)",
            values=vals,
            channel_names=list(ch_names),
            channel_units=["sensor_response_raw"] * N_SENSORS,
            channel_types=["gas_sensor"] * N_SENSORS,
            channel_metadata={"sensor_layout": "30-channel thermal modulation array"},
            class_label=lbl,
            label_mapping_status="verified",
            continuous_targets={"heater_voltage_min": float(voltages[0]), "heater_voltage_max": float(voltages[-1])},
            batch=1,
            session=f"C{lbl:02d}",
            repetition=rep,
            experimental_group_id=f"C{lbl:02d}_R{rep:02d}",
            sample_id=f"meas_{idx + 1:02d}",
            quality_flags={
                "valid_for_analysis": n_nan == 0,
                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN",
                "n_nan": n_nan,
                "content_fingerprint": fp[:16],
                "duplicate_group": "",
            },
            metadata={"row_index": idx, "voltage_grid": voltages.tolist()},
            provenance={"loader": "staircase_loader", "label_file": str(label_path)},
        ))

    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]

    return LoadResult(
        dataset_id="staircase",
        recordings=recordings,
        source_files=[str(data_path), str(label_path)],
        warnings=[
            "Sumbu independen adalah tegangan heater (V), BUKAN waktu. Filter Hz dan STFT waktu dinonaktifkan; FFT dinyatakan dalam cycles/V."
        ],
        doc_info={"n_measurements": len(recordings), "n_classes": 11, "n_sensors": N_SENSORS, "n_voltage_steps": N_VOLTAGE_STEPS},
        status="OK",
        status_reason=f"Dimuat {len(recordings)} kurva modulasi termal (15 langkah tegangan x 30 sensor).",
        fingerprint=data_hash[:16],
    )
