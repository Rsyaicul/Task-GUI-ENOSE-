"""Loader V2 untuk dataset Polymer / Carbon-Black Composite Vapor (8 array IDA x 3800 x 7 sensor)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_registry import DATASET_SPECS, is_ignored_path, resolve_dataset_folder
from recording_model import LoadResult, RecordingV2, array_fingerprint, file_sha256


def load_polymer(root: Path | None = None) -> LoadResult:
    spec = DATASET_SPECS["polymer"]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return LoadResult(
            "polymer", [], [],
            warnings=["Folder dataset polymer tidak ditemukan pada root dataset."],
            doc_info={"available_docs": []},
            status="BLOCKED",
            status_reason="Folder dataset tidak ditemukan.",
        )

    pdfs = [str(p.name) for p in folder.rglob("*.pdf") if not is_ignored_path(p)]
    data_files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and not is_ignored_path(p)
        and p.suffix.lower() in {".xlsx", ".xls", ".csv"}
        and not p.name.startswith("~$")
    )
    if not data_files:
        return LoadResult(
            dataset_id="polymer",
            recordings=[],
            source_files=[],
            warnings=[
                "Dataset polymer berstatus BLOCKED: hanya berkas dokumentasi (Documents.pdf) yang tersedia; "
                "berkas data mentah .xlsx tidak ditemukan di workspace. Tidak ada data fiktif yang dibuat."
            ],
            doc_info={"available_docs": pdfs},
            status="BLOCKED",
            status_reason="Berkas data mentah .xlsx/.csv tidak ada (hanya Documents.pdf tersedia).",
        )

    recordings: list[RecordingV2] = []
    warnings: list[str] = []
    dup_buckets: dict[str, list[str]] = defaultdict(list)
    ts_step = 30.0
    fs_hz = 1.0 / ts_step

    for p in data_files:
        src_hash = file_sha256(p)
        if p.suffix.lower() == ".csv":
            df_flat = pd.read_csv(p)
            num_cols = [c for c in df_flat.columns if pd.api.types.is_numeric_dtype(df_flat[c])]
            if num_cols:
                vals = df_flat[num_cols].to_numpy(dtype=np.float64)
                axis = np.arange(vals.shape[0], dtype=np.float64)
                recordings.append(RecordingV2(
                    dataset_id="polymer",
                    recording_id=f"polymer_{p.stem}".replace(" ", "_"),
                    source_file=str(p),
                    source_hash=src_hash,
                    recording_name=p.name,
                    independent_axis=axis,
                    axis_type="sample_index",
                    axis_unit="sample",
                    sampling_interval=1.0,
                    sampling_frequency_hz=None,
                    sampling_regular=True,
                    sampling_provenance="parsed_csv_sample_index",
                    values=vals,
                    channel_names=[str(c) for c in num_cols],
                    channel_units=["ohm_documented"] * len(num_cols),
                    channel_types=["gas_sensor"] * len(num_cols),
                    class_label=p.stem,
                    label_mapping_status="schema_loaded",
                    quality_flags={"valid_for_analysis": int(np.isnan(vals).sum()) == 0,
                                   "content_fingerprint": array_fingerprint(vals)[:16]},
                    provenance={"loader": "polymer_loader", "file": p.name},
                ))
            continue

        with pd.ExcelFile(p, engine="openpyxl") as xl:
            sheet_names = list(xl.sheet_names)
            for sname in sheet_names:
                # Periksa struktur MultiIndex 2-baris ('IDA #1'..'IDA #8' x 'Sensor 1'..'Sensor 7')
                df_probe = pd.read_excel(xl, sheet_name=sname, nrows=3)
                first_row_str = [str(v) for v in df_probe.iloc[0].tolist()] if len(df_probe) else []
                is_multi_ida = any("Sensor" in v for v in first_row_str) and any("IDA" in str(c) for c in df_probe.columns)

                if is_multi_ida:
                    df_mi = pd.read_excel(xl, sheet_name=sname, header=[0, 1])
                    ida_groups = []
                    for col in df_mi.columns:
                        if str(col[0]) not in ida_groups:
                            ida_groups.append(str(col[0]))
                    warnings.append(
                        f"Sheet '{sname}' berisi {len(ida_groups)} array ({ida_groups[0]}..{ida_groups[-1]}) "
                        "masing-masing 7 sensor resistansi tanpa kolom analit/konsentrasi eksplisit."
                    )
                    for ida_idx, ida_name in enumerate(ida_groups, 1):
                        sub = df_mi[ida_name]
                        vals = sub.to_numpy(dtype=np.float64)
                        n_rows = vals.shape[0]
                        axis = np.arange(n_rows, dtype=np.float64) * ts_step
                        n_nan = int(np.isnan(vals).sum())
                        fp = array_fingerprint(vals)
                        rec_id = f"polymer_ida_{ida_idx}"
                        dup_buckets[fp].append(rec_id)
                        recordings.append(RecordingV2(
                            dataset_id="polymer",
                            recording_id=rec_id,
                            source_file=str(p),
                            source_hash=src_hash,
                            recording_name=f"Polymer {ida_name} (7 Sensors x {n_rows})",
                            independent_axis=axis,
                            axis_type="time",
                            axis_unit="s",
                            sampling_interval=ts_step,
                            sampling_frequency_hz=fs_hz,
                            sampling_regular=True,
                            sampling_provenance="documented_pdf_30s_interval (no explicit timestamp/label columns in Raw Data sheet)",
                            values=vals,
                            channel_names=[str(c) for c in sub.columns],
                            channel_units=["ohm_documented"] * vals.shape[1],
                            channel_types=["gas_sensor"] * vals.shape[1],
                            channel_metadata={"ida_name": ida_name, "sheet": sname},
                            class_label=ida_name,
                            label_mapping_status="no_analyte_or_conc_columns_in_xlsx",
                            continuous_targets={},
                            batch=1,
                            session=ida_name,
                            repetition=ida_idx,
                            experimental_group_id=f"IDA_{ida_idx}",
                            sample_id=f"IDA_{ida_idx}",
                            quality_flags={
                                "valid_for_analysis": n_nan == 0 and n_rows > 0,
                                "exclusion_reason": "" if n_nan == 0 else f"{n_nan} NaN",
                                "n_nan": n_nan,
                                "content_fingerprint": fp[:16],
                                "duplicate_group": "",
                            },
                            metadata={"ida_name": ida_name, "sheet": sname},
                            provenance={"loader": "polymer_loader", "file": p.name, "sheet": sname},
                        ))
                else:
                    df_single = pd.read_excel(xl, sheet_name=sname)
                    num_cols = [c for c in df_single.columns if pd.api.types.is_numeric_dtype(df_single[c])]
                    if not num_cols:
                        warnings.append(f"Sheet {sname} di {p.name} tidak memiliki kolom numerik.")
                        continue
                    vals = df_single[num_cols].to_numpy(dtype=np.float64)
                    axis = np.arange(vals.shape[0], dtype=np.float64)
                    rec_id = f"polymer_{p.stem}_{sname}".replace(" ", "_")
                    recordings.append(RecordingV2(
                        dataset_id="polymer",
                        recording_id=rec_id,
                        source_file=str(p),
                        source_hash=src_hash,
                        recording_name=f"{p.name} ({sname})",
                        independent_axis=axis,
                        axis_type="sample_index",
                        axis_unit="sample",
                        sampling_interval=1.0,
                        sampling_frequency_hz=None,
                        sampling_regular=True,
                        sampling_provenance="parsed_table_sample_index",
                        values=vals,
                        channel_names=[str(c) for c in num_cols],
                        channel_units=["ohm_documented"] * len(num_cols),
                        channel_types=["gas_sensor"] * len(num_cols),
                        class_label=sname,
                        label_mapping_status="schema_loaded",
                        quality_flags={"valid_for_analysis": int(np.isnan(vals).sum()) == 0,
                                       "content_fingerprint": array_fingerprint(vals)[:16]},
                        provenance={"loader": "polymer_loader", "file": p.name, "sheet": sname},
                    ))

    for fp, ids in dup_buckets.items():
        if len(ids) > 1:
            for r in recordings:
                if r.recording_id in ids:
                    r.quality_flags["duplicate_group"] = fp[:12]

    return LoadResult(
        dataset_id="polymer",
        recordings=recordings,
        source_files=[str(p) for p in data_files],
        warnings=warnings,
        doc_info={"available_docs": pdfs, "loaded_files": len(data_files), "n_arrays": len(recordings)},
        status="OK" if recordings else "BLOCKED",
        status_reason=f"Dimuat {len(recordings)} array sensor polymer ({recordings[0].values.shape[0]}x{recordings[0].values.shape[1]} per array)." if recordings else "Tidak ada data numerik valid.",
        fingerprint=array_fingerprint(np.array([len(recordings)], float))[:16],
    )
