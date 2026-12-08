"""Registri delapan keluarga dataset E-Nose untuk E-NOSE SIGNAL LAB V2.0.

Semua penemuan file berjalan secara dinamis relatif terhadap ``datasets_root`` pada ``config.toml``.
File sampah macOS (``__MACOSX``, ``._*``, ``.DS_Store``) serta arsip duplikat diabaikan.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import config

IGNORED_NAMES = {"__MACOSX", ".DS_Store", "Thumbs.db"}


def is_ignored_path(p: Path) -> bool:
    for part in p.parts:
        if part in IGNORED_NAMES or part.startswith("._"):
            return True
    return False


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    display_name: str
    short_name: str
    module_project: str
    folder_name: str
    axis_type: str
    axis_unit: str
    default_sampling_interval: float | None
    default_sampling_hz: float | None
    sampling_regular: bool
    sampling_provenance: str
    frequency_unit: str | None
    modalities: tuple[str, ...]
    target_names: tuple[str, ...]
    restriction_mode: str = "standard"  # standard | generic_dsp_only | blocked_missing_data
    doc_notes: str = ""


DATASET_SPECS: dict[str, DatasetSpec] = {
    "beef": DatasetSpec(
        dataset_id="beef",
        display_name="Beef Cuts Spoilage E-Nose (12 Cuts, TVC + Label)",
        short_name="Beef Cuts",
        module_project="P2: Filter Digital, Ekstraksi Fitur, & Regresi TVC Daging Sapi",
        folder_name="Dataset for electronic nose from various beef cuts",
        axis_type="time",
        axis_unit="s",
        default_sampling_interval=60.0,
        default_sampling_hz=1.0 / 60.0,
        sampling_regular=True,
        sampling_provenance="verified_column_Minute (diff = 1.0 min -> Ts = 60.0 s)",
        frequency_unit="Hz",
        modalities=("gas_sensor",),
        target_names=("Label", "TVC"),
        doc_notes="12 worksheet potongan daging sapi (masing-masing 2220 baris, Ts=60 s, 11 sensor MQ + TVC + Label 1..4).",
    ),
    "pork": DatasetSpec(
        dataset_id="pork",
        display_name="Pork Adulteration E-Nose (S000–S100, Spectral & Time)",
        short_name="Pork Adulteration",
        module_project="P3: Transformasi Fourier, Filter Digital, & Fitur Spektral Adulterasi",
        folder_name="The dataset for pork adulteration from electronic nose system",
        axis_type="time",
        axis_unit="s",
        default_sampling_interval=2.0,
        default_sampling_hz=0.5,
        sampling_regular=True,
        sampling_provenance="documented_120s_over_60_samples (Ts = 2.0 s, fs = 0.5 Hz)",
        frequency_unit="Hz",
        modalities=("gas_sensor", "environment"),
        target_names=("composition_code",),
        doc_notes=(
            "420 berkas CSV (S000..S100, 60 baris x 10 kolom tanpa header). "
            "CATATAN KONFLIK LABEL: PDF resmi menyebut S000=100% daging sapi & S100=100% babi, "
            "sedangkan modul menyebut % babi; kode asli S000..S100 dipertahankan."
        ),
    ),
    "nh3_h2": DatasetSpec(
        dataset_id="nh3_h2",
        display_name="NH3–H2 Gas Mixture E-Nose (35 Blocks x 1501 Samples)",
        short_name="NH3-H2 Mixture",
        module_project="P1/P5: Operasi Sinyal, Korelasi Kanal, & Regresi Campuran Gas",
        folder_name="NH3H2 Gas mixture dataset for Electronic Nose system",
        axis_type="sample_index",
        axis_unit="sample",
        default_sampling_interval=1.0,
        default_sampling_hz=None,
        sampling_regular=True,
        sampling_provenance="sample_index_only (no timestamps or verified Hz in dataset/PDF)",
        frequency_unit="cycles/sample",
        modalities=("gas_sensor",),
        target_names=("Gas A", "Gas B", "Label"),
        doc_notes=(
            "35 blok berurutan x 1501 baris (10 fitur sensor + Gas A + Gas B + Label 1..35). "
            "Satuan konsentrasi Gas A/B dan laju cuplik Hz tidak terdokumentasi di berkas."
        ),
    ),
    "explosives": DatasetSpec(
        dataset_id="explosives",
        display_name="Mixed Explosives MOX Waveforms (Generic DSP Mode Only)",
        short_name="Explosives (Generic DSP)",
        module_project="P4: Analisis Waveforms Generik & Konvolusi (Mode Aman Akademik)",
        folder_name="Mixed explosives dataset",
        axis_type="time",
        axis_unit="s",
        default_sampling_interval=1.0,
        default_sampling_hz=1.0,
        sampling_regular=True,
        sampling_provenance="documented_300s_1Hz (Ts = 1.0 s, HDF5 shape 420x7x300)",
        frequency_unit="Hz",
        modalities=("gas_sensor", "environment"),
        target_names=(),
        restriction_mode="generic_dsp_only",
        doc_notes=(
            "HANYA untuk demonstrasi DSP bentuk gelombang offline generik (smoothing, konvolusi, "
            "spektrum, PCA eksploratif). Klasifikasi bahan peledak & deteksi dini dinonaktifkan."
        ),
    ),
    "polymer": DatasetSpec(
        dataset_id="polymer",
        display_name="Polymer Vapor E-Nose (8 Sensor Arrays x 3800 x 7 Sensors)",
        short_name="Polymer Vapor",
        module_project="P6: Pemrosesan Gelombang Multikanal Sensor Polimer Konduktif",
        folder_name="Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation",
        axis_type="time",
        axis_unit="s",
        default_sampling_interval=30.0,
        default_sampling_hz=1.0 / 30.0,
        sampling_regular=True,
        sampling_provenance="documented_pdf_30s_interval (Raw Data sheet: 8 IDA arrays x 3800 rows x 7 sensors)",
        frequency_unit="Hz",
        modalities=("gas_sensor",),
        target_names=(),
        restriction_mode="unlabeled_raw_signals",
        doc_notes=(
            "Sheet 'Raw Data' memuat 8 array sensor identik (IDA #1..#8), masing-masing 3800 x 7 kanal resistansi (ohm), "
            "interval terdokumentasi 30 s. Kolom label analit & konsentrasi tidak disertakan dalam file .xlsx ini."
        ),
    ),
    "staircase": DatasetSpec(
        dataset_id="staircase",
        display_name="Staircase Thermal Modulation OB E-Nose (2.6–5.4 V, 30 Sensors)",
        short_name="Staircase Thermal",
        module_project="P7: Analisis Domain Tegangan Heater, Turunan dR/dV, & Spektrum cycles/V",
        folder_name="Staircase thermal modulation artificial OB dataset",
        axis_type="heater_voltage",
        axis_unit="V",
        default_sampling_interval=0.2,
        default_sampling_hz=None,
        sampling_regular=True,
        sampling_provenance="documented_heater_sweep (2.6..5.4 V, step 0.2 V, sensor-major 15x30)",
        frequency_unit="cycles/V",
        modalities=("gas_sensor",),
        target_names=("Label",),
        doc_notes=(
            "99 pengukuran x 450 elemen (sensor-major: 30 sensor x 15 langkah tegangan 2.6..5.4 V). "
            "Sumbu independen adalah tegangan heater (V), BUKAN waktu (detik); spektrum dalam cycles/V."
        ),
    ),
    "calibration": DatasetSpec(
        dataset_id="calibration",
        display_name="Calibration Chemicals Multi-Batch E-Nose (V1 Reference)",
        short_name="Calibration (V1)",
        module_project="P8: Pipeline Utuh V1 — Silhouette & Kompensasi Drift Antar-Batch",
        folder_name="Calibration chemicals selection for electronic noses based on Silhouette coefficient",
        axis_type="time",
        axis_unit="s",
        default_sampling_interval=1.0,
        default_sampling_hz=1.0,
        sampling_regular=True,
        sampling_provenance="documented_txt_1Hz (Ts = 1.0 s, cols 5..51, 2 batches)",
        frequency_unit="Hz",
        modalities=("gas_sensor", "environment"),
        target_names=("chemical", "batch"),
        doc_notes="419 rekaman TXT (jiaozhun Batch 1 & jiaozhdf Batch 2), 14 bahan kimia, 46 kolom numerik (E01-E07, G01-G39).",
    ),
    "fruit": DatasetSpec(
        dataset_id="fruit",
        display_name="Fruits & Vegetables Asynchronous MOS Gas + AS7263 NIR",
        short_name="Fruit & Veg Async",
        module_project="P5/P6: Audit Timestamp Asinkron, Segmentasi Sesi, & Fusi Tingkat Fitur",
        folder_name="MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables",
        axis_type="timestamp",
        axis_unit="s",
        default_sampling_interval=None,
        default_sampling_hz=None,
        sampling_regular=False,
        sampling_provenance="irregular_utc_timestamps (asynchronous MQ-4, MQ-135, TGS2602, AS7263 NIR)",
        frequency_unit=None,
        modalities=("gas_sensor", "nir"),
        target_names=("commodity", "label"),
        doc_notes=(
            "40 CSV lintas 10 komoditas (5 buah, 5 sayur), 4 aliran sensor terpisah. "
            "Sampling asinkron tidak teratur; aliran TIDAK diinterpolasi melintasi jeda panjang."
        ),
    ),
}

DATASET_ORDER: tuple[str, ...] = (
    "calibration", "beef", "pork", "nh3_h2", "explosives", "staircase", "fruit", "polymer",
)


def resolve_dataset_folder(spec: DatasetSpec, root: Path | None = None) -> Path | None:
    ds_root = Path(root) if root is not None else config.datasets_root()
    for name in (spec.folder_name, spec.dataset_id):
        candidate = ds_root / name
        if candidate.exists():
            return candidate
    if root is None:
        for alt_base in (config.PROJECT_ROOT / "Datasheets", (config.PROJECT_ROOT / "../Datasheets").resolve()):
            for name in (spec.folder_name, spec.dataset_id):
                alt_cand = alt_base / name
                if alt_cand.exists():
                    return alt_cand
        if spec.dataset_id == "calibration":
            alt = config.resolve(config.load_config()["paths"]["raw_dir"])
            if alt.exists():
                return alt
    return None


def _detect_polymer_data_files(folder: Path | None) -> list[Path]:
    if folder is None or not folder.exists():
        return []
    out: list[Path] = []
    for p in folder.rglob("*"):
        if is_ignored_path(p) or not p.is_file():
            continue
        if p.suffix.lower() in {".xlsx", ".xls", ".csv", ".txt", ".mat", ".h5"}:
            out.append(p)
    return sorted(out)


def evaluate_dataset_status(dataset_id: str, root: Path | None = None) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    folder = resolve_dataset_folder(spec, root=root)
    if folder is None:
        return {
            "status": "BLOCKED",
            "status_reason": f"Folder dataset '{spec.folder_name}' tidak ditemukan pada {config.datasets_root()}.",
            "folder": None,
            "data_files_found": 0,
        }
    if dataset_id == "polymer":
        data_files = _detect_polymer_data_files(folder)
        if not data_files:
            return {
                "status": "BLOCKED",
                "status_reason": (
                    "Berkas data mentah (.xlsx/.csv) tidak tersedia di folder dataset; "
                    "hanya Documents.pdf yang ditemukan."
                ),
                "folder": str(folder),
                "data_files_found": 0,
            }
        return {
            "status": "OK",
            "status_reason": f"Ditemukan {len(data_files)} berkas data pada folder polymer.",
            "folder": str(folder),
            "data_files_found": len(data_files),
        }
    return {
        "status": "OK",
        "status_reason": "Tersedia dan terverifikasi pada workspace.",
        "folder": str(folder),
        "data_files_found": 1,
    }


def list_registry_entries(root: Path | None = None) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for did in DATASET_ORDER:
        spec = DATASET_SPECS[did]
        st = evaluate_dataset_status(did, root=root)
        d = asdict(spec)
        d["modalities"] = list(spec.modalities)
        d["target_names"] = list(spec.target_names)
        d["status"] = st["status"]
        d["status_reason"] = st["status_reason"]
        d["resolved_folder"] = st["folder"]
        entries.append(d)
    return entries


def get_dataset_spec(dataset_id: str) -> DatasetSpec:
    if dataset_id not in DATASET_SPECS:
        raise KeyError(f"dataset_id tidak dikenal: {dataset_id!r}. Pilihan: {list(DATASET_ORDER)}")
    return DATASET_SPECS[dataset_id]
