"""Model rekaman terpadu V2 (E-NOSE SIGNAL LAB V2.0).

Satu ``RecordingV2`` merepresentasikan satu unit eksperimen dengan matriks nilai N sampel x C kanal dan
sumbu independen eksplisit (waktu / sample_index / heater_voltage). Aliran sensor asinkron TIDAK digabung
menjadi satu grid sampling fiktif: tiap aliran menjadi rekaman terpisah dengan provenance.

Konvensi sumbu:
    axis_type = 'time'           -> axis dalam detik, sampling_frequency_hz hanya jika terverifikasi
    axis_type = 'timestamp'      -> axis = detik sejak awal sesi (timestamp asli, tidak seragam)
    axis_type = 'sample_index'   -> axis = 0..N-1, sampling_frequency_hz = None (frekuensi: cycles/sample)
    axis_type = 'heater_voltage' -> axis dalam volt, sampling_frequency_hz = None (frekuensi: cycles/V)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

AXIS_TYPES = ("time", "timestamp", "sample_index", "heater_voltage")


@dataclass
class RecordingV2:
    dataset_id: str
    recording_id: str
    source_file: str
    source_hash: str
    recording_name: str
    independent_axis: np.ndarray
    axis_type: str
    axis_unit: str
    sampling_interval: float | None            # satuan = axis_unit (detik utk time/timestamp, V utk voltage, 1 utk index)
    sampling_frequency_hz: float | None        # hanya untuk sumbu waktu yang TERVERIFIKASI
    sampling_regular: bool
    sampling_provenance: str
    values: np.ndarray                         # (N, C)
    channel_names: list[str]
    channel_units: list[str]
    channel_types: list[str]                   # 'gas_sensor' | 'environment' | 'nir' | 'optical' | ...
    channel_metadata: dict = field(default_factory=dict)
    class_label: Any = None
    label_mapping_status: str = "unknown"
    continuous_targets: dict = field(default_factory=dict)
    batch: Any = None
    session: Any = None
    repetition: Any = None
    experimental_group_id: str = ""
    sample_id: str = ""
    timestamps: np.ndarray | None = None       # detik epoch (float) bila ada
    quality_flags: dict = field(default_factory=dict)
    validity_mask: np.ndarray | None = None    # (N,) bool; True = valid
    metadata: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[1])

    def channel_index(self, name_or_idx) -> int:
        if isinstance(name_or_idx, (int, np.integer)):
            i = int(name_or_idx)
            if 0 <= i < self.n_channels:
                return i
            raise KeyError(f"indeks kanal {i} di luar 0..{self.n_channels - 1}")
        s = str(name_or_idx)
        if s in self.channel_names:
            return self.channel_names.index(s)
        if s.isdigit():
            return self.channel_index(int(s))
        raise KeyError(f"kanal '{name_or_idx}' tidak ada pada {self.dataset_id}/{self.recording_id}")

    def valid_mask(self) -> np.ndarray:
        if self.validity_mask is None:
            return np.isfinite(self.values).all(axis=1)
        return np.asarray(self.validity_mask, bool) & np.isfinite(self.values).all(axis=1)

    @property
    def frequency_unit(self) -> str | None:
        """Satuan sumbu frekuensi Fourier; None bila FFT tidak bermakna untuk rekaman ini."""
        if self.axis_type == "time" and self.sampling_frequency_hz and self.sampling_regular:
            return "Hz"
        if self.axis_type == "sample_index":
            return "cycles/sample"
        if self.axis_type == "heater_voltage" and self.sampling_regular and self.sampling_interval:
            return "cycles/V"
        return None

    @property
    def spectral_fs(self) -> float | None:
        """Laju cuplik ekuivalen untuk fungsi spektral: 1/dx pada satuan sumbu (Hz, cycles/sample^-1, 1/V)."""
        if self.frequency_unit == "Hz":
            return float(self.sampling_frequency_hz)
        if self.frequency_unit == "cycles/sample":
            return 1.0
        if self.frequency_unit == "cycles/V":
            return float(1.0 / self.sampling_interval)
        return None

    def summary_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id, "recording_id": self.recording_id, "name": self.recording_name,
            "n_samples": self.n_samples, "n_channels": self.n_channels,
            "axis_type": self.axis_type, "axis_unit": self.axis_unit,
            "sampling_interval": self.sampling_interval, "sampling_frequency_hz": self.sampling_frequency_hz,
            "sampling_regular": self.sampling_regular, "sampling_provenance": self.sampling_provenance,
            "frequency_unit": self.frequency_unit,
            "class_label": _jsonable(self.class_label), "label_mapping_status": self.label_mapping_status,
            "batch": _jsonable(self.batch), "session": _jsonable(self.session),
            "repetition": _jsonable(self.repetition), "group": self.experimental_group_id,
            "sample_id": self.sample_id, "source_file": self.source_file,
            "valid": bool(self.quality_flags.get("valid_for_analysis", True)),
            "exclusion_reason": self.quality_flags.get("exclusion_reason", ""),
            "duplicate_group": self.quality_flags.get("duplicate_group", ""),
            "targets": {k: _jsonable(v) for k, v in self.continuous_targets.items()
                        if np.ndim(v) == 0},
        }


def _jsonable(x):
    if x is None:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    return x


def array_fingerprint(a: np.ndarray, decimals: int = 6) -> str:
    """Hash isi numerik (dibulatkan) - untuk deteksi duplikasi isi."""
    arr = np.round(np.asarray(a, float), decimals)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LoadResult:
    dataset_id: str
    recordings: list[RecordingV2]
    source_files: list[str]
    warnings: list[str] = field(default_factory=list)
    doc_info: dict = field(default_factory=dict)
    status: str = "OK"                          # OK | PARTIAL | BLOCKED
    status_reason: str = ""
    fingerprint: str = ""
