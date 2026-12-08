"""Mesin kapabilitas dinamis E-NOSE SIGNAL LAB V2.0.

Setiap operasi DSP, spektral, fitur, ML, maupun fusi multimodal harus mematuhi matriks
kapabilitas ini pada level dataset dan level rekaman agar GUI maupun backend tidak pernah
menjalankan transformasi yang tidak valid secara ilmiah atau etis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from dataset_registry import DATASET_SPECS, evaluate_dataset_status, get_dataset_spec
from recording_model import RecordingV2

CAPABILITY_KEYS: tuple[str, ...] = (
    "signal_operations",
    "convolution",
    "index_domain_filtering",
    "temporal_filtering",
    "regular_sampling",
    "fft_index_domain",
    "fft_hz",
    "fft_voltage_domain",
    "welch_psd",
    "stft",
    "derivative_time",
    "derivative_voltage",
    "baseline_correction",
    "cycle_detection",
    "feature_extraction",
    "pca",
    "classification",
    "regression",
    "batch_drift",
    "multimodal_fusion",
)


def _cap(supported: bool, reason: str, prerequisites: list[str] | None = None,
         available_parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "supported": bool(supported),
        "reason": reason,
        "prerequisites": list(prerequisites or []),
        "available_parameters": dict(available_parameters or {}),
    }


def _evaluate_common(
    dataset_id: str,
    axis_type: str,
    axis_unit: str,
    sampling_regular: bool,
    sampling_interval: float | None,
    sampling_hz: float | None,
    frequency_unit: str | None,
    status: str,
    status_reason: str,
    restriction_mode: str,
) -> dict[str, Any]:
    if status == "BLOCKED" or restriction_mode == "blocked_missing_data":
        caps = {
            k: _cap(False, f"Dataset '{dataset_id}' berstatus BLOCKED: {status_reason}", ["raw_data_file"])
            for k in CAPABILITY_KEYS
        }
        return {
            "dataset_id": dataset_id,
            "status": status,
            "status_reason": status_reason,
            "restriction_mode": restriction_mode,
            "axis_type": axis_type,
            "axis_unit": axis_unit,
            "frequency_unit": None,
            "capabilities": caps,
        }

    is_time_reg = (axis_type == "time" and sampling_regular and sampling_hz is not None and sampling_hz > 0)
    is_volt_reg = (axis_type == "heater_voltage" and sampling_regular and sampling_interval is not None and sampling_interval > 0)
    is_index = (axis_type == "sample_index")
    is_timestamp = (axis_type == "timestamp")

    caps: dict[str, dict[str, Any]] = {}

    # 1-3: operasi sinyal, konvolusi diskret, filter domain indeks
    caps["signal_operations"] = _cap(
        True, "Operasi vektor diskret (tambah/kurang/kali/normalisasi/korelasi) valid untuk semua matriks N x C.",
        available_parameters={"operations": ["add", "subtract", "multiply", "weighted", "difference", "standardize", "minmax", "pearson"]},
    )
    caps["convolution"] = _cap(
        True, "Konvolusi diskret y[n] = sum x[k]h[n-k] selalu terdefinisi dalam domain indeks sampel.",
        available_parameters={"kernels": ["moving_average", "gaussian", "savgol", "first_derivative"]},
    )
    caps["index_domain_filtering"] = _cap(
        True,
        ("Filter domain indeks (MA, Median, Hampel, SavGol, FIR/Butterworth terkalibrasi sampel) tersedia."
         + (" CATATAN: sumbu asli asinkron; gunakan hati-hati pada rentang terurut." if is_timestamp else "")),
        available_parameters={"filters": ["moving_average", "gaussian", "median", "hampel", "savgol"]},
    )

    # 4-5: sampling reguler & temporal filtering
    if is_time_reg:
        caps["regular_sampling"] = _cap(
            True, f"Sampling waktu reguler terverifikasi (Ts = {sampling_interval:.4g} s, fs = {sampling_hz:.6g} Hz).",
            available_parameters={"fs_hz": sampling_hz, "ts_s": sampling_interval},
        )
        caps["temporal_filtering"] = _cap(
            True, f"Filter frekuensi terkalibrasi Hz (FIR & Butterworth LP/HP/BP) valid di bawah Nyquist ({0.5 * sampling_hz:.6g} Hz).",
            ["regular_sampling"],
            {"fs_hz": sampling_hz, "nyquist_hz": 0.5 * sampling_hz, "types": ["fir_lowpass", "fir_highpass", "fir_bandpass", "butter_lowpass", "butter_highpass", "butter_bandpass", "detrend"]},
        )
    elif is_volt_reg:
        caps["regular_sampling"] = _cap(
            True, f"Sampling modulasi tegangan reguler terverifikasi (dV = {sampling_interval:.4g} V).",
            available_parameters={"dv": sampling_interval, "unit": "V"},
        )
        caps["temporal_filtering"] = _cap(
            False, "Sumbu independen adalah tegangan heater (V), bukan waktu (detik); filter berkalibrasi Hz dinonaktifkan.",
            ["verified_time_axis"],
        )
    elif is_index:
        caps["regular_sampling"] = _cap(
            True, "Urutan indeks sampel seragam (step = 1 sample), tanpa laju cuplik waktu Hz terverifikasi.",
            available_parameters={"step": 1, "unit": "sample"},
        )
        caps["temporal_filtering"] = _cap(
            False, "Laju cuplik waktu (Hz) tidak terdokumentasi pada NH3-H2; filter terkalibrasi Hz dinonaktifkan.",
            ["verified_sampling_hz"],
        )
    else:
        caps["regular_sampling"] = _cap(
            False, "Timestamp asinkron dan interval waktu tidak seragam (ada jeda antarsesi).",
            ["uniform_timestamps"],
        )
        caps["temporal_filtering"] = _cap(
            False, "Filter frekuensi Hz global dinonaktifkan karena sampling tidak reguler.",
            ["uniform_timestamps"],
        )

    # 6-10: Spektral
    if is_index:
        caps["fft_index_domain"] = _cap(
            True, "FFT & DFT dalam satuan cycles/sample valid pada grid indeks seragam.",
            available_parameters={"frequency_unit": "cycles/sample", "nyquist": 0.5},
        )
    else:
        caps["fft_index_domain"] = _cap(
            is_time_reg,
            "FFT terindeks tersedia pada domain sampel." if is_time_reg else "Gunakan satuan domain asli (cycles/V) atau nonaktif untuk timestamp tidak seragam.",
            available_parameters={"frequency_unit": "cycles/sample"} if is_time_reg else {},
        )

    caps["fft_hz"] = _cap(
        is_time_reg,
        f"Spektrum DFT/FFT dalam Hz aktif (fs = {sampling_hz:.6g} Hz)." if is_time_reg else "Spektrum dalam Hz dinonaktifkan karena tidak ada sumbu waktu reguler ber-Hz.",
        ["verified_time_axis", "regular_sampling"],
        {"fs_hz": sampling_hz, "frequency_unit": "Hz"} if is_time_reg else {},
    )
    caps["fft_voltage_domain"] = _cap(
        is_volt_reg,
        f"FFT terhadap tegangan heater dalam satuan cycles/V aktif (dV = {sampling_interval:.4g} V)." if is_volt_reg else "Hanya aktif untuk sumbu tegangan heater yang seragam.",
        ["heater_voltage_axis"],
        {"dv": sampling_interval, "frequency_unit": "cycles/V"} if is_volt_reg else {},
    )
    if is_time_reg or is_index or is_volt_reg:
        psd_unit = frequency_unit or ("Hz" if is_time_reg else ("cycles/V" if is_volt_reg else "cycles/sample"))
        caps["welch_psd"] = _cap(
            True, f"Welch PSD valid pada grid seragam (satuan frekuensi: {psd_unit}).",
            available_parameters={"frequency_unit": psd_unit},
        )
    else:
        caps["welch_psd"] = _cap(
            False, "Welch PSD dinonaktifkan pada rekaman dengan timestamp tidak seragam.",
            ["regular_sampling"],
        )

    caps["stft"] = _cap(
        is_time_reg,
        f"STFT time-frequency aktif (fs = {sampling_hz:.6g} Hz)." if is_time_reg else "STFT waktu-frekuensi dinonaktifkan untuk sumbu non-waktu atau timestamp tidak seragam.",
        ["verified_time_axis", "regular_sampling"],
        {"fs_hz": sampling_hz} if is_time_reg else {},
    )

    # 11-12: turunan
    caps["derivative_time"] = _cap(
        is_time_reg,
        f"Turunan laju waktu dR/dt dan d^2R/dt^2 valid (dt = {sampling_interval:.4g} s)." if is_time_reg else "Turunan terhadap waktu (detik) dinonaktifkan karena sumbu bukan waktu reguler.",
        ["verified_time_axis"],
    )
    caps["derivative_voltage"] = _cap(
        is_volt_reg,
        f"Turunan terhadap tegangan heater dR/dV dan d^2R/dV^2 valid (dV = {sampling_interval:.4g} V)." if is_volt_reg else "Hanya aktif untuk sumbu tegangan heater (staircase).",
        ["heater_voltage_axis"],
    )

    # 13-16: baseline, siklus, fitur, PCA
    caps["baseline_correction"] = _cap(
        True,
        ("Koreksi baseline diferensial/relatif/zscore tersedia."
         + (" Gunakan segmen baseline terkalibrasi pada calibration." if dataset_id == "calibration" else "")),
        available_parameters={"methods": ["none", "difference", "relative", "zscore"]},
    )
    caps["cycle_detection"] = _cap(
        dataset_id == "calibration",
        ("Deteksi siklus persiapan -> baseline -> paparan gas -> pemulihan aktif untuk Calibration."
         if dataset_id == "calibration" else f"Struktur fase standar [2,1,6,0,15] menit hanya terverifikasi untuk Calibration, bukan {dataset_id}."),
    )
    caps["feature_extraction"] = _cap(
        True, "Ekstraksi fitur statistik & morfologi sinyal (dan spektral bila domain frekuensi aktif) tersedia.",
    )
    caps["pca"] = _cap(
        True, "PCA eksploratif tak-terawasi (fit pada split latih atau eksploratif tanpa leakage) tersedia.",
    )

    # 17-20: ML, regresi, drift, multimodal
    if dataset_id == "explosives" or restriction_mode == "generic_dsp_only":
        caps["classification"] = _cap(
            False,
            "DIBATASI (Kebijakan Akademik): Klasifikasi bahan peledak, optimasi deteksi, dan sistem peringatan dini dinonaktifkan.",
            ["non_restricted_dataset"],
        )
        caps["regression"] = _cap(False, "Tidak ada target regresi; mode dibatasi pada DSP generik.")
        caps["batch_drift"] = _cap(False, "Tidak ada struktur multi-batch.")
        caps["multimodal_fusion"] = _cap(False, "Bukan dataset aliran asinkron multimodal.")
    else:
        has_cls = dataset_id in {"calibration", "beef", "pork", "nh3_h2", "staircase", "fruit"}
        cls_note = {
            "calibration": "Klasifikasi 14 bahan kimia (mengikuti protokol honest batch-drift P5).",
            "beef": "Klasifikasi tingkat kesegaran Label 1..4 dengan validasi berdasar grup/worksheet.",
            "pork": "Klasifikasi kode komposisi S000..S100 (CATATAN: pemetaan semantik daging sapi/babi tidak pasti).",
            "nh3_h2": "Klasifikasi ID blok Label 1..35 menggunakan grouped CV antarsubblok (peringatan: Label menandai kondisi eksperimen).",
            "staircase": "Klasifikasi kelas OB 1..11 (9 ulangan per kelas) memakai Stratified/Group K-Fold tanpa leakage.",
            "fruit": "Klasifikasi komoditas/kualitas hanya pada sampel terverifikasi tanpa interpolasi lintas sesi.",
            "polymer": "Nonaktif: sheet 'Raw Data' di .xlsx tidak memuat kolom label analit maupun konsentrasi.",
        }.get(dataset_id, "Tidak tersedia.")
        caps["classification"] = _cap(has_cls, cls_note)

        has_reg = dataset_id in {"beef", "nh3_h2"}
        reg_note = {
            "beef": "Regresi Total Viable Count (TVC) dengan GroupKFold per worksheet daging.",
            "nh3_h2": "Regresi konsentrasi Gas A & Gas B (GroupKFold per Label blok; satuan konsentrasi tidak terdokumentasi).",
        }.get(dataset_id, f"Tidak ada target kontinu numerik terverifikasi untuk {dataset_id}.")
        caps["regression"] = _cap(has_reg, reg_note)

        caps["batch_drift"] = _cap(
            dataset_id == "calibration",
            ("Kompensasi drift antar-batch berbasis Silhouette (Batch 1 jiaozhun -> Batch 2 jiaozhdf) aktif."
             if dataset_id == "calibration" else f"Kompensasi drift antar-batch terverifikasi hanya untuk dataset calibration (bukan {dataset_id})."),
        )
        caps["multimodal_fusion"] = _cap(
            dataset_id == "fruit",
            ("Fusi level fitur/sampel diizinkan hanya setelah verifikasi kecocokan sample_id & label antara MOS Gas dan AS7263 NIR (interpolasi garis waktu dilarang)."
             if dataset_id == "fruit" else f"Fusi asinkron lintas modalitas hanya relevan untuk dataset fruit."),
        )

    return {
        "dataset_id": dataset_id,
        "status": status,
        "status_reason": status_reason,
        "restriction_mode": restriction_mode,
        "axis_type": axis_type,
        "axis_unit": axis_unit,
        "frequency_unit": frequency_unit,
        "capabilities": caps,
    }


def get_dataset_capabilities(dataset_id: str, root: Path | None = None) -> dict[str, Any]:
    spec = get_dataset_spec(dataset_id)
    st = evaluate_dataset_status(dataset_id, root=root)
    return _evaluate_common(
        dataset_id=dataset_id,
        axis_type=spec.axis_type,
        axis_unit=spec.axis_unit,
        sampling_regular=spec.sampling_regular,
        sampling_interval=spec.default_sampling_interval,
        sampling_hz=spec.default_sampling_hz,
        frequency_unit=spec.frequency_unit,
        status=st["status"],
        status_reason=st["status_reason"],
        restriction_mode=spec.restriction_mode,
    )


def get_recording_capabilities(rec: RecordingV2) -> dict[str, Any]:
    spec = DATASET_SPECS.get(rec.dataset_id)
    restriction_mode = spec.restriction_mode if spec else "standard"
    return _evaluate_common(
        dataset_id=rec.dataset_id,
        axis_type=rec.axis_type,
        axis_unit=rec.axis_unit,
        sampling_regular=rec.sampling_regular,
        sampling_interval=rec.sampling_interval,
        sampling_hz=rec.sampling_frequency_hz,
        frequency_unit=rec.frequency_unit,
        status="OK" if rec.quality_flags.get("valid_for_analysis", True) else "PARTIAL",
        status_reason=rec.quality_flags.get("exclusion_reason", "OK"),
        restriction_mode=restriction_mode,
    )


def check_capability(target: str | RecordingV2, capability_name: str, root: Path | None = None) -> tuple[bool, str]:
    if capability_name not in CAPABILITY_KEYS:
        return False, f"Kapabilitas '{capability_name}' tidak dikenal."
    info = get_recording_capabilities(target) if isinstance(target, RecordingV2) else get_dataset_capabilities(str(target), root=root)
    c = info["capabilities"][capability_name]
    return bool(c["supported"]), str(c["reason"])
