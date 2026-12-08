"""Modul validasi matematis, pencegahan data leakage, & kepatuhan batas ilmiah V2 (Part 16, 17, 29, 30)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import classification as CLF
import convolution as CV
import dataset_capabilities as CAP
import digital_filters as DF
import spectral_analysis as SA
from recording_model import LoadResult, RecordingV2


def verify_mathematical_ground_truth() -> dict:
    """Verifikasi numerik sinyal sintetis terhadap rumus teoretis (konvolusi, DFT/Parseval, LP filter)."""
    # 1. Konvolusi manual vs numpy.convolve
    x = np.array([1.0, 2.5, -0.5, 4.0, 3.0, 0.0, -1.0])
    h = np.array([0.2, 0.5, 0.3])
    y_sa = CV.convolve_shift_add(x, h)
    y_nest = CV.convolve_nested(x, h)
    y_np = np.convolve(x, h, mode="full")
    conv_err = float(max(np.max(np.abs(y_sa - y_np)), np.max(np.abs(y_nest - y_np))))

    # 2. DFT manual & Parseval pada kosinus koheren
    N = 128
    fs = 1.0
    n = np.arange(N)
    sig = 2.5 * np.cos(2 * np.pi * (8.0 / N) * n) + 1.0
    X_man = SA.dft_manual(sig)
    X_fft = np.fft.fft(sig)
    dft_err = float(np.max(np.abs(X_man - X_fft)))
    parseval = SA.parseval_check(sig)
    sp = SA.amplitude_spectrum(sig, fs=fs, window="rectangular")
    peak_k = int(np.argmax(sp["amplitude"][1:]) + 1)
    peak_amp_err = float(abs(sp["amplitude"][peak_k] - 2.5))

    # 3. Butterworth low-pass meredam nada frekuensi tinggi secara kuat
    t = np.arange(512) / 10.0  # fs = 10 Hz
    low = np.sin(2 * np.pi * 0.2 * t)
    high = 0.8 * np.sin(2 * np.pi * 3.5 * t)
    y_lp = DF.butterworth(low + high, order=4, cutoff_hz=0.8, fs=10.0, zero_phase=True)
    hf_atten_ratio = float(np.std(y_lp[40:-40] - low[40:-40]) / np.std(high))

    checks = [
        {"name": "Convolution Shift-Add & Nested == numpy.convolve", "value": conv_err, "threshold": 1e-12, "passed": conv_err < 1e-12},
        {"name": "Manual DFT O(N^2) == numpy.fft.fft", "value": dft_err, "threshold": 1e-9, "passed": dft_err < 1e-9},
        {"name": "Parseval Energy Theorem rel_diff", "value": parseval["rel_diff"], "threshold": 1e-12, "passed": parseval["rel_diff"] < 1e-12},
        {"name": "Coherent Sinusoid Amplitude Recovery |A - 2.5|", "value": peak_amp_err, "threshold": 1e-10, "passed": peak_amp_err < 1e-10},
        {"name": "Butterworth LP High-Freq Residual Ratio", "value": hf_atten_ratio, "threshold": 0.05, "passed": hf_atten_ratio < 0.05},
    ]
    return {"all_passed": all(c["passed"] for c in checks), "checks": checks}


def verify_capability_boundaries() -> dict:
    """Pastikan batasan ilmiah/etika V2 aktif pada semua dataset berkarakter khusus."""
    tests = [
        ("explosives", "classification", False),
        ("explosives", "fft_hz", True),
        ("staircase", "fft_hz", False),
        ("staircase", "stft", False),
        ("staircase", "fft_voltage_domain", True),
        ("staircase", "derivative_voltage", True),
        ("nh3_h2", "fft_hz", False),
        ("nh3_h2", "fft_index_domain", True),
        ("nh3_h2", "regression", True),
        ("fruit", "regular_sampling", False),
        ("fruit", "temporal_filtering", False),
        ("fruit", "multimodal_fusion", True),
        ("polymer", "fft_hz", True),
        ("polymer", "classification", False),
    ]
    rows = []
    for did, cap, expected in tests:
        actual, reason = CAP.check_capability(did, cap)
        rows.append({
            "dataset_id": did, "capability": cap,
            "expected": expected, "actual": actual,
            "passed": actual == expected, "reason": reason,
        })
    return {"all_passed": all(r["passed"] for r in rows), "checks": rows}


def check_group_leakage(train_groups: list | np.ndarray, test_groups: list | np.ndarray) -> dict:
    tr_s = set(str(x) for x in train_groups)
    te_s = set(str(x) for x in test_groups)
    overlap = sorted(tr_s & te_s)
    return {
        "n_train_groups": len(tr_s),
        "n_test_groups": len(te_s),
        "overlap_count": len(overlap),
        "overlap_sample": overlap[:10],
        "leakage_free": len(overlap) == 0,
    }


def diagnose_calibration_class_support(eval_dict: dict | None = None) -> dict:
    """Diagnosis resmi untuk V1 UserWarning: 'y_pred contains classes not in y_true'.

    Sumber terverifikasi di classification.py V1:
    Pada eksperimen non-reference (exclude_chem_key), satu kelas bahan kimia referensi
    dihapus dari y_true[nr_mask], sedangkan classifier tetap dilatih dengan ke-14 kelas pada Batch 1
    sehingga y_pred tetap dapat memprediksi ID kelas referensi tsb. Karena sklearn balanced_accuracy_score
    mengharuskan set(y_pred) <= set(y_true), ia memunculkan UserWarning.
    """
    diag = {
        "issue": "UserWarning: y_pred contains classes not in y_true",
        "root_cause": (
            "Model LDA/kNN dilatih atas seluruh 14 kelas pada Batch 1 (source). Ketika subset target_eval "
            "mengecualikan gas referensi (mis. exclude_chem_key pada modul non-reference) atau ketika sebuah "
            "fold uji kehilangan kelas langka, y_pred tetap dapat memprediksi ID kelas yang tidak ada di y_true."
        ),
        "verified_trigger_in_v1": "classification.py :: train_test_batches(..., exclude_chem_key=...) & compute_metrics()",
        "resolution_in_v2": (
            "compute_metrics sekarang mencatat unexpected_predicted_classes secara eksplisit dan menghitung "
            "balanced_accuracy sebagai macro-recall atas true_labels_present (identik secara matematis tanpa warning palsu)."
        ),
    }
    if eval_dict is not None:
        diag["observed_unexpected_classes"] = eval_dict.get("unexpected_predicted_classes", [])
    return diag


def audit_duplicate_leakage(load_res: LoadResult) -> dict:
    """Ringkas grup duplikat pada satu LoadResult sebagai dasar grouping CV."""
    groups: dict[str, list[str]] = {}
    for r in load_res.recordings:
        dg = str(r.quality_flags.get("duplicate_group", ""))
        if dg:
            groups.setdefault(dg, []).append(r.recording_id)
    return {
        "dataset_id": load_res.dataset_id,
        "n_recordings": len(load_res.recordings),
        "n_duplicate_groups": len(groups),
        "duplicate_members_total": sum(len(v) for v in groups.values()),
    }
