# Rubric Evidence Matrix — Sistem Pengolahan Sinyal (ITS)

| Kriteria Akademik & Rubrik (Modul Bab 1–7) | Bukti Implementasi V2.0 | Bukti Uji & Output | Status |
|---|---|---|---|
| 1. Representasi & Sampling Multi-Dataset | `recording_model.py`, `loaders/*.py` (8 dataset, 4 tipe sumbu eksplisit) | `tests/test_loaders_v2.py`, `results/audit/data_quality_summary.csv` | PASS |
| 2. Operasi Sinyal & Korelasi Kanal | `signal_operations.py`, `backend_v2.py :: handle_run_signal_operation_v2` | `tests/test_convolution.py`, GUI Tab 4 | PASS |
| 3. Konvolusi Diskret & Penanganan Tepi | `convolution.py` (shift-add, nested vs NumPy/SciPy) | `validation.verify_mathematical_ground_truth()` (err = `0.0`) | PASS |
| 4. Filter Digital (MA, Gaussian, Med, Hampel, SG, FIR/IIR LP/HP/BP, Detrend) + Rekomendasi | `digital_filters.py`, `filter_recommendation.py` | `tests/test_filters.py`, `tests/test_capabilities_and_dsp_v2.py`, `filter_comparison_all_datasets.csv` | PASS |
| 5. DFT, FFT Radix-2, Parseval, PSD, STFT & Domain Tegangan/Indeks | `spectral_analysis.py` (`Hz`, `cycles/sample`, `cycles/V`, penolakan `fruit`) | `tests/test_spectral.py`, `validation.verify_mathematical_ground_truth()` | PASS |
| 6. Ekstraksi Fitur, Regresi & Klasifikasi Tanpa Leakage | `feature_extraction.py`, `regression.py`, `classification.py` | `tests/test_regression_and_leakage_v2.py`, `beef_v2_analysis.json`, `nh3_h2_v2_analysis.json` | PASS |
| 7. Kompensasi Drift & Silhouette (V1 Calibration Reference) | `silhouette_analysis.py`, `drift_compensation.py` | `tests/test_drift.py`, `results/calibration/` | PASS |
| 8. Penjagaan Etika & Kapabilitas Ilmiah | `dataset_capabilities.py` (bloking `explosives` ML, `polymer` missing data, `fruit` FFT) | `tests/test_capabilities_and_dsp_v2.py`, `tests/test_backend_v2.py` | PASS |
| 9. Integrasi Python Backend + Native Rust Desktop GUI | `python/backend.py`, `rust_gui/src/*` (15 halaman, Dataset Selector, Validation Center) | `cargo test`, `cargo clippy`, `cargo build --release`, Win32 live window verified | PASS |
