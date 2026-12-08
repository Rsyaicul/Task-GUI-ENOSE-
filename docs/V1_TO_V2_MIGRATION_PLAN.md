# V1 to V2 Migration Plan & Architecture Summary

1. **Pemeliharaan Kompatibilitas V1**:
   - Seluruh API V1 (`load_all`, `process_recording`, `run_drift_experiments`, dan 20 action JSON V1 di `backend.py`) tetap aktif.
   - Dataset V1 (`calibration`) dibungkus oleh `python/loaders/calibration_loader.py` menjadi `RecordingV2` tanpa mengubah perilaku modul V1.
2. **Model Data Terpadu (`RecordingV2`)**:
   - Menyatukan matriks `(N, C)` dengan sumbu independen eksplisit (`time`, `timestamp`, `sample_index`, `heater_voltage`) serta `frequency_unit` dinamis (`Hz`, `cycles/sample`, `cycles/V`, atau `None`).
3. **Registri & Mesin Kapabilitas Dinamis**:
   - `python/dataset_registry.py` + `python/dataset_capabilities.py` mengevaluasi 20 kapabilitas per dataset & rekaman agar operasi invalid (filter Hz di NH3-H2/Staircase/Fruit, klasifikasi di Explosives, seluruh operasi di Polymer BLOCKED) diblokir secara konsisten di backend maupun UI.
4. **Backend & Frontend Protocol V2**:
   - `backend_v2.py` menambahkan 20 endpoint V2 (`get_system_status`, `list_datasets`, `list_recordings_v2`, `get_recommended_filters`, `apply_filter_v2`, `compute_spectrum_v2`, `compute_stft_v2`, `run_regression_v2`, `analyze_dataset_specific`, `run_validation_center`, dll.).
   - `rust_gui/` menambahkan global Dataset Selector (8 dataset), `dataset_generation` stale-response guard, halaman baru (`Data Quality & Audit`, `Dataset Special Lab`, `Validation Center`), serta adapter UI universal pada semua tab DSP.
