# V1 Baseline Audit — E-NOSE SIGNAL LAB

Audit kondisi awal V1.0 sebelum upgrade V2.0 (diverifikasi langsung di workspace):

1. **Snapshot Baseline**: Diarsipkan penuh ke `ENose_SPS_V1_Backup_20261130_094131` (134 berkas, 34,5 MB, termasuk `release_exe\enose_signal_lab_v1.exe`).
2. **Suite Uji Baseline**:
   - `pytest` (V1, `tests/` dengan `pytest.ini`): `28 passed` dalam `8.24 s` (`results/validation/v1_baseline_pytest_tests_only.log`).
   - `cargo test --bin enose_signal_lab`: `2 passed` (`results/validation/v1_baseline_cargo_test.log`).
3. **Arsitektur GUI Startup yang Dipertahankan**:
   - V1 sebelumnya mengalami freeze saat startup sebelum `BackendBridge::new_deferred()`, `connect_async()`, `Renderer::Glow`, `persist_window = false`, dan `ViewportCommand::Visible(true)`/`Focus` diterapkan.
   - Seluruh pola inisialisasi non-blocking di `rust_gui/src/main.rs`, `backend_bridge.rs`, dan `app.rs` tetap dipertahankan pada V2.0.
4. **Diagnosis Peringatan V1 (`UserWarning: y_pred contains classes not in y_true`)**:
   - Teridentifikasi pada `python/classification.py` V1 (`train_test_batches(..., exclude_chem_key=...)` + `compute_metrics()`).
   - Penyebab: classifier Batch 1 tetap dilatih pada 14 kelas, lalu pada evaluasi subset `non_reference` (di mana gas referensi dihapus dari `y_true`), model tetap memprediksi label gas referensi tsb sehingga `balanced_accuracy_score` sklearn mengeluarkan `UserWarning`.
   - Perbaikan V2: `compute_metrics()` kini mencatat `unexpected_predicted_classes` secara eksplisit dan menghitung `balanced_accuracy` sebagai macro-recall atas `true_labels_present`.
5. **Koleksi Uji `pytest` Tanpa `pytest.ini`**:
   - Sebelumnya `pytest` berisiko memindai folder luar (`Class_test.py`). `pytest.ini` kini membatasi `testpaths = tests`.
