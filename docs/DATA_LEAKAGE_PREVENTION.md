# Data Leakage Prevention Protocol — E-NOSE SIGNAL LAB V2.0

Setiap pipeline pelatihan dan evaluasi pada V2.0 menerapkan empat pagar anti-leakage terverifikasi:

1. **Grouped Splits Berdasarkan Unit Eksperimen Independen**:
   - `calibration`: `split_target_honest()` memisahkan ulangan kalibrasi target (`target_cal`) vs evaluasi (`target_eval`) dan mengelompokkan seluruh `duplicate_group` pada split yang sama (`classification.py`, `drift_compensation.py`).
   - `beef`: `GroupKFold(n_splits=6, group=experimental_group_id)` — baris deret waktu satu worksheet daging tidak pernah terpecah di train & test sekaligus.
   - `nh3_h2`: `GroupKFold(n_splits=5, group=experimental_group_id)` — seluruh 1501 sampel dari satu blok `Label` berada utuh di train atau test.
   - `pork` & `staircase`: `StratifiedGroupKFold` / `GroupKFold` menjaga masing-masing pengukuran & grup duplikat (`test_drift.py`, `test_regression_and_leakage_v2.py`).
2. **In-Fold Scaling & Estimasi**:
   - `StandardScaler` selalu dibungkus di dalam `sklearn.pipeline.make_pipeline(...)` sehingga `mean` dan `std` hanya dihitung dari fold latih.
3. **Permutation Sanity Check**:
   - `regression.py` otomatis membandingkan skor CV asli terhadap baseline target yang dipermutasikan antargrup (`permutation_baseline`).
4. **Diagnosis Peringatan V1 (`UserWarning: y_pred contains classes not in y_true`)**:
   - Didiagnosis di `validation.diagnose_calibration_class_support()`: pada evaluasi subset `non_reference` (`exclude_chem_key`), model yang dilatih atas 14 kelas dapat memprediksi ID kelas gas referensi yang tidak muncul lagi pada `y_true[nr_mask]`. V2 mencatat `unexpected_predicted_classes` secara eksplisit tanpa menyembunyikan data.
