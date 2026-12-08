# Validation Report — E-NOSE SIGNAL LAB V2.0

## 1. Verifikasi Matematis & Numerik (`results/validation/v2_pipeline_validation.json`)
| Pemeriksaan | Nilai Error Terukur | Ambang Batas | Status |
|---|---|---|---|
| Convolution Shift-Add & Nested vs `numpy.convolve` | `0.0` | `< 1e-12` | PASS |
| Manual DFT $O(N^2)$ vs `numpy.fft.fft` | `4.335e-14` | `< 1e-09` | PASS |
| Teorema Energi Parseval (`rel_diff`) | `2.153e-16` | `< 1e-12` | PASS |
| Pemulihan Amplitudo Kosinus Koheren $\|A - 2.5\|$ | `0.0` | `< 1e-10` | PASS |
| Rasio Sisa Frekuensi Tinggi Butterworth LP ($f_c=0.8$ Hz pada $3.5$ Hz) | `3.107e-05` | `< 0.05` | PASS |

## 2. Verifikasi Batas Kapabilitas & Etika (13/13 Checks PASS)
Seluruh aturan pada `dataset_capabilities.py` lolos uji otomatis:
- `explosives`: `classification = False`, `fft_hz = True` (generic DSP only).
- `staircase`: `fft_hz = False`, `stft = False`, `fft_voltage_domain = True` (`cycles/V`), `derivative_voltage = True`.
- `nh3_h2`: `fft_hz = False`, `fft_index_domain = True` (`cycles/sample`), `regression = True`.
- `fruit`: `regular_sampling = False`, `temporal_filtering = False`, `multimodal_fusion = True`.
- `polymer`: seluruh kapabilitas analisis `False` (`BLOCKED`).

## 3. Hasil Regresi & Klasifikasi Grouped CV Aktual
- **Beef TVC (`GroupKFold(n_splits=6, group=experimental_group_id)`)**: Pearson `r = 0.6975`, `RMSE = 1.1925`, `R² = -0.1243` (baseline permutasi `R² = -1.7419`). *Catatan*: korelasi positif kuat menunjukkan hubungan sinyal dengan TVC, sementara perbedaan offset dasar antar-potongan daging (mis. `Flap_meat` MQ135 mean=8.71 vs `Top_Sirloin` mean=17.70) menurunkan $R^2$ linier lintas-potongan tanpa normalisasi baseline per potongan.
- **NH3-H2 Mixture (`GroupKFold(n_splits=5)`)**: `Gas A`: `R² = 0.6357`, `RMSE = 60.51`, Pearson `r = 0.7989`; `Gas B`: `R² = 0.6921`, `RMSE = 55.90`, Pearson `r = 0.8320`.
- **Pork Adulteration (`S000..S100`, 7 kelas, 420 CSV)**: Grouped CV Time-morph accuracy = `92.38%` (`F1 = 0.9230`), Time+Spectral accuracy = `90.00%` (`F1 = 0.8988`).
- **Staircase OB (`11` kelas, 99 pengukuran)**: Grouped CV dengan fitur `cycles/V` accuracy = `95.96%` (`F1 = 0.9596`).
