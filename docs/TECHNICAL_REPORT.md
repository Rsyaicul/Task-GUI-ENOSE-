# Laporan Teknis Akademik (`TECHNICAL_REPORT.md`)

**Judul**: Analisis Pengolahan Sinyal Electronic Nose Menggunakan Konvolusi, Filter Digital, Transformasi Fourier, dan Kompensasi Drift Antar-Batch Berbasis Silhouette Coefficient  
**Mata Kuliah**: Sistem Pengolahan Sinyal (SPS) — Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS  
**Dosen Pengampu**: Ahmad Radhy, S.Si., M.Si.

---

## 1. Pendahuluan
*Electronic nose* (e-nose) mengandalkan larik sensor gas berselektivitas silang untuk mengenali pola senyawa volatil. Namun, respons sensor gas kemoresistif di lapangan menghadapi gangguan derau elektronik, *dropout* impulsif, fenomena *sample-and-hold*, serta pergeseran sensitivitas jangka panjang (*sensor drift*) antar-batch pengukuran yang dipisahkan rentang waktu berbulan-bulan. Proyek **E-NOSE SIGNAL LAB** mengimplementasikan rantai pengolahan sinyal SPS lengkap pada dataset kalibrasi dua batch (Wu dkk., 2023) sekaligus memvalidasi metode kompensasi drift berbasis koefisien Silhouette (Proyek P6 Modul SPS).

## 2. Dasar Teori
Model sinyal sensor mengikuti Persamaan (1.1) Modul SPS: $y[n] = (c * h)[n] + d[n] + v[n] + s[n]$. Pengolahan mencakup koreksi baseline pada fase stabil ($y_0 = \frac{1}{N_b}\sum y[n]$), konvolusi diskret langsung, 8 filter digital (Moving Average, Gaussian, Median, Hampel, Savitzky–Golay, FIR windowed-sinc Hamming, IIR Butterworth kausal `sosfilt` vs offline *zero-phase* `sosfiltfilt`, serta *trimmed mean* sebagai pembanding kode asli), analisis spektral DFT/FFT/Welch PSD, ekstraksi fitur fase paparan, PCA, koefisien Silhouette antar-batch, serta kompensasi drift rasio, aditif, dan affine.

## 3. Deskripsi dan Audit Dataset
Audit terhadap arsip dataset menghasilkan temuan faktual berikut (`results/audit/audit_summary.json`):
- **Jumlah berkas**: **419** berkas `.txt` (seluruhnya UTF-8 dan terbaca tanpa baris rusak; 56 token per baris).
- **Batch**: Batch 1 (`jiaozhun`, 209 berkas, `20211210`–`20220119`) dan Batch 2 (`jiaozhdf`, 210 berkas, `20220414`–`20220506`).
- **Bahan kimia & konsentrasi**: 14 bahan kimia pada konsentrasi nominal 30, 50, dan 100 ppm.
- **Panjang & sampling**: 1.451–1.468 sampel (median **1.454** sampel; total 609.374 baris), interval median $T_s = 1{,}0\text{ s}$ ($f_s = 1{,}0\text{ Hz}$).
- **Kanal**: 46 kolom numerik (`E01–E07` lingkungan, `G01–G39` gas; `E03` bernilai konstan `0.0` pada semua berkas).
- **Gangguan kualitas**:
  - **Saturasi / kode `-5000`**: 4 rekaman memiliki *dropout* singkat (1 sampel di `t=0`, diperbaiki dengan interpolasi), dan 4 rekaman memiliki saturasi berkepanjangan (314–1.204 sampel). Satu rekaman (`20220429-yiquan-100ppm-5`, saturasi 1.204 sampel mulai `t=250`) **dieksklusi** dari pemodelan (`418` valid, `1` dieksklusi), sedangkan 3 lainnya hanya mengalami saturasi di fase pemulihan (`P18`).
  - **Duplikasi identik**: Ditemukan **67 grup duplikasi** dengan hash SHA-256 dan isi numerik identik antar-nama berkas berbeda (mis. `20211210-anqi-100ppm-1` dan `20211210-anqi-100ppm-4`).
  - **Sample-and-hold**: Rata-rata **11,41%** pasangan sampel berurutan pada kanal gas bernilai identik.

## 4. Metodologi
1. **Segmentasi Fase**: Menggunakan kode keadaan `P13` (persiapan 0–120 s), `P14` (baseline 121–180 s), `P15` (paparan ~181–547 s), `P18` (pemulihan).
2. **Rantai Filter & Ekstraksi Fitur**: 5 fitur inti per kanal gas (`mean_response`, `max_response`, `min_response`, `auc`, `max_slope`) menghasilkan 195 fitur per rekaman.
3. **Protokol Kalibrasi Jujur (P5)**: Batch 2 dipisah terlebih dahulu menjadi `target_cal` (ulangan `{1, 2}` beserta grup duplikatnya, $n = 84$) dan `target_eval` ($n = 125$ *held-out*). Pemilihan gas referensi dan estimasi parameter kompensasi hanya menggunakan `Source (Batch 1, n=209) + Target Cal (n=84)`.
4. **Anti-Leakage CV**: *Within-batch CV* menggunakan `StratifiedGroupKFold` berdasarkan `duplicate_group` agar salinan identik tidak pernah masuk *train* dan *test* bersamaan.

## 5. Implementasi Perangkat Lunak
Seluruh komputasi DSP dan analisis data berada di modul Python (`python/`), terintegrasi melalui protokol JSON *stdin/stdout* persisten (`python/backend.py --worker`) dengan antarmuka desktop Rust (`rust_gui/`, menggunakan `eframe`/`egui`/`egui_plot` karena Qt 6 `qmake` tidak terpasang pada sistem Windows).

## 6. Hasil dan Pembahasan
### 6.1 Benchmark Filter Sintetis (`results/metrics/synthetic_filter_benchmark.csv`)
Pada sinyal sintetis dengan *ground truth* eksponensial + derau Gaussian ($\sigma = 2{,}0$) + 4 spike besar:
- **Median (w=5)** menghasilkan RMSE terendah (**1,13**) dan MAE posisi spike **1,92**.
- **Hampel (w=11, 3σ)** menghasilkan MAE posisi spike terbaik (**0,91**) dengan RMSE **1,89**.
- Filter linear murni (MA, Gaussian, SavGol, Butterworth) menyebarkan energi spike sehingga MAE pada posisi spike tetap tinggi (**8,67–12,54**). Hal ini mengonfirmasi perlunya kombinasi filter non-linear (median) sebelum penghalusan linear (Savitzky–Golay).

### 6.2 Analisis Silhouette & Kompensasi Drift (`results/drift/drift_summary.json`)
Dari subset kalibrasi `(Source + Target Cal)`:
- Gas referensi **silhouette terendah** (paling stabil): **Ethanol (`yichun`)**, $s = 0{,}1733$.
- Gas referensi **silhouette tertinggi** (drift terbesar): **Tetrachloroethylene (`silvyixi`)**, $s = 0{,}4945$.

Pada subset evaluasi *held-out* (`target_eval`, $n=125$), kompensasi rasio berbasis Ethanol mengubah rata-rata silhouette antar-batch dari **0,3650** menjadi **0,3590**, dan jarak centroid global dari **40,70** menjadi **44,25** (meningkat sedikit pada beberapa gas karena faktor rasio skalar dari satu gas tidak dapat menyelaraskan arah drift yang berbeda antar-senyawa).

### 6.3 Klasifikasi Lintas-Batch (`results/classification/classification_summary.csv`)

| Model | Skenario Eksperimen | N Eval | Accuracy | Balanced Acc | Macro F1 | Non-Ref Acc |
|---|---|---|---|---|---|---|
| **LDA** | Within-Batch 1 (Grouped CV) | 209 | **96,2%** | 96,2% | 96,2% | — |
| **LDA** | Within-Batch 2 (Grouped CV) | 209 | **89,5%** | 89,5% | 89,5% | — |
| **LDA** | Train B1 -> Test B2 (Raw, no comp) | 125 | **21,6%** | 21,4% | 12,5% | — |
| **LDA** | Train B1 -> Test B2 (Filtered, no comp) | 125 | **17,6%** | 17,5% | 10,8% | — |
| **LDA** | Train B1 -> Test B2 (Ratio, Low-Sil Ethanol) | 125 | **9,6%** | 9,5% | 2,9% | 10,3% |
| **LDA** | Train B1 -> Test B2 (Ratio, High-Sil Tetrachloroethylene) | 125 | **6,4%** | 6,3% | 6,1% | 6,9% |
| **LDA** | Train B1 -> Test B2 (Additive, Low-Sil Ethanol) | 125 | **21,6%** | 21,4% | 17,1% | 15,5% |
| **LDA** | Train B1 -> Test B2 (Affine, Low-Sil Ethanol) | 125 | **27,2%** | 27,0% | 21,3% | 21,6% |
| **k-NN (k=5)** | Within-Batch 1 (Grouped CV) | 209 | **85,6%** | 85,7% | 86,2% | — |
| **k-NN (k=5)** | Within-Batch 2 (Grouped CV) | 209 | **92,8%** | 92,8% | 92,8% | — |
| **k-NN (k=5)** | Train B1 -> Test B2 (Filtered, no comp) | 125 | **35,2%** | 35,4% | 35,5% | — |
| **k-NN (k=5)** | Train B1 -> Test B2 (**Ratio, Low-Sil Ethanol**) | 125 | **44,8%** | 44,4% | 40,9% | 40,5% |
| **k-NN (k=5)** | Train B1 -> Test B2 (Ratio, High-Sil Tetrachloroethylene) | 125 | **38,4%** | 38,6% | 35,8% | 40,5% |

**Temuan Penting**:
1. Penurunan tajam dari akurasi *within-batch* (**96,2%** LDA / **85,6%** k-NN) ke *cross-batch* tanpa kompensasi (**17,6%** LDA / **35,2%** k-NN) membuktikan efek drift antar-batch yang nyata.
2. Pada **k-NN**, kompensasi rasio memakai gas referensi bersilhouette rendah (**Ethanol**) meningkatkan akurasi lintas-batch dari **35,2% menjadi 44,8%**, mengungguli gas bersilhouette tinggi (**Tetrachloroethylene**, 38,4%).
3. Pada **LDA**, kompensasi rasio justru menurunkan akurasi (`17,6% -> 9,6%`) karena rasio skalar mengubah struktur kovarians fitur berata-rata kecil, sedangkan kompensasi **affine** menaikkan akurasi LDA menjadi **27,2%**.

## 7. Validasi
Seluruh 28 unit & integration test Python (`pytest`) lulus (`tests/`), memvalidasi konvolusi, filter, DFT/FFT/Parseval/Welch terhadap NumPy/SciPy, Silhouette manual terhadap `scikit-learn`, pencegahan *data leakage*, serta protokol JSON backend.

## 8. Kesimpulan
Proyek **E-NOSE SIGNAL LAB** berhasil mengintegrasikan backend DSP Python dan GUI native Rust untuk menganalisis 419 rekaman e-nose secara reproduksibel dan jujur. Audit data mengungkap 67 grup duplikasi SHA-256 dan 1 rekaman saturasi panjang yang harus ditangani sebelum pemodelan. Pada protokol evaluasi bebas *leakage*, gas referensi bersilhouette rendah (`Ethanol`) lebih efektif sebagai acuan kompensasi drift dibandingkan gas bersilhouette tinggi (`Tetrachloroethylene`).

## 9. Daftar Pustaka
1. Ahmad Radhy, *Modul Ajar Lanjutan Sistem Pengolahan Sinyal: Pengolahan Sinyal Electronic Nose*, Departemen Teknik Instrumentasi ITS, November 2026.
2. Ahmad Radhy, *Slide Kuliah Sistem Pengolahan Sinyal (160 Slide)*, Departemen Teknik Instrumentasi ITS.
3. Wu, Z., Tian, F., Covington, J. A., Li, H., & Deng, S. (2023). *Chemical selection for the calibration of general-purpose electronic noses based on silhouette coefficients*. IEEE Transactions on Instrumentation and Measurement, 72.
