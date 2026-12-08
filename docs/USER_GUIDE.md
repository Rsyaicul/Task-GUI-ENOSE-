# Panduan Pengguna E-NOSE SIGNAL LAB (`USER_GUIDE.md`)

## 1. Mempersiapkan Lingkungan
Jalankan di PowerShell dari folder `ENose_SPS_Project`:
```powershell
.\scripts\setup.ps1
```

## 2. Menjalankan Pipeline Analisis Offline & Membuat Seluruh Grafik
```powershell
.\scripts\run_analysis.ps1
```
Hasil akan tersimpan di `results/` (`audit/`, `features/`, `silhouette/`, `drift/`, `classification/`, `figures/`).

## 3. Menjalankan Aplikasi Desktop Rust GUI
```powershell
.\scripts\run_gui.ps1
```
Atau build executable terlebih dahulu:
```powershell
.\scripts\build_gui.ps1
```

## 4. Navigasi 12 Halaman GUI
1. **Overview Dashboard**: Ringkasan audit 419 berkas, jumlah valid/eksklusi, grup duplikasi, dan status koneksi Python backend.
2. **Dataset Explorer**: Filter Batch/Kimia/Konsentrasi, pilih rekaman & multikanal, lihat batas fase `P13/P14/P15/P18` pada grafik interaktif (scroll untuk zoom, drag untuk pan, double-click untuk reset view).
3. **Signal Operations**: Pilih Kanal A & B, operasi (`addition`, `subtraction`, `multiplication`, `weighted`, `temporal_difference`), bobot $a, b$, serta standardisasi z-score.
4. **Convolution Lab**: Pilih kernel (`moving_average`, `gaussian`, `savgol_smooth`, `first_derivative`, `savgol_deriv`, `fir_lowpass`), mode (`full/same/valid`), boundary (`zero/reflect/edge/odd`), serta mode uji sintetis.
5. **Digital Filter Lab**: Uji 8 filter digital, amati kurva raw vs filtered, residual, respons frekuensi (khusus filter linear), serta tombol **Compare All Filters**.
6. **Frequency Analysis**: Hitung spektrum amplitudo FFT dan Welch PSD dengan pilihan window, segmen (`all/baseline/exposure`), zero padding, dan skala logaritmik.
7. **Feature Analysis**: Ekstrak fitur domain waktu/frekuensi, tampilkan sinyal terkoreksi baseline, dan ekspor ke CSV.
8. **PCA Visualization**: Bandingkan sebaran Batch 1 (lingkaran) vs Batch 2 (segitiga) untuk mode `raw`, `filtered`, dan `compensated`, lengkap dengan Scree Plot.
9. **Silhouette Analysis**: Lihat peringkat Silhouette antar-batch per bahan kimia untuk mengidentifikasi gas stabil vs gas terdampak drift.
10. **Drift Compensation**: Pilih gas referensi (mis. `Ethanol` vs `Tetrachloroethylene`) dan metode (`ratio`, `additive`, `affine`), lalu amati perubahan PCA, silhouette, centroid distance, dan status per fitur.
11. **Classification & Validation**: Jalankan evaluasi jujur `LDA` atau `k-NN` untuk skenario within-batch CV dan cross-batch (sebelum/sesudah kompensasi), lengkap dengan confusion matrix.
12. **Export & Project Info**: Ekspor CSV, JSON, PNG (300 DPI background putih), SVG, atau buka folder `results/`.
