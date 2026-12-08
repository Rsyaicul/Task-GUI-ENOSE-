# Pemetaan Referensi Akademik (`REFERENCE_MAPPING.md`)

Dokumen ini memetakan setiap metode dan komponen pada **E-NOSE SIGNAL LAB** terhadap materi perkuliahan Sistem Pengolahan Sinyal (SPS) oleh **Ahmad Radhy, S.Si., M.Si.** (Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS):
1. **Slide Kuliah**: `SPS_160_Slide_Akademik.pdf` (160 slide).
2. **Modul Lanjutan**: `Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf` (47 halaman PDF; halaman cetak i–x, 1–37).

> Seluruh nomor slide, bab, halaman cetak, dan persamaan di bawah diverifikasi langsung dari kedua dokumen sumber.

| Komponen / Metode | File Implementasi | Referensi Slide (`SPS_160_Slide_Akademik.pdf`) | Referensi Modul (`Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf`) |
|---|---|---|---|
| Representasi diskret & sampling $T_s, f_s$ | `data_loader.py`, `preprocessing.py` | Slide 6–9, 13–14 | Bab 0 (hal. cetak iv), Bab 1.3–1.4 (hal. cetak 2–3) |
| Model sinyal $y[n] = (c * h)[n] + d[n] + v[n] + s[n]$ | `preprocessing.py` | Slide 3 (peta materi) | Bab 1.2 Persamaan (1.1), hal. cetak 2 |
| Koreksi baseline ($y_0$, difference, relative, z-score) | `preprocessing.py` | Slide 26–27, 32 | Bab 1.2 Persamaan (1.2), hal. cetak 2 |
| Penjumlahan, pengurangan, perkalian pointwise, selisih temporal, Pearson $r$ | `signal_operations.py` | Slide 15–35, 42–43 | — (materi dasar SPS) |
| Konvolusi diskret langsung (shift-and-add & nested loop), mode `full/same/valid` | `convolution.py` | Slide 45–61, 73–75 | Bab 2.1 Algoritma 1, Persamaan (2.1), Kode 2.1, hal. cetak 6–7 |
| Efek tepi (zero, reflect, odd symmetric padding) | `convolution.py` | Slide 61, 71 | Bab 2.1.1, hal. cetak 7 |
| Konvolusi via FFT ($L \ge N + M - 1$) | `convolution.py` | Slide 78, 104–105 | Bab 2 Latihan 2, hal. cetak 10 |
| Kernel Moving Average $h[k]=1/M$ & Gaussian | `convolution.py`, `digital_filters.py` | Slide 62–65, 68–70 | Bab 2.2 Persamaan (2.2), hal. cetak 7–8 |
| Filter & turunan Savitzky–Golay $(A^\top A)^{-1}A^\top$ | `convolution.py`, `digital_filters.py` | — | Bab 2.3–2.4 Persamaan (2.3)–(2.4), hal. cetak 8–9 |
| Filter Median & Hampel ($1{,}4826 \cdot \mathrm{MAD}$) | `digital_filters.py` | — | Bab 4.6 Persamaan (4.9), Gambar 4.3, Tabel 4.1, hal. cetak 19–21 |
| Filter FIR metode jendela (Hamming windowed sinc) | `digital_filters.py` | Slide 62, 77 | Bab 4.2 Persamaan (4.2), hal. cetak 16–17 |
| Filter IIR Butterworth (bilinear + SOS + `sosfilt`/`sosfiltfilt`) | `digital_filters.py` | — | Bab 4.3–4.5.1 Persamaan (4.3)–(4.8), hal. cetak 17–19 |
| DFT manual $O(N^2)$ & IDFT rekonstruksi | `spectral_analysis.py` | Slide 85–91, 113 | Bab 3.1 Persamaan (3.1), hal. cetak 11 |
| FFT radix-2 Cooley–Tukey | `spectral_analysis.py` | Slide 117–118 | Bab 3.2 Algoritma 2, Persamaan (3.3)–(3.4), hal. cetak 11–12 |
| Resolusi $\Delta f = f_s/N$ vs zero padding $\Delta f_{\text{bin}} = f_s/N_{\text{FFT}}$ | `spectral_analysis.py` | Slide 94–95, 109 | Bab 3.1 Persamaan (3.2) & Bab 3.3, hal. cetak 11, 13 |
| Spektrum amplitudo satu sisi & Teorema Parseval | `spectral_analysis.py` | Slide 97–100, 114 | Bab 3.3, hal. cetak 13 |
| Windowing (Rectangular, Hann, Hamming, Blackman) & Coherent Gain | `spectral_analysis.py` | Slide 40, 103, 106–108 | Bab 3.3 Persamaan (3.6)–(3.8), Gambar 3.1, hal. cetak 13 |
| Periodogram & Welch PSD | `spectral_analysis.py` | Slide 111–112 | Bab 3.4 Persamaan (3.9), Gambar 3.2, hal. cetak 13–14 |
| Analisis Sample-and-Hold | `spectral_analysis.py`, `data_audit.py` | — | Bab 1.4 butir 4 (hal. cetak 3) & Bab 3.4 Temuan (hal. cetak 14) |
| Ekstraksi fitur domain waktu & deskriptor Fourier | `feature_extraction.py` | Slide 11 | Bab 3.6 (hal. cetak 15) & Bab 5.1 (hal. cetak 22) |
| PCA, k-NN ($k=5$), LDA & validasi anti-leakage | `pca_analysis.py`, `classification.py` | — | Bab 5.2–5.3 Tabel 5.1, hal. cetak 22–23 |
| Koefisien Silhouette antar-batch | `silhouette_analysis.py` | — | Bab 5.4 Persamaan (5.1), Gambar 5.3, hal. cetak 24–25 |
| Kompensasi drift antar-batch (Proyek P6) | `drift_compensation.py` | — | Bab 5.4 Latihan 2 (hal. cetak 25) & Bab 7.1 P6 (hal. cetak 32) |
| Arsitektur Perangkat Lunak (Penyesuaian: Python Backend + Rust `eframe`/`egui` GUI) | `backend.py`, `rust_gui/` | Slide 146, 152–153 | Bab 6 (hal. cetak 26–31) — *disesuaikan sesuai instruksi dosen* |
| Rubrik Proyek & Validasi | `tests/`, `VALIDATION_REPORT.md` | Slide 152–154 | Bab 7.2–7.3 Tabel 7.1, hal. cetak 32–33 |
