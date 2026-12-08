# Landasan Teori (`THEORY.md`)

Dokumen ini merangkum landasan teori Sistem Pengolahan Sinyal (SPS) yang diterapkan pada **E-NOSE SIGNAL LAB**, mengacu pada slide perkuliahan (`SPS_160_Slide_Akademik.pdf`) dan modul lanjutan (`Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf`).

## 1. Electronic Nose & Model Sinyal Sensor
- **Pengertian**: Larik sensor gas non-spesifik dengan selektivitas silang yang menghasilkan pola aktivasi multikanal untuk identifikasi bau/gas (Modul Bab 1.1, hal. cetak 1).
- **Model Matematis** (Modul Bab 1.2 Pers. 1.1, hal. cetak 2):
  $$y[n] = (c * h)[n] + d[n] + v[n] + s[n]$$
  - $c[n]$: profil konsentrasi gas, $h[n]$: respons impuls sensor, $d[n]$: drift lambat, $v[n]$: derau elektronik/kuantisasi, $s[n]$: gangguan impulsif/artefak.
- **Koreksi Baseline** (Modul Pers. 1.2): $y_0 = \frac{1}{N_b}\sum_{n\in\text{base}} y[n]$; $y_{\text{diff}}[n] = y[n] - y_0$; $y_{\text{rel}}[n] = (y[n]-y_0)/y_0$.

## 2. Sampling & Kombinasi Sinyal Dasar
- **Sampling**: $x[n] = x_c(nT_s)$ dengan $f_s = 1/T_s$ dan batas Nyquist $f_s/2$ (Slide 7–13). Pada dataset ini $T_s \approx 1\text{ s}$ ($f_s = 1\text{ Hz}$, Nyquist $0{,}5\text{ Hz}$).
- **Kombinasi Sinyal** (Slide 15–35): penjumlahan $x[n]+z[n]$, pengurangan $x[n]-z[n]$, perkalian pointwise $x[n]z[n]$, kombinasi terbobot $ax[n]+bz[n]$, selisih temporal $x[n]-x[n-1]$, standardisasi z-score, dan korelasi Pearson $r$.

## 3. Konvolusi Diskret
- **Rumus** (Slide 47–54; Modul Pers. 2.1):
  $$y[n] = (x * h)[n] = \sum_{k=0}^{M-1} h[k]\, x[n-k], \quad n = 0,\dots,N+M-2$$
- **Keterbatasan**: mode `same` dengan *zero-padding* menarik ujung sinyal tak-nol menuju nol (efek tepi, Modul 2.1.1).

## 4. Filter Digital
1. **Moving Average (MA)**: $h[k] = 1/M$, respons frekuensi Dirichlet; redaman sidelobe hanya $\approx -13\text{ dB}$ dan melebarkan tepi langkah (Modul 2.2).
2. **Gaussian**: $h[k] \propto e^{-k^2/(2\sigma^2)}$ ($\sum h[k]=1$), tanpa sidelobe tetapi transisi landai.
3. **Median**: non-linear, mengganti sampel dengan median jendela ganjil $k$; menghapus spike impulsif singkat tanpa mengaburkan tepi, namun tidak memulihkan saturasi panjang (Modul 4.6).
4. **Hampel**: non-linear konservatif, mengganti sampel hanya jika $|x[n]-\text{med}_n| > n_\sigma \cdot 1{,}4826 \cdot \text{MAD}_n$ (Modul Pers. 4.9); dapat gagal di dekat langkah besar (Modul Gambar 4.3).
5. **Savitzky–Golay**: regresi polinomial lokal derajat $p$ pada jendela $2m+1$, ekuivalen konvolusi kernel $(A^\top A)^{-1}A^\top$; menjaga tinggi & lebar puncak lebih baik daripada MA (Modul 2.3).
6. **FIR Windowed-Sinc**: $h_d[n] = \frac{2f_c}{f_s}\text{sinc}\!\left(\frac{2f_c}{f_s}(n-\frac{M-1}{2})\right) w[n]$; selalu stabil dan berfasa linear dengan group delay konstan $(M-1)/2$ sampel (Modul 4.2, 4.5).
7. **IIR Butterworth**: $|H_a(j\Omega)|^2 = \frac{1}{1+(\Omega/\Omega_c)^{2N}}$ didiskretkan via transformasi bilinear ber-prewarping $\Omega_c = \frac{2}{T}\tan(\omega_c/2)$ dalam bentuk Second-Order Sections (SOS). `sosfilt` bersifat kausal (menggeser puncak), sedangkan `sosfiltfilt` bersifat *offline zero-phase* (non-kausal, $|H|^2$, Modul 4.3–4.5.1).

## 5. DFT, FFT, Windowing, dan Welch PSD
- **DFT** (Slide 88; Modul Pers. 3.1): $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j2\pi kn/N}$; invers $x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]e^{j2\pi kn/N}$.
- **Resolusi**: $\Delta f = f_s / N$ ditentukan oleh durasi rekaman. *Zero padding* ke $N_{\text{FFT}} > N$ hanya merapatkan jarak bin $\Delta f_{\text{bin}} = f_s/N_{\text{FFT}}$ tanpa menambah informasi fisik (Slide 95, 109; Modul 3.3).
- **Parseval**: $\sum |x[n]|^2 = \frac{1}{N}\sum |X[k]|^2$ (Slide 100).
- **Windowing**: perkalian pointwise $x[n]w[n]$ (Rectangular, Hann, Hamming, Blackman) menekan kebocoran spektral dengan koreksi *coherent gain* $G_c = \frac{1}{N}\sum w[n]$ (Slide 106–108).
- **Welch PSD**: rata-rata periodogram berjendela dari segmen tumpang tindih, satuan $(\text{satuan sinyal})^2/\text{Hz}$ (Modul 3.4 Pers. 3.9).

## 6. PCA, Silhouette Coefficient, dan Kompensasi Drift Antar-Batch
- **PCA**: proyeksi ortogonal ke arah variansi terbesar untuk visualisasi struktur dan pergeseran batch (Modul 5.2).
- **Silhouette Coefficient** (Modul 5.4 Pers. 5.1):
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$
  Dengan kelompok = batch (Batch 1 vs Batch 2), nilai mendekati 1 menandakan pemisahan antar-batch besar (drift besar), sedangkan nilai mendekati 0 menandakan kestabilan antar-batch.
- **Kompensasi Drift**: menggunakan gas referensi dari subset kalibrasi untuk mengestimasi faktor skala rasio $r_j = \mu_{\text{ref,B1},j}/\mu_{\text{ref,B2},j}$, koreksi aditif $\Delta_j = \mu_{\text{ref,B1},j}-\mu_{\text{ref,B2},j}$, atau transformasi affine (Modul 5.4 & Bab 7 P6).
