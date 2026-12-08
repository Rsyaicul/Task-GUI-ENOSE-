# Dokumentasi Algoritma (`ALGORITHMS.md`)

Dokumen ini memetakan persamaan matematis ke fungsi Python dan menandai implementasi manual vs pustaka.

| Algoritma | Implementasi Manual / Definisi | Validasi Pustaka | Fungsi Python (`python/`) |
|---|---|---|---|
| Konvolusi Diskret (`full/same/valid`) | `shift-and-add` dan `nested loop` | `scipy.signal.convolve` | `convolution.py::convolve_shift_add`, `convolve_nested` |
| Konvolusi via FFT | Padding $L \ge N+M-1$ | `scipy.signal.convolve` | `convolution.py::convolve_fft` |
| Kernel Savitzky–Golay | Vandermonde + pseudoinverse $(A^\top A)^{-1}A^\top$ | `scipy.signal.savgol_coeffs` | `convolution.py::savgol_coeffs` |
| Filter Moving Average & Gaussian | Konvolusi kernel ternormalisasi | Uji analitik konstan & sum=1 | `digital_filters.py::moving_average`, `gaussian_filter` |
| Filter Median & Trimmed Mean | `sliding_window_view` + median/trimmed | Uji penghapusan spike | `digital_filters.py::median_filter`, `trimmed_mean_filter` |
| Filter Hampel | $1{,}4826\cdot\text{MAD}$ + penanganan eksplisit `MAD=0` | Uji spike & sinyal konstan | `digital_filters.py::hampel_filter` |
| FIR Windowed-Sinc | $\text{sinc} \times w[n]$, normalisasi DC=1 | `scipy.signal.firwin` | `digital_filters.py::fir_lowpass_coeffs` |
| IIR Butterworth | — (pustaka SOS numerik stabil) | `scipy.signal.butter`, `sosfilt`, `sosfiltfilt` | `digital_filters.py::butterworth` |
| DFT & IDFT | Perkalian matriks $W_{kn} = e^{-j2\pi(kn\bmod N)/N}$ | `numpy.fft.fft` | `spectral_analysis.py::dft_manual`, `idft_manual` |
| FFT Radix-2 Cooley–Tukey | Bit-reversal + butterfly iteratif | `numpy.fft.fft` | `spectral_analysis.py::fft_radix2` |
| Spektrum Amplitudo Satu Sisi | Faktor $c_k \in \{1, 2\}$, $G_c = \sum w / N$ | Uji sinus 5 Hz eksak | `spectral_analysis.py::amplitude_spectrum` |
| Welch PSD | Periodogram bersegmen tumpang tindih | `scipy.signal.welch` | `spectral_analysis.py::welch_psd` |
| Silhouette Coefficient | Matriks jarak Euclidean + $a(i), b(i)$ | `sklearn.metrics.silhouette_samples` | `silhouette_analysis.py::silhouette_samples_manual` |
| Kompensasi Drift | Rasio, Aditif, Affine + guard zero/sign-flip | Uji skala sintetis diketahui | `drift_compensation.py::fit_compensation`, `apply_compensation` |
| Klasifikasi & CV Anti-Leakage | — (pustaka `sklearn.pipeline.Pipeline`) | Assert disjoin grup duplikat | `classification.py::within_batch_cv`, `train_test_batches` |
