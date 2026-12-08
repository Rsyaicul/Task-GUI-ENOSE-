# Academic Reference Mapping — E-NOSE SIGNAL LAB V2.0

Pemetaan materi kuliah *Sistem Pengolahan Sinyal (SPS)* terhadap modul implementasi pada E-NOSE SIGNAL LAB V2.0:

| Referensi Kuliah / Bab | Konsep Matematis & Ilmiah | Implementasi V2.0 | Bukti & Pengujian |
|---|---|---|---|
| Slide SPS 1–30, Modul Bab 1.1–1.2 | Model sinyal $y[n] = (c * h)[n] + d[n] + v[n] + s[n]$, representasi diskret, interval cuplik $T_s$ | `python/recording_model.py`, `python/preprocessing.py`, 8 loaders (`python/loaders/*.py`) | `tests/test_preprocessing.py`, `tests/test_loaders_v2.py` |
| Slide SPS 31–61, Modul Bab 2.1 | Operasi sinyal (tambah, kurang, kali, bobot, beda hingga, korelasi Pearson) | `python/signal_operations.py`, `backend_v2.py :: handle_run_signal_operation_v2` | `tests/test_convolution.py` |
| Slide SPS 62–72, Modul Bab 2.2 | Konvolusi diskret $(x * h)[n]$ (shift-add & nested loop vs `numpy.convolve`), perpanjangan tepi, delay | `python/convolution.py`, `backend_v2.py :: handle_run_convolution_v2` | `tests/test_convolution.py`, `validation.verify_mathematical_ground_truth()` |
| Modul Bab 2.3–2.4 & Bab 4 | Filter digital LTI & non-linear: MA, Gaussian, Median, Hampel (MAD), SavGol, Trimmed Mean, FIR (LP/HP/BP), Butterworth SOS (LP/HP/BP), Detrend | `python/digital_filters.py`, `python/filter_recommendation.py` | `tests/test_filters.py`, `tests/test_capabilities_and_dsp_v2.py` |
| Slide SPS 84–122, Modul Bab 3 | DFT $O(N^2)$, IDFT, FFT radix-2, Teorema Parseval, windowing, Welch PSD, STFT, kesatuan domain (`Hz`, `cycles/sample`, `cycles/V`) | `python/spectral_analysis.py` (`compute_spectrum_v2`, `stft_magnitude`, `welch_psd`) | `tests/test_spectral.py`, `tests/test_capabilities_and_dsp_v2.py` |
| Modul Bab 5 | Ekstraksi fitur domain waktu/tegangan/frekuensi, PCA (in-fold `StandardScaler`), Silhouette manual vs scikit-learn, kompensasi drift antar-batch | `python/feature_extraction.py`, `pca_analysis.py`, `silhouette_analysis.py`, `drift_compensation.py` | `tests/test_features.py`, `tests/test_drift.py` |
| Modul Bab 6 & 7 (P1–P8) | Arsitektur hibrid Python DSP + Rust GUI desktop, grouped CV, regresi TVC & NH3-H2 tanpa leakage, penegakan kapabilitas | `python/dataset_capabilities.py`, `regression.py`, `classification.py`, `rust_gui/` | `tests/test_regression_and_leakage_v2.py`, `tests/test_backend_v2.py` |
