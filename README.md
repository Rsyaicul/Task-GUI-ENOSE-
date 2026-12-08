# E-NOSE SIGNAL LAB V2.1

**Platform Analisis Sinyal dan Pengenalan Pola Multi-Dataset *Electronic Nose* dengan Arsitektur Hibrida Rust--Python**

| Identitas | Keterangan |
| :--- | :--- |
| **Nama Mahasiswa** | **Rasya Firza Rais** |
| **NRP / Kelas** | `2042251056` / **3C** |
| **Program Studi** | Departemen Teknik Instrumentasi, Fakultas Vokasi, **Institut Teknologi Sepuluh Nopember (ITS)** |
| **Mata Kuliah** | Sistem Pengolahan Sinyal (SPS) |
| **Dosen Pengampu** | **Ahmad Radhy, S.Si., M.Si.** |

![Tampilan Utama E-NOSE SIGNAL LAB](docs/screenshots/01_overview.png)

## 1. Deskripsi Singkat & Fitur Utama

**E-NOSE SIGNAL LAB** mengintegrasikan delapan keluarga dataset *electronic nose* (total 1.453 rekaman; 1.449 rekaman valid) dengan pemisahan komputasi ilmiah di **Python** (`NumPy/SciPy/scikit-learn`) dan visualisasi desktop interaktif di **Rust** (`eframe/egui/egui_plot`).

- **Rantai Sinyal 4-Tahap Non-Destruktif**: `Raw -> Cleaned (Repair -5000 + MAD/Hampel) -> Filtered (Zero-Phase / Savitzky-Golay) -> Process (FFT/PSD, Turunan, Ekstraksi Fitur, ML)`.
- **Validasi Anti-Kebocoran & Batasan Domain**: Menggunakan `GroupKFold` / *leave-one-cut-out*, menolak klaim SNR palsu dengan metrik *Roughness Ratio* dan atenuasi spektral, serta memisahkan sumbu `Hz`, `cycles/sample`, `cycles/V`, dan aliran asinkron.
- **Portabel (*Out-of-the-Box*)**: Seluruh 8 dataset (`Datasheets/`), executable Windows (`enose_signal_lab.exe`), skrip penyiapan otomatis (`JALANKAN_GUI.bat`), source LaTeX laporan, dan PDF hasil kompilasi sudah tersedia langsung di repositori ini.

![Rantai 4-Tahap Pemrosesan Sinyal](docs/screenshots/06_digital_filter_lab.png)

## 2. Laporan Akhir LaTeX & PDF (8 Dataset)

Laporan lengkap beserta seluruh grafik 8 dataset (`Raw -> Cleaned -> Filtered -> Process`) tersedia pada folder [`report/`](report/):

- **PDF Hasil Kompilasi Overleaf (8 Halaman)**: [`report/Laporan_Akhir_SPS_ENose_Rasya_Firza_Rais.pdf`](report/Laporan_Akhir_SPS_ENose_Rasya_Firza_Rais.pdf)
- **Source Code LaTeX Utama**: [`report/laporan_sps_enose.tex`](report/laporan_sps_enose.tex)
- **Lampiran Grafik Ringkasan 8 Dataset (PDF)**: [`report/ringkasan_figur_8_dataset.pdf`](report/ringkasan_figur_8_dataset.pdf)
- **Figur PNG 300-DPI & Metrik JSON**: [`report/figures/`](report/figures/) dan [`report/report_metrics.json`](report/report_metrics.json)

## 3. Cara Menjalankan di Windows (Untuk Dosen / Penguji)

Prasyarat minimal hanya **Python 3.10+ (64-bit)** di PATH Windows (tidak wajib menginstal Rust/Cargo karena executable `enose_signal_lab.exe` sudah disertakan).

### Cara Tercepat: Clone atau Download ZIP, Lalu Double-Click

1. Unduh repositori ini melalui **Code -> Download ZIP** (lalu ekstrak), atau jalankan `git clone`:
   ```powershell
   git clone https://github.com/Rsyaicul/Task-GUI-ENOSE-.git
   cd Task-GUI-ENOSE-
   ```
2. **Double-click [`JALANKAN_GUI.bat`](JALANKAN_GUI.bat)** pada folder utama repositori.
   - Pada pemakaian pertama, skrip akan otomatis membuat `.venv`, menginstal library di `requirements.txt`, memverifikasi 8 dataset pada folder `Datasheets/`, dan langsung membuka **`enose_signal_lab.exe`**.
   - Jika environment `.venv` sudah siap, Anda juga bisa langsung menjalankan `enose_signal_lab.exe` atau `.\scripts\run_gui.ps1`.

### Jalankan Langkah Manual via PowerShell

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup.ps1      # Menyiapkan .venv, dependensi Python, dan mengecek 8 dataset
.\scripts\run_gui.ps1    # Menjalankan GUI Rust + Backend Python
```

*(Opsional jika ingin mengompilasi ulang GUI Rust dari source)*: pastikan Rust toolchain (`cargo`) terpasang lalu jalankan `.\scripts\build_gui.ps1`.

## 4. Uji Coba Otomatis & Audit DSP

```powershell
# Verifikasi unit test (47 uji pytest, termasuk benchmark FFT/Parseval/Butterworth)
.\.venv\Scripts\python.exe -m pytest tests -v

# Verifikasi unit test bridge Rust
cargo test --manifest-path rust_gui/Cargo.toml

# Generate ulang 10 figur + file LaTeX laporan 8 dataset
.\.venv\Scripts\python.exe scripts\generate_latex_report.py
```

## 5. Daftar Delapan Dataset Terintegrasi

| ID | Dataset | Sampel | Kanal | Domain / Satuan | Mode Tugas Utama |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `calibration` | Calibration Chemicals | 419 (415 valid) | 39 gas + 7 env | `1.0 Hz` (`s`) | Drift lintas-batch, Silhouette, LDA |
| `beef` | Beef Cuts Spoilage | 12 | 11 MOS | `1/60 Hz` (`60 s`) | Kualitas daging 1-4 & regresi TVC |
| `pork` | Pork Adulteration | 420 | 8 MOS + Temp/RH | `0.5 Hz` (`2 s`) | Klasifikasi 7 kelas komposisi S000-S100 |
| `nh3_h2` | NH3 / H2 Gas Mixture | 35 | 10 kanal norm. | `cycles/sample` | Regresi konsentrasi Gas A & B (ppm) |
| `explosives` | Mixed Explosives | 420 | 6 MOX + Temp | `1.0 Hz` (`s`) | Eksplorasi DSP murni (ML diblokir) |
| `polymer` | Polymer Vapor Array | 8 | 7 sensor/IDA | `1/30 Hz` (`30 s`) | Analisis siklus & STFT (tanpa label) |
| `staircase` | Staircase Thermal | 99 | 30 MOS x 15V | `cycles/V` | Klasifikasi bau & turunan `dR/dV` |
| `fruit` | Fruit & Vegetable Async | 40 | MQ + NIR | Timestamp asinkron | Audit interval `dt` & profil spektral |

## 6. Struktur Proyek

- `enose_signal_lab.exe` - Binary desktop GUI Windows (siap pakai tanpa compile Rust).
- `JALANKAN_GUI.bat` - Peluncur satu-klik Windows (*auto-setup* `.venv` + buka GUI).
- `Datasheets/` - Delapan folder dataset e-nose siap pakai untuk backend Python.
- `python/` - Mesin DSP v1 & v2, 8 loader dataset, fitur domain spektral/turunan, ML anti-kebocoran, dan backend IPC JSON.
- `rust_gui/` - Kode sumber UI desktop Rust (`eframe/egui/egui_plot`).
- `report/` - Source LaTeX laporan (`laporan_sps_enose.tex`), figur 300-DPI, dan PDF terkompilasi.
- `scripts/` - Skrip penyiapan, build, generator figur/LaTeX, dan penangkapan tangkapan layar UI.
- `docs/` - Dokumentasi metodologi, kontrak IPC, arsitektur, dan tangkapan layar GUI.
- `tests/` - Suite uji `pytest` terverifikasi (47 uji lulus).
