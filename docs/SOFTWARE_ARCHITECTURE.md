# Arsitektur Perangkat Lunak (`SOFTWARE_ARCHITECTURE.md`)

## 1. Pembagian Tanggung Jawab Python dan Rust

Sesuai instruksi khusus proyek dari dosen pengampu:
> **Seluruh algoritma pengolahan sinyal dan analisis data wajib dikerjakan menggunakan Python. Rust digunakan khusus sebagai Graphical User Interface (GUI).**

Penyesuaian terhadap modul dosen: pada Bab 6 modul (`Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf`), diberikan contoh dua backend komputasi sejajar (Python/PySide6 dan Rust/`cxx-qt`). Pada proyek ini, **Python adalah satu-satunya backend komputasi DSP**, sedangkan **Rust adalah satu-satunya frontend GUI**.

### Pemilihan Pustaka GUI Rust (`eframe`/`egui` + `egui_plot`)
Saat pemeriksaan lingkungan kerja Windows:
- Toolchain Rust (`rustc 1.99.1`, `cargo 1.99.1`, `x86_64-pc-windows-msvc`) dan Visual Studio Build Tools 2026 tersedia.
- **Qt 6 Developer (`qmake`) tidak terpasang** pada sistem (`where.exe qmake` tidak ditemukan, tidak ada `C:\Qt` atau `D:\Qt`).

Sesuai ketentuan Bab E panduan proyek, proyek ini menggunakan **`eframe`/`egui` + `egui_plot` (v0.29)** sebagai alternatif GUI native Windows. Pilihan ini bersifat native tanpa memerlukan instalasi global Qt 6 (~beberapa GB) dan berbeda dari contoh Qt/QML (`cxx-qt`) di modul dosen, sehingga ditandai secara eksplisit untuk konfirmasi dosen.

## 2. Diagram Blok & Alur Data

```text
+-----------------------------------------------------------------------------+
|                         RUST GUI (eframe / egui)                            |
|  [12 Halaman Dashboard]  <--->  BackendBridge (Background Thread + mpsc)    |
+--------------------------------------+--------------------------------------+
                                       |  stdin / stdout (JSON Lines)
                                       v
+-----------------------------------------------------------------------------+
|                    PYTHON COMPUTATIONAL BACKEND (backend.py)                |
|  data_loader -> data_audit -> preprocessing -> signal_operations            |
|  convolution -> digital_filters -> spectral_analysis -> feature_extraction  |
|  pca_analysis -> silhouette_analysis -> drift_compensation -> classification|
+-----------------------------------------------------------------------------+
```

## 3. Mekanisme Konkurensi & Non-Blocking UI

1. Saat `EnoseApp` dimulai, `BackendBridge::connect()` meluncurkan `python/backend.py --worker` sebagai proses anak persisten.
2. Thread latar belakang Rust membaca antrean `BackendRequest` dari `mpsc::channel`, menulis 1 baris JSON ke `stdin` Python, dan membaca 1 baris respons JSON dari `stdout` Python.
3. Thread GUI (`eframe::App::update`) melakukan `bridge.poll()` setiap frame sehingga antarmuka **tidak pernah freeze** selama perhitungan PCA, Silhouette, atau Klasifikasi berlangsung.
