# E-NOSE SIGNAL LAB V2.0 (Glacier Cobalt & Emerald Edition)

**Universal Multi-Dataset Electronic Nose Digital Signal Processing & Instrumentation Analysis Laboratory**  
Department of Instrumentation Engineering, Faculty of Vocational Studies, Institut Teknologi Sepuluh Nopember (ITS)  
Course: Sistem Pengolahan Sinyal (SPS) | Lecturer: **Ahmad Radhy, S.Si., M.Si.**

## Hybrid Architecture (Python DSP + Native Rust GUI)
- **Python Computational DSP Engine (100% DSP, Cleaning, Audit, ML, Validation, Export)**: `python/preprocessing.py` (`clean_signal_stage` Raw->Cleaned engine), `recording_model.py`, `dataset_registry.py`, `dataset_capabilities.py`, `loaders/*.py`, `digital_filters.py`, `spectral_analysis.py`, `filter_recommendation.py`, `regression.py`, `classification.py`, `validation.py`, `scientific_export.py`, `backend.py`, and `backend_v2.py`.
- **Rust Desktop Workstation (`eframe` / `egui` / `egui_plot` 0.29, Glow renderer)**: **Glacier Cobalt & Emerald** Light Scientific Instrumentation Workstation (`DESIGN.md`, `rust_gui/src/theme.rs`, `icons.rs`, `components.rs`, `app.rs`) featuring a white Instrument Command Ribbon with `3px` Cobalt-to-Emerald accent bar, grouped 14-module navigation rail (`MONITOR`, `4-STAGE DSP PIPELINE`, `FEATURES & MODELS`, `QUALITY & EXPORT`), interactive 4-Stage Pipeline Stepper (`Raw -> Cleaned -> Filtered -> Process`), dual-step Right Parameter & Cleaning Inspector, toggleable 3-trace comparison plots, `dataset_generation` stale-response guard, and non-blocking async backend startup (`results/logs/gui.log`).

## 8 Supported Electronic Nose Datasets (1,453 Verified Recordings)
1. **01 Beef Cuts Spoilage (`beef`)**: OK, 12 sheets x 2,220 x 11 MQ sensors, `Ts = 60 s`, grouped TVC regression.
2. **02 Pork Adulteration (`pork`)**: OK, 420 CSV recordings `S000..S100`, `120 s`, explicit label provenance warning preserved.
3. **03 NH3/H2 Gas Mixture (`nh3_h2`)**: OK, 35 blocks x 1,501 x 10 channels, `sample_index` domain, `cycles/sample` spectrum, Gas A/B regression.
4. **04 Mixed Explosives (`explosives`)**: OK (Generic DSP Mode Only), 420 x 300 x 7 HDF5 waveforms; supervised target detection/classification strictly blocked by academic policy.
5. **05 Polymer Vapor Sensor (`polymer`)**: OK, 8 conductive polymer IDA arrays (`IDA #1..#8`) x 3,800 x 7 resistance channels (`Raw Data`); supervised ML disabled (unlabeled).
6. **06 Staircase Thermal Modulation (`staircase`)**: OK, 99 x 15 x 30 heater sweep `2.6-5.4 V` (`dV = 0.2 V`), `dR/dV`, `cycles/V` spectrum.
7. **07 Calibration Chemicals (`calibration`)**: OK, 419 multi-batch TXT recordings (415 valid), 39 gas + 7 env channels, `1.0 Hz`, Silhouette-guided cross-batch drift compensation.
8. **08 Fruit & Vegetable Async (`fruit`)**: OK, 40 asynchronous MOS + AS7263 NIR streams; global FFT/STFT disabled (no raw timeline interpolation).

## Live Verified GUI Screenshots
All 14 live-rendered OpenGL desktop screenshots (`1366x840`) are stored in `docs/screenshots/` (`01_overview.png` through `14_export_results.png`).

## Running the Workstation & Tests
```powershell
cd "D:\TUGAS KULIAH\SMST 3\SPS\olah datasheet\Datasets\1ENose\ENose_SPS_Project"

# Launch the Light Edition Release Workstation (auto-configures Python venv)
powershell -ExecutionPolicy Bypass -File .\scripts\run_gui.ps1

# Run full Python (47 tests) + Rust unit tests (2 tests) + Clippy
.\.venv\Scripts\python.exe -m pytest tests -v -p no:cacheprovider
cd rust_gui; cargo test --bin enose_signal_lab; cargo clippy --bin enose_signal_lab -- -D warnings; cargo build --release

# Rebuild offline audit, figures & review ZIP archive
.\.venv\Scripts\python.exe .\python\main_v2.py
powershell -ExecutionPolicy Bypass -File .\scripts\package_review.ps1
```
