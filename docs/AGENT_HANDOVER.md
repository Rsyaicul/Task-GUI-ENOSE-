# AGENT HANDOVER: E-NOSE SIGNAL LAB V2.0 (Light Edition)

## Non-Negotiable Architecture & Guardrails
1. **Python (`python/backend.py` + `python/backend_v2.py`)** performs 100% of DSP, data loading, auditing, filtering, spectral transforms, PCA, silhouette ranking, drift compensation, ML/regression, mathematical validation, and 300 DPI PNG/SVG/CSV/JSON export.
2. **Rust (`rust_gui/src/`)** uses native `eframe` / `egui` / `egui_plot` `0.29` (`Renderer::Glow`, `persist_window: false`) with `BackendBridge::new_deferred()` and `connect_async()` on frame 2 so the desktop window renders immediately without blocking on Python startup.
3. **Backup Checkpoints**:
   - V1.0 baseline: `D:\TUGAS KULIAH\SMST 3\SPS\olah datasheet\Datasets\1ENose\ENose_SPS_V1_Backup_20261130_094131`
   - Pre-Light-Redesign V2.0: `D:\TUGAS KULIAH\SMST 3\SPS\olah datasheet\Datasets\1ENose\ENose_SPS_V2_PreLightRedesign_Backup_20261130`
4. **Scientific Integrity Guardrails (Enforced in Python & Mirrored in UI)**:
   - `explosives`: restricted strictly to Generic Waveform DSP mode (`classification` & `regression` blocked at backend).
   - `nh3_h2`: `sample_index` axis (`cycles/sample`), Hz filters/FFT disabled.
   - `staircase`: `heater_voltage` sweep `2.6..5.4 V` (`dV = 0.2 V`, `cycles/V`), Hz filters/STFT disabled.
   - `fruit`: asynchronous timestamp streams, global FFT/STFT disabled (no artificial raw timeline interpolation).
   - `polymer`: 8 conductive polymer IDA arrays (`Raw Data`), supervised classification/regression disabled (no label column in `.xlsx`).

## Completed Deliverables (Verified V2.1 Glacier Cobalt & Emerald + Raw->Cleaned->Filtered)
- **Light Workstation Design System**: `DESIGN.md`, `rust_gui/src/theme.rs` (Glacier Cobalt & Emerald palette), `rust_gui/src/icons.rs` (vector icons + 32x32 RGBA Cobalt-to-Emerald icon), `rust_gui/src/components.rs` (`pipeline_stepper_bar`, `CleaningConfig`, `cleaning_inspector_card`, cards), `rust_gui/src/screenshot.rs`.
- **5-Region Shell & 14 Laboratory Modules**: Grouped sidebar rail fitting all 14 modules inside `1366x840` (`rust_gui/src/app.rs`), `models.rs`, `views/{mod,overview_explorer,signal_conv_filter,spectral_features,pca_silhouette_drift,clf_export,v2_dsp,v2_labs}.rs`, including shared `draw_three_stage_filter_workspace` for Stage 1 Raw -> Stage 2 Cleaned -> Stage 3 Filtered -> Stage 4 Process across V1 and all V2 datasets.
- **Python Cleaning & Additive Backend Enrichments**:
  - `python/preprocessing.py`: `clean_signal_stage` performs non-destructive invalid/`-5000` repair (`interpolate_short` / `ffill_bfill` / `none`), impulse despiking (`mad_spike` / `hampel` / `median` / `none`), linear detrending, and baseline normalization with audit indices and RMS diagnostics.
  - `python/backend.py` & `python/backend_v2.py`: return `cleaned`, `cleaning_residual`, `cleaning_report`, 3-stage metrics (`rms_raw`, `rms_cleaned`, `rms_filtered`, `n_invalid_repaired`, `n_spikes_cleaned`), and write 3-stage CSV columns + white-bg 300 DPI PNG figures.
- **Verification Results**:
  - Python `pytest tests -v -p no:cacheprovider`: `47 passed in 29.58s` (logged in `results/logs/v2_pytest_results.log`).
  - Live 3-stage `beef` export test: `beef_1_Inside-Outside_MQ135_savgol_processed.csv` (`2220` rows, `['time_s', 'raw', 'cleaned', 'filtered_savgol', 'cleaning_delta', 'residual']`) & `beef_1_Inside-Outside_MQ135_savgol.png` (`298,436` bytes) verified on disk.
  - Rust `cargo test --bin enose_signal_lab`: `2 passed; 0 failed`.
  - Rust `cargo clippy --bin enose_signal_lab -- -D warnings`: `0 warnings, 0 errors`.
  - Rust `cargo build --release`: `rust_gui/target/release/enose_signal_lab.exe` (`6,999,040` bytes).
  - WCAG AA contrast (`contrast-check.py`): `15/15` surface/text pairs PASS (`4.84:1` to `17.85:1`).
  - Live desktop execution: Win32 `PID=36280`, `HWND=0xE0762`, `Size=1382x879`, clean exit verified.
  - Live OpenGL screenshots: 14 verified `1366x840` PNGs in `docs/screenshots/01_overview.png` .. `14_export_results.png`.
- **Launch Command**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File "D:\TUGAS KULIAH\SMST 3\SPS\olah datasheet\Datasets\1ENose\ENose_SPS_Project\scripts\run_gui.ps1"
  ```
