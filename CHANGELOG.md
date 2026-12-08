# CHANGELOG: E-NOSE SIGNAL LAB

## v2.1.0 (Glacier Cobalt & Emerald Workstation + 4-Stage Raw->Cleaned->Filtered Pipeline)
- Redesigned the desktop shell with an original, high-contrast **Glacier Cobalt & Emerald** light scientific palette (`DESIGN.md`, `rust_gui/src/theme.rs`, `#F6F9FC` workspace canvas, white `#FFFFFF` Instrument Command Ribbon with `3px` `#1D4ED8 -> #0369A1 -> #047857` top accent bar, grouped 14-item sidebar fitting comfortably within `1366x840` without scroll clipping).
- Implemented the interactive 4-Stage Signal Processing Pipeline (`1. Raw -> 2. Cleaned -> 3. Filtered -> 4. Process`) across both V1 Calibration (`06 Digital Filter Lab`) and all remaining V2 datasets (`beef`, `pork`, `nh3_h2`, `explosives`, `polymer`, `staircase`, `fruit`).
- Added non-destructive Stage 1 -> Stage 2 `clean_signal_stage` in `python/preprocessing.py` and wired it into `python/backend.py` (`run_filter`), `python/backend_v2.py` (`apply_filter_v2`, `export_results_v2`), and Rust `CleaningConfig` + `cleaning_inspector_card` + `draw_three_stage_filter_workspace`: repairs `NaN`/`Inf`/`-5000` invalid runs (`interpolate_short` / `ffill_bfill` / `none`), removes impulse spikes (`mad_spike` with default `k=5.0`, `min_frac=0.01` / `hampel` / `median`), supports optional linear detrending and baseline normalization, renders toggleable 3-layer overlays (`1. Raw`, `2. Cleaned`, `3. Filtered`, `Anomaly Markers`) plus Stage 1->2 `Cleaning Delta` plots, and writes 3-stage `raw`/`cleaned`/`filtered`/`cleaning_delta`/`residual` columns on CSV & 300 DPI PNG export.
- Added regression tests (`test_clean_signal_stage_raw_to_cleaned_audit` in `tests/test_preprocessing.py` and worker assertions in `tests/test_backend_v2.py`), expanding verified Python test coverage to `47 passed`.
- Rebuilt `rust_gui/target/release/enose_signal_lab.exe` (`6,999,040` bytes, `0` Clippy warnings) and re-verified all 14 live `1366x840` OpenGL screenshots (`docs/screenshots/01_overview.png`..`14_export_results.png`).

## v2.0.1 (Light Scientific Instrumentation Workstation Redesign)
- Redesigned the native Rust desktop GUI (`eframe`/`egui`/`egui_plot` `0.29`, Glow renderer) into a Modern Light Scientific Instrumentation Workstation (`DESIGN.md`, `rust_gui/src/theme.rs`, `icons.rs`, `components.rs`, `screenshot.rs`).
- Implemented the 5-region desktop shell: Electric-Blue-to-Turquoise gradient header (`#0964EB -> #199DE2 -> #00C9B5`) with numbered 8-dataset selector and live backend status pill, collapsible light sidebar (`#E8F3FC`) with 14 numbered vector-icon modules and decorative wave, light `#F4F9FD` central workspace with pastel metric cards and white `12px`-rounded scientific plot cards, collapsible Right Parameter & Signal Metrics Inspector, and adaptive bottom status bar.
- Added WCAG AA verified contrast palette (`15/15` text/surface pairs >= `4.62:1`) and Windows `Segoe UI` typography with zero generic UI slop.
- Extended Python backend (`python/filter_recommendation.py`, `python/backend_v2.py`) additively with full filter signal metrics (`rms_raw`, `rms_filtered`, `std_raw`, `std_filtered`, `roughness_ratio`, `peak_shift_samples`, `peak_amplitude_change_pct`, `auc_change_pct`, `n_valid`), cached dataset counts in `list_datasets`, multichannel `series` + `invalid_indices` in `get_signal_v2`, UTC execution timestamp in `run_validation_center`, and 9 disk-verified V2 export kinds (`raw_csv`, `filtered_csv`, `residual_csv`, `numerical_json`, `features_csv`, `figure_filtered` PNG/SVG, `figure_spectrum` PNG/SVG, `summary` JSON).
- Fixed `RecordingInfo::date` JSON integer deserialization in `rust_gui/src/models.rs` (restoring all 419 Calibration recordings in the Explorer & Header selectors) and fixed `C.results_dir(f"{did}/exports")` in `python/backend_v2.py`.
- Added lossless native OpenGL screenshot capture (`rust_gui/src/screenshot.rs`) and verified 14 live `1366x840` screenshots in `docs/screenshots/`.

## v2.0.0 (Universal Multi-Dataset Upgrade)
- Added unified `RecordingV2` model (`python/recording_model.py`), `dataset_registry.py`, and dynamic 20-rule `dataset_capabilities.py`.
- Added 8 dataset loaders under `python/loaders/` (`calibration`, `beef`, `pork`, `nh3_h2`, `explosives`, `staircase`, `fruit`, `polymer`).
- Extended `digital_filters.py` with `fir_highpass`, `fir_bandpass`, `butter_highpass`, `butter_bandpass`, `detrend`, and `run_filter_checked`.
- Extended `spectral_analysis.py` (`compute_spectrum_v2`) with explicit `Hz`, `cycles/sample`, and `cycles/V` frequency units and strict rejection of irregular streams.
- Added `filter_recommendation.py`, `regression.py` (`GroupKFold` + permutation baseline), `validation.py`, `scientific_export.py`, `backend_v2.py`, and `main_v2.py`.
- Diagnosed and resolved V1 `UserWarning: y_pred contains classes not in y_true` in `classification.py`.

## v1.0.0
- Initial complete ITS SPS project for cross-batch drift compensation (`Calibration chemicals` dataset), Python DSP engine, and Rust `eframe/egui` desktop GUI.
