# Kontrak API JSON Python–Rust (`API_CONTRACT.md`)

Komunikasi antara **Rust GUI** (`rust_gui`) dan **Python Backend** (`python/backend.py --worker`) menggunakan protokol **JSON Lines (1 objek JSON per baris)** melalui `stdin`/`stdout`.
- `stdout` hanya dipakai untuk respons JSON valid (`allow_nan=False`, di mana `NaN`/`Infinity` dikonversi ke `null`).
- Seluruh log diagnostik ditulis ke `stderr` dan `results/logs/backend.log`.

## Format Request
```json
{
  "request_id": "run_filter-12",
  "action": "run_filter",
  "parameters": {
    "recording_id": "20211210-anqi-100ppm-1",
    "channel": "G01",
    "method": "savgol",
    "window": 21,
    "polyorder": 2
  }
}
```

## Format Response Sukses
```json
{
  "request_id": "run_filter-12",
  "status": "success",
  "data": { "...": "..." },
  "warnings": []
}
```

## Format Response Error
```json
{
  "request_id": "run_filter-12",
  "status": "error",
  "error": {
    "code": "NOT_FOUND | INVALID_JSON | INVALID_PARAM | INVALID_CHANNEL | INVALID_RECORDING | UNKNOWN_ACTION | INTERNAL_ERROR",
    "message": "Penjelasan error yang dapat dibaca pengguna"
  },
  "warnings": []
}
```

## Daftar Action yang Didukung
1. `ping`
2. `get_dataset_summary`
3. `list_recordings` (`batch`, `chemical_key`, `concentration`, `valid_only`)
4. `list_channels`
5. `get_recording` (`recording_id`, `baseline_method`)
6. `get_raw_signal` (`recording_id`, `channels`)
7. `get_preprocessed_signal` (`recording_id`, `channel`, `baseline_method`)
8. `run_signal_operation` (`recording_id`, `channel_a`, `channel_b`, `operation`, `a`, `b`, `standardize`)
9. `run_convolution` (`recording_id`, `channel`, `kernel_type`, `kernel_length`, `sigma`, `polyorder`, `mode`, `boundary`, `synthetic_x`)
10. `run_filter` (`recording_id`, `channel`, `method`, `window`, `polyorder`, `sigma`, `n_sigma`, `numtaps`, `cutoff_hz`, `order`, `zero_phase`, `causal`)
11. `get_filter_response` (`method`, `filter_params`, `fs`)
12. `compare_filters` (`recording_id`, `channel`, `methods`)
13. `run_fft` (`recording_id`, `channel`, `window`, `segment`, `nfft`, `detrend`, `filter_method`)
14. `run_psd` (`recording_id`, `channel`, `window`, `segment`, `nperseg`, `overlap`, `filter_method`)
15. `extract_features` (`recording_id`, `channel`, `feature_set`, `mode`)
16. `run_pca` (`mode`, `feature_set`, `concentrations`, `n_components`, `reference_chemical`)
17. `run_silhouette` (`mode`, `feature_set`, `concentrations`, `use_pca2d`)
18. `run_drift_compensation` (`reference_chemical`, `method`, `feature_set`, `calibration_repetitions`)
19. `run_classification` (`model`, `k`, `compensation_method`, `feature_set`, `calibration_repetitions`)
20. `export_results` (`kind`: `features` | `signal_plot` | `summary`, `format`: `csv` | `json` | `png` | `svg`)
