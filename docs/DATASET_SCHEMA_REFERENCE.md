# Dataset Schema Reference — RecordingV2 Contract

Setiap loader menghasilkan objek `LoadResult` yang memuat daftar `RecordingV2`:

| Field | Tipe | Deskripsi |
|---|---|---|
| `dataset_id` | `str` | Salah satu dari 8 ID resmi (`calibration`, `beef`, `pork`, `nh3_h2`, `explosives`, `staircase`, `fruit`, `polymer`) |
| `recording_id` | `str` | ID unik rekaman |
| `independent_axis` | `np.ndarray (N,)` | Grid numerik sumbu X (`time` detik, `timestamp` detik relatif, `sample_index` `0..N-1`, atau `heater_voltage` Volt) |
| `axis_type` | `str` | `"time" \| "timestamp" \| "sample_index" \| "heater_voltage"` |
| `sampling_frequency_hz` | `float \| None` | Terisi **hanya** bila sumbu adalah waktu reguler terverifikasi (`None` untuk `nh3_h2`, `staircase`, `fruit`) |
| `frequency_unit` | `str \| None` | `"Hz"`, `"cycles/sample"`, `"cycles/V"`, atau `None` (property `RecordingV2.frequency_unit`) |
| `values` | `np.ndarray (N, C)` | Matriks pembacaan numerik sensor tanpa modifikasi file mentah |
| `channel_names` | `list[str]` | Nama kanal per kolom |
| `label_mapping_status` | `str` | Status kejelasan semantik label (`verified`, `uncertain`, `restricted_generic_dsp_only`, dsb.) |
| `continuous_targets` | `dict` | Target numerik kontinu (`TVC` di `beef`, `Gas A` / `Gas B` di `nh3_h2`) |
| `quality_flags` | `dict` | Flag validitas (`valid_for_analysis`, `duplicate_group`, `content_fingerprint`, dll.) |
