# Dataset Audit Report — E-NOSE SIGNAL LAB V2.0 (8 Families)

Sumber bukti nyata: `results/audit/data_quality_summary.csv`, `results/audit/dataset_inventory.json`, dan `results/audit/audit_warnings.json`.

| Dataset ID | Status | Total Rekaman | Valid | Excluded | NaN Cells | Duplicate Groups | Sumbu Independen & Provenance |
|---|---|---|---|---|---|---|---|
| `calibration` | OK | 419 | 415 | 4 | 0 | 67 | `time` (`s`), 1.0 Hz terverifikasi (`Ts=1.0 s`, 46 kanal) |
| `beef` | OK | 12 | 12 | 0 | 0 | 0 | `time` (`s`), `Minute` col (`diff=1.0 min -> Ts=60.0 s`) |
| `pork` | OK | 420 | 420 | 0 | 0 | 0 | `time` (`s`), headerless CSV (`S010`/`S090`=120 baris; lainnya 60 baris) |
| `nh3_h2` | OK | 35 | 35 | 0 | 0 | 0 | `sample_index` (1501 sampel/blok; tanpa `Ts`/Hz & tanpa satuan konsentrasi) |
| `explosives` | OK | 420 | 420 | 0 | 0 | 3 | `time` (`s`), HDF5 `420x7x300` -> `300x7` (Mode DSP generik saja) |
| `staircase` | OK | 99 | 99 | 0 | 0 | 0 | `heater_voltage` (`V`), `2.6..5.4 V`, `dV=0.2 V`, `15x30` sensor-major |
| `fruit` | OK | 40 | 40 | 0 | 0 | 0 | `timestamp` (`s`), UTC asinkron tak-seragam (MOS + AS7263 NIR) |
| `polymer` | OK | 8 | 8 | 0 | 0 | 0 | `time` (`s`), 8 array `IDA #1..#8` × `3800 × 7` sensor (`Ts = 30.0 s` per PDF; tanpa kolom analit/konsentrasi di sheet `Raw Data`) |

## Temuan Audit Penting
1. **Beef**: 12 worksheet masing-masing 2220 baris × 11 sensor MQ + TVC + Label 1..4; nol nilai NaN.
2. **Pork**: File sampah `._*` AppleDouble dan ZIP bersarang diabaikan. Ditemukan variasi jumlah baris (`60` pada `S000,S025,S050,S075,S100` dan `120` pada `S010,S090`). Selain itu ada **konflik label** antara `Documents.pdf` (`S000`=100% sapi s.d. `S100`=100% babi) dan modul kuliah (`% pork`), sehingga kode asli `S000..S100` dipertahankan dengan `label_mapping_status="uncertain"`.
3. **NH3-H2**: 35 blok kontigu @ 1501 baris; terdapat 34 baris duplikat persis pada CSV mentah. `feature 8` dan `feature 9` konstan `75.0` pada blok awal namun bervariasi di blok konsentrasi berbeda (`std=37.55` & `45.16` global).
4. **Fruit**: `as7263-nir-mango.csv` memakai kolom `'level'` (bukan `'label'`); `as7263-nir-strawberry.csv` dan `mq4-gas-carrot.csv` tidak memiliki kolom label (`UNLABELED`); terdeteksi **65 `sample_id`** dengan konflik label antaraliran sensor. Aliran asinkron TIDAK diinterpolasi lintas jeda panjang (`>1800 s`).
5. **Polymer**: Berkas `.xlsx` (`2.26 MB`) berada pada sheet `'Raw Data'` dengan header 2-baris (`IDA #1..#8` × `Sensor 1..Sensor 7`, 3800 baris, 0 NaN). Karena sheet `'Raw Data'` tidak menyertakan kolom label analit maupun konsentrasi sebagaimana abstrak `Documents.pdf`, dataset aktif untuk DSP gelombang, filter, FFT (`Hz`), fitur, & PCA eksploratif, sementara klasifikasi/regresi dinonaktifkan.
