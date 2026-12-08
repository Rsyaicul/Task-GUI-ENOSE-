# Kamus Data (`DATA_DICTIONARY.md`)

Dokumen ini mencatat struktur, pemetaan kolom, metadata, dan temuan audit aktual dari dataset eksperimen **Calibration chemicals selection for electronic noses based on Silhouette coefficient** (Wu dkk., 2023).

## 1. Struktur Berkas Mentah

Setiap berkas `.txt` di `dataset/raw/data_extracted/data/dataset/{jiaozhun,jiaozhdf}/` berisi **56 token** yang dipisahkan spasi tunggal, dengan encoding **UTF-8** (419/419 berkas terbaca).

| Indeks Token (0-based) | Nama / Makna | Sumber Identifikasi | Contoh Nilai |
|---|---|---|---|
| `0` | `row_id` (indeks baris global akuisisi) | Inspeksi berkas mentah | `2338530` |
| `1` | `device_or_run_id` | Inspeksi berkas mentah | `2354` |
| `2` | `date` (`YYYY/MM/DD`) | Inspeksi berkas mentah | `2021/12/10` |
| `3` | `time` (`HH:MM:SS`) | Inspeksi berkas mentah | `12:01:04` |
| `4` | `state_code` (`P13` -> `P14` -> `P15` -> `P18`) | Audit transisi baris vs `ptime=[2,1,6,0,15]` di `Class_test.py` | `P13` |
| `5..50` (46 kolom) | **Kolom numerik akuisisi** (`df.iloc[:, 5:51]`) | `Class_test.py` baris 119 | `34.68` .. `2188.873` |
| `51` | `year_tag` | Inspeksi berkas mentah | `2021` |
| `52..54` | Tag teks Mandarin (`永川`, `杀青`, `珍品`/`特川`) | Inspeksi berkas mentah | `永川 杀青 珍品` |
| `55` | `batch_or_grade_code` (`1` atau `3`) | Inspeksi berkas mentah | `1` |

## 2. Pemetaan 46 Kolom Numerik (`E01–E07` & `G01–G39`)

Terdapat perbedaan dokumentasi antar sumber mengenai jumlah kanal fisik vs kolom akuisisi:
- `readme.txt` dataset menyebut *"41 gas sensors, including 37 distinct types of gas sensors and 4 environmental detection sensors"*.
- `Class_test.py` baris 119 membaca `df.iloc[:, 5:51]` = **46 kolom numerik**.
- Modul dosen (`Modul_SPS_Lanjut_Pengolahan_Sinyal_ENose.pdf`, Tabel 1.1, hal. cetak 3) mencatat **39 kanal gas + 7 kanal lingkungan** (= 46 kolom).

Karena identitas merek/model sensor dan satuan fisik (Volt/Ohm/ADC count) **tidak terdokumentasi**, proyek ini menggunakan penamaan generik yang konsisten dengan modul dosen:
- Indeks numerik `0..6` (token `5..11`) -> `E01` s.d. `E07` (*environmental channels, inferred* — `E03` bernilai konstan `0.0` pada seluruh 419 berkas; `E01`/`E02`/`E04`/`E06` memiliki nilai khas suhu/kelembapan/tekanan).
- Indeks numerik `7..45` (token `12..50`) -> `G01` s.d. `G39` (39 kanal sensor gas).

### Catatan Kolom yang Dibuang di `Class_test.py`
Pada `Class_test.py` baris 164–166, kode asli membuang kolom berindeks `2` (`E03`, konstan 0 pada semua berkas), `10` (`G04`), dan `24` (`G18`). Audit kami memverifikasi bahwa `E03` memang konstan 0, sedangkan `G04` dan `G18` memiliki variansi respons gas aktif (`med_sd` = 170,5 dan 67,1) sehingga pada **E-NOSE SIGNAL LAB** seluruh 39 kanal gas `G01–G39` dipertahankan secara default.

## 3. Metadata Rekaman (dari Nama Berkas)

Format nama berkas: `YYYYMMDD-<chemical_key>-<conc>ppm-<rep>.txt` (dan 1 variasi `20211216-ben-50-ppm-4.txt`).

- **Batch 1 (`jiaozhun`)**: 209 rekaman, tanggal `20211210` – `20220119`.
- **Batch 2 (`jiaozhdf`)**: 210 rekaman, tanggal `20220414` – `20220506`.
- **Konsentrasi nominal**: `30`, `50`, `100` ppm.
- **Pengulangan**: `1..5` (dengan catatan audit menemukan 67 grup duplikasi SHA-256 antar-nama berkas berbeda).

### Daftar 14 Bahan Kimia (`Class_test.py` baris 79–110 & 747–748)

| Label | Key Pinyin | Nama Kimia (English) |
|---|---|---|
| 1 | `bingtong` | Acetone |
| 2 | `jiaben` | Toluene |
| 3 | `jiaquan` | Formaldehyde |
| 4 | `yisuanyizhi` | Ethyl acetate |
| 5 | `yisuan` | Acetic acid |
| 6 | `yichun` | Ethanol |
| 7 | `anqi` | Ammonia |
| 8 | `zhengjiwan` | n-Hexane |
| 9 | `yiquan` | Acetaldehyde |
| 10 | `zhengdingan` | n-Butylamine |
| 11 | `silvyixi` | Tetrachloroethylene |
| 12 | `siqingfunan` | Tetrahydrofuran |
| 13 | `ben` | Benzene |
| 14 | `yibingcun` | Isopropanol (2-Propanol) |

## 4. Segmentasi Fase Pengukuran

Audit kode keadaan kolom ke-5 (`P13 -> P14 -> P15 -> P18`) pada seluruh 419 berkas menunjukkan keselarasan erat dengan `ptime = [2, 1, 6, 0, 15]` menit pada `Class_test.py`:
- `P13` (persiapan): indeks `0` s.d. `120` (~2 menit).
- `P14` (baseline): indeks `121` s.d. `180` (~1 menit).
- `P15` (paparan gas / exposure): indeks `181` s.d. `~547` (~6 menit).
- `P18` (pemulihan / recovery): indeks `~547` s.d. akhir (`~1454`, ~15 menit).
