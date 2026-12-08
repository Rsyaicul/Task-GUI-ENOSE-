# Metodologi Penelitian (`METHODOLOGY.md`)

## 1. Diagram Alir Pipeline

```text
[419 Berkas TXT Mentah]
        |
        v
[Audit Data (SHA-256, duplikasi numerik, -5000, timestamp, sample-and-hold)]
        |  (1 rekaman dieksklusi: 20220429-yiquan-100ppm-5; 418 valid)
        v
[Preprocessing: interpolasi dropout pendek (<=10), koreksi baseline P14]
        |
        +---> [Operasi Sinyal Dasar & Konvolusi Diskret]
        +---> [Perbandingan 8 Filter Digital & Evaluasi K9]
        +---> [Analisis Frekuensi: DFT/FFT, Windowing, Welch PSD]
        |
        v
[Ekstraksi Fitur Fase Paparan P15 (39 kanal gas x 5 fitur inti = 195 fitur)]
        |
        v
[Protokol Kalibrasi Jujur (Honest Split)]
  |-- Source: Batch 1 (n=209)
  |-- Target Cal: Batch 2 rep {1,2} + grup duplikat terkait (n=84)
  |-- Target Eval (Held-out): Batch 2 sisa (n=125)
        |
        v
[Seleksi Gas Referensi via Silhouette pada (Source + Target Cal)]
  |-- Silhouette terendah: Ethanol (yichun, s = 0.1733)
  |-- Silhouette tertinggi: Tetrachloroethylene (silvyixi, s = 0.4945)
        |
        v
[Kompensasi Drift (Ratio, Additive, Affine) -> Evaluasi Klasifikasi LDA & k-NN pada Target Eval]
```

## 2. Segmentasi Fase & Parameter
- Segmentasi dibaca dari kode keadaan kolom ke-5 (`P13`: persiapan 0–120 s, `P14`: baseline 121–180 s, `P15`: paparan ~181–547 s, `P18`: pemulihan ~547–1454 s), selaras dengan `ptime = [2, 1, 6, 0, 15]` menit di `Class_test.py`.
- Fitur inti per kanal (5 fitur): `mean_response`, `max_response`, `min_response`, `auc`, `max_slope` (total `39 x 5 = 195` fitur).

## 3. Pencegahan Data Leakage
1. Audit menemukan **67 grup duplikasi identik (SHA-256)** antar-nama berkas berbeda.
2. Pada *within-batch cross-validation*, digunakan `StratifiedGroupKFold` dengan kelompok `duplicate_group` sehingga salinan identik tidak pernah berada di *train* dan *test* secara bersamaan.
3. Pada *cross-batch evaluation*, `StandardScaler` hanya di-*fit* pada data latih (`Source`), dan parameter kompensasi drift hanya diestimasi dari `(Source + Target Cal)`. `Target Eval` (`n = 125`) tidak pernah dipakai untuk memilih gas referensi maupun mengestimasi parameter skala/offset.
