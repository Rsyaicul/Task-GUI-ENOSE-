# Adaptive Filter Selection Report — E-NOSE SIGNAL LAB V2.0

Evaluasi dijalankan secara adaptif melalui `python/filter_recommendation.py` (`results/validation/filter_comparison_all_datasets.csv`) yang selalu membandingkan sinyal mentah (`raw`) terhadap seluruh kandidat filter kompatibel sesuai kapabilitas masing-masing dataset (non-Hz untuk `nh3_h2`, `staircase`, `fruit`; LP/HP/BP Hz aktif untuk `calibration`, `beef`, `pork`, `explosives`).

| Dataset | Rekaman Uji | Kanal | N | Sumbu | Filter Terpilih | Reduksi Derau (%) | Preservasi Puncak | Preservasi AUC | Skor |
|---|---|---|---|---|---|---|---|---|---|
| `calibration` | `cal_B1_20211210-anqi-100ppm-1` | `G01` | 1458 | `time` | `gaussian` | 89.14% | 0.9754 | 0.9992 | 0.9409 |
| `beef` | `beef_1_Inside-Outside` | `MQ135` | 2220 | `time` | `gaussian` | 97.76% | 0.9843 | 1.0000 | 0.9655 |
| `pork` | `pork_S000_01` | `MQ2` | 60 | `time` | `butterworth` | 93.79% | 0.8697 | 0.9975 | 0.8538 |
| `nh3_h2` | `nh3_h2_block_01_L01` | `feature 1` | 1501 | `sample_index` | `gaussian` | 94.29% | 0.9964 | 0.9999 | 0.9710 |
| `explosives` | `explosives_wf_001` | `MOX1` | 300 | `time` | `gaussian` | 97.50% | 0.9660 | 0.9988 | 0.9667 |
| `staircase` | `staircase_C01_R01` | `S01` | 15 | `heater_voltage` | `gaussian` | 53.13% | 0.8586 | 1.0000 | 0.6731 |
| `fruit` | `fruit_apple_as7263_nir` | `NIR_B1` | 231 | `timestamp` | `savgol` | 93.00% | 0.8016 | 0.9407 | 0.8167 |
| `polymer` | `polymer_ida_1` | `Sensor 1` | 3800 | `time` | `gaussian` | 89.55% | 0.9587 | 0.9996 | 0.9306 |

**Catatan Penting**:
- Pada `staircase` ($N=15$), panjang sinyal sangat pendek dan setiap langkah tegangan membawa informasi termal signifikan; smoothing berlebih tidak selalu diperlukan dan Savitzky-Golay (`savgol`, preservasi puncak `1.0207`, slope `0.8834`) atau sinyal mentah tetap tersedia bila prioritasnya menjaga ketajaman kurva $dR/dV$.
- Pada `fruit`, hanya filter domain indeks (`savgol`, `gaussian`, `moving_average`, `median`, `hampel`) yang diaktifkan karena interval timestamp tidak reguler.
