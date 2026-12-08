"""Konfigurasi global E-NOSE SIGNAL LAB.

Semua jalur bersifat relatif terhadap project root (tidak ada absolute path).
Parameter dibaca dari ``config.toml``; tidak ada hasil eksperimen yang ditulis di sini.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.toml"

APP_NAME = "E-NOSE SIGNAL LAB"
APP_VERSION = "2.0.0"
PIPELINE_VERSION = "2.0.0"

RESULTS_SUBDIRS = (
    "audit", "beef", "pork", "nh3_h2", "explosives",
    "polymer", "staircase", "calibration", "fruit",
    "validation", "logs",
)

# --------------------------------------------------------------------------------------
# Pemetaan nama bahan kimia.
# Sumber: Class_test.py (getLabel(), baris 79-110) untuk kunci pinyin -> indeks label, dan
# legenda plot pada baris 747-748 untuk nama Inggris (urutan legenda == urutan indeks label).
# Konsisten dengan nama pada modul dosen Gambar 5.3 (hal. cetak 25).
# --------------------------------------------------------------------------------------
CHEMICALS: dict[str, dict] = {
    "bingtong": {"label": 1, "name": "Acetone"},
    "jiaben": {"label": 2, "name": "Toluene"},
    "jiaquan": {"label": 3, "name": "Formaldehyde"},
    "yisuanyizhi": {"label": 4, "name": "Ethyl acetate"},
    "yisuan": {"label": 5, "name": "Acetic acid"},
    "yichun": {"label": 6, "name": "Ethanol"},
    "anqi": {"label": 7, "name": "Ammonia"},
    "zhengjiwan": {"label": 8, "name": "n-Hexane"},
    "yiquan": {"label": 9, "name": "Acetaldehyde"},
    "zhengdingan": {"label": 10, "name": "n-Butylamine"},
    "silvyixi": {"label": 11, "name": "Tetrachloroethylene"},
    "siqingfunan": {"label": 12, "name": "Tetrahydrofuran"},
    "ben": {"label": 13, "name": "Benzene"},
    "yibingcun": {"label": 14, "name": "Isopropanol (2-Propanol)"},
}

# Kolom numerik pada berkas mentah (indeks token 0-based pada baris yang dipisah spasi).
TOKEN_ROWID = 0
TOKEN_DEVICE = 1
TOKEN_DATE = 2
TOKEN_TIME = 3
TOKEN_STATE = 4
TOKEN_NUM_START = 5
TOKEN_NUM_STOP = 51          # eksklusif -> 46 kolom numerik (Class_test.py: iloc[:, 5:51])
TOKEN_YEAR = 51
TOKEN_TEXT = (52, 53, 54)
TOKEN_LASTCOL = 55
EXPECTED_TOKENS = 56

N_NUMERIC = TOKEN_NUM_STOP - TOKEN_NUM_START   # 46
N_ENV = 7                                       # E01..E07 (lihat docs/DATA_DICTIONARY.md)

# Kolom yang dibuang oleh Class_test.py setelah slicing (indeks dalam 46 kolom numerik).
CLASS_TEST_DROPPED = {2: "tidak aktif kecuali mode pra-konsentrasi (komentar kode asli)",
                      10: "sensor rusak (komentar kode asli)",
                      24: "sensor rusak (komentar kode asli)"}

# Pembagian batch menurut folder sumber (diverifikasi vs tanggal pada audit).
BATCH_FOLDERS = {"jiaozhun": 1, "jiaozhdf": 2}


def channel_name(col_idx: int) -> str:
    """Nama generik kanal: E01..E07 (lingkungan, inferred) lalu G01..G39."""
    if col_idx < N_ENV:
        return f"E{col_idx + 1:02d}"
    return f"G{col_idx - N_ENV + 1:02d}"


def channel_names() -> list[str]:
    return [channel_name(i) for i in range(N_NUMERIC)]


def load_config() -> dict:
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def datasets_root() -> Path:
    cfg = load_config()
    rel = cfg.get("paths", {}).get("datasets_root", "Datasheets")
    primary = resolve(rel)
    if primary.exists():
        return primary
    for fallback in ("Datasheets", "../Datasheets"):
        cand = resolve(fallback)
        if cand.exists():
            return cand
    return primary


def results_dir(sub: str = "") -> Path:
    cfg = load_config()
    d = resolve(cfg["paths"]["results_dir"]) / sub
    d.mkdir(parents=True, exist_ok=True)
    return d
