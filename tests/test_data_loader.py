"""Unit tests untuk data_loader dan data_audit (Phase W2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import config as C
import data_loader as DL


def test_parse_filename_valid():
    r = DL.parse_filename("20211210-anqi-100ppm-1.txt")
    assert r["date"] == "20211210"
    assert r["chemical_key"] == "anqi"
    assert r["chemical"] == "Ammonia"
    assert r["concentration"] == 100
    assert r["repetition"] == 1


def test_parse_filename_hyphen_ppm():
    r = DL.parse_filename("20211216-ben-50-ppm-4.txt")
    assert r["chemical_key"] == "ben"
    assert r["concentration"] == 50
    assert r["repetition"] == 4


def test_empty_and_missing_file(tmp_path: Path):
    empty = tmp_path / "20211210-anqi-100ppm-1.txt"
    empty.write_bytes(b"")
    rec = DL.read_recording_file(empty, "jiaozhun", 1)
    assert not rec.read_ok
    assert "kosong" in rec.error

    missing = tmp_path / "20211210-anqi-100ppm-2.txt"
    rec2 = DL.read_recording_file(missing, "jiaozhun", 1)
    assert not rec2.read_ok


def test_short_columns_and_bad_encoding(tmp_path: Path):
    p = tmp_path / "20211210-anqi-100ppm-1.txt"
    # Baris kurang kolom + byte latin-1 tidak valid UTF-8
    p.write_bytes(b"1 2 2021/12/10 12:00:00 P13 1.0 2.0\n\xff\xfe bad line\n")
    rec = DL.read_recording_file(p, "jiaozhun", 1)
    assert not rec.read_ok
    assert rec.n_bad_lines == 2


def test_valid_synthetic_file(tmp_path: Path):
    p = tmp_path / "20211210-anqi-100ppm-1.txt"
    nums = " ".join(["10.5"] * C.N_NUMERIC)
    lines = [
        f"1 2354 2021/12/10 12:00:00 P13 {nums} 2021 a b c 1",
        f"2 2354 2021/12/10 12:00:01 P13 {nums} 2021 a b c 1",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    rec = DL.read_recording_file(p, "jiaozhun", 1)
    assert rec.read_ok
    assert rec.n_samples == 2
    assert rec.data.shape == (2, C.N_NUMERIC)
    assert np.allclose(rec.time_s, [0.0, 1.0])
