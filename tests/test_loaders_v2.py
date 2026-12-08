"""Unit tests untuk kedelapan loader dataset V2."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import data_loader as DL
import dataset_registry as REG
from loaders.polymer_loader import load_polymer


def test_all_eight_datasets_registered():
    entries = REG.list_registry_entries()
    ids = [e["dataset_id"] for e in entries]
    assert set(ids) == {"calibration", "beef", "pork", "nh3_h2", "explosives", "staircase", "fruit", "polymer"}


def test_beef_loader_twelve_cuts_and_tvc():
    res = DL.load_dataset("beef")
    assert res.status == "OK"
    assert len(res.recordings) == 12
    r0 = res.recordings[0]
    assert r0.values.shape == (2220, 11)
    assert r0.axis_type == "time"
    assert r0.sampling_interval == 60.0
    assert abs(r0.sampling_frequency_hz - 1.0 / 60.0) < 1e-12
    assert "TVC" in r0.continuous_targets


def test_pork_loader_ignores_junk_and_flags_conflict():
    res = DL.load_dataset("pork")
    assert res.status == "OK"
    assert len(res.recordings) == 420
    assert all(not Path(r.source_file).name.startswith("._") for r in res.recordings)
    assert all(r.label_mapping_status == "uncertain" for r in res.recordings)


def test_nh3_h2_loader_blocks_and_sample_index():
    res = DL.load_dataset("nh3_h2")
    assert res.status == "OK"
    assert len(res.recordings) == 35
    r0 = res.recordings[0]
    assert r0.axis_type == "sample_index"
    assert r0.sampling_frequency_hz is None
    assert r0.frequency_unit == "cycles/sample"
    assert r0.values.shape == (1501, 10)
    assert "Gas A" in r0.continuous_targets and "Gas B" in r0.continuous_targets


def test_explosives_loader_generic_mode():
    res = DL.load_dataset("explosives")
    assert res.status == "OK"
    assert len(res.recordings) == 420
    r0 = res.recordings[0]
    assert r0.values.shape == (300, 7)
    assert r0.class_label is None
    assert r0.label_mapping_status == "restricted_generic_dsp_only"


def test_staircase_loader_sensor_major_reshape():
    res = DL.load_dataset("staircase")
    assert res.status == "OK"
    assert len(res.recordings) == 99
    r0 = res.recordings[0]
    assert r0.values.shape == (15, 30)
    assert r0.axis_type == "heater_voltage"
    assert r0.axis_unit == "V"
    assert abs(r0.independent_axis[0] - 2.6) < 1e-9
    assert abs(r0.independent_axis[-1] - 5.4) < 1e-9
    assert r0.frequency_unit == "cycles/V"


def test_fruit_loader_async_streams():
    res = DL.load_dataset("fruit")
    assert res.status == "OK"
    assert len(res.recordings) == 40
    assert all(r.axis_type == "timestamp" and not r.sampling_regular for r in res.recordings)
    assert all(r.frequency_unit is None for r in res.recordings)


def test_polymer_loader_real_and_missing_fallback(tmp_path):
    res_real = DL.load_dataset("polymer")
    assert res_real.status == "OK"
    assert len(res_real.recordings) == 8
    assert res_real.recordings[0].values.shape == (3800, 7)
    assert res_real.recordings[0].channel_names == [f"Sensor {i}" for i in range(1, 8)]

    # Uji fallback BLOCKED aman bila folder hanya memiliki Documents.pdf
    folder = tmp_path / REG.DATASET_SPECS["polymer"].folder_name
    folder.mkdir(parents=True)
    (folder / "Documents.pdf").write_bytes(b"%PDF-1.4 mock")
    res_blk = load_polymer(root=tmp_path)
    assert res_blk.status == "BLOCKED"
    assert len(res_blk.recordings) == 0
