"""Unit tests untuk regresi grouped CV, anti-leakage, & diagnosis class-support."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import classification as CLF
import data_loader as DL
import regression as REG_MOD
import validation as VAL


def test_beef_tvc_grouped_regression():
    beef = DL.load_dataset("beef").recordings
    res = REG_MOD.run_grouped_regression(beef, target_name="TVC", n_splits=6, subsample_step=40)
    assert res["n_groups"] == 12
    assert res["metrics"]["rmse"] >= 0.0
    assert res["leakage_status"].startswith("CLEAN")


def test_nh3_h2_mixture_grouped_regression():
    nh3 = DL.load_dataset("nh3_h2").recordings
    res = REG_MOD.run_grouped_regression(nh3, target_name="Gas A", n_splits=5, subsample_step=100)
    assert res["n_groups"] == 35
    assert res["metrics"]["r2"] > 0.0


def test_explosives_classification_and_regression_blocked():
    exp_recs = DL.load_dataset("explosives").recordings
    with pytest.raises(ValueError):
        CLF.run_grouped_classification_v2(exp_recs)
    with pytest.raises(ValueError):
        REG_MOD.run_grouped_regression(exp_recs, target_name="any")


def test_leakage_checker_and_class_support_diagnosis():
    clean = VAL.check_group_leakage(["g1", "g2"], ["g3", "g4"])
    assert clean["leakage_free"] is True
    dirty = VAL.check_group_leakage(["g1", "g2"], ["g2", "g3"])
    assert dirty["leakage_free"] is False
    diag = VAL.diagnose_calibration_class_support()
    assert "UserWarning" in diag["issue"]
    assert "exclude_chem_key" in diag["verified_trigger_in_v1"]
