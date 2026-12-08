"""Integration tests untuk Python V2 JSON protocol (`--worker` subprocess)."""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable
BACKEND_PY = PROJECT_ROOT / "python" / "backend.py"


def _run_worker(requests: list[str]) -> list[dict]:
    proc = subprocess.run(
        [PYTHON_EXE, str(BACKEND_PY), "--worker"],
        input="\n".join(requests) + "\n",
        text=True, capture_output=True, timeout=120,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    return [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]


def test_backend_v2_multi_dataset_and_guardrails():
    reqs = [
        json.dumps({"request_id": "s1", "action": "get_system_status", "parameters": {}}),
        json.dumps({"request_id": "d1", "action": "list_datasets", "parameters": {}}),
        json.dumps({"request_id": "lr1", "action": "list_recordings_v2", "dataset_generation": 3,
                    "parameters": {"dataset_id": "staircase", "limit": 10}}),
        json.dumps({"request_id": "sp1", "action": "compute_spectrum_v2", "dataset_generation": 3,
                    "parameters": {"dataset_id": "staircase", "recording_id": "staircase_C01_R01", "channel": "S01"}}),
        json.dumps({"request_id": "rf1", "action": "get_recommended_filters", "dataset_generation": 4,
                    "parameters": {"dataset_id": "beef", "channel": "MQ135"}}),
        json.dumps({"request_id": "fr1", "action": "compute_spectrum_v2", "dataset_generation": 5,
                    "parameters": {"dataset_id": "fruit", "channel": 0}}),
        json.dumps({"request_id": "ex1", "action": "run_classification_v2", "dataset_generation": 6,
                    "parameters": {"dataset_id": "explosives"}}),
        json.dumps({"request_id": "po1", "action": "list_recordings_v2", "dataset_generation": 7,
                    "parameters": {"dataset_id": "polymer"}}),
        json.dumps({"request_id": "vc1", "action": "run_validation_center", "parameters": {}}),
        json.dumps({"request_id": "flt_cln", "action": "apply_filter_v2", "dataset_generation": 8,
                    "parameters": {"dataset_id": "beef", "channel": "MQ135", "invalid_policy": "interpolate_short",
                                   "despike_method": "mad_spike", "despike_window": 7, "despike_k": 5.0,
                                   "method": "savgol", "window": 11, "polyorder": 2}}),
    ]
    resps = _run_worker(reqs)
    assert len(resps) == len(reqs)

    assert resps[0]["status"] == "success" and resps[0]["data"]["n_datasets_total"] == 8
    assert resps[1]["status"] == "success" and len(resps[1]["data"]["datasets"]) == 8
    assert resps[2]["status"] == "success" and resps[2]["dataset_generation"] == 3
    assert resps[3]["status"] == "success" and resps[3]["data"]["frequency_unit"] == "cycles/V"
    assert resps[4]["status"] == "success" and "recommended_method" in resps[4]["data"]
    assert resps[5]["status"] == "error" and resps[5]["error"]["code"] == "CAPABILITY_DISABLED"
    assert resps[6]["status"] == "error" and resps[6]["error"]["code"] == "BAD_REQUEST"
    assert resps[7]["status"] == "success" and resps[7]["data"]["status"] == "OK" and resps[7]["data"]["total"] == 8
    assert resps[8]["status"] == "success" and resps[8]["data"]["mathematical_verification"]["all_passed"] is True
    assert resps[9]["status"] == "success" and len(resps[9]["data"]["cleaned"]) == len(resps[9]["data"]["raw"])
    assert "cleaning_report" in resps[9]["data"] and "cleaning_residual" in resps[9]["data"]
