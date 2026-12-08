"""Integration tests untuk Python backend JSON protocol (Phase W4)."""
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
        text=True, capture_output=True, timeout=60,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    return [json.loads(l) for l in lines]


def test_backend_worker_valid_and_invalid_requests():
    reqs = [
        json.dumps({"request_id": "ping-1", "action": "ping", "parameters": {}}),
        json.dumps({"request_id": "sum-1", "action": "get_dataset_summary", "parameters": {}}),
        json.dumps({"request_id": "filt-1", "action": "run_filter",
                    "parameters": {"recording_id": "20211210-anqi-100ppm-1", "channel": "G01",
                                   "method": "savgol", "window_length": 21, "polyorder": 2}}),
        "{not valid json",
        json.dumps({"request_id": "bad-rec", "action": "get_recording", "parameters": {"recording_id": "NOPE"}}),
        json.dumps({"request_id": "bad-ch", "action": "run_filter",
                    "parameters": {"recording_id": "20211210-anqi-100ppm-1", "channel": "Z99", "method": "median"}}),
        json.dumps({"request_id": "bad-act", "action": "does_not_exist", "parameters": {}}),
    ]
    resps = _run_worker(reqs)
    assert len(resps) == len(reqs)

    assert resps[0]["request_id"] == "ping-1" and resps[0]["status"] == "success"
    assert resps[1]["data"]["summary"]["total_files"] == 419
    assert resps[2]["status"] == "success"
    assert len(resps[2]["data"]["raw"]) == len(resps[2]["data"]["filtered"])
    assert resps[3]["status"] == "error" and resps[3]["error"]["code"] == "INVALID_JSON"
    assert resps[4]["status"] == "error" and resps[4]["error"]["code"] == "NOT_FOUND"
    assert resps[5]["status"] == "error" and resps[5]["error"]["code"] == "INVALID_CHANNEL"
    assert resps[6]["status"] == "error" and resps[6]["error"]["code"] == "UNKNOWN_ACTION"
