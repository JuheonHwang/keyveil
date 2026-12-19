import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, truth, baseline, calibrated, tolerance=10):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({
        "truth": truth,
        "offset_ms": 45,
        "tolerance_ms": tolerance,
        "detectors": {"baseline": {"events_s": baseline},
                      "calibrated": {"events_s": calibrated}},
    }))
    return subprocess.run([sys.executable, str(ROOT / "tools/consensus.py"), str(path)],
                          cwd=tmp_path, capture_output=True, text=True)


def test_agreement_is_one_to_one_and_scores_shifted_truth(tmp_path):
    result = run_cli(tmp_path, {"events_s": [1.045, 2.045],
                               "original_events_s": [1.0, 2.0]},
                     [1.045, 1.049, 2.05, 3.0], [1.046, 2.055], 10)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["consensus"]["n_events"] == 2
    assert (data["consensus"]["tp"], data["consensus"]["fp"], data["consensus"]["fn"]) == (2, 0, 0)
    assert data["consensus"]["f1"] == 1
    assert data["consensus"]["median_abs_error_ms"] == pytest.approx(2.5)
    assert data["baseline"]["fp"] == 2
    assert data["calibrated"]["tp"] == 2


def test_empty_truth_and_no_agreement(tmp_path):
    result = run_cli(tmp_path, {"events_s": []}, [1.0], [2.0])
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["baseline"]["fp"] == 1
    assert data["consensus"] == {"n_events": 0, "tp": 0, "fp": 0, "fn": 0,
                                 "precision": None, "recall": None, "f1": None,
                                 "median_abs_error_ms": None}


def test_missing_truth_or_calibrated_rejected(tmp_path):
    result = run_cli(tmp_path, None, [], [])
    assert result.returncode == 2 and not result.stdout
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"truth": {"events_s": []}, "tolerance_ms": 30,
                                "detectors": {"baseline": {"events_s": []}}}))
    result = subprocess.run([sys.executable, str(ROOT / "tools/consensus.py"), str(path)],
                            capture_output=True, text=True)
    assert result.returncode == 2 and not result.stdout
