import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "release_check.py"
DETECTORS = ("baseline", "flux", "adaptive", "neural")


def write_session(path, scenario, *, duration=4, offset=0, releases=(), baseline=None):
    path.mkdir()
    capture = {
        "version": 1, "duration_s": duration, "events_s": [], "releases_s": releases,
        "scenario": scenario,
    }
    entries = dict.fromkeys(DETECTORS, (0, (), 0, ()))
    if baseline is not None:
        entries["baseline"] = baseline
    analysis = {
        "offset_ms": offset,
        "offset_reliable": False,
        "detectors": {
            name: {
                "metrics": {"tp": tp, "fp": len(fps), "fn": fn},
                "fp_s": fps, "fn_s": [], "release_s": matches,
            }
            for name, (tp, fps, fn, matches) in entries.items()
        },
    }
    for filename, value in (("capture.json", capture), ("analysis.json", analysis)):
        (path / filename).write_text(json.dumps(value), encoding="utf-8")
    return path


def run_cli(*sessions):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, sessions)], cwd=sessions[0].parent,
        capture_output=True, text=True, check=False,
    )


def test_micro_counts_release_matches_and_noise_controls(tmp_path):
    a = write_session(
        tmp_path / "private-slow", "A", offset=50, releases=(0.95, 3.99),
        baseline=(2, (0.04, 0.98, 1.01), 1, (1.01,)),
    )
    b = write_session(tmp_path / "private-normal", "B", baseline=(1, (), 3, ()))
    e = write_session(
        tmp_path / "private-speech", "E", duration=1.5, baseline=(0, (0.3, 0.5), 0, ()),
    )
    f = write_session(
        tmp_path / "private-noise", "F", duration=2, baseline=(0, (0.5,), 0, ()),
    )
    result = run_cli(a, e, b, f)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert set(summary["detectors"]) == set(DETECTORS)
    assert len(result.stdout.splitlines()) == 1
    assert "private-" not in result.stdout
    assert not {"fp_s", "release_s", "releases_s", "id"} & set(result.stdout.split('"'))
    baseline = summary["detectors"]["baseline"]
    assert baseline["micro"] == {
        "tp": 3, "fp": 3, "fn": 4, "precision": 0.5, "recall": 3 / 7, "f1": 6 / 13,
    }
    assert baseline["observed"] == 1
    assert [s["scenario"] for s in baseline["sessions"]] == ["A", "B"]
    assert [s["observed"] for s in baseline["sessions"]] == [1, 0]
    assert summary["controls"] == {
        "E": {"duration_s": 1.5, "fp": dict.fromkeys(DETECTORS, 0) | {"baseline": 2}},
        "F": {"duration_s": 2, "fp": dict.fromkeys(DETECTORS, 0) | {"baseline": 1}},
    }
    flux = summary["detectors"]["flux"]
    assert flux["micro"] == {
        "tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None,
    }
    assert flux["observed"] == flux["null_mean"] == flux["null_q025"] == flux["null_q975"] == 0


def test_seeded_null_shifts_each_session_independently(tmp_path):
    sessions = [
        write_session(
            tmp_path / scenario, scenario, offset=100, releases=(0.9, 1.9),
            baseline=(0, (0.2, 3.2), 0, ()),
        )
        for scenario in "CD"
    ]
    result = run_cli(*sessions)
    assert result.returncode == 0, result.stderr
    assert result.stdout == run_cli(*sessions).stdout
    summary = json.loads(result.stdout)
    assert summary["trials"] == 1000
    baseline = summary["detectors"]["baseline"]
    assert baseline["observed"] == 0

    # A shift near 2.2 maps the two releases to both peaks, with one wrapping.
    rng = np.random.default_rng(0)
    expected = []
    for _ in sessions:
        shifts = rng.uniform(0.5, 3.5, 1000)
        single = (abs(shifts - 1.2) <= 0.02) | (abs(shifts - 3.2) <= 0.02)
        expected.append(single + 2 * (abs(shifts - 2.2) <= 0.02))
    assert all(sample.any() for sample in expected)
    total = expected[0] + expected[1]
    assert [s["null_mean"] for s in baseline["sessions"]] == [sample.mean() for sample in expected]
    assert baseline["null_mean"] == total.mean()
    assert [baseline["null_q025"], baseline["null_q975"]] == pytest.approx(
        np.quantile(total, [0.025, 0.975]),
    )


@pytest.mark.parametrize(
    "problem, message",
    [("count", "disagrees with release_s"), ("duration", "greater than 2"),
     ("analysis", "expected an object in analysis.json")],
)
def test_invalid_session_fails_without_partial_summary(tmp_path, problem, message):
    valid = write_session(tmp_path / "valid", "A")
    invalid = write_session(
        tmp_path / "private-invalid", "D", duration=2 if problem == "duration" else 4,
        releases=(1,), baseline=(0, (1,), 0, ()),
    )
    if problem == "analysis":
        (invalid / "analysis.json").write_text("null", encoding="utf-8")
    result = run_cli(valid, invalid)
    assert result.returncode == 2
    assert result.stdout == ""
    assert f"session 2:" in result.stderr and message in result.stderr
    assert "private-invalid" not in result.stderr
