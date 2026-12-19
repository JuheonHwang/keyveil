import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import session

DETECTORS = ("baseline", "flux", "adaptive", "neural")
DOWNS = [0.30, 0.63, 1.12, 1.51, 2.21, 2.72]


@pytest.fixture
def capture(tmp_path):
    wav = tmp_path / "capture.wav"
    wavfile.write(wav, 16_000, np.zeros(48_000, dtype=np.int16))
    truth = tmp_path / "truth.json"

    def write(downs, **extra):
        doc = {"version": 1, "duration_s": 3.0, "events_s": downs, **extra}
        truth.write_text(json.dumps(doc), encoding="utf-8")
        return wav, truth

    return write


def mock_detections(monkeypatch, baseline, **others):
    monkeypatch.setattr(
        session, "default_detect_all",
        lambda audio, rate: dict.fromkeys(DETECTORS, baseline) | others,
    )


@pytest.mark.parametrize("delay", [0.074, -0.057, 0.0])
def test_shared_signed_offset_with_jitter_and_missing_detections(capture, monkeypatch, delay):
    paths = capture(DOWNS, releases_s=[], scenario="B")
    original_truth = paths[1].read_bytes()
    baseline = sorted([
        t + delay + error
        for t, error in zip(DOWNS[:-1], [-0.006, 0.004, -0.002, 0.001, 0.003])
    ] + [0.92, 2.93])
    flux = [t + delay for t in DOWNS]
    mock_detections(monkeypatch, baseline, flux=flux, neural=[])
    result = session.analyze_session(*paths)

    assert paths[1].read_bytes() == original_truth
    assert result["offset_reliable"] is True
    assert result["offset_ms"] == pytest.approx(delay * 1000, abs=3)
    entries = result["detectors"]
    assert set(entries) == set(DETECTORS)
    assert entries["baseline"]["fp_s"] == [0.92, 2.93]
    assert entries["baseline"]["fn_s"] == pytest.approx([DOWNS[-1] + delay], abs=0.003)
    assert entries["flux"]["metrics"]["tp"] == len(DOWNS)
    assert entries["flux"]["metrics"]["median_abs_error_ms"] <= 3
    assert entries["neural"]["metrics"]["precision"] is None
    json.dumps(result, allow_nan=False)


def test_release_markers_are_aligned_one_to_one_and_still_false_positives(capture, monkeypatch):
    paths = capture(DOWNS, releases_s=[0.325, 0.8, 1.3], scenario="A")
    baseline = [t + 0.052 for t in DOWNS]
    flux = sorted(baseline + [0.845, 0.853, 1.372, 2.95])
    mock_detections(monkeypatch, baseline, flux=flux)

    result = session.analyze_session(*paths)
    entry = result["detectors"]["flux"]
    assert result["offset_ms"] == pytest.approx(52)
    assert entry["release_s"] == [0.853, 1.372]
    assert entry["fp_s"] == [0.845, 0.853, 1.372, 2.95]
    assert entry["fn_s"] == []
    assert entry["metrics"] == {
        "precision": 0.6, "recall": 1.0, "f1": 0.75,
        "median_abs_error_ms": pytest.approx(0), "tp": 6, "fp": 4, "fn": 0,
    }


@pytest.mark.parametrize("downs,peaks", [
    ([], [0.6]),
    ([0.3, 0.8], [0.35, 0.85]),
    (DOWNS, sorted([t + d for t in DOWNS for d in (-0.042, 0.069)])),
    (DOWNS, [0.05, 0.9, 1.85, 2.50, 2.90]),
])
def test_unreliable_offsets_fall_back_to_zero(capture, monkeypatch, downs, peaks):
    mock_detections(monkeypatch, peaks, neural=[])
    result = session.analyze_session(*capture(downs))
    assert result["offset_reliable"] is False
    assert result["offset_ms"] == 0
    if not downs:
        entry = result["detectors"]["baseline"]
        assert entry["fp_s"] == peaks
        assert entry["release_s"] == entry["fn_s"] == []
        assert entry["metrics"] == {
            "precision": 0, "recall": None, "f1": 0, "median_abs_error_ms": None,
            "tp": 0, "fp": 1, "fn": 0,
        }
        assert result["detectors"]["neural"]["metrics"]["f1"] is None


@pytest.mark.parametrize("fields", [
    {"releases_s": []},
    {"scenario": "B"},
    {"releases_s": [], "scenario": "AB"},
    {"releases_s": [], "scenario": "J"},
    {"releases_s": [0.8, 0.3], "scenario": "B"},
])
def test_extended_truth_validation(capture, fields):
    with pytest.raises(ValueError):
        session.analyze_session(*capture(DOWNS, **fields))


@pytest.mark.parametrize("scenario", list("ABCDEFGHI"))
def test_analyzes_each_scenario(capture, monkeypatch, scenario):
    downs, releases = [0.3], [1.3]
    mock_detections(monkeypatch, downs + releases)
    result = session.analyze_session(*capture(downs, releases_s=releases, scenario=scenario))
    baseline = result["detectors"]["baseline"]
    assert baseline["metrics"]["tp"] == 1
    assert baseline["release_s"] == releases


def test_dense_component_keeps_cardinality_without_dense_assignment(capture, monkeypatch):
    count = 1000
    paths = capture([0.5] * count, releases_s=[0.5], scenario="C")
    mock_detections(monkeypatch, [0.5] * (count + 1))

    def guarded_match(labels, peaks, tolerance_s):
        assert len(labels) * len(peaks) <= session.MAX_ASSIGNMENT_CELLS
        return real_match(labels, peaks, tolerance_s)

    real_match = session.match_events
    monkeypatch.setattr(session, "match_events", guarded_match)
    result = session.analyze_session(*paths)
    entry = result["detectors"]["baseline"]
    assert entry["metrics"]["tp"] == count
    assert entry["release_s"] == entry["fp_s"] == [0.5]


def test_legacy_cli_emits_only_json(capture):
    paths = capture(DOWNS)
    rate = 16_000
    rng = np.random.default_rng(72)
    audio = rng.normal(0, 0.0001, 3 * rate).astype(np.float32)
    for t in DOWNS:
        i = round((t + 0.054) * rate)
        audio[i:i + 96] += rng.normal(0, 0.45, 96) * np.hanning(96)
    wavfile.write(paths[0], rate, audio)

    result = subprocess.run(
        [sys.executable, "-m", "keyveil.session", *map(str, paths)],
        check=True, capture_output=True, text=True,
    )
    assert result.stderr == ""
    analysis = json.loads(result.stdout)
    assert analysis["offset_ms"] == pytest.approx(54, abs=6)
    assert analysis["offset_reliable"] is True
    assert set(analysis["detectors"]) == set(DETECTORS)
    assert all(entry["release_s"] == [] for entry in analysis["detectors"].values())
    assert analysis["detectors"]["baseline"]["metrics"]["tp"] == len(DOWNS)
