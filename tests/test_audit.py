import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import audit, session

RATE = 8000


def _write_capture(root, scenario, downs, ups, *, duration=1, offset=35, reliable=True):
    directory = root / scenario
    directory.mkdir()
    audio = np.zeros((RATE * duration, 2), dtype=np.int16)
    audio[0] = ord(scenario)
    for time, frequency in ((0.239, 2700), (0.351, 600)):
        pulse_times = np.arange(-24, 25) / RATE
        pulse = 12000 * np.cos(2 * np.pi * frequency * pulse_times) * np.hanning(len(pulse_times))
        frame = round(time * RATE)
        audio[frame - 24:frame + 25, 0] = pulse
        audio[frame - 24:frame + 25, 1] = -pulse
    wavfile.write(directory / "capture.wav", RATE, audio)
    (directory / "capture.json").write_text(json.dumps({
        "version": 1, "duration_s": duration, "scenario": scenario,
        "events_s": downs, "releases_s": ups,
    }))
    (directory / "analysis.json").write_text(json.dumps({
        "offset_ms": offset, "offset_reliable": reliable,
    }))
    return directory


@pytest.fixture
def captures(tmp_path):
    captures = [
        _write_capture(tmp_path, scenario, [0.2, 0.2, 0.5, 0.98], [0.32])
        for scenario in "ABCDE"
    ]
    return captures + [_write_capture(tmp_path, "F", [], [], offset=0, reliable=False)]


@pytest.fixture
def optional_validator(monkeypatch, tmp_path):
    # Exercise the shared schema using the A-F validator until session.py accepts G-I.
    adapted = tmp_path / "adapted-truth.json"

    def load(path, duration):
        truth = json.loads(path.read_text())
        if truth.get("scenario") not in ("G", "H", "I"):
            return session._load_session_truth(path, duration)
        adapted.write_text(json.dumps({**truth, "scenario": "A"}))
        return session._load_session_truth(adapted, duration)

    monkeypatch.setattr(audit, "_load_session_truth", load)


def test_audit_contract_and_training_isolation(captures, tmp_path, monkeypatch, optional_validator):
    hold_downs = [i * 1.2 + 0.1 for i in range(10)]
    strength_downs = [i * 0.09 + 0.1 for i in range(30)]
    captures.extend([
        _write_capture(tmp_path, "G", hold_downs, [time + 1 for time in hold_downs], duration=13),
        _write_capture(tmp_path, "H", strength_downs, [time + 0.02 for time in strength_downs], duration=3),
        _write_capture(tmp_path, "I", [0.2], [], duration=30),
    ])
    visited = []

    def predict_events(audio, rate, training):
        target = chr(round(float(audio[0, 0]) * 32768))
        visited.append(target)
        assert rate == RATE
        encoded = [chr(round(float(train[0, 0]) * 32768)) for train, _, _, _ in training]
        assert encoded == [name for name in "ABCDEF" if name != target]
        for name, (train, train_rate, downs, ups) in zip(encoded, training):
            assert train_rate == RATE
            assert downs == pytest.approx([] if name == "F" else [0.235, 0.235, 0.535])
            assert ups == pytest.approx([] if name == "F" else [0.355])
            train[0] = 0
            downs.clear()
        audio[0] = 0
        if target != "A":
            return {"down": [], "up": [], "other": []}
        return {"down": [0.255, 0.9], "up": [0.355], "other": [0.535]}

    monkeypatch.setattr("keyveil.press_release.predict_events", predict_events)
    output = tmp_path / "out"
    assert audit.main([*map(str, reversed(captures)), "--out", str(output)]) == 0
    assert visited == list("ABCDEFGHI")
    assert sorted(path.name for path in output.iterdir()) == [
        *[f"{scenario}.wav" for scenario in visited], "audit.json",
    ]
    results = json.loads((output / "audit.json").read_text())["sessions"]
    assert [item["scenario"] for item in results] == visited
    for item, source in zip(results, captures):
        scenario = item["scenario"]
        assert item["training_scenarios"] == [name for name in "ABCDEF" if name != scenario]
        assert (output / f"{scenario}.wav").read_bytes() == (source / "capture.wav").read_bytes()

    a = results[0]
    assert a["offset_ms"] == 35 and a["offset_reliable"] is True
    assert [a["raw_metrics"][key] for key in ("tp", "fp", "fn")] == [0, 3, 5]
    assert [a["offset_metrics"][key] for key in ("tp", "fp", "fn")] == [2, 1, 3]
    assert a["other_candidates"] == 1
    first, duplicate, up, silent, outside = a["events"]
    assert first["time_s"] == duplicate["time_s"] == pytest.approx(0.235)
    assert {first["matched"], duplicate["matched"]} == {True, False}
    assert first["overlap"] and duplicate["overlap"] and not up["overlap"]
    assert first["kind"] == duplicate["kind"] == "down" and up["kind"] == "up"
    assert first["lag_ms"] == pytest.approx(4, abs=1.5)
    assert first["raw_lag_ms"] == pytest.approx(first["lag_ms"] + 35)
    assert first["rms_dbfs"] < 0 and 0.95 < first["high_fraction"] <= 1
    assert first["spectral_centroid_hz"] == pytest.approx(2700, abs=120)
    assert 0 <= up["high_fraction"] < 0.05
    assert up["spectral_centroid_hz"] == pytest.approx(600, abs=120)
    assert not silent["matched"]
    assert outside["time_s"] == 1 and outside["in_bounds"] is False
    for event in (silent, outside):
        assert all(event[field] is None for field in audit.ACOUSTIC_FIELDS)
    assert all(event["group"] is None for event in a["events"])
    assert a["distributions"]["down/unmatched"]["high_fraction"]["count"] == 1
    assert results[5]["events"] == []
    assert results[5]["offset_reliable"] is False
    for kind in ("down", "up"):
        groups = [event["group"] for event in results[7]["events"] if event["kind"] == kind]
        assert groups == ["weak"] * 10 + ["normal"] * 10 + ["strong"] * 10


def test_h_grouping_requires_both_complete_counts(tmp_path, optional_validator, monkeypatch):
    path = _write_capture(tmp_path, "H", [0.2] * 30, [0.3] * 29)
    monkeypatch.setattr(audit, "_predict", lambda *_: {"down": [], "up": [], "other": []})
    events = audit._audit_capture(audit._load_capture(path), [])["events"]
    assert len(events) == 59 and all(event["group"] is None for event in events)


def test_nearest_peak_and_negative_alignment_boundary(tmp_path, monkeypatch):
    path = _write_capture(tmp_path, "A", [0.01, 0.284], [], offset=-35)
    audio = np.zeros((RATE, 1), dtype=np.int16)
    audio[round(0.244 * RATE), 0] = 2000
    audio[round(0.263 * RATE), 0] = 26000
    wavfile.write(path / "capture.wav", RATE, audio)
    monkeypatch.setattr(audit, "_predict", lambda *_: {"down": [0.0], "up": [], "other": []})
    result = audit._audit_capture(audit._load_capture(path), [])
    outside, nearest = result["events"]
    assert outside["time_s"] == 0.0 and outside["in_bounds"] is False
    assert outside["lag_ms"] is None and outside["matched"] is False
    assert result["offset_metrics"]["tp"] == 0
    assert result["offset_metrics"]["fn"] == 2
    assert nearest["lag_ms"] == pytest.approx(-5, abs=0.5)
    assert nearest["raw_lag_ms"] == pytest.approx(-40, abs=0.5)


@pytest.mark.parametrize("invalid, error, message", [
    ("missing", ValueError, "exactly one session"),
    ("scenario", ValueError, "at most one"),
    ("audio", ValueError, "duplicate audio"),
    ("output", FileExistsError, "already exists"),
])
def test_rejects_invalid_inputs_before_prediction(
    captures, tmp_path, monkeypatch, optional_validator, invalid, error, message,
):
    output = tmp_path / "out"
    if invalid == "missing":
        captures.pop()
    elif invalid == "scenario":
        extra = _write_capture(tmp_path, "G", [], [])
        captures.extend([extra, extra])
    elif invalid == "audio":
        extra = _write_capture(tmp_path, "I", [], [])
        shutil.copyfile(captures[0] / "capture.wav", extra / "capture.wav")
        captures.append(extra)
    else:
        output.mkdir()
        (output / "audit.json").write_text("keep")
    monkeypatch.setattr(audit, "_predict", lambda *_: pytest.fail("invalid input reached predictor"))
    with pytest.raises(error, match=message):
        audit.run_audit(captures, output)
    if invalid == "output":
        assert (output / "audit.json").read_text() == "keep"
    else:
        assert not output.exists()


def test_module_entry_point_with_fixed_predictor(captures, tmp_path):
    output = tmp_path / "out"
    subprocess.run(
        [sys.executable, "-m", "keyveil.audit", *map(str, captures), "--out", str(output)],
        cwd=Path(audit.__file__).resolve().parents[1], check=True, capture_output=True, text=True,
    )
    results = json.loads((output / "audit.json").read_text())["sessions"]
    assert [result["scenario"] for result in results] == list("ABCDEF")
    assert all(set(result["raw_metrics"]) >= {"tp", "fp", "fn"} for result in results)
