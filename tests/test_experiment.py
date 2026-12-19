import json
import shutil
import sys
from types import ModuleType

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import dsp, experiment

RATE = 8000


@pytest.fixture
def sessions(tmp_path):
    paths = []
    for index, scenario in enumerate("ABCDEF"):
        directory = tmp_path / scenario
        directory.mkdir()
        audio = np.zeros((RATE, 2), dtype=np.int16)
        audio[0] = index + 1
        for frame in (202 * 8, 232 * 8):
            burst = 6000 * np.sin(2 * np.pi * 2800 * np.arange(32) / RATE)
            audio[frame : frame + len(burst), 0] = burst
        wavfile.write(directory / "capture.wav", RATE, audio)
        truth = {
            "version": 1, "duration_s": 1.0, "scenario": scenario,
            "events_s": [0.2] if scenario != "F" else [],
            "releases_s": [0.23] if scenario != "F" else [],
        }
        analysis = {"offset_ms": 2.0 if scenario != "F" else 0, "offset_reliable": scenario != "F"}
        (directory / "capture.json").write_text(json.dumps(truth))
        (directory / "analysis.json").write_text(json.dumps(analysis))
        paths.append(directory)
    return paths


def test_cli_holds_out_each_session_and_writes_comparisons(sessions, tmp_path, monkeypatch):
    visited = []
    predictor = ModuleType("keyveil.press_release")

    def predict_events(audio, rate, training):
        assert audio.dtype == np.float32 and audio.shape == (RATE, 2)
        assert rate == RATE
        target = int(audio[0, 0] * 32768)
        visited.append(target)
        assert [int(a[0, 0] * 32768) for a, _, _, _ in training] == [
            i for i in range(1, 7) if i != target
        ]
        for training_audio, training_rate, downs, ups in training:
            assert training_rate == RATE
            if training_audio[0, 0] * 32768 == 6:
                assert downs == ups == []
            else:
                assert downs == pytest.approx([0.202])
                assert ups == pytest.approx([0.232])
        if target == 6:
            return {"down": [], "up": [], "other": [0.202]}
        return {"down": [0.232, 0.7], "up": [0.202], "other": [0.5]}

    predictor.predict_events = predict_events
    monkeypatch.setitem(sys.modules, predictor.__name__, predictor)
    output = tmp_path / "out"
    assert experiment.main([*map(str, reversed(sessions)), "--out", str(output)]) == 0
    assert visited == list(range(1, 7))

    results = json.loads((output / "summary.json").read_text())["sessions"]
    assert [item["scenario"] for item in results] == list("ABCDEF")
    for path, item in zip(sessions, results):
        files = output / item["scenario"]
        assert {file.name for file in files.iterdir()} == {
            "original.wav", "baseline.wav", "add.wav", "model.wav",
        }
        original_rate, original = wavfile.read(files / "original.wav")
        assert original_rate == RATE
        assert np.array_equal(original, wavfile.read(path / "capture.wav")[1])
        for name in ("baseline", "add", "model"):
            rate, processed = wavfile.read(files / f"{name}.wav")
            assert rate == RATE and processed.dtype == np.int16
            assert processed.shape == original.shape
        assert item["duration_s"] == 1.0
        assert item["model"]["other_candidates"] == 1
        expected_baseline, _ = dsp.process(original.astype(np.float32) / 32768, RATE)
        np.testing.assert_array_equal(
            wavfile.read(files / "baseline.wav")[1], experiment._pcm16(expected_baseline),
        )
        if item["scenario"] == "F":
            assert (item["downs"], item["ups"], item["offset_ms"], item["offset_reliable"]) == (0, 0, 0.0, False)
            for name in ("precision", "recall", "f1", "highband_db"):
                assert item["model"][name] is None
            assert item["baseline"]["highband_db"] is None
            assert item["model"]["changed_pct"] == item["model"]["delta_rms"] == 0
            for name in ("add", "model"):
                np.testing.assert_array_equal(wavfile.read(files / f"{name}.wav")[1], original)
            continue

        assert (item["downs"], item["ups"], item["offset_ms"], item["offset_reliable"]) == (1, 1, 2.0, True)
        baseline, model = item["baseline"], item["model"]
        assert (baseline["tp"], baseline["down_hits"], baseline["up_hits"]) == (2, 1, 1)
        assert (model["tp"], model["fp"], model["fn"]) == (2, 1, 0)
        assert (model["down_hits"], model["up_hits"]) == (1, 1)
        assert (model["precision"], model["recall"], model["f1"]) == (2 / 3, 1, 0.8)
        assert (model["correct_class"], model["wrong_class"]) == (0, 2)
        assert model["confusion"] == {"down": {"down": 0, "up": 1}, "up": {"down": 1, "up": 0}}
        assert baseline["highband_db"] < 0 and model["highband_db"] < 0
        added = wavfile.read(files / "add.wav")[1]
        replaced = wavfile.read(files / "model.wav")[1]
        assert model["changed_pct"] == pytest.approx(100 * np.any(replaced != original, axis=1).mean())
        assert model["delta_rms"] == pytest.approx(np.sqrt(np.mean(((replaced.astype(float) - original) / 32768) ** 2)))
        np.testing.assert_array_equal(added[3900:4200], original[3900:4200])
        np.testing.assert_array_equal(replaced[3900:4200], original[3900:4200])
        np.testing.assert_array_equal(added[5600:], replaced[5600:])
        assert np.any(added[5600:] != original[5600:])


@pytest.mark.parametrize("invalid, message", [
    ("count", "exactly one session"),
    ("scenario", "exactly one session"),
    ("audio", "duplicate audio"),
    ("cache", "offset_reliable"),
    ("offset", "offset_ms"),
    ("output", "already exists"),
])
def test_rejects_invalid_experiment_before_predicting(sessions, tmp_path, invalid, message):
    output = tmp_path / "out"
    if invalid == "count":
        sessions.pop()
    elif invalid == "scenario":
        sessions[-1] = sessions[0]
    elif invalid == "audio":
        shutil.copyfile(sessions[0] / "capture.wav", sessions[1] / "capture.wav")
    elif invalid in ("cache", "offset"):
        analysis = {"offset_ms": float("inf"), "offset_reliable": invalid == "offset" or "false"}
        (sessions[0] / "analysis.json").write_text(json.dumps(analysis))
    else:
        output.mkdir()

    def unexpected_prediction(*args):
        pytest.fail("invalid sessions must be rejected before prediction")

    with pytest.raises((ValueError, FileExistsError), match=message):
        experiment.run_experiment(sessions, output, unexpected_prediction)
    assert output.exists() == (invalid == "output")


def test_joint_matching_and_overlap(sessions):
    session = experiment._load_session(sessions[0])
    metrics = experiment._timing_metrics(session, [(0.217, "up")], classified=True)
    assert (metrics["tp"], metrics["fn"], metrics["up_hits"] + metrics["down_hits"]) == (1, 1, 1)
    audio = np.zeros((RATE, 2), dtype=np.float32)
    audio[4000] = 1
    add, model, attenuated = experiment._model_audio(audio, RATE, [4000] * 50)
    _, _, single = experiment._model_audio(audio, RATE, [4000])
    assert 0 < attenuated[4000, 0] <= single[4000, 0] < 1
    assert max(np.abs(add).max(), np.abs(model).max()) <= 1
    np.testing.assert_array_equal(
        experiment._model_audio(audio, RATE, [4000] * 50)[1], model,
    )
