import json
import shutil
import sys
from types import ModuleType

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import experiment, sweep

RATE = 8000
STRENGTHS = {"g00": 0.0, "g50": 0.5, "g80": 0.8, "g97": 0.97, "g100": 1.0}
METRICS = {
    "highband_db": -1.0,
    "matched_db": -2.0,
    "missed_db": None,
    "pattern_corr": 0.25,
    "outside_delta_dbfs": None,
}


@pytest.fixture
def sessions(tmp_path):
    paths = []
    for index, scenario in enumerate("ABCDEF", 1):
        path = tmp_path / scenario
        path.mkdir()
        audio = np.zeros((RATE, 2), dtype=np.int16)
        audio[0] = index
        audio[1616:1648, 0] = 12000 * np.sin(2 * np.pi * 2800 * np.arange(32) / RATE)
        audio[3456:3488, 1] = audio[1616:1648, 0] // 2
        wavfile.write(path / "capture.wav", RATE, audio)
        (path / "capture.json").write_text(json.dumps({
            "version": 1, "duration_s": 1.0, "scenario": scenario,
            "events_s": [0.43] if scenario != "F" else [],
            "releases_s": [0.2] if scenario != "F" else [],
        }))
        (path / "analysis.json").write_text(json.dumps({
            "offset_ms": 2.0, "offset_reliable": True,
        }))
        paths.append(path)
    return paths


def stub_impact(monkeypatch, measure):
    impact = ModuleType("keyveil.impact")
    impact.measure = measure
    monkeypatch.setitem(sys.modules, impact.__name__, impact)


def test_sweep_cli_holds_out_sessions_and_reuses_predictions(sessions, tmp_path, monkeypatch):
    visited = []
    measured = []

    def predict(audio, rate, training):
        index = int(audio[0, 0] * 32768)
        visited.append(index)
        assert rate == RATE
        assert [int(samples[0, 0] * 32768) for samples, _, _, _ in training] == [
            other for other in range(1, 7) if other != index
        ]
        for samples, sample_rate, downs, ups in training:
            assert sample_rate == RATE
            if samples[0, 0] * 32768 == 6:
                assert downs == ups == []
            else:
                assert downs == pytest.approx([0.432])
                assert ups == pytest.approx([0.202])
        audio[:] = 0
        return {"down": [0.432] if index < 6 else [], "up": [0.202] if index < 6 else [],
                "other": [0.6]}

    def measure(original, attenuated, rendered, rate, labels, predictions):
        index = int(original[0, 0] * 32768)
        measured.append((index, original, attenuated, rendered))
        assert rate == RATE
        expected = [0.202, 0.432] if index < 6 else []
        assert labels == predictions == expected
        for audio in (original, attenuated, rendered):
            assert audio.shape == (RATE, 1)
            assert np.issubdtype(audio.dtype, np.floating)
            assert np.abs(audio).max() <= 1
        return METRICS if index < 6 else dict.fromkeys(METRICS)

    monkeypatch.setattr(experiment, "_predict", predict)
    stub_impact(monkeypatch, measure)
    output = tmp_path / "out"
    assert sweep.main([*map(str, reversed(sessions)), "--out", str(output)]) == 0
    assert visited == list(range(1, 7))
    assert [index for index, *_ in measured] == list(np.repeat(visited, len(STRENGTHS)))
    assert {item.name for item in output.iterdir()} == {"summary.json", *"ABCDEF"}

    expected_summary = []
    for index, path in enumerate(sessions):
        directory = output / path.name
        assert {item.name for item in directory.iterdir()} == {
            "original.wav", *(f"{name}.wav" for name in STRENGTHS),
        }
        original = wavfile.read(path / "capture.wav")[1].astype(np.float32) / 32768
        frames = [1616, 3456] if path.name != "F" else []
        add, model, _ = experiment._model_audio(original, RATE, frames)
        expected_audio = {"original": original, "g00": add, "g97": model}
        for name in ("original", *STRENGTHS):
            rate, audio = wavfile.read(directory / f"{name}.wav")
            assert rate == RATE and audio.shape == (RATE,) and audio.dtype == np.int16
            if name in expected_audio:
                expected = experiment._pcm16(expected_audio[name].mean(axis=1))
                np.testing.assert_array_equal(audio, expected)
        calls = measured[index * len(STRENGTHS) : (index + 1) * len(STRENGTHS)]
        for (_, source, attenuated, rendered), name in zip(calls, STRENGTHS):
            np.testing.assert_array_equal(source[:, 0], original.mean(axis=1))
            np.testing.assert_array_equal(
                wavfile.read(directory / f"{name}.wav")[1], experiment._pcm16(rendered[:, 0]),
            )
            if name == "g00" or not frames:
                np.testing.assert_array_equal(source, attenuated)
        if frames:
            residuals = [np.linalg.norm(attenuated - source) for _, source, attenuated, _ in calls]
            assert residuals[0] == 0
            assert np.all(np.diff(residuals) > 0)
            for _, source, attenuated, rendered in calls:
                # Tap residuals include float32 rounding from the g00 mix and downmix.
                np.testing.assert_allclose(
                    rendered - attenuated, calls[0][3] - source,
                    rtol=0, atol=np.finfo(np.float32).eps,
                )
        metrics = METRICS if frames else dict.fromkeys(METRICS)
        expected_summary.append({
            "scenario": path.name, "duration_s": 1.0,
            "variants": {name: {"strength": strength, **metrics} for name, strength in STRENGTHS.items()},
        })
    assert json.loads((output / "summary.json").read_text()) == {"sessions": expected_summary}


def test_g00_matches_experiment_add_for_long_mono_audio(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    audio = rng.integers(-16000, 16001, (12 * RATE, 1), dtype=np.int16).astype(np.float32) / 32768
    frames = list(range(800, len(audio), 400))
    times = [frame / RATE for frame in frames]
    target = experiment.Session("A", audio, RATE, times, [], 0.0, True)
    monkeypatch.setattr(experiment, "_predict", lambda *args: {"down": times, "up": [], "other": []})
    measured = []

    def measure(original, attenuated, rendered, rate, labels, predictions):
        measured.append(rendered)
        return METRICS

    output = tmp_path / "A"
    sweep._run_fold(target, [], output, measure)

    add, _, _ = experiment._model_audio(audio, RATE, frames)
    expected = tmp_path / "add.wav"
    wavfile.write(expected, RATE, experiment._pcm16(add[:, 0]))
    assert (output / "g00.wav").read_bytes() == expected.read_bytes()
    np.testing.assert_array_equal(measured[0], add)


def test_sweep_validates_duplicate_audio_before_rendering(sessions, tmp_path):
    shutil.copyfile(sessions[0] / "capture.wav", sessions[1] / "capture.wav")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="duplicate audio in scenarios A and B"):
        sweep.run_sweep(sessions, output)
    assert not output.exists()


def test_sweep_cleans_up_partial_output(sessions, tmp_path, monkeypatch):
    output = tmp_path / "out"

    def measure(*args):
        assert (output / "A" / "original.wav").is_file()
        raise ValueError("measurement failed")

    monkeypatch.setattr(experiment, "_predict", lambda *args: {"down": [], "up": [], "other": []})
    stub_impact(monkeypatch, measure)
    with pytest.raises(ValueError, match="measurement failed"):
        sweep.run_sweep(sessions, output)
    assert not output.exists()
