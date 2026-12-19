import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil.detectors import detect_all
from keyveil.dsp import _event_frames


METHODS = ["baseline", "flux", "adaptive", "neural"]


@pytest.mark.parametrize("sr", [16_000, 44_100, 48_000])
def test_single_sample_quiet_clicks_on_separate_channels(sr):
    audio = np.zeros((sr // 2, 2), dtype=np.float32)
    frames = np.rint(np.array([0.12, 0.23, 0.37]) * sr).astype(int)
    audio[frames, [0, 1, 0]] = [0.006, -0.006, 0.08]
    original = audio.copy()

    detected = detect_all(audio, sr)

    assert list(detected) == METHODS
    assert detected["baseline"] == [frame / sr for frame in _event_frames(audio, sr)]
    assert detected["baseline"] == pytest.approx([frames[-1] / sr], abs=0.001)
    for method in ("flux", "adaptive", "neural"):
        assert detected[method] == pytest.approx(frames / sr, abs=0.003)
    np.testing.assert_array_equal(audio, original)


@pytest.mark.parametrize("frequency", [400, 2437, 7200])
def test_sustained_tones_are_not_onsets(frequency):
    sr = 44_100
    time = np.arange(sr + 13) / sr
    tone = (0.8 * np.sin(2 * np.pi * frequency * time + 0.53)).astype(np.float32)
    assert detect_all(tone[:, None], sr) == dict.fromkeys(METHODS, [])


@pytest.mark.parametrize("length", [0, 1, 4, 100, 1024])
def test_silent_short_input(length):
    assert detect_all(np.zeros((length, 1), dtype=np.float32), 24_000) == dict.fromkeys(METHODS, [])


def test_fixture_cli_is_repeatable_and_frame_aligned(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    command = [sys.executable, "-m", "keyveil.detectors"]
    for directory in (first, second):
        subprocess.run([*command, str(directory)], check=True)
        assert sorted(path.name for path in directory.iterdir()) == ["capture.json", "capture.wav"]
    for filename in ("capture.json", "capture.wav"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()

    duplicate = subprocess.run([*command, str(first)], capture_output=True, text=True)
    assert duplicate.returncode != 0
    assert "already exists" in duplicate.stderr
    assert (first / "capture.wav").read_bytes() == (second / "capture.wav").read_bytes()

    sr, audio = wavfile.read(first / "capture.wav")
    assert audio.ndim == 1
    assert audio.dtype == np.int16
    truth = json.loads((first / "capture.json").read_text())
    assert set(truth) == {"version", "duration_s", "events_s"}
    assert truth["version"] == 1
    assert truth["duration_s"] == len(audio) / sr
    events = truth["events_s"]
    assert len(events) == 7
    assert events == sorted(set(events))
    for seconds in events:
        frame = round(seconds * sr)
        assert seconds == frame / sr
        onset_step = abs(int(audio[frame]) - int(audio[frame - 1]))
        prior_step = abs(int(audio[frame - 1]) - int(audio[frame - 2]))
        assert onset_step > 3 * prior_step

    normalized = audio[:, None].astype(np.float32) / 32768
    detected = detect_all(normalized, sr)
    assert detect_all(normalized, sr) == detected
    for method in ("flux", "neural"):
        assert detected[method] == pytest.approx(events, abs=0.003)
