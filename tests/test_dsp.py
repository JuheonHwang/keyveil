import numpy as np
import pytest

from keyveil.dsp import process


SR = 48_000


def _recording(channels):
    time = np.arange(SR) / SR
    speech_like = (
        0.12 * np.sin(2 * np.pi * 180 * time)
        + 0.045 * np.sin(2 * np.pi * 430 * time)
        + 0.018 * np.sin(2 * np.pi * 2200 * time)
    ) * (0.8 + 0.2 * np.sin(2 * np.pi * 3 * time))
    background = (speech_like[:, None] * [1, 0.65][:channels]).astype(np.float32)
    audio = background.copy()
    frames = np.array([0.17, 0.38, 0.426, 0.81]) * SR
    frames = np.rint(frames).astype(int)
    tick_time = np.arange(round(0.003 * SR)) / SR
    tick = 0.48 * np.cos(2 * np.pi * 7200 * tick_time) * np.exp(-tick_time / 0.0007)
    for i, frame in enumerate(frames):
        audio[frame : frame + len(tick), i % channels] += tick
    return audio, background, frames


@pytest.mark.parametrize("mode", ["replace", "add"])
@pytest.mark.parametrize("length", [0, 1, SR // 5])
def test_silence_is_unchanged(mode, length):
    audio = np.zeros((length, 2), dtype=np.float32)
    output, count = process(audio, SR, mode=mode)
    assert count == 0
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, audio)


@pytest.mark.parametrize("channels", [1, 2])
def test_replacement_reduces_click_residual_at_original_times(channels):
    audio, background, frames = _recording(channels)
    original = audio.copy()
    replaced, count = process(audio, SR)
    added, add_count = process(audio, SR, mode="add")
    assert count == add_count == len(frames)
    assert replaced.dtype == added.dtype == np.float32
    assert replaced.shape == added.shape == audio.shape
    np.testing.assert_array_equal(audio, original)

    sustained, sustained_count = process(background, SR)
    assert sustained_count == 0
    np.testing.assert_array_equal(sustained, background)

    synthetic = added - audio
    residual = replaced - synthetic - background
    untouched = np.ones(len(audio), dtype=bool)
    for frame in frames:
        click = slice(frame, frame + round(0.003 * SR))
        assert np.linalg.norm(residual[click]) < 0.25 * np.linalg.norm(
            (audio - background)[click]
        )
        tap = slice(frame - round(0.002 * SR), frame + round(0.002 * SR))
        assert np.max(np.abs(synthetic[tap])) > 0.025
        untouched[frame - round(0.004 * SR) : frame + round(0.022 * SR)] = False
    np.testing.assert_array_equal(replaced[untouched], background[untouched])
    np.testing.assert_array_equal(added[untouched], background[untouched])


def test_seeds_repeat_and_change_only_the_synthetic_taps():
    audio, _, frames = _recording(1)
    first, first_count = process(audio, SR, seed=17)
    repeat, repeat_count = process(audio, SR, seed=17, mode="replace")
    other, other_count = process(audio, SR, seed=18)
    assert first_count == repeat_count == other_count == len(frames)
    np.testing.assert_array_equal(first, repeat)
    assert not np.array_equal(first, other)
    added_first, _ = process(audio, SR, seed=17, mode="add")
    added_other, _ = process(audio, SR, seed=18, mode="add")
    np.testing.assert_allclose(first - other, added_first - added_other, atol=1e-7)


def test_click_near_block_boundary_is_counted_once():
    audio = np.zeros((10 * SR + 60, 1), dtype=np.float32)
    audio[10 * SR - 1, 0] = 0.7
    result, count = process(audio, SR)
    assert count == 1
    assert result.shape == audio.shape
    assert abs(result[10 * SR - 1, 0]) < 0.2


@pytest.mark.parametrize("amplitude, phase", [(0.125, 0), (0.95, 0.4)])
def test_sustained_tone_is_unchanged_at_recording_edges(amplitude, phase):
    sr = 44_100
    time = np.arange(32 * sr) / sr
    audio = (amplitude * np.sin(2 * np.pi * 400 * time + phase)).astype(np.float32)[:, None]
    output, count = process(audio, sr)
    assert count == 0
    np.testing.assert_array_equal(output, audio)


@pytest.mark.parametrize("frame", [0, -1])
@pytest.mark.parametrize("amplitude", [0, 0.125])
def test_click_at_recording_edge_is_replaced(frame, amplitude):
    time = np.arange(SR // 10) / SR
    background = (amplitude * np.sin(2 * np.pi * 400 * time)).astype(np.float32)
    audio = background[:, None].copy()
    audio[frame, 0] += 0.7
    replaced, count = process(audio, SR)
    assert count == 1
    assert abs(replaced[frame, 0] - background[frame]) < 0.2


def test_outputs_stay_normalized_when_adding_taps():
    audio = np.zeros((SR // 2, 1), dtype=np.float32)
    audio[SR // 4, 0] = 1.0
    for mode in ("add", "replace"):
        result, count = process(audio, SR, seed=5, mode=mode)
        assert count == 1
        assert np.max(np.abs(result)) <= 1.0


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        process(np.zeros((1, 1), dtype=np.float32), SR, mode="unknown")
