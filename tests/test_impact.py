import numpy as np
import pytest

from keyveil.impact import measure

RATE = 8000
LABELS = [0.1, 0.2, 0.3]


def _bursts(labels, frequencies, rate=RATE):
    audio = np.zeros((rate // 2, 1))
    half_length = round(0.005 * rate)
    frames = np.arange(-half_length, half_length + 1)
    for label, frequency in zip(labels, frequencies):
        frame = round(label * rate)
        audio[frame + frames, 0] = 0.2 * np.cos(2 * np.pi * frequency * frames / rate)
    return audio


def test_highband_metrics_use_pre_tap_audio_and_one_to_one_matching():
    labels = [0.1, 0.13]
    original = _bursts(labels, [2400, 2400])
    attenuated = original.copy()
    attenuated[:round(np.mean(labels) * RATE)] *= 0.5
    metrics = measure(original, attenuated, original, RATE, labels, [0.11])
    assert metrics == pytest.approx({
        "highband_db": 10 * np.log10((0.5**2 + 1) / 2),
        "matched_db": 20 * np.log10(0.5),
        "missed_db": 0.0,
        "pattern_corr": None,
        "outside_delta_dbfs": None,
    })
    metrics = measure(original, attenuated, original, RATE, labels[:1], [0.12])
    assert metrics["matched_db"] == pytest.approx(20 * np.log10(0.5))
    assert metrics["missed_db"] is None


def test_pattern_corr_detects_event_order_change_in_rendered_audio():
    original = _bursts(LABELS, [2200, 2200, 3200])
    rendered = _bursts(LABELS, [2200, 3200, 2200])
    assert measure(original, original, original, RATE, LABELS, [])["pattern_corr"] == pytest.approx(1)
    # The repeated spectrum moves the high-similarity pair from (0, 1) to (0, 2).
    assert measure(original, original, rendered, RATE, LABELS, [])["pattern_corr"] == pytest.approx(-0.5)


@pytest.mark.parametrize("labels, frequencies, rate", [
    ([0.1, 0.2], [2200, 3200], RATE),
    ([0.1, 0.11, 0.2, 0.3], [2200, 3200, 2200, 3200], RATE),
    ([0.005, 0.2, 0.3], [2200, 3200, 2200], RATE),
    (LABELS, [2200, 2200, 2200], RATE),
    (LABELS, [1000, 1000, 1500], 3600),
])
def test_pattern_corr_requires_usable_non_overlapping_windows_and_variation(labels, frequencies, rate):
    original = _bursts(labels, frequencies, rate)
    assert measure(original, original, original, rate, labels, [])["pattern_corr"] is None


def test_pattern_corr_excludes_events_silent_in_either_signal():
    original = _bursts(LABELS, [2200, 2200, 3200])
    rendered = _bursts(LABELS[:2], [2200, 3200])
    assert measure(original, original, rendered, RATE, LABELS, [])["pattern_corr"] is None
    assert measure(rendered, rendered, original, RATE, LABELS, [])["pattern_corr"] is None


def test_outside_delta_excludes_union_of_label_windows_and_includes_both_channels():
    original = np.full((81, 2), 0.125)
    rendered = original.copy()
    # At 1 kHz, labels at frames 30 and 50 jointly exclude frames 5 through 75.
    rendered[5:76] = 1.0
    rendered[4, 0] += 0.5
    rendered[76, 1] -= 0.5
    metrics = measure(original, original, rendered, 1000, [0.03, 0.05], [])
    assert metrics["outside_delta_dbfs"] == pytest.approx(20 * np.log10(np.sqrt(2 * 0.5**2 / 20)))


def test_outside_delta_uses_label_seconds_at_fractional_sample_boundaries():
    original = np.zeros((100, 1))
    rendered = original.copy()
    rendered[5] = 0.5
    rendered[6:56] = 1.0
    metrics = measure(original, original, rendered, 1000, [0.03025], [])
    assert metrics["outside_delta_dbfs"] == pytest.approx(20 * np.log10(0.5 / np.sqrt(50)))


@pytest.mark.parametrize("labels", [[], [0.01]])
def test_silent_audio_and_empty_outside_region_return_null_metrics(labels):
    silence = np.zeros((160, 1))
    rendered = np.full_like(silence, 0.5) if labels else silence
    assert measure(silence, silence, rendered, RATE, labels, []) == {
        "highband_db": None,
        "matched_db": None,
        "missed_db": None,
        "pattern_corr": None,
        "outside_delta_dbfs": None,
    }
