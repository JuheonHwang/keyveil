"""Synthetic acoustic classes with distinct attacks and unlabeled controls."""

import numpy as np

from keyveil.press_release import _candidate_labels, predict_events


def _recording(seed, sr=16_000, *, events=True, channels=1):
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.0002, (3 * sr, channels)).astype(np.float32)
    if events:
        downs = np.arange(0.25, 2.8, 0.25) + rng.uniform(-0.015, 0.015, 11)
        ups = downs + rng.uniform(0.060, 0.095, len(downs))
    else:
        downs = ups = np.empty(0)

    def burst(at, frequency, gain, decay):
        start = round(at * sr)
        t = np.arange(round(0.032 * sr)) / sr
        shape = np.cos(2 * np.pi * frequency * t) * np.exp(-t / decay)
        audio[start:start + len(t)] += (gain * shape)[:, None]

    for at in downs:
        burst(at, rng.uniform(6500, 6900), rng.uniform(0.03, 0.07), 0.0009)
    for at in ups:
        burst(at, rng.uniform(2200, 2450), rng.uniform(0.012, 0.025), 0.0013)
        burst(at + 0.014, 2300, 0.005, 0.0013)
    for at in np.arange(0.14, 2.9, 0.25):
        burst(at, rng.uniform(3800, 4100), rng.uniform(0.008, 0.016), 0.007)
    return audio, sr, downs, ups


def test_classifies_held_out_down_and_up_and_rejects_extras():
    a, sr, downs, ups = _recording(1)
    training = [(a, sr, downs - 0.007, ups + 0.004), _recording(2, events=False)]
    audio, rate, downs, ups = _recording(3, 24_000, channels=2)
    original = audio.copy()
    output = predict_events(audio, rate, training)
    assert set(output) == {"down", "up", "other"}
    assert output == predict_events(audio, rate, training)
    np.testing.assert_array_equal(audio, original)
    for name, truth in (("down", downs), ("up", ups)):
        assert output[name] == sorted(output[name])
        assert all(isinstance(time, float) for time in output[name])
        np.testing.assert_allclose(output[name], truth, atol=0.006)
    assert len(output["other"]) >= len(ups)
    all_times = sum(output.values(), [])
    assert len(set(all_times)) == len(all_times)


def test_no_down_or_up_in_unseen_controls():
    training = [_recording(4), _recording(5, events=False)]
    control, sr, *_ = _recording(6, events=False)
    output = predict_events(control, sr, training)
    assert output["down"] == output["up"] == []
    assert output["other"]


def test_weak_control_and_missing_up_labels():
    audio, sr, downs, _ = _recording(9)
    quiet = np.zeros((sr, 1), dtype=np.float32)
    training = [(audio, sr, downs, []), (quiet, sr, [], [])]
    target, sr, downs, _ = _recording(10)
    output = predict_events(target, sr, training)
    assert output["up"] == []
    np.testing.assert_allclose(output["down"], downs, atol=0.006)
    assert predict_events(quiet, sr, training) == {"down": [], "up": [], "other": []}


def test_no_event_training_or_empty_capture():
    audio, sr, *_ = _recording(7)
    controls = [_recording(8, events=False)]
    for training in ([], controls):
        output = predict_events(audio, sr, training)
        assert output["down"] == output["up"] == []
        assert output["other"]
    assert predict_events(audio[:0], sr, controls) == {"down": [], "up": [], "other": []}


def test_joint_assignment_uses_each_candidate_and_label_at_most_once():
    times = np.array([0.507, 0.521, 1.002, 1.015, 2.003])
    events = np.array([0.500, 0.510, 1.000, 2.000, 2.001])
    kinds = np.array([1, 2, 2, 1, 2])
    assert _candidate_labels(times, events, kinds).tolist() == [2, 0, 2, 0, 2]
