"""Synthetic-only checks for the alternate offline acoustic detector."""

import numpy as np

from keyveil.dense import predict_events
from keyveil.press_release import _nearest_pairs


def _recording(seed, sr=48_000, *, events=True, speech=False, channels=1):
    rng = np.random.default_rng(seed)
    seconds = 2.5
    t = np.arange(round(seconds * sr)) / sr
    audio = rng.normal(0, 0.00016, (len(t), channels))
    downs = np.arange(0.21, 2.34, 0.084)
    downs += rng.uniform(-0.007, 0.007, len(downs))
    ups = downs + rng.uniform(0.022, 0.033, len(downs))
    if not events:
        downs = ups = np.empty(0)

    def burst(at, hz, gain, decay):
        i = round(at * sr)
        age = t[:round(0.035 * sr)]
        pulse = gain * np.cos(2 * np.pi * hz * age) * np.exp(-age / decay)
        audio[i:i + len(age)] += pulse[:, None]

    for at in downs:
        hz = rng.uniform(5700, 6400)
        gain = rng.uniform(0.037, 0.062)
        burst(at, hz, gain, 0.0009)
        burst(at + 0.013, hz, gain * 0.51, 0.0010)
    for at in ups:
        burst(at, rng.uniform(2650, 3300), rng.uniform(0.018, 0.037), 0.0016)
    for at in np.arange(0.135, 2.4, 0.133):
        burst(at, rng.uniform(3900, 4400), 0.025, 0.002)
        burst(at + 0.019, rng.uniform(300, 520), 0.033, 0.009)
    if speech:
        phase = 2 * np.pi * (144 * t + 3 * np.sin(2 * np.pi * 0.7 * t))
        carrier = sum(np.sin(k * phase) / k for k in range(1, 17))
        syllables = np.maximum(0, np.sin(2 * np.pi * 4.1 * t + 0.1)) ** 1.4
        audio += (0.038 * syllables * carrier)[:, None]
        fricative = rng.standard_normal(len(t) + 1)
        fricative = np.diff(fricative)
        envelope = np.maximum(0, np.cos(2 * np.pi * 2.1 * t + 0.3)) ** 7
        audio += (0.002 * envelope * fricative)[:, None]
    return audio.astype(np.float32), sr, downs, ups


def test_dense_overlapping_clicks_with_echoes_are_classified_and_sorted():
    training = [_recording(1), _recording(2, speech=True),
                _recording(3, events=False, speech=True)]
    audio, sr, downs, ups = _recording(4, 32_000, speech=True, channels=2)
    training_audio = training[0][0].copy()
    original = audio.copy()
    output = predict_events(audio, sr, iter(training))
    assert output == predict_events(audio, sr, training)
    np.testing.assert_array_equal(audio, original)
    np.testing.assert_array_equal(training[0][0], training_audio)
    assert set(output) == {"down", "up", "other"}
    for times in output.values():
        assert times == sorted(times)
        assert all(isinstance(time, float) and 0 <= time < len(audio) / sr for time in times)
    all_times = sum(output.values(), [])
    assert len(set(all_times)) == len(all_times)
    assert sorted(all_times) == predict_events(audio, sr, [])["other"]

    matched = 0
    for kind, truth in (("down", downs), ("up", ups)):
        hits = len(list(_nearest_pairs(np.asarray(output[kind]), truth, 0.008)))
        assert hits / len(truth) >= 0.85
        matched += hits
    assert matched / (len(output["down"]) + len(output["up"])) >= 0.8343

    # The candidate search sees the echo. Suppression sends it to other.
    rejected = np.asarray(output["other"])
    assert sum(np.min(np.abs(rejected - at - 0.013)) < 0.004 for at in downs) >= 20


def test_unseen_mouse_desk_and_speech_controls_go_to_other():
    training = [_recording(5), _recording(6, events=False, speech=True)]
    audio, sr, *_ = _recording(7, events=False, speech=True)
    output = predict_events(audio, sr, training)
    assert output["down"] == output["up"] == []
    assert len(output["other"]) >= 25


def test_empty_silent_and_absent_positive_training():
    audio, sr, *_ = _recording(8)
    control = _recording(9, events=False)
    empty = {"down": [], "up": [], "other": []}
    assert predict_events(audio[:0], sr, [control]) == empty
    assert predict_events(np.zeros(sr), sr, [control]) == empty
    assert predict_events(audio[:1], sr, [control]) == empty
    output = predict_events(audio, sr, [control])
    assert output["down"] == output["up"] == []
    assert output["other"]


def test_missing_class_and_close_down_up():
    sr = 48_000
    train, _, downs, ups = _recording(10)
    held_out, _, held_out_downs, _ = _recording(13)
    output = predict_events(held_out, sr, [(train, sr, downs, [])])
    assert output["up"] == []
    matches = _nearest_pairs(np.asarray(output["down"]), held_out_downs, 0.008)
    assert len(list(matches)) >= 22

    # Move each annotated release to 10 ms after its down.
    target = np.zeros_like(train)
    for down, up in zip(downs, ups):
        for src, dst in ((down, down), (up, down + 0.010)):
            a, b = round(src * sr), round(dst * sr)
            target[b:b + 240] += train[a:a + 240]
    output = predict_events(target, sr, [_recording(11), _recording(12)])
    assert len(list(_nearest_pairs(np.asarray(output["up"]), downs + 0.010, 0.004))) >= 22
    assert len(list(_nearest_pairs(np.asarray(output["down"]), downs, 0.004))) >= 22
