"""Held-out synthetic speech, impacts, and rapid acoustic transients."""

import numpy as np

from keyveil.calibrated import _Analysis
from keyveil.contextual import _suppress, predict_events
from keyveil.press_release import _nearest_pairs


def _recording(seed, sr=16_000, *, events=True, speech=0.016, channels=1):
    rng = np.random.default_rng(seed)
    t = np.arange(4 * sr) / sr
    audio = rng.normal(0, 0.00025, len(t))
    phase = 2 * np.pi * np.cumsum(128 + 24 * np.sin(2 * np.pi * 0.8 * t)) / sr
    syllables = np.maximum(np.sin(2 * np.pi * 3.1 * t + rng.uniform(0, 6)), 0)
    voice = sum(np.sin(h * phase) / h for h in range(1, 24))
    frication = np.maximum(np.sin(2 * np.pi * 2.7 * t + 2), 0)**4
    audio += speech * (syllables * voice + 0.18 * frication * rng.normal(size=len(t)))
    groups = np.array([0.28, 0.95, 1.62, 2.29, 2.96, 3.55])
    downs = (groups[:, None] + np.array([0, 0.065, 0.142])).ravel()
    downs += rng.uniform(-0.009, 0.009, len(downs))
    ups = downs + np.tile([0.017, 0.028, 0.034], len(groups))
    if not events:
        downs = ups = np.empty(0)

    def burst(at, bands, gain, decay):
        start = round(at * sr)
        local = np.arange(round(0.030 * sr)) / sr
        signal = sum(weight * np.cos(2 * np.pi * frequency * local)
                     for frequency, weight in bands)
        audio[start:start + len(local)] += gain * signal * np.exp(-local / decay)

    for at in downs:
        burst(at, [(rng.uniform(4400, 4900), 1), (6400, 0.55)],
              rng.uniform(0.025, 0.065), 0.0013)
    for i, at in enumerate(ups):
        burst(at, [(rng.uniform(2200, 2700), 1), (4800, 0.32)],
              rng.uniform(0.011, 0.032), 0.0018)
        if i % 3 == 2:
            burst(at + 0.022, [(2400, 1), (4800, 0.32)], 0.008, 0.0015)
    mice = groups + rng.uniform(0.29, 0.34, len(groups))
    desks = groups - rng.uniform(0.12, 0.15, len(groups))
    for at in mice:
        burst(at, [(4300, 1), (7200, 0.2)], rng.uniform(0.016, 0.032), 0.0042)
    for at in desks:
        burst(at, [(580, 1), (1650, 0.35), (2850, 0.18)], 0.031, 0.008)
    return np.repeat(audio[:, None], channels, axis=1), sr, downs, ups


def test_held_out_overlaps_rapid_pairs_and_impact_controls():
    training = [_recording(2), _recording(3, events=False), _recording(4, speech=0)]
    audio, sr, downs, ups = _recording(5, 24_000, speech=0.025, channels=2)
    original = audio.copy()
    predicted = predict_events(audio, sr, iter(training))

    assert predicted == predict_events(audio, sr, training)
    np.testing.assert_array_equal(audio, original)
    assert set(predicted) == {"down", "up", "other"}
    analysis = _Analysis(audio, sr)
    assert sorted(sum(predicted.values(), [])) == analysis.times(analysis.cand).tolist()
    for kind, truth in (("down", downs), ("up", ups)):
        times = predicted[kind]
        matches = list(_nearest_pairs(np.array(times), truth, 0.008))
        assert times == sorted(times)
        assert len(matches) / len(truth) >= 0.85, (kind, len(matches), len(truth))
        assert len(matches) / max(1, len(times)) >= 0.8343, (kind, len(matches), len(times))


def test_precision_recall_and_rejection_across_independent_mixtures():
    training = [_recording(2), _recording(3, events=False), _recording(4, speech=0)]
    true_positives = predicted_count = expected_count = echoes = 0
    for seed in range(20, 27):
        capture, sr, down, up = _recording(seed, 24_000, speech=0.025)
        result = predict_events(capture, sr, training)
        for kind, truth in (("down", down), ("up", up)):
            candidates = np.asarray(result[kind])
            true_positives += len(list(_nearest_pairs(candidates, truth, 0.008)))
            predicted_count += len(candidates)
            expected_count += len(truth)
        accepted = np.array(sorted(result["down"] + result["up"]))
        echoes += len(list(_nearest_pairs(accepted, up[2::3] + 0.022, 0.006)))

        controls, sr, *_ = _recording(seed, 24_000, events=False)
        output = predict_events(controls, sr, training)
        assert output["down"] == output["up"] == []
        assert output["other"]

    assert true_positives / expected_count >= 0.85
    assert true_positives / max(1, predicted_count) >= 0.8343
    assert echoes == 0


def test_empty_silent_and_unlabeled_inputs():
    audio, sr, *_ = _recording(7, events=False)
    analysis = _Analysis(audio, sr)
    expected = {"down": [], "up": [], "other": analysis.times(analysis.cand).tolist()}
    assert predict_events(audio, sr, []) == expected
    assert predict_events(audio, sr, [_recording(8, events=False)]) == expected
    empty = {"down": [], "up": [], "other": []}
    assert predict_events(audio[:0], sr, []) == empty
    assert predict_events(np.zeros(sr), sr, []) == empty


def test_clean_down_only_training_keeps_an_isolated_event():
    sr = 16_000
    audio = np.zeros(sr)
    pulse = np.arange(96) / sr
    audio[3200:3296] = 0.04 * np.cos(2 * np.pi * 4200 * pulse) * np.exp(-pulse / 0.001)
    output = predict_events(audio, sr, [(audio, sr, [0.2], [])])
    np.testing.assert_allclose(output["down"], [0.2], atol=0.001)
    assert output["up"] == output["other"] == []


def test_suppression_preserves_close_down_up_and_rejects_duplicates():
    times = np.array([0.100, 0.109, 0.117, 0.139, 0.160])
    scores = np.array([
        [0.05, 0.92, 0.03],
        [0.08, 0.32, 0.60],
        [0.08, 0.07, 0.85],
        [0.07, 0.04, 0.89],
        [0.54, 0.43, 0.03],
    ])
    assert _suppress(times, scores).tolist() == [1, 0, 2, 0, 0]
