"""Synthetic-only tests for the device-calibrated click timing detector.

Every signal is generated here from a seed; no recordings, keys or text.
"""
import numpy as np
import pytest
from scipy.signal import butter, lfilter, sosfilt

from keyveil.calibrated import detect_calibrated
from keyveil.detectors import detect_all

TOL = 0.030


def _press(sr, rng, amp):
    n = int(0.015 * sr)
    t = np.arange(n) / sr
    burst = np.diff(rng.uniform(-1, 1, n + 1)) * np.exp(-t / 0.0012)
    ring = np.sin(2 * np.pi * rng.uniform(2500, 4000) * t) * np.exp(-t / 0.002)
    return amp * (burst + 0.4 * ring)


def _release(sr, rng, amp):
    """Secondary sound: quieter, duller, slower attack and decay."""
    n = int(0.030 * sr)
    t = np.arange(n) / sr
    noise = lfilter([1.0], [1, -0.85], rng.uniform(-1, 1, n))
    attack = 1 - np.exp(-t / 0.0015)
    thud = np.sin(2 * np.pi * rng.uniform(500, 900) * t)
    return amp * (0.25 * noise + 0.8 * thud) * attack * np.exp(-t / 0.007)


def _speech(n, sr, rng, amp):
    """Speech-like: formant-shaped pulse train with syllables + fricatives."""
    t = np.arange(n) / sr
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.9 * t)
    pulses = np.diff(np.floor(np.cumsum(f0) / sr), prepend=0.0)
    out = np.zeros(n)
    for fc, bw in ((600, 120), (1300, 160), (2600, 250)):
        r = np.exp(-np.pi * bw / sr)
        out += lfilter([1.0], [1, -2 * r * np.cos(2 * np.pi * fc / sr), r * r], pulses)
    syll = np.clip(np.sin(2 * np.pi * 4.1 * t + 1.0), 0, None)
    out = out / (np.std(out) + 1e-12) * syll * amp
    sos = butter(4, 3000, "highpass", fs=sr, output="sos")
    hiss = sosfilt(sos, rng.normal(size=n))
    hiss /= np.std(hiss)
    pos = 0.3
    while pos < n / sr - 0.3:
        a, b = int(pos * sr), int((pos + rng.uniform(0.08, 0.18)) * sr)
        ramp = np.hanning(b - a)
        out[a:b] += 0.8 * amp * hiss[a:b] * ramp
        pos += rng.uniform(0.4, 0.9)
    return out


def _typing(seconds, sr, seed, speech=0.0, tones=0.0, channels=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = rng.normal(0, 3e-4, n)
    presses = []
    t = 0.2
    while t < seconds - 0.3:
        presses.append(t)
        t += rng.uniform(0.10, 0.17)  # ~7-8 keystrokes per second
    for p in presses:
        amp = rng.uniform(0.05, 0.15)
        s = _press(sr, rng, amp)
        i = int(p * sr)
        x[i : i + len(s)] += s[: n - i]
        r = _release(sr, rng, amp * rng.uniform(0.4, 0.8))
        j = int((p + rng.uniform(0.04, 0.09)) * sr)
        x[j : j + len(r)] += r[: n - j]
    tt = np.arange(n) / sr
    if tones:
        x += tones * (np.sin(2 * np.pi * 440 * tt) + 0.5 * np.sin(2 * np.pi * 3100 * tt))
    if speech:
        x += _speech(n, sr, rng, speech)
    x = np.repeat(x[:, None], channels, axis=1).astype(np.float32)
    return x, np.asarray(presses)


def _calibration(sr=16_000, seed=1, seconds=18.0):
    audio, presses = _typing(seconds, sr, seed)
    jitter = np.random.default_rng(seed + 100).uniform(-0.005, 0.005, len(presses))
    return audio, presses + jitter


def _prf(truth, pred, tol=TOL):
    pred = list(pred)
    used = [False] * len(pred)
    tp = 0
    for t in truth:
        best = None
        for k, p in enumerate(pred):
            if not used[k] and abs(p - t) <= tol and (best is None or abs(p - t) < abs(pred[best] - t)):
                best = k
        if best is not None:
            used[best] = True
            tp += 1
    precision = tp / max(len(pred), 1)
    recall = tp / max(len(truth), 1)
    return precision, recall


def test_calibration_has_rapid_typing_scale():
    _, events = _calibration()
    assert 110 <= len(events) <= 160


@pytest.mark.parametrize("sr", [16_000, 48_000])
def test_rejects_release_sounds_with_high_precision_and_recall(sr):
    cal, events = _calibration(sr=sr)
    audio, truth = _typing(12.0, sr, seed=7, channels=2)
    pred = detect_calibrated(audio, sr, cal, sr, events)
    assert pred == sorted(pred) and all(isinstance(v, float) for v in pred)
    precision, recall = _prf(truth, pred)
    assert recall >= 0.95, (precision, recall)
    assert precision >= 0.95, (precision, recall)
    # Matched timing error stays well inside tolerance.
    errs = [min(abs(np.asarray(pred) - t)) for t in truth]
    assert np.median(errs) < 0.004


def test_improves_on_uncalibrated_baseline_with_speech_and_tones():
    sr = 16_000
    cal, events = _calibration(sr=sr)
    audio, truth = _typing(12.0, sr, seed=11, speech=0.02, tones=0.01)
    pred = detect_calibrated(audio, sr, cal, sr, events)
    precision, recall = _prf(truth, pred)
    base_p, base_r = _prf(truth, detect_all(audio, sr)["baseline"])
    assert recall >= 0.9, (precision, recall)
    assert precision >= 0.9, (precision, recall)
    assert precision >= base_p, (precision, base_p)
    assert recall > base_r, (recall, base_r)


def test_speech_and_tones_alone_give_few_detections():
    sr = 16_000
    cal, events = _calibration(sr=sr)
    rng = np.random.default_rng(5)
    n = 8 * sr
    tt = np.arange(n) / sr
    audio = (_speech(n, sr, rng, 0.03) + 0.05 * np.sin(2 * np.pi * 1000 * tt))[:, None]
    pred = detect_calibrated(audio.astype(np.float32), sr, cal, sr, events)
    assert len(pred) <= 2  # vs ~60 typing events in the same span


def test_cross_rate_calibration_and_determinism():
    cal, events = _calibration(sr=48_000)
    audio, truth = _typing(6.0, 16_000, seed=3)
    a = detect_calibrated(audio, 16_000, cal, 48_000, events)
    b = detect_calibrated(audio, 16_000, cal, 48_000, list(events))
    assert a == b
    precision, recall = _prf(truth, a)
    assert precision >= 0.9 and recall >= 0.9, (precision, recall)


def test_input_not_modified_and_edge_cases():
    sr = 16_000
    cal, events = _calibration(sr=sr)
    cal_copy = cal.copy()
    silent = np.zeros((sr, 1), np.float32)
    assert detect_calibrated(silent, sr, cal, sr, events) == []
    assert detect_calibrated(np.zeros((0, 1), np.float32), sr, cal, sr, events) == []
    np.testing.assert_array_equal(cal, cal_copy)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sr": 0},
        {"calibration_sr": -1},
        {"calibration_events_s": [float("nan")]},
        {"calibration_events_s": [999.0]},
        {"calibration_events_s": [0.5, 1.0]},  # too few clicks
        {"audio": np.full((100, 1), np.nan, np.float32)},
        {"audio": np.zeros((2, 2, 2), np.float32)},
    ],
)
def test_invalid_input_raises(kwargs):
    sr = 16_000
    cal, events = _calibration(sr=sr, seconds=4.0)
    args = dict(audio=np.zeros((sr, 1), np.float32), sr=sr, calibration_audio=cal,
                calibration_sr=sr, calibration_events_s=events)
    args.update(kwargs)
    with pytest.raises(ValueError):
        detect_calibrated(**args)
