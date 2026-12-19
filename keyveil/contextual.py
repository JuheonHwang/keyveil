"""Classify offline suppression candidates using their acoustic context."""

import numpy as np
from scipy.special import softmax

from .calibrated import _Analysis, _as_audio, _as_rate, _segment
from .press_release import _CLASSES, _candidate_labels, _fit, _standardize


def _spectral_context(analysis):
    """Measure spectral excess over the immediate background in each band."""
    sr = analysis.sr
    size = round(0.008 * sr)
    taper = np.hanning(size)[:, None]
    frequencies = np.fft.rfftfreq(size, 1 / sr)
    bands = np.searchsorted([450, 1000, 2000, 3500, 5500], frequencies)
    available = np.bincount(bands, minlength=6) > 0
    offsets = np.rint(sr * np.array([-0.024, -0.014, -0.004, 0.006, 0.016])).astype(int)
    features = np.empty((len(analysis.cand), 19))

    for i, peak in enumerate(analysis.cand):
        center = peak * analysis.hop + analysis.sub[peak]
        windows = np.stack([
            _segment(analysis.audio, center + offset, size, analysis.frames)
            for offset in offsets
        ])
        power = (np.abs(np.fft.rfft(windows * taper, axis=1)) ** 2).sum(axis=2)
        before = power[:2].mean(axis=0)
        after = power[3:].mean(axis=0)
        # An adjacent transient can contaminate one side of the peak.
        background = np.minimum(before, after)
        excess = np.maximum(power[2] - background, 0)
        band_energy = np.bincount(bands, weights=excess, minlength=6)
        fractions = np.log(band_energy / max(band_energy.sum(), 1e-12) + 0.005)
        fractions[~available] = 0

        peak_energy = power[2].sum() + 1e-12
        band_peak = np.bincount(bands, weights=power[2], minlength=6) + 1e-12
        band_bg = np.bincount(bands, weights=background, minlength=6) + 1e-12
        contrast = np.clip(np.log(band_peak / band_bg), -6, 6)
        decay = np.clip(np.log(peak_energy / (after.sum() + 1e-12)), -6, 6)
        persistent = np.minimum(power[2], background).sum() / peak_energy
        concentration = excess.max() / max(excess.sum(), 1e-12)
        high = frequencies >= 2000
        treble_decay = np.clip(
            np.log((power[2, high].sum() + 1e-12) / (after[high].sum() + 1e-12)), -6, 6
        )
        dominant = frequencies[np.argmax(excess)] / 2000
        center_of_mass = frequencies @ excess / max(excess.sum(), 1e-12) / 2000
        features[i] = np.r_[fractions, contrast, decay, persistent, concentration,
                            decay * persistent, treble_decay, dominant, center_of_mass]

    return features


def _activity(times, candidate_times, base):
    """Summarize nearby compact transients without using predicted labels."""
    # Sharp peaks count more than sustained activity such as frication.
    compactness = ((base[:, 2] + base[:, 3]) / 2).clip(0, 6) / 6
    prefix = np.r_[0.0, np.cumsum(compactness)]
    result = []
    for start, stop in ((-0.220, -0.025), (0.025, 0.220)):
        left = np.searchsorted(candidate_times, times + start)
        right = np.searchsorted(candidate_times, times + stop, side="right")
        result.append(np.log1p(prefix[right] - prefix[left]))
    return np.column_stack(result)


def _features(analysis, base, activity):
    spectral = _spectral_context(analysis)
    # A rapid run can give nearby compact peaks more support.
    return np.column_stack((base, spectral, activity, activity * base[:, 2:3].clip(0, 6)))


def _examples(audio, sr, downs, ups):
    audio = _as_audio(audio, "training audio")
    sr = _as_rate(sr, "training sample rate")
    down, up = (np.asarray(list(times), dtype=float) for times in (downs, ups))
    if any(values.ndim != 1 or not np.all(np.isfinite(values)) for values in (down, up)):
        raise ValueError("training events must be finite seconds")
    events = np.concatenate((down, up))
    if np.any((events < 0) | (events > len(audio) / sr)):
        raise ValueError("training events outside the audio")
    analysis = _Analysis(audio, sr)
    times = analysis.times(analysis.cand)
    kinds = np.repeat([1, 2], [len(down), len(up)])
    labels = _candidate_labels(times, events, kinds)
    features = _features(analysis, analysis.X, _activity(times, times, analysis.X))
    if labels.size and labels.all():
        # Supply quiet examples for clean calibration with no rejected peaks.
        grid = np.unique(np.linspace(0, len(analysis.env) - 1, 32, dtype=int))
        grid_times = analysis.times(grid)
        anchors = np.sort(events)
        left = np.searchsorted(anchors, grid_times - 0.030)
        right = np.searchsorted(anchors, grid_times + 0.030, side="right")
        grid = grid[left == right]
        if grid.size:
            quiet = np.argsort(analysis.env[grid], kind="stable")[:8]
            analysis.cand = np.sort(grid[quiet])
            activity = _activity(analysis.times(analysis.cand), times, analysis.X)
            background = _features(analysis, analysis._features(), activity)
            features = np.vstack((features, background))
            labels = np.r_[labels, np.zeros(len(background), dtype=int)]
    return features, labels


def _suppress(times, scores):
    labels = scores[:, 1:].argmax(axis=1) + 1
    event_score = scores[np.arange(len(times)), labels]
    margin = event_score - scores[:, 0]
    plausible = scores[:, 0] < 0.52

    # Weak isolated peaks need support from a local run of plausible transients.
    # Keep a high-confidence isolated event and let a tight down/up pair provide
    # mutual support. Same-class echoes inside the exclusion window add none.
    count = np.r_[0, np.cumsum(plausible)]
    left = np.searchsorted(times, times - 0.220)
    right = np.searchsorted(times, times + 0.220, side="right")
    close_left = np.searchsorted(times, times - 0.024, side="right")
    close_right = np.searchsorted(times, times + 0.024)
    supported = count[right] - count[left] > count[close_right] - count[close_left]
    for i in np.flatnonzero(plausible & ~supported):
        near = slice(close_left[i], close_right[i])
        supported[i] = np.any(
            plausible[near] & (labels[near] != labels[i]) & (abs(times[near] - times[i]) >= 0.012)
        )
    keep = plausible & (supported | (scores[:, 0] < 0.14))

    # A close, same-class peak with comparable confidence is more likely to
    # be part of the same transient. Give the earlier onset priority.
    priority = margin.copy()
    eligible = np.flatnonzero(keep)
    for i in eligible:
        before = slice(close_left[i], i)
        similar = keep[before] & (labels[before] == labels[i])
        if np.any(similar & (margin[before] > margin[i] - 0.15)):
            priority[i] -= 0.15

    accepted = np.zeros(len(times), dtype=int)
    for i in eligible[np.argsort(-priority[eligible], kind="stable")]:
        near = slice(close_left[i], close_right[i])
        neighbors = accepted[near]
        gap = np.abs(times[near] - times[i])
        if np.any((neighbors == labels[i]) | ((neighbors != 0) & (gap < 0.012))):
            continue
        accepted[i] = labels[i]
    return accepted


def predict_events(audio, sr, training) -> dict[str, list[float]]:
    """Return sorted down/up/other peak seconds using labeled training tuples.

    Training tuples contain audio, sample rate, down seconds, and up seconds.
    Every target candidate appears in exactly one list.
    """
    target = _Analysis(_as_audio(audio, "audio"), _as_rate(sr, "sample rate"))
    times = target.times(target.cand)
    labels = np.zeros(len(times), dtype=int)
    if len(times):
        examples = [_examples(*recording) for recording in training]
        if any(y.any() for _, y in examples):
            features, classes = zip(*examples)
            x, y = np.vstack(features), np.concatenate(classes)
            sessions = np.repeat(np.arange(len(classes)), [len(c) for c in classes])
            active, mean, scale, coefficients = _fit(x, y, sessions)
            activity = _activity(times, times, target.X)
            inputs = _standardize(_features(target, target.X, activity), mean, scale)
            scores = np.zeros((len(times), len(_CLASSES)))
            scores[:, active] = softmax(inputs @ coefficients, axis=1)
            labels = _suppress(times, scores)
    return {name: times[labels == kind].tolist() for kind, name in enumerate(_CLASSES)}
