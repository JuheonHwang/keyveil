"""Aggregate acoustic impact metrics for the attenuation sweep."""

import math

import numpy as np
from scipy.spatial.distance import pdist

from keyveil.experiment import HIGHBAND_HZ, LABEL_RADIUS_S, TOLERANCE_S, _highband_db
from keyveil.session import EPSILON_S, _bounded_match

OUTSIDE_RADIUS_S = 0.025


def _pattern_corr(original, rendered, rate, labels):
    if len(labels) < 3:
        return None
    radius = round(LABEL_RADIUS_S * rate)
    length = 2 * radius + 1
    high = np.fft.rfftfreq(length, 1 / rate) > HIGHBAND_HZ
    if not high.any():
        return None

    centers = np.array([round(label * rate) for label in labels], dtype=int)
    overlaps = np.diff(centers) < length
    isolated = ~(np.r_[False, overlaps] | np.r_[overlaps, False])
    complete = (centers >= radius) & (centers + radius < len(original))
    window = np.hanning(length)[:, None]
    before, after = [], []
    for center in centers[isolated & complete]:
        samples = slice(center - radius, center + radius + 1)
        features = []
        for audio in (original, rendered):
            spectrum = np.fft.rfft(audio[samples] * window, axis=0)[high]
            features.append(np.log1p(np.linalg.norm(spectrum, axis=1)))
        if all(np.any(feature) for feature in features):
            before.append(features[0])
            after.append(features[1])

    if len(before) < 3:
        return None
    # pdist enumerates the strict upper triangle in the same order for both signals.
    similarities = [1 - pdist(features, metric="cosine") for features in (before, after)]
    if any(np.ptp(values) <= 8 * np.finfo(float).eps for values in similarities):
        return None
    left, right = (values - values.mean() for values in similarities)
    corr = np.dot(left / np.linalg.norm(left), right / np.linalg.norm(right))
    return float(np.clip(corr, -1, 1))


def _outside_delta_dbfs(original, rendered, rate, labels):
    outside = np.ones(len(original), dtype=bool)
    for label in labels:
        left = max(0, math.ceil((label - OUTSIDE_RADIUS_S - EPSILON_S) * rate))
        right = min(len(original), math.floor((label + OUTSIDE_RADIUS_S + EPSILON_S) * rate) + 1)
        if left < right:
            outside[left:right] = False
    delta = rendered[outside].astype(float) - original[outside]
    peak = np.max(np.abs(delta), initial=0.0)
    if peak == 0:
        return None
    rms_relative_to_peak = np.sqrt(np.mean((delta / peak) ** 2))
    return float(20 * (np.log10(peak) + np.log10(rms_relative_to_peak)))


def measure(original, attenuated, rendered, rate, labels_s, predictions_s):
    """Measure same-shape normalized (frames, channels) audio at one sample rate.

    Times are sorted seconds for pooled press and release events. The three
    high-band ratios use pre-tap attenuation and pooled label-window energy.
    Matched and missed labels come from one-to-one matching within 20 ms.

    Pattern correlation compares upper triangles of event cosine similarities
    for Hann-windowed log1p high-band magnitudes pooled across channels. It uses
    complete, isolated windows within about 10 ms of a label, dropping a window
    from both signals if either feature vanishes. Fewer than three usable events
    or flat similarities give None. The usable event set can vary by render,
    and the statistic depends on sample rate and background audio. Computing
    the similarity triangles takes quadratic space in the usable event count.

    Outside delta pools rendered-minus-original samples across channels beyond
    25 ms of every label, using unit amplitude as full scale. Empty or silent
    deltas give None.
    """
    matches, _, missed = _bounded_match(labels_s, predictions_s, TOLERANCE_S)
    matched = [label for label, _, _ in matches]
    return {
        "highband_db": _highband_db(original, attenuated, rate, labels_s),
        "matched_db": _highband_db(original, attenuated, rate, matched),
        "missed_db": _highband_db(original, attenuated, rate, missed),
        "pattern_corr": _pattern_corr(original, rendered, rate, labels_s),
        "outside_delta_dbfs": _outside_delta_dbfs(original, rendered, rate, labels_s),
    }
