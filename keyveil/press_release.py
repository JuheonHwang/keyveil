"""Classify acoustic transient candidates for offline audio anonymization."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .calibrated import POSITIVE_S, _Analysis, _as_audio, _as_rate

_CLASSES = ("other", "down", "up")


def _nearest_pairs(times, events, tolerance):
    """Greedily assign the closest available pairs across both event classes."""
    left = np.searchsorted(times, events - tolerance)
    right = np.searchsorted(times, events + tolerance, side="right")
    pairs = sorted(
        (abs(times[j] - event), i, j)
        for i, event in enumerate(events)
        for j in range(left[i], right[i])
    )
    used_events, used_candidates = set(), set()
    for _, i, j in pairs:
        if i not in used_events and j not in used_candidates:
            used_events.add(i)
            used_candidates.add(j)
            yield i, j


def _candidate_labels(times, events, kinds):
    # Refine only the residual peak-to-label lag in each pre-aligned recording.
    initial = np.asarray(list(_nearest_pairs(times, events, POSITIVE_S)), dtype=int)
    shifts = np.zeros(len(_CLASSES))
    if initial.size:
        event_idx, candidate_idx = initial.T
        for kind in (1, 2):
            same_kind = kinds[event_idx] == kind
            if np.count_nonzero(same_kind) >= 3:
                lag = times[candidate_idx[same_kind]] - events[event_idx[same_kind]]
                shifts[kind] = np.clip(np.median(lag), -0.010, 0.010)

    labels = np.zeros(len(times), dtype=int)
    for i, j in _nearest_pairs(times, events + shifts[kinds], POSITIVE_S):
        labels[j] = kinds[i]
    return labels


class _TrainingAnalysis(_Analysis):
    def background(self, events):
        """Sample quiet context when a recording yields no negative candidates."""
        if not len(self.env):
            return self.X
        grid = np.unique(np.linspace(0, len(self.env) - 1, 32, dtype=int))
        times = self.times(grid)
        events = np.sort(events)
        outside = (
            np.searchsorted(events, times - 0.030)
            == np.searchsorted(events, times + 0.030, side="right")
        )
        grid = grid[outside]
        if not len(grid):
            return self.X[:0]
        quiet = np.argsort(self.env[grid], kind="stable")[:8]
        candidates = self.cand
        self.cand = np.sort(grid[quiet])
        try:
            return self._features()
        finally:
            self.cand = candidates


def _examples(audio, sr, downs, ups):
    sr = _as_rate(sr, "training sample rate")
    audio = _as_audio(audio, "training audio")
    down, up = (np.asarray(list(times), dtype=float) for times in (downs, ups))
    events = np.concatenate((down, up))
    if events.ndim != 1 or not np.all(np.isfinite(events)):
        raise ValueError("training events must be finite seconds")
    if np.any((events < 0) | (events > len(audio) / sr)):
        raise ValueError("training events outside the audio")
    kinds = np.repeat([1, 2], [len(down), len(up)])
    analysis = _TrainingAnalysis(audio, sr)
    features = analysis.X
    labels = _candidate_labels(analysis.times(analysis.cand), events, kinds)
    if not np.any(labels == 0):
        background = analysis.background(events)
        features = np.vstack((features, background))
        labels = np.concatenate((labels, np.zeros(len(background), dtype=int)))
    return features, labels


def _fit(features, labels, sessions):
    active = np.union1d(labels, [0])
    targets = np.searchsorted(active, labels)
    # Give other half of the weight and share the other half across event
    # classes. A recording with many negatives contributes sublinearly.
    weights = np.empty(len(labels))
    for kind in active:
        mask = labels == kind
        if not mask.any():
            continue
        if kind == 0:
            counts = np.bincount(sessions[mask])
            weights[mask] = 1 / np.sqrt(counts[sessions[mask]])
            weights[mask] *= 0.5 / weights[mask].sum()
        else:
            weights[mask] = 0.5 / (np.count_nonzero(active) * mask.sum())
    weights /= weights.sum()
    mean = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average((features - mean) ** 2, axis=0, weights=weights))
    scale = np.maximum(scale, 0.2)

    inputs = _standardize(features, mean, scale)
    rows = np.arange(len(labels))
    shape = (inputs.shape[1], len(active))

    def loss(params):
        coefficients = params.reshape(shape)
        logits = inputs @ coefficients
        normalizer = logsumexp(logits, axis=1)
        objective = weights @ (normalizer - logits[rows, targets]) + 0.025 * (params @ params)
        residual = np.exp(logits - normalizer[:, None])
        residual[rows, targets] -= 1
        gradient = inputs.T @ (weights[:, None] * residual) + 0.05 * coefficients
        return objective, gradient.ravel()

    result = minimize(loss, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 100})
    return active, mean, scale, result.x.reshape(shape)


def _standardize(features, mean, scale):
    z = np.clip((features - mean) / scale, -5.0, 5.0)
    return np.column_stack((z, 0.25 * z**2, np.ones(len(z))))


def _classify(times, scores):
    events = scores[:, 1:]
    labels = events.argmax(axis=1) + 1
    strength = events.max(axis=1)
    eligible = np.flatnonzero((strength > scores[:, 0]) & (events.sum(axis=1) >= 0.60))
    accepted = np.zeros(len(times), dtype=int)
    for i in eligible[np.argsort(-strength[eligible], kind="stable")]:
        # Same-class echoes get a wider exclusion window than a down/up pair.
        start = np.searchsorted(times, times[i] - 0.020, side="left")
        stop = np.searchsorted(times, times[i] + 0.020, side="right")
        nearby = accepted[start:stop]
        gap = np.abs(times[start:stop] - times[i])
        if np.any((nearby != 0) & ((nearby == labels[i]) | (gap < 0.012))):
            continue
        accepted[i] = labels[i]
    return accepted


def predict_events(audio, sr, training) -> dict[str, list[float]]:
    """Return sorted acoustic peak times in seconds for each acoustic class.

    Each training tuple contains normalized audio, its sample rate, and
    pre-aligned down/up timestamps in seconds. Every target candidate is
    assigned once, with rejected or suppressed candidates reported as other.
    """
    target = _Analysis(_as_audio(audio, "audio"), _as_rate(sr, "sample rate"))
    times = target.times(target.cand)
    labels = np.zeros(len(times), dtype=int)
    if len(times):
        features, classes, sessions = [], [], []
        for i, recording in enumerate(training):
            x, y = _examples(*recording)
            features.append(x)
            classes.extend(y)
            sessions.extend([i] * len(y))
        if np.any(classes):
            active, mean, scale, coefficients = _fit(
                np.vstack(features), np.asarray(classes), np.asarray(sessions)
            )
            logits = _standardize(target.X, mean, scale) @ coefficients
            scores = np.zeros((len(times), len(_CLASSES)))
            scores[:, active] = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            labels = _classify(times, scores)
    return {name: times[labels == kind].tolist() for kind, name in enumerate(_CLASSES)}
