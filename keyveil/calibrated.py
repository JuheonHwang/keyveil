"""Device-calibrated binary click *timing* detector.

Purpose: find the moments of keyboard clicks so a broadcast recording can
suppress them.  Only event times are produced.  No key identity, no text and no
persisted model: a small regularized logistic classifier is fitted in memory on
a short calibration recording from the same device and discarded afterwards.

Pipeline
--------
1. Candidates: peaks of a high-passed transient envelope (0.5 ms grid) with a
   low local-contrast threshold (high recall, many false positives).
2. Generic shape features per candidate: attack sharpness, decay, width,
   full-band and high-band contrast, spectral band balance and flatness, and
   loudness relative to neighbouring transients (secondary release sounds are
   usually quieter followers of a stronger press).
3. Labels from calibration events: the nearest candidate within 15 ms of each
   event is positive, candidates further than 20 ms from every event negative.
   The calibration audio is also re-used with seeded speech-like overlays
   at two levels to cover a range of click-to-background ratios.
4. L2 logistic regression on standardized features plus squares; the strength
   is chosen by time-blocked cross validation and the decision threshold
   maximizes F0.5 (precision first) while keeping >= 90 % of attainable recall.
5. Inference: score, threshold, 20 ms non-maximum suppression, apply the median
   calibration timing offset.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.signal import butter, find_peaks, sosfiltfilt

__all__ = ["detect_calibrated"]

HOP_S = 0.0005
POSITIVE_S = 0.015
NEGATIVE_S = 0.020
NMS_S = 0.020
CANDIDATE_CONTRAST = 0.7  # natural-log envelope ratio over the preceding background
MIN_POSITIVES = 5
_TINY = 1e-9
_LAMBDAS = (0.01, 0.1, 1.0, 10.0)


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def _as_audio(audio, name):
    a = np.asarray(audio)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"{name} must have shape (frames, channels)")
    a = a.astype(np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def _as_rate(sr, name):
    if isinstance(sr, bool) or not np.isscalar(sr) or not np.isfinite(sr) or sr <= 0:
        raise ValueError(f"{name} must be a positive number")
    if sr < 4000:
        raise ValueError(f"{name} must be at least 4000 Hz")
    return float(sr)


# --------------------------------------------------------------------------
# Analysis of one recording
# --------------------------------------------------------------------------
class _Analysis:
    """Envelope grid, candidates and their features for one recording."""

    def __init__(self, audio, sr):
        self.sr = sr
        self.frames = len(audio)
        self.hop = max(1, int(round(HOP_S * sr)))
        cut = min(1500.0, 0.3 * sr)
        sos = butter(4, cut, "highpass", fs=sr, output="sos")
        padlen = min(len(audio) - 1, 3 * 27)
        if len(audio) > 30:
            band = np.max(
                np.abs(sosfiltfilt(sos, audio, axis=0, padlen=padlen)), axis=1
            )
        else:
            band = np.zeros(len(audio))
        nblk = int(np.ceil(len(audio) / self.hop))
        padded = np.zeros(nblk * self.hop)
        padded[: len(band)] = band
        blocks = padded.reshape(nblk, self.hop)
        self.env = blocks.max(axis=1)
        self.sub = blocks.argmax(axis=1)
        self.audio = audio
        self.logenv = np.log(self.env + _TINY)
        self._cs = np.concatenate(([0.0], np.cumsum(self.logenv)))
        self.floor = float(np.percentile(self.env, 10)) + 1e-6 if nblk else 1e-6
        self.cand = self._candidates()
        self.X = self._features() if len(self.cand) else np.zeros((0, len(_FEATURES)))

    # grid helpers -------------------------------------------------------
    def n(self, seconds):
        return max(1, int(round(seconds / (self.hop / self.sr))))

    def _mean_log(self, starts, stops):
        size = len(self.logenv)
        a = np.clip(starts, 0, size)
        b = np.clip(stops, 0, size)
        empty = b <= a
        b = np.where(empty, np.minimum(a + 1, size), b)
        a = np.where(empty, b - 1, a)
        a = np.maximum(a, 0)
        out = (self._cs[b] - self._cs[a]) / np.maximum(b - a, 1)
        return np.where(b > a, out, np.log(self.floor))

    def times(self, idx):
        return (idx * self.hop + self.sub[idx]) / self.sr

    # candidates -----------------------------------------------------------
    def _candidates(self):
        if len(self.env) < 3:
            return np.zeros(0, dtype=int)
        peaks, _ = find_peaks(self.logenv, distance=self.n(0.008))
        if not len(peaks):
            return peaks
        pre = self._mean_log(peaks - self.n(0.080), peaks - self.n(0.010))
        loud = self.env[peaks] > max(4.0 * self.floor, 2e-5)
        keep = loud & (self.logenv[peaks] - pre > CANDIDATE_CONTRAST)
        return peaks[keep]

    # features -------------------------------------------------------------
    def _features(self):
        p = self.cand
        L = self.logenv
        lp = L[p]
        pre = self._mean_log(p - self.n(0.080), p - self.n(0.010))
        post = self._mean_log(p + self.n(0.015), p + self.n(0.060))
        rise = lp - L[np.maximum(p - self.n(0.002), 0)]
        fall = lp - L[np.minimum(p + self.n(0.005), len(L) - 1)]
        level = lp - np.log(self.floor)

        width = np.empty(len(p))
        for i, k in enumerate(p):
            seg = self.env[max(0, k - self.n(0.020)) : k + self.n(0.040)]
            width[i] = np.count_nonzero(seg > self.env[k] / 3.0) * HOP_S
        width = np.log(width + HOP_S)

        # relation to neighbouring candidates (secondary/release sounds)
        prev_ratio = np.full(len(p), 3.0)
        next_ratio = np.full(len(p), 3.0)
        prev_gap = np.full(len(p), np.log(0.3))
        near, far = self.n(0.015), self.n(0.250)
        for i, k in enumerate(p):
            lo = np.searchsorted(p, k - far)
            hi = np.searchsorted(p, k - near, side="right")
            if hi > lo:
                prev_ratio[i] = lp[i] - lp[lo:hi].max()
                prev_gap[i] = np.log((k - p[lo + np.argmax(lp[lo:hi])]) * HOP_S)
            lo = np.searchsorted(p, k + near)
            hi = np.searchsorted(p, k + far, side="right")
            if hi > lo:
                next_ratio[i] = lp[i] - lp[lo:hi].max()
        prev_ratio = np.clip(prev_ratio, -3.0, 3.0)
        next_ratio = np.clip(next_ratio, -3.0, 3.0)

        spec = self._spectral(p)
        return np.column_stack(
            (lp - pre, lp - post, rise, fall, level, width,
             prev_ratio, next_ratio, prev_gap, spec)
        )

    def _spectral(self, p):
        sr = self.sr
        nwin = max(16, int(round(0.012 * sr)))
        npre = nwin
        taper = np.hanning(nwin)
        freqs = np.fft.rfftfreq(nwin, 1 / sr)
        edges = [0, 400, 2000, 6000, sr / 2 + 1]
        masks = [(freqs >= a) & (freqs < b) for a, b in zip(edges, edges[1:])]
        out = np.empty((len(p), 7))
        frames = self.audio.shape[0]
        for i, k in enumerate(p):
            centre = k * self.hop + self.sub[k]
            s = centre - int(round(0.002 * sr))
            seg = _segment(self.audio, s, nwin, frames)
            pseg = _segment(self.audio, s - int(round(0.010 * sr)) - npre, npre, frames)
            power = (np.abs(np.fft.rfft(seg * taper[:, None], axis=0)) ** 2).sum(axis=1)
            ppow = (np.abs(np.fft.rfft(pseg * taper[:, None], axis=0)) ** 2).sum(axis=1)
            total = power.sum() + _TINY
            fr = [np.log(power[m].sum() / total + 1e-6) if m.any() else np.log(1e-6)
                  for m in masks]
            nz = power[1:] + _TINY
            flat = np.mean(np.log(nz)) - np.log(np.mean(nz))
            full_contrast = np.log(total) - np.log(ppow.sum() + _TINY)
            hi = freqs >= 2000
            hi_contrast = np.log(power[hi].sum() + _TINY) - np.log(ppow[hi].sum() + _TINY)
            out[i] = (*fr, flat, np.clip(full_contrast, -10, 10), np.clip(hi_contrast, -10, 10))
        return out


_FEATURES = (
    "contrast_pre", "contrast_post", "rise", "fall", "level", "width",
    "prev_ratio", "next_ratio", "prev_gap",
    "frac_low", "frac_mid", "frac_high", "frac_air", "flatness",
    "full_contrast", "high_contrast",
)


def _segment(audio, start, size, frames):
    seg = np.zeros((size, audio.shape[1]))
    a, b = max(0, start), min(frames, start + size)
    if b > a:
        seg[a - start : b - start] = audio[a:b]
    return seg


# --------------------------------------------------------------------------
# Calibration labels and synthetic speech-like augmentation
# --------------------------------------------------------------------------
def _labels(times, events):
    """+1 nearest candidate per event (<=15 ms), 0 negative, -1 ignored."""
    y = np.full(len(times), -1, dtype=int)
    if not len(times):
        return y, np.zeros(0)
    d = np.full(len(times), np.inf)
    if len(events):
        idx = np.searchsorted(events, times)
        d = np.minimum(np.abs(times - events[np.maximum(idx - 1, 0)]),
                       np.abs(times - events[np.minimum(idx, len(events) - 1)]))
    y[d > NEGATIVE_S] = 0
    offsets = []
    for e in events:
        j = int(np.argmin(np.abs(times - e)))
        if abs(times[j] - e) <= POSITIVE_S:
            y[j] = 1
            offsets.append(e - times[j])
    return y, np.asarray(offsets)


def _speech_overlay(frames, channels, sr, amp, rng):
    """Seeded voiced-harmonic + fricative-noise overlay (hard negatives)."""
    t = np.arange(frames) / sr
    f0 = 120 + 40 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(h * phase) / h for h in range(1, int(min(4000, sr / 2.5) / 160)))
    syll = np.clip(np.sin(2 * np.pi * 3.7 * t + rng.uniform(0, 6)), 0, None) ** 1.5
    out = 1.2 * amp * voiced * syll / 2.0
    sos = butter(4, min(2500, 0.3 * sr), "highpass", fs=sr, output="sos")
    noise = sosfiltfilt(sos, rng.normal(size=frames)) if frames > 30 else np.zeros(frames)
    noise /= np.std(noise) + _TINY
    pos = 0.15
    while pos < frames / sr - 0.2:
        dur = rng.uniform(0.06, 0.20)
        a, b = int(pos * sr), min(frames, int((pos + dur) * sr))
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.minimum(
            (np.arange(b - a) / sr) / 0.015, (b - a - np.arange(b - a)) / sr / 0.015), 0, 1))
        out[a:b] += amp * rng.uniform(0.3, 1.0) * noise[a:b] * ramp
        pos += dur + rng.uniform(0.2, 0.6)
    return np.repeat(out[:, None], channels, axis=1)


# --------------------------------------------------------------------------
# Classifier
# --------------------------------------------------------------------------
def _expand(Z):
    return np.column_stack((Z, 0.3 * Z**2, np.ones(len(Z))))


def _fit(X, y, lam):
    mean = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0), 1e-3)
    A = _expand(np.clip((X - mean) / scale, -6, 6))
    npos, nneg = max(1, y.sum()), max(1, len(y) - y.sum())
    w_s = np.where(y == 1, 0.5 / npos, 0.5 / nneg)
    reg = np.ones(A.shape[1])
    reg[-1] = 0.0

    def loss(w):
        z = A @ w
        ll = np.logaddexp(0, z) - y * z
        sig = 0.5 * (1 + np.tanh(0.5 * z))
        g = A.T @ (w_s * (sig - y)) + 0.01 * lam * reg * w
        return float(w_s @ ll + 0.005 * lam * reg @ w**2), g

    res = minimize(loss, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500})
    return mean, scale, res.x


def _score(model, X):
    mean, scale, w = model
    z = _expand(np.clip((X - mean) / scale, -6, 6)) @ w
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def _nms(times, scores, keep):
    """Greedy 20 ms non-maximum suppression; returns kept indices."""
    idx = np.flatnonzero(keep)
    if not len(idx):
        return idx
    order = idx[np.argsort(-scores[idx], kind="stable")]
    chosen = np.zeros(len(times), dtype=bool)
    blocked = np.zeros(len(times), dtype=bool)
    for i in order:
        if blocked[i]:
            continue
        chosen[i] = True
        left = np.searchsorted(times, times[i] - NMS_S, side="right")
        right = np.searchsorted(times, times[i] + NMS_S, side="left")
        blocked[left:right] = True
    return np.flatnonzero(chosen)


def _choose_threshold(times, groups, y, scores, n_events):
    """Max F0.5 subject to recall >= 90 % of the recall at the lowest threshold."""
    qs = np.unique(np.quantile(scores, np.linspace(0, 0.995, 200)))

    def stats(t):
        tp = fp = 0
        for g in np.unique(groups):
            m = groups == g
            k = _nms(times[m], scores[m], scores[m] >= t)
            yy = y[m][k]
            tp += int(np.sum(yy == 1))
            fp += int(np.sum(yy == 0))
        return tp, fp

    max_tp = stats(qs[0])[0]
    best, best_t = -1.0, qs[0]
    for t in qs:
        tp, fp = stats(t)
        if tp < 0.9 * max_tp:
            break
        p = tp / max(tp + fp, 1)
        r = tp / max(n_events, 1)
        f = 1.25 * p * r / max(0.25 * p + r, 1e-12)
        if f > best + 1e-12:
            best, best_t = f, t
    return float(best_t)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def detect_calibrated(audio, sr, calibration_audio, calibration_sr, calibration_events_s) -> list[float]:
    """Return sorted click times (seconds) in ``audio``.

    ``audio``/``calibration_audio`` are normalized float arrays shaped
    (frames, channels); ``calibration_events_s`` are click times in the
    calibration recording, already aligned by the caller.  Raises ValueError
    for invalid input or a calibration with fewer than 5 usable clicks.
    """
    sr = _as_rate(sr, "sr")
    csr = _as_rate(calibration_sr, "calibration_sr")
    x = _as_audio(audio, "audio")
    cal = _as_audio(calibration_audio, "calibration_audio")
    events = np.asarray(list(calibration_events_s), dtype=np.float64).ravel()
    if not np.all(np.isfinite(events)):
        raise ValueError("calibration_events_s must be finite")
    cal_dur = len(cal) / csr
    if np.any(events < 0) or np.any(events > cal_dur + 1e-6):
        raise ValueError("calibration_events_s outside the calibration audio")
    events = np.sort(events)

    clean = _Analysis(cal, csr)
    t_clean = clean.times(clean.cand)
    y_clean, offsets = _labels(t_clean, events)
    if np.sum(y_clean == 1) < MIN_POSITIVES:
        raise ValueError("calibration has fewer than 5 detectable clicks")
    offset = float(np.clip(np.median(offsets), -0.010, 0.010))

    if not len(x):
        return []
    target = _Analysis(x, sr)
    if not len(target.cand):
        return []

    # Synthetic speech overlay at the level of typical click peaks.
    rng = np.random.default_rng(20261219)
    amp = float(np.median(clean.env[clean.cand[y_clean == 1]]))
    features, time_sets, labels = [clean.X], [t_clean], [y_clean]
    for gain in (0.5, 0.75):
        overlay = _speech_overlay(len(cal), cal.shape[1], csr, gain * amp, rng)
        augmented = _Analysis(cal + overlay, csr)
        candidate_times = augmented.times(augmented.cand)
        candidate_labels, _ = _labels(candidate_times, events)
        features.append(augmented.X)
        time_sets.append(candidate_times)
        labels.append(candidate_labels)

    X = np.vstack(features)
    T = np.concatenate(time_sets)
    Y = np.concatenate(labels)
    G = np.repeat(np.arange(len(time_sets)), [len(t) for t in time_sets])
    use = Y >= 0
    if np.sum(Y[use] == 0) < 3:
        # Nothing to reject on this device: keep every candidate.
        keep = np.ones(len(target.cand), bool)
        k = _nms(target.times(target.cand), target.X[:, 0], keep)
        return _finalize(target.times(target.cand)[k] + offset, len(x) / sr)

    # Keep the same time blocks together across all versions of the recording.
    nfold = int(min(5, max(2, np.sum(y_clean == 1) // 10)))
    fold = np.minimum((T / max(cal_dur, 1e-9) * nfold).astype(int), nfold - 1)
    best = None
    for lam in _LAMBDAS:
        oof = np.full(len(Y), np.nan)
        for f in range(nfold):
            tr = use & (fold != f)
            te = use & (fold == f)
            if not te.any() or len(np.unique(Y[tr])) < 2:
                continue
            oof[te] = _score(_fit(X[tr], Y[tr], lam), X[te])
        ok = use & np.isfinite(oof)
        if not ok.any():
            continue
        p = np.clip(oof[ok], 1e-6, 1 - 1e-6)
        yy = Y[ok]
        wt = np.where(yy == 1, 0.5 / max(1, yy.sum()), 0.5 / max(1, len(yy) - yy.sum()))
        ll = float(-np.sum(wt * (yy * np.log(p) + (1 - yy) * np.log(1 - p))))
        if best is None or ll < best[0]:
            best = (ll, lam, oof)
    lam = best[1] if best else 1.0
    oof = best[2] if best else None

    if oof is not None and np.isfinite(oof[use]).all():
        sel = use
        thr = _choose_threshold(T[sel], G[sel], Y[sel], oof[sel], len(time_sets) * len(events))
    else:
        thr = 0.5
    model = _fit(X[use], Y[use], lam)

    scores = _score(model, target.X)
    times = target.times(target.cand)
    k = _nms(times, scores, scores >= thr)
    return _finalize(times[k] + offset, len(x) / sr)


def _finalize(times, duration):
    return sorted(float(t) for t in np.clip(times, 0.0, duration))
