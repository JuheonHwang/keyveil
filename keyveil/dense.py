"""Dense multi-band acoustic event detection for offline transient suppression."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import logsumexp

from .calibrated import _as_audio, _as_rate, _speech_overlay
from .press_release import _fit, _nearest_pairs, _standardize

_CLASSES = ("other", "down", "up")
_POWER_FLOOR = 1e-12
_BAND_EDGES = (180, 550, 1200, 2200, 3800, 5600, 7800, 12000)


def _band_power(audio, sr, hop):
    """Compute short-time band power in batches, preserving stereo energy."""
    width = max(16, 4 * hop)
    window = np.hanning(width)
    bins = np.fft.rfftfreq(width, 1 / sr)
    band = np.searchsorted(_BAND_EDGES, bins, side="right")
    bands = np.eye(len(_BAND_EDGES) + 1)[band]
    bands *= 2 / (width * np.sum(window**2))
    frames = np.arange(0, len(audio), hop)
    padded = np.pad(audio, ((width // 2, width // 2), (0, 0)))
    output = np.zeros((len(frames), bands.shape[1]))
    for start in range(0, len(frames), 2048):
        centres = frames[start:start + 2048]
        windows = padded[centres[:, None] + np.arange(width)]
        spectrum = np.fft.rfft(windows * window[None, :, None], axis=1)
        power = np.mean(spectrum.real**2 + spectrum.imag**2, axis=2)
        output[start:start + len(centres)] = power @ bands
    return output


class _Analysis:
    def __init__(self, audio, sr):
        self.hop = max(1, round(sr * 0.001))
        self.step = self.hop / sr
        self.power = _band_power(audio, sr, self.hop)
        self.candidates = self._candidates()
        self.times = self.candidates * self.step

    def _at(self, frames, offsets):
        steps = np.round(np.asarray(offsets) / self.step).astype(int)
        return self.power[np.clip(frames[:, None] + steps, 0, len(self.power) - 1)]

    def _candidates(self):
        if not len(self.power):
            return np.empty(0, dtype=int)
        local = uniform_filter1d(self.power, size=23, axis=0, origin=5)
        prev = np.maximum(np.arange(len(self.power)) - 3, 0)
        background = 0.6 * self.power[prev] + 0.4 * np.maximum(local, 0)
        gain = np.log1p(self.power / (background + 16 * _POWER_FLOOR))
        loud = self.power > 36 * _POWER_FLOOR
        # Adjacent bands help, but a narrow-band release can qualify on its own.
        novelty = np.sort(gain * loud, axis=1)
        strength = novelty[:, -1] + 0.35 * novelty[:, -2]
        peaks, _ = find_peaks(np.pad(strength, 1), height=1.19,
                              distance=max(1, round(0.004 / self.step)))
        return peaks - 1

    def features(self, frames):
        attack = self._at(frames, (-0.001, 0, 0.001, 0.002)).max(axis=1)
        before = self._at(frames, (-0.032, -0.024, -0.016, -0.008))
        after = self._at(frames, (0.008, 0.016, 0.024, 0.032))
        context = np.quantile(np.concatenate((before, after), axis=1), 0.35, axis=1)
        transient = np.maximum(attack - context, 0)
        total = transient.sum(axis=1, keepdims=True)
        shape = np.log((transient + _POWER_FLOOR) /
                       (total + transient.shape[1] * _POWER_FLOOR) + 0.002)
        # Adjacent-band levels capture shifts near filter boundaries.
        slopes = np.log1p(transient[:, 1:] / (total + _POWER_FLOOR) * 10)
        slopes -= np.log1p(transient[:, :-1] / (total + _POWER_FLOOR) * 10)
        contrast = np.log1p(transient / (context + 16 * _POWER_FLOOR))
        tail = self._at(frames, (0.003, 0.005, 0.007)).mean(axis=1)
        short_pre = self._at(frames, (-0.007, -0.005, -0.003)).mean(axis=1)
        power = attack.sum(axis=1) + _POWER_FLOOR
        pre_ratio = np.log(power / (short_pre.sum(axis=1) + _POWER_FLOOR))
        tail_ratio = np.log(power / (tail.sum(axis=1) + _POWER_FLOOR))
        high_ratio = np.log((attack[:, 4:].sum(axis=1) + _POWER_FLOOR) /
                            (tail[:, 4:].sum(axis=1) + _POWER_FLOOR))
        # A nearby earlier attack with the same spectrum is evidence of a
        # reflection. Compare matching bands so a distinct release can pass.
        earlier = self._at(frames, np.arange(-0.019, -0.008, 0.001))
        dominant = transient / (total + _POWER_FLOOR)
        earlier_level = np.max(np.einsum("ntb,nb->nt", earlier, dominant), axis=1)
        level = np.einsum("nb,nb->n", attack, dominant)
        repeat_ratio = np.log((earlier_level + _POWER_FLOOR) / (level + _POWER_FLOOR))
        return np.column_stack((shape, slopes, contrast, pre_ratio, tail_ratio, high_ratio,
                                repeat_ratio))


def _training_data(audio, sr, downs, ups, rng):
    sr = _as_rate(sr, "training sample rate")
    audio = _as_audio(audio, "training audio")
    down, up = (np.asarray(list(times), dtype=float) for times in (downs, ups))
    events = np.concatenate((down, up))
    if events.ndim != 1 or not np.all(np.isfinite(events)):
        raise ValueError("training events must be finite seconds")
    if np.any((events < 0) | (events > len(audio) / sr)):
        raise ValueError("training events outside the audio")

    clean = _Analysis(audio, sr)
    kinds = np.repeat([1, 2], [len(down), len(up)])
    pairs = list(_nearest_pairs(clean.times, events, 0.015))
    labels = np.zeros(len(clean.times), dtype=int)
    for i, j in pairs:
        labels[j] = kinds[i]
    yield clean.features(clean.candidates), labels
    if not pairs:
        return

    # Anchor the mixed labels to the clean acoustic peaks rather than reusing
    # the annotation lag when new speech candidates appear nearby.
    positive = labels != 0
    anchors = clean.times[positive]
    anchor_kinds = labels[positive]
    amp = np.median(np.sqrt(clean.power[clean.candidates[positive]].sum(axis=1)))
    mixed = audio + _speech_overlay(len(audio), audio.shape[1], sr, 1.3 * amp, rng)
    # Blend in label-free context from the same training recording. A smooth
    # mask removes both the labeled impact and its local decay before rolling.
    envelope = np.ones(len(audio))
    for time in events:
        centre = round(time * sr)
        radius = round(0.050 * sr)
        samples = np.arange(max(0, centre - radius), min(len(audio), centre + radius))
        fade = np.clip((np.abs(samples - centre) / sr - 0.025) / 0.025, 0, 1)
        envelope[samples] *= 0.5 - 0.5 * np.cos(np.pi * fade)
    background = audio * envelope[:, None]
    rms = np.sqrt(np.mean(background**2))
    mixed += min(1.0, 0.7 * amp / max(rms, 1e-6)) * np.roll(
        background, int(rng.integers(len(audio))), axis=0
    )
    augmented = _Analysis(mixed, sr)
    augmented_labels = np.zeros(len(augmented.times), dtype=int)
    for i, j in _nearest_pairs(augmented.times, anchors, 0.006):
        augmented_labels[j] = anchor_kinds[i]
    yield augmented.features(augmented.candidates), augmented_labels
    if np.all(labels) and np.all(augmented_labels):
        quiet = np.argsort(clean.power.sum(axis=1), kind="stable")[:8]
        yield clean.features(quiet), np.zeros(len(quiet), dtype=int)


def _classify(times, probabilities, repeat_ratio):
    strengths = probabilities[:, 1:].max(axis=1)
    kinds = probabilities[:, 1:].argmax(axis=1) + 1
    # Break close scoring ties in favor of the first, stronger attack in
    # matching bands. Independent rapid attacks retain their class windows.
    priority = strengths - 0.05 * np.clip(repeat_ratio, 0, 3)
    eligible = np.flatnonzero((priority > probabilities[:, 0]) &
                              (1 - probabilities[:, 0] >= 0.60))
    accepted = np.zeros(len(times), dtype=int)
    blocked = np.zeros((len(times), len(_CLASSES)), dtype=bool)
    for i in eligible[np.argsort(-priority[eligible], kind="stable")]:
        kind = kinds[i]
        if blocked[i, kind]:
            continue
        accepted[i] = kind
        left, right = np.searchsorted(times, [times[i] - 0.020, times[i] + 0.020])
        blocked[left:right, kind] = True
        left, right = np.searchsorted(times, [times[i] - 0.009, times[i] + 0.009])
        blocked[left:right, 1:] = True
    return accepted


def predict_events(audio, sr, training) -> dict[str, list[float]]:
    """Return sorted down, up and other candidate times in seconds.

    Fit on pre-aligned (audio, sample rate, downs, ups) training tuples.
    Every target candidate is assigned once, including suppressed duplicates.
    """
    target = _Analysis(_as_audio(audio, "audio"), _as_rate(sr, "sample rate"))
    labels = np.zeros(len(target.times), dtype=int)
    if len(target.times):
        rng = np.random.default_rng(20261219)
        features, classes, sessions = [], [], []
        for i, recording in enumerate(training):
            for x, y in _training_data(*recording, rng):
                features.append(x)
                classes.append(y)
                sessions.append(np.full(len(y), i, dtype=int))
        if any(y.any() for y in classes):
            active, mean, scale, coefficients = _fit(
                np.vstack(features), np.concatenate(classes), np.concatenate(sessions)
            )
            inputs = target.features(target.candidates)
            logits = _standardize(inputs, mean, scale) @ coefficients
            probabilities = np.zeros((len(labels), len(_CLASSES)))
            probabilities[:, active] = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            labels = _classify(target.times, probabilities, inputs[:, -1])
    return {name: target.times[labels == kind].tolist()
            for kind, name in enumerate(_CLASSES)}
