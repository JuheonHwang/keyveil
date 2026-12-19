"""Offline detection and seeded replacement of short keyboard-like transients."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def _detection_band(audio, highpass, sr):
    if len(audio) < 6:
        return sosfiltfilt(highpass, audio, axis=0, padtype="even", padlen=len(audio) - 1)

    padding = max(9, round(0.001 * sr))
    distance = np.arange(padding, 0, -1)[:, None]
    interior = np.arange(1, 6)[:, None]

    def extend(edge):
        # Continue the local slope to avoid a cusp from even reflection.
        samples = edge[1:]
        steps = np.diff(samples, axis=0)
        slope = np.median(steps, axis=0)
        boundary = np.median(samples - interior * slope, axis=0)
        # Allow for curvature in the fit, but leave an outlying endpoint
        # out of the extension so its transient survives filtering.
        curvature = np.median(np.abs(np.diff(steps, axis=0)), axis=0)
        smooth = np.abs(edge[0] - boundary) <= 10 * curvature
        slope = np.where(smooth, edge[1] - edge[0], slope)
        boundary = np.where(smooth, edge[0], boundary)
        return boundary - distance * slope

    padded = np.concatenate((extend(audio[:6]), audio, extend(audio[:-7:-1])[::-1]))
    return sosfiltfilt(highpass, padded, axis=0, padtype=None)[padding:-padding]


def _event_frames(audio, sr):
    highpass = butter(2, min(1800, sr / 4), "highpass", fs=sr, output="sos")
    block_size = 10 * sr
    context = max(12, round(0.080 * sr))
    refractory = max(1, round(0.024 * sr))
    last_event = -refractory

    for start in range(0, len(audio), block_size):
        end = min(start + block_size, len(audio))
        left = max(0, start - context)
        right = min(len(audio), end + context)
        band = _detection_band(audio[left:right], highpass, sr)
        magnitude = np.max(np.abs(band), axis=1)
        radius = round(0.0004 * sr)
        envelope = maximum_filter1d(magnitude, size=2 * radius + 1)
        background = uniform_filter1d(envelope, size=2 * round(0.030 * sr) + 1)
        # A sustained bright sound raises its own threshold. Require both
        # local contrast and an absolute floor to keep quiet passages intact.
        threshold = np.maximum(0.008, 4.5 * background)
        peaks, _ = find_peaks(
            np.pad(envelope, 1), height=np.pad(threshold, 1), distance=refractory
        )
        for peak in peaks:
            envelope_peak = peak - 1
            onset_left = max(0, envelope_peak - radius)
            onset_right = min(len(magnitude), envelope_peak + radius + 1)
            frame = left + onset_left + np.argmax(magnitude[onset_left:onset_right])
            if start <= frame < end and frame - last_event >= refractory:
                yield frame
                last_event = frame


def _attenuate(audio, output, frame, sr, lowpass):
    attack = max(1, round(0.0025 * sr))
    hold = round(0.003 * sr)
    release = max(1, round(0.009 * sr))
    left = max(0, frame - attack)
    right = min(len(audio), frame + hold + release + 1)
    padding = max(9, round(0.008 * sr))
    padded_left = max(0, left - padding)
    segment = audio[padded_left : min(len(audio), right + padding)]
    low = sosfiltfilt(
        lowpass, segment, axis=0, padtype="even", padlen=min(9, len(segment) - 1)
    )
    low = low[left - padded_left : right - padded_left]

    offset = np.arange(left, right) - frame
    position = np.clip(np.minimum(1 + offset / attack, 1 - (offset - hold) / release), 0, 1)
    gain = 0.97 * (0.5 - 0.5 * np.cos(np.pi * position))
    output[left:right] += (low - audio[left:right]) * gain[:, None]


def _tap(sr, rng):
    time = np.arange(max(1, round(0.020 * sr))) / sr
    noise = rng.uniform(-1, 1, size=len(time) + 1)
    # A bright attack followed by a shorter, quieter mechanical clack.
    attack = np.diff(noise) * np.exp(-time / 0.0015)
    tail_time = np.maximum(0, time - 0.0035)
    resonance = np.sin(2 * np.pi * min(rng.uniform(700, 1100), sr / 4) * tail_time)
    clack = resonance * np.exp(-tail_time / 0.003)
    return rng.uniform(0.045, 0.075) * (attack + 0.45 * clack)


def process(audio, sr, seed=0, mode="replace"):
    """Return a processed float32 copy and the number of detected transients.

    Audio is normalized and shaped (frames, channels), with one or two channels.
    Both modes add the same seeded taps. Replace also softens the original
    transients around the detected onsets.
    """
    if mode not in ("replace", "add"):
        raise ValueError("mode must be 'replace' or 'add'")
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("audio must have shape (frames, 1) or (frames, 2)")
    if sr <= 0:
        raise ValueError("sample rate must be positive")

    output = audio.astype(np.float32, copy=True)
    if not len(audio):
        return output, 0

    rng = np.random.default_rng(seed)
    lowpass = butter(2, min(650, sr / 8), "lowpass", fs=sr, output="sos")
    count = 0
    for frame in _event_frames(audio, sr):
        if mode == "replace":
            _attenuate(audio, output, frame, sr, lowpass)
        tap = _tap(sr, rng)[: len(audio) - frame]
        output[frame : frame + len(tap)] += tap[:, None]
        count += 1

    np.clip(output, -1, 1, out=output)
    return output, count
