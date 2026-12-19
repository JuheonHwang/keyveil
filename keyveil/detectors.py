"""Offline acoustic onset timing and a synthetic evaluation fixture.

The neural model learns from synthetic examples only. Its scores have not
been calibrated on microphone recordings, speech, or real typing.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .dsp import _event_frames


_METHODS = ("baseline", "flux", "adaptive", "neural")
_FLOOR = 0.00008


def _spectral_features(audio, sr):
    """Return per-channel measurements on a roughly 1 ms time grid."""
    hop = max(1, round(0.001 * sr))
    size = min(len(audio), max(4, round(0.004 * sr)))
    windows = np.lib.stride_tricks.sliding_window_view(audio, size, axis=0)[::hop]
    taper = np.hanning(size)
    frequencies = np.fft.rfftfreq(size, 1 / sr)
    bright = frequencies >= min(1800, sr / 4)
    scale = np.sqrt(2 / (size * np.sum(taper**2)))
    energy = np.empty(windows.shape[:2])
    flux = np.zeros_like(energy)
    total = np.empty_like(energy)
    previous = None
    for start in range(0, len(windows), 2048):
        end = min(len(windows), start + 2048)
        spectrum = np.abs(np.fft.rfft(windows[start:end] * taper))
        upper = spectrum[..., bright]
        prior = upper[0] if previous is None else previous
        rise = np.diff(upper, axis=0, prepend=prior[None])
        flux[start:end] = scale * np.linalg.norm(np.maximum(rise, 0), axis=-1)
        energy[start:end] = scale * np.linalg.norm(upper, axis=-1)
        total[start:end] = scale * np.linalg.norm(spectrum, axis=-1)
        previous = upper[-1].copy()

    context = 2 * round(0.030 * sr / hop) + 1
    local_energy = uniform_filter1d(energy, size=context, axis=0, mode="nearest")
    local_flux = uniform_filter1d(flux, size=context, axis=0, mode="nearest")
    return hop, size // 2, energy, flux, total, local_energy, local_flux


def _model_features(energy, flux, total, local_energy, local_flux):
    return np.stack(
        (
            np.log1p(energy / _FLOOR),
            np.log1p(energy / np.maximum(local_energy, _FLOOR)),
            np.log1p(flux / np.maximum(local_flux, _FLOOR)),
            energy / np.maximum(total, _FLOOR),
        ),
        axis=-1,
    )


@lru_cache(maxsize=1)
def _neural_model():
    """Fit a four-input, eight-hidden-unit MLP with seeded synthetic audio."""
    rng = np.random.default_rng(701)
    sr = 16_000
    time = np.arange(sr // 4) / sr
    training = []
    targets = []
    for index in range(48):
        tone = np.sin(2 * np.pi * rng.uniform(180, 6200) * time + rng.uniform(0, 6))
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(2, 8) * time)
        audio = rng.uniform(0, 0.12) * tone * envelope
        audio += rng.normal(0, 10 ** rng.uniform(-5, -2.4), len(time))
        frame = rng.integers(sr // 12, sr // 6)
        if index % 4:
            attack = np.diff(rng.normal(size=49))
            decay = np.exp(-np.arange(len(attack)) / rng.uniform(3, 16))
            audio[frame : frame + len(attack)] += 10 ** rng.uniform(-2.6, -0.8) * attack * decay

        hop, center, *measurements = _spectral_features(audio[:, None], sr)
        features = _model_features(*measurements)[:, 0]
        offsets = np.arange(len(features)) * hop + center - frame
        positive = np.flatnonzero((offsets >= -hop) & (offsets <= 2 * hop))
        negative = np.flatnonzero(np.abs(offsets) > 10 * hop)
        training.append(features[rng.choice(negative, size=20, replace=False)])
        targets.extend([0.0] * 20)
        if index % 4:
            training.append(np.repeat(features[positive], 6, axis=0))
            targets.extend([1.0] * (6 * len(positive)))

    examples = np.concatenate(training)
    labels = np.asarray(targets)
    mean = examples.mean(axis=0)
    scale = np.maximum(examples.std(axis=0), 0.1)
    inputs = (examples - mean) / scale
    weights = rng.normal(0, 0.3, (inputs.shape[1], 8))
    hidden_bias = np.zeros(8)
    output = rng.normal(0, 0.3, 8)
    output_bias = 0.0
    for _ in range(240):
        hidden = np.tanh(inputs @ weights + hidden_bias)
        logits = hidden @ output + output_bias
        error = (1 / (1 + np.exp(-logits)) - labels) / len(labels)
        hidden_error = error[:, None] * output * (1 - hidden**2)
        output -= 0.15 * (hidden.T @ error)
        output_bias -= 0.15 * error.sum()
        weights -= 0.15 * (inputs.T @ hidden_error)
        hidden_bias -= 0.15 * hidden_error.sum(axis=0)
    return mean, scale, weights, hidden_bias, output, output_bias


def _neural_scores(features):
    mean, scale, weights, hidden_bias, output, output_bias = _neural_model()
    hidden = np.tanh(((features - mean) / scale) @ weights + hidden_bias)
    return hidden @ output + output_bias


def _peak_times(scores, threshold, hop, center, sr):
    peaks, _ = find_peaks(
        np.pad(scores.max(axis=1), 1, constant_values=-np.inf),
        height=threshold,
        distance=max(1, round(0.024 * sr / hop)),
    )
    return (((peaks - 1) * hop + center) / sr).tolist()


def detect_all(audio, sr) -> dict[str, list[float]]:
    """Return sorted onset times in seconds for normalized (frames, channels) audio."""
    if audio.ndim != 2 or not audio.shape[1]:
        raise ValueError("audio must have shape (frames, channels) with at least one channel")
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("sample rate must be a positive integer")
    results = {method: [] for method in _METHODS}
    if not len(audio):
        return results
    results["baseline"] = [float(frame / sr) for frame in _event_frames(audio, sr)]
    if len(audio) < 4:
        return results

    hop, center, energy, flux, total, local_energy, local_flux = _spectral_features(audio, sr)
    flux_scores = flux / np.maximum(local_flux, _FLOOR)
    adaptive_scores = energy / np.maximum(local_energy, _FLOOR)
    neural_scores = _neural_scores(_model_features(energy, flux, total, local_energy, local_flux))
    results["flux"] = _peak_times(flux_scores, 4.0, hop, center, sr)
    results["adaptive"] = _peak_times(adaptive_scores, 4.0, hop, center, sr)
    results["neural"] = _peak_times(neural_scores, 1.4, hop, center, sr)
    return results


def _write_fixture(directory):
    # Different seed, sample rate, and transient family from neural training.
    sr = 24_000
    rng = np.random.default_rng(281)
    time = np.arange(3 * sr) / sr
    audio = 0.025 * np.sin(2 * np.pi * 370 * time)
    audio += (0.00015 + 0.0015 * (time / time[-1]) ** 2) * rng.normal(size=len(time))
    frames = [round(seconds * sr) for seconds in (0.19, 0.51, 0.55, 1.11, 1.72, 2.34, 2.77)]
    attack_time = np.arange(round(0.006 * sr)) / sr
    for frame, gain in zip(frames, (0.09, 0.009, 0.045, 0.022, 0.13, 0.007, 0.055)):
        frequency = rng.uniform(2900, 4600)
        ring = np.cos(2 * np.pi * frequency * attack_time)
        ring += 0.45 * np.cos(2 * np.pi * frequency * 1.63 * attack_time)
        audio[frame : frame + len(ring)] += gain * ring * np.exp(-attack_time / 0.0007)

    directory.mkdir(parents=True)
    wavfile.write(directory / "capture.wav", sr, np.round(audio * 32767).astype(np.int16))
    truth = {"version": 1, "duration_s": len(audio) / sr, "events_s": [frame / sr for frame in frames]}
    (directory / "capture.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic acoustic timing fixture.")
    parser.add_argument("out", type=Path, metavar="NEW_DIR")
    args = parser.parse_args()
    try:
        _write_fixture(args.out)
    except FileExistsError:
        parser.error(f"output directory already exists: {args.out}")


if __name__ == "__main__":
    main()
