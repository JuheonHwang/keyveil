#!/usr/bin/env python3
"""Compare three aligned float WAV files in fixed-duration windows."""

import argparse

import numpy as np
from scipy.io import wavfile


def rms(samples):
    values = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("add")
    parser.add_argument("replace")
    parser.add_argument("--window", type=float, default=5.0, help="window duration in seconds")
    args = parser.parse_args()
    if not np.isfinite(args.window) or args.window <= 0:
        parser.error("window duration must be positive and finite")

    loaded = [wavfile.read(path) for path in (args.reference, args.add, args.replace)]
    sr, reference = loaded[0]
    if any(rate != sr or data.shape != reference.shape for rate, data in loaded):
        parser.error("inputs must have the same sample rate and shape")
    if reference.ndim not in (1, 2) or any(data.dtype.kind != "f" for _, data in loaded):
        parser.error("inputs must be mono or multichannel float WAV files")
    if sr <= 0 or len(reference) == 0:
        parser.error("inputs must contain audio with a positive sample rate")
    width = round(args.window * sr)
    if width < 1:
        parser.error("window duration must span at least one sample")

    reference, added, replaced = (data.astype(np.float64) for _, data in loaded)
    difference = added - reference
    active = np.abs(difference) > 1e-6
    if active.ndim == 2:
        active = np.any(active, axis=1)
    indices = np.flatnonzero(active)
    # Count a burst in the window containing its first active sample.
    starts = indices[np.r_[True, np.diff(indices) - 1 >= 0.020 * sr]] if indices.size else indices

    def report(label, start, end, count):
        print(f"{label} {start / sr:.3f}-{end / sr:.3f}s bursts={count} "
              f"original_rms={rms(reference[start:end]):.8f} "
              f"added_rms={rms(difference[start:end]):.8f} "
              f"replace_minus_add_rms={rms(replaced[start:end] - added[start:end]):.8f}")

    for start in range(0, len(reference), width):
        end = min(start + width, len(reference))
        count = np.searchsorted(starts, end) - np.searchsorted(starts, start)
        report("window", start, end, count)
    report("total", 0, len(reference), len(starts))


if __name__ == "__main__":
    main()
