"""Evaluate anonymous acoustic transient times against a timing-only session."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from keyveil.benchmark import (
    DEFAULT_TOLERANCE_MS,
    DURATION_SLACK_S,
    _clean_times,
    default_detect_all,
    match_events,
    read_wav,
    score,
    validate_detections,
)

DOWN_TOLERANCE_S = DEFAULT_TOLERANCE_MS / 1000
RELEASE_TOLERANCE_S = 0.020
OFFSET_TOLERANCE_S = 0.010
OFFSET_GRID_MS = range(-100, 151, 2)
EPSILON_S = 1e-12
MAX_ASSIGNMENT_CELLS = 65_536


def _load_session_truth(path, audio_duration):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    legacy_fields = {"version", "duration_s", "events_s"}
    extended_fields = legacy_fields | {"releases_s", "scenario"}
    if not isinstance(doc, dict) or doc.keys() not in (legacy_fields, extended_fields):
        raise ValueError("invalid timing-only truth fields")
    if type(doc["version"]) is not int or doc["version"] != 1:
        raise ValueError("truth version must be 1")
    duration = doc["duration_s"]
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or abs(duration - audio_duration) > DURATION_SLACK_S
    ):
        raise ValueError("invalid truth duration for WAV")
    try:
        downs = sorted(_clean_times(doc["events_s"], "events_s", duration, 0))
        releases = _clean_times(doc.get("releases_s", []), "releases_s", duration, 0)
    except ValueError:
        raise ValueError("invalid truth event times") from None
    if "scenario" in doc and doc["scenario"] not in tuple("ABCDEFGHI"):
        raise ValueError("scenario must be A through I")
    if any(a > b for a, b in zip(releases, releases[1:])):
        raise ValueError("release times must be sorted")
    return downs, releases


def _ordered_pairs(labels, peaks, tolerance_s, shift_s=0.0):
    """Yield a maximum-cardinality matching in linear time for sorted inputs."""
    i = j = 0
    limit = tolerance_s + EPSILON_S
    while i < len(labels) and j < len(peaks):
        error = peaks[j] - (labels[i] + shift_s)
        if error < -limit:
            j += 1
        elif error > limit:
            i += 1
        else:
            yield i, j
            i += 1
            j += 1


def _bounded_match(labels, peaks, tolerance_s):
    """Use benchmark matching with a linear fallback for oversized components."""
    if not labels or not peaks:
        return [], list(peaks), list(labels)

    times = np.asarray(labels, dtype=float)
    lo = np.searchsorted(peaks, times - tolerance_s - EPSILON_S, side="left")
    hi = np.searchsorted(peaks, times + tolerance_s + EPSILON_S, side="right")
    # A component ends when successive labels stop sharing candidate peaks.
    cuts = np.flatnonzero(lo[1:] >= hi[:-1]) + 1
    bounds = np.concatenate(([0], cuts, [len(times)]))
    starts, ends = bounds[:-1], bounds[1:]
    oversized = (ends - starts) * (hi[ends - 1] - lo[starts]) > MAX_ASSIGNMENT_CELLS
    if not oversized.any():
        return match_events(labels, peaks, tolerance_s)

    matches, fp, fn = [], [], []
    label_start = peak_start = 0
    for start, end in zip(starts[oversized], ends[oversized]):
        peak_lo, peak_hi = lo[start], hi[end - 1]
        m, p, f = match_events(labels[label_start:start], peaks[peak_start:peak_lo], tolerance_s)
        matches.extend(m)
        fp.extend(p)
        fn.extend(f)

        group_labels, group_peaks = labels[start:end], peaks[peak_lo:peak_hi]
        next_label = next_peak = 0
        for i, j in _ordered_pairs(group_labels, group_peaks, tolerance_s):
            t, p = group_labels[i], group_peaks[j]
            matches.append((t, p, p - t))
            fp.extend(group_peaks[next_peak:j])
            fn.extend(group_labels[next_label:i])
            next_label, next_peak = i + 1, j + 1
        fp.extend(group_peaks[next_peak:])
        fn.extend(group_labels[next_label:])
        label_start, peak_start = end, peak_hi

    m, p, f = match_events(labels[label_start:], peaks[peak_start:], tolerance_s)
    return matches + m, fp + p, fn + f


def _estimate_offset(downs, baseline):
    """Scan signed offsets for concentrated one-to-one support and refine by median."""
    available = min(len(downs), len(baseline))
    if available < 3:
        return 0.0, False

    votes = [
        sum(1 for _ in _ordered_pairs(downs, baseline, OFFSET_TOLERANCE_S, ms / 1000))
        for ms in OFFSET_GRID_MS
    ]
    best = max(votes)
    # Require broad coverage on both sides so a few coincident peaks cannot
    # calibrate a long unrelated sequence.
    if best < max(3, math.ceil(0.4 * available), math.ceil(0.2 * max(len(downs), len(baseline)))):
        return 0.0, False

    winners = [ms for ms, count in zip(OFFSET_GRID_MS, votes) if count == best]
    center = winners[len(winners) // 2]
    runner_up = max(count for ms, count in zip(OFFSET_GRID_MS, votes) if abs(ms - center) >= 22)
    if best - runner_up < max(1, math.ceil(0.15 * best)):
        return 0.0, False

    shift = center / 1000
    aligned = [t + shift for t in downs]
    matches, _, _ = _bounded_match(aligned, baseline, OFFSET_TOLERANCE_S)
    refined = shift + float(np.median([error for _, _, error in matches]))
    return min(150.0, max(-100.0, refined * 1000)), True


def analyze_session(wav_path, truth_path):
    """Return compact detector metrics and marker times on the audio timeline."""
    audio, rate = read_wav(wav_path)
    duration = len(audio) / rate
    downs, releases = _load_session_truth(truth_path, duration)
    detections = validate_detections(default_detect_all(audio, rate), duration, rate)
    offset_ms, reliable = _estimate_offset(downs, detections["baseline"])
    shift = offset_ms / 1000
    aligned_downs = [t + shift for t in downs]
    aligned_releases = [t + shift for t in releases]

    detectors = {}
    for name, peaks in detections.items():
        matches, fp, fn = _bounded_match(aligned_downs, peaks, DOWN_TOLERANCE_S)
        release_matches, _, _ = _bounded_match(aligned_releases, fp, RELEASE_TOLERANCE_S)
        detectors[name] = {
            "metrics": score(matches, fp, fn),
            "fp_s": fp,
            "fn_s": [min(duration, max(0.0, t)) for t in fn],
            "release_s": sorted(p for _, p, _ in release_matches),
        }
    return {"offset_ms": offset_ms, "offset_reliable": reliable, "detectors": detectors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("truth")
    args = parser.parse_args(argv)
    try:
        result = analyze_session(args.wav, args.truth)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
