"""Check detector false positives against anonymous release times and shuffled controls."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

DETECTORS = ("baseline", "flux", "adaptive", "neural")
SCENARIOS = tuple("ABCDEF")
COUNT_KEYS = ("tp", "fp", "fn")
TRIALS = 1000
SEED = 0
MIN_SHIFT_S = 0.5
RELEASE_TOLERANCE_S = 0.020 + 1e-12


def match_count(releases, false_positives):
    """Count maximum one-to-one matches between two sorted time sequences."""
    i = j = matches = 0
    while i < len(releases) and j < len(false_positives):
        delta = false_positives[j] - releases[i]
        if delta < -RELEASE_TOLERANCE_S:
            j += 1
        elif delta > RELEASE_TOLERANCE_S:
            i += 1
        else:
            matches += 1
            i += 1
            j += 1
    return matches


def read_object(directory, filename):
    try:
        value = json.loads((directory / filename).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"could not read {filename}") from None
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {filename}")
    return value


def sorted_times(values, field):
    if not isinstance(values, list) or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError(f"{field} must contain finite times")
    return sorted(values)


def read_session(directory):
    capture = read_object(directory, "capture.json")
    analysis = read_object(directory, "analysis.json")
    scenario = capture.get("scenario")
    if type(capture.get("version")) is not int or capture["version"] != 1:
        raise ValueError("capture version must be 1")
    if scenario not in SCENARIOS:
        raise ValueError("expected a scenario from A through F")

    duration = capture["duration_s"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("expected a positive finite duration_s")
    if scenario in "ABCD" and duration <= 2:
        raise ValueError("A–D sessions require duration_s greater than 2")
    offset = analysis["offset_ms"]
    if type(offset) not in (int, float) or not math.isfinite(offset):
        raise ValueError("expected a finite offset_ms")

    releases = sorted_times(capture["releases_s"], "releases_s")
    if any(not 0 <= release <= duration for release in releases):
        raise ValueError("releases_s must be within the capture duration")
    releases = np.asarray(releases) + offset / 1000

    observed_releases = releases.tolist()
    entries = {}
    for name in DETECTORS:
        entry = analysis["detectors"][name]
        counts = [entry["metrics"][key] for key in COUNT_KEYS]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(f"{name} requires nonnegative integer TP, FP and FN counts")
        fps = sorted_times(entry["fp_s"], "fp_s")
        if len(fps) != counts[1]:
            raise ValueError(f"{name} FP count disagrees with fp_s")
        observed = match_count(observed_releases, fps)
        stored_releases = sorted_times(entry["release_s"], "release_s")
        if scenario in "ABCD" and observed != len(stored_releases):
            raise ValueError(f"{name} observed release count disagrees with release_s")
        entries[name] = counts, fps, observed

    return scenario, duration, releases, entries


def shuffled_counts(releases, duration, entries, rng):
    counts = np.zeros((TRIALS, len(DETECTORS)), dtype=int)
    active = [(i, entries[name][1]) for i, name in enumerate(DETECTORS) if entries[name][1]]
    shifts = rng.uniform(MIN_SHIFT_S, duration - MIN_SHIFT_S, size=TRIALS)
    if releases.size and active:
        for i, shift in enumerate(shifts):
            shuffled = np.sort((releases + shift) % duration).tolist()
            for j, fps in active:
                counts[i, j] = match_count(shuffled, fps)
    return counts


def summarize(directories):
    rng = np.random.default_rng(SEED)
    micro = {name: [0, 0, 0] for name in DETECTORS}
    sessions = {name: [] for name in DETECTORS}
    total_null = np.zeros((TRIALS, len(DETECTORS)), dtype=int)
    controls = {
        scenario: {"duration_s": 0, "fp": dict.fromkeys(DETECTORS, 0)}
        for scenario in "EF"
    }

    for index, directory in enumerate(directories, start=1):
        try:
            scenario, duration, releases, entries = read_session(directory)
        except (KeyError, TypeError, OverflowError):
            raise ValueError(f"session {index}: invalid capture or analysis fields") from None
        except ValueError as exc:
            raise ValueError(f"session {index}: {exc}") from None

        if scenario in controls:
            controls[scenario]["duration_s"] += duration
            for name, (counts, _, _) in entries.items():
                controls[scenario]["fp"][name] += counts[1]
            continue

        null = shuffled_counts(releases, duration, entries, rng)
        total_null += null
        for i, (name, (counts, _, observed)) in enumerate(entries.items()):
            micro[name] = [total + count for total, count in zip(micro[name], counts)]
            sessions[name].append({
                "scenario": scenario,
                "observed": observed,
                "null_mean": float(null[:, i].mean()),
            })

    detectors = {}
    for i, name in enumerate(DETECTORS):
        tp, fp, fn = micro[name]
        low, high = np.quantile(total_null[:, i], [0.025, 0.975]).tolist()
        detectors[name] = {
            "micro": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            },
            "observed": sum(session["observed"] for session in sessions[name]),
            "null_mean": float(total_null[:, i].mean()),
            "null_q025": low,
            "null_q975": high,
            "sessions": sessions[name],
        }
    return {"trials": TRIALS, "detectors": detectors, "controls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        summary = summarize(args.session_dirs)
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(summary, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
