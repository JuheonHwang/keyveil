"""Audit anonymous down/up timing and local acoustics in offline WAV captures."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from keyveil.benchmark import read_wav, same_audio, score, validate_offset_ms
from keyveil.experiment import (
    EVENT_CLASSES,
    HIGHBAND_HZ,
    SCENARIOS as TRAINING_SCENARIOS,
    TOLERANCE_S,
    _predict,
    _validate_predictions,
)
from keyveil.session import EPSILON_S, _bounded_match, _load_session_truth

SCENARIOS = (*TRAINING_SCENARIOS, "G", "H", "I")
FEATURE_RADIUS_S = 0.008
PEAK_FLOOR = 10 ** (-80 / 20)
ACOUSTIC_FIELDS = ("lag_ms", "raw_lag_ms", "rms_dbfs", "high_fraction", "spectral_centroid_hz")


@dataclass
class Capture:
    scenario: str
    wav_path: Path
    audio: np.ndarray
    rate: int
    labels: dict[str, list[float]]
    offset_ms: float
    offset_reliable: bool

    @property
    def duration(self):
        return len(self.audio) / self.rate

    def aligned(self, time):
        return time + self.offset_ms / 1000

    def training_example(self):
        labels = []
        for kind in EVENT_CLASSES:
            times = [self.aligned(time) for time in self.labels[kind]]
            labels.append([time for time in times if 0 <= time <= self.duration])
        return self.audio.copy(), self.rate, *labels


def _load_capture(directory):
    wav_path = directory / "capture.wav"
    audio, rate = read_wav(wav_path)
    truth_path = directory / "capture.json"
    downs, ups = _load_session_truth(truth_path, len(audio) / rate)
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    scenario = truth.get("scenario")
    if scenario not in SCENARIOS:
        raise ValueError(f"{directory}: capture.json must specify scenario A through I")
    analysis = json.loads((directory / "analysis.json").read_text(encoding="utf-8"))
    if not isinstance(analysis, dict) or type(analysis.get("offset_reliable")) is not bool:
        raise ValueError(f"{directory}: analysis.json must specify boolean offset_reliable")
    return Capture(
        scenario, wav_path, np.clip(audio, -1, 1), rate, {"down": downs, "up": ups},
        validate_offset_ms(analysis.get("offset_ms")), analysis["offset_reliable"],
    )


def _acoustic_peaks(audio, rate):
    """Find prominent local maxima of a 1 ms multichannel RMS envelope."""
    power = np.mean(np.square(audio, dtype=np.float64), axis=1)
    width = 2 * round(0.0005 * rate) + 1
    envelope = np.sqrt(np.maximum(0, uniform_filter1d(power, width, mode="constant")))
    padded = np.pad(envelope, 1)
    peaks, properties = find_peaks(
        padded, prominence=PEAK_FLOOR, wlen=max(3, round(0.012 * rate)),
    )
    return peaks[properties["prominences"] >= 0.2 * padded[peaks]] - 1


def _acoustics(capture, raw, aligned, peaks, peak_times):
    result = dict.fromkeys(ACOUSTIC_FIELDS)
    if not 0 <= aligned <= capture.duration:
        return result
    left = np.searchsorted(peak_times, aligned - TOLERANCE_S - EPSILON_S)
    right = np.searchsorted(peak_times, aligned + TOLERANCE_S + EPSILON_S, side="right")
    if left == right:
        return result
    nearest = left + np.argmin(np.abs(peak_times[left:right] - aligned))
    peak, time = peaks[nearest], peak_times[nearest]
    radius = max(1, round(FEATURE_RADIUS_S * capture.rate))
    window = capture.audio[max(0, peak - radius):peak + radius + 1].astype(np.float64)
    rms = np.sqrt(np.mean(window ** 2))
    result.update(
        lag_ms=float((time - aligned) * 1000),
        raw_lag_ms=float((time - raw) * 1000),
        rms_dbfs=float(20 * np.log10(rms)) if rms > 0 else None,
    )

    if len(window) < 3:
        return result
    spectrum = np.fft.rfft(window * np.hanning(len(window))[:, None], axis=0)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    power[1:] *= 2
    if len(window) % 2 == 0:
        power[-1] /= 2
    total = power.sum()
    if total > 0:
        frequencies = np.fft.rfftfreq(len(window), 1 / capture.rate)
        result.update(
            high_fraction=float(np.clip(power[frequencies > HIGHBAND_HZ].sum() / total, 0, 1)),
            spectral_centroid_hz=float(np.dot(frequencies, power) / total),
        )
    return result


def _match(labels, predictions, duration):
    # Preserve out-of-bounds labels as misses without moving them onto audio edges.
    inside = [time for time in labels if 0 <= time <= duration]
    outside = [time for time in labels if not 0 <= time <= duration]
    matches, fp, fn = _bounded_match(inside, predictions, TOLERANCE_S)
    return score(matches, fp, fn + outside), Counter(time for time, _, _ in matches)


def _events(capture, labels, matched):
    peaks = _acoustic_peaks(capture.audio, capture.rate)
    peak_times = peaks / capture.rate
    grouped = capture.scenario == "H" and all(
        len(capture.labels[kind]) == 30 for kind in EVENT_CLASSES
    )
    groups = ("weak", "normal", "strong")
    events = []
    for index, (aligned, kind, ordinal, raw) in enumerate(labels):
        hit = matched[aligned] > 0
        if hit:
            matched[aligned] -= 1
        overlaps = any(
            abs(labels[neighbor][0] - aligned) <= 2 * TOLERANCE_S + EPSILON_S
            for neighbor in (index - 1, index + 1)
            if 0 <= neighbor < len(labels)
        )
        events.append({
            "time_s": min(capture.duration, max(0.0, aligned)),
            "in_bounds": 0 <= aligned <= capture.duration,
            "kind": kind,
            "matched": hit,
            "group": groups[ordinal // 10] if grouped else None,
            "overlap": overlaps,
            **_acoustics(capture, raw, aligned, peaks, peak_times),
        })
    return events


def _distributions(events):
    buckets = defaultdict(list)
    for event in events:
        status = "matched" if event["matched"] else "unmatched"
        buckets[f"{event['kind']}/{status}"].append(event)
        if event["group"] is not None:
            buckets[event["group"]].append(event)
    result = {}
    for name, bucket in buckets.items():
        summary = {"events": len(bucket)}
        for field in ACOUSTIC_FIELDS:
            values = [event[field] for event in bucket if event[field] is not None]
            percentiles = np.percentile(values, [10, 50, 90]).tolist() if values else [None] * 3
            summary[field] = dict(zip(("p10", "median", "p90"), percentiles), count=len(values))
        result[name] = summary
    return result


def _audit_capture(capture, training):
    predicted = _predict(capture.audio.copy(), capture.rate, [s.training_example() for s in training])
    predictions = _validate_predictions(predicted, capture.duration)
    # Joint timing follows experiment: down/up predictions compete, and other abstains.
    peaks = sorted(time for kind in EVENT_CLASSES for time in predictions[kind])
    labels = sorted(
        (capture.aligned(time), kind, ordinal, time)
        for kind in EVENT_CLASSES
        for ordinal, time in enumerate(capture.labels[kind])
    )
    raw_metrics, _ = _match(sorted(time for _, _, _, time in labels), peaks, capture.duration)
    offset_metrics, matched = _match([time for time, _, _, _ in labels], peaks, capture.duration)
    events = _events(capture, labels, matched)
    return {
        "scenario": capture.scenario,
        "duration_s": capture.duration,
        "offset_ms": capture.offset_ms,
        "offset_reliable": capture.offset_reliable,
        "training_scenarios": [s.scenario for s in training],
        "raw_metrics": raw_metrics,
        "offset_metrics": offset_metrics,
        "other_candidates": len(predictions["other"]),
        "events": events,
        "distributions": _distributions(events),
    }


def run_audit(session_dirs, out_dir):
    """Write original WAVs and audit.json to a new directory."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    captures = sorted(
        (_load_capture(Path(path)) for path in session_dirs), key=lambda capture: capture.scenario,
    )
    scenarios = [capture.scenario for capture in captures]
    base_count = len(TRAINING_SCENARIOS)
    if tuple(scenarios[:base_count]) != TRAINING_SCENARIOS or len(set(scenarios)) != len(scenarios):
        raise ValueError("provide exactly one session each for A through F and at most one each for G, H, I")
    for a, b in combinations(captures, 2):
        if same_audio(a.audio, a.rate, b.audio, b.rate):
            raise ValueError(f"duplicate audio in scenarios {a.scenario} and {b.scenario}")

    base = captures[:base_count]
    results = [_audit_capture(target, [s for s in base if s is not target]) for target in captures]
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        for capture in captures:
            shutil.copyfile(capture.wav_path, out_dir / f"{capture.scenario}.wav")
        (out_dir / "audit.json").write_text(
            json.dumps({"sessions": results}, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dirs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run_audit(args.session_dirs, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
