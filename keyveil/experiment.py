"""Compare offline acoustic replacement in six leave-one-session-out folds."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

from keyveil import dsp
from keyveil.benchmark import _clean_times, read_wav, same_audio, score, validate_offset_ms
from keyveil.session import _bounded_match, _load_session_truth

SCENARIOS = tuple("ABCDEF")
EVENT_CLASSES = ("down", "up")
PREDICTION_CLASSES = (*EVENT_CLASSES, "other")
TOLERANCE_S = 0.020
LABEL_RADIUS_S = 0.010
HIGHBAND_HZ = 1800


@dataclass
class Session:
    scenario: str
    audio: np.ndarray
    rate: int
    downs: list[float]
    ups: list[float]
    offset_ms: float
    offset_reliable: bool

    @property
    def duration(self):
        return len(self.audio) / self.rate

    def training_example(self):
        return self.audio.copy(), self.rate, self.downs.copy(), self.ups.copy()


def _load_session(directory):
    audio, rate = read_wav(directory / "capture.wav")
    truth_path = directory / "capture.json"
    downs, ups = _load_session_truth(truth_path, len(audio) / rate)
    scenario = json.loads(truth_path.read_text(encoding="utf-8")).get("scenario")
    if scenario not in SCENARIOS:
        raise ValueError(f"{directory}: capture.json must specify scenario A through F")
    analysis = json.loads((directory / "analysis.json").read_text(encoding="utf-8"))
    if not isinstance(analysis, dict) or type(analysis.get("offset_reliable")) is not bool:
        raise ValueError(f"{directory}: analysis.json must specify boolean offset_reliable")
    offset = validate_offset_ms(analysis.get("offset_ms"))
    shift = offset / 1000
    return Session(
        scenario, np.clip(audio, -1, 1), rate, [t + shift for t in downs],
        [t + shift for t in ups], offset, analysis["offset_reliable"],
    )


def _predict(audio, rate, training):
    from keyveil.press_release import predict_events

    return predict_events(audio, rate, training)


def _validate_predictions(raw, duration):
    if not isinstance(raw, dict) or set(raw) != set(PREDICTION_CLASSES):
        raise ValueError("predict_events must return down, up, and other time lists")
    predictions = {}
    for kind in PREDICTION_CLASSES:
        times = _clean_times(raw[kind], kind, duration, 0.0)
        if times != sorted(times):
            raise ValueError(f"predict_events {kind} times must be sorted")
        predictions[kind] = times
    return predictions


def _timing_metrics(session, predicted, *, classified=False):
    truth_types, prediction_types = defaultdict(deque), defaultdict(deque)
    for kind, times in zip(EVENT_CLASSES, (session.downs, session.ups)):
        for time in times:
            truth_types[time].append(kind)
    for time, kind in predicted:
        prediction_types[time].append(kind)
    truth = sorted([*session.downs, *session.ups])
    times = sorted(time for time, _ in predicted)
    matches, fp, fn = _bounded_match(truth, times, TOLERANCE_S)
    metrics = score(matches, fp, fn)
    hits = dict.fromkeys(EVENT_CLASSES, 0)
    confusion = {kind: dict.fromkeys(EVENT_CLASSES, 0) for kind in EVENT_CLASSES}
    for truth_time, prediction_time, _ in matches:
        actual = truth_types[truth_time].popleft()
        hits[actual] += 1
        if classified:
            predicted_kind = prediction_types[prediction_time].popleft()
            confusion[actual][predicted_kind] += 1
    metrics.update(down_hits=hits["down"], up_hits=hits["up"])
    if classified:
        correct = sum(confusion[kind][kind] for kind in EVENT_CLASSES)
        metrics.update(correct_class=correct, wrong_class=len(matches) - correct, confusion=confusion)
    return metrics


def _lowpass(rate):
    return butter(2, min(650, rate / 8), "lowpass", fs=rate, output="sos")


def _model_audio(audio, rate, frames, *, strength=0.97):
    if not frames:
        return audio, audio, audio

    # Compose the smooth window gains as a bounded union before filtering.
    attack = max(1, round(0.0025 * rate))
    hold = round(0.003 * rate)
    release = max(1, round(0.009 * rate))
    remaining = np.ones(len(audio), dtype=np.float32)
    taps = np.zeros_like(audio)
    rng = np.random.default_rng(0)
    for frame in frames:
        left = max(0, frame - attack)
        right = min(len(audio), frame + hold + release + 1)
        offsets = np.arange(left, right) - frame
        position = np.clip(np.minimum(1 + offsets / attack, 1 - (offsets - hold) / release), 0, 1)
        remaining[left:right] *= 0.5 + 0.5 * np.cos(np.pi * position)
        tap = dsp._tap(rate, rng)[: len(audio) - frame]
        taps[frame : frame + len(tap)] += tap[:, None]

    gain = (strength * (1 - remaining))[:, None]
    low = sosfiltfilt(_lowpass(rate), audio, axis=0, padtype="even", padlen=min(9, len(audio) - 1))
    attenuated = np.clip(audio + (low - audio) * gain, -1, 1)
    return np.clip(audio + taps, -1, 1), np.clip(attenuated + taps, -1, 1), attenuated


def _highband_db(original, attenuated, rate, labels):
    """Pool Hann-windowed energy above 1.8 kHz across aligned label windows."""
    energy = np.zeros(2)
    for label in labels:
        left = max(0, round((label - LABEL_RADIUS_S) * rate))
        right = min(len(original), round((label + LABEL_RADIUS_S) * rate) + 1)
        length = right - left
        if length < 3:
            continue
        high = np.fft.rfftfreq(length, 1 / rate) > HIGHBAND_HZ
        weights = np.full(len(high), 2.0)
        if length % 2 == 0:
            weights[-1] = 1.0
        window = np.hanning(length)[:, None]
        for index, audio in enumerate((original, attenuated)):
            spectrum = np.fft.rfft(audio[left:right] * window, axis=0)
            energy[index] += np.sum(np.abs(spectrum[high]) ** 2 * weights[high, None]) / length
    if energy[0] == 0:
        return None
    ratio = max(energy[1] / energy[0], np.finfo(float).tiny)
    return float(10 * np.log10(ratio))


def _pcm16(audio):
    return np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)


def _audio_metrics(original, output, highband_db):
    delta = (output.astype(np.float64) - original) / 32768
    return {
        "changed_pct": float(100 * np.mean(np.any(delta != 0, axis=1))),
        "delta_rms": float(np.sqrt(np.mean(delta ** 2))),
        "highband_db": highband_db,
    }


def _run_fold(target, training, predictor, directory):
    audio, rate = target.audio, target.rate
    raw = predictor(audio.copy(), rate, training)
    predictions = _validate_predictions(raw, target.duration)
    # Other candidates are abstentions and never trigger replacement.
    events = sorted((t, kind) for kind in EVENT_CLASSES for t in predictions[kind])
    frames = [min(len(audio) - 1, round(t * rate)) for t, _ in events]
    add, model, model_attenuated = _model_audio(audio, rate, frames)
    baseline, _ = dsp.process(audio, rate, mode="replace")
    baseline_frames = list(dsp._event_frames(audio, rate))
    baseline_attenuated = audio.copy()
    lowpass = _lowpass(rate)
    for frame in baseline_frames:
        dsp._attenuate(audio, baseline_attenuated, frame, rate, lowpass)

    pcm = {
        name: _pcm16(samples) for name, samples in
        (("original", audio), ("baseline", baseline), ("add", add), ("model", model))
    }
    labels = target.downs + target.ups
    baseline_metrics = _timing_metrics(target, [(frame / rate, None) for frame in baseline_frames])
    model_metrics = _timing_metrics(target, events, classified=True)
    for metrics, name, attenuated in (
        (baseline_metrics, "baseline", np.clip(baseline_attenuated, -1, 1)),
        (model_metrics, "model", model_attenuated),
    ):
        highband_db = _highband_db(audio, attenuated, rate, labels)
        metrics.update(_audio_metrics(pcm["original"], pcm[name], highband_db))
    model_metrics["other_candidates"] = len(predictions["other"])

    directory.mkdir()
    for name, samples in pcm.items():
        wavfile.write(directory / f"{name}.wav", rate, samples)
    return {
        "scenario": target.scenario,
        "duration_s": target.duration,
        "downs": len(target.downs),
        "ups": len(target.ups),
        "offset_ms": target.offset_ms,
        "offset_reliable": target.offset_reliable,
        "baseline": baseline_metrics,
        "model": model_metrics,
    }


def run_experiment(session_dirs, out_dir, predictor=None):
    """Write PCM16 comparisons and summary.json to a new directory."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    if len(session_dirs) != len(SCENARIOS):
        raise ValueError("provide exactly one session per scenario A through F")
    sessions = sorted((_load_session(Path(path)) for path in session_dirs), key=lambda s: s.scenario)
    if tuple(s.scenario for s in sessions) != SCENARIOS:
        raise ValueError("provide exactly one session per scenario A through F")
    for a, b in combinations(sessions, 2):
        if same_audio(a.audio, a.rate, b.audio, b.rate):
            raise ValueError(f"duplicate audio in scenarios {a.scenario} and {b.scenario}")

    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        results = []
        for target in sessions:
            training = [session.training_example() for session in sessions if session is not target]
            results.append(_run_fold(target, training, predictor or _predict, out_dir / target.scenario))
        (out_dir / "summary.json").write_text(
            json.dumps({"sessions": results}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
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
        run_experiment(args.session_dirs, args.out)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
