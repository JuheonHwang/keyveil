"""Evaluate offline transient suppression with six leave-one-session-out folds."""

import argparse
from bisect import bisect_left
from importlib import import_module
import json
from pathlib import Path
import shutil

from keyveil import experiment
from keyveil.benchmark import _ratio, read_wav
from keyveil.impact import _outside_delta_dbfs
from keyveil.session import EPSILON_S, _bounded_match, _load_session_truth

DEFAULT_MODELS = ("original", "contextual", "dense")
MODELS = {"original": "press_release", "contextual": "contextual", "dense": "dense", "fusion": "fusion"}
MICRO_SCENARIOS = "ABCD"
TIMING_COUNTS = ("tp", "fp", "fn", "down_hits", "up_hits")
SUMMARY_KEYS = (*TIMING_COUNTS, "precision", "recall", "f1", "highband_db", "changed_pct")
MICRO_COUNTS = (*TIMING_COUNTS, "candidate_ceiling_tp", "fp_near_match")


def _near_matches(false_positives, matches):
    matched_times = sorted(prediction for _, prediction, _ in matches)
    limit = experiment.TOLERANCE_S + EPSILON_S
    count = 0
    for time in false_positives:
        index = bisect_left(matched_times, time - limit)
        count += index < len(matched_times) and matched_times[index] <= time + limit
    return count


def _scenario_metrics(row, predictions, truth_path, directory):
    downs, ups = _load_session_truth(truth_path, row["duration_s"])
    shift = row["offset_ms"] / 1000
    labels = sorted(t + shift for t in downs + ups)
    accepted = sorted(t for kind in experiment.EVENT_CLASSES for t in predictions[kind])
    candidates = sorted(accepted + predictions["other"])
    matches, fp, _ = _bounded_match(labels, accepted, experiment.TOLERANCE_S)
    ceiling, _, _ = _bounded_match(labels, candidates, experiment.TOLERANCE_S)

    original, rate = read_wav(directory / "original.wav")
    rendered, _ = read_wav(directory / "model.wav")
    return {
        **{key: row["model"][key] for key in SUMMARY_KEYS},
        "candidate_ceiling_tp": len(ceiling),
        "fp_near_match": _near_matches(fp, matches),
        "outside_delta_dbfs": _outside_delta_dbfs(original, rendered, rate, labels),
    }


def _micro(scenarios):
    totals = {
        key: sum(scenarios[name][key] for name in MICRO_SCENARIOS) for key in MICRO_COUNTS
    }
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    return {
        **totals,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _run_model(name, session_dirs, directory):
    predict = import_module(f"keyveil.{MODELS[name]}").predict_events
    captured = []

    def predictor(audio, sr, training):
        predictions = experiment._validate_predictions(predict(audio, sr, training), len(audio) / sr)
        captured.append(predictions)
        return predictions

    experiment.run_experiment(session_dirs, directory, predictor=predictor)
    rows = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["sessions"]
    truth_paths = {}
    for session_dir in session_dirs:
        path = session_dir / "capture.json"
        truth_paths[json.loads(path.read_text(encoding="utf-8"))["scenario"]] = path

    # run_experiment writes its summary in the same order it invokes the folds.
    scenarios = {}
    for row, predictions in zip(rows, captured, strict=True):
        scenario = row["scenario"]
        scenarios[scenario] = _scenario_metrics(
            row, predictions, truth_paths[scenario], directory / scenario,
        )
    return {"scenarios": scenarios, "A-D": _micro(scenarios)}


def evaluate(session_dirs, out_dir, models=DEFAULT_MODELS):
    """Write a listen-compatible directory per model and aggregate metrics.json."""
    models = tuple(models)
    if not models or len(set(models)) != len(models) or any(name not in MODELS for name in models):
        raise ValueError(f"select one or more distinct models from {', '.join(MODELS)}")
    session_dirs = tuple(Path(path) for path in session_dirs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        metrics = {"models": {
            name: _run_model(name, session_dirs, out_dir / name) for name in models
        }}
        with (out_dir / "metrics.json").open("x", encoding="utf-8") as output:
            output.write(json.dumps(metrics, separators=(",", ":"), allow_nan=False) + "\n")
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dirs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=DEFAULT_MODELS)
    args = parser.parse_args(argv)
    try:
        evaluate(args.session_dirs, args.out, args.models)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
