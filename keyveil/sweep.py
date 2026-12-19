"""Sweep acoustic replacement strength in six leave-one-session-out folds."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil

from scipy.io import wavfile

from keyveil import experiment
from keyveil.benchmark import same_audio

VARIANTS = {"g00": 0.0, "g50": 0.5, "g80": 0.8, "g97": 0.97, "g100": 1.0}


def _run_fold(target, training, directory, measure):
    audio, rate = target.audio, target.rate
    raw = experiment._predict(audio.copy(), rate, training)
    predictions = experiment._validate_predictions(raw, target.duration)
    times = sorted(t for kind in experiment.EVENT_CLASSES for t in predictions[kind])
    frames = [min(len(audio) - 1, round(t * rate)) for t in times]
    labels = sorted([*target.downs, *target.ups])

    directory.mkdir()
    original = audio.mean(axis=1, keepdims=True)
    wavfile.write(directory / "original.wav", rate, experiment._pcm16(original[:, 0]))
    variants = {}
    for name, strength in VARIANTS.items():
        add, rendered, attenuated = experiment._model_audio(audio, rate, frames, strength=strength)
        if strength == 0.0:
            rendered = add
        rendered = rendered.mean(axis=1, keepdims=True)
        attenuated = attenuated.mean(axis=1, keepdims=True)
        metrics = measure(original, attenuated, rendered, rate, labels, times)
        variants[name] = {"strength": strength, **metrics}
        wavfile.write(directory / f"{name}.wav", rate, experiment._pcm16(rendered[:, 0]))
    return {"scenario": target.scenario, "duration_s": target.duration, "variants": variants}


def run_sweep(session_dirs, out_dir):
    """Write mono PCM16 variants and summary.json to a new directory."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    if len(session_dirs) != len(experiment.SCENARIOS):
        raise ValueError("provide exactly one session per scenario A through F")
    sessions = sorted(
        (experiment._load_session(Path(path)) for path in session_dirs),
        key=lambda session: session.scenario,
    )
    if tuple(session.scenario for session in sessions) != experiment.SCENARIOS:
        raise ValueError("provide exactly one session per scenario A through F")
    for a, b in combinations(sessions, 2):
        if same_audio(a.audio, a.rate, b.audio, b.rate):
            raise ValueError(f"duplicate audio in scenarios {a.scenario} and {b.scenario}")

    from keyveil.impact import measure

    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        results = []
        for target in sessions:
            training = [session.training_example() for session in sessions if session is not target]
            results.append(_run_fold(target, training, out_dir / target.scenario, measure))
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
        run_sweep(args.session_dirs, args.out)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
