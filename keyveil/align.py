"""Align external event times to a recording using a manually supplied onset."""

import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import wave

from .cli import ffmpeg
from .serve import (
    MAX_TRUTH_BYTES, SESSION_FIELDS, TRUTH_FIELDS, _unique_object,
    _validate_session_fields, _validate_times,
)


def _finite_number(value, name):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def _load_timing(path):
    with path.open("rb") as file:
        data = file.read(MAX_TRUTH_BYTES + 1)
    if len(data) > MAX_TRUTH_BYTES:
        raise ValueError("Timing JSON is too large")
    timing = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    external_fields = TRUTH_FIELDS | {"source"}
    if (
        not isinstance(timing, dict)
        or timing.keys() not in (external_fields, external_fields | SESSION_FIELDS)
        or type(timing["version"]) is not int
        or timing["version"] != 1
        or timing["source"] != "external"
    ):
        raise ValueError('Expected version 1 external timing JSON with known fields')

    duration = _finite_number(timing["duration_s"], "duration_s")
    if duration <= 0:
        raise ValueError("duration_s must be positive")
    _validate_times(timing["events_s"], duration)
    if "scenario" in timing:
        _validate_session_fields(timing, duration)
    elif not timing["events_s"]:
        raise ValueError("Legacy events_s must be a nonempty list")
    return timing


def align(recording, timing, first_ms, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    first_ms = _finite_number(first_ms, "--first-ms")
    if first_ms < 0:
        raise ValueError("--first-ms must be nonnegative")
    labels = _load_timing(timing)
    if not recording.is_file():
        raise ValueError(f"Recording must be a local file: {recording}")

    with TemporaryDirectory(prefix="keyveil-align-") as work:
        wav = Path(work) / "capture.wav"
        ffmpeg(
            "-protocol_whitelist", "file", "-i", recording.absolute(), "-map", "0:a:0",
            "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
            "-fflags", "+bitexact", "-ac", "1", "-c:a", "pcm_s16le", wav,
        )
        with wave.open(str(wav), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        if duration <= 0:
            raise ValueError("Decoded recording has no audio samples")

        first_s = first_ms / 1000
        if first_s >= duration:
            raise ValueError("--first-ms must fall within the decoded audio duration")
        events = labels["events_s"]
        anchor = events[0] if events else 0
        capture = {"version": 1, "duration_s": duration, "events_s": []}
        if "scenario" in labels:
            capture.update(scenario=labels["scenario"], releases_s=[])
        for field in capture.keys() & {"events_s", "releases_s"}:
            aligned = [first_s + (event - anchor) for event in labels[field]]
            _validate_times(aligned, duration)
            capture[field] = aligned

        out.mkdir(parents=True, exist_ok=False)
        try:
            shutil.move(wav, out / "capture.wav")
            (out / "capture.json").write_text(
                json.dumps(capture, indent=2) + "\n", encoding="utf-8"
            )
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m keyveil.align", description=__doc__
    )
    parser.add_argument("recording", type=Path, help="Local voice memo (M4A)")
    parser.add_argument("timing", type=Path, help="External timing JSON")
    parser.add_argument(
        "--first-ms", type=float, required=True,
        help="Audio position of the first keydown, or of external time zero if events_s is empty, in ms",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    try:
        align(args.recording, args.timing, args.first_ms, args.out)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as error:
        parser.exit(2, f"keyveil.align: {error}\n")


if __name__ == "__main__":
    main()
