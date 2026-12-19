"""Align external event times to a recording using a manually supplied onset."""

import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import wave

from .cli import ffmpeg


def _finite_number(value, name):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def _load_events(path):
    timing = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(timing, dict)
        or type(timing.get("version")) is not int
        or timing["version"] != 1
        or timing.get("source") != "external"
    ):
        raise ValueError('Timing JSON must have version 1 and source "external"')

    duration = _finite_number(timing.get("duration_s"), "duration_s")
    if duration <= 0:
        raise ValueError("duration_s must be positive")
    raw_events = timing.get("events_s")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("events_s must be a nonempty list")

    events = [_finite_number(event, "events_s entry") for event in raw_events]
    if any(not 0 <= event < duration for event in events):
        raise ValueError("events_s must be within the original capture duration")
    if any(earlier > later for earlier, later in zip(events, events[1:])):
        raise ValueError("events_s must be in nondecreasing order")
    return events


def align(recording, timing, first_ms, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    first_ms = _finite_number(first_ms, "--first-ms")
    if first_ms < 0:
        raise ValueError("--first-ms must be nonnegative")
    events = _load_events(timing)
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
        aligned = [first_s + (event - events[0]) for event in events]
        if any(not 0 <= event < duration for event in aligned):
            raise ValueError("Aligned events must be within the decoded audio duration")
        capture = {"version": 1, "duration_s": duration, "events_s": aligned}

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
        "--first-ms", type=float, required=True, help="First onset in the decoded audio, in ms"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    try:
        align(args.recording, args.timing, args.first_ms, args.out)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as error:
        parser.exit(2, f"keyveil.align: {error}\n")


if __name__ == "__main__":
    main()
