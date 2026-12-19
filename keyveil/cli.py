import argparse
import inspect
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile


BLOCK_FRAMES = 1 << 20
FORMATS = {".wav": ".wav", ".m4a": ".wav", ".mp4": ".mp4"}


def ffmpeg(*args):
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", *args],
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "FFmpeg failed")


def process_audio(decoded, raw, seed, mode):
    from .dsp import process

    mode_argument = {}
    parameters = inspect.signature(process).parameters
    if "mode" in parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    ):
        mode_argument["mode"] = mode
    elif mode != "replace":
        raise ValueError("The installed DSP does not support add mode")

    sample_rate, audio = wavfile.read(decoded, mmap=True)
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    if channels not in (1, 2):
        raise ValueError("The first audio track must be mono or stereo")
    frames = len(audio)
    if not frames:
        raise ValueError("The first audio track has no samples")
    offset, dtype = audio.offset, audio.dtype
    del audio

    count = 0
    with decoded.open("rb") as source, raw.open("wb") as output:
        source.seek(offset)
        for block_index, start in enumerate(range(0, frames, BLOCK_FRAMES)):
            size = min(BLOCK_FRAMES, frames - start)
            block = np.fromfile(source, dtype=dtype, count=size * channels)
            block = block.reshape(size, channels).astype(np.float32, copy=False)
            np.clip(block, -1, 1, out=block)
            processed, events = process(block, sample_rate, seed=seed + block_index, **mode_argument)
            if processed.shape != block.shape:
                raise ValueError("DSP returned audio with a different shape")
            np.asarray(processed, dtype="<f4").tofile(output)
            count += events
    return sample_rate, channels, count


def convert(source, destination, seed, mode):
    if FORMATS.get(source.suffix.lower()) != destination.suffix.lower():
        raise ValueError("Supported conversions are WAV to WAV, M4A to WAV, and MP4 to MP4")
    if os.path.lexists(destination):
        raise FileExistsError(f"Output already exists: {destination}")
    mp4 = destination.suffix.lower() == ".mp4"

    with TemporaryDirectory(prefix=".keyveil-", dir=destination.parent) as directory:
        work = Path(directory)
        decoded = work / "decoded.wav"
        raw = work / "processed.f32"
        staged = work / f"export{destination.suffix.lower()}"
        strip_metadata = ("-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1")
        timing = ("-copyts", "-start_at_zero") if mp4 else ()
        sync_audio = ("-af", "aresample=async=1:first_pts=0") if mp4 else ()

        ffmpeg(
            *timing, "-i", source, "-map", "0:a:0", *strip_metadata,
            *sync_audio, "-c:a", "pcm_f32le", "-rf64", "auto", decoded,
        )
        sample_rate, channels, count = process_audio(decoded, raw, seed, mode)
        raw_input = ("-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-i", raw)
        if mp4:
            ffmpeg(
                *timing, "-i", source, *raw_input, "-map", "0:V:0", "-map", "1:a:0",
                *strip_metadata, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", staged,
            )
        else:
            ffmpeg(*raw_input, *strip_metadata, "-c:a", "pcm_f32le", "-rf64", "auto", staged)

        # Publish only a finished file, even if another process created the target.
        os.link(staged, destination)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="keyveil", description="Experimental offline typing sound replacement."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("replace", "add"), default="replace")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        count = convert(args.input.absolute(), args.output.absolute(), args.seed, args.mode)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"keyveil: {error}\n")
    print(f"Detected events: {count}")
    return 0
