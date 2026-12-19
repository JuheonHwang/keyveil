from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import pytest
from scipy.io import wavfile


ROOT = Path(__file__).resolve().parents[1]
RATE = 48_000


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "keyveil", *args],
        cwd=ROOT, capture_output=True, text=True,
    )


def ffmpeg(*args):
    return subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", *args],
        capture_output=True, check=True,
    )


def test_wav_replacement(tmp_path):
    source = tmp_path / "clicks.wav"
    samples = np.zeros((RATE * 2, 2), dtype=np.float32)
    samples[:, 1] = 0.03 * np.sin(2 * np.pi * 220 * np.arange(len(samples)) / RATE)
    locations = [RATE // 2, RATE, RATE * 3 // 2]
    transient = 0.85 * (-1.0) ** np.arange(96) * np.exp(-np.arange(96) / 24)
    for location in locations:
        samples[location : location + len(transient)] += transient[:, None]
    wavfile.write(source, RATE, samples)
    original = source.read_bytes()

    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    result = cli(source, first, "--seed", "7")
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.splitlines()[-1].split()[-1]) > 0
    repeated = cli(source, second, "--mode", "replace", "--seed", "7")
    assert repeated.returncode == 0, repeated.stderr
    assert repeated.stdout == result.stdout
    assert first.read_bytes() == second.read_bytes()
    rate, audio = wavfile.read(first)
    assert rate == RATE
    assert audio.shape == samples.shape
    assert np.max(np.abs(audio[RATE // 4 : RATE // 3] - samples[RATE // 4 : RATE // 3])) < 0.01
    assert any(
        not np.allclose(audio[start : start + 96], samples[start : start + 96])
        for start in locations
    )
    assert source.read_bytes() == original


def test_silent_wav_across_blocks(tmp_path):
    from keyveil.cli import BLOCK_FRAMES

    source = tmp_path / "silence.wav"
    output = tmp_path / "processed.wav"
    samples = np.zeros(BLOCK_FRAMES + RATE // 2, dtype=np.int16)
    wavfile.write(source, RATE, samples)
    result = cli(source, output)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Detected events: 0"
    rate, audio = wavfile.read(output)
    assert rate == RATE
    np.testing.assert_array_equal(audio, samples)


@pytest.mark.parametrize("same_file", [True, False])
def test_refuses_overwrite(tmp_path, same_file):
    source = tmp_path / "original.wav"
    output = source if same_file else tmp_path / "existing.wav"
    source.write_bytes(b"original")
    if not same_file:
        output.write_bytes(b"existing")
    original = output.read_bytes()

    result = cli(source, output)
    assert result.returncode != 0
    assert "Output already exists" in result.stderr
    assert output.read_bytes() == original


def test_m4a_to_wav(tmp_path):
    source = tmp_path / "audio.m4a"
    output = tmp_path / "processed.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=1", source)

    result = cli(source, output)
    assert result.returncode == 0, result.stderr
    rate, audio = wavfile.read(output)
    assert rate == RATE
    assert audio.ndim == 1
    assert abs(len(audio) - RATE) <= 1024
    assert np.sqrt(np.mean(audio**2)) > 0.05


def test_mp4_keeps_video_and_first_audio_on_timeline(tmp_path):
    source = tmp_path / "multitrack.mp4"
    target = tmp_path / "processed.mp4"
    subtitle = tmp_path / "track.srt"
    subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nTest subtitle\n", encoding="utf-8")
    ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=64x64:r=12:d=2",
        "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:d=2", "-i", subtitle,
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s",
        "-c:v", "mpeg4", "-c:a", "aac", "-c:s", "mov_text",
        "-metadata", "title=fixture title", "-metadata:s:a:0", "language=eng", source,
    )
    original = source.read_bytes()

    result = cli(source, target)
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == original
    inspection = ffmpeg("-i", target, "-map", "0", "-c", "copy", "-f", "null", "-")
    info = inspection.stderr.decode().split("Stream mapping:")[0]
    assert info.count("Video:") == 1
    assert info.count("Audio:") == 1
    assert "Subtitle:" not in info
    assert "fixture title" not in info
    assert "(eng)" not in info
    compare_video = ("-map", "0:v:0", "-c", "copy", "-f", "streamhash", "-")
    assert ffmpeg("-i", source, *compare_video).stdout == ffmpeg("-i", target, *compare_video).stdout

    decoded = ffmpeg("-i", target, "-map", "0:a:0", "-f", "f32le", "-").stdout
    audio = np.frombuffer(decoded, dtype="<f4")
    assert abs(len(audio) - RATE * 2) <= 1024
    assert np.max(np.abs(audio[: RATE // 4])) < 0.001
    spectrum = np.abs(np.fft.rfft(audio[RATE : RATE * 2]))
    assert np.argmax(spectrum) == 440


def test_failed_decode_leaves_no_output(tmp_path):
    source = tmp_path / "invalid.wav"
    output = tmp_path / "processed.wav"
    source.write_bytes(b"invalid")

    result = cli(source, output)
    assert result.returncode != 0
    assert list(tmp_path.iterdir()) == [source]
