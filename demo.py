#!/usr/bin/env python3
"""Generate a synthetic example; optionally compare the installed CLI modes."""
import argparse
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
from scipy.io import wavfile

SR = 44100
DURATION = 4
CLICKS = (0.7, 1.3, 2.0, 2.65, 3.3)


def write_wav(path, samples):
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


def read_wav(path):
    rate, samples = wavfile.read(path)
    if rate != SR or samples.ndim != 1 or samples.dtype not in (np.dtype('int16'), np.dtype('float32')):
        raise ValueError(f'{path}: expected mono int16 or float32 WAV at {SR} Hz')
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32768
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='directory for generated WAV files')
    parser.add_argument('--compare', action='store_true', help='run both installed CLI modes and measure changes')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    original = args.directory / 'original.wav'
    if original.exists():
        parser.error(f'{original} already exists; choose an empty directory')

    rng = np.random.default_rng(42)
    t = np.arange(SR * DURATION) / SR
    audio = 0.025 * np.sin(2 * np.pi * 220 * t) + 0.006 * rng.standard_normal(t.size)
    click_mask = np.zeros(t.size, dtype=bool)
    for onset in CLICKS:
        start = int(onset * SR)
        length = int(0.012 * SR)
        audio[start:start + length] += 0.45 * rng.standard_normal(length) * np.exp(-np.arange(length) / (0.002 * SR))
        click_mask[start:start + int(0.05 * SR)] = True
    write_wav(original, audio)
    print(f'Generated {original}')
    if not args.compare:
        return

    reference = read_wav(original)
    for mode in ('add', 'replace'):
        output = args.directory / f'{mode}.wav'
        subprocess.run([sys.executable, '-m', 'keyveil', str(original), str(output), '--mode', mode, '--seed', '0'], check=True)
        result = read_wav(output)
        if result.shape != reference.shape:
            raise ValueError(f'{output}: output length differs from input')
        delta = result - reference
        rms = lambda x: np.sqrt(np.mean(np.square(x, dtype=np.float64)))
        print(f'{mode}: RMS change in known click windows={rms(delta[click_mask]):.6f}, '
              f'background={rms(delta[~click_mask]):.6f}')
    print('RMS waveform change is not a privacy measurement.')


if __name__ == '__main__':
    main()
