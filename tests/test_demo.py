from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import wavfile


ROOT = Path(__file__).resolve().parents[1]


def test_compare_runs_real_cli(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / 'demo.py'), str(tmp_path), '--compare'],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert 'add: RMS change' in result.stdout
    assert 'replace: RMS change' in result.stdout
    rate, original = wavfile.read(tmp_path / 'original.wav')
    assert rate == 44100
    assert original.dtype == np.int16
    for mode in ('add', 'replace'):
        output_rate, output = wavfile.read(tmp_path / f'{mode}.wav')
        assert output_rate == rate
        assert output.dtype == np.float32
        assert output.shape == original.shape
        assert np.isfinite(output).all()
