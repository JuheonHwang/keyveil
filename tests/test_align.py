import json
import subprocess
import sys
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil.align import main
from keyveil.cli import ffmpeg


RATE = 16_000
ONSETS = (2345, 2595, 2845)


@pytest.fixture(scope="module")
def memo(tmp_path_factory):
    directory = tmp_path_factory.mktemp("memo")
    stereo = np.zeros((3 * RATE, 2), dtype=np.int16)
    for onset in ONSETS:
        stereo[onset * RATE // 1000] = (12_000, 8_000)
    wav = directory / "synthetic.wav"
    wavfile.write(wav, RATE, stereo)
    m4a = directory / "synthetic.m4a"
    ffmpeg("-i", wav, "-c:a", "alac", "-metadata", "title=synthetic-marker", m4a)
    return m4a


def write_timing(path, **overrides):
    timing = {
        "version": 1,
        "duration_s": 5,
        "events_s": [0.5, 0.75, 1.0],
        "source": "external",
    }
    path.write_text(json.dumps(timing | overrides), encoding="utf-8")
    return path


@pytest.mark.parametrize("browser_start", [0.5, 3.0])
def test_cli_aligns_synthetic_memo_and_benchmark_accepts_it(memo, tmp_path, browser_start):
    timing = write_timing(
        tmp_path / "timing.json",
        events_s=[browser_start, browser_start + 0.25, browser_start + 0.5],
    )
    out = tmp_path / "capture"
    subprocess.run(
        [sys.executable, "-m", "keyveil.align", str(memo), str(timing),
         "--first-ms", "2345", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    assert sorted(path.name for path in out.iterdir()) == ["capture.json", "capture.wav"]
    wav = out / "capture.wav"
    truth = out / "capture.json"
    with wave.open(str(wav), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, RATE)
        assert audio.getnframes() == 3 * RATE
    assert b"synthetic-marker" not in wav.read_bytes()
    rate, samples = wavfile.read(wav)
    assert np.flatnonzero(samples).tolist() == [ms * rate // 1000 for ms in ONSETS]
    capture = json.loads(truth.read_text())
    assert set(capture) == {"version", "duration_s", "events_s"}
    assert capture["version"] == 1 and capture["duration_s"] == 3
    assert capture["events_s"] == pytest.approx([ms / 1000 for ms in ONSETS])

    report = tmp_path / "report"
    subprocess.run(
        [sys.executable, "-m", "keyveil.benchmark", str(wav), "--truth", str(truth),
         "--out", str(report)],
        check=True, capture_output=True, text=True,
    )
    results = json.loads((report / "results.json").read_text())
    assert (report / "index.html").is_file()
    assert results["truth"]["events_s"] == capture["events_s"]


@pytest.mark.parametrize(
    ("events", "releases", "scenario", "first_ms", "expected"),
    [
        ([0.5, 0.75], [0.48, 0.55, 0.80], "B", "2345", [2.325, 2.395, 2.645]),
        ([], [0.5], "D", "200", [0.7]),
        ([], [], "E", "0", []),
    ],
)
def test_cli_preserves_scenario_and_shifts_releases(
    memo, tmp_path, events, releases, scenario, first_ms, expected,
):
    timing = write_timing(
        tmp_path / "timing.json", events_s=events, releases_s=releases, scenario=scenario,
    )
    out = tmp_path / "capture"
    main([str(memo), str(timing), "--first-ms", first_ms, "--out", str(out)])
    capture = json.loads((out / "capture.json").read_text())
    assert set(capture) == {"version", "duration_s", "events_s", "releases_s", "scenario"}
    assert capture["scenario"] == scenario
    assert capture["releases_s"] == pytest.approx(expected)
    assert capture["events_s"] == pytest.approx([2.345, 2.595] if events else [])


@pytest.mark.parametrize(
    "scenario", list("ABCDEFGHI"),
)
def test_external_scenarios_use_the_capture_schema(memo, tmp_path, scenario):
    timing = write_timing(tmp_path / "timing.json", releases_s=[1.5], scenario=scenario)
    out = tmp_path / "capture"
    main([str(memo), str(timing), "--first-ms", "200", "--out", str(out)])
    assert json.loads((out / "capture.json").read_text()) == {
        "version": 1,
        "duration_s": 3.0,
        "events_s": pytest.approx([0.2, 0.45, 0.7]),
        "releases_s": pytest.approx([1.2]),
        "scenario": scenario,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"version": True},
        {"version": 2},
        {"source": "internal"},
        {"duration_s": 0},
        {"duration_s": float("inf")},
        {"events_s": []},
        {"events_s": [0.75, 0.5]},
        {"events_s": [-0.5]},
        {"events_s": [5]},
        {"events_s": [True]},
        {"events_s": [float("nan")]},
        {"scenario": "B"},
        {"releases_s": []},
        {"scenario": "B", "releases_s": [], "text": "synthetic"},
        {"scenario": "AB", "releases_s": []},
        {"scenario": "J", "releases_s": []},
        {"scenario": "B", "releases_s": [True]},
        {"scenario": "B", "releases_s": [float("inf")]},
        {"scenario": "B", "releases_s": [0.75, 0.5]},
        {"scenario": "B", "releases_s": [5]},
        {"scenario": "B", "releases_s": [0] * 10_001},
    ],
)
def test_rejects_invalid_timing(memo, tmp_path, changes):
    timing = write_timing(tmp_path / "timing.json", **changes)
    out = tmp_path / "capture"
    with pytest.raises(SystemExit, match="2"):
        main([str(memo), str(timing), "--first-ms", "2345", "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("first_ms", ["-1", "nan", "inf", "3000", "2750"])
def test_rejects_invalid_or_out_of_bounds_onsets(memo, tmp_path, first_ms):
    timing = write_timing(tmp_path / "timing.json")
    out = tmp_path / "capture"
    with pytest.raises(SystemExit, match="2"):
        main([str(memo), str(timing), f"--first-ms={first_ms}", "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize(("release", "first_ms"), [(0.4, "0"), (1.5, "2345")])
def test_rejects_out_of_bounds_aligned_releases(memo, tmp_path, release, first_ms):
    timing = write_timing(tmp_path / "timing.json", releases_s=[release], scenario="A")
    out = tmp_path / "capture"
    with pytest.raises(SystemExit, match="2"):
        main([str(memo), str(timing), "--first-ms", first_ms, "--out", str(out)])
    assert not out.exists()


def test_rejects_invalid_audio_and_existing_output(tmp_path, memo):
    timing = write_timing(tmp_path / "timing.json")
    bad_memo = tmp_path / "invalid.m4a"
    bad_memo.write_bytes(b"invalid audio")
    out = tmp_path / "capture"
    with pytest.raises(SystemExit, match="2"):
        main([str(bad_memo), str(timing), "--first-ms", "0", "--out", str(out)])
    assert not out.exists()

    out.mkdir()
    existing = out / "capture.json"
    existing.write_text("original")
    with pytest.raises(SystemExit, match="2"):
        main([str(memo), str(timing), "--first-ms", "0", "--out", str(out)])
    assert existing.read_text() == "original"
    assert list(out.iterdir()) == [existing]
