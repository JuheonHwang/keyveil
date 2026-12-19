import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import benchmark as bm

RATE = 16_000
NAMES = ("baseline", "flux", "adaptive", "neural")
TRUTH = [0.20, 0.50, 0.80, 1.10]


def make_audio(duration=1.5, channels=1):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.003, (int(duration * RATE), channels)).astype(np.float32)
    for t in TRUTH:
        i = int(t * RATE)
        x[i : i + 80] += 0.5 * np.hanning(80).astype(np.float32)[:, None]
    return x


def write_wav(path, audio, dtype="int16"):
    if dtype == "int16":
        data = (audio * 32767).astype(np.int16)
    elif dtype == "int32":
        data = (audio * 2147483647).astype(np.int32)
    else:
        data = audio.astype(dtype)
    wavfile.write(str(path), RATE, data[:, 0] if data.shape[1] == 1 else data)


def write_truth(path, events=TRUTH, duration=1.5, **extra):
    doc = {"version": 1, "duration_s": duration, "events_s": list(events), **extra}
    path.write_text(json.dumps(doc))
    return path


def fake_detect(audio, sr):
    assert audio.dtype == np.float32 and audio.ndim == 2 and sr == RATE
    return {
        "baseline": list(TRUTH),
        "flux": [t + 0.01 for t in TRUTH] + [1.3],
        "adaptive": [0.2, 0.9],
        "neural": [],
    }


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "in.wav"
    write_wav(p, make_audio())
    return p


# ---- matching & metrics --------------------------------------------------
def test_matching_one_to_one_and_boundary():
    m, fp, fn = bm.match_events([1.0, 2.0], [1.03, 2.031], 0.030)
    assert [(t, p) for t, p, _ in m] == [(1.0, 1.03)]
    assert fp == [2.031] and fn == [2.0]


def test_matching_prefers_max_cardinality_and_lower_error():
    # one prediction cannot satisfy two truths; but 0.03 must go to the later truth
    m, fp, fn = bm.match_events([0.0, 0.03], [0.03], 0.03)
    assert len(m) == 1 and m[0][0] == 0.03 and m[0][2] == 0.0
    assert fn == [0.0] and fp == []
    # greedy-nearest would take 0.02 for truth 0.0 and lose truth 0.05
    m, fp, fn = bm.match_events([0.0, 0.05], [0.02, 0.06], 0.03)
    assert len(m) == 2 and fp == [] and fn == []


def test_duplicate_predictions_count_as_fp():
    m, fp, fn = bm.match_events([1.0], [1.0, 1.001, 1.002], 0.03)
    assert len(m) == 1 and len(fp) == 2 and fn == []


def test_score_values_and_empty_cases():
    s = bm.score([(1.0, 1.01, 0.01), (2.0, 1.98, -0.02)], [3.0], [4.0, 5.0])
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 2)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(0.5)
    assert s["f1"] == pytest.approx(4 / 7)
    assert s["median_abs_error_ms"] == pytest.approx(15.0)
    empty = bm.score([], [], [])
    assert all(empty[k] is None for k in ("precision", "recall", "f1", "median_abs_error_ms"))
    nodet = bm.score([], [], [1.0])
    assert nodet["precision"] is None and nodet["recall"] == 0 and nodet["f1"] == 0


# ---- end-to-end ----------------------------------------------------------
def test_run_benchmark_labeled(wav, tmp_path):
    truth = write_truth(tmp_path / "capture.json")
    res, pcm = bm.run_benchmark(wav, truth, 30, fake_detect)
    d = res["detectors"]
    assert list(d) == sorted(NAMES)
    assert d["baseline"]["metrics"]["f1"] == 1.0
    assert d["flux"]["metrics"]["tp"] == 4 and d["flux"]["metrics"]["fp"] == 1
    assert d["flux"]["metrics"]["median_abs_error_ms"] == pytest.approx(10.0, abs=1e-6)
    assert d["adaptive"]["metrics"]["tp"] == 1 and d["adaptive"]["metrics"]["fn"] == 3
    assert d["neural"]["metrics"]["precision"] is None
    assert res["input"]["file"] == "in.wav"  # basename only, no path
    assert pcm.dtype == np.dtype("<i2") and len(pcm) == int(1.5 * RATE)


def test_configurable_tolerance(wav, tmp_path):
    truth = write_truth(tmp_path / "c.json")
    tight, _ = bm.run_benchmark(wav, truth, 5, fake_detect)
    assert tight["detectors"]["flux"]["metrics"]["tp"] == 0
    loose, _ = bm.run_benchmark(wav, truth, 50, fake_detect)
    assert loose["detectors"]["flux"]["metrics"]["tp"] == 4
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            bm.run_benchmark(wav, truth, bad, fake_detect)


def test_unlabeled_has_no_scores(wav, tmp_path):
    out = tmp_path / "out"
    assert bm.main([str(wav), "--out", str(out)], detect_fn=fake_detect) == 0
    res = json.loads((out / "results.json").read_text())
    assert res["truth"] is None
    for entry in res["detectors"].values():
        assert entry["metrics"] is None and "matches" not in entry and "fp_s" not in entry
    html = (out / "index.html").read_text()
    assert "정답(truth)이 제공되지 않아" in html


@pytest.mark.parametrize("dtype", ["int16", "int32", "float32", "float64"])
@pytest.mark.parametrize("channels", [1, 2])
def test_wav_formats(tmp_path, dtype, channels):
    audio = make_audio(channels=channels)
    p = tmp_path / "a.wav"
    write_wav(p, audio, dtype)
    seen = {}

    def detect(a, sr):
        seen["shape"], seen["dtype"], seen["peak"] = a.shape, a.dtype, float(np.abs(a).max())
        return {k: [] for k in NAMES}

    res, pcm = bm.run_benchmark(p, None, 30, detect)
    assert seen["shape"] == (int(1.5 * RATE), channels) and seen["dtype"] == np.float32
    assert 0.4 < seen["peak"] <= 1.0
    assert res["input"]["channels"] == channels and len(pcm) == int(1.5 * RATE)


def test_cli_writes_report_and_refuses_overwrite(wav, tmp_path, capsys):
    truth = write_truth(tmp_path / "c.json")
    out = tmp_path / "new" / "dir"
    assert bm.main([str(wav), "--truth", str(truth), "--out", str(out), "--tolerance-ms", "40"],
                   detect_fn=fake_detect) == 0
    assert sorted(p.name for p in out.iterdir()) == ["index.html", "results.json"]
    before = (out / "index.html").read_bytes()
    assert bm.main([str(wav), "--out", str(out)], detect_fn=fake_detect) == 2
    assert (out / "index.html").read_bytes() == before
    assert "덮어쓰기" in capsys.readouterr().err
    res = json.loads((out / "results.json").read_text())
    assert res["tolerance_ms"] == 40.0 and res["truth"]["n_events"] == 4
    # existing empty directory / file must also be refused
    empty = tmp_path / "empty"
    empty.mkdir()
    assert bm.main([str(wav), "--out", str(empty)], detect_fn=fake_detect) == 2
    assert list(empty.iterdir()) == []


def test_html_standalone_and_embeds_playable_audio(wav, tmp_path):
    truth = write_truth(tmp_path / "c.json")
    out = tmp_path / "o"
    bm.main([str(wav), "--truth", str(truth), "--out", str(out)], detect_fn=fake_detect)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert 'lang="ko"' in html and "<canvas" in html and "<audio" in html
    for banned in ("http://", "https://", "<link", "src=\"//", "@import", "fetch(", "XMLHttpRequest"):
        assert banned not in html
    assert not re.search(r"<script[^>]+src=", html)
    b64 = re.search(r'id="wavb64">([^<]+)<', html).group(1)
    raw = base64.b64decode(b64)
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    rate, data = wavfile.read(__import__("io").BytesIO(raw))
    assert rate == RATE and data.dtype == np.int16 and len(data) == int(1.5 * RATE)
    payload = json.loads(re.search(r'id="data">([^<]+)<', html).group(1))
    assert payload["detectors"]["baseline"]["metrics"]["f1"] == 1.0
    assert str(tmp_path) not in html  # no local paths leak into the report


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_embedded_javascript_parses(wav, tmp_path):
    out = tmp_path / "o"
    bm.main([str(wav), "--out", str(out)], detect_fn=fake_detect)
    html = (out / "index.html").read_text(encoding="utf-8")
    js = re.findall(r"<script>(.*?)</script>", html, re.S)[0]
    f = tmp_path / "r.js"
    f.write_text(js)
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---- validation ----------------------------------------------------------
@pytest.mark.parametrize(
    "doc",
    [
        {"version": 2, "duration_s": 1.5, "events_s": []},
        {"version": 1, "duration_s": 0, "events_s": []},
        {"version": 1, "duration_s": "1.5", "events_s": []},
        {"version": 1, "duration_s": 1.5},
        {"version": 1, "duration_s": 1.5, "events_s": [-0.1]},
        {"version": 1, "duration_s": 1.5, "events_s": [1.6]},
        {"version": 1, "duration_s": 1.5, "events_s": ["0.1"]},
        {"version": 1, "duration_s": 1.5, "events_s": [True]},
        {"version": 1, "duration_s": 3.0, "events_s": []},  # mismatch with audio length
    ],
)
def test_bad_truth_rejected(wav, tmp_path, doc):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        bm.run_benchmark(wav, p, 30, fake_detect)


def test_nonfinite_truth_rejected(wav, tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"version":1,"duration_s":1.5,"events_s":[NaN]}')
    with pytest.raises(ValueError):
        bm.run_benchmark(wav, p, 30, fake_detect)
    p.write_text("not json")
    with pytest.raises(ValueError):
        bm.run_benchmark(wav, p, 30, fake_detect)


def test_unsorted_truth_is_sorted(wav, tmp_path):
    p = write_truth(tmp_path / "c.json", events=TRUTH[::-1])
    res, _ = bm.run_benchmark(wav, p, 30, fake_detect)
    assert res["truth"]["events_s"] == TRUTH


@pytest.mark.parametrize(
    "bad",
    [
        {"baseline": [], "flux": [], "adaptive": []},  # missing key
        {"baseline": [], "flux": [], "adaptive": [], "neural": [], "x": []},
        {"baseline": [0.5, 0.4], "flux": [], "adaptive": [], "neural": []},  # unsorted
        {"baseline": [float("nan")], "flux": [], "adaptive": [], "neural": []},
        {"baseline": [-0.1], "flux": [], "adaptive": [], "neural": []},
        {"baseline": [9.0], "flux": [], "adaptive": [], "neural": []},
        {"baseline": ["a"], "flux": [], "adaptive": [], "neural": []},
        [],
    ],
)
def test_bad_detector_output_rejected(wav, bad):
    with pytest.raises(ValueError):
        bm.run_benchmark(wav, None, 30, lambda a, sr: bad)


def test_bad_wav(tmp_path):
    p = tmp_path / "x.wav"
    p.write_bytes(b"not a wav")
    with pytest.raises(ValueError):
        bm.read_wav(p)
    assert bm.main([str(p), "--out", str(tmp_path / "o")], detect_fn=fake_detect) == 2
    assert not (tmp_path / "o").exists()


def test_failure_leaves_no_output_dir(wav, tmp_path):
    out = tmp_path / "o"
    assert bm.main([str(wav), "--truth", str(tmp_path / "missing.json"), "--out", str(out)],
                   detect_fn=fake_detect) == 2
    assert not out.exists()


def test_detectors_imported_lazily(wav, tmp_path, monkeypatch):
    root = Path(bm.__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-c", "import sys; import keyveil.benchmark; "
         "assert 'keyveil.detectors' not in sys.modules"],
        cwd=root, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    # Missing detectors module -> clean error, nothing written
    monkeypatch.setitem(sys.modules, "keyveil.detectors", None)
    out = tmp_path / "o"
    assert bm.main([str(wav), "--out", str(out)]) == 2 and not out.exists()
    # Provided module is used through detect_all(audio, sr)
    fake = types.ModuleType("keyveil.detectors")
    fake.detect_all = fake_detect
    monkeypatch.setitem(sys.modules, "keyveil.detectors", fake)
    assert bm.main([str(wav), "--out", str(out)]) == 0


@pytest.mark.parametrize("with_truth", [False, True])
def test_cli_with_actual_detectors(wav, tmp_path, with_truth):
    root = Path(bm.__file__).resolve().parents[1]
    out = tmp_path / "report"
    cmd = [sys.executable, "-m", "keyveil.benchmark", str(wav), "--out", str(out)]
    if with_truth:
        cmd += ["--truth", str(write_truth(tmp_path / "capture.json"))]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in out.iterdir()) == ["index.html", "results.json"]
    res = json.loads((out / "results.json").read_text())
    assert list(res["detectors"]) == sorted(NAMES)
    assert (res["truth"] is not None) == with_truth
    if with_truth:
        assert res["truth"]["events_s"] == TRUTH
    for entry in res["detectors"].values():
        events = entry["events_s"]
        assert events == sorted(events)
        assert all(0 <= t <= 1.5 for t in events)
        assert (entry["metrics"] is not None) == with_truth
    assert "<html" in (out / "index.html").read_text(encoding="utf-8")


def test_module_entrypoint(wav, tmp_path):
    root = Path(bm.__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-m", "keyveil.benchmark", str(wav), "--out", str(tmp_path / "o"), "--help"],
        cwd=root, capture_output=True, text=True,
    )
    assert r.returncode == 0 and "--truth" in r.stdout


# ---- label offset / calibration / speech-only -----------------------------
def make_cal_audio():
    rng = np.random.default_rng(1)  # different session -> different samples
    return rng.normal(0, 0.003, (int(1.5 * RATE), 1)).astype(np.float32)


class CalStub:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    def __call__(self, audio, sr, cal_audio, cal_sr, cal_events):
        assert audio.dtype == np.float32 and audio.ndim == 2 and cal_audio.ndim == 2
        self.calls.append((audio.shape, sr, cal_audio.shape, cal_sr, list(cal_events)))
        return [0.245, 0.545] if self.result is None else self.result


@pytest.fixture
def cal(tmp_path):
    w = tmp_path / "cal.wav"
    write_wav(w, make_cal_audio())
    t = write_truth(tmp_path / "cal.json", events=[0.1, 0.4, 0.9])
    return w, t


def test_offset_default_zero_is_unchanged(wav, tmp_path):
    truth = write_truth(tmp_path / "c.json")
    res, _ = bm.run_benchmark(wav, truth, 30, fake_detect)
    assert res["offset_ms"] == 0.0 and res["calibration"] is None
    assert res["truth"]["events_s"] == res["truth"]["original_events_s"] == TRUTH
    assert "calibrated" not in res["detectors"]


def test_offset_shifts_truth_and_preserves_originals(wav, tmp_path):
    truth = write_truth(tmp_path / "c.json", events=TRUTH[::-1])
    before = truth.read_text()
    res, _ = bm.run_benchmark(wav, truth, 5, fake_detect, offset_ms=45)
    assert res["offset_ms"] == 45.0
    assert res["truth"]["original_events_s"] == TRUTH
    assert res["truth"]["events_s"] == pytest.approx([t + 0.045 for t in TRUTH])
    assert truth.read_text() == before  # input file untouched
    # detections at TRUTH+45ms now match exactly
    shifted = {k: [t + 0.045 for t in TRUTH] for k in NAMES}
    res, _ = bm.run_benchmark(wav, truth, 5, lambda a, sr: shifted, offset_ms=45)
    assert res["detectors"]["baseline"]["metrics"]["f1"] == 1.0
    res, _ = bm.run_benchmark(wav, truth, 5, lambda a, sr: shifted)
    assert res["detectors"]["baseline"]["metrics"]["tp"] == 0


@pytest.mark.parametrize("offset", [-250, 450])
def test_offset_out_of_bounds_rejected(wav, tmp_path, offset):
    truth = write_truth(tmp_path / "c.json")  # 0.20 .. 1.10 in a 1.5 s clip
    with pytest.raises(ValueError, match="범위를 벗어났습니다"):
        bm.run_benchmark(wav, truth, 30, fake_detect, offset_ms=offset)
    out = tmp_path / "o"
    assert bm.main([str(wav), "--truth", str(truth), "--offset-ms", str(offset), "--out", str(out)],
                   detect_fn=fake_detect) == 2
    assert not out.exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_offset_nonfinite_rejected(wav, tmp_path, bad):
    with pytest.raises(ValueError):
        bm.run_benchmark(wav, write_truth(tmp_path / "c.json"), 30, fake_detect, offset_ms=bad)


def test_offset_without_labels_rejected(wav):
    with pytest.raises(ValueError, match="라벨"):
        bm.run_benchmark(wav, None, 30, fake_detect, offset_ms=45)


def test_calibration_adds_fifth_lane_and_offsets_both_label_sets(wav, cal, tmp_path):
    cw, ct = cal
    truth = write_truth(tmp_path / "c.json")
    stub = CalStub()
    out = tmp_path / "out"
    rc = bm.main([str(wav), "--truth", str(truth), "--offset-ms", "45", "--calibration-wav", str(cw),
                  "--calibration-truth", str(ct), "--out", str(out)],
                 detect_fn=fake_detect, calibrated_fn=stub)
    assert rc == 0
    (shape, sr, cal_shape, cal_sr, cal_events), = stub.calls
    assert sr == cal_sr == RATE and cal_events == pytest.approx([0.145, 0.445, 0.945])
    res = json.loads((out / "results.json").read_text())
    assert list(res["detectors"]) == sorted(NAMES) + ["calibrated"]
    c = res["detectors"]["calibrated"]
    assert c["metrics"]["tp"] == 2 and c["metrics"]["fp"] == 0 and c["metrics"]["fn"] == 2
    assert res["offset_ms"] == 45.0
    assert res["calibration"]["original_events_s"] == [0.1, 0.4, 0.9]
    assert res["calibration"]["events_s"] == pytest.approx([0.145, 0.445, 0.945])
    assert res["calibration"]["file"] == "cal.wav"
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "calibrated" in html and "라벨 오프셋" in html


def test_calibration_unlabeled_input_still_runs(wav, cal):
    cw, ct = cal
    res, _ = bm.run_benchmark(wav, None, 30, fake_detect, 45, cw, ct, CalStub())
    assert res["detectors"]["calibrated"]["metrics"] is None
    assert res["detectors"]["calibrated"]["events_s"] == [0.245, 0.545]


def test_calibration_requires_pair(wav, cal):
    cw, ct = cal
    for kw in ({"calibration_wav": cw}, {"calibration_truth": ct}):
        with pytest.raises(ValueError, match="함께"):
            bm.run_benchmark(wav, None, 30, fake_detect, calibrated_fn=CalStub(), **kw)


def test_calibration_rejects_same_or_identical_audio(wav, tmp_path):
    ct = write_truth(tmp_path / "cal.json")
    copy = tmp_path / "copy.wav"
    shutil.copyfile(wav, copy)
    for other in (wav, copy):
        stub = CalStub()
        with pytest.raises(ValueError, match="다른 세션"):
            bm.run_benchmark(wav, None, 30, fake_detect, 0, other, ct, stub)
        assert stub.calls == []


def test_calibration_bad_labels_and_output_rejected(wav, cal, tmp_path):
    cw, ct = cal
    bad_truth = write_truth(tmp_path / "bad.json", events=[1.0, 1.49])  # +45ms leaves the clip
    with pytest.raises(ValueError, match="calibration"):
        bm.run_benchmark(wav, None, 30, fake_detect, 45, cw, bad_truth, CalStub())
    for result in ([0.5, 0.4], [9.0], [float("nan")], 5):
        with pytest.raises(ValueError):
            bm.run_benchmark(wav, None, 30, fake_detect, 0, cw, ct, CalStub(result))


def test_calibrated_detector_imported_lazily(wav, cal, tmp_path, monkeypatch):
    cw, ct = cal
    code = ("import sys; import keyveil.benchmark; "
            "assert 'keyveil.calibrated' not in sys.modules")
    root = Path(bm.__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # absent calibration args never import it, even if the module is broken
    monkeypatch.setitem(sys.modules, "keyveil.calibrated", None)
    assert bm.main([str(wav), "--out", str(tmp_path / "a")], detect_fn=fake_detect) == 0
    assert bm.main([str(wav), "--calibration-wav", str(cw), "--calibration-truth", str(ct),
                    "--out", str(tmp_path / "b")], detect_fn=fake_detect) == 2
    assert not (tmp_path / "b").exists()
    stub_module = types.ModuleType("keyveil.calibrated")
    stub_module.detect_calibrated = CalStub()
    monkeypatch.setitem(sys.modules, "keyveil.calibrated", stub_module)
    assert bm.main([str(wav), "--calibration-wav", str(cw), "--calibration-truth", str(ct),
                    "--out", str(tmp_path / "c")], detect_fn=fake_detect) == 0
    assert len(stub_module.detect_calibrated.calls) == 1


def test_speech_only_reports_fp_count_and_rate(wav, tmp_path):
    truth = write_truth(tmp_path / "speech.json", events=[])
    res, _ = bm.run_benchmark(wav, truth, 30, fake_detect)
    assert res["truth"]["speech_only"] is True
    m = res["detectors"]["flux"]["metrics"]
    assert m["fp"] == 5 and m["fp_per_min"] == pytest.approx(5 * 60 / 1.5)
    assert bm.run_benchmark(wav, write_truth(tmp_path / "k.json"), 30, fake_detect)[0]["truth"]["speech_only"] is False
    out = tmp_path / "out"
    assert bm.main([str(wav), "--truth", str(truth), "--out", str(out)], detect_fn=fake_detect) == 0
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "FP 비율" in html and "SPEECH" in html


def test_cli_help_lists_new_options():
    root = Path(bm.__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "keyveil.benchmark", "--help"],
                       cwd=root, capture_output=True, text=True)
    for flag in ("--offset-ms", "--calibration-wav", "--calibration-truth"):
        assert flag in r.stdout
