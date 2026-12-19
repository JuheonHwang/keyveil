import base64
import json
import re
import subprocess
import sys
import wave

import pytest

from keyveil import listen


@pytest.fixture
def experiment(tmp_path):
    metrics = {
        "tp": 2, "fp": 1, "fn": 0, "down_hits": 1, "up_hits": 1,
        "precision": 2 / 3, "recall": 1.0, "f1": 0.8,
        "changed_pct": 5.0, "delta_rms": 0.02, "highband_db": -3.0,
    }
    sessions = []
    for scenario in "FEDCBA":
        control = scenario in "EF"
        scores = dict(metrics)
        if control:
            scores.update(tp=0, down_hits=0, up_hits=0, recall=None, f1=None, highband_db=None)
        sessions.append({
            "scenario": scenario, "duration_s": 3.0, "downs": int(not control),
            "ups": int(not control), "offset_ms": -0.25,
            "baseline": scores, "model": dict(scores, changed_pct=3.0),
            "ignored": "</script><script>alert(1)</script>",
        })
        folder = tmp_path / scenario
        folder.mkdir()
        for i, variant in enumerate(("original", "baseline", "add", "model")):
            with wave.open(str(folder / f"{variant}.wav"), "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes((i + 1, 0)) * 24_000)
    (tmp_path / "summary.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    return tmp_path


def test_cli_embeds_only_contract_fields_and_pcm16(experiment):
    result = subprocess.run(
        [sys.executable, "-m", "keyveil.listen", str(experiment)],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == str(experiment / "index.html")
    report = (experiment / "index.html").read_text(encoding="utf-8")
    assert 'lang="ko"' in report
    assert "default-src 'none'" in report
    assert "alert(1)" not in report
    embedded = json.loads(re.search(r'id="sessions">(.*?)</script>', report)[1])
    assert [row["scenario"] for row in embedded] == list("ABCDEF")
    assert embedded[0]["model"]["highband_db"] == -3
    assert embedded[4]["model"]["recall"] is None
    audio = re.findall(r'id="([A-F])-([a-z]+)">([A-Za-z0-9+/=]+)</script>', report)
    assert len(audio) == 24
    for scenario, variant, payload in audio:
        assert base64.b64decode(payload, validate=True) == (
            experiment / scenario / f"{variant}.wav"
        ).read_bytes()


def test_invalid_wav_preserves_previous_report(experiment):
    previous = listen.generate(experiment)
    content = previous.read_bytes()
    path = experiment / "F" / "model.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x00" * 8000)
    with pytest.raises(ValueError, match="F/model.wav"):
        listen.generate(experiment)
    assert previous.read_bytes() == content
    assert {p.name for p in experiment.iterdir()} == set("ABCDEF") | {"summary.json", "index.html"}


def test_rejects_numeric_field_injection(experiment):
    path = experiment / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["sessions"][0]["model"]["fp"] = "</script>"
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="summary.json"):
        listen.generate(experiment)
    assert not (experiment / "index.html").exists()
