import base64
import json
import math
import re
import struct
import subprocess
import sys
import wave
from html.parser import HTMLParser

import pytest

from keyveil import review06


@pytest.fixture
def audit(tmp_path):
    sessions = []
    for scenario in "HGFEDCBA":
        event = {
            "time_s": 1.2, "kind": "down", "matched": False,
            "lag_ms": None, "rms_dbfs": None, "high_fraction": None,
            "group": "weak" if scenario == "H" else None,
        }
        events = [
            dict(
                event, kind="up", time_s=2.1, matched=True, rms_dbfs=-20, high_fraction=.4,
                group="strong" if scenario == "H" else None,
            ),
            dict(event, lag_ms=28, group="normal" if scenario == "H" else None),
            dict(event, time_s=.3, kind="up", lag_ms=-15),
        ]
        sessions.append({
            "scenario": scenario, "offset_ms": 35.0, "offset_reliable": scenario != "D",
            "events": [] if scenario == "F" else events,
            "ignored": "</script><script>alert(1)</script>",
        })
        with wave.open(str(tmp_path / f"{scenario}.wav"), "wb") as output:
            output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            output.writeframes(b"".join(
                struct.pack("<h", round(1200 * math.sin(2 * math.pi * 440 * i / 8000)))
                for i in range(24_000)
            ))
    (tmp_path / "audit.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    return tmp_path


def test_cli_embeds_original_audio_and_anonymous_contract(audit):
    result = subprocess.run(
        [sys.executable, "-m", "keyveil.review06", str(audit)],
        capture_output=True, text=True, check=True,
    )
    report = audit / "index.html"
    assert result.stdout.strip() == str(report)
    html = report.read_text(encoding="utf-8")
    assert '<html lang="ko">' in html
    assert "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'" in html
    assert "alert(1)" not in html
    assert not re.search(r"<(?:script|audio|link)\b[^>]+(?:src|href)=", html)
    sessions = json.loads(re.search(r'id="audit-data">(.*?)</script>', html)[1])
    assert [item["scenario"] for item in sessions] == list("ABCDEFGH")
    session = sessions[3]
    assert session["offset_reliable"] is False
    assert session["duration_s"] == 3
    assert [event["time_s"] for event in session["events"]] == [.3, 1.2, 2.1]
    assert session["events"][1] == {
        "time_s": 1.2, "kind": "down", "matched": False,
        "lag_ms": 28, "rms_dbfs": None, "high_fraction": None, "group": None,
    }
    assert sessions[5]["events"] == []
    assert sessions[7]["events"][0]["group"] == "weak"
    audio = dict(re.findall(r'id="wav-([A-I])">([A-Za-z0-9+/=]+)</script>', html))
    assert set(audio) == set("ABCDEFGH")
    for scenario, payload in audio.items():
        assert base64.b64decode(payload, validate=True) == (audit / f"{scenario}.wav").read_bytes()


@pytest.mark.parametrize(("field", "invalid"), [
    ("matched", 0), ("time_s", "</script>"), ("lag_ms", float("inf")),
    ("rms_dbfs", True), ("high_fraction", 1.1), ("group", "other"), ("kind", "press"),
])
def test_rejects_invalid_event_data(audit, field, invalid):
    path = audit / "audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sessions"][0]["events"][0][field] = invalid
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        review06.generate(audit)
    assert not (audit / "index.html").exists()


def test_optional_scenarios_may_be_absent_and_truncated_wav_preserves_report(audit):
    path = audit / "audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sessions"] = [session for session in data["sessions"] if session["scenario"] in "ABCDEF"]
    path.write_text(json.dumps(data), encoding="utf-8")
    report = review06.generate(audit)
    html = report.read_bytes()
    assert b'id="wav-G"' not in html
    wav = audit / "F.wav"
    wav.write_bytes(wav.read_bytes()[:-2])
    with pytest.raises(ValueError, match=r"F\.wav"):
        review06.generate(audit)
    assert report.read_bytes() == html
    assert len(list(audit.iterdir())) == 10


def test_accepts_i_without_g_or_h(audit):
    path = audit / "audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sessions"] = [session for session in data["sessions"] if session["scenario"] != "H"]
    next(session for session in data["sessions"] if session["scenario"] == "G")["scenario"] = "I"
    path.write_text(json.dumps(data), encoding="utf-8")
    (audit / "G.wav").rename(audit / "I.wav")
    assert 'id="wav-I"' in review06.generate(audit).read_text(encoding="utf-8")


def test_html_has_balanced_elements_and_unique_accessibility_targets(audit):
    class Document(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []
            self.ids = set()
            self.references = []

        def handle_starttag(self, tag, attrs):
            if tag not in {"meta", "input"}:
                self.stack.append(tag)
            attributes = dict(attrs)
            if "id" in attributes:
                identifier = attributes["id"]
                assert identifier not in self.ids
                self.ids.add(identifier)
            for key in ("aria-labelledby", "for"):
                self.references.extend(attributes.get(key, "").split())

        def handle_endtag(self, tag):
            assert self.stack.pop() == tag

    document = Document()
    document.feed(review06.generate(audit).read_text(encoding="utf-8"))
    document.close()
    assert not document.stack
    assert set(document.references) <= document.ids
