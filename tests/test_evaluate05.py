import json
import sys
from types import ModuleType

import numpy as np
import pytest
from scipy.io import wavfile

from keyveil import evaluate05, listen
from keyveil.benchmark import read_wav

RATE = 8000


@pytest.fixture
def sessions(tmp_path):
    directories = []
    for index, scenario in enumerate("ABCDEF", 1):
        directory = tmp_path / f"session-{7 - index}"
        directory.mkdir()
        audio = np.zeros((RATE, 2), dtype=np.int16)
        audio[0, 0] = index
        for time in (0.202, 0.402):
            start = round(time * RATE)
            burst = 6000 * np.sin(2 * np.pi * 2800 * np.arange(32) / RATE)
            audio[start:start + len(burst), 0] = burst
        wavfile.write(directory / "capture.wav", RATE, audio)
        labeled = scenario in "ABCE"
        (directory / "capture.json").write_text(json.dumps({
            "version": 1, "duration_s": 1, "scenario": scenario,
            "events_s": [0.19 if scenario == "C" else 0.2] if labeled else [],
            "releases_s": [0.4] if labeled else [],
        }))
        (directory / "analysis.json").write_text(json.dumps({
            "offset_ms": 2, "offset_reliable": labeled,
        }))
        directories.append(directory)
    return directories[::-1]


def test_diagnostics_and_micro_from_single_prediction_per_fold(sessions, tmp_path, monkeypatch):
    calls = {}

    def register(name, predictions):
        calls[name] = []

        def predict(audio, sr, training):
            assert sr == RATE
            target = round(audio[0, 0] * 32768)
            assert len(training) == 5
            seen = set()
            for source, source_rate, downs, ups in training:
                assert source_rate == RATE
                source_id = round(source[0, 0] * 32768)
                seen.add(source_id)
                if source_id in (1, 2, 3, 5):
                    assert downs == [0.192 if source_id == 3 else 0.202]
                    assert ups == [0.402]
                else:
                    assert (downs, ups) == ([], [])
            assert seen == set(range(1, 7)) - {target}
            calls[name].append(target)
            return predictions

        module = ModuleType(f"keyveil.{name}")
        module.predict_events = predict
        monkeypatch.setitem(sys.modules, module.__name__, module)

    register("contextual", {"down": [0.202, 0.222, 0.230, 0.7], "up": [], "other": [0.422, 0.422]})
    register("dense", {"down": [0.202], "up": [0.402], "other": []})
    output = tmp_path / "evaluated"
    assert evaluate05.main([*map(str, sessions), "--out", str(output), "--models", "contextual", "dense"]) == 0
    assert calls == {name: list(range(1, 7)) for name in ("contextual", "dense")}

    models = json.loads((output / "metrics.json").read_text())["models"]
    assert set(models) == {"contextual", "dense"}
    contextual = models["contextual"]
    assert contextual["A-D"] == pytest.approx({
        "tp": 3, "fp": 13, "fn": 3, "down_hits": 3, "up_hits": 0,
        "candidate_ceiling_tp": 6, "fp_near_match": 3,
        "precision": 3 / 16, "recall": 0.5, "f1": 6 / 22,
    })
    assert models["dense"]["A-D"] == pytest.approx({
        "tp": 6, "fp": 2, "fn": 0, "down_hits": 3, "up_hits": 3,
        "candidate_ceiling_tp": 6, "fp_near_match": 0,
        "precision": 0.75, "recall": 1, "f1": 12 / 14,
    })

    assert set(contextual["scenarios"]) == set("ABCDEF")
    a = contextual["scenarios"]["A"]
    assert (a["tp"], a["candidate_ceiling_tp"], a["fp_near_match"]) == (1, 2, 1)
    assert contextual["scenarios"]["C"]["fp_near_match"] == 1  # 30 ms from truth
    f = contextual["scenarios"]["F"]
    assert (f["tp"], f["fp"], f["candidate_ceiling_tp"], f["fp_near_match"]) == (0, 4, 0, 0)
    assert f["recall"] is f["highband_db"] is None
    assert a["highband_db"] < 0

    directory = output / "contextual" / "A"
    original, rate = read_wav(directory / "original.wav")
    rendered, _ = read_wav(directory / "model.wav")
    outside = np.ones(len(original), dtype=bool)
    outside[1416:1817] = False  # 202 ms ± 25 ms
    outside[3016:3417] = False  # 402 ms ± 25 ms
    delta = rendered.astype(float) - original
    assert rate == RATE
    assert a["outside_delta_dbfs"] == pytest.approx(20 * np.log10(np.sqrt(np.mean(delta[outside] ** 2))))
    assert a["changed_pct"] == pytest.approx(100 * np.any(delta != 0, axis=1).mean())


def test_original_subset_creates_listening_report(sessions, tmp_path, monkeypatch):
    load = evaluate05.import_module
    imports = []

    def track_import(name):
        imports.append(name)
        return load(name)

    monkeypatch.setattr(evaluate05, "import_module", track_import)
    output = tmp_path / "baseline"
    evaluate05.evaluate(sessions, output, ["original"])
    assert imports == ["keyveil.press_release"]
    assert listen.generate(output / "original").is_file()
    assert list(json.loads((output / "metrics.json").read_text())["models"]) == ["original"]


@pytest.mark.parametrize("symlink", [False, True])
def test_existing_output_is_preserved(sessions, tmp_path, symlink):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "metrics.json"
    marker.write_text("keep")
    output = existing
    if symlink:
        output = tmp_path / "dangling"
        output.symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises(FileExistsError):
        evaluate05.evaluate(sessions, output, ["original"])
    assert marker.read_text() == "keep"
    assert output.is_symlink() == symlink


def test_failed_later_model_cleans_output(sessions, tmp_path, monkeypatch):
    load = evaluate05.import_module
    output = tmp_path / "out"

    def fail_on_dense(name):
        if name == "keyveil.dense":
            assert (output / "original" / "summary.json").is_file()
            raise ImportError("synthetic import failure")
        return load(name)

    monkeypatch.setattr(evaluate05, "import_module", fail_on_dense)
    with pytest.raises(ImportError, match="synthetic import failure"):
        evaluate05.evaluate(sessions, output, ["original", "dense"])
    assert not output.exists()
