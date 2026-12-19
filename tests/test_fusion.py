import json

import numpy as np

from keyveil import evaluate05, fusion


def _stub_models(monkeypatch, original, contextual, dense):
    audio = np.zeros(8000 * 3)
    training = ((audio.copy(), 8000, [0.4], [0.5]),)

    def predictor(output):
        def predict(target, sr, examples):
            assert target is audio
            assert sr == 8000
            assert examples[0] is training[0]
            return output

        return predict

    for model, output in zip(
        (fusion.press_release, fusion.contextual, fusion.dense), (original, contextual, dense)
    ):
        monkeypatch.setattr(model, "predict_events", predictor(output))
    return audio, 8000, training


def test_preserves_supported_anchor_times_and_rejects_echo_and_isolation(monkeypatch):
    args = _stub_models(
        monkeypatch,
        {"down": [0.400, 0.421, 0.560, 1.100, 1.500, 1.515, 2.000], "up": [0.500],
         "other": [0.403, 0.470]},
        {"down": [0.403, 1.516], "up": [2.007], "other": [0.470, 1.100]},
        {"down": [], "up": [0.501], "other": [0.421, 1.100, 1.500]},
    )
    expected = {
        "down": [0.400, 0.560, 1.515, 2.000],
        "up": [0.500],
        "other": [0.403, 0.421, 0.470, 0.501, 1.100, 1.500, 1.516, 2.007],
    }
    assert fusion.predict_events(*args) == expected
    assert fusion.predict_events(*args[:2], iter(args[2])) == expected


def test_recovers_one_to_one_agreement_only_in_sustained_activity(monkeypatch):
    args = _stub_models(
        monkeypatch,
        {"down": [0.400, 0.720, 1.500], "up": [0.500, 1.670], "other": [0.612]},
        {"down": [0.516, 0.600, 0.612, 0.697, 1.580, 2.400],
         "up": [0.455, 0.630, 0.646], "other": [0.400]},
        {"down": [0.455, 0.521, 0.607, 0.700, 1.585, 2.400],
         "up": [0.630, 0.649], "other": [0.516]},
    )
    assert fusion.predict_events(*args) == {
        "down": [0.400, 0.612, 0.720, 1.500],
        "up": [0.500, 0.646, 1.670],
        "other": [0.455, 0.516, 0.521, 0.600, 0.607, 0.630, 0.649, 0.697, 0.700,
                  1.580, 1.585, 2.400],
    }


def test_real_detectors_partition_synthetic_candidates():
    sr = 16000
    audio = np.zeros(sr)
    downs = [0.25, 0.45, 0.65]
    ups = [0.32, 0.52, 0.72]
    t = np.arange(256) / sr
    for times, frequency in ((downs, 6700), (ups, 2300)):
        for time in times:
            start = round(time * sr)
            audio[start:start + len(t)] = 0.04 * np.cos(2 * np.pi * frequency * t) * np.exp(-t / 0.001)
    target = np.roll(audio, 160)
    training = [(audio, sr, downs, ups)]
    output = fusion.predict_events(target, sr, training)
    assert output == fusion.predict_events(target, sr, training)
    np.testing.assert_allclose(output["down"], np.array(downs) + 0.01, atol=0.006)
    np.testing.assert_allclose(output["up"], np.array(ups) + 0.01, atol=0.006)
    candidates = {
        time
        for model in (fusion.press_release, fusion.contextual, fusion.dense)
        for times in model.predict_events(target, sr, training).values()
        for time in times
    }
    assert sorted(sum(output.values(), [])) == sorted(candidates)


def test_evaluator_can_select_fusion_without_changing_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate05, "_run_model", lambda name, *_: evaluate05.MODELS[name])
    selected, default = tmp_path / "selected", tmp_path / "default"
    assert evaluate05.main(["unused", "--out", str(selected), "--models", "fusion"]) == 0
    assert evaluate05.main(["unused", "--out", str(default)]) == 0
    assert json.loads((selected / "metrics.json").read_text())["models"] == {"fusion": "fusion"}
    assert list(json.loads((default / "metrics.json").read_text())["models"]) == [
        "original", "contextual", "dense",
    ]
