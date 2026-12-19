import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "summarize_experiment.py"


def test_cli_pools_counts_and_duration_and_drops_paired_scenarios(tmp_path):
    sessions = []
    for i, name in enumerate("ABCDEF"):
        baseline = dict(tp=i + 1, fp=1, fn=2, down_hits=1, up_hits=2, changed_pct=10 + i)
        model = dict(tp=2 * (i + 1), fp=2, fn=1, down_hits=2, up_hits=1, changed_pct=20 + i)
        sessions.append(dict(scenario=name, duration_s=10 * (i + 1), downs=3, ups=4,
                             baseline=baseline, model=model))
    (tmp_path / "summary.json").write_text(json.dumps({"sessions": sessions}))
    before = set(tmp_path.iterdir())
    result = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], check=True, capture_output=True, text=True)
    output = json.loads(result.stdout)
    assert set(tmp_path.iterdir()) == before
    baseline = output["A-D"]["baseline"]
    assert (baseline["tp"], baseline["fp"], baseline["fn"]) == (10, 4, 8)
    assert baseline["precision"] == 10 / 14
    assert baseline["recall"] == 10 / 18
    assert baseline["f1"] == 20 / 32
    assert baseline["down_coverage"] == 4 / 12
    assert baseline["up_coverage"] == 8 / 16
    assert output["E-F"]["baseline"]["false_positives_per_minute"] == 120 / 110
    assert output["E-F"]["baseline"]["changed_pct"] == (50 * 14 + 60 * 15) / 110
    sensitivity = output["A-D_leave_one_out_f1"]
    assert sensitivity["baseline"]["by_dropped_scenario"]["A"] == 18 / 27
    assert sensitivity["model"]["by_dropped_scenario"]["A"] == 36 / 45
    assert sensitivity["baseline"]["min"] == 12 / 21
    assert sensitivity["baseline"]["max"] == 18 / 27


def test_zero_denominators_are_null(tmp_path):
    metric = dict(tp=0, fp=0, fn=0, down_hits=0, up_hits=0, changed_pct=0)
    sessions = [dict(scenario=name, duration_s=0, downs=0, ups=0, baseline=metric, model=metric) for name in "ABCDEF"]
    (tmp_path / "summary.json").write_text(json.dumps({"sessions": sessions}))
    output = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), str(tmp_path)], text=True))
    assert output["A-D"]["model"]["f1"] is None
    assert output["A-D"]["model"]["down_coverage"] is None
    assert output["A-D_leave_one_out_f1"]["model"]["min"] is None
    assert output["E-F"]["model"]["false_positives_per_minute"] is None
    assert output["E-F"]["model"]["changed_pct"] is None
