"""Summarize an offline experiment from its summary.json."""

import argparse
import json
from pathlib import Path


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(sessions, method):
    totals = {key: sum(s[method][key] for s in sessions) for key in ("tp", "fp", "fn", "down_hits", "up_hits")}
    precision = ratio(totals["tp"], totals["tp"] + totals["fp"])
    recall = ratio(totals["tp"], totals["tp"] + totals["fn"])
    f1 = ratio(2 * totals["tp"], 2 * totals["tp"] + totals["fp"] + totals["fn"])
    return {**totals, "precision": precision, "recall": recall, "f1": f1,
            "down_coverage": ratio(totals["down_hits"], sum(s["downs"] for s in sessions)),
            "up_coverage": ratio(totals["up_hits"], sum(s["ups"] for s in sessions))}


def summarize(data):
    sessions = data["sessions"]
    by_scenario = {s["scenario"]: s for s in sessions}
    if len(sessions) != 6 or set(by_scenario) != set("ABCDEF"):
        raise ValueError("summary must contain exactly one session for each scenario A–F")
    labeled = [by_scenario[name] for name in "ABCD"]
    quiet = [by_scenario[name] for name in "EF"]
    methods = ("baseline", "model")
    sensitivity = {}
    for method in methods:
        values = {name: score([s for s in labeled if s["scenario"] != name], method)["f1"] for name in "ABCD"}
        defined = [value for value in values.values() if value is not None]
        sensitivity[method] = {"by_dropped_scenario": values, "min": min(defined) if defined else None,
                               "max": max(defined) if defined else None}
    duration = sum(s["duration_s"] for s in quiet)
    return {
        "A-D": {method: score(labeled, method) for method in methods},
        "A-D_leave_one_out_f1": sensitivity,
        "E-F": {method: {
            "false_positives_per_minute": ratio(60 * sum(s[method]["fp"] for s in quiet), duration),
            "changed_pct": ratio(sum(s["duration_s"] * s[method]["changed_pct"] for s in quiet), duration),
        } for method in methods},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "summary.json").open(encoding="utf-8") as f:
        result = summarize(json.load(f))
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
