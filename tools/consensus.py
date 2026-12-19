"""Compare detector agreement against the already-shifted benchmark truth."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keyveil.benchmark import match_events, score


def diagnose(results):
    try:
        truth = results["truth"]["events_s"]
        detectors = results["detectors"]
        baseline = detectors["baseline"]["events_s"]
        calibrated = detectors["calibrated"]["events_s"]
        tolerance = results["tolerance_ms"]
    except (KeyError, TypeError) as exc:
        raise ValueError("results must contain truth, baseline, calibrated and tolerance_ms") from exc
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("tolerance_ms must be a positive finite number")
    for events in (truth, baseline, calibrated):
        if not isinstance(events, list) or any(
            isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
            for t in events
        ):
            raise ValueError("events_s must be a list of finite numbers")
    agreement, _, _ = match_events(baseline, calibrated, 0.010)
    consensus = [t for t, _, _ in agreement]
    return {
        name: {"n_events": len(events), **score(*match_events(truth, events, tolerance / 1000.0))}
        for name, events in (("baseline", baseline), ("calibrated", calibrated), ("consensus", consensus))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    try:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        print(json.dumps(diagnose(results), allow_nan=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
