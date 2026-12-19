"""Fuse offline transient detections around original press/release anchors."""

from bisect import bisect_left, bisect_right

from keyveil import contextual, dense, press_release
from keyveil.session import EPSILON_S, _bounded_match

_EVENT_CLASSES = ("down", "up")
_AGREEMENT_S = 0.008
_MIN_GAP_S = 0.022
_ACTIVITY_RADIUS_S = 0.250
_MIN_RUN_ANCHORS = 3


def _events(predictions):
    return {time: kind for kind in _EVENT_CLASSES for time in predictions[kind]}


def _window(times, time, radius):
    return (
        bisect_left(times, time - radius - EPSILON_S),
        bisect_right(times, time + radius + EPSILON_S),
    )


def _close_window(times, time):
    return (
        bisect_right(times, time - _MIN_GAP_S + EPSILON_S),
        bisect_left(times, time + _MIN_GAP_S - EPSILON_S),
    )


def _keep_anchors(original, times, support):
    accepted = {}
    blocked = set()
    # Prefer corroborated anchors when two same-class peaks look like an echo.
    for time in sorted(times, key=lambda time: (-support[time], time)):
        if time in blocked:
            continue
        left, right = _window(times, time, _ACTIVITY_RADIUS_S)
        close_left, close_right = _close_window(times, time)
        if not support[time] and right - left == close_right - close_left:
            continue
        kind = original[time]
        accepted[time] = kind
        blocked.update(t for t in times[close_left:close_right] if original[t] == kind)
    return accepted


def _recovery_candidates(events, reserved, anchors):
    candidates = {kind: [] for kind in _EVENT_CLASSES}
    for time in sorted(events.keys() - reserved):
        close_left, close_right = _close_window(anchors, time)
        left, right = _window(anchors, time, _ACTIVITY_RADIUS_S)
        if close_left == close_right and right - left >= _MIN_RUN_ANCHORS:
            candidates[events[time]].append(time)
    return candidates


def predict_events(audio, sr, training) -> dict[str, list[float]]:
    """Return sorted down/up/other times using the same training tuples for all models."""
    training = tuple(training)
    predictions = [model.predict_events(audio, sr, training)
                   for model in (press_release, contextual, dense)]
    original, context_events, dense_events = map(_events, predictions)
    times = sorted(original)
    support = dict.fromkeys(times, 0)
    reserved_by_model = []
    for events in (context_events, dense_events):
        matches, _, _ = _bounded_match(times, sorted(events), _AGREEMENT_S)
        for anchor, _, _ in matches:
            support[anchor] += 1
        reserved_by_model.append({time for _, time, _ in matches})

    accepted = _keep_anchors(original, times, support)
    anchors = sorted(accepted)
    context_runs, dense_runs = (
        _recovery_candidates(events, reserved, anchors)
        for events, reserved in zip((context_events, dense_events), reserved_by_model)
    )
    additions = []
    for kind in _EVENT_CLASSES:
        matches, _, _ = _bounded_match(context_runs[kind], dense_runs[kind], _AGREEMENT_S)
        additions.extend((time, kind) for time, _, _ in matches)

    previous = float("-inf")
    for time, kind in sorted(additions):
        if time - previous >= _MIN_GAP_S - EPSILON_S:
            accepted[time] = kind
            previous = time

    result = {kind: [] for kind in (*_EVENT_CLASSES, "other")}
    candidates = {
        time for prediction in predictions for class_times in prediction.values() for time in class_times
    }
    for time in sorted(candidates):
        result[accepted.get(time, "other")].append(time)
    return result
