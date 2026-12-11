"""Exact PTS checks for the fixed 1 Hz history protocol."""

from fractions import Fraction
import math


def frame_time(sample, row):
    return int(row["pts"]) * Fraction(*sample["video_time_base_fraction"]) - Fraction(*sample["timeline_origin_fraction"])


def verify_fixed_history(sample, history):
    t = Fraction(str(sample["query_timestamp"]))
    recent = sample["recent_frames"]
    if t < 39 or len(history) != 32 or len(recent) != 8:
        raise ValueError("Expected a full fixed 1 Hz history and 8 recent frames")
    for i, row in enumerate(history):
        actual = frame_time(sample, row)
        target = t - 39 + i
        if (not max(0, t - 40) <= actual <= target or actual >= t - 8
                or not math.isclose(float(target), row["target_seconds"], rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f"Invalid historical PTS at position {i}: {actual}; target {target}; cutoff {t - 8}")
    for row in recent:
        if not t - 8 <= frame_time(sample, row) <= t:
            raise ValueError("Recent PTS outside the source question window")
    times = [frame_time(sample, row) for row in history + recent]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Non-increasing or repeated fixed-interval frame PTS")
    if any(not math.isclose(float(actual), row["time_seconds"], rel_tol=0, abs_tol=1e-8)
           for actual, row in zip(times, history + recent, strict=True)):
        raise ValueError("Stored frame seconds disagree with exact source PTS")
