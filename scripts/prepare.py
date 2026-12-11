"""Admit OVO-Bench samples and create timestamp-auditable frame manifests.

PyAV indexes original presentation timestamps. MP4 H.264/HEVC inputs use
packet PTS and the inference decoder checks every selected PTS against a
decoded frame. Other inputs use decoded-frame PTS for selection.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DEFAULT_ANNOTATIONS = EXP / "upstream" / "OVO-Bench" / "data" / "ovo_bench_new.json"
TASKS = ("OJR", "OCR", "ACR", "ATR", "STU", "FPD")
OPTIONAL_TASKS = ("EPM", "ASI")


def _av():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required: install it with `python -m pip install av`") from exc
    return av


def _resolve_video(root: Path, rel: str) -> Path:
    relpath = Path(rel)
    if relpath.is_absolute() or '..' in relpath.parts:
        raise ValueError(f'Invalid official relative video path: {rel}')
    nested = root / 'src_videos'
    return ((nested if nested.is_dir() else root) / relpath).resolve()


def _scan_pts(path: Path, exact_decode=False) -> dict:
    av = _av()
    container = av.open(str(path))
    try:
        stream = next(s for s in container.streams if s.type == "video")
        tick = Fraction(stream.time_base)
        is_mp4 = 'mp4' in container.format.name.split(',')
        use_packets = is_mp4 and stream.codec_context.name in {'h264', 'hevc'} and not exact_decode
        iterator = container.demux(stream) if use_packets else container.decode(stream)
        raw = {item.pts: (item.duration or 0) for item in iterator if item.pts is not None}
        if not raw:
            raise ValueError("video contains no frames with PTS")
        if container.start_time is not None:
            origin = Fraction(container.start_time, av.time_base)
            origin_source = 'container_start'
        else:
            origin = tick * (stream.start_time if stream.start_time is not None else min(raw))
            origin_source = 'stream_start' if stream.start_time is not None else 'first_video_pts'
        frames = [{"pts": pts, "time_seconds": tick * pts - origin} for pts in sorted(raw)
                  if tick * pts >= origin]
        if not frames:
            raise ValueError('No video frames at or after the presentation origin')
        last = frames[-1]['pts']
        duration = tick * (last + raw[last]) - origin
        if stream.duration is not None and stream.start_time is not None:
            duration = max(duration, tick * (stream.start_time + stream.duration) - origin)
        return {"frames": frames, "origin_seconds": float(origin),
                "duration_seconds": float(duration), "duration_exact": duration,
                "time_base": float(tick), "time_base_fraction": [tick.numerator, tick.denominator],
                "origin_fraction": [origin.numerator, origin.denominator],
                "origin_source": origin_source, "index_source": 'packet_pts' if use_packets else 'decoded_pts',
                "frame_count": len(frames)}
    finally:
        container.close()


def _select_frames(frames, t, fixed_1hz=False):
    times = [f["time_seconds"] for f in frames]
    # Eight one-second target positions [t-7,...,t]. Each maps to the latest
    # real frame at/before target and within the preceding eight-second window.
    if t < 8:
        return None, None, "incomplete_eight_second_window"
    recent = _latest_distinct(frames, times, [t - 7 + i for i in range(8)], t - 8)
    if recent is None:
        return None, None, "insufficient_distinct_recent_frames"
    if fixed_1hz:
        if t < 39:
            return None, None, "incomplete_fixed_1hz_history"
        history = _latest_distinct(frames, times, [t - 39 + i for i in range(32)], max(0, t - 40))
        if history is None or history[-1]["time_seconds"] >= t - 8:
            # For a frame exactly on the boundary, use the closest strictly earlier frame.
            cutoff = bisect.bisect_left(times, t - 8)
            history = _latest_distinct(frames[:cutoff], times[:cutoff],
                                       [t - 39 + i for i in range(32)], max(0, t - 40))
        if history is None:
            return None, None, "insufficient_fixed_1hz_history"
        return recent, history, None
    # History targets span from the first frame through just before t-8.
    # Use midpoint-stratified uniform targets, nearest actual PTS, enforce a
    # strict temporal boundary and globally unique actual frames.
    cutoff = t - 8
    n_history = bisect.bisect_left(times, cutoff)
    if n_history < 32:
        return None, None, "insufficient_distinct_history_frames"
    start = times[0]
    history = []
    lower = 0
    for j in range(32):
        target = start + Fraction(2 * j + 1, 64) * (cutoff - start)
        upper = n_history - (32 - j)
        right = min(bisect.bisect_left(times, target, lower, upper + 1), upper)
        left = max(lower, right - 1)
        index = min((left, right), key=lambda k: (abs(times[k] - target), times[k]))
        history.append(_sample_frame(frames[index], target))
        lower = index + 1
    return recent, history, None


def _sample_frame(frame, target):
    return {"pts": frame["pts"], "time_seconds": float(frame["time_seconds"]),
            "target_seconds": float(target)}


def _latest_distinct(frames, times, targets, minimum):
    chosen = []
    stop = len(times)
    for target in reversed(targets):
        index = bisect.bisect_right(times, target, hi=stop) - 1
        if index < 0 or times[index] < minimum:
            return None
        chosen.append(_sample_frame(frames[index], target))
        stop = index
    return chosen[::-1]


def _atomic_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare(video_root: Path, annotation_path=DEFAULT_ANNOTATIONS, out_dir=EXP / "manifests",
            tasks=TASKS, smoke_per_task=5, exact_decode=False, fixed_1hz=False):
    annotations = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if not isinstance(annotations, list):
        raise ValueError("Expected official flat-list OVO-Bench annotation JSON")
    selected_tasks = set(tasks)
    rows = sorted((a for a in annotations if a.get("task") in selected_tasks), key=lambda a: int(a["id"]))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError('Duplicate official question IDs')
    remaining = Counter(row["video"] for row in rows)
    status, index_cache = [], {}
    valid = defaultdict(list)
    for anno in rows:
        sid, task = str(anno["id"]), anno["task"]
        path = _resolve_video(video_root, anno["video"])
        t = Fraction(str(anno["realtime"]))
        base = {"sample_id": sid, "task": task, "video_id": anno["video"], "video_path": str(path),
                "query_timestamp": float(t)}
        if not path.is_file():
            status.append({**base, "status": "input_unavailable", "reason": "video_file_missing"})
            continue
        try:
            key = anno["video"]
            if key not in index_cache:
                index_cache[key] = _scan_pts(path, exact_decode=exact_decode)
            info = index_cache[key]
            remaining[key] -= 1
            if not remaining[key]:
                index_cache.pop(key)
        except Exception as exc:
            status.append({**base, "status": "input_failure", "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if t > info["duration_exact"]:
            status.append({**base, "status": "excluded", "reason": "query_after_video_end",
                           "video_duration_seconds": info["duration_seconds"],
                           "timeline_origin_seconds": info["origin_seconds"]})
            continue
        recent, history, reason = _select_frames(info["frames"], t, fixed_1hz=fixed_1hz)
        if reason:
            status.append({**base, "status": "excluded", "reason": reason,
                           "video_duration_seconds": info["duration_seconds"],
                           "timeline_origin_seconds": info["origin_seconds"]})
            continue
        sample = {**base, "pair_id": f"ovo-{sid}",
                  "ground_truth": chr(65 + int(anno["gt"])), "options": anno["options"],
                  "question": anno["question"], "recent_frames": recent, "history_frames": history,
                  "protocol": "fixed_history_1hz" if fixed_1hz else "uniform_history",
                  "timeline_origin_seconds": info["origin_seconds"],
                  "timeline_origin_fraction": info["origin_fraction"],
                  "timeline_origin_source": info["origin_source"],
                  "video_duration_seconds": info["duration_seconds"], "video_time_base": info["time_base"],
                  "video_time_base_fraction": info["time_base_fraction"],
                  "timestamp_index_source": info["index_source"],
                  "video_frame_count": info["frame_count"]}
        valid[task].append((int(anno["id"]), sample))
        status.append({**base, "status": "eligible",
                       "timeline_origin_seconds": info["origin_seconds"],
                       "video_duration_seconds": info["duration_seconds"],
                       "video_frame_count": info["frame_count"]})
    samples = []
    for task in tasks:
        eligible = sorted(valid[task], key=lambda x: x[0])
        if smoke_per_task is None:
            chosen = eligible
        else:
            chosen = eligible[:smoke_per_task]
        for rank, (sid, sample) in enumerate(chosen, 1):
            if smoke_per_task is not None:
                sample["smoke_rank"] = rank
                sample["smoke_policy"] = "lowest official IDs among currently eligible rows for this task"
            samples.append(sample)
    # Always preserve candidate disposition. Current smoke set is deterministic
    # for a fixed extracted archive state; reruns incorporate newly available inputs.
    _atomic_jsonl(out_dir / "samples.jsonl", samples)
    _atomic_jsonl(out_dir / "admission.jsonl", status)
    return samples, status


def decode_manifest_frames(sample, stream="recent"):
    """Decode a manifest stream, validating exact PTS after seek; return RGB arrays.

    ``stream`` is ``recent`` or ``history``. Output order matches manifest order.
    """
    if stream not in ("recent", "history"):
        raise ValueError("stream must be 'recent' or 'history'")
    av = _av()
    path = sample["video_path"]
    wanted = sample[f"{stream}_frames"]
    container = av.open(path)
    try:
        video = next(s for s in container.streams if s.type == "video")
        by_pts = {int(x["pts"]): i for i, x in enumerate(wanted)}
        found = {}
        for target in wanted:
            target_pts = int(target["pts"])
            if target_pts in found:
                continue
            container.seek(target_pts, stream=video, backward=True, any_frame=False)
            for frame in container.decode(video):
                if frame.pts is None:
                    continue
                pts = int(frame.pts)
                if pts in by_pts and pts not in found:
                    found[pts] = frame.to_ndarray(format="rgb24")
                if pts >= target_pts:
                    break
        missing = [int(x["pts"]) for x in wanted if int(x["pts"]) not in found]
        if missing:
            # Some source files have inaccurate seek indexes. A linear decode
            # can still prove the selected frame PTS without replacing it.
            with av.open(path) as sequential:
                source = sequential.streams.video[0]
                pending = set(missing)
                for frame in sequential.decode(source):
                    if frame.pts in pending:
                        found[frame.pts] = frame.to_ndarray(format="rgb24")
                        pending.remove(frame.pts)
                    if not pending:
                        break
                missing = sorted(pending)
        if missing:
            raise RuntimeError(f"Could not decode manifest PTS values: {missing[:8]}")
        return [found[int(x["pts"])] for x in wanted]
    finally:
        container.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-root", type=Path, default=EXP / "upstream" / "OVO-Bench" / "data")
    p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    p.add_argument("--out-dir", type=Path, default=EXP / "manifests")
    p.add_argument("--tasks", nargs="+", choices=TASKS + OPTIONAL_TASKS, default=list(TASKS))
    p.add_argument("--include-optional", action="store_true", help="also include EPM and ASI")
    p.add_argument("--smoke-per-task", type=int, default=5, help="lowest eligible official IDs per task; 0 means all")
    p.add_argument("--exact-decode-index", action="store_true", help="use decoded PTS when packet and decode PTS disagree")
    p.add_argument("--fixed-1hz-history", action="store_true", help="separate fixed-spacing protocol for scalar-FPS models")
    args = p.parse_args()
    tasks = list(args.tasks)
    if args.include_optional:
        tasks = list(dict.fromkeys(tasks + list(OPTIONAL_TASKS)))
    samples, status = prepare(args.video_root, args.annotations, args.out_dir, tasks,
                              None if args.smoke_per_task == 0 else args.smoke_per_task,
                              exact_decode=args.exact_decode_index, fixed_1hz=args.fixed_1hz_history)
    counts = defaultdict(int)
    for row in status:
        counts[row["status"]] += 1
    print(json.dumps({"samples_written": len(samples), "disposition_counts": dict(counts),
                      "manifest": str(args.out_dir / "samples.jsonl"),
                      "admission": str(args.out_dir / "admission.jsonl")}, indent=2))


if __name__ == "__main__":
    main()
