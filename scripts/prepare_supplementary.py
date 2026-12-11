"""Freeze deterministic C/D admission without loading or running a model.

The candidate pass reads only video headers and file sizes. Full PTS indexes are
loaded for one source/donor at a time and retained in a two-entry LRU cache.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import OrderedDict, Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import prepare

SEED = 20261210
PTS_CACHE_LIMIT = 2
SPEC = {
    "version": "qwen3vl-cd-v1",
    "seed": SEED,
    "donor_tiebreak": "sha256(f'{seed}|{sample_id}|{official_video_id}')",
    "complexity_proxy": "bits_per_pixel_second = 8 * source_file_bytes / (duration_seconds * native_width * native_height)",
    "complexity_caveat": "Compressed size rate is an auditable proxy, not a pure visual-complexity measure; codec, container, encoder, and bitrate settings confound it.",
    "C": "Different official original video, same first-level official video category and exact native width/height. Choose smallest absolute log-rate gap; seed-stable SHA256 tie-break. Map the 32 B history actual-time positions linearly to donor duration, select 32 ordered distinct real PTS nearest each target. Keep B target time labels (target_seconds) and B actual model timestamps (model_time_seconds) separate from donor PTS and donor_actual_time_seconds.",
    "D": "Use canonical PTS indexing mode (exact_decode=False). With Fraction(str(query_timestamp)), latest real frame at or before each target t-39 through t-8, distinct, and actual time in [max(0,t-40), t-8). Exclude incomplete histories. No future or duplicate frames.",
    "A_B": "Base canonical sample records are copied unchanged; this script reads no model results or predictions.",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def official_category(video_id: str) -> str:
    parts = Path(video_id).parts
    return parts[0] if len(parts) > 1 else ""


def read_header(video_path: Path):
    """Read cheap candidate metadata; duration prefers stream duration."""
    import av
    with av.open(str(video_path)) as container:
        stream = next(s for s in container.streams if s.type == "video")
        width, height = int(stream.codec_context.width), int(stream.codec_context.height)
        duration = None
        if stream.duration is not None:
            duration = float(Fraction(int(stream.duration)) * Fraction(stream.time_base))
        if duration is None or duration <= 0:
            duration = (float(container.duration) / av.time_base) if container.duration else None
        if not duration or duration <= 0 or width <= 0 or height <= 0:
            raise ValueError("missing positive video duration or native dimensions")
        return width, height, duration


def frame_rows_for_c(frames, donor_duration, b_history):
    if len(b_history) != 32:
        raise ValueError("canonical B history must contain exactly 32 rows")
    times = [float(frame["time_seconds"]) for frame in frames]
    if len(times) < 32 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("donor lacks 32 ordered distinct PTS rows")
    first_b = float(b_history[0]["time_seconds"])
    last_b = float(b_history[-1]["time_seconds"])
    selected, lower = [], 0
    for j, bslot in enumerate(b_history):
        fraction = ((float(bslot["time_seconds"]) - first_b) / (last_b - first_b)
                    if last_b > first_b else j / 31)
        donor_target = fraction * donor_duration
        upper = len(times) - (32 - j)
        right = min(bisect.bisect_left(times, donor_target, lo=lower, hi=upper + 1), upper)
        candidates = [i for i in (right - 1, right) if lower <= i <= upper]
        if not candidates:
            raise ValueError("cannot select donor PTS")
        idx = min(candidates, key=lambda i: (abs(times[i] - donor_target), times[i]))
        frame = frames[idx]
        selected.append({
            "pts": int(frame["pts"]),
            "time_seconds": float(frame["time_seconds"]),
            "donor_actual_time_seconds": float(frame["time_seconds"]),
            "target_seconds": float(bslot["target_seconds"]),
            "model_time_seconds": float(bslot["time_seconds"]),
            "donor_target_seconds": float(donor_target),
        })
        lower = idx + 1
    if len({x["pts"] for x in selected}) != 32:
        raise ValueError("donor PTS selection repeated a frame")
    return selected


def load_manifest(path: Path, annotation_path: Path):
    raw = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    samples = [json.loads(line) for line in raw]
    if not samples:
        raise ValueError("canonical manifest is empty")
    required = {"sample_id", "task", "video_id", "query_timestamp", "recent_frames", "history_frames",
                "ground_truth", "question", "options", "protocol"}
    for row in samples:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"canonical row {row.get('sample_id')} missing {sorted(missing)}")
        if row["protocol"] != "uniform_history" or len(row["recent_frames"]) != 8 or len(row["history_frames"]) != 32:
            raise ValueError(f"canonical pair {row['sample_id']} is not the expected A/B protocol")
    ids = [str(r["sample_id"]) for r in samples]
    if len(set(ids)) != len(ids) or len({r.get("pair_id") for r in samples}) != len(samples):
        raise ValueError("canonical sample or pair IDs are duplicated")
    annotations = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if not isinstance(annotations, list):
        raise ValueError("official annotations must be a flat list")
    official = {str(a["id"]): a for a in annotations if a.get("task") in prepare.TASKS}
    if len(official) != sum(a.get("task") in prepare.TASKS for a in annotations):
        raise ValueError("duplicate official annotation IDs")
    if not set(ids).issubset(official):
        unknown = sorted(set(ids) - set(official), key=int)
        raise ValueError(f"canonical rows absent from official annotations: {unknown[:12]}")
    for row in samples:
        anno = official[str(row["sample_id"])]
        checks = {
            "task": row["task"] == anno["task"],
            "video_id": row["video_id"] == anno["video"],
            "query_timestamp": float(row["query_timestamp"]) == float(anno["realtime"]),
            "question": row["question"] == anno["question"],
            "options": row["options"] == anno["options"],
            "ground_truth": row["ground_truth"] == chr(65 + int(anno["gt"])),
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"official annotation mismatch for {row['sample_id']}: {failed}")
    canonical_missing = sorted(set(official) - set(ids), key=int)
    return samples, annotations, [official[sid] for sid in canonical_missing]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=EXP / "manifests/qwen3vl-formal/samples.jsonl")
    ap.add_argument("--annotations", type=Path, default=prepare.DEFAULT_ANNOTATIONS)
    ap.add_argument("--video-root", type=Path, default=EXP / "upstream/OVO-Bench/data")
    ap.add_argument("--out-dir", type=Path, default=EXP / "manifests/qwen3vl-cd-v1")
    args = ap.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        spec = json.loads((args.out_dir / "spec.json").read_text(encoding="utf-8"))
        files = ("samples.jsonl", "formal_common.jsonl", "smoke.jsonl", "not_in_canonical_manifest.jsonl", "admission.json")
        if (all(spec.get(key) == value for key, value in SPEC.items())
                and spec.get("source_sha256") == sha256_bytes(args.manifest.read_bytes())
                and spec.get("official_annotations_sha256") == sha256_bytes(args.annotations.read_bytes())
                and all(spec["file_sha256"][name] == sha256_bytes((args.out_dir / name).read_bytes()) for name in files)):
            print(f"Reusing frozen and checksum-verified inputs: {args.out_dir}", flush=True)
            return
        raise ValueError(f"Frozen admission does not match source hashes or rules: {args.out_dir}")

    base, annotations, absent_official = load_manifest(args.manifest, args.annotations)
    video_ids = sorted({a["video"] for a in annotations if a.get("task") in prepare.TASKS})
    metadata, metadata_failures = {}, {}
    # One bounded-header pass creates an in-memory compact candidate index only.
    for video_id in video_ids:
        path = prepare._resolve_video(args.video_root, video_id)
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))
            width, height, duration = read_header(path)
            file_bytes = path.stat().st_size
            rate = 8.0 * file_bytes / (duration * width * height)
            metadata[video_id] = {
                "video_id": video_id, "path": str(path), "width": width, "height": height,
                "duration_seconds": duration, "file_bytes": file_bytes,
                "bits_per_pixel_second": rate,
            }
        except Exception as exc:
            metadata_failures[video_id] = f"{type(exc).__name__}: {exc}"

    pts_cache = OrderedDict()
    def pts_index(video_id):
        if video_id in pts_cache:
            pts_cache.move_to_end(video_id)
            return pts_cache[video_id]
        meta = metadata[video_id]
        index = prepare._scan_pts(Path(meta["path"]), exact_decode=False)
        # Header duration and canonical PTS-index duration should be close; use
        # canonical indexed duration for downstream sampling and record both.
        index["path"] = meta["path"]
        index["video_id"] = video_id
        index["width"], index["height"] = meta["width"], meta["height"]
        index["file_bytes"] = meta["file_bytes"]
        index["bits_per_pixel_second"] = 8.0 * meta["file_bytes"] / (
            index["duration_seconds"] * meta["width"] * meta["height"])
        pts_cache[video_id] = index
        while len(pts_cache) > PTS_CACHE_LIMIT:
            pts_cache.popitem(last=False)
        return index

    categories = {}
    by_category = {}
    for vid in video_ids:
        cat = official_category(vid)
        categories[vid] = cat
        if vid in metadata:
            by_category.setdefault(cat, []).append(vid)

    out = []
    for i, base_row in enumerate(base):
        row = dict(base_row)
        source_id = row["video_id"]
        source_meta = metadata.get(source_id)
        source_error = metadata_failures.get(source_id)
        if source_meta is None:
            row.update(d_eligible=False, d_exclusion="source_video_metadata_unavailable", d_history_frames=None,
                       c_eligible=False, c_exclusion="source_video_metadata_unavailable", c_history_frames=None,
                       donor=None, source_metadata_error=source_error)
            out.append(row)
            continue
        source = pts_index(source_id)
        _, d_history, d_reason = prepare._select_frames(
            source["frames"], Fraction(str(row["query_timestamp"])), fixed_1hz=True)
        row["d_eligible"] = d_history is not None
        row["d_exclusion"] = d_reason
        row["d_history_frames"] = d_history
        row["source_complexity_proxy"] = {
            "file_bytes": source_meta["file_bytes"], "duration_seconds": source_meta["duration_seconds"],
            "native_width": source_meta["width"], "native_height": source_meta["height"],
            "bits_per_pixel_second": source_meta["bits_per_pixel_second"],
        }

        candidates = []
        for donor_id in by_category.get(categories[source_id], []):
            if donor_id == source_id:
                continue
            donor_meta = metadata[donor_id]
            if (donor_meta["width"], donor_meta["height"]) != (source["width"], source["height"]):
                continue
            rate = donor_meta["bits_per_pixel_second"]
            if rate <= 0 or source_meta["bits_per_pixel_second"] <= 0:
                continue
            log_gap = abs(math.log(rate / source_meta["bits_per_pixel_second"]))
            tie = hashlib.sha256(f"{SEED}|{row['sample_id']}|{donor_id}".encode()).hexdigest()
            candidates.append((log_gap, tie, donor_id))
        candidates.sort()

        chosen = None
        failure_reasons = Counter()
        for log_gap, tie, donor_id in candidates:
            try:
                donor_index = pts_index(donor_id)
                selected = frame_rows_for_c(donor_index["frames"], donor_index["duration_seconds"], row["history_frames"])
                chosen = (log_gap, tie, donor_index, selected)
                break
            except Exception as exc:
                failure_reasons[type(exc).__name__ + ": " + str(exc)] += 1
        if chosen is None:
            reason = "no_distinct_same_category_exact_resolution_donor"
            if failure_reasons:
                reason += "; donor_index_failures=" + json.dumps(dict(failure_reasons), ensure_ascii=False, sort_keys=True)
            row.update(c_eligible=False, c_exclusion=reason, c_history_frames=None, donor=None)
        else:
            log_gap, tie, donor_index, selected = chosen
            donor_meta = metadata[donor_index["video_id"]]
            donor_rate = donor_meta["bits_per_pixel_second"]
            row.update(c_eligible=True, c_exclusion=None, c_history_frames=selected,
                       donor={
                           "video_id": donor_index["video_id"], "video_path": donor_index["path"],
                           "video_time_base_fraction": donor_index["time_base_fraction"],
                           "timeline_origin_fraction": donor_index["origin_fraction"],
                           "timeline_origin_seconds": donor_index["origin_seconds"],
                           "video_duration_seconds": donor_index["duration_seconds"],
                           "header_duration_seconds": donor_meta["duration_seconds"],
                           "video_frame_count": donor_index["frame_count"],
                           "width": donor_index["width"], "height": donor_index["height"],
                           "file_bytes": donor_meta["file_bytes"],
                           "bits_per_pixel_second": donor_rate,
                           "source_bits_per_pixel_second": source_meta["bits_per_pixel_second"],
                           "absolute_log_rate_gap": log_gap,
                           "donor_selection_tiebreak_sha256": tie,
                       })
        out.append(row)
        if (i + 1) % 50 == 0:
            print(f"Prepared C/D admission for {i + 1}/{len(base)} questions", flush=True)

    if len(out) != len(base) or [r["sample_id"] for r in out] != [r["sample_id"] for r in base]:
        raise AssertionError("supplementary admission changed canonical row order or coverage")
    common = [r for r in out if r["c_eligible"] and r["d_eligible"]]
    counts = {
        "rows": len(out), "C_eligible": sum(r["c_eligible"] for r in out),
        "D_eligible": sum(r["d_eligible"] for r in out), "CD_common": len(common),
        "C_exclusions": dict(Counter(r["c_exclusion"] for r in out if not r["c_eligible"])),
        "D_exclusions": dict(Counter(r["d_exclusion"] for r in out if not r["d_eligible"])),
        "candidate_header_failures": len(metadata_failures),
        "official_rows_not_in_canonical_paired_manifest": len(absent_official),
    }
    spec = {
        **SPEC,
        "source_manifest": str(args.manifest),
        "source_sha256": sha256_bytes(args.manifest.read_bytes()),
        "official_annotations": str(args.annotations),
        "official_annotations_sha256": sha256_bytes(args.annotations.read_bytes()),
        "candidate_video_count": len(video_ids), "candidate_header_successes": len(metadata),
        "candidate_header_failures_by_reason": dict(Counter(metadata_failures.values())),
        "pts_index_cache_limit": PTS_CACHE_LIMIT,
        "manifest_sha256": sha256_json(out), "rows": len(out),
    }
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.out_dir.name}.", dir=args.out_dir.parent))
    for name, rows in (("samples.jsonl", out), ("formal_common.jsonl", common)):
        with (staging / name).open("w", encoding="utf-8", newline="\n") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    with (staging / "not_in_canonical_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for anno in absent_official:
            f.write(json.dumps({"sample_id": str(anno["id"]), "task": anno["task"],
                                "video_id": anno["video"], "query_timestamp": anno["realtime"],
                                "c_eligible": False, "d_eligible": False,
                                "reason": "official_annotation_absent_from_canonical_A_B_paired_manifest"},
                               ensure_ascii=False, separators=(",", ":")) + "\n")
    smoke = []
    for task in prepare.TASKS:
        eligible = [r for r in common if r["task"] == task]
        eligible.sort(key=lambda r: (hashlib.sha256(f"{SEED}|smoke|{r['sample_id']}".encode()).hexdigest(), int(r["sample_id"])))
        smoke.extend(eligible[:5])
    with (staging / "smoke.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in smoke:
            f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    counts["formal_common_manifest"] = str(args.out_dir / "formal_common.jsonl")
    counts["smoke_rows"] = len(smoke)
    (staging / "admission.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    spec["file_sha256"] = {path.name: sha256_bytes(path.read_bytes()) for path in sorted(staging.iterdir())}
    (staging / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(staging, args.out_dir)
    print(json.dumps(counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
