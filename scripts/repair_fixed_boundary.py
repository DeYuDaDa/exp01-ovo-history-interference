"""Derive immutable V2 manifests by replacing only exact t-8 boundary frames."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile

from evaluate import read_manifest
from fixed_time import frame_time, verify_fixed_history
from prepare import TASKS, _av


REASON = "no_distinct_real_pts_strictly_between_penultimate_history_and_t_minus_8"
FILES = ("samples.jsonl", "formal_common.jsonl", "smoke.jsonl", "not_in_canonical_manifest.jsonl", "admission.json")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def latest_between(sample, previous, cutoff):
    """Decode from a preceding keyframe and retain the latest legal real PTS."""
    av = _av()
    path = sample["video_path"]
    tick = Fraction(*sample["video_time_base_fraction"])
    origin = Fraction(*sample["timeline_origin_fraction"])
    boundary_pts = (cutoff + origin) / tick
    for seek in (True, False):
        previous_seen = False
        last = None
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                if Fraction(stream.time_base) != tick:
                    raise ValueError(f"Canonical time base differs from source: {path}")
                if seek:
                    container.seek(previous, stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    if frame.time_base is not None and Fraction(frame.time_base) != tick:
                        raise ValueError(f"Decoded frame time base differs from source: {path}")
                    if frame.pts == previous:
                        previous_seen = True
                    if frame.pts >= boundary_pts:
                        if previous_seen:
                            return last
                        break
                    if frame.pts > previous and (last is None or frame.pts > last):
                        last = frame.pts
        except (OSError, av.error.FFmpegError):
            if not seek:
                raise
    raise RuntimeError(f"Unable to verify previous and boundary frames in {path}: {previous}, {boundary_pts}")


def repair(sample, key, cache):
    history = sample[key]
    cutoff = Fraction(str(sample["query_timestamp"])) - 8
    actual = frame_time(sample, history[-1])
    if actual < cutoff:
        verify_fixed_history(sample, history)
        return sample, None
    if actual != cutoff or len(history) != 32:
        raise ValueError(f"Unexpected V1 boundary defect in {sample['pair_id']}")
    previous = history[-2]["pts"]
    signature = (sample["video_path"], tuple(sample["video_time_base_fraction"]),
                 tuple(sample["timeline_origin_fraction"]), previous, cutoff)
    if signature not in cache:
        cache[signature] = latest_between(sample, previous, cutoff)
    new_pts = cache[signature]
    audit = {"pair_id": sample["pair_id"], "video_id": sample["video_id"], "task": sample["task"],
             "old_pts": history[-1]["pts"], "previous_pts": previous, "cutoff_seconds_exact": str(cutoff),
             "new_pts": new_pts, "reason": REASON if new_pts is None else "strict_pre_boundary_replacement"}
    if new_pts is None:
        return None, audit
    new_frame = {**history[-1], "pts": new_pts}
    new_frame["time_seconds"] = float(frame_time(sample, new_frame))
    audit["new_time_seconds_exact"] = str(frame_time(sample, new_frame))
    patched = {**sample, key: history[:-1] + [new_frame]}
    verify_fixed_history(patched, patched[key])
    return patched, audit


def smoke_rows(old, common, fallback):
    eligible = {r["pair_id"]: r for r in common}
    smoke = [eligible[r["pair_id"]] for r in old if r["pair_id"] in eligible]
    included = {r["pair_id"] for r in smoke}
    counts = Counter(r["task"] for r in smoke)
    for r in fallback:
        if r["pair_id"] not in included and counts[r["task"]] < 5:
            smoke.append(r)
            counts[r["task"]] += 1
    return smoke


def v2_inputs(path):
    spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
    if spec.get("strict_boundary_verified") is not True:
        raise ValueError(f"V2 exact boundary audit missing: {path}")
    for name, digest in spec["file_sha256"].items():
        if file_hash(path / name) != digest:
            raise ValueError(f"V2 artifact checksum mismatch: {path / name}")
    return spec


def derive(source, output, kind, cache):
    if (output / "spec.json").is_file():
        return v2_inputs(output)
    q3 = kind == "qwen3_cd"
    key = "d_history_frames" if q3 else "history_frames"
    source_spec = (json.loads((source / "spec.json").read_text(encoding="utf-8")) if q3 else {})
    source_files = {name: file_hash(source / name) for name in (FILES if q3 else ("samples.jsonl", "smoke.jsonl", "admission.jsonl"))}
    if q3 and not all(source_files[name] == digest for name, digest in source_spec["file_sha256"].items()):
        raise ValueError("V1 frozen input checksum mismatch")
    rows, changes, drops = [], [], {}
    for sample in read_manifest(source / "samples.jsonl"):
        if q3 and not sample["d_eligible"]:
            rows.append(sample)
            continue
        derived, change = repair(sample, key, cache)
        if change:
            changes.append(change)
            if len(changes) % 10 == 0:
                print(f"{kind}: checked {len(changes)} exact-boundary repairs", flush=True)
        if derived is None:
            drops[str(sample["sample_id"])] = change
            if q3:
                rows.append({**sample, "d_eligible": False, "d_exclusion": REASON, key: None})
            continue
        rows.append(derived)
    common = [r for r in rows if r["c_eligible"] and r["d_eligible"]] if q3 else rows
    fallback = sorted(common, key=lambda r: hashlib.sha256(f"20261210|smoke|{r['sample_id']}".encode()).hexdigest()) if q3 else common
    smoke = smoke_rows(read_manifest(source / "smoke.jsonl"), common, fallback)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}."))
    write_rows(staging / "samples.jsonl", rows)
    write_rows(staging / "smoke.jsonl", smoke)
    write_rows(staging / "boundary_repairs.jsonl", changes)
    counts = {"strict_history_rows": sum(r["d_eligible"] for r in rows) if q3 else len(rows),
              "common_rows": len(common), "smoke_rows": len(smoke), "boundary_rows": len(changes),
              "repaired": len(changes) - len(drops), "excluded_after_repair": len(drops),
              "common_by_task": dict(Counter(r["task"] for r in common))}
    if q3:
        write_rows(staging / "formal_common.jsonl", common)
        (staging / "not_in_canonical_manifest.jsonl").write_bytes((source / "not_in_canonical_manifest.jsonl").read_bytes())
        admission = json.loads((source / "admission.json").read_text(encoding="utf-8"))
        admission.update(D_eligible=counts["strict_history_rows"], CD_common=len(common),
                         D_exclusions=dict(Counter(r["d_exclusion"] for r in rows if not r["d_eligible"])),
                         formal_common_manifest=str(output / "formal_common.jsonl"), smoke_rows=len(smoke))
        (staging / "admission.json").write_text(json.dumps(admission, indent=2) + "\n", encoding="utf-8")
    else:
        admission = list(read_manifest(source / "admission.jsonl"))
        for r in admission:
            if str(r["sample_id"]) in drops:
                r.update(status="excluded", reason=REASON)
        write_rows(staging / "admission.jsonl", admission)
    if any(file_hash(source / name) != digest for name, digest in source_files.items()):
        raise ValueError(f"Source manifest changed while deriving V2: {source}")
    spec = {"version": 2, "kind": kind, "strict_boundary_verified": True,
            "rule": "Only replace exact t-8 final history PTS with latest decoded PTS strictly before t-8 and after penultimate",
            "source": str(source), "source_sha256": source_files, "coverage": counts,
            "file_sha256": {path.name: file_hash(path) for path in sorted(staging.iterdir())}}
    (staging / "spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    os.replace(staging, output)
    print(json.dumps({"kind": kind, **counts}), flush=True)
    return spec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest-root", type=Path, required=True)
    args = cli.parse_args()
    root = args.manifest_root
    cache = {}
    derive(root / "qwen3vl-cd-v1", root / "qwen3vl-cd-v2", "qwen3_cd", cache)
    derive(root / "fixed_1hz", root / "fixed_1hz_v2", "qwen25_fixed", cache)
