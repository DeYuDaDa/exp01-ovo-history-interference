"""Evaluate all four frozen visual conditions on a model's native video path."""

import argparse
from fractions import Fraction
import hashlib
import importlib
import json
from pathlib import Path
import time
import traceback

from evaluate import atomic_json, frame_hashes, official_score, parse_letter, prompt_for, read_manifest
from fixed_time import frame_time, verify_fixed_history
from prepare import decode_manifest_frames


MODELS = {"qwen25": "abcd_qwen25", "internvl3": "abcd_internvl"}
GENERATION = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}


def source_streams(sample):
    recent_rows, history_rows = sample["recent_frames"], sample["history_frames"]
    d_rows, c_rows, donor = sample["d_history_frames"], sample["c_history_frames"], sample["donor"]
    if not (sample["protocol"] == "uniform_history" and sample["c_eligible"] and sample["d_eligible"]
            and len(recent_rows) == 8 and len(history_rows) == len(d_rows) == len(c_rows) == 32):
        raise ValueError("Expected a frozen common A/B/C/D record")
    t = Fraction(str(sample["query_timestamp"]))
    history_times = [frame_time(sample, row) for row in history_rows]
    if (not 0 <= history_times[0] < history_times[-1] < t - 8
            or any(a >= b for a, b in zip(history_times, history_times[1:]))):
        raise ValueError("B violates the strict source history window")
    verify_fixed_history(sample, d_rows)
    if (donor["video_id"] == sample["video_id"] or len({r["pts"] for r in c_rows}) != 32
            or [r["model_time_seconds"] for r in c_rows] != [r["time_seconds"] for r in history_rows]):
        raise ValueError("C donor identity, PTS uniqueness, or B model slots differ")
    donor_times = [frame_time(donor, row) for row in c_rows]
    if any(a >= b for a, b in zip(donor_times, donor_times[1:])):
        raise ValueError("C source PTS order is invalid")
    recent = decode_manifest_frames(sample, "recent")
    b = decode_manifest_frames(sample, "history")
    c = decode_manifest_frames({**sample, "video_path": donor["video_path"], "history_frames": c_rows}, "history")
    d = decode_manifest_frames({**sample, "history_frames": d_rows}, "history")
    return {"A": (recent, recent_rows, recent_rows),
            "B": (b + recent, history_rows + recent_rows, history_rows + recent_rows),
            "C": (c + recent, history_rows + recent_rows, c_rows + recent_rows),
            "D": (d + recent, d_rows + recent_rows, d_rows + recent_rows)}


def compare(conditions, canonical):
    a, b, c, d = [conditions[k] for k in "ABCD"]
    checks = {"actual_counts_8_40_40_40": [x["actual_input_frame_count"] for x in (a, b, c, d)] == [8, 40, 40, 40],
              "full_video_token_budget": a["actual_visual_token_count"] > 0
              and all(x["actual_visual_token_count"] == a["actual_visual_token_count"] * 5 for x in (b, c, d)),
              "b_c_native_time_equal": b["processor_audit"]["native_time"] == c["processor_audit"]["native_time"]}
    for key in ("recent_tensor_sha256", "recent_grid"):
        checks[f"all_{key}_equal"] = all(x["processor_audit"][key] == a["processor_audit"][key] for x in (b, c, d))
    for label in "ABCD":
        x = conditions[label]
        checks[f"{label}_recent_frames_match_canonical_a"] = x["recent_frame_hashes"] == canonical["A"]["processor_audit"]["raw_rgb_frames"]
        checks[f"{label}_recent_rows_match_shared_manifest"] = x["model_frame_timestamps_seconds"][-8:] == a["model_frame_timestamps_seconds"]
    checks["b_history_matches_canonical_b"] = b["source_frame_hashes"] == canonical["B"]["processor_audit"]["raw_rgb_frames"]
    return checks


def evaluate_sample(sample, adapter, raw_ab, stage):
    import torch

    prompt = prompt_for(sample)
    canonical = json.loads(raw_ab.read_text(encoding="utf-8"))
    if (canonical["run_status"] != "formal" or canonical["pair_id"] != sample["pair_id"]
            or canonical["prompt"] != prompt or not all(canonical["processor_audit_comparison"].values())):
        raise ValueError("Canonical Qwen3 source input audit differs")
    conditions, inputs = {}, {}
    for label, (frames, model_rows, physical_rows) in source_streams(sample).items():
        start = time.perf_counter()
        payload, audit = adapter.prepare(prompt, frames, model_rows, sample, label)
        hashes = frame_hashes(frames)
        conditions[label] = {
            "condition": label, "run_status": "pending", "processor_audit": audit,
            "actual_input_frame_count": audit["actual_input_frame_count"],
            "actual_visual_token_count": audit["actual_visual_token_count"],
            "source_frame_hashes": hashes, "recent_frame_hashes": hashes[-8:],
            "model_frame_timestamps_seconds": [r["time_seconds"] for r in model_rows],
            "source_frame_timestamps_seconds": [r["time_seconds"] for r in physical_rows],
            "source_frame_pts": [r["pts"] for r in physical_rows],
            "preprocess_time_seconds": time.perf_counter() - start,
            "raw_response": None, "parsed_letter": None, "official_score": None,
        }
        inputs[label] = payload
    checks = compare(conditions, canonical["conditions"])
    if not all(checks.values()):
        raise RuntimeError(f"Failed input checks: {[k for k, ok in checks.items() if not ok]}")
    for label, record in conditions.items():
        if stage != "audit_only":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            answer = adapter.generate(inputs.pop(label), GENERATION)
            torch.cuda.synchronize()
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(f"Empty output for {label}")
            letter = parse_letter(answer)
            score = official_score(answer, sample["ground_truth"], sample["task"])
            record.update(raw_response=answer, parsed_letter=letter, official_score=score,
                          correct=bool(score), strict_parse_score=int(letter == sample["ground_truth"]),
                          inference_time_seconds=time.perf_counter() - started,
                          peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
        record["run_status"] = stage
    return {"conditions": conditions, "processor_audit_comparison": checks, "prompt": prompt}


def main():
    import torch
    import transformers

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--model-path", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--ab-dir", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--stage", choices=("audit_only", "smoke", "formal"), required=True)
    args = cli.parse_args()
    module = importlib.import_module(MODELS[args.model])
    config = {"model": module.MODEL_ID, "model_revision": module.MODEL_REVISION, "native_video_protocol": module.PROTOCOL,
              "generation": GENERATION, "torch": torch.__version__, "transformers": transformers.__version__}
    if args.model_path.name != module.MODEL_REVISION:
        raise ValueError("Expected the pinned official checkpoint revision directory")
    if args.stage != "audit_only" and torch.cuda.device_count() != 1:
        raise RuntimeError("The scheduler must expose exactly one GPU")
    adapter = module.Adapter(str(args.model_path), args.stage == "audit_only")
    failures = []
    for sample in read_manifest(args.manifest):
        pair = sample["pair_id"]
        path = args.output_dir / f"{pair}.json"
        digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["run_status"] == args.stage:
                if old["config"] != config or old["sample_manifest_sha256"] != digest:
                    raise RuntimeError(f"Evidence or config mismatch in existing {path}")
                continue
        record = {"pair_id": pair, "video_id": sample["video_id"], "task": sample["task"],
                  "gold": sample["ground_truth"], "query_timestamp": sample["query_timestamp"], "question": sample["question"],
                  "options": sample["options"], "donor_video_id": sample["donor"]["video_id"],
                  "config": config, "run_status": "incomplete", "sample_manifest_sha256": digest}
        try:
            record.update(evaluate_sample(sample, adapter, args.ab_dir / f"{pair}.json", args.stage))
            record["run_status"] = args.stage
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
            failures.append(pair)
        atomic_json(path, record)
        print(f"{pair}: {record['run_status']}", flush=True)
        if failures and args.stage != "audit_only":
            break
    if failures:
        raise RuntimeError(f"Input or generation failures recorded in {args.output_dir}: {failures}")


if __name__ == "__main__":
    main()
