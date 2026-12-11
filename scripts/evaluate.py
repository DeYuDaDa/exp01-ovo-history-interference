"""Paired Qwen3-VL history-interference evaluator.

One manifest row is one OVO question: condition A sees its recent stream;
condition B sees history followed by the same recent stream. Each condition is
preprocessed and generated independently. The model is never prompted to compare.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import traceback
import math
import time
from fractions import Fraction
from itertools import chain
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def atomic_json(path: Path, payload: dict, *, replace: bool = True) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temp, path)
        else:
            try:
                os.link(temp, path)
            except FileExistsError:
                return False
            finally:
                os.unlink(temp)
        return True
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def parse_letter(response: str | None) -> str | None:
    if not response:
        return None
    m = re.fullmatch(r"\s*([A-Z])\s*[.!]?\s*", response)
    return m.group(1) if m else None


def official_score(response: str | None, gold: str, task: str) -> int:
    # Call the upstream OVO-Bench backward/realtime scorer itself.
    upstream = Path(__file__).resolve().parents[1] / "upstream" / "OVO-Bench"
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from utils.OVOBenchScore import OVOBenchOfflineScore
    row = {"response": response, "ground_truth": gold, "task": task}
    return OVOBenchOfflineScore(None, {}).calculate_score_backward_realtime([row])[0][0]["score"]


def prompt_for(sample: dict) -> str:
    upstream = str(Path(__file__).resolve().parents[1] / "upstream" / "OVO-Bench")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from utils.OVOBench import OVOBenchOffline
    return OVOBenchOffline.build_prompt(None, sample["task"], sample["question"], sample["options"], None, None)


def read_manifest(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def tail_samples(manifest: Path, output: Path):
    """Work in reverse, leaving a buffer ahead of the forward evaluator."""
    samples = list(read_manifest(manifest))
    targets = [output / f"{row.get('pair_id') or ('ovo-' + str(row['sample_id']))}.json" for row in samples]
    guard = 24
    for index in range(len(samples) - 1, guard - 1, -1):
        if targets[index - guard].exists():
            break
        if not targets[index].exists():
            yield samples[index]


def frame_hashes(frames):
    out = []
    for frame in frames:
        import numpy as np
        rgb = np.asarray(frame.convert("RGB") if hasattr(frame, "convert") else frame)
        out.append({"sha256_rgb": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "width": int(rgb.shape[1]), "height": int(rgb.shape[0])})
    return out


def build_inputs(processor, prompt, frames, metadata_rows, side, sample):
    """Run the official Qwen video pathway with already sampled frames.

    Timestamps are carried as exact rational seconds in VideoMetadata when the
    installed Transformers processor supports explicit timestamps; fail closed
    if it cannot preserve the supplied timeline.
    """
    import numpy as np
    from transformers.video_utils import VideoMetadata

    arr = np.stack([np.asarray(f.convert("RGB") if hasattr(f, "convert") else f) for f in frames])
    # Transformers 5.13 VideoMetadata timestamps are frame_indices / fps.
    # Set frame_indices to the decoded source PTS ticks and fps to the inverse
    # stream time base, preserving exact PTS timing in the official pathway.
    times = [float(row["time_seconds"]) for row in metadata_rows]
    tick = Fraction(*sample["video_time_base_fraction"])
    origin = Fraction(*sample["timeline_origin_fraction"])
    fps = math.lcm(tick.denominator, origin.denominator)
    pts = [int((row["pts"] * tick - origin) * fps) for row in metadata_rows]
    if any(abs(p / fps - t) > 1e-7 for p, t in zip(pts, times)):
        raise RuntimeError("Manifest time_seconds are not integral source PTS ticks")
    metadata = VideoMetadata(total_num_frames=len(frames), fps=fps,
                             duration=sample["video_duration_seconds"], frames_indices=pts,
                             height=arr.shape[1], width=arr.shape[2], video_backend="pyav")
    # Qwen3-VL's native smart_resize limits total pixels over T frames. Scale
    # that budget by temporal-patch-padded T so each frame gets an equal pixel
    # budget in A and B; the processor still preserves original aspect ratio.
    temporal = int(processor.video_processor.temporal_patch_size)
    padded_t = ((len(frames) + temporal - 1) // temporal) * temporal
    per_frame_pixels = side * side
    pixel_budget = per_frame_pixels * padded_t
    message = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], videos=[arr], video_metadata=[metadata],
                       do_sample_frames=False,
                       videos_kwargs={"size": {"shortest_edge": pixel_budget, "longest_edge": pixel_budget}},
                       return_tensors="pt")
    patch_times = processor._calculate_timestamps(pts, fps, temporal)
    return inputs, times, {"timestamp_units_per_second": fps, "timestamp_ticks": pts,
                           "native_patch_timestamps_seconds": patch_times,
                           "pixel_budget": pixel_budget, "do_sample_frames": False}


def summarize_inputs(inputs, frames, timestamps, metadata, processor):
    grid = inputs.get("video_grid_thw")
    ids = inputs.get("input_ids")
    suffix_sha = None
    if "pixel_values_videos" in inputs and grid is not None:
        # Qwen3-VL lays the video tensor out frame-major as patch rows. With
        # temporal_patch_size=2, the final eight source frames occupy four
        # temporal grid steps; resize geometry and therefore spatial rows are fixed.
        video_processor = processor.video_processor
        temporal = int(video_processor.temporal_patch_size)
        t, h, w = [int(x) for x in grid[-1].tolist()]
        suffix_rows = (8 // temporal) * h * w
        suffix_sha = hashlib.sha256(inputs["pixel_values_videos"][-suffix_rows:].contiguous().cpu().numpy().tobytes()).hexdigest()
    return {
        "frame_count": len(frames), "timestamps_seconds": timestamps,
        "raw_rgb_frames": frame_hashes(frames),
        "video_grid_thw": grid.tolist() if grid is not None else None,
        "actual_frames_from_grid": t * temporal if grid is not None else None,
        "resized_height_width": [h * video_processor.patch_size, w * video_processor.patch_size] if grid is not None else None,
        "temporal_patch_size": temporal if grid is not None else None,
        "video_token_count": int((grid.prod(dim=1) // (processor.video_processor.merge_size ** 2)).sum().item()) if grid is not None else 0,
        "pixel_values_videos_shape": list(inputs["pixel_values_videos"].shape) if "pixel_values_videos" in inputs else None,
        "recent_patch_suffix_sha256": suffix_sha,
        "recent_patch_suffix_rows": suffix_rows if "pixel_values_videos" in inputs and grid is not None else None,
        "input_ids_suffix": ids[0, -64:].tolist() if ids is not None else None,
        "input_text_suffix": processor.tokenizer.decode(ids[0, -128:], skip_special_tokens=False) if ids is not None else None,
        "video_token_id_count": int((ids == processor.video_token_id).sum().item()) if ids is not None else None,
        "input_sequence_length": int(ids.shape[-1]),
        "metadata": metadata,
    }


def compare(a, b):
    a_grid = a["video_grid_thw"][0]
    b_grid = b["video_grid_thw"][0]
    temporal = a["temporal_patch_size"]
    checks = {
        "recent_raw_rgb_equals_history_condition_suffix": a["raw_rgb_frames"] == b["raw_rgb_frames"][-8:],
        "recent_timestamps_equal": a["timestamps_seconds"] == b["timestamps_seconds"][-8:],
        "recent_patch_tensor_equals_history_condition_suffix":
            a["recent_patch_suffix_sha256"] == b["recent_patch_suffix_sha256"],
        "recent_native_patch_timestamps_equal": a["metadata"]["native_patch_timestamps_seconds"] ==
            b["metadata"]["native_patch_timestamps_seconds"][-(8 // temporal):],
        "spatial_resize_equal": a_grid[1:] == b_grid[1:],
        "no_frame_padding_or_dropping": a["actual_frames_from_grid"] == 8 and b["actual_frames_from_grid"] == 40,
        "temporal_patch_boundary_equal": (40 - 8) % temporal == 0,
        "video_token_count_matches_placeholders": all(
            c["video_token_count"] == c["video_token_id_count"] > 0 for c in (a, b)),
    }
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("manifests/samples.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("results/qwen3vl"))
    ap.add_argument("--model-path", default=Path(__file__).resolve().parents[2] / "model" / f"Qwen3-VL-8B-Instruct/{MODEL_REVISION}")
    ap.add_argument("--audit-only", action="store_true", help="CPU processor smoke: audit inputs without loading/generating with model")
    ap.add_argument("--resize-side", type=int, default=448, help="fixed square per-frame pixel budget for both conditions")
    ap.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    ap.add_argument("--protocol", choices=("uniform_history", "fixed_history_1hz"), default="uniform_history")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--assist-tail", action="store_true", help="Assist an active forward run from the end of the same manifest")
    args = ap.parse_args()
    samples = read_manifest(args.manifest)
    if args.assist_tail:
        if args.audit_only or args.stage != "formal":
            ap.error("--assist-tail requires formal GPU inference")
        samples = tail_samples(args.manifest, args.output_dir)
        first = next(samples, None)
        if first is None:
            print("No pending pairs beyond the forward evaluator buffer.", flush=True)
            return
        samples = chain((first,), samples)

    # Import shared decoder lazily; prepare.py is authored alongside this file.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare import decode_manifest_frames
    import torch
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=False, local_files_only=True)
    model = None
    if not args.audit_only:
        from transformers import Qwen3VLForConditionalGeneration
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use the idle-GPU scheduler to expose exactly one CUDA device")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa", trust_remote_code=False, local_files_only=True)
        model.eval()

    done = 0
    run_status = "audit_only" if args.audit_only else args.stage
    generation = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}
    model_config = {"resize_budget_side": args.resize_side, "dtype": "bfloat16", "attention": "sdpa",
                    "generation": generation, "transformers": __import__("transformers").__version__,
                    "torch": torch.__version__}
    for sample in samples:
        pair_id = str(sample.get("pair_id") or f"ovo-{sample['sample_id']}")
        target = args.output_dir / f"{pair_id}.json"
        source_sha = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
        if target.exists():
            prior = json.loads(target.read_text(encoding="utf-8"))
            if prior.get("run_status") == run_status:
                if (prior.get("sample_manifest_sha256") != source_sha or prior.get("config") != model_config
                        or prior.get("model_revision") != MODEL_REVISION):
                    raise RuntimeError(f"Cannot mix run settings or manifests in {args.output_dir}: {pair_id}")
                continue
        record = {
            **sample, "pair_id": pair_id, "sample_manifest_sha256": source_sha, "model": MODEL_ID,
            "model_revision": MODEL_REVISION, "gold": sample["ground_truth"], "eligible": True,
            "processor_audit_device": "cpu", "config": model_config,
            "run_status": "incomplete", "conditions": {},
        }
        try:
            recent_rows, history_rows = sample["recent_frames"], sample["history_frames"]
            if sample["protocol"] != args.protocol:
                raise ValueError(f"Expected a manifest for protocol {args.protocol}")
            if len(recent_rows) != 8 or len(history_rows) != 32:
                raise ValueError("Expected 8 recent and 32 history frame records")
            times = [r["time_seconds"] for r in history_rows + recent_rows]
            t = sample["query_timestamp"]
            if (times[-1] > t or not times[31] < t - 8 <= times[32]
                    or any(a >= b for a, b in zip(times, times[1:]))):
                raise ValueError("Manifest violates strict causal history and ordered recent boundaries")
            prompt = prompt_for(sample)
            record["prompt"] = prompt
            recent = decode_manifest_frames(sample, stream="recent")
            history = decode_manifest_frames(sample, stream="history")
            streams = {
                "A": (recent, recent_rows),
                "B": (history + recent, history_rows + recent_rows),
            }
            batched_inputs = {}
            for label, (frames, metadata_rows) in streams.items():
                start = time.perf_counter()
                inputs, timestamps, metadata = build_inputs(processor, prompt, frames, metadata_rows, args.resize_side, sample)
                batched_inputs[label] = inputs
                audit = summarize_inputs(inputs, frames, timestamps, metadata, processor)
                record["conditions"][label] = {
                    "condition": label, "run_status": "pending", "processor_audit": audit,
                    "actual_input_frame_count": audit["actual_frames_from_grid"],
                    "actual_visual_token_count": audit["video_token_count"],
                    "preprocess_time_seconds": time.perf_counter() - start,
                    "raw_response": None, "parsed_letter": None, "official_score": None, "error": None,
                }
            a, b = [record["conditions"][label]["processor_audit"] for label in ("A", "B")]
            record["processor_audit_comparison"] = compare(a, b)
            if not all(record["processor_audit_comparison"].values()):
                raise RuntimeError("The recent visual evidence or its model-input encoding configuration changed")
            for label, cond in record["conditions"].items():
                if model is not None:
                    inputs = batched_inputs.pop(label).to(model.device)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**inputs, **generation)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                    response = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)[0]
                    gold = sample["ground_truth"]
                    parsed = parse_letter(response)
                    score = official_score(response, gold, sample["task"])
                    cond.update({"raw_response": response, "parsed_letter": parsed,
                                 "official_score": score, "correct": bool(score),
                                 "strict_parse_score": int(parsed == gold),
                                 "inference_time_seconds": elapsed,
                                 "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()})
                    del inputs, generated, new_tokens
                cond["run_status"] = run_status
            record["run_status"] = run_status
        except Exception as e:
            record["error"] = {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}
        if args.assist_tail:
            if record["run_status"] != "formal":
                print(f"{pair_id}: assist attempt failed, {record.get('error')}", flush=True)
                if isinstance(record.get("error"), dict) and record["error"]["type"] == "OutOfMemoryError":
                    break
                continue
            if not atomic_json(target, record, replace=False):
                continue
        else:
            atomic_json(target, record)
        if record["run_status"] == "incomplete":
            error_path = args.output_dir / "errors.jsonl"
            with error_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"pair_id": pair_id, "error": record.get("error"),
                                     "conditions": {k: c.get("error") for k, c in record["conditions"].items()}}, ensure_ascii=False) + "\n")
        done += 1
        print(f"{pair_id}: {record['run_status']}", flush=True)
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
