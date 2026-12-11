"""Optional Qwen2.5-VL paired evaluation for the fixed 1 Hz manifest.

This protocol is intentionally separate from the primary Qwen3 uniform-history
run. Every input is one VIDEO containing explicitly admitted frames. The model
processor receives scalar 1 fps metadata and floor-PTS offsets on a nominal
one-second grid, matching the Transformers Qwen2.5 temporal API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from fixed_time import verify_fixed_history

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
HERE = Path(__file__).resolve().parent


def _shared():
    sys.path.insert(0, str(HERE))
    import evaluate
    return evaluate


def _video_payload(processor, prompt, frames, rows, sample, max_pixels):
    import numpy as np
    from transformers.video_utils import VideoMetadata

    arr = np.stack([np.asarray(frame) for frame in frames])
    # Qwen2.5's Transformers processor uses one sampled_fps value per video.
    # Give it the exact admitted images plus integer floor-PTS offsets; no
    # internal frame resampling is requested.
    offsets = [max(0, math.floor(float(row["time_seconds"]) + 1e-9)) for row in rows]
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("PTS floor offsets must be monotonic")
    metadata = VideoMetadata(total_num_frames=len(frames), fps=1.0,
                             frames_indices=offsets,
                             duration=float(sample["video_duration_seconds"]),
                             height=int(arr.shape[1]), width=int(arr.shape[2]),
                             video_backend="pyav")
    # Keep the message a real video block. Supplying frame arrays and metadata
    # bypasses decoder/resampler behavior while preserving native VIDEO tokens.
    message = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], videos=[arr], video_metadata=[metadata],
                       do_sample_frames=False, return_tensors="pt",
                       videos_kwargs={"size": {"shortest_edge": 56 * 56, "longest_edge": max_pixels}})
    return inputs, offsets


def _tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _video_token_id(processor):
    value = getattr(processor, "video_token_id", None)
    if value is None:
        value = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    return int(value)


def _summarize(inputs, frames, rows, offsets, processor, model=None):
    grid = inputs.get("video_grid_thw")
    grid_rows = grid.tolist() if grid is not None else None
    pix = inputs.get("pixel_values_videos")
    # Tensor output is commonly a list (one per video); normalize to the sole
    # video tensor and derive temporal suffix rows from grid + patch size.
    if isinstance(pix, (list, tuple)):
        pix = pix[0]
    temporal = int(getattr(processor.video_processor, "temporal_patch_size", 1))
    suffix_hash, suffix_shape = None, None
    if pix is not None and grid is not None:
        h, w = int(grid[0][1]), int(grid[0][2])
        nrows = (8 // temporal) * h * w
        suffix = pix[-nrows:]
        suffix_hash, suffix_shape = _tensor_hash(suffix), list(suffix.shape)
    video_id = _video_token_id(processor)
    result = {
        "frame_count": len(frames), "manifest_times_seconds": [r["time_seconds"] for r in rows],
        "floor_pts_offsets_seconds": offsets, "actual_floor_pts_offsets_seconds": offsets,
        "video_grid_thw": grid_rows,
        "temporal_patch_size": temporal,
        "actual_frames_from_grid": int(grid[:, 0].sum().item()) * temporal if grid is not None else None,
        "video_token_count": int((grid.prod(dim=1) // (processor.video_processor.merge_size ** 2)).sum().item()) if grid is not None else None,
        "pixel_values_videos_shape": list(pix.shape) if pix is not None else None,
        "recent_patch_suffix_sha256": suffix_hash, "recent_patch_suffix_shape": suffix_shape,
        "video_token_id_count": int((inputs["input_ids"] == video_id).sum().item()) if "input_ids" in inputs else None,
        "video_block_count": int((inputs["input_ids"] == video_id).sum().item()) > 0 if "input_ids" in inputs else None,
        "second_per_grid_ts": inputs.get("second_per_grid_ts").tolist()
        if inputs.get("second_per_grid_ts") is not None else None,
    }
    if model is not None and grid is not None:
        mm = inputs.get("mm_token_type_ids")
        try:
            position_ids, deltas = model.model.get_rope_index(
                input_ids=inputs["input_ids"], image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=grid, attention_mask=inputs.get("attention_mask"),
                second_per_grid_ts=inputs.get("second_per_grid_ts"), mm_token_type_ids=mm)
            result["mrope_position_ids_shape"] = list(position_ids.shape)
            result["mrope_video_positions"] = position_ids[:, 0].tolist()
            result["mrope_position_deltas"] = deltas.tolist() if deltas is not None else None
            result["mrope_max_position"] = int(position_ids.max().item())
        except Exception as exc:
            result["mrope_audit_error"] = f"{type(exc).__name__}: {exc}"
            raise
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("manifests/fixed_1hz/samples.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("results/qwen25_fixed_1hz"))
    ap.add_argument("--model-path", default=Path(__file__).resolve().parents[2] / "model" / f"Qwen2.5-VL-7B-Instruct/{MODEL_REVISION}",
                    help="Local model directory; defaults to the pinned extracted checkpoint")
    ap.add_argument("--audit-only", action="store_true", help="CPU processor/input audit without model generation")
    ap.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resize-max-pixels", type=int, default=448 * 448)
    args = ap.parse_args()

    ev = _shared()
    from prepare import decode_manifest_frames
    import torch
    import transformers
    from transformers import AutoProcessor

    if "qwen2.5" not in args.model_path.lower() and MODEL_REVISION not in args.model_path:
        raise ValueError("Use the pinned Qwen2.5 checkpoint path, or pass the exact pinned revision in --model-path")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=False, local_files_only=True)
    model = None
    if not args.audit_only:
        from transformers import Qwen2_5_VLForConditionalGeneration
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use the idle-GPU scheduler to expose exactly one CUDA device")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa", trust_remote_code=False, local_files_only=True)
        model.eval()

    generation = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}
    config = {"model_path": str(args.model_path), "model_revision": MODEL_REVISION,
              "nominal_sample_fps": 1.0, "dtype": "bfloat16", "attention": "sdpa",
              "generation": generation, "transformers": transformers.__version__, "torch": torch.__version__,
              "resize_max_pixels": args.resize_max_pixels}
    status = "audit_only" if args.audit_only else args.stage
    done = 0
    for sample in ev.read_manifest(args.manifest):
        if sample.get("protocol") != "fixed_history_1hz":
            raise ValueError("Expected a manifest created with --fixed-1hz-history")
        pair_id = str(sample.get("pair_id") or f"ovo-{sample['sample_id']}")
        target = args.output_dir / f"{pair_id}.json"
        source_sha = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
        if target.exists():
            prior = json.loads(target.read_text(encoding="utf-8"))
            if prior.get("run_status") == status:
                if prior.get("sample_manifest_sha256") != source_sha or prior.get("config") != config:
                    raise RuntimeError(f"Cannot mix manifests or settings in {args.output_dir}: {pair_id}")
                continue
        rec = {**sample, "pair_id": pair_id, "sample_manifest_sha256": source_sha,
               "model": MODEL_ID, "model_revision": MODEL_REVISION, "config": config,
               "run_status": "incomplete", "conditions": {}}
        try:
            if len(sample["recent_frames"]) != 8 or len(sample["history_frames"]) != 32:
                raise ValueError("Expected 8 recent + 32 history frames")
            verify_fixed_history(sample, sample["history_frames"])
            prompt = ev.prompt_for(sample)
            recent = decode_manifest_frames(sample, "recent")
            history = decode_manifest_frames(sample, "history")
            payloads = {"A": (recent, sample["recent_frames"]),
                        "B": (history + recent, sample["history_frames"] + sample["recent_frames"])}
            inputs_by_label = {}
            for label, (frames, rows) in payloads.items():
                start = time.perf_counter()
                inputs, offsets = _video_payload(processor, prompt, frames, rows, sample, args.resize_max_pixels)
                inputs_by_label[label] = inputs
                audit = _summarize(inputs, frames, rows, offsets, processor, model)
                rec["conditions"][label] = {"condition": label, "processor_audit": audit,
                    "actual_input_frame_count": audit["actual_frames_from_grid"],
                    "actual_visual_token_count": audit["video_token_count"],
                    "preprocess_time_seconds": time.perf_counter() - start,
                    "recent_frame_hashes": ev.frame_hashes(frames[-8:]),
                    "raw_response": None, "parsed_letter": None, "official_score": None}
            a, b = [rec["conditions"][k]["processor_audit"] for k in ("A", "B")]
            checks = {
                "recent_raw_rgb_equals_history_suffix":
                    rec["conditions"]["A"]["recent_frame_hashes"] == rec["conditions"]["B"]["recent_frame_hashes"],
                "recent_manifest_times_equal": a["manifest_times_seconds"] == b["manifest_times_seconds"][-8:],
                "recent_floor_offsets_equal": a["floor_pts_offsets_seconds"] == b["floor_pts_offsets_seconds"][-8:],
                "recent_video_tensor_equals_history_suffix": a["recent_patch_suffix_sha256"] == b["recent_patch_suffix_sha256"],
                "input_counts_8_and_40": a["actual_frames_from_grid"] == 8 and b["actual_frames_from_grid"] == 40,
                "same_spatial_patch_grid": a["video_grid_thw"][0][1:] == b["video_grid_thw"][0][1:],
                "video_tokens_match_placeholders": all(c["video_token_count"] == c["video_token_id_count"] > 0 for c in (a,b)),
                "nominal_1hz_temporal_interval": all(c["second_per_grid_ts"] == [float(c["temporal_patch_size"])] for c in (a,b)),
            }
            if model is not None:
                checks["mrope_deltas_recorded"] = all(c.get("mrope_position_deltas") is not None for c in (a,b))
            rec["processor_audit_comparison"] = checks
            if not all(checks.values()):
                raise RuntimeError(f"Paired Qwen2.5 processor inputs differ: {checks}")
            for label, cond in rec["conditions"].items():
                if model is not None:
                    inputs = inputs_by_label[label].to(model.device)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**inputs, **generation)
                    torch.cuda.synchronize()
                    new = generated[:, inputs["input_ids"].shape[1]:]
                    response = processor.batch_decode(new, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)[0]
                    score = ev.official_score(response, sample["ground_truth"], sample["task"])
                    parsed = ev.parse_letter(response)
                    cond.update({"raw_response": response, "parsed_letter": parsed,
                                 "official_score": score, "correct": bool(score),
                                 "strict_parse_score": int(parsed == sample["ground_truth"]),
                                 "inference_time_seconds": time.perf_counter() - start,
                                 "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()})
                    del inputs, generated, new
                cond["run_status"] = status
            rec["run_status"] = status
        except Exception as exc:
            rec["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        ev.atomic_json(target, rec)
        print(f"{pair_id}: {rec['run_status']}", flush=True)
        done += 1
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
