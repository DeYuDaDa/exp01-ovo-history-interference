"""Paired InternVL3-8B evaluator using OpenGVLab's native video chat path.

Manifest must be produced with prepare.py --fixed-1hz-history. InternVL's
official video example assigns ordinal Frame labels and does not feed timestamps
to the model, so this adapter follows that protocol exactly.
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

MODEL_ID = "OpenGVLab/InternVL3-8B"
MODEL_REVISION = "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"
INPUT_SIZE = 448
MAX_TILES = 1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _common():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import atomic_json, official_score, parse_letter, prompt_for, read_manifest
    from prepare import decode_manifest_frames
    return atomic_json, official_score, parse_letter, prompt_for, read_manifest, decode_manifest_frames


def _transforms():
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    transform = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=MAX_TILES, image_size=INPUT_SIZE, use_thumbnail=False):
    """Pinned OpenGVLab README dynamic tiling implementation."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set((i, j) for n in range(min_num, max_num + 1)
                        for i in range(1, n + 1) for j in range(1, n + 1)
                        if min_num <= i * j <= max_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = ((i % (target_width // image_size)) * image_size,
               (i // (target_width // image_size)) * image_size,
               ((i % (target_width // image_size)) + 1) * image_size,
               ((i // (target_width // image_size)) + 1) * image_size)
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def preprocess_frames(frames):
    """Use official transform + dynamic_preprocess on each supplied RGB frame."""
    import numpy as np
    import torch
    from PIL import Image
    transform = _transforms()
    pixels, patch_counts, frame_records = [], [], []
    for frame in frames:
        rgb = np.asarray(frame)
        image = Image.fromarray(rgb).convert("RGB")
        tiles = dynamic_preprocess(image, image_size=INPUT_SIZE, use_thumbnail=True, max_num=MAX_TILES)
        pv = torch.stack([transform(tile) for tile in tiles])
        pixels.append(pv)
        patch_counts.append(int(pv.shape[0]))
        frame_records.append({
            "sha256_rgb": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
            "tile_count": int(pv.shape[0]),
            "tile_tensor_sha256": hashlib.sha256(pv.contiguous().numpy().tobytes()).hexdigest(),
        })
    return torch.cat(pixels, dim=0), patch_counts, frame_records


def official_split_model(config, world_size):
    """OpenGVLab multi-GPU layer placement from the pinned README example."""
    if world_size < 1:
        raise RuntimeError("InternVL inference requires at least one CUDA device")
    n = int(config.llm_config.num_hidden_layers)
    layers_per_gpu = math.ceil(n / (world_size - 0.5))
    counts = [layers_per_gpu] * world_size
    counts[0] = math.ceil(counts[0] * 0.5)
    # The official rule may over-allocate the last device; clamp to existing
    # layers while preserving its first/last-on-device-0 placement.
    mapping, layer = {}, 0
    for gpu, count in enumerate(counts):
        for _ in range(count):
            if layer < n:
                mapping[f"language_model.model.layers.{layer}"] = gpu
                layer += 1
    mapping.update({"vision_model": 0, "mlp1": 0,
                    "language_model.model.tok_embeddings": 0,
                    "language_model.model.embed_tokens": 0,
                    "language_model.output": 0,
                    "language_model.model.norm": 0,
                    "language_model.model.rotary_emb": 0,
                    "language_model.lm_head": 0,
                    f"language_model.model.layers.{n - 1}": 0})
    return mapping


def main():
    atomic_json, official_score, parse_letter, prompt_for, read_manifest, decode_manifest_frames = _common()
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("manifests/internvl3_fixed1hz/samples.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("results/internvl3"))
    ap.add_argument("--model-path", default=Path(__file__).resolve().parents[2] / "model" / f"InternVL3-8B/{MODEL_REVISION}")
    ap.add_argument("--audit-only", action="store_true", help="CPU preprocessing smoke; do not load model weights")
    ap.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    per_tile_tokens = int((INPUT_SIZE // config.vision_config.patch_size) ** 2 * config.downsample_ratio ** 2)
    if not args.audit_only:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use the idle-GPU scheduler to expose exactly one CUDA device")
        device_map = official_split_model(config, torch.cuda.device_count())
        model = AutoModel.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
                                          low_cpu_mem_usage=True, trust_remote_code=True,
                                          local_files_only=True, device_map=device_map).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True,
                                                  use_fast=False, local_files_only=True)
        if model.num_image_token != per_tile_tokens:
            raise RuntimeError("InternVL image-token count does not match the pinned vision configuration")
    else:
        model = tokenizer = None

    done = 0
    stage = "audit_only" if args.audit_only else args.stage
    generation = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}
    run_config = {"dtype": "bfloat16", "input_size": INPUT_SIZE, "max_tiles": MAX_TILES,
                  "temporal_input": "ordinal_frame_labels", "generation": generation,
                  "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    for sample in read_manifest(args.manifest):
        if sample.get("protocol") != "fixed_history_1hz":
            raise ValueError("InternVL requires samples prepared with --fixed-1hz-history")
        pair_id = str(sample.get("pair_id") or f"ovo-{sample['sample_id']}")
        target = args.output_dir / f"{pair_id}.json"
        source_sha = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
        if target.exists():
            prior = json.loads(target.read_text(encoding="utf-8"))
            if prior.get("run_status") == stage:
                if prior["sample_manifest_sha256"] != source_sha or prior["config"] != run_config:
                    raise RuntimeError(f"Incompatible existing run record {target}")
                continue
        record = {**sample, "pair_id": pair_id, "sample_manifest_sha256": source_sha, "model": MODEL_ID,
                  "model_revision": MODEL_REVISION, "gold": sample["ground_truth"], "eligible": True,
                  "processor_audit_device": "cpu", "config": run_config,
                  "run_status": "incomplete", "conditions": {}}
        try:
            prompt = prompt_for(sample)
            record["prompt"] = prompt
            recent_rows, history_rows = sample["recent_frames"], sample["history_frames"]
            if len(recent_rows) != 8 or len(history_rows) != 32:
                raise ValueError("Expected 8 recent and 32 historical frame records")
            time_order = [row["time_seconds"] for row in history_rows + recent_rows]
            cutoff = sample["query_timestamp"] - 8
            if (not time_order[31] < cutoff <= time_order[32] or time_order[-1] > sample["query_timestamp"]
                    or any(a >= b for a, b in zip(time_order, time_order[1:]))):
                raise ValueError("Manifest violates causal or chronological frame boundaries")
            recent = decode_manifest_frames(sample, stream="recent")
            history = decode_manifest_frames(sample, stream="history")
            streams = {"A": (recent, recent_rows), "B": (history + recent, history_rows + recent_rows)}
            pixels = {}
            for label, (frames, frame_rows) in streams.items():
                cond = {"condition": label, "name": "short" if label == "A" else "long",
                        "run_status": "pending", "eligible": True, "official_score": None,
                        "strict_parse_score": None, "official_correct": None,
                        "raw_response": None, "parsed_letter": None, "error": None}
                try:
                    cpu_pixels, patch_counts, frame_audit = preprocess_frames(frames)
                    pixels[label] = cpu_pixels
                    frame_labels = ''.join(f"Frame{i + 1}: <image>\n" for i in range(len(patch_counts)))
                    question = frame_labels + prompt
                    cond["model_question"] = question
                    cond["processor_audit"] = {
                        "frame_count": len(frame_rows), "frame_metadata": [dict(x) for x in frame_rows],
                        "raw_rgb_frames": frame_audit,
                        "tile_counts_per_frame": patch_counts,
                        "total_tiles": int(sum(patch_counts)),
                        "visual_tokens_per_tile": per_tile_tokens,
                        "total_visual_tokens": int(sum(patch_counts) * per_tile_tokens),
                        "pixel_tensor_shape": list(cpu_pixels.shape),
                        "pixel_tensor_dtype_cpu": str(cpu_pixels.dtype),
                        "recent_tiles_sha256": [x["tile_tensor_sha256"] for x in frame_audit[-8:]],
                    }
                    cond["actual_input_frame_count"] = len(frame_rows)
                    cond["actual_visual_token_count"] = int(sum(patch_counts) * per_tile_tokens)
                except Exception as e:
                    cond["error"] = {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}
                    cond["run_status"] = "incomplete"
                record["conditions"][label] = cond
            a = record["conditions"].get("A", {}).get("processor_audit", {})
            b = record["conditions"].get("B", {}).get("processor_audit", {})
            record["processor_audit_comparison"] = {
                "A_recent_rgb_equals_B_recent_rgb_suffix": bool(a and b) and
                    a["raw_rgb_frames"] == b["raw_rgb_frames"][-8:],
                "A_recent_tile_tensors_equal_B_recent_tile_suffix": bool(a and b) and
                    a["recent_tiles_sha256"] == b["recent_tiles_sha256"],
                "A_recent_pts_equals_B_recent_pts_suffix": bool(a and b) and
                    a["frame_metadata"] == b["frame_metadata"][-8:],
                "tile_counts_equal": bool(a and b) and
                    a["tile_counts_per_frame"] == b["tile_counts_per_frame"][-8:],
                "input_counts_8_and_40": a.get("frame_count") == 8 and b.get("frame_count") == 40,
            }
            if not all(record["processor_audit_comparison"].values()):
                raise RuntimeError("InternVL3 paired input audit failed")
            for label, cond in record["conditions"].items():
                if model is not None:
                    pixel_values = pixels.pop(label).to(device="cuda:0", dtype=torch.bfloat16)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        response = model.chat(
                            tokenizer, pixel_values, cond["model_question"], dict(generation),
                            num_patches_list=cond["processor_audit"]["tile_counts_per_frame"],
                            history=None, return_history=False)
                    torch.cuda.synchronize()
                    gold = sample["ground_truth"]
                    parsed = parse_letter(response)
                    score = official_score(response, gold, sample["task"])
                    cond.update({"raw_response": response, "parsed_letter": parsed,
                                 "official_score": score, "correct": bool(score),
                                 "strict_parse_score": int(parsed == gold),
                                 "inference_time_seconds": time.perf_counter() - start,
                                 "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()})
                    del pixel_values
                cond["run_status"] = stage
            record["run_status"] = stage
        except Exception as e:
            record["error"] = {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}
        atomic_json(target, record)
        if record["run_status"] == "incomplete":
            with (args.output_dir / "errors.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"pair_id": pair_id, "error": record.get("error"),
                                    "conditions": {k: c.get("error") for k, c in record["conditions"].items()}}, ensure_ascii=False) + "\n")
        print(f"{pair_id}: {record['run_status']}", flush=True)
        done += 1
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
