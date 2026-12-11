"""InternVL3 adapter for the shared A/B/C/D paired evaluator.

Uses the local official-path implementation in evaluate_internvl.py: RGB
conversion, dynamic_preprocess, ordinal FrameN labels, and model.chat.
InternVL receives no wall-clock timestamps in its prompt.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

MODEL_ID = "OpenGVLab/InternVL3-8B"
MODEL_REVISION = "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"
TRANSFORMERS_VERSION = "4.51.3"
PROTOCOL = "InternVL3-8B pinned official native video path; per-frame 448px dynamic_preprocess(max_num=1,use_thumbnail=True); ordinal FrameN labels only; prompt is standard OVO question/options; greedy BF16 model.chat; Qwen2 decoder uses PyTorch SDPA; no injected timestamps"


def _implementation():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import evaluate_internvl as official
    return official


def _rgb(frame):
    """Normalize supplied PIL or array frame to RGB uint8 ndarray."""
    import numpy as np
    if hasattr(frame, "convert"):
        frame = frame.convert("RGB")
        arr = np.asarray(frame)
    else:
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3:
            raise ValueError(f"Expected HxWxC frame, got {arr.shape}")
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] != 3:
            raise ValueError(f"Expected RGB frame, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def load_weights(model_path, device):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"InternVL requires the isolated Transformers {TRANSFORMERS_VERSION} runtime")
    model, loading = AutoModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
        local_files_only=True, device_map={"": device}, output_loading_info=True,
    )
    problems = {k: loading[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if loading.get(k)}
    if problems:
        raise RuntimeError(f"InternVL checkpoint did not load exactly: {problems}")
    language = model.language_model
    # The pinned wrapper constructs its decoder in eager mode when external
    # FlashAttention is absent. Qwen2 in Transformers 4.51 dispatches attention
    # and builds causal masks from the shared config at forward time.
    if language.config.model_type != "qwen2" or not language._supports_sdpa:
        raise RuntimeError("The pinned InternVL language decoder does not support SDPA")
    language._check_and_enable_sdpa(language.config)
    if (language.config._attn_implementation != "sdpa" or language.model.config is not language.config
            or any(layer.self_attn.config is not language.config for layer in language.model.layers)):
        raise RuntimeError("The InternVL language decoder did not adopt the shared SDPA configuration")
    print("InternVL Qwen2 language decoder attention: sdpa", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False, local_files_only=True)
    return model.eval(), tokenizer


class Adapter:
    def __init__(self, model_path, audit_only=False):
        self.model_path = str(model_path)
        self.audit_only = bool(audit_only)
        self.model = self.tokenizer = None
        raw = json.loads((Path(self.model_path) / "config.json").read_text(encoding="utf-8"))
        self.per_tile_tokens = int((448 // raw["vision_config"]["patch_size"]) ** 2 * raw["downsample_ratio"] ** 2)
        if self.per_tile_tokens <= 0:
            raise RuntimeError("InternVL checkpoint has invalid configured visual tokens")
        if self.audit_only:
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("InternVL inference requires CUDA")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one scheduled CUDA device to the InternVL worker")
        self.model, self.tokenizer = load_weights(self.model_path, "cuda:0")
        if int(self.model.num_image_token) != self.per_tile_tokens:
            raise RuntimeError("InternVL image token count differs from pinned vision configuration")

    def prepare(self, prompt, frames, model_rows, sample, label):
        """Return (payload, JSON-safe audit); no model inference is performed."""
        import numpy as np
        import torch
        official = _implementation()
        if len(frames) != len(model_rows):
            raise ValueError(f"frame/row count mismatch: {len(frames)} != {len(model_rows)}")
        if not frames:
            raise ValueError("At least one frame is required")
        rgb_frames = [_rgb(f) for f in frames]
        # The official helper accepts arrays and hashes raw decoded RGB bytes.
        pv, tile_counts, frame_records = official.preprocess_frames(rgb_frames)
        question = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(tile_counts))) + str(prompt)
        per_tile_tokens = self.per_tile_tokens
        recent_n = min(8, len(tile_counts))
        recent_hashes = [x["tile_tensor_sha256"] for x in frame_records[-recent_n:]]
        recent_counts = tile_counts[-recent_n:]
        recent_grids = [[1, 1] for _ in recent_counts]  # MAX_TILES=1; thumbnail is also one tile.
        audit = {
            "recent_tensor_sha256": recent_hashes,
            "recent_grid": recent_grids,
            "actual_input_frame_count": len(rgb_frames),
            "actual_visual_token_count": int(sum(tile_counts) * per_tile_tokens),
            "native_time": {
                "representation": "ordinal_frame_position",
                "labels": [f"Frame{i + 1}" for i in range(len(rgb_frames))],
                "timestamp_injected": False,
                "source_model_rows_retained_for_provenance": [dict(r) for r in model_rows],
            },
            "condition": str(label),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tile_counts_per_frame": [int(x) for x in tile_counts],
            "total_tiles": int(sum(tile_counts)),
            "visual_tokens_per_tile": per_tile_tokens,
            "pixel_tensor_shape": [int(x) for x in pv.shape],
            "pixel_tensor_dtype_cpu": str(pv.dtype),
            "frame_rgb_sha256": [x["sha256_rgb"] for x in frame_records],
            "frame_dimensions": [[x["width"], x["height"]] for x in frame_records],
            "frame_tile_tensor_sha256": [x["tile_tensor_sha256"] for x in frame_records],
            "recent_tensor_bundle_sha256": hashlib.sha256("".join(recent_hashes).encode()).hexdigest(),
            "query_timestamp_provenance": sample.get("query_timestamp"),
        }
        return {"pixel_values_cpu": pv, "question": question,
                "tile_counts": [int(x) for x in tile_counts]}, audit

    def generate(self, payload, generation):
        if self.audit_only:
            raise RuntimeError("generate called on audit_only adapter")
        import torch
        if self.model is None:
            raise RuntimeError("InternVL model was not loaded")
        pixels = payload["pixel_values_cpu"].to(device="cuda:0", dtype=torch.bfloat16)
        gen = dict(generation or {})
        gen.setdefault("do_sample", False)
        gen.setdefault("num_beams", 1)
        gen.setdefault("max_new_tokens", 16)
        with torch.inference_mode():
            answer = self.model.chat(
                self.tokenizer, pixels, payload["question"], gen,
                num_patches_list=payload["tile_counts"], history=None, return_history=False,
            )
        return answer
