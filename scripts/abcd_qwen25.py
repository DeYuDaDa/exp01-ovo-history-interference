"""Native-video Qwen2.5 adapter for the frozen Exp-01 A/B/C/D evaluator.

The frame arrays are passed directly as one VIDEO block. B and C share a
40-point scalar-FPS model timeline derived from B's actual endpoint span;
this is metadata for the model and does not claim uniform physical sampling.
"""
from __future__ import annotations

import math

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PROTOCOL = "Qwen2.5 native VIDEO; A/D fixed-v2 1Hz; B/C shared scalar FPS 39/(B actual endpoint span), clip-grid anchored; exact admitted frames, no processor resampling; fixed 448px square, BF16, SDPA, single CUDA device, greedy generation"


class Adapter:
    def __init__(self, model_path, audit_only):
        import torch
        import transformers
        from transformers import AutoProcessor

        self.torch = torch
        self.transformers = transformers
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=False, local_files_only=True)
        self.model = None
        if not audit_only:
            from transformers import Qwen2_5_VLForConditionalGeneration
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one CUDA device through the GPU scheduler")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
                attn_implementation="sdpa", trust_remote_code=False,
                local_files_only=True)
            self.model.eval()

    def prepare(self, prompt, frames, model_rows, sample, label):
        import numpy as np
        from transformers.video_utils import VideoMetadata

        if label not in ("A", "B", "C", "D"):
            raise ValueError(f"Unknown condition: {label}")
        if len(frames) != len(model_rows):
            raise ValueError("Frame arrays and timestamp rows must be one-to-one")
        if label in ("A", "D"):
            fps = 1.0
            # Match the fixed-v2 helper's nominal 1Hz, floor-PTS timeline.
            offsets = [max(0, math.floor(float(r["time_seconds"]) + 1e-9)) for r in model_rows]
        else:
            b_rows = sample["history_frames"] + sample["recent_frames"]
            span = float(b_rows[-1]["time_seconds"]) - float(b_rows[0]["time_seconds"])
            if not math.isfinite(span) or span <= 0 or len(model_rows) != 40:
                raise ValueError("B/C require the original 40-row B timeline with positive span")
            fps = 39.0 / span
            # One shared clip-relative grid for B and C; no assertion that
            # donor/target physical timestamps are uniformly spaced.
            offsets = list(range(40))
        if any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Native video frame indices must be monotonic")

        arr = np.stack([np.asarray(frame) for frame in frames])
        metadata = VideoMetadata(total_num_frames=len(frames), fps=float(fps),
                                 frames_indices=offsets,
                                 duration=float(sample["video_duration_seconds"]),
                                 height=int(arr.shape[1]), width=int(arr.shape[2]),
                                 video_backend="pyav")
        message = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text], videos=[arr], video_metadata=[metadata],
            do_sample_frames=False, return_tensors="pt",
            videos_kwargs={"size": {"shortest_edge": 56 * 56,
                                     "longest_edge": 448 * 448}})
        from evaluate_qwen25_fixed import _summarize
        summary = _summarize(inputs, frames, model_rows, offsets, self.processor)
        if summary["actual_frames_from_grid"] != len(frames):
            raise RuntimeError("Qwen2.5 temporal grid does not preserve admitted frames")
        if summary["video_token_count"] != summary["video_token_id_count"]:
            raise RuntimeError("Native video token placeholders disagree with visual grid")
        if summary["video_block_count"] is not True:
            raise RuntimeError("Processor did not produce a native video token block")
        grid = summary["video_grid_thw"]
        recent_sha = summary["recent_patch_suffix_sha256"]
        audit = {
            "recent_tensor_sha256": recent_sha,
            "recent_grid": grid[0][1:] if grid else None,
            "actual_input_frame_count": summary["actual_frames_from_grid"],
            "actual_visual_token_count": summary["video_token_count"],
            "native_time": {
                "fps": float(fps), "frame_indices": offsets,
                "actual_manifest_times_seconds": [r["time_seconds"] for r in model_rows],
                "second_per_grid_ts": summary["second_per_grid_ts"],
                "policy": "fixed-v2 nominal 1Hz floor PTS" if label in ("A", "D")
                         else "shared B-relative scalar-FPS grid; physical PTS retained separately",
            },
            "processor_audit": summary,
        }
        return inputs, audit

    def generate(self, payload, generation):
        inputs = payload.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **generation)
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(
            new_tokens, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0]
