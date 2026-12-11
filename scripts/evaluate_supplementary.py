"""Evaluate frozen Qwen3-VL Exp-01 C/D manifests, reusing immutable A/B.

This evaluator runs only C and D.  It imports the canonical Qwen3 preprocessing,
prompt, decoding, scoring and atomic-write helpers from evaluate.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate as canonical
from fixed_time import verify_fixed_history


def read_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_ab(path: Path):
    rows = {}
    for p in path.glob("ovo-*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("run_status") != "formal":
            continue
        rows[str(rec.get("pair_id") or f"ovo-{rec['sample_id']}")] = rec
    if not rows:
        raise RuntimeError(f"No completed A/B records found at {path}")
    return rows


def ref_ab(rec, ab_dir):
    """Compact, fingerprinted reference only; never mutates or copies A/B files."""
    conds = {}
    for k in ("A", "B"):
        c = rec.get("conditions", {}).get(k)
        if not c or c.get("run_status") != "formal":
            raise RuntimeError(f"A/B record {rec.get('pair_id')} lacks completed {k}")
        conds[k] = {name: c.get(name) for name in
                    ("raw_response", "parsed_letter", "official_score", "correct", "strict_parse_score")}
    source_path = ab_dir / f"{rec['pair_id']}.json"
    return {"path": str(source_path.resolve()),
            "file_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "manifest_sha256": rec.get("sample_manifest_sha256"), "conditions": conds}


def paired_checks(c, d):
    return {
        "both_have_40_frames": c["actual_frames_from_grid"] == d["actual_frames_from_grid"] == 40,
        "recent_rgb_hashes_equal": c["raw_rgb_frames"][-8:] == d["raw_rgb_frames"][-8:],
        "recent_timestamps_equal": c["timestamps_seconds"][-8:] == d["timestamps_seconds"][-8:],
        "recent_patch_suffix_equal": c["recent_patch_suffix_sha256"] == d["recent_patch_suffix_sha256"],
        "recent_patch_timestamps_equal": c["metadata"]["native_patch_timestamps_seconds"][-4:]
        == d["metadata"]["native_patch_timestamps_seconds"][-4:],
        "c_donor_visual_token_count_equal": c["video_token_count"] == d["video_token_count"],
    }


def reference_checks(label, audit, ab_record):
    b = ab_record["conditions"]["B"]["processor_audit"]
    key = label.lower()
    checks = {f"{key}_has_40_frames": audit["actual_frames_from_grid"] == 40,
              f"{key}_visual_token_count_matches_placeholders": audit["video_token_count"] == audit["video_token_id_count"] > 0,
              f"{key}_visual_token_count_equal_b": audit["video_token_count"] == b["video_token_count"],
              f"{key}_grid_equal_b": audit["video_grid_thw"] == b["video_grid_thw"]}
    if label == "C":
        checks.update(c_model_timestamps_equal_b=audit["timestamps_seconds"] == b["timestamps_seconds"],
                      c_native_patch_timestamps_equal_b=audit["metadata"]["native_patch_timestamps_seconds"]
                      == b["metadata"]["native_patch_timestamps_seconds"],
                      c_input_sequence_length_equal_b=audit["input_sequence_length"] == b["input_sequence_length"])
    for original in ("A", "B"):
        old = ab_record["conditions"][original]["processor_audit"]
        checks[f"{key}_recent_matches_{original.lower()}"] = (
            old["raw_rgb_frames"][-8:] == audit["raw_rgb_frames"][-8:]
            and old["timestamps_seconds"][-8:] == audit["timestamps_seconds"][-8:]
            and old["recent_patch_suffix_sha256"] == audit["recent_patch_suffix_sha256"]
            and old["metadata"]["native_patch_timestamps_seconds"][-4:]
            == audit["metadata"]["native_patch_timestamps_seconds"][-4:])
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=EXP / "manifests/qwen3vl-cd-v1/samples.jsonl")
    ap.add_argument("--base-manifest", type=Path, default=EXP / "manifests/qwen3vl-formal/samples.jsonl")
    ap.add_argument("--ab-dir", type=Path, default=EXP / "results/raw/qwen3vl-formal")
    ap.add_argument("--output-dir", type=Path, default=EXP / "results/raw/qwen3vl-cd-v1")
    ap.add_argument("--model-path", default=Path(__file__).resolve().parents[2] / "model" / f"Qwen3-VL-8B-Instruct/{canonical.MODEL_REVISION}")
    ap.add_argument("--audit-only", action="store_true", help="CPU preprocessing and audit without inference")
    ap.add_argument("--resize-side", type=int, default=448)
    ap.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    ap.add_argument("--condition", choices=("C", "D"), help="Run one GPU condition in its own output directory")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    labels = (args.condition,) if args.condition else ("C", "D")

    ab = load_ab(args.ab_dir)
    rows = read_rows(args.manifest)
    base_rows = {str(x.get("pair_id") or f"ovo-{x['sample_id']}"): x for x in read_rows(args.base_manifest)}
    import torch
    from transformers import AutoProcessor
    from prepare import decode_manifest_frames

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=False, local_files_only=True)
    model = None
    if not args.audit_only:
        from transformers import Qwen3VLForConditionalGeneration
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA device through the GPU scheduler")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa", trust_remote_code=False, local_files_only=True)
        model.eval()

    run_status = "audit_only" if args.audit_only else args.stage
    generation = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}
    config = {"resize_budget_side": args.resize_side, "dtype": "bfloat16", "attention": "sdpa",
              "generation": generation, "transformers": __import__("transformers").__version__,
              "torch": torch.__version__, "model_revision": canonical.MODEL_REVISION}
    count = 0
    failures = []
    for sample in rows:
        pair_id = str(sample.get("pair_id") or f"ovo-{sample['sample_id']}")
        if pair_id not in ab:
            raise RuntimeError(f"No completed canonical A/B record for {pair_id}")
        if pair_id not in base_rows:
            raise RuntimeError(f"No canonical base-manifest row for {pair_id}")
        if sample.get("protocol") != "uniform_history" or len(sample.get("recent_frames", [])) != 8:
            raise RuntimeError(f"Frozen C/D row has unexpected base protocol/recent stream: {pair_id}")
        ab_rec = ab[pair_id]
        base = base_rows[pair_id]
        base_sha = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        if (ab_rec.get("sample_id") != sample.get("sample_id")
                or ab_rec.get("ground_truth") != sample.get("ground_truth")
                or base_sha != ab_rec.get("sample_manifest_sha256")
                or ab_rec.get("model_revision") != canonical.MODEL_REVISION
                or any(sample.get(k) != v for k, v in base.items())):
            raise RuntimeError(f"Frozen C/D row does not match its canonical A/B row: {pair_id}")
        target = args.output_dir / f"{pair_id}.json"
        manifest_sha = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if target.exists():
            old = json.loads(target.read_text(encoding="utf-8"))
            if old.get("run_status") == run_status:
                if (old.get("sample_manifest_sha256") != manifest_sha or old.get("config") != config
                        or set(old.get("conditions", {})) != set(labels)):
                    raise RuntimeError(f"Cannot mix manifest/config settings in {args.output_dir}: {pair_id}")
                continue

        rec = {"pair_id": pair_id, "sample_id": sample["sample_id"], "task": sample["task"],
               "video_id": sample["video_id"], "gold": sample["ground_truth"],
               "sample_manifest_sha256": manifest_sha, "model": canonical.MODEL_ID,
               "model_revision": canonical.MODEL_REVISION, "config": config,
               "stage": args.stage, "audit_only": args.audit_only,
               "run_status": "incomplete", "ab_reference": ref_ab(ab_rec, args.ab_dir), "conditions": {},
               "eligibility": {"C": {"eligible": bool(sample.get("c_eligible")), "exclusion": sample.get("c_exclusion")},
                               "D": {"eligible": bool(sample.get("d_eligible")), "exclusion": sample.get("d_exclusion")}}}
        if not (sample.get("c_eligible") and sample.get("d_eligible")):
            rec["run_status"] = "ineligible"
            canonical.atomic_json(target, rec)
            print(f"{pair_id}: ineligible", flush=True)
            count += 1
            if args.limit and count >= args.limit:
                break
            continue
        try:
            recent_rows = sample["recent_frames"]
            if len(sample.get("c_history_frames", [])) != 32 or len(sample.get("d_history_frames", [])) != 32:
                raise RuntimeError("C and D must each supply 32 frozen history frames")
            d_rows = sample["d_history_frames"]
            verify_fixed_history(sample, d_rows)
            prompt = canonical.prompt_for(sample)
            if ab_rec.get("prompt") != prompt:
                raise RuntimeError(f"Supplementary prompt differs from canonical A/B prompt: {pair_id}")
            if any(ab_rec.get("config", {}).get(k) != config[k]
                   for k in ("resize_budget_side", "dtype", "attention", "generation", "transformers", "torch")):
                raise RuntimeError(f"Supplementary model/preprocess configuration differs from canonical A/B: {pair_id}")
            old_checks = ab_rec.get("processor_audit_comparison")
            if not old_checks or not all(old_checks.values()):
                raise RuntimeError(f"A/B processor audit was incomplete: {pair_id}")
            recent = decode_manifest_frames(sample, "recent")
            c_meta = sample["history_frames"]
            d_meta = sample["d_history_frames"]
            batched, audits = {}, {}
            rec["processor_audit_comparison"] = {}
            for label in labels:
                if label == "C":
                    donor = sample["donor"]
                    donor_rows = sample["c_history_frames"]
                    if donor["video_id"] == sample["video_id"] or len({row["pts"] for row in donor_rows}) != 32:
                        raise RuntimeError(f"C donor source or frame uniqueness check failed: {pair_id}")
                    if [r.get("model_time_seconds") for r in donor_rows] != [r["time_seconds"] for r in c_meta]:
                        raise RuntimeError("C frozen model timestamps differ from canonical B timestamps")
                    media = {**sample, "video_path": donor["video_path"], "history_frames": donor_rows}
                    metadata_rows = c_meta + recent_rows
                    provenance = {"decoder": "donor", "donor_video_id": donor["video_id"],
                                  "donor_timestamps_seconds": [r["time_seconds"] for r in donor_rows],
                                  "model_timeline_seconds": [r["time_seconds"] for r in c_meta]}
                else:
                    media = {**sample, "history_frames": d_rows}
                    metadata_rows = d_meta + recent_rows
                    provenance = {"decoder": "target", "history_timestamps_seconds": [r["time_seconds"] for r in d_meta]}
                frames = decode_manifest_frames(media, "history") + recent
                inputs, timestamps, metadata = canonical.build_inputs(
                    processor, prompt, frames, metadata_rows, args.resize_side, sample)
                audit = canonical.summarize_inputs(inputs, frames, timestamps, metadata, processor)
                cond = {"condition": label, "run_status": "pending", "processor_audit": audit,
                        "actual_input_frame_count": audit["actual_frames_from_grid"],
                        "actual_visual_token_count": audit["video_token_count"],
                        "provenance": provenance, "raw_response": None, "parsed_letter": None,
                        "official_score": None, "error": None}
                rec["conditions"][label] = cond
                batched[label] = inputs
                audits[label] = audit
                rec["processor_audit_comparison"].update(reference_checks(label, audit, ab_rec))
            if len(labels) == 2:
                rec["processor_audit_comparison"].update(paired_checks(audits["C"], audits["D"]))
            if not all(rec["processor_audit_comparison"].values()):
                failed = [key for key, value in rec["processor_audit_comparison"].items() if not value]
                raise RuntimeError(f"C/D processor audit invariant failed for {pair_id}: {failed}")
            for label, cond in rec["conditions"].items():
                if model is not None:
                    inputs = batched.pop(label).to(model.device)
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**inputs, **generation)
                    torch.cuda.synchronize(); elapsed = time.perf_counter() - start
                    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                    response = processor.batch_decode(new_tokens, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)[0]
                    parsed = canonical.parse_letter(response)
                    score = canonical.official_score(response, sample["ground_truth"], sample["task"])
                    cond.update({"raw_response": response, "parsed_letter": parsed,
                                 "official_score": score, "correct": bool(score),
                                 "strict_parse_score": int(parsed == sample["ground_truth"]),
                                 "inference_time_seconds": elapsed,
                                 "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()})
                    del inputs, generated, new_tokens
                cond["run_status"] = run_status
            rec["run_status"] = run_status
        except Exception as exc:
            rec["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        canonical.atomic_json(target, rec)
        if rec["run_status"] == "incomplete":
            failures.append(pair_id)
            with (args.output_dir / "errors.jsonl").open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"pair_id": pair_id, "error": rec.get("error")}, ensure_ascii=False) + "\n")
        count += 1
        print(f"{pair_id}: {rec['run_status']}", flush=True)
        if args.limit and count >= args.limit:
            break
    if failures:
        raise RuntimeError(f"{len(failures)} supplementary question(s) failed; inspect {args.output_dir / 'errors.jsonl'}: {failures[:10]}")


if __name__ == "__main__":
    main()
