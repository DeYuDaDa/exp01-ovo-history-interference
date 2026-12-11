"""Run the matched fixed-interval model comparisons or just Qwen2.5-VL."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import time

from evaluate import atomic_json, read_manifest
from pipeline import ROOT, REMOTE_PARENT, VIDEO_ROOT, complete, run
from prepare import TASKS, _atomic_jsonl
from repair_fixed_boundary import v2_inputs


FIXED = ROOT / "manifests" / "fixed_1hz"
SECONDARY_STATUS = ROOT / "logs" / "secondary_status.json"
QWEN25 = ("qwen25-fixed1hz", "evaluate_qwen25_fixed.py", "Qwen/Qwen2.5-VL-7B-Instruct", "qwen25_hf_api.json")


def status(state, **details):
    payload = {"stage": state, "utc": time.strftime("%FT%TZ", time.gmtime()), **details}
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    atomic_json(SECONDARY_STATUS, payload)


def prepare_fixed():
    manifest = FIXED / "samples.jsonl"
    if not manifest.is_file():
        run("prepare.py", "--video-root", VIDEO_ROOT, "--out-dir", FIXED,
            "--fixed-1hz-history", "--smoke-per-task", "0")
    smoke = FIXED / "smoke.jsonl"
    if not smoke.is_file():
        counts, subset = Counter(), []
        for sample in read_manifest(manifest):
            task = sample["task"]
            if counts[task] < 5:
                subset.append(sample)
                counts[task] += 1
        if any(counts[task] != 5 for task in TASKS):
            raise RuntimeError(f"Insufficient fixed-interval smoke coverage: {counts}")
        _atomic_jsonl(smoke, subset)
    return manifest, smoke


def evaluate_model(label, script, model_id, manifest, smoke, *args):
    statuses = (("audit_only", smoke, ROOT / "logs" / (label + "-audit")),
                ("smoke", smoke, ROOT / "results" / "raw" / (label + "-smoke")),
                ("formal", manifest, ROOT / "results" / "raw" / (label + "-formal")))
    for stage, source, destination in statuses:
        status(stage, model=model_id)
        if not complete(source, destination, stage):
            run(script, "--manifest", source, "--output-dir", destination, *args,
                "--audit-only" if stage == "audit_only" else "--stage",
                *([] if stage == "audit_only" else [stage]), gpu=stage != "audit_only")
        if not complete(source, destination, stage):
            raise RuntimeError(f"Incomplete {model_id} {stage} records in {destination}")
        if stage == "formal":
            run("summarize.py", destination, "--admission", FIXED / "admission.jsonl", "--model", model_id,
                "--out", ROOT / "results" / "summary" / label, "--figures", ROOT / "figures" / label)


def download_model(model_id, meta):
    run("fetch.py", ROOT / "configs" / meta, REMOTE_PARENT / "model" / model_id.split("/")[-1],
        "--range-mib", "128", "--file-workers", "4", "--workers", "2")


def main(qwen25_only=False, fixed_v2=False):
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        HF_HOME=str(ROOT / ".cache" / "huggingface"), XDG_CACHE_HOME=str(ROOT / ".cache"),
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
    )
    if qwen25_only:
        label, script, model_id, meta = QWEN25
        if fixed_v2:
            status("verifying_repaired_frozen_manifest", model=model_id)
            if v2_inputs(FIXED)["kind"] != "qwen25_fixed":
                raise ValueError("Expected the repaired Qwen2.5 fixed 1 Hz manifest")
            label += "-v2"
        status("fetching_model_and_preparing_manifest", model=model_id)
        with ThreadPoolExecutor(max_workers=1) as pool:
            download = pool.submit(download_model, model_id, meta)
            manifest, smoke = prepare_fixed()
            download.result()
        evaluate_model(label, script, model_id, manifest, smoke)
        status("qwen25_complete", model=model_id)
        return

    primary = ROOT / "manifests" / "qwen3vl-formal" / "samples.jsonl"
    primary_output = ROOT / "results" / "raw" / "qwen3vl-formal"
    primary_summary = ROOT / "results" / "summary" / "qwen3vl-formal" / "summary.csv"
    primary_done = ROOT / "logs" / "primary_completion.json"
    while not (primary_done.is_file() and primary_summary.is_file() and primary.is_file()
               and complete(primary, primary_output, "formal")):
        status("waiting_for_primary")
        time.sleep(60)
    manifest, smoke = prepare_fixed()
    jobs = [
        QWEN25,
        ("internvl3-fixed1hz", "evaluate_internvl.py", "OpenGVLab/InternVL3-8B", "internvl3_hf_api.json"),
    ]
    errors = {}
    successful = []
    for label, script, model_id, meta in jobs:
        try:
            status("fetching_secondary_model", model=model_id)
            download_model(model_id, meta)
            evaluate_model(label, script, model_id, manifest, smoke)
            successful.append(model_id)
        except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
            errors[model_id] = str(error)
            status("secondary_model_error", model=model_id, error=str(error))
    if successful:
        evaluate_model("qwen3vl-fixed1hz", "evaluate.py", "Qwen/Qwen3-VL-8B-Instruct", manifest, smoke,
                       "--protocol", "fixed_history_1hz")
        successful.append("Qwen/Qwen3-VL-8B-Instruct")
    status("secondary_queue_finished", successful=successful, errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen25-only", action="store_true", help="Run the fixed 1 Hz Qwen2.5 evaluation immediately")
    parser.add_argument("--fixed-v2", action="store_true", help="Use the exact-boundary repaired fixed 1 Hz cohort")
    args = parser.parse_args()
    if args.fixed_v2 and not args.qwen25_only:
        parser.error("The v2 resume applies to the standalone Qwen2.5 queue")
    lock_name = "qwen25-fixed1hz.lock" if args.qwen25_only else "secondary.lock"
    if args.qwen25_only:
        if args.fixed_v2:
            FIXED = ROOT / "manifests" / "fixed_1hz_v2"
        SECONDARY_STATUS = ROOT / "logs" / ("qwen25-fixed1hz-v2-status.json" if args.fixed_v2 else "qwen25-fixed1hz-status.json")
    try:
        with (ROOT / "logs" / lock_name).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main(args.qwen25_only, args.fixed_v2)
    except Exception as error:
        status("qwen25_failed" if args.qwen25_only else "secondary_queue_failed", error=str(error))
        raise
