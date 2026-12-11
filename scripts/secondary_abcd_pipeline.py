"""Queue the complete four-condition supplemental experiments independently."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time

from evaluate import atomic_json, read_manifest
from evaluate_abcd import MODELS
from pipeline import ROOT, SCRIPT, LOCKS, run
from prepare import _atomic_jsonl
from repair_fixed_boundary import v2_inputs


LOGS = ROOT / "logs"
FROZEN = ROOT / "manifests" / "qwen3vl-cd-v2"
AB = ROOT / "results" / "raw" / "qwen3vl-formal"
META = {"qwen25": "qwen25_hf_api.json", "internvl3": "internvl3_hf_api.json"}
DESCRIPTIONS = {
    "qwen25": "四组都由 Qwen2.5-VL 独立推理。A/D 的模型时间网格名义为 1 Hz。B/C 共享以 B 实际首尾跨度拟合的单一 FPS，模型只接收等距时间网格。真实非均匀帧间隔另存，因此近期帧的原生时间位置在 A/D 与 B/C 之间可能不同。",
    "internvl3": "四组都由 InternVL3 独立推理。模型使用官方逐帧序号接口，真实 PTS 和 C 的 donor 时间另存。四组近期图像和切片相同，历史增加会改变近期帧的序号。",
}


def status(label, stage, **fields):
    record = {"stage": stage, "updated_at_utc": time.strftime("%FT%TZ", time.gmtime()), **fields}
    print(json.dumps(record, ensure_ascii=False), flush=True)
    atomic_json(LOGS / f"{label}-status.json", record)


def completed(manifest, output, stage):
    rows = list(read_manifest(manifest))
    if not rows:
        raise RuntimeError(f"Empty expected manifest {manifest}")
    for sample in rows:
        path = output / f'{sample["pair_id"]}.json'
        if not path.is_file():
            return False
        result = json.loads(path.read_text(encoding="utf-8"))
        audit = result.get("processor_audit_comparison")
        digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if (result.get("run_status") != stage or result.get("sample_manifest_sha256") != digest
                or not audit or not all(audit.values()) or set(result.get("conditions", {})) != set("ABCD")):
            return False
    return True


def evaluator_args(model, model_path, manifest, out, stage):
    return ["--model", model, "--model-path", str(model_path), "--manifest", str(manifest),
            "--ab-dir", str(AB), "--output-dir", str(out), "--stage", stage]


def audit_cpu(model, model_path, manifest, out):
    if completed(manifest, out, "audit_only"):
        return
    by_video = defaultdict(list)
    for row in read_manifest(manifest):
        by_video[row["video_id"]].append(row)
    shard_count = min(4, len(by_video))
    subsets = [[] for _ in range(shard_count)]
    for rows in sorted(by_video.values(), key=len, reverse=True):
        min(subsets, key=len).extend(rows)
    with ThreadPoolExecutor(max_workers=shard_count) as pool:
        futures = []
        for i, rows in enumerate(subsets):
            shard = out / f"worker-{i}.jsonl"
            _atomic_jsonl(shard, rows)
            args = evaluator_args(model, model_path, shard, out, "audit_only")
            futures.append(pool.submit(run, "evaluate_abcd.py", *args))
        for future in futures:
            future.result()
    if not completed(manifest, out, "audit_only"):
        raise RuntimeError(f"Incomplete CPU audit {out}")


def ensure_weights(model, model_dir, label):
    if model == "internvl3":
        while subprocess.run(["tmux", "has-session", "-t", "=exp01-internvl3-fetch"],
                             capture_output=True).returncode == 0:
            time.sleep(15)
    for attempt in range(1, 4):
        status(label, "verifying_or_resuming_weights", attempt=attempt)
        try:
            run("fetch.py", ROOT / "configs" / META[model], model_dir, "--range-mib", "128", "--file-workers", "4", "--workers", "2")
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            time.sleep(30)
        else:
            return


def gpu_stage(model, model_path, manifest, out, stage, budget, gpu_uuids=(), workers=1):
    if completed(manifest, out, stage):
        return
    env = dict(os.environ)
    if model == "internvl3":
        runtime = ROOT / ".deps" / "internvl3-tf451"
        if not (runtime / "transformers" / "__init__.py").is_file():
            raise RuntimeError(f"Missing isolated InternVL runtime: {runtime}")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(runtime), env.get("PYTHONPATH"))))
        env["HF_HOME"] = str(ROOT / ".cache" / "huggingface-internvl3-tf451")
    def command(source):
        select = [arg for uuid in gpu_uuids for arg in ("--gpu-uuid", uuid)]
        return [sys.executable, "-B", "-u", str(SCRIPT / "gpu_wait.py"), "--lock-dir", str(LOCKS),
                "--job-budget-mib", str(budget), *select, "--", sys.executable, "-B", "-u", str(SCRIPT / "evaluate_abcd.py"),
                *evaluator_args(model, model_path, source, out, stage)]

    if workers == 1:
        subprocess.run(command(manifest), cwd=ROOT, env=env, check=True)
    else:
        rows = list(read_manifest(manifest))
        shard_dir = LOGS / f"{model}-abcd-v2-gpu-shards" / stage

        def run_shard(i, source):
            log = LOGS / f"{model}-abcd-v2-{stage}-worker-{i}.log"
            with log.open("a", encoding="utf-8") as logfile:
                subprocess.run(command(source), cwd=ROOT, env=env, stdout=logfile, stderr=subprocess.STDOUT, check=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for i in range(min(workers, len(rows))):
                source = shard_dir / f"worker-{i}.jsonl"
                _atomic_jsonl(source, rows[i::workers])
                if not completed(source, out, stage):
                    futures.append(pool.submit(run_shard, i, source))
            for future in futures:
                future.result()
    if not completed(manifest, out, stage):
        raise RuntimeError(f"Incomplete audited {stage} results in {out}")


def main(model, label, gpu_uuids=(), gpu_workers=1):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      HF_HOME=str(ROOT / ".cache" / "huggingface"), XDG_CACHE_HOME=str(ROOT / ".cache"),
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    spec = v2_inputs(FROZEN)
    adapter = importlib.import_module(MODELS[model])
    model_dir = ROOT.parent / "model" / adapter.MODEL_ID.split("/")[-1]
    model_path = model_dir / adapter.MODEL_REVISION
    smoke, formal = FROZEN / "smoke.jsonl", FROZEN / "formal_common.jsonl"
    counts = {"model": adapter.MODEL_ID, "smoke_pairs": spec["coverage"]["smoke_rows"],
              "common_pairs": spec["coverage"]["common_rows"], "gpu_workers": gpu_workers,
              "allowed_gpu_uuids": list(gpu_uuids)}
    status(label, "cpu_audit", **counts)
    audit_cpu(model, model_path, smoke, LOGS / f"{label}-audit")
    status(label, "waiting_for_verified_weights", **counts)
    ensure_weights(model, model_dir, label)
    budget = 20480 if model == "qwen25" else 24576
    smoke_out = ROOT / "results" / "raw" / f"{label}-smoke"
    status(label, "gpu_smoke_queued_or_running", **counts, job_budget_mib=budget)
    gpu_stage(model, model_path, smoke, smoke_out, "smoke", budget, gpu_uuids, gpu_workers)
    peak = max(c["peak_gpu_allocated_bytes"] for row in read_manifest(smoke)
               for c in json.loads((smoke_out / f'{row["pair_id"]}.json').read_text(encoding="utf-8"))["conditions"].values())
    budget = max(budget, math.ceil(peak / 1024**2) + 2048)
    formal_out = ROOT / "results" / "raw" / f"{label}-formal"
    status(label, "formal_queued_or_running", **counts, job_budget_mib=budget)
    gpu_stage(model, model_path, formal, formal_out, "formal", budget, gpu_uuids, gpu_workers)
    out = ROOT / "results" / "summary" / label
    run("summarize_supplementary.py", "--admission", FROZEN / "samples.jsonl", "--manifest", formal,
        "--raw-dir", formal_out, "--out", out, "--model", adapter.MODEL_ID,
        "--native-description", DESCRIPTIONS[model])
    status(label, "complete", **counts, summary=str(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--gpu-uuid", action="append", default=[], help="Restrict workers to the listed GPU UUIDs")
    parser.add_argument("--gpu-workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.gpu_uuid and len(set(args.gpu_uuid)) < args.gpu_workers:
        parser.error("Provide at least one distinct candidate GPU per requested parallel worker")
    label = f"{args.model}-abcd-v2"
    lock_name = "qwen25-fixed1hz.lock" if args.model == "qwen25" else f"{label}.lock"
    with (LOGS / lock_name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A queue already holds the {args.model} lock")
        try:
            main(args.model, label, args.gpu_uuid, args.gpu_workers)
        except Exception as error:
            status(label, "failed", error=str(error))
            raise
