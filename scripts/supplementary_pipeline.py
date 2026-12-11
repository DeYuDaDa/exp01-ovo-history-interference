"""Freeze inputs, gate Qwen3 C/D on paired smoke, and summarize on completion."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

from evaluate import atomic_json, read_manifest
from evaluate_supplementary import paired_checks
from pipeline import ROOT, VIDEO_ROOT, LOCKS, SCRIPT, run
from repair_fixed_boundary import v2_inputs


LABEL = "qwen3vl-cd-v1"
LOGS = ROOT / "logs"
FROZEN = ROOT / "manifests" / LABEL
AB = ROOT / "results" / "raw" / "qwen3vl-formal"
STATUS = LOGS / f"{LABEL}-status.json"
PRIORITY_LOCK = LOGS / f"{LABEL}.priority.lock"


def status(stage, **fields):
    payload = {"stage": stage, "updated_at_utc": time.strftime("%FT%TZ", time.gmtime()), **fields}
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    atomic_json(STATUS, payload)


def complete(manifest, output, stage, labels=("C", "D")):
    expected = list(read_manifest(manifest))
    if not expected:
        raise ValueError(f"Empty frozen cohort: {manifest}")
    for sample in expected:
        path = output / f'{sample["pair_id"]}.json'
        if not path.is_file():
            return False
        record = json.loads(path.read_text(encoding="utf-8"))
        audit = record.get("processor_audit_comparison")
        digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if (record.get("run_status") != stage or record.get("sample_manifest_sha256") != digest
                or not audit or not all(audit.values()) or set(record.get("conditions", {})) != set(labels)
                or any(record["conditions"][label].get("run_status") != stage for label in labels)):
            return False
    return True


def execute_stage(manifest, output, state):
    if not complete(manifest, output, state):
        args = ["--manifest", manifest, "--ab-dir", AB, "--output-dir", output]
        if state == "audit_only":
            args.append("--audit-only")
        else:
            args.extend(["--stage", state])
        run("evaluate_supplementary.py", *args, gpu=state != "audit_only")
    if not complete(manifest, output, state):
        raise RuntimeError(f"Incomplete audited {state} records in {output}")


def evaluate_condition(manifest, output, state, label, uuid, reserve):
    if complete(manifest, output, state, (label,)):
        return
    command = [sys.executable, "-B", "-u", str(SCRIPT / "gpu_wait.py"), "--lock-dir", str(LOCKS),
               "--reserve-percent", str(reserve)]
    if uuid:
        command.extend(["--gpu-uuid", uuid])
    command.extend(["--",
               sys.executable, "-B", "-u", str(SCRIPT / "evaluate_supplementary.py"),
               "--manifest", str(manifest), "--ab-dir", str(AB), "--output-dir", str(output),
               "--stage", state, "--condition", label])
    log_path = LOGS / f"{LABEL}-{state}-{label}.log"
    print(f"{state} {label}: GPU {uuid or 'auto'}, log {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as logfile:
        subprocess.run(command, cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT, check=True)
    if not complete(manifest, output, state, (label,)):
        raise RuntimeError(f"Incomplete {state} {label} records in {output}")


def merge_conditions(manifest, output, inputs):
    for sample in read_manifest(manifest):
        name = f'{sample["pair_id"]}.json'
        c, d = [json.loads((inputs[k] / name).read_text(encoding="utf-8")) for k in ("C", "D")]
        for key in ("pair_id", "sample_manifest_sha256", "model_revision", "config", "run_status", "ab_reference"):
            if c[key] != d[key]:
                raise RuntimeError(f"C/D {key} differs for {name}")
        audits = paired_checks(c["conditions"]["C"]["processor_audit"], d["conditions"]["D"]["processor_audit"])
        if not all(audits.values()):
            raise RuntimeError(f"C/D paired processor audit failed for {name}: {audits}")
        merged = {**c, "conditions": {**c["conditions"], **d["conditions"]},
                  "processor_audit_comparison": {**c["processor_audit_comparison"], **d["processor_audit_comparison"], **audits}}
        atomic_json(output / name, merged)


def execute_gpu_stage(manifest, output, state, gpu_targets, reserve):
    if not gpu_targets:
        execute_stage(manifest, output, state)
        return
    if complete(manifest, output, state):
        return
    inputs = {k: output.with_name(f"{output.name}-{k}") for k in gpu_targets}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate_condition, manifest, inputs[k], state, k, uuid, reserve)
                   for k, uuid in gpu_targets.items()]
        for future in futures:
            future.result()
    merge_conditions(manifest, output, inputs)
    if not complete(manifest, output, state):
        raise RuntimeError(f"Incomplete merged {state} records in {output}")


def main(gpu_targets, reserve):
    review = ROOT / "supplementary" / "manual_review"
    if not (review / "index.html").is_file() or len(list(read_manifest(review / "frame_audit.jsonl"))) != 60:
        raise RuntimeError("The 60-question exact-frame blind review must be complete before C/D")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      HF_HOME=str(ROOT / ".cache" / "huggingface"), XDG_CACHE_HOME=str(ROOT / ".cache"),
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    placement = {"gpu_targets": gpu_targets, "reserve_percent": reserve} if gpu_targets else {}
    if LABEL.endswith("-v2"):
        status("verifying_repaired_frozen_manifest", **placement)
        spec = v2_inputs(FROZEN)
        if spec["kind"] != "qwen3_cd":
            raise ValueError("Expected the repaired Qwen3 C/D manifest")
    else:
        status("preparing_frozen_manifest", **placement)
        original = ROOT / "manifests" / "qwen3vl-formal" / "samples.jsonl"
        run("prepare_supplementary.py", "--manifest", original, "--video-root", VIDEO_ROOT, "--out-dir", FROZEN)
    formal, smoke = FROZEN / "formal_common.jsonl", FROZEN / "smoke.jsonl"
    counts = {"common_pairs": sum(1 for _ in read_manifest(formal)), "smoke_pairs": sum(1 for _ in read_manifest(smoke)), **placement}
    status("cpu_audit", **counts)
    execute_stage(smoke, LOGS / f"{LABEL}-audit", "audit_only")
    status("gpu_smoke_queued_or_running", **counts)
    execute_gpu_stage(smoke, ROOT / "results" / "raw" / f"{LABEL}-smoke", "smoke", gpu_targets, reserve)
    status("formal_queued_or_running", **counts)
    formal_out = ROOT / "results" / "raw" / f"{LABEL}-formal"
    execute_gpu_stage(formal, formal_out, "formal", gpu_targets, reserve)
    status("summarizing", **counts)
    summary = ROOT / "results" / "summary" / LABEL
    run("summarize_supplementary.py", "--admission", FROZEN / "samples.jsonl", "--manifest", formal,
        "--raw-dir", formal_out, "--out", summary)
    status("complete", summary=str(summary), **counts)


def wait_for_single_preparation():
    """Take over our earlier tmux session after its frozen manifest is published."""
    prior = "=exp01-qwen3-cd-v1"
    print("Waiting for the existing CPU admission scan before the dual-GPU handoff", flush=True)
    while True:
        active = subprocess.run(["tmux", "has-session", "-t", prior], capture_output=True).returncode == 0
        if not active:
            return
        observed = json.loads(STATUS.read_text(encoding="utf-8"))
        if observed.get("gpu_targets") or observed["stage"] not in {"preparing_frozen_manifest", "cpu_audit"}:
            raise RuntimeError(f"Cannot take over prior session in state {observed}")
        if (FROZEN / "spec.json").is_file():
            result = subprocess.run(["tmux", "list-panes", "-t", prior, "-F", "#{pane_id}"], capture_output=True, text=True)
            if result.returncode != 0:
                continue
            panes = result.stdout.splitlines()
            if len(panes) != 1 or not panes[0].startswith("%"):
                raise RuntimeError(f"Expected one pane for our earlier session: {panes}")
            result = subprocess.run(["tmux", "send-keys", "-t", panes[0], "C-c"], capture_output=True)
            if result.returncode != 0:
                continue
            print("Frozen admission published; asked our earlier CPU session to hand off", flush=True)
            while subprocess.run(["tmux", "has-session", "-t", prior], capture_output=True).returncode == 0:
                time.sleep(1)
            return
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-gpu", help="Dedicated GPU UUID for C")
    parser.add_argument("--d-gpu", help="Dedicated GPU UUID for D")
    parser.add_argument("--any-gpu", action="store_true", help="Run C and D separately on any GPUs that meet the memory policy")
    parser.add_argument("--reserve-percent", type=int, default=10)
    parser.add_argument("--manifest-version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--after-single-preparation", action="store_true",
                        help="Reuse the already-running single-GPU pipeline's CPU admission scan")
    args = parser.parse_args()
    if bool(args.c_gpu) != bool(args.d_gpu) or (args.c_gpu and args.c_gpu == args.d_gpu):
        parser.error("Provide two distinct GPU UUIDs or omit both")
    if args.any_gpu and args.c_gpu:
        parser.error("Choose automatic placement or two dedicated GPU UUIDs")
    if args.after_single_preparation and (not (args.c_gpu or args.any_gpu) or args.manifest_version != "v1"):
        parser.error("CPU handoff requires split GPU execution and the original v1 preparation")
    LABEL = f"qwen3vl-cd-{args.manifest_version}"
    FROZEN = ROOT / "manifests" / LABEL
    STATUS = LOGS / f"{LABEL}-status.json"
    gpu_targets = {"C": args.c_gpu, "D": args.d_gpu} if args.c_gpu or args.any_gpu else {}
    try:
        if args.after_single_preparation:
            wait_for_single_preparation()
        with PRIORITY_LOCK.open("a") as priority:
            try:
                fcntl.flock(priority, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("A Qwen3-VL C/D pipeline already holds the queue lock")
            try:
                main(gpu_targets, args.reserve_percent)
            except Exception as exc:
                status("failed", error=str(exc))
                raise
    except KeyboardInterrupt:
        raise SystemExit(130)
