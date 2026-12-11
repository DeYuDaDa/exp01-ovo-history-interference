"""Run the pinned Qwen3-VL smoke and full paired OVO-Bench evaluations."""

from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from evaluate import MODEL_REVISION, atomic_json, read_manifest
from prepare import DEFAULT_ANNOTATIONS, TASKS


ROOT = Path(__file__).resolve().parents[1]
REMOTE_PARENT = ROOT.parent
DATA_REVISION = "fec29e3385747b5642d995370143ba92d2819bd2"
VIDEO_ROOT = REMOTE_PARENT / "data" / "OVO-Bench" / DATA_REVISION / "src_videos"
MODEL_ROOT = REMOTE_PARENT / "model" / "Qwen3-VL-8B-Instruct" / MODEL_REVISION
STATUS = ROOT / "logs" / "pipeline_status.json"
SCRIPT = ROOT / "scripts"
LOCKS = REMOTE_PARENT / ".vla_gpu_locks"


def note(stage, **details):
    message = {"stage": stage, "updated_at_utc": time.strftime("%FT%TZ", time.gmtime()), **details}
    print(json.dumps(message, ensure_ascii=False), flush=True)
    atomic_json(STATUS, message)


def run(script, *args, gpu=False):
    cmd = [sys.executable, "-u", str(SCRIPT / script), *[str(x) for x in args]]
    if gpu:
        cmd = [sys.executable, "-u", str(SCRIPT / "gpu_wait.py"), "--lock-dir", str(LOCKS), "--", *cmd]
    env = dict(os.environ)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def complete(manifest, output, state):
    expected = list(read_manifest(manifest))
    for row in expected:
        path = output / f'{row["pair_id"]}.json'
        if not path.is_file():
            return False
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result.get("run_status") != state or
                not result.get("processor_audit_comparison") or
                not all(result["processor_audit_comparison"].values())):
            return False
    return bool(expected)


def extraction_finished():
    log = ROOT / "logs" / "extract-ovo.log"
    if log.is_file():
        for line in reversed(log.read_text(encoding="utf-8").splitlines()):
            if line.startswith('{"expected_video_count":'):
                return True
    return False


def model_ready(include_weights=True):
    metadata = json.loads((ROOT / "configs" / "qwen3_hf_api.json").read_text(encoding="utf-8-sig"))
    entries = [e for e in metadata["siblings"] if e["rfilename"] not in (".gitattributes", "README.md")]
    if not include_weights:
        entries = [e for e in entries if not e["rfilename"].endswith(".safetensors")]
    return all((MODEL_ROOT / e["rfilename"]).is_file() and (MODEL_ROOT / e["rfilename"]).stat().st_size == e["size"]
               for e in entries)


def wait_for(check, label):
    while not check():
        note(label)
        time.sleep(60)


def prepare_smoke(annotations, destination):
    manifest = destination / "samples.jsonl"
    previous = None
    while True:
        if manifest.is_file():
            counts = Counter(row["task"] for row in read_manifest(manifest))
            if all(counts[task] == 5 for task in TASKS):
                return manifest
        preview = ROOT / "logs" / "official-media-extended"
        preview_manifest = preview / "samples.jsonl"
        if preview_manifest.is_file() and complete(preview_manifest, preview / "audit", "audit_only"):
            counts = Counter(row["task"] for row in read_manifest(preview_manifest))
            if all(counts[task] == 5 for task in TASKS):
                destination.mkdir(parents=True, exist_ok=True)
                for file in ("samples.jsonl", "admission.jsonl", "preview_provenance.json"):
                    partial = destination / (file + ".tmp")
                    shutil.copyfile(preview / file, partial)
                    os.replace(partial, destination / file)
                note("preview_smoke_manifest_frozen", provisional_until_archive_verification=True)
                return manifest
        available = Counter(row["task"] for row in annotations if (VIDEO_ROOT / row["video"]).is_file())
        if available != previous and all(available[task] >= 5 for task in TASKS):
            note("preparing_official_smoke", available_questions=dict(available))
            run("prepare.py", "--video-root", VIDEO_ROOT, "--out-dir", destination)
            previous = available
            continue
        if extraction_finished():
            raise RuntimeError("The extracted corpus could not supply five eligible smoke questions per task")
        note("waiting_for_official_smoke_videos", available_questions=dict(available))
        time.sleep(60)


def verify_smoke_media(smoke):
    provenance = smoke.parent / "preview_provenance.json"
    if not provenance.is_file():
        return
    preview_sha = {r["video_id"]: r["sha256"]
                   for r in json.loads(provenance.read_text(encoding="utf-8"))}
    verified = ROOT / "manifests" / "source_videos.jsonl"
    official_sha = {r["video_id"]: r["sha256"] for r in read_manifest(verified)}
    sample_videos = {r["video_id"] for r in read_manifest(smoke)}
    mismatch = sorted(video for video in sample_videos
                      if official_sha.get(video) is None or official_sha[video] != preview_sha.get(video))
    if mismatch:
        raise RuntimeError(f"Preview Smoke Test media failed verification against the pinned archive: {mismatch}")
    note("smoke_source_hashes_confirmed", videos=len(sample_videos))


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        HF_HOME=str(ROOT / ".cache" / "huggingface"), XDG_CACHE_HOME=str(ROOT / ".cache"),
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
    )
    with (ROOT / "logs" / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        annotations = [row for row in json.loads(DEFAULT_ANNOTATIONS.read_text(encoding="utf-8"))
                       if row["task"] in TASKS]
        smoke = prepare_smoke(annotations, ROOT / "manifests" / "smoke")
        audit_output = ROOT / "logs" / "official_processor_audit"
        wait_for(lambda: model_ready(include_weights=False), "waiting_for_processor_files")
        note("auditing_official_smoke_inputs", manifest=str(smoke))
        run("evaluate.py", "--manifest", smoke, "--output-dir", audit_output, "--audit-only")
        if not complete(smoke, audit_output, "audit_only"):
            raise RuntimeError("The official-video processor audit is incomplete. See logs/official_processor_audit.")
        wait_for(model_ready, "waiting_for_model_weights")
        smoke_output = ROOT / "results" / "raw" / "qwen3vl-smoke"
        note("queued_gpu_smoke", manifest=str(smoke))
        if not complete(smoke, smoke_output, "smoke"):
            run("evaluate.py", "--manifest", smoke, "--output-dir", smoke_output, "--stage", "smoke", gpu=True)
        if not complete(smoke, smoke_output, "smoke"):
            raise RuntimeError("The GPU Smoke Test is incomplete. See results/raw/qwen3vl-smoke.")
        note("smoke_passed", sample_count=len(list(read_manifest(smoke))))
        run_primary_as_available(smoke, annotations)
        note("primary_formal_complete")
        atomic_json(ROOT / "logs" / "primary_completion.json",
                    {"stage": "primary_formal_complete", "data_revision": DATA_REVISION,
                     "model_revision": MODEL_REVISION})
        run_full("qwen3vl-backward", ["--tasks", "EPM", "ASI"])
        note("qwen3vl_primary_and_backward_complete")


def full_primary_manifest_ready(annotations):
    directory = ROOT / "manifests" / "qwen3vl-formal"
    paths = [directory / name for name in ("admission.jsonl", "samples.jsonl")]
    if not all(path.is_file() for path in paths):
        return False
    admission, samples = [list(read_manifest(path)) for path in paths]
    official = {str(row["id"]): (row["task"], row["video"], row["realtime"]) for row in annotations}

    def identity(row):
        return row["task"], row["video_id"], row["query_timestamp"]

    if len(admission) != len(official) or {r["sample_id"]: identity(r) for r in admission} != official:
        return False
    if any(row["status"] not in {"eligible", "excluded"} for row in admission):
        return False
    eligible = {r["sample_id"]: identity(r) for r in admission if r["status"] == "eligible"}
    return (len(samples) == len(eligible)
            and {r["sample_id"]: identity(r) for r in samples} == eligible
            and all(row.get("protocol") == "uniform_history" for row in samples))


def run_primary_as_available(smoke, annotations):
    source_log = ROOT / "manifests" / "source_videos.jsonl"
    previous_count = 0
    last_batch = time.monotonic()
    while not extraction_finished():
        count = len({r["video_id"] for r in read_manifest(source_log)}) if source_log.is_file() else 0
        if count > previous_count and (count - previous_count >= 16 or time.monotonic() - last_batch >= 900):
            note("running_verified_formal_batch", extracted_videos=count)
            run_full("qwen3vl-formal", [], refresh=True, incremental=True)
            previous_count = count
            last_batch = time.monotonic()
        else:
            note("waiting_for_more_verified_formal_videos", extracted_videos=count)
            time.sleep(60)
    verify_smoke_media(smoke)
    reuse = full_primary_manifest_ready(annotations)
    if reuse:
        note("reusing_complete_primary_manifest")
    run_full("qwen3vl-formal", [], refresh=not reuse)


def run_full(label, task_args, refresh=False, incremental=False):
    directory = ROOT / "manifests" / label
    manifest = directory / "samples.jsonl"
    output = ROOT / "results" / "raw" / label
    if refresh or not manifest.exists():
        note("preparing_formal_manifest", run=label)
        run("prepare.py", "--video-root", VIDEO_ROOT, "--out-dir", directory, "--smoke-per-task", "0", *task_args)
    count = len(list(read_manifest(manifest)))
    if incremental and count == 0:
        return
    note("queued_formal_gpu_inference", run=label, sample_count=count, incremental=incremental)
    if not complete(manifest, output, "formal"):
        run("evaluate.py", "--manifest", manifest, "--output-dir", output, gpu=True)
    run("summarize.py", output, "--admission", directory / "admission.jsonl",
        "--out", ROOT / "results" / "summary" / label, "--figures", ROOT / "figures" / label,
        "--model", "Qwen/Qwen3-VL-8B-Instruct")
    if not complete(manifest, output, "formal"):
        raise RuntimeError(f"Incomplete eligible pairs remain for {label}. See {output}.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        note("failed", error=str(exc))
        raise
