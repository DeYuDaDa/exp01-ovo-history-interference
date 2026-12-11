"""Restart interrupted experiment downloads or extraction after a backoff."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT.parent / "data" / "OVO-Bench"
QWEN = ROOT.parent / "model" / "Qwen3-VL-8B-Instruct"
MODEL_MIRROR = ("https://modelscope.cn/api/v1/models/Qwen/Qwen3-VL-8B-Instruct/repo"
                "?Revision=master&FilePath={file}")


def finished(manifest, target, dataset=False):
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = target / meta["sha"]
    names = [e for e in meta["siblings"] if (
        e["rfilename"].startswith("src_videos.tar.part") if dataset else
        e["rfilename"] not in (".gitattributes", "README.md")
    )]
    return all((root / e["rfilename"]).is_file() and (root / e["rfilename"]).stat().st_size == e["size"]
               for e in names)


def main():
    meta_data = ROOT / "configs" / "ovo_hf_api.json"
    meta_qwen = ROOT / "configs" / "qwen3_hf_api.json"
    annotation = ROOT / "upstream" / "OVO-Bench" / "data" / "ovo_bench_new.json"
    extract_log = ROOT / "logs" / "extract-ovo.log"
    jobs = {
        "exp01-ovo-fetch": (lambda: finished(meta_data, DATASET, dataset=True),
                           ["fetch.py", meta_data, DATASET, "--dataset", "--workers", "10", "--range-mib", "128"],
                           "fetch-ovo.log"),
        "exp01-qwen3-fetch": (lambda: finished(meta_qwen, QWEN),
                             ["fetch.py", meta_qwen, QWEN, "--workers", "4", "--file-workers", "4",
                              "--range-mib", "128", "--large-file-url-template", MODEL_MIRROR],
                             "fetch-qwen3.log"),
        "exp01-ovo-extract": (lambda: extract_log.exists() and
                             any(line.startswith('{"expected_video_count":') for line in extract_log.read_text().splitlines()),
                             ["extract.py", meta_data, annotation, DATASET,
                              ROOT / "manifests" / "source_videos.jsonl", "--wait-seconds", "21600"],
                             "extract-ovo.log"),
    }
    failures, retry_at, blocked = {}, {}, set()
    while jobs:
        for name, (ready, args, logfile) in list(jobs.items()):
            if ready():
                print(f"{name} complete", flush=True)
                del jobs[name]
                continue
            if name in blocked or time.monotonic() < retry_at.get(name, 0):
                continue
            if subprocess.run(["tmux", "has-session", "-t", f"={name}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                continue
            log = ROOT / "logs" / logfile
            last = log.read_text(encoding="utf-8").splitlines()[-20:] if log.exists() else []
            if any("Digest mismatch" in line or "Existing verified filename disagrees" in line for line in last):
                blocked.add(name)
                print(f"{name} digest mismatch requires diagnosis. See {log}.", flush=True)
                continue
            command = shlex.join([sys.executable, "-u", str(ROOT / "scripts" / args[0]), *map(str, args[1:])])
            context = f"cd {shlex.quote(str(ROOT))} && {command} >> {shlex.quote(str(log))} 2>&1"
            subprocess.run(["tmux", "new-session", "-d", "-s", name, context], check=True)
            failures[name] = failures.get(name, 0) + 1
            retry_at[name] = time.monotonic() + min(1200, 60 * 2 ** min(failures[name], 5))
            print(f"{name} restarted after disconnection or process failure", flush=True)
        if jobs and set(jobs) <= blocked:
            raise SystemExit(1)
        if jobs:
            time.sleep(60)


if __name__ == "__main__":
    main()
