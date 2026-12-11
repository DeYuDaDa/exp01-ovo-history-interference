"""Summarize durable Exp-01 progress without counting duplicate preview files."""

import json
from pathlib import Path
import time


HERE = Path(__file__).resolve().parents[1]


def sizes(root, manifest, dataset=False):
    info = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = root / info["sha"]
    entries = [item for item in info["siblings"] if (
        item["rfilename"].startswith("src_videos.tar.part") if dataset else
        item["rfilename"] not in (".gitattributes", "README.md")
    )]
    out = []
    for item in entries:
        path = root / item["rfilename"]
        target = item["size"]
        verified = path.stat().st_size if path.is_file() else 0
        partial = path.with_name(path.name + ".partial")
        prefix_size = partial.stat().st_size if partial.is_file() else 0
        ranges = path.with_name(path.name + ".ranges")
        unique_bytes = prefix_size + sum(f.stat().st_size for f in ranges.glob("*.part"))
        temporary = sum(f.stat().st_size for f in ranges.glob("*.request"))
        xet = path.with_name(path.name + ".xet.partial")
        xet_bytes = xet.stat().st_blocks * 512 if xet.is_file() else 0
        out.append({
            "name": path.name, "expected": target, "verified": verified,
            "verified_or_resumable": min(target, max(verified, unique_bytes, xet_bytes)),
            "in_flight_uncommitted": temporary if not verified else 0,
        })
    return {
        "revision": info["sha"],
        "expected_bytes": sum(x["expected"] for x in out),
        "verified_bytes": sum(x["verified"] for x in out),
        "verified_or_resumable_bytes": sum(x["verified_or_resumable"] for x in out),
        "in_flight_uncommitted_bytes": sum(x["in_flight_uncommitted"] for x in out),
        "files": out,
    }


def main():
    pipeline = HERE / "logs" / "pipeline_status.json"
    runs = {}
    for output in (HERE / "results" / "raw").glob("*"):
        if output.is_dir():
            records = [json.loads(f.read_text(encoding="utf-8")) for f in output.glob("ovo-*.json")]
            stage = {}
            for result in records:
                key = result.get("run_status", "unknown")
                stage[key] = stage.get(key, 0) + 1
            runs[output.name] = stage
    print(json.dumps({
        "checked_at_utc": time.strftime("%FT%TZ", time.gmtime()),
        "data": sizes(HERE.parent / "data" / "OVO-Bench", HERE / "configs" / "ovo_hf_api.json", dataset=True),
        "qwen3": sizes(HERE.parent / "model" / "Qwen3-VL-8B-Instruct", HERE / "configs" / "qwen3_hf_api.json"),
        "pipeline": json.loads(pipeline.read_text()) if pipeline.is_file() else None,
        "gpu_results": runs,
    }, indent=2))


if __name__ == "__main__":
    main()
