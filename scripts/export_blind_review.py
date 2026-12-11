"""Freeze a prediction-blind sample and render the exact audited source frames."""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

from evaluate import MODEL_REVISION, atomic_json, frame_hashes, read_manifest


TASKS = ("OJR", "OCR", "ACR", "ATR", "STU", "FPD")
SEED = 20261210
N_PER_TASK = 10
QUESTIONS = (
    ("same_scene", "同场景", "历史帧是否出现与近期证据相关的同一场景？"),
    ("same_entity", "同实体", "历史帧是否出现题目所指的同一实体？"),
    ("distractor_evidence", "错误选项线索", "历史帧中是否有支持任一错误选项的视觉线索？可在备注记录选项与帧号。"),
    ("event_order_recoverable", "事件序列可恢复", "结合帧及时间戳，能否恢复回答本题所需的事件顺序？"),
    ("recent_8_sufficient", "近期 8 帧足够", "只看近期 8 帧和题目，是否能凭可见证据确定答案？"),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(manifest, path):
    samples = list(read_manifest(manifest))
    if len(samples) != 816 or len({row['pair_id'] for row in samples}) != 816:
        raise ValueError("Expected the 816 unique canonical A/B samples")
    pairs = {}
    for task in TASKS:
        pool = [row["pair_id"] for row in samples if row["task"] == task]
        if len(pool) < N_PER_TASK:
            raise ValueError(f"Insufficient eligible samples in {task}")
        pairs[task] = sorted(pool, key=lambda pair: hashlib.sha256(
            f"{SEED}:{task}:{pair}".encode()).hexdigest())[:N_PER_TASK]
    payload = {"seed": SEED, "rule": "sort lexicographically by SHA-256 of UTF-8 seed:task:pair_id; take first 10 per task",
               "prediction_fields_used": False, "manifest_sha256": sha256(manifest), "pairs": pairs}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise RuntimeError(f"Selection differs from freeze at {path}")
    else:
        atomic_json(path, payload)
    return payload


def draw_sheet(history, recent, history_meta, recent_meta, target):
    from PIL import Image, ImageDraw, ImageFont

    columns, width, height, margin, title_height = 8, 216, 156, 14, 34
    sheet = Image.new("RGB", (columns * width + margin * 2, height * 5 + title_height * 2 + margin * 2), "#eef1f4")
    draw = ImageDraw.Draw(sheet)
    try:
        font, title_font = (ImageFont.truetype("DejaVuSans.ttf", size) for size in (14, 20))
    except OSError:
        font = title_font = ImageFont.load_default()
    streams = ((history, history_meta, "H", "History | 32 frames", margin),
               (recent, recent_meta, "R", "Recent | 8 frames", margin + title_height + 4 * height))
    for frames, rows, prefix, title, top in streams:
        draw.text((margin + 5, top + 3), title, font=title_font, fill="#172e51")
        for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
            x, y = margin + (i % columns) * width, top + title_height + (i // columns) * height
            tile = Image.fromarray(frame)
            tile.thumbnail((width - 10, height - 25), Image.Resampling.LANCZOS)
            draw.rectangle((x + 2, y, x + width - 3, y + height - 4), fill="#ffffff")
            sheet.paste(tile, (x + (width - tile.width) // 2, y + (height - 22 - tile.height) // 2))
            draw.text((x + 8, y + height - 22), f"{prefix}{i + 1:02d}  {row['time_seconds']:.3f} s", font=font, fill="#16253a")
    sheet.save(target, format="WEBP", lossless=True, method=4)


def verify_source(sample, raw, history, recent):
    a, b = (raw["conditions"][name]["processor_audit"] for name in ("A", "B"))
    h_times = [row["time_seconds"] for row in sample["history_frames"]]
    r_times = [row["time_seconds"] for row in sample["recent_frames"]]
    history_hash, recent_hash = frame_hashes(history), frame_hashes(recent)
    source_hash = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
    if not (raw["pair_id"] == sample["pair_id"] and raw["sample_manifest_sha256"] == source_hash
            and raw["model_revision"] == MODEL_REVISION and raw["run_status"] == "formal"
            and len(history_hash) == 32 and len(recent_hash) == 8
            and all(raw["processor_audit_comparison"].values())
            and a["timestamps_seconds"] == r_times and b["timestamps_seconds"] == h_times + r_times
            and a["raw_rgb_frames"] == recent_hash and b["raw_rgb_frames"] == history_hash + recent_hash):
        raise RuntimeError(f"Exact source RGB verification failed for {sample['pair_id']}")
    return history_hash, recent_hash


def render(manifest, raw_dir, output):
    import av
    from prepare import decode_manifest_frames

    if not (output / "selection.json").is_file():
        raise FileNotFoundError("Freeze selection.json before accessing inference audit records")
    frozen = freeze(manifest, output / "selection.json")
    by_id = {row["pair_id"]: row for row in read_manifest(manifest)}
    image_dir = output / "sheets"
    image_dir.mkdir(exist_ok=True)
    records = []
    for task in TASKS:
        for pair in frozen["pairs"][task]:
            sample = by_id[pair]
            raw = json.loads((raw_dir / f"{pair}.json").read_text(encoding="utf-8"))
            history = decode_manifest_frames(sample, "history")
            recent = decode_manifest_frames(sample, "recent")
            hh, rh = verify_source(sample, raw, history, recent)
            image = image_dir / f"{pair}.webp"
            draw_sheet(history, recent, sample["history_frames"], sample["recent_frames"], image)
            span = sample["history_frames"][-1]["time_seconds"] - sample["history_frames"][0]["time_seconds"]
            records.append({"pair_id": pair, "task": task, "video_id": sample["video_id"],
                            "query_timestamp": sample["query_timestamp"], "question": sample["question"],
                            "options": sample["options"], "ground_truth": sample["ground_truth"],
                            "history_sampled_span_seconds": span, "history_effective_fps": 31 / span,
                            "source": f"Re-decoded exact manifest PTS with PyAV {av.__version__}",
                            "history_frames": [dict(row, **digest) for row, digest in zip(sample["history_frames"], hh, strict=True)],
                            "recent_frames": [dict(row, **digest) for row, digest in zip(sample["recent_frames"], rh, strict=True)],
                            "contact_sheet": f"sheets/{pair}.webp", "contact_sheet_sha256": sha256(image)})
            print(f"{pair} {task}: verified 40 B frames and all 8 A frames", flush=True)
    write_index(output, records)


def write_index(output, records):
    escape = html.escape
    with (output / "frame_audit.jsonl").open("w", encoding="utf-8") as stream:
        for r in records:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (output / "review_template.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id", "task", *(q[0] for q in QUESTIONS), "notes"])
        writer.writerows([r["pair_id"], r["task"], *([""] * (len(QUESTIONS) + 1))] for r in records)
    parts = ["""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>OVO-Bench 人工盲审</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;background:#edf0f3;color:#18263a;margin:0}
main{max-width:1240px;padding:2rem;margin:auto}header,article{background:white;padding:1.35rem 1.65rem;border:1px solid #cdd6df;border-radius:12px}
article{margin:1rem 0}h1,h2,h3{line-height:1.2}a{color:#164c87}nav{display:flex;flex-wrap:wrap;gap:1rem;margin-top:1rem}
small{color:#4b5a6f}img{display:block;width:100%;height:auto;border:1px solid #d0d9e5;border-radius:6px}summary{cursor:pointer;font-weight:600}
li{margin:.2rem 0}section{scroll-margin-top:1rem}code{font-family:monospace}
</style></head><body><main><header><h1>OVO-Bench 人工盲审</h1>
<p>六个实时任务各抽 10 题。用预先冻结的种子和编号抽样。读图顺序为从左到右、从上到下，时间均以原视频开头为基准。</p>
<p>拼图由正式清单的精确 PTS 重解码，原始 RGB 哈希与正式记录逐帧一致。图片是缩放后便于检查的预览，点击可查看完整拼图。</p>
<p>建议先只看最下方近期 8 帧，记录近期是否足够，再检查上方历史 32 帧。完成独立判断后可展开官方标准答案。</p>
<p><a href="review_template.csv">人工记录 CSV</a> · <a href="selection.json">固定抽样清单</a> · <a href="frame_audit.jsonl">逐帧时间与哈希</a></p>
<h2>每题记录</h2><p>每项填写「是」「否」或「不确定」。可用备注标出证据的帧号。</p><ul>"""]
    parts.extend(f"<li><b>{label}</b> {question}</li>" for _, label, question in QUESTIONS)
    parts.extend(["</ul><nav>", *(f'<a href="#{task}">{task}</a>' for task in TASKS), "</nav></header>"])
    for task in TASKS:
        parts.append(f'<section id="{task}"><h2>{task}</h2>')
        for r in records:
            if r["task"] != task:
                continue
            pair, image = escape(r["pair_id"]), escape(r["contact_sheet"])
            options = "".join(f'<li>{escape(option)}</li>' for option in r["options"])
            parts.append(f'<article><h3>{pair}</h3><p>{escape(r["question"])}</p><ol type="A">{options}</ol>'
                         f'<p>提问 {r["query_timestamp"]:.3f} 秒 · 历史首尾跨度 {r["history_sampled_span_seconds"]:.3f} 秒 '
                         f'· 历史实际采样 {r["history_effective_fps"]:.4f} FPS<br><small>{escape(r["video_id"])}</small></p>'
                         f'<a href="{image}" target="_blank" rel="noopener"><img loading="lazy" src="{image}" alt="{pair} 的 40 帧拼图"></a>'
                         f'<details><summary>官方标准答案</summary><p>{escape(r["ground_truth"])}</p></details></article>')
        parts.append("</section>")
    parts.append("</main></body></html>\n")
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.raw_dir is None:
        freeze(args.manifest, args.out / "selection.json")
    else:
        render(args.manifest, args.raw_dir, args.out)


if __name__ == "__main__":
    main()
