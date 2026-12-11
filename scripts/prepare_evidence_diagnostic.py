"""Freeze the planned Qwen3 evidence-elicitation diagnostic without inference."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from evaluate import read_manifest


SEED = 20261211
CATEGORIES = ("A_correct_B_wrong_C_correct", "A_correct_B_wrong_C_wrong", "A_wrong_B_correct", "A_correct_B_correct")
INSTRUCTION = ("Briefly state the visible evidence for your answer. When possible, give the approximate time "
               "position of that evidence. If the evidence is insufficient, say so. Then write your final answer on "
               "a separate line as Final option: <letter>.")
FIELDS = ("uses_recent_evidence", "uses_history_evidence", "infers_from_multiple_history_events",
          "cited_history_fact_visible", "misapplies_history_to_current_answer", "option_changed_vs_formal")
DEFINITIONS = ("是否引用近期 8 帧中可定位的视觉证据？", "是否引用近期窗口前输入的视觉证据？",
               "是否将多个历史事件连接起来以推导当前状态？", "声称的历史事实是否确实在本条件输入中可见？",
               "是否把历史状态错误地用于回答当前时刻的问题？",
               "与同一道题同一条件的正式预测相比，最终选项是否变化？")


def category(row):
    a, b, c = (row["scored"]["qwen3"][k]["correct"] for k in "ABC")
    if a and not b:
        return CATEGORIES[0] if c else CATEGORIES[1]
    if b:
        return CATEGORIES[3] if a else CATEGORIES[2]
    return None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sample_rows(rows):
    pools = [(category(r), r) for r in rows if category(r) is not None]
    rank = {r["pair_id"]: digest(f"{SEED}:{r['pair_id']}".encode()) for _, r in pools}
    selected, picked = [], set()
    counts, cells, strata, tasks = Counter(), Counter(), Counter(), Counter()
    while len(selected) < 60:
        available = [(c, r) for c, r in pools if r["pair_id"] not in picked]
        if not available:
            break
        candidates = [(c, r) for c, r in available if counts[c] < 15] or available
        c, r = min(candidates, key=lambda item: (cells[item[1]["stratum"], item[1]["task"]],
                   strata[item[1]["stratum"]], tasks[item[1]["task"]], counts[item[0]], rank[item[1]["pair_id"]]))
        selected.append((c, r))
        picked.add(r["pair_id"])
        counts[c] += 1
        cells[r["stratum"], r["task"]] += 1
        strata[r["stratum"]] += 1
        tasks[r["task"]] += 1
    return pools, selected, counts


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def freeze(scores_path, manifest_path, out):
    scores = list(read_manifest(scores_path))
    manifest = {r["pair_id"]: r for r in read_manifest(manifest_path)}
    if len(scores) != 740 or len(manifest) != 740 or set(manifest) != {r["pair_id"] for r in scores}:
        raise ValueError("Expected the same 740 unique formal IDs in the joint scores and common manifest")
    for r in scores:
        source = manifest[r["pair_id"]]
        if any(r[k] != source[k] for k in ("task", "video_id")):
            raise ValueError(f"Cohort metadata differs for {r['pair_id']}")
    eligible, selected, counts = sample_rows(scores)
    manifest_sha = digest(manifest_path.read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    frozen = {"seed": SEED, "n_common": len(scores), "n_eligible": len(eligible), "n_selected": len(selected),
              "sampling_rule": "Cap each category at 15 until under-cap pools are exhausted; prefer underrepresented task×stratum, stratum, task, category; use SHA256 of seed and pair ID to break ties",
              "scores_sha256": digest(scores_path.read_bytes()), "manifest_sha256": manifest_sha,
              "category_selected": dict(counts), "pair_ids": [r["pair_id"] for _, r in selected]}
    frozen_path = out / "frozen_sample.json"
    if frozen_path.is_file() and json.loads(frozen_path.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Existing frozen sample differs")
    write_json(frozen_path, frozen)
    provenance, prompts = [], []
    for category_name, row in selected:
        pair = row["pair_id"]
        m = manifest[pair]
        provenance.append({"pair_id": pair, "category": category_name, "stratum": row["stratum"], "task": row["task"],
                           "history_fps": row["fps"], "video_id": row["video_id"],
                           "original_qwen3": {k: row["scored"]["qwen3"][k] for k in "ABC"},
                           "manifest_row_sha256": digest(json.dumps(m, sort_keys=True, ensure_ascii=False).encode())})
        options = "; ".join(f"{chr(65+i)}. {v}" for i, v in enumerate(m["options"])) + ";"
        prompts.append({"pair_id": pair, "prompt": f"Question: {m['question']}\nOptions:\n{options}\n\n{INSTRUCTION}",
                        "same_for": ["A", "B", "C"]})
    write_json(out / "analysis_provenance.json", provenance)
    write_json(out / "diagnostic_prompts.json", prompts)
    with (out / "review_template.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "condition", "parsed_final_option", *FIELDS, "evidence_frames_or_times", "notes"])
        for _, r in selected:
            for c in "ABC":
                writer.writerow([r["pair_id"], c, *([""] * (len(FIELDS) + 3))])
    dims = {"category": lambda c, r: c, "stratum": lambda c, r: r["stratum"], "task": lambda c, r: r["task"],
            "category_by_stratum_by_task": lambda c, r: f'{c}|{r["stratum"]}|{r["task"]}'}
    with (out / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dimension", "group", "available", "selected", "sampling_fraction", "share_of_sample"])
        writer.writerow(["overall", "eligible", len(eligible), len(selected), len(selected) / len(eligible), 1])
        for dim, fn in dims.items():
            pool = Counter(fn(c, r) for c, r in eligible)
            draw = Counter(fn(c, r) for c, r in selected)
            writer.writerows([dim, k, n, draw[k], draw[k] / n, draw[k] / len(selected)] for k, n in sorted(pool.items()))
    lines = ["# Qwen3 A/B/C 显式视觉证据诊断", "",
             f"待执行方案。用固定种子 `{SEED}` 从 {len(scores)} 道共同题中抽取 {len(selected)} 道诊断题。正确性类别是有意平衡的，抽样比例不能用于估计全数据集发生率。",
             "`diagnostic_prompts.json` 的同一提示用于 A、B、C，保留题目和选项，替换原先只输出选项的格式指令。`analysis_provenance.json` 中的历史预测和类别仅供分析，模型提示不包含这些字段。", "",
             "复用原 Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`、原样本清单和 `scripts/evaluate.py` 的原生视频预处理。A 用原近期 8 帧，B 用原真实历史加近期帧。C 按 `scripts/evaluate_supplementary.py` 解码原 donor 帧，并沿用 B 的模型时间戳。开始前回查原 RGB、近期张量、时间标签和视觉 Token。", "",
             "正式执行时，把原始解释、最终选项与输入审计写入独立诊断目录。解析最后一行的 `Final option:`，单列格式错误或缺失。按同题同条件把最终选项与正式预测比较，统计变化。解释用于评估可核实的公开输出，不能直接代表内部机制。", "",
             "人工复核填写「是」「否」「不确定」「不适用」，并记录证据帧号或时间。A 缺少历史时，与历史相关的项目可填「不适用」。同一证据含多个断言时，在备注分别核对。", ""]
    lines += [f"- `{key}` {definition}" for key, definition in zip(FIELDS, DEFINITIONS, strict=True)]
    lines += ["", "[样本冻结清单](frozen_sample.json) · [抽样比例](coverage.csv) · [统一提示](diagnostic_prompts.json) · [人工复核模板](review_template.csv)"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(selected), "categories": counts, "strata": Counter(r["stratum"] for _, r in selected),
                      "tasks": Counter(r["task"] for _, r in selected)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-scores", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.joint_scores, args.manifest, args.out_dir)
