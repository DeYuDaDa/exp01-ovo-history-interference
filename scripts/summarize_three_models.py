"""Audit and summarize the three frozen Exp-01 models from completed results."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_qwen_temporal import (BINS, audit_response, change_counts, cluster_bootstrap,
                                   history_density, interval, jsonl, masks, write_csv)
from evaluate import read_manifest
from fixed_time import frame_time, verify_fixed_history
from prepare import TASKS
from summarize_supplementary import LABELS, REPS, SEED, summarize_group


RUNS = {
    "Qwen3-VL-8B": ("qwen3vl-cd-v2", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    "Qwen2.5-VL-7B": ("qwen25-abcd-v2", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
    "InternVL3-8B": ("internvl3-abcd-v2", "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"),
}
SCOPES = (*TASKS, "Real-Time Micro", "Real-Time Macro")
COMPARE = ("B-A", "C-A", "D-A", "C-B", "D-B", "D-C")
GENERATION = {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def times(rows):
    return [r["time_seconds"] for r in rows]


def verify_model_inputs(model, conditions, row, source_rows, model_rows):
    a_tokens = conditions["A"]["actual_visual_token_count"]
    recent = []
    decoded = {}
    native = {}
    tensors = []
    for label in LABELS:
        c = conditions[label]
        audit = c["processor_audit"]
        n = 8 if label == "A" else 40
        context = f"{row['pair_id']} {model} {label}"
        require(c["run_status"] == "formal" and not c.get("error") and c["actual_input_frame_count"] == n
                and a_tokens > 0 and c["actual_visual_token_count"] == a_tokens * n // 8, f"Invalid formal input: {context}")
        if model == "Qwen3-VL-8B":
            patch_times = audit["metadata"]["native_patch_timestamps_seconds"]
            expected = times(model_rows[label])
            require(audit["timestamps_seconds"] == expected and audit["video_token_count"] == audit["video_token_id_count"]
                    == c["actual_visual_token_count"] and audit["actual_frames_from_grid"] == n
                    and len(patch_times) == n // 2 and all(math.isclose(v, (expected[2*i] + expected[2*i+1]) / 2, rel_tol=0, abs_tol=1e-7)
                    for i, v in enumerate(patch_times)), f"Wrong Qwen3 time or vision grid: {context}")
            if label == "C":
                p = c["provenance"]
                require(p["donor_video_id"] == row["donor"]["video_id"] and p["donor_timestamps_seconds"] == times(row["c_history_frames"])
                        and p["model_timeline_seconds"] == times(row["history_frames"]), f"Wrong donor evidence: {context}")
            if label == "D":
                require(c["provenance"]["history_timestamps_seconds"] == times(row["d_history_frames"]), f"Wrong D timeline: {context}")
            decoded[label] = audit["raw_rgb_frames"]
            tensors.append(audit["recent_patch_suffix_sha256"])
            native[label] = patch_times
        else:
            require(c["source_frame_pts"] == [f["pts"] for f in source_rows[label]]
                    and c["source_frame_timestamps_seconds"] == times(source_rows[label])
                    and c["model_frame_timestamps_seconds"] == times(model_rows[label])
                    and c["recent_frame_hashes"] == c["source_frame_hashes"][-8:], f"Wrong frozen source rows: {context}")
            native[label] = audit["native_time"]
            if model == "InternVL3-8B":
                require(native[label]["timestamp_injected"] is False and native[label]["labels"] == [f"Frame{i}" for i in range(1, n+1)]
                        and native[label]["source_model_rows_retained_for_provenance"] == model_rows[label]
                        and audit["tile_counts_per_frame"] == [1] * n and audit["pixel_tensor_shape"] == [n, 3, 448, 448]
                        and audit["visual_tokens_per_tile"] == 256 and c["actual_visual_token_count"] == 256*n,
                        f"Invalid InternVL frame-label or tile audit: {context}")
            else:
                p = audit["processor_audit"]
                timeline = times(model_rows[label])
                fps = 1.0 if label in "AD" else 39 / (timeline[-1] - timeline[0])
                require(native[label]["actual_manifest_times_seconds"] == timeline
                        and math.isclose(native[label]["fps"], fps)
                        and math.isclose(native[label]["second_per_grid_ts"][0], 2/fps, rel_tol=1e-6)
                        and p["actual_frames_from_grid"] == n
                        and p["video_token_id_count"] == p["video_token_count"] == c["actual_visual_token_count"],
                        f"Invalid Qwen2.5 time or visual grid: {context}")
            decoded[label] = c["source_frame_hashes"]
            tensors.append(audit["recent_tensor_sha256"])
        require(len(decoded[label]) == n, f"Unexpected number of RGB hashes: {context}")
        recent.append(decoded[label][-8:])
    require(all(v == recent[0] for v in recent) and all(v == tensors[0] for v in tensors) and native["B"] == native["C"],
            f"Model-local paired evidence mismatch: {row['pair_id']} {model}")
    if model == "Qwen3-VL-8B":
        require(all(native[k][-4:] == native["A"] for k in "BCD"), f"Recent Qwen3 time labels differ: {row['pair_id']}")
    return decoded


def audit(root, common):
    raw = root / "results" / "raw"
    canonical_path = root / "manifests" / "qwen3vl-formal" / "samples.jsonl"
    canonical = {r["pair_id"]: r for r in read_manifest(canonical_path)}
    ids = {r["pair_id"] for r in common}
    for run, _ in RUNS.values():
        require({p.stem for p in (raw / f"{run}-formal").glob("ovo-*.json")} == ids, f"Formal IDs differ for {run}")
    all_scores, hashes = [], {}
    configs, token_values, variants = Counter(), Counter(), Counter()
    other = []
    for row in common:
        pair, recent = row["pair_id"], row["recent_frames"]
        require(all(row[k] == v for k, v in canonical[pair].items()), f"Canonical source fields differ: {pair}")
        verify_fixed_history(row, row["d_history_frames"])
        t = Fraction(str(row["query_timestamp"]))
        b_pts = [frame_time(row, f) for f in row["history_frames"]]
        require(len(b_pts) == 32 and b_pts == sorted(set(b_pts)) and 0 <= b_pts[0] < b_pts[-1] < t - 8,
                f"B source timing fails: {pair}")
        require(row["donor"]["video_id"] != row["video_id"] and
                [f["model_time_seconds"] for f in row["c_history_frames"]] == times(row["history_frames"]), f"C donor or slot differs: {pair}")
        b = row["history_frames"] + recent
        src = {"A": recent, "B": b, "C": row["c_history_frames"] + recent, "D": row["d_history_frames"] + recent}
        model_rows = {**src, "C": b}
        stratum, fps = history_density(row)
        result = {"pair_id": pair, "video_id": row["video_id"], "task": row["task"], "stratum": stratum, "fps": fps, "scored": {}}
        frame_hashes = {}
        raw_hashes = {}
        for model, (run, revision) in RUNS.items():
            payload = (raw / f"{run}-formal" / f"{pair}.json").read_bytes()
            record = json.loads(payload)
            raw_hashes[model] = sha(payload)
            cfg = record["config"]
            require(record["run_status"] == "formal" and record["pair_id"] == pair and record["video_id"] == row["video_id"]
                    and record["task"] == row["task"] and record["gold"] == row["ground_truth"]
                    and record["sample_manifest_sha256"] == sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
                    and record["processor_audit_comparison"] and all(record["processor_audit_comparison"].values())
                    and cfg["model_revision"] == revision and cfg["generation"] == GENERATION, f"Formal record audit failed: {pair} {model}")
            configs[model, json.dumps(cfg, sort_keys=True)] += 1
            conditions = record["conditions"]
            if model == "Qwen3-VL-8B":
                payload_ab = (raw / "qwen3vl-formal" / f"{pair}.json").read_bytes()
                raw_hashes["canonical_ab"] = sha(payload_ab)
                require(record["ab_reference"]["file_sha256"] == raw_hashes["canonical_ab"], f"A/B file hash differs: {pair}")
                ab = json.loads(payload_ab)
                require(ab["sample_manifest_sha256"] == sha(json.dumps(canonical[pair], sort_keys=True).encode())
                        and all(ab["processor_audit_comparison"].values()) and ab["model_revision"] == revision
                        and ab["config"]["generation"] == GENERATION, f"Canonical A/B record fails: {pair}")
                conditions = {**ab["conditions"], **conditions}
            else:
                require(record["donor_video_id"] == row["donor"]["video_id"] and record["prompt"] == ab["prompt"],
                        f"Donor or official QA prompt differs: {pair} {model}")
            frame_hashes[model] = verify_model_inputs(model, conditions, row, src, model_rows)
            result["scored"][model] = {}
            for label in LABELS:
                cond = conditions[label]
                token_values[model, label, cond["actual_visual_token_count"]] += 1
                letter, score, variant = audit_response(cond, row)
                variants[(model, label, *variant)] += 1
                if variant[0] == "other_output":
                    other.append({"pair_id": pair, "model": model, "condition": label, "raw_response": variant[1]})
                result["scored"][model][label] = {"correct": bool(score), "choice": letter}
        reference = frame_hashes["Qwen3-VL-8B"]
        require(all(h == reference for h in frame_hashes.values()), f"Cross-model original RGB differs: {pair}")
        all_scores.append(result)
        hashes[pair] = raw_hashes
    require(len(configs) == len(RUNS), "Runtime config changed within a formal model")
    return all_scores, token_values, variants, other, configs, sha(json.dumps(hashes, sort_keys=True).encode())


def check_existing(actual, path):
    saved = csv_rows(path)
    require(len(actual) == len(saved), f"Different row count: {path}")
    for a, b in zip(actual, saved, strict=True):
        for key, value in a.items():
            if isinstance(value, (int, float, np.number)):
                require(math.isclose(float(value), float(b[key]), abs_tol=1e-10), f"Saved statistic differs: {path} {key}")
            else:
                require(value == b[key], f"Saved label differs: {path} {key}")


def primary(root, common, scored):
    accu, paired = [], []
    for model, (run, _) in RUNS.items():
        outputs = {r["pair_id"]: [int(r["scored"][model][k]["correct"]) for k in LABELS] for r in scored}
        model_acc, model_pair = [], []
        for scope in SCOPES:
            total = scope.startswith("Real-Time")
            group = common if total else [r for r in common if r["task"] == scope]
            a, p = summarize_group(group, outputs, scope, TASKS if total else (scope,))
            model_acc.append(a)
            model_pair.extend(p)
        source = root / "results" / "summary" / run
        check_existing(model_acc, source / "accuracy.csv")
        check_existing(model_pair, source / "paired_contrasts.csv")
        accu.extend({"model": model, **r} for r in model_acc)
        paired.extend({"model": model, **r} for r in model_pair)
    return accu, paired


def exploratory(scored):
    model = "InternVL3-8B"
    scores = np.array([[int(r["scored"][model][k]["correct"]) for k in LABELS] for r in scored])
    subsets = masks(scored)
    boots, n_videos = cluster_bootstrap(scores, scored, subsets)
    accuracy, comparisons = [], []
    for (scope, s), mask in subsets.items():
        if s not in BINS:
            continue
        n = int(mask.sum())
        header = {"model": "internvl3", "task": scope, "stratum": s, "n": n, "n_videos": n_videos[scope, s]}
        x = scores[mask]
        score = x.mean(axis=0)*100 if n else [None]*4
        accuracy.append({**header, **{f"{k}_pct": score[i] for i, k in enumerate(LABELS)}})
        for key in COMPARE:
            b, a = (LABELS.index(letter) for letter in key.split("-"))
            draw = boots[scope, s]
            comparisons.append({**header, "contrast": key, "delta_pp": score[b] - score[a] if n else None,
                                **change_counts(x[:, b], x[:, a]), **interval(draw[:, b] - draw[:, a])})
    return accuracy, comparisons


def ci(row):
    return f"{row['delta_pp']:+.2f} [{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]"


def write_report(path, accuracy, paired, coverage, summary, e_acc, e_pair):
    by_contrast = {(r["model"], r["scope"], r["comparison"]): r for r in paired}
    lines = ["# Exp-01 三模型 A/B/C/D 联合报告", "",
             "正式共同清单为 **740 题、225 个目标原视频**。三个模型均完整落盘。Qwen3 的 A/B 来自原正式结果，C/D 为补充实验。Qwen2.5 与 InternVL3 各自在共同题上完成四组推理。本次只核验和汇总已有结果。", "",
             "A 仅近期 8 帧。B 加入同视频全历史均匀采样的 32 帧。C 加入匹配 donor 视频的 32 帧，沿用 B 的时间槽或原生顺序表示。D 加入同视频最近段的名义 1 Hz 历史 32 帧。", "",
             "## 六任务、微平均和宏平均", "",
             "| 模型 | 任务 | N | A % | B % | C % | D % |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in accuracy:
        values = " | ".join(f"{row[k+'_pct']:.2f}" for k in LABELS)
        lines.append(f"| {row['model']} | {row['scope']} | {row['n_pairs']} | {values} |")
    lines += ["", "宏平均对六个任务等权，微平均按题汇总。FPD 是基于截至提问时刻的证据预测后续事件。", "",
              "## 六项配对对照", "",
              "差值按对比式做减法，单位为百分点。95% 区间按原视频簇重抽样 10,000 次，种子 `20261210`，保留每道题的条件配对。宏平均在同一次抽样中按六任务等权。区间未做多重比较校正。", "",
              "| 模型 | 对比 | 微平均 Δ [95% CI] | 对→错 / 错→对 | 宏平均 Δ [95% CI] |",
              "|---|---|---:|---:|---:|"]
    for model in RUNS:
        for key in COMPARE:
            row = by_contrast[model, "Real-Time Micro", key]
            macro = by_contrast[model, "Real-Time Macro", key]
            lines.append(f"| {model} | {key} | {ci(row)} | {row['correct_to_wrong']} / {row['wrong_to_correct']} | {ci(macro)} |")
    lines += ["", "逐任务配对表保留对→对、对→错、错→对、错→错四格。宏平均是任务均值，逐题翻转计数请看微平均或逐任务。", "",
              "B−A 在三个已测检查点上都下降。C 相对 B 在 Qwen3 和 InternVL3 中回升，Qwen2.5 的 C−B 区间跨零。D−B 在 Qwen3 和 InternVL3 中为正，B/D 同时改变内容、历史跨度与采样间隔。C 的 donor 可以跨题复用，区间按目标原视频聚类。跨模型存在预处理、原生时间编码与视觉 Token 预算差异。结果支持这三个设置中的行为对照，无法把差异归给单一模型特征、FPS 或内部机制。", "",
              "## 覆盖、输入与输出核验", "",
              "原官方实时题 837 道。原 A/B 清单剔除 21 道，其中近期 8 秒不足 17 道、非重复历史帧不足 3 道、提问越过视频末尾 1 道。共同清单阶段，C 候选不足排除 6 道，D 提问过早排除 72 道，其中 2 道重叠。严格早于 `t−8` 的 v2 修复没有新增排除。", "",
              "| 任务 | 官方 | 原 A/B | C 合格 | D 合格 | 共同 A/B/C/D | 共同原视频 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in coverage:
        vals = (row[k] for k in ("scope", "official_n", "canonical_ab_pairs", "C_eligible", "D_eligible", "common_abcd_pairs", "target_video_clusters"))
        lines.append("| " + " | ".join(map(str, vals)) + " |")
    lines += ["",
              "逐题检查涵盖同一 `pair_id`、原视频、官方问题/选项、冻结帧与 C donor 信息。三模型对应条件在原始 RGB 级逐帧哈希完全一致。模型内四组近期 8 帧及处理后近期张量均一致，实际帧数为 8/40/40/40。模型之间的处理后张量与 Token 预算随接口而异。", "",
              "| 模型 | 近期 A 视觉 Token | B/C/D 单组视觉 Token | 时间输入 |", "|---|---:|---:|---|"]
    clock = {"Qwen3-VL-8B": "原 PTS 转为两帧块时间标签，C 复用 B 标签",
             "Qwen2.5-VL-7B": "A/D 名义 1 Hz，B/C 等距网格拟合 B 的首尾跨度",
             "InternVL3-8B": "依官方接口输入 Frame1…Frame40 序号。真实 PTS 仅作审计"}
    for model in RUNS:
        tok = summary["models"][model]["visual_tokens_min_max"]
        describe = lambda v: str(v[0]) if v[0] == v[1] else f"{v[0]}–{v[1]}"
        lines.append(f"| {model} | {describe(tok['A'])} | {describe(tok['B'])} | {clock[model]} |")
    lines += ["", "Qwen3 与 Qwen2.5 的视觉处理沿用各自 Processor 的缩放和 patch 策略。InternVL3 原生视频接口每帧使用一个 448×448 切片、256 个视觉 Token，语言解码器使用 SDPA。", "",
              "## 探索性补充：InternVL3 FPS 分层", "",
              "按原 B 的实际历史 FPS 划分，与已有 Qwen 分层使用相同共同题及边界。采用原视频联合抽样的同一规则。每层样本跨度和任务构成不同。", "",
              "| 层 | N | 原视频 | A % | B % | C % | D % | B−A [95% CI] |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in e_acc:
        if row["task"] == "ALL":
            b = next(x for x in e_pair if x["task"] == "ALL" and x["stratum"] == row["stratum"] and x["contrast"] == "B-A")
            val = " | ".join(f"{row[k+'_pct']:.2f}" for k in LABELS)
            lines.append(f"| {row['stratum']} | {row['n']} | {row['n_videos']} | {val} | {ci(b)} |")
    i = summary["models"]["InternVL3-8B"]
    lines += ["", f"InternVL3 本轮复核 {i['outputs']} 条原始输出，其中单个选项 {i['option_only']} 条、选项加末尾标点 {i['option_punctuation']} 条、其他形式 {i['other_output']} 条。官方评分与严格选项评分不一致 {i['strict_score_disagreements']} 条。", "",
              "[准确率](accuracy.csv) · [六项配对 CSV](paired_contrasts.csv) · [覆盖](coverage.csv) · [逐题剔除](excluded_samples.csv) · [正式输入审计](verification.json) · [InternVL FPS 分层](exploratory_internvl_fps_accuracy.csv) · [InternVL FPS 分层配对](exploratory_internvl_fps_paired.csv) · [原始输出形式](raw_output_variants.csv)"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    frozen = root / "manifests" / "qwen3vl-cd-v2"
    manifest = frozen / "formal_common.jsonl"
    common = list(read_manifest(manifest))
    ids = {r["pair_id"] for r in common}
    admit = list(read_manifest(frozen / "samples.jsonl"))
    require(len(common) == len(ids) == 740 and len({r["video_id"] for r in common}) == 225 and len(admit) == 816
            and ids == {r["pair_id"] for r in admit if r["c_eligible"] and r["d_eligible"]}, "Unexpected common coverage")
    scores, tokens, variants, other, configs, fingerprint = audit(root, common)
    accuracy, paired = primary(root, common, scores)
    e_acc, e_pair = exploratory(scores)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {"common_manifest_sha256": sha(manifest.read_bytes()), "raw_record_hash_set_sha256": fingerprint,
               "common_pairs": 740, "n_original_video_clusters": 225, "unique_c_donors": len({r["donor"]["video_id"] for r in common}),
               "full_original_rgb_matching_pairs_across_models": 740, "bootstrap_reps": REPS, "bootstrap_seed": SEED,
               "models": {}}
    for model in RUNS:
        tally = Counter()
        disagree = 0
        for (m, _, style, _, differs), n in variants.items():
            if m == model:
                tally[style] += n
                disagree += n if differs else 0
        ranges = {}
        for label in LABELS:
            counts = [v for m, k, v in tokens if (m, k) == (model, label)]
            ranges[label] = [min(counts), max(counts)]
        summary["models"][model] = {"formal_pairs": 740, "recent_rgb_and_tensor_checks_passed": 740,
             "outputs": sum(tally.values()), "option_only": tally["option_only"], "option_punctuation": tally["option_with_final_punctuation"],
             "other_output": tally["other_output"], "strict_score_disagreements": disagree, "visual_tokens_min_max": ranges,
             "config": next(json.loads(cfg) for m, cfg in configs if m == model)}
    source = root / "results" / "summary" / RUNS["InternVL3-8B"][0]
    coverage = csv_rows(source / "coverage.csv")
    for run, _ in RUNS.values():
        require(csv_rows(root / "results" / "summary" / run / "coverage.csv") == coverage, f"Model coverage differs: {run}")
    original = list(read_manifest(root / "manifests" / "qwen3vl-formal" / "admission.jsonl"))
    require(len(original) == 837 and {str(r["sample_id"]) for r in original if r["status"] == "eligible"}
            == {str(r["sample_id"]) for r in admit}, "Original official admission differs")
    excluded_original = [{"stage": "original_AB", "pair_id": f"ovo-{r['sample_id']}", "video_id": r["video_id"],
                          "task": r["task"], "original_AB_exclusion": r["reason"]} for r in original if r["status"] == "excluded"]
    excluded_common = [{"stage": "common_ABCD", "pair_id": r["pair_id"], "video_id": r["video_id"], "task": r["task"],
                        "c_exclusion": r["c_exclusion"], "d_exclusion": r["d_exclusion"]} for r in admit if r["pair_id"] not in ids]
    require(len(excluded_original) == 21 and len(excluded_common) == 76, "Unexpected total of excluded pairs")
    for row in coverage:
        scope = row["scope"]
        original_scope = [r for r in original if scope == "All" or r["task"] == scope]
        admission_scope = [r for r in admit if scope == "All" or r["task"] == scope]
        require(int(row["canonical_ab_pairs"]) == len(admission_scope)
                and int(row["C_eligible"]) == sum(r["c_eligible"] for r in admission_scope)
                and int(row["D_eligible"]) == sum(r["d_eligible"] for r in admission_scope), f"Frozen task coverage differs: {scope}")
        row["official_n"] = len(original_scope)
    summary["official_n"] = len(original)
    summary["original_ab_counts_by_exclusion"] = Counter(r["original_AB_exclusion"] for r in excluded_original)
    summary["ab_to_abcd_excluded"] = len(excluded_common)
    excl = excluded_original + excluded_common
    for name, table in (("accuracy", accuracy), ("paired_contrasts", paired), ("coverage", coverage), ("excluded_samples", excl),
                        ("exploratory_internvl_fps_accuracy", e_acc), ("exploratory_internvl_fps_paired", e_pair),
                        ("raw_output_variants", [{"model": m, "condition": c, "style": style, "response_json": json.dumps(raw, ensure_ascii=False),
                          "official_strict_disagreement": differs, "count": n} for (m, c, style, raw, differs), n in variants.items()])):
        write_csv(out / f"{name}.csv", table)
    (out / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    jsonl(out / "other_raw_outputs.jsonl", other)
    write_report(out / "report.md", accuracy, paired, coverage, summary, e_acc, e_pair)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
