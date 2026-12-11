"""Analyze the frozen Qwen A/B/C/D results without loading model weights."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from evaluate import parse_letter, official_score, read_manifest
from prepare import TASKS


MODELS = {"qwen3": "qwen3vl-cd-v2-formal", "qwen25": "qwen25-abcd-v2-formal"}
LABELS = "ABCD"
BINS = ("S1", "S2", "S3", "S4")
SCOPES = ("ALL", *TASKS)
CONTRASTS = (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "B"))
SEED, REPS = 20261210, 10000


def history_density(row):
    history = row["history_frames"]
    if len(history) != 32 or history[-1]["time_seconds"] <= history[0]["time_seconds"]:
        raise ValueError(f"Invalid B timestamps for {row['pair_id']}")
    fps = 31 / (history[-1]["time_seconds"] - history[0]["time_seconds"])
    return BINS[bisect_left((0.1, 0.25, 0.5), fps)], fps


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_response(condition, row):
    response = condition["raw_response"]
    choice = parse_letter(response)
    score = official_score(response, row["ground_truth"], row["task"])
    if score != condition["official_score"] or choice != condition["parsed_letter"]:
        raise ValueError(f"Recorded score differs from raw output: {row['pair_id']}")
    trimmed = (response or "").strip()
    valid = choice in [chr(65 + i) for i in range(len(row["options"]))]
    style = ("option_only" if valid and trimmed == choice else
             "option_with_final_punctuation" if valid and re.fullmatch(r"[A-Z]\s*[.!]", trimmed) else "other_output")
    return choice, score, (style, response, bool(score) != (choice == row["ground_truth"]))


def records(root):
    base_path = root / "manifests" / "qwen3vl-formal" / "samples.jsonl"
    common_path = root / "manifests" / "qwen3vl-cd-v2" / "formal_common.jsonl"
    base = {r["pair_id"]: r for r in read_manifest(base_path)}
    common = list(read_manifest(common_path))
    common_ids = {r["pair_id"] for r in common}
    if len(base) != 816 or len(common) != 740 or len(common_ids) != 740 or not common_ids <= base.keys():
        raise ValueError("Unexpected original or common cohort size")
    raw = root / "results" / "raw"
    for name in MODELS.values():
        if {p.stem for p in (raw / name).glob("ovo-*.json")} != common_ids:
            raise ValueError(f"The formal result IDs differ from the common cohort: {name}")
    variants, original_ab_variants = Counter(), Counter()
    prose = []
    scored, hashes = [], {}
    for row in common:
        pair = row["pair_id"]
        canonical = base[pair]
        if any(row[k] != v for k, v in canonical.items()):
            raise ValueError(f"Canonical A/B manifest mismatch: {pair}")
        stratum, fps = history_density(canonical)
        item = {"pair_id": pair, "task": row["task"], "video_id": row["video_id"], "stratum": stratum,
                "fps": fps, "gold": row["ground_truth"], "scored": {}}
        fingerprints = {}
        for model, name in MODELS.items():
            path = raw / name / f"{pair}.json"
            payload = path.read_bytes()
            fingerprints[model] = hashlib.sha256(payload).hexdigest()
            observed = json.loads(payload)
            digest = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            checks = observed["processor_audit_comparison"]
            if not (observed["run_status"] == "formal" and checks and all(checks.values())
                    and observed["sample_manifest_sha256"] == digest and observed["video_id"] == row["video_id"]):
                raise ValueError(f"Unverified formal record: {path}")
            conditions = observed["conditions"]
            if model == "qwen3":
                original = raw / "qwen3vl-formal" / f"{pair}.json"
                ab_bytes = original.read_bytes()
                fingerprints["qwen3_original_ab"] = hashlib.sha256(ab_bytes).hexdigest()
                if fingerprints["qwen3_original_ab"] != observed["ab_reference"]["file_sha256"]:
                    raise ValueError(f"Qwen3 A/B reference mismatch: {pair}")
                conditions = {**json.loads(ab_bytes)["conditions"], **conditions}
            item["scored"][model] = {}
            for label in LABELS:
                choice, score, variant = audit_response(conditions[label], row)
                variants[(model, label, *variant)] += 1
                if model == "qwen3" and label in "AB":
                    original_ab_variants[(model, label, *variant)] += 1
                style, response, _ = variant
                if style == "other_output":
                    prose.append({"model": model, "condition": label, "pair_id": pair, "response": response})
                item["scored"][model][label] = {"correct": bool(score), "choice": choice}
        scored.append(item)
        hashes[pair] = fingerprints
    for pair in sorted(base.keys() - common_ids):
        p = raw / "qwen3vl-formal" / f"{pair}.json"
        original = json.loads(p.read_bytes())
        if original["run_status"] != "formal" or original["pair_id"] != pair or not all(original["processor_audit_comparison"].values()):
            raise ValueError(f"Unverified original A/B record: {p}")
        for label in "AB":
            _, _, variant = audit_response(original["conditions"][label], base[pair])
            original_ab_variants[("qwen3", label, *variant)] += 1
            if variant[0] == "other_output":
                prose.append({"model": "qwen3", "condition": label, "pair_id": pair, "response": variant[1],
                              "cohort": "original_only"})
    provenance = {"original_manifest_sha256": sha(base_path), "common_manifest_sha256": sha(common_path),
                  "result_file_hashes_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                  "original_n": len(base), "common_n": len(scored), "cluster_count": len({r["video_id"] for r in scored}),
                  "bootstrap_reps": REPS, "bootstrap_seed": SEED, "model_effect_difference": "Qwen3 minus Qwen2.5"}
    return base, scored, variants, original_ab_variants, prose, provenance


def masks(scored):
    task = np.array([r["task"] for r in scored])
    strata = np.array([r["stratum"] for r in scored])
    return {(scope, stratum): ((scope == "ALL") | (task == scope)) & bins
            for scope in SCOPES for stratum, bins in
            (("ALL", np.ones(len(scored), dtype=bool)), *((name, strata == name) for name in BINS), ("OTHER", strata != "S3"))}


def cluster_bootstrap(scores, scored, subsets):
    videos = sorted({r["video_id"] for r in scored})
    ids = {video: i for i, video in enumerate(videos)}
    per_row = np.array([ids[r["video_id"]] for r in scored])
    weights = np.random.default_rng(SEED).multinomial(len(videos), np.full(len(videos), 1 / len(videos)), REPS).astype(float)
    groups = list(subsets)
    accum = np.zeros((len(videos), len(groups), 1 + scores.shape[1]))
    for i, key in enumerate(groups):
        mask = subsets[key]
        np.add.at(accum[:, i, 0], per_row[mask], 1)
        for j in range(scores.shape[1]):
            np.add.at(accum[:, i, 1 + j], per_row[mask], scores[mask, j])
    drawn = (weights @ accum.reshape(len(videos), -1)).reshape(REPS, len(groups), -1)
    means = np.divide(drawn[:, :, 1:], drawn[:, :, :1], out=np.full_like(drawn[:, :, 1:], np.nan), where=drawn[:, :, :1] > 0)
    return ({key: means[:, i, :] for i, key in enumerate(groups)},
            {key: int(np.count_nonzero(accum[:, i, 0])) for i, key in enumerate(groups)})


def interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {"ci95_low_pp": None, "ci95_high_pp": None, "valid_bootstrap_draws": 0}
    lo, hi = np.percentile(finite * 100, [2.5, 97.5])
    return {"ci95_low_pp": lo, "ci95_high_pp": hi, "valid_bootstrap_draws": len(finite)}


def change_counts(new, old):
    return {"correct_correct": int(np.sum((old == 1) & (new == 1))), "correct_to_wrong": int(np.sum(old > new)),
            "wrong_to_correct": int(np.sum(old < new)), "wrong_wrong": int(np.sum((old == 0) & (new == 0)))}


def analyze(scored, base):
    ix = {(model, label): i for i, (model, label) in enumerate((m, c) for m in MODELS for c in LABELS)}
    scores = np.array([[int(r["scored"][m][c]["correct"]) for m, c in ix] for r in scored])
    choices = np.array([[r["scored"][m][c]["choice"] for m, c in ix] for r in scored], dtype=object)
    subsets = masks(scored)
    boots, n_videos = cluster_bootstrap(scores, scored, subsets)
    mean = {k: scores[mask].mean(axis=0) if mask.any() else np.full(len(ix), np.nan) for k, mask in subsets.items()}
    acc, paired, interaction, tierwise, overlaps, cross_errors, coverage = ([] for _ in range(7))

    def delta(values, model, new, old):
        return values[..., ix[model, new]] - values[..., ix[model, old]]

    for key, mask in subsets.items():
        scope, stratum = key
        if stratum == "OTHER":
            continue
        n = int(mask.sum())
        rows = scores[mask]
        labels = choices[mask]
        header = {"task": scope, "stratum": stratum, "n": n, "n_videos": n_videos[key]}
        orig = [r for r in base.values() if (scope == "ALL" or r["task"] == scope)
                and (stratum == "ALL" or history_density(r)[0] == stratum)]
        total_orig = sum(scope == "ALL" or r["task"] == scope for r in base.values())
        total_common = int(subsets[scope, "ALL"].sum())
        coverage.append({**header, "original_n": len(orig), "original_n_videos": len({r["video_id"] for r in orig}),
                         "excluded_n": len(orig) - n, "retention_pct": pct(n, len(orig)),
                         "original_share_pct": pct(len(orig), total_orig), "common_share_pct": pct(n, total_common)})
        for model in MODELS:
            acc.append({**header, "model": model, **{f"{c}_correct": int(rows[:, ix[model, c]].sum()) for c in LABELS},
                        **{f"{c}_pct": as_pp(mean[key][ix[model, c]]) for c in LABELS}})
            for new, old in CONTRASTS:
                paired.append({**header, "model": model, "contrast": f"{new}-{old}", "delta_pp": as_pp(delta(mean[key], model, new, old)),
                               **change_counts(rows[:, ix[model, new]], rows[:, ix[model, old]]),
                               **interval(delta(boots[key], model, new, old))})
            for group in (*combinations("BCD", 2), tuple("BCD")):
                indices = [ix[model, c] for c in group]
                wrong = rows[:, indices] == 0
                both = wrong.all(axis=1)
                any_wrong = wrong.any(axis=1)
                options = labels[:, indices]
                same = (options == options[:, :1]).all(axis=1) & np.isin(options[:, 0], list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
                overlaps.append({**header, "model": model, "conditions": "&".join(group),
                                 "joint_wrong": int(both.sum()), "any_wrong": int(any_wrong.sum()),
                                 "error_jaccard_pct": pct(both.sum(), any_wrong.sum()), "same_wrong_choice": int((both & same).sum()),
                                 "same_choice_pct_among_joint_wrong": pct((both & same).sum(), both.sum())})
        joint_delta = delta(mean[key], "qwen3", "C", "B") - delta(mean[key], "qwen25", "C", "B")
        joint_draw = delta(boots[key], "qwen3", "C", "B") - delta(boots[key], "qwen25", "C", "B")
        interaction.append({**header, "contrast": "qwen3(C-B)-qwen25(C-B)", "delta_pp": as_pp(joint_delta), **interval(joint_draw)})
        q3_a, q25_a = [rows[:, ix[m, "A"]] == 1 for m in MODELS]
        jointly_right = q3_a & q25_a
        for c in "BCD":
            q3_error = q3_a & (rows[:, ix["qwen3", c]] == 0)
            q25_error = q25_a & (rows[:, ix["qwen25", c]] == 0)
            both, either = q3_error & q25_error, q3_error | q25_error
            a1, a2 = labels[:, ix["qwen3", c]], labels[:, ix["qwen25", c]]
            same_choice = (a1 == a2) & np.isin(a1, list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            both_wrong = (rows[:, ix["qwen3", c]] == 0) & (rows[:, ix["qwen25", c]] == 0)
            same = both & same_choice
            cross_errors.append({**header, "condition": c, "both_A_correct": int(jointly_right.sum()),
                                 "both_wrong_regardless_of_A": int(both_wrong.sum()),
                                 "both_wrong_same_choice_regardless_of_A": int((both_wrong & same_choice).sum()),
                                 "qwen3_new_error": int(q3_error.sum()), "qwen25_new_error": int(q25_error.sum()),
                                 "qwen3_only_new_error": int((q3_error & ~q25_error).sum()),
                                 "qwen25_only_new_error": int((q25_error & ~q3_error).sum()),
                                 "both_new_error": int(both.sum()), "both_same_wrong_choice": int(same.sum()),
                                 "neither_new_error": int(n - either.sum()), "both_pct_among_jointly_A_correct": pct(both.sum(), jointly_right.sum()),
                                 "new_error_jaccard_pct": pct(both.sum(), either.sum())})
    for scope in SCOPES:
        left = (scope, "S3")
        for other in ("S1", "S2", "S4", "OTHER"):
            right = (scope, other)
            for model in MODELS:
                for new in "BCD":
                    draws = delta(boots[left], model, new, "A") - delta(boots[right], model, new, "A")
                    effect = delta(mean[left], model, new, "A") - delta(mean[right], model, new, "A")
                    tierwise.append({"task": scope, "model": model, "contrast": f"{new}-A", "comparison": f"S3-{other}",
                                     "n_s3": int(subsets[left].sum()), "n_comparison": int(subsets[right].sum()),
                                     "n_videos_s3": n_videos[left], "n_videos_comparison": n_videos[right],
                                     "delta_pp": as_pp(effect), **interval(draws)})
    return {"accuracy": acc, "paired_contrasts": paired, "qwen3_minus_qwen25_CminusB": interaction,
            "s3_contrasts": tierwise, "error_overlap": overlaps, "cross_model_new_errors": cross_errors, "fps_coverage": coverage}


def pct(a, b):
    return float(a * 100 / b) if b else None


def as_pp(value):
    return float(value * 100) if np.isfinite(value) else None


def f(value):
    return "—" if value is None else f"{value:.2f}"


def ci(row):
    return f"{f(row['delta_pp'])} [{f(row['ci95_low_pp'])}, {f(row['ci95_high_pp'])}]"


def report(path, tables, raw_variants, original_ab_variants, prose):
    all_paired = {(r["model"], r["stratum"], r["contrast"]): r for r in tables["paired_contrasts"] if r["task"] == "ALL"}
    all_acc = {(r["model"], r["stratum"]): r for r in tables["accuracy"] if r["task"] == "ALL"}
    all_cover = {r["stratum"]: r for r in tables["fps_coverage"] if r["task"] == "ALL"}
    models = {"qwen3": "Qwen3-VL", "qwen25": "Qwen2.5-VL"}
    text = ["# Exp-01 历史时序与证据利用诊断", "",
            "使用原有 740 道共同题及两模型各四组正式输出，未开展新推理。历史 FPS 由原 B 的首末两张历史帧实际 PTS 秒数计算，`31 / (末秒 − 首秒)`。每道题在所有条件、所有模型中使用同一层。S1 ≤0.10，S2 (0.10, 0.25]，S3 (0.25, 0.50]，S4 >0.50。", "",
            "95% 区间采用 10,000 次原视频簇配对自助重抽样，种子为 `20261210`。每次同时抽取 225 个原视频簇，再计算各组内差值。模型交互和分层差值均在同次重抽样内直接相减，保留共同题与共享视频的相关性。某层在重抽样中为空时，剔除对应的估计缺失抽次，CSV 记录有效次数。区间未做多重比较调整。", "",
            "## 1. 两模型交叉结果", "",
            "| 模型 | 层 | N | 原视频 | A % | B % | C % | D % | B−A [95% CI] | C−B [95% CI] | D−B [95% CI] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, name in models.items():
        for band in BINS:
            row = all_acc[model, band]
            text.append(f"| {name} | {band} | {row['n']} | {row['n_videos']} | "
                        + " | ".join(f(row[f"{c}_pct"]) for c in LABELS) + " | "
                        + " | ".join(ci(all_paired[model, band, c]) for c in ("B-A", "C-B", "D-B")) + " |")
    text += ["", "其余 C−A、D−A、各任务和每项四格配对转换见数据表。", "",
             "| 层 | 原 A/B 816 题 | 共同 740 题 | 排除 | 保留比例 |",
             "|---|---:|---:|---:|---:|"]
    for band in BINS:
        row = all_cover[band]
        text.append(f"| {band} | {row['original_n']} | {row['n']} | {row['excluded_n']} | {f(row['retention_pct'])}% |")
    text += ["", "### 直接配对的分组和模型差值", "",
             "S3 对比首先比较 B−A。单位为百分点，负值表示 S3 的 B−A 更低。`其他合并`按 S1/S2/S4 的题目合并计算，未对三层等权。", "",
             "| 模型 | S3−S1 | S3−S2 | S3−S4 | S3−其他合并 |", "|---|---:|---:|---:|---:|"]
    for model, name in models.items():
        rows = {r["comparison"]: r for r in tables["s3_contrasts"] if r["task"] == "ALL" and r["model"] == model and r["contrast"] == "B-A"}
        text.append(f"| {name} | " + " | ".join(ci(rows[f"S3-{c}"]) for c in ("S1", "S2", "S4", "OTHER")) + " |")
    text += ["", "| 层 | (Qwen3 C−B) − (Qwen2.5 C−B) [95% CI] |", "|---|---:|"]
    for row in tables["qwen3_minus_qwen25_CminusB"]:
        if row["task"] == "ALL":
            text.append(f"| {row['stratum']} | {ci(row)} |")
    text += ["", "### 错误与选项重合", "",
             "| 模型 | 条件交集 | 同时答错 | 答错且选同一错误选项 |", "|---|---|---:|---:|"]
    for row in tables["error_overlap"]:
        if row["task"] == row["stratum"] == "ALL":
            text.append(f"| {models[row['model']]} | {row['conditions']} | {row['joint_wrong']} | {row['same_wrong_choice']} |")
    text += ["", "下表的新增错误指该模型 A 答对、对应历史条件答错。每列都在同一批 740 题上计算，两模型 A 均正确的子群另在 CSV 给出。", "",
             "| 条件 | 仅 Qwen3 新增错 | 仅 Qwen2.5 新增错 | 两模型均新增错 | 且同一错误选项 |",
             "|---|---:|---:|---:|---:|"]
    for row in tables["cross_model_new_errors"]:
        if row["task"] == row["stratum"] == "ALL":
            text.append(f"| {row['condition']} | {row['qwen3_only_new_error']} | {row['qwen25_only_new_error']} | {row['both_new_error']} | {row['both_same_wrong_choice']} |")
    text += ["", "## 2. 原始输出", "",
             "| 模型 | 条件 | 原始输出数 | 去首尾空白后只有选项 | 选项加末尾标点 | 其他 | 官方与严格评分不一致 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for model, name in models.items():
        for label in LABELS:
            rows = [(style, disagree, n) for (m, c, style, _, disagree), n in raw_variants.items() if (m, c) == (model, label)]
            style = Counter()
            for k, _, n in rows:
                style[k] += n
            text.append(f"| {name} | {label} | {sum(style.values())} | {style['option_only']} | {style['option_with_final_punctuation']} | {style['other_output']} | {sum(n for _, d, n in rows if d)} |")
    full_opts = sum(n for (_, _, style, _, _), n in original_ab_variants.items() if style == "option_only")
    full_n = sum(original_ab_variants.values())
    text += ["", f"另外核对了原 816 题 Qwen3 A/B 的全部 {full_n} 条输出，其中 {full_opts} 条去首尾空白后只有选项。与上表重叠的记录不重复计为新增输出。"]
    if not prose:
        text += ["", "逐条检查未发现自发证据描述、推理过程、时间指代或历史状态引用。现有输出只能提供选项级行为证据，无法重建模型的解释过程。"]
    else:
        text += ["", "非标准输出原文单列于 `raw_output_other.jsonl`，需从原文本身判断内容。"]
    text += ["", "## 解释边界", "", "历史 FPS 分层基于观察到的采样跨度。层间的跨度、任务组成、题目和视频构成可同时变化。Qwen2.5 的 B/C 使用近似的等距模型时间网格。C 的 donor 可以跨题复用，区间按目标原视频聚类。时序事件解释仍是待验证假设。", "",
             "[各层各任务准确率](accuracy.csv) · [配对变化](paired_contrasts.csv) · [S3 直接差值](s3_contrasts.csv) · [模型配对差值](qwen3_minus_qwen25_CminusB.csv) · [错误重合](error_overlap.csv) · [跨模型新增错误](cross_model_new_errors.csv) · [覆盖变化](fps_coverage.csv) · [原始输出形式](raw_output_variants.csv)"]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, scored, variants, original_ab_variants, prose, provenance = records(args.root)
    tables = analyze(scored, base)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)
    for name, counts in (("raw_output_variants.csv", variants), ("qwen3_original_ab_raw_output_variants.csv", original_ab_variants)):
        write_csv(args.out / name, [{"model": m, "condition": c, "style": style, "raw_json": json.dumps(raw, ensure_ascii=False),
                                    "official_strict_disagree": disagree, "count": n}
                                   for (m, c, style, raw, disagree), n in counts.items()])
    jsonl(args.out / "raw_output_other.jsonl", prose)
    jsonl(args.out / "joint_scores.jsonl", scored)
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    report(args.out / "report.md", tables, variants, original_ab_variants, prose)
    print(json.dumps({**provenance, "other_outputs": len(prose)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
