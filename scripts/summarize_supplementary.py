"""Summarize immutable A/B and new C/D scores on exactly the common cohort."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from evaluate import read_manifest
from prepare import TASKS
from summarize import write_csv


LABELS = ("A", "B", "C", "D")
SEED = 20261210
REPS = 10000


def load_scores(common, source):
    scores = {}
    for row in common:
        pair = row["pair_id"]
        record = json.loads((source / f"{pair}.json").read_text(encoding="utf-8"))
        audit = record.get("processor_audit_comparison")
        if record.get("run_status") != "formal" or not audit or not all(audit.values()):
            raise ValueError(f"Missing audited formal record for {pair}")
        values = {**record.get("ab_reference", {}).get("conditions", {}), **record["conditions"]}
        counts = [values[label]["official_score"] for label in LABELS]
        if any(v not in (0, 1) for v in counts):
            raise ValueError(f"Missing binary score for {pair}")
        scores[pair] = counts
    return scores


def bootstrap(cluster_scores, cluster_sizes, macro=False):
    """One draw per original source video, retaining its question set."""
    rng = np.random.default_rng(SEED)
    n_vids, n_tasks, _ = cluster_scores.shape
    weights = rng.multinomial(n_vids, np.full(n_vids, 1 / n_vids), REPS)
    counts = weights @ cluster_scores.reshape(n_vids, -1)
    counts = counts.reshape(REPS, n_tasks, len(LABELS))
    sizes = weights @ cluster_sizes
    if macro:
        keep = (sizes > 0).all(axis=1)
        means = (counts[keep] / sizes[keep, :, None]).mean(axis=1)
    else:
        means = counts.sum(axis=1) / sizes.sum(axis=1)[:, None]
    return means


def summarize_group(selected, scores, scope, task_axis):
    kind = "macro" if scope == "Real-Time Macro" else "micro" if scope == "Real-Time Micro" else "task"
    macro = kind == "macro"
    if not selected or (macro and {row["task"] for row in selected} != set(task_axis)):
        return {"scope": scope, "aggregation": kind, "n_pairs": len(selected)}, []
    vids = {video: i for i, video in enumerate(sorted({r["video_id"] for r in selected}))}
    task_indices = {task: i for i, task in enumerate(task_axis)}
    clustered = np.zeros((len(vids), len(task_axis), len(LABELS)), dtype=np.int64)
    sizes = np.zeros((len(vids), len(task_axis)), dtype=np.int64)
    pairs = np.array([scores[r["pair_id"]] for r in selected])
    for row, score in zip(selected, pairs, strict=True):
        index = (vids[row["video_id"]], task_indices[row["task"]])
        clustered[index] += score
        sizes[index] += 1
    fractions = (clustered.sum(axis=0) / sizes.sum(axis=0)[:, None]).mean(axis=0) if macro else pairs.mean(axis=0)
    boots = bootstrap(clustered, sizes, macro=macro)
    header = {"scope": scope, "aggregation": kind, "n_pairs": len(selected), "n_video_clusters": len(vids)}
    accuracy = {**header, **{f"{label}_pct": float(fractions[i] * 100) for i, label in enumerate(LABELS)}}
    if not macro:
        accuracy.update({f"{label}_correct": int(pairs[:, i].sum()) for i, label in enumerate(LABELS)})
    comparisons = []
    for a, b in combinations(range(len(LABELS)), 2):
        diff = 100 * (boots[:, b] - boots[:, a])
        lo, hi = np.percentile(diff, [2.5, 97.5]) if len(diff) else (None, None)
        entry = {**header, "comparison": f"{LABELS[b]}-{LABELS[a]}",
                 "delta_pp": float(100 * (fractions[b] - fractions[a])),
                 "ci95_low_pp": lo, "ci95_high_pp": hi, "bootstrap_draws": len(diff)}
        if not macro:
            entry.update(correct_correct=int(np.sum((pairs[:, a] == 1) & (pairs[:, b] == 1))),
                         correct_to_wrong=int(np.sum(pairs[:, a] > pairs[:, b])),
                         wrong_to_correct=int(np.sum(pairs[:, a] < pairs[:, b])),
                         wrong_wrong=int(np.sum((pairs[:, a] == 0) & (pairs[:, b] == 0))))
        comparisons.append(entry)
    return accuracy, comparisons


def summarize(admission_file, manifest, raw, out, model=None, native_description=None):
    admitted = list(read_manifest(admission_file))
    common = list(read_manifest(manifest))
    common_ids = {r["pair_id"] for r in common}
    if len(common_ids) != len(common) or common_ids != {r["pair_id"] for r in admitted if r["c_eligible"] and r["d_eligible"]}:
        raise ValueError("Common manifest disagrees with frozen admission")
    scores = load_scores(common, raw)
    results, contrasts, coverage, exclusions = [], [], [], []
    for scope in (*TASKS, "Real-Time Micro", "Real-Time Macro"):
        groups = common if scope.startswith("Real-Time") else [r for r in common if r["task"] == scope]
        row, differences = summarize_group(groups, scores, scope, TASKS if scope.startswith("Real-Time") else (scope,))
        results.append(row)
        contrasts.extend(differences)
    for scope in (*TASKS, "All"):
        rows = [r for r in admitted if scope == "All" or r["task"] == scope]
        valid = [r for r in rows if r["pair_id"] in common_ids]
        coverage.append({"scope": scope, "canonical_ab_pairs": len(rows),
                         "C_eligible": sum(r["c_eligible"] for r in rows), "D_eligible": sum(r["d_eligible"] for r in rows),
                         "common_abcd_pairs": len(valid), "target_video_clusters": len({r["video_id"] for r in valid}),
                         "unique_c_donor_videos": len({r["donor"]["video_id"] for r in valid})})
        for label in ("c", "d"):
            reasons = Counter(r[f"{label}_exclusion"] for r in rows if not r[f"{label}_eligible"])
            exclusions.extend({"scope": scope, "condition": label.upper(), "reason": reason, "count": n}
                              for reason, n in sorted(reasons.items()))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("accuracy.csv", results), ("paired_contrasts.csv", contrasts),
                       ("coverage.csv", coverage), ("exclusions.csv", exclusions)]:
        write_csv(out / name, rows)
    lines = [f"# {model or 'Qwen3-VL'} 历史对照补充实验", "",
             "A 仅近期 8 帧。B 加入原视频的全历史均匀 32 帧。C 加入匹配的其他视频 32 帧并沿用 B 的时间标签。D 加入原视频在近期之前名义 1 Hz 的历史 32 帧。",
             native_description or "A、B 直接引用原始结果。", "下表使用四条件共同合格的同一批题。", "",
             "| 任务 | N | A (%) | B (%) | C (%) | D (%) |", "|---|---:|---:|---:|---:|---:|"]
    for row in results:
        cells = [f"{row[f'{label}_pct']:.2f}" if f"{label}_pct" in row else "—" for label in LABELS]
        lines.append(f"| {row['scope']} | {row['n_pairs']} | {' | '.join(cells)} |")
    lines.extend(["", "[覆盖和视频数](coverage.csv) · [排除原因](exclusions.csv) · [全部配对差异与转换](paired_contrasts.csv)", "",
                  "配对差值取后一条件减前一条件，单位为百分点。置信区间按题目的原始视频聚类，使用 10,000 次配对重抽样，种子为 20261210。C 的 donor 可跨题复用，存在额外相关性。任务与对比的区间未做多重比较校正。", "",
                  "B/D 同时改变历史画面内容、跨度和采样间隔，差异不能单独归因于 FPS。C/B 改变历史视频来源，匹配维度和来源均保存在冻结清单。"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--native-description")
    args = parser.parse_args()
    summarize(args.admission, args.manifest, args.raw_dir, args.out, args.model, args.native_description)
