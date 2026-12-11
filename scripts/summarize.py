"""Summarize paired Exp-01 OVO-Bench runs.

Input is JSONL, a JSON file, or a directory of paired JSON records with
``conditions: {A: {...}, B: {...}}``. See --help and README output for fields.
Only formal, eligible pairs with both official scores contribute to estimates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

LOCAL_PLOT_PACKAGES = Path(__file__).resolve().parents[1] / ".plot-deps"
if LOCAL_PLOT_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PLOT_PACKAGES))

TASKS = ["OJR", "OCR", "ACR", "ATR", "STU", "FPD"]
OPTIONAL = ["EPM", "ASI", "HLD"]
REALTIME = TASKS[:]


def read_rows(path):
    rows = []
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    for source in files:
        content = source.read_text(encoding="utf-8-sig")
        if source.suffix.lower() == ".json":
            parsed = json.loads(content)
            records = parsed if isinstance(parsed, list) else [parsed]
        else:
            records = (json.loads(line) for line in content.splitlines() if line.strip())
        for obj in records:
            if "conditions" in obj:
                for cond, result in obj["conditions"].items():
                    rows.append({**obj, **result, "condition": cond})
            else:
                rows.append(obj)
    return rows


def normalize(rows):
    out = []
    for r in rows:
        x = dict(r)
        x["condition"] = str(x.get("condition", "")).upper()
        if x["condition"] in ("SHORT", "A"):
            x["condition"] = "A"
        elif x["condition"] in ("LONG", "B"):
            x["condition"] = "B"
        x["task"] = str(x.get("task", "")).upper()
        if "official_score" not in x:
            x["official_score"] = x.get("score")
        if "eligible" not in x:
            x["eligible"] = True
        x["eligible"] = str(x["eligible"]).lower() not in ("false", "0", "no")
        x["run_status"] = str(x.get("run_status", "formal")).lower()
        out.append(x)
    return out


def num(v):
    try:
        return float(v) if v is not None and v != "" else None
    except (TypeError, ValueError):
        return None


def is_formal(x):
    return x["run_status"] in ("formal", "complete", "completed")


def boot_ci(pairs, reps, seed):
    """Cluster bootstrap: resample video IDs; retain all tasks/pairs per ID."""
    vids = sorted({p["video_id"] for p in pairs})
    if not vids:
        return None, None
    byvid = defaultdict(list)
    for p in pairs:
        byvid[p["video_id"]].append(p)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sampled = [rng.choice(vids) for _ in vids]
        sample = [p for vid in sampled for p in byvid[vid]]
        vals.append(100 * sum(p["delta"] for p in sample) / len(sample))
    vals.sort()
    return vals[int(.025 * (len(vals)-1))], vals[int(.975 * (len(vals)-1))]


def boot_macro_ci(pairs, tasks, reps, seed):
    vids = sorted({p["video_id"] for p in pairs})
    byvid = defaultdict(list)
    for p in pairs: byvid[p["video_id"]].append(p)
    rng = random.Random(seed); vals=[]
    for _ in range(reps):
        sample=[p for vid in (rng.choice(vids) for _ in vids) for p in byvid[vid]]
        means=[sum(p["delta"] for p in sample if p["task"]==t)/sum(1 for p in sample if p["task"]==t) for t in tasks if any(p["task"]==t for p in sample)]
        if means: vals.append(100*sum(means)/len(means))
    vals.sort()
    return (vals[int(.025*(len(vals)-1))], vals[int(.975*(len(vals)-1))]) if vals else (None,None)


def summarize_group(pairs, reps, seed):
    a = [p["A"] for p in pairs]; b = [p["B"] for p in pairs]
    n = len(pairs)
    mean_a = sum(a)/n if n else None
    mean_b = sum(b)/n if n else None
    d = sum(p["delta"] for p in pairs)/n if n else None
    lo, hi = boot_ci(pairs, reps, seed) if n else (None, None)
    return {"n_pairs": n, "n_video_clusters": len({p["video_id"] for p in pairs}),
            "accuracy_A": mean_a, "accuracy_B": mean_b,
            "delta_B_minus_A_pp": 100*d if d is not None else None,
            "relative_change_percent": 100*d/mean_a if d is not None and mean_a else None,
            "delta_ci95_low_pp": lo, "delta_ci95_high_pp": hi}


def write_csv(path, records):
    if not records:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        fields=list(dict.fromkeys(k for row in records for k in row))
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Evaluator JSONL, JSON, or a directory of paired JSON files")
    ap.add_argument("--admission", type=Path)
    ap.add_argument("--model", help="Model label for zero-result coverage reports")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()
    rows = normalize(read_rows(args.input))
    admissions=[]
    if args.admission:
        admissions=read_rows(args.admission)
        admitted_ids={str(x.get("pair_id") or f"ovo-{x.get('sample_id')}") for x in admissions if x.get("status")=="eligible"}
        existing={str(r.get("pair_id")) for r in rows}
        for x in admissions:
            if x.get("status")=="eligible" and str(x.get("pair_id") or f"ovo-{x.get('sample_id')}") not in existing:
                for cond in ("A","B"):
                    rows.append({**x,"pair_id":x.get("pair_id") or f"ovo-{x.get('sample_id')}","condition":cond,"run_status":"pending","eligible":True,"official_score":None})
    args.out.mkdir(parents=True, exist_ok=True)
    allpairs, pairing_issues = [], []
    versions=set()
    seen=set()
    for (model, task, pair_id), grp in _group(rows, lambda x: (x.get("model", "unknown"), x["task"], x.get("pair_id"))):
        condition_names=[r["condition"] for r in grp]
        if len(condition_names)!=len(set(condition_names)):
            pairing_issues.append({"model":model,"task":task,"pair_id":pair_id,"issue":"duplicate condition rows; run mixing suspected"}); continue
        by = {r["condition"]: r for r in grp}
        if not pair_id or "A" not in by or "B" not in by:
            pairing_issues.append({"model": model, "task": task, "pair_id": pair_id, "issue": "missing pair_id or A/B"}); continue
        ra, rb = by["A"], by["B"]
        versions.add((str(ra.get("model_revision", "unknown")),str(ra.get("protocol", "unknown"))))
        identity=(str(model),str(task),str(pair_id))
        if identity in seen:
            raise ValueError(f"Duplicate pair mixes/repeats run records: {identity}")
        seen.add(identity)
        if not (is_formal(ra) and is_formal(rb)):
            continue
        if not (ra["eligible"] and rb["eligible"]):
            continue
        a, b = num(ra.get("official_score")), num(rb.get("official_score"))
        if a is None or b is None:
            continue
        vid = str(ra.get("video_id") or rb.get("video_id") or "missing:"+str(pair_id))
        allpairs.append({"model": model, "task": task, "pair_id": str(pair_id), "video_id": vid,
                         "A": a, "B": b, "delta": b-a,
                         "strict_A": num(ra.get("strict_parse_score")), "strict_B": num(rb.get("strict_parse_score")),
                         "raw_A": ra.get("raw_response", ""), "raw_B": rb.get("raw_response", ""),
                         "pred_A":ra.get("parsed_letter"),"pred_B":rb.get("parsed_letter"),
                         "gold": rb.get("gold", ra.get("gold", "")), "video_path":ra.get("video_path",""),
                         "question":ra.get("question",""), "options":ra.get("options",[]),
                         "frames_A":ra.get("recent_frames",[]), "frames_B":ra.get("history_frames",[]) + ra.get("recent_frames",[])})
    if len(versions)>1:
        raise ValueError(f"Input mixes model revisions/protocols; analyze separately: {sorted(versions)}")
    # Each task/model and aggregate estimand. Real-Time macro averages task rates;
    # micro pools paired items. Both bootstrap the shared original video cluster.
    summary = []
    models = sorted({p["model"] for p in allpairs})
    if not models and args.model:
        models=[args.model]
    for model in models:
        for task in TASKS + OPTIONAL:
            pp = [p for p in allpairs if p["model"] == model and p["task"] == task]
            if pp:
                summary.append({"model": model, "scope": task, "aggregation": "task", **summarize_group(pp, args.bootstrap, args.seed)})
        pp = [p for p in allpairs if p["model"] == model and p["task"] in REALTIME]
        if pp:
            complete_six=all(any(p["task"]==t for p in pp) for t in REALTIME)
            micro = summarize_group(pp, args.bootstrap, args.seed)
            task_means = [sum(p["delta"] for p in pp if p["task"] == t)/sum(1 for p in pp if p["task"] == t) for t in REALTIME if any(p["task"] == t for p in pp)]
            micro.update({"delta_B_minus_A_pp": 100*sum(p["delta"] for p in pp)/len(pp)})
            summary.append({"model": model, "scope": "Real-Time", "aggregation": "micro", "coverage":"complete" if complete_six else "partial", **micro})
            # Macro CI uses one equally weighted task delta within each resampled cluster replicate.
            mlo,mhi=boot_macro_ci(pp, REALTIME, args.bootstrap, args.seed)
            task_a=[sum(p["A"] for p in pp if p["task"]==t)/sum(1 for p in pp if p["task"]==t) for t in REALTIME if any(p["task"]==t for p in pp)]
            task_b=[sum(p["B"] for p in pp if p["task"]==t)/sum(1 for p in pp if p["task"]==t) for t in REALTIME if any(p["task"]==t for p in pp)]
            ma=sum(task_a)/len(task_a) if task_a else None; mb=sum(task_b)/len(task_b) if task_b else None
            summary.append({"model": model, "scope": "Real-Time", "aggregation": "macro", "coverage":"complete" if complete_six else "partial",
                            "n_pairs": len(pp), "n_video_clusters": len({p["video_id"] for p in pp}), "accuracy_A": ma, "accuracy_B": mb,
                            "delta_B_minus_A_pp": 100*(mb-ma) if ma is not None else None,
                            "relative_change_percent": 100*(mb-ma)/ma if ma else None,
                            "delta_ci95_low_pp": mlo if complete_six else None, "delta_ci95_high_pp": mhi if complete_six else None})
    # Transition counts per model/task, correct/incorrect in each condition.
    transitions=[]
    for model in models:
        model_pairs = [p for p in allpairs if p["model"] == model]
        scopes = _group(model_pairs, lambda p: p["task"])
        for task, ps in list(scopes) + [("Real-Time micro", [p for p in model_pairs if p["task"] in REALTIME])]:
            if not ps:
                continue
            cc=sum(p["A"]>=.5 and p["B"]>=.5 for p in ps); cw=sum(p["A"]>=.5 and p["B"]<.5 for p in ps)
            wc=sum(p["A"]<.5 and p["B"]>=.5 for p in ps); ww=sum(p["A"]<.5 and p["B"]<.5 for p in ps)
            transitions.append({"model":model,"task":task,"n":len(ps),"CC":cc,"CW":cw,"WC":wc,"WW":ww,
                                "net_WC_minus_CW":wc-cw,"net_rate_WC_minus_CW":(wc-cw)/len(ps) if ps else None,
                                "CC_rate":cc/len(ps) if ps else None,"CW_rate":cw/len(ps) if ps else None,
                                "WC_rate":wc/len(ps) if ps else None,"WW_rate":ww/len(ps) if ps else None})
    write_csv(args.out/"summary.csv", summary); write_csv(args.out/"transitions.csv", transitions)
    write_csv(args.out/"pairing_issues.csv", pairing_issues)
    formal_pairs={(p["model"],p["task"],p["pair_id"]) for p in allpairs}
    cov=[]
    for task in sorted({r["task"] for r in rows}):
        subset=[r for r in rows if r["task"]==task]
        cov.append({"task":task,"raw_condition_rows":len(subset),"formal_condition_rows":sum(is_formal(r) for r in subset),
                    "eligible_condition_rows":sum(r["eligible"] for r in subset),
                    "pending_or_incomplete_rows":sum(not is_formal(r) for r in subset),
                    "ineligible_rows":sum(not r["eligible"] for r in subset),
                    "included_pairs":sum(1 for k in formal_pairs if k[1]==task)})
    write_csv(args.out/"coverage.csv",cov)
    if admissions:
        adm_counts=Counter(x.get("status","unknown") for x in admissions)
        write_csv(args.out/"admission_coverage.csv",[{"status":k,"count":v} for k,v in sorted(adm_counts.items())])
        write_csv(args.out/"admission_status.csv", admissions)
        inference_by_id=defaultdict(list)
        for r in rows: inference_by_id[str(r.get("pair_id"))].append(r)
        statuses_out=[]
        for a in admissions:
            pid=str(a.get("pair_id") or f"ovo-{a.get('sample_id')}")
            rr=inference_by_id.get(pid,[])
            statuses_out.append({"pair_id":pid,"sample_id":a.get("sample_id"),"task":a.get("task"),"video_id":a.get("video_id"),
                                 "video_path":a.get("video_path"),"admission_status":a.get("status"),"admission_reason":a.get("reason"),
                                 "inference_status":";".join(sorted({str(x.get("run_status")) for x in rr})) if rr else ("pending" if a.get("status")=="eligible" else "not_run_ineligible")})
        write_csv(args.out/"pair_status.csv",statuses_out)
        def quantiles(vals):
            vals=sorted(v for v in vals if v is not None and math.isfinite(v))
            if not vals: return {"n_finite":0,"min":None,"p25":None,"median":None,"p75":None,"max":None}
            def q(p):
                ix=(len(vals)-1)*p; lo=int(ix); hi=min(lo+1,len(vals)-1)
                return vals[lo]+(vals[hi]-vals[lo])*(ix-lo)
            return {"n_finite":len(vals),"min":vals[0],"p25":q(.25),"median":q(.5),"p75":q(.75),"max":vals[-1]}
        distribution=[]
        for task in sorted({str(x.get("task","")) for x in admissions}):
            subset=[x for x in admissions if str(x.get("task",""))==task]
            for field,label in (("query_timestamp","query_timestamp_seconds"),("video_duration_seconds","video_duration_seconds")):
                distribution.append({"task":task,"measure":label,"n_rows":len(subset),**quantiles([num(x.get(field)) for x in subset])})
        write_csv(args.out/"admission_distributions.csv",distribution)
    strict=[]
    for model in models:
        for task in sorted({p["task"] for p in allpairs if p["model"]==model}):
            pp=[p for p in allpairs if p["model"]==model and p["task"]==task and p["strict_A"] is not None and p["strict_B"] is not None]
            if pp:
                strict.append({"model":model,"task":task,"n_pairs":len(pp),"strict_accuracy_A":sum(p["strict_A"] for p in pp)/len(pp),
                               "strict_accuracy_B":sum(p["strict_B"] for p in pp)/len(pp),
                               "strict_delta_B_minus_A_pp":100*sum(p["strict_B"]-p["strict_A"] for p in pp)/len(pp)})
    write_csv(args.out/"optional_strict_parse.csv",strict)
    # Plot only observed formal paired results, with cluster-bootstrap intervals.
    figdir=args.figures
    if figdir: figdir.mkdir(parents=True,exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        plotted=[r for r in summary if r["aggregation"]=="task" and r["delta_B_minus_A_pp"] is not None]
        if plotted:
            labels=[f'{r["model"]} · {r["scope"]}' for r in plotted]
            vals=[r["delta_B_minus_A_pp"] for r in plotted]
            lo=[v-(r["delta_ci95_low_pp"] if r["delta_ci95_low_pp"] is not None else v) for v,r in zip(vals,plotted)]
            hi=[(r["delta_ci95_high_pp"] if r["delta_ci95_high_pp"] is not None else v)-v for v,r in zip(vals,plotted)]
            ax.errorbar(vals, range(len(vals)), xerr=[lo,hi], fmt='o', capsize=3, color='#235789')
            ax.set_yticks(range(len(vals)), labels); ax.axvline(0,color='#555',lw=1)
            ax.set_xlabel('B − A accuracy change (percentage points; cluster bootstrap 95% CI)')
            ax.set_title('Exp-01 paired accuracy differences'); ax.grid(axis='x',alpha=.2)
            fig.tight_layout(); fig.savefig((figdir or args.out)/"delta_ci95.png",dpi=180); plt.close(fig)
        else: plt.close(fig)
    except ImportError:
        pass
    # Example-level transition audit, including raw generations, is persisted for review.
    codes=lambda p: ("C" if p["A"]>=.5 else "W")+("C" if p["B"]>=.5 else "W")
    examples=[{"model":p["model"],"task":p["task"],"pair_id":p["pair_id"],"video_id":p["video_id"],"video_path":p["video_path"],"transition":codes(p),"A_score":p["A"],"B_score":p["B"],"gold":p["gold"],"prediction_A":p["pred_A"],"prediction_B":p["pred_B"],"raw_A":p["raw_A"],"raw_B":p["raw_B"],"question":p["question"],"options":p["options"],"frames_A":p["frames_A"],"frames_B":p["frames_B"]} for p in allpairs]
    write_csv(args.out/"transition_examples.csv", examples)
    for code in ("CW","WC","WW"):
        with (args.out/f"{code.lower()}_examples.jsonl").open("w",encoding="utf-8") as f:
            for ex in examples:
                if ex["transition"]==code: f.write(json.dumps(ex,ensure_ascii=False)+"\n")
    statuses=Counter(r["run_status"] for r in rows); total=Counter(r["task"] for r in rows)
    report=["# Exp-01 OVO 历史干扰分析", "", "A=短上下文；B=长上下文。主分析严格采用官方评分。Δ=B−A，以百分点（pp）报告；相对变化单独报告为相对于 A 准确率的百分比。仅纳入具备官方双条件结果的合格正式样本。", "", "## 覆盖情况", "", f"原始条件记录：{len(rows)}；正式完成条件记录：{sum(v for k,v in statuses.items() if k in ('formal','complete','completed'))}；待运行、不完整及其他：{sum(v for k,v in statuses.items() if k not in ('formal','complete','completed'))}。", "", "分析模型标签："+(args.model or (", ".join(models) if models else "尚无已观测模型结果")), "", "按任务的原始记录："+", ".join(f"{k} {v}" for k,v in sorted(total.items())), "", "详见 `coverage.csv`、`admission_coverage.csv`、`admission_distributions.csv` 与 `pair_status.csv`，其中保留各样本的合格/排除/不可用状态、原因和待推理 ID，并汇总查询时刻及有限视频时长的分布。缺少推理的实验行仅计入覆盖，不会被当成真实结果。", "", "## 实际结果", "", "以下数值只来自已观测的正式配对样本。", "", "| 模型 | 范围 | 汇总 | 覆盖 | n配对 | 视频簇数 | A准确率 | B准确率 | Δ (pp) | 相对变化 (%) | 簇自助法95% CI (pp) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for z in summary:
        def fmt(v): return "—" if v is None else f"{v:.3f}" if isinstance(v,float) else str(v)
        report.append("| "+" | ".join(fmt(z.get(k)) for k in ("model","scope","aggregation","coverage","n_pairs","n_video_clusters"))+" | "+fmt(z.get("accuracy_A")*100 if z.get("accuracy_A") is not None else None)+"% | "+fmt(z.get("accuracy_B")*100 if z.get("accuracy_B") is not None else None)+"% | "+fmt(z.get("delta_B_minus_A_pp"))+" | "+fmt(z.get("relative_change_percent"))+" | "+fmt(z.get("delta_ci95_low_pp"))+"–"+fmt(z.get("delta_ci95_high_pp"))+" |")
    report += ["", "Real-Time 宏平均对 OJR、OCR、ACR、ATR、STU、FPD 六项任务等权平均；只有六项均有观测任务结果时才报告完整宏平均 CI。微平均按样本合并。区间按原始 video_id 聚类，并在每次重采样中保留跨任务共享视频簇。详见 `summary.csv`。`optional_strict_parse.csv` 是独立的严格解析诊断，不替代官方评分。", "", "## 配对转移与错误例", "", "`transitions.csv` 列出 CC/CW/WC/WW 数量、比例及净变化（WC−CW）。`cw_examples.jsonl`、`wc_examples.jsonl`、`ww_examples.jsonl` 含完整视频路径、原始问题/选项、模型预测、帧时间戳及输入帧记录。", "", "## 解释", "", "FPD 是未来预测准确率；描述结果时应称为预测表现，不据此声称因果机制。", ""]
    (args.out/"report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {args.out}; eligible formal paired observations: {len(allpairs)}")


def _group(items, key):
    d=defaultdict(list)
    for x in items: d[key(x)].append(x)
    return d.items()

if __name__ == "__main__": main()
