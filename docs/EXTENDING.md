# 代码与扩展指南

从目录根部运行以下示例。命令使用 Bash，早期检查也可在 Windows 的 Python 环境运行。现有启动器按 Linux 的文件锁和单卡调度设计。

## 先找对入口

| 阶段 | 入口 | 输入与产物 |
| --- | --- | --- |
| 准备数据 | [`fetch.py`](../scripts/fetch.py)、[`extract.py`](../scripts/extract.py) | 固定版本下载校验清单 → 可续传文件、原始视频、提取记录 |
| 生成 A/B 清单 | [`prepare.py`](../scripts/prepare.py) | OVO 官方标注和原视频 → `samples.jsonl`、`admission.jsonl`、具体帧 PTS |
| 生成 C/D 清单 | [`prepare_supplementary.py`](../scripts/prepare_supplementary.py)、[`repair_fixed_boundary.py`](../scripts/repair_fixed_boundary.py) | A/B 清单和视频 → donor、D 的固定间隔历史、共同题、边界校验和文件摘要 |
| Qwen3 评测 | [`evaluate.py`](../scripts/evaluate.py)、[`evaluate_supplementary.py`](../scripts/evaluate_supplementary.py) | 同一套近期画面和问答模板，分别保存 A/B 和 C/D 原始结果 |
| 第二模型评测 | [`evaluate_abcd.py`](../scripts/evaluate_abcd.py) | 冻结的共同清单和 Qwen3 A/B 原帧审计基线 → 独立的 A/B/C/D 模型输出 |
| 资源与恢复 | [`gpu_wait.py`](../scripts/gpu_wait.py)、[`pipeline.py`](../scripts/pipeline.py)、[`supplementary_pipeline.py`](../scripts/supplementary_pipeline.py)、[`secondary_abcd_pipeline.py`](../scripts/secondary_abcd_pipeline.py) | 按显存和文件锁排队，分阶段验证并续跑。各管线的默认路径对应 OVO 参考实验 |
| 配对统计 | [`summarize.py`](../scripts/summarize.py)、[`summarize_supplementary.py`](../scripts/summarize_supplementary.py)、[`summarize_three_models.py`](../scripts/summarize_three_models.py) | 检查配对覆盖，输出分任务准确率、差值、对错翻转和原视频簇置信区间。联合脚本按原实验目录和三套格式做额外审计 |

`evaluate_qwen25_fixed.py` 和 `secondary_pipeline.py` 中还保留了独立的固定 1 Hz 对照。它的历史定义和结果目录独立于 B 的均匀历史协议。其他分析与可视化脚本读取已有结果，不是新模型或数据集的入口。

## 接入新数据集

1. 固定官方数据、标注、评测实现的版本。查看至少一种正常样本和边界样本，记录时间单位、播放原点、提问时刻含义、答案格式和原视频 ID。官方标注若没有可映射到原视频的提问时间，先报告协议限制。
2. 在单独模块实现标注读取和本数据集的提示与评分。复用 `prepare._scan_pts`、`prepare._select_frames` 和 `prepare.decode_manifest_frames` 的源视频处理，只要新数据的时间语义和这套输入规则相符。`evaluate.prompt_for` 和 `evaluate.official_score` 当前绑定 OVO；把选择新数据集提示与评分的逻辑接在调用处，保留 OVO 默认行为。题目不是选择题时单独定义答案结构和对应的官方评分，更新该入口的输出契约。
3. 写出规范化样本和覆盖清单。全量覆盖清单记录每个候选的 `eligible`、`excluded`、`input_unavailable` 或 `input_failure` 和原因。纳入规则在生成预测前冻结。加 C 时提前确定 donor 的候选池、类别、分辨率、匹配规则和固定种子；加 D 时验证真实帧满足目标上界和严格历史边界。若其他数据集缺少 donor 匹配所需的信息，单独记录限制。
4. 用小样本覆盖原视频时间基、缺件或时长边界，以及不同任务。检查统计分母和聚类 ID。报告新数据集的样本规模和差异，保持结果路径与 OVO 隔离。

| 清单字段 | 契约 |
| --- | --- |
| `sample_id`, `pair_id`, `video_id`, `video_path`, `task` | `pair_id` 是唯一且可用作文件名的稳定题目键；`video_id` 按原始视频标识，同一源视频剪出的题继续共用聚类键；`video_path` 指向可读原视频 |
| `question`, `options`, `ground_truth` | 原题与选项顺序；OVO 的 `ground_truth` 为大写选项字母 |
| `query_timestamp`, `video_time_base_fraction`, `timeline_origin_fraction`, `video_duration_seconds` | 秒与精确分数；源时间为 `pts × time_base − origin` |
| `recent_frames`, `history_frames`, `protocol` | 有序帧记录，每条含 `pts`、`time_seconds`、`target_seconds`；A 和 B 使用同一近期帧记录 |
| `c_eligible`, `d_eligible`, `donor`, `c_history_frames`, `d_history_frames` | C/D 扩展字段。donor 自带源路径和时间基；C 的 `model_time_seconds` 对齐 B 的历史时间槽 |

## 接入新模型

1. 先核实官方权重 ID、revision、视频接口和兼容依赖。新建 `abcd_<model>.py`，参考 [Qwen2.5](../scripts/abcd_qwen25.py) 与 [InternVL3](../scripts/abcd_internvl.py)。模块声明 `MODEL_ID`、`MODEL_REVISION`、`PROTOCOL` 和 `Adapter`，在 `evaluate_abcd.MODELS` 注册模型键。checkpoint 路径最后一段须为固定 revision。模型必须能在 `audit_only=True` 时仅加载 CPU 预处理所需内容。
2. 实现 `Adapter.prepare(prompt, frames, model_rows, sample, label)`，返回模型输入和可序列化的审计字典。审计至少包含 `actual_input_frame_count`、`actual_visual_token_count`、`recent_tensor_sha256`、`recent_grid` 和 `native_time`。从 Processor 的实际张量和网格核对帧数与 Token。记录模型内部补帧、分块和时间表示；标明只能表达标量 FPS 或帧序号等限制。
3. 实现 `Adapter.generate(payload, generation)`，返回原始字符串，使用相同配置独立跑每组。`evaluate_abcd.py` 当前只露出一张 CUDA 卡，保持它的检查与生成不在适配器里共享会话历史。需要多卡或不同协议时，新建运行入口，并单独完成一致性审计。
4. 用冻结的 `smoke.jsonl` 和对应正式 Qwen3 A/B 记录作为视觉来源审计基线。`--ab-dir` 中的 Qwen3 分数仅属于参考模型；新模型的 A/B/C/D 都自己生成。入口目前按 8/40/40/40 帧、5 倍视觉 Token 和 B/C 的原生时间相同进行审计。不满足时先查实际处理过程，并说明协议可比性。

现有原生时间口径如下。

| 模型 | 传给模型的时间表达 |
| --- | --- |
| Qwen3-VL | 按源 PTS 构造非均匀时刻，原生 2 帧时间分块；C 复用 B 的时间槽 |
| Qwen2.5-VL | A/D 使用名义 1 Hz；B/C 共用从 B 首尾时刻拟合的单一 FPS 等距网格，源 PTS 另存 |
| InternVL3 | 官方视频示例的逐帧序号与图像切块；真实源 PTS 仅用于追溯。使用独立的 Transformers 4.51.3 运行时 |

## 用 OVO-Bench 完成一次小规模检查

先安装小环境所需的 `numpy`、`tqdm`、`av`、`Pillow`。Qwen 推理另外需要 CUDA 版 PyTorch、Transformers 和 Accelerate。参考已用版本见 [`configs/exp01.json`](../configs/exp01.json)。InternVL3 使用 [`configs/internvl3-python-dependencies.txt`](../configs/internvl3-python-dependencies.txt) 所列额外固定依赖，放在独立环境，先核验官方 checkpoint 附带代码的版本。下载和调度需要 Linux、Git、curl 和可用的 `nvidia-smi`。图表需要 Matplotlib。

在新克隆中准备固定版 OVO 上游代码和标注。`OVO_UPSTREAM` 可指向可访问且提供该提交的 Git 镜像。已经准备好上游时，可从 `git -C upstream/OVO-Bench rev-parse HEAD` 开始校验。

```bash
set -e
OVO_REV=c34093f9a072d93f9e1c6b923446dfba71f4528e
OVO_UPSTREAM=${OVO_UPSTREAM:-https://github.com/JoeLeelyf/OVO-Bench.git}
git init upstream/OVO-Bench
git -C upstream/OVO-Bench fetch --depth=1 "$OVO_UPSTREAM" "$OVO_REV"
git -C upstream/OVO-Bench -c core.autocrlf=false checkout --detach FETCH_HEAD
test "$(git -C upstream/OVO-Bench rev-parse HEAD)" = "$OVO_REV"
printf '%s\n' 'dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97  upstream/OVO-Bench/data/ovo_bench_new.json' | sha256sum --check
```

上述 SHA-256 对应上游 Git 的 LF 字节。原实验副本使用 CRLF，对应摘要另存于 `configs/exp01.json`。两份 JSON 解析后的 1,640 条记录一致。

有共享数据或权重时，将 `VIDEO_ROOT` 和 `MODEL_PATH` 指向授权路径。自备时可用下列命令，在工作目录的 `data/` 和 `model/` 中保留已验证下载。`HF_MIRROR` 指向可用的 Hugging Face 镜像。下载脚本复用已收到的文件或字节范围，并据固定清单验证文件。已有共享缓存只读使用。下载及提取脚本前两条分别下载全部源视频分片和 Qwen3 权重，请按实际需求执行。

```bash
HF_MIRROR=${HF_MIRROR:-https://hf-mirror.com}
python scripts/fetch.py configs/ovo_hf_api.json data/OVO-Bench --dataset --mirror "$HF_MIRROR" --range-mib 128
python scripts/fetch.py configs/qwen3_hf_api.json model/Qwen3-VL-8B-Instruct --mirror "$HF_MIRROR" --range-mib 128
mkdir -p runs/ovo-download
python scripts/extract.py configs/ovo_hf_api.json upstream/OVO-Bench/data/ovo_bench_new.json \
  data/OVO-Bench runs/ovo-download/source_videos.jsonl
```

以下路径匹配自备下载的布局，也可通过已有环境变量替换。正式跑时把准备清单的 `--smoke-per-task 1` 改为 `0`，继续使用新的运行目录。CPU 审计和 GPU smoke 分目录落盘。

```bash
set -e
VIDEO_ROOT=${VIDEO_ROOT:-"$PWD/data/OVO-Bench/fec29e3385747b5642d995370143ba92d2819bd2/src_videos"}
MODEL_PATH=${MODEL_PATH:-"$PWD/model/Qwen3-VL-8B-Instruct/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"}
mkdir -p runs/ovo/qwen3
RUN_ROOT=$(mktemp -d "$PWD/runs/ovo/qwen3/smoke.XXXXXX")
python scripts/prepare.py --video-root "$VIDEO_ROOT" \
  --out-dir "$RUN_ROOT/manifest" --smoke-per-task 1
test -s "$RUN_ROOT/manifest/samples.jsonl"
CUDA_VISIBLE_DEVICES='' python scripts/evaluate.py --model-path "$MODEL_PATH" \
  --manifest "$RUN_ROOT/manifest/samples.jsonl" --output-dir "$RUN_ROOT/cpu-audit" \
  --stage smoke --audit-only

# GPU_LOCK_DIR 使用该服务器与其他 Exp-01 作业共用的锁目录。
# 仅在任务授权使用 GPU 时运行以下命令。
python scripts/gpu_wait.py --lock-dir "${GPU_LOCK_DIR:?请指定该机器共用的 GPU 锁目录}" -- \
  python scripts/evaluate.py --model-path "$MODEL_PATH" \
    --manifest "$RUN_ROOT/manifest/samples.jsonl" --output-dir "$RUN_ROOT/gpu-smoke" --stage smoke
```

对于已有的 OVO ABCD 参考输入，显式指定版本 v2 的 `smoke.jsonl`、正式 A/B 结果目录和模型路径。用 `evaluate_abcd.py --stage audit_only` 运行 CPU 审计；通过后用 `--stage smoke` 输出到另一目录。只有在审计通过时才提交 `formal_common.jsonl` 对应的正式运行。`prepare_supplementary.py` 默认生成 v1；生成新 v2 时以 `repair_fixed_boundary.derive` 为参考，严格处理等于 `t−8` 的末历史帧，派生目录与已有冻结清单分开。

## 审计、续跑与提交

- 使用原始 `video_id` 做聚类，计算同题差值和两种方向的翻转，分别给出任务表和宏、微平均。A/B 脚本默认 5,000 次聚类 bootstrap，ABCD 脚本默认 10,000 次，种子均为 `20261210`。不同数据集的聚类规则和汇总分母需在新配置中明确。
- 每题原始输出为每题一个 JSON，清单为每行一条 JSON 的 JSONL。每份输出保留原始响应、评分、配置、条件和模型输入审计。只在原目录恢复同一配置的运行。分片并行时按 `pair_id` 固定分片并各写独立目录，再检查结果键的重复、缺失和不一致。
- CPU 审计确认模型实际接收的帧和时间，GPU smoke 确认能生成合法答案、评测脚本能重读、以及显存和耗时。记录跳过或失败的题目及原因，然后才汇总完整配对。
- PR 描述写清数据和 checkpoint 版本、目标协议、测试命令、被检查的题目数、失败和限制。提交前查看 `git diff --staged --stat` 与 `git diff --check --staged`。基线提交可通过 `git show baseline-exp01-v1` 查回，已合并的错误用新 PR 回退。
