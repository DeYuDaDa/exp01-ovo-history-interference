# Exp-01 · 视频模型历史视觉上下文对照

同一题使用相同的近期 8 帧、题目和评分，比较加入历史后模型的回答变化。当前实现以 OVO-Bench 为参考，包含 Qwen3-VL、Qwen2.5-VL 和 InternVL3 的输入、审计、推理和配对汇总代码。

**接手或委托 agent 时，把 [AGENTS.md](AGENTS.md) 发给协作者。** 具体的扩展接口、运行命令和验收项见[代码与扩展指南](docs/EXTENDING.md)。

| 条件 | 送给模型的画面 |
| --- | --- |
| A | 提问前 8 秒内的 8 张近期帧 |
| B | 同视频早于 `t−8` 的历史区间内均匀取 32 张，再接 A 的 8 帧 |
| C | 另一视频的 32 帧，放进 B 的模型时间槽，再接 A 的 8 帧 |
| D | 同视频历史区间末端约 32 秒按名义 1 Hz 取 32 张，全部严格早于 `t−8`，再接 A 的 8 帧 |

对比 `B−A` 表示 B 准确率减 A 准确率，单位是百分点。C 的真实来源时间与模型时间槽分开记录。模型的原生时间表达可以不同。六个实时子任务中的 FPD 衡量未来预测。

## 克隆后先验证本地代码

```bash
python -m unittest discover -s tests -v
python scripts/prepare.py --help
python scripts/evaluate.py --help
```

快速检查使用 Python 3.10+ 和合成时间戳，无需 GPU、视频或权重。实际评测建议使用 Linux 独立环境。数据、权重、既有推理输出、标注清单和运行日志按[指南](docs/EXTENDING.md#用-ovo-bench-完成一次小规模检查)单独准备。

## 来源与版本

[`configs/exp01.json`](configs/exp01.json) 记录数据、权重和推理实验版本。`configs/*_hf_api.json` 提供下载所需的固定版本和文件校验信息。OVO 的问答模板和评分函数从固定提交调用。SimpleStream 提供参考，本项目中的 B 使用直接历史采样。 [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench/tree/c34093f9a072d93f9e1c6b923446dfba71f4528e) · [官方数据](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/tree/fec29e3385747b5642d995370143ba92d2819bd2) · [SimpleStream](https://github.com/EvolvingLMMs-Lab/SimpleStream/tree/be227ee8ce90a258b286a34161688c2a59eeeadb) · [InternVL 视频接口](https://huggingface.co/OpenGVLab/InternVL3-8B/tree/853e3a797a661694b1b8ece0cb72dc2b23e3dac9)
