# RAPS 中文使用说明

[论文](https://arxiv.org/abs/2612.12491) · [代码索引](../README.md) · [原实验对应关系和验证](verification.md) · [完整命令与数据格式](reproduction.md)

论文版用同一条风险曲线的共享斜率，针对不同题目预测不同的基础风险。每道题开始前选一次间距，候选为 500、1,000、…、8,000 token，取预测风险不高于 3% 的最短间距。没有满足条件的间距时选 8,000。主推理每到一个检查点就生成一个独立短答案。相邻两次有效答案一致时提交，无法解析或触顶的短答案会打断连续性。代码任务比较两次解题计划的语义，通过后再生成代码。

## 在原工程里运行

在原工程根目录打开终端。以 Qwen3.5-27B 的 GPTQ 版 GPQA 为例，下面这段仅读取现有题目和特征，再用随代码提供的分类头重新选距，无需 GPU。

```bash
conda activate hif4
export HIF4_ROOT="$PWD"
export HF_HOME=/root/data/.cache/huggingface
cd RAPS
RUN=runs/qwen27-gpqa
CKPT="$HIF4_ROOT/QModel/Qwen3.5-27B-MXFP4-GPTQ-W4-QDQ"
scripts/run.sh archive --root "$HIF4_ROOT" --task gpqa_diamond --model qwen35_27b --quantization gptq --run "$RUN"
scripts/run.sh schedule --model qwen35_27b --quantization gptq --run "$RUN"
```

检查 `$RUN/predictions.json` 中的 `gap` 和 16 个风险值。接下来的命令会真正启动两卡在线推理，示例中的卡号要按实际空闲情况选择。

```bash
export CUDA_VISIBLE_DEVICES=0,1
scripts/run.sh online --run "$RUN" --checkpoint "$CKPT"
scripts/run.sh strict --run "$RUN" --checkpoint "$CKPT"
```

每个配置使用单独的 `--run` 目录。查看 `strict.json` 中的自动严格评分和总生成量，逐题检查可读 `details.jsonl`、`probes.jsonl` 和 `generations.jsonl.gz`。模型自然输出时只评分思考结束后的提交内容，提前停止时评分实际提交的短答案。代码任务以测试执行结果为准，务必在无敏感数据、断网的隔离环境中运行。

## 更换模型和数据

- 其他量化权重在原工程的 `volume_share2/Qmodel/` 下，目录名是模型名加 `-MXFP4-GPTQ-W4A4-G32` 或 `-MXFP4-AWQ-W4A4-G32`。选距和推理要使用同一模型及量化版本。模型标识见[首页](../README.md)。
- Ministral 的每条带 `--checkpoint` 的命令还需传 `--system-prompt`，指向 BF16 模型原始的 `SYSTEM_PROMPT.txt`。路径示例见[验证命令](verification.md)。
- 单任务示例便于检查流程。对齐主表时还要保留原批次组成和请求顺序，特别是 GPTQ 的 GLM 数学两项，详见[批次说明](reproduction.md#original-archive-entry-points)。
- 在独立机器上使用时先配置[推理后端](../backend/README.md)，用首页的 `prepare` 和 `features` 从自己的题目创建输入。仅当原工程存档可用时才调用 `archive`。

## 复核论文数据

重新训练分类头可复用原校准标签和特征。下面只训练小分类头，最后逐字节比较保存的参数文件。

```bash
CAL="$HIF4_ROOT/output/calibration800_dense_grid_20261030/calibration/qwen35_27b"
scripts/run.sh train --run runs/refit --labels "$CAL/labels.jsonl" --features "$CAL/features.npz"
cmp runs/refit/head.json raps/heads/gptq/qwen35_27b.json
```

固定间距与 RAPS 的对照消融在同一批 Vanilla 轨迹上离线回放。以下命令直接读完整的间距缓存，不会启动模型。主表 RAPS 单独使用在线推理结果，两种实验应分开报告。

```bash
CACHE="$HIF4_ROOT/volume_share2/experiments/probe_full_questions_20261113/qwen35_27b/details.jsonl"
scripts/run.sh replay "$CACHE"
scripts/run.sh analyze "$CACHE"
```
