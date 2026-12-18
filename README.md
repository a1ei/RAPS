<h1 align="center">RAPS</h1>

<p align="center">
  <strong>Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.12491"><img alt="arXiv 2612.12491" src="assets/badges/arxiv.svg"></a>
  <a href="#quick-start"><img alt="Python 3.11" src="assets/badges/python.svg"></a>
  <a href="backend/README.md"><img alt="vLLM 0.19.1" src="assets/badges/vllm.svg"></a>
  <a href="#supported-experiments"><img alt="MXFP4 W4A4" src="assets/badges/mxfp4.svg"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.12491"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/reproduction.md">Reproduction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="docs/quickstart_zh.md">中文指南</a>
</p>

<p align="center">
  <a href="assets/raps-overview.svg"><img src="assets/raps-overview.svg" width="100%" alt="RAPS overview. Calibration teaches a risk estimator to select one probe interval per question. The model checks its answer at that interval and stops when two consecutive answers agree."></a>
</p>

**When should a reasoning model check its answer?** Check too soon and the model can repeat a mistake. Wait too long and it may spend thousands of tokens on a problem it has already solved. RAPS learns how far apart to place the checks for each question.

In [Figure 3](https://arxiv.org/html/2612.12491v1#S1.F3), the first two probes disagree about the price of a pen (`$1.00` → `$0.50`). The third confirms `$0.50`, so RAPS submits that answer. Each probe runs on a separate branch and leaves the main reasoning trace untouched.

## Results

We compare RAPS with vanilla greedy decoding on the same **four W4A4 models** across **six benchmarks**. Each model–benchmark pair has equal weight. Token counts include all probe outputs.

| Quantization | Mean accuracy gain | Mean token savings | Higher accuracy **and** fewer tokens |
|:---|---:|---:|---:|
| [GPTQ · Table 1](https://arxiv.org/html/2612.12491v1#S3.T1) | **+14.61 pp** | **50.8%** | **24 / 24** |
| [AWQ · Table 5](https://arxiv.org/html/2612.12491v1#A2.T5) | **+13.22 pp** | **47.7%** | **21 / 24** |

We computed the averages from the linked tables. Accuracy gains are in percentage points. AWQ saved tokens in all 24 pairs, with accuracy drops on three Ministral tasks (MATH-500, AIME and LiveCodeBench).

<details>
<summary><strong>Measured speedups · Qwen3.5-27B achieved 1.20× to 3.61×</strong></summary>

Speedup is the mean inference time per question for Vanilla divided by the corresponding time for each method. These measurements cover GPTQ W4A4 on five benchmarks. [Table 3](https://arxiv.org/html/2612.12491v1#S4.T3) reports the timing comparison.

| Method | GSM8K | MATH-500 | MMLU-Pro | GPQA | AIME 2023–26 |
|:---|---:|---:|---:|---:|---:|
| Vanilla | 1.00× | 1.00× | 1.00× | 1.00× | 1.00× |
| DEER | 1.24× | 1.37× | 1.03× | 0.94× | 1.06× |
| TRACE | 1.93× | 1.29× | 1.87× | 1.24× | 1.04× |
| RCPD | 2.17× | 1.53× | 1.79× | 0.98× | 0.88× |
| OT-Penalty | 1.31× | 1.11× | 1.48× | 1.22× | 0.98× |
| **RAPS** | **2.87×** | **1.61×** | **3.61×** | **2.11×** | **1.20×** |

</details>

<details>
<summary><strong>Why adapt the interval? Compare RAPS with 16 fixed intervals</strong></summary>

[Figure 4](https://arxiv.org/html/2612.12491v1#S3.F4) holds the two-answer stopping rule fixed. The stars show RAPS and the circles show fixed intervals. Moving up means higher accuracy. Moving left means fewer tokens.

<p align="center">
  <a href="assets/interval-ablation.svg"><img src="assets/interval-ablation.svg" width="100%" alt="At similar accuracy, RAPS saves 21.0%, 35.4% and 40.9% of tokens on Qwen3.5-27B, GLM-4.7-Flash and Ministral-3-14B respectively, compared with a fixed 8,000-token interval."></a>
</p>

This ablation replays the same Vanilla trajectories across policies and averages five text benchmarks equally. The main results use online decoding. [Replay instructions](docs/reproduction.md#frozen-trajectory-ablations)

</details>

## Quick start

The repository includes [eight fitted risk heads](raps/heads), one for each model and quantizer. You can run the scheduler on CPU with Python 3.11. Generating new trajectories requires the [GPU backend](backend/README.md) and a matching quantized checkpoint.

```bash
python -m pip install -e .
python -m raps --help
```

### Run a question

From the repository root, point `CKPT` to your local Qwen3.5-27B GPTQ MXFP4 checkpoint. The [example question](examples/gsm8k.json) uses the GSM8K answer format. The reference setup uses two GPUs.

```bash
export CUDA_VISIBLE_DEVICES=0,1
CKPT=/path/to/qwen35-27b-gptq-mxfp4
RUN=runs/example
MODEL=qwen35_27b
QUANT=gptq

scripts/run.sh prepare --run "$RUN" --model "$MODEL" --quantization "$QUANT" \
  --checkpoint "$CKPT" --questions examples/gsm8k.json
scripts/run.sh features --run "$RUN" --checkpoint "$CKPT"
scripts/run.sh schedule --run "$RUN" --model "$MODEL" --quantization "$QUANT"
scripts/run.sh online --run "$RUN" --checkpoint "$CKPT"
scripts/run.sh strict --run "$RUN" --checkpoint "$CKPT"
```

| File in `runs/example/` | What to inspect |
|:---|:---|
| `predictions.json` | Estimated risks for all 16 intervals and the selected interval |
| `probes.jsonl` | Probe positions, answers and generated tokens for each check |
| `details.jsonl` | Stop reason, retained length and generation-time evaluation |
| `strict.json` | Submitted-answer accuracy and mean total generated tokens |

<details>
<summary><strong>Already have prompt features? Run only the scheduler on CPU</strong></summary>

Use `features.npz` from the matching model and quantizer. Each row is the L2-normalized last-token representation of one prompt.

```python
import numpy as np
from raps.interval_selection import schedule
from raps.records import pretrained, read

head = read(pretrained("gptq", "qwen35_27b"))
with np.load("runs/example/features.npz") as features:
    gaps, risks = schedule(head, features["vectors"])

print(gaps[:5], risks.shape)
```

</details>

## Supported experiments

The links below open the fitted risk heads. Model weights and datasets are distributed separately. The [backend guide](backend/README.md) covers checkpoint preparation and upstream licenses.

| Model | CLI identifier | GPTQ head | AWQ head |
|:---|:---|:---:|:---:|
| Qwen3.5-27B | `qwen35_27b` | [GPTQ](raps/heads/gptq/qwen35_27b.json) | [AWQ](raps/heads/awq/qwen35_27b.json) |
| Qwen3.5-35B-A3B | `qwen35_35b_a3b` | [GPTQ](raps/heads/gptq/qwen35_35b_a3b.json) | [AWQ](raps/heads/awq/qwen35_35b_a3b.json) |
| GLM-4.7-Flash | `glm47_flash` | [GPTQ](raps/heads/gptq/glm47_flash.json) | [AWQ](raps/heads/awq/glm47_flash.json) |
| Ministral-3-14B-Reasoning-2512 | `ministral3_14b` | [GPTQ](raps/heads/gptq/ministral3_14b.json) | [AWQ](raps/heads/awq/ministral3_14b.json) |

For Ministral, pass `--system-prompt` with the native `SYSTEM_PROMPT.txt` to every command that takes a checkpoint.

The [benchmark guide](docs/reproduction.md#benchmark-inputs) covers GSM8K, MATH-500, MMLU-Pro, GPQA Diamond, AIME 2023–2026 and LiveCodeBench. For code, RAPS compares the meaning of two consecutive solution plans and generates the final program after agreement.

> [!WARNING]
> Calibration with code problems and LiveCodeBench evaluation execute model-generated Python. Use a disposable, isolated environment without credentials or network access. Subprocess timeouts alone do not provide isolation.

## Paper to code

| Paper | What RAPS does | Implementation |
|:---|:---|:---|
| §3.1 · Risk label construction | Replay intervals on correctly answered calibration traces and label any answer lost to early stopping. | [Labels](raps/calibration.py) · [Prompts](raps/prompts.py) |
| §3.2 · Probe risk estimation | Fit a monotone logistic risk curve from the last prompt hidden state and the candidate interval. | [Features](raps/features.py) · [Estimator](raps/risk_estimator.py) · [Training](raps/train.py) |
| §3.3 · Interval selection | Choose the shortest interval with estimated risk ≤ 3%. Candidates run from 500 to 8,000 tokens in steps of 500. If none qualifies, use 8,000. | [Scheduler](raps/interval_selection.py) |
| §3.4 · Online verification | Keep the interval fixed for the question. Stop when two consecutive valid answers agree. | [Text](raps/online.py) · [Code](raps/online_code.py) |

[Quantization](raps/quantization) · [Strict scoring](raps/strict.py) · [Loop detection](raps/loops.py) · [Probe grid](raps/grid.py) · [Policy replay](raps/replay.py) · [Sensitivity analysis](raps/analysis.py)

For exact input formats, batch order and training commands, see [Reproduction](docs/reproduction.md). The [verification report](docs/verification.md) separates automatic strict scores from the historical review of ambiguous submissions.

## Citation

```bibtex
@article{liu2026raps,
  title  = {Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling},
  author = {Liu, Zhilei and Wang, Peisong and Shao, Yuantian and Li, Chuangyi and Chen, Yuanteng and Hu, Qinghao and Li, Gang and Cheng, Jian},
  journal = {arXiv preprint arXiv:2612.12491},
  year = {2026},
  url = {https://arxiv.org/abs/2612.12491}
}
```
