# Reproducing the experiments

Run from the repository directory using the [reference backend](../backend/README.md). Stages write under an explicit `--run` directory. Keep one model, quantizer, input set and head per directory. A completed stage can be rerun in the same directory with the same configuration. Use a fresh directory to change settings.

## Risk Label Construction

The paper uses two different calibration procedures. Weight quantization uses WikiText-2. The risk estimator uses a separate question set. The [frozen split](../manifests/calibration_split.jsonl) contains source IDs, task names and normalized question hashes. It contains no problem statements, answers or model predictions.

| Source | Count |
|---|---:|
| GSM8K train | 100 |
| MATH train | 150 |
| OpenR1-Math | 150 |
| MMLU validation | 150 |
| ARC-Challenge train | 50 |
| CodeContests train | 150 |
| MBPP train | 50 |
| **Total** | **800** |

The split is 600 training and 200 validation questions. Only training trajectories with a correct full answer enter the conditional-risk loss. Validation rows stay out of fitting and penalty selection. For each retained question and candidate interval, the target is 1 when applying the stopping policy yields an incorrect answer and 0 otherwise.

The source builder [build_calibration_set.py](../raps/build_calibration_set.py) retains the original revision checks, exclusion logic and sampling order. Set `RAPS_DATA` to an empty output directory, `RAPS_PARQUET` to the input tree with `gsm/`, `math/` and `arc/`, `HF_DATASETS_CACHE` to the Arrow cache, and `RAPS_EXCLUSIONS` to the model/task tree containing frozen `questions.json` files. Run `python -m raps.build_calibration_set` with the original sources available. The original Hugging Face rows service requires matching revisions. If the upstream snapshot moves, use the archived question file for exact reproduction. Compare its ID, split and hash columns to the supplied manifest.

### From existing calibration labels

```bash
CAL="$HIF4_ROOT/output/calibration800_dense_grid_20261030/calibration/qwen35_27b"
scripts/run.sh train --run runs/refit --labels "$CAL/labels.jsonl" --features "$CAL/features.npz"
cmp runs/refit/head.json raps/heads/gptq/qwen35_27b.json
```

For AWQ, set `CAL` to `$HIF4_ROOT/volume_share2/experiments/awq_mxfp4_20261106/calibration/MODEL_ID`. The historical GPTQ cache includes extra interval columns. Only the 16 paper intervals enter the loss. File order is preserved for fitting.

### From the 800 question records

The source JSON array contains `sample_id`, `family`, `task`, `question`, `question_sha256`, `gold`, `split` and, for code, the original execution tests. The original workspace stores it in `output/calibration800_w4a4_greedy_20261029/data/questions.json`. The directory name refers to the initial data preparation. Calibration trajectories use sampling.

```bash
CAL_RUN=runs/cal-qwen
QUESTIONS="$HIF4_ROOT/output/calibration800_w4a4_greedy_20261029/data/questions.json"
scripts/run.sh prepare --calibration --questions "$QUESTIONS" --run "$CAL_RUN" \
  --model qwen35_27b --quantization gptq --checkpoint "$CKPT"
scripts/run.sh features --run "$CAL_RUN" --checkpoint "$CKPT"
scripts/run.sh generate --run "$CAL_RUN" --checkpoint "$CKPT"
scripts/run.sh label --run "$CAL_RUN" --checkpoint "$CKPT"
scripts/run.sh train --run "$CAL_RUN"
```

The code evaluator runs model-generated programs. Isolate the evaluation environment. Calibration generation uses temperature 0.7, top-p 0.95, top-k 20 and seed 42. Probe branches are greedy. A fresh sampled run can change trajectories and the order in which labels complete. Reuse the frozen labels and features to reproduce the exact fitted parameters.

## Probe Risk Estimation

The frozen target model supplies the LAST pooled prompt state. The pipeline converts to float32 and applies L2 normalization. The model predicts

$$
p(q,g) = \sigma\!\left(b+w^\top h_q-\alpha\log_2(g/500)\right),\quad\alpha\ge0.
$$

Training uses mean binary cross-entropy plus $\lambda\|w\|_2^2/2$. L-BFGS-B constrains the shared slope. Question-level three-fold cross-validation selects the penalty by held-out log loss among 0.0001, 0.001 and 0.01. A tie favors the larger penalty. The final fit uses all eligible training rows. Each model and quantization has its own head.

## Risk-Adaptive Interval Selection

The scheduler evaluates 500, 1,000, …, 8,000 tokens in ascending order. It chooses the first interval with predicted risk ≤ 0.03. If all risks exceed that bound, it selects 8,000. A question receives one interval throughout decoding. The head sees only its prompt embedding. To use a refit head, supply `--head runs/refit/head.json` to `schedule`.

## Online Answer-Consistency Verification

The greedy main stream uses temperature 0, top-p 1, top-k 1, seed 42 and a 32,768-token context including the prompt. Tensor parallelism is 2. The engine uses at most 32 sequences with an 8,192-token batch limit. Text runs allow 32 concurrent questions and code runs allow 16.

* A check uses the original prompt, the current reasoning prefix and a task-specific suffix. See [literal prompts and grammars](../raps/prompts.py). The main stream never receives the probe output.
* A text probe has a 96-token cap. A length-limited or unparseable branch cannot form an agreeing pair. A valid pair must be adjacent. Natural thinking closure disables further probes while the final answer continues.
* Code probes have a 64-token cap. The same model compares adjacent valid solution plans with a 16-token verdict. Agreement requests final code within the remaining context, capped at 4,096. Each branch uses the remaining available space.
* If a probe suffix cannot fit, the original main context budget remains available. No repetition mask or forced answer at the limit is added.

### Benchmark inputs

`prepare` takes a JSON array of unique `sample_id` strings, `family`, `problem` and `gold`. The problem must include the exact task prompt, options and any demonstrations. The chat template is applied once. A supplied `prompt_ids` array must match. Use the archive importer to preserve historical token IDs, including whitespace-sensitive LCB prompts.

| Family | Reference | Typical count |
|---|---|---:|
| `gsm8k` | Numeric answer string | 1,319 |
| `math_500` | Original reference solution | 500 |
| `mmlu_pro` | Uppercase choice A–J | 300 |
| `gpqa_diamond` | Uppercase choice A–D | 198 |
| `aime_all` | 2023–2026 reference answer string | 120 |
| `livecodebench` | `tests` with inputs, outputs and fn_name, optional null gold | 175 |

### Original archive entry points

```bash
RUN=runs/gptq-qwen-gpqa
scripts/run.sh archive --root "$HIF4_ROOT" --task gpqa_diamond \
  --model qwen35_27b --quantization gptq --run "$RUN"
scripts/run.sh schedule --run "$RUN" --model qwen35_27b --quantization gptq
scripts/run.sh online --run "$RUN" --checkpoint "$CKPT"
scripts/run.sh strict --run "$RUN" --checkpoint "$CKPT"
```

The first two commands use cached prompts and embeddings. The third starts fresh GPU inference. The archive reader keeps recorded gaps separate for verification. The scheduler recomputes each gap from the selected head.

| Quantization | Archive selector | Retain for the historical comparison |
|---|---|---|
| GPTQ | `--batch original` | Original round-robin text batch of 1,418. Use MATH, MMLU-Pro, GPQA and AIME, subject to the GLM exception below |
| GPTQ | `--task gsm8k` | Full 1,319 prompts with the native terminal grammar and GSM8K scorer |
| GPTQ, GLM only | `--batch native` | Shared-slope control, GPQA first. Only MATH and AIME replace the original batch |
| AWQ | `--batch native` | All 2,437 text questions in source order |
| Both | `--task livecodebench` | Separate semantic controller, 175 problems |

A single-task run uses its corresponding stopping and scoring protocol. Mixed-batch selectors reproduce the historical submission order. Run each selector in a separate folder. Avoid adding the original 300-question GSM8K slice to the full run.

### Records and accounting

`predictions.json` holds the risk vectors and selected gaps. `generations.jsonl.gz` stores main token IDs and submitted text. `probes.jsonl`, `judgments.jsonl` for code, and `details.jsonl` hold the branch history and evaluation. The online `summary.json` reports the generation-time evaluator. `strict.json` reports separate automatic final-answer scoring.

For text, total generated tokens equal retained main tokens plus tokens from every probe. An adopted probe answer is counted once. For code, add judge and final-code tokens. Prefill and feature extraction are separate costs. Strict scoring reads either the submitted short answer or the suffix after the last native thinking close. LiveCodeBench retains the original execution verdict. The archived manual review is handled only by the verification script.

## Frozen-trajectory ablations

```bash
CACHE="$HIF4_ROOT/volume_share2/experiments/probe_full_questions_20261113/qwen35_27b/details.jsonl"
scripts/run.sh replay "$CACHE" --risk 0.03
scripts/run.sh analyze "$CACHE"
```

`replay` reads the complete cached policy grid and reports all 16 fixed schedules plus the adaptive policy. `analyze` uses 1%, 3%, 5% and 10% with the same frozen estimator. At 3% it groups by the Vanilla repetition flag and separates within-group savings from each group's contribution to overall savings.

To build a new grid, use `scripts/run.sh grid --run "$RUN" --checkpoint "$CKPT" --trajectories vanilla.jsonl --references vanilla_scores.jsonl` after scheduling. This is the GPTQ text-only ablation. Each Vanilla record needs `sample_id`, `prompt_sha256`, `token_ids` and `reasoning_end`. Each reference needs the matching ID and prompt hash, `gold`, `strict_correct` and `candidate`. The hash is SHA-256 of the default Python JSON serialization of the prompt ID list. The command issues only missing probe requests and writes `grid/details.jsonl`. Replay uses the same frozen main trajectory for all policies. It is separate from the freshly decoded online experiment.
