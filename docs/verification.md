# Equivalence with the experiment archive

The reference is the shared-slope, 3% RAPS run with 16 candidate intervals. The checks below use the original workspace as a read-only source. They can run without generating new trajectories. Model tokenizers and the exact archived file tree must be available. Run from this repository directory in the original workspace.

```bash
conda activate hif4
export HIF4_ROOT="$(cd .. && pwd)"
export HF_HOME=/root/data/.cache/huggingface
source scripts/environment.sh
python scripts/verify_archive.py "$HIF4_ROOT"
SYS="$HF_HOME/hub/models--mistralai--Ministral-3-14B-Reasoning-2512/snapshots/51f9210f3cd20f3452a80d5819d15dc61cc50630/SYSTEM_PROMPT.txt"
python scripts/verify_submissions.py "$HIF4_ROOT" --system-prompt "$SYS"
```

Keep assertions enabled. The second script also accepts `--quantization` and `--model` for a single run. Both scripts require the original private artifacts. A fresh user can use the [example](../README.md#run-a-question) without those artifacts.

## Results on the original artifacts

| Quantization | Model | Eligible training rows | Matched intervals | Matched stop decisions | Matched text grades | Archived review changes |
|---|---|---:|---:|---:|---:|---:|
| GPTQ | Qwen3.5-27B | 435 | 2,612 | 2,612 | 2,428 | 22 |
| GPTQ | Qwen3.5-35B-A3B | 389 | 2,612 | 2,612 | 2,437 | 7 |
| GPTQ | GLM-4.7-Flash | 405 | 2,612 | 2,612 | 2,437 | 30 |
| GPTQ | Ministral-3-14B | 424 | 2,612 | 2,612 | 2,437 | 38 |
| AWQ | Qwen3.5-27B | 461 | 2,612 | 2,612 | 2,437 | 23 |
| AWQ | Qwen3.5-35B-A3B | 425 | 2,612 | 2,612 | 2,437 | 7 |
| AWQ | GLM-4.7-Flash | 411 | 2,612 | 2,612 | 2,437 | 25 |
| AWQ | Ministral-3-14B | 430 | 2,612 | 2,612 | 2,437 | 26 |

- **Training and scheduling.** All eight bundled files match the original SHA-256 digests. Refitting with the original labels, feature matrices and row order reproduced all eight parameter dictionaries exactly. The maximum absolute change in predicted risk was zero. All 20,896 chosen intervals agreed with the saved decisions. The reference environment sets OpenBLAS, MKL and OpenMP to eight threads. A different thread count affected optimization in a trial.
- **Prompt and stop behavior.** All 800 calibration prompts in each of the eight runs produced matching token IDs. The audit recomputed probe validity, adjacent agreement, stopping positions and probe token counts on the recorded branches. This includes 1,400 LiveCodeBench histories, with their recorded plan comparisons and judge token counts. No generated program was rerun in this audit.
- **Run summaries.** Rebuilding the generation-time summaries from the original per-question records matched all 21 archived batch summaries, including the separate GLM control. Early GPTQ batches record total tokens directly. Later batches also record the length of the adopted answer. The answer is counted once in both cases.
- **Scoring.** The extracted channel and the automatic grade matched 19,487 archived text submissions. The original paired GPTQ Qwen3.5-27B MMLU-Pro scoring archive includes 291 of 300 rows. All 300 have scheduling and stopping records. The other nine are excluded only from this grade check. The 178 review changes are a subset of the graded records. The audit checks the exact submission, original grade and gold before applying each archived decision to reconcile the published counts. New runs use automatic scoring without these overrides.
- **Replay.** For 9,739 GPTQ text records, 16 fixed intervals and RAPS reproduced 408 task-level and pooled summaries across four models. Counts agree exactly. Accuracy, mean total tokens, call counts and probe tokens agree within an absolute tolerance of 1e-10.
- **Backend.** Applying the two patches to reference upstream Python sources produced matching hashes for 32 vLLM and 9 lighteval files. Both packaged CUDA extensions built successfully on the reference machine.

These checks establish agreement on stored inputs and branches. Fresh online decoding, model quantization, LiveCodeBench execution and installation on an independent machine were not rerun end to end. GPU kernels, batch order and sampled calibration trajectories can change a fresh run. Keep the [original batch selection](reproduction.md#original-archive-entry-points) when comparing against online results.

## End-to-end check on completed records

The command-line pipeline imported the GPTQ Qwen3.5-27B inputs, selected intervals, resumed from copies of completed generation and evaluation records and produced the following automatic strict summaries. The code task reuses the recorded execution verdict. Both mean lengths include branch outputs.

| Task | Correct | Accuracy | Mean total tokens |
|---|---:|---:|---:|
| GPQA Diamond | 162 / 198 | 81.82% | 5,598.88 |
| LiveCodeBench | 64 / 175 | 36.57% | 21,290.71 |

## Where the implementation came from

The paths on the left are relative to the original research workspace. The new modules implement the paper path. The archive reader and verification commands are the only steps that need the historical experiment directories.

| Original implementation or artifact | Current entry point |
|---|---|
| `experiments/calibration800_greedy/`, `experiments/awq_mxfp4_20261106/workflow.py` | [Question construction](../raps/build_calibration_set.py), [prompt inputs](../raps/inputs.py), [risk labels](../raps/calibration.py) |
| `experiments/probe_bf16_parallel/ministral_embedding.py` | [Ministral embeddings](../raps/ministral_embedding.py) |
| `experiments/probe_difficulty_interval/risk.py`, `experiments/calibration800_shared_cap8k/run.py` | [Estimator](../raps/risk_estimator.py), [training](../raps/train.py), [interval selection](../raps/interval_selection.py) |
| `experiments/probe_oldhead_online_20261104/run.py`, `experiments/gsm8k_full_w4a4_20261104/online.py`, shared control in `experiments/probe_dynamic_slope_20261105/online.py` | [Batch selection](../raps/cli.py), [online controller](../raps/online.py) |
| `experiments/probe_oldhead_lcb_online_20261104/run_preflight_fixed.py` | [Code controller](../raps/online_code.py) |
| `experiments/strict_final_answer_20261110/` | [Final-channel extraction and grading](../raps/strict.py) |
| `volume_share2/experiments/probe_full_questions_20261113/`, `experiments/probe_risk_threshold_full_test_20261116/run.py` | [Grid](../raps/grid.py), [policy replay](../raps/replay.py), [analysis](../raps/analysis.py) |

The GPTQ fitted heads come from `output/calibration800_shared_train8k_20261101/calibration/`. The AWQ heads come from `volume_share2/experiments/awq_mxfp4_20261106/calibration/`. The original historical review file is `volume_share2/experiments/overthinking_penalty_current_20261110/audit_20261112/score_changes.json`. The archive stores methods together, and verification reads only RAPS records.
