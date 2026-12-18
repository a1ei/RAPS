# MXFP4 W4A4 backend

Use this checkout for GPU experiments. The Python wheel covers the RAPS package and fitted heads. The patched inference runtime, custom CUDA sources and shell entry points live in this source tree. Keep the quantized checkpoint format, activation path, tokenizers and evaluation code together.

## Original experiment machine

From the original workspace root, run the following commands. `scripts/run.sh` will prefer the existing HiFloat4 modules and the workspace's vLLM and lighteval checkouts.

```bash
conda activate hif4
export HIF4_ROOT="$PWD"
export HF_HOME=/root/data/.cache/huggingface
cd RAPS
scripts/run.sh --help
```

Use the [local run guide](../docs/quickstart_zh.md) for a checkpoint and an example from the original archive.

## Independent checkout

Use a Linux environment with CUDA 12.8, a compatible NVIDIA driver, GNU patch, a C++ compiler, Ninja and the CUDA development toolkit in the active conda environment. The reference toolkit has `$CONDA_PREFIX/targets/x86_64-linux/include/cuda_runtime.h`. The experiment used two A800 GPUs per inference engine. The reference package versions are listed below. Install the matching compiled PyTorch and vLLM wheels for your CUDA runtime and keep their runtime dependencies. Use regular installed distributions for the two patch targets. An editable development install can point outside the distribution directory.

| Dependency | Reference version |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.10.0 |
| vLLM | 0.19.1+cu128 |
| lighteval | 0.13.0 |
| Transformers | 5.6.2 |
| mistral-common | 1.11.7 |
| datasets | 5.0.1 |
| accelerate | 1.14.0 |
| safetensors | 0.8.0 |
| NumPy, SciPy | 2.2.6, 1.17.1 |

From the RAPS repository root, after installing those dependencies, run

```bash
conda activate hif4
unset HIF4_ROOT
python -m pip install -e .
python scripts/prepare_backend.py
TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 scripts/build_kernels.sh
scripts/run.sh --help
```

[prepare_backend.py](../scripts/prepare_backend.py) copies the installed Python files into a private `.runtime/` directory and links the other files, including binaries, to the original installation. The script applies the patches with zero fuzz and checks the hashes of the changed files. It refuses to overwrite a previous overlay. Keep the original installed distributions in place. The build step compiles `hifxg_quant` and `lowbit_quant` inside the bundled HiFloat4 tree. All inference entry points use [environment.sh](../scripts/environment.sh). They expect local checkpoints and offline data caches.

## Weight preparation

Both quantization paths use MXFP4 group size 32 and the original WikiText-2 train calibration, 512 sequences of length 1,024, sampled with seed 0. AWQ uses the BF16 model path and calibration settings recorded in the corresponding GPTQ configuration. Its search optimizes activation-aware channel scaling and clipping. The runtime simulates MXFP4 activation quantization on a BF16 computation path. These workloads measure the behavior of W4A4 numerics and do not measure native FP4 hardware throughput.

```bash
export CUDA_VISIBLE_DEVICES=0,1
scripts/quantize.sh gptq qwen35_27b "$BF16" runs/qwen-gptq runs/audit-gptq
scripts/quantize.sh awq qwen35_27b runs/qwen-gptq/quantization_args.json runs/qwen-awq runs/audit-awq
```

Set `BF16` to the local base-model directory before running. Checkpoints and input datasets are external. Original expert routing exclusions are retained. The small `NVFP4/` directory supplies imports referenced by the backend. The paper commands select MXFP4.

## Source provenance

The reference [vLLM changes](vllm.patch) and [lighteval changes](lighteval.patch) are provided as patches against the versions above. Upstream licenses are included for [vLLM](LICENSE.vllm), [lighteval](LICENSE.lighteval) and [HiFloat4](HiFloat4/LICENSE). See [verification](../docs/verification.md) for the exact scope of the checks performed.
