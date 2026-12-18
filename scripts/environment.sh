#!/usr/bin/env bash
# Source in a shell with the hif4 environment activated.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${RAPS_PYTHON:=python}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${HIF4_ROOT:-}" ]]; then
    hif4=$(cd "$HIF4_ROOT" && pwd)
    libs="$hif4/3rdparty/vllm:$hif4/3rdparty/lighteval/src"
else
    hif4="$here/backend"
    libs="$here/.runtime"
fi
export PYTHONPATH="$here:$hif4:$hif4/HiFloat4:$hif4/HiFloat4/hif4gptq:$libs${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_FLOAT32_MATMUL_PRECISION=highest VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
