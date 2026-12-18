#!/usr/bin/env bash
set -euo pipefail
: "${CONDA_PREFIX:?Activate the hif4 environment first}"
here=$(cd "$(dirname "$0")/.." && pwd)
export CUDA_HOME="$CONDA_PREFIX"
export CUDA_ROOT="$CUDA_HOME" CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_TOOLKIT_ROOT_DIR="$CUDAToolkit_ROOT"
export PATH="$CONDA_PREFIX/bin:$CONDA_PREFIX/nvvm/bin:$PATH"
export CPATH="$CUDAToolkit_ROOT/include:${CPATH:-}"
export C_INCLUDE_PATH="$CUDAToolkit_ROOT/include:${C_INCLUDE_PATH:-}"
export CPLUS_INCLUDE_PATH="$CUDAToolkit_ROOT/include:${CPLUS_INCLUDE_PATH:-}"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib:$CUDAToolkit_ROOT/lib64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export NVCC_PREPEND_FLAGS="-I$CUDAToolkit_ROOT/include ${NVCC_PREPEND_FLAGS:-}"
test -f "$CUDAToolkit_ROOT/include/cuda_runtime.h"
cd "$here/backend/HiFloat4/hif4_gpu/quant_cy/base/cusrc"
exec "$CONDA_PREFIX/bin/python" setup.py build_ext --inplace
