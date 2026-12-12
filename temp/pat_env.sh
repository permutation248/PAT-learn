#!/usr/bin/env bash
# 由 temp 下的启动脚本 source；所有运行资源默认定位到当前 PAT 项目。
PAT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PAT_RUNTIME="$PAT_ROOT/.runtime"
PAT_SITE="$PAT_ROOT/.venv/lib/python3.12/site-packages"
export PAT_ROOT PAT_RUNTIME
export VIRTUAL_ENV="$PAT_ROOT/.venv"
export CUDA_HOME="$PAT_RUNTIME/toolchains/pat-cuda"
export CUTLASS_ROOT="$PAT_RUNTIME/toolchains/pat-cutlass"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# 不继承其他实验的动态库目录，避免误加载旧环境中的扩展或 CUDA 库。
export LD_LIBRARY_PATH="$PAT_SITE/torch/lib"
for library_dir in "$PAT_SITE"/nvidia/*/lib; do
  if [ -d "$library_dir" ]; then LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$library_dir"; fi
done
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
export VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=PREFIX_ATTN
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_PATH="$PAT_RUNTIME/cache/cuda-pat"
export TORCH_EXTENSIONS_DIR="$PAT_RUNTIME/cache/torch-pat"
export TRITON_CACHE_DIR="$PAT_RUNTIME/cache/triton-pat"
export TMPDIR="$PAT_RUNTIME/tmp"
export PAT_OUTPUT_DIR="${PAT_OUTPUT_DIR:-$PAT_ROOT/temp/outputs}"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$PAT_OUTPUT_DIR"
test -x "$VIRTUAL_ENV/bin/python"
