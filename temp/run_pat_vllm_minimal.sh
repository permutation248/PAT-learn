#!/usr/bin/env bash
# 在 PAT 项目根目录执行：bash temp/run_pat_vllm_minimal.sh
# 默认使用已经下载好的 Qwen3-8B，无需重新安装 vLLM 或 PAT。
set -Eeuo pipefail
DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
B=${AI_INFRA_ROOT:-/root/autodl-tmp/ai-infra}

# 使用与已有成功实验相同的独立环境和缓存。
export CUDA_HOME="$B/toolchains/pat-cuda"
export PATH="$B/envs/pat/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=PREFIX_ATTN
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_PATH="$B/cache/cuda-pat"
export TORCH_EXTENSIONS_DIR="$B/cache/torch-pat"
export TRITON_CACHE_DIR="$B/cache/triton-pat"
export TMPDIR="$B/tmp/pat"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"

echo "准备运行 vLLM + PAT 文本生成；若 GPU 锁被其他任务占用，将等待。"
# -I 防止仓库源码遮蔽已安装扩展；flock 让使用同一把锁的 GPU 任务排队。
flock "$B/gpu.lock" "$B/envs/pat/bin/python" -I -u "$DEMO_DIR/pat_vllm_minimal.py" "$@" \
  2>&1 | tee "$DEMO_DIR/pat_vllm_minimal.log"
