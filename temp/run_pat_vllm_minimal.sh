#!/usr/bin/env bash
# 可从任意目录执行；附加参数直接传给 Python 示例。
set -Eeuo pipefail
DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$DEMO_DIR/pat_env.sh"
echo "准备运行vLLM + PAT 文本生成；使用统一 GPU 锁排队。"
# -I 防止仓库源码遮蔽 .venv 中已安装的编译扩展。
flock /root/autodl-tmp/.gpu-validation.lock "$VIRTUAL_ENV/bin/python" -I -u "$DEMO_DIR/pat_vllm_minimal.py" "$@" \
  2>&1 | tee "$PAT_OUTPUT_DIR/pat_vllm_minimal.log"
