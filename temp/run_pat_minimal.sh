#!/usr/bin/env bash
# 在 PAT 项目根目录执行：bash temp/run_pat_minimal.sh
# 附加 --full 可完整打印所有张量：bash temp/run_pat_minimal.sh --full
set -Eeuo pipefail

# 以启动脚本自身位置定位 Python 示例，不依赖终端当前所在目录。
DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
B=${AI_INFRA_ROOT:-/root/autodl-tmp/ai-infra}

# 复用已经安装并编译好 PAT 的环境，不执行安装或编译。
export CUDA_HOME="$B/toolchains/pat-cuda"
export PATH="$B/envs/pat/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

# 使用项目已有的 GPU 锁排队；等待时会停在下面这行提示之后。
echo "准备运行 PAT 原生示例；若同一 GPU 锁被其他任务占用，将等待。"
# -I 使用隔离导入，避免 PAT 源码目录遮蔽环境中已安装的编译扩展。
# "$@" 原样转发 --full 等参数；tee 显示输出并保存最近一次日志。
flock "$B/gpu.lock" "$B/envs/pat/bin/python" -I -u "$DEMO_DIR/pat_minimal.py" "$@" \
  2>&1 | tee "$DEMO_DIR/pat_minimal.log"
