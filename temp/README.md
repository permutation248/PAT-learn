# PAT 独立目录中的最小运行示例

在服务器 `/root/autodl-tmp/PAT` 中，两个示例复用此项目自己的 `.venv`、`.runtime/models` 和编译好的 PAT 扩展。它们不读取旧 `ai-infra` 项目的环境、模型或 CUDA 库。

```bash
cd /root/autodl-tmp/PAT
bash temp/run_pat_minimal.sh
bash temp/run_pat_vllm_minimal.sh
```

第一条只运行 PAT 原生注意力算子，并与普通 FP32 注意力结果比较，不加载语言模型。第二条默认用 Qwen3-8B 生成三条短回答，统计真实 PAT 调用；可传入 `--model /root/autodl-tmp/PAT/.runtime/models/Qwen3-0.6B --gpu-memory-utilization 0.25` 使用已复制的小模型。两者都属于基本功能验证，不是论文的吞吐性能实验。

脚本从自身位置确定项目根，因而可从其他目录启动。`--full` 可给第一个示例打印完整张量。最新日志和文本生成结果保存在 `temp/outputs/`；`PAT_OUTPUT_DIR` 可指定另一个输出目录。迁移前的日志保存在 `temp/outputs/previous/`。

## 当前服务器的资源布局

- `.venv/`：复制的独立 Python 3.12 环境，内含 PyTorch 2.7、vLLM 0.9.0、Transformers 4.53.0、已编译 PAT 和作者提供的 vLLM 集成文件。
- `.runtime/models/`：Qwen3-8B、Qwen3-0.6B 的本地权重副本。
- `.runtime/toolchains/`：CUDA 12.4 编译器和 CUTLASS 头文件副本；运行已有扩展无需重新编译。
- `.runtime/cache/`、`.runtime/tmp/`：此项目自己的运行缓存与临时文件。
- `.runtime/migration/path-relocation.json`：本机环境重定位记录。环境启动脚本和 PAT 扩展的动态库搜索路径已改到当前项目。

环境仍使用服务器 `/root/miniconda3/bin/python` 提供的基础解释器以及系统 NVIDIA 驱动。上述大文件和生成结果不纳入 Git，所以仅克隆仓库不会自动得到服务器上安装好的环境与权重。旧 ai-infra/repos/PAT 入口已移除，请从当前项目启动；原工作区中的历史结果和共享资源仍保留。

所有 GPU 测试使用公共锁 `/root/autodl-tmp/.gpu-validation.lock`，与服务器其他实验串行运行。`temp/pat_env.sh` 集中设置路径，动态库路径不会继承旧实验目录；示例还会检查进程未加载 `ai-infra` 下的动态库。

PAT 算法源码保留作者版本。这里新增的测试与运行说明只负责构造输入、执行、观测并检查结果。

## 2026-12-12 迁移后验收

从新项目目录执行上述两个命令均通过。原生 PAT 与普通 FP32 注意力的最大绝对误差为 0.00038707；Qwen3-8B 三条回答分别生成 11、23、27 token，均正常停止。观察到 1,296 次真实 PAT 调用，与按层数和解码步数计算的预期一致，最大解码 batch 为 2。

导入路径均指向本项目 `.venv`，模型来自本项目 `.runtime/models/Qwen3-8B`；运行进程未加载旧 `ai-infra` 下的动态库。验收汇总是 `temp/outputs/migration-validation.json`，详细结果是 `temp/outputs/pat_vllm_minimal_results.json`。这些记录只代表上述样例通过。
