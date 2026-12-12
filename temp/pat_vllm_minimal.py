#!/usr/bin/env python3
"""带中文注释的 vLLM + PAT 文本生成示例。

在 PAT 项目根目录运行：bash temp/run_pat_vllm_minimal.sh
使用已打补丁的 vLLM 0.9.0、已安装的 PAT 扩展和本地 Qwen3-8B 权重。
这里演示完整的文本生成流程；三条短请求不等于论文性能实验。
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 必须在导入 vLLM、创建 LLM 之前选择 V0 引擎和 PAT 后端。
# 这两个变量只是选择已经安装好的功能，不会自动给原版 vLLM 打补丁。
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_ATTENTION_BACKEND"] = "PREFIX_ATTN"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import prefix_attn
import prefix_attn._prefix_attn as pat_extension
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import vllm.attention.backends.prefix_attn as pat_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parents[1] / ".runtime"
    parser.add_argument("--model", default=str(base / "models/Qwen3-8B"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization 必须大于 0 且不超过 1")
    output_dir = Path(os.environ.get("PAT_OUTPUT_DIR", str(Path(__file__).resolve().parent / "outputs")))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pat_vllm_minimal_results.json"

    print("[环境] Python:", sys.executable)
    print("[环境] PAT 原生扩展:", pat_extension.__file__)
    print("[环境] vLLM 版本:", vllm.__version__)
    print("[环境] 已打补丁的 PAT 后端:", pat_backend.__file__)
    print("[环境] 本地模型:", args.model)

    # 1. 给原生 PAT 函数加一个计数包装，证明生成过程中确实调用了算法。
    # 真正计算仍由 original_pat 完成；这段观测代码不是 vLLM 集成补丁。
    original_pat = pat_backend.prefix_attn_with_kvcache
    stats = {"enabled": False, "kernel_calls": 0, "max_kernel_batch": 0, "first_call": None}

    def counted_pat(*pos, **kw):
        returned = original_pat(*pos, **kw)
        if stats["enabled"]:
            query = kw["q"] if "q" in kw else pos[0]
            stats["kernel_calls"] += 1
            stats["max_kernel_batch"] = max(stats["max_kernel_batch"], int(query.shape[0]))
            if stats["first_call"] is None:
                stats["first_call"] = {
                    "q_shape": list(query.shape),
                    "k_cache_shape": list(kw["k_cache_paged"].shape),
                    "v_cache_shape": list(kw["v_cache_paged"].shape),
                    "out_shape": list(kw["out"].shape),
                    "native_function": original_pat.__module__ + "." + original_pat.__name__,
                }
        return returned

    pat_backend.prefix_attn_with_kvcache = counted_pat
    llm = None
    try:
        # 2. 准备相同的长前缀和三个不同问题。输入给 vLLM 的是文本。
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        context = (
            "You are a concise assistant. Answer the final question in one short sentence. "
            "The laboratory uses a GPU to run neural network inference. "
            "Inference consists of a prompt processing phase and an autoregressive decoding phase. "
            "A key-value cache stores earlier attention keys and values. "
            "Requests with an identical initial context can reuse prefix cache blocks. "
            "Prefix-aware attention can process these shared blocks for multiple requests. "
        ) * 4
        questions = [
            "What does a KV cache store?",
            "Why can a shared prefix save work?",
            "What happens during autoregressive decoding?",
        ]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": context + "\nFinal question: " + question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for question in questions]
        token_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
        common = 0
        for column in zip(*token_ids):
            if len(set(column)) != 1:
                break
            common += 1
        assert common >= 256, "示例需要足够长的相同前缀"
        assert max(map(len, token_ids)) + 48 <= 1024, "输入和输出超过本例上下文上限"
        print("\n[输入] 共享文本前缀（每条请求都使用）:\n" + context)
        for index, (question, ids) in enumerate(zip(questions, token_ids), 1):
            print(f"请求 {index}: {question}；输入 {len(ids)} token")
        print(f"三条请求的公共前缀长度：{common} token")

        # 3. vLLM 负责加载权重、计算 Q/K/V、管理缓存和调度请求。
        # PREFIX_ATTN 后端在解码阶段把这些内部张量交给 PAT 算法。
        # FP16、block_size=32、V0、eager 和 prefix caching 与已有环境匹配。
        llm = LLM(
            model=args.model, tokenizer=args.model, dtype="half",
            max_model_len=1024, max_num_seqs=3, max_num_batched_tokens=1024,
            block_size=32, tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            num_scheduler_steps=1, enable_chunked_prefill=False,
            enable_prefix_caching=True, enforce_eager=True,
            disable_async_output_proc=True, distributed_executor_backend="uni", seed=42,
        )

        # 4. 到这里模型已初始化；现在才开始统计，排除预热产生的 PAT 调用。
        stats["enabled"] = True
        sampling = SamplingParams(temperature=0, min_tokens=8, max_tokens=48)
        # 先生成第一条以建立前缀缓存，再并发生成另外两条。
        outputs = llm.generate(prompts[:1], sampling, use_tqdm=False)
        outputs += llm.generate(prompts[1:], sampling, use_tqdm=False)
        torch.cuda.synchronize()
        stats["enabled"] = False

        # 5. 用户得到的是回答文本；PAT 算子的输出张量已由模型内部继续使用。
        records = []
        for index, (question, request) in enumerate(zip(questions, outputs), 1):
            completion = request.outputs[0]
            print(f"\n[输出 {index}] 问题：{question}")
            print("回答：", completion.text.strip())
            print(f"生成 token：{len(completion.token_ids)}；结束原因：{completion.finish_reason}")
            records.append({"question": question, "output": completion.text,
                            "completion_tokens": len(completion.token_ids),
                            "finish_reason": completion.finish_reason})

        # 6. 校验：确实生成三条回答、调用 PAT，且观察到至少两条请求一起解码。
        model_config = json.loads((Path(args.model) / "config.json").read_text())
        expected = model_config["num_hidden_layers"] * (
            records[0]["completion_tokens"] - 1 + max(r["completion_tokens"] for r in records[1:]) - 1)
        assert len(records) == 3 and all(r["output"].strip() for r in records)
        assert stats["kernel_calls"] == expected and expected > 0, stats
        assert stats["max_kernel_batch"] >= 2, stats
        report = {"model": args.model, "backend": "PREFIX_ATTN", "engine": "V0",
                  "common_prefix_tokens": common, "records": records,
                  "kernel_calls": stats["kernel_calls"], "expected_kernel_calls": expected,
                  "max_kernel_batch": stats["max_kernel_batch"], "first_call": stats["first_call"],
                  "passed": True, "performance_benchmark": False,
                  "runtime_paths": {"python": sys.executable, "prefix": sys.prefix,
                                    "pat_package": prefix_attn.__file__, "pat_extension": pat_extension.__file__,
                                    "vllm_package": vllm.__file__, "pat_backend": pat_backend.__file__}}
        old_mappings = [line for line in Path("/proc/self/maps").read_text().splitlines() if "/ai-infra/" in line]
        assert not old_mappings, "加载了旧 ai-infra 动态库：" + repr(old_mappings)
        report["loaded_ai_infra_libraries"] = old_mappings
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print("\n[算法调用证据]", json.dumps(stats["first_call"], ensure_ascii=False))
        print(f"PAT 调用次数：{stats['kernel_calls']}；预期：{expected}；最大 batch：{stats['max_kernel_batch']}")
        print("结果文件：", output_path)
        print("PAT_VLLM_MINIMAL_PASSED：文本生成成功，实际执行了 PAT 原生算法。")
    finally:
        pat_backend.prefix_attn_with_kvcache = original_pat
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
