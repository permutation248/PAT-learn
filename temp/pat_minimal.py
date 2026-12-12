#!/usr/bin/env python3
"""最小 PAT 原生调用：两条请求共享前缀，打印输入输出并对照普通注意力。

在 PAT 项目根目录运行：bash temp/run_pat_minimal.sh
完整打印所有张量：    bash temp/run_pat_minimal.sh --full

只调用 prefix_attn 原生接口，不加载模型权重，不启动 vLLM。
"""

import argparse
import math
import sys
from pathlib import Path

import torch
import prefix_attn
import prefix_attn._prefix_attn as pat_extension
from prefix_attn import PrefixTreeCPP, prefix_attn_with_kvcache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="完整打印 Q/K/V/out，输出较长")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用 CUDA GPU；请在 A800 服务器使用已安装 PAT 的环境运行。")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_printoptions(precision=6, sci_mode=False, linewidth=100)
    print("[环境] Python:", sys.executable)
    print("[环境] GPU:", torch.cuda.get_device_name(device))
    print("[环境] PAT 包:", prefix_attn.__file__)
    print("[环境] PAT 原生扩展:", pat_extension.__file__)

    # 1. 构造最小的解码输入：2 条请求，每条只有 1 个 Query、1 个注意力头。
    # PAT 当前支持 head_dim=64 或 128；这里取 64，KV 每块取 32 个 token。
    batch, nheads, head_dim, block_size = 2, 1, 64, 32
    scale = 1.0 / math.sqrt(head_dim)  # 1/sqrt(64) = 1/8。
    q = torch.zeros((batch, 1, nheads, head_dim), device=device, dtype=torch.float16)
    q[..., 0] = 8.0  # 两条请求都使用 Q=[8, 0, ..., 0]。

    # 只分配 3 个物理 KV 块：块 0 共享，块 1 属于 A，块 2 属于 B。
    # K/V 的形状：[物理块数, 每块 token 数, KV 头数, 每头维度]。
    k_cache = torch.zeros((3, block_size, nheads, head_dim), device=device, dtype=q.dtype)
    v_cache = torch.empty_like(k_cache)
    k_cache[0, :, :, 0] = 1.0  # 共享块内每个 Key 都是 [1, 0, ..., 0]。
    # 私有块的 Key 保持全 0；每块内部的 Value 各维均为下面这个常量。
    v_cache[0].fill_(1.0)
    v_cache[1].fill_(2.0)
    v_cache[2].fill_(4.0)

    # 块表必须在 CPU 上，且使用 int32；行顺序与 q 的 batch 顺序一致。
    # A 访问块 [0,1]，B 访问块 [0,2]，所以都拥有 64 个有效 KV token。
    block_table = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32, device="cpu")
    seq_lens = [64, 64]

    print("\n[输入] 这是某一层、某一步解码的张量，不是文本或模型权重。")
    print("Q shape:", tuple(q.shape), "dtype:", q.dtype, "device:", q.device)
    print("K/V shape:", tuple(k_cache.shape))
    print("有效 KV 长度:", seq_lens, "；缩放系数:", scale)
    print("CPU 物理块表（A/B 两行）:\n", block_table)
    print("两条请求共享块 0 的 32 个 token；共用 3 个物理块，而非分别存储的 4 块。")
    print("Q 每条请求的前 8 维:\n", q[:, 0, 0, :8].cpu())
    print("每块的 32 个 token 内容完全相同；下列打印各块第 1 个 token 的前 8 维。")
    print("K（块 0/1/2）:\n", k_cache[:, 0, 0, :8].cpu())
    print("V（块 0/1/2）:\n", v_cache[:, 0, 0, :8].cpu())

    # 2. 从块表建立共享前缀树，生成调度方案，将内核元数据搬到 GPU。
    tree = PrefixTreeCPP(block_size)
    tree.build_radix_tree(seq_lens, block_table)
    tree.pack_schedule(MNWs=None, HRatio=1, kvHead=nheads)
    tree.kernel_info.to_gpu(device)

    # 3. 原生算法入口。函数返回 None，计算结果直接写入预分配的 out。
    out = torch.empty_like(q)
    returned = prefix_attn_with_kvcache(
        q=q,
        k_cache_paged=k_cache,
        v_cache_paged=v_cache,
        tree=tree,
        softmax_scale=scale,
        out=out,
    )
    torch.cuda.synchronize(device)  # 等待 GPU 完成计算，再打印和验证。
    print("\n[原生调用] prefix_attn_with_kvcache(...) 已执行。")
    print("Python 返回值:", returned, "；真正的结果保存在 out。")
    print("out shape:", tuple(out.shape))
    print("PAT 输出（A/B 两行，各显示前 8 维；本例各维结果相同）:\n", out[:, 0, 0, :8].cpu())

    # 4. 用普通 FP32 PyTorch 计算 softmax(QK^T / sqrt(D))V 作为数值参考。
    # 按每条请求的块表取出自己的 K/V，拼回连续的 64-token 序列。
    # 本例只有 1 个 Q/KV 头，便于直接看懂矩阵乘法。
    reference = torch.empty(q.shape, dtype=torch.float32, device="cpu")
    for i, ids in enumerate(block_table.tolist()):
        keys = k_cache[ids].reshape(-1, head_dim).cpu().float()[:seq_lens[i]]
        values = v_cache[ids].reshape(-1, head_dim).cpu().float()[:seq_lens[i]]
        query = q[i, 0, 0].cpu().float()
        weights = torch.softmax((keys @ query) * scale, dim=0)
        reference[i, 0, 0] = weights @ values

    # 共享块打分为 1，私有块打分为 0，两类各 32 个 token。
    # 因此共享块的总权重是 e/(e+1)，私有块为 1/(e+1)。
    # A 每维应为 (e*1+2)/(e+1)；B 每维应为 (e*1+4)/(e+1)。
    print("\n[解释] 共享块总权重约 0.731059，私有块总权重约 0.268941。")
    print("A 每维应约为 1.268941；B 每维应约为 1.806824。")
    print("普通 FP32 注意力参考（前 8 维）:\n", reference[:, 0, 0, :8])
    actual = out.cpu().float()
    max_error = (actual - reference).abs().max().item()
    print(f"最大绝对误差: {max_error:.8f}（PAT 使用 FP16，允许小幅舍入差异）")
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)
    assert returned is None
    old_mappings = [line for line in Path("/proc/self/maps").read_text().splitlines() if "/ai-infra/" in line]
    assert not old_mappings, "加载了旧 ai-infra 动态库：" + repr(old_mappings)
    print("[路径校验] 未加载旧 ai-infra 目录中的动态库。")
    print("PAT_MINIMAL_PASSED：原生调用成功，与普通注意力参考结果一致。")

    if args.full:
        torch.set_printoptions(threshold=100000)
        for name, tensor in (("Q", q), ("K cache", k_cache), ("V cache", v_cache), ("out", out)):
            print(f"\n[完整张量] {name}:\n{tensor.cpu()}")


if __name__ == "__main__":
    main()
