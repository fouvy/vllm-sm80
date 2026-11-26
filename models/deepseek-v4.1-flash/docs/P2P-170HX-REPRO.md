# P2P 故障复现速查（amdn223 / CMP 170HX）

完整分析见 [`P2P-170HX-ROOT-CAUSE.md`](P2P-170HX-ROOT-CAUSE.md)。

## 一句话

`10de:20c2`（170HX 原厂 ROM）**虚报 P2P 可用**，vLLM 的 IPC/DMA 路径信了它 →
启动 segfault / KV profiling 死锁 / 运行时 prefill 死锁 / 崩溃后显存泄漏。
修复：`NCCL_P2P_DISABLE=1` + 关 `PREFILL_DMA_RING` / `AMPERE_PCIE_COLLECTIVES` / `MARKOV_SYMM_MEM`。

## 三步确认这台机器是否中招

```bash
# 1. 卡型（出现 20c2 就是 170HX ROM）
lspci -n | grep 10de | sort -k1

# 2. 同机 GLM 服务的自检结论（最直接的先例）
grep -E '\[p2p\]|all-reduce backends' /tmp/llm.log | head

# 3. 探测脚本（注意：空闲 + cudaMemcpyPeer 路径下可能全 PASS，
#    该路径未能复现故障，只作参考）
CUDA_VISIBLE_DEVICES=0,2,3,4 python3 scripts/p2p-probe.py; echo "exit=$?"
```

## 真复现崩溃

```bash
unset NCCL_P2P_DISABLE
export VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1
export VLLM_DSV41_PREFILL_DMA_RING=auto
export VLLM_DSV41_MARKOV_SYMM_MEM=1
bash /mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh
```

三个观察窗口：

| 时间点 | 症状 |
|---|---|
| 启动 ~50 分钟（权重加载完） | `Segmentation fault` 于 `cuMemAlloc_v2`，或 EngineCore 反复 `No available shared memory broadcast block found in 60 seconds` |
| 服务起来后，发一个 ≥2K prefill | 4 worker 几秒内静默，GPU 0% 但显存 80G 不释放 |
| 崩溃后 | `ps` 见 `[VLLM::Worker_TP]` 为 `D`/`Zl`，`kill -9` 无效 |

## 崩溃后必须清场（否则 GPU 一直 80G）

```bash
pkill -9 -u $USER -f 'vllm.entrypoints'
pkill -9 -u $USER -f 'VLLM::Worker'
# 显存仍不释放 → reset（常被拒）或重启
sudo nvidia-smi --gpu-reset -i 0 -i 2 -i 3 -i 4
```

## 修复后的稳定配置

```bash
export NCCL_P2P_DISABLE=1
export VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=0
export VLLM_DSV41_PREFILL_DMA_RING=0
export VLLM_DSV41_MARKOV_SYMM_MEM=0
```

启动日志确认项：`Using ['PYNCCL'] all-reduce backends`，且
`GPU KV cache size: 2,014,502 tokens`，`Application startup complete`。

## 性能（本机实测 vs README）

- decode：**60–73%**（单流 prose 149.6 / code 355.6 / counting 391.4 tok/s；c=32 达 928–1907 tok/s）
- prefill 64K：**41%**（4,278 vs 10,552 tok/s）
- speculative 接受率：与 README 完全一致（无质量损失）
