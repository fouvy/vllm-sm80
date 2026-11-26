# amdn223 启动崩溃 / 运行死锁根因与复现（2026-11-26）

## 一句话结论

amdn223 的 10 张卡中 **8 张是 CMP 170HX（PCI `10de:20c2`，原厂 ROM 仅刷了 name string），
2 张是真 A100 ROM（`10de:20b5`）**。170HX 原厂 ROM 对 P2P / CUDA IPC 有裁剪，
**驱动层却虚报 P2P 可用**。vLLM 的 SM80 PCIe 优化路径（IPC 裸缓冲 DMA ring、Lamport
P2P 集合通信）相信这个声明，于是：

| 现象 | 发生阶段 |
|---|---|
| `Segmentation fault` 于 `cuMemAlloc_v2` | 启动：模型 `__init__` 尾部建 DMA ring |
| EngineCore 卡死 5 小时（`No available shared memory broadcast block`） | 启动：KV profiling 阶段跨 worker barrier |
| 运行时死锁：prefill 2366 tok/s 跑到一半 4 worker 全部静默，4 分钟后 RPC 超时 | 服务 35 分钟后 |
| 每次崩溃后 GPU 显存泄漏（`memory.used` 80G、`compute-apps` 查不到持有者、D/Z 状态进程杀不掉） | 崩溃后，只能 reset/重启 |

**修复：全禁 P2P，通信走共享内存 + PyNCCL（与 llm 用户的 GLM 服务同款配置）。**

## 卡型分布（实测）

| GPU | PCI | Device ID | 类型 |
|---|---|---|---|
| 0 | 01:00.0 | **20c2** | 170HX（我们的部署）|
| 1 | 21:00.0 | 20b5 | 真 A100 ROM |
| 2 | 23:00.0 | **20c2** | 170HX（我们的部署）|
| 3 | 41:00.0 | **20c2** | 170HX（我们的部署）|
| 4 | 61:00.0 | **20c2** | 170HX（我们的部署）|
| 5 | 81:00.0 | 20c2 | 170HX（GLM 服务）|
| 6 | A1:00.0 | 20c2 | 170HX（GLM 服务）|
| 7 | C1:00.0 | 20c2 | 170HX（GLM 服务）|
| 8 | C2:00.0 | 20b5 | 真 A100 ROM |
| 9 | E1:00.0 | 20c2 | 170HX（GLM 服务）|

查法：

```bash
lspci -n -s 01:00.0    # 输出 10de:20c2 = 170HX ROM
```

## 硬证据：同机 GLM 服务的 P2P 自检失败

llm 用户的 GLM-5.3-Flash 服务（`/tmp/llm.log`）启动时有一个 P2P 数据校验：

```
[p2p] P2P disabled: advertised but data check failed:
      p2p-probe: cudaMemcpyPeer mismatch on owner 1 at byte 0 size 131071
[p2p] enabled=0 custom_all_reduce=0 NCCL_P2P_LEVEL=unset
(Worker pid=4843) INFO [cuda_communicator.py:404] Using ['HOSTSHM', 'PYNCCL']
      all-reduce backends (in dispatch order) for group 'tp:0'
```

**驱动/OS 层说 P2P 可用（`cudaDeviceCanAccessPeer` = 1），实际 `cudaMemcpyPeer`
一个字节都没写对。** GLM 的 vLLM 树带这个自检，失败后自动降级，所以它稳定跑数日；
官方 vLLM 分支没有这个自检，轻信声明 → 崩。

## 复现方法

### A. 静态确认卡型（10 秒，最可靠）

```bash
lspci -n | grep 10de | sort -k1
# 出现 10de:20c2 的卡即 170HX ROM，P2P 不可信
```

### B. IPC 路径探测（`/mnt/models/modelscope/vllm/p2p-probe.py`）

```bash
cd /mnt/models/modelscope/vllm
CUDA_VISIBLE_DEVICES=0,2,3,4 python3 p2p-probe.py      # 两两组合，128KB+1 字节
echo $?                                                # 1 = 有虚报的卡对
```

> **前提条件**：探测必须在**卡空闲**时跑，且需要在**大量负载/长时间**下重复。
> 本仓库的探测脚本在 1MB/16MB/128MB × 20 轮 × 六对卡的压力版测试中**未能复现**
> （全部 PASS）——说明故障在 CUDA IPC 句柄 + kernel 级 P2P 写路径上，而非
> `cudaMemcpyPeer` 路径。这也是为什么不能只靠探测脚本判断，必须看抓到的崩溃栈。

### C. 直接复现崩溃（最接近真实，代价 ~15 分钟）

去掉下面四个开关（即本仓库 README 的默认 P2P 配置）：

```bash
# ❌ 不要设置（PN 是会导致崩溃的配置）
unset NCCL_P2P_DISABLE
export VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1     # tep4_fused 默认
export VLLM_DSV41_PREFILL_DMA_RING=auto         # tep4_fused 默认
export VLLM_DSV41_MARKOV_SYMM_MEM=1             # tep4_fused 默认
```

然后正常启动 TEP4。观察点：

1. 启动日志是否出现 `Segmentation fault` 于 `cuMemAlloc_v2`（约 50 分钟加载后）
2. 或 EngineCore 出现连续的 `No available shared memory broadcast block found in 60 seconds`
3. 或服务正常起来后（`Application startup complete`），发一个 **≥2K 输入的 prefill 请求**，
   4 个 worker 在几秒内全部静默、`nvidia-smi` GPU 利用率归 0 但显存不释放

崩溃后特征（可用于确认）：`ps` 看到 `[VLLM::Worker_TP]` 处于 `D` 或 `Zl` 状态，
`kill -9` 无效，`nvidia-smi --query-compute-apps` 查不到占用者但显存仍 80G。

### D. 观察 GLM 的做法（参考实现）

```bash
grep -E '\[p2p\]|all-reduce backends' /tmp/llm.log | head
```

## 修复配置（已验证稳定）

`models/deepseek-v4.1-flash/scripts/serve-tep4-amdn223.sh` /
`/mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh`：

```bash
export NCCL_P2P_DISABLE=1                    # NCCL 内部不走 P2P，改走 SHM
export VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=0  # 关 CuTe Lamport P2P all-reduce
export VLLM_DSV41_PREFILL_DMA_RING=0         # 关 Copy-Engine Ring DMA（IPC 裸缓冲）
export VLLM_DSV41_MARKOV_SYMM_MEM=0          # 关 Markov Lamport 邮箱
```

启动日志应出现（与 GLM 一致）：

```
Using ['PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'
```

若出现 `HOSTSHM` 在列表里说明 vLLM 的 host-staged all-reduce 可用（部分版本）；
GLM 的树是 `['HOSTSHM', 'PYNCCL']`，官方 vLLM 分支目前只剩 `['PYNCCL']`。

## 性能代价（同一台机器实测，空闲状态）

4× 170HX（GPU 0,2,3,4），250–300W 功耗墙，decode `max_tokens=500`：

| 模式 | c | 本机实测 tok/s | README（PIX + P2P 全开） | 比率 |
|---|---:|---:|---:|---:|
| prose | 1 | 149.6 | 211.9 | 71% |
| prose | 8 | 491.8 | 818.2 | 60% |
| prose | 32 | 928.6 | 1398.2 | 66% |
| code | 1 | 355.6 | 488.6 | 73% |
| code | 8 | 1181.4 | 1770.8 | 67% |
| code | 32 | 1731.8 | 2851.3 | 61% |
| counting | 1 | 391.4 | 563.7 | 69% |
| counting | 8 | 1348.5 | 2115.5 | 64% |
| counting | 32 | 1907.5 | 3192.3 | 60% |

Cold prefill（c=1）:

| 输入 | 实测 tok/s | README 64K | 比率 |
|---|---:|---:|---:|
| 8K | 4,034 | — | — |
| 32K | 3,663 | — | — |
| 64K | 4,278 | 10,552 | 41% |

Speculative decode 接受率与 README 完全一致（code 5.49 / counting 5.88），
说明**模型质量无损，纯粹是通信开销**。

差距来源（按贡献排序）：

1. **拓扑**：本机 0,2,3,4 分布在两个 NUMA / 跨 CPU root complex（`nvmlDeviceGetTopologyCommonAncestor`
   = NODE/SYS），README 是单 PCIe switch（PIX/PXB）。跨 RC 通信延迟高一个数量级。
2. **全禁 P2P**：prefill 的 GB 级跨卡消息全部走 CPU 内存中转（prefill 受损最重 —— 41%）。
3. 同机 GLM 服务同时满载（GPU 5,6,7,9 各 98%），共享 PCIe/内存带宽。

## 想要更高性能的可行路径

| 方案 | 收益 | 成本 |
|---|---|---|
| 换 4 张真 A100 ROM（`20b5`）的卡 | 可开全 P2P，接近 README 数字 | 硬件 |
| 4 张卡插到同一 PCIe switch 下 | 拓扑升到 PIX，Lamport P2P 门控自动放行 | 硬件/机箱 |
| 给上游补丁：给 DMA Ring 加 PIX/PXB 门控 | 至少让配置在 NODE 拓扑上自动降级 | 软件（低） |
| 折中：只关 DMA Ring（保留 `NCCL_P2P_DISABLE` 不设） | prefill 更快，但**运行时会死锁**（本机实测 35 分钟内必崩） | ❌ 不可行 |

## 附：170HX 上已确认不可用的特性

| 特性 | 环境变量 | 状态 |
|---|---|---|
| Copy-Engine Ring DMA（IPC 裸缓冲） | `VLLM_DSV41_PREFILL_DMA_RING` | ❌ 启动 segfault |
| CuTe Lamport P2P all-reduce | `VLLM_DSV41_AMPERE_PCIE_COLLECTIVES` | ❌ 跨 RC 下由拓扑门控自动关 |
| Markov Lamport 邮箱 | `VLLM_DSV41_MARKOV_SYMM_MEM` | ❌ 同门控，显式关闭兜底 |
| NCCL P2P 传输 | `NCCL_P2P_DISABLE` | ❌ 必须设 1 |
| FlashInfer PCIe IPC all-reduce | 自动探测 | ❌ 不在选中列表 |
| 纯单卡内核（MXFP4 MoE、MXFP8 dense、indexer、SWA、Engram） | — | ✅ 全部正常 |

## 附：崩溃后的清场

崩溃会让驱动丢失 CUDA context 且不回收显存，进程进入 `D`/`Zl` 状态后 `kill -9` 无效。

```bash
# 1. 先尝试正常终止
pkill -u fouvy -f 'vllm.entrypoints'
pkill -9 -u fouvy -f 'VLLM::Worker'

# 2. 若显存仍被占（compute-apps 查不到持有者），只能：
sudo nvidia-smi --gpu-reset -i 0 -i 2 -i 3 -i 4    # 常被拒（"In use by another client"）
# 3. 兜底：重启机器（同时清 VF offset、D 状态进程）
```
