# AGENTS.md — amdn223 部署维护指南（Agent 用）

> 目标机器：**amdn223**（192.168.100.223，AS-4124GS-TNR 双 EPYC 377G/256核，8× A100-ROM 20b5）
> 状态：**已定稿可服务**（2026-11-28）。decode c=32 吞吐达官方 README 的 123~138%。
> 详细背景：`docs/AMDN223-STAGE-2026-11-28.md`（本期）、`docs/AMDN223-CONTEXT-SUMMARY.md`（故障史）

## 0. 快速上手（3 条命令）

```bash
# 拉起服务（约 35 分钟到 healthy：权重 29 分 + warmup 37 秒）
ssh amdn223 'LOG=/tmp/dsv41.log nohup bash /mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh > ~/serve.out 2>&1 &'

# 健康检查
ssh amdn223 'curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health'   # 200 = OK

# 跑官方同源基准（对照 README 表）
ssh amdn223 'VLLM_API_KEY=dummy OUTPUT_FILE=/tmp/bench.jsonl bash /mnt/models/modelscope/vllm-sm80/scripts/run-standard-benchmark.sh --quick --decode-only'
```

## 1. 当前定稿配置（不要随意改动）

| 层 | 配置 |
|---|---|
| **驱动** | cmpunlocker-a100-minimal **610.43.03** 分支 `a100-minimal-610`（`/home/fouvy/cmpunlocker-a100-minimal`，带 git）|
| 驱动能力 | FMA 满速 + mailbox P2P + SM=fuse上限(+4/卡) + 170tune PLM 权限 |
| **GPU** | 0,1,2,3（SM: 112/126/126/112）|
| 启动脚本 | `/mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh` |
| 关键环境变量 | `NCCL_P2P_DISABLE=0`、`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force`、`NCCL_P2P_LEVEL=SYS`、`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` |
| 并行 | Pure TP4 + DCP1（**无** `--enable-expert-parallel`）|
| 量化路径 | MXFP8 默认（**无**降级三件套）|
| **必须** | 驱动改动后冷启动（`shutdown -h now`）；live reload 读数不作数 |

### 1.1 实际安装源（**查 vllm 版本时必看**）

> ⚠️ 本机有三棵 vLLM 源码树，版本各不相同。**判断线上跑什么，只看 `direct_url.json`，别看目录名，也别拿 `/home/fouvy/vllm-build-v41` 当基准。**

```bash
# 唯一权威：当前 site-packages 是从哪棵树装的
cat /miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages/vllm-*.dist-info/direct_url.json
```

| 位置 | 状态 | 说明 |
|---|---|---|
| `/mnt/models/modelscope/vllm-build-v41-new` | **实际安装源**，对应上游 **`642216a`** | 2026-11-26 21:32 安装（本地第二次完整编译）|
| `/home/fouvy/vllm-build-v41` | **陈旧**，对应 `552020c` | 早期构建树，**与线上不一致，勿用作基准** |
| `/mnt/models/modelscope/vllm-build-v41` | 同上（陈旧）| — |

- `manifests/vllm.env` 里的 `VLLM_BRANCH_COMMIT=552020c` 是**过期记录**，实际已装 `642216a`。
- 判断线上版本：

  ```bash
  SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages/vllm
  # 与任意 commit 比 md5
  md5sum $SP/dsv41_opt_profile.py
  # 或直接问运行时
  $SP/../../../bin/python -c "from vllm.dsv41_opt_profile import resolve_auto_profile as r; print(r())"
  ```

- **`642216a` 下 `VLLM_DSV41_OPT_PROFILE=auto` 的解析结果 = `tp4_fused`**
  （EP 关闭 + TP4 + adaptive verification）。曾误判为 `tp_auto_verification`——
  那是旧树 `552020c` 的行为（那里还没有 `tp4_fused` profile）。

### 1.2 vLLM 升级/回滚

源码树区别在 **Python 文件**，C 扩展（11 个 `.so`）在 `csrc/` 未变时**无需重编**（`552020c→6d5cb06` 已验证 `csrc/`、`cmake/`、`setup.py` 零改动）。

```bash
# 备份 / 恢复工具（已实测，备份可复现：同状态两次备份 sha256 一致）
ssh amdn223 '/home/fouvy/vllm-switch.sh backup'                     # -> ~/vllm-backup-<ts>.tgz（466MB, 10668 条目）
ssh amdn223 '/home/fouvy/vllm-switch.sh restore <backup.tgz>'       # 旧目录保留为 vllm.broken-<ts>
ssh amdn223 '/home/fouvy/vllm-switch.sh list'
```

**覆盖升级的硬约束**：
- 只替换清单内的 `.py`/`.cpp`，**绝不 `rsync --delete`**（会删掉 `.so` 和 `build*/` 目录）
- 如果升级改了 `engram_cpu_gather.cpp`，需重编 `models/deepseek_v41/common/_dsv41_engram_cpu.so`
  （`g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp -shared -fPIC`），否则 multi-shard 新符号缺失；
  单 shard 部署有 `hasattr(lib, "..._multi")` 守卫，不会因此启动失败
- **`vllm/v1/engine/core.py` 不在任何上游升级清单里**——我们本地修的 `deferred_step` bug（见 §3）不会被覆盖，
  但每次升级后仍应 `grep -c 'self.deferred_step = (scheduler_output' $SP/v1/engine/core.py` 确认返回 1
- 覆盖后必须重启（运行中的进程已把旧代码载入内存）

### 1.3 all-reduce 路径（`AR_MODE`，2026-11-29 更新）

**当前默认：`AR_MODE=lamport` → `VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1` → `pcie_node` 拓扑。**

#### 背景：为什么从 `force` 改成 `1`

我们的卡各占独立 PCIe root port（NODE 拓扑）。老的 `TwoShotAllReduce` 是 **All-to-All**：
每张卡同时向另外 3 张卡写 16B 小包 → 12 条流并发 → **AMD EPYC NBIO posted-write
credit 耗尽** → 吞吐崩塌。torch profiler 显示 decode 每步 TwoShot 占 **2.38ms（25%）**，
这就是 issue #6 里那「4ms 固定开销」的来源。

upstream **PR #8** 的修法是把 All-to-All 换成**严格 1 对 1 逐跳**：

| 行数 | 路径 | 跳数 |
|---|---|---:|
| ≤ 2（draft 步）| **RecDouble**（`rank^1` → `rank^2`）| 2 |
| ≥ 3（verify/multi-stream）| **Ring**（`0→1→2→3→0` 绕两圈）| 6 |

并发降为 1 条/卡 → credit 永不耗尽。**多绕 5 跳，但不拥塞，反而快 13.6×**（PR 微基准）。

#### 环境变量取值

| 值 | 行为 |
|---|---|
| **`1`（当前默认）** | 拓扑检查：跨 RC 且 `world_size==4` → `pcie_node`（Ring+RecDouble）；否则 `pcie` |
| `ring` | 无条件强制 `pcie_node`（跳过检查）|
| `force` | **老路径**（`pcie`，All-to-All TwoShot，即拥塞源）|
| 不设 | 拓扑检查失败时 fallback PyNCCL |

#### 实测结果（2026-11-29，HBM 1728MHz）

**最终配置 = Ring all-reduce（保留）+ lm_head 门控（已回退）。**

三轮对比（`bench-manual.sh --quick`）：

| 指标 | 补丁前 | Ring + lm_head NCCL | **Ring + lm_head CuTe（最终）** |
|---|---:|---:|---:|
| **counting c=1** | 476.0 | 630.4 | **628.6（+32.1%）** |
| **code c=1** | 423.9 | 559.5 | **558.0（+31.6%）** |
| prose c=1 | 200.2 | 227.0 | 224.5 |
| prose c=8 | 853.1 | 1018.1 | 988.0 |
| **code c=8** | 2077.1 | 1945.5 | **2058.7** |
| **counting c=8** | 2503.3 | 2310.0 | **2475.3** |
| **counting c=32** | 3704.9 | 3456.9 | **3695.0** |
| code c=32 | 3396.4 | 3119.8 | 3338.3 |
| **prefill 64K** | 9375.7 | 9153.6 | **9232.0** |
| **prefill 128K** | 9343.6 | 9103.7 | **9268.4** |

**vs README 达成率（最终配置）：**

| mode | c=1 | c=8 | c=32 |
|---|---:|---:|---:|
| prose | 80.7% | 89.9% | **93.9%** |
| code | **89.7%** | **96.2%** | 92.1% |
| counting | **87.5%** | 89.5% | 85.7% |

用户实际对话（`~/git/system/test_tps.py`，流式 4096 token）：229.8 → **281 tok/s（+22%）**，
首次超过 README prose c=1 的 278.3。

#### 关键发现：`columns.py` 的 lm_head 门控必须**关掉**

PR #8 在 `columns.py` 加了「`pcie_node` 下 `size > 64` 跳过 `AmpereAllGather`」，
让 lm_head 的 column gather 改走 NCCL Ring。作者在 **170HX + EPYC Rome** 上测得
`1031µs → 100µs`（10.3×）。

**在 A100 80GB + EPYC 3773（Milan）上结论相反，走 NCCL 更慢：**

| | counting c=8 | counting c=32 | prefill 64K |
|---|---:|---:|---:|
| lm_head 走 NCCL | 2310.0 | 3456.9 | 9153.6 |
| **lm_head 走 CuTe（回退）** | **2475.3** | **3695.0** | **9232.0** |
| 差异 | **+7.2%** | **+6.9%** | +0.9% |

原因推测与作者的回复一致：Rome 的 NBIO posted-write credit starvation 严重得多
（TwoShot 崩到 ~13µs/row），所以 NCCL Ring 的相对优势被放大；我们的 Milan 拥塞轻，
CuTe All-to-All 的 lm_head 本身就不慢，NCCL 的额外开销反而成为净损失。

**结论：只保留 all_reduce.py + mhc.py 的改动，columns.py 的改动要回退。**

切换工具：`scripts/ab-lmhead.sh on|off|status`（改完需重启）。

#### 已排除的方向

| 尝试 | 结果 |
|---|---|
| `NCCL_PROTO=Simple` | **有害**：prefill -0.9% 没恢复，c=1 反而掉 1.5~1.9%。不设 |
| `columns.py` lm_head → NCCL | **有害**：c=8/c=32 掉 7%（见上），已回退 |

> 注：`dsv41_opt_profile.apply()` 只在 `pcie_opt=="force"` 或有共享 switch 时设
> `NCCL_PROTO=Simple`；我们用 `=1` 且 NODE 拓扑，条件不成立，保持自动选择是对的。
> （PR #8 作者曾推测 `=1` 会设 Simple，实测恰好相反——`force` 才设。）

#### 改过的文件（2 个保留，1 个已回退）

| 文件 | 状态 | 改动 |
|---|---|---|
| `all_reduce.py` | **保留** | `pcie_node` 分支 + `RecDoubleAllReducePostCollapse` + `RingAllReduceW2SplitKPostCollapse` |
| `mhc.py` | **保留** | `use_recdouble_oneshot=(topo == "pcie_node")` |
| `columns.py` | **已回退** | PR #8 的 lm_head 门控已移除（见上）|

> ⚠️ PR #8 的 diff 基于 `5470fe0`（比我们的 642216a 新），hunk #10 需手工补：
> 在 `self.w2_splitk_kernels` 循环里追加 `self.ring_w2_splitk_kernels[...] = _ring_w2_splitk_kernel(...)`

#### ⚠️ 升级到新版 vllm 时必须回退**两处** AmpereAllGather 门控（2026-11-30 核查）

PR #8 已合入 `vllm` 分支（`c9c314e0`），随后又有一个同思路的提交
`3009952c`「skip AmpereAllGather in indexer on pcie_node」。两者都在
`pcie_node` 拓扑下把 CuTe AllGather 换成 NCCL，**在 A100+EPYC 3773 上实测是负收益**。

升级后需要回退的代码块：

| 文件 | 要删的代码 | 我们实测的效果 |
|---|---|---|
| `columns.py` | `if topo == "pcie_node" and size > 64: continue`（在 `init_column_gathers` 的循环内）| c=8 **−7.2%**、c=32 **−6.9%** |
| **`indexer.py`** | **`if topo == "pcie_node": return`**（在 `init_ampere_all_gather` 内，注释说 8KB/row）| **未实测，但同思路，预计同样负收益** |

indexer 的 row 只有 **8 KB**（`index_topk * 4`），比 lm_head 的 64.6 KB 更小，
6 跳 Ring 的相对开销更大 —— **更应该留在 CuTe 路径**。

**为什么作者测出来是正收益**：他在 EPYC Rome + 170HX 上，All-to-All 崩到
0.75 GB/s（Rome 的 NBIO credit starvation 极严重）；我们 Milan 代拥塞轻得多，
CuTe AllGather 本身就不慢。

**核查方法**（升级后立刻跑）：

```bash
ssh amdn223 'SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages/vllm/models/deepseek_v41/nvidia
grep -n "pcie_node\" and size > 64" $SP/specialized_decode/ampere/columns.py   # 有输出=需要回退
grep -n "if topo == \"pcie_node\":" $SP/specialized_decode/ampere/indexer.py   # 有输出=需要回退'
```

回退后用 `bench-manual.sh --quick` 对比 c=8/c=32（以本节 §1.3 的最终数据为基准）。

#### 回滚

```bash
ssh amdn223 'bash /mnt/models/modelscope/vllm-sm80/scripts/rollback-pr8.sh --dry-run'  # 预演
ssh amdn223 'bash /mnt/models/modelscope/vllm-sm80/scripts/rollback-pr8.sh'            # 执行
# 然后重启服务
```

备份在 `/home/fouvy/pr8-backup-<时间戳>/`（3 个原始 `.py`）。

#### 附：PyNCCL 对照（2026-11-28，已被 PR #8 方案取代，保留作参考）

全走 PyNCCL（`AR_MODE=nccl`）时 decode 掉 5~41%，prefill 持平。因为 NCCL 单次
all-reduce 66µs，而 Ring Lamport 只要 13~34µs。**NCCL 只适合 lm_head 那种大块传输。**

> 注意：VLLM 启动时那条「falling back to PyNCCL」的警告，对 decode 场景是误导——
> 它的前提（16B 写拥塞）是对的，但结论（换 PyNCCL）会把 decode 打得更惨。
> 正确做法是用 PR #8 的 Ring+RecDouble，而不是 PyNCCL。

## 2. 运维通道

- SSH `amdn223`（fouvy 免密）；**root 操作**：`ssh amdn223 'sudo -u hushu723 sudo <cmd>'`
- BMC：`ipmitool -I lanplus -H 192.168.1.123 -U ADMIN -P DevOp@2026 {power on|off|status|sel elist}`
- 代理（apt/pip/git）：`http://192.168.100.130:8118`（223 已写入 `/etc/apt/apt.conf.d/95proxy`）
- 工具：`bench-gpu <id|all>`（按 nvidia-smi id 跑 nvidia_bench）、`gpu-tune`、`170tune`、`hbm_mclk`、`nvml_oc`（均 sudo 免密）

## 3. 未解决问题（下次接手优先看这里）

### P0 — 稳定性长测（进行中）

用户正在连续使用 DeepSeek 观察。**长测通过前禁止引入新特性**。监控项：

```bash
# 掉卡（前科卡 e012f5b9 / SN 1322421041453）
nvidia-smi --query-gpu=index,uuid --format=csv,noheader | wc -l   # 必须 8

# 内核错误（610 固件下应为空）
ssh amdn223 'sudo -u hushu723 sudo dmesg -T | grep -iE "Xid|BUG: bad|NVRAM: Xid" | tail -5'

# P2P 高负载 NCCL 超时（force 模式新路径）
grep -iE "nccl.*timeout|watchdog" /tmp/dsv41.log | tail -5
```

### P0.5 — `deferred_step` 崩溃（已修，待上游合入）

**症状**：结构化输出（json_schema）+ DSpark spec decode + async scheduling，engine 空闲后
来请求 → `IndexError: pop from an empty deque`，EngineCore fatal，服务退出。
2026-11-28 13:07 实际发生过一次（`/tmp/llm.log.bk:1187`）。

**根因**：`vllm/v1/engine/core.py::step_with_batch_queue` 的 defer 分支只写了局部变量
`deferred_scheduler_output`，而全文件只读 `self.deferred_step`（永不赋值）→ 空队列兜底块成为死代码。

**修复**（3 行）：`self.deferred_step = (scheduler_output, exec_future)` + 入队判断改
`if self.deferred_step is None:` + 消费后清空。

**状态**：
- amdn223 `site-packages/vllm/v1/engine/core.py` **已修**（2026-11-28 15:17）
- 上游 PR：**canoziia/vllm-sm80#5** → https://github.com/canoziia/vllm-sm80/pull/5
- 仓库里已有回归测试 `tests/v1/core/test_async_structured_draft_handoff.py::test_async_structured_backfill_with_empty_batch_queue`，
  **修复前必失败、修复后通过**——上游 CI 一直在跑一个从未通过的测试
- 本地 `fix/deferred-step-structured-spec-crash`（旧 patch 流）与 `fix/deferred-step-state`（vllm 分支流）

### P0.6 — 距离上游 `6d5cb06` 还差 5 个提交（未升级）

线上 `642216a` → 上游最新 `6d5cb06`，净差 **6 个文件**：

| 文件 | 变更 |
|---|---|
| `vllm/models/deepseek_v41/nvidia/model.py` | **`c03edbf` fix**：decoder_replay 前禁用 deferred MoE finalize |
| `vllm/dsv41_opt_profile.py` | `tp4_decode` / `tp2_prefill` profile、<6 GPU vision offload 门控 |
| `vllm/models/deepseek_v41/nvidia/vl_model.py` | 同上门控 |
| `vllm/models/deepseek_v41/common/engram.py` | cross-container SHM |
| `vllm/models/deepseek_v41/common/engram_cpu_gather.cpp` | multi-shard C 函数（需重编 `.so`）|
| `vllm/models/deepseek_v41/attention.py` 等 | YOCO / TP2（TP4 用不上）|

**`c03edbf` 与我们高度相关**：其 commit message 明确写「`mhc_all_reduce_max_tokens()` 超过 sliding_window
（例如 `192 > 128`）时 decoder_replay 崩溃」——我们正好 `max_cudagraph_capture_size=192`。**升级前优先考虑单独 cherry-pick 这个 fix。**

### P1 — 卡分组优化（物理操作，零风险）

把 4 张 126 SM 卡放同一 TP4 组（减少同步木桶效应）：

| 卡（SN）| UUID 前8 | SM | 建议 |
|---|---|---|---|
| bb31e5e0 / 1322421042131 | bb31e5e0 | 126 | 推理组 |
| b593b68e / 1322421041294 | b593b68e | 126 | 推理组 |
| e012f5b9 / 1322421041453 | e012f5b9 | 126 | 推理组（⚠️ 掉卡前科，盯紧，不稳换 7daa6710）|
| 7ce93894 / 1322621037376 | 7ce93894 | 126 | 推理组 |
| 7daa6710 / 1322421000195 | 7daa6710 | 122 | 备选 |
| b2326bb2 / 1322321054269 | b2326bb2 | 112 | 二组 |
| 854eaaf1 / 1322321054493 | 854eaaf1 | 112 | 二组 |
| 16a3147f / 1322321009828 | 16a3147f | 104 | 二组 |

换卡后 `CUDA_VISIBLE_DEVICES` 同步更新（脚本 `GPUS=`），并重跑 `bench-gpu all --quick` 验证。

### P2 — HBM 超频 ✅ **已于 2026-11-28 17:04 完成并验证**

**当前状态：HBM 1728 MHz（NDIV 64），8/8 卡全部生效。**

```bash
# 已执行（2026-11-28 16:56 安装，17:04 冷启动后生效）
cd /home/fouvy/cmpunlocker-a100-minimal
sudo ./install.sh --sm-unlock --p2p --mclk-ndiv=64
sudo shutdown -h now

# 验收记录（全部通过）：
#   dmesg | grep HBMPLL_OC → 8 卡均 "start NDIV 56->64 (1512->1728 MHz)"
#                             + "done, 12 FBPAs at NDIV=64 (1728 MHz)"
#                             + post-GSP lock=1
#   hbm_mclk get → NDIV 64 (1728 MHz) COEFF 0x00014001 lock 1
#                  PLM 0xffffffdf (host-write enabled)  ← 超频前是 BLOCKED
#   nvidia-smi clocks.mem → 全部 1728 MHz
#   SM 数 → 0-3 卡 126/126/126/126（推理组，fuse 上限）
#   Xid / 内核错误 → 0 条
```

**注意**：运行时直写不可用（A100 GSP init 后收回 UNICAST PLM 的 L0 写权限）。
只能编译期。风险：有 `cmpSafe=1` 应急开关 + `../remove.sh --yes` 回退。

**回退方式**：
```bash
cd /home/fouvy/cmpunlocker-a100-minimal
sudo ./install.sh --sm-unlock --p2p --mclk-ndiv=56   # 回到 1512 MHz
sudo shutdown -h now
```

**待验证**：超频对吞吐的实际增益尚未测量（超频后服务刚拉起，需重跑
`scripts/bench-manual.sh --quick` 与超频前基线对比）。
超频前基线（2026-11-28 16:52, 1512 MHz）：
c=1 prose 190.0 / code 403.2 / counting 456.5；
c=32 prose 1669.7 / code 3368.5 / counting 3676.6。

### P3 — 核心超频（可选）

`nvml_oc -i <id> <offset> 0`（+250MHz 档，220 验证过），功耗墙当前 300W 需同步调整。

### P4 — issue #2 收尾（canoziia/vllm-sm80）

整理成英文简报：610 vs 615 的 RECONFIG 差异（615 封了 `0x820a40`）、
mailbox P2P 在 20b5 的完整解锁方法、force/SYS 的调优数据（c=32 +70~93%）。
**必须注明是 cmpunlocker 解锁驱动环境**，不能写成"官方驱动 bug"。

## 4. 已知陷阱（踩过的坑）

| 坑 | 说明 |
|---|---|
| **CUDA 序 ≠ nvidia-smi 序** | torch 的 device index 与 PCI 序不同！用 UUID 归位（`bench-gpu` 已内建此逻辑）|
| **live reload 不作数** | SM-RECONFIG / PLM / PLL 全部在 POSTBL 窗口，必须冷启动 |
| **driver 目录冲突** | `/lib/modules/.../updates/` 下 `dkms/` 与 `cmpunlocker/` 并存时 modprobe 可能选错；只保留 cmpunlocker/ |
| **卡死时不要 kill** | 卡死状态下 kill -9 vLLM 会触发整机僵死（3 次实测），直接 BMC 断电 |
| **GSP 会锁回 PLM** | 驱动 POSTBL 写入成功后 GSP init 会收回 L0 写权限（UNICAST/MEM_GATE），读取正常但直写被拒 |
| **615 封了 RECONFIG** | 615 的 A100 GSP 静默丢弃 `0x820a40` 写入（读回 0x0），SM 少 4/卡；要 SM 就留在 610 |
| **NAS Engram 分片** | 47/48 两个 101G 分片曾从 NAS 消失，现已拷回（下游若缺先查 NAS 而非本地副本）|
| **apt 403** | 清华源封了本内网 IPv4 出口；走本机 8118 代理（已配置）|
| **三棵源码树版本不同** | `/home/fouvy/vllm-build-v41`=552020c（旧）、`/mnt/.../vllm-build-v41-new`=642216a（**实际安装源**）；查版本只看 `direct_url.json`，见 §1.1 |
| **别拿目录名当版本** | `vllm-build-v41-new` 的 "-new" 只是命名，真实版本要 md5 比对；误判会导致性能分析全错 |
| **重启前不清 cache 会更慢** | 模型 475GiB 装不进 161GiB 内存，残留 page cache 拖慢 NFS 冷读；启动脚本已内置 evict，见 §5.2 |
| **不要调 NFS read_ahead** | 默认 128 是对的。调 4096 会让真实并发加载慢 3 倍（3.5→1.2 Gb/s），见 §5.1 |
| **不要用 nocache / O_DIRECT** | 实测比 page cache 慢 28%，且与 mmap 不兼容会让 safetensors 加载失败，见 §5.1 |
| **`shutdown -h` 后要手动开机** | `-h` 是 poweroff 不是 reboot；超频的 PLM 写入需冷启动 POSTBL 窗口 |
| **`AR_MODE` 用默认 lamport（`COLLECTIVES=1`）** | 走 PR #8 的 `pcie_node` Ring+RecDouble；改成 `force` 会退回 All-to-All 拥塞路径，c=1 掉 32%。见 §1.3 |
| **PR #8 只保留 2 个文件** | `all_reduce.py`+`mhc.py` 保留；**`columns.py` 的 lm_head 门控必须回退**（我们机器上走 NCCL 反而慢 7%）。重装 vllm 会全丢，用 `rollback-pr8.sh --list` 查备份，见 §1.3 |
| **升级 vllm 后要回退两处 AllGather 门控** | `columns.py`（size>64）**和** `indexer.py`（`if topo == "pcie_node": return`）都要删，否则 c=8/c=32 掉 7%。核查命令见 §1.3 |
| **别加 `NCCL_PROTO=Simple`** | 实测有害：prefill 没恢复，c=1 掉 1.5~1.9%。保持不设，见 §1.3 |

## 5. 关键数字（对照基准）

| 指标 | 值（2026-11-29 最终配置） | 备注 |
|---|---|---|
| decode c=1 prose | **224.5 tok/s** | 8.42 ms/步，acc 1.89 |
| decode c=1 code | **558.0 tok/s** | 9.98 ms/步 |
| decode c=1 counting | **628.6 tok/s** | 9.45 ms/步，acc 5.88 |
| decode c=8 prose | 988.0 tok/s | 14.25 ms/步 |
| decode c=8 counting | **2475.3 tok/s** | 19.37 ms/步 |
| decode c=32 counting | **3695.0 tok/s** | 51.95 ms/步 |
| prefill 64K / 128K | 9232.0 / 9268.4 tok/s | c=1, cold |
| 实际对话（test_tps.py）| **281 tok/s** | 流式 4096 token，**已超 README 的 278.3** |

**vs 最新 README（`origin/main@14049d3`）达成率：**

| mode | c=1 | c=8 | c=32 |
|---|---:|---:|---:|
| prose | 80.7% | 89.9% | **93.9%** |
| code | **89.7%** | **96.2%** | 92.1% |
| counting | **87.5%** | 89.5% | 85.7% |

> **最终配置 = Ring all-reduce + lm_head 走 CuTe（回退 PR #8 的 columns.py 改动）。**
> c=8/c=32 因此从 −7% 恢复到接近补丁前水平，而 c=1 的 Ring 收益完整保留。

> 相较 11-28 的基线（c=1 只有 66~72%），PR #8 补丁把低并发差距从 ~30% 收窄到 10~18%。
> 剩余差距推测仍是 NODE 拓扑（无共享 PCIe switch）导致，已在 issue #6 追问作者硬件。

> **数值口径历史**：11-28 03:21 / 16:52 的旧数据（c=1 prose 184~190）是
> **HBM 1512MHz + All-to-All** 时的成绩，已被上表取代。当时误判「线上是 552020c」
> 导致对照的 README 版本错，实际是 642216a。

**低并发曾是最主要短板（2026-11-28 基线，已被 §1.3 的 PR #8 补丁大幅改善）：**

| （11-28 旧数据） | c=1 | c=8 | c=32 |
|---|---:|---:|---:|
| prose | 68% | 76% | 84% |
| code | 65% | 93% | 93% |
| counting | 64% | 88% | 85% |

> 当时的判断是「c=1 完全带宽受限」——这个判断**只对了一半**。
> 真正的元凶是 All-to-All PCIe 拥塞（见 §1.3），换 Ring 后 c=1 从 64~65% 升到 87~90%。
> 剩下的 10~18% 差距才可能归因于带宽/拓扑。

| 其他 | 值 | 备注 |
|---|---|---|
| P2P 带宽 | 25 GB/s | mailbox，内容校验 PASS |
| 8 卡 SM 合计 | 968 | 610 下 = fuse 潜力上限 |
| **HBM 频率** | **1728 MHz** | NDIV 64，2026-11-28 超频；原 1512 MHz |
| **启动耗时** | **~24 分钟** | 权重 1011s；NAS 侧约 3.5 Gb/s，受 10GbE 链路限制（见 §5.1）|
| P2P 缓存校验 | 0.6 s | 同 boot 内二次检查 |
| 实际 profile | `tp4_fused` | `auto` 在 `642216a` 下解析结果（§1.1）|
| 无 LMCache | — | README 基准带 LMCache，prefill 不可直接比 |

### 5.1 ⚠️ 不要调 NFS read_ahead（2026-11-28 踩坑，**曾被错误记录为优化项**）

**`read_ahead_kb` 保持默认 128。调到 4096 会让真实加载慢 3 倍。**

踩坑经过（留作教训）：

单线程合成测试（`dd` 读 256 MiB × 6 分片，每次读前驱逐 cache）显示
128KB→314 MB/s、4096KB→1101 MB/s，于是误判为 +250% 优化，写进了
`/etc/tmpfiles.d/nfs-readahead.conf` 并重启验证。

**真实加载反而崩了**：跑十几分钟才加载 30% 权重，NAS 侧观测网速从正常的
**3.5 Gb/s 掉到 1.2 Gb/s**。用户立即改回 128 并重启恢复。

**合成测试为什么错：**

| 合成测试 | 真实加载 |
|---|---|
| 单线程顺序读 | **4 个 TP worker 并发**读不同分片 |
| 每次读前驱逐 cache | 连续读 475 GiB |
| 512 MiB 短片段 | 长时间持续压力 |

4 路并发时每条流都预读 4 MiB，**预读数据在 page cache 里互相挤占**，
加上 NFS 服务端 RPC 排队，把有效带宽打掉三分之二。

**正确基线：NAS 侧约 3.5 Gb/s（≈437 MB/s），权重加载 1011~1033 s。**

> ⚠️ **`nocache` / `O_DIRECT` 同样是错的方向**：实测 `iflag=direct` 只有 **279 MB/s**，
> 比 page cache 的 386 MB/s 还慢 28%；且 `O_DIRECT` 与 `mmap` 不兼容，
> safetensors 加载会直接 `EINVAL` 失败。`nocache` 通过 LD_PRELOAD 拦截**所有** open()，
> 连 `.so` 加载都会被影响，风险极高。

**教训：涉及并发 IO 的参数，必须用真实加载验证，不能信单线程合成测试。**

### 5.2 启动前清 page cache（辅助，未验证是否有实际收益）

模型 **475 GiB** 远大于可用内存 **161 GiB**。上一轮加载留下的 page cache 是
装不进内存的残留脏页，新文件读入时触发反复 evict 写回，**拖慢 NFS 顺序读**。

实测：冷 cache 启动权重加载 **1011 s**；此前记录的 35 分钟（权重 29 分）
推测是受残留 cache 拖累。**注意这条与 §5.1 同批测出，尚未用真实并发加载单独验证**——
如果将来发现清 cache 也没带来改善，应一并撤掉。

> 补充（2026-11-28 实测）：4 个 TP worker 的 `read_bytes` 合计 511 GB，
> 与模型 475 GiB 基本相等 —— **各 worker 读的是不同分片，没有重复读**，
> 所以 page cache 本来也起不到跨进程去重的作用。

**启动脚本已内置**（`CACHE_POLICY=evict` 默认）：

```bash
# 手动查看/清理
ssh amdn223 '/miniconda3/envs/vllm-dsv41-a100-v2/bin/python \
  /mnt/models/modelscope/vllm-sm80/scripts/warm-model-cache.py --status'
ssh amdn223 '/miniconda3/envs/vllm-dsv41-a100-v2/bin/python \
  /mnt/models/modelscope/vllm-sm80/scripts/warm-model-cache.py --evict --sync'

# 启动脚本里控制
CACHE_POLICY=skip bash deepseek_v41_flash_tep4.sh   # 跳过
CACHE_POLICY=warm bash deepseek_v41_flash_tep4.sh   # 反向预读（本机无意义，模型装不下）
```

实测效果：48 个文件 475 GiB，耗时 **33 s**，命中率 57.5% → 0%，
释放 **155 GiB** buff/cache，运行中的服务 health 保持 200 不受影响。

> **为什么不用 `sync; echo 3 > drop_caches`**：需要 root（llm 用户无 sudo），
> 且会清掉**全系统** cache 影响其他服务。`posix_fadvise(DONTNEED)` 只作用于
> 指定文件，普通用户即可。
| 8 卡 SM 合计 | 968 | 610 下 = fuse 潜力上限 |
| 启动耗时 | ~35 分钟 | 权重 29 分（NFS 4×467G 读放大）|
| P2P 缓存校验 | 0.6 s | 同 boot 内二次检查 |

## 6. 文档索引

| 文档 | 用途 |
|---|---|
| `docs/AMDN223-STAGE-2026-11-28.md` | 本期阶段总结（最重要的入口）|
| `docs/AMDN223-CONTEXT-SUMMARY.md` | 11-27 完整上下文（六轮故障史、Bug A/B/C、内核取证）|
| `docs/P2P-170HX-ROOT-CAUSE.md` | 170HX P2P 虚报根因（历史）|
| `docs/DEPLOY-TEP4-AMDN223-HOST.md` | 早期 host 部署步骤 |
| `/home/fouvy/cmpunlocker-a100-minimal`（223）| 驱动源码树，git 分支 a100-minimal-610 |
| `/home/fouvy/vllm-switch.sh`（223）| vLLM 备份/覆盖/回滚工具（见 §1.2）|
| `canoziia/vllm-sm80#5` | `deferred_step` 崩溃修复 PR（见 §P0.5）|
