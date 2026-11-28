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

### P2 — HBM 超频（长测通过后）

当前 HBM 1512 MHz（NDIV 56），220/222 的 170HX 跑 1728（+14% 带宽）。

```bash
cd /home/fouvy/cmpunlocker-a100-minimal
sudo ./install.sh --sm-unlock --p2p --mclk-ndiv=64    # 1728 MHz
sudo shutdown -h now
# 验收：dmesg | grep HBMPLL_OC  → "done, 12 FBPAs at NDIV=64" + post-GSP lock=1
#       gpu-tune HBM 列 → 1728
#       bench-gpu 0 --quick  → Global Read 1574 → ~1800 GB/s
```

**注意**：运行时直写不可用（A100 GSP init 后收回 UNICAST PLM 的 L0 写权限，
验证过 `0xffffffdf→0xffffffcf`、MEM_GATE `0xffffffff→0x0`）。只能编译期。
风险：有 `cmpSafe=1` 应急开关 + `../remove.sh --yes` 回退；逐档 59→64→68，每档 memtest。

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

## 5. 关键数字（对照基准）

| 指标 | 值 | 备注 |
|---|---|---|
| decode c=1 prose | 184 tok/s | force 前 157 |
| decode c=8 code | 1,999 tok/s | README 1771（113%）|
| decode c=32 counting | 3,687 tok/s | README 2990（123%）|
| prefill 128K | 8,959 tok/s | README 10,492（85%）|
| P2P 带宽 | 25 GB/s | mailbox，内容校验 PASS |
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
