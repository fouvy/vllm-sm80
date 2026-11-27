# amdn223 部署全记录与故障总结（上下文压缩前存档）

> 2026-11-27 写入。本文是 amdn223 DeepSeek-V4.1-Flash 部署过程（2026-11-25 ~ 11-27）的
> 完整上下文存档，供会话压缩后继续使用。相关文档：`P2P-170HX-ROOT-CAUSE.md`、
> `DEPLOY-TEP4-AMDN223-HOST.md`、GitHub issue #2（canoziia/vllm-sm80）。

## 1. 目标与环境

- **任务**：在 amdn223（192.168.100.223，Supermicro AS-4124GS-TNR，双 EPYC 377G 内存，256 核）
  上裸机部署 DeepSeek-V4.1-Flash-1017（467G 官方原版权重，NAS `/mnt/models/modelscope/`）
- **GPU**：曾用 GPU 0,2,3,4（4× CMP 170HX，`10de:20c2` 原厂 ROM）；**已换**为
  **GPU 0,1,3,4（4× A100 ROM，`10de:20b5`）**（GPU8 也是 20b5；其余 5,6,7,9 是 20c2，
  由 llm 用户跑 GLM-5.3-Flash 服务，端口 8001，不能动）
- **部署形态**：host conda（非容器），`/miniconda3/envs/vllm-dsv41-a100-v2`
  （Python 3.12.16，torch 2.14.0+cu130，vllm 0.0.0+v41-sm80 源码安装）
- **工具链**：`/usr/local/cuda-13.0` + conda-forge gcc13 在 `/home/fouvy/gcc13/bin/`
- **SSH**：本机（192.168.100.130）免密到 amdn223（fouvy）；**hushu723 有 sudo NOPASSWD ALL**
  （`sudo -u hushu723 sudo <cmd>` 可执行 root 操作）——这是这台机器的运维后门
- **BMC**：192.168.1.123，ADMIN/DevOp@2026，`ipmitool -I lanplus -H ... ` 可远程管理
- **代理**：223 无外网，走本机 `192.168.100.130:8118`（pip/apt/git 全靠它）

## 2. 当前部署状态（截至本文写入）

- ✅ **vLLM 新版已装**：`642216a`（2026-11-26 晚的 vllm 分支头，Pure TP4 默认栈，
  +9 commits：流式 safetensors 加载、Engram mlock、OnlineCostModel v2、PD 分离等）
  安装在 `vllm-dsv41-a100-v2`，import 验证通过
- ✅ **7 个 native 扩展 .so 已拷贝**（源码零变化，从旧环境复制；含新增的
  `engram_cpu_gather.cpp` 对应 `_dsv41_engram_cpu.so`）
- ✅ **Engram 大分片本地化**：`/opt/dsv41/` 放了分片 47（101535150936B）和 48
  （101537926640B），字节数与 NFS 源精确一致；模型目录里这两个名字已软链到本地盘
- ✅ **zram 192G**（lz4）+ 旧 8G 文件 swap 已禁用；sysctl 已调：
  `dirty_background_bytes=4G, dirty_bytes=12G, min_free_kbytes=256M`
- ⚠️ **服务未拉起**：最后一次启动（00:18）卡在 `layers.14.engram.k_weight` 处
  **6.5 小时**（GPU 100%/70W 空转），08:06 出现 915 条内核 BUG 后整机僵死，强制重启
- ⚠️ 机器刚重启（11-27 08:2x），一切干净，服务待重启验证

## 3. 故障全记录（按轮次）

| 轮 | 卡型 | 配置 | 死法 | 备注 |
|---|---|---|---|---|
| 1 | 170HX | tep4_fused 全开 | DMA Ring 分配 segfault（cuMemAlloc_v2，Xid 175 显存子系统超时+PF FLR 失败）| 170HX ROM 不支持 gpu-reset → 必须整机重启 |
| 2 | 170HX | 关 DMA Ring | KV profiling 死锁 5 小时（GPU 0%，utime 冻结）| 真 hang |
| 3 | 170HX | 同上+md5 中断 | 服务跑了 35 分钟，一次 2.3K prefill 触发运行时死锁 | GPU 100%/80W 假占用 |
| 4 | 170HX | 拷贝分片时 | cp 进程 D 状态 + 整机僵死（bad page cache）| 强制重启 |
| 5 | 170HX×4 换 A100 后 | P2P 开 | Pure TP4 首启：capture 卡 21 分钟→6.5 小时死循环 | 见 §4 bug A |
| 6 | A100 | MXFP8 降级三件套+Engram 本地盘 | **第 7 轮（11-27 09:38）：warmup 期卡死在 cuModuleLoadData**——Triton 编译完 fused_q_kv_rmsnorm 后向 GPU 加载 cubin 永久阻塞，4 worker 在 libcuda 空转烧 CPU（utime 500/5s）、GPU 100%/70W 假占用；间隔 40s 两次抓栈同点=真 hang | 新 bug 签名：与 Bug A（kernel launch 阻塞）**不同位置、同一模式**（libcuda 内空转不返回）。显存 79.4G/80G 近满时触发。MXFP8 降级已生效（没再卡 dequant kernel），撞上了更底层的驱动问题——解锁驱动嫌疑进一步加重 |

## 4. 已定性的三个 Bug（均记录在 issue #2）

### Bug A：`dequant_marlin_mxfp8_kernel` 在 Engram pinned 场景下 launch 永久阻塞
- py-spy --native 抓到 CPU 线程停在 `dsv41_r2::dequant_marlin_mxfp8` 的
  cudaLaunchKernel 内部（libcuda 615.71.09 帧），GPU 100% 占用但功耗仅 70-75W（真实
  计算应 250W+），无 Xid；kernel 源码（native/dsv41_r2/*.cu:1933）静态审查无死循环
  可能（两个循环都是编译期固定次数）→ 是 **stream 阻塞**，不是 kernel 死循环
- 触发条件：Engram pinned 内存（`cudaHostRegister` 24GB×4，mlock，/dev/shm 的
  psm_* 文件）初始化完成后，warmup 期的第一个 MXFP8 dequant launch
- **Workaround（已验证有效）**：`VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=1` +
  `VLLM_DSV41_DENSE_MXFP8=0` + `VLLM_DSV41_DENSE_MXFP8_DECODE=0`
  （dense 层 BF16 预转，绕开该 kernel）
- **已写入 issue #2 评论**（canoziia 已回复：建议 Pure TP4 + 最新 compose，
  容器启动到 healthy 只要 5 分钟——**他的环境有 PCIe switch/正常拓扑**）

### Bug B：`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300` 默认值误杀大 prefill
- 大 prefill 的单次 forward 可以合法超过 5 分钟（MXFP4 MoE + 3072 batched tokens）
- py-spy 证明 worker 在真算（utime 增长）但 EngineCore 判死
- **已修**：脚本里 `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800`

### Bug C：170HX ROM 虚报 P2P 能力
- `cudaDeviceCanAccessPeer`=1 但 IPC/数据路径不可靠（GLM 部署的自检曾抓到
  `cudaMemcpyPeer mismatch on owner 1`）
- 170HX ROM 还不支持 `nvidia-smi --gpu-reset`（Not Supported）→ 崩了只能整机重启
- **已修**：换 20b5 A100 ROM 卡

## 5. 最新发现：内核 BUG: Bad page map（整机僵死的直接证据）

今晚（11-27 08:08）机器再次僵死后重启，journal 里抓到 915 条内核 BUG：

```
BUG: Bad page map in process pt_nccl_watchdg  pte:3adf3a963ba23b17 pmd:20348b2067
BUG: Bad page map in process VLLM::Worker_TP...
BUG: Bad page map in process ZMQbg/Reaper ...
MM_SWAPENTS val:-171（swap 计数为负=记账破坏）, MM_SHMEMPAGES val:512
```

- **触发进程**：`pt_nccl_watchdg`（NCCL watchdog 线程）、vLLM worker、ZMQbg/Reaper
  —— 全部是 vLLM 栈的进程
- **时间**：全部集中在 08:08:28-08:08:38（10 秒内爆发），即推理服务僵死 ~10 分钟后
- **pte 值形态异常**（如 `3adf3a963ba23b17`——低位 flags 区域出现不该有的位）
- **关键排除项**：EDAC 计数器 mc0/mc1 的 CE/UE 全为 0，journal 无 MCE 硬件错误
  → **主机内存硬件无 ECC 错误记录**（不是比特翻转）
- **最可能根因（2026-11-27 修正）**：223 上的驱动**不是官方 615.71.09**，而是
  cmpunlocker-615 合并版自编译模块（`/mnt/models/nvidia/cmpunlocker-615/
  cmpunlocker-615-mixed-gen4-20261121.tar.gz`，上游 2c7e2ec + sec2/bar1/gen3post
  patch）。且 `/etc/modprobe.d/cmp-gen3.conf` 里
  `RmForceEnableGen2=1;RMPcieLinkSpeed=0xF;CmpGen3=1;ForceP2P=0x11` + `cmp_pcie_gen=4`：
  - **FMA/SM 解锁 payload 对 0x20B5（A100-ROM 卡）也生效**（README 明确 gate 含
    0x20B5）——我们的卡是 170HX 刷 A100 ROM + FMA 解锁，GSP init 时被写寄存器
  - **ForceP2P=0x11 在驱动层强制开 P2P**——即使 NCCL_P2P_DISABLE=1（NCCL 层），
    驱动仍虚报 P2P 能力
  - 之前"官方 open module UVM/pinned 引用计数 bug"的怀疑作废；嫌疑集中在
    **解锁 payload / 链路强改与进程退出路径的交互**。对照实验方向：用官方原版
    615.71.09（同版本号）跑一次看 Bad page map 是否复现

## 6. 关键文件与路径

| 文件 | 说明 |
|---|---|
| `/mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh` | 223 上的启动脚本（Pure TP4 + 稳定性配置）|
| `/mnt/models/modelscope/vllm-build-v41-new/` | 新版源码（642216a）|
| `/opt/dsv41/` | Engram 两个分片本地副本（分片 47/48）|
| `/mnt/models/modelscope/vllm/p2p-probe.py`、`p2p-stress.py` | P2P 探测脚本 |
| `models/deepseek-v4.1-flash/docs/P2P-170HX-ROOT-CAUSE.md` | P2P 根因文档（已提交 40de0d6）|
| `models/deepseek-v4.1-flash/scripts/serve-tep4-amdn223.sh` | 仓库内启动脚本（GPU 0,2,3,4 旧版，**需更新为 0,1,3,4 Pure TP4**）|
| GitHub issue #2 | canoziia/vllm-sm80（作者已回复：建议 Pure TP4，容器 5 分钟 healthy）|

**启动脚本当前环境变量**（稳定配置）：
```bash
GPUS=0,1,3,4
NCCL_P2P_DISABLE=1
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=1   # Bug A workaround
VLLM_DSV41_DENSE_MXFP8=0
VLLM_DSV41_DENSE_MXFP8_DECODE=0
VLLM_DSV41_OPT_PROFILE=auto              # Pure TP4 (EP=1) 会选 tp4_fused(EP=1变体)
NCCL_IB_DISABLE=1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
# serve 参数: TP=4, EP=1(无 --enable-expert-parallel), max-model-len 1048576,
#   kv-cache-memory 2200000000, DSpark K=5, --jit-monitor-verbose
```

## 7.5 二分实验结论（2026-11-27 下午，Bug A 触发条件排查）

在 223 重启后的干净环境下跑了两个最小复现实验（脚本在 `/mnt/models/modelscope/vllm/p2p/`）：

| 实验 | 内容 | 结果 |
|---|---|---|
| `bugA-repro-cases.sh` | 裸调 `dequant_marlin_mxfp8`（真实形状）| ✅ 全部 PASS 8ms——**kernel+驱动裸跑正常** |
| `bugA-repro-pinned.py` | + Engram pinned（cudaHostAlloc mapped 24G / cudaHostRegister hugepage 24G / D2H / 清理）| ✅ 5 phase 全过 |
| `bugA-repro-nccl-capture.py` | + 4卡 NCCL(HOSTSHM) / cudagraph capture / graph 内含 dequant / replay | ✅ 全过（torchrun --nproc-per-node 4）|

**结论**：vLLM 层所有组件单独都不触发；剩余唯一差异 = cmpunlocker 驱动的 0x20B5 payload（FMA 写 + SM-RECONFIG，README 标注"需验证"）与完整进程状态的交互。**注意**：170HX（0x20C2）payload 曾跑通完整推理（GNmac-lab deepseek-v41-flash-1017-cmp170hx recipe，EXL3 栈，10 月），故嫌疑集中在 **0x20B5 分支的 payload**。

**关键运维教训**：卡死状态下 kill -9 vLLM 进程 → **整机僵死**（第 3 次，11-27 11:05，BMC 强制重启恢复）。卡死时的正确操作：先 py-spy 取证，然后直接 BMC 断电重启，**不要在卡死状态下杀进程**。

**Engram 数据事故**：NAS 上 model-00047/00048 两个分片（101.5G×2）**曾不存在**（软链删除后暴露），11-26 深夜从本地拷回（rsync --bwlimit=300MB/s，~18 分钟，字节数校验一致）。⚠️ NAS 上曾缺失原因未查明（可能被其它进程清理），本地 /opt/dsv41 副本保留作为保险。

## 7.6 下一步行动（按优先级，2026-11-27 用户确认的驱动实验阶梯）

1. **拉起服务验证 Bug A workaround**：Pure TP4 + MXFP8 降级三件套 + Engram 本地盘
   ——如果能健康启动并服务，本机部署完成（性能跑基准对照）
2. **若再卡在 layers.14 Engram**：说明 Bug A workaround 不完整，需要 py-spy 再取证
   （可能要把 Engram `cpu_offload=false` 或 pinned 换 `cudaHostAlloc` 路径做二分）
3. **驱动对照实验阶梯**（2026-11-27 与用户商定，按顺序执行）：
   - **阶梯①：原版驱动对照**（信息量最大、成本最低、不动硬件）——装官方原版
     615.71.09（包在 `/mnt/models/nvidia/`，版本号相同纯对照）→ 跑同样负载 →
     看 Bug A / Bad page map 是否复现：复现=问题在别处；不复现=解锁驱动实锤。
     注意：需停 GLM 服务（llm 用户，GPU 5,6,7,9）+ 重启一次；原版驱动下 20c2 卡
     没有 80G 解锁，但 GLM 每卡只用 ~4.7G，大概率无影响（需 llm 用户确认）
   - **阶梯②（终态改造）：全刷 A100 ROM + 单一解锁驱动**——把 5,6,7,9 也刷成
     A100 ROM，全机单一卡型后用 `cmpunlocker-615-a100name-power-20261121`
     （单卡型解锁驱动，消除 mixed profile 的 devId 分流/dual-gate 补丁层）。
     不作为第一个实验的原因：刷完再出问题无法区分是 ROM、payload 还是别的
   - 附加可试项（原版对照之后）：去掉 `RmForceEnableGen2/RMPcieLinkSpeed`
     强改链路参数；`NVreg_EnableGpuFirmware=0`（GSP 关闭）
4. **issue #2 补充**：内核 Bad page map 证据 + Bug A 追加时，**必须注明是
   cmpunlocker 解锁驱动环境**（不能用"官方 615.71.09 bug"的措辞，会误导作者）
5. **观察项**：zram 192G 是否被大量使用（内存压力指示器）；edac 计数器保持 0
   （内存硬件健康）

## 8. 运维备忘

- 拉起服务：`LOG=/tmp/dsv41-tep4-new.log nohup bash /mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh > /home/fouvy/serve.out 2>&1 &`
- 健康检查：`curl http://localhost:8000/health`（无鉴权）
- 基准：`cd /home/fouvy/bench && VLLM_API_KEY=dummy node benchmark-vllm.mjs --mode <mode> ...`
- 僵尸 GPU 显存清场顺序：kill EngineCore → kill worker → gpu-reset（170HX 不支持）
  → 重启机器
- hushu723 sudo 后门：`sudo -u hushu723 sudo <cmd>`；py-spy 在
  `/miniconda3/envs/vllm-dsv41-a100-v2/bin/py-spy`
- 挖矿定时任务已禁用（hushu723 的三个 .sh 已改名 .bk，power-log 只读保留）
- zram 脚本：`/mnt/models/modelscope/vllm/setup-zram.sh`、`zram-resize.sh`
