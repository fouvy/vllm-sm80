# DeepSeek-V4.1-Flash TEP4 — amdn223 裸机（host conda）部署记录

2026-11-25 部署。与容器版 `compose.yml` 语义一致，但直接跑在 host 的 conda 环境
`vllm-dsv41-a100-v2` 里（无容器、无 LMCache）。使用 GPU 0,2,3,4。

## 目标机

| 项 | 值 |
|---|---|
| 主机 | amdn223（192.168.100.223，无外网，pip 走本机 192.168.100.130:8118 代理） |
| GPU | 0,2,3,4 号 A100 80G PCIe（SM80），其余卡另有占用 |
| 环境 | `/miniconda3/envs/vllm-dsv41-a100-v2`（Python 3.12.16, torch 2.14.0+cu130） |
| 工具链 | `/usr/local/cuda-13.0`（nvcc 兼容系统 gcc 11.4） |
| 权重 | `/mnt/models/modelscope/DeepSeek-V4.1-Flash-1017`（NAS，官方原版 467G） |
| 源码 | `/mnt/models/modelscope/vllm-build-v41`（本仓库 `vllm` 分支 552020cf 导出） |
| 启动脚本 | `models/deepseek-v4.1-flash/scripts/serve-tep4-amdn223.sh` |

## 构建步骤（复现用）

```bash
# 1. 源码导出（在本仓库所在机器跑，产物落 NAS）：
git archive 552020cf38c08429f50dcd4c4cd272af5726e81c | tar -x -C /mnt/models/modelscope/vllm-build-v41/

# 2. conda 环境（223 上，代理指向 192.168.100.130:8118）：
export HTTP_PROXY=http://192.168.100.130:8118 HTTPS_PROXY=http://192.168.100.130:8118
conda create -n vllm-dsv41-a100-v2 python=3.12 -y
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0

# 3. vLLM 源码安装（no-build-isolation，编核心 CUDA 扩展）：
cd /mnt/models/modelscope/vllm-build-v41
TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=64 pip install -e . --no-build-isolation

# 4. 七个 native 扩展（PYTHON 用环境 python，CUDA_HOME 指 13.0）：
SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages
export CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=32
N=/mnt/models/modelscope/vllm-sm80/models/deepseek-v4.1-flash/native
PYTHON=$SP/../../bin/python bash $N/dsv4_moe/build.sh        $SP/vllm
PYTHON=$SP/../../bin/python bash $N/dsv41_indexer/build.sh   $SP/vllm
PYTHON=$SP/../../bin/python bash $N/dsv41_dense_mxfp8/build.sh $SP/vllm
PYTHON=$SP/../../bin/python bash $N/dsv41_swa/build.sh       $SP/vllm
PYTHON=$SP/../../bin/python bash $N/dsv41_r2/build.sh        $SP/vllm
PYTHON=$SP/../../bin/python bash $N/dsv41_pcie_dma/build.sh  $SP/vllm
# engram_cpu（AVX2/OpenMP, 纯 C++）：
bash $N/dsv41_engram_cpu/build.sh $SP/vllm/models/deepseek_v41/common

# 5. 启动（需先 export VLLM_API_KEY）：
bash models/deepseek-v4.1-flash/scripts/serve-tep4-amdn223.sh
```

## 与容器版的差异

- **无 LMCache**：不带 `--kv-transfer-config` / `--prefix-cache-retention-interval`。
  GPU KV（2.2 GB/rank ≈ 2.01M token）仍覆盖 1.92× 1M 上下文；损失的是跨请求
  KV 复用与重启恢复。要补 LMCache 需先在有容器的机器上从官方 payload 镜像
  提取 `/payload` + 打 `patches/lmcache/0001..0010`，server 以 host 进程方式跑。
- **`VLLM_DSV41_OPT_PROFILE=auto`** 由环境变量直接生效（容器里是镜像 ENV），其余
  compose.yml 的 environment 均已直译进启动脚本。
- 其余 serve 参数与 `compose.yml` command 完全一致。

## 验证清单

- [ ] 启动日志无 native 扩展 import 失败（`_dsv4_moe_C` / `_dsv41_r2_C` 等）
- [ ] `VLLM_DSV41_OPT_PROFILE=auto` 选中 `tep4_fused` + `"pcie"` 拓扑
- [ ] `/health` 200
- [ ] 单条 chat 请求（小 prompt）200 OK
- [ ] KV token 数 ≈ 2,014,502（启动日志 `--kv-cache-memory=2200000000`）
