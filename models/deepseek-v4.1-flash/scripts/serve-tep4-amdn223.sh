#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017 官方原版权重 (MXFP4/FP8), TEP4 (TP=4+EP=4) on amdn223 GPU 0,2,3,4.
# 裸机翻译自 vllm-sm80 models/deepseek-v4.1-flash/compose.yml (Docker)。
# 前置: vllm-dsv41-a100-v2 环境（vllm v41-sm80 树 + 7 个 native 扩展已编好, 无 LMCache）
set -uo pipefail

PORT=${PORT:-8000}
MODEL=/mnt/models/modelscope/DeepSeek-V4.1-Flash-1017
VENV=/miniconda3/envs/vllm-dsv41-a100-v2
GPUS=${GPUS:-0,1,2,3}
LOG=${LOG:-/tmp/llm-dsv41-tep4.log}

# ---------------------------------------------------------------------------
# 0. 部署本身（机器/模型路径，不是性能开关）
# ---------------------------------------------------------------------------
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_VISIBLE_DEVICES=$GPUS
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONFAULTHANDLER=1
export TMPDIR=$HOME/.cache/tmp
mkdir -p "$TMPDIR"

# ---------------------------------------------------------------------------
# 1. compose.yml 里 service 级 environment 的直译
# ---------------------------------------------------------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False   # Lamport/IPC 对端句柄依赖, 同 GLM 脚本
export NCCL_IB_DISABLE=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
# profile auto: 探测 TP4+EP -> tep4_fused, PCIe/NVLink 自动分档 (A100 PCIe 走 bounded
# Lamport + Ring NCCL fallback); 改 "off" 可对照原版行为。
export VLLM_DSV41_OPT_PROFILE=auto

# ---------------------------------------------------------------------------
# 2. 启动
#    max-num-batched-tokens 3072 / kv-cache-memory 2.2GB/rank (~2.01M KV token,
#    1.92x 1M 上下文) / DSpark K=5 + 自适应验证 —— 全部照搬 compose.yml。
#    无 LMCache 版: 不带 --kv-transfer-config 与 --prefix-cache-retention-interval,
#    GPU KV 已覆盖 1M 上下文, 只损失跨请求 KV 复用。
#    对照 compose.yml healthcheck: start_period 20m, 权重在 NFS 上首载更慢。
# ---------------------------------------------------------------------------
exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --host 0.0.0.0 --port "$PORT" \
  --api-key "${VLLM_API_KEY:?export VLLM_API_KEY first}" \
  --trust-remote-code --disable-custom-all-reduce --dtype=bfloat16 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --decode-context-parallel-size 1 --pipeline-parallel-size 1 \
  --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 3072 \
  --kv-cache-memory 2200000000 --enable-prefix-caching --enable-prompt-tokens-details \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":192}' \
  --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true,"enable_adaptive_verification":true,"adaptive_verification_decay":0.95}' \
  --per-request-spec-decode-metrics detailed \
  --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --structured-outputs-config '{"backend":"auto","disable_any_whitespace":false}' \
  --sse-keep-alive-interval 15 \
  > "$LOG" 2>&1
