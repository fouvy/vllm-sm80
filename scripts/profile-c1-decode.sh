#!/usr/bin/env bash
# c=1 decode 单步耗时剖析 —— 找出「每步多出 4ms 固定开销」花在哪。
#
# 背景
# ----
# 对 step_ms 做跨并发拟合（counting acc 恒为 5.88，两边一致）：
#   我们:  固定开销 11.15 ms/步 + 0.2164 ms/token
#   作者:  固定开销  7.10 ms/步 + 0.1989 ms/token
# 边际成本差 9%，固定开销差 57%。所以问题在「每步除了算 token 之外还干了什么」。
#
# 两种模式
# --------
#   --torch   vLLM 内置 torch profiler（需服务启动时带 --profiler-config）
#             得到 kernel 级 Chrome trace，可看每个 kernel 耗时占比
#   --nsys    Nsight Systems 抓 worker 进程（需重启服务，在启动命令前加 nsys）
#             得到 CUDA API + kernel + NVTX 的完整时间线
#
# 用法
# ----
#   ./profile-c1-decode.sh --run                      # 端到端：静置→抓→停→统计（推荐）
#   ./profile-c1-decode.sh --run --idle 30 --tokens 100
#   ./profile-c1-decode.sh --check                    # 检查当前服务是否支持
#   ./profile-c1-decode.sh --torch                    # 用内置端点抓 c=1（服务需带 --profiler）
#   ./profile-c1-decode.sh --torch --tokens 200       # 抓更长窗口
#
# 重启启用 torch profiler 的启动方式（在已有启动脚本上加一行参数）：
#   --profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/vllm-profile","torch_profiler_activities":["CPU","CUDA"]}'
#
# 输出：/tmp/vllm-profile/<timestamp>/ 下的 .json/.pt.trace.json，用 chrome://tracing
#       或 https://ui.perfetto.dev 打开。

set -uo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
API_KEY="${API_KEY:-dummy}"
MODEL="${MODEL:-glm}"
TOKENS="${TOKENS:-100}"
CONCURRENCY="${CONCURRENCY:-1}"
BENCH_JS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/benchmark-vllm.mjs"
MODE=""
IDLE="${IDLE:-15}"          # 抓取前先静置这么久，让 queue 排空、GPU 冷却
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="/tmp/vllm-profile/$STAMP"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)   MODE=check; shift ;;
    --run)     MODE=run; shift ;;
    --idle)    IDLE="${2:?--idle 需要秒数}"; shift 2 ;;
    --torch)   MODE=torch; shift ;;
    --nsys)    MODE=nsys; shift ;;
    --tokens)  TOKENS="${2:?--tokens 需要值}"; shift 2 ;;
    --concurrency) CONCURRENCY="${2:?--concurrency 需要值}"; shift 2 ;;
    -h|--help) sed -n '2,32p' "$0" | sed 's/^# \?//'; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

hr() { printf '%s\n' "----------------------------------------------------------------"; }

check_service() {
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/health" 2>/dev/null || echo 000)
  echo "服务 health: $code"
  [[ $code == 200 ]] || { echo "服务未就绪" >&2; return 1; }

  # profile 端点是否挂载。注意：/start_profile 一调就会真的开始记录，
  # 所以探测必须用「已被占用会冲突」的语义 —— 用一个必然 409 的探测会污染状态。
  # 正确做法：只发 GET 看路由是否存在（404 = 未挂载），不触发录制。
  local pcode
  pcode=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/start_profile" 2>/dev/null || echo 000)
  case "$pcode" in
    405) echo "profile 端点: 可用（已挂载，GET 不被允许是正常的）" ;;
    404) echo "profile 端点: 未挂载（需在启动参数里加 --profiler-config）" ;;
    409) echo "profile 端点: 可用，且已有一个 profiling session 在跑" ;;
    *)   echo "profile 端点: 返回 $pcode" ;;
  esac

  echo
  echo "当前 c=1 基线（本次剖析的对照）:"
  local line
  line=$(tail -500 /tmp/llm.log 2>/dev/null | grep -a 'loggers.py' | tail -1)
  [[ -n $line ]] && echo "  $(echo "$line" | grep -oE 'Avg generation throughput: [0-9.]+ tokens/s.*Running: [0-9]+ reqs' | head -1)"

  command -v node >/dev/null && echo "node: $(node --version)"
  ls -la /usr/local/cuda-13.0/bin/nsys >/dev/null 2>&1 && \
    echo "nsys: $(/usr/local/cuda-13.0/bin/nsys --version 2>/dev/null | head -1)"
}

# 端到端：静置 → 开 profiler → 单请求 → 关 → 等落盘 → 统计
run_e2e() {
  local python_bin="${VENV_PY:-/miniconda3/envs/vllm-dsv41-a100-v2/bin/python}"
  local sum_py
  sum_py="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/trace-summary.py"

  echo ">>> 1/5 静置 ${IDLE}s 让在途请求排空…"
  sleep "$IDLE"

  echo ">>> 2/5 启动 profiler"
  local pcode
  pcode=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/start_profile" \
          -H 'Content-Type: application/json' -d '{}')
  if [[ $pcode == 409 ]]; then
    echo "    已有 session 在跑，先停掉"
    curl -s -o /dev/null -X POST "$BASE_URL/stop_profile"; sleep 5
    pcode=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/start_profile" \
            -H 'Content-Type: application/json' -d '{}')
  fi
  if [[ $pcode != 200 ]]; then
    echo "    启动失败 HTTP $pcode；服务需带 --profiler-config" >&2
    exit 4
  fi

  mkdir -p "$OUT_DIR"
  echo ">>> 3/5 发单请求（counting, c=$CONCURRENCY, max_tokens=$TOKENS）"
  local t0 t1
  t0=$(date +%s)
  VLLM_API_KEY="$API_KEY" node "$BENCH_JS" --mode counting --max-tokens "$TOKENS" \
    --concurrency "$CONCURRENCY" --base-url "$BASE_URL" --model "$MODEL" \
    --output "$OUT_DIR/request.jsonl" 2>/dev/null | tail -1 > "$OUT_DIR/bench.txt"
  t1=$(date +%s)
  echo "    请求耗时 $((t1 - t0))s"
  cat "$OUT_DIR/bench.txt" | sed 's/^/    /'

  echo ">>> 4/5 停止 profiler 并等待各 rank 落盘"
  curl -s -o /dev/null -w '    stop_profile=%{http_code}\n' -X POST "$BASE_URL/stop_profile"
  # worker 落盘是异步的（实测 4 个 rank 在 10~70 秒内陆续完成），轮询等它们出现
  local waited=0 limit=180 found=0
  while (( waited < limit )); do
    found=$(ls -1 /tmp/vllm-profile/*.trace.json.gz 2>/dev/null | wc -l)
    (( found > 0 )) && (( waited > 25 )) && break
    sleep 5; waited=$((waited + 5))
  done
  echo "    等待 ${waited}s，找到 $found 个 trace 文件"

  echo ">>> 5/5 汇总"
  if (( found > 0 )); then
    "$python_bin" "$sum_py" --dir /tmp/vllm-profile 2>&1 | tee "$OUT_DIR/summary.txt"
    echo
    echo "原始 trace 在 /tmp/vllm-profile/，汇总写入 $OUT_DIR/summary.txt"
  else
    echo "    没有 trace 落盘。检查目录权限（llm 用户需可写）：" >&2
    echo "      ls -ld /tmp/vllm-profile   # 应为 drwxrwxrwt" >&2
    exit 5
  fi
}

run_torch() {
  check_service >/dev/null 2>&1 || { check_service; exit 4; }
  local pcode
  pcode=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/start_profile" \
          -H 'Content-Type: application/json' -d '{}')
  if [[ $pcode == 409 ]]; then
    echo ">>> 已有一个 profiling session 在跑，先停掉它"
    curl -s -o /dev/null -X POST "$BASE_URL/stop_profile"; sleep 5
    pcode=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/start_profile" \
            -H 'Content-Type: application/json' -d '{}')
  fi
  if [[ $pcode != 200 ]]; then
    echo "无法启动 profiler（HTTP $pcode）。服务启动时需要带：" >&2
    echo "  --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/tmp/vllm-profile\",\"torch_profiler_activities\":[\"CPU\",\"CUDA\"]}'" >&2
    exit 4
  fi
  echo ">>> profiler 已启动；发送 c=$CONCURRENCY / max_tokens=$TOKENS 的 counting 请求…"
  VLLM_API_KEY="$API_KEY" node "$BENCH_JS" --mode counting --max-tokens "$TOKENS" \
    --concurrency "$CONCURRENCY" --base-url "$BASE_URL" --model "$MODEL" \
    --output "$OUT_DIR/request.jsonl" 2>/dev/null | tail -2
  echo ">>> 停止 profiler"
  curl -s -o /dev/null -w '  stop_profile=%{http_code}\n' -X POST "$BASE_URL/stop_profile"
  echo
  echo "trace 已写入服务端的 torch_profiler_dir（启动参数里是 /tmp/vllm-profile）"
  echo "注意：该目录必须对 llm 用户可写（1777），否则 stop_profile 会报"
  echo "      'Permission denied ... .pt.trace.json.gz' 而丢掉整个 trace。"
  echo "把它拷回来："
  echo "  ssh amdn223 'ls -lt /tmp/vllm-profile/*.json 2>/dev/null | head'"
  echo "  scp amdn223:/tmp/vllm-profile/*.pt.trace.json ./"
  echo "用 chrome://tracing 或 https://ui.perfetto.dev 打开。"
}

run_nsys() {
  echo "nsys 需要抓 worker 进程，而 CUDA injection 只在进程启动时生效。"
  echo "当前服务已经在跑，无法中途 attach。两种做法："
  echo
  echo "【A】重启时包一层 nsys（推荐，能同时看到 CPU 侧和 CUDA 侧）"
  echo "    在启动脚本的 exec 行前面加："
  echo "      /usr/local/cuda-13.0/bin/nsys profile --trace=cuda,nvtx --sample=none \\"
  echo "        --cpuctxsw=none --force-overwrite=true -o /tmp/nsys-vllm \\"
  echo "        \"\$VENV/bin/python\" -m vllm.entrypoints.openai.api_server ..."
  echo "    注意 nsys 会同时监控 4 个 worker，报告会比较大（几百 MB）。"
  echo
  echo "【B】先用 --torch 模式（不需要重启之外的额外成本，且 vLLM 原生支持）"
  echo
  echo "无论哪种，抓完后："
  echo "  ssh amdn223 '/usr/local/cuda-13.0/bin/nsys stats --report cuda_gpu_kern_sum \\"
  echo "    --format table /tmp/nsys-vllm.nsys-rep'"
  echo "  # 看 kernel 总耗时排序；对比每步 12.4ms 的构成"
}

case "$MODE" in
  check) check_service ;;
  run)   run_e2e ;;
  torch) mkdir -p "$OUT_DIR"; run_torch ;;
  nsys)  run_nsys ;;
  "")
    echo "请指定 --check / --torch / --nsys（-h 查看说明）" >&2
    exit 2 ;;
esac
