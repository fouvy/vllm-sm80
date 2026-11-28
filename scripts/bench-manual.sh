#!/usr/bin/env bash
# amdn223 手工基准测试 —— 由人手动执行，避免和正在使用的推理请求互相干扰。
#
# 为什么要有这个脚本：
#   本机 8001 端口同时在服务真实用户请求。任何 benchmark 都会与那些请求抢
#   GPU/带宽，导致数字不可比。所以测试必须在服务空闲时由人启动，脚本负责：
#     1) 运行前自检（端口/模型/profile/当前负载）
#     2) 记录运行时的完整环境快照（版本、配置、显存、拓扑）
#     3) 跑完输出结构化汇总，直接可贴回来对比
#
# 用法（在 amdn223 上，或 ssh amdn223 '...'）：
#   bash bench-manual.sh --dry-run          # 只做自检 + 打印将执行的命令，不跑
#   bash bench-manual.sh                    # 完整 23 点（约 40-60 分钟）
#   bash bench-manual.sh --decode-only      # 只跑 decode（约 20 分钟）
#   bash bench-manual.sh --quick            # 快速档 c=1,8,32 + 64K/128K prefill
#
# 输出：
#   /tmp/manual-bench/<时间戳>/summary.md    ← 贴这个回来
#   /tmp/manual-bench/<时间戳>/*.jsonl       ← 原始数据
#
# 环境变量覆盖：
#   BASE_URL      默认 http://127.0.0.1:8001
#   API_KEY       默认 dummy
#   OUT_DIR       默认 /tmp/manual-bench/<时间戳>

set -uo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
API_KEY="${API_KEY:-dummy}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_JS="${SCRIPT_DIR}/benchmark-vllm.mjs"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-/tmp/manual-bench/${STAMP}}"
DRY_RUN=0
QUICK=0
SKIP_DECODE=0
SKIP_PREFILL=0

# 与 README 完全一致的默认口径
PREFILL_LENGTHS="65536 131072 262144 524288 1048576"
DECODE_CONCURRENCIES="1,2,4,8,16,32"
DECODE_MAX_TOKENS=500

for arg in "$@"; do
  case "$arg" in
    --dry-run)      DRY_RUN=1 ;;
    --quick)        QUICK=1; PREFILL_LENGTHS="65536 131072"; DECODE_CONCURRENCIES="1,8,32" ;;
    --decode-only)  SKIP_PREFILL=1 ;;
    --prefill-only) SKIP_DECODE=1 ;;
    -h|--help)      sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "未知参数: $arg（-h 查看用法）" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR" || { echo "无法创建 $OUT_DIR" >&2; exit 2; }
SUMMARY="$OUT_DIR/summary.md"

log() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
hr()  { log ""; log "---"; log ""; }

########################################
# 1. 自检
########################################
log "# amdn223 基准测试"
log ""
log "- 时间：$(date '+%Y-%m-%d %H:%M:%S %Z')"
log "- BASE_URL：$BASE_URL"

# 依赖
command -v node >/dev/null || { echo "缺少 node（benchmark 客户端需要 Node 18+）" >&2; exit 3; }
[[ -f $BENCH_JS ]] || { echo "找不到 $BENCH_JS" >&2; exit 3; }

# 服务健康
HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/health" 2>/dev/null || echo 000)
log "- /health：$HEALTH"
if [[ $HEALTH != 200 ]]; then
  echo "服务未就绪（health=$HEALTH），中止。" >&2
  sed -n '1,20p' "$SUMMARY" >&2
  exit 4
fi

# 当前负载 —— 提醒但不强制中断
LOAD_LINE=$(grep -a 'loggers.py' /tmp/llm.log 2>/dev/null | tail -1 \
            | grep -oE 'Running: [0-9]+ reqs, Waiting: [0-9]+ reqs' | head -1)
log "- 当前负载：${LOAD_LINE:-<无法读取 /tmp/llm.log>}"
if [[ $LOAD_LINE =~ Running:\ ([0-9]+) ]]; then
  N=${BASH_REMATCH[1]}
  if (( N > 0 )); then
    log ""
    log "> ⚠️  服务当前有 $N 个在途请求。测试数据会被污染。"
    log "> 建议等空闲后再跑。继续执行会得到偏低的数字。"
  fi
fi

########################################
# 2. 环境快照（这是对比 README 的关键）
########################################
hr
log "## 环境快照"
log ""
log "| 项 | 值 |"
log "|---|---|"

SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages
if [[ -f $SP/vllm-0.0.0+v41.sm80.cu130.dist-info/direct_url.json ]] \
   || compgen -G "$SP/vllm-*.dist-info/direct_url.json" >/dev/null; then
  URL=$(cat "$SP"/vllm-*.dist-info/direct_url.json 2>/dev/null \
        | sed -E 's/.*"url": *"([^"]+)".*/\1/')
  log "| 安装源 | \`$URL\` |"
fi

# 用服务实际的启动参数重放 auto 解析（不能直接传空 argv，那样解析不出模型/TPS）
PROFILE=$(/miniconda3/envs/vllm-dsv41-a100-v2/bin/python - <<'PYEOF' 2>/dev/null | tail -1
import sys
sys.path.insert(0, "/mnt/models/modelscope/vllm-build-v41-new")
from vllm.dsv41_opt_profile import resolve_auto_profile
argv = [
    "vllm", "--model", "/mnt/models/modelscope/DeepSeek-V4.1-Flash-1017",
    "--tensor-parallel-size", "4", "--pipeline-parallel-size", "1",
    "--speculative-config", '{"method":"dspark","enable_adaptive_verification":true}',
]
print(resolve_auto_profile(argv))
PYEOF
)
log "| OPT_PROFILE=auto 解析 | \`${PROFILE:-<unknown>}\` |"

# 关键环境变量（与实际启动脚本一致）
for v in VLLM_DSV41_OPT_PROFILE VLLM_DSV41_AMPERE_PCIE_COLLECTIVES NCCL_P2P_LEVEL \
         VLLM_DSV41_AMPERE_AR_MAX_ROWS VLLM_DSV41_AMPERE_AG_MAX_BYTES; do
  val=$(sudo -u hushu723 sudo grep -h "export $v=" /home/llm/llm/scripts/deepseek_v41_flash_tep4.sh 2>/dev/null \
        | head -1 | sed -E "s/.*export $v=//; s/\s+#.*//")
  log "| \`$v\` | \`${val:-未设置}\` |"
done

# 启动参数里影响性能的几项
for p in kv-cache-memory max-num-batched-tokens max-num-seqs max-model-len; do
  val=$(sudo -u hushu723 sudo grep -h -- "--$p" /home/llm/llm/scripts/deepseek_v41_flash_tep4.sh 2>/dev/null \
        | grep -oE -- "--$p[= ][^ ]+" | head -1)
  log "| \`--$p\` | \`${val:-默认}\` |"
done

# 是否带 LMCache / kv-transfer（README 带，我们不带）
# 注意：只匹配非注释行的实际启动参数，启动脚本里的注释也提到 lmcache
KVARG=$(sudo -u hushu723 sudo grep -vE '^\s*#' /home/llm/llm/scripts/deepseek_v41_flash_tep4.sh 2>/dev/null \
        | grep -oE -- '--kv-transfer-config|--lmcache[a-z-]*' | head -1)
if [[ -n $KVARG ]]; then
  log "| LMCache / KV transfer | **启用**（\`$KVARG\`，与 README 一致）|"
else
  log "| LMCache / KV transfer | **未启用**（README 是启用的 → prefill 不可直接比）|"
fi

MODEL_NAME=$(curl -s -H "Authorization: Bearer $API_KEY" "$BASE_URL/v1/models" 2>/dev/null \
    | grep -oE '"id":"[^"]+"' | head -1 | cut -d'"' -f4)
log "| 模型 | \`${MODEL_NAME:-<unknown>}\` |"
log "| GPU | \`$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null \
    | head -4 | tr '\n' ';')\` |"
log "| HBM 频率 | \`$(nvidia-smi --query-gpu=clocks.mem --format=csv,noheader 2>/dev/null \
    | head -4 | tr '\n' '/')\` |"

hr
log "## 测试计划"
log ""
log "- Prefill：$([[ $SKIP_PREFILL -eq 1 ]] && echo '跳过' || echo "$PREFILL_LENGTHS")"
log "- Decode：$([[ $SKIP_DECODE -eq 1 ]] && echo '跳过' || echo "prose/code/counting，c=$DECODE_CONCURRENCIES，max_tokens=$DECODE_MAX_TOKENS")"
log "- 输出目录：\`$OUT_DIR\`"

if (( DRY_RUN )); then
  hr
  log "## DRY RUN —— 未执行任何测试"
  log ""
  log "确认环境无误后，去掉 \`--dry-run\` 重跑。"
  echo ""
  echo "汇总已写入：$SUMMARY"
  exit 0
fi

########################################
# 3. 执行
########################################
hr
log "## 测试进度"
log ""
log '```'

COMMON=(--base-url "$BASE_URL" --model "$MODEL_NAME")
export VLLM_API_KEY="$API_KEY"

# 预热：让 JIT / cudagraph 形状先编译，避免污染第一个正式测试点
log ">>> warmup (counting c=1,32 / prose c=1,2,4,8 / prefill 4K)"
WARM="$OUT_DIR/_warmup.jsonl"
node "$BENCH_JS" --mode counting --max-tokens 64 --concurrency 1,32 "${COMMON[@]}" --output "$WARM" >/dev/null 2>&1
node "$BENCH_JS" --mode prose    --max-tokens 128 --concurrency 1,2,4,8 "${COMMON[@]}" --output "$WARM" >/dev/null 2>&1
node "$BENCH_JS" --mode prefill  --input-tokens 4096 --concurrency 1 "${COMMON[@]}" --output "$WARM" >/dev/null 2>&1
log ">>> warmup 完成"

if (( ! SKIP_PREFILL )); then
  for LEN in $PREFILL_LENGTHS; do
    log ">>> prefill $LEN"
    node "$BENCH_JS" --mode prefill --input-tokens "$LEN" --concurrency 1 \
      "${COMMON[@]}" --output "$OUT_DIR/prefill-$LEN.jsonl" >/dev/null 2>&1
    if [[ $? -ne 0 ]]; then
      log "!!! prefill $LEN 失败"
    fi
  done
fi

if (( ! SKIP_DECODE )); then
  for MODE in counting code prose; do
    log ">>> $MODE c=$DECODE_CONCURRENCIES"
    node "$BENCH_JS" --mode "$MODE" --max-tokens "$DECODE_MAX_TOKENS" \
      --concurrency "$DECODE_CONCURRENCIES" \
      "${COMMON[@]}" --output "$OUT_DIR/$MODE.jsonl" >/dev/null 2>&1
    if [[ $? -ne 0 ]]; then
      log "!!! $MODE 失败"
    fi
  done
fi

log '```'

########################################
# 4. 汇总（贴回这段即可）
########################################
hr
log "## 结果"
log ""

node - "$OUT_DIR" <<'NODE_EOF' | tee -a "$SUMMARY"
const fs = require("fs"), path = require("path");
const dir = process.argv[2];
const rows = [];
for (const f of fs.readdirSync(dir)) {
  if (!f.endsWith(".jsonl") || f.startsWith("_")) continue;
  for (const line of fs.readFileSync(path.join(dir, f), "utf8").split("\n")) {
    const s = line.trim();
    if (!s.startsWith("{")) continue;
    try { rows.push(JSON.parse(s)); } catch {}
  }
}
// prefill 行的字段是 prompt_tokens_each / aggregate_prefill_tok_s，
// 不是 prompt_tokens / prefill_tok_s（decode 行才没有这些）
const prefills = rows.filter(r => r.mode === "prefill")
  .sort((a, b) => (a.prompt_tokens_each?.[0] ?? 0) - (b.prompt_tokens_each?.[0] ?? 0));
if (prefills.length) {
  console.log("**Cold Prefill**\n");
  console.log("| Prompt | TTFT (s) | Prefill tok/s | cached |");
  console.log("|---:|---:|---:|---:|");
  for (const r of prefills) {
    const pt = r.prompt_tokens_each?.[0] ?? "?";
    const tps = r.aggregate_prefill_tok_s ?? r.prefill_tok_s;
    console.log(`| ${pt.toLocaleString?.("en-US") ?? pt} | ${r.ttft_avg_s.toFixed(3)} | **${tps.toFixed(1)}** | ${r.cached_tokens_each?.[0] ?? "?"} |`);
  }
  console.log("");
}
const modeOrder = ["prose", "code", "counting"];
const byMode = {};
for (const r of rows) {
  if (r.mode === "prefill") continue;
  (byMode[r.mode] ||= []).push(r);
}
if (Object.keys(byMode).length) {
  console.log("**Decode** (`full_batch_tok_s` / `step_ms` / acc)\n");
  const cs = [...new Set(Object.values(byMode).flat().map(r => r.concurrency))].sort((a,b)=>a-b);
  console.log("| c | " + modeOrder.filter(m => byMode[m]).map(m => "`"+m+"`").join(" | ") + " |");
  console.log("|---:|" + modeOrder.filter(m => byMode[m]).map(() => "---:").join("|") + "|");
  for (const c of cs) {
    const cells = modeOrder.filter(m => byMode[m]).map(m => {
      const r = byMode[m].find(x => x.concurrency === c);
      if (!r) return "—";
      // full_batch_step_s 是「步/秒」，不是「秒/步」。官方脚本的换算是 1000/step_s。
      const stepS = r.full_batch_step_s ?? r.per_request_step_s;
      const stepMs = stepS ? 1000 / stepS : NaN;
      // code/prose 可能提前 EOS，completion 不足 max_tokens，full_batch 交集窗口偏短，
      // 此时附上 output_tok_s（含 TTFT 与 drain）作为参考。
      const early = r.completion_tokens_total < r.requests * (r.max_tokens_per_request ?? 0) * 0.95;
      const note = early ? ` (early-eos, out=${r.output_tok_s.toFixed(1)})` : "";
      return `${r.full_batch_tok_s.toFixed(1)} / ${stepMs.toFixed(2)} / ${r.accepted_tokens_per_step.toFixed(2)}${note}`;
    });
    console.log(`| **${c}** | ${cells.join(" | ")} |`);
  }
  console.log("");
  // 与最新 README 对比（c=32 是关注点）
  const README = { prose:{1:278.3,8:1098.7,32:1979.7}, code:{1:621.9,8:2141.1,32:3624.4}, counting:{1:718.5,8:2767.0,32:4310.0} };
  const cmp = [];
  for (const m of modeOrder) for (const c of [1,8,32]) {
    const r = byMode[m]?.find(x => x.concurrency === c);
    const ref = README[m]?.[c];
    if (r && ref) cmp.push({ m, c, ours: r.full_batch_tok_s, ref, pct: r.full_batch_tok_s/ref*100 });
  }
  if (cmp.length) {
    console.log("**vs 最新 README (`origin/main@14049d3`)**\n");
    console.log("| mode | c | 实测 | README | 达成率 |");
    console.log("|---|---:|---:|---:|---:|");
    for (const x of cmp) {
      console.log(`| ${x.m} | ${x.c} | ${x.ours.toFixed(0)} | ${x.ref} | **${x.pct.toFixed(1)}%** |`);
    }
  }
}
NODE_EOF

hr
log ""
log "原始数据：\`$OUT_DIR\`"
log "把上面 **结果** 一节贴回来即可。"
echo ""
echo "汇总文件：$SUMMARY"
