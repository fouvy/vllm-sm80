#!/usr/bin/env bash
# A/B 开关：lm_head 的 AmpereAllGather 走 CuTe All-to-All 还是 NCCL Ring。
#
# 背景
# ----
# PR #8 在 columns.py 里加了一条门控：pcie_node 拓扑下，>64B 的 column gather
# 跳过 AmpereAllGather（改走 NCCL Ring）。作者在 EPYC Rome 上测到 c=1 时
# 100µs vs 1031µs（10.3×）。但我们的实测里 c=8 掉了 7%，需要确认这是
# 来自 Ring all-reduce 还是来自这条 lm_head 改动。
#
# 用法（在 amdn223 上，都要重启才生效）
#   bash ab-lmhead.sh off    # 启用 PR#8 门控（lm_head 走 NCCL Ring）—— 当前状态
#   bash ab-lmhead.sh on     # 回退门控（lm_head 走 CuTe All-to-All）—— 对照组
#   bash ab-lmhead.sh status # 只看当前状态
#
# 改完记得重启：ssh amdn223 'sudo -u hushu723 sudo -u llm bash /home/llm/llm/scripts/launch.sh'

set -uo pipefail

SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages/vllm/models/deepseek_v41/nvidia
TREE=/mnt/models/modelscope/vllm-build-v41-new/vllm/models/deepseek_v41/nvidia
REL=specialized_decode/ampere/columns.py

# PR#8 加的两行（连同注释）
GATE='            # On cross-RC PCIe topologies (e.g., AMD EPYC Rome NODE), All-to-All
            # AmpereAllGather for large lm_head rows (>64B) triggers NBIO
            # posted-write credit starvation (10-14x slower than NCCL Ring).
            if topo == "pcie_node" and size > 64:
                continue
'

need_root() { sudo -u hushu723 sudo "$@"; }

state() {
  if grep -q 'pcie_node" and size > 64' "$SP/$REL" 2>/dev/null; then
    echo "enabled   (PR#8 门控生效：>64B 的 lm_head gather 走 NCCL Ring)"
  else
    echo "disabled  (门控已移除：lm_head 走 CuTe All-to-All)"
  fi
}

case "${1:-status}" in
  status)
    echo "当前: $(state)"
    ;;
  off)
    if state | grep -q '^disabled'; then
      echo "已经是 disabled，无需修改"; exit 0
    fi
    echo "回退 lm_head 门控（改回 CuTe All-to-All）…"
    for d in "$SP" "$TREE"; do
      need_root python3 - "$d/$REL" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
t = p.read_text()
gate = '''            # On cross-RC PCIe topologies (e.g., AMD EPYC Rome NODE), All-to-All
            # AmpereAllGather for large lm_head rows (>64B) triggers NBIO
            # posted-write credit starvation (10-14x slower than NCCL Ring).
            if topo == "pcie_node" and size > 64:
                continue
'''
if gate in t:
    p.write_text(t.replace(gate, ''))
    print(f"  移除门控: {p}")
else:
    print(f"  未找到门控，跳过: {p}")
PY
    done
    echo "完成。重启后生效。"
    ;;
  on)
    if state | grep -q '^enabled'; then
      echo "已经是 enabled，无需修改"; exit 0
    fi
    echo "启用 lm_head 门控（改回 NCCL Ring）…"
    for d in "$SP" "$TREE"; do
      need_root python3 - "$d/$REL" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
t = p.read_text()
anchor = '''        if size % FRAGMENT_BYTES == 0 and size not in _gathers:
'''
gate = '''        if size % FRAGMENT_BYTES == 0 and size not in _gathers:
            # On cross-RC PCIe topologies (e.g., AMD EPYC Rome NODE), All-to-All
            # AmpereAllGather for large lm_head rows (>64B) triggers NBIO
            # posted-write credit starvation (10-14x slower than NCCL Ring).
            if topo == "pcie_node" and size > 64:
                continue
'''
if 'pcie_node" and size > 64' in t:
    print(f"  已有门控，跳过: {p}")
elif anchor not in t:
    print(f"  找不到锚点，跳过: {p}", file=sys.stderr)
else:
    p.write_text(t.replace(anchor, gate, 1))
    print(f"  插入门控: {p}")
PY
    done
    echo "完成。重启后生效。"
    ;;
  -h|--help)
    sed -n '2,20p' "$0" | sed 's/^# \?//'
    ;;
  *)
    echo "未知参数: $1（on/off/status）" >&2; exit 2
    ;;
esac
