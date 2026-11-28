#!/usr/bin/env bash
# 回滚 upstream PR #8（contention-free pcie_node Ring+RecDouble）的本地补丁。
#
# 在 amdn223 上执行。做三件事：
#   1. 从备份恢复 3 个 .py 到 site-packages 和 vllm-build-v41-new（两处一起）
#   2. 把启动脚本的 VLLM_DSV41_AMPERE_PCIE_COLLECTIVES 改回 force（老 pcie 路径）
#   3. 打印当前状态并提示重启
#
# 用法：
#   bash rollback-pr8.sh              # 执行回滚
#   bash rollback-pr8.sh --dry-run    # 只检查不修改
#   bash rollback-pr8.sh --list       # 列出现有备份
#
# 备份目录由安装补丁时生成：/home/fouvy/pr8-backup-<时间戳>/

set -uo pipefail

SP=/miniconda3/envs/vllm-dsv41-a100-v2/lib/python3.12/site-packages/vllm/models/deepseek_v41/nvidia
TREE=/mnt/models/modelscope/vllm-build-v41-new/vllm/models/deepseek_v41/nvidia
SCRIPTS=(/home/llm/llm/scripts/deepseek_v41_flash_tep4.sh
         /mnt/models/modelscope/vllm/deepseek_v41_flash_tep4.sh)
FILES=(specialized_decode/ampere/all_reduce.py
       specialized_decode/ampere/columns.py
       ops/mhc.py)

DRY=0

need_root() { sudo -u hushu723 sudo "$@"; }

hr() { printf '%s\n' "------------------------------------------------------------"; }

list_backups() {
  echo "现有补丁备份："
  ls -dt /home/fouvy/pr8-backup-* 2>/dev/null || echo "  (无 —— 说明没装过补丁，或备份被清理)"
  echo
  echo "现有启动脚本备份："
  ls -t /home/fouvy/tep4.sh.bak.* 2>/dev/null | head -5 || echo "  (无)"
}

main() {
  case "${1:-}" in
    --list) list_backups; exit 0 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \?//'; exit 0 ;;
    "") ;;
    *) echo "未知参数: $1（-h 查看用法）" >&2; exit 2 ;;
  esac

  # 选最新的备份
  BACKUP=$(ls -dt /home/fouvy/pr8-backup-* 2>/dev/null | head -1)
  if [[ -z $BACKUP || ! -d $BACKUP ]]; then
    echo "错误：找不到补丁备份目录 /home/fouvy/pr8-backup-*" >&2
    echo "如果没有备份，说明可能没装过补丁；用 git 从 vllm 分支恢复也可以：" >&2
    echo "  git -C /mnt/models/modelscope/vllm-sm80 show origin/vllm:<path> > <目标>" >&2
    exit 3
  fi
  echo "使用备份：$BACKUP"
  hr

  # 1. 校验备份完整性
  echo "[1/3] 校验备份文件"
  local missing=0
  for f in "${FILES[@]}"; do
    if [[ -f "$BACKUP/$f" ]]; then
      echo "  OK    $f  ($(stat -c%s "$BACKUP/$f") bytes)"
    else
      echo "  缺失  $f" >&2
      missing=1
    fi
  done
  (( missing )) && { echo "备份不完整，中止" >&2; exit 4; }
  hr

  # 2. 恢复文件
  echo "[2/3] 恢复文件到两处"
  if (( DRY )); then
    for f in "${FILES[@]}"; do
      echo "  [dry-run] cp $BACKUP/$f -> $SP/$f"
      echo "  [dry-run] cp $BACKUP/$f -> $TREE/$f"
    done
  else
    local ok=1
    for f in "${FILES[@]}"; do
      if need_root cp "$BACKUP/$f" "$SP/$f" && need_root cp "$BACKUP/$f" "$TREE/$f"; then
        echo "  已恢复 $f"
      else
        echo "  失败   $f" >&2
        ok=0
      fi
    done
    (( ok )) || { echo "有文件恢复失败，检查权限" >&2; exit 5; }
    # 校验两处一致
    for f in "${FILES[@]}"; do
      if diff -q "$SP/$f" "$TREE/$f" >/dev/null 2>&1; then
        echo "  一致   $f"
      else
        echo "  不一致 $f（两处版本不同，需人工确认）" >&2
      fi
    done
  fi
  hr

  # 3. 启动脚本改回 force
  echo "[3/3] 启动脚本 VLLM_DSV41_AMPERE_PCIE_COLLECTIVES 改回 force"
  for s in "${SCRIPTS[@]}"; do
    if need_root grep -q 'VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1' "$s" 2>/dev/null; then
      if (( DRY )); then
        echo "  [dry-run] sed -i 's/AMPERE_PCIE_COLLECTIVES=1/AMPERE_PCIE_COLLECTIVES=force/' $s"
      else
        need_root sed -i 's/VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1/VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force/' "$s"
        echo "  已修改 $s"
      fi
    else
      echo "  $s 里没有 =1 的写法，跳过"
    fi
  done
  hr

  if (( DRY )); then
    echo "DRY RUN 结束，没有修改任何文件。"
    echo "去掉 --dry-run 执行实际回滚。"
    exit 0
  fi

  # 最终状态
  echo "回滚完成。当前状态："
  echo -n "  site-packages all_reduce.py pcie_node 出现次数: "
  grep -c 'pcie_node' "$SP/specialized_decode/ampere/all_reduce.py" 2>/dev/null || echo 0
  echo -n "  启动脚本 COLLECTIVES 值: "
  need_root grep -o 'VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=[a-z0-9]*' "${SCRIPTS[0]}" 2>/dev/null | head -1
  hr
  echo "下一步：重启服务使之生效"
  echo "  ssh amdn223 'sudo -u hushu723 sudo -u llm bash /home/llm/llm/scripts/launch.sh'"
}

main "$@"
