#!/usr/bin/env python3
"""解析 torch profiler 的 Chrome trace，输出 decode 单步的耗时构成。

配合 profile-c1-decode.sh --run 使用：脚本抓完 trace 后调用本文件。

关注点（对应 issue #6 里「每步多 4ms 固定开销」）：
  - GPU kernel 总耗时 vs 墙钟时间 → GPU 空转比例
  - 各 kernel 累计耗时排序 → 哪个 kernel 占了固定开销
  - CPU 侧 gap → 发射/同步/等锁

用法:
  trace-summary.py <trace.json.gz|trace.json> [更多文件...]
  trace-summary.py --dir /tmp/vllm-profile/20261128-181518
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys
from pathlib import Path


def load_events(path: Path) -> list[dict]:
    opener = gzip.open if path.name.endswith(".gz") else open
    try:
        with opener(path, "rt", errors="replace") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  ! 无法解析 {path.name}: {e}", file=sys.stderr)
        return []
    if isinstance(data, dict):
        # torch profiler 有时把事件包在 traceEvents 里，有时直接是 list
        return data.get("traceEvents") or data.get("events") or []
    return data if isinstance(data, list) else []


def is_kernel(e: dict) -> bool:
    """torch profiler 的 GPU kernel 事件。cat 可能是 'kernel' / 'gpu_kernel'。"""
    if e.get("ph") != "X" or "dur" not in e:
        return False
    cat = (e.get("cat") or "").lower()
    if "kernel" in cat:
        return True
    # 兜底：有的版本把 kernel 标成 stream 上的 device 事件
    args = e.get("args") or {}
    return bool(args.get("stream") is not None and "External id" in str(args))


def summarize(path: Path, top: int = 20) -> None:
    events = load_events(path)
    if not events:
        print(f"{path.name}: 无事件")
        return

    kernels = [e for e in events if is_kernel(e)]
    cats = collections.Counter((e.get("cat") or "?") for e in events if e.get("ph") == "X")

    print(f"\n{'=' * 78}")
    print(f"文件: {path.name}")
    print(f"事件总数: {len(events):,}   其中 kernel: {len(kernels):,}")
    print(f"事件类别: {dict(cats.most_common(6))}")

    if not kernels:
        print("  （没识别到 kernel 事件，下面按 cat 分组给出前几类）")
        for cat, n in cats.most_common(6):
            print(f"    {cat:20} {n:>8,}")
        return

    total_us = sum(e["dur"] for e in kernels)
    span_lo = min(e["ts"] for e in kernels)
    span_hi = max(e["ts"] + e["dur"] for e in kernels)
    span_us = span_hi - span_lo
    idle_pct = (1 - total_us / span_us) * 100 if span_us else 0

    print(f"\nGPU kernel 累计: {total_us / 1000:,.1f} ms")
    print(f"kernel 时间跨度: {span_us / 1000:,.1f} ms")
    print(f"GPU 空转(未跑 kernel): {idle_pct:.1f}%  ← 固定开销/等待的主要指标")

    per_name: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0])
    for e in kernels:
        rec = per_name[e.get("name", "?")]
        rec[0] += e["dur"]
        rec[1] += 1

    print(f"\nTop {top} kernel（按累计耗时）:")
    print(f"  {'累计ms':>9} {'占比':>7} {'次数':>7} {'均次us':>9}  kernel")
    for name, (us, cnt) in sorted(per_name.items(), key=lambda kv: -kv[1][0])[:top]:
        share = us / total_us * 100 if total_us else 0
        print(f"  {us / 1000:>9.2f} {share:>6.1f}% {cnt:>7,} {us / cnt:>9.1f}  {name[:56]}")

    # CPU 侧：看是否有长时间等待（cat=cpu_op 的空洞）
    cpu_ops = [e for e in events if e.get("ph") == "X" and "cpu_op" in (e.get("cat") or "").lower()]
    if cpu_ops:
        cpu_us = sum(e["dur"] for e in cpu_ops)
        print(f"\nCPU op 累计: {cpu_us / 1000:,.1f} ms（与 GPU 时间重叠部分不算并行）")


def main() -> int:
    ap = argparse.ArgumentParser(description="汇总 torch profiler trace")
    ap.add_argument("files", nargs="*", help="trace 文件")
    ap.add_argument("--dir", help="trace 所在目录（自动找 *.trace.json*）")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    paths: list[Path] = []
    if args.dir:
        paths.extend(sorted(Path(args.dir).glob("*.trace.json*")))
    paths.extend(Path(f) for f in args.files)
    if not paths:
        print("没有找到 trace 文件，用 --dir 或直接给路径", file=sys.stderr)
        return 2

    for p in paths:
        if not p.is_file():
            print(f"跳过（不存在）: {p}", file=sys.stderr)
            continue
        summarize(p, args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
