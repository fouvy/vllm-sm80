#!/usr/bin/env python3
"""模型权重 page cache 预热 / 精确驱逐（无需 root）。

背景
----
amdn223 从 NAS (NFS 4.2, 1MB 块) 顺序读取 467 GB 权重。实测：

  冷 page cache（刚重启）：  权重加载 1011 s
  有上一轮残留 cache：       显著更慢

原因是模型 (467 GB) 大于可用内存，残留 cache 是旧块的脏页，
新文件读入时触发反复的 evict 写回，反而拖慢 NFS 顺序读。

因此启动前应先把这些权重的 cache 清掉（DONTNEED），让 NFS 冷读走最快路径。

与 `sync; echo 3 > /proc/sys/vm/drop_caches` 的区别
---
- drop_caches 需要 root，且会清掉【全系统】cache，影响其他服务
- 本脚本用 posix_fadvise(DONTNEED) 只作用于指定文件，普通用户即可

用法
----
  warm-model-cache.py --status              # 看当前 cache 命中率（只读）
  warm-model-cache.py --evict               # 驱逐模型权重的 cache（启动前用）
  warm-model-cache.py --evict --sync        # 先 sync 再驱逐（更彻底）
  warm-model-cache.py --warm                # 反向：预读进 cache（模型小于内存时才有用）

退出码：0 成功 / 1 参数错误 / 2 运行错误
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import mmap
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = "/mnt/models/modelscope/DeepSeek-V4.1-Flash-1017"
# 只处理权重类文件，跳过 config/tokenizer 等小文件
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")

POSIX_FADV_DONTNEED = 4
POSIX_FADV_WILLNEED = 3

_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
_libc.posix_fadvise.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_long, ctypes.c_int]


def weight_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise SystemExit(f"模型目录不存在：{root}")
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix in WEIGHT_SUFFIXES and not p.name.startswith(".")
    )
    if not files:
        raise SystemExit(f"{root} 下没有找到权重文件（后缀 {WEIGHT_SUFFIXES}）")
    return files


def cached_pages(path: Path, sample_bytes: int = 64 * 2**20) -> tuple[int, int]:
    """返回 (resident_pages, total_pages)，只采样文件前 sample_bytes。"""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 0, 0
        n = min(size, sample_bytes)
        addr = _libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, 2**64 - 1, -1):
            errno = ctypes.get_errno()
            raise OSError(errno, f"mmap 失败: {os.strerror(errno)}")
        try:
            npages = (n + 4095) // 4096
            vec = (ctypes.c_ubyte * npages)()
            if _libc.mincore(ctypes.c_void_p(addr), n, vec) != 0:
                errno = ctypes.get_errno()
                raise OSError(errno, f"mincore 失败: {os.strerror(errno)}")
            return sum(vec), npages
        finally:
            _libc.munmap(ctypes.c_void_p(addr), n)
    finally:
        os.close(fd)


def advise(path: Path, advice: int) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        rc = _libc.posix_fadvise(fd, 0, 0, advice)
        if rc != 0:
            raise OSError(rc, f"posix_fadvise({path.name}) 失败: {os.strerror(rc)}")
    finally:
        os.close(fd)


def cmd_status(root: Path) -> int:
    files = weight_files(root)
    total_bytes = sum(p.stat().st_size for p in files)
    hit_pages = tot_pages = 0
    for p in files:
        r, t = cached_pages(p)
        hit_pages += r
        tot_pages += t
    pct = (hit_pages / tot_pages * 100) if tot_pages else 0.0
    print(f"模型：{root}")
    print(f"权重文件：{len(files)} 个，合计 {total_bytes / 2**30:.1f} GiB")
    print(f"page cache 命中（前 64MiB 采样）：{hit_pages}/{tot_pages} 页 = {pct:.1f}%")
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0])
    buff = mem.get("Buffers", 0) + mem.get("Cached", 0)
    avail = mem.get("MemAvailable", 0)
    print(f"系统 buff/cache：{buff / 2**20:.1f} GiB   可用内存：{avail / 2**20:.1f} GiB")
    if total_bytes > avail * 2**10:
        print(f"⚠️  模型 ({total_bytes / 2**30:.0f} GiB) 远大于可用内存 —— 缓存装不下，"
              f"残留 cache 只会拖慢冷读，建议启动前 --evict")
    return 0


def cmd_evict(root: Path, do_sync: bool) -> int:
    files = weight_files(root)
    total = sum(p.stat().st_size for p in files)
    if do_sync:
        print(">>> sync（把脏页刷盘）…")
        subprocess.run(["sync"], check=False)
    print(f">>> 驱逐 {len(files)} 个权重文件的 page cache（共 {total / 2**30:.1f} GiB）…")
    freed_pages = 0
    for i, p in enumerate(files, 1):
        try:
            r, _ = cached_pages(p)
            advise(p, POSIX_FADV_DONTNEED)
            freed_pages += r
        except OSError as e:
            print(f"    ! {p.name}: {e}", file=sys.stderr)
        if i % 8 == 0 or i == len(files):
            print(f"    {i}/{len(files)}")
    print(f"完成。采样区间释放约 {freed_pages * 4096 / 2**20:.0f} MiB 的 cached 页。")
    return 0


def cmd_warm(root: Path) -> int:
    files = weight_files(root)
    total = sum(p.stat().st_size for p in files)
    print(f">>> 预读 {len(files)} 个权重文件（{total / 2**30:.1f} GiB）进 page cache…")
    for i, p in enumerate(files, 1):
        try:
            advise(p, POSIX_FADV_WILLNEED)
        except OSError as e:
            print(f"    ! {p.name}: {e}", file=sys.stderr)
        if i % 8 == 0 or i == len(files):
            print(f"    {i}/{len(files)}")
    print("完成（内核异步预读，实际进 cache 的量取决于可用内存）。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="模型权重 page cache 预热/驱逐（无需 root）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"模型目录（默认 {DEFAULT_MODEL}）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="查看 cache 命中率")
    g.add_argument("--evict", action="store_true", help="驱逐权重 cache（启动前用）")
    g.add_argument("--warm", action="store_true", help="预读权重进 cache")
    ap.add_argument("--sync", action="store_true", help="配合 --evict：先 sync 刷脏页")
    args = ap.parse_args()

    root = Path(args.model)
    try:
        if args.status:
            return cmd_status(root)
        if args.evict:
            return cmd_evict(root, args.sync)
        return cmd_warm(root)
    except OSError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
