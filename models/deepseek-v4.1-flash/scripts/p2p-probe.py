#!/usr/bin/env python3
"""CMP 170HX(20c2) P2P 能力探测 —— 验证 cudaMemcpyPeer 数据是否真的正确。

背景: NVIDIA 的 cudaDeviceCanAccessPeer() / nvmlDeviceGetTopologyCommonAncestor()
在 170HX 原厂 ROM 上会"虚报" P2P 可用, 但实际 cudaMemcpyPeer 传出的数据是坏的
(见 llm 用户 GLM 服务日志: "p2p-probe: cudaMemcpyPeer mismatch on owner 1 at
byte 0 size 131071")。vLLM/NCCL 若相信这个声明, 在 DMA/IPC 路径上会 segfault
或死锁。

用法:
  python3 p2p-probe.py            # 探测当前 CUDA_VISIBLE_DEVICES 内所有两两组合
  CUDA_VISIBLE_DEVICES=0,2 python3 p2p-probe.py   # 只测 0/2 两张

退出码: 0 = 全部组合 P2P 数据校验通过; 1 = 存在"声明可用但数据不一致"的卡对
（即 170HX 虚报，必须 NCCL_P2P_DISABLE=1).
"""
import ctypes
import glob
import os
import sys

import torch


def _load_cudart():
    for pat in (
        os.path.join(os.path.dirname(torch.__file__), "../nvidia/cu13/lib/libcudart.so.13"),
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so",
    ):
        for p in glob.glob(pat):
            if os.path.exists(p):
                return ctypes.CDLL(p)
    return ctypes.CDLL("libcudart.so.13")


cudart = _load_cudart()
N_BYTES = 128 * 1024 + 1  # 131073: 非对齐尾部, 和 GLM 日志同量级


def probe_pair(dev_a: int, dev_b: int) -> tuple[bool, str]:
    """True = P2P 数据正确; 返回 (ok, 说明)."""
    can = torch.cuda.can_device_access_peer(dev_a, dev_b)
    if not can:
        return True, "advertised=no -> 不自称 P2P, 跳过(安全)"

    pat = bytes([0x5A, 0xA5, 0x3C, 0xC3]) * (N_BYTES // 4 + 1)
    pat = pat[:N_BYTES]

    src = ctypes.c_void_p()
    dst = ctypes.c_void_p()
    try:
        torch.cuda.set_device(dev_a)
        if cudart.cudaMalloc(ctypes.byref(src), ctypes.c_size_t(N_BYTES)) != 0:
            return False, "src cudaMalloc 失败"
        buf = ctypes.create_string_buffer(pat, N_BYTES)
        if cudart.cudaMemcpy(src, buf, ctypes.c_size_t(N_BYTES), 1) != 0:  # H2D
            return False, "H2D cudaMemcpy 失败"

        torch.cuda.set_device(dev_b)
        if cudart.cudaMalloc(ctypes.byref(dst), ctypes.c_size_t(N_BYTES)) != 0:
            return False, "dst cudaMalloc 失败"
        # 预填 0x00, 便于区分"没写进去"和"写坏了"
        cudart.cudaMemset(dst, 0, ctypes.c_size_t(N_BYTES))
        rc = cudart.cudaMemcpyPeer(
            dst, ctypes.c_int(dev_b), src, ctypes.c_int(dev_a), ctypes.c_size_t(N_BYTES)
        )
        if rc != 0:
            return True, f"cudaMemcpyPeer 返回错误码 {rc} -> 主动失败, 不会静默污染"
        cudart.cudaDeviceSynchronize()

        out = ctypes.create_string_buffer(N_BYTES)
        if cudart.cudaMemcpy(out, dst, ctypes.c_size_t(N_BYTES), 2) != 0:  # D2H
            return False, "D2H cudaMemcpy 失败"
        got = out.raw
        if got == pat:
            return True, "数据一致 ✓"
        for i in range(N_BYTES):
            if got[i] != pat[i]:
                zeros = got.count(b"\x00")
                return False, (
                    f"数据不一致! 首个差异 @byte {i}: 期望 0x{pat[i]:02x} 实得 0x{got[i]:02x}"
                    f" (全零字节 {zeros}/{N_BYTES}) -> 卡声明 P2P 但 DMA 实际写坏"
                )
        return False, "数据不一致(未知)"
    finally:
        if src:
            cudart.cudaFree(src)
        if dst:
            cudart.cudaFree(dst)


def main() -> int:
    n = torch.cuda.device_count()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "<all>")
    print(f"CUDA_VISIBLE_DEVICES={vis}  visible={n}")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  local {i}: {p.name} pci={p.pci_bus_id if hasattr(p, 'pci_bus_id') else '?'}")
    print()

    bad = []
    for a in range(n):
        for b in range(n):
            if a >= b:
                continue
            ok, why = probe_pair(a, b)
            mark = "OK  " if ok else "FAIL"
            print(f"[{mark}] {a}<->{b}: {why}")
            if not ok:
                bad.append((a, b, why))

    print()
    if bad:
        print("结论: 存在 P2P 虚报/损坏的卡对 —— 该机器必须设置 NCCL_P2P_DISABLE=1")
        return 1
    print("结论: 所有可见卡对的 P2P 数据校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
