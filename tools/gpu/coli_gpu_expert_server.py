#!/usr/bin/env python3
"""Stateful GPU expert-matmul server for colibri (C4130 side, protocol CXG1).

The POWER8 pins hot GLM-5.2 experts here ONCE (packed int4 + per-row scales
stay resident in VRAM), then per token ships only the small activation vector.
The fused dequant-matmul kernel (validated bit-exact vs CPU) runs on the M40.
Shipping weights per call would cost ~17 MB over 40GbE and defeat the point;
pinning makes the offload a win on batched forwards.

Protocol (little-endian, one TCP connection reused):
  PIN   : 'CXG1' op=1  eid(u32) O(u32) I(u32) | scales[O]*f32 | packed[O*((I+1)//2)] u8
          -> 'CXG1' status(u32=0 ok)
  MM    : 'CXG1' op=2  eid(u32) S(u32) I(u32) | X[S*I]*f32
          -> 'CXG1' status(u32) S(u32) O(u32) | Y[S*O]*f16
  UNPIN : 'CXG1' op=3  eid(u32)                -> 'CXG1' status
  STAT  : 'CXG1' op=4                          -> 'CXG1' status npinned(u32) vram_mb(u32)
Errors return status!=0 with no payload.
"""
import os
import socket
import struct
import sys
import threading

import numpy as np
import cupy as cp

MAGIC = b"CXG1"
PORT = int(os.environ.get("COLI_GPU_PORT", "8097"))
HOST = os.environ.get("COLI_GPU_HOST", "0.0.0.0")

KERNEL_SRC = r'''
extern "C" __global__ void coli_i4_warp(
    const unsigned char* __restrict__ W, const float* __restrict__ scale,
    const float* __restrict__ X, float* __restrict__ Y,
    const int S, const int I, const int O)
{
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int s = blockIdx.y;
    if (o >= O || s >= S) return;
    const int rb = (I + 1) >> 1;
    const unsigned char* w = W + (size_t)o * rb;
    const float* x = X + (size_t)s * I;
    float acc = 0.f;
    const int i8 = I & ~7;
    for (int i = lane * 8; i < i8; i += 32 * 8) {
        const unsigned char* wb = w + (i >> 1);
        unsigned char b0=wb[0], b1=wb[1], b2=wb[2], b3=wb[3];
        const float* xi = x + i;
        acc += xi[0]*(float)((int)(b0&0xF)-8) + xi[1]*(float)((int)(b0>>4)-8);
        acc += xi[2]*(float)((int)(b1&0xF)-8) + xi[3]*(float)((int)(b1>>4)-8);
        acc += xi[4]*(float)((int)(b2&0xF)-8) + xi[5]*(float)((int)(b2>>4)-8);
        acc += xi[6]*(float)((int)(b3&0xF)-8) + xi[7]*(float)((int)(b3>>4)-8);
    }
    if (lane == 0) {
        for (int i = i8; i + 1 < I; i += 2) {
            unsigned char b = w[i >> 1];
            acc += x[i]*(float)((int)(b&0xF)-8) + x[i+1]*(float)((int)(b>>4)-8);
        }
        if (I & 1) { unsigned char b=w[(I-1)>>1]; acc += x[I-1]*(float)((int)(b&0xF)-8); }
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) Y[(size_t)s * O + o] = acc * scale[o];
}
'''
_mod = cp.RawModule(code=KERNEL_SRC)
_kern = _mod.get_function("coli_i4_warp")

_experts = {}          # eid -> (W_dev uint8, scale_dev f32, O, I, bytes)
_lock = threading.Lock()


def _recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def gpu_matmul(eid, S, I, X_host):
    with _lock:
        rec = _experts.get(eid)
    if rec is None:
        return None
    W_dev, scale_dev, O, Ie, _ = rec
    if Ie != I:
        return None
    Xd = cp.asarray(X_host.reshape(S, I))
    Yd = cp.empty((S, O), dtype=cp.float32)
    block = 256
    rows_per_block = block // 32
    grid = ((O + rows_per_block - 1) // rows_per_block, S)
    _kern(grid, (block,), (W_dev, scale_dev, Xd, Yd, np.int32(S), np.int32(I), np.int32(O)))
    return cp.asnumpy(Yd.astype(cp.float16))


def handle(conn):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            hdr = _recvall(conn, 8)
            if hdr[:4] != MAGIC:
                return
            op = struct.unpack("<I", hdr[4:8])[0]
            if op == 1:  # PIN
                eid, O, I = struct.unpack("<III", _recvall(conn, 12))
                rb = (I + 1) // 2
                scales = np.frombuffer(_recvall(conn, O * 4), dtype=np.float32)
                packed = np.frombuffer(_recvall(conn, O * rb), dtype=np.uint8)
                W_dev = cp.asarray(packed)
                scale_dev = cp.asarray(scales)
                nbytes = O * rb + O * 4
                with _lock:
                    _experts[eid] = (W_dev, scale_dev, O, I, nbytes)
                conn.sendall(MAGIC + struct.pack("<I", 0))
            elif op == 2:  # MATMUL
                eid, S, I = struct.unpack("<III", _recvall(conn, 12))
                X = np.frombuffer(_recvall(conn, S * I * 4), dtype=np.float32)
                Y = gpu_matmul(eid, S, I, X)
                if Y is None:
                    conn.sendall(MAGIC + struct.pack("<I", 1))
                else:
                    O = Y.shape[1]
                    conn.sendall(MAGIC + struct.pack("<III", 0, S, O) + Y.tobytes())
            elif op == 3:  # UNPIN
                (eid,) = struct.unpack("<I", _recvall(conn, 4))
                with _lock:
                    _experts.pop(eid, None)
                conn.sendall(MAGIC + struct.pack("<I", 0))
            elif op == 4:  # STAT
                with _lock:
                    n = len(_experts)
                    mb = sum(r[4] for r in _experts.values()) // (1024 * 1024)
                conn.sendall(MAGIC + struct.pack("<III", 0, n, mb))
            else:
                conn.sendall(MAGIC + struct.pack("<I", 9))
    except (ConnectionError, struct.error):
        pass
    finally:
        conn.close()


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(8)
    dev = cp.cuda.Device()
    print(f"[coli-gpu] CXG1 expert server on {HOST}:{PORT}  GPU={dev.id} "
          f"({cp.cuda.runtime.getDeviceProperties(dev.id)['name'].decode()})", flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
