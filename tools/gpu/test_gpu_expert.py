#!/usr/bin/env python3
"""Verify the CXG1 GPU expert server: pin experts, matmul by id, check vs CPU."""
import socket
import struct
import sys
import time
import numpy as np

MAGIC = b"CXG1"
HOST = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8097


def _recvall(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError()
        b += c
    return bytes(b)


def ref(packed, scales, X, O, I):
    rb = (I + 1) // 2
    W = packed.reshape(O, rb)
    nib = np.zeros((O, I), dtype=np.float32)
    lo = (W & 0xF).astype(np.int32) - 8
    hi = (W >> 4).astype(np.int32) - 8
    nib[:, 0::2] = lo[:, :nib[:, 0::2].shape[1]]
    nib[:, 1::2] = hi[:, :I // 2]
    return (X.astype(np.float64) @ nib.T * scales[None, :]).astype(np.float64)


def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rng = np.random.default_rng(7)

    print("== exactness: pin + matmul-by-id vs CPU ==")
    experts = {}
    for eid, (O, I) in enumerate([(1536, 6144), (6144, 1536), (100, 33)]):
        rb = (I + 1) // 2
        packed = rng.integers(0, 256, O * rb, dtype=np.uint8)
        scales = (rng.random(O, dtype=np.float32) * 0.01 + 0.001)
        s.sendall(MAGIC + struct.pack("<I", 1) + struct.pack("<III", eid, O, I)
                  + scales.tobytes() + packed.tobytes())
        assert struct.unpack("<I", _recvall(s, 8)[4:])[0] == 0, "pin failed"
        experts[eid] = (packed, scales, O, I)
        for S in (1, 4, 38):
            X = rng.integers(-127, 128, (S, I)).astype(np.float32)
            s.sendall(MAGIC + struct.pack("<I", 2) + struct.pack("<III", eid, S, I) + X.tobytes())
            head = _recvall(s, 16)
            status, rS, rO = struct.unpack("<III", head[4:])
            assert status == 0, f"matmul status {status}"
            Y = np.frombuffer(_recvall(s, rS * rO * 2), dtype=np.float16).reshape(rS, rO)
            Yref = ref(packed, scales, X, O, I).astype(np.float16)
            ok = np.array_equal(Y, Yref)
            close = np.allclose(Y.astype(np.float32), Yref.astype(np.float32),
                                rtol=1e-2, atol=1e-1)
            print(f"  eid={eid} [{O}x{I}] S={S:2d}: exact={ok} close={close}")
            assert close, "MISMATCH"

    print("== stat ==")
    s.sendall(MAGIC + struct.pack("<I", 4))
    _, n, mb = struct.unpack("<III", _recvall(s, 16)[4:])
    print(f"  pinned experts={n}  vram={mb} MB")

    print("== round-trip latency (S=1 and S=38, [1536x6144], warm) ==")
    O, I = 1536, 6144
    for S in (1, 38):
        X = rng.standard_normal((S, I), dtype=np.float32)
        # warm
        s.sendall(MAGIC + struct.pack("<I", 2) + struct.pack("<III", 0, S, I) + X.tobytes())
        head = _recvall(s, 16); _, rS, rO = struct.unpack("<III", head[4:])
        _recvall(s, rS * rO * 2)
        n = 50
        t0 = time.perf_counter()
        for _ in range(n):
            s.sendall(MAGIC + struct.pack("<I", 2) + struct.pack("<III", 0, S, I) + X.tobytes())
            head = _recvall(s, 16); _, rS, rO = struct.unpack("<III", head[4:])
            _recvall(s, rS * rO * 2)
        dt = (time.perf_counter() - t0) / n
        print(f"  S={S:2d}: {dt*1e6:8.1f} us/call round-trip (VSX local S=1: 505 us)")
    print("ALL OK")
    s.close()


if __name__ == "__main__":
    main()
