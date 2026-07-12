#!/usr/bin/env python3
"""Fused dequant-matmul CUDA kernel for colibri's int4 container format.

Format (matches c/glm.c matmul_i4 / dot_i4i8):
  W: [O, (I+1)//2] uint8, byte k of row o holds values 2k (low nibble) and
     2k+1 (high nibble); value = nibble - 8, range [-8, 7]
  scale: [O] float32 per-row
  y[s,o] = scale[o] * sum_i x[s,i] * (nib(w[o,i]) - 8)

Two kernels: naive (1 thread/row) and v2 (warp-per-row, uchar4 loads).
Exactness: with integer-valued x, every partial product and sum stays below
2^24, so float32 accumulation is exact and GPU must equal the CPU reference
bit-for-bit. Bench compares against POWER8 VSX idot (0.505 ms @ [1536,6144] S=1).
"""
import numpy as np
import cupy as cp
import time

KERNEL_SRC = r'''
extern "C" {

__global__ void coli_i4_naive(
    const unsigned char* __restrict__ W, const float* __restrict__ scale,
    const float* __restrict__ X, float* __restrict__ Y,
    const int S, const int I, const int O)
{
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    if (o >= O || s >= S) return;
    const unsigned char* w = W + (size_t)o * ((I + 1) >> 1);
    const float* x = X + (size_t)s * I;
    float acc = 0.f;
    int i = 0;
    for (; i + 1 < I; i += 2) {
        unsigned char b = w[i >> 1];
        acc += x[i]     * (float)((int)(b & 0xF) - 8);
        acc += x[i + 1] * (float)((int)(b >> 4)  - 8);
    }
    if (i < I) { unsigned char b = w[i >> 1]; acc += x[i] * (float)((int)(b & 0xF) - 8); }
    Y[(size_t)s * O + o] = acc * scale[o];
}

/* warp per output row: each lane strides uchar4 (8 values), warp-reduce at end.
 * I must be a multiple of 8 for the fast path; tail handled by lane 0. */
__global__ void coli_i4_warp(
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
    const int i8 = I & ~7;                 /* multiple-of-8 prefix */
    for (int i = lane * 8; i < i8; i += 32 * 8) {
        /* four byte loads: rows may start at any alignment (rb is odd for odd I);
         * consecutive lanes read consecutive bytes, so these still coalesce */
        const unsigned char* wb = w + (i >> 1);
        unsigned char b0 = wb[0], b1 = wb[1], b2 = wb[2], b3 = wb[3];
        const float* xi = x + i;
        acc += xi[0] * (float)((int)(b0 & 0xF) - 8) + xi[1] * (float)((int)(b0 >> 4) - 8);
        acc += xi[2] * (float)((int)(b1 & 0xF) - 8) + xi[3] * (float)((int)(b1 >> 4) - 8);
        acc += xi[4] * (float)((int)(b2 & 0xF) - 8) + xi[5] * (float)((int)(b2 >> 4) - 8);
        acc += xi[6] * (float)((int)(b3 & 0xF) - 8) + xi[7] * (float)((int)(b3 >> 4) - 8);
    }
    if (lane == 0) {                        /* scalar tail, matches CPU order */
        for (int i = i8; i + 1 < I; i += 2) {
            unsigned char b = w[i >> 1];
            acc += x[i] * (float)((int)(b & 0xF) - 8) + x[i + 1] * (float)((int)(b >> 4) - 8);
        }
        if (I & 1) { unsigned char b = w[(I - 1) >> 1]; acc += x[I - 1] * (float)((int)(b & 0xF) - 8); }
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) Y[(size_t)s * O + o] = acc * scale[o];
}

}
'''

mod = cp.RawModule(code=KERNEL_SRC)
k_naive = mod.get_function('coli_i4_naive')
k_warp  = mod.get_function('coli_i4_warp')

def ref_matmul(W, scale, X, I, O):
    rb = (I + 1) // 2
    nib = np.zeros((O, I), dtype=np.float32)
    lo = (W & 0xF).astype(np.int32) - 8
    hi = (W >> 4).astype(np.int32) - 8
    nib[:, 0::2] = lo[:, : (I + 1) // 2][:, :nib[:, 0::2].shape[1]]
    nib[:, 1::2] = hi[:, :I // 2]
    return (X.astype(np.float64) @ nib.astype(np.float64).T * scale[None, :]).astype(np.float64)

def run_gpu(kern, Wd, sd, Xd, S, I, O, block=256):
    Yd = cp.empty((S, O), dtype=cp.float32)
    if kern is k_naive:
        grid = ((O + block - 1) // block, S)
        kern(grid, (block,), (Wd, sd, Xd, Yd, np.int32(S), np.int32(I), np.int32(O)))
    else:
        rows_per_block = block // 32
        grid = ((O + rows_per_block - 1) // rows_per_block, S)
        kern(grid, (block,), (Wd, sd, Xd, Yd, np.int32(S), np.int32(I), np.int32(O)))
    cp.cuda.runtime.deviceSynchronize()
    return Yd

def main():
    rng = np.random.default_rng(42)
    print("== exactness (integer-valued x -> fp32 accumulation is exact) ==")
    for (O, I) in [(1536, 6144), (6144, 1536), (100, 33), (7, 4097)]:
        for S in [1, 3, 38]:
            rb = (I + 1) // 2
            W = rng.integers(0, 256, (O, rb), dtype=np.uint8)
            scale = rng.random(O, dtype=np.float32) * 0.01 + 0.001
            X = rng.integers(-127, 128, (S, I)).astype(np.float32)
            Yref = ref_matmul(W, scale, X, I, O)
            Wd, sd, Xd = cp.asarray(W), cp.asarray(scale), cp.asarray(X)
            for name, kern in [("naive", k_naive), ("warp", k_warp)]:
                Y = cp.asnumpy(run_gpu(kern, Wd, sd, Xd, S, I, O))
                # integer sums are exact in fp32; scale multiply is one rounding on each side
                ok = np.allclose(Y, Yref, rtol=1e-6, atol=0)
                intsum_gpu = Y / scale[None, :]
                intsum_ref = Yref / scale[None, :]
                exact = np.array_equal(np.round(intsum_gpu), np.round(intsum_ref))
                print(f"  [{O}x{I}] S={S} {name}: allclose={ok} int-exact={exact}")
                assert ok and exact, "MISMATCH"
    print("== bench (weights resident in VRAM) ==")
    for (O, I) in [(1536, 6144), (6144, 1536)]:
        rb = (I + 1) // 2
        W = rng.integers(0, 256, (O, rb), dtype=np.uint8)
        scale = rng.random(O, dtype=np.float32)
        Wd, sd = cp.asarray(W), cp.asarray(scale)
        for S in [1, 4, 38, 64]:
            X = rng.standard_normal((S, I), dtype=np.float32)
            Xd = cp.asarray(X)
            for name, kern in [("naive", k_naive), ("warp", k_warp)]:
                run_gpu(kern, Wd, sd, Xd, S, I, O)          # warmup
                n = 200
                t0 = time.perf_counter()
                for _ in range(n):
                    run_gpu(kern, Wd, sd, Xd, S, I, O)
                dt = (time.perf_counter() - t0) / n
                gops = 2.0 * O * I * S / dt / 1e9
                print(f"  [{O}x{I}] S={S:3d} {name}: {dt*1e6:8.1f} us/call  {gops:8.1f} Gops/s")
    print("VSX baseline on POWER8 (S=1, 1536x6144 full dispatch): 505 us/call")

if __name__ == "__main__":
    main()
