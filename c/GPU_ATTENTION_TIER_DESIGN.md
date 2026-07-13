# GPU Attention Tier for colibrì (design scope)

**Problem.** On POWER8 the expert-matmul offload (CXG1, `gpu_offload.h`) works but
only touches ~1.2% of the work — the hot pinned experts. The real big-context
bottleneck is **attention**, which is O(n²)-ish and runs entirely on CPU. A 2,827-token
prefill spends ~25s/layer on attention; a 256k context can't be filled interactively.
This scopes moving attention to the V100.

## The key enabler: MLA compression + DSA sparsity

Two properties of GLM-5.2 make GPU attention feasible even at huge context:

1. **MLA stores a compressed latent, not full K/V.** Per token the KV cache holds only
   `kv_lora(512) + qk_rope(64) = 576 floats` — not the reconstructed 64-head K/V. So:
   - 256k tokens of *compressed* KV = 256k × 576 × 4B = **~590 MB** — fits on the V100
     (7 GB free) with room to spare. The "47 GB" figure was the *reconstructed* K/V; we
     never have to materialize that in cache.
   - Reconstruction (kv_b absorption) happens per-attention from the resident latent.

2. **DSA attends to only the top-2048 keys** beyond 4k context. So the active attention
   working set is bounded regardless of context length — you reconstruct/attend 2048
   keys, not n.

**Consequence:** keep the 590 MB compressed latent resident on the V100, do MLA
reconstruction + DSA attention on-GPU. No 47 GB, no per-forward KV shipping.

## Components

| # | Piece | Where | Notes |
|---|-------|-------|-------|
| 1 | Resident compressed-KV buffer | V100 | append `[kv_lora + k_rope]` per token; grows during gen; ~590 MB @256k |
| 2 | DSA lightning indexer | V100 | `Q_idx · K_idx` over cached keys → top-2048 select (matmul + top-k) |
| 3 | MLA reconstruct + attention | V100 | kv_b absorption, Q·Kᵀ over selected keys, softmax, ·V, RoPE interleave |
| 4 | `glm.c` client hook | POWER8 | replace CPU attention call with a CXG-attn request when tier active; VSX fallback |
| 5 | Protocol ext (CXG2) | both | APPEND_KV(latent), ATTN(layer, q, positions)→ctx out; stateful per layer |

## Hard parts / risks

- **Token-exactness.** Attention is far more numerically sensitive than an expert GEMM.
  fp16 on GPU vs fp32 on CPU may diverge greedy tokens. Validate on the tiny oracle with
  DSA forced to keep-all (reproduces dense attention) first, then real model coherence.
- **MLA weight absorption on GPU** (the DeepSeek decode trick) must match `glm.c`'s
  `kv_b` path exactly. This is the subtle bit the CPU code already validated (TF 32/32).
- **DSA top-2048 selection must match** the CPU indexer bit-for-bit or logits drift.
- **Stateful buffer**: per-layer resident latent that appends every token; prefill writes
  many at once, decode one at a time. Eviction only if context exceeds VRAM (~1M tokens).
- **RoPE interleave** (partial, qk_rope even dims) on GPU.

## Validation ladder (mirrors the expert offload)

1. Standalone CUDA kernel: MLA-reconstruct + attention, bit/fp16-close vs a NumPy ref.
2. C client (CXG2) round-trip vs CPU attention on random inputs.
3. Tiny oracle, DSA=keep-all: token-exact TF + greedy vs the existing CPU build.
4. Real model: coherent output + a `[gpu-attn] calls=` counter proving it fired.

## Payoff & effort

Attacks the actual bottleneck: big-context prefill and long-context decode both become
GPU-bound on the selected-key attention instead of CPU-bound on full attention. This is
what turns "256k context works" into "256k context is usable."

Effort: this is the bulk of the engine's compute, not one kernel. Realistically several
days of careful CUDA + a stateful protocol. Do it after the expert-offload PR lands and
the V100 is free. Prereq fix: `gpu_matmul_id`/`gpu_*` need a socket-read timeout (a hung
server currently blocks the forward — latent in the expert path, fatal in an attn path).
