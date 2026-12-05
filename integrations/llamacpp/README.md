# BasinKV (`oasiskv`) Core for `llama.cpp` (C++17 / CUDA)

Self-contained, zero-dependency C++17/CUDA core for running **BasinKV** (Shrunk-Box Quest `INT8` or `SphereIndex` `INT4` WHT + Head-Wise Indirection + Zero-Copy UVA `INT8`/`WHT-INT4` Host Offload + `OKVS1` RAM/NVMe prompt cache) inside upstream **`llama.cpp`**. For v0.1 compatibility, CLI flags and C++ symbols retain the `oasiskv` namespace.

Designed so 24 GB to 80 GB GPUs (**NVIDIA L4 24 GB**, **RTX 4090 24 GB**, **RTX 5090 32 GB**, **A100/H100 80 GB**) can run long-context recurrent hybrids (`Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `IBM Granite-4.0-H-Small`, `NVIDIA Nemotron-Nano-9B-v2`, `Jamba`, `Falcon-H1`), SWA and Shared-KV hybrids (`Gemma 4 31B`, `Gemma 4 26B-A4B`, `Gemma 4 E4B/E2B` at `D = 512`, `Gemma 2/3`, `gpt-oss 20B/120B`), looped ShortConv + SWA + relative-bias hybrids (`Inkling 2 Mini`), and dense GQA models (`Qwen3-8B`, `Llama-3`) at **128K to 1M context** while using **unmodified `ggml_flash_attn_ext`** and untouched recurrent and sliding-window layers.

- **All serving engines:** [`../README.md`](../README.md)
- **Supported models:** [`../../docs/SUPPORTED_MODELS.md`](../../docs/SUPPORTED_MODELS.md)
- **Tuning & tradeoff recipes:** [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md)
- **Repository overview:** [`../../README.md`](../../README.md)

Quick links: [build](#51-clone-patch-and-build-llamacpp-with-cuda), [flag reference](#52-cli-flags--requirements), [example commands](#53-example-commands-llama-server-llama-cli--llama-bench), [standalone tests](#6-standalone-core-build--test-commands).

---

## 1. Architecture Overview

Instead of rewriting FlashAttention internals or using sequence-level paging (`ggml_flash_attn_ext_rows`), BasinKV maintains a **fixed-shape contiguous GPU Hot KV Slab** per full-attention layer (`W * B` tokens, e.g. `W = 128, B = 16 -> 2,048` hot tokens) backed by a **pinned host RAM INT8 KV tier** and a **GPU-resident INT8 Shrunk-Box Quest index**.

```
                        llama.cpp Main CUDA Stream                      BasinKV Background Stream (bg_stream)
                        ==========================                      =====================================
Token t, Full Layer l:
  1. wait_layer_ready(l)  <------------------ [CUDA Event: ready_event from step t-1] ---------------------.
  2. append_decode_token_f32(l, k_t, v_t, pos)   [accepts native llama.cpp F32 k_cur / v_cur!]             |
     `- on block boundary (pos % B == 0):                                                                  |
        1-launch flush(INT8->Host) + ring copy + zero tail + seal INT8 Quest index + rebind                |
  3. ggml_flash_attn_ext(q_t, hot_k, hot_v, mask_f16)   [UNMODIFIED ggml FlashAttention!]                  |
  4. submit_lookahead_f32(l, q_t):               [accepts native llama.cpp F32 q_cur!]                     |
     - wait_layer_ready(l) (safe even on repeated calls)                                                   |
     - D2D copy q_t -> layer.q_staging (16-24 KB, immune to ggml graph scratch reuse)                      |
     - record q_ready_event ------------------> wait(q_ready_event)                                        |
                                                  a) quest_score_int8_fast_kernel (bank-conflict-free)     |
  [Main stream moves immediately to               b) topk_delta_select_evict_rebind_kernel (1-launch       |
   FFN / GDN / Layer l+1 .. L-1]                     Radix Top-K + Bitonic Sort + SMEM-staged LRS Evict)   |
                                                  c) uva_gather_hot_slab_int8_kernel (PCIe zero-copy)      |
                                                  d) build_hot_slab_mask_f16_kernel ([W*B, pad, H_q, 1])   |
                                                  e) record ready_event -----------------------------------'
```

### Why Unmodified `ggml_flash_attn_ext` Works Zero-Copy

`ggml` uses **column-major** dimension order (`ne[0]` is innermost / contiguous):

| Mode | `OasisGgmlLayout` | `ggml` Logical Shape for `ggml_flash_attn_ext` | `ggml` Byte Strides `nb[0..3]` | C/C++ Row-Major Layout | Notes |
|---|---|---|---|---|---|
| **HND (Recommended)** | `GGML_HND` | `ne = [D, W*B, H_kv, 1]` | `[2, 2*D, 2*W*B*D, 2*H_kv*W*B*D]` | `[H_kv, W, B, D]` | Zero permute; every `(head, block)` is 100% contiguous (`B*D` elems) for maximum PCIe UVA coalescing. |
| **NHD (Drop-in KV)** | `GGML_NHD` | `ne = [D, W*B, H_kv, 1]` (permuted view of `[D, H_kv, W*B, 1]`) | `[2, 2*H_kv*D, 2*D, 2*H_kv*W*B*D]` | `[W, B, H_kv, D]` | Matches traditional `llama_kv_cache` storage (`k_l` reshaped + `ggml_permute(0,2,1,3)`). |

Both layouts share the unified address formula:
```cpp
offset(h, slot, tok, d) = h * head_stride + slot * slot_stride + tok * tok_stride + d;
```

### Critical `ggml_flash_attn_ext` GQA Mask & Alignment Requirements
1. **Shared vs Per-Head GQA Mask (`mask->ne[2] == 1` default, `H_q` when per-head masks are enabled):** By default (when all KV heads share uniform slot occupancy), BasinKV emits `hot_mask` with `ne = [W * B, mask_n_q_pad, 1, 1]`. This unlocks stock `ggml_flash_attn_ext` `D = 512` MMA-F16 dispatch (`gqa_opt_applies == true`, required by Gemma 4 31B/26B-A4B) and satisfies `ggml_flash_attn_ext_add_indexed_bias` (Inkling 2 Mini) with zero edits to `fattn*.cu`. When per-head `layer_retrieval_head_masks` is explicitly active, BasinKV emits `ne = [W * B, mask_n_q_pad, H_q, 1]` so `iq2 % mask->ne[2]` maps each query head to its KV head's occupancy mask.
2. **SWA, `D = 512`, Shared-KV, and Inkling 2 Relative-Position Bias (`hot_rel_pos`):** `llama_kv_cache_iswa` and `llama_memory_hybrid_iswa` route only global full-attention layers (`kv_base`) through BasinKV while leaving `kv_swa` and recurrent ShortConv/GDN/Mamba layers stock. `SphereIndex` and `WHT-INT4` support `D in {64, 128, 192, 256, 320, 512}`. Shared-KV tail layers (`num_kv_shared_layers > 0`, e.g. Gemma 4 E4B/E2B) alias the owning global layer's host cold KV and block index via `layer_kv_source` (zero extra host RAM or index VRAM, exact sharing map stored in `OKVS1` v3) while keeping private GPU hot slabs for independent per-layer top-k selection. When `hparams.n_relative_extent > 0` (Inkling 2 Mini, `extent = 1024`), BasinKV auto-clamps `local_blocks >= 1 + ceil((extent - 1) / B)` (`65` blocks at `B = 16`) and maintains a CUDA-graph-safe `hot_rel_pos` (`I32 [W*B, 1]`) buffer so stock `ggml_flash_attn_ext_add_indexed_bias` produces exact relative bias and per-query sink logits.
3. **Tile Alignment (`hot_kv_len % 256 == 0`):** Choose `W * B` as a multiple of `256` (e.g. `W = 128, B = 16 -> 2,048` or `W = 256, B = 16 -> 4,096`) so `ggml_flash_attn_ext` CUDA tile padding (`GGML_PAD(kv_len, 256)` / `GGML_PAD(kv_len, 32)`) requires zero extra slack.
4. **Native F32 Input Path:** `llama.cpp`'s `q_cur`, `k_cur`, and `v_cur` activations are `GGML_TYPE_F32`. Use `append_prefill_chunk_f32`, `append_decode_token_f32`, and `submit_lookahead_f32` directly: conversions to the F16/BF16 hot slab and exact FP32 Quest scoring happen in-kernel with zero extra `ggml_cast` nodes.

---

## 2. Upstream `llama.cpp` Integration Hook Points

Only **full-attention layers** attach to `OasisGgmlPool` (`10` layers on `Qwen3.6-35B-A3B`, `16` on `Qwen3.8-27B`, `4` on `IBM Granite-4.0-H-Small`, `4` on `NVIDIA Nemotron-Nano-9B-v2`). All Gated DeltaNet (GDN), Mamba2, Short-Conv, and Sliding-Window layers stay untouched inside `llama_memory_hybrid::mem_recr` or the SWA cache.

The four hooks below are the core decode/prefill path. The patch also wires the SWA, hybrid-SWA, and Shared-KV caches (`src/llama-kv-cache-iswa.*`, `src/llama-memory-hybrid-iswa.*`, `src/models/gemma4.cpp`), CLI flags (`common/arg.cpp`), `llama-bench` sweeps (`tools/llama-bench/`), and the `llama-server` prompt cache (`tools/server/`). Run `git apply --stat integrations/llamacpp/llamacpp_wiring.patch` for the full file list.

### Hook 1: `llama_kv_cache` / `llama_memory_hybrid` (`src/llama-kv-cache.cpp`, `src/llama-memory-hybrid.cpp`)
- Add an optional `OasisGgmlMultiSlotPool` per CUDA device (`1..256` lazy per-slot `OasisGgmlPool` instances backed by contiguous stacked hot slabs `ne[3] = n_seq_max`) inside `llama_kv_cache` (which is also owned as `mem_attn` inside `llama_memory_hybrid` and `kv_base` inside `llama_kv_cache_iswa` / `llama_memory_hybrid_iswa`).
- When `--oasiskv` is enabled:
  - Allocate `OasisGgmlMultiSlotPool` with `n_slots = n_seq_max`, `n_full_layers = number of full-attention layers`, `max_seq_len = n_ctx_seq`, and `device_id` matching each layer's CUDA device. Host KV slabs and GPU block indexes are allocated lazily per slot on first use.
  - Skip allocating full-`n_ctx` GPU `k_l`/`v_l` buffers for full-attention layers; instead register external zero-copy ggml buffer views pointing to the stacked hot slabs (`ne = [D, W*B, H_kv, n_slots]`), slicing contiguous decode slot ranges zero-copy or gathering non-contiguous active slots into a shared 1-layer decode scratch.
  - Forward sequence reset, suffix truncation (`seq_rm`), prefix copy (`seq_cp`), and `clear()` calls to per-slot pool operations (`reset_slot`, `truncate_slot`, `copy_slot`, `reset_all`).

### Hook 2: `llm_graph_context::build_attn_inp_kv` (`src/llama-graph.cpp`)
- For full-attention layers managed by BasinKV during **decode (`n_tokens == 1`)**:
  - Emit a fixed-width `kq_mask` view wrapping `view.mask_f16_data` with `view.mask_ne = [W*B, mask_n_q_pad, H_q, 1]` and `view.mask_nb` (`GGML_TYPE_F16`) instead of a `[n_ctx, ...]` mask.
- During **chunked prompt prefill (`n_tokens > 1`)**:
  - Standard causal `ggml_flash_attn_ext` attends over the prompt while `pool.append_prefill_chunk_f32(oasis_l, k_chunk_f32, v_chunk_f32, pos0, n_tokens, GGML_NHD, stream)` streams completed blocks directly into pinned host INT8 RAM and seals the GPU INT8 Shrunk-Box Quest index.

### Hook 3: `llm_graph_context::build_attn_mha` (`src/llama-graph.cpp` + CUDA backend op)
- Before calling `ggml_flash_attn_ext(ctx, q_cur, k_hot, v_hot, kq_mask, ...)`:
  - Invoke a tiny custom ggml CUDA op node on `main_stream` that runs:
    ```cpp
    pool->wait_layer_ready(oasis_l, cuda_stream);
    pool->append_decode_token_f32(oasis_l, (const float *) k_cur->data, (const float *) v_cur->data, cur_pos, cuda_stream);
    ```
  - Immediately run **unmodified** `ggml_flash_attn_ext` reading `k_hot`, `v_hot`, and `kq_mask` (fixed `kv_len = W * B`).

### Hook 4: Post-Attention Lookahead Hook (immediately after `ggml_flash_attn_ext` in `build_attn_mha`)
- Right after `ggml_flash_attn_ext` completes on `main_stream`, enqueue:
  ```cpp
  pool->submit_lookahead_f32(oasis_l, (const float *) q_cur->data, cuda_stream);
  ```
- Inside `submit_lookahead_f32`:
  1. Calls `wait_layer_ready(oasis_l, cuda_stream)` first (safe even if invoked back-to-back without an explicit join).
  2. Snapshots `q_cur` (`H_q * D * 4` bytes = `16 to 24 KB`) into per-layer `q_staging` on `main_stream`, preventing any race when `ggml_backend_sched` reuses activation scratch buffers on subsequent layers.
  3. Records `q_ready_event` on `main_stream` and awaits it on `bg_stream`, guaranteeing `ggml_flash_attn_ext` has finished reading `hot_k`/`hot_v` before `bg_stream` writes newly gathered blocks.
  4. Runs Quest INT8 (or `SphereIndex` INT4) scoring (`Q_T = float`), 1-launch fused Radix Top-K + SMEM-staged Capped LRS eviction + page-table rebind, zero-copy UVA host `INT8`/`WHT-INT4` gather, and GQA FP16 mask refresh on `bg_stream`, overlapped with the remaining layers of token `t`.

### Operational Notes (CUDA Graphs & Index Modes)
- **Fused `SphereIndex` INT4 WHT (`--oasiskv-index sphere`, `--oasiskv-beta 0.10`):** Replaces Quest INT8 (`2*D + 8` B/block) with an in-register warp-shuffle Randomized Walsh-Hadamard Transform + symmetric INT4 centroid + FP32 scale + FP16 `(r_rope, r_nope)` Euclidean radii (`D/2 + 8` B/block: `136 B/blk` @ `D=256`, `72 B/blk` @ `D=128`), cutting GPU index VRAM **`3.82x`** (`162.5 MiB -> 42.5 MiB` on `Qwen3.6-35B-A3B` 256K, total VRAM **`~85 MiB`**!) while preserving needle recall on `multikey_3` and `cwe`. `rope_dim` is auto-populated from `hparams.n_rot(il)`.
- **CUDA-Graph-Safe Decode (`use_uva_ == true`):** Single-token decode (`DECODE_APPEND` + `DECODE_LOOKAHEAD`) uses fixed-topology dynamic kernels reading device-side `d_seq_len` / `d_step` scalars and forks/joins `bg_stream_` cleanly inside every captured CUDA graph chunk (including `GGML_CUDA_GRAPH_CHUNK_SIZE=512`), enabling zero-invalidation CUDA graph replay across arbitrary block boundaries! Non-UVA fallback (`OASISKV_DISABLE_UVA=1`) and chunked prefill stay eager automatically.
- **Chunked Prefill Sparse Warmup:** During streaming chunked prefill (`append_prefill_chunk*`), blocks that age out of the local ring between chunks remain quantized in pinned host INT8 RAM and indexed in the GPU index, and prefill commit primes up to `min(64, sparse_blocks)` sparse slots via lookahead before decode begins.
- **Inline Indexed-Bias Prefill (1M Context on 24 GB GPUs, `OASISKV_INLINE_BIAS`):** For indexed relative-bias models (such as `Inkling-2-Mini`) running causal single-sequence prefill on CUDA/ROCm, BasinKV computes both the causal mask and the clamped relative-distance bucket (`min(q_pos - key, n_relative_extent)`) directly inside the `flash_attn_tile` kernel (`ggml_flash_attn_ext_set_inline_bias`). This defaults **ON** and eliminates the two `[total_kv_len, n_tokens]` prefill transients (`mask` FP16 + `rel_pos` I32, ~6.3 GB at 1M / `-ub 1024`), preventing compute-buffer growth across chunks while keeping bit-exact greedy parity (`max_abs_diff = 0.0` vs materialized I32). Set `OASISKV_INLINE_BIAS=0` to force the materialized I32 path for A/B testing; unsupported backends (Metal, CPU, Vulkan, RPC) or non-eligible launches fall back automatically before graph expansion.

---

## 3. Consumer GPU Memory & PCIe Budgets

All figures use `B = 16`, `W = 128` blocks (`2,048` hot tokens: `4` sink + `112` sparse + `12` local), **FP16 hot slab**, **INT8 Shrunk-Box Quest index** (`quest_alpha = 0.25` for `D = 256` partial-RoPE hybrids, `1.0` for `D = 128`), **INT8 pinned host KV** with FP32 per-token scales, and `C = 4` max admissions/head/step.

### `Qwen3.6-35B-A3B` (`Q4_K_M` ~20.5 GB weights | 30 GDN + 10 Full Attn | `H_q=16, H_kv=2, D=256`)

| Context | Unmodified FP16 KV (10 Full L) | BasinKV Hot Slab | BasinKV INT8 Index | BasinKV Total VRAM | VRAM Compression | Pinned Host RAM (INT8) | Max PCIe/Token (`C=4`) | Fits RTX 4090 (24 GB)? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **256K** | 5.00 GiB | 40.0 MiB | 162.5 MiB | **~205 MiB** | **25.0x** | 2.54 GiB | 0.65 MiB (~0.03 ms Gen4) | **Yes** (Unmodified OOMs!) |
| **512K** | 10.00 GiB | 40.0 MiB | 325.0 MiB | **~369 MiB** | **27.8x** | 5.08 GiB | 0.65 MiB (~0.03 ms Gen4) | **Yes** |
| **1M** | 20.00 GiB | 40.0 MiB | 650.0 MiB | **~697 MiB** | **29.4x** | 10.16 GiB | 0.65 MiB (~0.03 ms Gen4) | **Yes!** (~2.5 GB headroom) |

### `Qwen3.8-27B` (`Q4_K_M` ~16.5 GB / `Q8_0` ~28.6 GB | 48 GDN + 16 Full Attn | `H_q=24, H_kv=4, D=256`)

| Context | Unmodified FP16 KV (16 Full L) | BasinKV Hot Slab | BasinKV INT8 Index | BasinKV Total VRAM | VRAM Compression | Pinned Host RAM (INT8) | Max PCIe/Token (`C=4`) | Consumer GPU Fit |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **128K** | 8.00 GiB | 128.0 MiB | 260.0 MiB | **~392 MiB** | **20.9x** | 4.06 GiB | 2.03 MiB (~0.09 ms Gen4) | **RTX 4090 24 GB (`Q4_K_M`, ~7 GB free)** |
| **256K** | 16.00 GiB | 128.0 MiB | 520.0 MiB | **~654 MiB** | **25.1x** | 8.13 GiB | 2.03 MiB (~0.09 ms Gen4) | **RTX 4090 (`Q4_K_M`) / RTX 5090 (`Q8_0`)** |

### `Qwen3-8B` (36 Full Attn | `H_q=32, H_kv=8, D=128`, `quest_alpha=1.0`)

| Context | Unmodified FP16 KV | BasinKV Total VRAM (`W=128`) | VRAM Compression | Pinned Host RAM (INT8) |
|---|---:|---:|---:|---:|
| **128K** | 18.00 GiB | **~890 MiB** (288 MiB hot + 594 MiB idx) | **20.7x** | 9.28 GiB |
| **256K** | 36.00 GiB | **~1.46 GiB** (288 MiB hot + 1.16 GiB idx) | **24.7x** | 18.56 GiB |

---

## 4. Files

- [oasiskv_ggml.h](./oasiskv_ggml.h): Zero-dependency C++17 header (`OasisGgmlConfig`, `OasisGgmlLayerState`, `OasisGgmlHotKvView`, `OasisGgmlPool`, `OasisGgmlMultiSlotPool`, including native `*_f32` llama.cpp entry points). Safe to `#include` in plain `.cpp` files without CUDA headers in the include path.
- [oasiskv_gpu_compat.cuh](./oasiskv_gpu_compat.cuh): CUDA / AMD ROCm-HIP portability layer: vendor headers, the `oasis_bf16` type, `#ifndef`-guarded runtime API maps that agree with `ggml-cuda/vendors/hip.h`, and 32-lane logical-warp helpers (`oasis_shfl_*_32`, `oasis_shfl_xor_width`, `oasis_ballot_32`) that are bit-exact on NVIDIA and correct on wave32 RDNA and wave64 CDNA.
- [oasiskv_ggml_cuda.cu](./oasiskv_ggml_cuda.cu): Complete CUDA / HIP implementation (one source for both vendors):
  - Bank-conflict-free Shrunk-Box Quest scorer (`D in {128, 256}` fast path + general multi-chunk fallback, supporting `F16`, `BF16`, and `F32` queries).
  - 1-launch fused **IEEE-754 Radix Top-K (`+Inf` supported, `NaN`/`-Inf` masked) + Parallel Bitonic Sort + Shared-Memory-Staged Delta Select & Capped LRS Eviction + In-Place Bijection Rebind** (zero PyTorch, zero Thrust, zero CUB, zero cuBLAS).
  - Coalesced zero-copy UVA pinned host INT8 -> GPU F16/BF16 gather supporting both `GGML_HND` and `GGML_NHD`.
  - 1-launch block-boundary INT8 flush + local ring rotation + tail zero + strict outward-rounded INT8 Quest index seal (`__fdiv_rn` + `__fmul_rn` 1-ULP guard) + rebind.
  - Streaming chunked prefill (`append_prefill_chunk` / `append_prefill_chunk_f32`), GQA FP16 attention mask builder (`[W*B, mask_n_q_pad, H_q, 1]`), and multi-GPU RAII `ScopedCudaDevice` affinity guard.
- [llamacpp_wiring.patch](./llamacpp_wiring.patch): Clean upstream `llama.cpp` integration patch pinned to commit `15dd330d5529f7fbb158f2b0a9e93cec5fbcf548`.
- [apply_llamacpp_wiring.py](./apply_llamacpp_wiring.py): Reproducible installer script that verifies the pinned commit, applies `llamacpp_wiring.patch`, and copies `oasiskv_gpu_compat.cuh` + `oasiskv_ggml.h` + `oasiskv_ggml_cuda.cu` into `ggml/src/ggml-cuda/` (the `ggml-hip` backend compiles the same directory, so this also covers ROCm).
- [test_oasiskv_ggml.cu](./test_oasiskv_ggml.cu): Standalone verification suite (20 tests): CPU FP64 golden Quest parity (incl. `G=12` multi-chunk and `F32` queries), exact zero-slack outward-rounding checks, 64-step decode bijection and UVA INT8 gather parity across HND/NHD and F16/BF16/F32, GQA padded mask check, non-pow2 `K=112` and `K=300` tie/`NaN`/`+Inf`/`-Inf` Top-K parity, degenerate configs, non-UVA and async double-buffered fallbacks, tail truncation, `SphereIndex`, CUDA graph decode, `WHT-INT4` host KV, `OKVS1` export/import, 2-group head-aware ring, `D = 512` + relative position, Shared-KV layers, parallel multi-slot pool (lazy alloc, 4-slot parity, non-contiguous gather, reset/truncate isolation, `copy_slot`, per-slot `OKVS1`, Shared-KV + multi-slot), speculative/MTP verify assembly, Prefill Pack A (geometric scratch/mask growth, 128-bit `vec16` INT8 UVA materialization parity across F16/BF16 and `D=128/256`, and interleaved decode scratch preservation), API v10 MTP CUDA-graphed verify + zero-sync async 1-block rollback (F16/BF16, INT8/WHT-INT4, Shared-KV, `rel_pos`, 2-group unequal windows, multi-stream & `cudaStreamPerThread` joins, and underestimated-hint fallback), and Test 20 (API v11 Native QSA-Guided BasinKV: direct-map & CLOCK-eviction prefill, CUDA-graphed CLOCK decode & MTP verify, async fast & large sync rollback, stale-ring exclusion, deterministic zero-score tie-breaking, INT8/WHT-INT4, and multi-slot `copy_slot`), plus `Qwen3.6-35B-A3B` 256K, `Qwen3-8B` 128K, and `Qwen3.8-27B` 128K microbenchmarks.
- [CMakeLists.txt](./CMakeLists.txt) & [Makefile](./Makefile): Standalone build recipes.

---

## 5. End-to-End Upstream `llama.cpp` Build & Run (`llama-cli` / `llama-bench`)

- **Pinned Upstream Commit:** `15dd330d5529f7fbb158f2b0a9e93cec5fbcf548`
- **Upstream `ggml-cuda` FlashAttention Support:** Upstream `ggml_flash_attn_ext` natively supports per-head `KQ_mask` (`mask->ne[2] == H_q`) for decode (`BEST_FATTN_KERNEL_VEC` using `mask + s32*(head % ne32)`) and non-indexed prefill (`fattn-mma-f16` / `fattn-tile` with `ncols2 = 1`). For indexed relative-bias prefill (`ggml_flash_attn_ext_set_inline_bias`), `llamacpp_wiring.patch` adds an inline causal-mask + clamped-distance path inside `fattn-common.cuh` / `fattn-tile.cuh` (dispatched via `BEST_FATTN_KERNEL_TILE` in `fattn.cu`) with automatic fallback to materialized `I32` indices on backends that do not support inline bias.
- **Default-OFF Safety & CUDA Graphs:** BasinKV is gated behind `--oasiskv` (default OFF so stock `llama.cpp` is untouched). When active with UVA (`use_uva_ == true`), single-token decode is 100% CUDA-graph-capturable (zero graph invalidations across block boundaries); prefill and non-UVA fallback automatically run eagerly.
- **Hybrid GDN Checkpoints (`PARTIAL_ONLY`):** `llama_kv_cache::state_write` / `state_read_sinfo` honor upstream `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` before rejecting full KV serialization, so `llama-server` hybrid GDN recurrent checkpoints work natively alongside BasinKV.
- **Supported Architectures:** Pure Transformers (`llama_kv_cache`, e.g., `Qwen3-8B`, Llama, Mistral), Hybrid GDN/Mamba + FullAttn models (`llama_memory_hybrid`, e.g., `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, where Gated DeltaNet / SSM layers stay untouched in `mem_recr`), Indexed Sparse-Attention QSA hybrids (`llama_memory_hybrid_idx`, e.g., `Qwen4-35B-A3B` / `LLM_ARCH_QWEN4EXP` on CUDA/ROCm-HIP via API v12 and Apple Silicon Metal via API v11), SWA hybrids (`llama_kv_cache_iswa`: Gemma 2/3/4, gpt-oss), Shared-KV models (Gemma 4 E4B/E2B), and Inkling 2 Mini (`llama_memory_hybrid_iswa_rel`). Per-model status: [`../../docs/SUPPORTED_MODELS.md`](../../docs/SUPPORTED_MODELS.md).

### 5.1 Clone, Patch, and Build `llama.cpp` with CUDA

```bash
# 1) Clone upstream llama.cpp (or checkout pinned commit 15dd330d5529f7fbb158f2b0a9e93cec5fbcf548)
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout 15dd330d5529f7fbb158f2b0a9e93cec5fbcf548

# 2) Apply BasinKV wiring patch and copy CUDA core into ggml/src/ggml-cuda/
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp

# 3) Build with CUDA (set CMAKE_CUDA_ARCHITECTURES: 80=A100, 86=RTX 30xx, 89=RTX 4090/L4, 90=H100, 120=RTX 5090)
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;86;89" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-server llama-cli llama-bench -j

# (Alternative) AMD ROCm/HIP build (ROCm >= 6.3). GPU_TARGETS: gfx942=MI300X, gfx90a=MI250X (wave64);
# gfx1100=RX 7900 XTX, gfx1151=Strix Halo, gfx1201=RX 9070 (wave32). Logs show the device as ROCm0.
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-hip \
    -DGGML_HIP=ON \
    -DGPU_TARGETS=gfx942 \
    -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-hip --target llama-server llama-cli llama-bench -j

# (Optional) CPU-only build check (verifies zero host-side coupling to CUDA)
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cpu -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cpu --target llama-server llama-cli llama-bench -j
```

### 5.2 CLI Flags & Requirements

| Flag | Default | Description |
|---|---|---|
| `--oasiskv` / `--no-oasiskv` | OFF | Enable BasinKV sparse GPU hot-slab + pinned host KV offload for full-attention layers (`llama-bench`: `--oasiskv 0\|1`). |
| `--oasiskv-index {quest,sphere}` | `quest` | GPU block index: `quest` (INT8 Shrunk-Box, recommended quality default) or `sphere` (fused INT4 WHT `SphereIndex`, `3.82x` smaller index VRAM). |
| `--oasiskv-beta F` | `0.10` | `SphereIndex` Euclidean `(r_rope, r_nope)` radius weight `beta >= 0` (`rope_dim` auto-populated from model `n_rot`). |
| `--oasiskv-kv-quant {int8,wht_int4}` | `int8` | Pinned host KV & `OKVS1` snapshot quantization (`int8` quality default; `wht_int4` cuts host/disk KV another `1.97x` / `1.94x` at `D=256/128`). |
| `--oasiskv-resident N` (alias `--oasiskv-window`) | `2048` | Fixed GPU hot-slab token capacity `W * B` per full-attention layer (multiple of `256`, or `0` for auto-sizing; use `4096` for pure full-attention models like `Qwen3-8B`). |
| `--oasiskv-cap N` | `4` | Maximum blocks admitted per KV head per decode step (`C`; recommended `8`). |
| `--oasiskv-alpha F` | auto (`-1`) | Shrunk-Box Quest alpha in `[0, 1]`; negative means auto (`0.25` for `D >= 256`, `1.0` for `D < 256`). |
| `--oasiskv-cache-mode {off,ram,nvme,mixed}` | `off` | `llama-server` only: built-in `OKVS1` tiered prompt cache mode. |
| `--oasiskv-cache-dir PATH` | none | `llama-server` only: directory for 4 KB-aligned `OKVS1` NVMe cache files (required for `nvme` / `mixed`). |
| `--oasiskv-cache-ram-mb N` | `4096` | `llama-server` only: RAM LRU prompt cache budget in MiB (`ram` / `mixed`). |
| `--oasiskv-cache-nvme-mb N` | `65536` | `llama-server` only: NVMe prompt cache budget in MiB (`nvme` / `mixed`). |

Every flag also reads an environment variable (`LLAMA_ARG_OASISKV`, `LLAMA_ARG_OASISKV_RESIDENT`, `LLAMA_ARG_OASISKV_CACHE_MODE`, and so on). `llama-bench` accepts comma-separated sweeps for `--oasiskv`, `--oasiskv-resident`, `--oasiskv-cap`, `--oasiskv-alpha`, `--oasiskv-index`, `--oasiskv-kv-quant`, and `--oasiskv-beta` (no cache flags).

**Operational Requirements & Behavior:**
- **Parallel slots (`-np 1..256` / `n_seq_max >= 1`):** `--oasiskv` supports both single-sequence (`-np 1`, full decode CUDA graphs with zero invalidations) and parallel slots (`-np 2..256`, both default unified `-kvu` and `--no-kv-unified`) across dense, ISWA (Gemma 2/3/4, gpt-oss), Shared-KV (Gemma 4 E4B/E2B), Hybrid (Qwen3.5/3.6/3.8, Granite-4, Nemotron), and Hybrid-ISWA+RelBias (Inkling 2 Mini) caches. Active decode slots batch on `ne[3]` inside unmodified `ggml_flash_attn_ext` (zero-copy view for contiguous slot ranges; shared 1-layer gather scratch for non-contiguous active slots). Per-slot host KV slabs and GPU block indexes allocate lazily on first use; GPU hot slabs scale linearly with `-np`. Coupled multi-sequence tokens (a single token tagged with `n_seq_id > 1`) are rejected; use `seq_cp` (prefix copy from `p0 = 0`) or `--oasiskv-cache-mode` to share prefixes across slots.
- **KV cache type:** the hot slab requires matching F16 or BF16 K/V cache types (`-ctk f16 -ctv f16`, the default, or `bf16`).
- **KV rollback (`seq_rm`):** per-slot suffix truncation (`seq_rm(seq, p0, -1)`, which preserves already-retrieved sparse blocks in `[sink, ring_start)` so `llama-server` exact-hit prefix reuse stays accurate on Token 0) and full slot clears are supported. Prefix removal and mid-sequence holes (for example context shift) log a warning and return `false` without mutating any cache.
- **Exact Chunked Prefill via Geometrically-Grown 1-Layer Scratch (API v9):** During prompt prefill (`n_tokens > 1`), BasinKV lazily allocates a **single reusable 1-layer GPU scratch K/V pair and external FP16 causal mask** shared across all layers and slots, growing geometrically (`2x`, floor `4096` tokens / `4 MiB` mask with exact-size OOM fallback) to eliminate per-chunk reallocations and `ggml_backend_sched` stalls. Each chunk reconstructs the full prefix `[0 .. start_pos)` from pinned host UVA using 128-bit `uint4` coalesced INT8 loads (plus any unsealed open-tail tokens), runs unmodified `ggml_flash_attn_ext` with a shared `ne[2] = 1` causal FP16 mask (enabling `use_gqa_opt` MMA FlashAttention), commits the chunk to host KV + GPU index, and defers lookahead priming (`min(64, sparse_blocks)` sparse slots) until the final prefill chunk.
  - **Live A100-80GB prefill verification (`15dd330`, `Qwen3.6-35B-A3B-UD-Q4_K_M`, exact dense prefill):** at `-ub 2048`, **6,534.0 vs 6,637.3 tok/s** dense at 16K (**98.4%**), **6,086.3 vs 6,241.3** at 32K (**97.5%**), and **5,212.8 vs 5,440.3** at 64K (**95.8%**) with zero scheduler reallocs; at `-ub 512`, **95.9% / 93.6% / 90.1%** of dense at 16K / 32K / 64K.
- **MTP & Speculative Decoding (`--spec-type draft-mtp`, `draft-simple`, `draft-eagle3`, `draft-dflash`, `ngram-*`, API v10):** Target contexts running `--oasiskv` support full Multi-Token Prediction (`--spec-type draft-mtp --spec-draft-n-max 3` on Qwen3.5/3.6/3.8 and Nemotron-H) and speculative decoding across `-np 1..256` on both CUDA/ROCm-HIP and Apple Silicon Metal. Draft / MTP contexts automatically keep compact dense KV (`oasiskv = false`), while target verification uses a shared 1-layer sparse verify scratch (`~4.7 MiB` per active slot at `W=2048, K<=32`) that concatenates the hot slab with the `K` candidate tokens inside unmodified `ggml_flash_attn_ext` (`[D, K, H_q, B_seq]`), reuses fixed-`(B_seq, K)` verify graphs with full CUDA Graph capture/replay for single-slot UVA pools (`-np 1`), commits all `K` tokens with one mask refresh and one lookahead driven by guaranteed-accepted `q[0]`, and rolls back rejected suffixes (`<= 1` block) asynchronously on `bg_stream_` via GPU event handshakes (`pool_truncate_slot_fast`, zero host sync and zero full-slab wipes while preserving 100% of sparse slots) alongside `mem_recr` (`n_rs_seq` / `rs_replay`). Only `Gemma4Assistant` (which directly aliases raw target KV buffers via `ctx_other`) is rejected when `--oasiskv` is enabled on the target.
  - **Live A100-SXM4-80GB verification (`15dd330`, API v10, `-c 65536 -b 2048 -ub 2048 -np 1`):**
    - `Qwen3.6-35B-A3B-UD-Q4_K_M` (16K passkey + 256-tok gen): `SphereIndex + WHT-INT4` (`W=2048`) jumped **`127.5 -> 191.2 tok/s`** (**`+50.0%`**, `84.7%` acceptance, passkey recalled) and `Quest + INT8` jumped **`130.1 -> 194.0 tok/s`** (**`+49.1%`**, `88.9%` acceptance, passkey recalled), vs stock dense `129.1 -> 136.3 tok/s`.
    - `Qwen3.6-35B-A3B-UD-Q4_K_M` (27K coding audit + 512-tok gen): `SphereIndex + WHT-INT4` jumped **`132.3 -> 209.1 tok/s`** (**`+58.0%`**, `95.0%` acceptance, exceeding stock dense `115.9 -> 206.3 tok/s`) and `Quest + INT8` jumped **`131.0 -> 205.4 tok/s`** (**`+56.8%`**, `94.5%` acceptance).
    - Confirmed `238` CUDA graph replays across a 256-token MTP run (`GGML_CUDA_GRAPH_DEBUG=1 --verbose`, zero verify graph rejections), `-np 2` concurrent MTP (`2/2` passkeys recalled, `84.0 + 128.6 tok/s`), `Gemma-4-E4B` Shared-KV + ISWA (`278.5 tok/s`, `61.3%` `ngram-simple` acceptance), and `Inkling-2-Mini` `rel_pos` (`92.5 tok/s`, `66.4%` `ngram-simple` acceptance).
- **Native QSA-Guided BasinKV (`Qwen4-35B-A3B` / `LLM_ARCH_QWEN4EXP`, API v12 CUDA & ROCm-HIP, API v11 Apple Metal):** For models with native learned Query-Sparse Attention (`llama_memory_hybrid_idx`, e.g. `Qwen4-35B-A3B` with 30 GDN + 10 QSA layers, k-pool ratio `r = 4`, top-`2048` selected tokens), BasinKV preserves the model's exact trained QSA indexer (reusing `qwen4exp`'s own `index_k_norm` and IMRoPE/M-RoPE projection) while offloading cold K/V blocks to pinned host RAM (`INT8` or `WHT-INT4` via zero-copy UVA) behind a fixed GPU **CLOCK** working set (`OasisQsaMultiSlotPool` / `OasisMetalQsaMultiSlotPool`, `W = 4096` tokens / `1024` pools per layer by default, configurable via `--oasiskv-resident`, plus a 64-token recent ring and GPU FP16 pool-key index). Single-token decode and MTP verify (`--spec-type draft-mtp`) run inside captured CUDA/HIP graphs (`K=1` decode and `K=4` verify reuse graphs with zero same-size reallocs) using unmodified `ggml_flash_attn_ext`, with deterministic 512-thread 2-sweep CLOCK allocation, warp-aggregated radix Top-K, async fast rollback (`<= 1` pool), monotonic stale-ring exclusion (`d_ring_lo`), portable CRC32-protected `OKQ1` v1 prompt-cache snapshots (`--oasiskv-cache-mode ram|nvme|mixed` & `/slots/0?action=save|restore`, byte-identical across CUDA/HIP and Metal), and multimodal (`mtmd`) embedding batch support (`batch.embd != nullptr`). API v12 accelerates prompt prefill via chunk-wide batched scoring with Future-Aware Belady victim selection, compact `kv_rows` FlashAttention gather (`OASISKV_QSA_KV_ROWS=0` escape hatch), 128-bit `uint4` flat-item UVA miss fills, FP16 Tensor Core WMMA scoring (`sm_70+`) + CDNA MFMA (`gfx90a`/`gfx942`) + RDNA conflict-free `half2` scoring, CDNA `D=256` sparse FA (`GGML_HIP_NO_SPARSE_FA_D256=1` escape hatch), and lazy prefill-scratch release before decode. **Recommendation:** use the default **`--oasiskv-kv-quant int8`** on Qwen4 for coding and agentic workloads (`15/18` vs `6/18` for `wht_int4` at identical GPU VRAM; `attn_k_norm` normalizes `K` while unnormalized `V` has `6.1x` outlier vectors, giving `INT8` `8.9x` lower attention L2 error).
  - **Live NVIDIA A100-SXM4-80GB & L4 24 GB paired verification (`15dd330`, API v12, `Qwen4-35B-A3B-UD-Q4_K_M`):**
    - **A100 128K / 256K paired (`-c 262144 -b 2048 -ub 2048`):** at 128K (`130K` tok), `4,022.7` pp (`96.3%` of stock `4,176.0`) / `79.58` tg (`99.9%` of stock `79.67`) in `23,487 MiB`; at 256K (`258K` tok), **`3,631.9` pp (`83.4%` of stock `4,356.8`, `6.7x` vs v1)** / **`77.10` tg (`+14.7%` faster than stock `67.23`)** in **`23,505 MiB` (`22.95 GiB`, `-7.18 GiB` vs stock `30,855 MiB`)** (or `22,905 MiB` / `22.37 GiB` at `-ub 512`, `76.60` tg).
    - **A100 256K RULER & 18-turn coding:** **`6/6` (`100%`)** paired v12 256K RULER (`3,233-3,308` pp, `75.9-78.7` tg, plus `12/12` full v11.2 parity); **18-turn hidden-`pytest` coding (16K/32K, `enable_thinking=True`):** **`INT8` `15/18` (`83.3%`, 4/6 exact, 0 stale)** vs Stock `12/18` (`66.7%`) and `WHT-INT4` (`6/18`, `33.3%`).
    - **A100 paired MTP (`code_27k` & `code_54k`, `draft-mtp -n 3`, `-b 2048 -ub 2048`):** `INT8` `87.28 -> 89.69 tok/s` (`26,829 MiB`) at 27K and **`87.29 -> 93.78 tok/s`** (`26,875 MiB`, `-7.2 GiB` vs stock `91.38 tok/s` / `34,263 MiB`) at 54K.
    - **L4 24 GB single-container paired (`22,611 MiB` ECC-usable, `--n-cpu-moe 1`, `-c 262144 -b 2048 -ub 512`):** Stock QSA fits 16K (`46.05` tg) and hits **CUDA OOM at 32K**; BasinKV `INT8` holds **`22,304-22,326 MiB` (`21.80 GiB`)** flat 1K-256K with **`1,433.0 tok/s`** 256K prefill, **`43.56 tok/s`** steady 256K decode, `6/6` exact needles, and `2/2` exact 256K RULER (`niah_multikey_3` @ `42.73` tg, 2-hop `qa_2` @ `24.87` tg).
  - **Live Real AMD Instinct MI300X paired verification (`gfx942`, ROCm 7.15, `-DGGML_HIP=ON`, `-c 262144 -b 2048 -ub 2048`, API v12):**
    - **`INT8`:** `107.25` (32K, `+6.5%`) / `98.61` (128K, `+10.3%`) / **`89.76 tok/s` (256K, `+14.7%` faster than stock `78.27`)**, **`5,166.6 tok/s`** 256K MFMA+sparse-FA prefill (`70.0%` of stock `7,377.6`), **`25,088 MiB` (`24.50 GiB`, `-7.0 GiB` vs stock `32,226 MiB`)**, exact recall at all depths.
    - **`WHT-INT4`:** `107.60` (32K) / `99.40` (128K) / **`90.25 tok/s` (256K, `+15.3%` faster than stock)**, `5,277.8` pp, exact recall at all depths.
    - **ROCm paired MTP (`draft-mtp -n 3`, `INT8`, 64K):** **`104.67 -> 108.18 tok/s`** (`28,227 MiB`, `-8.8 GiB` vs stock `94.36 -> 107.33 tok/s` / `37,263 MiB`).
    - **Live `OKQ1` v1 Prompt Cache (same-prompt paired 16K, 5/5 exact):** RAM warm hit **`24.5x` faster TTFT** (`2,795.5 -> 114.0 ms`), explicit `/slots` NVMe restore **`4.9x` wall TTFT** (`570.3 ms` incl. `515.0 ms` disk load for `461.4 MiB`), automatic NVMe spill reload **`4.0x` wall TTFT** (`684.9 ms` incl. `583.0 ms` disk load), and cross-restart fresh server restore **`2.1x` wall TTFT** (`1,318.3 ms` incl. `449.6 ms` disk load).
- **Prompt Caching, Multimodal (`mtmd`) & Unsupported Modes:** Use `--oasiskv-cache-mode ram|nvme|mixed` in `llama-server` for persistent `OKVS1` (standard/Shared-KV) and `OKQ1` (QSA) prompt caching across single or parallel slots (including hybrid recurrent state via `PARTIAL_ONLY`). Standard files are `OKVS1` v2 (or v3 with Shared-KV map); QSA files are `OKQ1` v1 (80-byte CRC32 header, portable CUDA/HIP <-> Metal); whole-context unified multi-slot snapshots use `OKV2`; older v1 `OKVS1` files are rejected. Multimodal embedding batches (`batch.embd != nullptr`) are supported for M-RoPE/IMRoPE (Qwen4-VL) and non-causal vision chunks (Gemma 3/4). On-device KV snapshots, MLA, DSA, recurrent-only models, and `Gemma4Assistant` shared-buffer draft contexts are rejected cleanly when `--oasiskv` is active rather than silently falling back to dense KV.

### 5.3 Example Commands (`llama-server`, `llama-cli` & `llama-bench`)

```bash
# Recommended quality default: Hybrid GDN + FullAttn (Qwen3.6-35B-A3B / Qwen3.8-27B) at 256K
/tmp/llama.cpp/build-cuda/bin/llama-server \
    -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -c 262144 -b 1024 -ub 1024 -fa on -np 1 \
    --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
    --oasiskv-index quest --oasiskv-alpha 0.25 --oasiskv-kv-quant int8

# With native MTP speculative decoding on an MTP-enabled GGUF (e.g. unsloth/Qwen3.6-35B-A3B-MTP-GGUF):
/tmp/llama.cpp/build-cuda/bin/llama-server \
    -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -c 262144 -b 1024 -ub 1024 -fa on -np 1 \
    --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
    --oasiskv-index quest --oasiskv-alpha 0.25 --oasiskv-kv-quant int8 \
    --spec-type draft-mtp --spec-draft-n-max 3

# Native QSA hybrid (Qwen4-35B-A3B, shard 1 of 2-shard UD-Q4_K_M GGUF) at 256K (~22.95 GiB peak A100; add --n-cpu-moe 1 on ECC 24 GB L4)
/tmp/llama.cpp/build-cuda/bin/llama-server \
    -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 99 -c 262144 -b 2048 -ub 2048 -fa on -np 1 \
    --oasiskv --oasiskv-kv-quant int8 \
    --oasiskv-cache-mode mixed --oasiskv-cache-dir /tmp/basinkv_cache --oasiskv-cache-ram-mb 8192 \
    --spec-type draft-mtp --spec-draft-n-max 3

# Parallel slots (-np 4, default unified -kvu + RAM prompt cache) on Gemma 4 E4B (24 GB GPU):
/tmp/llama.cpp/build-cuda/bin/llama-server \
    -m gemma-4-E4B-it-Q4_K_M.gguf -ngl 99 -c 131072 -fa on -np 4 \
    --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
    --oasiskv-index quest --oasiskv-kv-quant int8 \
    --oasiskv-cache-mode ram

# High-compression tier (tight 24 GB VRAM / host RAM, e.g. NVIDIA L4 / RTX 4090 @ 256K):
/tmp/llama.cpp/build-cuda/bin/llama-server \
    -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -c 262144 -b 1024 -ub 1024 -fa on -np 1 \
    --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
    --oasiskv-index sphere --oasiskv-beta 0.10 --oasiskv-kv-quant wht_int4

# Pure Transformer (Qwen3-8B) at 128K context (use W=4096 for deep pure-attention models)
/tmp/llama.cpp/build-cuda/bin/llama-cli \
    -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -c 131072 -fa on -np 1 \
    --oasiskv --oasiskv-resident 4096 --oasiskv-cap 8 \
    --oasiskv-index quest --oasiskv-kv-quant int8 \
    -p "Summarize the key findings in the document:" -n 256

# Throughput benchmark at 64K depth (compare stock vs BasinKV)
/tmp/llama.cpp/build-cuda/bin/llama-bench \
    -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -fa 1 \
    -p 0 -n 128 -d 65536 --oasiskv 0,1 --oasiskv-resident 4096 --oasiskv-cap 8
```

---

## 6. Standalone Core Build & Test Commands

### Direct `nvcc` (Makefile)
```bash
cd integrations/llamacpp

# A100 (sm_80)
make ARCH=sm_80 test

# RTX 4090 / L4 (sm_89)
make ARCH=sm_89 test

# RTX 5090 (sm_120, CUDA 12.8+)
make ARCH=sm_120 test

# One-liner without make:
nvcc -O3 -std=c++17 -arch=sm_80 -Xcompiler="-Wall -Wextra" \
    oasiskv_ggml_cuda.cu test_oasiskv_ggml.cu -o test_oasiskv_ggml && ./test_oasiskv_ggml
```

### Direct `hipcc` (Makefile, AMD ROCm)
```bash
cd integrations/llamacpp
make hip-test                      # MI300X (gfx942, wave64)
make hip-test HIP_ARCH=gfx1100     # RX 7900 XTX (wave32)
```
Run the suite on **both** a wave64 (CDNA) and a wave32 (RDNA) GPU: the Top-K ballot path only differs on wave64.

### CMake
```bash
cd integrations/llamacpp
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
ctest --test-dir build --output-on-failure

# ROCm/HIP (CMAKE_HIP_ARCHITECTURES defaults to "gfx942;gfx1100")
cmake -B build-hip -DOASISKV_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure
```

### AMD ROCm/HIP status
**Live-verified on real AMD Instinct MI300X (`gfx942`, 192 GB HBM3, ROCm 7.15) & compile-verified on ROCm 6.4.1 (`gfx942`, `gfx1100`, `gfx90a`, `gfx1151`, `gfx1201`):**
- Standalone `hipcc` **Tests 1-20** (including Test 20 Part A MFMA parity, Part E `OKQ1`, and Part F `kv_rows` + Belady) pass **100%** on real MI300X (`9.98 s` under default zero-copy UVA; non-UVA also verified), with 0 register spills across all QSA kernels on `gfx942` and `gfx1100`.
- Live same-prompt paired `llama-server -DGGML_HIP=ON -DGPU_TARGETS=gfx942` on `Qwen4-35B-A3B-UD-Q4_K_M` (`-c 262144 -b 2048 -ub 2048`, API v12): BasinKV `INT8` hits **`89.76 tok/s` (`+14.7%` faster than stock `78.27`)** and `WHT-INT4` hits **`90.25 tok/s` (`+15.3%` faster than stock)** at **`5,166.6` / `5,277.8 tok/s`** 256K MFMA+sparse-FA prefill while saving `7.0 GiB` VRAM (`25,088` vs `32,226 MiB`); 64K MTP hits **`108.18 tok/s`** (`-8.8 GiB` vs stock `107.33`); and live paired 16K `OKQ1` prompt caching hits **`24.5x` RAM** (`114.0 ms`), **`4.0x-4.9x` NVMe wall TTFT** (including `515-583 ms` disk I/O), and `2.1x` cross-restart fresh server reload (5/5 exact).
- Build note for CMake >= 3.28: pass `HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` (CMake rejects `/opt/rocm/bin/hipcc` as `CMAKE_HIP_COMPILER`). `llama.cpp` discovers all GPU backends via `ggml_backend_oasiskv_get_api` (API v12 on CUDA/ROCm-HIP, API v11 on Metal).

### Apple Silicon Metal (`metal/` and `ggml-metal` API v11)
[`metal/`](metal/README.md) holds the self-contained Apple Silicon Metal core (`oasiskv_metal.metal` with **48 MSL 2.4 `-fno-fast-math` kernels** — 21 standard + sparse MTP verify + 27 native QSA kernels — max `24,576 B` <= `32 KiB` threadgroup memory, `oasiskv_ggml_metal.h` / `.mm` supporting both ARC and MRC, `OasisMetalPool`, `OasisMetalMultiSlotPool`, `OasisMetalQsaMultiSlotPool`, `OKVS1` v2/v3, `OKQ1` v1, and a Linux CPU emulator). `apply_llamacpp_wiring.py` copies the core into `ggml/src/ggml-metal/`, and `llamacpp_wiring.patch` adds the API v11 bridge (`ggml-metal/oasiskv.{h,mm}`, exported as `ggml_backend_oasiskv_get_api` with `GGML_OASISKV_CAP_QSA`). On Metal, OasisKV requires unified memory and F16 KV (`-ctk f16 -ctv f16`); models using indexed relative-position bias are rejected at init because `ggml-metal` FlashAttention has no indexed-bias path. Graphs with OasisKV ops encode sequentially into one retained command buffer and wait for completion so GPU failures propagate cleanly to `llama_context::decode`. The shader source is embedded into `libggml-metal` for zero-config runtime compilation, and CMake also compiles `bin/oasiskv_metal.metallib` with `-fno-fast-math` when `xcrun metal` is available.

Build on macOS Apple Silicon:
```bash
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-metal \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-metal --target llama-server llama-cli llama-bench -j
```

**Live Apple Silicon Metal status (`macOS 26.3.1`):** standalone core passes **Tests 1-17 + 128K bench (`6,204 checks, 0 failures`)** under both ARC (`make test`) and MRC (`make test-mrc`); `cmake -DGGML_METAL=ON` builds `llama-cli`, `llama-server`, and `llama-bench` with **0 OasisKV/ggml-metal warnings**; live `Qwen2.5-0.5B-Instruct Q4_K_M` passed short greedy parity, long passkey eviction+gather recall (`Quest+INT8`), and `llama-server --oasiskv -np 4 --oasiskv-cache-mode ram` (4/4 concurrent passkeys + shared-prefix reuse/rollback). (Note: bare-metal Apple7+ M1/M2/M3/M4/M5 hardware is required for on-GPU Metal FlashAttention `has_simdgroup_mm`; virtual Apple5 Metal falls back FlashAttention to CPU while running all OasisKV kernels on the Metal GPU.)

### Host-Only Header Syntax Check (No `nvcc` Required)
```bash
cd integrations/llamacpp
make host-check
make -C metal host-check
make -C metal tg-budget
```
