# OasisKV Metal standalone core (Apple Silicon)

This directory ports the OasisKV CUDA core (`../oasiskv_ggml.h` and `../oasiskv_ggml_cuda.cu`) to Metal so ggml-metal / llama.cpp can use it on Apple Silicon. It covers both standard OasisKV (Quest INT8 and SphereIndex INT4 indexes, INT8 and WHT-INT4 cold KV, radix Top-K with delta select and LRS eviction, chunked prefill, OKVS1 snapshots, shared-KV layers, sparse verify, multi-slot pool) and **Native QSA-Guided BasinKV (Path 2b, API v11)** (`OasisMetalQsaConfig`, `OasisMetalQsaMultiSlotPool`, k-pool lightning-indexer scoring, exact 3-pass radix Top-K with deterministic lowest-pool tie-breaking, stateful CLOCK decode, MTP verify union, Tier-2 block-union sparse prefill with direct-map and CLOCK eviction, and portable `OKQ1` v1 CRC32 snapshots). The API mirrors the CUDA one with the `OasisMetal*` prefix.

Target: Apple5 / Mac2 GPU families with MSL 2.4 and 32 KiB of threadgroup memory. The shaders use only `half`. There is no `bfloat`, no `simdgroup_matrix`, no 64-bit atomics and no Apple7 or Metal 3 features. SIMD-group work uses `simd_shuffle_xor`, `simd_ballot`, and threadgroup and device 32-bit atomics.

## Files

| File | Purpose |
|---|---|
| `oasiskv_metal.metal` | 48 compute kernels (21 standard + 27 Native QSA Path 2b; 256 threads per threadgroup, eight 32-lane SIMD-groups) plus the shared `OasisKArgs` struct |
| `oasiskv_ggml_metal.h` | C++17 API: `OasisMetalPool`, `OasisMetalMultiSlotPool`, `OasisMetalQsaMultiSlotPool`, shared-buffer helpers. Compiles on any host |
| `oasiskv_ggml_metal.mm` | Host implementation in ObjC++17, clean under ARC and MRC. Also builds as plain C++ against the emulator |
| `oasiskv_metal_emu.h` | CPU MSL emulator for Linux logic checks: 256 real threads per threadgroup, real barriers, shuffles and ballots |
| `test_oasiskv_metal.mm` | Tests 1-20 (including sparse verify, prefill scratch/mask, and Native QSA Path 2b + OKQ1) plus a 128K-context microbenchmark |
| `tools_tg_budget.py` | Static audit of per-kernel threadgroup memory |
| `Makefile` | `host-check`, `metallib`, `test`, `test-mrc`, `emu-test`, `tg-budget`, `clean` |

## Build and run

```sh
make host-check   # strict C++17 syntax check of the header (any host)
make test         # macOS: metallib (xcrun metal + metallib) -> clang++ -fobjc-arc -> ./test_oasiskv_metal
make test-mrc     # macOS: the same, built with -fno-objc-arc
make emu-test     # Linux/any: the same tests on the CPU emulator (benchmark skipped)
make emu-test TEST_ARGS=3   # run one test
make emu-test TEST_ARGS="--no-bench"   # skip the benchmark
make tg-budget
```

If `xcrun metal` is missing (Command Line Tools without the Metal toolchain), `make metallib` says so and the host compiles `oasiskv_metal.metal` at runtime with MSL 2.4 and safe math. The library is looked up in this order: `OasisMetalConfig::metallib_path`, `$OASISKV_METALLIB`, the build-directory metallib, `./oasiskv_metal.metallib`. Source compilation is the fallback, from `$OASISKV_METAL_SRC`, then the text passed to `oasis_metal_set_library_source` (llama.cpp embeds `oasiskv_metal.metal` into `libggml-metal` this way), then the build-directory `.metal`. Once an embedded source is set, the build-directory and working-directory files are skipped entirely, so a stray `./oasiskv_metal.metallib` in the caller's directory can't replace the shipped shaders.

## Memory and command model

- Every buffer is one `MTLStorageModeShared` MTLBuffer: hot slabs, page tables, index, cold KV, scores and signs. The GPU gathers cold KV directly, with no host staging and no host callbacks mid-step.
- `oasis_metal_set_device` binds the caller's `id<MTLDevice>` (for example ggml-metal's) before first use; otherwise the system default device is used. Caller command buffers and registered buffers must belong to that device.
- API pointers are CPU addresses inside a registered shared buffer. A buffer is registered when it comes from `oasis_metal_alloc_shared`, or when an external `id<MTLBuffer>` is passed to `oasis_metal_register_buffer`. Registration is refcounted (one unregister per register) and rejects null, non-shared, empty and other-device buffers. Interior pointers resolve to (buffer, offset); `oasis_metal_resolve_buffer` exposes that mapping so ggml-metal can wrap any of these buffers zero-copy.
- Each dispatch retains its buffers while it encodes, so a concurrent free or unregister cannot release an `MTLBuffer` before the command buffer holds it.
- Every GPU entry point takes an optional `cmd_buf` (`id<MTLCommandBuffer>` bridged to `void*`). If it is non-null, the work goes into one serial compute encoder on that buffer and the caller commits it. Caller scopes are per thread, so threads can encode into different command buffers at the same time. Inside a call that already holds a scope, a nested call must pass the same buffer (or null, which inherits it); a different buffer fails with `INVALID_ARGUMENT`. If `cmd_buf` is null outside any scope, the work joins a process-wide deferred command buffer that `synchronize()` commits.
- Operations that edit tables on the CPU synchronize first: reset, truncate, copy, export, import and `layer_view`.
- `reset_layer`, `truncate_layer` and `set_layer_retrieval_head_mask` act on the layer's whole shared-KV alias group (owner plus every layer sharing its KV). Changing a retrieval mask requires the group to be empty.
- A failed `import_state` leaves the pool reset to empty, never half-imported.
- `get_hot_kv_ptrs` returns ggml-shaped `ne`/`nb` plus the `MTLBuffer` and byte offset for each tensor.

## Threadgroup memory per kernel (limit 32768 B)

| Kernel | Bytes |
|---|---|
| `oasis_qsa_score_pools_tile` | 24576 |
| `oasis_topk_select` | 22112 |
| `oasis_sphere_score` | 16896 |
| `oasis_flush_block`, `oasis_quest_score`, `oasis_prefill_full_blocks` | 16384 each |
| `oasis_qsa_radix_topk` | 8324 |
| `oasis_qsa_score_pools` | 4096 |
| `oasis_qsa_prefill_tile_plan`, `oasis_qsa_verify_union_plan`, `oasis_qsa_clock_plan_decode`, `oasis_qsa_prefill_cache_reset` | 4-24 each |
| all 36 others | 0 |

`make tg-budget` checks these numbers from the source. Pipeline creation checks them again against `maxThreadgroupMemoryLength`.

## Deviations from the CUDA build

1. **`sparse_blocks <= 1024`** instead of 2048, so the fused Top-K state fits in 32 KiB.
2. **Hot dtype is F16 only.** `kv_dtype = BF16` is rejected. Inputs can be F32 (`*_f32`) or F16. OKVS1 still writes `kv_dtype = 0`, so snapshots stay wire-compatible.
3. **Inline lookahead.** Score, Top-K, gather and mask refresh are encoded right after the caller's work. There is no second queue and no events, and `wait_layer_ready` is a no-op.
4. **Int32 step and LRS counters**, which wrap after 2^31 lookahead steps per layer. OKVS1 keeps the int64 `step` field and rejects values above `INT32_MAX`.
5. **Materialize bounds the cold prefix by `flushed_blks` for owner layers too.** CUDA applies this bound only to shared layers. A chunk that ends exactly on a block boundary leaves that block in the hot open slot until the next chunk flushes it, and CUDA would read it from cold before it was written. When an F32 prefill already sealed that block from F32 (full-block path), the next block rotation keeps those cold and index bytes and only rotates the hot slab, instead of re-sealing from the FP16 hot copy.
6. **Prefill-populate race fixed.** The skip check now goes into a register before a barrier, so threads cannot diverge on a rebind made in the same iteration. The CUDA kernel has the same latent race.
7. **One global deferred command buffer** (`// deliberate:` global ordering on one queue). The ceiling is cross-pool parallelism; per-pool queues would be the next step if that matters.
8. **Index/table sizes** follow the CUDA footprint formula, except that LRS is int32.
9. **Quest + INT8 pipelines are specialized with `FC_D = 64`.** The function constant only sizes the WHT paths, so `head_dim` up to 2048 never instantiates WHT loops that would overrun their 16-register arrays.

## Known semantics (same as CUDA)

- **Truncate with an earlier open block (case 2):** the new open block was already flushed, so the hot slot is reseeded from its INT8 or INT4 cold copy. Full blocks stay bit-exact. Open-tail tokens and the Quest tail extrema are close to the original values but not identical. Test 7 checks exactly this split.
- Shared-KV layers alias the owner's cold KV and index. Their hot slabs and tables mirror the owner, and they never seal.

## Verification status

- `make host-check`: clean (`g++ -std=c++17 -Wall -Wextra -Werror -pedantic -fsyntax-only`).
- `make tg-budget`: max `24,576 B` across all 48 kernels (limit `32,768 B`).
- **Live Apple Silicon Metal GPU (`macOS 26.3.1`, Apple Metal):** `make test` (ARC, `-fobjc-arc`) and `make test-mrc` (MRC, `-fno-objc-arc`) both compile with 0 warnings (offline `.metallib` with `-fno-fast-math`) and pass **Tests 1-17 + 128K bench: `6,204 checks, 0 failures`** (`38.0 ms` / `3.45M tok/s` 128K prefill; `0.219 ms` append + `0.585 ms` lookahead = `0.805 ms/layer/tok`). End-to-end `llama.cpp` `-DGGML_METAL=ON` builds (`llama-cli`, `llama-server`, `llama-bench`) compile with 0 OasisKV/ggml-metal warnings and pass live `Qwen2.5-0.5B-Instruct` passkey eviction/gather and `llama-server -np 4 --oasiskv-cache-mode ram` concurrent passkeys + rollback.
- `make emu-test`: tests 1-20 pass on Linux (`6,178 checks, 0 failures`; Test 20 Native QSA Path 2b + OKQ1 contributes `415 checks, 0 failures`). The emulator models barrier-synchronized sequential consistency, so macOS `make test` / `make test-mrc` is the authoritative check for MSL compilation, ARC/MRC memory management, real command buffers, and GPU memory ordering.
