# BasinKV (`oasiskv`) SGLang Wiring Reference

**Target:** `sgl-project/sglang` tag `v1.0.0` (`168f85b3a1d85935da845cef2dd7fdd777329db1`) and the official `qwen4` day-0 branch (`b69214f35e86050e9e7663fefb0836c2b630b323`, PR `#55182` / `lmsysorg/sglang:qwen4` for public `Qwen/Qwen4-35B-A3B` `model_type=qwen4_moe` checkpoints).
**Design base:** Merged HiSparse path (PR #20343), extended from MLA/DSA to GQA/MHA, hybrid GDN/Mamba + full-attention, Native QSA (`Qwen4-35B-A3B`), SWA, and Shared-KV models.
**Installer:** [`apply_wiring.py`](apply_wiring.py) (`python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang`). It copies the five runtime modules from `src/oasiskv/integrations/sglang/` into the SGLang checkout (the optional second argument may name that directory; the legacy `integrations/sglang` argument is redirected there, because the files next to the script are repo-only import shims), applies exact-anchor hook edits, and fails loudly if upstream drifts. This document describes what that script does; when the two disagree, the script is authoritative and this file should be updated.

For launch presets, the `--oasiskv-config` key reference, and user-facing setup, see [`README.md`](README.md), [`../README.md`](../README.md), and [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md).

```bash
cd sglang && git checkout 168f85b3a1d85935da845cef2dd7fdd777329db1   # or branch `qwen4` (PR #55182) for Qwen4-35B-A3B
pip install -e ./python
python3 /path/to/basinkv/integrations/sglang/apply_wiring.py . /path/to/basinkv/integrations/sglang
pip install -e /path/to/basinkv          # provides the `oasiskv` package the new files import
python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache \
  --page-size 16 --oasiskv-config '{"resident_tokens": 2048, "sink_blocks": 4, "local_blocks": 8, "transfer_cap_c": 16, "pcie_quant": "int8", "index_quant": "int8", "quest_alpha": 0.25, "successor_cofetch": true, "lazy_host_slabs": true, "streaming_prefill": true}'
```

## Upstream SGLang Module Map (at Target SHA)

Modern SGLang splits server arguments, KV pool construction, CUDA graph replay, and scheduler components across these paths at `a3f0bff5`:

| Subsystem | Path at target SHA (`python/sglang/srt/`) |
|---|---|
| Server args & validation | `arg_groups/fields/memory.py` (fields) + `arg_groups/hisparse_hook.py` / `arg_groups/overrides.py` (validation) + `arg_groups/choices.py` (backend choices) + `arg_groups/model_hook.py` (per-model backend allowlists) |
| Pool & allocator construction | `mem_cache/kv_cache_configurator.py` + `mem_cache/allocation.py` (spec-decode slot reservation) |
| Decode CUDA graph replay | `model_executor/runner/decode_cuda_graph_runner.py` |
| Scheduler result & retirement hooks | `managers/scheduler.py`, `managers/schedule_batch.py`, `managers/scheduler_components/{batch_result_processor,request_retirer,invariant_checker}.py` |
| Speculative decoding | `speculative/{eagle_worker_common,eagle_worker_v2,eagle_info,spec_utils}.py` |
| Replay metadata | `ForwardBatch.req_pool_indices_cpu` already exists; replay view carries `num_padding` |
| Attention metadata ABC | `init_forward_metadata_out_graph(fb, in_capture)` + `init_forward_metadata_in_graph(fb)` (legacy capture/replay methods kept as shims) |

## New Files (Copied from `integrations/sglang/`, Relative Imports Made Absolute)

| In-tree path (`python/sglang/srt/`) | Source | Role |
|---|---|---|
| `mem_cache/oasiskv_memory_pool.py` | [`oasiskv_memory_pool.py`](../../src/oasiskv/integrations/sglang/oasiskv_memory_pool.py) | `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `OasisSWATokenToKVPoolAllocator`, `build_oasiskv_pool`, lazy host slabs, Shared-KV `layer_kv_source` aliasing, `OKVP1` prefix/session cache hooks |
| `mem_cache/oasiskv_qsa.py` | [`oasiskv_qsa.py`](../../src/oasiskv/integrations/sglang/oasiskv_qsa.py) | Native QSA-guided offload (`OasisQSAFullKVPool`, `OasisQSAPagedAllocator`, `OasisQSAAttnBackend`, `OasisQSAPrefixCache`, `OasisQSAPrefixCoordinator`) backed by `src/oasiskv/qsa_sglang_cuda.py` (GPU CLOCK + pinned host INT8/BF16 UVA slabs, sub-batched 1-layer chunked-prefill UVA scratch, CUDA-graph-safe decode, lockstep MTP draft backing, and `OKQ2` tiered RAM/NVMe prefix cache) |
| `mem_cache/oasiskv_draft_ring.py` | [`oasiskv_draft_ring.py`](../../src/oasiskv/integrations/sglang/oasiskv_draft_ring.py) | Static ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP (`draft_ring_window` / `draft_ring_sink`) |
| `managers/oasiskv_coordinator.py` | [`oasiskv_coordinator.py`](../../src/oasiskv/integrations/sglang/oasiskv_coordinator.py) | Prefill staging, tail rotation, `bg_stream` lookahead prefetch, release, spec commit, warmup reset, and `OKVP1` save/restore |
| `layers/attention/oasiskv_backend.py` | [`oasiskv_backend.py`](../../src/oasiskv/integrations/sglang/oasiskv_backend.py) | `OasisKVAttnBackend` (FlashInfer HND CUDA-graph decode/verify, SWA delegation, `D = 512`, `logit_cap`, `sinks`, `rel_bias`, streaming/sparse prefill) |

## Surgical Edits to Existing Files (in `python/sglang/srt/`)

Numbers match the `# ---- N.` section comments in `apply_wiring.py`.

1. **`arg_groups/fields/memory.py`**, after `hisparse_config`: adds `enable_oasiskv: bool = False` and `oasiskv_config: Optional[str]` (JSON validated by `build_oasiskv_pool` and `oasiskv_draft_ring`; unknown keys are rejected).
2. **`arg_groups/hisparse_hook.py`** appends `validate_oasiskv()`, and **`arg_groups/overrides.py`** registers `_oasiskv_validation` as a post-process pass after `_hisparse_validation`. `validate_oasiskv()` enforces:
   - **`--disable-radix-cache`:** lookahead rewrites each head's slice of a request's pages in place, so a shared GPU radix prefix page would be corrupted for other requests (matches HiSparse). Use BasinKV's `OKVP1` host/NVMe prefix cache (`cache_mode`) instead.
   - `--attention-backend oasiskv` for prefill and decode, since the pool layout is BasinKV-specific.
   - Mutually exclusive with `--enable-hisparse`, `--enable-unified-memory`, and `--enable-mixed-chunk`.
   - With speculative decoding: linear speculation only (`--speculative-eagle-topk 1`), a dense draft attention backend (not `oasiskv`), and `--max-running-requests` set (bounds the draft KV pool and verify scratch).
   - With `draft_ring_window > 0`: no `--enable-dp-attention`, no `--pp-size > 1`, and `draft_ring_window` / `draft_ring_sink` must be multiples of `--page-size`.
3. **`arg_groups/choices.py`** adds `"oasiskv"` to the attention backend choices. **`layers/attention/attention_registry.py`** registers `@register_attention_backend("oasiskv")` (lazy-imports `OasisKVAttnBackend`) before `flex_attention`, and admits `oasiskv` in the hybrid-model backend allowlist check.
4. **`mem_cache/kv_cache_configurator.py`:**
   - Pool construction for pure MHA, Hybrid Linear (GDN/Mamba via `HybridLinearKVPool`), and hybrid SWA (`SWAKVPool` with a BasinKV full-attention pool): when `enable_oasiskv` is active on the target runner, the full-attention pool is built with `build_oasiskv_pool(...)`.
   - Allocator construction: if the pool has `is_oasiskv`, constructs `OasisTokenToKVPoolAllocator` (or `OasisSWATokenToKVPoolAllocator` on SWA hybrids) ahead of the HiSparse branch.
   - MTP draft sizing: draft KV addressability, memory budgeting for the draft ring, and the static ring-mapped draft pool when `draft_ring_window > 0`.
   - **4b. `mem_cache/allocation.py`:** spec-decode slot reservation calls `allocator.alloc_logical_only(...)` for BasinKV (logical target slots, zero physical staging pages; verify writes into scratch and commits only accepted tokens).
5. **`model_executor/model_runner.py`:** adds `self.oasiskv_coordinator = None` next to `hisparse_coordinator`, adds `maybe_init_oasiskv_coordinator()` called right after `maybe_init_hisparse_coordinator()` (before CUDA graph capture, target only; forwards `sliding_window_size` for hybrid SWA `OKVP1` snapshots), defaults the draft worker's attention backend to `flashinfer` when none is set, sizes `max_draft_tokens` from `--speculative-num-draft-tokens`, and reports the host-backed logical pool capacity (as HiSparse does).
6. **`model_executor/runner/decode_cuda_graph_runner.py`**, `build_replay_fb_view`: adds `req_pool_indices_cpu=getattr(forward_batch, "req_pool_indices_cpu", None)` so replay-time tail rotation reads host request IDs without a device sync. Real batch size comes from the existing `num_padding`.
7. **`managers/scheduler.py`:** wires `self.oasiskv_coordinator` from the model runner, registers `self.forward_stream` as its producer stream, and calls `oasiskv_coordinator.move_ready_reqs()` each loop to reclaim surplus staging pages.
8. **`managers/scheduler_components/batch_result_processor.py`:** on prefill completion queues `admit_request_into_staging(req)` next to HiSparse's call.
9. **`managers/scheduler_components/request_retirer.py`:** calls `release_request(req)` on finish/abort (before `release_kv_cache`) and on retract.
10. **`speculative/eagle_worker_common.py`** (`run_eagle_verify`): disables SGLang's post-verify graph shortcut for BasinKV batches and, after the HiSparse commit, calls `oasiskv.commit_spec_accept_tokens(req_pool_indices, accept_lens)` so only verified tokens reach resident pages, the host tier, and the GPU block index.
    - **10b. Draft KV ring:** `speculative/spec_utils.py`, `speculative/eagle_worker_v2.py` (draft step and prefill draft-extend), `speculative/eagle_worker_common.py`, and `speculative/eagle_info.py` map draft KV into the static ring when `draft_ring_window > 0`.
11. **Coordinator plumbing:** `request_retirer.py`, `batch_result_processor.py`, and `scheduler.py` take an optional `oasiskv_coordinator` argument. **`managers/schedule_batch.py`** adds an `oasiskv_coordinator` field and, in `prepare_for_extend`, restores matching `OKVP1` prefixes from host/NVMe before prefill; `scheduler.py` moves a chunked request straight to launched when the restore covers its whole prompt.
14. **`managers/scheduler_components/invariant_checker.py`** (applied only if the file exists): uses the allocator's conservation view for BasinKV so transient `MemAvailable` fluctuations do not trigger false pool-leak errors.
15. **`models/inkling_common/attn.py`** (only if present): accepts `attention_backend == "oasiskv"` and forwards `rel_logits` via `rel_bias=`.
16. **`arg_groups/model_hook.py`** (only if present): adds `"oasiskv"` to model-specific attention backend allowlists (`GptOssForCausalLM`, `Gemma4*`, `Llama4*`, `Exaone4*`).
17. **Native QSA Phase 2 & 3 (`kv_cache_configurator.py`, `speculative/draft_utils.py`, `layers/attention/qwen_sparse_attn_backend.py`, `managers/scheduler.py`, `managers/scheduler_components/batch_result_processor.py`, `managers/schedule_batch.py`, `managers/scheduler_components/invariant_checker.py`):** registers the 1-layer QSA MTP draft pool on the shared `OasisQSAPagedAllocator` (with marginal-cost coordinated target+draft host-RAM budgeting, `conserve_available_size()` for `invariant_checker.py`, deterministic `TP > 1` `available_size()`, and `UnquantizedKVCacheMethod` accessor), wires `OasisQSAAttnBackend` into draft-extend and `QwenSparseMultiStepDraftBackend` with async ping-pong prefill prefetch + vectorized `D = 256` INT8 UVA kernels, and hooks `OasisQSAPrefixCoordinator` (`OKQ2` RAM/NVMe prefix cache, including MTP bigram-keyed draft checkpointing and `TP > 1` `all_reduce(MIN)` consensus + rollback) into `should_process_last_batch_early` (extend batches only), chunk-boundary checkpoints (`on_prefill_chunk_done`), and `prepare_for_extend` restore (with headroom check, `mamba_needs_clear = False`, multimodal bypass, `extra_key` isolation, input-logprobs cap, and page-aligned QSA extend guard).

## Runtime Contract (What Each Hook Does)

| Hook | BasinKV behaviour |
|---|---|
| `forward_extend` (prefill, chunked OK) | Writes KV through `set_kv_buffer` into staging pages (or direct-to-host tiles when `streaming_prefill=true`), then runs dense causal attention or optional fused Triton block-sparse prefill (`sparse_prefill=true`). |
| Prefill completion -> `admit_request_into_staging` | On `staging_stream`: copies staged KV to pinned host (`int8`, `wht_int4`, or `none`/BF16), seals the GPU block index (Quest `int8` or `SphereIndex` `sphere_int4`), seeds the W-slot working set, keeps W pages as `block_table[row]`, and queues surplus staging pages for freeing. |
| `init_forward_metadata_out_graph` (decode) | Host only: waits on any pending staging event for the batch's rows, rotates the tail at block boundaries (flush full block to host, move into local ring, bind fresh tail), plans FlashInfer HND `kv_indptr`, and fills static `rows/positions/active/step` buffers. Padding rows point at the dummy row; `in_capture=True` snapshots the dummy row and sink page. |
| `init_forward_metadata_in_graph` | Graph-recordable: builds shared page list, `slot_valid`, `last_page_len`, and FlashInfer/SDPA metadata into static buffers. |
| `forward_decode` | Waits on this layer's previous prefetch, appends the token to the tail slot (updating block index in-graph), runs FlashInfer HND paged decode over the W shared pages, then forks block scoring (Quest `int8` or `SphereIndex`) -> optional 1-hop `b + 1` successor co-fetch -> head-wise delta select / capped LRS eviction -> fused UVA host-to-page gather onto `bg_stream`. Capture uses dedicated graph-only events and joins `bg_stream` on the last layer. |
| `forward_extend` in `TARGET_VERIFY` | Attends over `[resident pages, draft KV]` (causal among drafts) via FlashInfer verify and stashes draft KV in scratch with no pool mutation until `commit_spec_accept_tokens`. |
| `on_after_cuda_graph_warmup` | Restores the dummy row, sink page, and step counter so warmup leaves the pool bit-identical. |
| `release_request` | Finish, abort, or retract: drains staging entry, waits for prefetches, returns W pages (and frees lazy host slabs), and resets row tables. Logical locs are freed by SGLang's normal `release_kv_cache` -> `allocator.free`. |

## Validation Status

Validated on CPU unit/parity suites and end-to-end on bare-metal A100-80GB and H100-80GB GPUs:

- **CPU unit & lifecycle suites:** `tests/test_sglang_oasiskv.py`, `tests/test_sglang_swa_prefix_cache.py`, `tests/test_sglang_sphere_index.py`, `tests/test_sglang_streaming_prefill.py`, `tests/test_oasiskv_draft_ring.py`, `tests/test_prefix_cache.py`, `tests/test_broad_model_support.py`, and `tests/test_audit_regressions.py` verify step-by-step parity with `oasiskv.TieredKVPool`, per-head page table invariants, allocate/chunked-prefill/decode/retract/reuse zero-leak lifecycles, warmup bit-identity, speculative verify isolation, paged SWA `OKVP1` prefix caching and session spill/restore, and SWA / Shared-KV / relative-bias routing.
- **Live GPU serving (`sglang.launch_server` / `sglang.Engine`):**
  - **A100-80GB (`Qwen3.8-27B` BF16, `B = 16 x 64K` = 1.024M active tokens):** `581.4 tok/s` aggregate decode with FlashInfer HND CUDA graphs + Hybrid `NEXTN` MTP (`draft_ring_window=4096`), `16/16` unique passkeys, `18.13 GB` free VRAM.
  - **H100-80GB (`Qwen3.8-27B-FP8`, `B = 16 x 64K`):** `470.4 tok/s` (`1.31x` stock FP8 KV), `130.3 s` batch wall time (`2.03x` faster than stock FP8 KV's `264.8 s`), `16/16` passkeys, `5/5` 64K RULER.
  - **H100-80GB cold block-sparse prefill (`240K`):** `33.38 s` vs `43.88 s` dense streaming TTFT (`-10.50 s`) via fused Triton + 1-launch UVA gather, `40/40` RULER fields (64K to 240K).
  - **H100-80GB 6-arm logit ablation (199K + 4-token `NEXTN` MTP):** established `int8` host KV + Quest `int8` (`alpha = 0.25`) as the recommended quality default matching BF16 runner-up margins.
  - **A100-80GB SWA and Shared-KV hybrids (`Gemma 4 26B-A4B`, `Gemma 4 E4B`, `Gemma 3 27B`, `gpt-oss 20B`):** 100% exact short greedy parity and 28K passkeys on all four models (`W = 2,048`, `C = 8`, `streaming_prefill = true`), plus live `OKVP1` SWA prefix caching on `Gemma 4 E4B` (`nvme`: 204.22 MB, 10.1x warm hit, 6.9x-10.0x cold restart reload; `mixed`: 9.0x RAM hit) and `Gemma 4 26B-A4B` (`nvme`: 567.75 MB, 5.6x-7.8x cold restart reload, global + in-window SWA needles PASS, 0 warnings).
  - **H100-80GB Native QSA Phase 1 (`Qwen4-35B-A3B-FP8`, `lmsysorg/sglang:qwen4`, `--no-ple-offload-embedding --qsa-indexer-dtype fp8_e4m3`):** 3.91x KV capacity expansion (2,098,176 vs 537,216 tokens) with 8.05 GiB less peak VRAM (65.19 GiB vs 73.24 GiB); 1.48x pure concurrent decode throughput at `B = 12 x 128K` (759.9 vs 515.1 tok/s across 1.46M active tokens in 1 wave vs 3 stock waves) and 1.08x at `B = 16 x 64K` (908.3 vs 842.5 tok/s); 30/30 exact passkeys (`benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa.json`).
  - **H100-80GB Native QSA Phase 2 & 3 (`Qwen4-35B-A3B-FP8`, `lmsysorg/sglang:qwen4`):** **28/28** CUDA/CUDAGraph/MTP/OKQ2/TP-consensus/hardening tests pass on H100 (`tests/test_sglang_qsa.py`); async ping-pong prefill prefetch + vectorized `D = 256` INT8 UVA kernels cut warm TTFT overhead to **+2.3% to +3.9%** vs Stock and make **`NEXTN` MTP `B = 16 x 64K` beat Stock E2E on every metric** (**37.19 s vs 40.51 s wall (-8.2%)**, **15.57 s vs 20.00 s mean TTFT (-22.2%)**, **220.28 vs 202.25 tok/s agg gen (+8.9%)**, **982.46 tok/s** post-prefill decode, **14.04x** KV cap, 24/24 passkeys; `sglang_v1_qwen4_h100_qsa_prefill_opt.json`); combined `NEXTN` MTP + `OKQ2` RAM/NVMe caching hits **0.272 s** warm RAM (238.6 tok/s, 2.91 acc; 7.87x on `doc2`) and **0.608-0.712 s** cross-restart NVMe reload (`sglang_v1_qwen4_h100_qsa_mtp_okq2.json`, 11/11 exact); Vision/multimodal gives byte-identical greedy output vs Stock across single-image, 3-image + 22.8K text/passkey, and mixed waves with automatic `OKQ2` bypass (`sglang_v1_qwen4_h100_qsa_vision.json`); high-concurrency `--max-running-requests 32` expands KV capacity 7.81x (4,196,352 tokens) and runs `B = 32 x 64K` (1.94M active tokens in 1 wave, 982.6 tok/s post-prefill decode, 32/32 exact passkeys at 67.75 GiB peak VRAM; `sglang_v1_qwen4_h100_qsa_phase2.json`).

## Known Scope & Deliberate Tradeoffs

- **No GPU radix cache (`--disable-radix-cache` required):** head-wise in-place page swaps are incompatible with shared GPU radix pages; use BasinKV's host/NVMe `OKVP1` prefix cache (`cache_mode`) for prefix reuse.
- **Hybrid SWA prefix cache (`OKVP1`):** paged `SWAKVPool` hybrids (Gemma 4 26B-A4B, Gemma 4 E4B Shared-KV, Gemma 3, gpt-oss) co-save a bounded lossless sliding-window KV tail in `OKVP1` for `cache_mode` in `{"ram", "nvme", "mixed"}` (prefix caching + session spill/restore); per-request SWA rings (`swa_req_ring=True`) and Inkling 2 (`rel_extent > 0`, looped ShortConv state) still require `cache_mode = "off"` and raise loudly at init.
- **Linear speculation only (`--speculative-eagle-topk 1`):** multi-branch tree verification is rejected at startup.
- **Inkling 2 Mini:** the pinned commit registers only `InklingForConditionalGeneration`, so `inkling2_loop` checkpoints await the upstream model class; the BasinKV side is wired and kernel-tested.
- **Multi-TP staging readiness:** `move_ready_reqs` polls staging completion events per rank (sufficient for single-rank TP=1 serving; multi-rank TP deployments that reclaim staging pages across ranks should synchronize readiness across ranks via an all-reduce, matching HiSparse).
- **Deliberate host reads:** dense-mode tail rotation reads two table entries via `.item()` at block boundaries only, and speculative commit reads `accept_lens.tolist()` once per verify step.
- **Host-side allocator free lists:** `OasisTokenToKVPoolAllocator` tracks free physical pages in Python lists (negligible at current batch sizes; can move to device free-page tensors if scheduler overhead appears at much higher concurrency).
