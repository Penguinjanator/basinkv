# BasinKV (`oasiskv`) SGLang Wiring Reference

**Target:** `sgl-project/sglang` @ `a3f0bff5babfe18d3862e134449cd8fd11fcb84a` (main, 2026-11-25 10:28 PT, "[Fix] kernel_plugins: ... (#53150)").
**Design base:** Merged HiSparse path (PR #20343), extended from MLA/DSA to GQA/MHA and hybrid GDN/Mamba + full-attention models.
**Installer:** [`apply_wiring.py`](apply_wiring.py) (`python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang`). It copies the latest `integrations/sglang/` modules into the SGLang checkout, applies exact-anchor hook edits, and fails loudly if upstream drifts.

For launch presets and user-facing setup, see [`README.md`](README.md), [`../README.md`](../README.md), and [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md).

```bash
cd sglang && git checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e ./python
python3 /path/to/basinkv/integrations/sglang/apply_wiring.py . /path/to/basinkv/integrations/sglang
pip install -e /path/to/basinkv          # provides the `oasiskv` package the new files import
python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache \
  --page-size 16 --oasiskv-config '{"resident_tokens": 2048, "sink_blocks": 4, "local_blocks": 8, "transfer_cap_c": 16, "pcie_quant": "int8", "index_quant": "int8", "quest_alpha": 0.25, "successor_cofetch": true, "lazy_host_slabs": true, "streaming_prefill": true}'
```

## Upstream SGLang Module Map (at Target SHA)

Modern SGLang splits server arguments, KV pool construction, CUDA graph replay, and scheduler components across these real paths at `a3f0bff5`:

| Subsystem | Path at target SHA (`python/sglang/srt/`) |
|---|---|
| Server args & validation | `arg_groups/fields/memory.py` (fields) + `arg_groups/hisparse_hook.py` / `arg_groups/overrides.py` (validation) |
| Pool & allocator construction | `mem_cache/kv_cache_configurator.py` |
| Decode CUDA graph replay | `model_executor/runner/decode_cuda_graph_runner.py` |
| Scheduler result & retirement hooks | `managers/scheduler_components/batch_result_processor.py` + `request_retirer.py` |
| Replay metadata | `ForwardBatch.req_pool_indices_cpu` already exists; replay view carries `num_padding` |
| Attention metadata ABC | `init_forward_metadata_out_graph(fb, in_capture)` + `init_forward_metadata_in_graph(fb)` (legacy capture/replay methods kept as shims) |

## New Files (Copied from `integrations/sglang/`, Relative Imports Made Absolute)

| In-tree path (`python/sglang/srt/`) | Source | Role |
|---|---|---|
| `mem_cache/oasiskv_memory_pool.py` | [`oasiskv_memory_pool.py`](oasiskv_memory_pool.py) | `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `build_oasiskv_pool`, lazy host slabs, `OKVP1` prefix/session cache hooks |
| `mem_cache/oasiskv_draft_ring.py` | [`oasiskv_draft_ring.py`](oasiskv_draft_ring.py) | Static ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP (`draft_ring_window` / `draft_ring_sink`) |
| `managers/oasiskv_coordinator.py` | [`oasiskv_coordinator.py`](oasiskv_coordinator.py) | Prefill staging, tail rotation, `bg_stream` lookahead prefetch, release, spec commit, warmup reset, and `OKVP1` save/restore |
| `layers/attention/oasiskv_backend.py` | [`oasiskv_backend.py`](oasiskv_backend.py) | `OasisKVAttnBackend` (FlashInfer HND CUDA-graph decode/verify + streaming/sparse prefill) |

## Surgical Edits to Existing Files (in `python/sglang/srt/`)

1. **`arg_groups/fields/memory.py`**, after `hisparse_config`: adds `enable_oasiskv: bool = False` and `oasiskv_config: Optional[str]` (JSON config validated by `build_oasiskv_pool` and `oasiskv_draft_ring`: working-set sizing, `pcie_quant`, `index_quant`, `quest_alpha`, `sphere_beta`, `successor_cofetch`, `lazy_host_slabs`, `streaming_prefill`, `draft_ring_*`, `sparse_prefill*`, and `cache_mode` / `prefix_cache_*`; unknown keys are rejected).
2. **`arg_groups/hisparse_hook.py`**: appends `validate_oasiskv()`, which requires:
   - **`--disable-radix-cache`**: lookahead rewrites each head's slice of a request's pages in place, so a shared GPU radix prefix page would be corrupted for other requests (matches HiSparse). Use BasinKV's `OKVP1` host/NVMe prefix cache (`cache_mode`) instead.
   - `--attention-backend oasiskv` for prefill and decode, since the pool layout is BasinKV-specific.
   - Mutually exclusive with `--enable-hisparse`, `--enable-unified-memory`, and `--enable-mixed-chunk`.
   - Linear speculation only (`--speculative-eagle-topk 1`).
3. **`arg_groups/overrides.py`**, after `_hisparse_validation`: registers `_oasiskv_validation` as a post-process pass.
4. **`layers/attention/attention_registry.py`**, before `flex_attention`: `@register_attention_backend("oasiskv")`, with a factory that lazy-imports `OasisKVAttnBackend`.
5. **`mem_cache/kv_cache_configurator.py`**:
   - `_build_token_to_kv_pool` (both pure MHA and Hybrid Linear + Full-Attn paths): when `enable_oasiskv` is active on the target runner, builds the full-attention pool with `build_oasiskv_pool(...)` (and wraps hybrid GDN/Mamba layers via `HybridLinearKVPool`). When `draft_ring_window > 0`, the draft worker receives the static ring-mapped draft pool from `oasiskv_draft_ring.py`.
   - `_build_token_to_kv_pool_allocator`: if the pool has `is_oasiskv`, constructs `OasisTokenToKVPoolAllocator(pool.logical_size, kvcache=pool)` ahead of the HiSparse branch.
6. **`model_executor/model_runner.py`**: adds `self.oasiskv_coordinator = None` next to `hisparse_coordinator`, adds `maybe_init_oasiskv_coordinator()` called right after `maybe_init_hisparse_coordinator()` (before CUDA graph capture, target only), and sizes `max_draft_tokens` from `--speculative-num-draft-tokens`.
7. **`model_executor/runner/decode_cuda_graph_runner.py`**, `build_replay_fb_view`: adds `req_pool_indices_cpu=getattr(forward_batch, "req_pool_indices_cpu", None)` so replay-time tail rotation reads host request IDs without a device sync. Real batch size comes from existing `num_padding`.
8. **`managers/scheduler.py`**: wires `self.oasiskv_coordinator` from the model runner, registers `self.forward_stream` as its producer stream, passes it to `RequestRetirer` and `SchedulerBatchResultProcessor`, and calls `oasiskv_coordinator.move_ready_reqs()` each loop to reclaim surplus staging pages.
9. **`managers/scheduler_components/batch_result_processor.py`**: adds optional `oasiskv_coordinator` field; on prefill completion queues `admit_request_into_staging(req)` next to HiSparse's call.
10. **`managers/scheduler_components/request_retirer.py`**: adds optional `oasiskv_coordinator` argument; calls `release_request(req)` on finish/abort (before `release_kv_cache`) and on retract.
11. **`speculative/eagle_worker_common.py`** (`run_eagle_verify`), after HiSparse commit: calls `oasiskv.commit_spec_accept_tokens(req_pool_indices, accept_lens)` so only verified tokens reach resident pages, the host tier, and the GPU block index.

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

Validated both on CPU unit/parity suites and end-to-end on bare-metal A100-80GB and H100-80GB GPUs:

- **CPU unit & lifecycle suites:** `tests/test_sglang_oasiskv.py`, `tests/test_sglang_sphere_index.py`, `tests/test_sglang_streaming_prefill.py`, `tests/test_oasiskv_draft_ring.py`, `tests/test_prefix_cache.py`, and `tests/test_audit_regressions.py` verify step-by-step parity with `oasiskv.TieredKVPool`, per-head page table invariants, allocate/chunked-prefill/decode/retract/reuse zero-leak lifecycles, warmup bit-identity, and speculative verify isolation.
- **Live GPU serving (`sglang.launch_server` / `sglang.Engine`):**
  - **A100-80GB (`Qwen3.8-27B` BF16, `B = 16 x 64K` = 1.024M active tokens):** `581.4 tok/s` aggregate decode with FlashInfer HND CUDA graphs + Hybrid `NEXTN` MTP (`draft_ring_window=4096`), `16/16` unique passkeys, `18.13 GB` free VRAM.
  - **H100-80GB (`Qwen3.8-27B-FP8`, `B = 16 x 64K`):** `470.4 tok/s` (`1.31x` stock FP8 KV), `130.3 s` batch wall time (`2.03x` faster than stock FP8 KV's `264.8 s`), `16/16` passkeys, `5/5` 64K RULER.
  - **H100-80GB cold block-sparse prefill (`240K`):** `33.38 s` vs `43.88 s` dense streaming TTFT (`-10.50 s`) via fused Triton + 1-launch UVA gather, `40/40` RULER fields (64K to 240K).
  - **H100-80GB 6-arm logit ablation (199K + 4-token `NEXTN` MTP):** Established `int8` host KV + Quest `int8` (`alpha = 0.25`) as the recommended quality default matching BF16 runner-up margins.

## Known Scope & Deliberate Tradeoffs

- **No GPU radix cache (`--disable-radix-cache` required):** Head-wise in-place page swaps are incompatible with shared GPU radix pages; use BasinKV's host/NVMe `OKVP1` prefix cache (`cache_mode`) for prefix reuse.
- **Linear speculation only (`--speculative-eagle-topk 1`):** Multi-branch tree verification is rejected explicitly at startup.
- **Multi-TP staging readiness:** `move_ready_reqs` polls staging completion events per rank (sufficient for single-rank TP=1 serving; multi-rank TP deployments that reclaim staging pages across ranks should synchronize readiness across ranks via an all-reduce, matching HiSparse).
- **Deliberate host reads:** Dense-mode tail rotation reads two table entries via `.item()` at block boundaries only, and speculative commit reads `accept_lens.tolist()` once per verify step.
- **Host-side allocator free lists:** `OasisTokenToKVPoolAllocator` tracks free physical pages in Python lists (negligible at current batch sizes; can be moved to device free-page tensors if scheduler overhead appears at much higher concurrency).
