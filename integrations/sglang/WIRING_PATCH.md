# OasisKV → SGLang wiring patch

**Target:** `sgl-project/sglang` @ `a3f0bff5babfe18d3862e134449cd8fd11fcb84a` (main, 2026-11-25 10:28 PT, "[Fix] kernel_plugins: … (#53150)").
**Design base:** the merged HiSparse path (PR #20343), extended from MLA/DSA to GQA/MHA.
**Recommended installer:** [`apply_wiring.py`](apply_wiring.py) (`python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang`). It copies the latest `integrations/sglang/` modules into the SGLang checkout, applies exact-anchor hook edits, and fails loudly if upstream drifts. (A legacy reference snapshot is kept in [`sglang_wiring.diff`](sglang_wiring.diff), which predates `sphere_int4`, `wht_int4`, `streaming_prefill`, and `restore_session`.)

```bash
cd sglang && git checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e ./python
python3 /path/to/basinkv/integrations/sglang/apply_wiring.py . /path/to/basinkv/integrations/sglang
pip install -e /path/to/basinkv          # provides the `oasiskv` package the new files import
python -m sglang.launch_server --model <gqa-model> \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache \
  --page-size 16 --oasiskv-config '{"resident_tokens": 2048, "sink_blocks": 4, "local_blocks": 8, "transfer_cap_c": 16, "pcie_quant": "int8", "index_quant": "int8", "quest_alpha": 0.25, "successor_cofetch": true}'
```

## Upstream drift since the analysis doc

The analysis (`docs/summaries/analysis-oasiskv-serving-integration.md`) named files that upstream has since moved or split. This patch targets the real paths:

| Analysis name | Path at the target SHA |
|---|---|
| `server_args.py` (flag) | `arg_groups/fields/memory.py` (fields) + `arg_groups/hisparse_hook.py` / `arg_groups/overrides.py` (validation) |
| `model_runner_kv_cache_mixin.py` | `mem_cache/kv_cache_configurator.py` (pool + allocator construction) |
| `cuda_graph_runner.py` | `model_executor/runner/decode_cuda_graph_runner.py` |
| `scheduler_output_processor_mixin.py` | `managers/scheduler_components/batch_result_processor.py` + `request_retirer.py` |
| `forward_batch_info.py` | no change needed: `ForwardBatch.req_pool_indices_cpu` exists; the replay view already carries `num_padding` |
| `init_forward_metadata_capture_cuda_graph` / `_replay_cuda_graph` | removed from the ABC; the contract is now `init_forward_metadata_out_graph(fb, in_capture)` + `init_forward_metadata_in_graph(fb)`. The backend implements both and keeps the legacy two as shims. |

## New files (copied verbatim from `integrations/sglang/`, relative imports made absolute)

| In-tree path | Source | Role |
|---|---|---|
| `srt/mem_cache/oasiskv_memory_pool.py` | `oasiskv_memory_pool.py` | `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `build_oasiskv_pool` |
| `srt/managers/oasiskv_coordinator.py` | `oasiskv_coordinator.py` | staging, tail rotation, `bg_stream` lookahead, release, spec commit, warmup reset |
| `srt/layers/attention/oasiskv_backend.py` | `oasiskv_backend.py` | `OasisKVAttnBackend` |

## Surgical edits to existing files (in `python/sglang/srt/`)

1. **`arg_groups/fields/memory.py`**, after `hisparse_config`: adds `enable_oasiskv: bool = False` and `oasiskv_config: Optional[str]` (JSON keys `resident_tokens`, `sink_blocks`, `local_blocks`, `transfer_cap_c`, `pcie_quant`, `gqa_reduce`, `max_draft_tokens`; unknown keys are rejected).
2. **`arg_groups/hisparse_hook.py`**: appends `validate_oasiskv()`, which requires:
   - **`--disable-radix-cache`**. Lookahead rewrites each head's slice of a request's pages in place, so a shared radix prefix page would be corrupted for every other request reading it. This matches HiSparse.
   - `--attention-backend oasiskv` for prefill and decode, since the pool layout is OasisKV-specific.
   - not combined with `--enable-hisparse` or `--enable-mixed-chunk`.
   - linear speculation only (`--speculative-eagle-topk 1`).
3. **`arg_groups/overrides.py`**, after `_hisparse_validation`: registers `_oasiskv_validation` as a post-process pass.
4. **`layers/attention/attention_registry.py`**, before `flex_attention`: `@register_attention_backend("oasiskv")`, with a factory that lazy-imports `OasisKVAttnBackend`.
5. **`mem_cache/kv_cache_configurator.py`**
   - `_build_token_to_kv_pool`, MHA branch (`follows_target_swa = …`): when `enable_oasiskv` and the runner is not a draft worker, it builds the pool with `build_oasiskv_pool(...)`. Physical pages are `max_total_num_tokens // page_size`, rows are `req_to_token.shape[0]`, and the logical space is `rows × max_context_len`. Otherwise it falls through to the unchanged `_build_mha_kv_pool`.
   - `_build_token_to_kv_pool_allocator`: if the pool has `is_oasiskv`, it constructs `OasisTokenToKVPoolAllocator(pool.logical_size, kvcache=pool)` ahead of the HiSparse branch.
6. **`model_executor/model_runner.py`**: adds `self.oasiskv_coordinator = None` next to `hisparse_coordinator`, adds `maybe_init_oasiskv_coordinator()` called right after `maybe_init_hisparse_coordinator()` (before CUDA graph capture, target only), and sizes `max_draft_tokens` from `--speculative-num-draft-tokens`.
7. **`model_executor/runner/decode_cuda_graph_runner.py`**, `build_replay_fb_view`: adds `req_pool_indices_cpu=getattr(forward_batch, "req_pool_indices_cpu", None)`. Replay-time tail rotation then reads host request ids without a device sync. The real batch size comes from the existing `num_padding`.
8. **`managers/scheduler.py`**: sets `self.oasiskv_coordinator` from the model runner after `init_hisparse_coordinator()` (the worker already exists at that point), registers `self.forward_stream` as its producer stream (release and admission wait on it, like HiSparse), and passes it to `RequestRetirer` and `SchedulerBatchResultProcessor`. Before the HiSparse decode transition it calls `oasiskv_coordinator.move_ready_reqs()` each loop to reclaim surplus staging pages.
9. **`managers/scheduler_components/batch_result_processor.py`**: new optional dataclass field `oasiskv_coordinator`. When a prefill completes, it queues `admit_request_into_staging(req)` next to HiSparse's call.
10. **`managers/scheduler_components/request_retirer.py`**: new optional ctor arg. `release_request(req)` is called on finish/abort (before `release_kv_cache`) and on retract.
11. **`speculative/eagle_worker_common.py`** (`run_eagle_verify`), after the HiSparse commit: `oasiskv.commit_spec_accept_tokens(req_pool_indices, accept_lens)`. Only verified tokens reach pages, the host tier and `k_min`/`k_max`.

## Runtime contract (what each hook does)

| Hook | OasisKV behaviour |
|---|---|
| `forward_extend` (prefill, chunked OK) | Writes KV through `set_kv_buffer` into staging pages (one physical page per logical page), then runs dense causal attention over them. |
| Prefill completion → `admit_request_into_staging` | On `staging_stream`: copies staged KV to pinned host (INT8 + FP32 scales optionally), computes Quest `k_min`/`k_max`, seeds the W-slot working set (sink / sparse / local ring / tail, identical to `TieredKVPool.prefill_layer`), keeps W pages as `block_table[row]` and queues the surplus for freeing. |
| `init_forward_metadata_out_graph` (decode) | Host only: makes the stream wait on any pending staging event of the batch's rows, rotates the tail at block boundaries (flush the full block to host, move it into the local ring, bind a fresh tail), and fills static `rows/positions/active/step` buffers. Padding rows point at the dummy row. With `in_capture=True` it snapshots the dummy row and sink page instead. |
| `init_forward_metadata_in_graph` | Graph-recordable: builds the shared page list, `slot_valid`, `last_page_len` and key mask into static buffers. |
| `forward_decode` | Waits on this layer's previous prefetch, appends the token to the tail slot (`k_min`/`k_max` updated in-graph), attends over the W shared pages, then forks Quest score → head-wise delta select / capped LRS eviction → host→page gather onto `bg_stream`. Capture uses dedicated graph-only events and joins `bg_stream` on the last layer. |
| `forward_extend` in `TARGET_VERIFY` | Attends over `[resident pages, draft KV]` (causal among drafts) and stashes draft KV in scratch. No pool mutation. |
| `on_after_cuda_graph_warmup` | Restores the dummy row, sink page and step counter, so warmup leaves the pool bit-identical. |
| `release_request` | Finish, abort or retract: drains the staging entry, waits for prefetches, returns W pages and resets the row's tables. Logical locs are freed by SGLang's normal `release_kv_cache` → `allocator.free`. |

## Verified locally (CPU, no SGLang install)

`tests/test_sglang_oasiskv.py` checks five things:

- decode outputs and head-wise tables match native `oasiskv.TieredKVPool` step by step, for mixed dense, sparse and dense→sparse requests on shuffled, non-contiguous pages, with and without INT8;
- every head's slice of every shared page holds exactly the block its table names;
- the full allocate / chunked prefill / decode / finish / retract / reuse lifecycle leaves no page leaks;
- warmup leaves the pool bit-identical;
- unverified draft tokens never reach the pool, and parity holds against OasisKV's `extra_causal` verification.

## Not yet validated (GPU bring-up checklist)

1. **No end-to-end SGLang run yet.** `OasisMHATokenToKVPool` implements the KVCache surface OasisKV needs, but it does not inherit SGLang's `KVCache`/`MHATokenToKVPool`. Generic code that reads e.g. `layer_router`, `get_kv_size_bytes`, or the memory-saver hooks will need those attributes added (or the class rebased onto `MHATokenToKVPool` in-tree). Expect the first launch to surface these.
2. **Decode kernel.** The backend uses the exact PyTorch SDPA paged reference. The production kernel is FlashInfer `BatchDecodeWithPagedKVCacheWrapper(kv_layout="HND", use_cuda_graph=True)` over `(k_buffer[l], v_buffer[l])`. The host can compute the per-row page count as `min(ceil(len/B), W)`, so `kv_indptr` is planned out of graph. `kv_indices` are the occupied slots' pages in slot order (the tail is always last) and `kv_last_page_len` comes from the metadata.
3. **UVA alias.** Host-tier reads and writes on CUDA go through a `__cuda_array_interface__` alias of pinned memory (`cudaHostGetDevicePointer` via `oasiskv.uva_gather`), so the gather is plain PyTorch indexing and graph-capturable. This needs a check on L4. A fused paged-HND variant of `uva_gather` (in `src/oasiskv/`, another lane's file) would cut the gather to one kernel.
4. **Multi-TP staging readiness.** `move_ready_reqs` polls events per rank. It only frees pages, since decode readiness is enforced GPU-side by `wait_staging`, but TP ranks should still agree via an all-reduce as HiSparse does.
5. **Host syncs.** Tail rotation (dense mode reads two table entries via `.item()` at block boundaries only) and the spec commit (`accept_lens.tolist()` once per verify) are deliberate host reads.
6. **Draft worker.** Excluded (as in HiSparse); the draft model keeps its own normal KV pool.
7. **EAGLE alignment.** The commit assumes the target-verify input rows are `[last committed token, draft_1, …]` and that `accept_lens` counts the tokens whose KV becomes committed (`new_seq_lens = seq_lens + accept_lens`). Confirm this on GPU for EAGLE v2 / overlap-spec before trusting spec outputs.
8. **Allocator bookkeeping.** Free lists are Python lists, so allocator ops read page ids on the host (a sync per extend, decode-page or free call, and one per admission on the staging stream). If scheduler overhead shows up, move to device free-page tensors like `PagedTokenToKVPoolAllocator`.
