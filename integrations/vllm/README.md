# OasisKV for vLLM V1

This package completes the OasisKV serving engine triad alongside `integrations/sglang/` and `integrations/llamacpp/`. It ships two complementary vLLM V1 integration modes with zero duplicated CUDA kernels and a single shared `OKVP1` compressed checkpoint format (`src/oasiskv/prefix_cache.py`):

| Mode | Upstream vLLM Fork Needed? | What It Gives You | Entrypoint |
| --- | --- | --- | --- |
| **Mode 1: Zero-Fork Plugin (`OasisKVConnector`)** | **None** (runs on unmodified vLLM V1 v0.8–v0.11+) | Tier-2 DDR5 RAM LRU + Tier-3 4 KB-aligned NVMe `OKVP1` prefix cache with `WHT-INT4` (~4x vs BF16, ~2x vs INT8), `INT8`, or lossless (`none`) compression | `--kv-transfer-config` with `kv_connector="OasisKVConnector"` |
| **Mode 2: Full O(1)-VRAM Sparse Decode (`OasisVllmAttentionBackend`)** | Minimal 3-point V1 hook (see below) | Capped `W`-page GPU working set, `SphereIndex` INT4 + async `bg_stream` lookahead prefetch, lazy `WHT-INT4`/`INT8` pinned host slabs, streaming prefill, and Tier-3 session spill/restore | `register()` (`vllm.general_plugins`) + `--attention-backend CUSTOM` |

---

## Module Layout

- `integrations/vllm/__init__.py`: Public exports + re-entrant `register()` plugin hook for `vllm.general_plugins` (`register_backend("OASISKV", ...)` and `KVConnectorFactory.register_connector("OasisKVConnector", ...)`).
- `integrations/vllm/oasiskv_config.py`: `OasisVllmConfig` merging `OASISKV_VLLM_CONFIG` (JSON or `k=v`) with `kv_connector_extra_config`, validating sparse working-set bounds, quantization modes, and `cache_mode` invariants.
- `integrations/vllm/oasiskv_connector.py`: `OasisKVConnector(KVConnectorBase_V1)` implementing the full vLLM V1 scheduler + worker lifecycle (`get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`, `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`, `get_finished`). Supports both vLLM NHD `(2, P, B, H, D)` and HND `(2, P, H, B, D)` paged KV layouts, sub-prefix slicing, and cross-process NVMe discovery.
- `integrations/vllm/oasiskv_backend.py`: `OasisVllmAttentionBackend`, `OasisVllmAttentionMetadataBuilder`, `OasisVllmAttentionImpl`, and `OasisVllmCoordinator`. Reuses `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `OasisKVCoordinator`, `wht_int4_kv.py`, `sphere_index_cuda.py`, `selector.py`, and `prefix_cache.py` directly.

---

## Mode 1: Zero-Fork Compressed Prefix Cache (`KVConnectorBase_V1`)

Ensure the repository root (and `src/`) are on `PYTHONPATH`, then launch an **unmodified** `vllm serve` with `--kv-transfer-config`.

### 1. Pure DDR5 RAM LRU (`cache_mode="ram"`, `WHT-INT4`)

```bash
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "ram",
      "pcie_quant": "wht_int4",
      "prefix_cache_ram_gb": 16,
      "prefix_cache_min_blocks": 4
    }
  }'
```

### 2. Pure NVMe Tier-3 (`cache_mode="nvme"`, 0 GiB RAM cache, `WHT-INT4` vs `INT8`)

`WHT-INT4` cuts NVMe `OKVP1` file size and PCIe/SSD bandwidth by ~2.0x compared to `INT8` (~3.88x vs BF16 at `D=256`):

```bash
# WHT-INT4 (~132 B/tok/layer/head at D=256)
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "nvme",
      "pcie_quant": "wht_int4",
      "prefix_cache_dir": "/nvme/oasiskv_vllm",
      "prefix_cache_nvme_gb": 256,
      "prefix_cache_min_blocks": 4
    }
  }'

# INT8 (~260 B/tok/layer/head at D=256)
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "nvme",
      "pcie_quant": "int8",
      "prefix_cache_dir": "/nvme/oasiskv_vllm_int8",
      "prefix_cache_nvme_gb": 256
    }
  }'
```

### 3. Two-Tier Mixed RAM LRU <-> NVMe Spill (`cache_mode="mixed"`)

Hot prefixes serve from DDR5 RAM; LRU evictions spill atomically to 4 KB-aligned `OKVP1` files on NVMe outside the cache lock:

```bash
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "mixed",
      "pcie_quant": "wht_int4",
      "prefix_cache_dir": "/nvme/oasiskv_vllm",
      "prefix_cache_ram_gb": 8,
      "prefix_cache_nvme_gb": 256,
      "prefix_cache_min_blocks": 4
    }
  }'
```

### 4. Disabled (`cache_mode="off"`)

```bash
OASISKV_VLLM_CONFIG='{"cache_mode":"off"}' \
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
    "kv_role": "kv_both"
  }'
```

> **Note on CUDA Graphs, Async Loading & Multi-Rank TP/PP in Mode 1:**
> - Because vLLM V1's `KVConnectorBase_V1` invokes Python `wait_for_layer_load()` / `save_kv_layer()` per attention layer, `OasisKVConnector.requires_piecewise_for_cudagraph()` returns `True`, so vLLM automatically selects `PIECEWISE` CUDA graphs for safety.
> - With `async_load=True`, NVMe reads and CRC checks run inside `start_load_kv()`, while H2D copies and dequantization run asynchronously on the load CUDA stream and are reported done via `get_finished()` only once the CUDA events complete.
> - When `tp_size > 1` or `pp_size > 1`, each rank includes `(tp_rank, tp_size, pp_rank, pp_size)` in its `config_sig` and stores `.okvp1` shards under `<prefix_cache_dir>/tp<r>_pp<p>/` so ranks never overwrite each other. Use `cache_mode="nvme"` or `"mixed"` for multi-process TP/PP (`mixed` forces write-through to NVMe when `world_size > 1` or `share_process_cache=False`, and `cache_mode="ram"` is rejected when `tp_size * pp_size > 1` because the scheduler cannot observe worker-local RAM).

---

## Mode 2: Full O(1)-VRAM Sparse Decode (`OasisVllmAttentionBackend`)

Mode 2 brings OasisKV's full capped `W`-page GPU working set (`resident_tokens=2048`), `SphereIndex` INT4 block scoring, async `bg_stream` lookahead prefetch, lazy `WHT-INT4`/`INT8` pinned host slabs, and Tier-3 session spill/restore into vLLM V1. `OasisVllmAttentionBackend.supports_kv_connector()` returns `False` because Mode 2 manages its own capped `W`-page pool and integrated `OasisPrefixCache`.

### Plugin Entry Point

Expose `integrations.vllm:register` in `pyproject.toml`:

```toml
[project.entry-points."vllm.general_plugins"]
oasiskv = "integrations.vllm:register"
```

Configure via `OASISKV_VLLM_CONFIG` and select `--attention-backend CUSTOM`:

```bash
OASISKV_VLLM_CONFIG='{
  "resident_tokens": 2048,
  "sink_blocks": 4,
  "local_blocks": 8,
  "transfer_cap_c": 4,
  "index_quant": "sphere_int4",
  "pcie_quant": "wht_int4",
  "lazy_host_slabs": true,
  "cache_mode": "mixed",
  "prefix_cache_dir": "/nvme/oasiskv_sparse",
  "prefix_cache_ram_gb": 8,
  "prefix_cache_nvme_gb": 128
}' \
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --attention-backend CUSTOM \
  --no-enable-prefix-caching
```

### Exact Minimal Upstream Hook Points for Mode 2 on Live vLLM V1

Unlike Mode 1 (zero-fork), achieving true O(1)-VRAM per request in vLLM V1 requires 3 small hooks in upstream vLLM (analogous to SGLang's HiSparse PR `#20343` and upstream vLLM's own `HiSparse` design):

1. **`vllm/v1/core/kv_cache_manager.py` (`KVCacheManager` / `SingleTypeKVCacheManager`)**:
   - Decouple logical sequence length from physical GPU block leases so a request past `W = resident_tokens // block_size` blocks stops consuming GPU blocks from `BlockPool` (mirroring vLLM's `HiSparseResidentManager` and SGLang's `OasisTokenToKVPoolAllocator.alloc_decode`).
   - Disable vLLM's GPU-side `AutomaticPrefixCaching` (`--no-enable-prefix-caching`) when Mode 2 is active so per-head in-place GPU working-set swaps never mutate shared GPU prefix blocks; OasisKV's `OasisPrefixCache` handles prefix caching cleanly in host RAM / NVMe.
2. **`vllm/v1/worker/gpu_model_runner.py` (`GPUModelRunner`)**:
   - Construct one `OasisVllmCoordinator` during `initialize_kv_cache()` and call `set_active_vllm_coordinator(coord)`.
   - Forward request lifecycle events (`register_request` on new request, `finalize_prefill` when `num_computed_tokens == num_prompt_tokens`, `finish_request` on finished/preempted requests) and pass `req_ids` on `CommonAttentionMetadata`.
   - Call `coord.on_after_cuda_graph_warmup()` after `capture_model()` finishes warmup so the dummy row and padding sink page are restored cleanly.
3. **`torch.compile` custom op boundary (`vllm/v1/attention/ops/` or `--enforce-eager` / `CompilationMode.VLLM_COMPILE` with `custom_ops`)**:
   - In vLLM V1, `Attention.forward` is already opaque to `torch.compile` via `torch.ops.vllm.unified_attention_with_output`, so `OasisVllmAttentionImpl.forward` executes outside Inductor tracing and captures cleanly into `UNIFORM_SINGLE_TOKEN_DECODE` CUDA graphs using `OasisKVCoordinator`'s dedicated `graph_fg_attn_done` / `graph_bg_join` events.

### Comparison Across the Serving Engine Triad

| Dimension | `integrations/llamacpp/` | `integrations/sglang/` | `integrations/vllm/` |
| --- | --- | --- | --- |
| Zero-fork compressed prefix cache | N/A (C++/CUDA fork patch) | Requires SGLang wiring patch | **Yes — Mode 1 (`KVConnectorBase_V1`)** |
| Full O(1)-VRAM sparse decode | C++/CUDA `oasiskv_ggml_cuda.cu` | `OasisKVAttnBackend` + 8-file wiring patch | Mode 2 (`OasisVllmAttentionBackend` + 3 hooks) |
| `SphereIndex` INT4 + `WHT-INT4` | Native CUDA | `OasisMHATokenToKVPool` + `wht_int4_kv.py` | Reuses `OasisMHATokenToKVPool` + `wht_int4_kv.py` |
| `OKVP1` RAM / NVMe / Mixed cache | C++ `OKVP1` | `OasisPrefixCache` | `OasisPrefixCache` (Mode 1 & Mode 2) |
| Decode CUDA Graph support | ggml CUDA graphs | Full decode + verify graphs | Mode 1: `PIECEWISE`; Mode 2: `UNIFORM_SINGLE_TOKEN_DECODE` |
