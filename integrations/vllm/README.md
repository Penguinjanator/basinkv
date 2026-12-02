# BasinKV (`oasiskv`) for vLLM V1

This package completes BasinKV's serving engine triad alongside [`integrations/sglang/`](../sglang/README.md) and [`integrations/llamacpp/`](../llamacpp/README.md). It ships two complementary vLLM V1 integration modes with zero duplicated CUDA kernels and a single shared `OKVP1` compressed checkpoint format (`src/oasiskv/prefix_cache.py`). For v0.1 compatibility, Python imports, plugin entry points, and config keys retain the `oasiskv` namespace.

- **All serving engines:** [`../README.md`](../README.md)
- **Supported models:** [`../../docs/SUPPORTED_MODELS.md`](../../docs/SUPPORTED_MODELS.md)
- **Tuning, tradeoffs, and current limits:** [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md)
- **Repository overview:** [`../../README.md`](../../README.md)

| Mode | Upstream vLLM Fork Needed? | What It Gives You | Entrypoint |
| --- | --- | --- | --- |
| **Mode 1: Zero-Fork Plugin (`OasisKVConnector`, `SupportsHMA`)** | **None** (unmodified vLLM V1, verified live on v0.19.1 and v0.34.0) | Tier-2 DDR5 RAM LRU + Tier-3 4 KB-aligned NVMe `OKVP1` prefix cache for single-group and multi-group HMA (Full + SWA: Gemma 3, Gemma 4 `D = 512` + `D = 256`, gpt-oss; and Recurrent `MambaSpec` + Full: Granite-4.0-H Mamba2, Qwen3.5/3.6/3.8 GDN) with `INT8` (recommended default), `WHT-INT4` (`1.94x-1.97x` smaller on disk vs `INT8`), or uncompressed BF16 (`none`) for attention KV and lossless exact-boundary checkpoints for recurrent states. Supports legacy 5D, vLLM `0.34.0` 4D `[B, H, N, C]` attention views, and tuple or packed 2D/3D/4D `LBNHC` `MambaSpec` tensors. | `--kv-transfer-config` with `kv_connector="OasisKVConnector"` |
| **Mode 2: Full O(1)-VRAM Sparse Decode (`OasisVllmAttentionBackend`)** | Minimal 3-point V1 hook (see below) | Capped `W`-page GPU working set, Quest `INT8` (`alpha=0.25`) or `SphereIndex` `INT4` + async `bg_stream` lookahead prefetch, lazy `INT8`/`WHT-INT4`/`none` pinned host slabs, broad-model features (`D = 512`, `scaling = 1.0`, `logits_soft_cap`, learned `sinks`, SWA attention, `layer_id_map`), streaming prefill, and Tier-3 session spill/restore | `register()` (`vllm.general_plugins`) + `--attention-backend CUSTOM` |

---

## Module Layout

The runtime code lives in [`src/oasiskv/integrations/vllm/`](../../src/oasiskv/integrations/vllm/) and ships in the wheel as `oasiskv.integrations.vllm`. The `.py` files in this directory are repo-only back-compat shims for `integrations.vllm.*` imports.

- [`__init__.py`](../../src/oasiskv/integrations/vllm/__init__.py): Public exports + re-entrant `register()` plugin hook for `vllm.general_plugins`. It always calls `KVConnectorFactory.register_connector("OasisKVConnector", ...)`; it claims `AttentionBackendEnum.CUSTOM` for Mode 2 only with `OASISKV_REGISTER_CUSTOM_BACKEND=1`. Its status dict reports `registered: True` only when vLLM's factory accepted the connector.
- [`oasiskv_config.py`](../../src/oasiskv/integrations/vllm/oasiskv_config.py): `OasisVllmConfig` merging `OASISKV_VLLM_CONFIG` (JSON or `k=v`) with `kv_connector_extra_config`, validating sparse working-set bounds, quantization modes, and `cache_mode` invariants.
- [`oasiskv_connector.py`](../../src/oasiskv/integrations/vllm/oasiskv_connector.py): `OasisKVConnector(KVConnectorBase_V1, SupportsHMA)` implementing the full vLLM V1 scheduler + worker lifecycle (`get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`, `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`, `get_finished`, `get_transfer_results`, `request_finished_all_groups`). Supports single-group and multi-group HMA (Full + SWA, per-group `g0..gN` caches, `UniformTypeKVCacheSpecs`, exact SWA window boundaries, `null_block` protection), both 5D `(2, P, ...)` and vLLM `0.34.0` 4D `[P, H, B, 2*D]` / `[P, 2*H, B, D]` views, sub-prefix slicing, and read-only PP/cross-process NVMe discovery.
- [`oasiskv_backend.py`](../../src/oasiskv/integrations/vllm/oasiskv_backend.py): `OasisVllmAttentionBackend` (`get_name() == "CUSTOM"`), `OasisVllmAttentionMetadataBuilder`, `OasisVllmAttentionImpl`, and `OasisVllmCoordinator`. Reuses `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `OasisKVCoordinator`, `wht_int4_kv.py`, `sphere_index_cuda.py`, `selector.py`, and `prefix_cache.py` directly.

---

## Mode 1: Zero-Fork Compressed Prefix Cache (`KVConnectorBase_V1`)

Install the package into the vLLM environment (`pip install basinkv`, `pip install git+https://github.com/zellige-ai/basinkv.git`, or `pip install -e .` from a checkout), then launch an **unmodified** `vllm serve` with `--no-enable-prefix-caching` and `--kv-transfer-config`. The `vllm.general_plugins` entry point registers `OasisKVConnector` by name in every vLLM process, so no `kv_connector_module_path` or `PYTHONPATH` is needed.

**Source checkout without installing:** vLLM only sees the `vllm.general_plugins` entry point after `pip install`. Without it, put `src/` on `PYTHONPATH` and add `"kv_connector_module_path": "oasiskv.integrations.vllm.oasiskv_connector"` to `--kv-transfer-config`. The legacy `integrations.vllm.oasiskv_connector` path still resolves from the repository root (with `.` on `PYTHONPATH`) through a repo-only shim that is not in the wheel.

**ROCm:** Mode 1 is expected to work through the PyTorch fallbacks (WHT-INT4 never JIT-builds CUDA kernels on HIP builds) but has not been run on AMD hardware; prefer `"pcie_quant": "int8"` there. Mode 2 is NVIDIA-only and fails at startup with a clear error on ROCm.

**Precision choice for Mode 1:** `"pcie_quant": "int8"` is the recommended quality setting (halves RAM and NVMe footprint vs BF16). Set `"pcie_quant": "wht_int4"` for maximum compression (`1.94x` smaller on disk vs `int8` and `1.36x` faster NVMe loads on `Qwen3-8B`), or `"none"` for uncompressed BF16 when host RAM/NVMe is abundant. Pass it explicitly: the code defaults in `OasisVllmConfig` are `pcie_quant = "wht_int4"` and `cache_mode = "ram"`.

**Model coverage for Mode 1:** dense models (single KV group) work on any verified version. Multi-group Full + SWA models (`SupportsHMA`) are live-verified on vLLM `0.34.0` with Gemma 3 4B and Gemma 4 26B-A4B (`D = 512`), and architecturally supported for gpt-oss and Gemma 4 E4B. Multi-group Recurrent + Full hybrids (`MambaSpec`: Mamba2 / GDN) are live-verified on unmodified vLLM `0.34.0` with `ibm-granite/granite-4.0-h-micro` (9 Mamba2 groups + 1 FullAttention group, both `mamba_cache_mode="none"` and `"align"`, exact token-ID parity and `0.0` Layer 0 `conv_state` diff) and architecturally supported for Qwen3.5/3.6/3.8 and Nemotron-H. MLA and unknown non-`MambaSpec` KV groups are rejected at init.

### 1. Two-Tier Mixed RAM LRU <-> NVMe Spill (`cache_mode="mixed"`, recommended)

Hot prefixes serve from DDR5 RAM; LRU evictions spill atomically to 4 KB-aligned `OKVP1` files on NVMe outside the cache lock:

```bash
vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "mixed",
      "pcie_quant": "int8",
      "prefix_cache_dir": "/nvme/oasiskv_vllm",
      "prefix_cache_ram_gb": 8,
      "prefix_cache_nvme_gb": 256,
      "prefix_cache_min_blocks": 4
    }
  }'
```

### 2. Pure DDR5 RAM LRU (`cache_mode="ram"`)

For single-rank `cache_mode="ram"` in vLLM V1, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` so scheduler and worker share the process-local RAM LRU:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "ram",
      "pcie_quant": "int8",
      "prefix_cache_ram_gb": 16,
      "prefix_cache_min_blocks": 4
    }
  }'
```

### 3. Pure NVMe Tier-3 (`cache_mode="nvme"`, `WHT-INT4` vs `INT8`)

`WHT-INT4` cuts NVMe `OKVP1` file size and PCIe/SSD bandwidth by `1.94x` to `1.97x` compared to `INT8` (`3.76x` to `3.88x` vs BF16):

```bash
# High-compression WHT-INT4 (~132 B/tok/layer/head at D=256)
vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "nvme",
      "pcie_quant": "wht_int4",
      "prefix_cache_dir": "/nvme/oasiskv_vllm_wht",
      "prefix_cache_nvme_gb": 256,
      "prefix_cache_min_blocks": 4
    }
  }'

# Quality default INT8 (~260 B/tok/layer/head at D=256)
vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "nvme",
      "pcie_quant": "int8",
      "prefix_cache_dir": "/nvme/oasiskv_vllm_int8",
      "prefix_cache_nvme_gb": 256
    }
  }'
```

### 4. Multi-Group SWA Models (`SupportsHMA`, vLLM `0.34.0`)

The live Gemma 4 26B-A4B and Gemma 3 4B runs used pure NVMe with both `int8` and `wht_int4`. Each KV group (`g0..gN`) is cached and restored atomically:

```bash
vllm serve google/gemma-4-26B-A4B-it \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cache_mode": "nvme",
      "pcie_quant": "wht_int4",
      "prefix_cache_dir": "/nvme/oasiskv_vllm_gemma4",
      "prefix_cache_nvme_gb": 64
    }
  }'
```

### 5. Disabled (`cache_mode="off"`)

```bash
OASISKV_VLLM_CONFIG='{"cache_mode":"off"}' \
vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_role": "kv_both"
  }'
```

> **Notes on CUDA Graphs, Async Loading & Multi-Rank TP/PP in Mode 1:**
> - Because vLLM V1's `KVConnectorBase_V1` invokes Python `wait_for_layer_load()` / `save_kv_layer()` per attention layer, `OasisKVConnector.requires_piecewise_for_cudagraph()` returns `True`, so vLLM automatically selects `PIECEWISE` CUDA graphs for safety.
> - With `async_load=True`, NVMe reads and CRC checks run inside `start_load_kv()`, while H2D copies and dequantization run asynchronously on the load CUDA stream and are reported done via `get_finished()` only once the CUDA events complete.
> - When `tp_size > 1` or `pp_size > 1`, each rank includes `(tp_rank, tp_size, pp_rank, pp_size)` in its `config_sig` and stores `.okvp1` shards under `<prefix_cache_dir>/tp<r>_pp<p>/` so ranks never overwrite each other. Use `cache_mode="nvme"` or `"mixed"` for multi-process TP/PP (`mixed` forces write-through to NVMe when `world_size > 1` or `share_process_cache=False`, and `cache_mode="ram"` is rejected when `tp_size * pp_size > 1` because the scheduler cannot observe worker-local RAM).

---

## Mode 2: Full O(1)-VRAM Sparse Decode (`OasisVllmAttentionBackend`)

Mode 2 brings BasinKV's full capped `W`-page GPU working set (`resident_tokens=2048`, or `4096` for pure full-attention models), Quest `INT8` (`alpha=0.25`) or `SphereIndex` `INT4` block scoring, async `bg_stream` lookahead prefetch, lazy `INT8`/`WHT-INT4`/`none` pinned host slabs, and Tier-3 session spill/restore into vLLM V1. `OasisVllmAttentionBackend.supports_kv_connector()` returns `False` because Mode 2 manages its own capped `W`-page pool and integrated `OasisPrefixCache`.

### Plugin Entry Point

Already registered in [`pyproject.toml`](../../pyproject.toml):

```toml
[project.entry-points."vllm.general_plugins"]
oasiskv = "oasiskv.integrations.vllm:register"
```

vLLM has a single `CUSTOM` attention-backend slot, so `register()` only claims it when `OASISKV_REGISTER_CUSTOM_BACKEND=1` is set (Mode 1 users leave it unset).

Configure via `OASISKV_VLLM_CONFIG` and select `--attention-backend CUSTOM` (shown with the recommended `int8` + Quest `alpha=0.25` quality default; swap to `"index_quant": "sphere_int4", "pcie_quant": "wht_int4"` for the high-compression tier):

```bash
OASISKV_VLLM_CONFIG='{
  "resident_tokens": 4096,
  "sink_blocks": 4,
  "local_blocks": 8,
  "transfer_cap_c": 8,
  "index_quant": "int8",
  "quest_alpha": 0.25,
  "pcie_quant": "int8",
  "lazy_host_slabs": true,
  "cache_mode": "mixed",
  "prefix_cache_dir": "/nvme/oasiskv_sparse",
  "prefix_cache_ram_gb": 8,
  "prefix_cache_nvme_gb": 128
}' \
OASISKV_REGISTER_CUSTOM_BACKEND=1 vllm serve Qwen/Qwen3-8B \
  --attention-backend CUSTOM \
  --no-enable-prefix-caching
```

### Exact Minimal Upstream Hook Points for Mode 2 on Live vLLM V1

Unlike Mode 1 (zero-fork), achieving true O(1)-VRAM per request in vLLM V1 requires 3 small hooks in upstream vLLM (analogous to SGLang's HiSparse PR `#20343` and upstream vLLM's own `HiSparse` design):

1. **`vllm/v1/core/kv_cache_manager.py` (`KVCacheManager` / `SingleTypeKVCacheManager`)**:
   - Decouple logical sequence length from physical GPU block leases so a request past `W = resident_tokens // block_size` blocks stops consuming GPU blocks from `BlockPool` (mirroring vLLM's `HiSparseResidentManager` and SGLang's `OasisTokenToKVPoolAllocator.alloc_decode`).
   - Disable vLLM's GPU-side `AutomaticPrefixCaching` (`--no-enable-prefix-caching`) when Mode 2 is active so per-head in-place GPU working-set swaps never mutate shared GPU prefix blocks; BasinKV's `OasisPrefixCache` handles prefix caching cleanly in host RAM / NVMe.
2. **`vllm/v1/worker/gpu_model_runner.py` (`GPUModelRunner`)**:
   - Construct one `OasisVllmCoordinator` during `initialize_kv_cache()` and call `set_active_vllm_coordinator(coord)`.
   - Forward request lifecycle events (`register_request` on new request, `finalize_prefill` when `num_computed_tokens == num_prompt_tokens`, `finish_request` on finished/preempted requests) and pass `req_ids` on `CommonAttentionMetadata`.
   - Call `coord.on_after_cuda_graph_warmup()` after `capture_model()` finishes warmup so the dummy row and padding sink page are restored cleanly.
3. **`torch.compile` custom op boundary (`vllm/v1/attention/ops/` or `--enforce-eager` / `CompilationMode.VLLM_COMPILE` with `custom_ops`)**:
   - In vLLM V1, `Attention.forward` is already opaque to `torch.compile` via `torch.ops.vllm.unified_attention_with_output`, so `OasisVllmAttentionImpl.forward` executes outside Inductor tracing and captures cleanly into `UNIFORM_SINGLE_TOKEN_DECODE` CUDA graphs using `OasisKVCoordinator`'s dedicated `graph_fg_attn_done` / `graph_bg_join` events.

### Comparison Across the Serving Engine Triad

| Dimension | [`integrations/llamacpp/`](../llamacpp/README.md) | [`integrations/sglang/`](../sglang/README.md) | `integrations/vllm/` |
| --- | --- | --- | --- |
| Zero-fork compressed prefix cache | N/A (C++/CUDA patch) | Requires `apply_wiring.py` | **Yes: Mode 1 (`KVConnectorBase_V1`)** |
| Full O(1)-VRAM sparse decode | C++/CUDA `oasiskv_ggml_cuda.cu` | `OasisKVAttnBackend` + `apply_wiring.py` | Mode 2 (`OasisVllmAttentionBackend` + 3 hooks) |
| Quest `INT8` / `SphereIndex` + `INT8` / `WHT-INT4` | Native CUDA | `OasisMHATokenToKVPool` + `wht_int4_kv.py` | Mode 1: host KV only; Mode 2: full sparse pool |
| Persistent RAM / NVMe / Mixed cache | C++ `OKVS1` | `OasisPrefixCache` (`OKVP1`) | `OasisPrefixCache` (`OKVP1`, Mode 1 & Mode 2) |
| Decode CUDA Graph support | ggml CUDA graphs | Full decode + verify graphs | Mode 1: `PIECEWISE`; Mode 2: `UNIFORM_SINGLE_TOKEN_DECODE` |
