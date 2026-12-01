# OasisKV Serving Engine Triad (`llama.cpp`, `SGLang`, `vLLM V1`)

This directory houses OasisKV's three serving engine integrations, all sharing the same core algorithmic primitives (`SphereIndex` INT4 WHT, `WHT-INT4` / `INT8` host KV compression, capped `W`-block GPU working sets, and 4 KB-aligned `OKVP1` / `OKVS1` tiered prefix caches).

---

## Unified Feature Matrix

| Capability | `integrations/llamacpp/` | `integrations/sglang/` | `integrations/vllm/` Mode 1 (`OasisKVConnector`) | `integrations/vllm/` Mode 2 (`OasisVllmAttentionBackend`) |
|---|---|---|---|---|
| **Upstream fork / patch required?** | Yes — pinned `llamacpp_wiring.patch` (`ca123ba76`) | Yes — `sglang_wiring.diff` (`a3f0bff5`) | **None (zero-fork plugin, vLLM v0.8–v0.11+)** | Minimal 3-hook V1 patch (documented in `vllm/README.md`) |
| **O(1) GPU KV VRAM (`W`-page cap)** | Yes (contiguous hot slab, unmodified `ggml_flash_attn_ext`) | Yes (`OasisMHATokenToKVPool`, FlashInfer HND TC) | No (uses vLLM GPU pool; offloads prefix cache to RAM/NVMe) | Yes (reuses `OasisMHATokenToKVPool` + FlashInfer HND) |
| **`cache_mode` (`off \| ram \| nvme \| mixed`)** | All 4 (`OKVS1` prompt cache + O(1) fast-save) | All 4 (`OKVP1` + block sub-prefix + session spill) | All 4 (`OKVP1` + TP/PP per-rank dirs + cross-process rescan) | All 4 (`OKVP1` + Tier-3 `spill_session` / `restore_session`) |
| **`pcie_quant` (`none \| int8 \| wht_int4`)** | `int8`, `wht_int4` (`--oasiskv-kv-quant`) | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` |
| **`SphereIndex` INT4 WHT** | Native CUDA (`--oasiskv-index sphere --oasiskv-beta 0.10`) | Fused CUDA (`index_quant="sphere_int4"`) | N/A (dense GPU decode) | Fused CUDA (`index_quant="sphere_int4"`) |
| **Hybrid GDN/Mamba + Full-Attn** | Yes (`llama_memory_hybrid` untouched `mem_recr`) | Yes (`HybridLinearKVPool` + `HybridLinearAttnBackend`) | Single KV group only (rejects multi-group HMA explicitly) | Single KV group (extensible via `HybridLinear` router) |
| **MTP / Speculative Decoding** | Rejected explicitly (`--oasiskv`) | Yes — Hybrid `NEXTN` MTP + Static Draft Ring + FlashInfer verify | Supported by upstream vLLM | Planned (follows SGLang verify path) |
| **CUDA Graphs** | Full decode CUDA graphs (`use_uva_ == true`, 0 invalidations) | Full decode + verify CUDA graphs | `PIECEWISE` (`requires_piecewise_for_cudagraph() == True`) | `UNIFORM_SINGLE_TOKEN_DECODE` (static metadata buffers) |
| **Multi-User Concurrency** | Single-sequence (`-np 1`) | Full batched ragged serving (`B=16 × 64K = 1.024M` verified) | Full vLLM V1 continuous batching + TP/PP | Full vLLM V1 continuous batching |
| **Verified Test Coverage** | 18/18 CUDA tests (`test_oasiskv_ggml.cu`) + live `llama-server` | 695/695 A100 CUDA tests + live `sglang.Engine` | 44/44 unit tests + **6/6 live A100 `vllm serve`** (`bench_vllm_live.py`, §8.18C) | Included in `test_vllm_oasiskv.py` + `bench_vllm_live.py --mock` |

---

## 1. `llama.cpp` Setup, CLI Flags & Upstream PR Packaging

Detailed architecture and memory budgets: [`integrations/llamacpp/README.md`](llamacpp/README.md).

### Installation & Patch Application

```bash
# Pinned upstream commit: ca123ba76311290ec6ab041dd2058fed8d9f03d2
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout ca123ba76311290ec6ab041dd2058fed8d9f03d2

# Verify cleanly before applying
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp --check-only

# Apply llamacpp_wiring.patch and copy oasiskv_ggml.{h,cu} into ggml/src/ggml-cuda/
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp

# Build CUDA binaries (80=A100, 89=L4/RTX 4090, 120=RTX 5090)
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-cli llama-bench llama-server -j
```

### Complete CLI Flag Reference (`llama-cli`, `llama-server`, `llama-bench`)

| Flag | Default | Description |
|---|---|---|
| `--oasiskv` / `--no-oasiskv` | OFF | Enable OasisKV sparse GPU hot-slab + pinned host KV (`llama-bench`: `--oasiskv 0\|1`). |
| `--oasiskv-index {quest,sphere}` | `quest` | GPU block index: `quest` (INT8 Shrunk-Box) or `sphere` (`SphereIndex` INT4 WHT, `3.82×` smaller). |
| `--oasiskv-beta F` | `0.10` | `SphereIndex` Euclidean radius weight `beta >= 0`. |
| `--oasiskv-kv-quant {int8,wht_int4}` | `int8` | Pinned host KV & `OKVS1` snapshot quantization (`wht_int4` is `1.94×` smaller than `int8`). |
| `--oasiskv-resident N` | `2048` | Fixed GPU hot-slab capacity `W * B` tokens (must be a multiple of `256`). |
| `--oasiskv-cap N` | `4` | Max admitted blocks per KV head per decode step (`C`). |
| `--oasiskv-alpha F` | auto (`-1`) | Shrunk-Box Quest alpha in `[0, 1]` (auto: `0.25` for `D >= 256`, `1.0` for `D < 256`). |
| `--oasiskv-cache-mode {off,ram,nvme,mixed}` | `off` | Prompt cache tiering mode (`llama-server` / `llama-cli`). |
| `--oasiskv-cache-dir PATH` | — | Directory for 4 KB-aligned `OKVS1` NVMe cache files (required for `nvme` / `mixed`). |
| `--oasiskv-cache-ram-mb N` | `0` | DDR5 RAM LRU prompt cache budget in MiB. |
| `--oasiskv-cache-nvme-mb N` | `0` | NVMe SSD prompt cache budget in MiB. |

### Upstream PR Packaging Checklist (`ggml-org/llama.cpp`)

1. **Zero external deps & zero warnings:** `oasiskv_ggml.h` + `oasiskv_ggml_cuda.cu` have zero PyTorch/CUB/Thrust/cuBLAS dependencies and compile with `-Wall -Wextra` at 0 warnings on CUDA and `-DGGML_CUDA=OFF` CPU builds.
2. **Default-OFF isolation:** Keep `--oasiskv` default OFF so unmodified `llama.cpp` paths have zero overhead; all unsupported topologies (multi-seq `n_seq_max > 1`, SWA, MLA, DSA, MTP) fail loudly at init.
3. **Standalone verification artifact:** Include `make ARCH=sm_80 test` (`integrations/llamacpp/test_oasiskv_ggml.cu`) and `llama-bench` parity commands in the PR description.
4. **Refresh patch on rebase:** After rebasing `/tmp/llama.cpp` to a newer upstream commit, regenerate `integrations/llamacpp/llamacpp_wiring.patch` (excluding `oasiskv_ggml.*`) and update `PINNED_COMMIT` in `apply_llamacpp_wiring.py`.

---

## 2. SGLang Setup, Config Schema & Upstream PR Packaging

Detailed file-by-file hook notes: [`integrations/sglang/WIRING_PATCH.md`](sglang/WIRING_PATCH.md).

### Installation & Patch Application

```bash
# Pinned upstream commit: a3f0bff5babfe18d3862e134449cd8fd11fcb84a
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a

# Option A: apply the pre-generated unified diff
git -C /tmp/sglang apply --check "$(pwd)/integrations/sglang/sglang_wiring.diff"
git -C /tmp/sglang apply "$(pwd)/integrations/sglang/sglang_wiring.diff"

# Option B: retarget a newer SHA using exact-anchor script (fails loudly on drift)
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang

# Install core `oasiskv` package in editable mode so SGLang can import `oasiskv.*`
pip install -e .
```

### CLI Flags & `--oasiskv-config` JSON Keys

Required server flags: `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`.

| `--oasiskv-config` Key | Default | Description |
|---|---|---|
| `resident_tokens`, `sink_blocks`, `local_blocks`, `transfer_cap_c` | `2048`, `4`, `8`, `4` | Capped GPU working set (`W = resident_tokens // 16`) & per-step admission cap `C`. |
| `index_quant`, `sphere_beta`, `sphere_rope_dim`, `quest_alpha` | `"int8"`, `0.10`, auto, `1.0` | Block scorer (`"sphere_int4"`, `"int8"`, `"none"`). Use `"sphere_int4"` + `sphere_beta: 0.10` for v3. |
| `pcie_quant`, `gqa_reduce` | `"int8"`, `"max"` | Host/PCIe KV format (`"wht_int4"`, `"int8"`, `"none"`). `sphere_int4` requires `gqa_reduce="max"`. |
| `lazy_host_slabs`, `host_chunk_blocks`, `host_ram_gb`, `max_host_slabs` | `false`, `64`, auto, `null` | CUDA-graph-safe lazy host slab allocator with power-of-2 bucket auto-fit & live `MemAvailable` guard. |
| `streaming_prefill`, `prefill_tile_tokens` | `false`, `16384` | Direct-to-host tile-pipelined chunked prefill (eliminates O(S) staging VRAM spikes). |
| `draft_ring_window`, `draft_ring_sink` | `0`, `0` | Static O(R × W_draft) ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP (e.g., `4096` / `64`). |
| `cache_mode` | `"off"` | Tiered prefix/session cache mode: `"off"`, `"ram"`, `"nvme"`, `"mixed"`. |
| `prefix_cache_dir`, `prefix_cache_ram_gb`, `prefix_cache_nvme_gb` | `null`, `4.0`, `64.0` | `OKVP1` directory & RAM/NVMe budgets. |
| `prefix_cache_min_blocks`, `prefix_cache_verify_crc`, `prefix_cache_fsync`, `prefix_cache_model_id` | `4`, `true`, `true`, model path | Minimum block threshold, CRC32 check, durable `fsync`, and compatibility namespace ID. |

### Upstream PR Packaging Checklist (`sgl-project/sglang`)

1. **Follow HiSparse PR `#20343` structure:** New files land under `srt/mem_cache/oasiskv_{memory_pool,draft_ring}.py`, `srt/managers/oasiskv_coordinator.py`, and `srt/layers/attention/oasiskv_backend.py`; surgical hooks touch `arg_groups/`, `attention_registry.py`, `kv_cache_configurator.py`, `model_runner.py`, `decode_cuda_graph_runner.py`, `scheduler.py`, `batch_result_processor.py`, `request_retirer.py`, and `eagle_worker_common.py`.
2. **Retarget check:** Re-run `python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang` against `sglang/main`, verify `py_compile` on every touched file, and regenerate `sglang_wiring.diff`.
3. **Validation gates:** Run `pytest tests/test_sglang_oasiskv.py tests/test_sglang_sphere_index.py tests/test_sglang_streaming_prefill.py tests/test_oasiskv_draft_ring.py tests/test_prefix_cache.py` plus live `benchmarks/oasiskv/bench_sglang_gpu.py`.

---

## 3. vLLM V1 Setup, Smoke Harness & Upstream PR Packaging

Detailed Mode 1 & Mode 2 guide: [`integrations/vllm/README.md`](vllm/README.md).

### Mode 1: Zero-Fork Plugin Installation (`OasisKVConnector`)

No patches to upstream vLLM are required. Put the repository root and `src/` on `PYTHONPATH` (or `pip install -e .`), then launch unmodified `vllm serve` with `--kv-transfer-config`:

```bash
PYTHONPATH=.:src vllm serve Qwen/Qwen2.5-7B-Instruct \
  --no-enable-prefix-caching \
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

Notes for live vLLM V1 runs:
- For single-rank `cache_mode="ram"` in vLLM V1, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` so scheduler and worker share the process-local RAM LRU (multi-process TP/PP should use `cache_mode="nvme"` or `"mixed"`, which shards `.okvp1` files under `<prefix_cache_dir>/tp<r>_pp<p>/`).
- `OasisKVConnector.requires_piecewise_for_cudagraph()` returns `True`, so vLLM V1 automatically selects `PIECEWISE` CUDA graphs safely.

### Live GPU & Mock Smoke Harness (`benchmarks/oasiskv/bench_vllm_live.py`)

```bash
# Offline CPU self-test (no GPU / no vllm install required):
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json

# Live GPU smoke + benchmark across off, ram/wht_int4, nvme/int8, nvme/wht_int4, cold restart, mixed spill:
PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py \
  --mode mode1 --model Qwen/Qwen2.5-7B-Instruct --prompt-tokens 4096 \
  --output-json /tmp/vllm_live.json
```

### Upstream Packaging Path (`vllm-project/vllm`)

1. **Mode 1 (Out-of-Tree Plugin — Ready Today):** Publish an installable package exposing `[project.entry-points."vllm.general_plugins"] oasiskv = "integrations.vllm:register"`. Zero upstream diff needed.
2. **Mode 2 (3-Point Upstream PR for Full O(1)-VRAM Sparse Decode):** Submit the 3 minimal V1 hooks documented in [`integrations/vllm/README.md`](vllm/README.md):
   - `vllm/v1/core/kv_cache_manager.py`: cap physical GPU block leases at `W = resident_tokens // block_size` while tracking unbounded logical sequence lengths.
   - `vllm/v1/worker/gpu_model_runner.py`: initialize `OasisVllmCoordinator`, forward `register_request` / `finalize_prefill` / `finish_request` + `CommonAttentionMetadata.req_ids`, and call `on_after_cuda_graph_warmup()`.
   - Custom attention op boundary (`--attention-backend CUSTOM --no-enable-prefix-caching`): already opaque to `torch.compile` via `torch.ops.vllm.unified_attention_with_output`.
