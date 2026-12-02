# BasinKV Serving Engine Guides (`llama.cpp`, `SGLang`, `vLLM V1`)

This directory houses BasinKV's three serving engine integrations, all sharing the same core algorithmic primitives (`Shrunk-Box Quest` INT8, `SphereIndex` INT4 WHT, `INT8` and `WHT-INT4` host KV compression, capped `W`-block GPU working sets, and 4 KB-aligned `OKVP1` / `OKVS1` tiered prefix caches). For v0.1 backward compatibility, Python imports, C++ symbols, and CLI flags retain the `oasiskv` namespace.

- **Repository overview:** [`../README.md`](../README.md)
- **Supported models & architectures:** [`../docs/SUPPORTED_MODELS.md`](../docs/SUPPORTED_MODELS.md)
- **Documentation hub:** [`../docs/README.md`](../docs/README.md)
- **Tuning & tradeoff recipes:** [`../docs/TINKERING_AND_TUNING.md`](../docs/TINKERING_AND_TUNING.md)
- **Per-engine guides:** [`llamacpp/README.md`](llamacpp/README.md) | [`sglang/README.md`](sglang/README.md) ([`WIRING_PATCH.md`](sglang/WIRING_PATCH.md)) | [`vllm/README.md`](vllm/README.md)

**Precision tiers across all three engines:**
- **Quality default (recommended):** `int8` host KV + Shrunk-Box Quest `int8` (`alpha = 0.25`) for sparse decode in `llama.cpp` and SGLang; `"pcie_quant": "int8"` for zero-fork vLLM V1 prefix caching. Halves host RAM and PCIe traffic vs BF16 while matching BF16 runner-up logit margins.
- **High-compression tier:** `wht_int4` host KV + `SphereIndex` (`sphere_int4`, `beta = 0.10`) for sparse decode, or `"pcie_quant": "wht_int4"` in vLLM V1. Cuts host KV another `1.97x` (`1.94x` on disk at `D = 128`) and shrinks the GPU block index `3.82x` to `136 B/blk`.
- **Lossless host KV:** `"pcie_quant": "none"` (BF16) in SGLang and vLLM V1 when host RAM is abundant.

---

## Unified Feature Matrix

| Capability | [`integrations/llamacpp/`](llamacpp/README.md) | [`integrations/sglang/`](sglang/README.md) | [`integrations/vllm/`](vllm/README.md) Mode 1 (`OasisKVConnector`) | [`integrations/vllm/`](vllm/README.md) Mode 2 (`OasisVllmAttentionBackend`) |
|---|---|---|---|---|
| **Upstream fork / patch required?** | Yes: pinned `llamacpp_wiring.patch` (`ca123ba76`) | Yes: exact-anchor `apply_wiring.py` (`a3f0bff5`) | **None (zero-fork plugin, vLLM V1 v0.8+, verified v0.19.1 & v0.34.0)** | Minimal 3-hook V1 patch (documented in `vllm/README.md`) |
| **O(1) GPU KV VRAM (`W`-page cap)** | Yes (contiguous hot slab, unmodified `ggml_flash_attn_ext`) | Yes (`OasisMHATokenToKVPool`, FlashInfer HND TC) | No (uses vLLM GPU pool; offloads prefix cache to RAM/NVMe) | Yes (reuses `OasisMHATokenToKVPool` + FlashInfer HND) |
| **`cache_mode` (`off \| ram \| nvme \| mixed`)** | All 4 (`OKVS1` v3 prompt cache + O(1) fast-save) | All 4 (`OKVP1` + block sub-prefix + session spill) | All 4 (`OKVP1` + HMA `g0..gN` + TP/PP read-only observer rescan) | All 4 (`OKVP1` + Tier-3 `spill_session` / `restore_session`) |
| **`pcie_quant` (`none \| int8 \| wht_int4`)** | `int8`, `wht_int4` (`--oasiskv-kv-quant`) | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` |
| **Block index (`quest` / `sphere`)** | Native CUDA (`--oasiskv-index quest` default, or `sphere --oasiskv-beta 0.10`) | Fused CUDA (`index_quant="int8"` + `quest_alpha=0.25`, or `"sphere_int4"`) | N/A (dense GPU decode; host KV format only) | Fused CUDA (`index_quant="int8"` or `"sphere_int4"`) |
| **Hybrid GDN/Mamba + Full-Attn** | Yes (`llama_memory_hybrid` untouched `mem_recr`) | Yes (`HybridLinearKVPool` + `HybridLinearAttnBackend`) | Planned (Recurrent HMA rejected cleanly at init) | Single KV group (extensible via `HybridLinear` router) |
| **SWA Hybrids & `D = 512` (Gemma 4 31B/26B-A4B, Gemma 2/3, gpt-oss)** | Yes (Live-Verified; `llama_kv_cache_iswa`, shared `ne[2]=1` mask, `D = 512` Quest/Sphere/WHT-INT4) | Yes (Live-Verified; `SWAKVPool`, `OasisSWATokenToKVPoolAllocator`, `scaling=1.0`, `logit_cap`, `sinks`, `D = 512`) | Yes (Live-Verified `SupportsHMA` on `v0.34.0`: `Gemma 3 4B`, `Gemma 4 26B-A4B`, 4D `[B, H, N, C]` views) | Yes (SWA, `sinks`, `logits_soft_cap`, `D = 512`, `scaling = 1.0`, `layer_id_map`, 4D SWA unpacking) |
| **Shared-KV Tail Layers (`Gemma 4 E4B/E2B`)** | Yes (Live-Verified on `E4B`; `layer_kv_source` aliasing + `OKVS1` v3) | Yes (Live-Verified on `E4B`; deduplicated `layer_kv_source` aliasing) | Architecturally Supported (`SupportsHMA`) | Planned |
| **Looped ShortConv + SWA + Rel-Bias (Inkling 2 Mini)** | Yes (Live-Verified; `llama_memory_hybrid_iswa_rel`, `hot_rel_pos`, auto `local_blocks >= 65`) | Wired & Kernel-Tested (`InklingShortConvHybridAttnBackend` + `rel_bias`, auto `local_blocks >= 65`) | N/A | N/A |
| **MTP / Speculative Decoding** | Rejected explicitly (`--oasiskv`) | Yes: Hybrid `NEXTN` MTP + Static Draft Ring + FlashInfer verify | Supported by upstream vLLM | Planned (follows SGLang verify path) |
| **CUDA Graphs** | Full decode CUDA graphs (`use_uva_ == true`, 0 invalidations) | Full decode + verify CUDA graphs | `PIECEWISE` (`requires_piecewise_for_cudagraph() == True`) | `UNIFORM_SINGLE_TOKEN_DECODE` (full layers; `NEVER` on SWA) |
| **Multi-User Concurrency** | Single-sequence (`-np 1`) | Full batched ragged serving (`B = 16 x 64K = 1.024M` verified) | Full vLLM V1 continuous batching + TP/PP | Full vLLM V1 continuous batching |
| **Verified Test Coverage** | 19/19 CUDA tests (`test_oasiskv_ggml.cu`) + live `llama-server` (L4 & A100) | Full A100/H100 CUDA suite + live `sglang.Engine` | 105/105 unit tests + live A100 `vllm serve` (`v0.19.1` & `v0.34.0` HMA) | Included in `test_vllm_oasiskv.py` + `bench_vllm_live.py --mock` |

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

# Build CUDA binaries (80=A100, 89=L4/RTX 4090, 90=H100, 120=RTX 5090)
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-cli llama-bench llama-server -j
```

### Complete CLI Flag Reference (`llama-cli`, `llama-server`, `llama-bench`)

| Flag | Default | Description |
|---|---|---|
| `--oasiskv` / `--no-oasiskv` | OFF | Enable BasinKV sparse GPU hot-slab + pinned host KV (`llama-bench`: `--oasiskv 0\|1`). |
| `--oasiskv-index {quest,sphere}` | `quest` | GPU block index: `quest` (INT8 Shrunk-Box, recommended default) or `sphere` (`SphereIndex` INT4 WHT, `3.82x` smaller). |
| `--oasiskv-beta F` | `0.10` | `SphereIndex` Euclidean radius weight `beta >= 0`. |
| `--oasiskv-kv-quant {int8,wht_int4}` | `int8` | Pinned host KV & `OKVS1` snapshot quantization (`int8` quality default; `wht_int4` is `1.97x` / `1.94x` smaller at `D=256/128`). |
| `--oasiskv-resident N` | `2048` | Fixed GPU hot-slab capacity `W * B` tokens (must be a multiple of `256`; use `4096` for pure full-attention models like `Qwen3-8B`). |
| `--oasiskv-cap N` | `4` | Max admitted blocks per KV head per decode step (`C`; recommended `8`). |
| `--oasiskv-alpha F` | auto (`-1`) | Shrunk-Box Quest alpha in `[0, 1]` (auto: `0.25` for `D >= 256`, `1.0` for `D < 256`). |
| `--oasiskv-cache-mode {off,ram,nvme,mixed}` | `off` | Prompt cache tiering mode (`llama-server` / `llama-cli`). |
| `--oasiskv-cache-dir PATH` | none | Directory for 4 KB-aligned `OKVS1` NVMe cache files (required for `nvme` / `mixed`). |
| `--oasiskv-cache-ram-mb N` | `0` | DDR5 RAM LRU prompt cache budget in MiB. |
| `--oasiskv-cache-nvme-mb N` | `0` | NVMe SSD prompt cache budget in MiB. |

### Upstream PR Packaging Checklist (`ggml-org/llama.cpp`)

1. **Zero external deps & zero warnings:** `oasiskv_ggml.h` + `oasiskv_ggml_cuda.cu` have zero PyTorch/CUB/Thrust/cuBLAS dependencies and compile with `-Wall -Wextra` at 0 warnings on CUDA and `-DGGML_CUDA=OFF` CPU builds.
2. **Default-OFF isolation:** Keep `--oasiskv` default OFF so unmodified `llama.cpp` paths have zero overhead; unsupported topologies (multi-seq `n_seq_max > 1`, MLA, DSA, MTP) fail loudly at init.
3. **Standalone verification artifact:** Include `make ARCH=sm_80 test` (`integrations/llamacpp/test_oasiskv_ggml.cu`) and `llama-bench` parity commands in the PR description.
4. **Refresh patch on rebase:** After rebasing `/tmp/llama.cpp` to a newer upstream commit, regenerate `integrations/llamacpp/llamacpp_wiring.patch` (excluding `oasiskv_ggml.*`) and update `PINNED_COMMIT` in `apply_llamacpp_wiring.py`.

---

## 2. SGLang Setup, Config Schema & Upstream PR Packaging

Detailed launch recipes: [`integrations/sglang/README.md`](sglang/README.md). File-by-file hook notes: [`integrations/sglang/WIRING_PATCH.md`](sglang/WIRING_PATCH.md).

### Installation & Patch Application

```bash
# Pinned upstream commit: a3f0bff5babfe18d3862e134449cd8fd11fcb84a
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e /tmp/sglang/python

# Recommended: wire the latest BasinKV SGLang modules via exact-anchor script (fails loudly on drift)
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang

# Install core `oasiskv` package in editable mode so SGLang can import `oasiskv.*`
pip install -e .
```

### CLI Flags & `--oasiskv-config` JSON Keys

Required server flags: `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`.

| `--oasiskv-config` Key | Code Default | Recommended / Description |
|---|---|---|
| `resident_tokens`, `sink_blocks`, `local_blocks`, `transfer_cap_c` | `2048`, `4`, `8`, `4` | Capped GPU working set (`W = resident_tokens // 16`) and per-step admission cap `C` (recommend `transfer_cap_c: 16` with `successor_cofetch`, and `resident_tokens: 4096` for pure full-attention models). |
| `index_quant`, `quest_alpha`, `sphere_beta`, `sphere_rope_dim` | `"none"`, `1.0`, `0.10`, auto | Block scorer (`"int8"`, `"sphere_int4"`, `"none"`). **Quality default:** `"index_quant": "int8"`, `"quest_alpha": 0.25`. **High-compression tier:** `"index_quant": "sphere_int4"`, `"sphere_beta": 0.10`. |
| `pcie_quant`, `gqa_reduce` | `"none"`, `"max"` | Host/PCIe KV format (`"int8"` recommended quality default, `"wht_int4"` high-compression tier, `"none"` uncompressed BF16). `sphere_int4` requires `gqa_reduce: "max"`. |
| `successor_cofetch` | `true` | Best-effort 1-hop (`b + 1`) co-fetch before top-k selection at zero VRAM cost. |
| `lazy_host_slabs`, `host_chunk_blocks`, `host_ram_gb`, `max_host_slabs` | `false`, `64`, auto, `null` | CUDA-graph-safe lazy host slab allocator with power-of-2 bucket auto-fit and live `MemAvailable` guard (recommend `lazy_host_slabs: true`). |
| `streaming_prefill`, `prefill_tile_tokens` | `false`, `16384` | Direct-to-host tile-pipelined chunked prefill (eliminates O(S) staging VRAM spikes; recommend `true`). |
| `draft_ring_window`, `draft_ring_sink` | `0`, `0` | Static O(R x W_draft) ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP (e.g., `4096` / `64`). |
| `sparse_prefill`, `sparse_prefill_*` | `false` | Optional fused Triton cold block-sparse prefill (`123K-240K+` cold prompts). See [`docs/TINKERING_AND_TUNING.md`](../docs/TINKERING_AND_TUNING.md) for timing vs quality configs. |
| `cache_mode` | `"off"` | Tiered prefix/session cache mode: `"off"`, `"ram"`, `"nvme"`, `"mixed"`. |
| `prefix_cache_dir`, `prefix_cache_ram_gb`, `prefix_cache_nvme_gb` | `null`, `4.0`, `64.0` | `OKVP1` directory and RAM/NVMe budgets. |
| `prefix_cache_min_blocks`, `prefix_cache_verify_crc`, `prefix_cache_fsync`, `prefix_cache_model_id` | `4`, `true`, `true`, model path | Minimum block threshold, CRC32 check, durable `fsync`, and compatibility namespace ID. |

### Upstream PR Packaging Checklist (`sgl-project/sglang`)

1. **Follow HiSparse PR `#20343` structure:** New files land under `srt/mem_cache/oasiskv_{memory_pool,draft_ring}.py`, `srt/managers/oasiskv_coordinator.py`, and `srt/layers/attention/oasiskv_backend.py`; surgical hooks touch `arg_groups/`, `attention_registry.py`, `kv_cache_configurator.py`, `model_runner.py`, `decode_cuda_graph_runner.py`, `scheduler.py`, `batch_result_processor.py`, `request_retirer.py`, and `eagle_worker_common.py`.
2. **Retarget check:** Re-run `python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang` against `sglang/main` and verify `py_compile` on every touched file.
3. **Validation gates:** Run `pytest tests/test_sglang_oasiskv.py tests/test_sglang_sphere_index.py tests/test_sglang_streaming_prefill.py tests/test_oasiskv_draft_ring.py tests/test_prefix_cache.py` plus live `benchmarks/oasiskv/bench_sglang_gpu.py`.

---

## 3. vLLM V1 Setup, Smoke Harness & Upstream PR Packaging

Detailed Mode 1 & Mode 2 guide: [`integrations/vllm/README.md`](vllm/README.md).

### Mode 1: Zero-Fork Plugin Installation (`OasisKVConnector`)

No patches to upstream vLLM are required. Put the repository root and `src/` on `PYTHONPATH` (or `pip install -e .`), then launch unmodified `vllm serve` with `--kv-transfer-config`. Mode 1 persists host KV formats only (`int8` default, `wht_int4` for `1.94x` smaller NVMe snapshots, or `none` for uncompressed BF16), with no Quest or `SphereIndex` block index:

```bash
PYTHONPATH=.:src vllm serve Qwen/Qwen3-8B \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "OasisKVConnector",
    "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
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

Notes for live vLLM V1 runs:
- For single-rank `cache_mode="ram"` in vLLM V1, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` so scheduler and worker share the process-local RAM LRU (multi-process TP/PP should use `cache_mode="nvme"` or `"mixed"`, which shards `.okvp1` files under `<prefix_cache_dir>/tp<r>_pp<p>/`).
- Switch `"pcie_quant"` to `"wht_int4"` when NVMe capacity or SSD load bandwidth is tight (`1.94x` smaller on disk vs `int8`).
- `OasisKVConnector.requires_piecewise_for_cudagraph()` returns `True`, so vLLM V1 automatically selects `PIECEWISE` CUDA graphs safely.

### Live GPU & Mock Smoke Harness (`benchmarks/oasiskv/bench_vllm_live.py`)

```bash
# Offline CPU self-test (no GPU / no vllm install required):
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json

# Live GPU smoke + benchmark across off, ram/wht_int4, nvme/int8, nvme/wht_int4, cold restart, mixed spill:
PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py \
  --mode mode1 --model Qwen/Qwen3-8B --prompt-tokens 4096 \
  --output-json /tmp/vllm_live.json
```

### Upstream Packaging Path (`vllm-project/vllm`)

1. **Mode 1 (Out-of-Tree Plugin, Ready Today):** Publish an installable package exposing `[project.entry-points."vllm.general_plugins"] oasiskv = "integrations.vllm:register"`. Zero upstream diff needed.
2. **Mode 2 (3-Point Upstream PR for Full O(1)-VRAM Sparse Decode):** Submit the 3 minimal V1 hooks documented in [`integrations/vllm/README.md`](vllm/README.md):
   - `vllm/v1/core/kv_cache_manager.py`: cap physical GPU block leases at `W = resident_tokens // block_size` while tracking unbounded logical sequence lengths.
   - `vllm/v1/worker/gpu_model_runner.py`: initialize `OasisVllmCoordinator`, forward `register_request` / `finalize_prefill` / `finish_request` + `CommonAttentionMetadata.req_ids`, and call `on_after_cuda_graph_warmup()`.
   - Custom attention op boundary (`--attention-backend CUSTOM --no-enable-prefix-caching`): already opaque to `torch.compile` via `torch.ops.vllm.unified_attention_with_output`.
