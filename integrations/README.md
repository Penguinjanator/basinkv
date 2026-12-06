# BasinKV Engine Integrations (`llama.cpp`, SGLang, vLLM V1)

This directory holds BasinKV's three serving-engine integrations. All three share the same core primitives: Shrunk-Box Quest `INT8` and `SphereIndex` `INT4` block indexes, `INT8` and `WHT-INT4` host KV compression, a capped `W`-block GPU working set, and 4 KB-aligned `OKVP1` / `OKVS1` tiered prefix caches. For v0.1 compatibility, Python imports, C++ symbols, CLI flags, and config keys keep the `oasiskv` namespace.

- **Repository overview:** [`../README.md`](../README.md)
- **Supported models:** [`../docs/SUPPORTED_MODELS.md`](../docs/SUPPORTED_MODELS.md)
- **Tuning, presets, and current limits:** [`../docs/TINKERING_AND_TUNING.md`](../docs/TINKERING_AND_TUNING.md)
- **Documentation hub:** [`../docs/README.md`](../docs/README.md)
- **Per-engine guides:** [`llamacpp/README.md`](llamacpp/README.md) (flag reference) | [`sglang/README.md`](sglang/README.md) (config key reference) and [`sglang/WIRING_PATCH.md`](sglang/WIRING_PATCH.md) (hook map) | [`vllm/README.md`](vllm/README.md) (Mode 1 and Mode 2)

## Pinned upstream versions

| Engine | Upstream version | Enforced by |
|---|---|---|
| `llama.cpp` | `ca123ba76311290ec6ab041dd2058fed8d9f03d2` | `PINNED_COMMIT` in [`llamacpp/apply_llamacpp_wiring.py`](llamacpp/apply_llamacpp_wiring.py) |
| SGLang | `v1.0.0` (`168f85b3a1d85935da845cef2dd7fdd777329db1`) + `qwen4` PR `#55182` (`b69214f35e86050e9e7663fefb0836c2b630b323` / `lmsysorg/sglang:qwen4`) | Exact-anchor asserts in [`sglang/apply_wiring.py`](sglang/apply_wiring.py) |
| vLLM V1 | No fork; live-verified on `v0.19.1` and `v0.34.0` (`SupportsHMA`) | n/a |

## Precision tiers (all engines)

- **Quality default:** `int8` host KV + Shrunk-Box Quest `int8` (`alpha = 0.25`) for sparse decode in `llama.cpp` and SGLang; `"pcie_quant": "int8"` for vLLM V1 prefix caching. Halves host RAM and PCIe traffic vs BF16 while matching BF16 runner-up logit margins.
- **High-compression tier:** `wht_int4` host KV + `SphereIndex` (`sphere_int4`, `beta = 0.10`) for sparse decode, or `"pcie_quant": "wht_int4"` in vLLM V1. Cuts host KV another `1.97x` (`1.94x` on disk at `D = 128`) and shrinks the GPU block index `3.82x` to `136 B/blk`.
- **Lossless host KV:** `"pcie_quant": "none"` (BF16) in SGLang and vLLM V1 when host RAM is abundant.

Code defaults differ per engine and are not the quality preset (for example vLLM defaults to `wht_int4`, SGLang to no compression). Always pass the preset explicitly; see [`../docs/TINKERING_AND_TUNING.md`](../docs/TINKERING_AND_TUNING.md#code-defaults-vs-recommended-presets).

---

## Unified feature matrix

| Capability | [`llamacpp/`](llamacpp/README.md) | [`sglang/`](sglang/README.md) | [`vllm/`](vllm/README.md) Mode 1 (`OasisKVConnector`) | [`vllm/`](vllm/README.md) Mode 2 (`OasisVllmAttentionBackend`) |
|---|---|---|---|---|
| **Upstream fork / patch required?** | Yes: pinned `llamacpp_wiring.patch` (`15dd330d5`) | Yes: exact-anchor `apply_wiring.py` (`v1.0.0` + `qwen4` PR `#55182`) | **None (zero-fork plugin, verified on v0.19.1 & v0.34.0)** | Minimal 3-hook V1 patch (documented in `vllm/README.md`) |
| **O(1) GPU KV VRAM (`W`-page cap)** | Yes (contiguous hot slab, unmodified `ggml_flash_attn_ext`) | Yes (`OasisMHATokenToKVPool`, FlashInfer HND TC) | No (uses vLLM GPU pool; offloads prefix cache to RAM/NVMe) | Yes (reuses `OasisMHATokenToKVPool` + FlashInfer HND) |
| **`cache_mode` (`off \| ram \| nvme \| mixed`)** | All 4 in `llama-server` (`OKVS1` v2/v3 prompt cache + O(1) fast-save) | All 4 (`OKVP1` + block sub-prefix + session spill, including paged `SWAKVPool` SWA hybrids; `off` only on `swa_req_ring` / Inkling 2 `rel_extent > 0`) | All 4 (`OKVP1` + HMA `g0..gN` + TP/PP read-only observer rescan) | All 4 (`OKVP1` + Tier-3 `spill_session` / `restore_session`) |
| **`pcie_quant` (`none \| int8 \| wht_int4`)** | `int8`, `wht_int4` (`--oasiskv-kv-quant`) | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` | `none`, `int8`, `wht_int4` |
| **Block index (`quest` / `sphere`)** | Native CUDA (`--oasiskv-index quest` default, or `sphere --oasiskv-beta 0.10`) | Fused CUDA (`index_quant="int8"` + `quest_alpha=0.25`, or `"sphere_int4"`) | N/A (dense GPU decode; host KV format only) | Fused CUDA (`index_quant="int8"` or `"sphere_int4"`) |
| **Hybrid GDN/Mamba + Full-Attn** | Yes (`llama_memory_hybrid` untouched `mem_recr`) | Yes (`HybridLinearKVPool` + `HybridLinearAttnBackend`) | Yes (Live-Verified on `v0.34.0`: `Granite-4.0-H-Micro`, lossless exact-boundary `MambaSpec` + quantized attn KV in `none` and `align` modes) | Single KV group (extensible via `HybridLinear` router) |
| **SWA Hybrids & `D = 512` (Gemma 4 31B/26B-A4B, Gemma 2/3, gpt-oss)** | Yes (Live-Verified; `llama_kv_cache_iswa`, shared `ne[2]=1` mask, `D = 512` Quest/Sphere/WHT-INT4) | Yes (Live-Verified; `SWAKVPool`, `OasisSWATokenToKVPoolAllocator`, `scaling=1.0`, `logit_cap`, `sinks`, `D = 512`) | Yes (Live-Verified `SupportsHMA` on `v0.34.0`: `Gemma 3 4B`, `Gemma 4 26B-A4B`, 4D `[B, H, N, C]` views) | Yes (SWA, `sinks`, `logits_soft_cap`, `D = 512`, `scaling = 1.0`, `layer_id_map`, 4D SWA unpacking) |
| **Shared-KV Tail Layers (`Gemma 4 E4B/E2B`)** | Yes (Live-Verified on `E4B`; `layer_kv_source` aliasing + `OKVS1` v3) | Yes (Live-Verified on `E4B`; deduplicated `layer_kv_source` aliasing) | Architecturally Supported (`SupportsHMA`) | Planned |
| **Looped ShortConv + SWA + Rel-Bias (Inkling 2 Mini)** | Yes (Live-Verified; `llama_memory_hybrid_iswa_rel`, `hot_rel_pos`, auto `local_blocks >= 65`) | Wired & Kernel-Tested (`InklingShortConvHybridAttnBackend` + `rel_bias`, auto `local_blocks >= 65`) | N/A | N/A |
| **Native QSA Hybrids (`Qwen4-35B-A3B`)** | Yes (Live-Verified on A100/L4 CUDA & MI300X ROCm API v12; Metal QSA API v11 emulator-verified; `OKQ1` + `mtmd`) | Yes (Live-Verified on H100 `lmsysorg/sglang:qwen4`: `OasisQSAFullKVPool` + `OasisQSAAttnBackend`, async prefill prefetch, Vision, combined `NEXTN` MTP + `OKQ2` RAM/NVMe cache, `TP > 1` consensus, `B = 32 x 64K`) | Planned (waiting on `v0.35.0` Qwen4 release) | Planned |
| **MTP / Speculative Decoding** | Yes (Live-Verified on A100): `--spec-type draft-mtp`, `draft-simple`, `draft-eagle3`, `draft-dflash`, `ngram-*` via O(1)-VRAM sparse verify + `seq_rm`/`mem_recr` rollback (`-np 1..256`, CUDA/HIP & Metal; `Gemma4Assistant` rejected) | Yes: Hybrid `NEXTN` MTP + static draft ring + FlashInfer verify (linear only, needs `--max-running-requests`) | Supported by upstream vLLM | Planned (follows SGLang verify path) |
| **CUDA Graphs** | Full decode CUDA graphs (`-np 1`, `use_uva_ == true`, 0 invalidations); parallel slots (`-np > 1`) batch decode on `ne[3]` via stock `ggml_flash_attn_ext` | Full decode + verify CUDA graphs | `PIECEWISE` (`requires_piecewise_for_cudagraph() == True`) | `UNIFORM_SINGLE_TOKEN_DECODE` (full layers; `NEVER` on SWA) |
| **Multi-User Concurrency** | Parallel slots (`-np 1..256`, unified `-kvu` & `--no-kv-unified`, lazy per-slot host alloc; live-verified `-np 4` on `Gemma 4 E4B`) | Full batched ragged serving (`B = 16 x 64K = 1.024M` verified) | Full vLLM V1 continuous batching + TP/PP | Full vLLM V1 continuous batching |
| **Verified Test Coverage** | Standalone CUDA suite (`test_oasiskv_ggml.cu`) + live `llama-server` (L4 & A100) | Full A100/H100 CUDA suite + live `sglang.Engine` | `tests/test_vllm_oasiskv.py` + live A100 `vllm serve` (`v0.19.1` & `v0.34.0` HMA) | `tests/test_vllm_oasiskv.py` + `bench_vllm_live.py --mock` |

---

## 1. `llama.cpp`

Flag reference, architecture, memory budgets, and current limits: [`llamacpp/README.md`](llamacpp/README.md).

### Install

```bash
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout ca123ba76311290ec6ab041dd2058fed8d9f03d2

# Dry run: check that the patch applies cleanly
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp --check-only

# Apply llamacpp_wiring.patch and copy oasiskv_gpu_compat.cuh + oasiskv_ggml.{h,cu} into ggml/src/ggml-cuda/
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp

# Build (CUDA architectures: 80 = A100, 89 = L4 / RTX 4090, 90 = H100, 120 = RTX 5090)
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-server llama-cli llama-bench -j
```

### Upstream PR checklist (`ggml-org/llama.cpp`)

1. **Zero external deps, zero warnings:** `oasiskv_gpu_compat.cuh` + `oasiskv_ggml.h` + `oasiskv_ggml_cuda.cu` have no PyTorch/CUB/Thrust/cuBLAS dependencies and compile with `-Wall -Wextra` at 0 warnings on CUDA, HIP (`-DGGML_HIP=ON`), and `-DGGML_CUDA=OFF` CPU builds.
2. **Default-OFF isolation:** keep `--oasiskv` default OFF so unmodified `llama.cpp` paths have zero overhead; unsupported topologies (MLA, DSA, `Gemma4Assistant`, coupled multi-sequence tokens) fail loudly at init or prepare.
3. **Standalone verification artifact:** include `make ARCH=sm_80 test` (`integrations/llamacpp/test_oasiskv_ggml.cu`) and `llama-bench` parity commands in the PR description.
4. **Refresh the patch on rebase:** after rebasing `/tmp/llama.cpp` onto a newer upstream commit, regenerate `integrations/llamacpp/llamacpp_wiring.patch` (excluding `oasiskv_gpu_compat.cuh` and `oasiskv_ggml.*`, which the installer copies) and update `PINNED_COMMIT` in `apply_llamacpp_wiring.py`.

---

## 2. SGLang

Launch presets and the full `--oasiskv-config` key reference: [`sglang/README.md`](sglang/README.md). File-by-file hook map: [`sglang/WIRING_PATCH.md`](sglang/WIRING_PATCH.md).

### Install

```bash
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout 168f85b3a1d85935da845cef2dd7fdd777329db1   # SGLang v1.0.0 (or branch `qwen4` / `lmsysorg/sglang:qwen4` for Qwen4-35B-A3B)
pip install -e /tmp/sglang/python

# Copy the BasinKV SGLang modules and apply exact-anchor hook edits (fails loudly on drift)
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang

# Install the core package so SGLang can import `oasiskv.*`
pip install -e .
```

Required server flags: `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`.

### Upstream PR checklist (`sgl-project/sglang`)

1. **Follow the HiSparse PR `#20343` structure:** new files land under `srt/mem_cache/oasiskv_{memory_pool,draft_ring}.py`, `srt/managers/oasiskv_coordinator.py`, and `srt/layers/attention/oasiskv_backend.py`. The surgical hooks are listed file by file in [`sglang/WIRING_PATCH.md`](sglang/WIRING_PATCH.md).
2. **Retarget check:** re-run `python3 integrations/sglang/apply_wiring.py <sglang-checkout> integrations/sglang` against `sglang/main` and verify `py_compile` on every touched file.
3. **Validation gates:** run `pytest tests/test_sglang_oasiskv.py tests/test_sglang_sphere_index.py tests/test_sglang_streaming_prefill.py tests/test_oasiskv_draft_ring.py tests/test_prefix_cache.py tests/test_broad_model_support.py` plus live `benchmarks/oasiskv/bench_sglang_gpu.py`.

---

## 3. vLLM V1

Mode 1 and Mode 2 guide: [`vllm/README.md`](vllm/README.md).

### Mode 1: zero-fork plugin (`OasisKVConnector`)

No upstream patch. `pip install basinkv` (or `pip install -e .`) registers `OasisKVConnector` through the `vllm.general_plugins` entry point; then launch unmodified `vllm serve` with `--kv-transfer-config` (no `kv_connector_module_path` needed; from an uninstalled checkout, add `"kv_connector_module_path": "oasiskv.integrations.vllm.oasiskv_connector"` and put `src/` on `PYTHONPATH`). Mode 1 stores host KV only (`int8` recommended, `wht_int4` for `1.94x` smaller NVMe snapshots, or `none` for BF16), with no Quest or `SphereIndex` block index:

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

Notes for live runs:

- Set `pcie_quant` and `cache_mode` explicitly; the code defaults are `wht_int4` and `"ram"`.
- Single-rank `cache_mode="ram"` needs `VLLM_ENABLE_V1_MULTIPROCESSING=0` so the scheduler and worker share the process-local RAM LRU. Multi-process TP/PP should use `"nvme"` or `"mixed"`, which shard `.okvp1` files under `<prefix_cache_dir>/tp<r>_pp<p>/`.
- Gemma 3 / Gemma 4 multi-group (Full + SWA) caching uses `SupportsHMA` and is verified on vLLM `0.34.0`.
- `OasisKVConnector.requires_piecewise_for_cudagraph()` returns `True`, so vLLM selects `PIECEWISE` CUDA graphs automatically.

### Live GPU and mock smoke harness (`benchmarks/oasiskv/bench_vllm_live.py`)

```bash
# Offline CPU self-test (no GPU, no vllm install required)
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json

# Live GPU smoke + benchmark across off, ram/wht_int4, nvme/int8, nvme/wht_int4, cold restart, mixed spill
PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py \
  --mode mode1 --model Qwen/Qwen3-8B --prompt-tokens 4096 \
  --output-json /tmp/vllm_live.json
```

### Upstream packaging path (`vllm-project/vllm`)

1. **Mode 1 (out-of-tree plugin, ready today):** publish an installable package exposing `[project.entry-points."vllm.general_plugins"] oasiskv = "oasiskv.integrations.vllm:register"` (done in this repo's `pyproject.toml`; the wheel ships only the `oasiskv` namespace). No upstream diff needed.
2. **Mode 2 (3-point upstream PR for O(1)-VRAM sparse decode):** submit the three V1 hooks documented in [`vllm/README.md`](vllm/README.md):
   - `vllm/v1/core/kv_cache_manager.py`: cap physical GPU block leases at `W = resident_tokens // block_size` while tracking unbounded logical sequence lengths.
   - `vllm/v1/worker/gpu_model_runner.py`: initialize `OasisVllmCoordinator`, forward `register_request` / `finalize_prefill` / `finish_request` + `CommonAttentionMetadata.req_ids`, and call `on_after_cuda_graph_warmup()`.
   - Custom attention op boundary (`--attention-backend CUSTOM --no-enable-prefix-caching`): already opaque to `torch.compile` via `torch.ops.vllm.unified_attention_with_output`.
