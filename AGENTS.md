# AGENTS.md

Orientation for coding agents (and humans) working in this repository. Read this first; it points at the canonical file for every topic so you do not have to grep the tree.

## What this repo is

BasinKV bounds the GPU KV cache of every full-attention head to a fixed working set (`W = 2,048` tokens by default), keeps the full KV history in pinned host RAM or NVMe, scores evicted blocks on the GPU, and prefetches the winners asynchronously over PCIe behind layer compute. Because the GPU buffers have static shapes, stock FlashAttention / FlashInfer kernels and CUDA graphs run unmodified. It ships as three engine integrations (`llama.cpp`, SGLang, vLLM V1) on top of one shared Python/CUDA core.

**Naming.** *BasinKV* is the project. *OasisKV* is the research architecture it implements (Xiao, Cho, et al., arXiv:2608.08097). For v0.1 compatibility every code identifier keeps the `oasiskv` namespace: the Python package (`src/oasiskv/`), CLI flags (`--oasiskv-*`, `--enable-oasiskv`), config keys (`--oasiskv-config`, `OASISKV_VLLM_CONFIG`), class names (`OasisKVConnector`, `OasisGgmlPool`, `OasisGgmlMultiSlotPool`), and env vars (`OASISKV_*`). In prose, write "BasinKV"; in code and commands, keep `oasiskv`. Do not rename identifiers.

## Module map and boundaries

| Path | Owns | Depends on |
|---|---|---|
| `src/oasiskv/` | Engine-agnostic core: `config.py` (`OasisConfig`), `pool.py` (tiered pool), `selector.py` (Quest scoring, successor co-fetch), `sphere_index_cuda.py`, `wht_int4_kv.py`, `uva_gather.py`, `sparse_prefill.py` (Triton), `prefix_cache.py` (`OKVP1`), `ssd_tier.py`, `head_allocation.py` | `torch`, `numpy` only |
| `integrations/llamacpp/` | Standalone C++17/CUDA/ROCm-HIP core (`oasiskv_gpu_compat.cuh`, `oasiskv_ggml.h`, `oasiskv_ggml_cuda.cu`), Apple Silicon Metal core (`metal/`), upstream CUDA/HIP/Metal wiring (`llamacpp_wiring.patch`, API v7), installer, CUDA/HIP/Metal test suites | Nothing from `src/` (zero Python, zero PyTorch) |
| `integrations/sglang/` | SGLang pool, coordinator, attention backend, MTP draft ring, exact-anchor installer `apply_wiring.py` | `src/oasiskv/` |
| `integrations/vllm/` | Mode 1 `OasisKVConnector` (zero-fork prefix cache) and Mode 2 `OasisVllmAttentionBackend` (sparse decode) | `src/oasiskv/`, reuses SGLang pool and coordinator classes |
| `benchmarks/oasiskv/` | Live serving benchmarks, paper harness (`paper/`), microbenchmarks | everything above |
| `tests/` | CPU tests (GPU tests skip without CUDA) | everything above |
| `scripts/` | Figure generators (`docs/figures/*.svg` are checked byte-for-byte by `tests/test_release_and_vllm_smoke.py`) | stdlib, matplotlib |
| `docs/` | User guides, paper, raw benchmark log | n/a |

## Pinned upstream versions

| Engine | Pin | Where it is enforced |
|---|---|---|
| `llama.cpp` | `ca123ba76311290ec6ab041dd2058fed8d9f03d2` | `PINNED_COMMIT` in `integrations/llamacpp/apply_llamacpp_wiring.py` (refuses other commits without `--force`) |
| SGLang | `a3f0bff5babfe18d3862e134449cd8fd11fcb84a` | Exact-anchor asserts in `integrations/sglang/apply_wiring.py` (any drift fails loudly) |
| vLLM V1 | No fork. Live-verified on `v0.19.1` (single group) and `v0.34.0` (`SupportsHMA` multi-group) | n/a |

When you bump a pin, update it in the installer, `integrations/README.md`, the engine README, `integrations/sglang/WIRING_PATCH.md` (SGLang), and the root `README.md` quickstart.

## Invariants (do not break)

- **Static GPU shapes.** The hot slab / resident page set has a fixed size per layer so CUDA graphs never re-capture. Never make a GPU buffer size depend on context length (the block index is the one deliberate exception; it grows with context).
- **Only global full-attention layers are managed.** Sliding-window rings, recurrent layers (GDN, Mamba, Mamba2, ShortConv), and their state stay native to the engine.
- **Fail loudly at init.** Unsupported topologies (MLA, DSA, coupled multi-sequence tokens in `llama.cpp`, tree speculation in SGLang, unknown/non-`MambaSpec` recurrent specs in vLLM Mode 1) raise errors. Never add a silent dense fallback.
- **Unknown config keys are errors.** SGLang `build_oasiskv_pool` and vLLM `OasisVllmConfig` reject unknown keys. When you add a key, add it to the allowlist, the dataclass, and the docs tables.
- **Default OFF.** `--oasiskv` and `--enable-oasiskv` default to off; stock engine paths must have zero overhead.
- **Shapes and multiples.** `llama.cpp` hot slab (`--oasiskv-resident`) must be a multiple of 256 (or `0` for auto). SGLang requires `--page-size 16`, `--disable-radix-cache`, and `--attention-backend oasiskv`.
- **Cache formats are versioned.** `OKVS1` (`llama.cpp`): v2 for standard models, v3 when Shared-KV tail layers are present; v1 files are rejected (whole-context unified multi-slot snapshots wrap per-slot blobs under `OKV2`). `OKVP1` (SGLang, vLLM) encodes model id, geometry, quantization, and TP/PP rank in its signature. Changing a layout means bumping the version and rejecting old files.
- **Measured numbers are records.** Never edit numbers in `docs/summaries/benchmark-track-a-oasiskv.md` or the historical text in `docs/paper/`. Other docs quote those numbers; if a quote disagrees with the log, the log wins.

## Per-engine defaults differ from the recommended presets

Code defaults are conservative and not the same across engines. Always set presets explicitly in examples.

| Setting | `llama.cpp` default | SGLang default (`OasisConfig`) | vLLM default (`OasisVllmConfig`) | Recommended quality preset |
|---|---|---|---|---|
| Host KV format | `int8` | `"none"` | `"wht_int4"` | `int8` |
| Block index | `quest` (INT8) | `"none"` | `"sphere_int4"` | Quest `int8` |
| Quest alpha | auto (`0.25` if `D >= 256`, else `1.0`) | `1.0` | `1.0` | `0.25` |
| Admission cap `C` | `4` | `4` | `4` | `8` (`llama.cpp`), `16` (SGLang) |
| Prefix cache | `off` | `"off"` | `"ram"` | per workload |

## Where to change things

- **`llama.cpp` behavior:** edit `integrations/llamacpp/oasiskv_gpu_compat.cuh` / `oasiskv_ggml.h` / `oasiskv_ggml_cuda.cu` for the CUDA/ROCm-HIP core, `integrations/llamacpp/metal/` for the Apple Silicon Metal core, and `llamacpp_wiring.patch` for upstream wiring (backend-neutral API v7 across `ggml-cuda` and `ggml-metal`). The main files the patch touches are `common/arg.cpp` (flags), `common/common.{h,cpp}`, `ggml/CMakeLists.txt`, `ggml/include/ggml-oasiskv.h`, `ggml/src/ggml-cuda/`, `ggml/src/ggml-metal/`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/llama-kv-cache*.{h,cpp}`, `src/llama-memory-hybrid*.{h,cpp}`, `src/models/gemma4.cpp`, `tools/llama-bench/`, and `tools/server/` (`git apply --stat integrations/llamacpp/llamacpp_wiring.patch` prints the full list). Regenerate the patch from a patched checkout at the pinned commit (exclude the 6 installer-copied core files).
- **CLI flags:** `llama.cpp` flags live in the `common/arg.cpp` hunk of `llamacpp_wiring.patch` (`llama-bench` parses its own copy in `tools/llama-bench/llama-bench.cpp`). Prompt-cache flags (`--oasiskv-cache-*`) are consumed only by `llama-server`.
- **SGLang config keys:** allowlist in `src/oasiskv/integrations/sglang/oasiskv_memory_pool.py::build_oasiskv_pool` (repo-level `integrations/sglang/` holds thin shims); dataclass defaults in `src/oasiskv/config.py`; prefix-cache keys parsed in `src/oasiskv/integrations/sglang/oasiskv_coordinator.py`; draft-ring keys in `oasiskv_draft_ring.py`; server-flag validation is generated by `integrations/sglang/apply_wiring.py` (`validate_oasiskv`).
- **SGLang upstream hooks:** `integrations/sglang/apply_wiring.py`. Keep `integrations/sglang/WIRING_PATCH.md` in sync with it.
- **vLLM config keys & plugin:** `src/oasiskv/integrations/vllm/oasiskv_config.py` (`OasisVllmConfig`) and `src/oasiskv/integrations/vllm/__init__.py` (`register()`, entry point `oasiskv = "oasiskv.integrations.vllm:register"`).

## Test commands

```bash
pip install -e ".[dev]"                        # or: uv pip install -e ".[dev]"
pytest tests/ -q                               # full CPU suite; CUDA tests skip without a GPU
make -C integrations/llamacpp host-check       # C++17 header check, no nvcc needed
make -C integrations/llamacpp/metal host-check # Metal C++17 header check, no Xcode needed
make -C integrations/llamacpp/metal tg-budget  # Metal static threadgroup memory audit (<= 32 KiB)
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json   # vLLM offline mock

# GPU only
make -C integrations/llamacpp ARCH=sm_80 test  # llama.cpp CUDA core suite (sm_89 L4/4090, sm_90 H100, sm_120 5090)
pytest tests/test_sparse_prefill.py tests/test_sglang_oasiskv.py tests/test_sphere_index_cuda.py -v
```

Focused CPU suites by area: SGLang `tests/test_sglang_*.py tests/test_oasiskv_draft_ring.py`; vLLM `tests/test_vllm_oasiskv.py`; prefix caches `tests/test_prefix_cache.py`; broad model support (Gemma, gpt-oss, Inkling) `tests/test_broad_model_support.py`; audit regressions `tests/test_audit_regressions.py`.

## Documentation map (one canonical home per topic)

| Topic | Canonical file |
|---|---|
| Front page, quickstart, headline numbers | `README.md` |
| Which models work on which engine | `docs/SUPPORTED_MODELS.md` |
| Presets, knobs, limitations, verification commands | `docs/TINKERING_AND_TUNING.md` |
| Cross-engine feature matrix, install, upstream PR checklists | `integrations/README.md` |
| `llama.cpp` flags, architecture, memory budgets | `integrations/llamacpp/README.md` |
| SGLang presets and `--oasiskv-config` keys | `integrations/sglang/README.md` |
| SGLang hook-by-hook wiring | `integrations/sglang/WIRING_PATCH.md` |
| vLLM Mode 1 and Mode 2 | `integrations/vllm/README.md` |
| Measured results (source of truth) | `docs/summaries/benchmark-track-a-oasiskv.md` |
| Doc index | `docs/README.md` |

Doc style: plain technical prose, no em or en dashes, no marketing language. Every flag or key cited in docs must exist in the code paths listed above. Run a relative-link check after moving or renaming any doc.
