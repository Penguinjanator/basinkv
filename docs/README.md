# BasinKV Documentation Hub

Index of BasinKV publications, operator guides, benchmark records, and reproducible figures. For the repository overview and quickstarts, return to [`README.md`](../README.md).

## Publications & Technical Writing

| Document | Live web version | Local file | What it covers |
|---|---|---|---|
| **Launch post** | [zellige.ai/research/basinkv-launch](https://zellige.ai/research/basinkv-launch) | [`paper/basinkv_launch_post.md`](paper/basinkv_launch_post.md) | Concise overview of BasinKV results across `llama.cpp`, SGLang, and vLLM V1, including 24 GB L4 256K numbers and practical tradeoffs. |
| **Technical paper** | [zellige.ai/research/basinkv](https://zellige.ai/research/basinkv) | [`paper/oasiskv_v2_paper.md`](paper/oasiskv_v2_paper.md) | Full methodology, 19 benchmark tables, partial-RoPE `alpha = 0.25` analysis, `SphereIndex`, `WHT-INT4`, McNemar tests, and roofline derivations. |

## Operator & Engine Guides

| Guide | What it covers |
|---|---|
| [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md) | Architecturally supported model families vs live-verified checkpoints across `llama.cpp`, SGLang, and vLLM V1, plus head-dimension and quantization limits. |
| [`TINKERING_AND_TUNING.md`](TINKERING_AND_TUNING.md) | When BasinKV helps vs when stock wins, copy-paste recipes, knob/tradeoff matrix (`int8` + Quest default vs `wht_int4` + `sphere_int4` compression tier), and verification commands. |
| [`../integrations/README.md`](../integrations/README.md) | Unified feature matrix across `llama.cpp`, SGLang, and vLLM V1 plus upstream PR packaging checklists. |
| [`../integrations/llamacpp/README.md`](../integrations/llamacpp/README.md) | C++17/CUDA core architecture, consumer GPU memory budgets, pinned patch install, all CLI flags, and standalone `nvcc` tests. |
| [`../integrations/sglang/README.md`](../integrations/sglang/README.md) | SGLang quickstart, precision presets, `NEXTN` MTP draft ring, cold sparse prefill, and `OKVP1` prefix cache. |
| [`../integrations/sglang/WIRING_PATCH.md`](../integrations/sglang/WIRING_PATCH.md) | File-by-file SGLang hook map, runtime contract, validation status, and known scope limits. |
| [`../integrations/vllm/README.md`](../integrations/vllm/README.md) | Mode 1 zero-fork `OasisKVConnector` (`OKVP1` RAM/NVMe prefix cache) and Mode 2 `OasisVllmAttentionBackend` (3-hook sparse decode). |

## Raw Benchmark Log & Harnesses

- [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md): Chronological engineering log of hardware measurements across T4, L4, A100-80GB, and H100-80GB. Section numbers such as `§8.18C` or `§8.20C` referenced in chart scripts and tuning notes correspond to sections in this file.
- [`../benchmarks/oasiskv/README.md`](../benchmarks/oasiskv/README.md): Index of primary serving benchmarks, paper evaluation harnesses, and earlier stage microbenchmarks.

## Figures & Chart Generators

Figures are organized into two directories by generator:

### 1. Publication SVGs (`docs/figures/`)

Generated deterministically using Python stdlib only by [`../scripts/generate_oasiskv_charts.py`](../scripts/generate_oasiskv_charts.py) and verified byte-for-byte in `tests/test_release_and_vllm_smoke.py`:

- [`figures/fig1_sglang_throughput.svg`](figures/fig1_sglang_throughput.svg): SGLang multi-user throughput on `Qwen3.8-27B` BF16 (1x A100-80GB, up to `1.024M` active tokens).
- [`figures/fig2_llamacpp_scaling.svg`](figures/fig2_llamacpp_scaling.svg): Flat `llama.cpp` decode throughput across context depth (`Qwen3-8B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B` on A100-80GB PCIe).
- [`figures/fig3_quality_memory_pareto.svg`](figures/fig3_quality_memory_pareto.svg): Quality preservation vs host and disk KV footprint compression (`INT8` vs `WHT-INT4`).
- [`figures/fig4_prefix_cache_speedup.svg`](figures/fig4_prefix_cache_speedup.svg): Tiered RAM and NVMe prefix cache speedups across SGLang and `llama.cpp`.

### 2. Launch & Paper PNGs (`docs/zellige/figures/`)

Generated with Matplotlib by [`../scripts/generate_zellige_charts.py`](../scripts/generate_zellige_charts.py):

- [`zellige/figures/fig1_h100_fp8_roofline.png`](zellige/figures/fig1_h100_fp8_roofline.png): H100 FP8 aggregate decode throughput and `B = 16` batch wall times (`Qwen3.8-27B-FP8` and `Qwen3.6-35B-A3B-FP8`).
- [`zellige/figures/fig2_context_decode_flat.png`](zellige/figures/fig2_context_decode_flat.png): Context-depth decode scaling across UVA, async non-UVA fallback, and non-Qwen Mamba2 hybrids (Granite, Nemotron).
- [`zellige/figures/fig3_paired_quality.png`](zellige/figures/fig3_paired_quality.png): Paired quality checks (stratified LongBench v2 `n = 80`, Granite pure-NoPE, and sparse-prefill quality config).
- [`zellige/figures/fig4_cold_sparse_prefill_ttft.png`](zellige/figures/fig4_cold_sparse_prefill_ttft.png): Cold block-sparse prefill TTFT on H100 (`64K` to `240K`) and standalone Triton tile microbenchmarks.
- [`zellige/figures/fig5_vllm_prefix_cache.png`](zellige/figures/fig5_vllm_prefix_cache.png): Live vLLM V1 zero-fork Mode 1 prefix cache latency and NVMe footprint.
- [`zellige/figures/fig6_l4_24gb_256k.png`](zellige/figures/fig6_l4_24gb_256k.png): `Qwen3.6-35B-A3B` Q4_K_M at 256K on a 24 GB NVIDIA L4 where stock `llama.cpp` OOMs from 64K onward.
