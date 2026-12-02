# BasinKV Supported Models & Architectures

This page separates what BasinKV **architecturally supports** (matching upstream attention and memory-pool topologies) from models **live-verified with real weights on GPU** across `llama.cpp`, SGLang, and vLLM V1.

Measured results: [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md). Engine setup: [`../integrations/README.md`](../integrations/README.md). Presets and limits: [`TINKERING_AND_TUNING.md`](TINKERING_AND_TUNING.md).

## Status legend

- **Live-Verified:** end-to-end inference with real model weights on GPU (throughput, VRAM, and/or retrieval quality measured).
- **Wired & Kernel-Tested:** engine wiring, memory-pool and attention routing, and unit plus CUDA kernel parity tests pass (including `D = 512` kernels and live CUDA graph replay where applicable); a real-weights run on that engine is still pending.
- **Architecturally Supported:** uses the same upstream attention and KV-cache classes as a Live-Verified or Wired family (`llama_kv_cache`, `llama_memory_hybrid`, `llama_kv_cache_iswa`, `MHATokenToKVPool`, `HybridLinearKVPool`, `SWAKVPool`) with compatible head dimensions.
- **Planned:** tracked follow-up work. Rejected at init today with a clear error.
- **Out of Scope:** structurally different KV geometry. Rejected at init.

## Model-specific settings at a glance

Most models need only the standard preset (`int8` host KV, Quest `int8`, `alpha = 0.25`, `W = 2,048`). These are the exceptions.

| Model family | What to change | Why |
|---|---|---|
| Pure full-attention models with 32+ layers (`Qwen3-8B`, Llama 3, `Qwen2.5`) | `--oasiskv-resident 4096` / `"resident_tokens": 4096` | Protects multi-layer recall (`0/28` discordant RULER items at 16K/32K with `W = 4,096`). |
| `gpt-oss` (`D = 64`, learned `sinks`) | Stay on Quest `int8` + `int8` host KV | Quest + INT8 is the tier that passed the 31K `llama.cpp` passkey. |
| Gemma 4 31B / 26B-A4B (`D = 512`) | Nothing | `llama.cpp` auto alpha picks `0.25` for `D >= 256`; `scaling = 1.0` is handled by the backends. |
| Gemma 4 E4B / E2B, Gemma 3n (Shared-KV) | Nothing | Shared tail layers alias the owner's host KV and index automatically. `llama.cpp` prompt-cache files use `OKVS1` v3 for these models. |
| Inkling 2 Mini (`rel_extent = 1024`) | Nothing (`local_blocks` is auto-raised to `>= 65` at `B = 16`) | Keeps every token within the relative-bias extent inside the local ring. On SGLang it awaits the upstream `inkling2_loop` model class. |
| Any SWA hybrid on SGLang (Gemma 2/3/4, gpt-oss, Inkling) | `"cache_mode": "off"` (the default) | The SGLang `OKVP1` prefix cache does not yet snapshot SWA pools; enabling it raises at init. |
| Recurrent hybrids on vLLM V1 (Qwen3.5/3.6/3.8, Granite-4.0-H, Nemotron) | Use `llama.cpp` or SGLang | vLLM Mode 1 rejects recurrent (Mamba / GDN) KV groups at init. |
| MLA models (DeepSeek-V3/R1, GLM-5, Kimi K2) | Not supported | See the compatibility matrix below. |

---

## 1. Live-Verified Models (Real Weights on GPU)

Every row below was executed end-to-end with real checkpoints on real NVIDIA GPUs. Detailed benchmark tables live in [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md).

| Model | Architecture | Global Head Geometry | `llama.cpp` | `SGLang` | `vLLM V1` (Mode 1) | Hardware & Checks Passed |
|---|---|---|---|---|---|---|
| **`Qwen3.6-35B-A3B`** (`Q4_K_M`, `FP8`) | Recurrent Hybrid (30 GDN + 10 Full) | `H_q=16, H_kv=2, D=256` (64 RoPE) | **Live-Verified** | **Live-Verified** | Planned (Recurrent HMA) | L4 24 GB @ 256K (`67.1 tok/s`, 64K/203K passkeys); A100 @ 256K (`141.1 tok/s`, `1.49x`, 18/18 coding, 96.2% 240K retrieval, LongBench v2); H100 FP8 SGLang |
| **`Qwen3.8-27B`** (`Q4_K_M`, `BF16`, `FP8`) | Recurrent Hybrid (48 GDN + 16 Full) | `H_q=24, H_kv=4, D=256` (64 RoPE) | **Live-Verified** | **Live-Verified** | Planned (Recurrent HMA) | A100 @ 128K (`50 tok/s`, 18/18 coding); A100 BF16 SGLang `B=16 x 64K` (`1.024M` tok, `581.4 tok/s` w/ MTP); H100 FP8 SGLang (`470.4 tok/s`, 16/16 passkeys, 40/40 RULER, 240K cold sparse prefill) |
| **`Qwen3-8B`** (`Q4_K_M`, `BF16`) | Dense GQA (36 Full) | `H_q=32, H_kv=8, D=128` (128 RoPE) | **Live-Verified** | **Live-Verified** | **Live-Verified** | A100 `llama.cpp` @ 128K (`124.3 tok/s`, `2.29x`, 16/18 coding); L4 SGLang (`2.95x` multi-user, 5/5 RULER); A100 SGLang & vLLM `v0.19.1` `OKVP1` RAM/NVMe (6/6 live `vllm serve`) |
| **`IBM Granite-4.0-H-Small`** (`Q4_K_M`) | Recurrent Hybrid (36 Mamba2 + 4 Full) | `H_q=40, H_kv=8, D=128` (**0 RoPE / pure NoPE**) | **Live-Verified** | Architecturally Supported | Planned (Recurrent HMA) | H100 `llama.cpp` @ 128K (`152.5 tok/s`, `1.13x`, 28-sample paired 64K+128K RULER) |
| **`NVIDIA Nemotron-Nano-9B-v2`** (`Q4_K_M`) | Recurrent Hybrid (52 Mamba2/MLP + 4 Full) | `H_q=32, H_kv=8, D=128` (64 RoPE) | **Live-Verified** | Architecturally Supported | Planned (Recurrent HMA) | H100 `llama.cpp` @ 128K (`228.2 tok/s`, `1.18x`, flat decode across depth) |
| **`Gemma 4 31B`** (`Q4_K_M`) | Dual-Geometry SWA + Full Dense (50 SWA-1024 `D=256` + 10 Full `D=512`, `k_eq_v`) | `H_q=32, H_kv=4, D=512` (partial RoPE, `scaling=1.0`) | **Live-Verified** | Architecturally Supported (`Gemma 4 26B-A4B` Live-Verified) | Architecturally Supported (`Gemma 4 26B-A4B` Live-Verified) | A100 `llama.cpp`: 100% short greedy parity & 30K passkey PASS (`Quest+INT8` and `Sphere+WHT4`); `41.3 t/s` @ 128K (`1.26x` vs `32.8 t/s` stock, `Sphere+WHT4`), `38.5 t/s` (`1.17x`, `Quest+INT8`); caps 10 GiB F16 global KV -> `160 MiB` |
| **`Gemma 4 26B-A4B`** (`UD-IQ4_NL`, `BF16`) | Dual-Geometry SWA + Full MoE (25 SWA-1024 `D=256` + 5 Full `D=512`, `k_eq_v`) | `H_q=16, H_kv=2, D=512` (partial RoPE, `scaling=1.0`) | **Live-Verified** | **Live-Verified** | **Live-Verified** (`SupportsHMA`) | A100 `llama.cpp`: `115.3 t/s` @ 128K (`1.17x`), 30K passkey PASS; A100 `SGLang`: 100% short greedy parity & 28K passkey PASS on both tiers (`82.95 t/s` `Sphere+WHT4`); A100 unmodified `vLLM 0.34.0`: cold -> warm (`3.84x` faster `int8`) -> restart NVMe reload (`0.694s`, `736 MB` `wht_int4`, exact match, 6 HMA groups `g0..g5`) |
| **`Gemma 4 E4B`** (`Q4_K_M`, `BF16`) | Shared-KV SWA + Full Dense (42L, `num_kv_shared_layers=18`, `D=512` global) | `H_q=8, H_kv=2, D=512` (shared tail layers alias owner cold KV + index) | **Live-Verified** | **Live-Verified** | Architecturally Supported (`SupportsHMA`) | L4 `llama.cpp`: `61.5 t/s` @ 128K (`1.94x`), 30K passkey PASS, plus `-np 4` parallel slots (`4/4` concurrent passkeys, shared-prefix cache + rollback, `95.1 t/s` agg in both `-kvu` and `--no-kv-unified`); A100 `SGLang`: deduplicated `owner_layer_num` host compaction, 100% short greedy parity & 28K passkey PASS on both `Quest+INT8` and `Sphere+WHT4` (`72.22 t/s`) |
| **`Gemma 3 27B`** (`Q4_K_M`, `BF16`) | SWA + Full Dense (52 SWA-1024 + 10 Full) | `H_q=32, H_kv=16, D=128` | **Live-Verified** | **Live-Verified** | Architecturally Supported (`Gemma 3 4B` Live-Verified) | A100 `llama.cpp`: `46.5 t/s` @ 128K (`1.23x`), 30K passkey PASS; A100 `SGLang`: 100% short greedy parity & 28K passkey PASS on both tiers (`24.75 t/s` `Quest+INT8`, `22.94 t/s` `Sphere+WHT4`) |
| **`Gemma 3 4B`** (`BF16`) | SWA + Full Dense (28 SWA-1024 + 6 Full) | `H_q=8, H_kv=4, D=256` | Architecturally Supported | Architecturally Supported | **Live-Verified** (`SupportsHMA`) | A100 unmodified `vLLM 0.34.0`: cold -> warm (`4.14x` faster `int8`) -> restart NVMe reload across 7 HMA groups `g0..g6` (`0.556s`, `456 MB` `wht_int4`, exact match, 3/3 passkeys PASS) |
| **`gpt-oss 20B`** (`Q4_K_M`, `BF16`) | SWA + Full MoE + Learned Sinks (12 SWA-128 + 12 Full) | `H_q=64, H_kv=8, D=64` (learned attention `sinks`) | **Live-Verified** | **Live-Verified** | Architecturally Supported (`SupportsHMA`) | A100 `llama.cpp`: `142.8 t/s` @ 128K, 31K passkey PASS (`Quest+INT8`); A100 `SGLang`: 100% short greedy parity & 28K passkey PASS (`Quest+INT8`) |
| **`Inkling 2 Mini`** (`UD-Q4_K_M`) | Looped ShortConv + SWA + Rel-Bias (24 phys -> 48 visits: 40 SWA-1024 + 8 Full, `rel_extent=1024`) | `H_q=16, H_kv=4, D=128` (**0 RoPE / pure NoPE**, per-query sink) | **Live-Verified** | Wired & Kernel-Tested* | Planned | A100 `llama.cpp`: 100% short greedy parity & 35K passkey PASS (both tiers, auto `local_blocks=65`), `64.4 t/s` @ 64K (`1.08x`), `1.07x` @ 128K. *Pinned upstream SGLang `a3f0bff5` registers `InklingForConditionalGeneration` only (not `inkling2_loop`). |
| **`Qwen3.5-9B`** (`BF16`) | Recurrent Hybrid (24 GDN + 8 Full) | `H_q=16, H_kv=4, D=256` (64 RoPE) | Architecturally Supported | **Live-Verified** (PyTorch/pool) | Planned (Recurrent HMA) | L4 22 GB native 262K hybrid verification |
| **`Qwen2.5-3B-Instruct`** (`FP16`, `BF16`) | Dense GQA (36 Full) | `H_q=16, H_kv=2, D=128` (128 RoPE) | Architecturally Supported | **Live-Verified** | Architecturally Supported | T4 14.6 GB & L4 22 GB CUDA-graphed decode + speculative verification |

---

## 2. Architectural Compatibility Matrix (All Engines)

BasinKV attaches only to **global full-attention layers** for sparse working-set offload (`llama.cpp`, `SGLang`, `vLLM V1` Mode 2), while `vLLM V1` Mode 1 (`OasisKVConnector`, `SupportsHMA`) atomically caches and restores all Full + SWA KV cache groups. Sliding-window attention (SWA) rings and recurrent layers (Gated DeltaNet, Mamba, Mamba2, ShortConv) stay completely native inside each engine.

| Architecture Family | Representative Models | `llama.cpp` | `SGLang` | `vLLM V1` | Technical Notes |
|---|---|---|---|---|---|
| **Dense GQA / MHA** | `Qwen3`, `Qwen2.5`, `Llama 3 / 3.1 / 3.3`, `Mistral` (non-SWA / `Mistral 3`), `Phi-4`, `Yi`, `OLMo 2` | **Live-Verified** (`Qwen3-8B`); others Architecturally Supported | **Live-Verified** (`Qwen3-8B`, `Qwen2.5-3B`); others Architecturally Supported | **Live-Verified** (`Qwen3-8B`); others Architecturally Supported | Use `resident_tokens = 4096` (`--oasiskv-resident 4096`) on pure full-attention models with 32+ layers. |
| **Recurrent + Full-Attn Hybrids** | `Qwen3.5 / 3.6 / 3.8` (GDN), `IBM Granite-4.0-H` (Mamba2), `NVIDIA Nemotron-Nano / H` (Mamba2), `Jamba` (Mamba), `Falcon-H1` (parallel Mamba2 + Attn), `Bamba` | **Live-Verified** (`Qwen3.6`, `Qwen3.8`, `Granite-4.0-H`, `Nemotron-Nano`); others Architecturally Supported | **Live-Verified** (`Qwen3.6`, `Qwen3.8`, `Qwen3.5`); others Architecturally Supported | Planned (Recurrent HMA; explicitly rejected at init) | Recurrent state stays untouched inside `llama_memory_hybrid::mem_recr` / SGLang `MambaPool`. Works on partial-RoPE and 100% pure-NoPE models. |
| **SWA + Full-Attn Hybrids (`D <= 256`)** | **`Gemma 3`** (**4B**/12B/**27B**), **`gpt-oss`** (**20B**/120B, learned `sinks`), `Gemma 2` (9B/27B, `logit_cap = 50`), `Phi-3 SWA`, `Mistral-7B-v0.1` (SWA) | **Live-Verified** (`Gemma 3 27B`, `gpt-oss 20B`); others Architecturally Supported (`llama_kv_cache_iswa`) | **Live-Verified** (`Gemma 3 27B`, `gpt-oss 20B`; `SWAKVPool`, `cache_mode = "off"`) | **Live-Verified** (`Gemma 3 4B` Mode 1 `SupportsHMA`; Mode 2 SWA + sinks + soft-cap unit-tested) | `logit_cap` and attention `sinks` are wired on both global and SWA layers. Use `Quest + INT8` default on narrow `D = 64` (`gpt-oss`). |
| **Dual-Geometry SWA + `D = 512` Hybrids (no shared KV)** | **`Gemma 4 31B`**, **`Gemma 4 26B-A4B`** (`global D = 512`, `SWA D = 256`, `k_eq_v = True`, `scaling = 1.0`, `num_kv_shared_layers = 0`) | **Live-Verified** (**`Gemma 4 31B`**, **`Gemma 4 26B-A4B`**, unmodified `ggml_flash_attn_ext` via shared `ne[2] = 1` mask) | **Live-Verified** (**`Gemma 4 26B-A4B`**; `SWAKVPool` dual geometry, `scaling = 1.0` sync, dynamic FlashInfer `D = 512` probe, `cache_mode = "off"`) | **Live-Verified** (**`Gemma 4 26B-A4B`** Mode 1 `SupportsHMA` across 6 groups `g0..g5` on unmodified `vLLM 0.34.0`) | Post-norm/RoPE `K != V` is handled transparently. `D = 512` CUDA kernels (`SphereIndex`, `WHT-INT4`, `Quest INT8`, Triton sparse prefill) verified on GPU and live on all three engines. |
| **Looped ShortConv + SWA + Rel-Bias Hybrids** | **`Inkling 2 Mini`** (24 phys -> 48 visits, 8 global `D = 128, n_rot = 0`, 40 SWA-1024, `rel_extent = 1024`, per-query sink) | **Live-Verified** (`Inkling 2 Mini`, `llama_memory_hybrid_iswa_rel`, CUDA-graph-safe `hot_rel_pos`, auto `local_blocks >= 65`) | **Wired & Kernel-Tested** (`InklingShortConvHybridAttnBackend`, `rel_bias`, per-query sinks, auto `local_blocks >= 65`, `cache_mode = "off"`; awaiting upstream `inkling2_loop` model class) | Planned | Auto-clamps `local_blocks >= 1 + ceil((rel_extent - 1) / B)` (`65` at `B = 16`) so every token within `dist < 1024` stays inside the head-invariant local ring, even on block boundaries (`open_off == 0`). |
| **Shared-KV Tail Layers (`num_kv_shared_layers > 0`)** | **`Gemma 4 E4B`**, `Gemma 4 E2B`, `Gemma 3n` | **Live-Verified** (**`Gemma 4 E4B`**; `Gemma 4 E2B` & `Gemma 3n` Architecturally Supported via `layer_kv_source` aliasing + OKVS1 v3) | **Live-Verified** (**`Gemma 4 E4B`** via deduplicated `layer_kv_source` aliasing; `Gemma 4 E2B` & `Gemma 3n` Architecturally Supported) | Architecturally Supported (`SupportsHMA`) | Shared tail layers alias the owner's host cold KV and block index (zero extra host RAM or index VRAM) while keeping private GPU hot slabs for independent per-layer top-k selection. |
| **Multi-Head Latent Attention (MLA)** | `DeepSeek-V3 / R1 / V3.2 / V4`, `GLM-5`, `Kimi K2` | Out of Scope (explicitly rejected at init) | Out of Scope (explicitly rejected at init) | Out of Scope (explicitly rejected at init) | MLA stores a single K-only compressed latent (`H_kv = 1`, `d_k = 576 != d_v = 512`) and already compresses KV `18x-32x` natively. Requires a dedicated latent-space pool rather than paired GQA slabs. |

---

## 3. Head Dimension, RoPE, and Quantization Compatibility

| Mode / Component | Supported Head Dimensions (`D`) | RoPE Support | Notes |
|---|---|---|---|
| **Quest `INT8` + `INT8` host KV** (quality default) | `16 <= D <= 2048` (all common dims: `64`, `96`, `128`, `192`, `256`, `512`, ...) | Full RoPE, partial RoPE (`alpha = 0.25`), and 0-RoPE / pure NoPE | Recommended starting point for `llama.cpp`, SGLang, and vLLM V1. |
| **`SphereIndex` (`sphere_int4`) + `WHT-INT4` host KV** (high-compression tier) | `D in {64, 128, 192, 256, 320, 512}` | Full RoPE, partial RoPE (`r_rope` / `r_nope` split), and 0-RoPE / pure NoPE | Zero-SMEM warp-shuffle WHT kernels in CUDA (C++ and Python). |
| **Triton block-sparse prefill (`sparse_prefill.py`)** | `D in {64, 128, 256, 512}` | All | `D = 512` uses `BLOCK_M = 16, BLOCK_N = 32, num_stages = 1` (<= 64 KB SMEM); CUDA parity verified on A100-80GB. |
| **Lossless BF16/FP16 host KV (`pcie_quant = "none"`)** | Any engine-supported `D` | All | Available in SGLang and vLLM V1. |
| **Hybrid SWA prefix caching (`OKVP1` / `OKVS1`)** | Same as above | Same as above | Live-verified on **vLLM V1 Mode 1** (`SupportsHMA`, atomic multi-group Full + SWA `OKVP1` across `g0..gN`, 4D `[B, H, N, C]` views on `vLLM 0.34.0`) and `llama.cpp` (`OKVS1` v2, or v3 with the exact Shared-KV sharing map); SGLang hybrid SWA currently uses `cache_mode = "off"`. |
