# BasinKV Supported Models & Architectures

This page separates what BasinKV **architecturally supports** (matching upstream attention and memory-pool topologies) from models **live-verified with real weights on GPU** across `llama.cpp`, `SGLang`, and `vLLM V1`.

For measured benchmark tables and engine setup guides, see [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md) and [`../integrations/README.md`](../integrations/README.md).

## Status Legend

- **Live-Verified:** End-to-end inference run with real model weights on GPU (throughput, VRAM, and/or retrieval quality measured).
- **Wired & Kernel-Tested:** Engine wiring, memory-pool/attention routing, and unit + CUDA kernel parity tests pass (including `D = 512` CUDA kernels and live `CUDAGraph` replay where applicable), pending a real-weights checkpoint run on that engine.
- **Architecturally Supported:** Uses the exact same upstream attention and KV-cache classes as a Live-Verified or Wired family (`llama_kv_cache`, `llama_memory_hybrid`, `llama_kv_cache_iswa`, `MHATokenToKVPool`, `HybridLinearKVPool`, `SWAKVPool`) with compatible head dimensions.
- **Planned:** Tracked follow-up work (explicitly rejected at init today).
- **Out of Scope:** Structurally different KV geometry (explicitly rejected at init).

---

## 1. Live-Verified Models (Real Weights on GPU)

Every row below was executed end-to-end with real checkpoints on real NVIDIA GPUs. Detailed benchmark tables live in [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md).

| Model | Architecture | Global Head Geometry | `llama.cpp` | `SGLang` | `vLLM V1` (Mode 1) | Hardware & Checks Passed |
|---|---|---|---|---|---|---|
| **`Qwen3.6-35B-A3B`** (`Q4_K_M`, `FP8`) | Recurrent Hybrid (30 GDN + 10 Full) | `H_q=16, H_kv=2, D=256` (64 RoPE) | **Live-Verified** | **Live-Verified** | Planned (HMA) | L4 24 GB @ 256K (`67.1 tok/s`, 64K/203K passkeys); A100 @ 256K (`141.1 tok/s`, `1.49x`, 18/18 coding, 96.2% 240K retrieval, LongBench v2); H100 FP8 SGLang |
| **`Qwen3.8-27B`** (`Q4_K_M`, `BF16`, `FP8`) | Recurrent Hybrid (48 GDN + 16 Full) | `H_q=24, H_kv=4, D=256` (64 RoPE) | **Live-Verified** | **Live-Verified** | Planned (HMA) | A100 @ 128K (`50 tok/s`, 18/18 coding); A100 BF16 SGLang `B=16 x 64K` (`1.024M` tok, `581.4 tok/s` w/ MTP); H100 FP8 SGLang (`470.4 tok/s`, 16/16 passkeys, 40/40 RULER, 240K cold sparse prefill) |
| **`Qwen3-8B`** (`Q4_K_M`, `BF16`) | Dense GQA (36 Full) | `H_q=32, H_kv=8, D=128` (128 RoPE) | **Live-Verified** | **Live-Verified** | **Live-Verified** | A100 `llama.cpp` @ 128K (`124.3 tok/s`, `2.29x`, 16/18 coding); L4 SGLang (`2.95x` multi-user, 5/5 RULER); A100 SGLang & vLLM `v0.19.1` `OKVP1` RAM/NVMe (6/6 live `vllm serve`) |
| **`IBM Granite-4.0-H-Small`** (`Q4_K_M`) | Recurrent Hybrid (36 Mamba2 + 4 Full) | `H_q=40, H_kv=8, D=128` (**0 RoPE / pure NoPE**) | **Live-Verified** | Architecturally Supported | Planned (HMA) | H100 `llama.cpp` @ 128K (`152.5 tok/s`, `1.13x`, 28-sample paired 64K+128K RULER) |
| **`NVIDIA Nemotron-Nano-9B-v2`** (`Q4_K_M`) | Recurrent Hybrid (52 Mamba2/MLP + 4 Full) | `H_q=32, H_kv=8, D=128` (64 RoPE) | **Live-Verified** | Architecturally Supported | Planned (HMA) | H100 `llama.cpp` @ 128K (`228.2 tok/s`, `1.18x`, flat decode across depth) |
| **`Gemma 4 31B`** (`Q4_K_M`) | Dual-Geometry SWA + Full Dense (50 SWA-1024 `D=256` + 10 Full `D=512`, `k_eq_v`) | `H_q=32, H_kv=4, D=512` (partial RoPE, `scaling=1.0`) | **Live-Verified** | Wired & Kernel-Tested | Planned (HMA) | A100 `llama.cpp`: 100% short greedy parity & 30K passkey PASS (`Quest+INT8` and `Sphere+WHT4`); `41.3 t/s` @ 128K (`1.26x` vs `32.8 t/s` stock, `Sphere+WHT4`), `38.5 t/s` (`1.17x`, `Quest+INT8`); caps 10 GiB F16 global KV -> `160 MiB` |
| **`Gemma 4 26B-A4B`** (`UD-IQ4_NL`) | Dual-Geometry SWA + Full MoE (25 SWA-1024 `D=256` + 5 Full `D=512`, `k_eq_v`) | `H_q=16, H_kv=2, D=512` (partial RoPE, `scaling=1.0`) | **Live-Verified** | Wired & Kernel-Tested | Planned (HMA) | A100 `llama.cpp`: 100% short greedy parity & 30K passkey PASS (`Quest+INT8` and `Sphere+WHT4`); `121.8 t/s` @ 64K (`1.09x`), `115.3 t/s` @ 128K (`1.17x` vs `98.5 t/s` stock) |
| **`Gemma 4 E4B`** (`Q4_K_M`) | Shared-KV SWA + Full Dense (42L, `num_kv_shared_layers=18`, `D=512` global) | `H_q=8, H_kv=2, D=512` (shared tail layers alias owner cold KV + index) | **Live-Verified** | Planned | Planned (HMA) | L4 24 GB `llama.cpp`: 100% short greedy parity & 30K passkey PASS (`Quest+INT8` and `Sphere+WHT4`); `61.5 t/s` @ 128K (`1.94x` vs `31.7 t/s` stock, `Sphere+WHT4`), `57.5 t/s` (`1.81x`, `Quest+INT8`) |
| **`Gemma 3 27B`** (`Q4_K_M`) | SWA + Full Dense (52 SWA-1024 + 10 Full) | `H_q=32, H_kv=16, D=128` | **Live-Verified** | Wired & Kernel-Tested | Planned (HMA) | A100 `llama.cpp`: 100% short greedy parity & 30K passkey PASS (`Quest+INT8` and `Sphere+WHT4`); `46.5 t/s` @ 128K (`1.23x` vs `37.9 t/s` stock) |
| **`gpt-oss 20B`** (`Q4_K_M`) | SWA + Full MoE + Learned Sinks (12 SWA-128 + 12 Full) | `H_q=64, H_kv=8, D=64` (learned attention `sinks`) | **Live-Verified** | Wired & Kernel-Tested | Planned (HMA) | A100 `llama.cpp`: 100% short greedy parity (both tiers); 31K passkey PASS in `Quest+INT8` (`142.8 t/s` @ 128K vs `140.3 t/s` stock; use `Quest+INT8` default at `D=64`) |
| **`Inkling 2 Mini`** (`UD-Q4_K_M`) | Looped ShortConv + SWA + Rel-Bias (24 phys -> 48 visits: 40 SWA-1024 + 8 Full, `rel_extent=1024`) | `H_q=16, H_kv=4, D=128` (**0 RoPE / pure NoPE**, per-query sink) | **Live-Verified** | Wired & Kernel-Tested | Planned | A100 `llama.cpp`: 100% short greedy parity & 35K passkey PASS (`Quest+INT8` and `Sphere+WHT4`, auto `local_blocks=65`); `64.4 t/s` @ 64K (`1.08x` vs `59.4 t/s` stock), `1.07x` @ 128K |
| **`Qwen3.5-9B`** (`BF16`) | Recurrent Hybrid (24 GDN + 8 Full) | `H_q=16, H_kv=4, D=256` (64 RoPE) | Architecturally Supported | **Live-Verified** (PyTorch/pool) | Planned (HMA) | L4 22 GB native 262K hybrid verification |
| **`Qwen2.5-3B-Instruct`** (`FP16`, `BF16`) | Dense GQA (36 Full) | `H_q=16, H_kv=2, D=128` (128 RoPE) | Architecturally Supported | **Live-Verified** | Architecturally Supported | T4 14.6 GB & L4 22 GB CUDA-graphed decode + speculative verification |

---

## 2. Architectural Compatibility Matrix (All Engines)

BasinKV attaches only to **global full-attention layers**. Sliding-window attention (SWA) rings and recurrent layers (Gated DeltaNet, Mamba, Mamba2, ShortConv) stay completely native inside each engine.

| Architecture Family | Representative Models | `llama.cpp` | `SGLang` | `vLLM V1` | Technical Notes |
|---|---|---|---|---|---|
| **Dense GQA / MHA** | `Qwen3`, `Qwen2.5`, `Llama 3 / 3.1 / 3.3`, `Mistral` (non-SWA / `Mistral 3`), `Phi-4`, `Yi`, `OLMo 2` | **Live-Verified** (`Qwen3-8B`); others Architecturally Supported | **Live-Verified** (`Qwen3-8B`, `Qwen2.5-3B`); others Architecturally Supported | **Live-Verified** (`Qwen3-8B`); others Architecturally Supported | Use `resident_tokens = 4096` (`--oasiskv-resident 4096`) on pure full-attention models with 32+ layers. |
| **Recurrent + Full-Attn Hybrids** | `Qwen3.5 / 3.6 / 3.8` (GDN), `IBM Granite-4.0-H` (Mamba2), `NVIDIA Nemotron-Nano / H` (Mamba2), `Jamba` (Mamba), `Falcon-H1` (parallel Mamba2 + Attn), `Bamba` | **Live-Verified** (`Qwen3.6`, `Qwen3.8`, `Granite-4.0-H`, `Nemotron-Nano`); others Architecturally Supported | **Live-Verified** (`Qwen3.6`, `Qwen3.8`, `Qwen3.5`); others Architecturally Supported | Planned (vLLM HMA multi-group) | Recurrent state stays untouched inside `llama_memory_hybrid::mem_recr` / SGLang `MambaPool`. Works on partial-RoPE and 100% pure-NoPE models. |
| **SWA + Full-Attn Hybrids (`D <= 256`)** | **`Gemma 3`** (4B/12B/**27B**), **`gpt-oss`** (**20B**/120B, learned `sinks`), `Gemma 2` (9B/27B, `logit_cap = 50`), `Phi-3 SWA`, `Mistral-7B-v0.1` (SWA) | **Live-Verified** (`Gemma 3 27B`, `gpt-oss 20B`); others Architecturally Supported (`llama_kv_cache_iswa`) | **Wired & Kernel-Tested** (`SWAKVPool`, `cache_mode = "off"`) | Planned (vLLM HMA multi-group) | `logit_cap` and attention `sinks` are wired on both global and SWA layers. Use `Quest + INT8` default on narrow `D = 64` (`gpt-oss`). |
| **Dual-Geometry SWA + `D = 512` Hybrids (no shared KV)** | **`Gemma 4 31B`**, **`Gemma 4 26B-A4B`** (`global D = 512`, `SWA D = 256`, `k_eq_v = True`, `scaling = 1.0`, `num_kv_shared_layers = 0`) | **Live-Verified** (**`Gemma 4 31B`**, **`Gemma 4 26B-A4B`**, unmodified `ggml_flash_attn_ext` via shared `ne[2] = 1` mask) | **Wired & Kernel-Tested** (`SWAKVPool` dual geometry, `scaling = 1.0` sync, dynamic FlashInfer `D = 512` probe, `cache_mode = "off"`) | Planned (vLLM HMA multi-group) | Post-norm/RoPE `K != V` is handled transparently. `D = 512` CUDA kernels verified on GPU (`SphereIndex` FP32 + `dp4a`, `WHT-INT4`, `Quest INT8`) and live on both `Gemma 4 31B` and `26B-A4B`. |
| **Looped ShortConv + SWA + Rel-Bias Hybrids** | **`Inkling 2 Mini`** (24 phys -> 48 visits, 8 global `D = 128, n_rot = 0`, 40 SWA-1024, `rel_extent = 1024`, per-query sink) | **Live-Verified** (`Inkling 2 Mini`, `llama_memory_hybrid_iswa_rel`, CUDA-graph-safe `hot_rel_pos`, auto `local_blocks >= 65`) | **Wired & Kernel-Tested** (`InklingShortConvHybridAttnBackend`, `rel_bias`, per-query sinks, auto `local_blocks >= 65`, `cache_mode = "off"`) | Planned | Auto-clamps `local_blocks >= 1 + ceil((rel_extent - 1) / B)` (`65` at `B = 16`) so every token within `dist < 1024` stays inside the head-invariant local ring, even on block boundaries (`open_off == 0`). |
| **Shared-KV Tail Layers (`num_kv_shared_layers > 0`)** | **`Gemma 4 E4B`**, `Gemma 4 E2B`, `Gemma 3n` | **Live-Verified** (**`Gemma 4 E4B`**; `Gemma 4 E2B` & `Gemma 3n` Architecturally Supported via `layer_kv_source` aliasing + OKVS1 v3) | Planned (explicitly rejected at init) | Planned | Shared tail layers alias the owner's host cold KV and block index (zero extra host RAM or index VRAM) while keeping private GPU hot slabs for independent per-layer top-k selection. |
| **Multi-Head Latent Attention (MLA)** | `DeepSeek-V3 / R1 / V3.2 / V4`, `GLM-5`, `Kimi K2` | Out of Scope (explicitly rejected at init) | Out of Scope (explicitly rejected at init) | Out of Scope | MLA stores a single K-only compressed latent (`H_kv = 1`, `d_k = 576 != d_v = 512`) and already compresses KV `18x-32x` natively. Requires a dedicated latent-space pool rather than paired GQA slabs. |

---

## 3. Head Dimension, RoPE, and Quantization Compatibility

| Mode / Component | Supported Head Dimensions (`D`) | RoPE Support | Notes |
|---|---|---|---|
| **Quest `INT8` + `INT8` host KV** (quality default) | `16 <= D <= 2048` (all common dims: `64`, `96`, `128`, `192`, `256`, `512`, ...) | Full RoPE, partial RoPE (`alpha = 0.25`), and 0-RoPE / pure NoPE | Recommended starting point for both `llama.cpp` and SGLang. |
| **`SphereIndex` (`sphere_int4`) + `WHT-INT4` host KV** (high-compression tier) | `D in {64, 128, 192, 256, 320, 512}` | Full RoPE, partial RoPE (`r_rope` / `r_nope` split), and 0-RoPE / pure NoPE | Zero-SMEM warp-shuffle WHT kernels in CUDA (C++ and Python). |
| **Lossless BF16/FP16 host KV (`pcie_quant = "none"`)** | Any engine-supported `D` | All | Available in SGLang and vLLM V1. |
| **Hybrid SWA prefix caching (`OKVP1` / `OKVS1`)** | Same as above | Same as above | Supported on dense & recurrent-hybrid models; explicitly disabled (`cache_mode = "off"`) on SGLang hybrid SWA models until full + SWA window state are co-restored together. |
