# BasinKV

**Drop-in sparse KV offloading to RAM and NVMe for `llama.cpp`, `SGLang`, and `vLLM V1`: no retraining, no new weights, and unmodified FlashAttention/FlashInfer decode kernels inside CUDA graphs.**

Long-context serving hits a hard memory wall because KV cache grows linearly with context length. BasinKV bounds each full-attention head to a fixed GPU working set (`W = 2,048` tokens by default), offloads the full KV history to pinned host RAM or NVMe, scores evicted blocks on GPU, and prefetches needed blocks asynchronously over PCIe UVA behind layer compute. Because the resident GPU buffers have static shapes, native FlashAttention, FlashInfer, and full-model CUDA graphs run without modification.

- **Launch overview:** [zellige.ai/research/basinkv-launch](https://zellige.ai/research/basinkv-launch) ([local markdown](docs/paper/basinkv_launch_post.md))
- **Technical paper:** [zellige.ai/research/basinkv](https://zellige.ai/research/basinkv) ([local markdown](docs/paper/oasiskv_v2_paper.md))
- **Documentation hub:** [`docs/README.md`](docs/README.md)
- **Supported models & architectures:** [`docs/SUPPORTED_MODELS.md`](docs/SUPPORTED_MODELS.md)
- **Tuning & flag reference:** [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md)
- **Engine integration guides:** [`integrations/README.md`](integrations/README.md)
- **Benchmark log:** [`docs/summaries/benchmark-track-a-oasiskv.md`](docs/summaries/benchmark-track-a-oasiskv.md)

> **Attribution.** BasinKV is [Zellige](https://zellige.ai)'s open-source implementation and extension of the **OasisKV** lookahead-prefetch architecture by Can Xiao, Sukmin Cho, and colleagues ([arXiv:2608.08097](https://arxiv.org/abs/2608.08097), 2026). All measurements here come from our `llama.cpp`, SGLang, and vLLM V1 implementations. For v0.1 compatibility, Python modules and CLI flags retain the `oasiskv` namespace.

---

## Which Engine and Preset Should I Pick?

| Goal | Engine | Integration | Recommended starting preset | Guide |
|---|---|---|---|---|
| **Local or single-user long context (64K to 256K+)** on 24 GB to 80 GB GPUs | `llama.cpp` | Pinned wiring patch (`ca123ba76`) | `--oasiskv-index quest --oasiskv-alpha 0.25 --oasiskv-kv-quant int8 --oasiskv-cap 8` | [`integrations/llamacpp/README.md`](integrations/llamacpp/README.md) |
| **Multi-user high-concurrency serving** (optional `NEXTN` MTP & cold sparse prefill) | `SGLang` | Anchor installer (`apply_wiring.py`) | `"pcie_quant": "int8"`, `"index_quant": "int8"`, `"quest_alpha": 0.25`, `"successor_cofetch": true` | [`integrations/sglang/README.md`](integrations/sglang/README.md) |
| **Zero-fork RAM/NVMe prefix caching** on unmodified `vllm serve` | `vLLM V1` | Out-of-tree `KVConnectorBase_V1` plugin | `"cache_mode": "mixed"`, `"pcie_quant": "int8"` (no block index needed) | [`integrations/vllm/README.md`](integrations/vllm/README.md) |

**Choosing precision:**

- **Quality default (`int8` + Quest `alpha = 0.25`):** Recommended starting point for sparse decode in `llama.cpp` and SGLang. In our SGLang H100 logit ablation, `int8` matched uncompressed BF16 runner-up margins (`+13.00` vs `+12.50` nats under matched `SphereIndex` + MTP; `+12.75` exact / `+12.88` clean with `int8` + Quest `alpha = 0.25` + MTP) while halving host RAM and PCIe traffic. Zero-fork vLLM V1 persists host KV formats only (`none`, `int8`, or `wht_int4`) with no Quest or `SphereIndex` block index.
- **High-compression tier (`wht_int4` + `sphere_int4`, `beta = 0.10`):** Use when host RAM, NVMe capacity, GPU index VRAM (for example 256K on a 24 GB card), or extreme concurrency is the bottleneck. Cuts host KV another `1.97x` (`1.94x` on disk at `D = 128`) and shrinks the GPU index `3.82x` to `136 B/blk`.
- **Lossless host KV (`none` / BF16):** Available in SGLang and vLLM V1 (`"pcie_quant": "none"`) when host RAM is abundant.
- **Pure full-attention models (`Qwen3-8B`, Llama-3, 32+ attention layers):** Set `resident_tokens` / `--oasiskv-resident` to `4096` instead of `2048`. See [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md) for full tuning recipes.

---

## Quickstart

### `llama.cpp`

Full guide and flag reference: [`integrations/llamacpp/README.md`](integrations/llamacpp/README.md).

```bash
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout ca123ba76311290ec6ab041dd2058fed8d9f03d2
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp

cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-server llama-bench llama-cli -j

/tmp/llama.cpp/build-cuda/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -c 262144 -b 1024 -ub 1024 -fa on -np 1 \
  --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
  --oasiskv-index quest --oasiskv-alpha 0.25 --oasiskv-kv-quant int8
```

### SGLang

Full guide and wiring details: [`integrations/sglang/README.md`](integrations/sglang/README.md) and [`integrations/sglang/WIRING_PATCH.md`](integrations/sglang/WIRING_PATCH.md).

```bash
pip install -e .
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e /tmp/sglang/python
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B-FP8 --context-length 262144 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16 \
  --oasiskv-config '{"resident_tokens":2048,"sink_blocks":4,"local_blocks":8,"transfer_cap_c":16,"pcie_quant":"int8","index_quant":"int8","quest_alpha":0.25,"successor_cofetch":true,"lazy_host_slabs":true,"streaming_prefill":true,"draft_ring_window":4096,"draft_ring_sink":64}' \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --enable-linear-replayssm-spec
```

### vLLM V1 (zero-fork `OKVP1` prefix cache)

Full Mode 1 (zero-fork) and Mode 2 (sparse decode) guide: [`integrations/vllm/README.md`](integrations/vllm/README.md).

```bash
pip install -e .

vllm serve Qwen/Qwen3-8B --no-enable-prefix-caching --kv-transfer-config '{
  "kv_connector": "OasisKVConnector",
  "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cache_mode": "mixed",
    "pcie_quant": "int8",
    "prefix_cache_dir": "/tmp/basinkv_cache",
    "prefix_cache_ram_gb": 4.0,
    "prefix_cache_nvme_gb": 32.0
  }
}'
```

---

## Supported Model Architectures

Full architectural compatibility matrix and live-verified checkpoints across all three engines: [`docs/SUPPORTED_MODELS.md`](docs/SUPPORTED_MODELS.md).

| Model family | Examples | `llama.cpp` | `SGLang` | `vLLM V1` |
|---|---|---|---|---|
| **Dense GQA / MHA** (`D in {64..512}`) | `Qwen3-8B`, `Llama-3.1/3.3`, `Mistral`, `Phi-4` | Yes | Yes | Yes |
| **Recurrent + Full-Attn Hybrids** | `Qwen3.5/3.6/3.8` (GDN), `Granite-4.0-H`, `Nemotron-H`, `Jamba`, `Falcon-H1` | Yes | Yes | Planned (Recurrent HMA) |
| **SWA + Full-Attn Hybrids (`D <= 512`)** | `Gemma 4 31B / 26B-A4B` (`D = 512`, `scaling = 1.0`), `Gemma 2/3` (`logit_cap`), `gpt-oss 20B/120B` (`sinks`) | Yes (Live-Verified) | Yes (Live-Verified, `cache_mode = "off"`) | Yes (Live-Verified `SupportsHMA` on `v0.34.0`) |
| **Shared-KV Tail Layers (`num_kv_shared_layers > 0`)** | `Gemma 4 E4B / E2B`, `Gemma 3n` | Yes (Live-Verified on `E4B`) | Yes (Live-Verified on `E4B`) | Architecturally Supported (`SupportsHMA`) |
| **Looped ShortConv + SWA + Rel-Bias** | `Inkling 2 Mini` (`D = 128`, `rel_extent = 1024`, auto `local_blocks >= 65`) | Yes (Live-Verified) | Wired & Kernel-Tested (`cache_mode = "off"`) | Planned |
| **Multi-Head Latent Attention (MLA)** | `DeepSeek-V3/R1`, `GLM-5`, `Kimi K2` | Rejected cleanly | Rejected cleanly | Rejected cleanly |

---

## Benchmarks

| Engine & workload | Hardware | Stock baseline | **BasinKV** | Quality check |
|---|---|---|---|---|
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | NVIDIA L4 (24 GB) | CUDA OOM (from 64K) | **67.12 tok/s**, `84.8 MiB` GPU KV+idx (`21.4 GiB` peak) | Live 64K & 203K passkeys: **PASS** |
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | A100-80GB PCIe | 95.01 tok/s (`31.5 GiB`) | **141.12 tok/s (1.49x)**, `22.4 GiB` (`-8.91 GiB`) | 18/18 iterative coding; 96.2% retrieval @ 240K |
| **llama.cpp** `Qwen3-8B` Q4_K_M @ 128K | A100-80GB PCIe | 54.28 tok/s | **124.29 tok/s (2.29x)** | 16/18 coding (`W = 4,096`) |
| **llama.cpp** `Gemma 4 31B` Q4_K_M (`D = 512`, dense) @ 128K | A100-SXM4-80GB | 32.84 tok/s (`10 GiB` global KV) | **41.33 tok/s (1.26x)** (`Sphere+WHT4`) / `38.49` (`Quest+INT8`), `160 MiB` hot KV | 100% short parity; 30K passkey: **PASS** (both tiers) |
| **llama.cpp** `Gemma 4 26B-A4B` IQ4_NL (`D = 512`) @ 128K | A100-SXM4-80GB | 98.45 tok/s | **115.30 tok/s (1.17x)** (`Sphere+WHT4`) / `109.93` (`Quest+INT8`) | 100% short parity; 30K passkey: **PASS** (both tiers) |
| **llama.cpp** `Gemma 4 E4B` Q4_K_M (`num_kv_shared_layers = 18`) @ 128K | NVIDIA L4 (24 GB) | 31.69 tok/s | **61.46 tok/s (1.94x)** (`Sphere+WHT4`) / `57.50` (`1.81x`, `Quest+INT8`) | 100% short parity; 30K passkey: **PASS** (both tiers) |
| **llama.cpp** `Gemma 3 27B` Q4_K_M @ 128K | A100-SXM4-80GB | 37.88 tok/s | **46.47 tok/s (1.23x)** (`Quest+INT8`) / `46.39` (`1.22x`, `Sphere+WHT4`) | 100% short parity; 30K passkey: **PASS** (both tiers) |
| **llama.cpp** `gpt-oss 20B` Q4_K_M (`D = 64` + `sinks`) @ 128K | A100-SXM4-80GB | 140.25 tok/s | **142.84 tok/s** (`Quest+INT8`) / **168.74 (1.20x)** (`Sphere+WHT4`) | 100% short parity; 31K passkey: **PASS** (`Quest+INT8`) |
| **llama.cpp** `Inkling 2 Mini` Q4_K_M (looped + SWA) @ 64K / 128K | A100-SXM4-80GB | 59.39 tok/s @ 64K | **64.36 tok/s (1.08x)** @ 64K; **1.07x** @ 128K | 100% short parity; 35K passkey: **PASS** (both tiers) |
| **SGLang** `Qwen3.8-27B` BF16, `B = 16 x 64K` (1.02M tok) | 1x A100-80GB | OOM w/ MTP (~97 no-MTP cap) | **581.4 tok/s** w/ native MTP, `18.13 GB` free | **16/16** unique passkeys |
| **SGLang** `Qwen3.8-27B-FP8`, `B = 16 x 64K` (1.02M tok) | 1x H100-80GB | 358.0 tok/s FP8 KV (`264.8 s`) / 33.9 BF16 KV | **470.4 tok/s (1.31x)**, `130.3 s` wall (**2.03x** vs FP8 KV) | **16/16** passkeys; 5/5 64K RULER |
| **SGLang** cold block-sparse prefill @ 240K | 1x H100-80GB | 43.88 s dense streaming TTFT | **33.38 s (-10.50 s)** via fused Triton + UVA gather (`D = 64..512`) | **40/40** RULER fields (64K to 240K) |
| **SGLang** SWA + Shared-KV hybrids (`Gemma 4 26B-A4B`, `Gemma 4 E4B`, `Gemma 3 27B`, `gpt-oss 20B`) | 1x A100-80GB | Stock baseline | **`82.95 t/s`** (`26B-A4B`), **`72.22 t/s`** (`E4B` Shared-KV), **`24.75 t/s`** (`Gemma 3 27B`) | 100% exact short parity & 28K passkeys: **PASS** (4/4 models) |
| **vLLM V1** zero-fork `OKVP1` prefix cache (`Qwen3-8B`, `v0.19.1`) | A100-80GB PCIe | 961.4 ms repeated request | **456.5 ms** RAM / **702.4 ms** NVMe (`728.4 ms` post-restart) | `1.94x` smaller on disk vs INT8 |
| **vLLM V1** zero-fork `SupportsHMA` (`Gemma 4 26B-A4B`, `Gemma 3 4B`, `v0.34.0`) | A100-SXM4-80GB | `3.26 s` (`26B-A4B`) / `2.52 s` (`3-4B`) cold | **`0.85 s` warm (`3.84x`)** / **`0.69 s` restart (`wht_int4`, `736 MB`)**; **`0.61 s` (`4.14x`)** on `3-4B` | 4/4 passkeys **PASS** per tier; `1.97x` smaller on disk (`wht_int4` vs `int8`) |

### Single-user decode (`llama.cpp`)

![Flat decode throughput across context depth in llama.cpp on A100-80GB PCIe](docs/figures/fig2_llamacpp_scaling.svg)

![Qwen3.6-35B-A3B Q4_K_M at 256K on a 24 GB NVIDIA L4](docs/zellige/figures/fig6_l4_24gb_256k.png)

### Multi-user serving (`SGLang`)

![SGLang multi-user throughput on Qwen3.8-27B BF16 (1x A100-80GB)](docs/figures/fig1_sglang_throughput.svg)

![H100 FP8 aggregate decode throughput and B = 16 batch wall times](docs/zellige/figures/fig1_h100_fp8_roofline.png)

### Quality & tiered prefix caching

![Quality preservation vs host and disk KV footprint compression](docs/figures/fig3_quality_memory_pareto.svg)

![Tiered RAM and NVMe prefix cache speedup](docs/figures/fig4_prefix_cache_speedup.svg)

---

## Core Components

- **Fixed GPU working set (`W = 2,048` tokens/head default, [`src/oasiskv/pool.py`](src/oasiskv/pool.py)):** Sinks, retrieved sparse blocks, and a local ring sit inside static physical pages so native FlashAttention, FlashInfer, and CUDA graphs run unmodified.
- **Partial-RoPE radius weight (`alpha = 0.25`, [`src/oasiskv/selector.py`](src/oasiskv/selector.py)):** On native BF16 `Qwen/Qwen3.8-27B` (`D = 256`, 64 RoPE + 192 NoPE), non-rotary box radius averages `2.70x` the midpoint magnitude (`1.898` vs `0.704`). Lowering `alpha` to `0.25` raises per-step Top-8 recall from `29.9%` (unweighted Quest) and `82.5%` (`alpha = 0.50` Eq. 3 sum) to `95.5%` (`93.2%` GQA max) and restores 128K RULER from `0/5` to `5/5`.
- **`SphereIndex` ([`src/oasiskv/sphere_index_cuda.py`](src/oasiskv/sphere_index_cuda.py)):** Randomized Walsh-Hadamard rotated INT4 centroid + FP32 scale + two FP16 subspace radii (`r_rope`, `r_nope`) packed in `136 B/blk` at `D = 256` (`7.53x` smaller than BF16 min/max).
- **`WHT-INT4` host KV ([`src/oasiskv/wht_int4_kv.py`](src/oasiskv/wht_int4_kv.py)):** Per-vector orthonormal WHT + symmetric 4-bit quantization (`D/2 + 4` bytes per K or V vector), `1.97x` smaller than INT8 (`3.88x` smaller than BF16) at `D = 256` with `<0.5%` decode speed difference.
- **Best-effort 1-hop successor (`b + 1`) co-fetch ([`src/oasiskv/selector.py`](src/oasiskv/selector.py)):** Propagates each finite eligible block's score one hop forward (`score'[b + 1] = max(score[b + 1], nextafter(score[b], -inf))`) before top-k selection at zero VRAM cost, promoting boundary-straddling induction pairs (`0/30` observed live boundary failures on H100).
- **Persistent RAM/NVMe prefix caches (`OKVP1` / `OKVS1`, [`src/oasiskv/prefix_cache.py`](src/oasiskv/prefix_cache.py)) & fused Triton sparse prefill ([`src/oasiskv/sparse_prefill.py`](src/oasiskv/sparse_prefill.py)):** Content-addressed SHA-256 block-chained snapshots (including hybrid recurrent state) plus an optional fused Triton block-sparse prefill kernel (`-10.50 s` cold TTFT at 240K on H100).

---

## Repository Layout

| Path | What lives here |
|---|---|
| [`src/oasiskv/`](src/oasiskv/) | Core Python/CUDA library: config, tiered pool, Quest & `SphereIndex` scorers, `WHT-INT4`, UVA gather, Triton sparse prefill, and `OKVP1` prefix/NVMe cache. |
| [`integrations/`](integrations/README.md) | Unified engine matrix plus setup guides and wiring scripts for all three engines. |
| [`integrations/llamacpp/`](integrations/llamacpp/README.md) | Zero-dependency C++17/CUDA core (`oasiskv_ggml.h`, `oasiskv_ggml_cuda.cu`), pinned upstream patch, installer, and standalone CUDA test suite. |
| [`integrations/sglang/`](integrations/sglang/README.md) | SGLang paged KV pool, coordinator, attention backend, MTP draft ring, exact-anchor `apply_wiring.py`, and hook reference ([`WIRING_PATCH.md`](integrations/sglang/WIRING_PATCH.md)). |
| [`integrations/vllm/`](integrations/vllm/README.md) | Zero-fork vLLM V1 `OasisKVConnector` (Mode 1) and O(1)-VRAM `OasisVllmAttentionBackend` (Mode 2). |
| [`docs/`](docs/README.md) | Launch post, technical paper, tuning guide, raw benchmark log, and generated figures. |
| [`benchmarks/oasiskv/`](benchmarks/oasiskv/README.md) | Live serving benchmarks (`bench_sglang_gpu.py`, `bench_vllm_live.py`, `bench_sparse_prefill.py`), paper evaluation harness (`paper/`), and kernel microbenchmarks. |
| [`scripts/`](scripts/) | Deterministic figure generators (`generate_oasiskv_charts.py`, `generate_zellige_charts.py`). |
| [`tests/`](tests/) | CPU and CUDA unit, regression, parity, and release smoke tests. |

---

## Tests

```bash
# Fast CPU test suite (core, integrations, regressions, release SVGs & vLLM mock)
pytest tests/ -q

# Standalone llama.cpp C++17 header contract check (no nvcc required)
make -C integrations/llamacpp host-check
```

GPU kernel tests and live serving smoke commands are listed in [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md#4-testing--verification-commands).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
