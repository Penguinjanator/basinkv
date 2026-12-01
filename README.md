# BasinKV

**Bounded-VRAM sparse KV-cache serving across `llama.cpp`, `SGLang`, and `vLLM V1`, keeping unmodified FlashAttention and FlashInfer decode kernels inside CUDA graphs.**

> **Attribution.** BasinKV is [Zellige](https://zellige.ai)'s open-source implementation and extension of the **OasisKV** lookahead-prefetch architecture by Can Xiao, Sukmin Cho, and colleagues ([arXiv:2608.08097](https://arxiv.org/abs/2608.08097), 2026). All benchmarks in this repository measure our implementations across `llama.cpp`, SGLang, and vLLM V1. For v0.1 compatibility, Python modules and CLI flags still use the `oasiskv` namespace.

- **3-minute overview:** [`docs/paper/basinkv_launch_post.md`](docs/paper/basinkv_launch_post.md)
- **Full technical paper (19 tables, McNemar tests, roofline analysis):** [`docs/paper/oasiskv_v2_paper.md`](docs/paper/oasiskv_v2_paper.md)
- **Tuning recipes & flag reference:** [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md)
- **Raw benchmark log:** [`docs/summaries/benchmark-track-a-oasiskv.md`](docs/summaries/benchmark-track-a-oasiskv.md)

---

## Real 24 GB GPU Proof (256K Context on NVIDIA L4)

On a real 24 GB NVIDIA L4 (`23,034 MiB` total / `22,614 MiB` ECC-usable), `Qwen3.6-35B-A3B-UD-Q4_K_M` takes `20.60 GiB` for weights alone. Stock `llama.cpp` with F16 KV hits CUDA OOM starting at **64K** (`d = 65,536`, `131,072`, `262,144`, and `llama-server -c 262144` all fail).

With BasinKV (`W = 2,048`, `C = 8`, `SphereIndex INT4`, `WHT-INT4` host KV), the entire 256K GPU KV cache plus index fits in **84.75 MiB** (`1.29 GiB` pinned host RAM). Decode stays flat from **69.86 tok/s** (`d = 0`) to **67.12 tok/s** (`256K`) with `255/256` CUDA graphs reused, and live `llama-server -c 262144` passes exact passkey retrieval at 64K (`59.5 tok/s`, `21,327 MiB` peak) and 203K (`60.4 tok/s`, `21,885 MiB` peak, `1.1 GiB` still free).

![BasinKV on a real 24 GB NVIDIA L4: flat decode through 256K where stock OOMs from 64K onward, and live llama-server VRAM under 21.4 GiB peak.](docs/zellige/figures/fig6_l4_24gb_256k.png)

---

## Headline Results

| Engine & workload | Hardware | Stock baseline | **BasinKV** | Quality check |
|---|---|---|---|---|
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | 24 GB NVIDIA L4 | CUDA OOM (from 64K) | **67.12 tok/s**, `21.4 GiB` peak (`85 MiB` GPU KV+idx) | Live 64K & 203K passkeys: **PASS** |
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | A100-80GB PCIe | 95.01 tok/s (`31.5 GiB`) | **141.12 tok/s (1.49x)**, `22.4 GiB` (`-8.91 GiB`) | 18/18 iterative coding; 96.2% retrieval @ 240K |
| **llama.cpp** `Qwen3-8B` Q4_K_M @ 128K | A100-80GB PCIe | 54.28 tok/s | **124.29 tok/s (2.29x)** | 16/18 coding (`W = 4,096`) |
| **SGLang** `Qwen3.8-27B` BF16, `B = 16 x 64K` (1.02M tok) | 1x A100-80GB | OOM w/ MTP (~97 no-MTP cap) | **581.4 tok/s** w/ native MTP, `18.13 GB` free | **16/16** unique passkeys |
| **SGLang** `Qwen3.8-27B-FP8`, `B = 16 x 64K` (1.02M tok) | 1x H100-80GB | 358.0 tok/s FP8 KV (`264.8 s`) / 33.9 BF16 KV | **470.4 tok/s (1.31x)**, `130.3 s` wall (**2.03x** vs FP8 KV) | **16/16** passkeys; 5/5 64K RULER |
| **SGLang** cold block-sparse prefill @ 240K | 1x H100-80GB | 43.88 s dense streaming TTFT | **33.38 s (-10.50 s)** via fused Triton + UVA gather | **40/40** RULER fields (64K to 240K) |
| **vLLM V1** zero-fork `OKVP1` prefix cache (`Qwen3-8B`) | A100-80GB PCIe | 961.4 ms repeated request | **456.5 ms** RAM / **702.4 ms** NVMe (`728.4 ms` post-restart) | `1.94x` smaller on disk vs INT8 |

![SGLang multi-user throughput on Qwen3.8-27B BF16 (1x A100-80GB)](docs/figures/fig1_sglang_throughput.svg)

![H100 FP8 aggregate decode throughput and B = 16 batch wall times](docs/zellige/figures/fig1_h100_fp8_roofline.png)

![Flat decode throughput across context depth in llama.cpp on A100-80GB PCIe](docs/figures/fig2_llamacpp_scaling.svg)

![Quality preservation vs host and disk KV footprint compression](docs/figures/fig3_quality_memory_pareto.svg)

![Tiered RAM and NVMe prefix cache speedup](docs/figures/fig4_prefix_cache_speedup.svg)

---

## Core Architecture

1. **Bounded resident GPU working set (`W = 2,048` tokens/head by default):** Fixed-shape per-head working sets (sinks + retrieved sparse slots + local ring) keep native FlashAttention (`ggml_flash_attn_ext`), FlashInfer paged decode, and full-model CUDA graphs completely unmodified.
2. **Partial-RoPE radius weight (`alpha = 0.25`):** On native BF16 `Qwen/Qwen3.8-27B` (`D = 256`, 64 RoPE + 192 NoPE), non-rotary box radius averages `2.70x` the midpoint magnitude (`1.898` vs `0.704`). Reducing `alpha` to `0.25` raises per-step Top-8 needle recall from `29.9%` (unweighted Quest) and `82.5%` (OasisKV Eq. 3 `alpha = 0.50` sum) to `95.5%` (`93.2%` GQA max) and restores 128K RULER from `0/5` to `5/5`.
3. **`SphereIndex` INT4 WHT (`src/oasiskv/sphere_index_cuda.py`):** Randomized Walsh-Hadamard rotated INT4 block centroid + FP32 scale + two FP16 subspace radii (`r_rope`, `r_nope`) packed in **`136 B/blk`** at `D = 256` (`7.53x` smaller than BF16 min/max).
4. **`WHT-INT4` rotated host KV (`src/oasiskv/wht_int4_kv.py`):** Per-vector orthonormal WHT + symmetric 4-bit quantization (`D/2 + 4` bytes per K or V vector), **`1.97x` smaller than INT8** (`3.88x` smaller than BF16) at `D = 256` with `<0.5%` decode speed difference.
5. **1-hop successor (`b + 1`) co-fetch (`src/oasiskv/selector.py`):** Propagates each finite eligible block's score one hop forward (`score'[b + 1] = max(score[b + 1], nextafter(score[b], -inf))`) before top-k selection at zero VRAM cost, eliminating block-boundary induction-head logit inversions in live coding agents (`30%` to `60%` boundary failures -> `0/30` live on H100).
6. **Persistent RAM/NVMe prefix caches (`OKVP1` / `OKVS1`) & fused Triton block-sparse prefill:** Content-addressed SHA-256 block-chained prefix snapshots (including recurrent states for hybrid models) plus an optional fused Triton cold sparse prefill kernel (`-10.50 s` at 240K on H100).

---

## Quickstart

### 1. `llama.cpp` (256K on a 24 GB GPU)

```bash
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout ca123ba76311290ec6ab041dd2058fed8d9f03d2
python3 integrations/llamacpp/apply_llamacpp_wiring.py /tmp/llama.cpp

cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build-cuda \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama.cpp/build-cuda --target llama-server llama-bench llama-cli -j

# Serve Qwen3.6-35B-A3B Q4_K_M at 256K on a 24 GB GPU (~21.2 GiB idle VRAM)
/tmp/llama.cpp/build-cuda/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -c 262144 -b 1024 -ub 1024 -fa on -np 1 \
  --oasiskv --oasiskv-resident 2048 --oasiskv-cap 8 \
  --oasiskv-index sphere --oasiskv-beta 0.10 --oasiskv-kv-quant wht_int4
```

### 2. SGLang (high-concurrency 256K serving + native hybrid MTP)

```bash
pip install -e .
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B-FP8 --context-length 262144 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16 \
  --oasiskv-config '{"resident_tokens":2048,"sink_blocks":4,"local_blocks":8,"transfer_cap_c":16,"pcie_quant":"wht_int4","index_quant":"sphere_int4","sphere_beta":0.10,"successor_cofetch":true,"lazy_host_slabs":true,"streaming_prefill":true,"draft_ring_window":4096,"draft_ring_sink":64}' \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --enable-linear-replayssm-spec
```

### 3. vLLM V1 (zero-fork persistent `OKVP1` prefix cache)

```bash
pip install -e .

vllm serve Qwen/Qwen3-8B --kv-transfer-config '{
  "kv_connector": "OasisKVConnector",
  "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cache_mode": "mixed",
    "pcie_quant": "wht_int4",
    "cache_dir": "/tmp/basinkv_cache",
    "cache_ram_gb": 4.0,
    "cache_nvme_gb": 32.0
  }
}'
```

---

## Where Stock Still Wins

- **When full KV fits easily in HBM:** Do not offload. On H100 `Qwen3.6-35B-A3B-FP8` at `B = 16 x 64K`, all 20 GiB of BF16 KV fits in HBM and stock decodes `20.1%` faster (`1,141.2` vs `950.2 tok/s`).
- **Uniform global aggregation at sub-1% resident budgets:** 240K RULER `cwe` (counting the 10 most common words scattered across ~300 blocks with no query key) drops from `50%` to `0%` under a `0.83%` resident window (`W = 2,048` of 245K).
- **Deep pure-attention models:** 36-layer pure-attention models (`Qwen3-8B`) compound sparse misses faster than hybrids; set `resident_tokens` to `4096`.

---

## Running Tests

```bash
pytest tests/ -q
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
