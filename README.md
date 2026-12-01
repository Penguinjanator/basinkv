# BasinKV

**Drop-in sparse KV offloading to RAM and NVMe for `llama.cpp`, `SGLang`, and `vLLM V1`: no retraining, no new weights, and unmodified FlashAttention/FlashInfer decode kernels inside CUDA graphs.**

BasinKV keeps a fixed-size working set of KV blocks per full-attention head in GPU memory (`W = 2,048` tokens by default), offloads the full KV history to pinned host RAM or NVMe (`INT8` by default, uncompressed `BF16` when RAM is abundant, or rotated 4-bit `WHT-INT4` for maximum compression), scores evicted blocks on GPU (Shrunk-Box Quest `INT8` with `alpha = 0.25` by default, or 136-byte `SphereIndex` for minimal VRAM), and prefetches needed blocks asynchronously over PCIe UVA behind layer compute.

- **Launch overview:** [zellige.ai/research/basinkv-launch](https://zellige.ai/research/basinkv-launch) ([markdown](docs/paper/basinkv_launch_post.md))
- **Technical paper:** [zellige.ai/research/basinkv](https://zellige.ai/research/basinkv) ([markdown](docs/paper/oasiskv_v2_paper.md))
- **Tuning & flag reference:** [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md)
- **Benchmark log:** [`docs/summaries/benchmark-track-a-oasiskv.md`](docs/summaries/benchmark-track-a-oasiskv.md)

> **Attribution.** BasinKV is [Zellige](https://zellige.ai)'s open-source implementation and extension of the **OasisKV** lookahead-prefetch architecture by Can Xiao, Sukmin Cho, and colleagues ([arXiv:2608.08097](https://arxiv.org/abs/2608.08097), 2026). All measurements here come from our `llama.cpp`, SGLang, and vLLM V1 implementations. For v0.1 compatibility, Python modules and CLI flags retain the `oasiskv` namespace.

---

## Quickstart

### `llama.cpp`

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

```bash
pip install -e .

vllm serve Qwen/Qwen3-8B --kv-transfer-config '{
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

*(**Choosing precision:** `int8` host KV + `quest` `alpha = 0.25` is the recommended quality default for sparse decode in `llama.cpp` and SGLang: in our SGLang H100 logit ablation, `int8` matched uncompressed BF16 runner-up margins (`+13.00` vs `+12.50` nats under matched `SphereIndex` + MTP; `+12.75` exact / `+12.88` clean with `int8` + Quest `alpha = 0.25` + MTP) while halving host RAM and PCIe traffic. The zero-fork vLLM V1 plugin persists host KV formats only (`none`, `int8`, or `wht_int4`), with no Quest or SphereIndex block index. In SGLang and vLLM with abundant host RAM, `"pcie_quant": "none"` keeps uncompressed BF16. When host RAM, NVMe, or extreme concurrency is the bottleneck, switch to the high-compression tier (`wht_int4` + `sphere_int4`, `beta = 0.10` for sparse decode, or `"pcie_quant": "wht_int4"` in vLLM), which cuts host KV another `1.97x` and shrinks the GPU index `3.82x` to `136 B/blk`. For deep pure-attention models like `Qwen3-8B`, set `resident_tokens` / `--oasiskv-resident` to `4096`. See [`docs/TINKERING_AND_TUNING.md`](docs/TINKERING_AND_TUNING.md) for all flags and tuning recipes.)*

---

## Benchmarks

| Engine & workload | Hardware | Stock baseline | **BasinKV** | Quality check |
|---|---|---|---|---|
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | NVIDIA L4 (24 GB) | CUDA OOM (from 64K) | **67.12 tok/s**, `84.8 MiB` GPU KV+idx (`21.4 GiB` peak) | Live 64K & 203K passkeys: **PASS** |
| **llama.cpp** `Qwen3.6-35B-A3B` Q4_K_M @ 256K | A100-80GB PCIe | 95.01 tok/s (`31.5 GiB`) | **141.12 tok/s (1.49x)**, `22.4 GiB` (`-8.91 GiB`) | 18/18 iterative coding; 96.2% retrieval @ 240K |
| **llama.cpp** `Qwen3-8B` Q4_K_M @ 128K | A100-80GB PCIe | 54.28 tok/s | **124.29 tok/s (2.29x)** | 16/18 coding (`W = 4,096`) |
| **SGLang** `Qwen3.8-27B` BF16, `B = 16 x 64K` (1.02M tok) | 1x A100-80GB | OOM w/ MTP (~97 no-MTP cap) | **581.4 tok/s** w/ native MTP, `18.13 GB` free | **16/16** unique passkeys |
| **SGLang** `Qwen3.8-27B-FP8`, `B = 16 x 64K` (1.02M tok) | 1x H100-80GB | 358.0 tok/s FP8 KV (`264.8 s`) / 33.9 BF16 KV | **470.4 tok/s (1.31x)**, `130.3 s` wall (**2.03x** vs FP8 KV) | **16/16** passkeys; 5/5 64K RULER |
| **SGLang** cold block-sparse prefill @ 240K | 1x H100-80GB | 43.88 s dense streaming TTFT | **33.38 s (-10.50 s)** via fused Triton + UVA gather | **40/40** RULER fields (64K to 240K) |
| **vLLM V1** zero-fork `OKVP1` prefix cache (`Qwen3-8B`) | A100-80GB PCIe | 961.4 ms repeated request | **456.5 ms** RAM / **702.4 ms** NVMe (`728.4 ms` post-restart) | `1.94x` smaller on disk vs INT8 |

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

- **Fixed GPU working set (`W = 2,048` tokens/head default):** Sinks, retrieved sparse blocks, and a local ring sit inside static physical pages so native FlashAttention, FlashInfer, and CUDA graphs run unmodified.
- **Partial-RoPE radius weight (`alpha = 0.25`):** On native BF16 `Qwen/Qwen3.8-27B` (`D = 256`, 64 RoPE + 192 NoPE), non-rotary box radius averages `2.70x` the midpoint magnitude (`1.898` vs `0.704`). Lowering `alpha` to `0.25` raises per-step Top-8 recall from `29.9%` (unweighted Quest) and `82.5%` (`alpha = 0.50` Eq. 3 sum) to `95.5%` (`93.2%` GQA max) and restores 128K RULER from `0/5` to `5/5`.
- **`SphereIndex` (`src/oasiskv/sphere_index_cuda.py`):** Randomized Walsh-Hadamard rotated INT4 centroid + FP32 scale + two FP16 subspace radii (`r_rope`, `r_nope`) packed in `136 B/blk` at `D = 256` (`7.53x` smaller than BF16 min/max).
- **`WHT-INT4` host KV (`src/oasiskv/wht_int4_kv.py`):** Per-vector orthonormal WHT + symmetric 4-bit quantization (`D/2 + 4` bytes per K or V vector), `1.97x` smaller than INT8 (`3.88x` smaller than BF16) at `D = 256` with `<0.5%` decode speed difference.
- **Best-effort 1-hop successor (`b + 1`) co-fetch (`src/oasiskv/selector.py`):** Propagates each finite eligible block's score one hop forward (`score'[b + 1] = max(score[b + 1], nextafter(score[b], -inf))`) before top-k selection at zero VRAM cost, promoting boundary-straddling induction pairs (`0/30` observed live boundary failures on H100).
- **Persistent RAM/NVMe prefix caches (`OKVP1` / `OKVS1`) & fused Triton sparse prefill:** Content-addressed SHA-256 block-chained snapshots (including hybrid recurrent state) plus an optional fused Triton block-sparse prefill kernel (`-10.50 s` cold TTFT at 240K on H100).

---

## Tests

```bash
pytest tests/ -q
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
