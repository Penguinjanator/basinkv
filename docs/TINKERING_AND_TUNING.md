# BasinKV Tinkering, Testing & Tuning Guide

Practical guide for running, benchmarking, and tuning BasinKV's **SGLang**, **vLLM V1**, and **llama.cpp** implementations and extensions of OasisKV (original design: Xiao, Cho, et al., [arXiv:2608.08097](https://arxiv.org/abs/2608.08097); CLI flags and Python modules keep the `oasiskv` namespace for v0.1 compatibility). Every default and tradeoff below is grounded in bare-metal A100-80GB and H100-80GB measurements in [`docs/summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md).

- **Documentation hub:** [`docs/README.md`](README.md)
- **Engine integration guides:** [`integrations/README.md`](../integrations/README.md)
- **Repository overview:** [`README.md`](../README.md)

---

## 1. When OasisKV Helps (and When Stock Wins)

OasisKV trades a bounded GPU-resident KV working set (`W = 2,048` tokens/request; the block index still grows with context) plus asynchronous host-DRAM prefetch over PCIe/UVA against keeping the entire KV cache in GPU HBM.

- **Use OasisKV when:**
  - **Concurrency or context length hits the GPU KV pool wall.** Example: `Qwen3.8-27B-FP8` on H100-80GB (`B=16 x ~64K` = 64 GiB BF16 KV vs. 38 GiB available KV pool). Stock BF16 KV drops to `33.9 agg tok/s` (though it still finished the batch sooner at `115.2 s` vs. `130.3 s`); OasisKV `WHT-INT4` holds **`470.4 agg tok/s`** and beats stock FP8 KV on both decode (`1.31x`, `470.4` vs. `358.0 tok/s`) and batch wall time (`2.03x`, `130.3 s` vs. `264.8 s`).
  - **Single-user long-context decode (`64K-256K`) slows down from KV HBM reads** (e.g., `llama.cpp` on Qwen3.6-35B-A3B, IBM Granite-4.0-H-Small pure-NoPE, NVIDIA Nemotron-Nano-9B-v2, or Qwen3-8B).
  - **Cold prompts exceed 123K tokens** and you want lower cold TTFT (`sparse_prefill=True` in the timing config below: slower at `61,541` tok, first measured win at `123,091` tok, and `43.88 s -> 33.38 s` mean TTFT at `240,391` tok on H100, `1.31x` mean / `1.32x` steady).
  - **Repeated system prompts / agentic sessions** can hit RAM or NVMe prefix cache (`2.4x-4.1x` vs. cold+save in live vLLM V1; up to `49.4x` prompt-processing speedup in `llama-server`).
- **Keep stock FlashAttention when:**
  - **All active KV fits comfortably inside GPU HBM3 with room to spare.** Example: `Qwen3.6-35B-A3B-FP8` at `B=16 x ~64K` uses 20 GiB of BF16 KV (10 full-attn layers, 2 KV heads), so stock FlashAttention-3 on H100-80GB decodes **20.1% faster** (`1,141.2` vs. `950.2 agg tok/s`, or `16.7%` slower for OasisKV; `24.5 s` vs. `35.8 s` batch wall) until batch size or context length crosses VRAM capacity.
  - **Your workload is dense uniform aggregation** over an entire 128K-256K document with no target key (e.g., RULER `cwe` word-frequency counting, which fell from `50%` to `0%` at `245,760` tokens with `W = 2,048`).

---

## 2. Quickstart Recipes

### A. `llama.cpp` (Single-User 64K-256K+ Local & Cloud Serving)

Recommended quality defaults for hybrid models (Qwen3.5/3.6/3.8, IBM Granite-4.0-H, NVIDIA Nemotron-Nano):

```bash
./build-cuda/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -ngl 99 -c 262144 -fa 1 -np 1 \
  --oasiskv \
  --oasiskv-index quest \
  --oasiskv-alpha 0.25 \
  --oasiskv-kv-quant int8 \
  --oasiskv-resident 2048 \
  --oasiskv-cap 8
```

When host RAM or GPU index VRAM is tight (e.g., 256K on a 24 GB L4 or smaller RAM hosts), switch to the high-compression tier (`1.97x` smaller host KV, `3.82x` smaller GPU index):

```bash
--oasiskv-index sphere --oasiskv-beta 0.10 --oasiskv-kv-quant wht_int4
```

For **pure full-attention models** (e.g., `Qwen3-8B`, `Llama-3`, `Qwen2.5`, 32+ attention layers), double the working set to protect multi-layer accuracy (`0/28` discordant RULER items at 16K/32K):

```bash
--oasiskv-resident 4096 --oasiskv-cap 8
```

Add **tiered RAM/NVMe prompt caching** (bit-identical restore across restarts; note that `OKVS1` v2 adds `wht_seed` and `rope_dim` header validation and rejects older v1 checkpoints, so clear any legacy v1 `.okvs1` files on upgrade):

```bash
--oasiskv-cache-mode mixed \
--oasiskv-cache-dir /nvme/oasiskv_llama \
--oasiskv-cache-ram-mb 8192 \
--oasiskv-cache-nvme-mb 65536
```

Quick throughput sweep with `llama-bench`:

```bash
./build-cuda/bin/llama-bench -m model.gguf -fa 1 -b 8192 -ub 8192 \
  -p 0 -n 128 -d 0,32768,65536,131072,262144 \
  --oasiskv 1 --oasiskv-index sphere --oasiskv-kv-quant wht_int4 \
  --oasiskv-resident 2048 --oasiskv-cap 8
```

### B. SGLang (Multi-User High-Concurrency Long-Context Serving)

Install editable SGLang before running `apply_wiring.py`:

```bash
pip install -e .
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e /tmp/sglang/python
python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang
```

**1. Recommended quality profile (`INT8` host KV + Quest `INT8` `alpha=0.25` + successor co-fetch + lazy host slabs + streaming prefill):**

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --enable-oasiskv --attention-backend oasiskv \
  --disable-radix-cache --page-size 16 \
  --context-length 131072 --max-running-requests 20 \
  --chunked-prefill-size 8192 --cuda-graph-backend-prefill disabled \
  --oasiskv-config '{
    "resident_tokens": 2048,
    "sink_blocks": 4,
    "local_blocks": 8,
    "transfer_cap_c": 16,
    "index_quant": "int8",
    "quest_alpha": 0.25,
    "pcie_quant": "int8",
    "successor_cofetch": true,
    "lazy_host_slabs": true,
    "streaming_prefill": true
  }'
```

*(With abundant host RAM, `"pcie_quant": "none"` keeps uncompressed BF16. For maximum host concurrency or tight RAM/NVMe budgets, switch to the high-compression tier: `"pcie_quant": "wht_int4", "index_quant": "sphere_int4", "sphere_beta": 0.10`.)*

**2. Add Hybrid `NEXTN` MTP speculative decoding (single-user `54.6 t/s` at 64K and `65.1 t/s` at 128K on 27B-FP8):**

Append `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec --skip-server-warmup` and add `"draft_ring_window": 4096, "draft_ring_sink": 64` to `--oasiskv-config`.

**3. Add fused Triton cold block-sparse prefill (timing config, for 123K-240K+ cold prompts):**

Add these keys to `--oasiskv-config`:

```json
{
  "sparse_prefill": true,
  "sparse_prefill_q_block_size": 128,
  "sparse_prefill_sink_tokens": 256,
  "sparse_prefill_local_window": 2048,
  "sparse_prefill_topk_tokens": 4096,
  "sparse_prefill_union_topk_tokens": 8192,
  "sparse_prefill_dense_first_n_layers": 1,
  "sparse_prefill_min_context_for_sparse": 16384,
  "sparse_prefill_use_dp4a": true
}
```

### C. vLLM V1 (Zero-Fork Prefix Cache Offload Plugin)

Runs directly on unmodified `vllm serve` (verified on `vllm 0.19.1`, `6/6` pass):

```bash
PYTHONPATH=.:src VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve Qwen/Qwen3-8B \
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

*(Set `"pcie_quant": "wht_int4"` for `1.94x` smaller on-disk NVMe caches and `1.36x` faster NVMe loads, or `"none"` for uncompressed BF16.)*

For multi-GPU TP/PP, omit `VLLM_ENABLE_V1_MULTIPROCESSING=0` and use `"cache_mode": "nvme"` or `"mixed"` (each rank shards cleanly into `tp<r>_pp<p>/`).

---

## 3. Knobs, Tradeoffs & Tuning Matrix

| Knob | Options | Recommended | Tradeoff |
|---|---|---|---|
| **Host/PCIe KV format** (`pcie_quant` / `--oasiskv-kv-quant`) | `none`, `int8`, `wht_int4` | **`int8`** (default), **`wht_int4`** (tight RAM/NVMe) | 3-tier ladder: **`none` (BF16)** is lossless when host RAM is abundant (SGLang/vLLM). **`int8`** halves host RAM and PCIe traffic vs BF16 while matching BF16 rare-identifier logit margins within ~0.1 to 0.5 nats (`+12.75` to `+13.00` vs `+12.50` to `+13.12` in our 6-arm H100 ablation) and works across all three engines. **`wht_int4`** halves host RAM, PCIe traffic, and NVMe snapshots again (`1.97x` / `1.94x` smaller than `int8` at `D=256/128`, `3.88x` / `3.76x` vs BF16) with `<0.5%` decode delta and matched RULER/LongBench v2 parity (`45.0%` vs `42.5%`), at the cost of ~5 nat tighter runner-up margins on rare exact identifiers (`+7.75` to `+7.88`). |
| **Block index** (`index_quant` / `--oasiskv-index`) | `quest` (`int8`), `sphere` (`sphere_int4`) | **`quest` (`int8`, `alpha=0.25`)** (default), **`sphere_int4`** (`beta=0.10`, tight VRAM) | Quest `INT8` (`alpha=0.25`, `520 B/blk` at `D=256`) preserves per-dimension min/max bounds and avoids `SphereIndex` centroid-dilution spikes under 4-token `NEXTN` MTP at 199K (`-0.06` mean / `+1.50` worst nat delta vs `+2.44` / `+4.87`, or `+6.12` even with BF16+`sphere_int4`). `SphereIndex` (`136 B/blk`) cuts GPU index memory `3.82x` vs Quest `INT8` (`7.53x` vs BF16 min/max) and is faster to score on long contexts without MTP or when VRAM is tight. |
| **GPU working set** (`resident_tokens` / `--oasiskv-resident`) | `1024`, `2048`, `4096` (or `0` auto in llama.cpp) | **`2048`** (hybrids), **`4096`** (pure-attn) | Bounds per-request resident GPU KV payload (index still grows with context). At `2048` tokens, Qwen hybrids stayed at `100%` on 5 retrieval/QA RULER tasks at 64K/128K while `cwe` dropped to `45-57%` at 128K; pure-attention models (`Qwen3-8B`) need `4096` to avoid multi-layer recall drops. |
| **Per-step admission cap** (`transfer_cap_c` / `--oasiskv-cap`) | `2`, `4`, `8`, `16` | **`8`** (`llama.cpp`), **`16`** (SGLang w/ `successor_cofetch`) | Max evicted blocks admitted per KV head per decode step. `C=8` catches rapid topic shifts; `C=16` gives 1-hop `b+1` co-fetch headroom during agent tool calling. |
| **Cold block-sparse prefill** (`sparse_prefill`) | `false`, `true` | **`true` above ~123K cold prompts** | Uses fused Triton block-sparse attention + 1-launch UVA `wht_int4` gather. **Timing config** (`1` dense layer, sink `256`, local `2,048`, top-k `4,096`, `union_topk_tokens=8,192`, total prior cap `10,496`) was slower at `61,541` tok, first beat dense at `123,091` tok (`1.05x`), and reached `1.31x` mean / `1.32x` steady TTFT at `240,391` tok (`40/40` 5-field probe checks). **Quality config** (`2` dense layers, sink `64`, local `8,192`, top-k `8,192`, `union_topk_tokens=16,384`, cap `24,640`) passed `24/24` retrieval/multi-hop RULER items (`93.9%` vs `95.5%` 7-task mean; `cwe` `57.5%` vs `68.7%`). |
| **Host RAM cap** (`host_ram_gb`, `lazy_host_slabs`) | `auto` or explicit GiB | **`lazy_host_slabs: true` + `auto`** | Auto-caps pinned host RAM at `<=65%` of post-load `MemAvailable` (leaving `>=16 GiB` unpinned for OS). Set `host_ram_gb` explicitly if sharing a box with other services. |
| **Non-UVA / containerized hosts** (`OASISKV_DISABLE_UVA=1`) | Auto-detected | Auto | On containers that restrict UVA (`cuMemHostRegister`), `llama.cpp` automatically falls back to double-buffered async staging (`97.2 t/s` @ 256K vs `141 t/s` UVA). |
| **Triton escape hatch** (`OASISKV_DISABLE_TRITON_SPARSE_PREFILL=1`) | `0`, `1` | `0` | Forces the PyTorch FP32 reference in `masked_prefill_attn_with_lse` for A/B numerical debugging. |

---

## 4. Testing & Verification Commands

### Fast Local CPU Verification (Zero GPU Required)

```bash
# Core sparse prefill, SGLang allocator/coordinator/backend, and vLLM smoke tests
uv run pytest tests/test_sparse_prefill.py tests/test_sglang_oasiskv.py tests/test_release_and_vllm_smoke.py -q

# Offline vLLM Mode 1 & Mode 2 mock harness
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json

# llama.cpp host-side header/contract check (no CUDA needed)
make -C integrations/llamacpp host-check
```

### GPU Verification (A100 / H100 / RTX 4090 / 5090)

```bash
# 1. Full CUDA unit & kernel parity suite (Triton D=64/128/256, __dp4a, 1-launch UVA WHT-INT4 gather, multi-tile)
pytest tests/test_sparse_prefill.py tests/test_sglang_oasiskv.py -v

# 2. llama.cpp standalone CUDA kernel suite (18/18 tests: UVA, async non-UVA, 2-group W_h, SphereIndex, WHT-INT4)
make -C integrations/llamacpp ARCH=sm_80 test   # sm_90 for H100, sm_89 for RTX 4090

# 3. Cold block-sparse prefill microbench (__dp4a scorer + H2D reduction + SDPA proxy)
python3 benchmarks/oasiskv/bench_sparse_prefill.py --measure-attn

# 4. Live vLLM Mode 1 end-to-end cache benchmark (6 scenarios: off, RAM, NVMe INT8/WHT-INT4, cold restart, spill)
PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py --mode mode1 --model Qwen/Qwen3-8B --prompt-tokens 6753

# 5. Live SGLang throughput + RULER scaling benchmark
python3 benchmarks/oasiskv/bench_sglang_gpu.py --model Qwen/Qwen3.8-27B-FP8 --mode oasis --pcie-quant wht_int4 --index-quant sphere_int4 --lazy-host-slabs --streaming-prefill
```
