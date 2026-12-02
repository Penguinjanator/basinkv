# BasinKV for SGLang

Multi-user, high-concurrency bounded-VRAM sparse KV serving for upstream `sgl-project/sglang` (pinned commit `a3f0bff5babfe18d3862e134449cd8fd11fcb84a`), supporting pure GQA/MHA models, hybrid Gated DeltaNet/Mamba + full-attention models, SWA hybrids (`SWAKVPool`: Gemma 4 31B/26B-A4B at `D = 512`, Gemma 2/3, gpt-oss), Shared-KV tail-layer models (`num_kv_shared_layers > 0`: Gemma 4 E4B/E2B via `layer_kv_source` host/index aliasing), looped ShortConv + SWA + relative-bias hybrids (Inkling 2 Mini), FlashInfer HND CUDA graphs, Hybrid `NEXTN` MTP speculative decoding, cold block-sparse prefill (including Triton `D = 512`), and `OKVP1` RAM/NVMe prefix caching (note: hybrid SWA models currently require `cache_mode = "off"`).

For v0.1 compatibility, server flags and Python modules retain the `oasiskv` namespace.

- **Hook-by-hook wiring reference:** [`WIRING_PATCH.md`](WIRING_PATCH.md)
- **All serving engines:** [`../README.md`](../README.md)
- **Tuning & tradeoff matrix:** [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md)

---

## 1. Install & Apply Wiring

Use [`apply_wiring.py`](apply_wiring.py) to copy the four SGLang runtime modules into your checkout and apply exact-anchor hook edits (fails loudly if upstream drifts):

```bash
pip install -e .

git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout a3f0bff5babfe18d3862e134449cd8fd11fcb84a
pip install -e /tmp/sglang/python

python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang
```

---

## 2. Launch Presets

Required server flags: `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`.

### Recommended Quality Default (`int8` host KV + Quest `int8` `alpha = 0.25`)

Matches uncompressed BF16 runner-up logit margins on H100 while halving host RAM and PCIe traffic, with lazy host slabs, direct-to-host streaming prefill, 1-hop `b + 1` successor co-fetch, and optional Hybrid `NEXTN` MTP:

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B-FP8 --context-length 262144 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16 \
  --chunked-prefill-size 8192 --cuda-graph-backend-prefill disabled \
  --oasiskv-config '{
    "resident_tokens": 2048,
    "sink_blocks": 4,
    "local_blocks": 8,
    "transfer_cap_c": 16,
    "pcie_quant": "int8",
    "index_quant": "int8",
    "quest_alpha": 0.25,
    "successor_cofetch": true,
    "lazy_host_slabs": true,
    "streaming_prefill": true,
    "draft_ring_window": 4096,
    "draft_ring_sink": 64
  }' \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --enable-linear-replayssm-spec
```

### Precision & Workload Variants

- **High-compression tier (tight host RAM, NVMe, or GPU index VRAM):** Replace `"pcie_quant"` / `"index_quant"` / `"quest_alpha"` with:
  ```json
  {"pcie_quant": "wht_int4", "index_quant": "sphere_int4", "sphere_beta": 0.10}
  ```
  Cuts host KV another `1.97x` and shrinks the GPU block index `3.82x` to `136 B/blk` at `D = 256`.
- **Lossless host KV (abundant host RAM):** Set `"pcie_quant": "none"` to keep uncompressed BF16 in pinned host slabs.
- **Pure full-attention models (`Qwen3-8B`, Llama-3):** Set `"resident_tokens": 4096`.
- **Cold block-sparse prefill (`123K-240K+` cold prompts):** Add `"sparse_prefill": true` and the timing or quality `sparse_prefill_*` keys documented in [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md).
- **Tiered RAM/NVMe prefix caching (`OKVP1`):** Add `"cache_mode": "mixed"`, `"prefix_cache_dir": "/nvme/basinkv_sglang"`, `"prefix_cache_ram_gb": 8.0`, `"prefix_cache_nvme_gb": 64.0`.

---

## 3. Files in This Directory

| File | Role |
|---|---|
| [`apply_wiring.py`](apply_wiring.py) | Exact-anchor installer that copies the 4 runtime modules into an SGLang checkout and patches upstream hooks. |
| [`oasiskv_memory_pool.py`](oasiskv_memory_pool.py) | `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `OasisSWATokenToKVPoolAllocator`, `build_oasiskv_pool`, lazy host slabs, and `OKVP1` snapshot/spill support. |
| [`oasiskv_draft_ring.py`](oasiskv_draft_ring.py) | Static O(R x W_draft) ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP speculative decoding. |
| [`oasiskv_coordinator.py`](oasiskv_coordinator.py) | Prefill staging admission, block-boundary tail rotation, async `bg_stream` lookahead prefetch, speculative commit, and warmup restore. |
| [`oasiskv_backend.py`](oasiskv_backend.py) | `OasisKVAttnBackend` (FlashInfer HND CUDA-graph decode/verify, graph-safe SWA delegation, Gemma 4 `scaling = 1.0` & `D = 512`, `logit_cap`, `sinks`, Inkling 2 `rel_bias`, and streaming/sparse prefill). |
| [`WIRING_PATCH.md`](WIRING_PATCH.md) | File-by-file upstream hook map, runtime lifecycle contract, validation status, and known scope limits. |

---

## 4. Verification Commands

```bash
# Fast CPU parity, lifecycle, broad model (Gemma 4 / Inkling 2 / gpt-oss), streaming prefill, draft ring, and prefix cache tests
pytest tests/test_sglang_oasiskv.py tests/test_broad_model_support.py \
  tests/test_sglang_sphere_index.py tests/test_sglang_streaming_prefill.py \
  tests/test_oasiskv_draft_ring.py tests/test_prefix_cache.py -q

# Live GPU serving benchmark (A100 / H100)
python3 benchmarks/oasiskv/bench_sglang_gpu.py \
  --model Qwen/Qwen3.8-27B-FP8 --mode oasis \
  --pcie-quant int8 --index-quant int8 --lazy-host-slabs --streaming-prefill
```
