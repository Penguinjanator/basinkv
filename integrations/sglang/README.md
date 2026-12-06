# BasinKV for SGLang

Multi-user, high-concurrency bounded-VRAM sparse KV serving for upstream `sgl-project/sglang` (pinned tag `v1.0.0` `168f85b3a1d85935da845cef2dd7fdd777329db1`, plus the official `qwen4` PR `#55182` branch `b69214f35e86050e9e7663fefb0836c2b630b323` / `lmsysorg/sglang:qwen4` for public `Qwen/Qwen4-35B-A3B` checkpoints), supporting pure GQA/MHA models, hybrid Gated DeltaNet/Mamba + full-attention models, Native QSA-guided `Qwen4-35B-A3B` sparse KV offload (`OasisQSAFullKVPool` + `OasisQSAAttnBackend`, including multimodal/vision, `NEXTN` MTP, `OKQ2` RAM/NVMe prefix caching with MTP bigram keying and `TP > 1` consensus), SWA hybrids (`SWAKVPool`: Gemma 4 31B/26B-A4B at `D = 512`, Gemma 2/3, gpt-oss), Shared-KV tail-layer models (`num_kv_shared_layers > 0`: Gemma 4 E4B/E2B via `layer_kv_source` host/index aliasing), looped ShortConv + SWA + relative-bias hybrids (Inkling 2 Mini), FlashInfer HND CUDA graphs, Hybrid `NEXTN` MTP speculative decoding, cold block-sparse prefill (including Triton `D = 512`), and `OKVP1` / `OKQ2` RAM/NVMe prefix caching and session spill/restore (`swa_req_ring=True` and Inkling 2 `rel_extent > 0` currently require `cache_mode = "off"`).

For v0.1 compatibility, server flags and Python modules retain the `oasiskv` namespace.

- **Hook-by-hook wiring reference:** [`WIRING_PATCH.md`](WIRING_PATCH.md)
- **All serving engines:** [`../README.md`](../README.md)
- **Supported models:** [`../../docs/SUPPORTED_MODELS.md`](../../docs/SUPPORTED_MODELS.md)
- **Tuning, tradeoffs, and current limits:** [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md)

---

## 1. Install & Apply Wiring

Use [`apply_wiring.py`](apply_wiring.py) to copy the five SGLang runtime modules into your checkout and apply exact-anchor hook edits (fails loudly if upstream drifts):

```bash
pip install -e .

# Standard models (SGLang v1.0.0)
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout 168f85b3a1d85935da845cef2dd7fdd777329db1
pip install -e /tmp/sglang/python

# Or for public Qwen/Qwen4-35B-A3B checkpoints (model_type=qwen4_moe):
# use Docker image `lmsysorg/sglang:qwen4` or checkout SGLang branch `qwen4` (PR #55182)

python3 integrations/sglang/apply_wiring.py /tmp/sglang integrations/sglang
```

---

## 2. Launch Presets

Required server flags: `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`. SGLang's code defaults for `--oasiskv-config` (no host KV compression, no block index quantization, `quest_alpha = 1.0`, `transfer_cap_c = 4`) are not the recommended preset, so pass the keys below explicitly.

### Recommended Quality Default (`int8` host KV + Quest `int8` `alpha = 0.25`)

Matches uncompressed BF16 runner-up logit margins on H100 while halving host RAM and PCIe traffic, with lazy host slabs, direct-to-host streaming prefill, 1-hop `b + 1` successor co-fetch, and Hybrid `NEXTN` MTP. Speculative decoding with BasinKV requires `--max-running-requests` (it bounds the draft KV pool and verify scratch) and `--speculative-eagle-topk 1`. Without MTP, drop the four `--speculative-*` flags, `--enable-linear-replayssm-spec`, and the two `draft_ring_*` keys.

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B-FP8 --context-length 262144 --max-running-requests 16 \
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
- **Tiered RAM/NVMe prefix caching (`OKVP1`):** Add `"cache_mode": "mixed"`, `"prefix_cache_dir": "/nvme/basinkv_sglang"`, `"prefix_cache_ram_gb": 8.0`, `"prefix_cache_nvme_gb": 64.0`. Works on dense GQA/MHA models and paged `SWAKVPool` SWA hybrids (which co-save a bounded lossless SWA window tail alongside compressed full-attention KV; `swa_req_ring=True` and Inkling 2 `rel_extent > 0` remain `cache_mode = "off"`).

### SWA, Shared-KV, and Looped Hybrids (Gemma 2/3/4, gpt-oss, Inkling 2)

Live checks on A100-80GB used `W = 2,048`, `C = 8`, and streaming prefill. Paged `SWAKVPool` hybrids support `cache_mode` in `{"off", "ram", "nvme", "mixed"}` (the example below shows `"mixed"` with NVMe prefix caching; omit or set `"cache_mode": "off"` to disable). Per-request SWA rings (`swa_req_ring=True`) and Inkling 2 (`rel_extent > 0`) still require `cache_mode = "off"` and raise loudly at init if enabled.

```bash
python3 -m sglang.launch_server \
  --model-path google/gemma-4-26B-A4B-it --context-length 131072 \
  --enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16 \
  --oasiskv-config '{"resident_tokens":2048,"transfer_cap_c":8,"pcie_quant":"int8","index_quant":"int8","quest_alpha":0.25,"lazy_host_slabs":true,"streaming_prefill":true,"cache_mode":"mixed","prefix_cache_dir":"/nvme/basinkv_gemma4","prefix_cache_ram_gb":4.0,"prefix_cache_nvme_gb":32.0}'
```

The same config works for `google/gemma-4-E4B-it` (Shared-KV tail layers are deduplicated automatically), Gemma 3, and `openai/gpt-oss-20b`. For Inkling 2 Mini, `local_blocks` is raised automatically to cover the relative-bias extent; the pinned SGLang commit registers only `InklingForConditionalGeneration`, so `inkling2_loop` checkpoints wait on upstream.

### Native QSA-Guided Offload (`Qwen4-35B-A3B` / `Qwen4-35B-A3B-FP8`)

For Qwen4 models with a native compressed QSA indexer (`QSATokenToKVPool`), BasinKV attaches automatically when you pass `--enable-oasiskv --disable-radix-cache` without changing `--attention-backend` (keep SGLang's default `fa3` / `QwenSparseAttnBackend` and `--page-size 64`). BasinKV preserves the model's exact learned QSA indexer on GPU (`--qsa-indexer-dtype fp8_e4m3`, 320 B/tok) while offloading full KV to pinned host INT8 (`pcie_quant: "int8"`, 10.4 KB/tok) or lossless BF16/FP16 (`pcie_quant: "none"`) behind a bounded GPU CLOCK working set (`resident_tokens: 4096` = 80 MiB/req across 10 QSA layers).

Phase 2 & 3 add **native `NEXTN` / `EAGLE` MTP speculative decoding** (both 10-layer target and 1-layer draft QSA pools share `OasisQSAPagedAllocator` in lockstep; pass `--mamba-ssm-dtype float32`, required by FlashInfer's `gated_delta_rule_mtp` kernel, and `--speculative-eagle-topk 1`), **tiered RAM/NVMe prefix caching (`OKQ2`)** (`cache_mode` in `{"off", "ram", "nvme", "mixed"}`, atomically snapshotting page-aligned host KV + GPU compressed QSA K + full `MambaPool`/PLE sibling state + 1-layer MTP draft pool under EAGLE bigram keying with header+payload CRC32, async background NVMe writes, and `TP > 1` `all_reduce(MIN)` consensus + rollback), **async ping-pong prefill prefetch + vectorized `D = 256` INT8 UVA kernels** (+2.3% to +3.9% warm TTFT vs stock), **vision / multimodal inputs** (byte-identical vs stock; multimodal requests automatically bypass `OKQ2`), and **high concurrency (`--max-running-requests 32`)**. Pipeline parallelism (`pp_size > 1`) with `OKQ2`, `--enable-dp-attention` with `OKQ2`, `--enable-two-batch-overlap` / `--enable-single-batch-overlap`, `wht_int4`, `DFLASH`, PD disaggregation, hierarchical cache, and CP/DCP are rejected cleanly at startup.

```bash
# Base high-concurrency serving on `lmsysorg/sglang:qwen4` (use --max-running-requests 32 for 4.20M KV tokens):
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen4-35B-A3B-FP8 --context-length 131072 --max-running-requests 16 \
  --chunked-prefill-size 8192 --disable-radix-cache --no-ple-offload-embedding \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.85 --trust-remote-code \
  --enable-oasiskv --oasiskv-config '{"resident_tokens":4096,"pcie_quant":"int8"}'

# With NEXTN MTP (3/1/4; requires --mamba-ssm-dtype float32 for FlashInfer GDN MTP):
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen4-35B-A3B-FP8 --context-length 131072 --max-running-requests 16 \
  --chunked-prefill-size 8192 --disable-radix-cache --no-ple-offload-embedding \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer --mamba-ssm-dtype float32 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 --mem-fraction-static 0.85 --trust-remote-code \
  --enable-oasiskv --oasiskv-config '{"resident_tokens":4096,"pcie_quant":"int8"}'

# With tiered RAM + NVMe OKQ2 prefix caching (also works combined with NEXTN MTP flags above and TP > 1):
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen4-35B-A3B-FP8 --context-length 131072 --max-running-requests 16 \
  --chunked-prefill-size 8192 --disable-radix-cache --no-ple-offload-embedding \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer --mamba-ssm-dtype float32 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 --mem-fraction-static 0.85 --trust-remote-code \
  --enable-oasiskv --oasiskv-config '{"resident_tokens":4096,"pcie_quant":"int8","cache_mode":"mixed","prefix_cache_dir":"/nvme/basinkv_qsa","prefix_cache_ram_gb":8.0,"prefix_cache_nvme_gb":64.0}'
```

On 1x H100-80GB (`Qwen/Qwen4-35B-A3B-FP8`, `lmsysorg/sglang:qwen4`):
- **Base (`--max-running-requests 16`):** 3.91x KV capacity (2,098,176 vs 537,216 tokens), 8.05 GiB less VRAM (65.19 vs 73.24 GiB peak), **+2.3% to +3.9%** warm prefill TTFT vs stock (async ping-pong UVA prefetch + vectorized `D = 256` INT8 kernels), 1.48x pure concurrent decode at `B = 12 x 128K` (759.9 vs 515.1 tok/s in 1 wave vs 3 stock waves), 1.08x at `B = 16 x 64K` (908.3 vs 842.5 tok/s), 30/30 exact passkeys.
- **High concurrency (`--max-running-requests 32`):** 7.81x KV capacity (4,196,352 tokens), single-wave `B = 32 x 64K` (1,944,608 active prompt tokens + 8,192 gen tokens), 982.6 tok/s post-prefill concurrent decode, 32/32 exact passkeys at 67.75 GiB peak VRAM (11.44 GiB still free).
- **`NEXTN` MTP (`3/1/4`):** **14.04x** KV capacity (2,099,200 vs 149,504 stock tokens, lower VRAM: 74,512 vs 74,664 MiB), **beats Stock E2E on `B = 16 x 64K` across every metric**: **37.19 s vs 40.51 s wall (-8.2%)**, **15.57 s vs 20.00 s mean TTFT (-22.2%)**, **220.28 vs 202.25 tok/s agg gen (+8.9%)**, **982.46 tok/s** post-prefill decode, 24/24 exact passkeys.
- **`OKQ2` RAM/NVMe prefix cache (58.6K doc, standalone & combined with MTP):** Standalone hits **18.5x** faster warm RAM TTFT (0.181 s vs 3.352 s cold), **17.5x** multi-turn (0.192 s), and **5.49x** fresh-process NVMe restart reload (0.611 s); combined with `NEXTN` MTP `3/1/4` hits **0.272 s** warm RAM (238.6 tok/s, 2.91 accept length; **7.87x** vs warm cold on `doc2`), **0.676 s** mean TTFT on `B = 4 x 64K`, and **0.608-0.712 s** cross-restart NVMe reload (11/11 exact passkeys).
- **Vision / Multimodal:** byte-identical greedy output vs stock on single-image, 3-image + 22.8K text/passkey (straddling chunk boundary), and mixed image+text waves (both base and `NEXTN` MTP), with automatic `OKQ2` bypass for image requests.

---

## 3. `--oasiskv-config` Key Reference

Unknown keys are rejected at startup. Defaults come from `src/oasiskv/config.py` (`OasisConfig`), `oasiskv_memory_pool.py`, `oasiskv_coordinator.py`, `oasiskv_draft_ring.py`, and `src/oasiskv/sparse_prefill.py` (`SparsePrefillConfig`).

| Key(s) | Code default | Recommended / description |
|---|---|---|
| `resident_tokens`, `sink_blocks`, `local_blocks`, `transfer_cap_c` | `2048`, `4`, `8`, `4` | Capped GPU working set (`W = resident_tokens // 16`) and per-step admission cap `C`. Recommend `transfer_cap_c: 16` with `successor_cofetch` (`8` on SWA hybrids) and `resident_tokens: 4096` for pure full-attention models. |
| `rel_extent` | `0` (taken from the model) | Relative-bias extent (Inkling 2). Forces `local_blocks >= 1 + ceil((rel_extent - 1) / 16)`. |
| `index_quant`, `quest_alpha`, `sphere_beta`, `sphere_rope_dim` | `"none"`, `1.0`, `0.10`, auto | Block scorer (`"int8"`, `"sphere_int4"`, `"none"`). **Quality default:** `"index_quant": "int8"`, `"quest_alpha": 0.25`. **High-compression tier:** `"index_quant": "sphere_int4"`, `"sphere_beta": 0.10`. |
| `pcie_quant`, `gqa_reduce` | `"none"`, `"max"` | Host/PCIe KV format (`"int8"` quality default, `"wht_int4"` high-compression tier, `"none"` uncompressed BF16) and GQA score reduction (`"max"` or `"mean"`; `sphere_int4` requires `"max"`). |
| `successor_cofetch` | `true` | Best-effort 1-hop (`b + 1`) co-fetch before top-k selection at zero VRAM cost. |
| `lazy_host_slabs`, `host_chunk_blocks`, `host_ram_gb`, `max_host_slabs` | `false`, `64`, auto, `null` | CUDA-graph-safe lazy host slab allocator with power-of-2 bucket auto-fit and a live `MemAvailable` guard (recommend `lazy_host_slabs: true`). The older `lazy_cpu_alloc` / `cpu_chunk_blocks` keys are used as fallbacks when these are omitted. |
| `streaming_prefill`, `prefill_tile_tokens` | `false`, `16384` | Direct-to-host tile-pipelined chunked prefill (removes O(S) staging VRAM spikes; recommend `true`). |
| `draft_ring_window`, `draft_ring_sink` | `0`, `0` | Static ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP (e.g., `4096` / `64`). Must be multiples of `--page-size`. |
| `max_draft_tokens` | sized from `--speculative-num-draft-tokens` | Verify scratch sizing; normally set by the wiring, not by hand. |
| `sparse_prefill`, `sparse_prefill_*` | `false` | Optional fused Triton cold block-sparse prefill (`123K-240K+` cold prompts). Sub-keys: `q_block_size` (`128`), `sink_tokens` (`64`), `local_window` (`8192`), `topk_tokens` (`8192`), `union_topk_tokens` (`null`), `dense_first_n_layers` (`2`), `min_context_for_sparse` (`16384`), `use_dp4a` (`true`), `gqa_reduce` (`"max"`). Timing vs quality configs: [`../../docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md). |
| `cache_mode` | `"off"` | Tiered prefix/session cache mode: `"off"`, `"ram"`, `"nvme"`, `"mixed"`. If omitted but `prefix_cache_dir` or `prefix_cache_ram_gb` is set, the mode is inferred. |
| `prefix_cache_dir`, `prefix_cache_ram_gb`, `prefix_cache_nvme_gb` | `null`, `4.0`, `64.0` | `OKVP1` directory and RAM/NVMe budgets. TP/PP ranks write to per-rank subdirectories. |
| `prefix_cache_min_blocks`, `prefix_cache_verify_crc`, `prefix_cache_fsync`, `prefix_cache_model_id` | `4`, `true`, `true`, model path | Minimum block threshold, CRC32 check, durable `fsync`, and compatibility namespace ID. |

---

## 4. Files in This Directory

| File | Role |
|---|---|
| [`apply_wiring.py`](apply_wiring.py) | Exact-anchor installer that copies the 5 runtime modules (from `src/oasiskv/integrations/sglang/`) into an SGLang checkout (`v1.0.0` or `qwen4` branch) and patches upstream hooks. |
| [`oasiskv_memory_pool.py`](../../src/oasiskv/integrations/sglang/oasiskv_memory_pool.py) | `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, `OasisSWATokenToKVPoolAllocator`, `build_oasiskv_pool`, lazy host slabs, and `OKVP1` snapshot/spill support. |
| [`oasiskv_qsa.py`](../../src/oasiskv/integrations/sglang/oasiskv_qsa.py) | Native QSA-guided sparse KV offload for `Qwen4-35B-A3B`: `OasisQSAFullKVPool`, `OasisQSAPagedAllocator`, `OasisQSAAttnBackend`, and CUDA-graph-safe GPU CLOCK + pinned host UVA slabs (`src/oasiskv/qsa_sglang_cuda.py`). |
| [`oasiskv_draft_ring.py`](../../src/oasiskv/integrations/sglang/oasiskv_draft_ring.py) | Static O(R x W_draft) ring-mapped FP8 draft KV pool for Hybrid `NEXTN` MTP speculative decoding. |
| [`oasiskv_coordinator.py`](../../src/oasiskv/integrations/sglang/oasiskv_coordinator.py) | Prefill staging admission, block-boundary tail rotation, async `bg_stream` lookahead prefetch, speculative commit, and warmup restore. |
| [`oasiskv_backend.py`](../../src/oasiskv/integrations/sglang/oasiskv_backend.py) | `OasisKVAttnBackend` (FlashInfer HND CUDA-graph decode/verify, graph-safe SWA delegation, Gemma 4 `scaling = 1.0` & `D = 512`, `logit_cap`, `sinks`, Inkling 2 `rel_bias`, and streaming/sparse prefill). |
| [`WIRING_PATCH.md`](WIRING_PATCH.md) | File-by-file upstream hook map, runtime lifecycle contract, validation status, and known scope limits. |

---

## 5. Verification Commands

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
