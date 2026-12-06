# BasinKV Tinkering, Testing & Tuning Guide

Practical guide for running, benchmarking, and tuning BasinKV on `llama.cpp`, SGLang, and vLLM V1. BasinKV implements and extends the OasisKV architecture (Xiao, Cho, et al., [arXiv:2608.08097](https://arxiv.org/abs/2608.08097)); CLI flags, config keys, and Python modules keep the `oasiskv` namespace for v0.1 compatibility. Every default and tradeoff below is grounded in L4, A100-80GB, and H100-80GB measurements recorded in [`summaries/benchmark-track-a-oasiskv.md`](summaries/benchmark-track-a-oasiskv.md).

- **Documentation hub:** [`README.md`](README.md)
- **Supported models:** [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md)
- **Engine integration guides:** [`../integrations/README.md`](../integrations/README.md)
- **Repository overview:** [`../README.md`](../README.md)

---

## 1. When BasinKV Helps (and When Stock Wins)

BasinKV trades a bounded GPU-resident KV working set (`W = 2,048` tokens per request; the block index still grows with context) plus asynchronous host-DRAM prefetch over PCIe/UVA against keeping the entire KV cache in GPU HBM.

- **Use BasinKV when:**
  - **Concurrency or context length hits the GPU KV pool wall.** Example: `Qwen3.8-27B-FP8` on H100-80GB (`B=16 x ~64K` = 64 GiB BF16 KV vs. 38 GiB available KV pool). Stock BF16 KV drops to `33.9 agg tok/s` (though it still finished the batch sooner at `115.2 s` vs. `130.3 s`); BasinKV `WHT-INT4` holds **`470.4 agg tok/s`** and beats stock FP8 KV on both decode (`1.31x`, `470.4` vs. `358.0 tok/s`) and batch wall time (`2.03x`, `130.3 s` vs. `264.8 s`).
  - **Single-user long-context decode (`64K-256K`) slows down from KV HBM reads** (e.g., `llama.cpp` on Qwen3.6-35B-A3B, IBM Granite-4.0-H-Small pure-NoPE, NVIDIA Nemotron-Nano-9B-v2, Gemma 4, or Qwen3-8B).
  - **Cold prompts exceed 123K tokens** and you want lower cold TTFT (`sparse_prefill=True` in the timing config below: slower at `61,541` tok, first measured win at `123,091` tok, and `43.88 s -> 33.38 s` mean TTFT at `240,391` tok on H100, `1.31x` mean / `1.32x` steady).
  - **Repeated system prompts / agentic sessions** can hit the RAM or NVMe prefix cache (`2.4x-4.1x` vs. cold+save in live vLLM V1; up to `49.4x` prompt-processing speedup in `llama-server`).
- **Keep stock FlashAttention when:**
  - **All active KV fits comfortably inside GPU HBM with room to spare.** Example: `Qwen3.6-35B-A3B-FP8` at `B=16 x ~64K` uses 20 GiB of BF16 KV (10 full-attn layers, 2 KV heads), so stock FlashAttention-3 on H100-80GB decodes **20.1% faster** (`1,141.2` vs. `950.2 agg tok/s`, or `16.7%` slower for BasinKV; `24.5 s` vs. `35.8 s` batch wall) until batch size or context length crosses VRAM capacity.
  - **Your workload is dense uniform aggregation** over an entire 128K-256K document with no target key (e.g., RULER `cwe` word-frequency counting, which fell from `50%` to `0%` at `245,760` tokens with `W = 2,048`).

---

## 2. Quickstart Recipes

### A. `llama.cpp` (Single-User or Parallel Slots, 64K-256K+)

Quality preset for hybrid models (Qwen3.5/3.6/3.8, IBM Granite-4.0-H, NVIDIA Nemotron-Nano), SWA hybrids (Gemma 2/3/4, gpt-oss), Shared-KV models (Gemma 4 E4B/E2B), and Inkling 2 Mini (pass `-np 1` for single-user CUDA-graphed decode, or `-np 4` / omit `-np` for parallel slots):

```bash
./build-cuda/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -ngl 99 -c 262144 -fa on -np 1 \
  --oasiskv \
  --oasiskv-index quest \
  --oasiskv-alpha 0.25 \
  --oasiskv-kv-quant int8 \
  --oasiskv-resident 2048 \
  --oasiskv-cap 8
```

`--oasiskv-alpha` can be left at its auto default (`0.25` for `D >= 256`, `1.0` for smaller heads). `--oasiskv-cap` defaults to `4`; `8` is the recommended value.

When host RAM or GPU index VRAM is tight (e.g., 256K on a 24 GB L4 or smaller RAM hosts), switch to the high-compression tier (`1.97x` smaller host KV, `3.82x` smaller GPU index):

```bash
--oasiskv-index sphere --oasiskv-beta 0.10 --oasiskv-kv-quant wht_int4
```

For **pure full-attention models** (e.g., `Qwen3-8B`, `Llama-3`, `Qwen2.5`, 32+ attention layers), double the working set to protect multi-layer accuracy (`0/28` discordant RULER items at 16K/32K):

```bash
--oasiskv-resident 4096 --oasiskv-cap 8
```

Add **tiered RAM/NVMe prompt caching** in `llama-server` (bit-identical restore across restarts). Defaults are `4096` MiB RAM and `65536` MiB NVMe. Cache files are `OKVS1` v2, or v3 for Shared-KV models; files written by older v1 builds are rejected, so clear them on upgrade:

```bash
--oasiskv-cache-mode mixed \
--oasiskv-cache-dir /nvme/oasiskv_llama \
--oasiskv-cache-ram-mb 8192 \
--oasiskv-cache-nvme-mb 65536
```

Quick throughput sweep with `llama-bench` (comma lists sweep values; `llama-bench` does not take the cache flags):

```bash
./build-cuda/bin/llama-bench -m model.gguf -fa 1 -b 8192 -ub 8192 \
  -p 0 -n 128 -d 0,32768,65536,131072,262144 \
  --oasiskv 0,1 --oasiskv-index sphere --oasiskv-kv-quant wht_int4 \
  --oasiskv-resident 2048 --oasiskv-cap 8
```

### B. SGLang (Multi-User High-Concurrency Serving)

Install editable SGLang before running `apply_wiring.py`:

```bash
pip install -e .
git clone https://github.com/sgl-project/sglang.git /tmp/sglang
git -C /tmp/sglang checkout 168f85b3a1d85935da845cef2dd7fdd777329db1   # SGLang v1.0.0 (or branch `qwen4` / `lmsysorg/sglang:qwen4` for Qwen4-35B-A3B)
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

SGLang's code defaults (`pcie_quant` and `index_quant` `"none"`, `quest_alpha` `1.0`, `transfer_cap_c` `4`) are not the recommended preset, so always pass these keys explicitly.

**2. Add Hybrid `NEXTN` MTP speculative decoding (single-user `54.6 t/s` at 64K and `65.1 t/s` at 128K on 27B-FP8):**

Append `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec --skip-server-warmup` and add `"draft_ring_window": 4096, "draft_ring_sink": 64` to `--oasiskv-config`. Speculative decoding with BasinKV requires `--max-running-requests` (it bounds the draft KV pool and verify scratch) and linear speculation (`--speculative-eagle-topk 1`).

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

**4. SWA hybrids (Gemma 2/3/4, gpt-oss, Gemma 4 E4B Shared-KV):** use the quality profile with `"transfer_cap_c": 8`. Live checks used `W = 2,048`, `C = 8`, and `streaming_prefill = true`. Paged `SWAKVPool` hybrids support `"cache_mode": "ram" | "nvme" | "mixed"` (`OKVP1` co-saves the bounded lossless SWA window alongside compressed full-attention KV for prefix caching and session spill/restore); per-request SWA rings (`swa_req_ring=True`) and Inkling 2 (`rel_extent > 0`) still require `"cache_mode": "off"` and raise at init if enabled.

**5. Native QSA hybrids (`Qwen4-35B-A3B-FP8` on `lmsysorg/sglang:qwen4` / SGLang `qwen4` PR `#55182`):** keep SGLang's default attention backend (`fa3` / `QwenSparseAttnBackend`) and `--page-size 64`, and pass `--enable-oasiskv --disable-radix-cache --oasiskv-config '{"resident_tokens":4096,"pcie_quant":"int8"}'`. `pcie_quant` supports `"int8"` (default) and `"none"` (lossless BF16/FP16). Includes async ping-pong prefill prefetch + vectorized `D = 256` INT8 UVA kernels (+2.3% to +3.9% warm TTFT vs stock), vision/multimodal support (byte-identical vs stock, auto-bypassing `OKQ2`), and:
- **`NEXTN` / `EAGLE` MTP (`3/1/4`):** pass `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --mamba-ssm-dtype float32` (`float32` SSM state is required by FlashInfer's `gated_delta_rule_mtp` kernel). Expands KV capacity 14.04x on 1x H100 (2,099,200 vs 149,504 stock tokens, lower VRAM) and beats Stock E2E on `B = 16 x 64K` (**37.19 s vs 40.51 s wall (-8.2%)**, **15.57 s vs 20.00 s mean TTFT**, **982.5 tok/s** post-prefill decode).
- **Tiered RAM/NVMe prefix caching (`OKQ2`, standalone or combined with MTP, `TP >= 1`):** add `"cache_mode":"mixed","prefix_cache_dir":"/nvme/basinkv_qsa","prefix_cache_ram_gb":8.0,"prefix_cache_nvme_gb":64.0`. Supports standalone caching (18.5x faster warm RAM TTFT, 0.181 s vs 3.352 s cold; 5.49x cross-restart NVMe reload, 0.611 s), combined `NEXTN` MTP + `OKQ2` via EAGLE bigram keying (0.272 s warm RAM, 238.6 tok/s, 2.91 accept length; 0.608-0.712 s NVMe restart reload), and `TP > 1` `all_reduce(MIN)` hit-length consensus + rollback with header+payload CRC32 verification.
- **High concurrency (`--max-running-requests 32`):** expands KV capacity 7.81x (4,196,352 vs 537,216 stock tokens) and runs `B = 32 x 64K` (1.94M active tokens in 1 wave, 982.6 tok/s post-prefill decode, 32/32 exact passkeys at 67.75 GiB VRAM).
`wht_int4`, `pp_size > 1` or `--enable-dp-attention` with `OKQ2`, `--enable-two-batch-overlap` / `--enable-single-batch-overlap`, `DFLASH`, PD disaggregation, hierarchical cache, and CP/DCP are rejected cleanly at startup.

### C. vLLM V1 (Zero-Fork Prefix Cache Offload Plugin)

Runs on unmodified `vllm serve` (verified on `vllm 0.19.1`, `6/6` pass):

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

*(Set `"pcie_quant": "wht_int4"` for `1.94x` smaller on-disk NVMe caches and `1.36x` faster NVMe loads, or `"none"` for uncompressed BF16. If you omit `pcie_quant`, the vLLM code default is `wht_int4`; if you omit `cache_mode`, it is `"ram"`.)*

For multi-GPU TP/PP, omit `VLLM_ENABLE_V1_MULTIPROCESSING=0` and use `"cache_mode": "nvme"` or `"mixed"` (each rank shards into `tp<r>_pp<p>/`).

**Gemma 3 / Gemma 4 (multi-group Full + SWA, `SupportsHMA`) and recurrent hybrids (`MambaSpec`: Granite-4.0-H, Qwen3.5/3.6/3.8):** requires vLLM `0.34.0`. Use the same connector config; the live runs used `"cache_mode": "nvme"` with `int8` and `wht_int4`. For recurrent hybrids, attention KV uses your configured `pcie_quant` while recurrent state snapshots are stored losslessly at exact token boundaries (both `mamba_cache_mode="none"` and `"align"` live-verified on `ibm-granite/granite-4.0-h-micro`).

---

## 3. Knobs, Tradeoffs & Tuning Matrix

| Knob | Options | Recommended | Tradeoff |
|---|---|---|---|
| **Host/PCIe KV format** (`pcie_quant` / `--oasiskv-kv-quant`) | `none`, `int8`, `wht_int4` | **`int8`** (quality), **`wht_int4`** (tight RAM/NVMe) | 3-tier ladder: **`none` (BF16)** is lossless when host RAM is abundant (SGLang/vLLM only). **`int8`** halves host RAM and PCIe traffic vs BF16 while matching BF16 rare-identifier logit margins within ~0.1 to 0.5 nats (`+12.75` to `+13.00` vs `+12.50` to `+13.12` in our 6-arm H100 ablation) and works across all three engines. **`wht_int4`** halves host RAM, PCIe traffic, and NVMe snapshots again (`1.97x` / `1.94x` smaller than `int8` at `D=256/128`, `3.88x` / `3.76x` vs BF16) with `<0.5%` decode delta and matched RULER/LongBench v2 parity (`45.0%` vs `42.5%`), at the cost of ~5 nat tighter runner-up margins on rare exact identifiers (`+7.75` to `+7.88`). |
| **Block index** (`index_quant` / `--oasiskv-index`) | `quest` (`int8`), `sphere` (`sphere_int4`) | **`quest` (`int8`, `alpha=0.25`)** (quality), **`sphere_int4`** (`beta=0.10`, tight VRAM) | Quest `INT8` (`alpha=0.25`, `520 B/blk` at `D=256`) preserves per-dimension min/max bounds and avoids `SphereIndex` centroid-dilution spikes under 4-token `NEXTN` MTP at 199K (`-0.06` mean / `+1.50` worst nat delta vs `+2.44` / `+4.87`, or `+6.12` even with BF16+`sphere_int4`). `SphereIndex` (`136 B/blk`) cuts GPU index memory `3.82x` vs Quest `INT8` (`7.53x` vs BF16 min/max) and is faster to score on long contexts without MTP or when VRAM is tight. |
| **GPU working set** (`resident_tokens` / `--oasiskv-resident`) | `1024`, `2048`, `4096` (or `0` for auto in `llama.cpp`) | **`2048`** (hybrids), **`4096`** (pure-attn) | Bounds per-request resident GPU KV payload (index still grows with context). At `2048` tokens, Qwen hybrids stayed at `100%` on 5 retrieval/QA RULER tasks at 64K/128K while `cwe` dropped to `45-57%` at 128K; pure-attention models (`Qwen3-8B`) need `4096` to avoid multi-layer recall drops. In `llama.cpp` the value must be a multiple of `256`. |
| **Per-step admission cap** (`transfer_cap_c` / `--oasiskv-cap`) | `2`, `4`, `8`, `16` | **`8`** (`llama.cpp`, SGLang SWA hybrids), **`16`** (SGLang with `successor_cofetch`) | Max evicted blocks admitted per KV head per decode step (code default `4` on all engines). `C=8` catches rapid topic shifts; `C=16` gives 1-hop `b+1` co-fetch headroom during agent tool calling. |
| **Cold block-sparse prefill** (`sparse_prefill`) | `false`, `true` | **`true` above ~123K cold prompts** | Uses fused Triton block-sparse attention + 1-launch UVA `wht_int4` gather (`D in {64, 128, 256, 512}`). **Timing config** (`1` dense layer, sink `256`, local `2,048`, top-k `4,096`, `union_topk_tokens=8,192`, total prior cap `10,496`) was slower at `61,541` tok, first beat dense at `123,091` tok (`1.05x`), and reached `1.31x` mean / `1.32x` steady TTFT at `240,391` tok (`40/40` 5-field probe checks). **Quality config** (`2` dense layers, sink `64`, local `8,192`, top-k `8,192`, `union_topk_tokens=16,384`, cap `24,640`) passed `24/24` retrieval/multi-hop RULER items (`93.9%` vs `95.5%` 7-task mean; `cwe` `57.5%` vs `68.7%`). |
| **Host RAM cap** (`host_ram_gb`, `lazy_host_slabs`) | `auto` or explicit GiB | **`lazy_host_slabs: true` + `auto`** | With lazy slabs and no explicit cap, SGLang pins at most `min(0.65 x avail, max(0.5 x avail, avail - 16 GiB))`, where `avail` is post-load `MemAvailable`. Set `host_ram_gb` explicitly if sharing a box with other services. |
| **Non-UVA / containerized hosts** (`OASISKV_DISABLE_UVA=1`) | Auto-detected | Auto | On containers that restrict UVA (`cuMemHostRegister`), standard BasinKV (`llama.cpp`) falls back to double-buffered async staging (`97.2 t/s` @ 256K vs `141 t/s` UVA). Prefill and the non-UVA path run eagerly (outside CUDA graphs). Note: native QSA (`Qwen4-35B-A3B`) requires UVA for zero-copy host reads. |
| **QSA prefill / ROCm escape hatches** (`OASISKV_QSA_KV_ROWS=0`, `GGML_HIP_NO_SPARSE_FA_D256=1`, `OASISKV_QSA_PROFILE=1`) | `0`, `1` | Default fast path | `OASISKV_QSA_KV_ROWS=0` disables compact `kv_rows` FlashAttention gather during QSA prefill (falls back to dense slab mask); `GGML_HIP_NO_SPARSE_FA_D256=1` disables CDNA `D=256` sparse FA on ROCm; `OASISKV_QSA_PROFILE=1` logs per-stage QSA prefill/decode kernel timings. |
| **Triton escape hatch** (`OASISKV_DISABLE_TRITON_SPARSE_PREFILL=1`) | `0`, `1` | `0` | Forces the PyTorch FP32 reference in `masked_prefill_attn_with_lse` for A/B numerical debugging. |

### Code defaults vs recommended presets

Code defaults are conservative and differ per engine. Pass the preset explicitly.

| Setting | `llama.cpp` default | SGLang default | vLLM default | Recommended quality preset |
|---|---|---|---|---|
| Host KV format | `int8` | `"none"` | `"wht_int4"` | `int8` |
| Block index | `quest` | `"none"` | `"sphere_int4"` | Quest `int8` |
| Quest alpha | auto (`0.25` if `D >= 256`, else `1.0`) | `1.0` | `1.0` | `0.25` |
| Admission cap `C` | `4` | `4` | `4` | `8` (`llama.cpp`), `16` (SGLang) |
| Prefix cache | `off` | `"off"` | `"ram"` | per workload |

---

## 4. Testing & Verification Commands

### Fast Local CPU Verification (Zero GPU Required)

```bash
# Full CPU suite (CUDA-only tests skip automatically)
pytest tests/ -q

# Focused: sparse prefill, SGLang allocator/coordinator/backend, broad model support, and vLLM smoke tests
pytest tests/test_sparse_prefill.py tests/test_sglang_oasiskv.py tests/test_broad_model_support.py tests/test_release_and_vllm_smoke.py -q

# Offline vLLM Mode 1 & Mode 2 mock harness
python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock.json

# llama.cpp host-side header/contract check (no CUDA needed)
make -C integrations/llamacpp host-check
```

### GPU Verification (A100 / H100 / L4 / RTX 4090 / 5090)

```bash
# 1. CUDA unit & kernel parity suite (Triton D=64/128/256/512, __dp4a, 1-launch UVA WHT-INT4 gather, SphereIndex)
pytest tests/test_sparse_prefill.py tests/test_sglang_oasiskv.py tests/test_sphere_index_cuda.py -v

# 2. llama.cpp standalone CUDA core suite (UVA and non-UVA, CUDA graph decode, SphereIndex, WHT-INT4,
#    OKVS1 export/import, tail truncation, D = 512 + relative position, Shared-KV layers)
make -C integrations/llamacpp ARCH=sm_80 test   # sm_89 for L4 / RTX 4090, sm_90 for H100, sm_120 for RTX 5090

# 3. Cold block-sparse prefill microbench (__dp4a scorer + H2D reduction + SDPA proxy)
python3 benchmarks/oasiskv/bench_sparse_prefill.py --measure-attn

# 4. Live vLLM Mode 1 end-to-end cache benchmark (6 scenarios: off, RAM, NVMe INT8/WHT-INT4, cold restart, spill)
PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py --mode mode1 --model Qwen/Qwen3-8B --prompt-tokens 6753

# 5. Live SGLang throughput + RULER scaling benchmark
python3 benchmarks/oasiskv/bench_sglang_gpu.py --model Qwen/Qwen3.8-27B-FP8 --mode oasis --pcie-quant wht_int4 --index-quant sphere_int4 --lazy-host-slabs --streaming-prefill
```

---

## 5. Current Limits by Engine

These are enforced at startup or at the API boundary; BasinKV raises an error instead of silently falling back to dense KV.

### `llama.cpp`

- **Parallel slots (`-np 1..256`).** Both unified (`-kvu`, the `llama-server` default) and non-unified (`--no-kv-unified`) layouts are supported with lazy per-slot host allocation; GPU hot slabs and block indexes scale linearly with `-np`. Full decode CUDA graphs run at `-np 1`. Coupled multi-sequence tokens (`n_seq_id > 1` on a single token) are rejected; use `seq_cp` (prefix copy from `p0 = 0`) or `--oasiskv-cache-mode` to share prefixes across slots.
- **KV cache rollback.** Per-slot suffix truncation (`seq_rm(seq, p0, -1)`, which `llama-server` uses to reuse a cached prompt prefix across turns) and full clears are supported. Removing a prefix or punching a hole mid-sequence (for example context shift) is rejected and the call returns `false` without mutating any cache.
- **KV cache type** must be F16 or BF16 (quantized `-ctk` / `-ctv` types are not supported with `--oasiskv`).
- **MTP and speculative decoding.** Target contexts with `--oasiskv` support `--spec-type draft-mtp` (Qwen3.5/3.6/3.8, Qwen4-35B-A3B, Nemotron-H), `draft-simple`, `draft-eagle3`, `draft-dflash`, and `ngram-*` across `-np 1..256` on CUDA, AMD ROCm/HIP, and Apple Silicon Metal via a shared 1-layer sparse verify scratch (`K <= 32` tokens/slot) and clean suffix rollback (`seq_rm` + `mem_recr`). Draft / MTP contexts automatically use compact dense KV (`oasiskv = false`). Note: on Qwen4 at `-c 262144`, the MTP draft context needs ~`1.0 GiB` VRAM for its own 1-layer dense KV + indexer cache (use `--n-cpu-moe 3` or `-c 131072` on ECC 24 GB L4; consumer 24 GB RTX 3090/4090 fits `-ngl 99` without MTP). Only `Gemma4Assistant` (which aliases raw target KV buffers directly via `ctx_other`) is rejected when `--oasiskv` is enabled on the target.
- **Native QSA (`Qwen4-35B-A3B`), `OKQ1` prompt caching, and multimodal (`mtmd`).** Path 2b (`API v12` CUDA/ROCm-HIP, `API v11` Metal) runs on NVIDIA CUDA, AMD ROCm/HIP (live-verified on MI300X `gfx942`), and Apple Silicon Metal (`27` MSL 2.4 QSA kernels, 20/20 emulator tests). Keep default `--oasiskv-kv-quant int8` for coding/agentic quality (`15/18` vs `6/18` for `wht_int4` at identical GPU VRAM; `attn_k_norm` normalizes `K` while unnormalized `V` has `6.1x` outlier vectors). Portable CRC32-protected `OKQ1` v1 snapshots support `--oasiskv-cache-mode ram|nvme|mixed` and `/slots/0?action=save|restore` identically across CUDA/HIP and Metal. Multimodal (`mtmd`) embedding batches (`batch.embd != nullptr`) are supported for M-RoPE/IMRoPE (Qwen4-VL) and non-causal vision chunks (Gemma 3/4). On ROCm with CMake >= 3.28, pass `HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` rather than `hipcc`.
- **Not supported with `--oasiskv`:** on-device KV snapshots, `Gemma4Assistant` shared-KV draft contexts, MLA, DSA, and recurrent-only models.
- **Prompt cache flags** (`--oasiskv-cache-*`) apply to `llama-server` only.

### SGLang

- **Required flags:** `--enable-oasiskv --attention-backend oasiskv --disable-radix-cache --page-size 16`. GPU radix prefix sharing is incompatible with in-place per-head page swaps; use the `OKVP1` prefix cache (`cache_mode`) instead.
- **Mutually exclusive with** `--enable-hisparse`, `--enable-unified-memory`, and `--enable-mixed-chunk`.
- **Speculative decoding:** linear only (`--speculative-eagle-topk 1`), requires `--max-running-requests`, and the draft worker must use a dense attention backend (not `oasiskv`). With `draft_ring_window > 0`: no `--enable-dp-attention`, no `--pp-size > 1`, and `draft_ring_window` / `draft_ring_sink` must be multiples of `--page-size`.
- **SWA hybrids:** paged `SWAKVPool` hybrids (Gemma 2/3/4, Gemma 4 E4B Shared-KV, gpt-oss) support `cache_mode` in `{"off", "ram", "nvme", "mixed"}` (`OKVP1` co-saves a bounded lossless SWA window tail with CRC32 integrity); per-request SWA rings (`swa_req_ring=True`) and Inkling 2 (`rel_extent > 0`) still require `cache_mode = "off"` and raise at init.
- **Unknown `--oasiskv-config` keys** are rejected at startup.

### vLLM V1

- **Mode 1** (`OasisKVConnector`) runs with `PIECEWISE` CUDA graphs, supports dense, Full + SWA, and recurrent (`MambaSpec`: Mamba2 / GDN) HMA groups (verified with both `--no-enable-prefix-caching` / `mamba_cache_mode="none"` and `enable_prefix_caching=True` / `mamba_cache_mode="align"` on vLLM `0.34.0`), and rejects MLA and unknown non-`MambaSpec` KV groups at init.
- **`cache_mode = "ram"`** needs a single process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) and is rejected when `tp_size * pp_size > 1`; use `"nvme"` or `"mixed"` for multi-rank serving.
- **Mode 2** (`OasisVllmAttentionBackend`) needs three upstream vLLM hooks; see [`../integrations/vllm/README.md`](../integrations/vllm/README.md#mode-2-full-o1-vram-sparse-decode-oasisvllmattentionbackend).
