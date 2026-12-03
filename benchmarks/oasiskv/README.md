# BasinKV Benchmarks & Reproducibility Harnesses

Evaluation suites and microbenchmarks behind the [BasinKV technical paper](../../docs/paper/oasiskv_v2_paper.md) and the [benchmark log](../../docs/summaries/benchmark-track-a-oasiskv.md). The log records the exact command, hardware, and configuration for every published number. The directory keeps the `oasiskv` name for v0.1 compatibility.

Runnable CPU and GPU verification commands: [`docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md#4-testing--verification-commands).

## Primary serving and paper harnesses

| Script / folder | What it measures |
|---|---|
| [`bench_sglang_gpu.py`](bench_sglang_gpu.py) | Live SGLang multi-user throughput (`B = 1..16`, 64K to 256K), RULER, passkeys, MTP, and streaming prefill (`--mode dense` or `--mode oasis`). |
| [`bench_vllm_live.py`](bench_vllm_live.py) | Live vLLM V1 Mode 1 prefix-cache benchmark (RAM / NVMe / cold restart / spill) plus a `--mock` CPU self-test (`--mode all`, `mode1`, or `mode2`). |
| [`bench_sparse_prefill.py`](bench_sparse_prefill.py) | Cold block-sparse prefill microbench (`__dp4a` scorer, UVA gather, fused Triton attention). |
| [`bench_fair_ruler.py`](bench_fair_ruler.py) | Dense HBM vs BasinKV with both inside identical full-model CUDA graphs, on a non-repetitive haystack (NIAH multi-key, RULER variable tracking). |
| [`verify_cuda_kernels.py`](verify_cuda_kernels.py) | Direct CUDA kernel and multi-stream CUDA graph parity suite (`uva_gather`, `append_token_inplace`, LRS eviction). |
| [`paper/`](paper/) | Paper evaluation suites: `ruler_suite.py`, `longbench_v2.py`, `coding_multiturn_gate.py`, `multiturn_gate.py`, `repopatch_lc.py`, `kl_reasoning.py`, `systems_bench.py`, and the orchestrator `run_paper_matrix.py`. |

## Diagnostics and earlier-stage microbenchmarks

| Script | Purpose |
|---|---|
| [`diag_27b_scorer.py`](diag_27b_scorer.py) | 27-scorer retrieval-head recall diagnostic for partial-RoPE `D = 256` (`alpha = 0.25` vs `0.50` / `1.0`). |
| [`calibrate_head_groups.py`](calibrate_head_groups.py) | 2-group retrieval vs local-only KV-head calibration. |
| [`bench_index_compression.py`](bench_index_compression.py) | Quest INT8 vs FP16 vs `SphereIndex` INT4 memory and recall comparison. |
| [`bench_sphere_gate.py`](bench_sphere_gate.py) / [`bench_sphere_gate2.py`](bench_sphere_gate2.py) | `SphereIndex` accuracy and scoring gates. |
| [`bench_ssd_tier.py`](bench_ssd_tier.py) | Direct `O_DIRECT` 3-tier NVMe block store latency/IOPS microbench. |
| [`bench_sparse_vs_offload_ablation.py`](bench_sparse_vs_offload_ablation.py) | 4-way factor ablation isolating sparse attention speedup (`Sparse VRAM`, 0 PCIe) from host RAM offload cost (`Dense VRAM` vs `Dense RAM sync` vs `Sparse VRAM` vs `BasinKV PCIe UVA`, inside identical CUDA graphs). Saved A100-80GB output: [`results/sparse_vs_offload_a100_80gb.json`](results/sparse_vs_offload_a100_80gb.json) (summary in [`benchmark-track-a-oasiskv.md` §8.25](../../docs/summaries/benchmark-track-a-oasiskv.md#825-llamacpp-full-mtp--speculative-decoding-api-v8-and-4-way-sparse-vs-offload-factor-ablation-2026-12-03-modal-a100-sxm4-80gb)). |
| [`bench_gpu_overlap.py`](bench_gpu_overlap.py) | Stage 1 PCIe UVA overlap microbench. |
| [`bench_real_llm.py`](bench_real_llm.py), [`bench_batched_llm.py`](bench_batched_llm.py), [`bench_7b_128k.py`](bench_7b_128k.py), [`bench_27b_kv_scaling.py`](bench_27b_kv_scaling.py), [`bench_qwen38_27b.py`](bench_qwen38_27b.py) | Standalone PyTorch/HF long-context validation and scaling scripts. |
