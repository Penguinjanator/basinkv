# BasinKV Benchmarks & Reproducibility Harnesses

This directory contains the evaluation suites and microbenchmarks behind the [BasinKV Technical Paper](../../docs/paper/oasiskv_v2_paper.md) and the [Benchmark Log](../../docs/summaries/benchmark-track-a-oasiskv.md).

## Primary Serving & Paper Harnesses

| Script / Folder | What It Measures |
|---|---|
| [`bench_sglang_gpu.py`](bench_sglang_gpu.py) | Live SGLang multi-user throughput (`B = 1..16`, 64K to 256K), RULER, passkeys, MTP, and streaming prefill |
| [`bench_vllm_live.py`](bench_vllm_live.py) | Live vLLM V1 Mode 1 prefix-cache benchmark (RAM / NVMe / cold restart / spill) plus `--mock` CPU self-test |
| [`bench_sparse_prefill.py`](bench_sparse_prefill.py) | Cold block-sparse prefill microbench (`__dp4a` scorer, UVA gather, fused Triton attention) |
| [`verify_cuda_kernels.py`](verify_cuda_kernels.py) | Direct CUDA kernel & multi-stream CUDA graph parity suite (`uva_gather`, `append_token_inplace`, LRS eviction) |
| [`paper/`](paper/) | Paper evaluation suites: `ruler_suite.py`, `longbench_v2.py`, `coding_multiturn_gate.py`, `repopatch_lc.py`, `kl_reasoning.py`, `systems_bench.py`, and `run_paper_matrix.py` |

## Diagnostics & Earlier Stage Microbenchmarks

| Script | Purpose |
|---|---|
| [`diag_27b_scorer.py`](diag_27b_scorer.py) | 27-scorer retrieval-head recall diagnostic for partial-RoPE `D = 256` (`alpha = 0.25` vs `0.50` / `1.0`) |
| [`calibrate_head_groups.py`](calibrate_head_groups.py) | 2-group retrieval vs local-only KV-head calibration |
| [`bench_index_compression.py`](bench_index_compression.py) | Quest INT8 vs FP16 vs `SphereIndex` INT4 memory and recall comparison |
| [`bench_sphere_gate.py`](bench_sphere_gate.py) / [`bench_sphere_gate2.py`](bench_sphere_gate2.py) | SphereIndex accuracy and scoring gates |
| [`bench_ssd_tier.py`](bench_ssd_tier.py) | Direct `O_DIRECT` 3-tier NVMe block store latency/IOPS microbench |
| [`bench_gpu_overlap.py`](bench_gpu_overlap.py) | Stage 1 PCIe UVA overlap microbench |
| [`bench_real_llm.py`](bench_real_llm.py), [`bench_batched_llm.py`](bench_batched_llm.py), [`bench_7b_128k.py`](bench_7b_128k.py), [`bench_27b_kv_scaling.py`](bench_27b_kv_scaling.py), [`bench_qwen38_27b.py`](bench_qwen38_27b.py) | Standalone PyTorch/HF long-context validation and scaling scripts |

See [`docs/TINKERING_AND_TUNING.md`](../../docs/TINKERING_AND_TUNING.md) for runnable GPU and CPU verification commands.
