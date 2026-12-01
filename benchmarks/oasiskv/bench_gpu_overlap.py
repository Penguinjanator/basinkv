"""Stage 1 Colab GPU Benchmark: OasisKV PCIe Async Overlap, VRAM Savings & INT8-over-PCIe.

Benchmarks a realistic 32-layer Llama-3-8B / Qwen-8B KV geometry (H_q=32, H_kv=8, D=128)
at 32K and 64K context lengths on a real NVIDIA GPU:
  1. Hardware probe: GPU name, VRAM, host RAM, measured pinned H2D PCIe GB/s.
  2. CUDA correctness sanity check: needle block recovery from pinned CPU RAM.
  3. Head-to-head decode step benchmark:
       - Dense HBM (full KV in VRAM)
       - Naive Sync CPU Offload (streams full KV from pinned RAM on critical path)
       - OasisKV FP16-over-PCIe (W_res=2048 tokens, async multi-stream prefetch, cap C={2,4,8})
       - OasisKV+ INT8-over-PCIe (W_res=2048 tokens, 2x smaller PCIe transfer + GPU dequant)
"""

from __future__ import annotations

import math
import os
import time

import torch
import torch.nn.functional as F

from oasiskv import (
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    sparse_working_set_attention,
)


def measure_pcie_h2d_gbps(device: torch.device, size_mb: int = 256) -> float:
    n_elems = (size_mb * 1024 * 1024) // 2
    host = torch.empty(n_elems, dtype=torch.float16, pin_memory=True)
    dev = torch.empty(n_elems, dtype=torch.float16, device=device)
    # Warmup
    dev.copy_(host, non_blocking=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 8
    for _ in range(iters):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del host, dev
    torch.cuda.empty_cache()
    return (size_mb * iters / 1024.0) / dt


def verify_cuda_needle(device: torch.device) -> None:
    for qmode in ("none", "int8"):
        cfg = OasisConfig(
            num_layers=4,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            block_size=16,
            max_seq_len=8192,
            resident_tokens=256,
            sink_blocks=2,
            local_blocks=2,
            transfer_cap_c=4,
            kv_dtype=torch.float16,
            pcie_quant=qmode,
        )
        pool = TieredKVPool(cfg, device=device)
        coord = AsyncPrefetchCoordinator(pool)
        S = 2048
        needle_blk = 15
        needle_k = torch.ones(cfg.head_dim, dtype=torch.float16, device=device) * 3.0
        needle_v = torch.linspace(-1.5, 1.5, cfg.head_dim, dtype=torch.float16, device=device)
        full_k, full_v = [], []
        for l in range(cfg.num_layers):
            k = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, dtype=torch.float16, device=device) * 0.2
            v = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, dtype=torch.float16, device=device) * 0.2
            k[:, needle_blk * 16 + 5] = needle_k
            v[:, needle_blk * 16 + 5] = needle_v
            full_k.append(k)
            full_v.append(v)
            pool.prefill_layer(l, k, v)
        q = needle_k.view(1, cfg.head_dim).expand(cfg.num_q_heads, cfg.head_dim).contiguous()
        for l in range(cfg.num_layers):
            coord.submit_lookahead(l, q, step=1)
        coord.flush_all()
        for l in range(cfg.num_layers):
            got = sparse_working_set_attention(q, pool, l)
            # Dense ref
            g = cfg.gqa_group_size
            ke = full_k[l].unsqueeze(1).expand(cfg.num_kv_heads, g, S, cfg.head_dim).reshape(1, cfg.num_q_heads, S, cfg.head_dim)
            ve = full_v[l].unsqueeze(1).expand(cfg.num_kv_heads, g, S, cfg.head_dim).reshape(1, cfg.num_q_heads, S, cfg.head_dim)
            ref = F.scaled_dot_product_attention(q.unsqueeze(0).unsqueeze(2), ke, ve).squeeze(0).squeeze(1)
            cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.99, f"CUDA needle parity failed ({qmode}): cos={cos:.5f}"
        pool.verify_invariants()
        del pool, coord, full_k, full_v
        torch.cuda.empty_cache()
    print("[PASS] CUDA needle recovery verified (FP16 & INT8-over-PCIe, cos > 0.99)")


def run_layer_gemv_proxy(weights: list[torch.Tensor], x: torch.Tensor, layer: int) -> torch.Tensor:
    """Realistic 8B-class per-layer weight-read compute proxy (2-token stacked [normal, draft])."""
    # Using a smaller shared weight bank sized to emulate 8B per-layer decode compute (~0.3-0.6 ms/layer)
    w = weights[layer % len(weights)]
    return x @ w


def bench_scenario(
    device: torch.device,
    seq_len: int,
    num_layers: int = 32,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    resident_tokens: int = 2048,
    steps: int = 12,
) -> None:
    print(f"\n================ SCENARIO: L={num_layers}, H_q={num_q_heads}, H_kv={num_kv_heads}, D={head_dim}, CTX={seq_len} ================")
    full_kv_gb = (num_layers * 2 * num_kv_heads * seq_len * head_dim * 2) / (1024**3)
    res_kv_gb = (num_layers * 2 * num_kv_heads * resident_tokens * head_dim * 2) / (1024**3)
    quest_gb = (num_layers * 2 * num_kv_heads * (seq_len // 16) * head_dim * 2) / (1024**3)
    print(f"Full FP16 KV footprint:   {full_kv_gb:.2f} GB")
    print(f"OasisKV HBM working set:  {res_kv_gb*1024:.1f} MB + Quest summaries {quest_gb*1024:.1f} MB = {(res_kv_gb+quest_gb)*1024:.1f} MB ({full_kv_gb/(res_kv_gb+quest_gb):.1f}x VRAM reduction)")

    # Build a realistic 8B-layer linear compute proxy (4096 x 4096 x 4 projections ~ 67M params/layer -> 134 MB FP16)
    # Keep 4 rotating weight banks (~536 MB VRAM) so L2 cache doesn't artificially hide weight bandwidth.
    w_banks = [torch.randn(4096, 4096 * 4, dtype=torch.float16, device=device) * 0.02 for _ in range(4)]
    x_2tok = torch.randn(2, 4096, dtype=torch.float16, device=device)

    # Measure pure compute proxy time (32 layers)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        for l in range(num_layers):
            _ = run_layer_gemv_proxy(w_banks, x_2tok, l)
    torch.cuda.synchronize()
    compute_only_ms = (time.perf_counter() - t0) * 1000.0 / steps
    print(f"Baseline 32-layer linear compute proxy (2 stacked toks): {compute_only_ms:.2f} ms/step ({1000.0/compute_only_ms:.1f} tok/s ceiling)")

    # 1. Naive synchronous CPU offload (copies full layer KV from pinned CPU -> GPU before attention)
    layer_kv_elems = 2 * num_kv_heads * seq_len * head_dim
    cpu_layer_kv = torch.empty(layer_kv_elems, dtype=torch.float16, pin_memory=True)
    gpu_layer_kv = torch.empty(layer_kv_elems, dtype=torch.float16, device=device)
    q_sync = torch.randn(1, num_q_heads, 2, head_dim, dtype=torch.float16, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    sync_iters = 3
    for _ in range(sync_iters):
        for l in range(num_layers):
            _ = run_layer_gemv_proxy(w_banks, x_2tok, l)
            gpu_layer_kv.copy_(cpu_layer_kv, non_blocking=False)
            k_full = gpu_layer_kv[: layer_kv_elems // 2].view(1, num_kv_heads, seq_len, head_dim)
            v_full = gpu_layer_kv[layer_kv_elems // 2 :].view(1, num_kv_heads, seq_len, head_dim)
            _ = F.scaled_dot_product_attention(q_sync, k_full, v_full, enable_gqa=(num_q_heads != num_kv_heads))
    torch.cuda.synchronize()
    sync_offload_ms = (time.perf_counter() - t0) * 1000.0 / sync_iters
    print(f"Naive Sync Full-KV CPU Offload:                          {sync_offload_ms:.2f} ms/step ({1000.0/sync_offload_ms:.2f} tok/s)")
    del cpu_layer_kv, gpu_layer_kv, q_sync
    torch.cuda.empty_cache()

    # 2. Dense HBM baseline (if VRAM allows, zero-copy enable_gqa=True)
    free_gb = torch.cuda.mem_get_info(device)[0] / (1024**3)
    if full_kv_gb + 1.5 < free_gb:
        dense_k = torch.randn(num_layers, num_kv_heads, seq_len, head_dim, dtype=torch.float16, device=device)
        dense_v = torch.randn(num_layers, num_kv_heads, seq_len, head_dim, dtype=torch.float16, device=device)
        q_one = torch.randn(1, num_q_heads, 1, head_dim, dtype=torch.float16, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            for l in range(num_layers):
                _ = run_layer_gemv_proxy(w_banks, x_2tok[:1], l)
                _ = F.scaled_dot_product_attention(
                    q_one,
                    dense_k[l].unsqueeze(0),
                    dense_v[l].unsqueeze(0),
                    enable_gqa=(num_q_heads != num_kv_heads),
                )
        torch.cuda.synchronize()
        dense_ms = (time.perf_counter() - t0) * 1000.0 / steps
        print(f"Full Dense HBM Attention ({full_kv_gb:.1f} GB VRAM, fair GQA): {dense_ms:.2f} ms/step ({1000.0/dense_ms:.1f} tok/s)")
        del dense_k, dense_v, q_one
        torch.cuda.empty_cache()
    else:
        print(f"Full Dense HBM Attention:                                OOM (needs {full_kv_gb:.1f} GB, free {free_gb:.1f} GB)")

    # 3. OasisKV (FP16-over-PCIe vs INT8-over-PCIe, C in {2, 4, 8})
    # Generate realistic shifting lookahead queries (85% temporal overlap + 15% new retrieved blocks)
    num_blocks = seq_len // 16
    for pcie_quant in ("none", "int8"):
        for cap_c in (2, 4, 8):
            cfg = OasisConfig(
                num_layers=num_layers,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=16,
                max_seq_len=seq_len + 64,
                resident_tokens=resident_tokens,
                sink_blocks=4,
                local_blocks=8,
                transfer_cap_c=cap_c,
                kv_dtype=torch.float16,
                pcie_quant=pcie_quant,
            )
            pool = TieredKVPool(cfg, device=device)
            coord = AsyncPrefetchCoordinator(pool)

            # Fast synthetic prefill directly into pool tensors to avoid 10s random fill overhead
            for l in range(num_layers):
                pool.k_min[l, :, :num_blocks].uniform_(-1.0, 0.0)
                pool.k_max[l, :, :num_blocks].uniform_(0.0, 1.0)
                pool.layer_seq_len[l] = seq_len
                # Bind initial sinks + sparse + local
                for b in range(cfg.sink_blocks):
                    pool._bind_slot_all_heads(l, b, b)
                local_start_blk = num_blocks - cfg.local_blocks
                last_blk = num_blocks - 1
                for b in range(local_start_blk, num_blocks):
                    slot = pool.tail_slot if b == last_blk else pool._local_slot_for(b)
                    pool._bind_slot_all_heads(l, slot, b)
                seed_start = local_start_blk - cfg.sparse_slots
                for idx, b in enumerate(range(seed_start, local_start_blk)):
                    pool._bind_slot_all_heads(l, cfg.sparse_slot_start + idx, b)

            # Pre-generate shifting query vectors per step to trigger realistic misses
            queries = [
                torch.randn(2, num_q_heads, head_dim, dtype=torch.float16, device=device)
                for _ in range(steps + 4)
            ]

            # Warmup 2 steps
            for s in range(1, 3):
                for l in range(num_layers):
                    coord.wait_layer_ready(l)
                    _ = run_layer_gemv_proxy(w_banks, x_2tok, l)
                    _ = sparse_working_set_attention(queries[s], pool, l)
                    coord.submit_lookahead(l, queries[s][1], step=s)
            coord.flush_all()
            torch.cuda.synchronize()

            # Reset stats & time `steps` steady-state decode steps (ZERO CPU sync inside loop!)
            coord.reset_stats()

            t0 = time.perf_counter()
            for s in range(3, 3 + steps):
                for l in range(num_layers):
                    coord.wait_layer_ready(l)
                    _ = run_layer_gemv_proxy(w_banks, x_2tok, l)
                    _ = sparse_working_set_attention(queries[s], pool, l)
                    coord.submit_lookahead(l, queries[s][1], step=s)
            coord.flush_all()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / steps

            coord.sync_stats()
            mb_per_step = coord.stats.total_pcie_bytes / (1024**2) / steps
            speedup_vs_sync = sync_offload_ms / dt_ms
            overhead_ms = dt_ms - compute_only_ms
            label = f"OasisKV ({pcie_quant:4s}, C={cap_c})"
            print(
                f"{label:28s}: {dt_ms:6.2f} ms/step ({1000.0/dt_ms:5.1f} tok/s) | "
                f"vs SyncOffload: {speedup_vs_sync:5.2f}x | "
                f"PCIe: {mb_per_step:5.2f} MB/step | "
                f"attn+prefetch overhead: +{overhead_ms:5.2f} ms"
            )
            del pool, coord
            torch.cuda.empty_cache()

    del w_banks, x_2tok
    torch.cuda.empty_cache()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024**3)
    host_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    pcie_gbps = measure_pcie_h2d_gbps(device)

    print("=== COLAB GPU HARDWARE PROFILE ===")
    print(f"GPU:               {props.name} ({total_vram_gb:.1f} GB VRAM)")
    print(f"Host System RAM:   {host_ram_gb:.1f} GB")
    print(f"Pinned PCIe H2D:   {pcie_gbps:.2f} GB/s")
    print(f"PyTorch / CUDA:    {torch.__version__} / {torch.version.cuda}")

    verify_cuda_needle(device)
    bench_scenario(device, seq_len=32768)
    # Run 64K only if host RAM comfortably holds 8+ GB pinned KV
    if host_ram_gb >= 18.0:
        bench_scenario(device, seq_len=65536)
    else:
        print(f"\nSkipping 64K scenario (host RAM {host_ram_gb:.1f} GB < 18 GB)")


if __name__ == "__main__":
    main()
