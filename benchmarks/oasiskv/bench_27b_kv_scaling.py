"""Qwen3.8-27B Full-Attention KV-Subsystem Scaling Benchmark (16 Full-Attn Layers, Native BF16).

Isolates the exact Full-Attention KV geometry of `Qwen/Qwen3.8-27B`:
  - 64 total layers = 48 Gated DeltaNet (O(1) state) + 16 Full GQA Attention layers
  - Full-Attention geometry: L_full=16, H_q=24, H_kv=4, head_dim=256, native BF16
  - Dense KV per token (all 16 full layers) = 16 * 4 * 2 * 256 * 2 = 65,536 bytes = 64 KB/tok
    -> 32K = 2.00 GB | 64K = 4.00 GB | 128K = 8.00 GB | 256K = 16.00 GB (per request!)

Measures LIVE on GPU (both Dense HBM and OasisKV+ INT8-over-PCIe):
  Part 1: Single-request context scaling (32K, 64K, 128K, 256K) — Dense Attention vs. OasisKV+ INT8
          (both raw Full-Attention subsystem latency and overlapped with simulated fused 3x DeltaNet+MLP blocks).
  Part 2: Multi-request concurrency scaling at 128K (B=1, 2, 4, 8 -> up to 1,048,576 active context tokens!)
          showing exact VRAM, PCIe bandwidth, and decode latency as batch grows.
"""

from __future__ import annotations

import gc
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool


L_FULL = 16
H_Q = 24
H_KV = 4
HEAD_DIM = 256
BLOCK_SIZE = 16


def _bench_dense_full_layers(
    batch_size: int, seq_len: int, dtype: torch.dtype, device: torch.device, iters: int = 30
) -> tuple[float, float] | None:
    """Measure exact 16-layer Full-Attention SDPA decode latency + KV VRAM for Qwen3.8-27B."""
    try:
        torch.cuda.reset_peak_memory_stats(device)
        k = torch.randn((L_FULL, batch_size, H_KV, seq_len, HEAD_DIM), dtype=dtype, device=device)
        v = torch.randn((L_FULL, batch_size, H_KV, seq_len, HEAD_DIM), dtype=dtype, device=device)
        q = torch.randn((L_FULL, batch_size, H_Q, 1, HEAD_DIM), dtype=dtype, device=device)
        # Warmup
        for _ in range(5):
            for l in range(L_FULL):
                _ = F.scaled_dot_product_attention(q[l], k[l], v[l], enable_gqa=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            for l in range(L_FULL):
                _ = F.scaled_dot_product_attention(q[l], k[l], v[l], enable_gqa=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        vram_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        del k, v, q
        return ms, vram_gb
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def _bench_oasis_full_layers(
    batch_size: int,
    seq_len: int,
    w_res: int,
    cap_c: int,
    dtype: torch.dtype,
    device: torch.device,
    simulate_interlayer_ms: float = 0.0,
    iters: int = 30,
) -> tuple[float, float, float, float]:
    """Measure exact 16-layer Qwen3.8-27B OasisKV+ INT8-over-PCIe decode latency, VRAM, and PCIe MB/step."""
    torch.cuda.reset_peak_memory_stats(device)
    cfg = OasisConfig(
        num_layers=L_FULL,
        num_q_heads=H_Q,
        num_kv_heads=H_KV,
        head_dim=HEAD_DIM,
        block_size=BLOCK_SIZE,
        max_seq_len=seq_len + 64,
        resident_tokens=w_res,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=cap_c,
        kv_dtype=dtype,
        pcie_quant="int8",
        batch_size=batch_size,
    )
    pool = TieredKVPool(cfg, device=device)
    coord = AsyncPrefetchCoordinator(pool)

    num_blocks = seq_len // BLOCK_SIZE
    # Populate pinned CPU INT8 pool + Quest k_min/k_max + initial resident GPU slots directly
    for l in range(L_FULL):
        pool.k_min[l, :, :num_blocks].uniform_(-1.0, 0.2)
        pool.k_max[l, :, :num_blocks].uniform_(0.2, 1.5)
        pool.gpu_k[l].normal_(0.0, 0.5)
        pool.gpu_v[l].normal_(0.0, 0.5)
        for r in range(batch_size):
            pool.req_layer_seq_len[r][l] = seq_len
            hs = pool._req_head_slice(r)
            # Bind sink + sparse + local initial blocks
            W = cfg.resident_blocks
            for s in range(cfg.sink_blocks):
                pool.gpu_to_cpu[l, hs, s] = s
                pool.cpu_to_gpu[l, hs, s] = s
            for idx, s in enumerate(range(cfg.sparse_slot_start, cfg.sparse_slot_end)):
                blk = cfg.sink_blocks + idx
                pool.gpu_to_cpu[l, hs, s] = blk
                pool.cpu_to_gpu[l, hs, blk] = s
            local_start = num_blocks - cfg.local_blocks
            for idx, s in enumerate(range(cfg.local_slot_start, W)):
                blk = local_start + idx
                pool.gpu_to_cpu[l, hs, s] = blk
                pool.cpu_to_gpu[l, hs, blk] = s

    # Pre-allocated rotating queries that force worst-case full `C` cold misses per head per step
    q_steps = [
        torch.randn((L_FULL, batch_size, H_Q, 1, HEAD_DIM), dtype=dtype, device=device)
        for _ in range(4)
    ]
    # Simulated fused 3x (Gated DeltaNet + MLP) GEMM work between full-attention layers if requested
    sim_a = torch.randn((512, 2048), dtype=dtype, device=device) if simulate_interlayer_ms > 0 else None
    sim_b = torch.randn((2048, 2048), dtype=dtype, device=device) if simulate_interlayer_ms > 0 else None
    sim_reps = 0
    if simulate_interlayer_ms > 0 and sim_a is not None and sim_b is not None:
        torch.cuda.synchronize()
        t_cal = time.perf_counter()
        for _ in range(50):
            _ = sim_a @ sim_b
        torch.cuda.synchronize()
        one_ms = (time.perf_counter() - t_cal) * 1000.0 / 50.0
        sim_reps = max(1, int(round(simulate_interlayer_ms / max(one_ms, 1e-4))))

    W_tok = cfg.resident_blocks * BLOCK_SIZE
    elig = torch.zeros((batch_size, cfg.max_blocks), dtype=torch.bool, device=device)
    elig[:, cfg.sink_blocks : num_blocks - cfg.local_blocks] = True
    step_buf = torch.zeros((1,), dtype=torch.int64, device=device)

    def _run_step(step_i: int) -> None:
        qs = q_steps[step_i & 3]
        step_buf.fill_(step_i + 1)
        for l in range(L_FULL):
            k_res = pool.gpu_k[l].view(batch_size, H_KV, W_tok, HEAD_DIM)
            v_res = pool.gpu_v[l].view(batch_size, H_KV, W_tok, HEAD_DIM)
            _ = F.scaled_dot_product_attention(qs[l], k_res, v_res, enable_gqa=True)
            q_look = qs[l].squeeze(2).contiguous() if batch_size > 1 else qs[l][0, :, 0, :].contiguous()
            coord.submit_lookahead_graph_safe(l, q_look, step_buf, elig)
            if sim_reps > 0 and sim_a is not None and sim_b is not None:
                for _ in range(sim_reps):
                    _ = sim_a @ sim_b
        coord.join_bg_stream_graph_safe()

    # Warmup
    for i in range(4):
        _run_step(i)
    torch.cuda.synchronize()
    coord.reset_stats()

    t0 = time.perf_counter()
    for i in range(iters):
        _run_step(i + 4)
    coord.sync_stats()
    t1 = time.perf_counter()

    total_ms = (t1 - t0) * 1000.0 / iters
    # Subtract pure simulated GEMM time to measure net exposed OasisKV attention+prefetch time
    sim_total_ms = 0.0
    if sim_reps > 0 and sim_a is not None and sim_b is not None:
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        for _ in range(iters):
            for _ in range(L_FULL * sim_reps):
                _ = sim_a @ sim_b
        torch.cuda.synchronize()
        sim_total_ms = (time.perf_counter() - ts0) * 1000.0 / iters

    exposed_ms = max(0.0, total_ms - sim_total_ms)
    kv_gpu_mb = (pool.gpu_k.numel() + pool.gpu_v.numel()) * pool.gpu_k.element_size() / 1024**2
    idx_gpu_mb = (pool.k_min.numel() + pool.k_max.numel()) * pool.k_min.element_size() / 1024**2
    vram_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    pcie_mb = coord.stats.total_pcie_bytes / 1024**2 / iters

    del pool, coord, q_steps, sim_a, sim_b, elig, step_buf
    gc.collect()
    torch.cuda.empty_cache()
    return exposed_ms, vram_gb, pcie_mb, (kv_gpu_mb + idx_gpu_mb) / 1024.0


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    dtype = torch.bfloat16 if props.major >= 8 else torch.float16

    print(f"=== QWEN3.8-27B 16-LAYER FULL-ATTENTION KV SCALING on {props.name} ({props.total_memory/1024**3:.1f} GB) ===")
    print(f"Geometry: L_full={L_FULL}, H_q={H_Q}, H_kv={H_KV}, D={HEAD_DIM}, dtype={dtype} (64 KB Dense KV/tok)")

    print("\n--- PART 1: Single-Request Context Scaling (B=1, 32K -> 256K) ---")
    print(f"{'Context':>8s} | {'Dense KV':>8s} | {'Dense Attn':>11s} | {'OasisKV W=2048 (raw)':>20s} | {'OasisKV (overlapped)':>20s} | {'Oasis VRAM':>10s} | {'PCIe/step':>10s}")
    print("-" * 106)
    for ctx in (32768, 65536, 131072, 262144):
        dense_kv_gb = L_FULL * H_KV * 2 * ctx * HEAD_DIM * 2 / 1024**3
        d_res = _bench_dense_full_layers(1, ctx, dtype, device)
        d_str = f"{d_res[0]:7.2f} ms" if d_res is not None else "   OOM    "
        o_raw_ms, o_vram, o_pcie, o_struct_gb = _bench_oasis_full_layers(1, ctx, 2048, 8, dtype, device, simulate_interlayer_ms=0.0)
        o_ovl_ms, _, _, _ = _bench_oasis_full_layers(1, ctx, 2048, 8, dtype, device, simulate_interlayer_ms=1.0)
        spd_raw = f"({d_res[0]/o_raw_ms:4.1f}x)" if d_res is not None else "(Fits)"
        spd_ovl = f"({d_res[0]/o_ovl_ms:4.1f}x)" if (d_res is not None and o_ovl_ms > 0.05) else "(Fits)"
        print(
            f"{ctx//1024:6d}K  | {dense_kv_gb:6.2f}GB | {d_str:>11s} | "
            f"{o_raw_ms:6.2f} ms {spd_raw:>10s} | {o_ovl_ms:6.2f} ms {spd_ovl:>10s} | "
            f"{o_struct_gb:7.2f} GB | {o_pcie:7.2f} MB"
        )

    print("\n--- PART 2: Concurrent Batch Scaling @ 128K Context (B=1 -> 8, up to 1,048,576 active tokens!) ---")
    print(f"{'Batch':>8s} | {'Total Ctx':>9s} | {'Dense KV':>8s} | {'Dense Attn':>11s} | {'OasisKV (overlapped)':>20s} | {'Oasis VRAM':>10s} | {'PCIe/step':>10s}")
    print("-" * 98)
    for bsz in (1, 2, 4, 8):
        ctx = 131072
        tot_ctx = bsz * ctx
        dense_kv_gb = bsz * L_FULL * H_KV * 2 * ctx * HEAD_DIM * 2 / 1024**3
        d_res = _bench_dense_full_layers(bsz, ctx, dtype, device)
        d_str = f"{d_res[0]:7.2f} ms" if d_res is not None else "   OOM    "
        o_ovl_ms, o_vram, o_pcie, o_struct_gb = _bench_oasis_full_layers(bsz, ctx, 2048, 4, dtype, device, simulate_interlayer_ms=1.5)
        spd_ovl = f"({d_res[0]/o_ovl_ms:4.1f}x)" if (d_res is not None and o_ovl_ms > 0.05) else "(Fits)"
        print(
            f"B={bsz:<6d} | {tot_ctx//1024:7d}K  | {dense_kv_gb:6.2f}GB | {d_str:>11s} | "
            f"{o_ovl_ms:6.2f} ms {spd_ovl:>10s} | {o_struct_gb:7.2f} GB | {o_pcie:7.2f} MB"
        )


if __name__ == "__main__":
    main()
