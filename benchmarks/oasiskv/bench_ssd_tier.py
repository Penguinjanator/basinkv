"""Live Local NVMe Benchmark for OasisKV 3-Tier Offload (`HBM L1 -> DRAM L2 -> 4 KB NVMe L3`).

Measures on a REAL local NVMe/ext4/btrfs filesystem (refusing tmpfs/ramfs):
  (a) Sequential prefill write throughput (MB/s for 1 GiB = 262,144 x 4 KB blocks).
  (b) Random 4 KB (`Qwen3-8B`: C=4 -> 1,152 and C=8 -> 2,304 reads/step) and
      random 8 KB (`Qwen3.8-27B`: C=4 -> 256 and C=8 -> 512 reads/step) batched async
      read latency (p50, p95, p99 ms/step, effective IOPS, MB/s) with OS page cache
      bypassed (`O_DIRECT`, or `posix_fadvise(POSIX_FADV_DONTNEED)` fallback).
  (c) End-to-end 3-tier (`HBM L1 -> DRAM L2 -> NVMe L3`) decode-step fetch latency
      across 0%, 50%, 80%, and 95% DRAM L2 hit rates.

Always cleans up temporary benchmark files in `finally:`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

# Allow running directly from a worktree without editable install pointing elsewhere
_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

import numpy as np
import torch

from oasiskv.config import OasisConfig
from oasiskv.pool import TieredKVPool
from oasiskv.ssd_tier import (
    NVMeBlockStore,
    PackMode,
    ThreeTierKVManager,
    aligned_block_bytes,
)


def detect_filesystem(target_dir: Path) -> tuple[str, str, str]:
    """Return `(filesystem_dev, fstype, mountpoint)` for `target_dir` via `df -T`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    out = subprocess.check_output(["df", "-T", str(target_dir)], text=True).strip().splitlines()
    if len(out) < 2:
        raise RuntimeError(f"Unexpected `df -T` output: {out!r}")
    parts = out[-1].split()
    dev, fstype, mount = parts[0], parts[1], parts[-1]
    return dev, fstype, mount


def assert_real_block_storage(target_dir: Path) -> tuple[str, str, str]:
    dev, fstype, mount = detect_filesystem(target_dir)
    if fstype in ("tmpfs", "ramfs", "devtmpfs"):
        raise RuntimeError(
            f"Refusing to run NVMe benchmark on RAM filesystem ({fstype} at {mount}). "
            f"Pass --dir on a real NVMe/ext4/btrfs/xfs filesystem."
        )
    return dev, fstype, mount


def bench_sequential_prefill(
    bench_dir: Path,
    *,
    total_mib: int = 1024,
    num_workers: int = 16,
) -> dict[str, float | int | bool]:
    """(a) Measure sequential prefill write throughput for `total_mib` MiB of 4 KB blocks."""
    block_bytes = 4096
    total_blocks = (total_mib * 1024 * 1024) // block_bytes
    chunk_blocks = 8192  # 32 MiB per async batch (coalesced into 4 MiB aligned pwrites)
    file_path = bench_dir / f"bench_seq_write_{os.getpid()}.bin"

    # Pre-fill one deterministic 32 MiB chunk in RAM so RNG time is excluded from SSD throughput
    rng = np.random.default_rng(1)
    chunk_data = rng.integers(0, 256, size=(chunk_blocks, block_bytes), dtype=np.uint8)

    try:
        with NVMeBlockStore(
            file_path,
            block_bytes=block_bytes,
            capacity_blocks=total_blocks,
            num_workers=num_workers,
            use_o_direct=True,
            preallocate=True,
        ) as store:
            t0 = time.perf_counter()
            written_bytes = 0
            for start in range(0, total_blocks, chunk_blocks):
                cnt = min(chunk_blocks, total_blocks - start)
                slots = np.arange(start, start + cnt, dtype=np.int64)
                payload = chunk_data if cnt == chunk_blocks else chunk_data[:cnt]
                written_bytes += store.write_blocks_async(slots, payload).result()
            store.sync()
            dt = time.perf_counter() - t0
            mb_s = (written_bytes / (1024.0 * 1024.0)) / dt
            return {
                "total_mib": total_mib,
                "total_blocks": total_blocks,
                "elapsed_s": dt,
                "throughput_mb_s": mb_s,
                "o_direct_active": store.o_direct_active,
            }
    finally:
        if file_path.exists():
            file_path.unlink()


def bench_random_batched_reads(
    bench_dir: Path,
    *,
    file_mib: int = 1024,
    block_bytes: int,
    batch_sizes: list[tuple[str, int]],
    steps: int = 60,
    warmup_steps: int = 10,
    num_workers: int = 32,
) -> tuple[bool, list[dict[str, float | int | str]]]:
    """(b) Measure random batched async read latency (p50/p95/p99), IOPS, and MB/s."""
    total_blocks = (file_mib * 1024 * 1024) // block_bytes
    file_path = bench_dir / f"bench_rand_{block_bytes}b_{os.getpid()}.bin"
    rng = np.random.default_rng(42 + block_bytes)

    # Populate real data across the entire file so NVMe reads real flash blocks, not sparse holes!
    chunk_blocks = max(1, (32 * 1024 * 1024) // block_bytes)
    chunk_data = rng.integers(1, 255, size=(chunk_blocks, block_bytes), dtype=np.uint8)

    results: list[dict[str, float | int | str]] = []
    try:
        with NVMeBlockStore(
            file_path,
            block_bytes=block_bytes,
            capacity_blocks=total_blocks,
            num_workers=num_workers,
            use_o_direct=True,
            preallocate=True,
        ) as store:
            o_direct = store.o_direct_active
            for start in range(0, total_blocks, chunk_blocks):
                cnt = min(chunk_blocks, total_blocks - start)
                slots = np.arange(start, start + cnt, dtype=np.int64)
                store.write_blocks_async(slots, chunk_data if cnt == chunk_blocks else chunk_data[:cnt]).result()
            store.sync()
            if not o_direct:
                store.drop_page_cache()

            for label, reads_per_step in batch_sizes:
                # Pre-generate random non-sequential block indices per step
                step_indices = [
                    rng.integers(0, total_blocks, size=reads_per_step, dtype=np.int64)
                    for _ in range(warmup_steps + steps)
                ]
                out_buf = np.empty((reads_per_step, block_bytes), dtype=np.uint8)

                for i in range(warmup_steps):
                    store.read_blocks_async(step_indices[i], out=out_buf).result()

                latencies_ms: list[float] = []
                for i in range(warmup_steps, warmup_steps + steps):
                    if not o_direct:
                        store.drop_page_cache()
                    t0 = time.perf_counter()
                    store.read_blocks_async(step_indices[i], out=out_buf).result()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                p50 = float(np.percentile(latencies_ms, 50))
                p95 = float(np.percentile(latencies_ms, 95))
                p99 = float(np.percentile(latencies_ms, 99))
                mean_ms = float(np.mean(latencies_ms))
                iops = reads_per_step / (mean_ms / 1000.0)
                mb_s = (reads_per_step * block_bytes / (1024.0 * 1024.0)) / (mean_ms / 1000.0)
                results.append(
                    {
                        "label": label,
                        "block_bytes": block_bytes,
                        "reads_per_step": reads_per_step,
                        "mean_ms": mean_ms,
                        "p50_ms": p50,
                        "p95_ms": p95,
                        "p99_ms": p99,
                        "iops": iops,
                        "mb_s": mb_s,
                    }
                )
        return o_direct, results
    finally:
        if file_path.exists():
            file_path.unlink()


def bench_three_tier_hit_rates(
    bench_dir: Path,
    *,
    pack_mode: PackMode = "split_scales",
    hit_rates: list[float] = [0.0, 0.50, 0.80, 0.95],
    steps: int = 30,
    num_workers: int = 32,
) -> tuple[bool, list[dict[str, float | int | str]]]:
    """(c) End-to-end 3-tier (`HBM L1 -> DRAM L2 -> NVMe L3`) latency at 0/50/80/95% L2 hit rates.

    Uses Qwen3.8-27B full-attention per-step transfer scale:
      16 layers x 4 KV heads x C=4 = 256 blocks/step (8 KB/block in zero-spill mode = 2.0 MiB/step).
    """
    cfg = OasisConfig(
        num_layers=16,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=256,
        block_size=16,
        max_seq_len=16384,  # 1,024 blocks per (layer, head) -> 65,536 blocks = 512 MiB on NVMe
        resident_tokens=2048,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=4,
        kv_dtype=torch.bfloat16,
        pcie_quant="int8",
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # Avoid PyTorch OpenMP spin-wait contention with NVMe async I/O worker threads on CPU-only hosts
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    block_bytes = aligned_block_bytes(cfg.block_size, cfg.head_dim, mode=pack_mode)
    # 16 layers x 4 heads x 512 blocks = 32,768 blocks = 256 MiB working dataset on NVMe
    blocks_per_head = 512
    total_blocks = cfg.num_layers * cfg.num_kv_heads * blocks_per_head
    reads_per_step = cfg.num_layers * cfg.num_kv_heads * cfg.transfer_cap_c  # 256 blocks/step
    # L2 capacity holds 1,024 blocks (4x one decode step) so hot set stays resident while cold set spills to L3
    l2_cap = 1024

    file_path = bench_dir / f"bench_3tier_{os.getpid()}.bin"
    rng = np.random.default_rng(2026)

    # Reusable random quantized block template to populate fast
    k_tmpl = torch.randint(-127, 128, (cfg.block_size, cfg.head_dim), dtype=torch.int8)
    v_tmpl = torch.randint(-127, 128, (cfg.block_size, cfg.head_dim), dtype=torch.int8)
    ks_tmpl = torch.full((cfg.block_size, 1), 0.05, dtype=torch.float32)
    vs_tmpl = torch.full((cfg.block_size, 1), 0.05, dtype=torch.float32)

    pool = TieredKVPool(cfg, device=device)
    rows: list[dict[str, float | int | str]] = []

    try:
        with NVMeBlockStore(
            file_path,
            block_bytes=block_bytes,
            capacity_blocks=total_blocks + 1024,
            num_workers=num_workers,
            use_o_direct=True,
            preallocate=True,
        ) as store:
            o_direct = store.o_direct_active
            mgr = ThreeTierKVManager(
                pool,
                store,
                l2_capacity_blocks=l2_cap,
                pack_mode=pack_mode,
                strict_l2_isolation=False,  # realistic steady-state staging
            )

            # Bulk-populate L3 NVMe file directly + register all blocks in manager's L3 table
            # (keeps setup under ~0.5s while writing real non-zero aligned blocks to NVMe!)
            packed_one = np.empty(block_bytes, dtype=np.uint8)
            from oasiskv.ssd_tier import pack_kv_block_aligned

            packed_one[:] = pack_kv_block_aligned(k_tmpl, v_tmpl, ks_tmpl, vs_tmpl, mode=pack_mode)
            chunk = 2048
            chunk_buf = np.broadcast_to(packed_one, (chunk, block_bytes)).copy()
            for s0 in range(0, total_blocks, chunk):
                cnt = min(chunk, total_blocks - s0)
                store.write_blocks_async(np.arange(s0, s0 + cnt, dtype=np.int64), chunk_buf[:cnt]).result()
            store.sync()
            if not o_direct:
                store.drop_page_cache()

            ks_np = ks_tmpl.numpy().copy()
            vs_np = vs_tmpl.numpy().copy()
            slot_idx = 0
            all_keys: list[tuple[int, int, int]] = []
            for l in range(cfg.num_layers):
                for h in range(cfg.num_kv_heads):
                    for b in range(blocks_per_head):
                        key = (l, h, b)
                        all_keys.append(key)
                        mgr._l3_slot_map[key] = slot_idx
                        if pack_mode == "split_scales":
                            mgr._split_scales[key] = (ks_np, vs_np)
                        slot_idx += 1
            mgr._next_l3_slot = slot_idx

            # Pre-allocate per-layer gather index tensors for L2 -> L1 gather
            dst_slots = torch.arange(
                cfg.sparse_slot_start,
                cfg.sparse_slot_start + cfg.transfer_cap_c,
                dtype=torch.int64,
                device=device,
            ).unsqueeze(0).expand(cfg.num_kv_heads, cfg.transfer_cap_c).contiguous()
            admit_valid = torch.ones((cfg.num_kv_heads, cfg.transfer_cap_c), dtype=torch.bool, device=device)

            # Partition per-(layer, head) blocks: [0..7] = hot pool (can stay in L2), [8..511] = cold pool
            hot_per_lh = 4  # 16 * 4 * 4 = 256 hot blocks << l2_cap (1024), so hot set always fits in L2!
            cold_start = 8

            for target_hr in hit_rates:
                # Reset L2 cleanly: warm only the hot set in L2
                mgr.flush_all_l2_to_l3(evict_from_l2=True)
                hot_keys = [
                    (l, h, b)
                    for l in range(cfg.num_layers)
                    for h in range(cfg.num_kv_heads)
                    for b in range(hot_per_lh)
                ]
                mgr.ensure_blocks_in_l2_async(hot_keys, publish_to_pool=True).result()
                mgr.reset_stats()

                n_hits_target = int(round(target_hr * reads_per_step))
                n_misses_target = reads_per_step - n_hits_target

                # Advance cold cursor each step so cold blocks are GUARANTEED not in L2 (exact hit rate!)
                cold_cursor = cold_start
                step_lat_ms: list[float] = []
                stage_lat_ms: list[float] = []

                for step_i in range(steps):
                    # Build exact 256-block per-step request (16 layers x 4 heads x 4 blocks):
                    # first `n_hits_target` slots hit L2 hot_keys, remaining `n_misses_target` miss to cold L3 blocks
                    # for the exact same (layer, head) so per_layer_src matches 1-to-1 with zero collisions.
                    per_layer_src = torch.zeros(
                        (cfg.num_layers, cfg.num_kv_heads, cfg.transfer_cap_c), dtype=torch.int64
                    )
                    step_keys: list[tuple[int, int, int]] = []
                    slot_counter = 0
                    for l_idx in range(cfg.num_layers):
                        for h_idx in range(cfg.num_kv_heads):
                            for c_idx in range(cfg.transfer_cap_c):
                                if slot_counter < n_hits_target:
                                    b_idx = c_idx  # hot_keys are blocks [0..3] for each (l, h)
                                else:
                                    # Pick a cold block for this exact (l_idx, h_idx) guaranteed not in L2
                                    b_idx = cold_cursor + c_idx
                                    if b_idx >= blocks_per_head:
                                        b_idx = cold_start + ((b_idx - cold_start) % (blocks_per_head - cold_start))
                                    tries = 0
                                    while mgr.is_in_l2((l_idx, h_idx, b_idx)) and tries < 64:
                                        b_idx = int(rng.integers(cold_start, blocks_per_head))
                                        tries += 1
                                key = (l_idx, h_idx, b_idx)
                                step_keys.append(key)
                                per_layer_src[l_idx, h_idx, c_idx] = b_idx
                                slot_counter += 1

                    cold_cursor += cfg.transfer_cap_c
                    if cold_cursor + cfg.transfer_cap_c >= blocks_per_head:
                        cold_cursor = cold_start

                    per_layer_src_dev = per_layer_src.to(device)

                    if not o_direct:
                        store.drop_page_cache()

                    t0 = time.perf_counter()
                    # Stage all 256 blocks (L3 NVMe misses -> L2 DRAM -> pool.cpu_*) in one async batch
                    mgr.ensure_blocks_in_l2_async(step_keys, publish_to_pool=True).result()
                    t_stage = time.perf_counter()
                    # Gather staged blocks L2 -> L1 (HBM/CPU working set) across all 16 layers
                    for l_idx in range(cfg.num_layers):
                        pool.fetch_blocks_uva(l_idx, per_layer_src_dev[l_idx], dst_slots, admit_valid)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    t_end = time.perf_counter()
                    stage_lat_ms.append((t_stage - t0) * 1000.0)
                    step_lat_ms.append((t_end - t0) * 1000.0)

                    # Re-touch hot_keys so LRU never evicts the hot pool across steps
                    mgr.ensure_blocks_in_l2_async(hot_keys, publish_to_pool=False).result()
                    # Exclude warm-keep touch from hit-rate accounting
                    mgr.stats.l2_hits -= len(hot_keys)
                    mgr.stats.fetch_latencies_ms.pop()

                rows.append(
                    {
                        "target_hit_rate": target_hr,
                        "measured_hit_rate": mgr.stats.l2_hit_rate,
                        "l2_hits": mgr.stats.l2_hits,
                        "l3_misses": mgr.stats.l3_misses,
                        "l3_bytes_read_mb": mgr.stats.l3_bytes_read / (1024.0 * 1024.0),
                        "stage_p50_ms": float(np.percentile(stage_lat_ms, 50)),
                        "stage_p99_ms": float(np.percentile(stage_lat_ms, 99)),
                        "p50_ms": float(np.percentile(step_lat_ms, 50)),
                        "p95_ms": float(np.percentile(step_lat_ms, 95)),
                        "p99_ms": float(np.percentile(step_lat_ms, 99)),
                        "mean_ms": float(np.mean(step_lat_ms)),
                        "device": device,
                    }
                )
        return o_direct, rows
    finally:
        if file_path.exists():
            file_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live local NVMe 3-tier OasisKV benchmark")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path.home() / ".cache" / "oasiskv_ssd_bench",
        help="Directory on a real NVMe/ext4/btrfs filesystem (must NOT be tmpfs)",
    )
    parser.add_argument("--seq-mib", type=int, default=1024, help="Sequential prefill size in MiB (default 1024 = 1 GiB)")
    parser.add_argument("--rand-mib", type=int, default=1024, help="Random read test file size in MiB (default 1024)")
    parser.add_argument("--steps", type=int, default=60, help="Measured decode steps per random-read config")
    parser.add_argument("--workers", type=int, default=32, help="NVMe async worker thread count")
    parser.add_argument(
        "--pack-mode",
        choices=["padded", "compact_int7", "split_scales"],
        default="split_scales",
        help="Aligned block layout mode for 3-tier benchmark (default: split_scales = exact 8 KB for 27B)",
    )
    args = parser.parse_args()

    dev, fstype, mount = assert_real_block_storage(args.dir)
    print("=" * 88)
    print("OasisKV Live Local NVMe 3-Tier Offload Benchmark")
    print("=" * 88)
    print(f"Benchmark dir : {args.dir}")
    print(f"Storage mount : dev={dev}  fstype={fstype}  mount={mount}")
    print(f"Workers / CPU : workers={args.workers}  cpu_count={os.cpu_count()}  cuda={torch.cuda.is_available()}")
    print()

    # (a) Sequential prefill write throughput
    print(f"[a] Sequential Prefill Write ({args.seq_mib} MiB / {(args.seq_mib * 256):,} x 4 KB blocks)")
    seq = bench_sequential_prefill(args.dir, total_mib=args.seq_mib, num_workers=min(16, args.workers))
    print(
        f"    O_DIRECT={seq['o_direct_active']} | "
        f"Elapsed={seq['elapsed_s']:.3f} s | "
        f"Throughput={seq['throughput_mb_s']:.1f} MB/s ({seq['throughput_mb_s'] / 1024.0:.2f} GB/s)"
    )
    print()

    # (b) Random 4 KB (Qwen3-8B) & 8 KB (Qwen3.8-27B) batched async reads
    print(f"[b] Random Batched Async NVMe Reads ({args.rand_mib} MiB file, {args.steps} measured steps/config)")
    od_4k, res_4k = bench_random_batched_reads(
        args.dir,
        file_mib=args.rand_mib,
        block_bytes=4096,
        batch_sizes=[
            ("Qwen3-8B   4KB C=4", 1152),
            ("Qwen3-8B   4KB C=8", 2304),
        ],
        steps=args.steps,
        num_workers=args.workers,
    )
    od_8k, res_8k = bench_random_batched_reads(
        args.dir,
        file_mib=args.rand_mib,
        block_bytes=8192,
        batch_sizes=[
            ("Qwen3.8-27B 8KB C=4", 256),
            ("Qwen3.8-27B 8KB C=8", 512),
        ],
        steps=args.steps,
        num_workers=args.workers,
    )
    print(f"    O_DIRECT active: 4KB={od_4k}, 8KB={od_8k}")
    print(f"    {'Workload':<22} {'Reads':>6} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'IOPS':>10} {'MB/s':>9}")
    print(f"    {'-'*22} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*9}")
    for r in res_4k + res_8k:
        print(
            f"    {r['label']:<22} {r['reads_per_step']:>6d} "
            f"{r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} {r['p99_ms']:>8.2f} "
            f"{r['iops']:>10,.0f} {r['mb_s']:>9.1f}"
        )
    print()

    # (c) End-to-end 3-tier (HBM/CPU L1 -> DRAM L2 -> NVMe L3) across L2 hit rates
    print(
        f"[c] End-to-End 3-Tier Fetch Latency (Qwen3.8-27B: 16L x 4H x C=4 = 256 x 8 KB blocks/step, "
        f"mode={args.pack_mode})"
    )
    od_3t, res_3t = bench_three_tier_hit_rates(
        args.dir,
        pack_mode=args.pack_mode,
        hit_rates=[0.0, 0.50, 0.80, 0.95],
        steps=30,
        num_workers=args.workers,
    )
    print(f"    O_DIRECT active: {od_3t} | L1 device: {res_3t[0]['device']}")
    print(
        f"    {'Target L2 Hit':>14} {'Actual Hit':>11} {'L3 Misses':>10} "
        f"{'L3->L2 p50':>11} {'L3->L2 p99':>11} {'E2E p50':>9} {'E2E p95':>9} {'E2E p99':>9} {'L3 Read MB':>11}"
    )
    print(
        f"    {'-'*14} {'-'*11} {'-'*10} "
        f"{'-'*11} {'-'*11} {'-'*9} {'-'*9} {'-'*9} {'-'*11}"
    )
    for r in res_3t:
        print(
            f"    {r['target_hit_rate']*100:>13.0f}% {r['measured_hit_rate']*100:>10.1f}% "
            f"{r['l3_misses']:>10d} {r['stage_p50_ms']:>10.2f}ms {r['stage_p99_ms']:>10.2f}ms "
            f"{r['p50_ms']:>8.2f}ms {r['p95_ms']:>8.2f}ms {r['p99_ms']:>8.2f}ms "
            f"{r['l3_bytes_read_mb']:>10.1f}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
