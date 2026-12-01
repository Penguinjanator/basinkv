"""Unit tests for OasisKV 3-tier NVMe SSD offload prototype (`src/oasiskv/ssd_tier.py`)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from oasiskv.config import OasisConfig
from oasiskv.pipeline import AsyncPrefetchCoordinator, sparse_working_set_attention
from oasiskv.pool import TieredKVPool, _dequantize_int8_per_token, _quantize_int8_per_token
from oasiskv.ssd_tier import (
    SECTOR_BYTES,
    AlignedBuffer,
    NVMeBlockStore,
    PackMode,
    ThreeTierKVManager,
    aligned_block_bytes,
    pack_kv_block_aligned,
    unpack_kv_block_aligned,
)


# ---------------------------------------------------------------------------
# 1. Exact 4096-byte Sector Alignment & Pack/Unpack Fidelity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("B", "D", "mode", "expected_bytes"),
    [
        # Qwen3-8B geometry (B=16, D=128)
        (16, 128, "padded", 8192),
        (16, 128, "compact_int7", 4096),  # EXACT 4,096 B, zero sector spill!
        (16, 128, "split_scales", 4096),  # EXACT 4,096 B, zero sector spill!
        # Qwen3.8-27B geometry (B=16, D=256)
        (16, 256, "padded", 12288),
        (16, 256, "compact_int7", 8192),  # EXACT 8,192 B, zero sector spill!
        (16, 256, "split_scales", 8192),  # EXACT 8,192 B, zero sector spill!
        # Small & non-power-of-two test geometries
        (8, 32, "padded", 4096),
        (8, 32, "compact_int7", 4096),
        (8, 32, "split_scales", 4096),
        (15, 128, "padded", 4096),
        (17, 130, "compact_int7", 4096),
    ],
)
def test_aligned_block_bytes_exact_multiples(B: int, D: int, mode: PackMode, expected_bytes: int):
    sz = aligned_block_bytes(B, D, mode=mode)
    assert sz == expected_bytes
    assert sz % SECTOR_BYTES == 0


@pytest.mark.parametrize("mode", ["padded", "compact_int7", "split_scales"])
@pytest.mark.parametrize(("B", "D"), [(16, 128), (16, 256), (7, 35)])
def test_pack_unpack_roundtrip_fidelity(mode: PackMode, B: int, D: int):
    torch.manual_seed(42)
    k_fp = torch.randn(B, D, dtype=torch.float32) * 3.0
    v_fp = torch.randn(B, D, dtype=torch.float32) * 3.0
    k_q, k_s = _quantize_int8_per_token(k_fp)
    v_q, v_s = _quantize_int8_per_token(v_fp)

    packed = pack_kv_block_aligned(k_q, v_q, k_s, v_s, mode=mode)
    assert packed.dtype == np.uint8
    assert packed.ndim == 1
    assert packed.size == aligned_block_bytes(B, D, mode=mode)
    assert packed.size % SECTOR_BYTES == 0

    k_out, v_out, ks_out, vs_out = unpack_kv_block_aligned(
        packed,
        B,
        D,
        mode=mode,
        k_scale_f32=k_s if mode == "split_scales" else None,
        v_scale_f32=v_s if mode == "split_scales" else None,
        as_torch=True,
    )
    assert k_out.shape == (B, D) and k_out.dtype == torch.int8
    assert v_out.shape == (B, D) and v_out.dtype == torch.int8
    assert ks_out.shape == (B, 1) and ks_out.dtype == torch.float32
    assert vs_out.shape == (B, 1) and vs_out.dtype == torch.float32

    if mode in ("padded", "split_scales"):
        assert torch.equal(k_out, k_q)
        assert torch.equal(v_out, v_q)
        assert torch.equal(ks_out, k_s)
        assert torch.equal(vs_out, v_s)
    else:
        # compact_int7: high cosine parity with original FP32 tensor
        k_rec = _dequantize_int8_per_token(k_out, ks_out, torch.float32)
        v_rec = _dequantize_int8_per_token(v_out, vs_out, torch.float32)
        cos_k = F.cosine_similarity(k_rec.flatten(), k_fp.flatten(), dim=0).item()
        cos_v = F.cosine_similarity(v_rec.flatten(), v_fp.flatten(), dim=0).item()
        assert cos_k > 0.999, f"compact_int7 K cosine too low: {cos_k}"
        assert cos_v > 0.999, f"compact_int7 V cosine too low: {cos_v}"


@pytest.mark.parametrize("mode", ["padded", "compact_int7", "split_scales"])
def test_pack_unpack_bf16_large_outliers_and_near_zero(mode: PackMode):
    """BF16 values > 8.32e6 (which overflow FP16 scales) and near-zero 1e-7 tokens must round-trip cleanly."""
    B, D = 16, 128
    k_bf16 = torch.randn(B, D, dtype=torch.bfloat16)
    v_bf16 = torch.randn(B, D, dtype=torch.bfloat16)

    # Token 0: huge BF16 outlier > 8.32e6 alongside exact zeros
    k_bf16[0, :] = 0.0
    k_bf16[0, 0] = torch.tensor(8_388_608.0, dtype=torch.bfloat16)
    v_bf16[0, :] = 0.0
    v_bf16[0, 0] = torch.tensor(-16_777_216.0, dtype=torch.bfloat16)

    # Token 1: exact zero
    k_bf16[1, :] = 0.0
    v_bf16[1, :] = 0.0

    # Token 2: near-zero 1e-7
    k_bf16[2, :] = torch.tensor(1e-7, dtype=torch.bfloat16)
    v_bf16[2, :] = torch.tensor(-1e-7, dtype=torch.bfloat16)

    k_q, k_s = _quantize_int8_per_token(k_bf16)
    v_q, v_s = _quantize_int8_per_token(v_bf16)

    packed = pack_kv_block_aligned(k_q, v_q, k_s, v_s, mode=mode)
    k_out, v_out, ks_out, vs_out = unpack_kv_block_aligned(
        packed,
        B,
        D,
        mode=mode,
        k_scale_f32=k_s if mode == "split_scales" else None,
        v_scale_f32=v_s if mode == "split_scales" else None,
        as_torch=True,
    )

    assert torch.isfinite(ks_out).all() and (ks_out > 0).all()
    assert torch.isfinite(vs_out).all() and (vs_out > 0).all()

    k_rec = _dequantize_int8_per_token(k_out, ks_out, torch.bfloat16)
    v_rec = _dequantize_int8_per_token(v_out, vs_out, torch.bfloat16)
    assert torch.isfinite(k_rec).all() and torch.isfinite(v_rec).all()

    assert abs(float(k_rec[0, 0].item()) - 8_388_608.0) / 8_388_608.0 < 0.02
    assert abs(float(v_rec[0, 0].item()) + 16_777_216.0) / 16_777_216.0 < 0.02
    assert float(k_rec[0, 1].item()) == 0.0
    assert torch.all(k_rec[1] == 0.0) and torch.all(v_rec[1] == 0.0)


def test_aligned_buffer_alignment():
    with AlignedBuffer(4096) as b1, AlignedBuffer(12288) as b2:
        assert b1.ptr % SECTOR_BYTES == 0
        assert b2.ptr % SECTOR_BYTES == 0
        b1.array[:4] = np.array([1, 2, 3, 4], dtype=np.uint8)
        assert b1.as_memoryview()[:4].tobytes() == b"\x01\x02\x03\x04"


# ---------------------------------------------------------------------------
# 2. NVMeBlockStore Tests: Batched Concurrent I/O + O_DIRECT Fallback
# ---------------------------------------------------------------------------


def test_nvme_block_store_concurrent_batched_io_and_fallback(tmp_path: Path):
    """Test both forced buffered fallback and auto O_DIRECT detection (tmpfs cleanly falls back)."""
    rng = np.random.default_rng(123)
    block_bytes = 4096
    cap = 64

    # 1. Auto-detect on tmp_path (on Linux /tmp is often tmpfs -> clean fallback; on ext4 -> O_DIRECT active)
    auto_file = tmp_path / "auto_store.bin"
    with NVMeBlockStore(auto_file, block_bytes=block_bytes, capacity_blocks=cap, num_workers=8, use_o_direct=True) as store:
        assert isinstance(store.o_direct_active, bool)
        if not store.o_direct_active:
            assert store.o_direct_fallback_reason is not None

        # Contiguous coalesced write of all 64 blocks
        payloads = rng.integers(0, 256, size=(cap, block_bytes), dtype=np.uint8)
        n_written = store.write_blocks_async(list(range(cap)), payloads).result()
        assert n_written == cap * block_bytes

        # Scattered concurrent batched read (including duplicate slot ids)
        read_slots = [63, 0, 17, 42, 17, 5, 31, 62]
        got = store.read_blocks_async(read_slots).result()
        assert got.shape == (len(read_slots), block_bytes)
        for i, s in enumerate(read_slots):
            assert np.array_equal(got[i], payloads[s])

        # Scattered async overwrite of a subset
        overwrite_slots = [3, 19, 42]
        new_data = rng.integers(0, 256, size=(3, block_bytes), dtype=np.uint8)
        assert store.write_blocks_async(overwrite_slots, new_data).result() == 3 * block_bytes
        got2 = store.read_blocks_async(overwrite_slots).result()
        assert np.array_equal(got2, new_data)

    # 2. Explicit O_DIRECT disabled fallback path
    buf_file = tmp_path / "buffered_store.bin"
    with NVMeBlockStore(buf_file, block_bytes=8192, capacity_blocks=16, num_workers=4, use_o_direct=False) as store:
        assert store.o_direct_active is False
        assert store.o_direct_fallback_reason == "O_DIRECT disabled by caller"
        blk = rng.integers(0, 256, size=8192, dtype=np.uint8)
        assert store.write_block(7, blk) == 8192
        store.drop_page_cache()
        assert np.array_equal(store.read_block(7), blk)

    # 3. Empty batch edge case
    with NVMeBlockStore(buf_file, block_bytes=8192, capacity_blocks=16, num_workers=2, use_o_direct=False) as store:
        assert store.write_blocks_async([], []).result() == 0
        empty = store.read_blocks_async([]).result()
        assert empty.shape == (0, 8192) and empty.dtype == np.uint8


def test_nvme_block_store_real_o_direct_on_home_cache():
    """Verify O_DIRECT succeeds on a real ext4/btrfs filesystem if /home is not tmpfs."""
    cache_dir = Path.home() / ".cache" / "oasiskv_ssd_test"
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_file = cache_dir / f"odirect_unit_{os.getpid()}.bin"
    try:
        with NVMeBlockStore(test_file, block_bytes=4096, capacity_blocks=16, num_workers=4, use_o_direct=True) as store:
            rng = np.random.default_rng(7)
            data = rng.integers(0, 256, size=(16, 4096), dtype=np.uint8)
            assert store.write_blocks_async(list(range(16)), data).result() == 16 * 4096
            got = store.read_blocks_async([15, 3, 8, 0]).result()
            assert np.array_equal(got[0], data[15])
            assert np.array_equal(got[1], data[3])
            assert np.array_equal(got[2], data[8])
            assert np.array_equal(got[3], data[0])
            # On ext4/btrfs on Linux with libc, O_DIRECT should be active
            if os.name == "posix" and hasattr(os, "O_DIRECT"):
                assert store.o_direct_active is True
    finally:
        if test_file.exists():
            test_file.unlink()


# ---------------------------------------------------------------------------
# 3. ThreeTierKVManager Tests: L2->L3 Spill, L3->L2 Reload, End-to-End Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pack_mode", ["padded", "compact_int7", "split_scales"])
def test_three_tier_l2_spill_and_l3_reload_parity(tmp_path: Path, pack_mode: PackMode):
    """Spilling blocks out of small L2 DRAM to NVMe L3 and reloading must preserve KV attention parity."""
    torch.manual_seed(2026)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=128,
        block_size=16,
        max_seq_len=512,
        resident_tokens=128,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    blk_bytes = aligned_block_bytes(cfg.block_size, cfg.head_dim, mode=pack_mode)
    if pack_mode in ("compact_int7", "split_scales"):
        assert blk_bytes == 4096

    S = 320  # 20 blocks * 2 KV heads = 40 total blocks
    k = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.25
    v = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.25

    # Plant strong needles in early blocks (block 2 for head 0, block 4 for head 1)
    # which will be evicted from the tiny L2 ring during prefill!
    needle_key = torch.ones(cfg.head_dim) * 4.0
    needle_val = torch.linspace(-2.0, 2.0, cfg.head_dim)
    k[0, 2 * 16 + 3] = needle_key
    v[0, 2 * 16 + 3] = needle_val
    k[1, 4 * 16 + 5] = -needle_key
    v[1, 4 * 16 + 5] = -needle_val

    store_path = tmp_path / f"kv_{pack_mode}.bin"
    with NVMeBlockStore(store_path, block_bytes=blk_bytes, capacity_blocks=128, num_workers=4) as store:
        # L2 holds only 10 blocks out of 40 -> 30 blocks MUST spill to NVMe L3!
        mgr = ThreeTierKVManager(
            pool,
            store,
            l2_capacity_blocks=10,
            pack_mode=pack_mode,
            strict_l2_isolation=True,
        )
        mgr.prefill_layer(0, k, v, sync_evictions=True)

        assert mgr.l2_occupancy == 10
        assert mgr.l3_resident_count == 30
        assert mgr.stats.l3_writes == 30
        assert not mgr.is_in_l2((0, 0, 2)) and mgr.is_in_l3((0, 0, 2))
        assert not mgr.is_in_l2((0, 1, 4)) and mgr.is_in_l3((0, 1, 4))

        # Verify strict isolation poisoned pool.cpu_k for spilled needle blocks
        assert torch.all(pool.cpu_k[0, 0, 2] == 0)
        assert torch.all(pool.cpu_k[0, 1, 4] == 0)

        # Now fetch the spilled needle blocks through 3-tier L3 -> L2 -> L1!
        src_blocks = torch.tensor([[2], [4]], dtype=torch.int64)
        dst_slots = torch.tensor([[1], [1]], dtype=torch.int64)
        valid = torch.tensor([[True], [True]], dtype=torch.bool)
        hits, misses = mgr.fetch_to_gpu(0, src_blocks, dst_slots, valid)
        assert hits == 0 and misses == 2
        assert mgr.is_in_l2((0, 0, 2)) and mgr.is_in_l2((0, 1, 4))
        assert mgr.stats.l3_reads == 2
        assert mgr.stats.l3_bytes_read == 2 * blk_bytes

        # Re-fetching the exact same blocks must be a 100% L2 DRAM hit with ZERO L3 reads!
        hits2, misses2 = mgr.fetch_to_gpu(0, src_blocks, dst_slots, valid)
        assert hits2 == 2 and misses2 == 0
        assert mgr.stats.l3_reads == 2
        assert mgr.stats.l2_hit_rate == pytest.approx(0.5)

        # Verify reconstructed needle values in GPU HBM L1!
        got_k0 = pool.gpu_k[0, 0, 1, 3]
        got_v0 = pool.gpu_v[0, 0, 1, 3]
        got_k1 = pool.gpu_k[0, 1, 1, 5]
        got_v1 = pool.gpu_v[0, 1, 1, 5]
        assert F.cosine_similarity(got_k0, needle_key, dim=0).item() > 0.995
        assert F.cosine_similarity(got_v0, needle_val, dim=0).item() > 0.995
        assert F.cosine_similarity(got_k1, -needle_key, dim=0).item() > 0.995
        assert F.cosine_similarity(got_v1, -needle_val, dim=0).item() > 0.995


def test_three_tier_read_after_async_evict_hazard_and_clean_drop(tmp_path: Path):
    """Reading a block immediately after async eviction (without waiting) must never return stale/zero bytes."""
    torch.manual_seed(99)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=64,
        block_size=16,
        max_seq_len=512,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=1,
        transfer_cap_c=1,
        kv_dtype=torch.float32,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    blk_bytes = aligned_block_bytes(cfg.block_size, cfg.head_dim, mode="padded")
    store_path = tmp_path / "hazard.bin"

    with NVMeBlockStore(store_path, block_bytes=blk_bytes, capacity_blocks=64, num_workers=4) as store:
        mgr = ThreeTierKVManager(pool, store, l2_capacity_blocks=4, pack_mode="padded", strict_l2_isolation=True)
        S = 16 * 16  # 16 blocks -> 12 evicted asynchronously during prefill!
        k = torch.randn(1, S, 64)
        v = torch.randn(1, S, 64)
        # Save exact expected quantized block 0 before prefill spills it
        k0_q, k0_s = _quantize_int8_per_token(k[0, :16])
        v0_q, v0_s = _quantize_int8_per_token(v[0, :16])

        # Do NOT wait on sync_evictions! Immediately request evicted block 0!
        mgr.prefill_layer(0, k, v, sync_evictions=False)
        hits, misses = mgr.ensure_blocks_in_l2_async([(0, 0, 0)]).result()
        assert hits == 0 and misses == 1
        assert torch.equal(pool.cpu_k[0, 0, 0], k0_q)
        assert torch.equal(pool.cpu_v[0, 0, 0], v0_q)
        assert torch.equal(pool.cpu_k_scale[0, 0, 0], k0_s)
        assert torch.equal(pool.cpu_v_scale[0, 0, 0], v0_s)

        # Now evict block 0 again by fetching 4 other persisted blocks -> block 0 should be a CLEAN DROP (0 extra writes)
        writes_before = mgr.stats.l3_writes
        mgr.ensure_blocks_in_l2_async([(0, 0, 1), (0, 0, 2), (0, 0, 3), (0, 0, 4)]).result()
        assert mgr.stats.l2_clean_drops >= 1
        # Only previously-unpersisted L2 blocks (from the end of prefill) may be written; persisted block 0 is clean-dropped.
        # Evict those 4 clean blocks again by bringing back [5, 6, 7, 8] -> ZERO new L3 writes!
        mgr.flush_pending_writes()
        writes_after_clean_l2 = mgr.stats.l3_writes
        mgr.ensure_blocks_in_l2_async([(0, 0, 5), (0, 0, 6), (0, 0, 7), (0, 0, 8)]).result()
        assert mgr.stats.l3_writes == writes_after_clean_l2
        assert mgr.stats.p50_fetch_ms >= 0.0
        assert mgr.stats.p99_fetch_ms >= mgr.stats.p50_fetch_ms
