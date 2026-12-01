"""Tests for Persistent Compressed KV Prefix Cache & NVMe Tier-3 Session Spill."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import pytest
import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from integrations.sglang.oasiskv_memory_pool import OasisMHATokenToKVPool
from oasiskv.config import OasisConfig
from oasiskv.prefix_cache import (
    OasisKVSnapshot,
    OasisPrefixCache,
    PrefixCacheConfig,
    build_config_sig,
    chain_block_hashes,
    config_sig_namespace,
)


def _make_pool(
    *,
    pcie_quant: str = "int8",
    index_quant: str = "sphere_int4",
    lazy_host_slabs: bool = True,
    kv_dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 4,
    num_layers: int = 2,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 16,
    resident_tokens: int = 128,
    max_seq_len: int = 512,
    num_pages: int = 64,
) -> OasisMHATokenToKVPool:
    cfg = OasisConfig(
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        resident_tokens=resident_tokens,
        sink_blocks=2,
        local_blocks=2,
        max_seq_len=max_seq_len,
        transfer_cap_c=2,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        sphere_beta=0.10,
        kv_dtype=kv_dtype,
        batch_size=batch_size,
        lazy_cpu_alloc=lazy_host_slabs,
        cpu_chunk_blocks=4,
        streaming_prefill=True,
    )
    return OasisMHATokenToKVPool(cfg, num_pages=num_pages, device="cpu", lazy_host_slabs=lazy_host_slabs)


def _stream_prefill_row(
    pool: OasisMHATokenToKVPool,
    row: int,
    pages: list[int],
    k_all: torch.Tensor,  # (L, S, H, D)
    v_all: torch.Tensor,  # (L, S, H, D)
    chunk_size: int = 32,
) -> None:
    pool.bind_request(row, pages)
    L, S, _, _ = k_all.shape
    B = pool.cfg.block_size
    p = 0
    while p < S:
        e = min(chunk_size, S - p)
        if pool.lazy_host_slabs:
            pool.ensure_host_chunks_for_range(row, p // B, (p + e + B - 1) // B)
        for l in range(L):
            pool.store_prefill_chunk(l, row, p, k_all[l, p : p + e], v_all[l, p : p + e])
        p += e
    pool.seed_resident_from_host(row, S)
    pool.seq_lens[row] = S


def test_chain_block_hashes_sensitivity_and_prefix_property():
    toks_a = list(range(1, 65))
    toks_b = list(range(1, 49)) + [999] * 16
    h_a = chain_block_hashes(toks_a, block_size=16, namespace="ns1")
    h_b = chain_block_hashes(toks_b, block_size=16, namespace="ns1")
    h_ns2 = chain_block_hashes(toks_a, block_size=16, namespace="ns2")

    assert len(h_a) == 4
    assert h_a[:3] == h_b[:3]
    assert h_a[3] != h_b[3]
    assert h_a[0] != h_ns2[0]
    assert chain_block_hashes(list(range(15)), block_size=16, namespace="ns1") == []


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("index_quant", ["none", "int8", "sphere_int4"])
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
def test_snapshot_okvp1_roundtrip_bit_exact_all_modes(tmp_path, pcie_quant, index_quant, lazy_host_slabs):
    """Bit-exact export -> OKVP1 disk save -> load -> restore into a different row across every
    `(pcie_quant, index_quant, lazy_host_slabs)` combination, including bfloat16 & opaque GDN state."""
    pool = _make_pool(pcie_quant=pcie_quant, index_quant=index_quant, lazy_host_slabs=lazy_host_slabs)
    cfg = pool.cfg
    L, H, D, W = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks
    S = 197  # non-block-aligned (12 full blocks + 5 tail tokens)

    gen = torch.Generator().manual_seed(1234)
    k_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)

    pages_r0 = list(range(1, 1 + W))
    pages_r2 = list(range(1 + W, 1 + 2 * W))
    _stream_prefill_row(pool, 0, pages_r0, k_all, v_all, chunk_size=40)
    pool.last_selected_step[:, pool._hs(0), 0] = 17
    gdn_blob = b"gdn-recurrent-state-v1:" + bytes(range(256))

    snap = pool.export_snapshot(
        0, key="sess_alpha", model_id="Qwen3.8-27B", include_resident_exact=True, recurrent_state=gdn_blob
    )
    okvp_path = tmp_path / "sess_alpha.okvp1"
    fsize = snap.save_okvp1(okvp_path, verify_crc=True, fsync=False)
    assert fsize % 4096 == 0

    loaded = OasisKVSnapshot.load_okvp1(okvp_path, verify_crc=True)
    assert loaded.seq_len == S
    assert loaded.n_blocks == (S + cfg.block_size - 1) // cfg.block_size
    assert loaded.recurrent_state == gdn_blob

    restored_len = pool.restore_snapshot(2, loaded, model_id="Qwen3.8-27B", pages=pages_r2, restore_resident_exact=True)
    assert restored_len == S
    assert pool.seq_lens[2] == S
    assert pool._slot_valid_host[2] == pool._slot_valid_host[0]

    # Verify bit-exact GPU hot pages, page tables, and LRS state.
    hs0, hs2 = pool._hs(0), pool._hs(2)
    assert torch.equal(pool.gpu_to_cpu[:, hs0], pool.gpu_to_cpu[:, hs2])
    assert torch.equal(pool.cpu_to_gpu[:, hs0], pool.cpu_to_gpu[:, hs2])
    assert torch.equal(pool.last_selected_step[:, hs0], pool.last_selected_step[:, hs2])
    p0_t = pool.block_table[0, :W]
    p2_t = pool.block_table[2, :W]
    for l in range(L):
        assert torch.equal(pool.k_buffer[l][p0_t], pool.k_buffer[l][p2_t])
        assert torch.equal(pool.v_buffer[l][p0_t], pool.v_buffer[l][p2_t])

    # Verify bit-exact compressed index tensors.
    if index_quant == "sphere_int4":
        assert torch.equal(pool.sphere_packed[:, 0, :, : loaded.n_blocks], pool.sphere_packed[:, 2, :, : loaded.n_blocks])
        assert torch.equal(pool.sphere_scale[:, 0, :, : loaded.n_blocks], pool.sphere_scale[:, 2, :, : loaded.n_blocks])
        assert torch.equal(pool.sphere_radii[:, 0, :, : loaded.n_blocks], pool.sphere_radii[:, 2, :, : loaded.n_blocks])
    else:
        assert torch.equal(pool.k_min[:, hs0, : loaded.n_blocks], pool.k_min[:, hs2, : loaded.n_blocks])
        assert torch.equal(pool.k_max[:, hs0, : loaded.n_blocks], pool.k_max[:, hs2, : loaded.n_blocks])

    # Verify bit-exact host-tier reconstruction via read_host_tile.
    for l in range(L):
        k0 = torch.empty((S, H, D), dtype=cfg.kv_dtype)
        v0 = torch.empty((S, H, D), dtype=cfg.kv_dtype)
        k2 = torch.empty((S, H, D), dtype=cfg.kv_dtype)
        v2 = torch.empty((S, H, D), dtype=cfg.kv_dtype)
        pool.read_host_tile(l, 0, 0, S, k0, v0)
        pool.read_host_tile(l, 2, 0, S, k2, v2)
        assert torch.equal(k0, k2)
        assert torch.equal(v0, v2)


def test_prefix_cache_longest_match_suffix_continuation_and_restart_persistence(tmp_path):
    """End-to-end coding-agent workflow:
    1. Prefill a 192-token repo prefix, cache block-aligned snapshot (DDR5 + NVMe).
    2. Simulate server restart (brand-new OasisPrefixCache pointing at same nvme_dir).
    3. New prompt shares first 192 tokens + adds 64 new question tokens -> longest-prefix match
       hits NVMe, restores into row 1, streams ONLY the 64-token suffix, and matches a fresh
       continuous 256-token prefill bit-for-bit on host KV and SphereIndex!
    """
    pool = _make_pool(pcie_quant="int8", index_quant="sphere_int4", lazy_host_slabs=True)
    cfg = pool.cfg
    L, H, D, W, B = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks, cfg.block_size
    prefix_len = 192
    suffix_len = 64
    total_len = prefix_len + suffix_len
    toks_prefix = list(range(100, 100 + prefix_len))
    toks_full = toks_prefix + list(range(9000, 9000 + suffix_len))

    gen = torch.Generator().manual_seed(77)
    k_full = torch.randn((L, total_len, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_full = torch.randn((L, total_len, H, D), generator=gen, dtype=cfg.kv_dtype)

    # Reference continuous 256-token prefill on row 0
    pages_ref = list(range(1, 1 + W))
    _stream_prefill_row(pool, 0, pages_ref, k_full, v_full, chunk_size=64)

    # Cached workflow: prefill 192-token repo on row 1, save aligned prefix to cache
    pages_r1 = list(range(1 + W, 1 + 2 * W))
    _stream_prefill_row(pool, 1, pages_r1, k_full[:, :prefix_len], v_full[:, :prefix_len], chunk_size=64)
    snap = pool.export_snapshot(1, model_id="Qwen3.6-35B-A3B", include_resident_exact=False, align_to_block=True)

    nvme_dir = tmp_path / "prefix_nvme"
    cache1 = OasisPrefixCache(
        PrefixCacheConfig(ram_budget_bytes=10 * 1024 * 1024, nvme_dir=nvme_dir, nvme_budget_bytes=100 * 1024 * 1024, fsync_nvme=False)
    )
    key = cache1.put_prefix(toks_prefix, snap, persist_nvme=True)
    assert cache1.match_prefix(toks_full, snap.config_sig) == (prefix_len, key, "ram")

    # Simulate cold server restart -> fresh cache instance discovers persisted NVMe entry
    cache2 = OasisPrefixCache(
        PrefixCacheConfig(ram_budget_bytes=10 * 1024 * 1024, nvme_dir=nvme_dir, nvme_budget_bytes=100 * 1024 * 1024, fsync_nvme=False)
    )
    hit = cache2.match_prefix(toks_full, snap.config_sig)
    assert hit == (prefix_len, key, "nvme")
    restored_snap = cache2.get(key, promote_to_ram=True)
    assert restored_snap is not None
    # Subsequent lookup hits warm DDR5 RAM
    assert cache2.match_prefix(toks_full, snap.config_sig) == (prefix_len, key, "ram")

    # Restore 192-token prefix into row 2, then stream ONLY the 64-token suffix!
    pages_r2 = list(range(1 + 2 * W, 1 + 3 * W))
    got_p = pool.restore_snapshot(2, restored_snap, model_id="Qwen3.6-35B-A3B", pages=pages_r2, seed_resident=False)
    assert got_p == prefix_len
    pool.ensure_host_chunks_for_range(2, prefix_len // B, total_len // B)
    for l in range(L):
        pool.store_prefill_chunk(l, 2, prefix_len, k_full[l, prefix_len:], v_full[l, prefix_len:])
    pool.seed_resident_from_host(2, total_len)
    pool.seq_lens[2] = total_len

    # Compare restored+extended row 2 against continuous row 0 (host KV & SphereIndex bit-exact!)
    nb = total_len // B
    assert torch.equal(pool.sphere_packed[:, 0, :, :nb], pool.sphere_packed[:, 2, :, :nb])
    assert torch.equal(pool.sphere_scale[:, 0, :, :nb], pool.sphere_scale[:, 2, :, :nb])
    assert torch.equal(pool.sphere_radii[:, 0, :, :nb], pool.sphere_radii[:, 2, :, :nb])
    for l in range(L):
        kr0, vr0 = torch.empty((total_len, H, D), dtype=cfg.kv_dtype), torch.empty((total_len, H, D), dtype=cfg.kv_dtype)
        kr2, vr2 = torch.empty((total_len, H, D), dtype=cfg.kv_dtype), torch.empty((total_len, H, D), dtype=cfg.kv_dtype)
        pool.read_host_tile(l, 0, 0, total_len, kr0, vr0)
        pool.read_host_tile(l, 2, 0, total_len, kr2, vr2)
        assert torch.equal(kr0, kr2)
        assert torch.equal(vr0, vr2)


def test_session_nvme_spill_frees_all_pinned_slabs_and_restores_cleanly(tmp_path):
    """Pause multi-turn session -> spill straight to NVMe -> unbind row -> 0 host slabs allocated
    -> restore later into a different row with bit-exact state."""
    pool = _make_pool(pcie_quant="int8", index_quant="sphere_int4", lazy_host_slabs=True)
    cfg = pool.cfg
    L, H, D, W = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks
    S = 165

    gen = torch.Generator().manual_seed(55)
    k_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
    pages_a = list(range(1, 1 + W))
    _stream_prefill_row(pool, 0, pages_a, k_all, v_all)
    assert pool.allocated_host_slabs > 0

    cache = OasisPrefixCache(
        PrefixCacheConfig(ram_budget_bytes=1024 * 1024, nvme_dir=tmp_path / "sessions", nvme_budget_bytes=50 * 1024 * 1024, fsync_nvme=False)
    )
    snap = pool.export_snapshot(0, include_resident_exact=True, recurrent_state=b"mamba-turn-2")
    spilled_path = cache.spill_session("conv-user-42", snap)
    assert spilled_path.exists()
    assert cache.stats().ram_entries == 0  # paused session consumes ZERO DDR5!
    assert cache.stats().nvme_entries == 1

    # Free the row's GPU pages & host slabs -> 0 slabs allocated!
    pool.unbind_request(0)
    pool.reclaim_recycled_slabs()
    assert pool.allocated_host_slabs == 0

    # Restore into row 3 on next user turn
    restored = cache.restore_session("conv-user-42", delete_after_restore=True)
    assert restored is not None
    assert restored.recurrent_state == b"mamba-turn-2"
    assert cache.stats().nvme_entries == 0
    pages_b = list(range(1 + W, 1 + 2 * W))
    pool.restore_snapshot(3, restored, pages=pages_b, restore_resident_exact=True)
    assert pool.seq_lens[3] == S
    assert pool.allocated_host_slabs > 0


def test_ram_to_nvme_lru_spill_corruption_detection_and_config_mismatch(tmp_path):
    """Verify RAM->NVMe automatic LRU eviction, CRC32 corruption quarantine, and config mismatch errors."""
    pool = _make_pool(pcie_quant="int8", index_quant="sphere_int4", lazy_host_slabs=True)
    cfg = pool.cfg
    L, H, D, W = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks
    S = 64
    gen = torch.Generator().manual_seed(9)
    snaps: list[OasisKVSnapshot] = []
    for idx in range(3):
        k = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
        v = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
        _stream_prefill_row(pool, 0, list(range(1, 1 + W)), k, v)
        s = pool.export_snapshot(0, key=f"k{idx}", include_resident_exact=False, align_to_block=True)
        snaps.append(s)
        pool.unbind_request(0)
        pool.reclaim_recycled_slabs()

    one_sz = snaps[0].nbytes()
    # RAM holds at most 1 snapshot; NVMe holds all 3
    cache = OasisPrefixCache(
        PrefixCacheConfig(ram_budget_bytes=one_sz + 64, nvme_dir=tmp_path / "lru", nvme_budget_bytes=one_sz * 10, fsync_nvme=False)
    )
    cache.put(snaps[0])
    cache.put(snaps[1])  # spills k0 -> NVMe
    cache.put(snaps[2])  # spills k1 -> NVMe
    st = cache.stats()
    assert st.ram_entries == 1
    assert st.nvme_entries == 2
    assert st.spills_to_nvme == 2

    # Corrupt k0 on disk and confirm loud ValueError + quarantine eviction
    p0 = cache._entry_path("k0")
    data = bytearray(p0.read_bytes())
    data[4096] ^= 0xFF
    p0.write_bytes(data)
    with pytest.raises(ValueError, match="Corrupted OKVP1"):
        cache.get("k0")
    assert not p0.exists()
    assert cache.stats().corrupt_evictions == 1

    # Config mismatch fails loudly on restore
    other_pool = _make_pool(pcie_quant="none", index_quant="sphere_int4", lazy_host_slabs=True)
    with pytest.raises(ValueError, match="config mismatch"):
        other_pool.restore_snapshot(0, snaps[2], pages=list(range(1, 1 + W)))


def test_opus_review_regressions_int8_tail_truncation_stale_chunks_and_nvme_overwrite(tmp_path):
    """Regression suite covering Opus review findings HIGH-1, HIGH-2, M3, M4, M5, M6, L-min_blocks."""
    # HIGH-1 + M6: index_quant="int8" + unaligned align_to_block=True or seq_len_override
    # must derive tail_k_min/tail_k_max from block nb-1 (NOT the dropped live partial block)
    # and must omit resident_exact when truncated.
    pool = _make_pool(pcie_quant="int8", index_quant="int8", lazy_host_slabs=True)
    cfg = pool.cfg
    L, H, D, W, B = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks, cfg.block_size
    S_unaligned = 197  # 12 full blocks (192 toks) + 5 extreme tail tokens in block 12
    gen = torch.Generator().manual_seed(321)
    k_all = torch.randn((L, S_unaligned, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_all = torch.randn((L, S_unaligned, H, D), generator=gen, dtype=cfg.kv_dtype)
    # Put huge distinct magnitude in the dropped partial block 12 so contamination is obvious.
    k_all[:, 192:, :, :] = 50.0
    _stream_prefill_row(pool, 0, list(range(1, 1 + W)), k_all, v_all, chunk_size=64)

    snap_aligned = pool.export_snapshot(0, include_resident_exact=True, align_to_block=True)
    assert snap_aligned.seq_len == 192
    assert snap_aligned.n_blocks == 12
    assert snap_aligned.resident_exact is None  # M6: omitted when truncated
    # tail_k_min/max must reflect block 11 (~[-4, 4]), NOT dropped block 12 (50.0)!
    assert float(snap_aligned.index_tensors["tail_k_max"].abs().max().item()) < 10.0

    # Also test seq_len_override < live seq_len (M6)
    snap_trunc = pool.export_snapshot(0, include_resident_exact=True, seq_len_override=150)
    assert snap_trunc.seq_len == 150
    assert snap_trunc.resident_exact is None
    assert float(snap_trunc.index_tensors["tail_k_max"].abs().max().item()) < 10.0

    # M5: restoring a shorter snapshot into a reused row with pages=None releases extra lazy chunks
    # and clears stale index entries beyond nb.
    pool.restore_snapshot(0, snap_trunc, pages=None, seed_resident=True)
    needed_chunks = (snap_trunc.n_blocks + pool.host_chunk_blocks - 1) // pool.host_chunk_blocks
    for c_id in range(needed_chunks, pool.num_chunks):
        assert pool._row_chunk_slabs[0][c_id] is None
    assert pool.allocated_host_slabs == needed_chunks * L

    # HIGH-2 + M3 + M4: caller snapshot is never mutated; rewriting a key past NVMe budget keeps
    # the old NVMe entry intact; overwriting an existing key invalidates stale NVMe copy;
    # min_blocks < 1 raises ValueError.
    one_sz = snap_trunc.estimate_okvp1_size()
    cache = OasisPrefixCache(
        PrefixCacheConfig(ram_budget_bytes=one_sz * 2, nvme_dir=tmp_path / "ovw", nvme_budget_bytes=one_sz + 8192, fsync_nvme=False)
    )
    orig_key = snap_trunc.key
    cache.spill_session("sess-1", snap_trunc)
    assert snap_trunc.key == orig_key  # M4: caller snapshot untouched!

    # Create a larger snapshot (> nvme_budget_bytes) and attempt overwrite under same session key ->
    # must fail BEFORE deleting the existing sess-1 file (HIGH-2).
    k_big = torch.randn((L, 480, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_big = torch.randn((L, 480, H, D), generator=gen, dtype=cfg.kv_dtype)
    _stream_prefill_row(pool, 1, list(range(1 + W, 1 + 2 * W)), k_big, v_big, chunk_size=64)
    snap_big = pool.export_snapshot(1, include_resident_exact=False, align_to_block=True)
    assert snap_big.estimate_okvp1_size() > cache.cfg.nvme_budget_bytes
    with pytest.raises(MemoryError):
        cache.spill_session("sess-1", snap_big)
    # Existing sess-1 must still load cleanly!
    still_ok = cache.restore_session("sess-1", delete_after_restore=False)
    assert still_ok is not None and still_ok.seq_len == 150

    # M3: put() with updated data for an existing key invalidates stale NVMe copy so eviction writes fresh data.
    snap_v2 = pool.export_snapshot(0, key="sess-1", include_resident_exact=False, recurrent_state=b"v2-state")
    cache.put(snap_v2, persist_nvme=False)
    got_v2 = cache.get("sess-1")
    assert got_v2 is not None and got_v2.recurrent_state == b"v2-state"

    # LOW: match_prefix rejects min_blocks < 1 loudly.
    with pytest.raises(ValueError, match="min_blocks"):
        cache.match_prefix(list(range(32)), snap_aligned.config_sig, min_blocks=0)


@pytest.mark.parametrize("cache_mode", ["off", "ram", "nvme", "mixed"])
def test_cache_mode_flags_ram_nvme_mixed_and_off(tmp_path, cache_mode):
    """Verify explicit cache_mode controls pure RAM, pure NVMe, mixed 2-tier, and disabled paths."""
    pool = _make_pool(pcie_quant="wht_int4", index_quant="sphere_int4", lazy_host_slabs=True)
    cfg = pool.cfg
    L, H, D, W = cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.resident_blocks
    S = 192
    gen = torch.Generator().manual_seed(777)
    k_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
    v_all = torch.randn((L, S, H, D), generator=gen, dtype=cfg.kv_dtype)
    _stream_prefill_row(pool, 0, list(range(1, 1 + W)), k_all, v_all, chunk_size=64)
    snap0 = pool.export_snapshot(0, align_to_block=True, include_resident_exact=False)
    one_sz = snap0.nbytes()
    one_file = snap0.estimate_okvp1_size()

    nvme_dir = tmp_path / f"mode_{cache_mode}"
    if cache_mode == "off":
        pc_cfg = PrefixCacheConfig(cache_mode="off", nvme_dir=nvme_dir)
    elif cache_mode == "ram":
        pc_cfg = PrefixCacheConfig(cache_mode="ram", ram_budget_bytes=one_sz * 2, nvme_dir=nvme_dir)
    elif cache_mode == "nvme":
        pc_cfg = PrefixCacheConfig(
            cache_mode="nvme", ram_budget_bytes=one_sz * 4, nvme_dir=nvme_dir, nvme_budget_bytes=one_file * 4, fsync_nvme=False
        )
    else:
        pc_cfg = PrefixCacheConfig(
            cache_mode="mixed", ram_budget_bytes=one_sz + 64, nvme_dir=nvme_dir, nvme_budget_bytes=one_file * 4, fsync_nvme=False
        )

    cache = OasisPrefixCache(pc_cfg)
    toks0 = [100 + i for i in range(S)]
    toks1 = [500 + i for i in range(S)]
    cache.put_prefix(toks0, snap0)
    cache.put_prefix(toks1, snap0)

    st = cache.stats()
    if cache_mode == "off":
        assert st.ram_entries == 0 and st.nvme_entries == 0
        assert cache.match_prefix(toks0, snap0.config_sig) is None
    elif cache_mode == "ram":
        # Pure RAM: never touches NVMe directory even though nvme_dir was passed.
        assert st.ram_entries == 2 and st.nvme_entries == 0
        assert not nvme_dir.exists()
        hit = cache.match_prefix(toks0, snap0.config_sig)
        assert hit is not None and hit[2] == "ram"
        got = cache.get(hit[1])
        assert got is not None and torch.equal(got.host_k, snap0.host_k)
        assert cache.stats().ram_hits == 1 and cache.stats().nvme_hits == 0
    elif cache_mode == "nvme":
        # Pure NVMe: 0 bytes in DDR5 RAM, all entries live on NVMe and reads do not promote to RAM.
        assert cache.cfg.ram_budget_bytes == 0
        assert st.ram_entries == 0 and st.ram_bytes == 0
        assert st.nvme_entries == 2 and st.nvme_bytes > 0
        hit = cache.match_prefix(toks0, snap0.config_sig)
        assert hit is not None and hit[2] == "nvme"
        got = cache.get(hit[1])
        assert got is not None and torch.equal(got.host_k, snap0.host_k)
        st2 = cache.stats()
        assert st2.ram_entries == 0 and st2.ram_bytes == 0 and st2.nvme_hits == 1
    else:
        # Mixed 2-tier: 1 hot entry in RAM + 1 evicted entry spilled to NVMe.
        assert st.ram_entries == 1 and st.nvme_entries == 1 and st.spills_to_nvme == 1
        hit0 = cache.match_prefix(toks0, snap0.config_sig)
        hit1 = cache.match_prefix(toks1, snap0.config_sig)
        assert hit0 is not None and hit0[2] == "nvme"
        assert hit1 is not None and hit1[2] == "ram"
        got0 = cache.get(hit0[1])
        assert got0 is not None and torch.equal(got0.host_k, snap0.host_k)
        assert cache.stats().nvme_hits == 1


@pytest.mark.parametrize("lazy_host_slabs", [False, True])
@pytest.mark.parametrize("streaming_prefill", [False, True])
def test_wht_int4_host_kv_footprint_and_coordinator_prefix_restore_suffix_extend(
    tmp_path, lazy_host_slabs, streaming_prefill
):
    """End-to-end WHT-INT4 host KV (~2x smaller than INT8) + coordinator prefix restore + suffix extend + session spill."""
    import json
    from types import SimpleNamespace
    from integrations.sglang.oasiskv_backend import OasisKVAttnBackend
    from integrations.sglang.oasiskv_coordinator import OasisKVCoordinator
    from integrations.sglang.oasiskv_memory_pool import OasisTokenToKVPoolAllocator

    cfg_i8 = OasisConfig(
        num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=64,
        block_size=16, max_seq_len=512, resident_tokens=128,
        sink_blocks=2, local_blocks=2, transfer_cap_c=2,
        kv_dtype=torch.bfloat16, pcie_quant="int8", index_quant="sphere_int4",
        batch_size=4, streaming_prefill=streaming_prefill,
    )
    cfg_w4 = OasisConfig(
        num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=64,
        block_size=16, max_seq_len=512, resident_tokens=128,
        sink_blocks=2, local_blocks=2, transfer_cap_c=2,
        kv_dtype=torch.bfloat16, pcie_quant="wht_int4", index_quant="sphere_int4",
        batch_size=4, streaming_prefill=streaming_prefill,
    )
    pool_i8 = OasisMHATokenToKVPool(cfg_i8, num_pages=64, device="cpu", lazy_host_slabs=lazy_host_slabs, host_chunk_blocks=4)
    pool_w4 = OasisMHATokenToKVPool(cfg_w4, num_pages=64, device="cpu", lazy_host_slabs=lazy_host_slabs, host_chunk_blocks=4)

    # Confirm ~2x smaller host slab / tensor footprint for WHT-INT4 vs INT8.
    if lazy_host_slabs:
        assert pool_w4.slab_allocator is not None and pool_i8.slab_allocator is not None
        assert pool_w4.slab_allocator.slab_bytes < pool_i8.slab_allocator.slab_bytes * 0.62
    else:
        assert pool_w4.host_k is not None and pool_i8.host_k is not None
        assert pool_w4.host_k.nbytes == pool_i8.host_k.nbytes // 2

    alloc = OasisTokenToKVPoolAllocator(pool_w4.logical_size, kvcache=pool_w4)
    req_to_token = torch.zeros((cfg_w4.batch_size + 1, cfg_w4.max_seq_len), dtype=torch.int32)
    pc_json = json.dumps({
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "sg_nvme"),
        "prefix_cache_nvme_gb": 1.0,
        "prefix_cache_min_blocks": 4,
        "prefix_cache_fsync": False,
    })
    coord = OasisKVCoordinator(
        pool=pool_w4, allocator=alloc, req_to_token=req_to_token,
        max_bs=cfg_w4.batch_size, config_json=pc_json, prefix_cache_model_id="test-model",
    )
    assert coord.cache_mode == "nvme"
    runner = SimpleNamespace(
        model_config=SimpleNamespace(head_dim=cfg_w4.head_dim),
        token_to_kv_pool=pool_w4,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        oasiskv_coordinator=coord,
        device="cpu",
    )
    backend = OasisKVAttnBackend(runner)

    L, Hq, H, D, B, W = cfg_w4.num_layers, cfg_w4.num_q_heads, cfg_w4.num_kv_heads, cfg_w4.head_dim, cfg_w4.block_size, cfg_w4.resident_blocks
    S_pre, S_suf = 192, 48
    S_tot = S_pre + S_suf
    gen = torch.Generator().manual_seed(2026)
    q_all = torch.randn((L, S_tot, Hq, D), generator=gen, dtype=cfg_w4.kv_dtype)
    k_all = torch.randn((L, S_tot, H, D), generator=gen, dtype=cfg_w4.kv_dtype)
    v_all = torch.randn((L, S_tot, H, D), generator=gen, dtype=cfg_w4.kv_dtype)

    class _Mode:
        def __init__(self, m): self._m = m
        def is_decode(self): return self._m == "decode"
        def is_target_verify(self): return False
        def is_idle(self): return False

    def _run_extend(row_idx, p, e, locs_slice):
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row_idx], dtype=torch.int64),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs_slice,
        )
        outs = []
        for l in range(L):
            layer = SimpleNamespace(layer_id=l, scaling=D ** -0.5)
            out = backend.forward_extend(
                q_all[l, p : p + e].reshape(e, Hq * D),
                k_all[l, p : p + e],
                v_all[l, p : p + e],
                layer,
                fb,
            )
            outs.append(out)
        return outs

    # Request 0: fresh prefill of S_pre tokens -> admit -> auto-cached to NVMe!
    toks_full = [1000 + i for i in range(S_tot)]
    locs0 = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([S_pre]), torch.tensor([S_pre]),
        torch.tensor([-1]), S_pre,
    )
    assert locs0 is not None
    req_to_token[0, :S_pre].copy_(locs0.to(torch.int32))
    _run_extend(0, 0, S_pre, locs0)
    req0 = SimpleNamespace(req_pool_idx=0, extend_end=S_pre, full_untruncated_fill_ids=toks_full[:S_pre])
    coord.admit_request_into_staging(req0)
    coord.move_ready_reqs()
    assert coord.prefix_cache is not None
    assert coord.prefix_cache.stats().nvme_entries == 1
    assert coord.prefix_cache.stats().ram_entries == 0  # pure NVMe mode!

    # Request 1: arrives with full S_tot tokens -> hits NVMe prefix [0, S_pre), only prefills suffix [S_pre, S_tot)!
    matched, pre_locs = coord.try_restore_prefix(toks_full, row=1)
    assert matched == S_pre and pre_locs is not None
    suf_locs = alloc.alloc_extend(
        torch.tensor([S_pre]), torch.tensor([S_pre]),
        torch.tensor([S_tot]), torch.tensor([S_tot]),
        pre_locs[-1:], S_suf,
    )
    assert suf_locs is not None
    req_to_token[1, S_pre:S_tot].copy_(suf_locs.to(torch.int32))
    outs_suf = _run_extend(1, S_pre, S_suf, suf_locs)
    for o in outs_suf:
        assert torch.isfinite(o).all() and o.shape == (S_suf, Hq * D)
    req1 = SimpleNamespace(req_pool_idx=1, extend_end=S_tot, full_untruncated_fill_ids=toks_full)
    coord.admit_request_into_staging(req1)
    coord.move_ready_reqs()
    assert pool_w4.seq_lens[1] == S_tot

    # Spill req1 to NVMe session tier -> frees 100% of req1's pinned slabs & W pages, then restores cleanly!
    phys_before_spill = alloc.phys_available_pages()
    dst = coord.spill_session("coding-session-1", req1)
    assert dst is not None and dst.exists()
    assert alloc.phys_available_pages() == phys_before_spill + W
    assert not pool_w4.is_row_bound(1)

    restored = coord.restore_session("coding-session-1", row=2, delete_after_restore=True)
    assert restored is not None
    r_len, r_locs, _ = restored
    assert r_len == S_tot and pool_w4.seq_lens[2] == S_tot

    # Release all rows and verify zero physical or logical page leaks!
    coord.release_request(req0)
    alloc.free(locs0)
    coord.release_request(SimpleNamespace(req_pool_idx=2))
    alloc.free(r_locs)
    assert alloc.phys_available_pages() == pool_w4.num_pages
    assert len(alloc.free_logical_pages) == alloc.num_logical_pages


def test_prefix_restore_multichunk_suffix_and_failed_restore_cleanup(tmp_path: Path):
    """Opus H1 + M1 regression: 2-chunk suffix extend after prefix restore matches exact attention,
    and a failing restore_snapshot frees all allocated GPU pages and falls back to `(0, None)`."""
    import json
    from types import SimpleNamespace
    import torch.nn.functional as F
    from integrations.sglang.oasiskv_backend import OasisKVAttnBackend
    from integrations.sglang.oasiskv_coordinator import OasisKVCoordinator
    from integrations.sglang.oasiskv_memory_pool import (
        OasisMHATokenToKVPool,
        OasisTokenToKVPoolAllocator,
    )

    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        sink_blocks=1,
        resident_tokens=96,
        local_blocks=2,
        transfer_cap_c=2,
        max_seq_len=256,
        kv_dtype=torch.float32,
        batch_size=4,
        pcie_quant="none",
        index_quant="sphere_int4",
    )
    W = cfg.resident_blocks
    pool = OasisMHATokenToKVPool(cfg, num_pages=W * 8, device="cpu", lazy_host_slabs=True, host_chunk_blocks=4)
    alloc = OasisTokenToKVPoolAllocator(pool.logical_size, kvcache=pool)
    req_to_token = torch.zeros((cfg.batch_size + 1, cfg.max_seq_len), dtype=torch.int32)
    coord = OasisKVCoordinator(
        pool,
        alloc,
        req_to_token,
        max_bs=cfg.batch_size,
        config_json=json.dumps({
            "cache_mode": "ram",
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
        }),
        prefix_cache_model_id="multichunk-test",
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(head_dim=cfg.head_dim),
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        oasiskv_coordinator=coord,
        device="cpu",
    )
    backend = OasisKVAttnBackend(runner)

    L, Hq, H, D = cfg.num_layers, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    S_pre, c1, c2 = 64, 24, 20
    S_tot = S_pre + c1 + c2
    gen = torch.Generator().manual_seed(999)
    q_all = torch.randn((L, S_tot, Hq, D), generator=gen, dtype=torch.float32)
    k_all = torch.randn((L, S_tot, H, D), generator=gen, dtype=torch.float32)
    v_all = torch.randn((L, S_tot, H, D), generator=gen, dtype=torch.float32)
    # Poison PAD_PAGE (page 0) with huge values so any accidental read from page 0 fails loudly.
    for l in range(L):
        pool.k_buffer[l][0].fill_(1e4)
        pool.v_buffer[l][0].fill_(1e4)

    class _Mode:
        def is_decode(self): return False
        def is_target_verify(self): return False
        def is_idle(self): return False

    def _run_extend(row_idx, p, e, locs_slice):
        fb = SimpleNamespace(
            forward_mode=_Mode(),
            batch_size=1,
            req_pool_indices=torch.tensor([row_idx], dtype=torch.int64),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs_slice,
        )
        outs = []
        for l in range(L):
            layer = SimpleNamespace(layer_id=l, scaling=D ** -0.5)
            outs.append(
                backend.forward_extend(
                    q_all[l, p : p + e].reshape(e, Hq * D),
                    k_all[l, p : p + e],
                    v_all[l, p : p + e],
                    layer,
                    fb,
                )
            )
        return outs

    # Seed prefix [0, S_pre) via row 0
    toks = [7000 + i for i in range(S_tot)]
    locs0 = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([S_pre]), torch.tensor([S_pre]),
        torch.tensor([-1]), S_pre,
    )
    assert locs0 is not None
    req_to_token[0, :S_pre].copy_(locs0.to(torch.int32))
    _run_extend(0, 0, S_pre, locs0)
    req0 = SimpleNamespace(req_pool_idx=0, extend_end=S_pre, full_untruncated_fill_ids=toks[:S_pre])
    coord.admit_request_into_staging(req0)
    coord.move_ready_reqs()

    # Restore [0, S_pre) into row 1, then prefill suffix in TWO separate chunks: c1 then c2.
    matched, pre_locs = coord.try_restore_prefix(toks, row=1)
    assert matched == S_pre and pre_locs is not None
    locs_c1 = alloc.alloc_extend(
        torch.tensor([S_pre]), torch.tensor([S_pre]),
        torch.tensor([S_pre + c1]), torch.tensor([S_pre + c1]),
        pre_locs[-1:], c1,
    )
    assert locs_c1 is not None
    req_to_token[1, S_pre : S_pre + c1].copy_(locs_c1.to(torch.int32))
    _run_extend(1, S_pre, c1, locs_c1)

    locs_c2 = alloc.alloc_extend(
        torch.tensor([S_pre + c1]), torch.tensor([S_pre + c1]),
        torch.tensor([S_tot]), torch.tensor([S_tot]),
        locs_c1[-1:], c2,
    )
    assert locs_c2 is not None
    req_to_token[1, S_pre + c1 : S_tot].copy_(locs_c2.to(torch.int32))
    outs_c2 = _run_extend(1, S_pre + c1, c2, locs_c2)

    # Exact dense causal SDPA reference for chunk 2 attending to [0, S_tot)
    for l in range(L):
        qi = q_all[l, S_pre + c1 : S_tot].transpose(0, 1).unsqueeze(0)
        ki = k_all[l, :S_tot].transpose(0, 1).unsqueeze(0)
        vi = v_all[l, :S_tot].transpose(0, 1).unsqueeze(0)
        causal = torch.arange(S_tot)[None, :] <= (S_pre + c1 + torch.arange(c2))[:, None]
        ref = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=causal, scale=D ** -0.5, enable_gqa=True)
        ref_flat = ref.squeeze(0).transpose(0, 1).reshape(c2, Hq * D)
        assert torch.allclose(outs_c2[l], ref_flat, atol=1e-5, rtol=1e-5)

    # M1 regression: corrupted snapshot model_id must NOT leak W GPU pages or raise from try_restore_prefix.
    assert coord.prefix_cache is not None
    for snap, _ in coord.prefix_cache._ram.values():
        snap.config_sig["model_id"] = "wrong-model"
    phys_before = alloc.phys_available_pages()
    log_before = len(alloc.free_logical_pages)
    m_fail, l_fail = coord.try_restore_prefix(toks, row=2)
    assert m_fail == 0 and l_fail is None
    assert alloc.phys_available_pages() == phys_before
    assert len(alloc.free_logical_pages) == log_before


