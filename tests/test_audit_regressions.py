"""Regression tests locking every High/Medium/Low finding from Codex Sol's 3-lane audit."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import sys
import threading
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from oasiskv import OasisConfig, TieredKVPool  # noqa: E402
from oasiskv.selector import quest_score_blocks  # noqa: E402
from oasiskv.ssd_tier import NVMeBlockStore, ThreeTierKVManager, aligned_block_bytes  # noqa: E402
from integrations.sglang.oasiskv_memory_pool import OasisMHATokenToKVPool, OasisTokenToKVPoolAllocator  # noqa: E402
from integrations.sglang.oasiskv_coordinator import OasisKVCoordinator  # noqa: E402


def test_int8_quest_fp32_scale_no_underestimate_or_overflow():
    """INT8 Quest scoring must never underestimate due to BF16 pre-scale rounding or overflow on large BF16 q."""
    # Reproducer 1: q=1.5, k=1.0 -> must be >= 1.5 (not 1.496064 from BF16 rounding before scaling)
    q = torch.tensor([[1.5]], dtype=torch.bfloat16)
    k_max = torch.tensor([[[127]]], dtype=torch.int8)
    k_min = torch.tensor([[[127]]], dtype=torch.int8)
    scale = torch.tensor([[[1.0 / 127.0]]], dtype=torch.float32)
    s = quest_score_blocks(q, k_min, k_max, 1, k_min_scale=scale, k_max_scale=scale)
    assert float(s[0, 0].item()) >= 1.5 - 1e-6

    # Reproducer 2: large finite BF16 q * small k must remain finite (not overflow pre-scale)
    q_big = torch.tensor([[torch.finfo(torch.bfloat16).max]], dtype=torch.bfloat16)
    s_small = torch.tensor([[[0.001 / 127.0]]], dtype=torch.float32)
    s2 = quest_score_blocks(q_big, k_min, k_max, 1, k_min_scale=s_small, k_max_scale=s_small)
    assert torch.isfinite(s2).all()


def test_append_token_validates_before_mutating_index():
    """Malformed v_new must fail BEFORE mutating INT8 Quest extrema."""
    cfg = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=8, block_size=4,
        max_seq_len=32, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, index_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    with pytest.raises(ValueError):
        pool.append_token_layer(0, torch.full((1, 8), 99.0), torch.zeros(1, 4))  # bad v_new shape
    assert float(pool._idx_tail_max[0, 0].abs().max().item()) == 0.0
    assert pool.req_layer_seq_len[0][0] == 0


def test_ssd_delayed_read_cannot_clobber_newer_write(tmp_path):
    """A delayed L3 read of value 10 must never overwrite a newer L2 write of value 20."""
    cfg = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=16, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    blk_bytes = aligned_block_bytes(4, 16, mode="split_scales")
    store = NVMeBlockStore(tmp_path / "kv.bin", block_bytes=blk_bytes, capacity_blocks=16, num_workers=1, use_o_direct=False)
    mgr = ThreeTierKVManager(pool, store, l2_capacity_blocks=2, pack_mode="split_scales")
    try:
        k10 = torch.full((4, 16), 10, dtype=torch.int8)
        k20 = torch.full((4, 16), 20, dtype=torch.int8)
        s1 = torch.ones((4, 1), dtype=torch.float32)
        mgr.put_block(0, 0, 0, k10, k10, s1, s1, sync_evictions=True)
        mgr.flush_all_l2_to_l3(evict_from_l2=True)
        assert not mgr.is_in_l2((0, 0, 0)) and mgr.is_in_l3((0, 0, 0))

        # Gate the async L3 read so put(20) lands while the read of 10 is in flight
        gate = threading.Event()
        orig_read = store.read_blocks_async
        held: dict[str, Future] = {}

        def _gated_read(slots, **kw):
            inner = orig_read(slots, **kw)
            proxy: Future = Future()
            held["inner"] = inner
            held["proxy"] = proxy
            return proxy

        store.read_blocks_async = _gated_read  # type: ignore[method-assign]
        read_fut = mgr.ensure_blocks_in_l2_async([(0, 0, 0)])
        mgr.put_block(0, 0, 0, k20, k20, s1, s1, sync_evictions=True)
        held["proxy"].set_result(held["inner"].result())
        read_fut.result(timeout=5.0)

        l2_slot = mgr._l2_lru[(0, 0, 0)]
        assert int(mgr.l2_k[l2_slot, 0, 0].item()) == 20
        assert (0, 0, 0) in mgr._l2_dirty
    finally:
        mgr.close()


def test_ssd_failed_spill_retains_recoverable_copy_and_no_single_worker_deadlock(tmp_path):
    """Injected write error must not lose data or mark L3 present; single-worker sync eviction must not deadlock."""
    cfg = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=16, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    blk_bytes = aligned_block_bytes(4, 16, mode="padded")
    store = NVMeBlockStore(tmp_path / "kv.bin", block_bytes=blk_bytes, capacity_blocks=16, num_workers=1, use_o_direct=False)
    mgr = ThreeTierKVManager(pool, store, l2_capacity_blocks=2, pack_mode="padded")
    try:
        k1 = torch.full((4, 16), 11, dtype=torch.int8)
        k2 = torch.full((4, 16), 22, dtype=torch.int8)
        k3 = torch.full((4, 16), 33, dtype=torch.int8)
        k4 = torch.full((4, 16), 44, dtype=torch.int8)
        s1 = torch.ones((4, 1), dtype=torch.float32)

        # Single-worker async eviction followed immediately by sync eviction must NOT deadlock
        mgr.put_block(0, 0, 0, k1, k1, s1, s1)
        mgr.put_block(0, 0, 1, k2, k2, s1, s1)
        mgr.put_block(0, 0, 2, k3, k3, s1, s1, sync_evictions=False)
        mgr.put_block(0, 0, 3, k4, k4, s1, s1, sync_evictions=True)
        assert mgr.is_in_l3((0, 0, 0)) and mgr.is_in_l3((0, 0, 1))

        # Inject write failure on next eviction of block 2
        orig_write = store.write_blocks_async

        def _failing_write(slots, payloads):
            f: Future[int] = Future()
            f.set_exception(OSError("simulated NVMe write failure"))
            return f

        store.write_blocks_async = _failing_write  # type: ignore[method-assign]
        k5 = torch.full((4, 16), 55, dtype=torch.int8)
        with pytest.raises(OSError):
            mgr.put_block(0, 0, 4, k5, k5, s1, s1, sync_evictions=True)
        assert not mgr.is_in_l3((0, 0, 2))
        # Restore writer and recover block 2 cleanly from _failed_backups
        store.write_blocks_async = orig_write  # type: ignore[method-assign]
        mgr.ensure_blocks_in_l2_async([(0, 0, 2)]).result(timeout=5.0)
        assert int(mgr.l2_k[mgr._l2_lru[(0, 0, 2)], 0, 0].item()) == 33
    finally:
        mgr.close()


def test_sglang_double_warmup_restore_dense_local1_and_draft_len_guard():
    """SGLang coordinator restores across two warmups, preserves dense tail at local_blocks=1, and guards draft_len."""
    cfg = OasisConfig(
        num_layers=2, num_q_heads=2, num_kv_heads=1, head_dim=8, block_size=4,
        max_seq_len=32, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, batch_size=2,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=12, device="cpu")
    alloc = OasisTokenToKVPoolAllocator(logical_size=64, kvcache=pool)
    assert alloc.hands_out_virtual_ids is False
    assert isinstance(pool.id_spaces(), dict)
    assert alloc.get_extend_allocation_demand(torch.tensor([0]), torch.tensor([8])) == 8

    # Dense mode with local_blocks=1 must preserve block 1 into a free sparse slot when starting block 2
    pool.bind_request(0, [1, 2, 3, 4])
    pool.begin_new_block(0, 0)
    pool.seq_lens[0] = 4
    pool.begin_new_block(0, 1)
    pool.seq_lens[0] = 8
    pool.begin_new_block(0, 2)
    g2c = sorted(x for x in pool.gpu_to_cpu[0, 0].tolist() if x >= 0)
    assert g2c == [0, 1, 2], f"Expected dense blocks [0, 1, 2] preserved, got {g2c}"

    # Double warmup restore preserves baseline across BOTH warmup calls
    req_to_token = torch.zeros((3, 32), dtype=torch.int32)
    coord = OasisKVCoordinator(pool, alloc, req_to_token, max_bs=2, max_draft_tokens=3)
    coord.prepare_decode([0], [9], padded_bs=1, in_capture=True)
    pool.k_min[:, pool._hs(pool.dummy_row)].fill_(7.0)
    coord.restore_after_warmup()
    assert float(pool.k_min[:, pool._hs(pool.dummy_row)].abs().max().item()) == 0.0
    # Second warmup without re-snapshotting must ALSO restore cleanly
    pool.k_min[:, pool._hs(pool.dummy_row)].fill_(9.0)
    coord.restore_after_warmup()
    assert float(pool.k_min[:, pool._hs(pool.dummy_row)].abs().max().item()) == 0.0

    # Stashing 3 tokens then 1 token must reject committing 2 tokens
    rows_t = torch.tensor([0], dtype=torch.int64)
    for l in range(2):
        coord.stash_draft_kv(l, rows_t, torch.ones((1, 3, 1, 8)), torch.ones((1, 3, 1, 8)))
    for l in range(2):
        coord.stash_draft_kv(l, rows_t, torch.ones((1, 1, 1, 8)), torch.ones((1, 1, 1, 8)))
    with pytest.raises(ValueError, match="exceeds stashed draft length 1"):
        coord.commit_spec_accept_tokens([0], [2])


def test_shrunk_box_quest_alpha_math_int8_and_validation():
    """Shrunk-Box Quest (`quest_alpha` in [0, 1]) matches q.k_mid + alpha*|q|.k_rad in BF16 and INT8."""
    torch.manual_seed(7)
    H_kv, G, M, D = 2, 4, 32, 64
    q = torch.randn((H_kv * G, D), dtype=torch.bfloat16)
    k_blks = torch.randn((H_kv, M, 16, D), dtype=torch.bfloat16)
    k_min = k_blks.amin(dim=2)
    k_max = k_blks.amax(dim=2)
    k_mid = 0.5 * (k_min.float() + k_max.float())
    k_rad = 0.5 * (k_max.float() - k_min.float())

    # Exact identity check across alpha = 1.0, 0.25, 0.0
    qg = q.float().view(H_kv, G, D)
    for alpha in (1.0, 0.25, 0.0):
        ref = (torch.bmm(qg, k_mid.transpose(1, 2)) + alpha * torch.bmm(qg.abs(), k_rad.transpose(1, 2))).amax(dim=1)
        got = quest_score_blocks(q, k_min, k_max, M, quest_alpha=alpha)
        assert torch.allclose(got, ref, atol=0.35, rtol=0.02), f"Mismatch at alpha={alpha}: max diff {(got-ref).abs().max()}"

    # INT8 index with quest_alpha=0.25 matches dequantized shrunk-box formula cleanly
    cfg = OasisConfig(
        num_layers=1, num_q_heads=H_kv * G, num_kv_heads=H_kv, head_dim=D, block_size=16,
        max_seq_len=M * 16, resident_tokens=16 * 16, sink_blocks=2, local_blocks=2,
        transfer_cap_c=2, kv_dtype=torch.bfloat16, index_quant="int8", quest_alpha=0.25,
    )
    pool = TieredKVPool(cfg, device="cpu")
    pool.prefill_layer(0, k_blks.reshape(H_kv, M * 16, D), k_blks.reshape(H_kv, M * 16, D))
    kmn_f, kmx_f = pool.dequantized_index(0)
    ref_i8 = (
        torch.bmm(qg, (0.5 * (kmn_f + kmx_f)).transpose(1, 2))
        + 0.25 * torch.bmm(qg.abs(), (0.5 * (kmx_f - kmn_f)).transpose(1, 2))
    ).amax(dim=1)
    got_i8 = pool.quest_scores(q, 0, M)
    assert torch.allclose(got_i8, ref_i8, atol=1e-4, rtol=1e-4)

    # Validation guards
    for bad in (-0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="quest_alpha"):
            OasisConfig(num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=16, quest_alpha=bad)
        with pytest.raises(ValueError, match="quest_alpha"):
            quest_score_blocks(q, k_min, k_max, M, quest_alpha=bad)

    # Codex Sol numerical guard: FP16 large canceling inputs must stay finite (no FP16 65504 overflow to NaN/inf)
    q_f16 = torch.tensor([[400.0]], dtype=torch.float16)
    kmin_f16 = torch.tensor([[[-400.0]]], dtype=torch.float16)
    kmax_f16 = torch.tensor([[[400.0]]], dtype=torch.float16)
    s0 = quest_score_blocks(q_f16, kmin_f16, kmax_f16, 1, quest_alpha=0.0)
    s25 = quest_score_blocks(q_f16, kmin_f16, kmax_f16, 1, quest_alpha=0.25)
    assert torch.isfinite(s0).all() and abs(float(s0.item()) - 0.0) < 1e-3
    assert torch.isfinite(s25).all() and abs(float(s25.item()) - 40000.0) < 1e-2

    # Codex Sol numerical guard: huge BF16 q with INT8 small scale must not overflow before halving
    q_huge = torch.tensor([[torch.finfo(torch.bfloat16).max]], dtype=torch.bfloat16)
    ki8 = torch.tensor([[[127]]], dtype=torch.int8)
    sc = torch.tensor([[[0.001 / 127.0]]], dtype=torch.float32)
    sh = quest_score_blocks(q_huge, ki8, ki8, 1, k_min_scale=sc, k_max_scale=sc, quest_alpha=0.25)
    assert torch.isfinite(sh).all()


def test_sglang_overlap_inline_admit_prefill_priming_and_kvcache_surface():
    """Lock live SGLang GPU bring-up fixes: KVCache surface, alloc(), overlap inline admit, and prefill priming."""
    from types import SimpleNamespace
    from integrations.sglang.oasiskv_backend import OasisKVAttnBackend

    cfg = OasisConfig(
        num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16, block_size=4,
        max_seq_len=128, resident_tokens=32, sink_blocks=2, local_blocks=2,
        transfer_cap_c=2, quest_alpha=0.25, batch_size=2,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=64, device="cpu")
    alloc = OasisTokenToKVPoolAllocator(logical_size=256, kvcache=pool)
    req_to_token = torch.zeros((3, 128), dtype=torch.int32)
    coord = OasisKVCoordinator(pool, alloc, req_to_token, max_bs=2)
    runner = SimpleNamespace(
        token_to_kv_pool=pool,
        oasiskv_coordinator=coord,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
    )
    backend = OasisKVAttnBackend(runner)

    # KVCache surface & allocator.alloc()
    assert pool.backing_owner is pool
    assert pool.layer_router.sub_pool("full") is pool
    assert pool.layer_router.sub_pool("sliding_window") is None
    kb, vb = pool.get_kv_size_bytes()
    assert kb > 0 and vb == kb
    tmp_locs = alloc.alloc(6)
    assert tmp_locs is not None and tmp_locs.numel() == 6
    alloc.free(tmp_locs)
    assert alloc.available_size() == 256 and alloc.phys_available_pages() == 64

    # Simulate sparse prefill (64 tokens > 32 resident) with a strong needle in block 4
    S = 64
    locs = alloc.alloc_extend(
        prefix_lens=torch.tensor([0]), prefix_lens_cpu=torch.tensor([0]),
        seq_lens=torch.tensor([S]), seq_lens_cpu=torch.tensor([S]),
        last_loc=torch.tensor([-1]), extend_num_tokens=S,
    )
    req_to_token[0, :S] = locs.to(torch.int32)
    torch.manual_seed(11)
    q_pref = torch.randn((S, 4 * 16))
    needle_dir = q_pref[-1].view(2, 2, 16).mean(dim=1)  # (H_kv, D)
    class _ExtMode:
        def is_decode(self): return False
        def is_target_verify(self): return False
        def is_idle(self): return False
    fb_ext = SimpleNamespace(
        forward_mode=_ExtMode(), out_cache_loc=locs,
        req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=torch.tensor([0]),
        extend_seq_lens_cpu=torch.tensor([S]),
    )
    for l in range(2):
        k = torch.randn((S, 2, 16)) * 0.2
        k[16:20] = needle_dir.unsqueeze(0) * 6.0  # block 4 needle
        v = torch.randn((S, 2, 16))
        backend.forward_extend(q_pref, k, v, SimpleNamespace(layer_id=l, scaling=16**-0.5), fb_ext)
    assert coord._has_prefill_q[0] is True

    # Overlap scheduler enters prepare_decode BEFORE admit_request_into_staging!
    coord.prepare_decode([0], [S + 1], padded_bs=1)
    assert pool.seq_lens[0] == S + 1
    # Prefill priming must have pulled needle block 4 into resident GPU slots BEFORE decode step 1!
    for l in range(2):
        for h in range(2):
            assert int(pool.cpu_to_gpu[l, h, 4].item()) >= 0

    # Subsequent delayed batch_result_processor call to admit_request_into_staging must be a clean no-op
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0, kv_allocated_len=S))
    coord.admit_request_into_staging(req)
    assert pool.seq_lens[0] == S + 1
    coord.move_ready_reqs()
    coord.release_request(req)
    alloc.free(locs)
    assert alloc.available_size() == 256 and alloc.phys_available_pages() == 64

    # Codex Sol guard 1: clear() discards stale grouped frees so they cannot corrupt later allocations
    l_stale = alloc.alloc(8)
    assert l_stale is not None
    alloc.free_group_begin()
    alloc.free(l_stale)
    alloc.clear()
    l_fresh = alloc.alloc(8)
    assert l_fresh is not None
    alloc.free_group_end()  # must be a no-op, NOT free l_fresh!
    assert alloc.available_size() == 256 - 8 and alloc.phys_available_pages() == 64 - 2
    alloc.free(l_fresh)
    assert alloc.available_size() == 256 and alloc.phys_available_pages() == 64

    # Codex Sol guard 2: short prefill refused when fewer than W physical pages remain, and failed
    # alloc_device_buffer preserves staged logical_to_phys_page mappings intact.
    pool9 = OasisMHATokenToKVPool(cfg, num_pages=9, device="cpu")  # W=8, only 9 physical pages
    alloc9 = OasisTokenToKVPoolAllocator(logical_size=64, kvcache=pool9)
    l1 = alloc9.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([4]), torch.tensor([4]), torch.tensor([-1]), 4
    )
    assert l1 is not None
    kept1, surplus1 = alloc9.alloc_device_buffer(l1)
    assert len(kept1) == 8 and surplus1 == [] and alloc9.phys_available_pages() == 1
    # Second 1-page prompt needs W=8 pages to admit, only 1 free -> must refuse extend cleanly!
    l2 = alloc9.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([4]), torch.tensor([4]), torch.tensor([-1]), 4
    )
    assert l2 is None and alloc9.phys_available_pages() == 1
    # Direct alloc_device_buffer failure must NOT clear logical_to_phys_page mappings!
    l_raw = alloc9.alloc(4)
    assert l_raw is not None
    lp = int(l_raw[0].item()) // 4
    orig_phys = int(alloc9.logical_to_phys_page[lp].item())
    assert orig_phys > 0
    with pytest.raises(RuntimeError, match="not enough physical pages"):
        alloc9.alloc_device_buffer(l_raw)
    assert int(alloc9.logical_to_phys_page[lp].item()) == orig_phys
