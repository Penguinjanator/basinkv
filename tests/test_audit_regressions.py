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


# ---------------------------------------------------------------------------
# Codex Astra pre-release audit regressions (P1-1..P1-8, P2-1..P2-2)
# ---------------------------------------------------------------------------


def test_cuda_ext_cache_private_dir_and_symlink_rejection(tmp_path, monkeypatch):
    """P1-1: CUDA JIT extension cache enforces 0700 private dirs and refuses symlinks."""
    import stat
    from oasiskv._cuda_ext_cache import resolve_private_cuda_cache_dir

    base = tmp_path / "ext_cache"
    monkeypatch.setenv("OASISKV_CACHE_DIR", str(base))
    d = resolve_private_cuda_cache_dir("uva")
    assert d.is_dir()
    assert (d.stat().st_mode & 0o077) == 0

    # Symlink target must be rejected
    evil = tmp_path / "evil_real"
    evil.mkdir()
    link = base / "sphere"
    link.symlink_to(evil)
    with pytest.raises(PermissionError, match="symlink"):
        resolve_private_cuda_cache_dir("sphere")


def test_sparse_prefill_intra_block_token_causality():
    """P1-2: Perturbing query token 1 INSIDE query block 0 must leave query token 0's output bit-identical."""
    from oasiskv.sparse_prefill import (
        SparsePrefillConfig,
        block_sparse_prefill_attention,
        gather_union_kv,
        select_sparse_prefill_blocks,
    )
    from oasiskv.sphere_index_cuda import make_randomized_wht_signs, sphere_seal_blocks

    gen = torch.Generator().manual_seed(99)
    prior_len, chunk_len, h_q, h_kv, d, block = 512, 32, 4, 2, 64, 16
    q = torch.randn((chunk_len, h_q, d), generator=gen)
    k = torch.randn((prior_len + chunk_len, h_kv, d), generator=gen)
    v = torch.randn((prior_len + chunk_len, h_kv, d), generator=gen)
    signs = make_randomized_wht_signs(d)
    k_blks = k[:prior_len].transpose(0, 1).reshape(h_kv, prior_len // block, block, d)
    packed, scale, radii = sphere_seal_blocks(k_blks, signs, d // 4)

    cfg = SparsePrefillConfig(
        enabled=True, q_block_size=16, sink_tokens=16, local_window=32,
        topk_tokens=32, union_topk_tokens=48, dense_first_n_layers=0, min_context_for_sparse=1,
    )
    sel_a = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=d // 4)
    k_ua, v_ua = gather_union_kv(k, v, sel_a)
    out_a = block_sparse_prefill_attention(q, k_ua, v_ua, sel_a, k_chunk=k[prior_len:], v_chunk=v[prior_len:])

    # Perturb token 1 (strictly INSIDE query block 0 of size 16!)
    q_pert = q.clone()
    q_pert[1:] = -50.0 * q_pert[1:] + 7.0
    sel_b = select_sparse_prefill_blocks(q_pert, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=d // 4)
    k_ub, v_ub = gather_union_kv(k, v, sel_b)
    out_b = block_sparse_prefill_attention(q_pert, k_ub, v_ub, sel_b, k_chunk=k[prior_len:], v_chunk=v[prior_len:])

    torch.testing.assert_close(out_a[:1], out_b[:1], rtol=0.0, atol=0.0)


def test_vllm_and_sglang_prefix_cache_bypass_non_token_inputs(tmp_path):
    """P1-3: LoRA, multimodal, cache_salt, and input_embeds bypass BOTH prefix lookup and auto-save."""
    from types import SimpleNamespace
    from integrations.vllm.oasiskv_connector import OasisKVConnector

    # vLLM connector bypass checks
    assert OasisKVConnector._is_cacheable_request(SimpleNamespace(prompt_token_ids=[1, 2, 3]))
    assert not OasisKVConnector._is_cacheable_request(SimpleNamespace(lora_request=object()))
    assert not OasisKVConnector._is_cacheable_request(SimpleNamespace(cache_salt="tenant-a"))
    assert not OasisKVConnector._is_cacheable_request(SimpleNamespace(mm_features=[object()]))
    assert not OasisKVConnector._is_cacheable_request(SimpleNamespace(prompt_embeds=torch.zeros(2, 4)))

    # SGLang coordinator auto-cache bypass checks
    assert OasisKVCoordinator._is_cacheable_req(SimpleNamespace(input_embeds=None, positional_embed_overrides=None))
    assert not OasisKVCoordinator._is_cacheable_req(SimpleNamespace(input_embeds=torch.zeros(2, 4)))
    assert not OasisKVCoordinator._is_cacheable_req(SimpleNamespace(lora_path="/tmp/adapter"))
    assert not OasisKVCoordinator._is_cacheable_req(SimpleNamespace(cache_salt="salt-1"))
    assert not OasisKVCoordinator._is_cacheable_req(
        SimpleNamespace(multimodal_inputs=SimpleNamespace(contains_mm_input=lambda: True))
    )
    assert OasisKVCoordinator._is_cacheable_req(
        SimpleNamespace(multimodal_inputs=SimpleNamespace(contains_mm_input=lambda: False))
    )


def test_sglang_tp_pp_prefix_cache_isolation(tmp_path):
    """P1-4: SGLang TP/PP ranks get distinct NVMe subdirs and distinct model_id namespaces."""
    import json
    from integrations.sglang.oasiskv_coordinator import parse_prefix_cache_config

    cfg_json = json.dumps({"cache_mode": "mixed", "prefix_cache_dir": str(tmp_path)})
    c0, _, mid0 = parse_prefix_cache_config(cfg_json, model_id="Qwen3.8-27B", tp_rank=0, tp_size=2)
    c1, _, mid1 = parse_prefix_cache_config(cfg_json, model_id="Qwen3.8-27B", tp_rank=1, tp_size=2)
    assert c0 is not None and c1 is not None
    assert c0.nvme_dir != c1.nvme_dir
    assert "tp0_of_2" in str(c0.nvme_dir) and "tp1_of_2" in str(c1.nvme_dir)
    assert mid0 != mid1


def test_sglang_export_snapshot_flushes_decode_tail_and_scrubs_invalid_pages():
    """P1-5: Aligned decode export flushes live tail KV/scales, and exact export scrubs invalid slots & tail padding."""
    cfg = OasisConfig(
        num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=16, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="int8", index_quant="int8", kv_dtype=torch.float32,
        batch_size=2,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu")
    # Fill every physical page with sentinel 99.0 first to detect any unscrubbed stale page leakage!
    pool.k_buffer[0].fill_(99.0)
    pool.v_buffer[0].fill_(99.0)
    pool.bind_request(0, [1, 2, 3, 4])
    # Prefill 7 tokens (1 full block + 3 tail tokens), then decode token #8 to hit aligned boundary 8 (block 1 full).
    k7 = torch.full((7, 2, 16), 2.0)
    v7 = torch.full((7, 2, 16), 3.0)
    pool.commit_prefill_layer(0, 0, k7, v7)
    pool.seq_lens[0] = 7
    k8 = torch.full((1, 2, 16), 5.0)
    v8 = torch.full((1, 2, 16), 6.0)
    pool.append_decode_tokens(0, torch.tensor([0]), torch.tensor([7]), k8, v8)
    pool.seq_lens[0] = 8

    # Aligned export at seq_len=8 MUST have flushed token 7 (value 5.0 -> non-zero scale ~5/127) to host!
    snap_aligned = pool.export_snapshot(0, key="k8", model_id="m", align_to_block=True)
    assert snap_aligned.n_blocks == 2
    assert snap_aligned.host_k_scale is not None
    tok7_scale = float(snap_aligned.host_k_scale[0, 0, 1, 3, 0].item())
    assert tok7_scale > 0.03, f"unflushed decode tail scale was {tok7_scale}"

    # Exact export at seq_len=8 with sparse slots [1, 2] invalid (gpu_to_cpu < 0) MUST zero invalid pages (no 99.0!)
    snap_exact = pool.export_snapshot(0, key="s8", model_id="m", align_to_block=False, include_resident_exact=True)
    assert snap_exact.resident_exact is not None
    hot_k = snap_exact.resident_exact["hot_k"]
    g2c = snap_exact.resident_exact["gpu_to_cpu"]
    for s in range(cfg.resident_blocks):
        if bool((g2c[0, :, s] < 0).all().item()):
            assert float(hot_k[0, s].abs().max().item()) == 0.0, f"stale sentinel 99.0 leaked in invalid slot {s}"


def test_sglang_failed_restore_session_preserves_saved_session(tmp_path):
    """P1-6: Failed restore_session (e.g. model_id mismatch) must NOT delete the saved session."""
    from oasiskv.prefix_cache import OasisPrefixCache, PrefixCacheConfig

    cfg = OasisConfig(
        num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=16, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="none", kv_dtype=torch.float32, batch_size=2,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu")
    alloc = OasisTokenToKVPoolAllocator(logical_size=128, kvcache=pool)
    r2t = torch.zeros((2, 64), dtype=torch.int64)
    pc = OasisPrefixCache(PrefixCacheConfig(cache_mode="ram", ram_budget_bytes=16 << 20, nvme_dir=str(tmp_path)))
    coord_a = OasisKVCoordinator(pool, alloc, r2t, max_bs=2, prefix_cache=pc, prefix_cache_model_id="model-A")
    pool.bind_request(0, alloc._take(alloc.free_phys_pages, 4))
    pool.commit_prefill_layer(0, 0, torch.randn(12, 2, 16), torch.randn(12, 2, 16))
    pool.seq_lens[0] = 12
    coord_a.spill_session("sess-keep", 0)

    # Mismatched model_id fails validation -> saved session MUST still exist in cache!
    coord_b = OasisKVCoordinator(pool, alloc, r2t, max_bs=2, prefix_cache=pc, prefix_cache_model_id="model-B")
    with pytest.raises(ValueError):
        coord_b.restore_session("sess-keep", row=1, delete_after_restore=True)
    assert pc.peek_session("sess-keep") is not None

    # Now matching model_id succeeds and consumes the session cleanly.
    res = coord_a.restore_session("sess-keep", row=1, delete_after_restore=True)
    assert res is not None and res[0] == 12
    assert pc.peek_session("sess-keep") is None


def test_wht_dequant_validates_scale_shape_dtype_and_width():
    """P1-8: WHT-INT4 dequantization rejects wrong packed dtype, unsupported width, or mismatched scale shape."""
    from oasiskv.wht_int4_kv import dequantize_wht_int4_per_token, make_wht_kv_signs

    signs = make_wht_kv_signs(64)
    packed = torch.zeros((4, 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale shape"):
        dequantize_wht_int4_per_token(packed, torch.ones((2, 1)), signs, torch.float32)
    with pytest.raises(TypeError, match="uint8"):
        dequantize_wht_int4_per_token(packed.to(torch.int8), torch.ones((4, 1)), signs, torch.float32)
    with pytest.raises(ValueError, match="head_dim"):
        dequantize_wht_int4_per_token(torch.zeros((4, 10), dtype=torch.uint8), torch.ones((4, 1)), torch.ones(20), torch.float32)


def test_standalone_tiered_pool_rejects_wht_int4_and_preserves_local1_dense():
    """P2-1 & P2-2: Standalone TieredKVPool rejects unsupported wht_int4 and keeps history when local_blocks=1."""
    cfg_wht = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=64, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="wht_int4",
    )
    with pytest.raises(NotImplementedError, match="wht_int4"):
        TieredKVPool(cfg_wht, device="cpu")

    # local_blocks=1 inside dense budget (W=8 -> 32 tokens): appending 9 tokens must expose ALL 9 valid tokens!
    cfg_l1 = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=8, block_size=4,
        max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="none", kv_dtype=torch.float32,
    )
    pool = TieredKVPool(cfg_l1, device="cpu")
    for t in range(9):
        pool.append_token_layer(0, torch.full((1, 8), float(t + 1)), torch.full((1, 8), float(t + 1)))
    valid_blocks = set(pool.gpu_to_cpu[0, 0][pool.gpu_to_cpu[0, 0] >= 0].tolist())
    assert valid_blocks == {0, 1, 2}, f"local_blocks=1 dropped dense block: {valid_blocks}"


# ---------------------------------------------------------------------------
# Codex Sol follow-up hardening regressions (ancestors, partial hot slots,
# wired get_parallel(), kv_producer salt, concurrent NVMe restore/spill)
# ---------------------------------------------------------------------------


def test_cuda_ext_cache_rejects_writable_ancestor_and_uses_unpredictable_fallback(tmp_path, monkeypatch):
    """Sol P1-A: Rejects group/world-writable ancestors and avoids predictable `/tmp/oasiskv_cuda_ext_<uid>`."""
    import os
    import shutil
    import oasiskv._cuda_ext_cache as cec

    writable_parent = tmp_path / "world_writable"
    writable_parent.mkdir(mode=0o777)
    os.chmod(writable_parent, 0o777)
    monkeypatch.setenv("OASISKV_CACHE_DIR", str(writable_parent / "sub"))
    with pytest.raises(PermissionError, match="writable by group/others"):
        cec.resolve_private_cuda_cache_dir("uva")

    # Fallback when OASISKV_CACHE_DIR / XDG_CACHE_HOME unset and HOME unavailable uses random mkdtemp (0700)
    monkeypatch.delenv("OASISKV_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(cec.Path, "home", staticmethod(lambda: tmp_path / "missing_home"))
    monkeypatch.setattr(cec, "_FALLBACK_CACHE_ROOT", None)
    d = cec.resolve_private_cuda_cache_dir("uva")
    try:
        assert d.is_dir() and (d.stat().st_mode & 0o077) == 0
        assert (d.parent.stat().st_mode & 0o077) == 0
        assert d.parent.name != f"oasiskv_cuda_ext_{os.getuid()}"
    finally:
        shutil.rmtree(d.parent, ignore_errors=True)
        monkeypatch.setattr(cec, "_FALLBACK_CACHE_ROOT", None)


def test_sglang_export_snapshot_preserves_admitted_slot_and_scrubs_partial_head_slot():
    """Sol P1-B: Valid sparse slots with `_slot_valid_host[s]=False` survive, and invalid head in a mixed slot is zeroed."""
    cfg = OasisConfig(
        num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=16, block_size=4,
        max_seq_len=64, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="none", index_quant="none", kv_dtype=torch.float32,
        batch_size=2,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu")
    pool.k_buffer[0].fill_(77.0)
    pool.v_buffer[0].fill_(88.0)
    pool.bind_request(0, [1, 2, 3, 4])
    pool.commit_prefill_layer(0, 0, torch.full((12, 2, 16), 2.0), torch.full((12, 2, 16), 3.0))
    pool.seq_lens[0] = 12

    # Simulate GPU sparse admission writing head 0 ONLY into sparse slot 1 while `_slot_valid_host[0][1]` stays False!
    # Head 1 of slot 1 remains invalid (-1) with stale sentinel 77.0 / 88.0.
    hs = pool._hs(0)
    p1 = int(pool.block_table[0, 1].item())
    pool.k_buffer[0][p1, 0].fill_(11.0)
    pool.v_buffer[0][p1, 0].fill_(12.0)
    pool.k_buffer[0][p1, 1].fill_(77.0)
    pool.v_buffer[0][p1, 1].fill_(88.0)
    pool.gpu_to_cpu[0, hs.start + 0, 1] = 1
    pool.gpu_to_cpu[0, hs.start + 1, 1] = -1
    pool._slot_valid_host[0][1] = False

    snap = pool.export_snapshot(0, key="mixed_slot", model_id="m", align_to_block=False, include_resident_exact=True)
    assert snap.resident_exact is not None and snap.resident_meta is not None
    hot_k = snap.resident_exact["hot_k"]
    hot_v = snap.resident_exact["hot_v"]
    # Head 0 (valid!) MUST keep 11.0 / 12.0 even though `_slot_valid_host[0][1]` was False!
    assert float(hot_k[0, 1, 0].min().item()) == 11.0
    assert float(hot_v[0, 1, 0].min().item()) == 12.0
    # Head 1 (invalid!) MUST be zeroed in-place (NOT retain 77.0 / 88.0 from advanced-indexing copy bug!)
    assert float(hot_k[0, 1, 1].abs().max().item()) == 0.0
    assert float(hot_v[0, 1, 1].abs().max().item()) == 0.0
    assert snap.resident_meta["slot_valid"][1] is True


def test_sglang_wired_model_runner_passes_get_parallel_ranks(tmp_path):
    """Sol P1-C: Wired `maybe_init_oasiskv_coordinator` reads tp/pp rank & size from `get_parallel()`, not `self`."""
    import pathlib, sys
    from types import SimpleNamespace

    src_text = pathlib.Path("integrations/sglang/apply_wiring.py").read_text()
    start = src_text.index("    def maybe_init_oasiskv_coordinator(self):")
    end = src_text.index("    def maybe_init_hisparse_coordinator(self):", start)
    method_src = src_text[start:end].replace("    def ", "def ", 1)
    # Dedent 4 spaces
    method_src = "\n".join(line[4:] if line.startswith("    ") else line for line in method_src.splitlines())

    captured = {}

    class _FakeCoord:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_mod = SimpleNamespace(OasisKVCoordinator=_FakeCoord)
    old_mod = sys.modules.get("sglang.srt.managers.oasiskv_coordinator")
    sys.modules["sglang.srt.managers.oasiskv_coordinator"] = fake_mod  # type: ignore[assignment]
    try:
        ns = {
            "get_memory": lambda: SimpleNamespace(enable_oasiskv=True, oasiskv_config="{}"),
            "get_spec": lambda: SimpleNamespace(speculative_num_draft_tokens=0),
            "get_parallel": lambda: SimpleNamespace(tp_rank=2, tp_size=4, pp_rank=1, pp_size=2),
        }
        exec(method_src, ns)
        runner = SimpleNamespace(
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            token_to_kv_pool=object(),
            token_to_kv_pool_allocator=object(),
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros((2, 16), dtype=torch.int32)),
            model_config=SimpleNamespace(model_path="Qwen/Qwen3.8-27B"),
            # Deliberately omit self.tp_rank / self.tp_size / self.pp_rank / self.pp_size!
        )
        ns["maybe_init_oasiskv_coordinator"](runner)
    finally:
        if old_mod is None:
            sys.modules.pop("sglang.srt.managers.oasiskv_coordinator", None)
        else:
            sys.modules["sglang.srt.managers.oasiskv_coordinator"] = old_mod

    assert captured["tp_rank"] == 2 and captured["tp_size"] == 4
    assert captured["pp_rank"] == 1 and captured["pp_size"] == 2


def test_vllm_kv_producer_skips_save_for_salted_request(tmp_path):
    """Sol P1-E: `kv_producer` classifies full request BEFORE `_can_read` check and never saves salted KV."""
    from types import SimpleNamespace
    from integrations.vllm.oasiskv_connector import OasisKVConnector

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="Qwen/Qwen3-8B",
            dtype=torch.float16,
            hf_config=SimpleNamespace(num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16),
        ),
        cache_config=SimpleNamespace(block_size=4, cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, rank=0),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer",
            kv_connector_extra_config={
                "cache_mode": "mixed",
                "pcie_quant": "int8",
                "prefix_cache_dir": str(tmp_path),
                "prefix_cache_ram_gb": 0.05,
                "prefix_cache_nvme_gb": 0.1,
                "prefix_cache_min_blocks": 2,
            },
        ),
    )
    conn = OasisKVConnector(vllm_cfg, role="scheduler")
    assert conn._config_sig["vllm_connector"] == "okvp1_kv_v2"
    assert conn._can_read is False and conn._can_write is True

    # Full scheduler request carries `cache_salt`, whereas `NewRequestData` drops it!
    full_req = SimpleNamespace(
        request_id="req-salted",
        prompt_token_ids=list(range(16)),
        cache_salt="tenant-secret",
    )
    n_matched, is_async = conn.get_num_new_matched_tokens(full_req, num_computed_tokens=0)
    assert n_matched == 0 and is_async is False

    new_req_data = SimpleNamespace(
        req_id="req-salted",
        prompt_token_ids=list(range(16)),
        block_ids=[0, 1, 2, 3],
        num_computed_tokens=0,
    )
    sched_out = SimpleNamespace(
        scheduled_new_reqs=[new_req_data],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"req-salted": 16},
    )
    meta = conn.build_connector_meta(sched_out)
    assert meta.saves == [], f"kv_producer must not save salted request, got {meta.saves}"


def test_nvme_session_exclusive_claim_and_concurrent_spill_safety(tmp_path):
    """Sol P1-D & P2-A: Concurrent consuming restores are exclusive, newer NVMe spills survive stale commits, no `_entry_gen` leak."""
    from oasiskv.prefix_cache import OasisKVSnapshot, OasisPrefixCache, PrefixCacheConfig, build_config_sig

    cfg = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=8, block_size=4,
        max_seq_len=32, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="none", index_quant="none", kv_dtype=torch.float32,
    )
    pc = OasisPrefixCache(
        PrefixCacheConfig(cache_mode="nvme", nvme_dir=str(tmp_path), nvme_budget_bytes=16 << 20, fsync_nvme=False)
    )
    assert not hasattr(pc, "_entry_gen")

    def _make_snap(val: float) -> OasisKVSnapshot:
        return OasisKVSnapshot(
            key="sess-race",
            seq_len=8,
            n_blocks=2,
            config_sig=build_config_sig(cfg, model_id="m"),
            host_k=torch.full((1, 1, 2, 4, 8), val),
            host_v=torch.full((1, 1, 2, 4, 8), val),
            index_tensors={"k_min": torch.zeros((1, 1, 2, 8)), "k_max": torch.zeros((1, 1, 2, 8))},
            kind="session",
        )

    dst = pc.spill_session("sess-race", _make_snap(1.0))
    assert dst is not None and dst.exists()

    # 1. Exclusive claim: second concurrent consuming restore returns None while first is in flight.
    claim1 = pc.begin_session_restore("sess-race", consume=True)
    assert claim1 is not None and float(claim1.snap.host_k[0, 0, 0, 0, 0].item()) == 1.0
    assert pc.begin_session_restore("sess-race", consume=True) is None

    # 2. Abort releases claim and preserves session intact.
    pc.abort_session_restore(claim1)
    claim2 = pc.begin_session_restore("sess-race", consume=True)
    assert claim2 is not None

    # 3. A newer spill arrives while `claim2` is in flight: committing `claim2` must return False and preserve the new file!
    pc.spill_session("sess-race", _make_snap(2.0))
    assert pc.commit_session_restore(claim2) is False
    assert dst.exists()

    # 4. Restoring now returns the newer spill (2.0), and committing deletes it cleanly.
    claim3 = pc.begin_session_restore("sess-race", consume=True)
    assert claim3 is not None and float(claim3.snap.host_k[0, 0, 0, 0, 0].item()) == 2.0
    assert pc.commit_session_restore(claim3) is True
    assert not dst.exists()
    assert pc.begin_session_restore("sess-race", consume=True) is None
    assert len(pc._ram_gen) == len(pc._ram) == 0


def test_load_verified_cuda_cdll_distinct_libraries_in_same_process(tmp_path):
    """Sol P1-1: Loading two distinct `.so` libraries in one process returns two distinct handles & symbols."""
    import os
    import shutil
    import subprocess
    from oasiskv._cuda_ext_cache import load_verified_cuda_cdll

    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler unavailable")

    d = tmp_path / "priv_libs"
    d.mkdir(mode=0o700)
    os.chmod(d, 0o700)
    so1, so2 = d / "lib_one.so", d / "lib_two.so"
    c1, c2 = d / "one.c", d / "two.c"
    c1.write_text("int get_val(void) { return 101; }\n")
    c2.write_text("int get_val(void) { return 202; }\n")
    subprocess.run([cc, "-shared", "-fPIC", str(c1), "-o", str(so1)], check=True)
    subprocess.run([cc, "-shared", "-fPIC", str(c2), "-o", str(so2)], check=True)
    os.chmod(so1, 0o700)
    os.chmod(so2, 0o700)

    lib1 = load_verified_cuda_cdll(so1)
    lib2 = load_verified_cuda_cdll(so2)
    assert lib1._handle != lib2._handle
    assert lib1.get_val() == 101
    assert lib2.get_val() == 202


def test_nvme_restore_pins_inode_across_concurrent_spill_and_releases_claim_on_alloc_error(tmp_path, monkeypatch):
    """Sol P1-2 & P2: In-flight restore pins gen-1 fd across concurrent gen-2 spill; alloc error never strands claim."""
    from oasiskv.prefix_cache import OasisKVSnapshot, OasisPrefixCache, PrefixCacheConfig, build_config_sig

    cfg = OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=8, block_size=4,
        max_seq_len=32, resident_tokens=16, sink_blocks=1, local_blocks=1,
        transfer_cap_c=1, pcie_quant="none", index_quant="none", kv_dtype=torch.float32,
        batch_size=2,
    )
    pc = OasisPrefixCache(
        PrefixCacheConfig(cache_mode="nvme", nvme_dir=str(tmp_path), nvme_budget_bytes=16 << 20, fsync_nvme=False)
    )

    def _make_snap(val: float) -> OasisKVSnapshot:
        return OasisKVSnapshot(
            key="sess-pin",
            seq_len=8,
            n_blocks=2,
            config_sig=build_config_sig(cfg, model_id="m"),
            host_k=torch.full((1, 1, 2, 4, 8), val),
            host_v=torch.full((1, 1, 2, 4, 8), val),
            index_tensors={"k_min": torch.zeros((1, 1, 2, 8)), "k_max": torch.zeros((1, 1, 2, 8))},
            kind="session",
        )

    pc.spill_session("sess-pin", _make_snap(1.0))

    # Interleave gen-2 spill AFTER gen-1 fd was opened under lock, BEFORE reading payload!
    orig_load_file = OasisKVSnapshot.load_okvp1_file
    observed_vals: list[float] = []
    injected = {"done": False}

    def _interleaved_load(cls, f, *, source_name="<fd>", verify_crc=True):
        if not injected["done"]:
            injected["done"] = True
            pc.spill_session("sess-pin", _make_snap(2.0))
        snap = orig_load_file.__func__(cls, f, source_name=source_name, verify_crc=verify_crc)
        observed_vals.append(float(snap.host_k[0, 0, 0, 0, 0].item()))
        return snap

    monkeypatch.setattr(OasisKVSnapshot, "load_okvp1_file", classmethod(_interleaved_load))
    # Gen-1 restore MUST have read gen-1's pinned inode (1.0, NOT 2.0!) and return None because gen-2 superseded it.
    res1 = pc.begin_session_restore("sess-pin", consume=True)
    assert observed_vals == [1.0], f"pinned fd read wrong generation: {observed_vals}"
    assert res1 is None

    # Now gen-2 MUST still be intact and exclusively claimable.
    monkeypatch.undo()
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu")
    alloc = OasisTokenToKVPoolAllocator(logical_size=128, kvcache=pool)
    r2t = torch.zeros((2, 32), dtype=torch.int64)
    coord = OasisKVCoordinator(pool, alloc, r2t, max_bs=2, prefix_cache=pc, prefix_cache_model_id="m")

    # Simulate alloc_restored_prefix raising -> claim MUST be aborted in finally!
    orig_alloc = alloc.alloc_restored_prefix
    monkeypatch.setattr(alloc, "alloc_restored_prefix", lambda _n: (_ for _ in ()).throw(RuntimeError("oom")))
    with pytest.raises(RuntimeError, match="oom"):
        coord.restore_session("sess-pin", row=0, delete_after_restore=True)

    # Next consuming restore MUST succeed cleanly (claim was NOT stranded!) and restore gen-2 (2.0).
    monkeypatch.setattr(alloc, "alloc_restored_prefix", orig_alloc)

    # Also check P2-1: transient RuntimeError inside NVMe load releases claim and preserves file.
    def _boom_load(cls, f, *, source_name="<fd>", verify_crc=True):
        raise RuntimeError("transient-oom")

    monkeypatch.setattr(OasisKVSnapshot, "load_okvp1_file", classmethod(_boom_load))
    with pytest.raises(RuntimeError, match="transient-oom"):
        pc.begin_session_restore("sess-pin", consume=True)
    monkeypatch.undo()

    # Also check P2-2: tensor construction failure inside alloc_restored_prefix rolls back both free lists.
    before_l, before_p = len(alloc.free_logical_pages), len(alloc.free_phys_pages)
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("tensor-oom")))
    with pytest.raises(RuntimeError, match="tensor-oom"):
        alloc.alloc_restored_prefix(8)
    monkeypatch.undo()
    assert (len(alloc.free_logical_pages), len(alloc.free_phys_pages)) == (before_l, before_p)

    out = coord.restore_session("sess-pin", row=0, delete_after_restore=True)
    assert out is not None and out[0] == 8
    assert float(pool.host_k[0, 0, 0, 0, 0, 0].item()) == 2.0
