"""Unit & invariant tests for the OasisKV lookahead sparse KV engine."""

import math
import pytest
import torch
import torch.nn.functional as F

from oasiskv import (
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    delta_select_and_evict,
    quest_score_blocks,
    sparse_working_set_attention,
)


def _dense_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Reference dense GQA attention. q: (Q, H_q, D), k/v: (H_kv, S, D)."""
    squeeze = q.ndim == 2
    q_3d = q.unsqueeze(0) if squeeze else q
    _, h_q, d = q_3d.shape
    h_kv = k.shape[0]
    g = h_q // h_kv
    k_exp = k.unsqueeze(1).expand(h_kv, g, -1, d).reshape(1, h_q, -1, d)
    v_exp = v.unsqueeze(1).expand(h_kv, g, -1, d).reshape(1, h_q, -1, d)
    q_sdpa = q_3d.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q_sdpa, k_exp, v_exp, scale=1.0 / math.sqrt(d))
    out = out.squeeze(0).transpose(0, 1)
    return out.squeeze(0) if squeeze else out


def test_quest_score_is_exact_upper_bound():
    torch.manual_seed(0)
    h_kv, g, n_blk, B, D = 4, 2, 32, 16, 64
    h_q = h_kv * g
    k = torch.randn(h_kv, n_blk, B, D)
    k_min = k.amin(dim=2)
    k_max = k.amax(dim=2)
    q = torch.randn(h_q, D)

    quest_scores = quest_score_blocks(q, k_min, k_max, num_valid_blocks=n_blk, gqa_reduce="max")

    # Compute true max dot product over every token and every query head in each GQA group
    q_g = q.view(h_kv, g, 1, 1, D)
    k_g = k.unsqueeze(1)  # (H_kv, 1, N, B, D)
    true_max = (q_g * k_g).sum(dim=-1).amax(dim=(1, 3))  # (H_kv, N)

    assert torch.all(quest_scores >= true_max - 1e-4), "Quest score must upper-bound all token dot products"

    # Also verify exact algebraic match against naive coordinate-wise max
    naive = torch.maximum(q_g.squeeze(3) * k_min.unsqueeze(1), q_g.squeeze(3) * k_max.unsqueeze(1)).sum(-1).amax(dim=1)
    assert torch.allclose(quest_scores, naive, atol=1e-4)


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_dense_regime_exact_parity_through_token_growth(pcie_quant):
    """While seq_len <= resident_tokens, OasisKV must match dense attention even across block boundaries."""
    torch.manual_seed(7)
    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        max_seq_len=256,
        resident_tokens=64,  # 8 blocks total
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie_quant,
    )
    pool = TieredKVPool(cfg, device="cpu")
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)

    # Start with tiny prompt (10 tokens < sink+local) and grow all the way to 64 tokens
    init_len = 10
    full_k = [torch.randn(cfg.num_kv_heads, init_len, cfg.head_dim) for _ in range(cfg.num_layers)]
    full_v = [torch.randn(cfg.num_kv_heads, init_len, cfg.head_dim) for _ in range(cfg.num_layers)]
    for l in range(cfg.num_layers):
        pool.prefill_layer(l, full_k[l], full_v[l])
    pool.verify_invariants()
    assert not pool.is_sparse_active

    for step in range(1, 55):  # 10 + 54 = 64 tokens == resident_tokens
        for l in range(cfg.num_layers):
            kn = torch.randn(cfg.num_kv_heads, cfg.head_dim)
            vn = torch.randn(cfg.num_kv_heads, cfg.head_dim)
            full_k[l] = torch.cat([full_k[l], kn.unsqueeze(1)], dim=1)
            full_v[l] = torch.cat([full_v[l], vn.unsqueeze(1)], dim=1)
            pool.append_token_layer(l, kn, vn)

            # Test stacked [normal, draft] queries
            q = torch.randn(2, cfg.num_q_heads, cfg.head_dim)
            got = sparse_working_set_attention(q, pool, l)
            ref = _dense_gqa_attention(q, full_k[l], full_v[l])
            assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), f"Mismatch at step={step}, layer={l}"
            plan = coord.submit_lookahead(l, q[1], step=step)
            assert plan is None

    pool.verify_invariants()
    assert pool.seq_len == 64


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_sparse_lookahead_recovers_needle_block_within_cap(pcie_quant):
    """Needle planted far outside resident window must be prefetched via lookahead within cap C."""
    torch.manual_seed(42)
    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        max_seq_len=1024,
        resident_tokens=64,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie_quant,
    )
    pool = TieredKVPool(cfg, device="cpu")
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)

    # 320 tokens = 40 blocks >> 8 resident blocks
    S = 320
    needle_block = 5  # far in the middle of history, NOT in sink (0) or initial local/sparse seed (33..39)
    needle_key = torch.ones(cfg.head_dim) * 4.0
    needle_val = torch.linspace(-2.0, 2.0, cfg.head_dim)

    full_k = []
    full_v = []
    for l in range(cfg.num_layers):
        k = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.25
        v = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.25
        # Plant strong needle in block 5 for head 0, and block 12 for head 1 (head-wise divergence!)
        k[0, needle_block * 8 + 3] = needle_key
        v[0, needle_block * 8 + 3] = needle_val
        k[1, 12 * 8 + 2] = -needle_key
        v[1, 12 * 8 + 2] = -needle_val
        full_k.append(k)
        full_v.append(v)
        pool.prefill_layer(l, k, v)

    pool.verify_invariants()
    assert pool.is_sparse_active
    assert int(pool.cpu_to_gpu[0, 0, needle_block]) == -1  # initially nonresident
    assert int(pool.cpu_to_gpu[0, 1, 12]) == -1

    # Step 1: submit lookahead query targeting head-0 needle (block 5) & head-1 needle (block 12)
    q_lookahead = torch.zeros(cfg.num_q_heads, cfg.head_dim)
    q_lookahead[0:2] = needle_key  # GQA group 0 -> head 0
    q_lookahead[2:4] = -needle_key  # GQA group 1 -> head 1

    for l in range(cfg.num_layers):
        plan = coord.submit_lookahead(l, q_lookahead, step=1)
        assert plan is not None
        # Cap C=2 per head -> at most 2 * 2 = 4 transfers per layer
        assert plan.admitted <= cfg.transfer_cap_c * cfg.num_kv_heads
        assert int(pool.cpu_to_gpu[l, 0, needle_block]) >= cfg.sparse_slot_start
        assert int(pool.cpu_to_gpu[l, 1, 12]) >= cfg.sparse_slot_start

    pool.verify_invariants()

    # Step 2: attention with q_lookahead should closely match full dense attention!
    for l in range(cfg.num_layers):
        got = sparse_working_set_attention(q_lookahead, pool, l)
        ref = _dense_gqa_attention(q_lookahead, full_k[l], full_v[l])
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        min_cos = 0.995 if pcie_quant == "none" else 0.99
        assert cos > min_cos, f"Expected high cosine parity after needle prefetch, got {cos:.5f}"

    # Verify sink block 0 and local window blocks were NEVER evicted
    for l in range(cfg.num_layers):
        for h in range(cfg.num_kv_heads):
            assert int(pool.gpu_to_cpu[l, h, 0]) == 0
            for lb in pool.local_window_cpu_blocks():
                assert int(pool.cpu_to_gpu[l, h, lb]) >= cfg.local_slot_start


def test_delta_selection_respects_cap_and_lrs_order():
    h_kv, w_res, max_blks = 1, 6, 20
    sink, local_start = 1, 4  # sparse slots: 1, 2, 3
    gpu_to_cpu = torch.tensor([[0, 5, 6, 7, 18, 19]], dtype=torch.int64)
    cpu_to_gpu = torch.full((1, max_blks), -1, dtype=torch.int64)
    for s, c in enumerate(gpu_to_cpu[0].tolist()):
        cpu_to_gpu[0, c] = s
    # Slot 2 (blk 6) is oldest (step 1), slot 1 (blk 5) is step 3, slot 3 (blk 7) is step 2
    lrs = torch.tensor([[0, 3, 1, 2, 0, 0]], dtype=torch.int64)

    scores = torch.full((1, max_blks), -10.0)
    scores[0, 10] = 100.0  # miss #1 (highest)
    scores[0, 11] = 90.0   # miss #2
    scores[0, 5] = 80.0    # resident hit (slot 1)

    plan = delta_select_and_evict(
        scores=scores,
        gpu_to_cpu=gpu_to_cpu,
        cpu_to_gpu=cpu_to_gpu,
        last_selected_step=lrs,
        step=5,
        sink_blocks=sink,
        local_slot_start=local_start,
        local_cpu_blocks={18, 19},
        transfer_cap_c=1,
    )
    assert plan.cache_hits == 1
    assert plan.total_misses == 2
    assert plan.admitted == 1  # capped at C=1
    assert plan.src_cpu_blocks.tolist() == [10]  # highest-scoring miss admitted
    assert plan.dst_gpu_slots.tolist() == [2]    # oldest non-predicted LRS slot (step 1) evicted
    assert int(lrs[0, 1]) == 5                   # resident hit timestamp refreshed


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_appended_blocks_flush_evict_and_refetch_from_cpu(pcie_quant):
    """Newly decoded tokens in a partial block must flush at block completion, survive eviction, and re-fetch cleanly."""
    torch.manual_seed(123)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        max_seq_len=512,
        resident_tokens=64,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie_quant,
    )
    pool = TieredKVPool(cfg, device="cpu")
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)

    # Start mid-block (163 % 8 = 3, block 20 is partial) well inside sparse regime (21 > 8 blocks)
    S = 163
    full_k = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.2
    full_v = torch.randn(cfg.num_kv_heads, S, cfg.head_dim) * 0.2
    pool.prefill_layer(0, full_k, full_v)
    assert pool.is_sparse_active

    needle_blk = S // cfg.block_size  # block 20 (partial at prefill!)
    needle_key = torch.ones(cfg.head_dim) * 5.0
    needle_val = torch.linspace(-3.0, 3.0, cfg.head_dim)

    # Append 30 more tokens: needle goes into block 20 (offset 5), then block 20 completes at offset 7,
    # flushes to CPU RAM, rotates through the local ring, and gets evicted when blocks 22 & 23 arrive.
    for i in range(30):
        kn = torch.randn(cfg.num_kv_heads, cfg.head_dim) * 0.2
        vn = torch.randn(cfg.num_kv_heads, cfg.head_dim) * 0.2
        if i == 2:  # pos = 165 -> blk 20, off 5
            kn[0] = needle_key
            vn[0] = needle_val
            kn[1] = -needle_key
            vn[1] = -needle_val
        full_k = torch.cat([full_k, kn.unsqueeze(1)], dim=1)
        full_v = torch.cat([full_v, vn.unsqueeze(1)], dim=1)
        pool.append_token_layer(0, kn, vn)

    pool.verify_invariants()
    # Block 20 must have been rotated out of the local window and evicted from GPU!
    assert int(pool.cpu_to_gpu[0, 0, needle_blk]) == -1
    assert int(pool.cpu_to_gpu[0, 1, needle_blk]) == -1

    # Now issue a lookahead query targeting the decoded needle in block 20 -> must re-fetch from CPU!
    q_look = torch.zeros(cfg.num_q_heads, cfg.head_dim)
    q_look[0:2] = needle_key
    q_look[2:4] = -needle_key
    plan = coord.submit_lookahead(0, q_look, step=1)
    assert plan is not None and plan.admitted >= 2
    assert int(pool.cpu_to_gpu[0, 0, needle_blk]) >= cfg.sparse_slot_start
    assert int(pool.cpu_to_gpu[0, 1, needle_blk]) >= cfg.sparse_slot_start

    got = sparse_working_set_attention(q_look, pool, 0)
    ref = _dense_gqa_attention(q_look, full_k, full_v)
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    min_cos = 0.995 if pcie_quant == "none" else 0.99
    assert cos > min_cos, f"Expected high parity after re-fetching decoded block, got {cos:.5f}"
    pool.verify_invariants()


@pytest.mark.parametrize("seq_len", [37, 163])  # tests both dense (<=64) and sparse (>64) regimes
def test_extra_causal_speculative_verification_parity(seq_len):
    """Stacked [normal, draft_1..3] attention with extra_causal=True must match exact step-by-step causal attention."""
    torch.manual_seed(99)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        block_size=8,
        max_seq_len=256,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant="none",
    )
    pool = TieredKVPool(cfg, device="cpu")
    k_init = torch.randn(cfg.num_kv_heads, seq_len, cfg.head_dim)
    v_init = torch.randn(cfg.num_kv_heads, seq_len, cfg.head_dim)
    pool.prefill_layer(0, k_init, v_init)

    # Appended confirmed token x0 + 3 speculative draft tokens [d1, d2, d3]
    gamma = 3
    q_stack = torch.randn(1 + gamma, cfg.num_q_heads, cfg.head_dim)
    k_stack = torch.randn(cfg.num_kv_heads, 1 + gamma, cfg.head_dim)
    v_stack = torch.randn(cfg.num_kv_heads, 1 + gamma, cfg.head_dim)

    pool.append_token_layer(0, k_stack[:, 0, :], v_stack[:, 0, :])
    got = sparse_working_set_attention(
        q_stack,
        pool,
        0,
        extra_k=k_stack[:, 1:, :],
        extra_v=v_stack[:, 1:, :],
        extra_causal=True,
    )

    # Compare each row i against single-query attention over pool + extra[:i]
    for i in range(1 + gamma):
        ek = k_stack[:, 1 : 1 + i, :] if i > 0 else None
        ev = v_stack[:, 1 : 1 + i, :] if i > 0 else None
        ref_i = sparse_working_set_attention(q_stack[i], pool, 0, extra_k=ek, extra_v=ev, extra_causal=False)
        assert torch.allclose(got[i], ref_i, atol=1e-5, rtol=1e-5), f"Causal mismatch at row {i} (seq_len={seq_len})"


def test_int8_near_zero_scale_roundtrip_and_flush_tail():
    """Near-zero KV tokens must not underflow FP16 INT8 scales to zero, and flush_tail_to_cpu publishes partial blocks."""
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=16,
        block_size=8,
        max_seq_len=128,
        resident_tokens=32,
        sink_blocks=1,
        local_blocks=1,
        transfer_cap_c=1,
        kv_dtype=torch.float32,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    k0 = torch.zeros(1, 16)
    v0 = torch.full((1, 16), 1e-7)
    pool.append_token_layer(0, k0, v0)
    pool.flush_tail_to_cpu(0)
    assert pool.cpu_k_scale is not None and pool.cpu_v_scale is not None
    assert pool.cpu_k_scale.dtype == torch.float32
    assert float(pool.cpu_k_scale[0, 0, 0, 0, 0].item()) > 0.0
    assert float(pool.cpu_v_scale[0, 0, 0, 0, 0].item()) > 0.0
    assert torch.all(pool.cpu_k[0, 0, 0, 0] == 0)
    # With FP32 scales (min=1e-7), v0=1e-7 reconstructs cleanly instead of underflowing to NaN
    v_rec = pool.cpu_v[0, 0, 0, 0].float() * pool.cpu_v_scale[0, 0, 0, 0, 0]
    assert torch.isfinite(v_rec).all() and torch.allclose(v_rec, v0[0], atol=1e-6)


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_batched_heterogeneous_multi_request_isolation(pcie_quant):
    """Multiple concurrent requests with different lengths & needles must prefetch independently with zero interference."""
    torch.manual_seed(2026)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        max_seq_len=512,
        resident_tokens=64,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie_quant,
        batch_size=3,
    )
    pool = TieredKVPool(cfg, device="cpu")
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)

    # Heterogeneous ragged prompt lengths & unique needle blocks per request
    req_lens = [160, 179, 205]
    needle_blks = [3, 9, 14]
    full_k, full_v, needle_keys = [], [], []

    for r, (s_len, n_blk) in enumerate(zip(req_lens, needle_blks)):
        k = torch.randn(cfg.num_kv_heads, s_len, cfg.head_dim) * 0.2
        v = torch.randn(cfg.num_kv_heads, s_len, cfg.head_dim) * 0.2
        nk = torch.zeros(cfg.head_dim)
        nk[r * 8 : (r + 1) * 8] = 5.0
        nv = torch.linspace(-2.0 + r, 2.0 + r, cfg.head_dim)
        k[0, n_blk * 8 + 2] = nk
        v[0, n_blk * 8 + 2] = nv
        full_k.append(k)
        full_v.append(v)
        needle_keys.append(nk)
        pool.prefill_layer(0, k, v, req_idx=r)

    pool.verify_invariants()
    for r, n_blk in enumerate(needle_blks):
        q = torch.zeros(cfg.num_q_heads, cfg.head_dim)
        q[:2] = needle_keys[r]
        plan = coord.submit_lookahead(0, q, step=1, req_idx=r)
        assert plan is not None and plan.admitted >= 1
        h0 = r * cfg.num_kv_heads
        assert int(pool.cpu_to_gpu[0, h0, n_blk]) >= cfg.sparse_slot_start
        got = sparse_working_set_attention(q, pool, 0, req_idx=r)
        ref = _dense_gqa_attention(q, full_k[r], full_v[r])
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        min_cos = 0.995 if pcie_quant == "none" else 0.99
        assert cos > min_cos, f"Req {r} needle parity failed: cos={cos:.5f}"

    pool.verify_invariants()


def test_bf16_int8_large_magnitude_no_nan():
    """BF16 values exceeding FP16 scale range (>8.32e6) must not overflow INT8 scales to Inf/NaN."""
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=16,
        block_size=4,
        max_seq_len=64,
        resident_tokens=32,
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.bfloat16,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cpu")
    k = torch.randn(2, 48, 16, dtype=torch.bfloat16)
    v = torch.randn(2, 48, 16, dtype=torch.bfloat16)
    # Inject BF16 outlier > 8.32e6 (which overflows FP16 scale absmax/127 > 65504) alongside zero
    k[0, 16, :] = 0.0
    k[0, 16, 0] = torch.tensor(8_388_608.0, dtype=torch.bfloat16)
    v[0, 16, :] = 0.0
    v[0, 16, 0] = torch.tensor(-8_388_608.0, dtype=torch.bfloat16)

    pool.prefill_layer(0, k, v)
    assert pool.cpu_k_scale is not None and pool.cpu_v_scale is not None
    assert pool.cpu_k_scale.dtype == torch.float32
    assert torch.isfinite(pool.cpu_k_scale[0, :, :12]).all()
    assert torch.isfinite(pool.cpu_v_scale[0, :, :12]).all()

    src_blocks = torch.tensor([[4], [4]], dtype=torch.int64)
    dst_slots = torch.tensor([[1], [1]], dtype=torch.int64)
    valid = torch.tensor([[True], [True]], dtype=torch.bool)
    pool.fetch_blocks_uva(0, src_blocks, dst_slots, valid)

    rec_k = pool.gpu_k[0, 0, 1, 0]
    rec_v = pool.gpu_v[0, 0, 1, 0]
    assert torch.isfinite(rec_k).all() and torch.isfinite(rec_v).all()
    assert abs(float(rec_k[0].item()) - 8_388_608.0) / 8_388_608.0 < 0.02
    assert abs(float(rec_v[0].item()) + 8_388_608.0) / 8_388_608.0 < 0.02
    assert float(rec_k[1].item()) == 0.0


def test_propagate_successor_scores_one_hop_and_invariants():
    from oasiskv.selector import propagate_successor_scores

    neg_inf = float("-inf")
    flt_min = -torch.finfo(torch.float32).max
    raw = torch.tensor(
        [
            # sink(-inf), elig low, peak(50.0), low(1.0), low(2.0), local(-inf), nan, low(0.0)
            [neg_inf, 0.5, 50.0, 1.0, 2.0, neg_inf, float("nan"), 0.0],
            # -FLT_MAX must never underflow successor to -inf; large score >1e4 still strictly orders b > b+1
            [flt_min, flt_min, 50000.0, 10.0, 10.0, 5.0, neg_inf, 3.0],
        ],
        dtype=torch.float32,
    )
    out = propagate_successor_scores(raw)
    # Row 0: peak at idx 2 lifts idx 3 strictly below 50.0 and above 2.0, but NOT idx 4 (strictly 1-hop)
    assert out[0, 0].item() == neg_inf
    assert out[0, 1].item() == 0.5
    assert out[0, 2].item() == 50.0
    assert 49.99 < out[0, 3].item() < 50.0
    assert out[0, 4].item() == 2.0  # 1-hop only, no transitive smearing
    assert out[0, 5].item() == neg_inf  # ineligible local block never promoted
    assert torch.isnan(out[0, 6]).item()  # NaN never promoted
    assert out[0, 7].item() == 0.0  # NaN never contaminates successor

    # Row 1: -FLT_MAX stays finite; 50000.0 strictly beats its lifted successor (nextafter ULP > 1e-4)
    assert torch.isfinite(out[1, 1]).item() and out[1, 1].item() == flt_min
    assert out[1, 2].item() == 50000.0
    assert out[1, 3].item() < out[1, 2].item() and out[1, 3].item() > 49999.0
    assert out[1, 4].item() == 10.0  # 1-hop only
    assert out[1, 5].item() < 10.0 and out[1, 5].item() > 9.99  # lifted by idx 4 (10.0)
    assert out[1, 6].item() == neg_inf  # ineligible block stays -inf
    assert out[1, 7].item() == 3.0  # -inf at idx 6 does not overwrite idx 7

    # In-place matches out-of-place bit-for-bit
    inp = raw.clone()
    ret = propagate_successor_scores(inp, in_place=True)
    assert ret.data_ptr() == inp.data_ptr()
    torch.testing.assert_close(inp, out, equal_nan=True)

    # Edge case: +inf predecessor must NOT promote successor (matches CUDA isfinite(prev) parity)
    pos_inf = torch.tensor([[float("inf"), 1.0, 0.5]], dtype=torch.float32)
    out_inf = propagate_successor_scores(pos_inf)
    assert out_inf[0, 0].item() == float("inf")
    assert out_inf[0, 1].item() == 1.0
    assert 0.99 < out_inf[0, 2].item() < 1.0

    # Edge case: M <= 1 is a no-op
    tiny = torch.tensor([[3.5]], dtype=torch.float32)
    torch.testing.assert_close(propagate_successor_scores(tiny), tiny)


def test_successor_cofetch_admits_block_and_successor_together():
    """When block b scores highest on an induction cue, b+1 is co-fetched in the same lookahead step."""
    from oasiskv.pipeline import AsyncPrefetchCoordinator

    for cofetch in (True, False):
        cfg = OasisConfig(
            num_layers=1,
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=16,
            block_size=4,
            max_seq_len=128,
            resident_tokens=32,  # W=8: 1 sink + 5 sparse + 2 local
            sink_blocks=1,
            local_blocks=2,
            transfer_cap_c=2,
            kv_dtype=torch.float32,
            pcie_quant="none",
            successor_cofetch=cofetch,
        )
        pool = TieredKVPool(cfg, device="cpu")
        k = torch.zeros(1, 64, 16, dtype=torch.float32)
        v = torch.zeros(1, 64, 16, dtype=torch.float32)
        # Put a strong key match ONLY in block 4 (tokens 16..19); block 5 (tokens 20..23) is orthogonal/zero.
        k[0, 16:20, 0] = 10.0
        # Put moderately strong distractors in blocks 7, 8, 9, 10, 11 so block 5 would lose Top-5 without co-fetch.
        for blk in (7, 8, 9, 10, 11):
            k[0, blk * 4 : (blk + 1) * 4, 0] = 3.0
        pool.prefill_layer(0, k, v)
        # Force blocks 4 and 5 out of sparse slots by clearing sparse slots to empty
        pool.gpu_to_cpu[0, 0, cfg.sink_blocks : cfg.local_slot_start] = -1
        pool.cpu_to_gpu[0, 0, cfg.sink_blocks : 14] = -1

        coord = AsyncPrefetchCoordinator(pool)
        q = torch.zeros(2, 16, dtype=torch.float32)
        q[:, 0] = 1.0
        plan = coord.submit_lookahead(0, q, step=1)
        assert plan is not None
        admitted = set(plan.src_cpu_blocks[0][plan.admit_valid[0]].tolist())
        assert 4 in admitted
        if cofetch:
            assert 5 in admitted, f"expected b+1=5 co-fetched with b=4, got {admitted}"
        else:
            assert 5 not in admitted, f"did not expect b+1=5 without co-fetch, got {admitted}"
