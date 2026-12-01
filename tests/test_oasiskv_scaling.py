"""Scaling-ceiling tests: INT8 Quest page index, block_size=32, and lazy/chunked host KV pool."""

import math

import pytest
import torch
import torch.nn.functional as F

from oasiskv import (
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    quest_score_blocks,
    sparse_working_set_attention,
)


def _dense_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h_q, d = q.shape
    h_kv = k.shape[0]
    g = h_q // h_kv
    k_exp = k.unsqueeze(1).expand(h_kv, g, -1, d).reshape(1, h_q, -1, d)
    v_exp = v.unsqueeze(1).expand(h_kv, g, -1, d).reshape(1, h_q, -1, d)
    out = F.scaled_dot_product_attention(q.unsqueeze(0).unsqueeze(2), k_exp, v_exp, scale=1.0 / math.sqrt(d))
    return out.squeeze(0).squeeze(1)


def _cfg(**kw) -> OasisConfig:
    base = dict(
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        block_size=8,
        max_seq_len=1024,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
    )
    base.update(kw)
    return OasisConfig(**base)


def _true_block_minmax(k: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    h, s, d = k.shape
    nb = (s + block_size - 1) // block_size
    mins, maxs = [], []
    for b in range(nb):
        seg = k[:, b * block_size : (b + 1) * block_size].float()
        mins.append(seg.amin(dim=1))
        maxs.append(seg.amax(dim=1))
    return torch.stack(mins, 1), torch.stack(maxs, 1)


# ---------------------------------------------------------------------------- config


def test_config_validation():
    with pytest.raises(ValueError):
        _cfg(index_quant="int4")
    with pytest.raises(ValueError):
        _cfg(cpu_chunk_blocks=0)
    assert _cfg().index_quant == "none" and _cfg().lazy_cpu_alloc is False


# ---------------------------------------------------------------------------- INT8 Quest index


@pytest.mark.parametrize("kv_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("block_size", [16, 32])
def test_int8_index_is_conservative_upper_bound(kv_dtype, block_size):
    """Dequantized INT8 box must contain the exact box, so Quest scores still upper-bound every q.k."""
    torch.manual_seed(1)
    cfg = _cfg(block_size=block_size, resident_tokens=8 * block_size, kv_dtype=kv_dtype, index_quant="int8",
               head_dim=64, max_seq_len=40 * block_size)
    pool = TieredKVPool(cfg)
    S = 37 * block_size + 5  # partial last block
    k = torch.randn(2, S, 64)
    k[:, :, 3] *= 40.0  # heavy outlier channel
    k = k.to(kv_dtype)
    pool.prefill_layer(0, k, torch.randn(2, S, 64).to(kv_dtype))

    nb = pool.num_logical_blocks_for_layer(0)
    tmin, tmax = _true_block_minmax(k, block_size)
    dmin, dmax = pool.dequantized_index(0)
    tol = 1e-5 * tmax.abs().amax()
    assert torch.all(dmin[:, :nb] <= tmin + tol)
    assert torch.all(dmax[:, :nb] >= tmax - tol)
    # Quantization slack bounded by one step (scale) per channel
    step_max = pool.k_max_scale[0, :, :nb]
    assert torch.all(dmax[:, :nb] - tmax <= step_max + tol)

    q = torch.randn(cfg.num_q_heads, 64)
    scores = pool.quest_scores(q, 0, nb)
    qg = q.view(2, 2, 1, 1, 64)
    kb = F.pad(k.float(), (0, 0, 0, nb * block_size - S)).view(2, 1, nb, block_size, 64)
    dots = (qg * kb).sum(-1)  # (H, g, nb, B)
    # Exclude padding tokens of the last block
    valid = torch.ones(nb, block_size, dtype=torch.bool)
    valid[-1, S - (nb - 1) * block_size :] = False
    true_max = dots.masked_fill(~valid, float("-inf")).amax(dim=(1, 3))
    assert torch.isfinite(scores).all()
    assert torch.all(scores >= true_max - 1e-3 * true_max.abs().clamp(min=1.0))


def test_int8_index_bf16_large_outliers_finite():
    """BF16 keys above FP16 range (8.4e6) must give finite FP32 index scales and finite scores."""
    cfg = _cfg(kv_dtype=torch.bfloat16, index_quant="int8", pcie_quant="int8", head_dim=16, block_size=4,
               resident_tokens=32, max_seq_len=64)
    pool = TieredKVPool(cfg)
    k = torch.randn(2, 48, 16, dtype=torch.bfloat16)
    k[0, 16, :] = 0.0
    k[0, 16, 0] = 8_388_608.0
    k[1, 20, 5] = -8_388_608.0
    k[1, 30, :] = 1e-30  # near-zero block member
    pool.prefill_layer(0, k, torch.randn(2, 48, 16, dtype=torch.bfloat16))
    assert pool.k_min.dtype == torch.int8 and pool.k_max_scale.dtype == torch.float32
    assert torch.isfinite(pool.k_min_scale).all() and torch.isfinite(pool.k_max_scale).all()
    dmin, dmax = pool.dequantized_index(0)
    assert float(dmax[0, 4, 0]) >= 8_388_608.0 * (1 - 1e-6)
    assert float(dmin[1, 5, 5]) <= -8_388_608.0 * (1 - 1e-6)
    scores = pool.quest_scores(torch.randn(4, 16, dtype=torch.bfloat16), 0, 12)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("block_size", [8, 32])
def test_int8_index_append_matches_prefill(block_size):
    """Index built token-by-token must equal the index built by one prefill of the same keys."""
    torch.manual_seed(3)
    S = 7 * block_size + 3
    kw = dict(index_quant="int8", block_size=block_size, resident_tokens=4 * block_size,
              max_seq_len=16 * block_size, sink_blocks=1, local_blocks=2)
    k = torch.randn(2, S, 32) * 2
    v = torch.randn(2, S, 32)
    a = TieredKVPool(_cfg(**kw))
    a.prefill_layer(0, k, v)
    b = TieredKVPool(_cfg(**kw))
    b.prefill_layer(0, k[:, :5], v[:, :5])
    for t in range(5, S):
        b.append_token_layer(0, k[:, t], v[:, t])
    nb = a.num_logical_blocks_for_layer(0)
    assert torch.equal(a.k_min[0, :, :nb], b.k_min[0, :, :nb])
    assert torch.equal(a.k_max[0, :, :nb], b.k_max[0, :, :nb])
    assert torch.allclose(a.k_min_scale[0, :, :nb], b.k_min_scale[0, :, :nb])
    assert torch.allclose(a.k_max_scale[0, :, :nb], b.k_max_scale[0, :, :nb])


@pytest.mark.parametrize("block_size", [16, 32])
def test_int8_index_topk_recall_parity(block_size):
    """Top-K blocks chosen from the INT8 index must match the BF16/FP32 index closely."""
    torch.manual_seed(5)
    h_kv, g, nb, D, K = 4, 4, 512, 128, 32
    k = torch.randn(h_kv, nb * block_size, D)
    k[:, :, :4] *= 20.0  # outlier channels
    k[:, :, :4] += 10.0
    kb = k.view(h_kv, nb, block_size, D)
    kmin, kmax = kb.amin(2), kb.amax(2)
    from oasiskv.pool import _quantize_index_int8

    qmn, smn, qmx, smx = _quantize_index_int8(kmin, kmax)
    overlaps = []
    for _ in range(16):
        q = torch.randn(h_kv * g, D)
        ref = quest_score_blocks(q, kmin, kmax, nb)
        got = quest_score_blocks(q, qmn, qmx, nb, k_min_scale=smn, k_max_scale=smx)
        r = ref.topk(K, dim=1).indices
        t = got.topk(K, dim=1).indices
        for h in range(h_kv):
            overlaps.append(len(set(r[h].tolist()) & set(t[h].tolist())) / K)
    recall = sum(overlaps) / len(overlaps)
    assert recall >= 0.85, f"INT8 index Top-K recall vs FP32 index too low: {recall:.3f}"


def test_int8_index_memory_footprint():
    cfg = _cfg(kv_dtype=torch.bfloat16, head_dim=128, max_seq_len=4096, block_size=16)
    none = TieredKVPool(cfg).index_bytes
    int8 = TieredKVPool(_cfg(kv_dtype=torch.bfloat16, head_dim=128, max_seq_len=4096, block_size=16,
                             index_quant="int8")).index_bytes
    int8_b32 = TieredKVPool(_cfg(kv_dtype=torch.bfloat16, head_dim=128, max_seq_len=4096, block_size=32,
                                 resident_tokens=128, index_quant="int8")).index_bytes
    assert int8 / none == pytest.approx((128 + 4) / (2 * 128))
    assert int8_b32 / none == pytest.approx((128 + 4) / (4 * 128))


def test_graph_safe_append_rejects_int8_index():
    pool = TieredKVPool(_cfg(index_quant="int8"))
    with pytest.raises(NotImplementedError):
        pool.append_token_graph_safe(0, torch.zeros(2, 32), torch.zeros(2, 32), torch.zeros(1, dtype=torch.int64))


# ---------------------------------------------------------------------------- end-to-end (block_size, index, lazy)


@pytest.mark.parametrize("block_size", [8, 32])
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("lazy", [False, True])
def test_needle_flush_evict_refetch_end_to_end(block_size, index_quant, pcie_quant, lazy):
    """Decoded needle must flush to host, rotate out, get evicted, then be re-fetched by lookahead."""
    torch.manual_seed(123)
    B = block_size
    cfg = _cfg(block_size=B, resident_tokens=8 * B, max_seq_len=64 * B, index_quant=index_quant,
               pcie_quant=pcie_quant, lazy_cpu_alloc=lazy, cpu_chunk_blocks=4)
    pool = TieredKVPool(cfg)
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)
    S = 20 * B + 3
    full_k = torch.randn(2, S, 32) * 0.2
    full_v = torch.randn(2, S, 32) * 0.2
    pool.prefill_layer(0, full_k, full_v)
    assert pool.is_sparse_active

    needle_blk = S // B
    needle_key = torch.ones(32) * 5.0
    needle_val = torch.linspace(-3.0, 3.0, 32)
    for i in range(3 * B + 6):
        kn = torch.randn(2, 32) * 0.2
        vn = torch.randn(2, 32) * 0.2
        if i == 2:
            kn[0], vn[0] = needle_key, needle_val
            kn[1], vn[1] = -needle_key, -needle_val
        full_k = torch.cat([full_k, kn.unsqueeze(1)], 1)
        full_v = torch.cat([full_v, vn.unsqueeze(1)], 1)
        pool.append_token_layer(0, kn, vn)

    pool.verify_invariants()
    assert int(pool.cpu_to_gpu[0, 0, needle_blk]) == -1
    k_host, _ = pool.read_cpu_block(0, needle_blk)
    tol = 0.05 if pcie_quant == "int8" else 1e-6
    assert torch.allclose(k_host[0, 5], needle_key, atol=tol)

    q = torch.zeros(4, 32)
    q[0:2] = needle_key
    q[2:4] = -needle_key
    plan = coord.submit_lookahead(0, q, step=1)
    assert plan is not None and plan.admitted >= 2
    assert int(pool.cpu_to_gpu[0, 0, needle_blk]) >= cfg.sparse_slot_start
    assert int(pool.cpu_to_gpu[0, 1, needle_blk]) >= cfg.sparse_slot_start
    got = sparse_working_set_attention(q, pool, 0)
    ref = _dense_gqa_attention(q, full_k, full_v)
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > (0.995 if pcie_quant == "none" else 0.99), cos
    pool.verify_invariants()


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_lazy_matches_eager_bit_exact(pcie_quant):
    """Lazy chunked host pool must produce identical GPU state, tables, and outputs to the eager pool."""
    torch.manual_seed(11)
    pools = []
    for lazy in (False, True):
        torch.manual_seed(11)
        cfg = _cfg(num_layers=2, batch_size=2, pcie_quant=pcie_quant, lazy_cpu_alloc=lazy, cpu_chunk_blocks=3)
        pool = TieredKVPool(cfg)
        coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)
        outs = []
        for r, S in enumerate((150, 97)):
            for l in range(2):
                pool.prefill_layer(l, torch.randn(2, S, 32), torch.randn(2, S, 32), req_idx=r)
        for step in range(1, 40):
            for r in range(2):
                for l in range(2):
                    pool.append_token_layer(l, torch.randn(2, 32), torch.randn(2, 32), req_idx=r)
                    q = torch.randn(4, 32)
                    outs.append(sparse_working_set_attention(q, pool, l, req_idx=r))
                    coord.submit_lookahead(l, q, step=step, req_idx=r)
        pool.flush_tail_to_cpu()
        pools.append((pool, outs))

    (pe, oe), (pl, ol) = pools
    assert pl.cpu_k is None and pl.cpu_kv_bytes < pe.cpu_kv_bytes
    for a, b in zip(oe, ol):
        assert torch.equal(a, b)
    assert torch.equal(pe.gpu_k, pl.gpu_k) and torch.equal(pe.gpu_v, pl.gpu_v)
    assert torch.equal(pe.gpu_to_cpu, pl.gpu_to_cpu) and torch.equal(pe.cpu_to_gpu, pl.cpu_to_gpu)
    for r in range(2):
        for l in range(2):
            for blk in range(pe.num_logical_blocks_for_layer(l, req_idx=r)):
                ke, ve = pe.read_cpu_block(l, blk, req_idx=r)
                kl, vl = pl.read_cpu_block(l, blk, req_idx=r)
                assert torch.equal(ke, kl) and torch.equal(ve, vl)


def test_lazy_growth_and_free_request_reclaims_host_ram():
    cb = 4
    cfg = _cfg(num_layers=2, batch_size=3, lazy_cpu_alloc=True, cpu_chunk_blocks=cb)
    pool = TieredKVPool(cfg)
    chunk_bytes = 2 * cfg.num_kv_heads * cb * cfg.block_size * cfg.head_dim * 4  # K+V fp32
    eager_bytes = 2 * cfg.num_layers * cfg.total_kv_heads * cfg.max_blocks * cfg.block_size * cfg.head_dim * 4
    assert pool.cpu_kv_bytes == 0

    # Request 0: 100 tokens = 13 blocks -> 4 chunks per layer
    for l in range(2):
        pool.prefill_layer(l, torch.randn(2, 100, 32), torch.randn(2, 100, 32), req_idx=0)
    assert pool.cpu_kv_bytes == 2 * 4 * chunk_bytes

    # Request 1: short 20-token prompt -> 1 chunk per layer, then decode to block 16 (chunk 4)
    for l in range(2):
        pool.prefill_layer(l, torch.randn(2, 20, 32), torch.randn(2, 20, 32), req_idx=1)
    assert pool.cpu_kv_bytes == 2 * 5 * chunk_bytes
    for _ in range(20, 16 * 8):  # completes blocks 2..15 -> chunks 0..3 for req 1
        for l in range(2):
            pool.append_token_layer(l, torch.randn(2, 32), torch.randn(2, 32), req_idx=1)
    assert pool.cpu_kv_bytes == 2 * 8 * chunk_bytes
    pool.append_token_layer(0, torch.randn(2, 32), torch.randn(2, 32), req_idx=1)  # opens block 16, no flush yet
    assert pool.cpu_kv_bytes == 2 * 8 * chunk_bytes
    assert pool.cpu_kv_bytes < eager_bytes / 10

    # Free request 0 -> its 8 chunks are released; request 1 data untouched
    k1_before, _ = pool.read_cpu_block(1, 10, req_idx=1)
    pool.free_request(0)
    assert pool.cpu_kv_bytes == 2 * 4 * chunk_bytes
    assert pool.req_layer_seq_len[0] == [0, 0]
    assert torch.all(pool.cpu_to_gpu[:, 0:2] == -1) and torch.all(pool.gpu_to_cpu[:, 0:2] == -1)
    k1_after, _ = pool.read_cpu_block(1, 10, req_idx=1)
    assert torch.equal(k1_before, k1_after)
    with pytest.raises(RuntimeError):
        pool.read_cpu_block(0, 0, req_idx=0)

    # Slot 0 is reusable; re-prefill with a shorter prompt drops stale chunks of that slot too
    for l in range(2):
        pool.prefill_layer(l, torch.randn(2, 40, 32), torch.randn(2, 40, 32), req_idx=0)
    assert pool.cpu_kv_bytes == 2 * (4 + 2) * chunk_bytes
    for l in range(2):
        pool.prefill_layer(l, torch.randn(2, 10, 32), torch.randn(2, 10, 32), req_idx=0)
    assert pool.cpu_kv_bytes == 2 * (4 + 1) * chunk_bytes
    pool.verify_invariants()


def test_free_request_eager_resets_slot_for_reuse():
    torch.manual_seed(9)
    cfg = _cfg(batch_size=2, index_quant="int8")
    pool = TieredKVPool(cfg)
    coord = AsyncPrefetchCoordinator(pool, track_host_stats=True)
    for r in range(2):
        pool.prefill_layer(0, torch.randn(2, 200, 32), torch.randn(2, 200, 32), req_idx=r)
    bytes_before = pool.cpu_kv_bytes
    pool.free_request(1)
    assert pool.cpu_kv_bytes == bytes_before  # eager pool keeps its fixed allocation
    assert torch.all(pool.k_max_scale[:, 2:4] == 0)
    k = torch.randn(2, 120, 32) * 0.2
    k[0, 40] = 5.0
    pool.prefill_layer(0, k, torch.randn(2, 120, 32), req_idx=1)
    q = torch.zeros(4, 32)
    q[:2] = 5.0
    plan = coord.submit_lookahead(0, q, step=1, req_idx=1)
    assert plan is not None and int(pool.cpu_to_gpu[0, 2, 40 // 8]) >= cfg.sparse_slot_start
    pool.verify_invariants()


def test_graph_safe_lookahead_rejects_lazy():
    pool = TieredKVPool(_cfg(lazy_cpu_alloc=True))
    coord = AsyncPrefetchCoordinator(pool)
    with pytest.raises(NotImplementedError):
        coord.submit_lookahead_graph_safe(0, torch.zeros(4, 32), torch.zeros(1, dtype=torch.int64),
                                          torch.ones(pool.cfg.max_blocks, dtype=torch.bool))
