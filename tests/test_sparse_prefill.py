"""Tests for SphereIndex block-sparse prefill and the `__dp4a` INT8-query SphereIndex scorer.

Covers:
1. `__dp4a` (INT8-Q x INT4-K) vs FP32 scoring parity: cosine > 0.999 and Top-K overlap >= 98% on Gaussian and
   heavy-tailed outlier keys / queries for D in {64, 128, 256}, single-request and batched modes; plus an exact
   hand-written integer model of the kernel arithmetic.
2. `score_qblocks_against_sphere` equals per-query-block reference scoring (non-multiple chunk lengths, GQA).
3. Block-sparse prefill exactness: with every prior block selected it matches dense causal attention
   (`< 1e-4` FP32, `< 1e-2` BF16); with a sparse mask it matches a brute-force token-mask reference.
4. Strict causality (blocks >= prior_len never influence the selection), dense bypasses
   (`dense_first_n_layers`, first chunk, short context, disabled), PCIe union reduction > 70% at 128K-256K,
   and needle retrieval preservation.
5. SGLang backend opt-in gate: default off, exact dense layers, sparse layers match the reference engine,
   and loud failure on unsupported configurations.
6. CUDA-only kernel parity (skipped without a GPU).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oasiskv import OasisConfig  # noqa: E402
from oasiskv.sparse_prefill import (  # noqa: E402
    SparsePrefillConfig,
    block_sparse_prefill_attention,
    gather_union_kv,
    masked_prefill_attn_with_lse,
    select_sparse_prefill_blocks,
)
from oasiskv.sphere_index_cuda import (  # noqa: E402
    _sphere_score_blocks_dp4a_ref,
    _unpack_int4_to_f32,
    make_randomized_wht_signs,
    qblock_mean_queries,
    rwht,
    score_qblocks_against_sphere,
    sphere_score_blocks,
    sphere_score_blocks_dp4a,
    sphere_score_reference,
    sphere_seal_reference,
)

from integrations.sglang import (  # noqa: E402
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)

HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _keys(kind: str, n: int, d: int, gen: torch.Generator) -> torch.Tensor:
    """`(n, d)` synthetic keys: 'gauss' or 'outlier' (Student-t tails + a few 20x outlier channels)."""
    if kind == "gauss":
        return torch.randn((n, d), generator=gen)
    if kind == "outlier":
        t = torch.distributions.StudentT(df=3.0)
        x = t.sample((n, d)).clamp(-50.0, 50.0)
        chans = torch.randperm(d, generator=gen)[: max(2, d // 32)]
        x[:, chans] *= 20.0
        return x
    raise ValueError(kind)


def _build_index(k_tok: torch.Tensor, block: int, signs: torch.Tensor, rope_dim: int):
    """`k_tok (H_kv, S, D)` -> SphereIndex `(H_kv, M, D//2)`, `(H_kv, M)`, `(H_kv, M, 2)` (S multiple of block)."""
    h, s, d = k_tok.shape
    return sphere_seal_reference(k_tok.reshape(h, s // block, block, d), signs, rope_dim)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    return float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-30))


def _topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    """Mean |TopK(a) ∩ TopK(b)| / k over all leading rows of `(..., M)` scores."""
    ia = torch.topk(a, k, dim=-1).indices.reshape(-1, k)
    ib = torch.topk(b, k, dim=-1).indices.reshape(-1, k)
    hits = 0
    for ra, rb in zip(ia.tolist(), ib.tolist()):
        hits += len(set(ra) & set(rb))
    return hits / (ia.shape[0] * k)


def _dense_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_off: int) -> torch.Tensor:
    """FP32 dense attention of `q (e, Hq, D)` at positions `[q_off, q_off + e)` over `k / v (q_off + e, H, D)`."""
    e, hq, d = q.shape
    s, h, _ = k.shape
    g = hq // h
    qf = q.float().transpose(0, 1).unsqueeze(0)
    kf = k.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    vf = v.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    mask = torch.arange(s)[None, :] <= (q_off + torch.arange(e))[:, None]
    o = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask.view(1, 1, e, s), scale=1.0 / math.sqrt(d))
    return o.squeeze(0).transpose(0, 1)


def _make_problem(prior_len: int, chunk_len: int, h_q: int, h_kv: int, d: int, block: int, seed: int = 0,
                  dtype: torch.dtype = torch.float32):
    gen = torch.Generator().manual_seed(seed)
    s = prior_len + chunk_len
    q = torch.randn((chunk_len, h_q, d), generator=gen).to(dtype)
    k = torch.randn((s, h_kv, d), generator=gen).to(dtype)
    v = torch.randn((s, h_kv, d), generator=gen).to(dtype)
    signs = make_randomized_wht_signs(d)
    m_alloc = (prior_len + block - 1) // block + 1
    pad = m_alloc * block - prior_len
    k_prior = torch.cat([k[:prior_len], torch.zeros((pad, h_kv, d), dtype=dtype)], dim=0)
    packed, scale, radii = _build_index(k_prior.float().transpose(0, 1).contiguous(), block, signs, d // 4)
    # A partially filled last prior block is sealed over its real tokens only (as the pool does).
    if prior_len % block:
        mb = prior_len // block
        p2, s2, r2 = sphere_seal_reference(
            k[mb * block : prior_len].float().transpose(0, 1).contiguous(), signs, d // 4
        )
        packed[:, mb], scale[:, mb], radii[:, mb] = p2, s2, r2
    return q, k, v, signs, packed, scale, radii


# ---------------------------------------------------------------------------
# 1. __dp4a vs FP32 scoring parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("kind", ["gauss", "outlier"])
def test_dp4a_vs_fp32_scoring_parity(d: int, kind: str) -> None:
    gen = torch.Generator().manual_seed(d * 7 + (kind == "outlier"))
    h_kv, h_q, block, m = 2, 8, 16, 2048
    signs = make_randomized_wht_signs(d)
    k_tok = torch.stack([_keys(kind, m * block, d, gen) for _ in range(h_kv)])
    packed, scale, radii = _build_index(k_tok, block, signs, d // 4)

    # Single-request mode (q_toks=4, max over G * q_toks).
    q = torch.randn((4, h_q, d), generator=gen)
    if kind == "outlier":
        q[..., torch.randperm(d, generator=gen)[:3]] *= 15.0
    s32 = sphere_score_blocks(q, packed, scale, radii, signs, m, d // 4, beta=0.1)
    s8 = sphere_score_blocks_dp4a(q, packed, scale, radii, signs, m, d // 4, beta=0.1)
    assert s8.shape == s32.shape == (h_kv, m)
    assert _cosine(s8, s32) > 0.999

    # Batched mode: 8 rows (one shared index) for a statistically meaningful Top-K overlap (K = M / 8).
    r_req = 8
    qb = torch.randn((r_req, 1, h_q, d), generator=gen)
    if kind == "outlier":
        qb[..., torch.randperm(d, generator=gen)[:3]] *= 15.0
    rows = torch.zeros((r_req,), dtype=torch.int64)
    args = (packed.unsqueeze(0), scale.unsqueeze(0), radii.unsqueeze(0), signs, m, d // 4)
    b32 = sphere_score_blocks(qb, *args, row_ids=rows)
    b8 = sphere_score_blocks_dp4a(qb, *args, row_ids=rows)
    assert _cosine(b8, b32) > 0.999
    assert _topk_overlap(b8, b32, m // 8) >= 0.98

    # Per-row num_valid padding is preserved exactly.
    nv = torch.tensor([m, m - 37, 5, m, m, m, 0, m], dtype=torch.int64)
    p32 = sphere_score_blocks(qb, *args[:4], nv, d // 4, row_ids=rows)
    p8 = sphere_score_blocks_dp4a(qb, *args[:4], nv, d // 4, row_ids=rows)
    assert torch.equal(torch.isinf(p8), torch.isinf(p32))
    fin = torch.isfinite(p32)
    assert _cosine(p8[fin], p32[fin]) > 0.999


def test_dp4a_reference_matches_integer_kernel_model() -> None:
    """Hand-model the kernel: INT8 q in even/odd lanes, raw nibbles, dot - 8 * sum(q8), rescale, beta term."""
    gen = torch.Generator().manual_seed(3)
    d, block, m, rope = 64, 8, 10, 16
    signs = make_randomized_wht_signs(d)
    k_tok = torch.randn((1, m * block, d), generator=gen)
    packed, scale, radii = _build_index(k_tok, block, signs, rope)
    q = torch.randn((1, d), generator=gen)

    got = _sphere_score_blocks_dp4a_ref(q, packed, scale, radii, signs, m, rope, beta=0.25)

    q_rot = rwht(q.float(), signs)[0]
    qs = max(float(q_rot.abs().max()) / 127.0, 1e-30)
    q8 = [max(-127, min(127, int(torch.round(torch.tensor(x / qs)).item()))) for x in q_rot.tolist()]
    exp = []
    for b in range(m):
        raw = packed[0, b].tolist()
        acc = 0
        for w in range(d // 8):
            for j in range(4):
                byte = raw[w * 4 + j]
                acc += q8[8 * w + 2 * j] * (byte & 0xF) + q8[8 * w + 2 * j + 1] * ((byte >> 4) & 0xF)
        dot = acc - 8 * sum(q8)
        qn_r = float(q[0, :rope].norm())
        qn_n = float(q[0, rope:].norm())
        rr, rn = radii[0, b].float().tolist()
        exp.append(dot * (qs * float(scale[0, b])) + 0.25 * (qn_r * rr + qn_n * rn))
    torch.testing.assert_close(got[0], torch.tensor(exp), rtol=1e-5, atol=1e-5)


def test_fp32_scoring_unchanged_by_refactor() -> None:
    """`sphere_score_blocks` must stay bit-identical to the pre-existing FP32 reference math."""
    gen = torch.Generator().manual_seed(11)
    d, h_kv, h_q, block, m = 128, 2, 4, 16, 64
    signs = make_randomized_wht_signs(d)
    packed, scale, radii = _build_index(torch.randn((h_kv, m * block, d), generator=gen), block, signs, 32)
    q = torch.randn((3, h_q, d), generator=gen)
    got = sphere_score_blocks(q, packed, scale, radii, signs, m, 32, beta=0.1)
    g = h_q // h_kv
    qf = q.reshape(3, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, 3 * g, d)
    dot = torch.bmm(rwht(qf, signs), _unpack_int4_to_f32(packed).transpose(1, 2)) * scale.unsqueeze(1)
    qn_r = qf[..., :32].norm(dim=-1, keepdim=True)
    qn_n = qf[..., 32:].norm(dim=-1, keepdim=True)
    r = radii.float()
    dot = dot + 0.1 * (qn_r * r[..., 0].unsqueeze(1) + qn_n * r[..., 1].unsqueeze(1))
    assert torch.equal(got, dot.max(dim=1).values)


# ---------------------------------------------------------------------------
# 2. Query-block scoring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_dp4a", [False, True])
@pytest.mark.parametrize("gqa_reduce", ["max", "mean"])
def test_score_qblocks_matches_per_block_reference(use_dp4a: bool, gqa_reduce: str) -> None:
    gen = torch.Generator().manual_seed(5)
    d, h_kv, h_q, block, m = 64, 2, 8, 16, 40
    signs = make_randomized_wht_signs(d)
    packed, scale, radii = _build_index(torch.randn((h_kv, m * block, d), generator=gen), block, signs, 16)
    q_chunk = torch.randn((300, h_q, d), generator=gen)  # 300 = 2 * 128 + 44 (non-multiple)
    got = score_qblocks_against_sphere(
        q_chunk, packed, scale, radii, signs, 33, 16, q_block_size=128, beta=0.1,
        gqa_reduce=gqa_reduce, use_dp4a=use_dp4a,
    )
    assert got.shape == (3, h_kv, 33)
    means = qblock_mean_queries(q_chunk, 128)
    torch.testing.assert_close(means[2], q_chunk[256:].float().mean(dim=0))
    ref_fn = _sphere_score_blocks_dp4a_ref if use_dp4a else sphere_score_reference
    for i in range(3):
        qm = means[i]
        if gqa_reduce == "mean":
            qm = qm.view(h_kv, h_q // h_kv, d).mean(dim=1)
        exp = ref_fn(qm, packed, scale, radii, signs, 33, 16, beta=0.1)
        torch.testing.assert_close(got[i], exp, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Block-sparse prefill exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("prior_len,chunk_len", [(256, 64), (203, 77)])
def test_all_blocks_selected_matches_dense(d: int, prior_len: int, chunk_len: int) -> None:
    h_q, h_kv, block = 8, 2, 16
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block, seed=d)
    cfg = SparsePrefillConfig(enabled=True, q_block_size=32, sink_tokens=16, local_window=32, topk_tokens=10**6,
                              dense_first_n_layers=0, min_context_for_sparse=1)
    sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=d // 4,
                                       layer_id=5)
    assert sel.dense and sel.dense_reason == "budget_covers_context"
    k_u, v_u = gather_union_kv(k, v, sel)
    assert k_u.shape[0] == prior_len
    out = block_sparse_prefill_attention(q, k_u, v_u, sel, k_chunk=k[prior_len:], v_chunk=v[prior_len:])
    ref = _dense_causal(q, k, v, prior_len)
    assert (out.float() - ref).abs().max().item() < 1e-4

    # Explicit all-True tensor mask (non-dense code path) with a partial last block.
    n_blk = (prior_len + block - 1) // block
    n_q = (chunk_len + 31) // 32
    lens = torch.full((n_blk,), block, dtype=torch.int64)
    lens[-1] = prior_len - (n_blk - 1) * block
    mask = torch.ones((n_q, h_kv, n_blk), dtype=torch.bool)
    out2 = block_sparse_prefill_attention(q, k[:prior_len], v[:prior_len], mask, k_chunk=k[prior_len:],
                                          v_chunk=v[prior_len:], union_block_lens=lens, q_block_size=32)
    assert (out2.float() - ref).abs().max().item() < 1e-4


def test_all_blocks_selected_matches_dense_bf16() -> None:
    prior_len, chunk_len, h_q, h_kv, d, block = 320, 96, 8, 2, 128, 16
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block, seed=1,
                                                         dtype=torch.bfloat16)
    cfg = SparsePrefillConfig(enabled=True, topk_tokens=10**6, dense_first_n_layers=0, min_context_for_sparse=1)
    sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=32)
    k_u, v_u = gather_union_kv(k, v, sel)
    out = block_sparse_prefill_attention(q, k_u, v_u, sel, k_chunk=k[prior_len:], v_chunk=v[prior_len:])
    assert out.dtype == torch.bfloat16
    ref = _dense_causal(q, k, v, prior_len)
    assert (out.float() - ref).abs().max().item() < 1e-2


@pytest.mark.parametrize("d", [64, 128, 256])
def test_sparse_mask_matches_token_mask_reference(d: int) -> None:
    prior_len, chunk_len, h_q, h_kv, block = 1000, 100, 8, 2, 16  # non-multiples of block and q-block
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block, seed=3)
    cfg = SparsePrefillConfig(enabled=True, q_block_size=32, sink_tokens=16, local_window=128, topk_tokens=96,
                              union_topk_tokens=256, dense_first_n_layers=0, min_context_for_sparse=1)
    sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=d // 4)
    assert not sel.dense
    tel = sel.telemetry
    assert tel["union_selected_blocks"] < tel["total_prior_blocks"]
    assert 0.0 < tel["pcie_reduction_ratio"] < 1.0 and 0.0 < tel["attn_flop_reduction_ratio"] < 1.0
    k_u, v_u = gather_union_kv(k, v, sel)
    out = block_sparse_prefill_attention(q, k_u, v_u, sel, k_chunk=k[prior_len:], v_chunk=v[prior_len:])

    # Brute force: token-level visibility over [0, prior_len + chunk_len) per query and KV head.
    s = prior_len + chunk_len
    blocks = sel.union_blocks.tolist()
    vis = torch.zeros((chunk_len, h_kv, s), dtype=torch.bool)
    for i in range(chunk_len):
        qb = i // cfg.q_block_size
        for h in range(h_kv):
            for u, b in enumerate(blocks):
                if sel.qblock_mask[qb, h, u]:
                    vis[i, h, b * block : min((b + 1) * block, prior_len)] = True
            vis[i, h, prior_len : prior_len + i + 1] = True
    g = h_q // h_kv
    scores = torch.einsum("ehd,shd->hes", q.float(), k.float().repeat_interleave(g, dim=1)) / math.sqrt(d)
    scores = scores.masked_fill(~vis.repeat_interleave(g, dim=1).permute(1, 0, 2), -torch.inf)
    ref = torch.einsum("hes,shd->ehd", scores.softmax(dim=-1), v.float().repeat_interleave(g, dim=1))
    assert (out.float() - ref).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 4. Causality, bypasses, PCIe reduction, needle retrieval
# ---------------------------------------------------------------------------

def test_causal_boundary_invariance() -> None:
    prior_len, chunk_len, h_q, h_kv, d, block = 1000, 64, 4, 2, 64, 16
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block, seed=9)
    cfg = SparsePrefillConfig(enabled=True, q_block_size=16, sink_tokens=16, local_window=64, topk_tokens=64,
                              union_topk_tokens=160, dense_first_n_layers=0, min_context_for_sparse=1)
    kw = dict(signs=signs, rope_dim=16)
    sel_a = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, **kw)

    # Corrupt the partially sealed block (index prior_len // B) and every block beyond it with huge "future" keys.
    mb = prior_len // block
    p2, s2, r2 = packed.clone(), scale.clone(), radii.clone()
    p2[:, mb:] = 0x77
    s2[:, mb:] = 1e6
    r2[:, mb:] = 6e4
    sel_b = select_sparse_prefill_blocks(q, p2, s2, r2, prior_len, block, cfg, **kw)
    assert torch.equal(sel_a.union_blocks, sel_b.union_blocks)
    assert torch.equal(sel_a.qblock_mask, sel_b.qblock_mask)
    m_prior = (prior_len + block - 1) // block
    assert int(sel_a.union_blocks.max()) < m_prior
    assert int(sel_a.union_block_lens.sum()) == sel_a.union_tokens <= prior_len
    assert mb in sel_a.union_blocks.tolist()  # partial newest block always kept via the local window
    runs = sel_a.token_runs()
    assert all(s + n <= prior_len for s, n in runs)

    # Future K/V beyond prior_len never enters the output.
    k_f, v_f = k.clone(), v.clone()
    k_u, v_u = gather_union_kv(k, v, sel_a)
    out_a = block_sparse_prefill_attention(q, k_u, v_u, sel_a, k_chunk=k[prior_len:], v_chunk=v[prior_len:])
    k_f[prior_len + chunk_len - 1] += 100.0  # last chunk token: only visible to the last query
    out_b = block_sparse_prefill_attention(q, k_u, v_u, sel_a, k_chunk=k_f[prior_len:], v_chunk=v_f[prior_len:])
    assert torch.equal(out_a[:-1], out_b[:-1])


def test_dense_bypasses() -> None:
    prior_len, chunk_len, h_q, h_kv, d, block = 512, 64, 4, 2, 64, 16
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block)
    base = dict(sink_tokens=16, local_window=64, topk_tokens=64, union_topk_tokens=128, q_block_size=32)
    kw = dict(signs=signs, rope_dim=16)

    cfg = SparsePrefillConfig(enabled=True, dense_first_n_layers=2, min_context_for_sparse=256, **base)
    for layer, want in ((0, "dense_layer"), (1, "dense_layer")):
        sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, layer_id=layer, **kw)
        assert sel.dense and sel.dense_reason == want and sel.qblock_mask is None
        assert sel.union_tokens == prior_len and sel.telemetry["pcie_reduction_ratio"] == 0.0
    assert not select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, layer_id=2, **kw).dense

    assert select_sparse_prefill_blocks(q, packed, scale, radii, 0, block, cfg, layer_id=3, **kw).dense_reason == \
        "first_chunk"
    assert select_sparse_prefill_blocks(q, packed, scale, radii, 200, block, cfg, layer_id=3, **kw).dense_reason == \
        "short_context"
    off = SparsePrefillConfig(**base)
    assert select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, off, layer_id=3, **kw).dense_reason \
        == "disabled"
    assert SparsePrefillConfig().enabled is False

    # prior_len == 0 still yields an empty, well-formed selection and exact causal attention.
    sel0 = select_sparse_prefill_blocks(q, packed, scale, radii, 0, block, cfg, layer_id=3, **kw)
    assert sel0.union_blocks.numel() == 0 and sel0.token_runs() == []
    k_u, v_u = gather_union_kv(k, v, sel0)
    out = block_sparse_prefill_attention(q, k_u, v_u, sel0, k_chunk=k[:chunk_len], v_chunk=v[:chunk_len])
    assert (out.float() - _dense_causal(q, k[:chunk_len], v[:chunk_len], 0)).abs().max().item() < 1e-5

    with pytest.raises(ValueError):
        SparsePrefillConfig(q_block_size=0)
    with pytest.raises(ValueError):
        SparsePrefillConfig(gqa_reduce="sum")


@pytest.mark.parametrize("prior_len", [131072, 262144])
def test_union_pcie_reduction_at_128k_256k(prior_len: int) -> None:
    """Default config (sink 64, local 8K, Top-K 8K, union budget 16K) on random keys (worst-case overlap)."""
    gen = torch.Generator().manual_seed(prior_len)
    h_q, h_kv, d, block, chunk_len = 8, 2, 64, 16, 8192
    m = prior_len // block
    signs = make_randomized_wht_signs(d)
    packed = torch.randint(1, 16, (h_kv, m, d // 2), generator=gen, dtype=torch.uint8)
    packed |= torch.randint(1, 16, (h_kv, m, d // 2), generator=gen, dtype=torch.uint8) << 4
    scale = torch.rand((h_kv, m), generator=gen) * 0.1 + 0.01
    radii = (torch.rand((h_kv, m, 2), generator=gen) * 2.0).half()
    q = torch.randn((chunk_len, h_q, d), generator=gen)
    cfg = SparsePrefillConfig(enabled=True)
    sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=16,
                                       layer_id=4)
    tel = sel.telemetry
    assert not sel.dense
    assert tel["n_qblocks"] == 64 and tel["total_prior_blocks"] == m
    assert tel["union_tokens"] <= 64 + 8192 + 16384
    assert tel["pcie_reduction_ratio"] > 0.70
    assert tel["attn_flop_reduction_ratio"] > 0.70
    # Every query block keeps exactly Sink + Local + Top-K blocks per head.
    per_q = sel.qblock_mask.sum(dim=-1)
    assert int(per_q.min()) == int(per_q.max()) == (64 // 16) + (8192 // 16) + (8192 // 16)


def test_needle_retrieval_preserved() -> None:
    """A needle block far outside the local window, aligned with one query block, must be selected and dominate."""
    gen = torch.Generator().manual_seed(21)
    prior_len, chunk_len, h_q, h_kv, d, block = 8192, 256, 4, 2, 64, 16
    s = prior_len + chunk_len
    k = torch.randn((s, h_kv, d), generator=gen) * 0.5
    v = torch.randn((s, h_kv, d), generator=gen)
    q = torch.randn((chunk_len, h_q, d), generator=gen) * 0.5
    needle_dir = torch.nn.functional.normalize(torch.randn((d,), generator=gen), dim=0)
    needle_blk = 97  # tokens [1552, 1568): far from sink (16) and local window (last 512)
    nb0 = needle_blk * block
    k[nb0 : nb0 + block] = needle_dir * 12.0 + 0.05 * torch.randn((block, h_kv, d), generator=gen)
    v[nb0 : nb0 + block] = 5.0
    q[192:256] = needle_dir * 6.0 + 0.05 * torch.randn((64, h_q, d), generator=gen)  # last query block asks

    signs = make_randomized_wht_signs(d)
    packed, scale, radii = _build_index(k[:prior_len].transpose(0, 1).contiguous(), block, signs, 16)
    cfg = SparsePrefillConfig(enabled=True, q_block_size=64, sink_tokens=16, local_window=512, topk_tokens=256,
                              union_topk_tokens=512, dense_first_n_layers=0, min_context_for_sparse=1024)
    sel = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=16)
    assert not sel.dense and sel.telemetry["pcie_reduction_ratio"] > 0.8
    union = sel.union_blocks.tolist()
    assert needle_blk in union
    u = union.index(needle_blk)
    assert bool(sel.qblock_mask[3, :, u].all())

    k_u, v_u = gather_union_kv(k, v, sel)
    out = block_sparse_prefill_attention(q, k_u, v_u, sel, k_chunk=k[prior_len:], v_chunk=v[prior_len:])
    ref = _dense_causal(q, k, v, prior_len)
    # Dense attention puts > 90% of its mass on the needle; block-sparse prefill keeps that answer.
    assert float(ref[192:].mean()) > 4.5 and float(out[192:].mean()) > 4.5  # needle value v = 5
    rel = ((out[192:].float() - ref[192:]).norm() / ref[192:].norm()).item()
    assert rel < 0.1


# ---------------------------------------------------------------------------
# 5. SGLang backend opt-in gate
# ---------------------------------------------------------------------------

class _Mode:
    def __init__(self, name: str) -> None:
        self.name = name

    def is_decode(self) -> bool:
        return self.name == "decode"

    def is_target_verify(self) -> bool:
        return False

    def is_extend(self) -> bool:
        return self.name == "extend"

    def is_idle(self) -> bool:
        return False


_SG = dict(L=3, HQ=4, H=2, D=64, B=4, MAX=1024)


def _sg_cfg(index_quant: str = "sphere_int4") -> OasisConfig:
    return OasisConfig(
        num_layers=_SG["L"], num_q_heads=_SG["HQ"], num_kv_heads=_SG["H"], head_dim=_SG["D"],
        block_size=_SG["B"], max_seq_len=_SG["MAX"], resident_tokens=8 * _SG["B"], sink_blocks=1, local_blocks=3,
        transfer_cap_c=2, kv_dtype=torch.float32, pcie_quant="none", index_quant=index_quant,
        lazy_cpu_alloc=True, cpu_chunk_blocks=4, batch_size=2, streaming_prefill=True, prefill_tile_tokens=48,
    )


def _sg_backend(cfg: OasisConfig, sp_cfg: SparsePrefillConfig | None, dp4a: bool | None = None):
    pool = OasisMHATokenToKVPool(cfg, num_pages=60, device=torch.device("cpu"))
    alloc = OasisTokenToKVPoolAllocator(logical_size=cfg.batch_size * cfg.max_seq_len * 2, kvcache=pool)
    rng = random.Random(0)
    rng.shuffle(alloc.free_phys_pages)
    rng.shuffle(alloc.free_logical_pages)
    r2t = torch.zeros((cfg.batch_size, cfg.max_seq_len), dtype=torch.int64)
    coord = OasisKVCoordinator(pool, alloc, r2t, max_bs=4, max_draft_tokens=4)
    runner = SimpleNamespace(token_to_kv_pool=pool, oasiskv_coordinator=coord,
                             req_to_token_pool=SimpleNamespace(req_to_token=r2t))
    if sp_cfg is not None:
        runner.oasiskv_sparse_prefill_cfg = sp_cfg
    if dp4a is not None:
        runner.oasiskv_use_dp4a_scoring = dp4a
    return OasisKVAttnBackend(runner), pool, alloc, r2t


def _sg_prefill(backend, alloc, r2t, q, k, v, chunks):
    """Chunked prefill of row 0; returns per-layer list of per-chunk outputs `(e, Hq*D)`."""
    outs = [[] for _ in range(_SG["L"])]
    p = 0
    for e in chunks:
        last = int(r2t[0, p - 1].item()) if p > 0 else -1
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]),
            torch.tensor([last]), e,
        )
        assert locs is not None
        r2t[0, p : p + e] = locs
        fb = SimpleNamespace(forward_mode=_Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([0]),
                             extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[e], out_cache_loc=locs)
        backend.init_forward_metadata(fb)
        for l in range(_SG["L"]):
            layer = SimpleNamespace(layer_id=l, scaling=1.0 / math.sqrt(_SG["D"]), tp_q_head_num=_SG["HQ"],
                                    v_head_dim=_SG["D"])
            outs[l].append(backend.forward_extend(q[l, p : p + e], k[l, p : p + e], v[l, p : p + e], layer, fb))
        p += e
    return outs


def test_sglang_sparse_prefill_is_off_by_default() -> None:
    backend, *_ = _sg_backend(_sg_cfg(), None)
    assert backend.sparse_prefill_cfg is None and backend.use_dp4a_scoring is None
    backend2, *_ = _sg_backend(_sg_cfg(), SparsePrefillConfig())  # present but enabled=False
    assert backend2.sparse_prefill_cfg is not None and not backend2.sparse_prefill_cfg.enabled


def test_sglang_sparse_prefill_requires_sphere_index() -> None:
    with pytest.raises(ValueError, match="sphere_int4"):
        _sg_backend(_sg_cfg(index_quant="none"), SparsePrefillConfig(enabled=True))


@pytest.mark.parametrize("dp4a", [False, True])
def test_sglang_sparse_prefill_gate_and_parity(dp4a: bool) -> None:
    gen = torch.Generator().manual_seed(17)
    L, HQ, H, D, B = _SG["L"], _SG["HQ"], _SG["H"], _SG["D"], _SG["B"]
    chunks = [200, 160, 150, 190]  # unaligned chunk boundaries (straddling SphereIndex blocks)
    S = sum(chunks)
    q = torch.randn((L, S, HQ, D), generator=gen)
    k = torch.randn((L, S, H, D), generator=gen)
    v = torch.randn((L, S, H, D), generator=gen)

    dense_be, _, alloc0, r2t0 = _sg_backend(_sg_cfg(), None)
    dense_out = _sg_prefill(dense_be, alloc0, r2t0, q, k, v, chunks)

    sp_cfg = SparsePrefillConfig(enabled=True, q_block_size=32, sink_tokens=8, local_window=64, topk_tokens=48,
                                 union_topk_tokens=96, dense_first_n_layers=1, min_context_for_sparse=300,
                                 use_dp4a=not dp4a)
    sp_be, sp_pool, alloc1, r2t1 = _sg_backend(_sg_cfg(), sp_cfg, dp4a=dp4a)
    assert sp_be.sparse_prefill_cfg.use_dp4a is dp4a  # runner hook overrides the config
    sp_out = _sg_prefill(sp_be, alloc1, r2t1, q, k, v, chunks)

    # Layer 0 (dense_first_n_layers) and chunks with prior_len < 300 stay bit-identical to the dense stream.
    for c in range(len(chunks)):
        assert torch.equal(sp_out[0][c], dense_out[0][c])
    for l in range(L):
        assert torch.equal(sp_out[l][0], dense_out[l][0])
        assert torch.equal(sp_out[l][1], dense_out[l][1])  # prior 200 < 300

    stats = sp_be.sparse_prefill_stats
    assert stats["sparse_calls"] == (L - 1) * 2  # layers 1..2 x chunks with prior 360 and 510
    assert stats["prior_tokens_fetched"] < stats["prior_tokens_total"]

    # Sparse layers equal the reference engine run on the pool's own SphereIndex + exact host K/V.
    p = 0
    for c, e in enumerate(chunks):
        if p >= 300:
            for l in range(1, L):
                sel = select_sparse_prefill_blocks(
                    q[l, p : p + e], sp_pool.sphere_packed[l, 0], sp_pool.sphere_scale[l, 0],
                    sp_pool.sphere_radii[l, 0], p, B, sp_be.sparse_prefill_cfg, signs=sp_pool.sphere_signs,
                    rope_dim=sp_be.cfg.resolved_sphere_rope_dim, beta=sp_be.cfg.sphere_beta, layer_id=l,
                )
                assert not sel.dense
                k_u, v_u = gather_union_kv(k[l], v[l], sel)
                ref = block_sparse_prefill_attention(
                    q[l, p : p + e], k_u, v_u, sel, k_chunk=k[l, p : p + e], v_chunk=v[l, p : p + e],
                    sm_scale=1.0 / math.sqrt(D),
                )
                torch.testing.assert_close(sp_out[l][c], ref.reshape(e, HQ * D), rtol=1e-5, atol=1e-5)
                assert not torch.equal(sp_out[l][c], dense_out[l][c])
        p += e


def test_sparse_prefill_prefix_causality_under_tight_union_cap() -> None:
    """Perturbing later query blocks MUST NOT change earlier query blocks' selected blocks or outputs."""
    prior_len, chunk_len, h_q, h_kv, d, block = 512, 64, 4, 2, 64, 16
    q, k, v, signs, packed, scale, radii = _make_problem(prior_len, chunk_len, h_q, h_kv, d, block, seed=77)
    # Tight union_topk_tokens forces budget saturation across query blocks.
    for q_blk in (1, 16):
        cfg = SparsePrefillConfig(
            enabled=True, q_block_size=q_blk, sink_tokens=16, local_window=32,
            topk_tokens=32, union_topk_tokens=48, dense_first_n_layers=0, min_context_for_sparse=1,
        )
        sel_a = select_sparse_prefill_blocks(q, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=16)
        k_ua, v_ua = gather_union_kv(k, v, sel_a)
        out_a = block_sparse_prefill_attention(q, k_ua, v_ua, sel_a, k_chunk=k[prior_len:], v_chunk=v[prior_len:])

        # Heavily perturb all queries strictly after the first query block.
        q_pert = q.clone()
        q_pert[q_blk:] = -25.0 * q_pert[q_blk:] + 13.0
        sel_b = select_sparse_prefill_blocks(q_pert, packed, scale, radii, prior_len, block, cfg, signs=signs, rope_dim=16)
        k_ub, v_ub = gather_union_kv(k, v, sel_b)
        out_b = block_sparse_prefill_attention(q_pert, k_ub, v_ub, sel_b, k_chunk=k[prior_len:], v_chunk=v[prior_len:])

        # Query block 0's output must be bit-identical despite extreme future query perturbation.
        torch.testing.assert_close(out_a[:q_blk], out_b[:q_blk], rtol=0.0, atol=0.0)


def test_dp4a_nonfinite_query_propagates_nan_even_with_beta_zero() -> None:
    gen = torch.Generator().manual_seed(19)
    d, h_kv, h_q, block, m = 64, 2, 4, 16, 16
    signs = make_randomized_wht_signs(d)
    packed, scale, radii = _build_index(torch.randn((h_kv, m * block, d), generator=gen), block, signs, 16)
    q = torch.randn((h_q, d), generator=gen)
    q[0, 3] = float("nan")
    got = _sphere_score_blocks_dp4a_ref(q, packed, scale, radii, signs, m, 16, beta=0.0)
    assert torch.isnan(got[0]).all()
    assert torch.isfinite(got[1]).all()


# ---------------------------------------------------------------------------
# 6. CUDA kernel parity (GPU only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("d", [64, 128, 192, 256, 320])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_dp4a_kernel_matches_reference(d: int, dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(d)
    h_kv, h_q, block, m, r_rows = 2, 8, 16, 300, 3
    signs = make_randomized_wht_signs(d, device=dev)
    k_tok = torch.randn((r_rows, h_kv, m * block, d), generator=gen).to(dev)
    packed, scale, radii = sphere_seal_reference(k_tok.reshape(r_rows, h_kv, m, block, d), signs, d // 4)
    q = torch.randn((r_rows, 4, h_q, d), generator=gen).to(dev, dtype)
    rows = torch.tensor([1, 2, 0], dtype=torch.int32, device=dev)
    nv = torch.tensor([m, m - 70, 5], dtype=torch.int32, device=dev)
    got = sphere_score_blocks_dp4a(q, packed, scale, radii, signs, nv, d // 4, row_ids=rows, m_cap=m)
    exp = _sphere_score_blocks_dp4a_ref(q, packed, scale, radii, signs, nv, d // 4, row_ids=rows, m_cap=m)
    assert torch.equal(torch.isinf(got), torch.isinf(exp))
    fin = torch.isfinite(exp)
    torch.testing.assert_close(got[fin], exp[fin], rtol=2e-4, atol=2e-4)
    fp32 = sphere_score_blocks(q, packed, scale, radii, signs, nv, d // 4, row_ids=rows, m_cap=m)
    assert _cosine(got[fin], fp32[fin]) > 0.999

    q_chunk = torch.randn((300, h_q, d), generator=gen).to(dev, dtype)
    s_cuda = score_qblocks_against_sphere(q_chunk, packed[0], scale[0], radii[0], signs, m, d // 4,
                                          q_block_size=128, use_dp4a=True)
    means = qblock_mean_queries(q_chunk, 128)
    for i in range(means.shape[0]):
        e_i = _sphere_score_blocks_dp4a_ref(means[i], packed[0], scale[0], radii[0], signs, m, d // 4)
        torch.testing.assert_close(s_cuda[i], e_i, rtol=2e-4, atol=2e-4)


def test_sglang_config_json_parses_sparse_prefill() -> None:
    import json
    from integrations.sglang.oasiskv_memory_pool import build_oasiskv_pool

    cfg_json = json.dumps({
        "resident_tokens": 256,
        "sink_blocks": 2,
        "local_blocks": 4,
        "index_quant": "sphere_int4",
        "streaming_prefill": True,
        "sparse_prefill": True,
        "sparse_prefill_topk_tokens": 4096,
        "sparse_prefill_local_window": 4096,
        "sparse_prefill_dense_first_n_layers": 1,
        "sparse_prefill_min_context_for_sparse": 8192,
        "sparse_prefill_use_dp4a": False,
    })
    pool = build_oasiskv_pool(
        max_total_num_tokens=512,
        page_size=16,
        kv_dtype=torch.bfloat16,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_layers=2,
        start_layer=0,
        max_context_len=1024,
        num_rows=1,
        device="cpu",
        config_json=cfg_json,
    )
    sp = getattr(pool, "sparse_prefill_cfg", None)
    assert sp is not None and sp.enabled is True
    assert sp.topk_tokens == 4096 and sp.local_window == 4096
    assert sp.dense_first_n_layers == 1 and sp.min_context_for_sparse == 8192
    assert sp.use_dp4a is False


def test_masked_prefill_use_triton_cpu_dispatch() -> None:
    """CPU tensors fall back to PyTorch reference under use_triton=None and fail loudly under use_triton=True."""
    gen = torch.Generator().manual_seed(99)
    q = torch.randn((32, 4, 64), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((48, 2, 64), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((48, 2, 64), generator=gen, dtype=torch.bfloat16)
    km = torch.ones((1, 2, 48), dtype=torch.bool)
    km[:, :, 16:32] = False
    o_auto, l_auto = masked_prefill_attn_with_lse(q, k, v, 1.0 / 8.0, key_mask=km, q_block_size=32, lse_base="log2")
    o_ref, l_ref = masked_prefill_attn_with_lse(
        q, k, v, 1.0 / 8.0, key_mask=km, q_block_size=32, lse_base="log2", use_triton=False
    )
    assert torch.equal(o_auto, o_ref) and torch.equal(l_auto, l_ref)
    with pytest.raises((RuntimeError, ValueError)):
        masked_prefill_attn_with_lse(
            q, k, v, 1.0 / 8.0, key_mask=km, q_block_size=32, lse_base="log2", use_triton=True
        )


def test_read_host_blocks_matches_read_host_tile_including_partial_last_block() -> None:
    """`OasisMHATokenToKVPool.read_host_blocks` matches `read_host_tile` on scattered + partial blocks."""
    from integrations.sglang.oasiskv_memory_pool import OasisMHATokenToKVPool
    from oasiskv.config import OasisConfig

    B, H, D = 16, 2, 64
    cfg = OasisConfig(
        num_layers=2, num_q_heads=4, num_kv_heads=H, head_dim=D,
        block_size=B, max_seq_len=256, resident_tokens=64, sink_blocks=1, local_blocks=1,
        batch_size=1, kv_dtype=torch.bfloat16, pcie_quant="wht_int4", index_quant="sphere_int4",
        streaming_prefill=True, lazy_cpu_alloc=True, cpu_chunk_blocks=4,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu", lazy_host_slabs=True, host_chunk_blocks=4)
    pool.ensure_host_chunks_for_range(0, 0, 12)
    gen = torch.Generator().manual_seed(123)
    prior_len = 183  # 11 full blocks + 7 tokens in block 11
    k_src = torch.randn((prior_len, H, D), generator=gen, dtype=torch.bfloat16)
    v_src = torch.randn((prior_len, H, D), generator=gen, dtype=torch.bfloat16)
    pool.store_prefill_chunk(1, 0, 0, k_src, v_src)

    # Pick scattered blocks including consecutive run (0, 1), isolated (4, 7), and partial final block (11).
    bids = torch.tensor([0, 1, 4, 7, 11], dtype=torch.int64)
    n_tok = 4 * B + (prior_len - 11 * B)  # 64 + 7 = 71 tokens
    dk = torch.empty((n_tok, H, D), dtype=torch.bfloat16)
    dv = torch.empty((n_tok, H, D), dtype=torch.bfloat16)
    pool.read_host_blocks(1, 0, bids, n_tok, dk, dv, prior_len=prior_len)

    # Reference via per-block read_host_tile
    dk_ref = torch.empty_like(dk)
    dv_ref = torch.empty_like(dv)
    off = 0
    for b in bids.tolist():
        take = min(B, n_tok - off)
        pool.read_host_tile(1, 0, b * B, take, dk_ref[off : off + take], dv_ref[off : off + take])
        off += take
    assert torch.equal(dk, dk_ref) and torch.equal(dv, dv_ref)

    # Geometry & bounds errors MUST fail loudly instead of leaving destination tails stale.
    with pytest.raises(ValueError, match="invalid gather geometry"):
        pool.read_host_blocks(
            1, 0, torch.tensor([0], dtype=torch.int64), B + 1,
            torch.empty((B + 1, H, D), dtype=torch.bfloat16),
            torch.empty((B + 1, H, D), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out of range"):
        pool.read_host_blocks(
            1, 0, torch.tensor([12], dtype=torch.int64), B,
            torch.empty((B, H, D), dtype=torch.bfloat16),
            torch.empty((B, H, D), dtype=torch.bfloat16),
            prior_len=prior_len,
        )
    with pytest.raises(RuntimeError, match="not allocated"):
        pool.read_host_blocks(
            1, 0, torch.tensor([12], dtype=torch.int64), B,
            torch.empty((B, H, D), dtype=torch.bfloat16),
            torch.empty((B, H, D), dtype=torch.bfloat16),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton block-sparse prefill tests")
@pytest.mark.parametrize("d,h_q,h_kv,q_blk", [(64, 4, 2, 16), (128, 8, 2, 64), (256, 24, 4, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lse_base", ["ln", "log2"])
@pytest.mark.parametrize("causal", [False, True])
def test_triton_masked_prefill_attn_cuda_parity(
    d: int, h_q: int, h_kv: int, q_blk: int, dtype: torch.dtype, lse_base: str, causal: bool
) -> None:
    """Fused Triton block-sparse FlashAttention matches FP32 reference across shapes, dtypes, masks, and empty rows."""
    from oasiskv.sparse_prefill import _HAS_TRITON

    if not _HAS_TRITON:
        pytest.skip("Triton not installed")

    torch.manual_seed(303)
    e = q_blk * 2 + 19  # non-aligned query count
    t_len = 211  # non-aligned key count (smaller than e for q_blk=128 -> tests empty causal rows too!)
    q = torch.randn((e, h_q, d), device="cuda", dtype=dtype) * 0.5
    k = torch.randn((t_len, h_kv, d), device="cuda", dtype=dtype) * 0.5
    v = torch.randn((t_len, h_kv, d), device="cuda", dtype=dtype) * 0.5
    sm_scale = 1.0 / math.sqrt(d)

    n_qblk = (e + q_blk - 1) // q_blk
    # Mix fully-empty, partially-masked, and fully-active key tiles.
    key_mask = torch.zeros((n_qblk, h_kv, t_len), device="cuda", dtype=torch.bool)
    key_mask[0, :, :64] = True  # fully-active first tile(s)
    key_mask[0, 0, 128:144] = True  # partial tile on head 0 only
    # Leave qb=1, h_kv=0 completely empty (all False -> must output exact 0.0 and -inf LSE!)
    if n_qblk > 1 and h_kv > 1:
        key_mask[1, 1:, 32:160] = True
    if n_qblk > 2:
        key_mask[2, :, 16:48] = True
        key_mask[2, :, 192:] = True  # tail partial tile

    o_tri, l_tri = masked_prefill_attn_with_lse(
        q, k, v, sm_scale, key_mask=key_mask, q_block_size=q_blk, causal=causal, lse_base=lse_base, use_triton=True
    )
    o_ref, l_ref = masked_prefill_attn_with_lse(
        q, k, v, sm_scale, key_mask=key_mask, q_block_size=q_blk, causal=causal, lse_base=lse_base, use_triton=False
    )

    assert o_tri.dtype == torch.float32 and l_tri.dtype == torch.float32
    assert not torch.isnan(o_tri).any() and not torch.isnan(l_tri).any()

    empty_ref = torch.isneginf(l_ref)
    assert torch.equal(torch.isneginf(l_tri), empty_ref)
    assert (o_tri[empty_ref] == 0.0).all()

    valid = ~empty_ref
    tol = 2.5e-2 if dtype == torch.bfloat16 else 8e-3
    lse_tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    if valid.any():
        torch.testing.assert_close(o_tri[valid], o_ref[valid], atol=tol, rtol=tol)
        torch.testing.assert_close(l_tri[valid], l_ref[valid], atol=lse_tol, rtol=lse_tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for UVA WHT-INT4 block gather test")
def test_cuda_read_host_blocks_wht_int4_uva_parity(monkeypatch) -> None:
    """1-launch UVA `read_host_blocks` for lazy WHT-INT4 slabs actually executes the fused kernel
    and matches per-run `read_host_tile` including a partial final block."""
    from integrations.sglang.oasiskv_memory_pool import OasisMHATokenToKVPool
    from oasiskv.config import OasisConfig

    B, H, D = 16, 4, 256
    cfg = OasisConfig(
        num_layers=2, num_q_heads=24, num_kv_heads=H, head_dim=D,
        block_size=B, max_seq_len=512, resident_tokens=64, sink_blocks=1, local_blocks=1,
        batch_size=1, kv_dtype=torch.bfloat16, pcie_quant="wht_int4", index_quant="sphere_int4",
        streaming_prefill=True, lazy_cpu_alloc=True, cpu_chunk_blocks=4,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=16, device="cuda", lazy_host_slabs=True, host_chunk_blocks=4)
    assert pool._wht_kv_lib is not None, "WHT-INT4 CUDA extension failed to build"
    assert pool._uva_ext is not None and pool._dummy_slab_ptr != 0, "UVA slab pointers unavailable"
    pool.ensure_host_chunks_for_range(0, 0, 20)
    torch.manual_seed(404)
    prior_len = 311  # 19 full blocks + 7 tokens in block 19
    k_src = torch.randn((prior_len, H, D), device="cuda", dtype=torch.bfloat16)
    v_src = torch.randn((prior_len, H, D), device="cuda", dtype=torch.bfloat16)
    pool.store_prefill_chunk(1, 0, 0, k_src, v_src)

    calls = [0]
    orig_fn = pool._wht_kv_lib.uva_load_prefill_blocks_chunked

    def _spy(*args, **kwargs):
        calls[0] += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(pool._wht_kv_lib, "uva_load_prefill_blocks_chunked", _spy)

    bids = torch.tensor([0, 1, 5, 9, 14, 19], device="cuda", dtype=torch.int64)
    n_tok = 5 * B + (prior_len - 19 * B)
    dk = torch.empty((n_tok, H, D), device="cuda", dtype=torch.bfloat16)
    dv = torch.empty((n_tok, H, D), device="cuda", dtype=torch.bfloat16)
    pool.read_host_blocks(1, 0, bids, n_tok, dk, dv, prior_len=prior_len)
    assert calls[0] == 1, "expected 1-launch fused UVA WHT-INT4 block gather kernel to execute"

    dk_ref = torch.empty_like(dk)
    dv_ref = torch.empty_like(dv)
    off = 0
    for b in bids.tolist():
        take = min(B, n_tok - off)
        pool.read_host_tile(1, 0, b * B, take, dk_ref[off : off + take], dv_ref[off : off + take])
        off += take
    torch.testing.assert_close(dk, dk_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dv, dv_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-tile sparse prefill backend test")
def test_cuda_sglang_sparse_prefill_multi_tile_parity(monkeypatch) -> None:
    """Exercise >=3 double-buffered tiles on CUDA (`h2d_stream` + `compute_stream` + Triton + 1-launch UVA WHT-INT4)."""
    from oasiskv.sparse_prefill import _HAS_TRITON
    import oasiskv.sparse_prefill as sp_mod

    if not _HAS_TRITON:
        pytest.skip("Triton not installed")

    L, HQ, H, D, B = 2, 24, 4, 256, 16
    cfg = OasisConfig(
        num_layers=L, num_q_heads=HQ, num_kv_heads=H, head_dim=D,
        block_size=B, max_seq_len=1024, resident_tokens=128, sink_blocks=1, local_blocks=2,
        batch_size=1, kv_dtype=torch.bfloat16, pcie_quant="wht_int4", index_quant="sphere_int4",
        streaming_prefill=True, prefill_tile_tokens=64, lazy_cpu_alloc=True, cpu_chunk_blocks=4,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=32, device="cuda", lazy_host_slabs=True, host_chunk_blocks=4)
    alloc = OasisTokenToKVPoolAllocator(pool.logical_size, pool)
    r2t = torch.zeros((2, cfg.max_seq_len), dtype=torch.int64, device="cuda")
    coord = OasisKVCoordinator(pool, alloc, r2t, max_bs=1)
    sp_cfg = SparsePrefillConfig(
        enabled=True, q_block_size=64, sink_tokens=16, local_window=64,
        topk_tokens=96, union_topk_tokens=192, dense_first_n_layers=1, min_context_for_sparse=256,
        use_dp4a=True,
    )
    runner = SimpleNamespace(
        token_to_kv_pool=pool,
        oasiskv_coordinator=coord,
        req_to_token_pool=SimpleNamespace(req_to_token=r2t),
        oasiskv_sparse_prefill_cfg=sp_cfg,
    )
    be = OasisKVAttnBackend(runner)

    triton_calls = [0]
    gather_calls = [0]
    orig_tri = sp_mod.triton_masked_prefill_attn_with_lse
    orig_gath = pool._wht_kv_lib.uva_load_prefill_blocks_chunked

    def _spy_tri(*a, **kw):
        triton_calls[0] += 1
        return orig_tri(*a, **kw)

    def _spy_gath(*a, **kw):
        gather_calls[0] += 1
        return orig_gath(*a, **kw)

    monkeypatch.setattr(sp_mod, "triton_masked_prefill_attn_with_lse", _spy_tri)
    monkeypatch.setattr(pool._wht_kv_lib, "uva_load_prefill_blocks_chunked", _spy_gath)

    torch.manual_seed(505)
    chunks = [256, 200, 144]  # total 600 tokens; chunk 1 (p=256) and chunk 2 (p=456) run sparse on layer 1
    S = sum(chunks)
    q = torch.randn((L, S, HQ, D), device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn((L, S, H, D), device="cuda", dtype=torch.bfloat16) * 0.4
    v = torch.randn((L, S, H, D), device="cuda", dtype=torch.bfloat16) * 0.4

    out_chunks = [[] for _ in range(L)]
    p_cur = 0
    for e_cur in chunks:
        last = int(r2t[0, p_cur - 1].item()) if p_cur > 0 else -1
        locs = alloc.alloc_extend(
            torch.tensor([p_cur], device="cuda"),
            torch.tensor([p_cur]),
            torch.tensor([p_cur + e_cur], device="cuda"),
            torch.tensor([p_cur + e_cur]),
            torch.tensor([last], device="cuda"),
            e_cur,
        )
        assert locs is not None
        r2t[0, p_cur : p_cur + e_cur] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([0], device="cuda"),
            extend_prefix_lens_cpu=[p_cur],
            extend_seq_lens_cpu=[e_cur],
            out_cache_loc=locs,
        )
        be.init_forward_metadata(fb)
        for l_idx in range(L):
            layer = SimpleNamespace(layer_id=l_idx, scaling=1.0 / math.sqrt(D), tp_q_head_num=HQ, v_head_dim=D)
            out_chunks[l_idx].append(
                be.forward_extend(q[l_idx, p_cur : p_cur + e_cur], k[l_idx, p_cur : p_cur + e_cur], v[l_idx, p_cur : p_cur + e_cur], layer, fb)
            )
        p_cur += e_cur
    torch.cuda.synchronize()
    assert triton_calls[0] >= 4, f"expected >=4 Triton tile calls, got {triton_calls[0]}"
    assert gather_calls[0] >= 4, f"expected >=4 fused UVA gather calls, got {gather_calls[0]}"

    # Compare final chunk layer 1 against exact PyTorch FP32 reference using the pool's host K/V.
    p = chunks[0] + chunks[1]
    e = chunks[2]
    sel = select_sparse_prefill_blocks(
        q[1, p : p + e], pool.sphere_packed[1, 0], pool.sphere_scale[1, 0],
        pool.sphere_radii[1, 0], p, B, sp_cfg, signs=pool.sphere_signs,
        rope_dim=cfg.resolved_sphere_rope_dim, beta=cfg.sphere_beta, layer_id=1,
    )
    assert not sel.dense and sel.union_tokens >= 192  # >=3 tiles of 64 tokens
    dk_ref = torch.empty((sel.union_tokens, H, D), device="cuda", dtype=torch.bfloat16)
    dv_ref = torch.empty((sel.union_tokens, H, D), device="cuda", dtype=torch.bfloat16)
    off = 0
    for ts, nt in sel.token_runs():
        pool.read_host_tile(1, 0, ts, nt, dk_ref[off : off + nt], dv_ref[off : off + nt])
        off += nt
    key_mask = sel.qblock_mask[:, :, sel.token_union_index()]
    o_p, l_p = masked_prefill_attn_with_lse(
        q[1, p : p + e], dk_ref, dv_ref, 1.0 / math.sqrt(D),
        key_mask=key_mask, q_block_size=sel.q_block_size, lse_base="log2", use_triton=False,
    )
    o_c, l_c = masked_prefill_attn_with_lse(
        q[1, p : p + e], k[1, p : p + e], v[1, p : p + e], 1.0 / math.sqrt(D),
        causal=True, lse_base="log2", use_triton=False,
    )
    from oasiskv.sparse_prefill import merge_attn_states_lse
    ref, _ = merge_attn_states_lse(o_p, l_p, o_c, l_c, lse_base="log2")
    torch.testing.assert_close(
        out_chunks[1][2].float(), ref.reshape(e, HQ * D), atol=3e-2, rtol=3e-2
    )


def test_d512_sparse_prefill_reference_exact() -> None:
    """CPU reference check: D=512 (Gemma 4 global geometry) dense-union matches exact causal attention."""
    from oasiskv.sparse_prefill import _select_triton_block_m

    assert _select_triton_block_m(128, True, 512) == 16
    assert _select_triton_block_m(64, False, 512) == 16
    assert _select_triton_block_m(24, True, 512) is None

    prior_len, chunk_len, h_q, h_kv, d, block = 96, 32, 8, 2, 512, 16
    q, k, v, signs, sp, ss, sr = _make_problem(
        prior_len, chunk_len, h_q, h_kv, d, block, seed=512
    )
    cfg = SparsePrefillConfig(
        enabled=True, q_block_size=16, sink_tokens=16, local_window=32,
        topk_tokens=64, union_topk_tokens=128, dense_first_n_layers=0,
        min_context_for_sparse=32, use_dp4a=True,
    )
    sel = select_sparse_prefill_blocks(
        q, sp, ss, sr, prior_len, block, cfg, signs=signs, rope_dim=d // 4, layer_id=2,
    )
    k_u, v_u = gather_union_kv(k[:prior_len], v[:prior_len], sel)
    out = block_sparse_prefill_attention(
        q, k_u, v_u, sel, k_chunk=k[prior_len:], v_chunk=v[prior_len:], sm_scale=1.0 / math.sqrt(d),
    )
    ref = _dense_causal(q, k, v, prior_len)
    assert sel.union_blocks.numel() == prior_len // block
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_triton_masked_prefill_d512_parity(causal: bool) -> None:
    """Verify Triton FlashAttention-2 block-sparse prefill kernel at D=512 matches FP32 reference."""
    from oasiskv.sparse_prefill import _HAS_TRITON, triton_masked_prefill_attn_with_lse

    if not _HAS_TRITON:
        pytest.skip("Triton not installed")

    torch.manual_seed(512 + int(causal))
    e, t_len, h_q, h_kv, d = 96, 256, 16, 2, 512
    q = torch.randn((e, h_q, d), device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn((t_len, h_kv, d), device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn((t_len, h_kv, d), device="cuda", dtype=torch.bfloat16) * 0.3
    q_block_size = 32
    n_qblk = (e + q_block_size - 1) // q_block_size
    if causal:
        key_mask = None
        sm_scale = 1.0  # Gemma 4 scaling=1.0
    else:
        key_mask = torch.zeros((n_qblk, h_kv, t_len), device="cuda", dtype=torch.bool)
        key_mask[:, :, :32] = True
        key_mask[0, 0, 96:144] = True
        key_mask[1, 1, 160:224] = True
        # Leave (qb=2, h_kv=0) completely masked to verify NaN-safe empty-row handling.
        key_mask[2, 0, :] = False
        sm_scale = 1.0 / math.sqrt(d)

    out_tri, lse_tri = triton_masked_prefill_attn_with_lse(
        q, k, v, sm_scale, key_mask=key_mask, q_block_size=q_block_size, causal=causal, lse_base="log2",
    )
    out_ref, lse_ref = masked_prefill_attn_with_lse(
        q, k, v, sm_scale, key_mask=key_mask, q_block_size=q_block_size, causal=causal, lse_base="log2", use_triton=False,
    )
    torch.testing.assert_close(out_tri, out_ref, atol=2.5e-2, rtol=2.5e-2)
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse_tri), finite)
    if finite.any():
        torch.testing.assert_close(lse_tri[finite], lse_ref[finite], atol=3e-2, rtol=3e-2)
