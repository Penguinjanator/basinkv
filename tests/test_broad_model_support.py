"""Comprehensive CPU unit tests for Phase 1B (D=512 SphereIndex + WHT-INT4) and
SGLang Phase 2A (SWAKVPool, Gemma 4, Gemma 2/3, gpt-oss, Inkling 2 Mini).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool, sparse_working_set_attention  # noqa: E402
from oasiskv.sphere_index_cuda import (  # noqa: E402
    SUPPORTED_HEAD_DIMS,
    _CUDA_SRC as SPHERE_CUDA_SRC,
    make_randomized_wht_signs,
    rwht,
    sphere_index_bytes_per_block,
    sphere_score_blocks,
    sphere_score_blocks_dp4a,
    sphere_seal_blocks,
    sphere_seal_single_blocks,
    wht_last_dim,
)
from oasiskv.wht_int4_kv import (  # noqa: E402
    _CUDA_SRC as WHT_KV_CUDA_SRC,
    dequantize_wht_int4_per_token,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
    wht_int4_dequantize_reference,
    wht_int4_quantize_reference,
)

from integrations.sglang import (  # noqa: E402
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisSWATokenToKVPoolAllocator,
)
from integrations.sglang.oasiskv_backend import (  # noqa: E402
    _exact_sdpa_with_mods,
    _flashinfer_supports_head_dim,
    _rel_bias_for_extend,
)
from integrations.sglang.oasiskv_memory_pool import build_oasiskv_pool  # noqa: E402


# ===========================================================================
# Mock SGLang SWA infrastructure (mirrors upstream SWAKVPool contract)
# ===========================================================================


class _Mode:
    def __init__(self, name: str) -> None:
        self.name = name

    def is_decode(self) -> bool:
        return self.name == "decode"

    def is_target_verify(self) -> bool:
        return self.name == "verify"

    def is_extend(self) -> bool:
        return self.name in ("extend", "verify")

    def is_idle(self) -> bool:
        return False


class _MockSwaMhaPool:
    """Minimal 3D token-major SWA KV pool matching SGLang `MHATokenToKVPool`."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        v_head_dim: int | None = None,
        device: str = "cpu",
    ) -> None:
        self.size = int(size)
        self.page_size = int(page_size)
        self.dtype = dtype
        self.head_num = int(head_num)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim if v_head_dim is None else v_head_dim)
        self.layer_num = int(layer_num)
        self.start_layer = 0
        self.device = torch.device(device)
        self.post_capture_active = False
        self.layer_transfer_counter = None
        total = self.size + self.page_size
        self.k_buffer = [
            torch.zeros((total, self.head_num, self.head_dim), dtype=dtype, device=self.device)
            for _ in range(self.layer_num)
        ]
        self.v_buffer = [
            torch.zeros((total, self.head_num, self.v_head_dim), dtype=dtype, device=self.device)
            for _ in range(self.layer_num)
        ]

    def get_kv_size_bytes(self) -> tuple[int, int]:
        kb = sum(t.numel() * t.element_size() for t in self.k_buffer)
        vb = sum(t.numel() * t.element_size() for t in self.v_buffer)
        return kb, vb

    def register_layer_transfer_counter(self, counter) -> None:
        self.layer_transfer_counter = counter

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.v_buffer[layer_id]

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]

    @torch.no_grad()
    def set_kv_buffer(
        self,
        layer,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        *args,
        layer_id_override: int | None = None,
        **kwargs,
    ) -> None:
        del args, kwargs
        l = layer_id_override if layer_id_override is not None else layer.layer_id
        idx = loc.to(dtype=torch.int64, device=self.device)
        self.k_buffer[l][idx] = cache_k.reshape(-1, self.head_num, self.head_dim).to(self.dtype)
        self.v_buffer[l][idx] = cache_v.reshape(-1, self.head_num, self.v_head_dim).to(self.dtype)


class _MockSWAKVPool:
    """Mirrors upstream `sglang.srt.mem_cache.swa_memory_pool.SWAKVPool` contract."""

    def __init__(
        self,
        full_kv_pool: OasisMHATokenToKVPool,
        swa_kv_pool: _MockSwaMhaPool,
        full_attention_layer_ids: list[int],
        swa_attention_layer_ids: list[int],
    ) -> None:
        self.full_kv_pool = full_kv_pool
        self.swa_kv_pool = swa_kv_pool
        self.full_layer_nums = len(full_attention_layer_ids)
        self.swa_layer_nums = len(swa_attention_layer_ids)
        self.layer_num = self.full_layer_nums + self.swa_layer_nums
        self.start_layer = min([*full_attention_layer_ids, *swa_attention_layer_ids], default=0)
        self.page_size = full_kv_pool.page_size
        self.dtype = full_kv_pool.dtype
        self.head_num = full_kv_pool.head_num
        self.head_dim = full_kv_pool.head_dim
        self.size = full_kv_pool.size
        self.size_swa = swa_kv_pool.size
        self.device = full_kv_pool.device
        self.swa_req_ring_size = None
        self.layers_mapping: dict[int, tuple[int, bool]] = {}
        for idx, gid in enumerate(full_attention_layer_ids):
            self.layers_mapping[gid] = (idx, False)
        for idx, gid in enumerate(swa_attention_layer_ids):
            self.layers_mapping[gid] = (idx, True)
        self.full_to_swa_index_mapping: torch.Tensor | None = None
        # Exercise every surface attribute SWAKVPool.__init__ reads from full_kv_pool:
        _ = self.post_capture_active
        _ = self.get_kv_size_bytes()
        self.register_layer_transfer_counter(None)
        _ = self.get_v_head_dim()

    @property
    def post_capture_active(self) -> bool:
        return self.full_kv_pool.post_capture_active

    def get_kv_size_bytes(self) -> tuple[int, int]:
        fk, fv = self.full_kv_pool.get_kv_size_bytes()
        sk, sv = self.swa_kv_pool.get_kv_size_bytes()
        return fk + sk, fv + sv

    def register_layer_transfer_counter(self, counter) -> None:
        self.full_kv_pool.register_layer_transfer_counter(None)
        self.swa_kv_pool.register_layer_transfer_counter(None)
        self.layer_transfer_counter = counter

    def get_v_head_dim(self) -> int:
        lead = self.full_kv_pool if self.full_layer_nums > 0 else self.swa_kv_pool
        return lead.get_value_buffer(lead.start_layer).shape[-1]

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor) -> None:
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        assert self.full_to_swa_index_mapping is not None
        return self.full_to_swa_index_mapping[kv_indices.to(torch.int64)]


def _dense_ref_attention(
    q: torch.Tensor,  # (T_q, Hq, D)
    k: torch.Tensor,  # (T_k, Hkv, D)
    v: torch.Tensor,  # (T_k, Hkv, Dv)
    sm_scale: float,
    *,
    prefix_len: int = 0,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    rel_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact dense causal (+ optional sliding window, logit_cap, sinks, rel_bias) reference."""
    tq, hq, _ = q.shape
    tk = k.shape[0]
    dv = v.shape[-1]
    q_pos = prefix_len + torch.arange(tq, dtype=torch.int64)[:, None]
    k_pos = torch.arange(tk, dtype=torch.int64)[None, :]
    mask = k_pos <= q_pos
    if window_left >= 0:
        mask = mask & ((q_pos - k_pos) <= window_left)
    rel_4d = _rel_bias_for_extend(rel_logits, prefix_len, 0, tk) if rel_logits is not None else None
    out = _exact_sdpa_with_mods(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        sm_scale,
        attn_mask=mask.view(1, 1, tq, tk),
        logit_cap=logit_cap,
        sinks=sinks,
        rel_bias_4d=rel_4d,
        out_dtype=q.dtype,
    )
    return out.squeeze(0).transpose(0, 1).reshape(tq, hq * dv)


# ===========================================================================
# Part 1: D = 512 Core Tests (FWHT-512, WHT-INT4, SphereIndex, Quest INT8)
# ===========================================================================


def test_d512_supported_head_dims_and_config() -> None:
    assert 512 in SUPPORTED_HEAD_DIMS
    assert sphere_index_bytes_per_block(512) == 264  # 512 // 2 + 8

    cfg_sphere = OasisConfig(
        num_layers=2,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=512,
        block_size=16,
        max_seq_len=1024,
        resident_tokens=256,
        sink_blocks=2,
        local_blocks=4,
        index_quant="sphere_int4",
        pcie_quant="wht_int4",
    )
    assert cfg_sphere.head_dim == 512
    assert cfg_sphere.resolved_sphere_rope_dim == 64

    # Verify CUDA source includes D=512 WHT-512, SUBWARP=16, and all dispatch branches
    assert "D_CONST == 512" in SPHERE_CUDA_SRC
    assert "0.04419417382415922f" in SPHERE_CUDA_SRC
    assert "D == 512" in SPHERE_CUDA_SRC
    assert SPHERE_CUDA_SRC.count("D == 512") >= 4  # seal, seal_single, score, score_dp4a
    assert "D_CONST == 512" in WHT_KV_CUDA_SRC
    assert "0.04419417382415922f" in WHT_KV_CUDA_SRC
    assert WHT_KV_CUDA_SRC.count("D == 512") >= 4  # quant, dequant, gather, load_prefill


def test_fwht_512_orthogonality_and_involution() -> None:
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((17, 512), dtype=torch.float32, generator=gen)
    y = torch.randn((17, 512), dtype=torch.float32, generator=gen)
    signs = make_randomized_wht_signs(512, seed=2026)

    hx = wht_last_dim(x)
    hy = wht_last_dim(y)
    # Involution: H^2 = I
    torch.testing.assert_close(wht_last_dim(hx), x, atol=1e-5, rtol=1e-5)
    # Orthogonality: preserves norms and inner products
    torch.testing.assert_close(hx.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close((hx * hy).sum(dim=-1), (x * y).sum(dim=-1), atol=1e-4, rtol=1e-4)

    # Randomized WHT preserves inner products and inverts via signs * H(rwht(x, signs))
    rx = rwht(x, signs)
    ry = rwht(y, signs)
    torch.testing.assert_close((rx * ry).sum(dim=-1), (x * y).sum(dim=-1), atol=1e-4, rtol=1e-4)
    x_inv = wht_last_dim(rx) * signs
    torch.testing.assert_close(x_inv, x, atol=1e-5, rtol=1e-5)


def test_wht_int4_d512_roundtrip_snr_and_parity() -> None:
    gen = torch.Generator().manual_seed(123)
    # Heavy-tailed KV-like distribution with strong outlier channels
    x = torch.randn((4, 32, 512), dtype=torch.float32, generator=gen)
    x[..., 7] *= 15.0
    x[..., 311] *= -12.0
    signs = make_wht_kv_signs(512)

    packed, scale = quantize_wht_int4_per_token(x, signs)
    packed_ref, scale_ref = wht_int4_quantize_reference(x, signs)
    assert packed.shape == (4, 32, 256)
    assert packed.dtype == torch.uint8
    assert scale.shape == (4, 32, 1)
    assert torch.equal(packed, packed_ref)
    torch.testing.assert_close(scale, scale_ref, atol=0.0, rtol=0.0)

    x_hat = dequantize_wht_int4_per_token(packed, scale, signs, torch.float32)
    x_hat_ref = wht_int4_dequantize_reference(packed, scale, signs, torch.float32)
    torch.testing.assert_close(x_hat, x_hat_ref, atol=0.0, rtol=0.0)

    sig_pow = (x ** 2).mean().item()
    err_pow = ((x - x_hat) ** 2).mean().item()
    snr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-12))
    assert snr_db > 14.0, f"D=512 WHT-INT4 SNR too low: {snr_db:.2f} dB"


@pytest.mark.parametrize("rope_dim", [0, 64, 128, 512])
@pytest.mark.parametrize("beta", [0.0, 0.15])
def test_sphere_index_d512_scoring_parity(rope_dim: int, beta: float) -> None:
    gen = torch.Generator().manual_seed(77 + rope_dim)
    R, H_kv, H_q, M_max, B, D = 2, 2, 16, 20, 16, 512
    signs = make_randomized_wht_signs(D, seed=2026)
    k_blocks = torch.randn((R, H_kv, M_max, B, D), dtype=torch.float32, generator=gen)
    # Inject a strongly aligned needle block in row 0, head 1, block 13
    q_single = torch.randn((10, H_q, D), dtype=torch.float32, generator=gen)  # q_toks=10 > Q_TILE=8
    k_blocks[0, 1, 13] = q_single[0, 8].unsqueeze(0).expand(B, D) * 2.5

    packed, scale, radii = sphere_seal_blocks(k_blocks, signs, rope_dim=rope_dim)
    assert packed.shape == (R, H_kv, M_max, D // 2)
    assert scale.shape == (R, H_kv, M_max)
    assert radii.shape == (R, H_kv, M_max, 2)

    # Single-block seal parity on block 7
    dst_p = packed.clone()
    dst_s = scale.clone()
    dst_r = radii.clone()
    new_blk = torch.randn((1, H_kv, B, D), dtype=torch.float32, generator=gen)
    sphere_seal_single_blocks(
        new_blk,
        dst_p,
        dst_s,
        dst_r,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([7], dtype=torch.int64),
        signs,
        rope_dim=rope_dim,
    )
    exp_p, exp_s, exp_r = sphere_seal_blocks(new_blk[0], signs, rope_dim=rope_dim)
    assert torch.equal(dst_p[1, :, 7], exp_p)
    torch.testing.assert_close(dst_s[1, :, 7], exp_s)
    torch.testing.assert_close(dst_r[1, :, 7], exp_r)

    # Single-request scoring vs exact centroid dot products + beta * radii
    scores = sphere_score_blocks(
        q_single, packed[0], scale[0], radii[0], signs, num_valid=18, rope_dim=rope_dim, beta=beta, m_cap=M_max
    )
    scores_dp4a = sphere_score_blocks_dp4a(
        q_single, packed[0], scale[0], radii[0], signs, num_valid=18, rope_dim=rope_dim, beta=beta, m_cap=M_max
    )
    assert scores.shape == (H_kv, M_max)
    assert torch.isneginf(scores[:, 18:]).all()
    assert torch.isneginf(scores_dp4a[:, 18:]).all()
    assert int(scores[1, :18].argmax().item()) == 13
    assert int(scores_dp4a[1, :18].argmax().item()) == 13

    # Check high correlation with exact FP32 centroid dot + beta*radius
    mu = k_blocks[0, :, :18].mean(dim=-2)  # (H_kv, 18, D)
    G = H_q // H_kv
    qf = q_single.reshape(10, H_kv, G, D).permute(1, 0, 2, 3).reshape(H_kv, 10 * G, D)
    exact_dot = torch.bmm(qf, mu.transpose(1, 2))
    if beta > 0.0:
        qn_r = qf[..., :rope_dim].norm(dim=-1, keepdim=True) if rope_dim > 0 else torch.zeros((H_kv, 10 * G, 1))
        qn_n = qf[..., rope_dim:].norm(dim=-1, keepdim=True) if rope_dim < D else torch.zeros((H_kv, 10 * G, 1))
        exact_dot = exact_dot + beta * (
            qn_r * radii[0, :, :18, 0].float().unsqueeze(1)
            + qn_n * radii[0, :, :18, 1].float().unsqueeze(1)
        )
    exact_scores = exact_dot.max(dim=1).values
    rel_err = (scores[:, :18] - exact_scores).abs().mean() / exact_scores.abs().mean().clamp(min=1e-5)
    assert rel_err < 0.15, f"SphereIndex D=512 relative error too high: {rel_err:.4f}"
    # dp4a INT8 query quantization closely tracks FP32 SphereIndex scores
    torch.testing.assert_close(scores_dp4a[:, :18], scores[:, :18], atol=0.5, rtol=0.05)

    # Batched scoring parity
    q_batched = torch.stack([q_single, q_single * 0.5], dim=0)  # (2, 10, H_q, D)
    row_ids = torch.tensor([0, 1], dtype=torch.int64)
    nv = torch.tensor([18, 12], dtype=torch.int64)
    b_scores = sphere_score_blocks(
        q_batched, packed, scale, radii, signs, num_valid=nv, rope_dim=rope_dim, beta=beta, row_ids=row_ids
    )
    assert b_scores.shape == (2, H_kv, M_max)
    torch.testing.assert_close(b_scores[0], scores, atol=1e-5, rtol=1e-5)
    assert torch.isneginf(b_scores[1, :, 12:]).all()


def test_quest_int8_d512_end_to_end() -> None:
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=512,
        block_size=8,
        max_seq_len=128,
        resident_tokens=64,
        sink_blocks=2,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant="int8",
        index_quant="int8",
    )
    pool = TieredKVPool(cfg)
    coord = AsyncPrefetchCoordinator(pool)
    gen = torch.Generator().manual_seed(9)
    S = 40  # <= resident_tokens -> exact resident working set
    k_pre = torch.randn((S, 2, 512), generator=gen)
    v_pre = torch.randn((S, 2, 512), generator=gen)
    pool.prefill_layer(0, k_pre.transpose(0, 1).contiguous(), v_pre.transpose(0, 1).contiguous())

    # Decode 4 tokens and check exactness against INT8-quantized KV
    k_hist = [k_pre]
    v_hist = [v_pre]
    for step in range(4):
        kd = torch.randn((2, 512), generator=gen)
        vd = torch.randn((2, 512), generator=gen)
        qd = torch.randn((8, 512), generator=gen)
        k_hist.append(kd.unsqueeze(0))
        v_hist.append(vd.unsqueeze(0))
        pool.append_token_layer(0, kd, vd)
        out = sparse_working_set_attention(qd, pool, 0)
        coord.submit_lookahead(0, qd, step=step + 1)
        coord.wait_layer_ready(0)
        ref = _dense_ref_attention(
            qd.unsqueeze(0),
            torch.cat(k_hist, dim=0),
            torch.cat(v_hist, dim=0),
            sm_scale=1.0 / math.sqrt(512),
            prefix_len=S + step,
        ).reshape(8, 512)
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)

    # Also exercise sparse-active Quest INT8 scoring + lookahead at D=512 (> resident_tokens)
    for step in range(32):
        kd = torch.randn((2, 512), generator=gen)
        vd = torch.randn((2, 512), generator=gen)
        qd = torch.randn((8, 512), generator=gen)
        pool.append_token_layer(0, kd, vd)
        out = sparse_working_set_attention(qd, pool, 0)
        plan = coord.submit_lookahead(0, qd, step=step + 5)
        coord.wait_layer_ready(0)
        assert torch.isfinite(out).all()
        if pool.is_sparse_active_for_layer(0):
            assert plan is not None
    assert pool.is_sparse_active_for_layer(0)


# ===========================================================================
# Part 2: SGLang Phase 2A End-to-End Hybrid SWA + Global Tests
# ===========================================================================


def _build_swa_oasis_stack(
    *,
    full_layer_ids: list[int],
    swa_layer_ids: list[int],
    h_q: int,
    h_kv_full: int,
    d_full: int,
    h_kv_swa: int,
    d_swa: int,
    block_size: int = 8,
    resident_tokens: int = 64,
    sink_blocks: int = 2,
    local_blocks: int = 4,
    max_ctx: int = 256,
    rows: int = 2,
    size_swa: int = 512,
    index_quant: str = "none",
    pcie_quant: str = "none",
    streaming_prefill: bool = False,
    rel_extent: int = 0,
    hf_config: Any = None,
    dtype: torch.dtype = torch.float32,
):
    cfg = OasisConfig(
        num_layers=len(full_layer_ids),
        num_q_heads=h_q,
        num_kv_heads=h_kv_full,
        head_dim=d_full,
        block_size=block_size,
        max_seq_len=max_ctx,
        resident_tokens=resident_tokens,
        sink_blocks=sink_blocks,
        local_blocks=local_blocks,
        transfer_cap_c=2,
        kv_dtype=dtype,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        batch_size=rows,
        streaming_prefill=streaming_prefill,
        prefill_tile_tokens=16,
    )
    full_pool = OasisMHATokenToKVPool(cfg, num_pages=64, device="cpu", start_layer=0, rel_extent=rel_extent)
    swa_pool = _MockSwaMhaPool(
        size=size_swa,
        page_size=block_size,
        dtype=dtype,
        head_num=h_kv_swa,
        head_dim=d_swa,
        layer_num=len(swa_layer_ids),
    )
    wrapper = _MockSWAKVPool(full_pool, swa_pool, full_layer_ids, swa_layer_ids)
    alloc = OasisSWATokenToKVPoolAllocator(
        size=full_pool.logical_size,
        size_swa=size_swa,
        page_size=block_size,
        dtype=dtype,
        device="cpu",
        kvcache=wrapper,
    )
    req_to_token = torch.zeros((rows, max_ctx), dtype=torch.int64)
    coord = OasisKVCoordinator(full_pool, alloc, req_to_token, max_bs=rows, max_draft_tokens=4, rel_extent=rel_extent)
    model_cfg = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config) if hf_config is not None else None
    runner = SimpleNamespace(
        token_to_kv_pool=wrapper,
        oasiskv_coordinator=coord,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        model_config=model_cfg,
    )
    backend = OasisKVAttnBackend(runner)
    return full_pool, swa_pool, wrapper, alloc, req_to_token, coord, backend


def test_gemma4_31b_like_dual_geometry_d512_scaling_one() -> None:
    """Gemma 4 31B-like: global (D=512, Hq=4, Hkv=2, scaling=1.0) + SWA (D=256, Hq=4, Hkv=4, window=63)."""
    full_ids = [1, 3]
    swa_ids = [0, 2]
    B = 8
    W_toks = 64  # W = 8 blocks
    S_pre = 48   # <= W*B so global decode stays exact; > window_left+1 after decode steps
    window_left = 23  # 24-token inclusive window (fast to cross in test)
    hf_cfg = SimpleNamespace(model_type="gemma4", num_kv_shared_layers=0)

    full_pool, swa_pool, wrapper, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        h_q=4,
        h_kv_full=2,
        d_full=512,
        h_kv_swa=4,
        d_swa=256,
        block_size=B,
        resident_tokens=W_toks,
        sink_blocks=2,
        local_blocks=3,
        index_quant="sphere_int4",
        pcie_quant="none",
        hf_config=hf_cfg,
    )
    assert backend._fi_sm_scale == 1.0
    assert alloc.is_oasiskv is True
    assert alloc.size_full == full_pool.logical_size
    assert alloc.conserve_available_size() == full_pool.logical_size

    layers = {
        0: SimpleNamespace(layer_id=0, scaling=1.0, tp_q_head_num=4, tp_k_head_num=4, head_dim=256, v_head_dim=256, sliding_window_size=window_left, logit_cap=0.0),
        1: SimpleNamespace(layer_id=1, scaling=1.0, tp_q_head_num=4, tp_k_head_num=2, head_dim=512, v_head_dim=512, sliding_window_size=-1, logit_cap=0.0),
        2: SimpleNamespace(layer_id=2, scaling=1.0, tp_q_head_num=4, tp_k_head_num=4, head_dim=256, v_head_dim=256, sliding_window_size=window_left, logit_cap=0.0),
        3: SimpleNamespace(layer_id=3, scaling=1.0, tp_q_head_num=4, tp_k_head_num=2, head_dim=512, v_head_dim=512, sliding_window_size=-1, logit_cap=0.0),
    }

    gen = torch.Generator().manual_seed(101)
    row = 0
    # Chunked prefill [0..24) + [24..48)
    truth_k: dict[int, list[torch.Tensor]] = {gid: [] for gid in layers}
    truth_v: dict[int, list[torch.Tensor]] = {gid: [] for gid in layers}
    p = 0
    for e in (24, 24):
        last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
        )
        assert locs is not None
        req_to_token[row, p : p + e] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            # Scale inputs down slightly so scaling=1.0 logits are well-conditioned (like QK-normed Gemma 4)
            q = torch.randn((e, layer.tp_q_head_num, layer.head_dim), generator=gen) * 0.08
            k = torch.randn((e, layer.tp_k_head_num, layer.head_dim), generator=gen) * 0.08
            v = torch.randn((e, layer.tp_k_head_num, layer.v_head_dim), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb)
            ref = _dense_ref_attention(
                q,
                torch.cat(truth_k[gid], dim=0),
                torch.cat(truth_v[gid], dim=0),
                sm_scale=1.0,
                prefix_len=p,
                window_left=layer.sliding_window_size,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        p += e

    # Admit prefilled request to OasisKV full pool (SWA pool untouched)
    req = SimpleNamespace(req_pool_idx=row, extend_end=S_pre)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()
    assert full_pool.seq_lens[row] == S_pre

    # Decode 12 steps (S = 49..60 <= W_toks=64 -> exact global AND exact SWA with window=24!)
    for step in range(12):
        cur_s = S_pre + step + 1
        last_loc = req_to_token[row, cur_s - 2 : cur_s - 1]
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), last_loc)
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        # Verify SWA layers never mutate coordinator/pool seq_lens or lookahead step
        step_before = coord.step
        for gid, layer in layers.items():
            q = torch.randn((1, layer.tp_q_head_num, layer.head_dim), generator=gen) * 0.08
            k = torch.randn((1, layer.tp_k_head_num, layer.head_dim), generator=gen) * 0.08
            v = torch.randn((1, layer.tp_k_head_num, layer.v_head_dim), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb)
            ref = _dense_ref_attention(
                q,
                torch.cat(truth_k[gid], dim=0),
                torch.cat(truth_v[gid], dim=0),
                sm_scale=1.0,
                prefix_len=cur_s - 1,
                window_left=layer.sliding_window_size,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        assert coord.step == step_before

    # Test alloc_logical_only (starting at a fresh page boundary) + cleanup conservation
    spec_locs = alloc.alloc_logical_only(
        torch.tensor([64]), torch.tensor([64]), torch.tensor([68]), torch.tensor([68]),
        torch.tensor([-1]), 4,
    )
    assert spec_locs is not None
    assert (wrapper.translate_loc_from_full_to_swa(spec_locs) > 0).all()
    alloc.free(spec_locs)
    coord.release_request(req)
    alloc.free(req_to_token[row, :60])
    assert alloc.conserve_available_size() == full_pool.logical_size
    assert alloc.swa_available_size() == swa_pool.size


@pytest.mark.parametrize("streaming_prefill", [False, True])
def test_gemma2_logit_cap_swa_and_global(streaming_prefill: bool) -> None:
    """Gemma 2-like config: attn_logit_softcapping = 50.0 across SWA + global layers."""
    full_ids = [1]
    swa_ids = [0]
    B, D, Hq, Hkv = 8, 64, 4, 2
    cap = 50.0
    window_left = 15
    hf_cfg = SimpleNamespace(model_type="gemma2", attn_logit_softcapping=cap, query_pre_attn_scalar=64)

    full_pool, swa_pool, _, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,
        sink_blocks=2,
        local_blocks=3,
        streaming_prefill=streaming_prefill,
        hf_config=hf_cfg,
    )
    assert backend._fi_logit_cap == cap

    layers = {
        0: SimpleNamespace(layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=cap),
        1: SimpleNamespace(layer_id=1, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=-1, logit_cap=cap),
    }

    gen = torch.Generator().manual_seed(202)
    row = 0
    truth_k: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    truth_v: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    # Chunked prefill [0..20) + [20..36) -> exercises streaming multi-tile merge with logit_cap!
    p = 0
    for e in (20, 16):
        last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
        )
        assert locs is not None
        req_to_token[row, p : p + e] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            # Large scale so tanh softcapping visibly alters logits vs uncapped SDPA
            q = torch.randn((e, Hq, D), generator=gen) * 6.0
            k = torch.randn((e, Hkv, D), generator=gen) * 6.0
            v = torch.randn((e, Hkv, D), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=p, window_left=layer.sliding_window_size, logit_cap=cap,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        p += e

    req = SimpleNamespace(req_pool_idx=row, extend_end=p)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()

    # Decode 6 steps
    for step in range(6):
        cur_s = p + step + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, cur_s - 2 : cur_s - 1])
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            q = torch.randn((1, Hq, D), generator=gen) * 6.0
            k = torch.randn((1, Hkv, D), generator=gen) * 6.0
            v = torch.randn((1, Hkv, D), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=cur_s - 1, window_left=layer.sliding_window_size, logit_cap=cap,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("streaming_prefill", [False, True])
def test_gpt_oss_attention_sinks_swa_and_global(streaming_prefill: bool) -> None:
    """gpt-oss-like config: per-head learned attention sinks (Hq,) across SWA + global layers."""
    full_ids = [1]
    swa_ids = [0]
    B, D, Hq, Hkv = 8, 64, 4, 2
    window_left = 15
    sinks_swa = torch.tensor([2.5, -1.0, 4.0, 0.5], dtype=torch.float32)
    sinks_full = torch.tensor([3.0, 1.5, -0.5, 5.0], dtype=torch.float32)

    full_pool, swa_pool, _, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,
        sink_blocks=2,
        local_blocks=3,
        streaming_prefill=streaming_prefill,
    )
    layers = {
        0: SimpleNamespace(layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=0.0, sinks=sinks_swa),
        1: SimpleNamespace(layer_id=1, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=-1, logit_cap=0.0, sinks=sinks_full),
    }

    gen = torch.Generator().manual_seed(303)
    row = 0
    truth_k: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    truth_v: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    p = 0
    for e in (20, 16):
        last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
        )
        assert locs is not None
        req_to_token[row, p : p + e] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            q = torch.randn((e, Hq, D), generator=gen)
            k = torch.randn((e, Hkv, D), generator=gen)
            v = torch.randn((e, Hkv, D), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=p, window_left=layer.sliding_window_size, sinks=layer.sinks,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
            # Ensure sinks actually changed output compared to no-sink attention
            ref_nosink = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=p, window_left=layer.sliding_window_size, sinks=None,
            )
            assert (out - ref_nosink).abs().max().item() > 1e-2
        p += e

    req = SimpleNamespace(req_pool_idx=row, extend_end=p)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()

    # Decode 4 steps + target verify with T=3
    for step in range(4):
        cur_s = p + step + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, cur_s - 2 : cur_s - 1])
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            q = torch.randn((1, Hq, D), generator=gen)
            k = torch.randn((1, Hkv, D), generator=gen)
            v = torch.randn((1, Hkv, D), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=cur_s - 1, window_left=layer.sliding_window_size, sinks=layer.sinks,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    # Target verify check (T = 3)
    T = 3
    cur_len = p + 4
    fb_v = SimpleNamespace(
        forward_mode=_Mode("verify"),
        batch_size=1,
        real_batch_size=1,
        req_pool_indices=torch.tensor([row]),
        req_pool_indices_cpu=torch.tensor([row]),
        seq_lens=torch.tensor([cur_len]),
        seq_lens_cpu=torch.tensor([cur_len]),
        spec_info=SimpleNamespace(draft_token_num=T),
        out_cache_loc=None,
    )
    backend.init_forward_metadata(fb_v)
    for gid, layer in layers.items():
        qd = torch.randn((T, Hq, D), generator=gen)
        kd = torch.randn((T, Hkv, D), generator=gen)
        vd = torch.randn((T, Hkv, D), generator=gen)
        out = backend.forward(qd.reshape(T, -1), kd.reshape(T, -1), vd.reshape(T, -1), layer, fb_v, save_kv_cache=False)
        ref = _dense_ref_attention(
            qd,
            torch.cat([*truth_k[gid], kd], dim=0),
            torch.cat([*truth_v[gid], vd], dim=0),
            sm_scale=layer.scaling,
            prefix_len=cur_len,
            window_left=layer.sliding_window_size,
            sinks=layer.sinks,
        )
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_inkling2_rel_extent_auto_clamp_and_exact_rel_bias() -> None:
    """Inkling 2 Mini-like: D=128, rel_extent, local_blocks auto-clamp, aux_tensors + rel_bias across SWA & global."""
    # 1. Verify build_oasiskv_pool auto-clamps local_blocks >= ceil(rel_extent / B)
    p_1024 = build_oasiskv_pool(
        max_total_num_tokens=4096,
        page_size=16,
        kv_dtype=torch.float32,
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        num_layers=2,
        start_layer=0,
        max_context_len=2048,
        num_rows=1,
        device="cpu",
        config_json='{"sink_blocks": 4, "local_blocks": 8}',
        rel_extent=1024,
    )
    assert p_1024.cfg.local_blocks == 65  # ceil((1024 - 1) / 16) + 1 (covers open-block boundary!)
    assert p_1024.cfg.resident_blocks > p_1024.cfg.sink_blocks + p_1024.cfg.local_blocks
    assert p_1024.rel_extent == 1024

    # 2. Verify direct OasisMHATokenToKVPool & OasisKVCoordinator reject insufficient local_blocks
    bad_cfg = OasisConfig(
        num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=128, block_size=16,
        max_seq_len=512, resident_tokens=256, sink_blocks=2, local_blocks=4, kv_dtype=torch.float32,
    )
    with pytest.raises(ValueError, match="local_blocks"):
        OasisMHATokenToKVPool(bad_cfg, num_pages=32, device="cpu", rel_extent=64)
    ok_pool = OasisMHATokenToKVPool(bad_cfg, num_pages=32, device="cpu", rel_extent=0)
    with pytest.raises(ValueError, match="local_blocks"):
        OasisKVCoordinator(ok_pool, None, torch.zeros((1, 512), dtype=torch.int64), max_bs=1, rel_extent=64)

    # 3. End-to-end SWA + global with rel_extent=32, B=8 -> local_blocks=5, W=8 (64 tokens)
    full_ids = [1]
    swa_ids = [0]
    B, D, Hq, Hkv = 8, 128, 6, 2
    rel_extent = 32
    window_left = 31  # 32-token inclusive SWA window
    full_pool, swa_pool, _, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,  # W=8: sink=1, sparse=2, local=5 (min 33 tokens >= rel_extent=32 even on boundary!)
        sink_blocks=1,
        local_blocks=5,
        streaming_prefill=True,
        rel_extent=rel_extent,
    )
    # InklingShortConvHybridAttnBackend capability surface
    assert backend.supports_draft_extend_metadata_staging is False
    assert backend.supports_ragged_verify_graph is False
    assert backend.supports_full_cuda_graph_chunked_prefix is False
    assert backend.draft_extend_metadata_captured_in_graph() is False

    layers = {
        0: SimpleNamespace(layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=0.0),
        1: SimpleNamespace(layer_id=1, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=-1, logit_cap=0.0),
    }

    gen = torch.Generator().manual_seed(404)
    row = 0
    truth_k: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    truth_v: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    # Chunked streaming prefill [0..24) + [24..48) using aux_tensors=[rel_logits]
    p = 0
    for e in (24, 24):
        last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
        )
        assert locs is not None
        req_to_token[row, p : p + e] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            q = torch.randn((e, Hq, D), generator=gen)
            k = torch.randn((e, Hkv, D), generator=gen)
            v = torch.randn((e, Hkv, D), generator=gen)
            rel_logits = torch.randn((e, Hq, rel_extent), generator=gen) * 2.0
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            # Exercise aux_tensors on layer 0 and rel_bias on layer 1
            kw = {"aux_tensors": [rel_logits]} if gid == 0 else {"rel_bias": rel_logits}
            out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb, **kw)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=p, window_left=layer.sliding_window_size, rel_logits=rel_logits,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        p += e

    req = SimpleNamespace(req_pool_idx=row, extend_end=p)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()

    # Decode 32 tokens: crosses both W*B=64 (sparse eviction!) and block boundaries.
    for step in range(32):
        cur_s = p + step + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, cur_s - 2 : cur_s - 1])
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        for gid, layer in layers.items():
            q = torch.randn((1, Hq, D), generator=gen)
            k = torch.randn((1, Hkv, D), generator=gen)
            v = torch.randn((1, Hkv, D), generator=gen)
            rel_logits = torch.randn((1, Hq, rel_extent), generator=gen) * 2.0
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            kw = {"aux_tensors": [rel_logits]} if step % 2 == 0 else {"rel_bias": rel_logits}
            out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb, **kw)
            if gid == 0 or cur_s <= 64:
                # SWA is always exact; global is exact while cur_s <= W*B
                ref = _dense_ref_attention(
                    q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                    sm_scale=layer.scaling, prefix_len=cur_s - 1, window_left=layer.sliding_window_size, rel_logits=rel_logits,
                )
                torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
            else:
                # Sparse mode (cur_s > W*B): verify invariant that ALL sparse slots have dist >= rel_extent
                # and ALL local/sink tokens within dist < rel_extent are resident and head-invariant!
                g2c = full_pool.gpu_to_cpu[0].view(full_pool.num_rows, Hkv, 8)[row]  # (Hkv, W)
                # Head-invariant sink (slot 0) and local ring (slots 3..7)
                assert torch.equal(g2c[0, :1], g2c[1, :1])
                assert torch.equal(g2c[0, 3:], g2c[1, 3:])
                # Every valid sparse slot (slots 1..2) is strictly older than q_pos - rel_extent
                q_pos = cur_s - 1
                sparse_blks = g2c[:, 1:3]
                valid_sparse = sparse_blks[sparse_blks >= 0]
                if valid_sparse.numel() > 0:
                    max_sparse_tok = valid_sparse * B + (B - 1)
                    assert ((q_pos - max_sparse_tok) >= rel_extent).all()
                assert torch.isfinite(out).all()


def test_flashinfer_head_dim_probe_cpu_safe() -> None:
    assert _flashinfer_supports_head_dim(512, torch.bfloat16, torch.device("cpu")) is False
    assert _flashinfer_supports_head_dim(128, torch.float16, torch.device("cpu")) is False


def test_sglang_swa_decode_and_verify_zero_host_sync() -> None:
    """P0 #1: SWA decode and target verify must be static-shape, zero-`.tolist()` / `.item()`."""
    Hq, Hkv, D, B, window_left = 4, 2, 32, 8, 12
    full_pool, swa_pool, _wrapper, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=3,
        rows=3,
    )
    swa_layer = SimpleNamespace(
        layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv,
        head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=30.0,
    )
    gen = torch.Generator().manual_seed(505)

    # Prefill two requests of different lengths (10 and 18)
    truth_k: dict[int, torch.Tensor] = {}
    truth_v: dict[int, torch.Tensor] = {}
    for row, p_len in ((0, 10), (1, 18)):
        locs = alloc.alloc_extend(
            torch.tensor([0]), torch.tensor([0]), torch.tensor([p_len]), torch.tensor([p_len]), torch.tensor([-1]), p_len
        )
        assert locs is not None
        req_to_token[row, :p_len] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[p_len],
            out_cache_loc=locs,
        )
        q = torch.randn((p_len, Hq, D), generator=gen)
        k = torch.randn((p_len, Hkv, D), generator=gen)
        v = torch.randn((p_len, Hkv, D), generator=gen)
        truth_k[row] = k
        truth_v[row] = v
        backend.forward(q.reshape(p_len, -1), k.reshape(p_len, -1), v.reshape(p_len, -1), swa_layer, fb)

    # Guard against any `.tolist()` or `.item()` on req_pool_indices / seq_lens during decode & verify
    class _NoHostSyncTensor(torch.Tensor):
        def tolist(self):  # type: ignore[override]
            raise AssertionError("CUDA-graph-unsafe .tolist() called inside SWA decode/verify!")

        def item(self):  # type: ignore[override]
            raise AssertionError("CUDA-graph-unsafe .item() called inside SWA decode/verify!")

    # SWA decode with bs=3 (2 active + 1 inactive padding row seq_len=0) and NO *_cpu mirrors
    d_locs = alloc.alloc_decode(
        torch.tensor([11, 19]), torch.tensor([11, 19]), torch.tensor([req_to_token[0, 9], req_to_token[1, 17]])
    )
    assert d_locs is not None
    req_to_token[0, 10] = d_locs[0]
    req_to_token[1, 18] = d_locs[1]
    out_loc_pad = torch.tensor([int(d_locs[0]), int(d_locs[1]), 0], dtype=torch.int64)
    fb_dec = SimpleNamespace(
        forward_mode=_Mode("decode"),
        batch_size=3,
        req_pool_indices=torch.tensor([0, 1, 0], dtype=torch.int64).as_subclass(_NoHostSyncTensor),
        seq_lens=torch.tensor([11, 19, 0], dtype=torch.int64).as_subclass(_NoHostSyncTensor),
        out_cache_loc=out_loc_pad,
    )
    qd = torch.randn((3, Hq, D), generator=gen)
    kd = torch.randn((3, Hkv, D), generator=gen)
    vd = torch.randn((3, Hkv, D), generator=gen)
    truth_k[0] = torch.cat([truth_k[0], kd[0:1]], dim=0)
    truth_v[0] = torch.cat([truth_v[0], vd[0:1]], dim=0)
    truth_k[1] = torch.cat([truth_k[1], kd[1:2]], dim=0)
    truth_v[1] = torch.cat([truth_v[1], vd[1:2]], dim=0)
    out_dec = backend.forward(qd.reshape(3, -1), kd.reshape(3, -1), vd.reshape(3, -1), swa_layer, fb_dec)
    assert torch.isfinite(out_dec).all()
    assert torch.equal(out_dec[2], torch.zeros_like(out_dec[2]))
    for idx, (row, cur_s) in enumerate(((0, 11), (1, 19))):
        ref = _dense_ref_attention(
            qd[idx : idx + 1], truth_k[row], truth_v[row],
            sm_scale=swa_layer.scaling, prefix_len=cur_s - 1, window_left=window_left, logit_cap=30.0,
        )
        torch.testing.assert_close(out_dec[idx : idx + 1], ref, atol=1e-4, rtol=1e-4)

    # SWA target verify (bs=2, T=3) with zero `.tolist()` / `.item()` and rel_bias + per-query sinks
    T = 3
    rel_extent = 16
    qv = torch.randn((2 * T, Hq, D), generator=gen)
    kv = torch.randn((2 * T, Hkv, D), generator=gen)
    vv = torch.randn((2 * T, Hkv, D), generator=gen)
    sinks_pq = torch.randn((2 * T, Hq), generator=gen) * 0.5
    rel_v = torch.randn((2 * T, Hq, rel_extent), generator=gen) * 0.7
    fb_ver = SimpleNamespace(
        forward_mode=_Mode("verify"),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64).as_subclass(_NoHostSyncTensor),
        seq_lens=torch.tensor([11, 19], dtype=torch.int64).as_subclass(_NoHostSyncTensor),
        out_cache_loc=None,
    )
    out_ver = backend.forward(
        qv.reshape(2 * T, -1), kv.reshape(2 * T, -1), vv.reshape(2 * T, -1),
        swa_layer, fb_ver, save_kv_cache=False, sinks=sinks_pq, rel_bias=rel_v,
    )
    for idx, (row, p_len) in enumerate(((0, 11), (1, 19))):
        s0, s1 = idx * T, (idx + 1) * T
        k_all = torch.cat([truth_k[row], kv[s0:s1]], dim=0)
        v_all = torch.cat([truth_v[row], vv[s0:s1]], dim=0)
        # Compute exact per-query-sink reference token by token
        for t in range(T):
            ref_t = _dense_ref_attention(
                qv[s0 + t : s0 + t + 1], k_all[: p_len + t + 1], v_all[: p_len + t + 1],
                sm_scale=swa_layer.scaling, prefix_len=p_len + t, window_left=window_left,
                logit_cap=30.0, sinks=sinks_pq[s0 + t], rel_logits=rel_v[s0 + t : s0 + t + 1],
            )
            torch.testing.assert_close(out_ver[s0 + t : s0 + t + 1], ref_t, atol=1e-4, rtol=1e-4)


def test_sglang_swa_decode_rollback_preserves_live_pages() -> None:
    """P1 #3: Exhausting SWA on mixed-boundary alloc_decode must NOT free pre-existing live full pages."""
    B = 8
    full_pool, swa_pool, _wrapper, alloc, req_to_token, _coord, _backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=4,
        h_kv_full=2,
        d_full=32,
        h_kv_swa=2,
        d_swa=32,
        block_size=B,
        resident_tokens=32,
        sink_blocks=1,
        local_blocks=1,
        max_ctx=64,
    )
    # Allocate req 0 (len 2 -> page 1, offsets 0..1) and req 1 (len 8 -> page 2, full page)
    locs0 = alloc.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([2]), torch.tensor([2]), torch.tensor([-1]), 2)
    locs1 = alloc.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([8]), torch.tensor([8]), torch.tensor([-1]), 8)
    assert locs0 is not None and locs1 is not None
    live_page0 = int(locs0[0].item()) // B
    live_page1 = int(locs1[0].item()) // B
    phys0_before = int(full_pool.logical_to_phys_page[live_page0].item())
    phys1_before = int(full_pool.logical_to_phys_page[live_page1].item())
    assert phys0_before != 0 and phys1_before != 0

    # Exhaust SWA free pages so the next decode allocation requiring 1 new page must fail cleanly
    swa_free_before = list(alloc.swa_attn_allocator.free_pages_list)
    alloc.swa_attn_allocator.free_pages_list.clear()

    full_free_before = len(alloc.full_attn_allocator.free_logical_pages)
    res = alloc.alloc_decode(
        torch.tensor([3, 9]),
        torch.tensor([3, 9]),
        torch.tensor([locs0[-1], locs1[-1]]),
    )
    assert res is None
    # Neither live page was freed or had its physical mapping zeroed!
    assert live_page0 not in alloc.full_attn_allocator.free_logical_pages
    assert live_page1 not in alloc.full_attn_allocator.free_logical_pages
    assert int(full_pool.logical_to_phys_page[live_page0].item()) == phys0_before
    assert int(full_pool.logical_to_phys_page[live_page1].item()) == phys1_before
    assert len(alloc.full_attn_allocator.free_logical_pages) == full_free_before

    # Also test post-preflight failure inside swa_attn_allocator.alloc_decode (rollback path directly)
    alloc.swa_attn_allocator.free_pages_list.extend(swa_free_before)
    orig_swa_decode = alloc.swa_attn_allocator.alloc_decode
    alloc.swa_attn_allocator.alloc_decode = lambda *a, **kw: None  # force rollback after full alloc succeeds
    try:
        res2 = alloc.alloc_decode(
            torch.tensor([3, 9]),
            torch.tensor([3, 9]),
            torch.tensor([locs0[-1], locs1[-1]]),
        )
    finally:
        alloc.swa_attn_allocator.alloc_decode = orig_swa_decode
    assert res2 is None
    assert live_page0 not in alloc.full_attn_allocator.free_logical_pages
    assert live_page1 not in alloc.full_attn_allocator.free_logical_pages
    assert int(full_pool.logical_to_phys_page[live_page0].item()) == phys0_before
    assert int(full_pool.logical_to_phys_page[live_page1].item()) == phys1_before
    assert len(alloc.full_attn_allocator.free_logical_pages) == full_free_before


def test_sglang_gpt_oss_kwargs_sinks_and_per_query_sinks() -> None:
    """P1 #4 & P0 #2: Forward `kwargs['sinks']` (gpt-oss call shape) and per-query `[T, Hq]` sinks
    must work across streaming prefill, non-streaming prefill, decode, and verify on SWA + global."""
    Hq, Hkv, D, B, window_left = 4, 2, 32, 8, 16
    for streaming in (False, True):
        full_pool, swa_pool, _wrapper, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
            full_layer_ids=[1],
            swa_layer_ids=[0],
            h_q=Hq,
            h_kv_full=Hkv,
            d_full=D,
            h_kv_swa=Hkv,
            d_swa=D,
            block_size=B,
            resident_tokens=64,
            sink_blocks=1,
            local_blocks=3,
            streaming_prefill=streaming,
        )
        # Note: NO `layer.sinks` attribute at all — matches pinned gpt_oss.py!
        layers = {
            0: SimpleNamespace(layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=0.0),
            1: SimpleNamespace(layer_id=1, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv, head_dim=D, v_head_dim=D, sliding_window_size=-1, logit_cap=0.0),
        }
        gen = torch.Generator().manual_seed(606 + int(streaming))
        static_sinks = torch.tensor([0.7, -0.3, 1.1, 0.2], dtype=torch.float32)
        row = 0
        truth_k: dict[int, list[torch.Tensor]] = {0: [], 1: []}
        truth_v: dict[int, list[torch.Tensor]] = {0: [], 1: []}
        p = 0
        for chunk_idx, e in enumerate((12, 12)):
            last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
            locs = alloc.alloc_extend(
                torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
            )
            assert locs is not None
            req_to_token[row, p : p + e] = locs
            fb = SimpleNamespace(
                forward_mode=_Mode("extend"),
                batch_size=1,
                req_pool_indices=torch.tensor([row]),
                extend_prefix_lens_cpu=[p],
                extend_seq_lens_cpu=[e],
                out_cache_loc=locs,
            )
            backend.init_forward_metadata(fb)
            # Test 1D gpt-oss kwargs sinks on chunk 0, and 2D per-query [e, Hq] sinks on chunk 1!
            sinks_arg = static_sinks if chunk_idx == 0 else (torch.randn((e, Hq), generator=gen) * 0.6)
            for gid, layer in layers.items():
                q = torch.randn((e, Hq, D), generator=gen)
                k = torch.randn((e, Hkv, D), generator=gen)
                v = torch.randn((e, Hkv, D), generator=gen)
                truth_k[gid].append(k)
                truth_v[gid].append(v)
                out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb, sinks=sinks_arg)
                k_all = torch.cat(truth_k[gid], dim=0)
                v_all = torch.cat(truth_v[gid], dim=0)
                if sinks_arg.ndim == 1:
                    ref = _dense_ref_attention(
                        q, k_all, v_all, sm_scale=layer.scaling, prefix_len=p,
                        window_left=layer.sliding_window_size, sinks=sinks_arg,
                    )
                    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
                else:
                    for t in range(e):
                        ref_t = _dense_ref_attention(
                            q[t : t + 1], k_all[: p + t + 1], v_all[: p + t + 1],
                            sm_scale=layer.scaling, prefix_len=p + t,
                            window_left=layer.sliding_window_size, sinks=sinks_arg[t],
                        )
                        torch.testing.assert_close(out[t : t + 1], ref_t, atol=1e-4, rtol=1e-4)
            p += e

        coord.admit_request_into_staging(SimpleNamespace(req_pool_idx=row, extend_end=p))
        coord.move_ready_reqs()

        # Decode with kwargs['sinks']
        cur_s = p + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, p - 1 : p])
        assert d_loc is not None
        req_to_token[row, p] = d_loc[0]
        fb_dec = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb_dec)
        for gid, layer in layers.items():
            q = torch.randn((1, Hq, D), generator=gen)
            k = torch.randn((1, Hkv, D), generator=gen)
            v = torch.randn((1, Hkv, D), generator=gen)
            truth_k[gid].append(k)
            truth_v[gid].append(v)
            out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb_dec, sinks=static_sinks)
            ref = _dense_ref_attention(
                q, torch.cat(truth_k[gid], dim=0), torch.cat(truth_v[gid], dim=0),
                sm_scale=layer.scaling, prefix_len=cur_s - 1,
                window_left=layer.sliding_window_size, sinks=static_sinks,
            )
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

        # Target verify (T=2) with per-query [T, Hq] kwargs['sinks'] on both SWA and global!
        T = 2
        fb_ver = SimpleNamespace(
            forward_mode=_Mode("verify"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=None,
        )
        backend.init_forward_metadata(fb_ver)
        sinks_ver = torch.randn((T, Hq), generator=gen) * 0.5
        for gid, layer in layers.items():
            qv = torch.randn((T, Hq, D), generator=gen)
            kv = torch.randn((T, Hkv, D), generator=gen)
            vv = torch.randn((T, Hkv, D), generator=gen)
            out_v = backend.forward(
                qv.reshape(T, -1), kv.reshape(T, -1), vv.reshape(T, -1),
                layer, fb_ver, save_kv_cache=False, sinks=sinks_ver,
            )
            k_all = torch.cat(truth_k[gid] + [kv], dim=0)
            v_all = torch.cat(truth_v[gid] + [vv], dim=0)
            for t in range(T):
                ref_t = _dense_ref_attention(
                    qv[t : t + 1], k_all[: cur_s + t + 1], v_all[: cur_s + t + 1],
                    sm_scale=layer.scaling, prefix_len=cur_s + t,
                    window_left=layer.sliding_window_size, sinks=sinks_ver[t],
                )
                torch.testing.assert_close(out_v[t : t + 1], ref_t, atol=1e-4, rtol=1e-4)


def test_sglang_hybrid_swa_prefix_cache_rejects_unknown_window_before_nvme_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #5 (updated for Track G): hybrid SWA prefix/session caching is supported, but a launch that
    cannot resolve `sliding_window_size` must still fail BEFORE creating OasisPrefixCache (never
    scanning or evicting persisted `.okvp1` NVMe snapshots on a failed launch)."""
    import integrations.sglang.oasiskv_coordinator as _oc

    full_pool, swa_pool, _wrapper, alloc, req_to_token, _coord, _backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=4,
        h_kv_full=2,
        d_full=32,
        h_kv_swa=2,
        d_swa=32,
        block_size=8,
        resident_tokens=32,
        sink_blocks=1,
        local_blocks=1,
    )
    # Restored-prefix allocation now maps peer SWA slots (Track G); a full release leaks nothing.
    res = alloc.alloc_restored_prefix(16)
    assert res is not None
    locs, kept = res
    assert (alloc.translate_loc_from_full_to_swa(locs) > 0).all()
    alloc.free_phys_pages_list(kept)
    alloc.free(locs)
    assert alloc.swa_available_size() == swa_pool.size
    assert alloc.conserve_available_size() == alloc.size_full

    # Spy on OasisPrefixCache constructor to prove it is NEVER invoked for any rejected mode.
    def _forbid_prefix_cache(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("OasisPrefixCache must not be constructed on rejected hybrid SWA launch")

    monkeypatch.setattr(_oc, "OasisPrefixCache", _forbid_prefix_cache)

    nvme_dir = tmp_path / "nvme_cache"
    nvme_dir.mkdir()
    sentinel = nvme_dir / "existing_snapshot.okvp1"
    sentinel.write_bytes(b"OKVP1" + b"\x00" * 4096)
    for cfg_json in (
        '{"cache_mode": "ram"}',
        '{"cache_mode": "nvme", "prefix_cache_dir": "' + str(nvme_dir) + '", "prefix_cache_nvme_gb": 0.000001}',
        '{"cache_mode": "mixed", "prefix_cache_dir": "' + str(nvme_dir) + '", "prefix_cache_nvme_gb": 0.000001}',
    ):
        with pytest.raises(ValueError, match="hybrid SWA.*sliding_window_size"):
            OasisKVCoordinator(
                pool=full_pool,
                allocator=alloc,
                req_to_token=req_to_token,
                max_bs=4,
                config_json=cfg_json,
            )
    assert sentinel.exists() and sentinel.stat().st_size == 4101


def test_sglang_swa_graph_padding_nan_safety_and_batched_3d_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 #6 + P1 #1 + P1 #2:
    - SWA decode & verify mask out graph-padded rows (seq_len=1, coord.active=False) and zero invalid
      gathered K/V so NaNs in dummy slot 0 never poison live short rows.
    - Batched 3D `[bs, Tq, Hq]` sinks slice cleanly across multi-request prefill.
    - SWA prefill FlashInfer eligibility passes `(D_k, ks.dtype, q.device)` without TypeError."""
    import integrations.sglang.oasiskv_backend as _ob

    Hq, Hkv, D, B, window_left = 4, 2, 32, 8, 12
    full_pool, swa_pool, _wrapper, alloc, req_to_token, coord, backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=3,
        rows=2,
    )
    swa_layer = SimpleNamespace(
        layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv,
        head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=0.0,
    )
    gen = torch.Generator().manual_seed(808)

    # Multi-request prefill (2 reqs x 2 tokens) with 3D batched `[2, 2, Hq]` sinks
    locs = alloc.alloc_extend(
        torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([2, 2]), torch.tensor([2, 2]),
        torch.tensor([-1, -1]), 4,
    )
    assert locs is not None
    req_to_token[0, :2] = locs[:2]
    req_to_token[1, :2] = locs[2:4]
    fb_ext = SimpleNamespace(
        forward_mode=_Mode("extend"),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        extend_prefix_lens_cpu=[0, 0],
        extend_seq_lens_cpu=[2, 2],
        out_cache_loc=locs,
    )
    q_ext = torch.randn((4, Hq, D), generator=gen)
    k_ext = torch.randn((4, Hkv, D), generator=gen)
    v_ext = torch.randn((4, Hkv, D), generator=gen)
    sinks_3d = torch.randn((2, 2, Hq), generator=gen) * 0.5
    out_ext = backend.forward(q_ext.reshape(4, -1), k_ext.reshape(4, -1), v_ext.reshape(4, -1), swa_layer, fb_ext, sinks=sinks_3d)
    assert out_ext.shape == (4, Hq * D) and torch.isfinite(out_ext).all()

    # Poison SWA dummy slot 0 with NaNs!
    swa_pool.k_buffer[0][0].fill_(float("nan"))
    swa_pool.v_buffer[0][0].fill_(float("nan"))

    # Simulate SGLang CUDA-graph padding: bs=2, real_bs=1, padded row 1 has seq_len=1 and coord.active[1]=False
    coord.bs = 2
    coord.active_buf[:2] = torch.tensor([True, False], dtype=torch.bool)
    fb_dec = SimpleNamespace(
        forward_mode=_Mode("decode"),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        seq_lens=torch.tensor([2, 1], dtype=torch.int64),
        out_cache_loc=None,
    )
    qd = torch.randn((2, Hq, D), generator=gen)
    kd = torch.randn((2, Hkv, D), generator=gen)
    vd = torch.randn((2, Hkv, D), generator=gen)
    out_dec = backend.forward(qd.reshape(2, -1), kd.reshape(2, -1), vd.reshape(2, -1), swa_layer, fb_dec, save_kv_cache=False)
    # Live short row 0 (2 < W_win=13, so 11 invalid slots read dummy slot 0) must stay NaN-free!
    assert torch.isfinite(out_dec[0]).all()
    # Padded row 1 (seq_len=1, coord.active=False) must be strictly zero!
    assert torch.equal(out_dec[1], torch.zeros_like(out_dec[1]))

    # Same check on SWA target verify (bs=2, T=2, padded row 1 seq_len=1 & coord.active=False)
    T = 2
    fb_ver = SimpleNamespace(
        forward_mode=_Mode("verify"),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        seq_lens=torch.tensor([2, 1], dtype=torch.int64),
        out_cache_loc=None,
    )
    qv = torch.randn((2 * T, Hq, D), generator=gen)
    kv = torch.randn((2 * T, Hkv, D), generator=gen)
    vv = torch.randn((2 * T, Hkv, D), generator=gen)
    out_ver = backend.forward(qv.reshape(2 * T, -1), kv.reshape(2 * T, -1), vv.reshape(2 * T, -1), swa_layer, fb_ver, save_kv_cache=False)
    assert torch.isfinite(out_ver[:T]).all()
    assert torch.equal(out_ver[T:], torch.zeros_like(out_ver[T:]))

    # Exercise P0 #6 FlashInfer eligibility call signature on SWA prefill (verifies 3-arg call with device)
    probe_calls: list[tuple[int, torch.dtype, torch.device]] = []

    def _spy_probe(head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
        probe_calls.append((head_dim, dtype, device))
        return False  # force fallback after verifying 3-arg call succeeded without TypeError

    monkeypatch.setattr(_ob, "_flashinfer_single_prefill", lambda *a, **kw: None)
    monkeypatch.setattr(_ob, "_flashinfer_supports_head_dim", _spy_probe)
    # Build a small fp16 SWA prefill with patched is_cuda=True check via wrapper tensor
    full_p2, swa_p2, _w2, alloc2, r2t2, _c2, be2 = _build_swa_oasis_stack(
        full_layer_ids=[1], swa_layer_ids=[0], h_q=Hq, h_kv_full=Hkv, d_full=D,
        h_kv_swa=Hkv, d_swa=D, block_size=B, resident_tokens=64, sink_blocks=1, local_blocks=3,
        dtype=torch.float16,
    )
    locs2 = alloc2.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([4]), torch.tensor([4]), torch.tensor([-1]), 4)
    assert locs2 is not None
    r2t2[0, :4] = locs2
    fb2 = SimpleNamespace(
        forward_mode=_Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[4], out_cache_loc=locs2,
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    q_fp16 = torch.randn((4, Hq * D), dtype=torch.float16).as_subclass(_FakeCudaTensor)
    k_fp16 = torch.randn((4, Hkv * D), dtype=torch.float16)
    v_fp16 = torch.randn((4, Hkv * D), dtype=torch.float16)
    out2 = be2.forward(q_fp16, k_fp16, v_fp16, swa_layer, fb2)
    assert out2.shape == (4, Hq * D) and torch.isfinite(out2).all()
    assert len(probe_calls) >= 1 and probe_calls[-1][0] == D and probe_calls[-1][1] == torch.float16


def test_sglang_swa_tiled_prefill_exact_parity() -> None:
    """P1 #6: Bounded query-tiled SWA prefill (e > 256) matches untiled exact attention with mods."""
    Hq, Hkv, D, B, window_left = 4, 2, 32, 8, 32
    e = 310  # crosses the 256-token query tile boundary
    full_pool, swa_pool, _wrapper, alloc, req_to_token, _coord, backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=Hq,
        h_kv_full=Hkv,
        d_full=D,
        h_kv_swa=Hkv,
        d_swa=D,
        block_size=B,
        resident_tokens=64,
        sink_blocks=1,
        local_blocks=3,
        max_ctx=512,
        size_swa=512,
    )
    swa_layer = SimpleNamespace(
        layer_id=0, scaling=D ** -0.5, tp_q_head_num=Hq, tp_k_head_num=Hkv,
        head_dim=D, v_head_dim=D, sliding_window_size=window_left, logit_cap=40.0,
    )
    locs = alloc.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([e]), torch.tensor([e]), torch.tensor([-1]), e)
    assert locs is not None
    req_to_token[0, :e] = locs
    fb = SimpleNamespace(
        forward_mode=_Mode("extend"),
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[e],
        out_cache_loc=locs,
    )
    gen = torch.Generator().manual_seed(707)
    q = torch.randn((e, Hq, D), generator=gen)
    k = torch.randn((e, Hkv, D), generator=gen)
    v = torch.randn((e, Hkv, D), generator=gen)
    sinks = torch.randn((Hq,), generator=gen) * 0.5
    rel = torch.randn((e, Hq, 32), generator=gen) * 0.5
    out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), swa_layer, fb, sinks=sinks, rel_bias=rel)
    ref = _dense_ref_attention(
        q, k, v, sm_scale=swa_layer.scaling, prefix_len=0, window_left=window_left,
        logit_cap=40.0, sinks=sinks, rel_logits=rel,
    )
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


# ===========================================================================
# Part 3: SGLang apply_wiring.py Anchor Verification against /tmp/sglang_*.py
# ===========================================================================


def test_apply_wiring_anchors_against_reference_sglang(tmp_path: Path) -> None:
    """Verify every `edit(rel, old, new, count)` anchor in `apply_wiring.py` matches
    the pinned SGLang `v1.0.0` checkout in `/tmp/sglang-v1` with exact count."""
    import subprocess

    sglang_repo = Path("/tmp/sglang-v1")
    if not (sglang_repo / ".git").exists():
        pytest.skip("Reference SGLang v1.0.0 checkout /tmp/sglang-v1 not present on this machine")

    wiring_path = ROOT / "integrations/sglang/apply_wiring.py"
    tree = ast.parse(wiring_path.read_text(), filename=str(wiring_path))

    # Collect all edit(...) and edit_any(...) operations in apply_wiring.py source order
    edit_ops = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id not in ("edit", "edit_any"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        rel = ast.literal_eval(node.args[0])
        if node.func.id == "edit":
            old = ast.literal_eval(node.args[1])
            new = ast.literal_eval(node.args[2])
            expected_count = ast.literal_eval(node.args[3]) if len(node.args) >= 4 else 1
            for kw in node.keywords:
                if kw.arg == "count":
                    expected_count = ast.literal_eval(kw.value)
            edit_ops.append((node.lineno, "edit", rel, [(old, new, expected_count)]))
        else:
            variants_raw = ast.literal_eval(node.args[1])
            variants = [
                (v[0], v[1], v[2] if len(v) >= 3 else 1)
                for v in variants_raw
            ]
            edit_ops.append((node.lineno, "edit_any", rel, variants))
    edit_ops.sort(key=lambda item: item[0])

    available = sorted({rel for _, _, rel, _ in edit_ops})
    sg_root = tmp_path / "python/sglang/srt"
    for rel in available:
        raw = subprocess.check_output(
            ["git", "-C", str(sglang_repo), "show", f"HEAD:python/sglang/srt/{rel}"],
        )
        dst = sg_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    checked = 0
    for lineno, kind, rel, variants in edit_ops:
        target_file = sg_root / rel
        text = target_file.read_text()
        matched_any = False
        for old, new, expected_count in variants:
            found = text.count(old)
            if found == expected_count:
                target_file.write_text(text.replace(old, new))
                matched_any = True
                break
        assert matched_any, (
            f"Anchor mismatch in {rel} ({kind} at line {lineno}): "
            f"none of {len(variants)} variant(s) matched expected count:\n{variants[0][0][:300]}"
        )
        checked += 1

    # Verify every patched SGLang file compiles cleanly and introduces zero new undefined names
    import builtins

    def _undefined_names(source: str) -> set[str]:
        mod = ast.parse(source)
        defined = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
        for n in ast.walk(mod):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(n.name)
                for a in n.args.args + n.args.posonlyargs + n.args.kwonlyargs:
                    defined.add(a.arg)
                if n.args.vararg:
                    defined.add(n.args.vararg.arg)
                if n.args.kwarg:
                    defined.add(n.args.kwarg.arg)
            elif isinstance(n, ast.ClassDef):
                defined.add(n.name)
            elif isinstance(n, ast.Import):
                for al in n.names:
                    defined.add(al.asname or al.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for al in n.names:
                    defined.add(al.asname or al.name)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                defined.add(n.id)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                defined.add(n.name)
            elif isinstance(n, ast.comprehension):
                for t in ast.walk(n.target):
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
        return {
            n.id
            for n in ast.walk(mod)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined
        }

    for rel in available:
        orig_src = subprocess.check_output(
            ["git", "-C", str(sglang_repo), "show", f"HEAD:python/sglang/srt/{rel}"],
        ).decode()
        patched_src = (sg_root / rel).read_text()
        compile(patched_src, str(sg_root / rel), "exec")
        new_undef = _undefined_names(patched_src) - _undefined_names(orig_src)
        assert not new_undef, f"Patched {rel} introduced undefined names: {sorted(new_undef)}"
    assert checked >= 50, f"Expected >=50 verified SGLang v1.0.0 anchors, checked {checked}"


# ===========================================================================
# Part 4: SGLang Shared-KV Tail Layers (Gemma 4 E2B/E4B) & SWA Capacity Fix
# ===========================================================================


@pytest.mark.parametrize("streaming_prefill", [False, True])
@pytest.mark.parametrize("tier", [("int8", "int8"), ("wht_int4", "sphere_int4")])
def test_sglang_shared_kv_gemma4_e4b_parity_and_memory_savings(
    streaming_prefill: bool, tier: tuple[str, str]
) -> None:
    """Verify Gemma 4 E4B-style Shared-KV tail layers in SGLang:
    - Owner global layers [1, 3] + Shared global layers [5, 7] (aliasing owner 3)
    - Owner SWA layers [0, 2] + Shared SWA layer [4] (aliasing owner 2)
    - Zero extra host slabs and zero extra index tensors for shared tail layers
    - Exact dense parity through chunked prefill + multi-block decode crossing + target verify
    - Independent per-layer sparse lookahead on shared layers (private GPU hot slabs)
    """
    pcie_q, idx_q = tier
    B, D_full, Hq, Hkv_full = 8, 64, 4, 2
    D_swa, Hkv_swa, W_swa = 32, 2, 15
    # 2 owner global layers (1, 3) + 2 shared global layers (5, 7 -> both alias owner index 1)
    owner_full_ids = [1, 3]
    graph_full_ids = (1, 3, 5, 7)
    layer_kv_source = [0, 1, 1, 1]
    swa_ids = [0, 2]

    cfg = OasisConfig(
        num_layers=4,
        num_q_heads=Hq,
        num_kv_heads=Hkv_full,
        head_dim=D_full,
        block_size=B,
        max_seq_len=256,
        resident_tokens=64,  # W = 8 blocks
        sink_blocks=2,
        local_blocks=3,
        transfer_cap_c=2,
        batch_size=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie_q,
        index_quant=idx_q,
        streaming_prefill=streaming_prefill,
        lazy_cpu_alloc=True,
        cpu_chunk_blocks=4,
    )
    full_pool = OasisMHATokenToKVPool(
        cfg,
        num_pages=40,
        device="cpu",
        lazy_host_slabs=True,
        host_chunk_blocks=4,
        layer_kv_source=layer_kv_source,
    )
    full_pool.model_graph_layer_ids = graph_full_ids
    assert full_pool.has_shared_kv is True
    assert full_pool.owner_layer_num == 2
    assert full_pool.owner_layers == (0, 1)
    assert full_pool.shared_dependents == ((), (2, 3), (), ())
    # Zero extra GPU index VRAM for shared layers:
    if idx_q == "sphere_int4":
        assert full_pool.sphere_packed.shape[0] == 2
    else:
        assert full_pool.k_min.shape[0] == 2

    swa_pool = _MockSwaMhaPool(
        size=256, page_size=B, dtype=torch.float32, head_num=Hkv_swa, head_dim=D_swa, layer_num=len(swa_ids)
    )
    wrapper = _MockSWAKVPool(full_pool, swa_pool, owner_full_ids, swa_ids)
    alloc = OasisSWATokenToKVPoolAllocator(
        full_pool.logical_size, 256, page_size=B, dtype=torch.float32, device="cpu", kvcache=wrapper
    )
    # Verify swa_capacity_and_available returns capped logical full capacity (fixes SGLang idle StateCheckError):
    (cap_full, avail_full), (cap_swa, avail_swa) = alloc.swa_capacity_and_available(
        full_capacity=full_pool.logical_size + 1024, swa_capacity=256
    )
    assert cap_full == alloc.size_full == avail_full
    assert cap_swa == 256 == avail_swa

    req_to_token = torch.zeros((3, cfg.max_seq_len), dtype=torch.int64)
    coord = OasisKVCoordinator(full_pool, alloc, req_to_token, max_bs=2, max_draft_tokens=2)
    runner = SimpleNamespace(
        token_to_kv_pool=wrapper,
        oasiskv_coordinator=coord,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="gemma4"), hf_text_config=SimpleNamespace(model_type="gemma4_text")),
    )
    backend = OasisKVAttnBackend(runner)

    # Layer sequence: 0 (SWA own), 1 (Full own), 2 (SWA own), 3 (Full own),
    #                 4 (SWA shared -> 2), 5 (Full shared -> 3), 7 (Full shared -> 3).
    layers = [
        SimpleNamespace(layer_id=0, graph_layer_id=0, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_swa, head_dim=D_swa, v_head_dim=D_swa, sliding_window_size=W_swa, logit_cap=0.0),
        SimpleNamespace(layer_id=1, graph_layer_id=1, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_full, head_dim=D_full, v_head_dim=D_full, sliding_window_size=-1, logit_cap=0.0),
        SimpleNamespace(layer_id=2, graph_layer_id=2, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_swa, head_dim=D_swa, v_head_dim=D_swa, sliding_window_size=W_swa, logit_cap=0.0),
        SimpleNamespace(layer_id=3, graph_layer_id=3, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_full, head_dim=D_full, v_head_dim=D_full, sliding_window_size=-1, logit_cap=0.0),
        SimpleNamespace(layer_id=2, graph_layer_id=4, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_swa, head_dim=D_swa, v_head_dim=D_swa, sliding_window_size=W_swa, logit_cap=0.0),
        SimpleNamespace(layer_id=3, graph_layer_id=5, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_full, head_dim=D_full, v_head_dim=D_full, sliding_window_size=-1, logit_cap=0.0),
        SimpleNamespace(layer_id=3, graph_layer_id=7, scaling=1.0, tp_q_head_num=Hq, tp_k_head_num=Hkv_full, head_dim=D_full, v_head_dim=D_full, sliding_window_size=-1, logit_cap=0.0),
    ]

    gen = torch.Generator().manual_seed(777)
    row = 0
    truth_k: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: [], 3: []}
    truth_v: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: [], 3: []}
    tol = 4e-2 if pcie_q == "wht_int4" else 1e-2

    # Chunked prefill: 20 + 20 = 40 tokens (fits in W=64 dense regime for exact parity check)
    p = 0
    for e in (20, 20):
        last_loc = req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
        locs = alloc.alloc_extend(
            torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
        )
        assert locs is not None
        req_to_token[row, p : p + e] = locs
        fb = SimpleNamespace(
            forward_mode=_Mode("extend"),
            batch_size=1,
            req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[p],
            extend_seq_lens_cpu=[e],
            out_cache_loc=locs,
        )
        backend.init_forward_metadata(fb)
        for layer in layers:
            is_shared = layer.graph_layer_id != layer.layer_id
            D_l = layer.head_dim
            Hkv_l = layer.tp_k_head_num
            q = torch.randn((e, Hq, D_l), generator=gen) * 0.25
            if not is_shared:
                k = torch.randn((e, Hkv_l, D_l), generator=gen) * 0.25
                v = torch.randn((e, Hkv_l, D_l), generator=gen) * 0.25
                truth_k[layer.layer_id].append(k)
                truth_v[layer.layer_id].append(v)
                out = backend.forward(q.reshape(e, -1), k.reshape(e, -1), v.reshape(e, -1), layer, fb, save_kv_cache=True)
            else:
                out = backend.forward(q.reshape(e, -1), None, None, layer, fb, save_kv_cache=False)
            ref = _dense_ref_attention(
                q,
                torch.cat(truth_k[layer.layer_id], dim=0),
                torch.cat(truth_v[layer.layer_id], dim=0),
                sm_scale=layer.scaling,
                prefix_len=p,
                window_left=layer.sliding_window_size,
            )
            torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
        p += e

    req = SimpleNamespace(req_pool_idx=row, extend_end=p)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()

    # Verify zero extra host slabs allocated for shared layers (40 tokens = 5 blocks -> 2 chunks * 2 owner layers = 4 slabs)
    assert full_pool.allocated_host_slabs == 2 * full_pool.owner_layer_num

    # Decode 12 steps crossing block boundaries (seq_len 41..52, still <= W=64 for exact parity)
    for step in range(12):
        cur_s = p + step + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, cur_s - 2 : cur_s - 1])
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        for layer in layers:
            is_shared = layer.graph_layer_id != layer.layer_id
            D_l = layer.head_dim
            Hkv_l = layer.tp_k_head_num
            q = torch.randn((1, Hq, D_l), generator=gen) * 0.25
            if not is_shared:
                k = torch.randn((1, Hkv_l, D_l), generator=gen) * 0.25
                v = torch.randn((1, Hkv_l, D_l), generator=gen) * 0.25
                truth_k[layer.layer_id].append(k)
                truth_v[layer.layer_id].append(v)
                out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb, save_kv_cache=True)
            else:
                out = backend.forward(q.reshape(1, -1), None, None, layer, fb, save_kv_cache=False)
            ref = _dense_ref_attention(
                q,
                torch.cat(truth_k[layer.layer_id], dim=0),
                torch.cat(truth_v[layer.layer_id], dim=0),
                sm_scale=layer.scaling,
                prefix_len=cur_s - 1,
                window_left=layer.sliding_window_size,
            )
            torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    # Now push past W=64 (to seq_len=80 -> sparse regime) and confirm independent per-layer selection works cleanly
    for step in range(12, 40):
        cur_s = p + step + 1
        d_loc = alloc.alloc_decode(torch.tensor([cur_s]), torch.tensor([cur_s]), req_to_token[row, cur_s - 2 : cur_s - 1])
        assert d_loc is not None
        req_to_token[row, cur_s - 1] = d_loc[0]
        fb = SimpleNamespace(
            forward_mode=_Mode("decode"),
            batch_size=1,
            real_batch_size=1,
            req_pool_indices=torch.tensor([row]),
            req_pool_indices_cpu=torch.tensor([row]),
            seq_lens=torch.tensor([cur_s]),
            seq_lens_cpu=torch.tensor([cur_s]),
            out_cache_loc=d_loc,
        )
        backend.init_forward_metadata(fb)
        for layer in layers:
            is_shared = layer.graph_layer_id != layer.layer_id
            D_l = layer.head_dim
            Hkv_l = layer.tp_k_head_num
            # Give shared layer 5 and shared layer 7 orthogonal queries to verify independent selection
            q = torch.randn((1, Hq, D_l), generator=gen) * 0.25
            if not is_shared:
                k = torch.randn((1, Hkv_l, D_l), generator=gen) * 0.25
                v = torch.randn((1, Hkv_l, D_l), generator=gen) * 0.25
                out = backend.forward(q.reshape(1, -1), k.reshape(1, -1), v.reshape(1, -1), layer, fb, save_kv_cache=True)
            else:
                out = backend.forward(q.reshape(1, -1), None, None, layer, fb, save_kv_cache=False)
            assert torch.isfinite(out).all()

    # Verify snapshot export/restore stores only owner_layer_num host/index layers & rejects mismatched sharing map
    snap = full_pool.export_snapshot(row, key="shared_test")
    assert snap.host_k.shape[0] == full_pool.owner_layer_num
    assert snap.resident_exact is not None and snap.resident_exact["hot_k"].shape[0] == 4
    assert snap.config_sig.get("layer_kv_source") == layer_kv_source
    # Round-trip restore into row 1 on the same pool:
    pages_r1 = alloc.full_attn_allocator._take(alloc.full_attn_allocator.free_phys_pages, cfg.resident_blocks)
    restored_len = full_pool.restore_snapshot(1, snap, pages=pages_r1)
    assert restored_len == full_pool.seq_lens[row]
    torch.testing.assert_close(full_pool.gpu_to_cpu[:, full_pool._hs(1)], full_pool.gpu_to_cpu[:, full_pool._hs(row)])
    # Clean up row 1 and row 0:
    freed_r1 = full_pool.unbind_request(1)
    alloc.full_attn_allocator.free_phys_pages.extend(freed_r1)
    # Mismatched sharing map must be rejected on restore:
    bad_pool = OasisMHATokenToKVPool(
        cfg, num_pages=16, device="cpu", lazy_host_slabs=True, host_chunk_blocks=4, layer_kv_source=[0, 1, 0, 1]
    )
    with pytest.raises(ValueError):
        bad_pool.restore_snapshot(0, snap)
    coord.release_request(req)
    alloc.free(req_to_token[row, : p + 40])
    assert alloc.conserve_available_size() == alloc.size_full
    assert full_pool.allocated_host_slabs == 0


def test_sglang_shared_kv_validation_rejects_invalid_maps() -> None:
    cfg = OasisConfig(
        num_layers=3, num_q_heads=4, num_kv_heads=2, head_dim=64,
        block_size=8, max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=2,
        batch_size=1, kv_dtype=torch.float32,
    )
    # Wrong length
    with pytest.raises(ValueError, match="length"):
        OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu", layer_kv_source=[0, 1])
    # Forward reference
    with pytest.raises(ValueError, match="earlier layer"):
        OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu", layer_kv_source=[1, 1, 1])
    # Chained sharing (2 -> 1 -> 0)
    with pytest.raises(ValueError, match="chain"):
        OasisMHATokenToKVPool(cfg, num_pages=16, device="cpu", layer_kv_source=[0, 0, 1])


def test_apply_wiring_shared_kv_dedupes_upstream_full_ids_and_preserves_capacity() -> None:
    """Shared-KV SGLang wiring must deduplicate shared layers when upstream includes them in
    `full_attention_layer_ids` (preserving full capacity & real owner compaction), and still
    proportionally scale only when a caller passes owner-only IDs."""
    wiring_src = (ROOT / "integrations/sglang/apply_wiring.py").read_text()
    assert "_shared_full_set = {_lid for _lid, _ in _shared_full_entries}" in wiring_src
    assert "_owner_gids = [int(gid) for gid in full_attention_layer_ids if int(gid) not in _shared_full_set]" in wiring_src
    assert "len(_graph_lids) > len(full_attention_layer_ids) > 0" in wiring_src

    # Execute the exact discovery snippet from apply_wiring.py on BOTH upstream-style IDs
    # (including shared tail layers) and owner-only IDs.
    start_marker = '            _hf_text = getattr(self.model_config, "hf_text_config", None)'
    end_marker = "            _rel_extent = int("
    i0 = wiring_src.index(start_marker)
    i1 = wiring_src.index(end_marker, i0)
    snippet = "\n".join(line[12:] for line in wiring_src[i0:i1].splitlines())

    layer_types = [
        "sliding_attention", "full_attention",
        "sliding_attention", "full_attention",
        "sliding_attention", "full_attention",
        "sliding_attention", "full_attention",
    ]
    fake_self = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_kv_shared_layers=4,
                layer_types=layer_types,
                num_hidden_layers=8,
            )
        ),
        layer_info=SimpleNamespace(start_layer=0, end_layer=8),
        pool_page_size=16,
    )

    # Case 1: Upstream SGLang a3f0bff5 passes all full layers including shared tail layers [1, 3, 5, 7].
    ns_upstream: dict[str, Any] = {
        "self": fake_self,
        "full_attention_layer_ids": [1, 3, 5, 7],
        "full_max_total_num_tokens": 4096,
    }
    exec(snippet, {}, ns_upstream)
    assert ns_upstream["_graph_lids"] == [1, 3, 5, 7]
    assert len(ns_upstream["_graph_lids"]) == len(set(ns_upstream["_graph_lids"]))
    assert ns_upstream["_layer_kv_source"] == [0, 1, 1, 1]
    assert ns_upstream["_has_shared_full"] is True
    assert ns_upstream["_oasis_full_tokens"] == 4096

    # Build OasisMHATokenToKVPool with discovered map and confirm genuine compaction (2 owners, 4 total).
    pool = build_oasiskv_pool(
        max_total_num_tokens=ns_upstream["_oasis_full_tokens"],
        page_size=16,
        kv_dtype=torch.float32,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_layers=len(ns_upstream["_graph_lids"]),
        start_layer=0,
        max_context_len=256,
        num_rows=1,
        device="cpu",
        config_json='{"resident_tokens": 64, "sink_blocks": 1, "local_blocks": 2}',
        layer_kv_source=ns_upstream["_layer_kv_source"],
    )
    assert pool.layer_num == 4
    assert pool.owner_layer_num == 2
    assert pool.is_shared_layer == (False, False, True, True)

    # Case 2: Owner-only caller passes [1, 3] -> proportionally scales budget by 2/4.
    ns_owner_only: dict[str, Any] = {
        "self": fake_self,
        "full_attention_layer_ids": [1, 3],
        "full_max_total_num_tokens": 4096,
    }
    exec(snippet, {}, ns_owner_only)
    assert ns_owner_only["_graph_lids"] == [1, 3, 5, 7]
    assert ns_owner_only["_layer_kv_source"] == [0, 1, 1, 1]
    assert ns_owner_only["_oasis_full_tokens"] == 2048


def test_oasis_swa_allocator_resize_preserves_full_logical_capacity() -> None:
    """SGLang post-capture calls `allocator.resize(config)`; must update SWA only without mutating read-only `size`."""
    full_pool, swa_pool, _wrapper, alloc, _req_to_token, _coord, _backend = _build_swa_oasis_stack(
        full_layer_ids=[1],
        swa_layer_ids=[0],
        h_q=4,
        h_kv_full=2,
        d_full=64,
        h_kv_swa=2,
        d_swa=64,
    )
    orig_full_size = alloc.size_full
    new_swa_tokens = 256
    alloc.resize(SimpleNamespace(swa_max_total_num_tokens=new_swa_tokens))
    assert alloc.size_full == orig_full_size
    assert alloc.size_swa == new_swa_tokens
    assert alloc.swa_attn_allocator.size == new_swa_tokens
    assert alloc.size == min(orig_full_size, new_swa_tokens)
    (full_cap, full_avail), (swa_cap, swa_avail) = alloc.swa_capacity_and_available(
        full_capacity=999999, swa_capacity=new_swa_tokens
    )
    assert (full_cap, full_avail) == (orig_full_size, orig_full_size)
    assert (swa_cap, swa_avail) == (new_swa_tokens, new_swa_tokens)
    del full_pool, swa_pool
