"""Comprehensive tests for SphereIndex INT4 WHT CUDA kernels and PyTorch golden references.

Covers:
  - Exact math parity against `benchmarks/oasiskv/bench_sphere_gate.py` (`IndexVariant`,
    `mode="sphere_int4_wht"`, `param=0.10`) on D=128 and D=256.
  - All supported head dims D in {64, 128, 192, 256, 320} (power-of-2 and block-64 WHT).
  - Orthonormality (dot-product & L2-norm preservation) of `rwht`.
  - Edge cases: rope_dim in {0, 64, D}, B in {1, 8, 16}, G in {1, 4, 6, 8, 12, 16},
    q_toks in {1, 4}, all-zero key blocks (no NaN/Inf), huge values (1e4, FP16 radius clamp),
    negative values, beta=0.0 vs beta=0.10, num_valid=0, num_valid < M_max (-inf padding),
    invalid/negative row_ids and blk_ids, int32 and int64 index tensors.
  - Single-block decode sealing (`sphere_seal_single_blocks`) into (R, H_kv, M_max, ...).
  - Storage footprint & compression ratio assertions (136 B @ D=256, 72 B @ D=128).
  - C <-> ctypes argument count & type parity verification.
  - Host `g++ -std=c++17 -fsyntax-only -Wall -Wextra` check on embedded CUDA source.
  - CUDA kernel vs golden reference parity + CUDA graph capture/replay (on CUDA GPUs).
  - Built-in latency/bandwidth benchmark helper smoke test.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
import torch

from oasiskv.sphere_index_cuda import (
    SUPPORTED_HEAD_DIMS,
    _CUDA_SRC,
    _SphereLibWrapper,
    benchmark_sphere_index_cuda,
    get_sphere_extension,
    make_randomized_wht_signs,
    rwht,
    sphere_index_bytes_per_block,
    sphere_score_blocks,
    sphere_score_blocks_batched,
    sphere_score_reference,
    sphere_seal_blocks,
    sphere_seal_reference,
    sphere_seal_single_blocks,
    sphere_seal_single_blocks_reference,
    wht_last_dim,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SPHERE_GATE_PATH = REPO_ROOT / "benchmarks" / "oasiskv" / "bench_sphere_gate.py"


def _load_bench_sphere_gate_namespace() -> dict:
    """Execute lines 42-223 of `bench_sphere_gate.py` in isolation (no `transformers` needed)."""
    src_lines = BENCH_SPHERE_GATE_PATH.read_text().splitlines()
    snippet = "\n".join(src_lines[41:223])
    ns: dict = {
        "math": math,
        "torch": torch,
        "_quantize_index_int8": None,
        "quest_score_blocks": None,
    }
    exec(compile(snippet, str(BENCH_SPHERE_GATE_PATH), "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Math & Gate Parity Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", SUPPORTED_HEAD_DIMS)
def test_rwht_orthogonality_and_self_inverse(d: int) -> None:
    torch.manual_seed(123 + d)
    signs = make_randomized_wht_signs(d, seed=2026)
    assert signs.shape == (d,)
    assert signs.dtype == torch.float32
    assert set(signs.unique().tolist()) == {-1.0, 1.0}

    x = torch.randn(7, 5, d, dtype=torch.float32)
    y = torch.randn(7, 5, d, dtype=torch.float32)

    rx = rwht(x, signs)
    ry = rwht(y, signs)

    # Exact dot-product and L2-norm preservation
    dot_orig = (x * y).sum(dim=-1)
    dot_rot = (rx * ry).sum(dim=-1)
    torch.testing.assert_close(dot_rot, dot_orig, atol=1e-4, rtol=1e-4)

    norm_orig = torch.linalg.vector_norm(x, dim=-1)
    norm_rot = torch.linalg.vector_norm(rx, dim=-1)
    torch.testing.assert_close(norm_rot, norm_orig, atol=1e-4, rtol=1e-4)

    # WHT itself is symmetric & self-inverse: wht(wht(x)) == x
    torch.testing.assert_close(wht_last_dim(wht_last_dim(x)), x, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("d,rope_dim", [(128, 128), (128, 64), (256, 64), (256, 256)])
@pytest.mark.parametrize("q_toks", [1, 4])
@pytest.mark.parametrize("beta", [0.0, 0.10])
def test_parity_against_bench_sphere_gate_index_variant(
    d: int, rope_dim: int, q_toks: int, beta: float
) -> None:
    """Verify exact parity against `bench_sphere_gate.IndexVariant(..., mode='sphere_int4_wht')`."""
    ns = _load_bench_sphere_gate_namespace()
    IndexVariant = ns["IndexVariant"]
    bg_make_signs = ns["make_randomized_wht_signs"]

    torch.manual_seed(2026 + d + rope_dim + q_toks)
    h_kv, g, m, b_len = 4, 4, 24, 16
    h_q = h_kv * g
    num_valid = 19

    k_blks = torch.randn(h_kv, m, b_len, d, dtype=torch.bfloat16)
    q = torch.randn(q_toks, h_q, d, dtype=torch.bfloat16) if q_toks > 1 else torch.randn(h_q, d, dtype=torch.bfloat16)

    # Signs bit-identical to bench_sphere_gate
    signs = make_randomized_wht_signs(d, seed=2026)
    torch.testing.assert_close(signs, bg_make_signs(d, seed=2026), atol=0.0, rtol=0.0)

    # Gate reference
    variant = IndexVariant(
        name="sphere_int4_wht",
        bytes_per_block=sphere_index_bytes_per_block(d),
        mode="sphere_int4_wht",
        param=beta,
        rope_dim=rope_dim,
    )
    gate_idx = variant.build(k_blks)
    gate_scores = variant.score(q, gate_idx, num_valid=num_valid)

    # Our packed INT4 implementation
    packed, scale, radii = sphere_seal_blocks(k_blks, signs, rope_dim=rope_dim)
    assert packed.shape == (h_kv, m, d // 2) and packed.dtype == torch.uint8
    assert scale.shape == (h_kv, m) and scale.dtype == torch.float32
    assert radii.shape == (h_kv, m, 2) and radii.dtype == torch.float16

    scores = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=num_valid, rope_dim=rope_dim, beta=beta)
    assert scores.shape == (h_kv, num_valid)
    assert scores.dtype == torch.float32

    # Note: gate stores radii in FP32 while production SphereIndex packs radii in FP16 (~1e-3 rel).
    # With beta=0.0 the INT4 dot product is identical to FP32 rounding (~1e-5); with beta=0.10
    # the FP16 radius quantization error is tiny (< 5e-3 for unit-variance Gaussian keys).
    atol = 1e-4 if beta == 0.0 else 5e-3
    torch.testing.assert_close(scores, gate_scores, atol=atol, rtol=1e-3)

    # Also verify exact match when gate radii are cast to FP16 (eliminating the FP32->FP16 radius diff)
    gate_idx_fp16_r = dict(gate_idx)
    gate_idx_fp16_r["r_rope"] = gate_idx["r_rope"].clamp(0.0, 65504.0).to(torch.float16).float()
    gate_idx_fp16_r["r_nope"] = gate_idx["r_nope"].clamp(0.0, 65504.0).to(torch.float16).float()
    gate_scores_exact = variant.score(q, gate_idx_fp16_r, num_valid=num_valid)
    torch.testing.assert_close(scores, gate_scores_exact, atol=1e-4, rtol=1e-4)


def test_storage_footprint_and_compression_ratios() -> None:
    assert sphere_index_bytes_per_block(64) == 40
    assert sphere_index_bytes_per_block(128) == 72
    assert sphere_index_bytes_per_block(192) == 104
    assert sphere_index_bytes_per_block(256) == 136
    assert sphere_index_bytes_per_block(320) == 168

    # D=256: 136 B vs Quest BF16 1024 B (7.53x) and Quest INT8 520 B (3.82x)
    assert pytest.approx(1024 / 136, abs=0.01) == 7.53
    assert pytest.approx(520 / 136, abs=0.01) == 3.82
    # D=128: 72 B vs Quest BF16 512 B (7.11x)
    assert pytest.approx(512 / 72, abs=0.01) == 7.11


# ---------------------------------------------------------------------------
# 2. Comprehensive Shape, Dtype & Edge-Case Coverage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", SUPPORTED_HEAD_DIMS)
@pytest.mark.parametrize("rope_mode", ["zero", "64", "full"])
@pytest.mark.parametrize("b_len", [1, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_seal_and_score_all_dims_rope_block_sizes_dtypes(
    d: int, rope_mode: str, b_len: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(42 + d + b_len)
    rope_dim = 0 if rope_mode == "zero" else (64 if rope_mode == "64" else d)
    h_kv, g, m_max = 2, 4, 12
    num_valid = 9
    signs = make_randomized_wht_signs(d, seed=2026)

    k_blks = torch.randn(h_kv, m_max, b_len, d, dtype=dtype)
    q = torch.randn(h_kv * g, d, dtype=dtype)

    packed, scale, radii = sphere_seal_blocks(k_blks, signs, rope_dim)
    assert packed.shape == (h_kv, m_max, d // 2)
    assert scale.shape == (h_kv, m_max)
    assert radii.shape == (h_kv, m_max, 2)
    assert torch.isfinite(scale).all()
    assert torch.isfinite(radii).all()

    # Check nibbles stay strictly in [1, 15] (signed [-7, +7] + 8)
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    assert int(lo.min()) >= 1 and int(lo.max()) <= 15
    assert int(hi.min()) >= 1 and int(hi.max()) <= 15

    if b_len == 1:
        assert (radii == 0).all()
    if rope_dim == 0:
        assert (radii[..., 0] == 0).all()
    if rope_dim == d:
        assert (radii[..., 1] == 0).all()

    scores = sphere_score_blocks(q, packed, scale, radii, signs, num_valid, rope_dim, beta=0.10)
    assert scores.shape == (h_kv, num_valid)
    assert torch.isfinite(scores).all()

    # Out-of-place vs in-place with M_cap > num_valid (-inf padding)
    out = torch.empty((h_kv, m_max), dtype=torch.float32)
    ret = sphere_score_blocks(q, packed, scale, radii, signs, num_valid, rope_dim, beta=0.10, out_scores=out)
    assert ret is out
    torch.testing.assert_close(out[:, :num_valid], scores, atol=0.0, rtol=0.0)
    assert torch.isneginf(out[:, num_valid:]).all()


@pytest.mark.parametrize("g", [1, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("q_toks", [1, 4])
def test_gqa_groups_and_mtp_multi_query(g: int, q_toks: int) -> None:
    torch.manual_seed(99 + g * 10 + q_toks)
    d, rope_dim, h_kv, m, b_len = 128, 64, 2, 10, 16
    h_q = h_kv * g
    signs = make_randomized_wht_signs(d, seed=2026)

    k_blks = torch.randn(h_kv, m, b_len, d, dtype=torch.bfloat16)
    packed, scale, radii = sphere_seal_blocks(k_blks, signs, rope_dim)
    q = torch.randn(q_toks, h_q, d, dtype=torch.bfloat16)

    scores = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=m, rope_dim=rope_dim, beta=0.10)
    assert scores.shape == (h_kv, m)

    # Verify max over q_toks equals max of per-token single-query scores
    per_tok = [
        sphere_score_blocks(q[t], packed, scale, radii, signs, num_valid=m, rope_dim=rope_dim, beta=0.10)
        for t in range(q_toks)
    ]
    expected = torch.stack(per_tok, dim=0).max(dim=0).values
    torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)


def test_numerical_extremes_zeros_huge_negative() -> None:
    d, rope_dim, b_len = 256, 64, 16
    signs = make_randomized_wht_signs(d, seed=2026)

    # Block 0: all zeros
    # Block 1: huge positive/negative alternating tokens (1e4 -> radius > 65504 -> clamped)
    # Block 2: purely negative values
    # Block 3: tiny subnormal-adjacent values (1e-35)
    k = torch.zeros(1, 4, b_len, d, dtype=torch.float32)
    k[0, 1, 0::2, :] = 1e4
    k[0, 1, 1::2, :] = -1e4
    k[0, 2, :, :] = -3.25
    k[0, 3, :, :] = 1e-35

    packed, scale, radii = sphere_seal_blocks(k, signs, rope_dim)

    assert torch.isfinite(scale).all()
    assert torch.isfinite(radii).all()
    assert float(scale[0, 0]) == pytest.approx(1e-30)
    assert (packed[0, 0] == 0x88).all()  # q0=0, q1=0 -> (8 | (8 << 4))
    assert (radii[0, 0] == 0).all()

    # Block 1 radius exceeds FP16 max -> must clamp cleanly to 65504.0 (no Inf!)
    assert float(radii[0, 1, 0]) == 65504.0
    assert float(radii[0, 1, 1]) == 65504.0

    # Block 2 constant negative -> radius 0, finite negative centroid
    assert (radii[0, 2] == 0).all()
    assert float(scale[0, 2]) > 0.0

    q = torch.ones(4, d, dtype=torch.float32)
    scores_b0 = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=4, rope_dim=rope_dim, beta=0.0)
    scores_b1 = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=4, rope_dim=rope_dim, beta=0.10)
    assert torch.isfinite(scores_b0).all()
    assert torch.isfinite(scores_b1).all()
    assert float(scores_b0[0, 0]) == 0.0
    assert float(scores_b1[0, 0]) == 0.0
    assert float(scores_b0[0, 2]) < 0.0
    assert float(scores_b1[0, 1]) > float(scores_b0[0, 1])


def test_num_valid_zero_and_padding_behavior() -> None:
    d, rope_dim, h_kv, h_q, m_max = 128, 64, 2, 8, 16
    signs = make_randomized_wht_signs(d, seed=2026)
    k = torch.randn(h_kv, m_max, 16, d, dtype=torch.float16)
    packed, scale, radii = sphere_seal_blocks(k, signs, rope_dim)
    q = torch.randn(h_q, d, dtype=torch.float16)

    # num_valid=0 without m_cap returns empty (H_kv, 0)
    empty_s = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=0, rope_dim=rope_dim)
    assert empty_s.shape == (h_kv, 0)
    assert empty_s.dtype == torch.float32

    # num_valid=0 with m_cap fills -inf
    padded_s = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=0, rope_dim=rope_dim, m_cap=8)
    assert padded_s.shape == (h_kv, 8)
    assert torch.isneginf(padded_s).all()

    # num_valid < m_cap fills tail with -inf
    part_s = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=5, rope_dim=rope_dim, m_cap=12)
    assert part_s.shape == (h_kv, 12)
    assert torch.isfinite(part_s[:, :5]).all()
    assert torch.isneginf(part_s[:, 5:]).all()

    # M_cap > M_max fills [M_max, M_cap) with -inf; num_valid > M_max clamps cleanly
    over_cap = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=m_max + 7, rope_dim=rope_dim, m_cap=m_max + 5)
    assert over_cap.shape == (h_kv, m_max + 5)
    assert torch.isfinite(over_cap[:, :m_max]).all()
    assert torch.isneginf(over_cap[:, m_max:]).all()

    # Single-request int num_valid > M_max without m_cap clamps width to M_max
    clamped_int = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=m_max + 10, rope_dim=rope_dim)
    assert clamped_int.shape == (h_kv, m_max)
    torch.testing.assert_close(clamped_int, over_cap[:, :m_max], atol=0.0, rtol=0.0)

    # Single-request tensor num_valid returns width M_max by default with -inf padding & clamping
    for nv_val, expected_valid in [(0, 0), (5, 5), (m_max, m_max), (m_max + 9, m_max), (-3, 0)]:
        for nv_dtype in (torch.int32, torch.int64):
            nv_t = torch.tensor([nv_val], dtype=nv_dtype)
            t_scores = sphere_score_blocks(q, packed, scale, radii, signs, num_valid=nv_t, rope_dim=rope_dim)
            assert t_scores.shape == (h_kv, m_max)
            if expected_valid > 0:
                torch.testing.assert_close(t_scores[:, :expected_valid], over_cap[:, :expected_valid], atol=1e-5, rtol=1e-5)
            if expected_valid < m_max:
                assert torch.isneginf(t_scores[:, expected_valid:]).all()


def test_batched_m_cap_gt_m_max_and_2d_blk_ids_and_padding_aliasing() -> None:
    torch.manual_seed(2027)
    r_rows, h_kv, g, m_max, b_len, d, rope_dim = 4, 3, 4, 10, 16, 128, 64
    h_q = h_kv * g
    signs = make_randomized_wht_signs(d, seed=2026)

    dst_packed = torch.zeros((r_rows, h_kv, m_max, d // 2), dtype=torch.uint8)
    dst_scale = torch.zeros((r_rows, h_kv, m_max), dtype=torch.float32)
    dst_radii = torch.zeros((r_rows, h_kv, m_max, 2), dtype=torch.float16)

    # Lane 0 writes (row=0, blk=0); Lane 1 has invalid (row=-1, blk=-1) -> must NOT clobber (0, 0)!
    # Also exercise 2D (B_active, H_kv) blk_ids with per-head block offsets and invalid per-head entry.
    k_hot = torch.randn((3, h_kv, b_len, d), dtype=torch.bfloat16)
    row_ids = torch.tensor([0, -1, 2], dtype=torch.int64)
    blk_ids_2d = torch.tensor([[0, 0, 0], [-1, -1, -1], [3, -1, 8]], dtype=torch.int64)
    sphere_seal_single_blocks(k_hot, dst_packed, dst_scale, dst_radii, row_ids, blk_ids_2d, signs, rope_dim)

    p0, s0, r0 = sphere_seal_blocks(k_hot[0], signs, rope_dim)
    torch.testing.assert_close(dst_packed[0, :, 0], p0, atol=0, rtol=0)
    torch.testing.assert_close(dst_scale[0, :, 0], s0, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dst_radii[0, :, 0], r0, atol=0.0, rtol=0.0)

    p2, s2, r2 = sphere_seal_blocks(k_hot[2], signs, rope_dim)
    torch.testing.assert_close(dst_packed[2, 0, 3], p2[0], atol=0, rtol=0)
    assert (dst_packed[2, 1] == 0).all()  # head 1 had blk_id=-1
    torch.testing.assert_close(dst_packed[2, 2, 8], p2[2], atol=0, rtol=0)

    # Batched scoring with M_cap > M_max and num_valid > M_max / < 0 clamping
    k_all = torch.randn((r_rows, h_kv, m_max, b_len, d), dtype=torch.bfloat16)
    packed_all, scale_all, radii_all = sphere_seal_blocks(k_all, signs, rope_dim)
    q_b = torch.randn((3, h_q, d), dtype=torch.bfloat16)
    rows_b = torch.tensor([0, 1, 2], dtype=torch.int64)
    nv_b = torch.tensor([m_max + 4, -2, 5], dtype=torch.int64)
    m_cap = m_max + 6
    scores = sphere_score_blocks_batched(q_b, packed_all, scale_all, radii_all, signs, rows_b, nv_b, rope_dim, m_cap=m_cap)
    assert scores.shape == (3, h_kv, m_cap)
    assert torch.isfinite(scores[0, :, :m_max]).all()
    assert torch.isneginf(scores[0, :, m_max:]).all()
    assert torch.isneginf(scores[1]).all()
    assert torch.isfinite(scores[2, :, :5]).all()
    assert torch.isneginf(scores[2, :, 5:]).all()


# ---------------------------------------------------------------------------
# 3. Single-Block Decode Sealing & Batched Scoring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("d", [128, 192, 256])
def test_single_block_decode_sealing_and_batched_scoring(idx_dtype: torch.dtype, d: int) -> None:
    torch.manual_seed(777 + d)
    r_rows, h_kv, g, m_max, b_len = 5, 3, 4, 20, 16
    h_q = h_kv * g
    rope_dim = 64
    signs = make_randomized_wht_signs(d, seed=2026)

    dst_packed = torch.zeros((r_rows, h_kv, m_max, d // 2), dtype=torch.uint8)
    dst_scale = torch.zeros((r_rows, h_kv, m_max), dtype=torch.float32)
    dst_radii = torch.zeros((r_rows, h_kv, m_max, 2), dtype=torch.float16)

    # Seal 3 active lanes + 1 padded lane (row=-1) + 1 out-of-range blk lane (blk=-1)
    b_act = 5
    k_hot = torch.randn((b_act, h_kv, b_len, d), dtype=torch.bfloat16)
    row_ids = torch.tensor([3, 1, 4, -1, 2], dtype=idx_dtype)
    blk_ids = torch.tensor([7, 0, 12, 5, -1], dtype=idx_dtype)

    sphere_seal_single_blocks(k_hot, dst_packed, dst_scale, dst_radii, row_ids, blk_ids, signs, rope_dim)

    # Check active lanes match bulk sphere_seal_blocks exactly
    for bi, (r, blk) in enumerate([(3, 7), (1, 0), (4, 12)]):
        p_exp, s_exp, r_exp = sphere_seal_blocks(k_hot[bi], signs, rope_dim)
        torch.testing.assert_close(dst_packed[r, :, blk], p_exp, atol=0, rtol=0)
        torch.testing.assert_close(dst_scale[r, :, blk], s_exp, atol=0.0, rtol=0.0)
        torch.testing.assert_close(dst_radii[r, :, blk], r_exp, atol=0.0, rtol=0.0)

    # Row 2 was never written (blk=-1 skipped)
    assert (dst_packed[2] == 0).all()
    assert (dst_scale[2] == 0).all()

    # Now populate full rows and test batched scoring with varying num_valid + padded row
    k_all = torch.randn((r_rows, h_kv, m_max, b_len, d), dtype=torch.bfloat16)
    packed_all, scale_all, radii_all = sphere_seal_blocks(k_all, signs, rope_dim)

    b_batch = 4
    q_toks = 2
    q_batched = torch.randn((b_batch, q_toks, h_q, d), dtype=torch.bfloat16)
    score_rows = torch.tensor([4, 0, -1, 2], dtype=idx_dtype)
    nv_per_row = torch.tensor([15, 0, 10, 7], dtype=idx_dtype)
    m_cap = 16

    scores = sphere_score_blocks_batched(
        q_batched, packed_all, scale_all, radii_all, signs,
        score_rows, nv_per_row, rope_dim, beta=0.10, m_cap=m_cap,
    )
    assert scores.shape == (b_batch, h_kv, m_cap)

    # Verify each row against single-request scoring
    for bi in range(b_batch):
        r = int(score_rows[bi].item())
        nv = int(nv_per_row[bi].item())
        if r < 0 or nv == 0:
            assert torch.isneginf(scores[bi]).all()
        else:
            ref_single = sphere_score_blocks(
                q_batched[bi], packed_all[r], scale_all[r], radii_all[r], signs, nv, rope_dim, beta=0.10
            )
            torch.testing.assert_close(scores[bi, :, :nv], ref_single, atol=1e-5, rtol=1e-5)
            assert torch.isneginf(scores[bi, :, nv:]).all()


# ---------------------------------------------------------------------------
# 4. C <-> ctypes Parity & Host C++17 Syntax Check
# ---------------------------------------------------------------------------

def _parse_extern_c_signatures(cuda_src: str) -> dict[str, list[str]]:
    """Extract parameter type tokens for every `int launch_*(...)` in `extern "C"`."""
    m = re.search(r'extern\s+"C"\s*\{(.*)\}\s*//\s*extern\s+"C"', cuda_src, flags=re.DOTALL)
    assert m is not None, "Could not locate extern \"C\" block in _CUDA_SRC"
    block = m.group(1)
    funcs: dict[str, list[str]] = {}
    for fm in re.finditer(r"int\s+(launch_\w+)\s*\(([^)]*)\)\s*\{", block, flags=re.DOTALL):
        name = fm.group(1)
        raw_params = [p.strip() for p in fm.group(2).split(",") if p.strip()]
        types: list[str] = []
        for p in raw_params:
            # Strip trailing identifier name
            p_no_comment = re.sub(r"//.*", "", p).strip()
            parts = p_no_comment.rsplit(None, 1)
            ctype_str = parts[0].strip()
            if parts[1].startswith("*"):
                ctype_str += "*"
            types.append(ctype_str)
        funcs[name] = types
    return funcs


def _expected_ctypes_for_c_type(c_type: str) -> type:
    if "*" in c_type:
        return ctypes.c_void_p
    c_clean = c_type.replace("const", "").strip()
    if c_clean == "int64_t":
        return ctypes.c_int64
    if c_clean == "int":
        return ctypes.c_int
    if c_clean == "float":
        return ctypes.c_float
    raise AssertionError(f"Unhandled C type in signature parity check: {c_type!r}")


def test_c_to_ctypes_argument_count_and_type_parity() -> None:
    parsed = _parse_extern_c_signatures(_CUDA_SRC)
    expected_map = {
        "launch_sphere_seal_blocks": _SphereLibWrapper._SEAL_BLOCKS_ARGTYPES,
        "launch_sphere_seal_single_blocks": _SphereLibWrapper._SEAL_SINGLE_ARGTYPES,
        "launch_sphere_score_blocks": _SphereLibWrapper._SCORE_BLOCKS_ARGTYPES,
        "launch_sphere_score_blocks_dp4a": _SphereLibWrapper._SCORE_BLOCKS_ARGTYPES,
    }
    assert set(parsed.keys()) == set(expected_map.keys())
    for fn_name, argtypes in expected_map.items():
        c_params = parsed[fn_name]
        assert len(c_params) == len(argtypes), (
            f"{fn_name}: C has {len(c_params)} params, ctypes has {len(argtypes)}"
        )
        for idx, (c_t, py_t) in enumerate(zip(c_params, argtypes)):
            exp_py = _expected_ctypes_for_c_type(c_t)
            assert py_t is exp_py, (
                f"{fn_name} arg {idx}: C type {c_t!r} expects {exp_py}, got {py_t}"
            )


def test_cuda_source_cpp17_syntax_with_gxx() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    cuda_stub = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(...)
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
extern dim3 blockIdx, threadIdx, blockDim, gridDim;
typedef void* cudaStream_t;
typedef int cudaError_t;
inline cudaError_t cudaGetLastError() { return 0; }
struct __half { uint16_t raw; };
struct __half2 { __half x, y; };
struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float __half2float(__half h) { return static_cast<float>(h.raw); }
inline __half __float2half(float f) { return {static_cast<uint16_t>(f)}; }
inline float2 __half22float2(__half2 h2) { return {__half2float(h2.x), __half2float(h2.y)}; }
inline float __bfloat162float(__nv_bfloat16 b) { return static_cast<float>(b.raw); }
inline float2 __bfloat1622float2(__nv_bfloat162 b2) { return {__bfloat162float(b2.x), __bfloat162float(b2.y)}; }
inline float __shfl_down_sync(unsigned int, float v, int, int = 32) { return v; }
inline float __shfl_xor_sync(unsigned int, float v, int, int = 32) { return v; }
inline void __syncthreads() {}
using std::isnan;
"""
    # Strip CUDA headers & triple-chevron launch config (keep stream referenced cleanly)
    src = re.sub(r"#include\s+<cuda_[^>]+>", "", _CUDA_SRC)
    src = re.sub(r"<<<[^,]+,\s*[^,]+,\s*0,\s*stream>>>", "", src)
    src = re.sub(r"cudaStream_t\s+stream\s*=.*?;", "(void)stream_ptr;", src)

    with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as tmp:
        tmp.write(cuda_stub + "\n" + src)
        tmp_path = Path(tmp.name)

    try:
        res = subprocess.run(
            [gxx, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Wno-unknown-pragmas", str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"g++ syntax check failed:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Unexpected g++ warnings:\n{res.stderr}"
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 5. Benchmark Helper Smoke Test
# ---------------------------------------------------------------------------

def test_benchmark_helper_smoke() -> None:
    stats = benchmark_sphere_index_cuda(
        batch_size=1,
        h_q=8,
        h_kv=2,
        num_blocks=32,
        block_size=16,
        head_dim=256,
        rope_dim=64,
        q_toks=1,
        beta=0.10,
        dtype=torch.bfloat16,
        warmup=1,
        iters=2,
        device="cpu",
    )
    assert stats["bytes_per_block"] == 136
    assert stats["compression_vs_quest_bf16"] > 7.5
    assert stats["compression_vs_quest_int8"] > 3.8
    assert stats["seal_us"] > 0.0
    assert stats["score_us"] > 0.0
    assert stats["score_gbps"] > 0.0


# ---------------------------------------------------------------------------
# 6. CUDA Kernel vs Reference Parity & CUDA Graph Capture/Replay (GPU-only)
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@requires_cuda
@pytest.mark.parametrize("d", SUPPORTED_HEAD_DIMS)
@pytest.mark.parametrize("rope_dim", [0, 64, -1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("g,q_toks", [(4, 1), (8, 1), (12, 2), (6, 4)])
def test_cuda_seal_and_score_exact_parity_vs_reference(
    d: int, rope_dim: int, dtype: torch.dtype, g: int, q_toks: int
) -> None:
    if rope_dim == -1:
        rope_dim = d
    dev = torch.device("cuda")
    torch.manual_seed(2026 + d + rope_dim + g * 3 + q_toks)
    h_kv, m_max, b_len = 2, 137, 16  # non-multiple of 64 to stress tail tiles!
    num_valid = 113
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    k_blks = torch.randn((h_kv, m_max, b_len, d), dtype=dtype, device=dev)
    q = torch.randn((q_toks, h_kv * g, d), dtype=dtype, device=dev)

    # Seal parity
    p_ref, s_ref, r_ref = sphere_seal_reference(k_blks, signs, rope_dim)
    p_gpu, s_gpu, r_gpu = sphere_seal_blocks(k_blks, signs, rope_dim)

    torch.testing.assert_close(s_gpu, s_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r_gpu, r_ref, atol=1e-2, rtol=1e-2)
    # Verify BOTH low and high INT4 nibbles (at most rare +/-1 boundary tie from FMA rounding)
    p_ref_i16 = p_ref.to(torch.int16)
    p_gpu_i16 = p_gpu.to(torch.int16)
    lo_ref, hi_ref = (p_ref_i16 & 0xF) - 8, ((p_ref_i16 >> 4) & 0xF) - 8
    lo_gpu, hi_gpu = (p_gpu_i16 & 0xF) - 8, ((p_gpu_i16 >> 4) & 0xF) - 8
    assert int((lo_ref - lo_gpu).abs().max().item()) <= 1
    assert int((hi_ref - hi_gpu).abs().max().item()) <= 1

    # Score parity (using identical packed/scale/radii)
    for beta in (0.0, 0.10):
        sc_ref = sphere_score_reference(q, p_ref, s_ref, r_ref, signs, num_valid, rope_dim, beta=beta, m_cap=m_max)
        sc_gpu = sphere_score_blocks(q, p_ref, s_ref, r_ref, signs, num_valid, rope_dim, beta=beta, m_cap=m_max)
        torch.testing.assert_close(sc_gpu[:, :num_valid], sc_ref[:, :num_valid], atol=1e-4, rtol=1e-4)
        assert torch.isneginf(sc_gpu[:, num_valid:]).all()


@requires_cuda
@pytest.mark.parametrize(
    "d,rope_dim,g,q_toks",
    [
        (64, 64, 8, 6),    # 48 > Q_TILE=32
        (128, 64, 8, 6),   # 48 > Q_TILE=32 (Qwen3-8B MTP verify)
        (256, 64, 8, 4),   # 32 > Q_TILE=16
        (320, 64, 6, 3),   # 18 > Q_TILE=12
    ],
)
def test_cuda_multi_tile_query_gt_qtile(d: int, rope_dim: int, g: int, q_toks: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(5000 + d + g * 10 + q_toks)
    h_kv, m_max, b_len = 2, 135, 16
    num_valid = 109
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    k = torch.randn((h_kv, m_max, b_len, d), dtype=torch.bfloat16, device=dev)
    p, s, r = sphere_seal_reference(k, signs, rope_dim)
    q = torch.randn((q_toks, h_kv * g, d), dtype=torch.bfloat16, device=dev)

    for beta in (0.0, 0.10):
        sc_ref = sphere_score_reference(q, p, s, r, signs, num_valid, rope_dim, beta=beta, m_cap=m_max)
        sc_gpu = sphere_score_blocks(q, p, s, r, signs, num_valid, rope_dim, beta=beta, m_cap=m_max)
        torch.testing.assert_close(sc_gpu[:, :num_valid], sc_ref[:, :num_valid], atol=1e-4, rtol=1e-4)
        assert torch.isneginf(sc_gpu[:, num_valid:]).all()


@requires_cuda
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_cuda_m_cap_gt_m_max_clamping_and_tensor_num_valid(idx_dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(6000)
    r_rows, h_kv, g, m_max, m_cap, b_len, d, rope_dim = 4, 2, 4, 70, 96, 16, 256, 64
    h_q = h_kv * g
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    k = torch.randn((r_rows, h_kv, m_max, b_len, d), dtype=torch.bfloat16, device=dev)
    p, s, r = sphere_seal_reference(k, signs, rope_dim)

    # Single-request: tensor num_valid (0, <M_max, >M_max, <0) + M_cap > M_max
    q_single = torch.randn((h_q, d), dtype=torch.bfloat16, device=dev)
    for nv_val in (0, 37, m_max, m_max + 15, -5):
        nv_t = torch.tensor([nv_val], dtype=idx_dtype, device=dev)
        ref_def = sphere_score_reference(q_single, p[0], s[0], r[0], signs, nv_t, rope_dim, beta=0.10)
        gpu_def = sphere_score_blocks(q_single, p[0], s[0], r[0], signs, nv_t, rope_dim, beta=0.10)
        assert gpu_def.shape == (h_kv, m_max)
        torch.testing.assert_close(gpu_def, ref_def, atol=1e-4, rtol=1e-4, equal_nan=True)

        ref_over = sphere_score_reference(q_single, p[0], s[0], r[0], signs, nv_t, rope_dim, beta=0.10, m_cap=m_cap)
        gpu_over = sphere_score_blocks(q_single, p[0], s[0], r[0], signs, nv_t, rope_dim, beta=0.10, m_cap=m_cap)
        assert gpu_over.shape == (h_kv, m_cap)
        torch.testing.assert_close(gpu_over, ref_over, atol=1e-4, rtol=1e-4, equal_nan=True)
        assert torch.isneginf(gpu_over[:, m_max:]).all()

    # Single-request int num_valid > M_max clamping
    ref_int = sphere_score_reference(q_single, p[0], s[0], r[0], signs, m_max + 11, rope_dim, beta=0.10, m_cap=m_cap)
    gpu_int = sphere_score_blocks(q_single, p[0], s[0], r[0], signs, m_max + 11, rope_dim, beta=0.10, m_cap=m_cap)
    torch.testing.assert_close(gpu_int, ref_int, atol=1e-4, rtol=1e-4)
    assert torch.isneginf(gpu_int[:, m_max:]).all()

    # Batched: M_cap > M_max, num_valid > M_max and < 0, int32 & int64 indices
    q_b = torch.randn((4, 2, h_q, d), dtype=torch.bfloat16, device=dev)
    row_ids = torch.tensor([3, 0, -1, 1], dtype=idx_dtype, device=dev)
    nv_b = torch.tensor([m_max + 20, 45, 30, -4], dtype=idx_dtype, device=dev)
    ref_b = sphere_score_reference(q_b, p, s, r, signs, nv_b, rope_dim, beta=0.10, row_ids=row_ids, m_cap=m_cap)
    gpu_b = sphere_score_blocks_batched(q_b, p, s, r, signs, row_ids, nv_b, rope_dim, beta=0.10, m_cap=m_cap)
    assert gpu_b.shape == (4, h_kv, m_cap)
    torch.testing.assert_close(gpu_b, ref_b, atol=1e-4, rtol=1e-4)
    assert torch.isneginf(gpu_b[0, :, m_max:]).all()
    assert torch.isneginf(gpu_b[2]).all()
    assert torch.isneginf(gpu_b[3]).all()


@requires_cuda
@pytest.mark.parametrize("d", SUPPORTED_HEAD_DIMS)
def test_cuda_offset_unaligned_packed_view(d: int) -> None:
    """Exercise the non-16B/8B/4B-aligned `memcpy` fallback path in `sphere_score_blocks_kernel`."""
    dev = torch.device("cuda")
    torch.manual_seed(7000 + d)
    h_kv, g, m_max, b_len, rope_dim = 2, 4, 75, 16, 64
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    k = torch.randn((h_kv, m_max, b_len, d), dtype=torch.bfloat16, device=dev)
    p, s, r = sphere_seal_reference(k, signs, rope_dim)
    q = torch.randn((h_kv * g, d), dtype=torch.bfloat16, device=dev)

    # Shift packed buffer by +3 bytes so pointer is intentionally misaligned for uint4/uint2/uint32_t
    raw = torch.empty((p.numel() + 7,), dtype=torch.uint8, device=dev)
    p_unaligned = raw[3 : 3 + p.numel()].view_as(p)
    p_unaligned.copy_(p)
    assert (p_unaligned.data_ptr() & 3) == 3

    sc_ref = sphere_score_reference(q, p_unaligned, s, r, signs, 61, rope_dim, beta=0.10)
    sc_gpu = sphere_score_blocks(q, p_unaligned, s, r, signs, 61, rope_dim, beta=0.10)
    torch.testing.assert_close(sc_gpu, sc_ref, atol=1e-4, rtol=1e-4)


@requires_cuda
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("blk_2d", [False, True])
def test_cuda_seal_single_blocks_byte_level_and_2d_blk_ids(idx_dtype: torch.dtype, blk_2d: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(8000 + int(blk_2d))
    r_rows, h_kv, m_max, b_len, d, rope_dim = 5, 3, 24, 16, 256, 64
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    sentinel_p = torch.full((r_rows, h_kv, m_max, d // 2), 0x5A, dtype=torch.uint8, device=dev)
    sentinel_s = torch.full((r_rows, h_kv, m_max), -1.0, dtype=torch.float32, device=dev)
    sentinel_r = torch.full((r_rows, h_kv, m_max, 2), -1.0, dtype=torch.float16, device=dev)

    gpu_p, gpu_s, gpu_r = sentinel_p.clone(), sentinel_s.clone(), sentinel_r.clone()
    ref_p, ref_s, ref_r = sentinel_p.clone(), sentinel_s.clone(), sentinel_r.clone()

    k_hot = torch.randn((4, h_kv, b_len, d), dtype=torch.bfloat16, device=dev)
    row_ids = torch.tensor([0, 3, -1, 4], dtype=idx_dtype, device=dev)
    if blk_2d:
        blk_ids = torch.tensor([[0, 1, 2], [5, -1, 7], [3, 3, 3], [23, 12, 99]], dtype=idx_dtype, device=dev)
    else:
        blk_ids = torch.tensor([0, 5, 3, 23], dtype=idx_dtype, device=dev)

    sphere_seal_single_blocks(k_hot, gpu_p, gpu_s, gpu_r, row_ids, blk_ids, signs, rope_dim)
    sphere_seal_single_blocks_reference(k_hot, ref_p, ref_s, ref_r, row_ids, blk_ids, signs, rope_dim)

    torch.testing.assert_close(gpu_s, ref_s, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gpu_r, ref_r, atol=1e-2, rtol=1e-2)
    # Full byte check on untouched sentinels + both low and high nibbles on written blocks
    lo_diff = ((gpu_p.to(torch.int16) & 0xF) - (ref_p.to(torch.int16) & 0xF)).abs()
    hi_diff = (((gpu_p.to(torch.int16) >> 4) & 0xF) - ((ref_p.to(torch.int16) >> 4) & 0xF)).abs()
    assert int(lo_diff.max().item()) <= 1
    assert int(hi_diff.max().item()) <= 1
    # Row 1 and row 2 were never written -> bit-exact sentinel preserved
    assert (gpu_p[1:3] == 0x5A).all()
    assert (gpu_s[1:3] == -1.0).all()


@requires_cuda
def test_cuda_graph_capture_and_replay_batched_seal_and_score() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(31415)
    r_rows, b_batch, h_kv, g, m_max, m_cap, b_len, d, rope_dim = 6, 4, 4, 8, 256, 200, 16, 256, 64
    h_q = h_kv * g
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)

    # Ensure JIT extension is built before graph capture
    get_sphere_extension(dev)

    k_all = torch.randn((r_rows, h_kv, m_max, b_len, d), dtype=torch.bfloat16, device=dev)
    packed, scale, radii = sphere_seal_blocks(k_all, signs, rope_dim)

    # Static buffers for CUDA graph capture
    k_hot = torch.randn((b_batch, h_kv, b_len, d), dtype=torch.bfloat16, device=dev)
    seal_rows = torch.tensor([0, 2, -1, 5], dtype=torch.int32, device=dev)
    seal_blks = torch.tensor([10, 42, 3, 199], dtype=torch.int32, device=dev)

    q = torch.randn((b_batch, 2, h_q, d), dtype=torch.bfloat16, device=dev)
    score_rows = torch.tensor([0, 2, -1, 5], dtype=torch.int32, device=dev)
    nv_per_row = torch.tensor([120, 65, 10, 200], dtype=torch.int32, device=dev)
    out_scores = torch.empty((b_batch, h_kv, m_cap), dtype=torch.float32, device=dev)

    # Warmup on a side stream before capture
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        sphere_seal_single_blocks(k_hot, packed, scale, radii, seal_rows, seal_blks, signs, rope_dim)
        sphere_score_blocks_batched(
            q, packed, scale, radii, signs, score_rows, nv_per_row, rope_dim, beta=0.10, out_scores=out_scores
        )
    torch.cuda.current_stream(dev).wait_stream(s)

    # Capture graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sphere_seal_single_blocks(k_hot, packed, scale, radii, seal_rows, seal_blks, signs, rope_dim)
        sphere_score_blocks_batched(
            q, packed, scale, radii, signs, score_rows, nv_per_row, rope_dim, beta=0.10, out_scores=out_scores
        )

    # Mutate inputs in-place and replay graph
    k_hot.copy_(torch.randn_like(k_hot))
    q.copy_(torch.randn_like(q))
    nv_per_row.copy_(torch.tensor([11, 50, 0, 200], dtype=torch.int32, device=dev))

    packed_ref = packed.clone()
    scale_ref = scale.clone()
    radii_ref = radii.clone()

    graph.replay()
    torch.cuda.synchronize(dev)

    sphere_seal_single_blocks_reference(k_hot, packed_ref, scale_ref, radii_ref, seal_rows, seal_blks, signs, rope_dim)
    ref_scores = sphere_score_reference(
        q, packed_ref, scale_ref, radii_ref, signs, nv_per_row, rope_dim,
        beta=0.10, row_ids=score_rows, m_cap=m_cap,
    )

    for bi in range(b_batch):
        r = int(score_rows[bi].item())
        nv = int(nv_per_row[bi].item())
        if r < 0 or nv == 0:
            assert torch.isneginf(out_scores[bi]).all()
        else:
            torch.testing.assert_close(out_scores[bi, :, :nv], ref_scores[bi, :, :nv], atol=1e-4, rtol=1e-4)
            assert torch.isneginf(out_scores[bi, :, nv:]).all()


@requires_cuda
def test_disable_cuda_env_fallback_is_cuda_graph_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda")
    monkeypatch.setenv("OASISKV_DISABLE_SPHERE_CUDA", "1")
    r_rows, b_batch, h_kv, g, m_max, d, rope_dim = 3, 2, 2, 4, 16, 128, 64
    signs = make_randomized_wht_signs(d, seed=2026, device=dev)
    k = torch.randn((r_rows, h_kv, m_max, 16, d), dtype=torch.bfloat16, device=dev)
    p, s, r = sphere_seal_blocks(k, signs, rope_dim)

    k_hot = torch.randn((b_batch, h_kv, 16, d), dtype=torch.bfloat16, device=dev)
    q = torch.randn((b_batch, h_kv * g, d), dtype=torch.bfloat16, device=dev)
    q_single = torch.randn((h_kv * g, d), dtype=torch.bfloat16, device=dev)
    rows = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    blks = torch.tensor([4, -1], dtype=torch.int32, device=dev)
    nv_b = torch.tensor([9, 5], dtype=torch.int32, device=dev)
    nv_s = torch.tensor([7], dtype=torch.int32, device=dev)
    out_b = torch.empty((b_batch, h_kv, m_max), dtype=torch.float32, device=dev)
    out_s = torch.empty((h_kv, m_max), dtype=torch.float32, device=dev)

    # Warmup + capture in fallback mode (must perform zero .item() / host syncs!)
    st = torch.cuda.Stream(device=dev)
    st.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(st):
        sphere_seal_single_blocks(k_hot, p, s, r, rows, blks, signs, rope_dim)
        sphere_score_blocks_batched(q, p, s, r, signs, rows, nv_b, rope_dim, beta=0.10, out_scores=out_b)
        sphere_score_blocks(q_single, p[0], s[0], r[0], signs, nv_s, rope_dim, beta=0.10, out_scores=out_s)
    torch.cuda.current_stream(dev).wait_stream(st)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sphere_seal_single_blocks(k_hot, p, s, r, rows, blks, signs, rope_dim)
        sphere_score_blocks_batched(q, p, s, r, signs, rows, nv_b, rope_dim, beta=0.10, out_scores=out_b)
        sphere_score_blocks(q_single, p[0], s[0], r[0], signs, nv_s, rope_dim, beta=0.10, out_scores=out_s)

    nv_b.copy_(torch.tensor([5, 3], dtype=torch.int32, device=dev))
    nv_s.copy_(torch.tensor([4], dtype=torch.int32, device=dev))
    graph.replay()
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out_b[0, :, :5]).all()
    assert torch.isneginf(out_b[0, :, 5:]).all()
    assert torch.isneginf(out_b[1]).all()
    assert torch.isfinite(out_s[:, :4]).all()
    assert torch.isneginf(out_s[:, 4:]).all()
