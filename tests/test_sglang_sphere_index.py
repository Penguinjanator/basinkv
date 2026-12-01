"""Comprehensive tests for Fused SphereIndex INT4 WHT (`index_quant="sphere_int4"`) wiring
across `OasisConfig`, `TieredKVPool`, `OasisMHATokenToKVPool`, and `OasisKVCoordinator`.

Covers:
1. `OasisConfig` validation, `resolved_sphere_rope_dim`, and `build_oasiskv_pool` JSON forwarding.
2. Exact VRAM footprint & compression ratio vs Quest INT8 (~3.82x) and Quest BF16 (~7.53x) at D=256.
3. `TieredKVPool` + `AsyncPrefetchCoordinator` standalone prefill, decode boundary seal, scoring, and free.
4. SGLang (`OasisMHATokenToKVPool` + `OasisKVCoordinator` + `OasisKVAttnBackend`) exact parity with
   `TieredKVPool` across eager & lazy host slabs, `pcie_quant="none"/"int8"`, D=64 & D=256, dense/sparse/
   transition rows, and padded batches.
5. `streaming_prefill=True` vs `streaming_prefill=False` bit-exact index & decode parity across
   unaligned, straddling, and sub-block chunks (eager & lazy slabs, `pcie_quant="none"/"int8"`).
6. Multi-token MTP speculative decode (`stash_draft_kv` + `commit_spec_accept_tokens`) crossing
   multiple block boundaries with heterogeneous accept lengths.
7. CUDA-graph warmup snapshot/restore and `release_request` zeroing & zero-leak checks.
8. CUDA-only parity (CUDA kernel vs CPU reference) and full `torch.cuda.CUDAGraph` capture/replay
   for both eager and lazy host slabs.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from oasiskv import (  # noqa: E402
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    sparse_working_set_attention,
)
from oasiskv.sphere_index_cuda import (  # noqa: E402
    make_randomized_wht_signs,
    sphere_index_bytes_per_block,
    sphere_score_blocks,
    sphere_seal_blocks,
)
from integrations.sglang import (  # noqa: E402
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)
from integrations.sglang.oasiskv_memory_pool import PAD_PAGE, build_oasiskv_pool  # noqa: E402

L, HQ, H, B = 2, 4, 2, 4
ROWS = 4
MAX_CTX = 256


class Mode:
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


def make_cfg(
    *,
    head_dim: int = 64,
    index_quant: str = "sphere_int4",
    pcie_quant: str = "none",
    lazy_cpu_alloc: bool = False,
    cpu_chunk_blocks: int = 4,
    streaming_prefill: bool = False,
    prefill_tile_tokens: int = 16,
    kv_dtype: torch.dtype = torch.float32,
    sphere_beta: float = 0.10,
    sphere_rope_dim: int | None = None,
    num_layers: int = L,
    num_q_heads: int = HQ,
    num_kv_heads: int = H,
    block_size: int = B,
    max_seq_len: int = MAX_CTX,
    resident_tokens: int = 8 * B,
    sink_blocks: int = 1,
    local_blocks: int = 3,
    transfer_cap_c: int = 2,
    batch_size: int = ROWS,
) -> OasisConfig:
    return OasisConfig(
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_seq_len=max_seq_len,
        resident_tokens=resident_tokens,
        sink_blocks=sink_blocks,
        local_blocks=local_blocks,
        transfer_cap_c=transfer_cap_c,
        kv_dtype=kv_dtype,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        sphere_beta=sphere_beta,
        sphere_rope_dim=sphere_rope_dim,
        lazy_cpu_alloc=lazy_cpu_alloc,
        cpu_chunk_blocks=cpu_chunk_blocks,
        streaming_prefill=streaming_prefill,
        prefill_tile_tokens=prefill_tile_tokens,
        batch_size=batch_size,
    )


def layer_obj(l: int, *, hq: int = HQ, d: int = 64) -> SimpleNamespace:
    return SimpleNamespace(layer_id=l, scaling=1.0 / math.sqrt(d), tp_q_head_num=hq, v_head_dim=d)


def dense_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    S, hq, d = q.shape
    h = k.shape[1]
    g = hq // h
    ke = k.repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0).float()
    ve = v.repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0).float()
    o = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0).float(), ke, ve, is_causal=True, scale=1.0 / math.sqrt(d)
    )
    return o.squeeze(0).transpose(0, 1).reshape(S, hq * d).to(q.dtype)


class SphereHarness:
    """SGLang OasisKV stack + optional native TieredKVPool reference for SphereIndex tests."""

    def __init__(
        self,
        *,
        head_dim: int = 64,
        pcie_quant: str = "none",
        lazy_host_slabs: bool = False,
        streaming_prefill: bool = False,
        kv_dtype: torch.dtype = torch.float32,
        device: str = "cpu",
        num_pages: int = 128,
        seed: int = 0,
        reference: bool = True,
        max_draft: int = 8,
        sphere_beta: float = 0.10,
        sphere_rope_dim: int | None = None,
    ) -> None:
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.cfg = make_cfg(
            head_dim=head_dim,
            index_quant="sphere_int4",
            pcie_quant=pcie_quant,
            lazy_cpu_alloc=lazy_host_slabs,
            streaming_prefill=streaming_prefill,
            kv_dtype=kv_dtype,
            sphere_beta=sphere_beta,
            sphere_rope_dim=sphere_rope_dim,
        )
        self.pool = OasisMHATokenToKVPool(
            self.cfg,
            num_pages=num_pages,
            device=self.device,
            lazy_host_slabs=lazy_host_slabs,
            host_chunk_blocks=self.cfg.cpu_chunk_blocks,
        )
        self.alloc = OasisTokenToKVPoolAllocator(logical_size=ROWS * MAX_CTX * 2, kvcache=self.pool)
        rng = random.Random(seed)
        rng.shuffle(self.alloc.free_phys_pages)
        rng.shuffle(self.alloc.free_logical_pages)
        self.req_to_token = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64, device=self.device)
        self.coord = OasisKVCoordinator(
            self.pool, self.alloc, self.req_to_token, max_bs=8, max_draft_tokens=max_draft
        )
        runner = SimpleNamespace(
            token_to_kv_pool=self.pool,
            oasiskv_coordinator=self.coord,
            req_to_token_pool=SimpleNamespace(req_to_token=self.req_to_token),
        )
        self.backend = OasisKVAttnBackend(runner)
        self.reqs: dict[int, SimpleNamespace] = {}
        self.ref = None
        self.ref_coord = None
        if reference:
            self.ref = TieredKVPool(self.cfg, device=self.device)
            self.ref_coord = AsyncPrefetchCoordinator(self.ref)

    def prefill(
        self,
        row: int,
        S: int,
        *,
        chunks: list[int] | None = None,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        gen: torch.Generator | None = None,
    ):
        chunks = chunks or [S]
        assert sum(chunks) == S
        D = self.head_dim
        if qkv is None:
            q = torch.randn(L, S, HQ, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
            k = torch.randn(L, S, H, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
            v = torch.randn(L, S, H, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
        else:
            q, k, v = qkv
            q = q.to(device=self.device, dtype=self.cfg.kv_dtype)
            k = k.to(device=self.device, dtype=self.cfg.kv_dtype)
            v = v.to(device=self.device, dtype=self.cfg.kv_dtype)

        outs: list[list[torch.Tensor]] = [[] for _ in range(L)]
        p = 0
        for e in chunks:
            last_loc = (
                self.req_to_token[row, p - 1 : p]
                if p > 0
                else torch.tensor([-1], dtype=torch.int64, device=self.device)
            )
            locs = self.alloc.alloc_extend(
                torch.tensor([p], device=self.device),
                torch.tensor([p]),
                torch.tensor([p + e], device=self.device),
                torch.tensor([p + e]),
                last_loc,
                e,
            )
            assert locs is not None
            self.req_to_token[row, p : p + e] = locs
            fb = SimpleNamespace(
                forward_mode=Mode("extend"),
                batch_size=1,
                req_pool_indices=torch.tensor([row], device=self.device),
                extend_prefix_lens_cpu=[p],
                extend_seq_lens_cpu=[e],
                out_cache_loc=locs,
            )
            self.backend.init_forward_metadata(fb)
            for l in range(L):
                o = self.backend.forward_extend(
                    q[l, p : p + e], k[l, p : p + e], v[l, p : p + e], layer_obj(l, d=D), fb
                )
                outs[l].append(o)
            p += e

        req = SimpleNamespace(
            rid=f"r{row}",
            kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=S),
            extend_end=S,
        )
        self.reqs[row] = req
        self.coord.admit_request_into_staging(req)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        assert self.coord.move_ready_reqs() == [req]

        if self.ref is not None and self.ref_coord is not None:
            orig_cap = self.ref.cfg.transfer_cap_c
            c_prime = min(64, self.ref.cfg.sparse_slots)
            for l in range(L):
                self.ref.prefill_layer(l, k[l].transpose(0, 1), v[l].transpose(0, 1), req_idx=row)
                if self.ref.is_sparse_active_for_layer(l, req_idx=row) and c_prime > 0:
                    object.__setattr__(self.ref.cfg, "transfer_cap_c", c_prime)
                    self.ref_coord.submit_lookahead(l, q[l, -1], step=0, req_idx=row)
                    object.__setattr__(self.ref.cfg, "transfer_cap_c", orig_cap)
            self.ref_coord.flush_all()
        return [torch.cat(o, dim=0) for o in outs], q, k, v

    def decode_step(
        self,
        rows: list[int],
        *,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        gen: torch.Generator | None = None,
        padded_bs: int | None = None,
    ):
        bs = len(rows)
        D = self.head_dim
        if qkv is None:
            q = torch.randn(L, bs, HQ, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
            k = torch.randn(L, bs, H, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
            v = torch.randn(L, bs, H, D, generator=gen).to(device=self.device, dtype=self.cfg.kv_dtype)
        else:
            q, k, v = qkv
            q = q.to(device=self.device, dtype=self.cfg.kv_dtype)
            k = k.to(device=self.device, dtype=self.cfg.kv_dtype)
            v = v.to(device=self.device, dtype=self.cfg.kv_dtype)

        seq_lens = []
        for row in rows:
            s = self.pool.seq_lens[row] + 1
            loc = self.alloc.alloc_decode(
                torch.tensor([s], device=self.device),
                torch.tensor([s]),
                self.req_to_token[row, s - 2 : s - 1],
            )
            assert loc is not None
            self.req_to_token[row, s - 1] = loc[0]
            seq_lens.append(s)

        pb = padded_bs or bs
        pad = pb - bs
        fb = SimpleNamespace(
            forward_mode=Mode("decode"),
            batch_size=pb,
            real_batch_size=bs,
            req_pool_indices=torch.tensor(rows + [0] * pad, device=self.device),
            req_pool_indices_cpu=torch.tensor(rows + [0] * pad),
            seq_lens_cpu=torch.tensor(seq_lens + [1] * pad),
        )
        self.backend.init_forward_metadata(fb)
        kp = torch.cat([k, torch.zeros(L, pad, H, D, device=self.device, dtype=self.cfg.kv_dtype)], 1)
        vp = torch.cat([v, torch.zeros(L, pad, H, D, device=self.device, dtype=self.cfg.kv_dtype)], 1)
        qp = torch.cat([q, torch.zeros(L, pad, HQ, D, device=self.device, dtype=self.cfg.kv_dtype)], 1)
        outs = [self.backend.forward_decode(qp[l], kp[l], vp[l], layer_obj(l, d=D), fb)[:bs] for l in range(L)]

        ref_outs = None
        if self.ref is not None and self.ref_coord is not None:
            ref_outs = [torch.empty(bs, HQ * D, device=self.device, dtype=self.cfg.kv_dtype) for _ in range(L)]
            for i, row in enumerate(rows):
                for l in range(L):
                    self.ref_coord.wait_layer_ready(l, req_idx=row)
                    self.ref.append_token_layer(l, k[l, i], v[l, i], req_idx=row)
                    ref_outs[l][i] = sparse_working_set_attention(q[l, i], self.ref, l, req_idx=row).reshape(-1)
                    self.ref_coord.submit_lookahead(l, q[l, i], step=self.coord.step, req_idx=row)
        return outs, ref_outs

    def finish(self, row: int) -> None:
        req = self.reqs.pop(row)
        n = self.pool.seq_lens[row] or req.extend_end
        self.coord.release_request(req)
        self.alloc.free(self.req_to_token[row, :n])
        self.req_to_token[row].zero_()


# ======================================================================================
# 1. Config validation, resolved_sphere_rope_dim & build_oasiskv_pool
# ======================================================================================
def test_config_sphere_int4_validation_and_rope_dim():
    for d, expected_rope in ((64, 64), (128, 128), (192, 192), (256, 64), (320, 64)):
        cfg = make_cfg(head_dim=d, index_quant="sphere_int4")
        assert cfg.sphere_beta == pytest.approx(0.10)
        assert cfg.sphere_rope_dim is None
        assert cfg.resolved_sphere_rope_dim == expected_rope

    assert make_cfg(head_dim=128, sphere_rope_dim=64).resolved_sphere_rope_dim == 64
    assert make_cfg(head_dim=256, sphere_rope_dim=128).resolved_sphere_rope_dim == 128
    assert make_cfg(head_dim=64, sphere_rope_dim=0).resolved_sphere_rope_dim == 0

    with pytest.raises(ValueError, match="head_dim"):
        make_cfg(head_dim=16, index_quant="sphere_int4")
    with pytest.raises(ValueError, match="sphere_beta"):
        make_cfg(head_dim=64, sphere_beta=-0.01)
    with pytest.raises(ValueError, match="sphere_beta"):
        make_cfg(head_dim=64, sphere_beta=float("nan"))
    with pytest.raises(ValueError, match="sphere_rope_dim"):
        make_cfg(head_dim=64, sphere_rope_dim=65)
    with pytest.raises(ValueError, match="gqa_reduce"):
        OasisConfig(
            num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=64, block_size=4,
            max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=2,
            index_quant="sphere_int4", gqa_reduce="mean",
        )
    with pytest.raises(ValueError, match="local_blocks"):
        OasisConfig(
            num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=64, block_size=4,
            max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=0,
            index_quant="sphere_int4",
        )


def test_build_oasiskv_pool_forwards_sphere_config():
    cfg_json = json.dumps(
        {
            "resident_tokens": 32,
            "sink_blocks": 1,
            "local_blocks": 3,
            "transfer_cap_c": 2,
            "index_quant": "sphere_int4",
            "sphere_beta": 0.15,
            "sphere_rope_dim": 64,
            "lazy_host_slabs": True,
            "host_chunk_blocks": 4,
        }
    )
    pool = build_oasiskv_pool(
        max_total_num_tokens=256,
        page_size=4,
        kv_dtype=torch.bfloat16,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        num_layers=2,
        start_layer=0,
        max_context_len=128,
        num_rows=4,
        device="cpu",
        config_json=cfg_json,
    )
    assert pool.cfg.index_quant == "sphere_int4"
    assert pool.cfg.sphere_beta == pytest.approx(0.15)
    assert pool.cfg.sphere_rope_dim == 64
    assert pool.cfg.resolved_sphere_rope_dim == 64
    assert pool.k_min is None and pool.k_max is None
    assert pool.sphere_packed is not None and pool.sphere_packed.shape == (2, 5, 2, 32, 128)
    assert pool.sphere_scale is not None and pool.sphere_scale.shape == (2, 5, 2, 32)
    assert pool.sphere_radii is not None and pool.sphere_radii.shape == (2, 5, 2, 32, 2)
    assert pool.sphere_signs is not None and pool.sphere_signs.shape == (256,)


# ======================================================================================
# 2. Exact VRAM footprint & compression ratio checks
# ======================================================================================
def test_exact_vram_reduction_tiered_and_sglang_pool():
    D = 256
    M = 256
    common = dict(
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=D,
        block_size=16,
        max_seq_len=M * 16,
        resident_tokens=16 * 16,
        sink_blocks=2,
        local_blocks=4,
        kv_dtype=torch.bfloat16,
        batch_size=4,
        lazy_cpu_alloc=True,
    )
    cfg_bf16 = OasisConfig(**common, index_quant="none")
    cfg_i8 = OasisConfig(**common, index_quant="int8")
    cfg_sp = OasisConfig(**common, index_quant="sphere_int4")

    # TieredKVPool exact bytes
    t_bf16 = TieredKVPool(cfg_bf16)
    t_i8 = TieredKVPool(cfg_i8)
    t_sp = TieredKVPool(cfg_sp)
    assert t_sp.k_min is None and t_sp.k_max is None
    assert t_sp.k_min_scale is None and t_sp.k_max_scale is None
    assert t_sp.sphere_packed.shape == (2, 8, M, D // 2) and t_sp.sphere_packed.dtype == torch.uint8
    assert t_sp.sphere_scale.shape == (2, 8, M) and t_sp.sphere_scale.dtype == torch.float32
    assert t_sp.sphere_radii.shape == (2, 8, M, 2) and t_sp.sphere_radii.dtype == torch.float16
    assert t_sp.sphere_signs.shape == (D,) and t_sp.sphere_signs.dtype == torch.float32

    expected_per_blk = sphere_index_bytes_per_block(D)  # 136 B
    assert expected_per_blk == 136
    assert t_sp.index_bytes == 2 * 8 * M * expected_per_blk + D * 4
    assert t_i8.index_bytes / t_sp.index_bytes == pytest.approx(520 / 136, rel=1e-2)  # ~3.82x
    assert t_bf16.index_bytes / t_sp.index_bytes == pytest.approx(1024 / 136, rel=1e-2)  # ~7.53x

    with pytest.raises(NotImplementedError):
        t_sp.dequantized_index(0)

    # OasisMHATokenToKVPool exact bytes (R1 = 5 rows)
    s_bf16 = OasisMHATokenToKVPool(cfg_bf16, num_pages=64, lazy_host_slabs=True)
    s_i8 = OasisMHATokenToKVPool(cfg_i8, num_pages=64, lazy_host_slabs=True)
    s_sp = OasisMHATokenToKVPool(cfg_sp, num_pages=64, lazy_host_slabs=True)
    assert s_sp.k_min is None and s_sp.k_max is None
    assert s_sp.k_min_scale is None and s_sp.k_max_scale is None
    assert s_sp._tail_k_min is None and s_sp._tail_k_max is None
    assert s_sp.sphere_packed.shape == (2, 5, 2, M, D // 2) and s_sp.sphere_packed.dtype == torch.uint8
    assert s_sp.sphere_scale.shape == (2, 5, 2, M) and s_sp.sphere_scale.dtype == torch.float32
    assert s_sp.sphere_radii.shape == (2, 5, 2, M, 2) and s_sp.sphere_radii.dtype == torch.float16
    assert s_sp.index_bytes == 2 * 5 * 2 * M * expected_per_blk + D * 4
    assert s_i8.index_bytes / s_sp.index_bytes == pytest.approx(3.8235, rel=1e-2)
    assert s_bf16.index_bytes / s_sp.index_bytes == pytest.approx(7.5294, rel=1e-2)


# ======================================================================================
# 3. TieredKVPool standalone sealing, scoring & free_request
# ======================================================================================
@pytest.mark.parametrize("lazy_cpu_alloc", [False, True])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_tiered_kv_pool_sphere_int4_lifecycle(lazy_cpu_alloc, pcie_quant):
    D = 256
    cfg = make_cfg(head_dim=D, lazy_cpu_alloc=lazy_cpu_alloc, pcie_quant=pcie_quant)
    pool = TieredKVPool(cfg)
    coord = AsyncPrefetchCoordinator(pool)
    gen = torch.Generator().manual_seed(11)

    S = 90  # 22 full blocks + 1 partial block (2 tokens)
    k = torch.randn(L, H, S, D, generator=gen)
    v = torch.randn(L, H, S, D, generator=gen)
    for l in range(L):
        pool.prefill_layer(l, k[l], v[l], req_idx=1)

    # Verify sealed blocks match direct sphere_seal_blocks call
    signs = make_randomized_wht_signs(D, seed=2026)
    rope_dim = cfg.resolved_sphere_rope_dim
    assert rope_dim == 64
    hs = pool._req_head_slice(1)
    nb = (S + B - 1) // B
    for l in range(L):
        k_full = k[l, :, : (nb - 1) * B].reshape(H, nb - 1, B, D)
        p_ref, s_ref, r_ref = sphere_seal_blocks(k_full, signs, rope_dim)
        assert torch.equal(pool.sphere_packed[l, hs, : nb - 1], p_ref)
        torch.testing.assert_close(pool.sphere_scale[l, hs, : nb - 1], s_ref, atol=0, rtol=0)
        assert torch.equal(pool.sphere_radii[l, hs, : nb - 1], r_ref)

        q = torch.randn(HQ, D, generator=gen)
        sc_pool = pool.quest_scores(q, l, num_valid_blocks=nb, hs=hs)
        sc_ref = sphere_score_blocks(
            q, pool.sphere_packed[l, hs], pool.sphere_scale[l, hs], pool.sphere_radii[l, hs],
            signs, num_valid=nb, rope_dim=rope_dim, beta=cfg.sphere_beta,
        )
        torch.testing.assert_close(sc_pool, sc_ref, atol=1e-6, rtol=1e-6)

    # Decode across 2 block boundaries so partial block 22 and fresh block 23 seal on boundary
    extra_k = torch.randn(L, H, 2 * B + 1, D, generator=gen)
    extra_v = torch.randn(L, H, 2 * B + 1, D, generator=gen)
    all_k = torch.cat([k, extra_k], dim=2)
    for t in range(2 * B + 1):
        for l in range(L):
            pool.append_token_layer(l, extra_k[l, :, t], extra_v[l, :, t], req_idx=1)
            q_step = torch.randn(HQ, D, generator=gen)
            out = sparse_working_set_attention(q_step, pool, l, req_idx=1)
            assert torch.isfinite(out).all()
            coord.submit_lookahead(l, q_step, step=t + 1, req_idx=1)

    # Block 22 and block 23 must match sealing all_k directly
    for blk in (22, 23):
        for l in range(L):
            k_blk = all_k[l, :, blk * B : (blk + 1) * B]
            p_ref, s_ref, r_ref = sphere_seal_blocks(k_blk, signs, rope_dim)
            assert torch.equal(pool.sphere_packed[l, hs, blk], p_ref)
            torch.testing.assert_close(pool.sphere_scale[l, hs, blk], s_ref, atol=0, rtol=0)
            assert torch.equal(pool.sphere_radii[l, hs, blk], r_ref)

    pool.verify_invariants()
    pool.free_request(1)
    assert int(pool.sphere_packed[:, hs].abs().sum()) == 0
    assert float(pool.sphere_scale[:, hs].abs().sum()) == 0.0
    assert float(pool.sphere_radii[:, hs].float().abs().sum()) == 0.0


# ======================================================================================
# 4. SGLang end-to-end parity vs TieredKVPool (eager/lazy, none/int8 PCIe, D=64 & D=256)
# ======================================================================================
@pytest.mark.parametrize("head_dim", [64, 256])
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_sglang_sphere_int4_decode_parity_with_tiered_pool(head_dim, lazy_host_slabs, pcie_quant):
    h = SphereHarness(
        head_dim=head_dim,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        streaming_prefill=False,
        seed=42,
    )
    gen = torch.Generator().manual_seed(101)
    h.prefill(0, 14, gen=gen)   # dense (4 blocks)
    h.prefill(2, 90, gen=gen)   # sparse from start (23 blocks > W=8)
    h.prefill(3, 29, gen=gen)   # dense -> crosses into sparse during decode
    rows = [0, 2, 3]
    for step in range(3 * B + 3):
        outs, ref = h.decode_step(rows, gen=gen, padded_bs=5)
        assert ref is not None
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5, msg=f"step={step} l={l}")
        for row in rows:
            hs = slice(row * H, (row + 1) * H)
            assert torch.equal(h.pool.gpu_to_cpu[:, hs], h.ref.gpu_to_cpu[:, hs]), f"g2c drift row={row} step={step}"
            assert torch.equal(h.pool.cpu_to_gpu[:, hs], h.ref.cpu_to_gpu[:, hs]), f"c2g drift row={row} step={step}"

    assert h.pool.is_sparse(2) and h.pool.is_sparse(3) and not h.pool.is_sparse(0)
    # Verify per-head divergence in shared physical pages on sparse rows
    g2c = h.pool.gpu_to_cpu.view(L, h.pool.num_rows, H, h.cfg.resident_blocks)
    assert any(not torch.equal(g2c[l, r, 0], g2c[l, r, 1]) for l in range(L) for r in (2, 3))
    h.pool.verify_invariants()


# ======================================================================================
# 5. Streaming prefill (straddling & sub-block chunks) bit-exact parity
# ======================================================================================
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("chunks", [[11, 2, 1, 23, 53], [3, 1, 12, 34, 40]])
def test_streaming_prefill_sphere_int4_exact_parity(lazy_host_slabs, pcie_quant, chunks):
    S = sum(chunks)
    D = 128
    h_stream = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        streaming_prefill=True,
        num_pages=40,
        seed=7,
        reference=False,
    )
    h_eager = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        streaming_prefill=False,
        num_pages=128,
        seed=7,
        reference=False,
    )
    gen = torch.Generator().manual_seed(202)
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)

    outs_s, _, _, _ = h_stream.prefill(1, S, chunks=chunks, qkv=(q, k, v))
    outs_e, _, _, _ = h_eager.prefill(1, S, chunks=[S], qkv=(q, k, v))

    # Prefill outputs match dense causal (within INT8 PCIe tolerance when pcie_quant="int8")
    tol = 1e-5 if pcie_quant == "none" else 5e-2
    for l in range(L):
        torch.testing.assert_close(outs_s[l], dense_causal(q[l], k[l], v[l]), atol=tol, rtol=tol)
        if pcie_quant == "none":
            torch.testing.assert_close(outs_s[l], outs_e[l], atol=1e-5, rtol=1e-5)

    # SphereIndex tensors must be BIT-EXACT between streaming (straddling chunks) and non-streaming!
    nb = (S + B - 1) // B
    assert torch.equal(h_stream.pool.sphere_packed[:, 1, :, :nb], h_eager.pool.sphere_packed[:, 1, :, :nb])
    torch.testing.assert_close(
        h_stream.pool.sphere_scale[:, 1, :, :nb], h_eager.pool.sphere_scale[:, 1, :, :nb], atol=0, rtol=0
    )
    assert torch.equal(h_stream.pool.sphere_radii[:, 1, :, :nb], h_eager.pool.sphere_radii[:, 1, :, :nb])

    # Multi-step decode parity
    for step in range(2 * B + 2):
        dq = torch.randn(L, 1, HQ, D, generator=gen)
        dk = torch.randn(L, 1, H, D, generator=gen)
        dv = torch.randn(L, 1, H, D, generator=gen)
        os_step, _ = h_stream.decode_step([1], qkv=(dq, dk, dv))
        oe_step, _ = h_eager.decode_step([1], qkv=(dq, dk, dv))
        for l in range(L):
            torch.testing.assert_close(os_step[l], oe_step[l], atol=tol, rtol=tol, msg=f"step={step} l={l}")
        hs = slice(1 * H, 2 * H)
        assert torch.equal(h_stream.pool.gpu_to_cpu[:, hs], h_eager.pool.gpu_to_cpu[:, hs])
        assert torch.equal(h_stream.pool.cpu_to_gpu[:, hs], h_eager.pool.cpu_to_gpu[:, hs])

    h_stream.pool.verify_invariants()


# ======================================================================================
# 6. Multi-token MTP speculative decode commit + block-boundary sealing
# ======================================================================================
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
def test_sphere_int4_spec_decode_multi_token_commit(lazy_host_slabs):
    D = 64
    h = SphereHarness(
        head_dim=D,
        lazy_host_slabs=lazy_host_slabs,
        seed=13,
        reference=False,
        max_draft=8,
    )
    gen = torch.Generator().manual_seed(303)
    # Row 0: S=46 (off=2, accept 6 crosses 2 boundaries -> 52)
    # Row 2: S=44 (off=0, accept 5 crosses 2 boundaries -> 49)
    # Row 3: S=45 (off=1, accept 2 stays within block -> 47)
    _, _, k0_pre, _ = h.prefill(0, 46, gen=gen)
    _, _, k2_pre, _ = h.prefill(2, 44, gen=gen)
    _, _, k3_pre, _ = h.prefill(3, 45, gen=gen)
    truth_k = {0: k0_pre, 2: k2_pre, 3: k3_pre}

    rows = [0, 2, 3]
    T = 7
    accept = [6, 5, 2]
    h.coord.prepare_verify(rows, padded_bs=4, seq_lens=[46, 44, 45], num_draft_tokens=T)
    dk = torch.randn(L, 4, T, H, D, generator=gen)
    dv = torch.randn(L, 4, T, H, D, generator=gen)
    dq = torch.randn(L, 4, T, HQ, D, generator=gen)
    for l in range(L):
        h.coord.stash_draft_kv(l, h.coord.rows, dk[l], dv[l], q=dq[l])

    # Reserve logical locs for accepted tokens
    for r, n_acc in zip(rows, accept):
        p0 = h.pool.seq_lens[r]
        locs = h.alloc.alloc_logical_only(
            torch.tensor([p0]), torch.tensor([p0]),
            torch.tensor([p0 + n_acc]), torch.tensor([p0 + n_acc]),
            h.req_to_token[r, p0 - 1 : p0], n_acc,
        )
        assert locs is not None
        h.req_to_token[r, p0 : p0 + n_acc] = locs

    h.coord.commit_spec_accept_tokens(rows, accept)
    assert [h.pool.seq_lens[r] for r in rows] == [52, 49, 47]

    # Verify every completed block before the current tail block matches direct sphere_seal_blocks
    signs = h.pool.sphere_signs
    rope_dim = h.cfg.resolved_sphere_rope_dim
    for idx, (r, n_acc) in enumerate(zip(rows, accept)):
        full_k = torch.cat([truth_k[r], dk[:, idx, :n_acc]], dim=1)  # (L, S_new, H, D)
        n_full_blks = full_k.shape[1] // B
        # All blocks strictly before the current open tail block (blk < (S_new - 1) // B) were sealed
        sealed_end = (full_k.shape[1] - 1) // B
        for l in range(L):
            k_blks = full_k[l, : sealed_end * B].transpose(0, 1).reshape(H, sealed_end, B, D)
            p_ref, s_ref, r_ref = sphere_seal_blocks(k_blks, signs, rope_dim)
            assert torch.equal(h.pool.sphere_packed[l, r, :, :sealed_end], p_ref)
            torch.testing.assert_close(h.pool.sphere_scale[l, r, :, :sealed_end], s_ref, atol=0, rtol=0)
            assert torch.equal(h.pool.sphere_radii[l, r, :, :sealed_end], r_ref)
        assert n_full_blks >= sealed_end

    # Follow-up decode steps stay valid and preserve invariants
    for _ in range(B + 2):
        outs, _ = h.decode_step(rows, gen=gen)
        for l in range(L):
            assert torch.isfinite(outs[l]).all()
    h.pool.verify_invariants()


# ======================================================================================
# 7. Warmup snapshot/restore and release_request cleanup
# ======================================================================================
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
def test_sphere_int4_warmup_snapshot_restore_and_release(lazy_host_slabs):
    D = 64
    h = SphereHarness(head_dim=D, lazy_host_slabs=lazy_host_slabs, seed=19, reference=False)
    gen = torch.Generator().manual_seed(404)
    h.prefill(1, 60, gen=gen)
    h.decode_step([1], gen=gen)

    # Snapshot live + dummy state before warmup
    live_packed = h.pool.sphere_packed[:, 1].clone()
    live_scale = h.pool.sphere_scale[:, 1].clone()
    live_radii = h.pool.sphere_radii[:, 1].clone()
    dummy = h.pool.dummy_row
    dummy_packed = h.pool.sphere_packed[:, dummy].clone()
    dummy_scale = h.pool.sphere_scale[:, dummy].clone()
    dummy_radii = h.pool.sphere_radii[:, dummy].clone()
    page0_k = [k[0].clone() for k in h.pool.k_buffer]

    # Run a warmup forward in capture mode
    fb_warm = SimpleNamespace(
        forward_mode=Mode("decode"),
        batch_size=3,
        real_batch_size=3,
        req_pool_indices=torch.tensor([1, 2, 3]),
        req_pool_indices_cpu=torch.tensor([1, 2, 3]),
        seq_lens_cpu=torch.tensor([61, 1, 1]),
    )
    h.backend.init_forward_metadata_out_graph(fb_warm, in_capture=True)
    h.backend.init_forward_metadata_in_graph(fb_warm)
    for l in range(L):
        h.backend.forward_decode(
            torch.randn(3, HQ, D, generator=gen),
            torch.randn(3, H, D, generator=gen),
            torch.randn(3, H, D, generator=gen),
            layer_obj(l, d=D),
            fb_warm,
        )
    h.backend.on_after_cuda_graph_warmup()

    assert torch.equal(h.pool.sphere_packed[:, 1], live_packed)
    assert torch.equal(h.pool.sphere_scale[:, 1], live_scale)
    assert torch.equal(h.pool.sphere_radii[:, 1], live_radii)
    assert torch.equal(h.pool.sphere_packed[:, dummy], dummy_packed)
    assert torch.equal(h.pool.sphere_scale[:, dummy], dummy_scale)
    assert torch.equal(h.pool.sphere_radii[:, dummy], dummy_radii)
    for l in range(L):
        assert torch.equal(h.pool.k_buffer[l][0], page0_k[l])

    # Release request: SphereIndex row zeroed, 0 leaked pages & 0 leaked host slabs
    h.finish(1)
    assert int(h.pool.sphere_packed[:, 1].abs().sum()) == 0
    assert float(h.pool.sphere_scale[:, 1].abs().sum()) == 0.0
    assert float(h.pool.sphere_radii[:, 1].float().abs().sum()) == 0.0
    assert h.alloc.phys_available_pages() == h.pool.num_pages
    if lazy_host_slabs:
        h.pool.reclaim_recycled_slabs(force_all=True)
        assert h.pool.allocated_host_slabs == 0
    h.pool.verify_invariants()


# ======================================================================================
# 8. CUDA-only parity & CUDA-graph capture/replay tests
# ======================================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_sphere_int4_parity_and_graph_capture_replay(lazy_host_slabs, pcie_quant):
    """Verify real CUDA SphereIndex kernels + fused UVA gather + full CUDAGraph capture/replay."""
    D = 256
    h_gpu = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        kv_dtype=torch.bfloat16,
        device="cuda",
        seed=55,
        reference=False,
    )
    h_cpu = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        kv_dtype=torch.bfloat16,
        device="cpu",
        seed=55,
        reference=False,
    )

    gen = torch.Generator().manual_seed(777)
    S = 90
    q0 = torch.randn(L, S, HQ, D, generator=gen, dtype=torch.bfloat16)
    k0 = torch.randn(L, S, H, D, generator=gen, dtype=torch.bfloat16)
    v0 = torch.randn(L, S, H, D, generator=gen, dtype=torch.bfloat16)
    h_gpu.prefill(0, S, qkv=(q0, k0, v0))
    h_cpu.prefill(0, S, qkv=(q0, k0, v0))

    # Capture a padded bs=2 decode graph (exercises append_decode_tokens + submit_lookahead +
    # pool.score_blocks + fused_select_and_gather inside one CUDA graph!)
    bs_cap = 2
    q_in = torch.zeros(L, bs_cap, HQ, D, dtype=torch.bfloat16, device="cuda")
    k_in = torch.zeros(L, bs_cap, H, D, dtype=torch.bfloat16, device="cuda")
    v_in = torch.zeros(L, bs_cap, H, D, dtype=torch.bfloat16, device="cuda")
    out_bufs = [torch.empty(bs_cap, HQ * D, dtype=torch.bfloat16, device="cuda") for _ in range(L)]

    fb_cap = SimpleNamespace(
        forward_mode=Mode("decode"),
        batch_size=bs_cap,
        real_batch_size=bs_cap,
        req_pool_indices=torch.tensor([0, 1], device="cuda"),
        req_pool_indices_cpu=torch.tensor([0, 1]),
        seq_lens_cpu=torch.tensor([S + 1, 1]),
    )
    # Warmup on side stream before capture
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        h_gpu.backend.init_forward_metadata_out_graph(fb_cap, in_capture=True)
        h_gpu.backend.init_forward_metadata_in_graph(fb_cap)
        for l in range(L):
            out_bufs[l].copy_(h_gpu.backend.forward_decode(q_in[l], k_in[l], v_in[l], layer_obj(l, d=D), fb_cap))
        h_gpu.backend.on_after_cuda_graph_warmup()
    torch.cuda.current_stream().wait_stream(s_cap)

    g = torch.cuda.CUDAGraph()
    h_gpu.backend.init_forward_metadata_out_graph(fb_cap, in_capture=True)
    with torch.cuda.graph(g):
        h_gpu.backend.init_forward_metadata_in_graph(fb_cap)
        for l in range(L):
            out_bufs[l].copy_(h_gpu.backend.forward_decode(q_in[l], k_in[l], v_in[l], layer_obj(l, d=D), fb_cap))
    h_gpu.backend.on_after_cuda_graph_warmup()

    # Replay across 2 block boundaries and compare against CPU reference
    for step in range(2 * B + 2):
        dq = torch.randn(L, 1, HQ, D, generator=gen, dtype=torch.bfloat16)
        dk = torch.randn(L, 1, H, D, generator=gen, dtype=torch.bfloat16)
        dv = torch.randn(L, 1, H, D, generator=gen, dtype=torch.bfloat16)

        s_next = h_gpu.pool.seq_lens[0] + 1
        loc = h_gpu.alloc.alloc_decode(
            torch.tensor([s_next], device="cuda"),
            torch.tensor([s_next]),
            h_gpu.req_to_token[0, s_next - 2 : s_next - 1],
        )
        assert loc is not None
        h_gpu.req_to_token[0, s_next - 1] = loc[0]
        fb_run = SimpleNamespace(
            forward_mode=Mode("decode"),
            batch_size=bs_cap,
            real_batch_size=1,
            req_pool_indices=torch.tensor([0, 0], device="cuda"),
            req_pool_indices_cpu=torch.tensor([0, 0]),
            seq_lens_cpu=torch.tensor([s_next, 1]),
        )
        h_gpu.backend.init_forward_metadata_out_graph(fb_run, in_capture=False)
        q_in[:, :1].copy_(dq.cuda())
        k_in[:, :1].copy_(dk.cuda())
        v_in[:, :1].copy_(dv.cuda())
        g.replay()
        torch.cuda.synchronize()

        cpu_outs, _ = h_cpu.decode_step([0], qkv=(dq, dk, dv), padded_bs=bs_cap)
        for l in range(L):
            torch.testing.assert_close(
                out_bufs[l][:1].cpu().float(),
                cpu_outs[l][:1].float(),
                atol=5e-2,
                rtol=5e-2,
                msg=f"CUDA graph step={step} l={l}",
            )

    h_gpu.pool.verify_invariants()
    h_gpu.finish(0)
    if lazy_host_slabs:
        h_gpu.pool.reclaim_recycled_slabs(force_all=True)
        assert h_gpu.pool.allocated_host_slabs == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lazy_host_slabs", [False, True])
def test_cuda_sphere_int4_batched_sparse_begin_new_blocks_and_mtp_commit(lazy_host_slabs):
    """CUDA-only test: batched sparse `begin_new_blocks` (fused UVA flush/rotate + sphere seal)
    and multi-block MTP `commit_spec_accept_tokens` (`T > B`) across eager & lazy host slabs."""
    D = 256
    h = SphereHarness(
        head_dim=D,
        pcie_quant="int8",
        lazy_host_slabs=lazy_host_slabs,
        kv_dtype=torch.bfloat16,
        device="cuda",
        seed=88,
        reference=False,
        max_draft=10,
    )
    gen = torch.Generator().manual_seed(808)
    # Two sparse rows positioned so MTP commit with T > B crosses 2 block boundaries simultaneously.
    _, _, k0_pre, _ = h.prefill(0, 46, gen=gen)  # off=2, sparse (> 8*4=32)
    _, _, k2_pre, _ = h.prefill(2, 48, gen=gen)  # off=0, sparse (> 32)
    rows = [0, 2]
    T = 9  # T > B (4)
    accept = [7, 6]  # row 0: 46->53 (crosses blks 12 & 13); row 2: 48->54 (crosses blks 12 & 13)

    h.coord.prepare_verify(rows, padded_bs=4, seq_lens=[46, 48], num_draft_tokens=T)
    dk = torch.randn(L, 4, T, H, D, generator=gen, dtype=torch.bfloat16).cuda()
    dv = torch.randn(L, 4, T, H, D, generator=gen, dtype=torch.bfloat16).cuda()
    dq = torch.randn(L, 4, T, HQ, D, generator=gen, dtype=torch.bfloat16).cuda()
    for l in range(L):
        h.coord.stash_draft_kv(l, h.coord.rows, dk[l], dv[l], q=dq[l])

    for r, n_acc in zip(rows, accept):
        p0 = h.pool.seq_lens[r]
        locs = h.alloc.alloc_logical_only(
            torch.tensor([p0], device="cuda"),
            torch.tensor([p0]),
            torch.tensor([p0 + n_acc], device="cuda"),
            torch.tensor([p0 + n_acc]),
            h.req_to_token[r, p0 - 1 : p0],
            n_acc,
        )
        assert locs is not None
        h.req_to_token[r, p0 : p0 + n_acc] = locs

    h.coord.commit_spec_accept_tokens(rows, accept)
    torch.cuda.synchronize()
    assert [h.pool.seq_lens[r] for r in rows] == [53, 54]

    # Verify every sealed block before the open tail block matches direct CUDA sphere_seal_blocks
    signs = h.pool.sphere_signs
    rope_dim = h.cfg.resolved_sphere_rope_dim
    for idx, (r, k_pre, n_acc) in enumerate(((0, k0_pre, accept[0]), (2, k2_pre, accept[1]))):
        full_k = torch.cat([k_pre, dk[:, idx, :n_acc]], dim=1)
        sealed_end = (full_k.shape[1] - 1) // B
        for l in range(L):
            k_blks = full_k[l, : sealed_end * B].transpose(0, 1).reshape(H, sealed_end, B, D)
            p_ref, s_ref, r_ref = sphere_seal_blocks(k_blks, signs, rope_dim)
            assert torch.equal(h.pool.sphere_packed[l, r, :, :sealed_end], p_ref)
            torch.testing.assert_close(h.pool.sphere_scale[l, r, :, :sealed_end], s_ref, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(
                h.pool.sphere_radii[l, r, :, :sealed_end].float(), r_ref.float(), atol=1e-3, rtol=1e-3
            )

    # Also cross another batched block boundary during normal decode (both rows simultaneously)
    for _ in range(B + 2):
        outs, _ = h.decode_step(rows, gen=gen, padded_bs=4)
        torch.cuda.synchronize()
        for l in range(L):
            assert torch.isfinite(outs[l]).all()

    h.pool.verify_invariants()
    for r in rows:
        h.finish(r)
    if lazy_host_slabs:
        h.pool.reclaim_recycled_slabs(force_all=True)
        assert h.pool.allocated_host_slabs == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_sphere_int4_streaming_prefill_bit_exact_parity(pcie_quant):
    """CUDA-only test: streaming prefill with unaligned/straddling chunks produces bit-exact
    SphereIndex buffers vs non-streaming prefill under both pcie_quant='none' and 'int8'."""
    D = 256
    chunks = [11, 2, 1, 23, 53]
    S = sum(chunks)
    h_stream = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=True,
        streaming_prefill=True,
        kv_dtype=torch.bfloat16,
        device="cuda",
        num_pages=40,
        seed=91,
        reference=False,
    )
    h_eager = SphereHarness(
        head_dim=D,
        pcie_quant=pcie_quant,
        lazy_host_slabs=True,
        streaming_prefill=False,
        kv_dtype=torch.bfloat16,
        device="cuda",
        num_pages=128,
        seed=91,
        reference=False,
    )
    gen = torch.Generator().manual_seed(909)
    q = torch.randn(L, S, HQ, D, generator=gen, dtype=torch.bfloat16)
    k = torch.randn(L, S, H, D, generator=gen, dtype=torch.bfloat16)
    v = torch.randn(L, S, H, D, generator=gen, dtype=torch.bfloat16)

    h_stream.prefill(1, S, chunks=chunks, qkv=(q, k, v))
    h_eager.prefill(1, S, chunks=[S], qkv=(q, k, v))
    torch.cuda.synchronize()

    nb = (S + B - 1) // B
    assert torch.equal(h_stream.pool.sphere_packed[:, 1, :, :nb], h_eager.pool.sphere_packed[:, 1, :, :nb])
    assert torch.equal(h_stream.pool.sphere_scale[:, 1, :, :nb], h_eager.pool.sphere_scale[:, 1, :, :nb])
    assert torch.equal(h_stream.pool.sphere_radii[:, 1, :, :nb], h_eager.pool.sphere_radii[:, 1, :, :nb])

    for step in range(B + 2):
        dq = torch.randn(L, 1, HQ, D, generator=gen, dtype=torch.bfloat16)
        dk = torch.randn(L, 1, H, D, generator=gen, dtype=torch.bfloat16)
        dv = torch.randn(L, 1, H, D, generator=gen, dtype=torch.bfloat16)
        os_step, _ = h_stream.decode_step([1], qkv=(dq, dk, dv))
        oe_step, _ = h_eager.decode_step([1], qkv=(dq, dk, dv))
        torch.cuda.synchronize()
        tol = 5e-2
        for l in range(L):
            torch.testing.assert_close(os_step[l].float(), oe_step[l].float(), atol=tol, rtol=tol)
        hs = slice(1 * H, 2 * H)
        assert torch.equal(h_stream.pool.gpu_to_cpu[:, hs], h_eager.pool.gpu_to_cpu[:, hs])
        assert torch.equal(h_stream.pool.cpu_to_gpu[:, hs], h_eager.pool.cpu_to_gpu[:, hs])

    h_stream.pool.verify_invariants()
    h_stream.finish(1)
    h_eager.finish(1)
    h_stream.pool.reclaim_recycled_slabs(force_all=True)
    h_eager.pool.reclaim_recycled_slabs(force_all=True)
    assert h_stream.pool.allocated_host_slabs == 0
    assert h_eager.pool.allocated_host_slabs == 0
