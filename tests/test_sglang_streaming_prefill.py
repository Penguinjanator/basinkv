"""Tests for Architecture 2A: Direct-to-Host Streaming Tile-Pipelined Chunked Prefill.

Covers:
1. Exact numerical parity of `forward_extend` against Dense causal attention across:
   - single-chunk (p=0), multi-chunk aligned, multi-chunk unaligned (straddling blocks),
     sub-block chunks, multi-tile (p > 3 * T_tile), heterogeneous multi-request batches
   - pcie_quant in ("none", "int8"), index_quant in ("none", "int8"),
     lazy_cpu_alloc in (True, False), FP32 and BF16 dtypes.
2. Exact post-prefill state and 10+ decode-step parity vs non-streaming prefill:
   `verify_invariants()`, `gpu_to_cpu`, `cpu_to_gpu`, `k_min`/`k_max`, scales, and `_tail_k_min/max`.
3. Proof of O(1) physical GPU page usage (`num_pages = 2 * W + 4` prefills `10 * W * B` prompts).
4. Clean mid-prefill abort (before chunk 0 forward, after chunk 2 of 5, between alloc and forward)
   with 0 leaked physical pages, 0 leaked host slabs, 0 leaked reservations, and restored `available_size()`.
5. CUDA-only test exercising real `uva_store_prefill_chunk_*` + `uva_load_prefill_tile_*` +
   multi-stream ping-pong overlap (`h2d_stream`, `staging_stream`, `compute_stream`).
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

from oasiskv import OasisConfig  # noqa: E402
from oasiskv.pool import _dequantize_int8_per_token, _quantize_int8_per_token  # noqa: E402

from integrations.sglang import (  # noqa: E402
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)
from integrations.sglang.oasiskv_memory_pool import PAD_PAGE, build_oasiskv_pool  # noqa: E402

L, HQ, H, D, B = 2, 4, 2, 16, 4
ROWS = 4
MAX_CTX = 512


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
    streaming_prefill: bool = True,
    prefill_tile_tokens: int = 16,
    pcie_quant: str = "none",
    index_quant: str = "none",
    lazy_cpu_alloc: bool = True,
    cpu_chunk_blocks: int = 4,
    kv_dtype: torch.dtype = torch.float32,
    num_layers: int = L,
    num_q_heads: int = HQ,
    num_kv_heads: int = H,
    head_dim: int = D,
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
        lazy_cpu_alloc=lazy_cpu_alloc,
        cpu_chunk_blocks=cpu_chunk_blocks,
        batch_size=batch_size,
        streaming_prefill=streaming_prefill,
        prefill_tile_tokens=prefill_tile_tokens,
    )


def layer_obj(l: int, *, hq: int = HQ, d: int = D) -> SimpleNamespace:
    return SimpleNamespace(layer_id=l, scaling=1.0 / math.sqrt(d), tp_q_head_num=hq, v_head_dim=d)


def dense_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    hq: int = HQ,
    h: int = H,
    d: int = D,
) -> torch.Tensor:
    """Exact FP32 dense causal attention reference. `q`: (S, Hq, D), `k/v`: (S, H, D) -> (S, Hq*D)."""
    S = q.shape[0]
    g = hq // h
    qf = q.float().transpose(0, 1).unsqueeze(0)
    kf = k.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    vf = v.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    o = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, scale=1.0 / math.sqrt(d))
    return o.squeeze(0).transpose(0, 1).reshape(S, hq * d).to(q.dtype)


def dense_causal_chunked_int8_prior(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunks: list[int],
    *,
    hq: int = HQ,
    h: int = H,
    d: int = D,
) -> torch.Tensor:
    """Exact reference for streaming INT8 prefill: prior chunks [0, p) are INT8-quantized, current chunk [p, p+e) is exact."""
    g = hq // h
    kq_raw, ks = _quantize_int8_per_token(k)
    vq_raw, vs = _quantize_int8_per_token(v)
    k_int8 = _dequantize_int8_per_token(kq_raw, ks, k.dtype)
    v_int8 = _dequantize_int8_per_token(vq_raw, vs, v.dtype)
    outs = []
    p = 0
    for e in chunks:
        if p == 0:
            kc = k[:e]
            vc = v[:e]
        else:
            kc = torch.cat([k_int8[:p], k[p : p + e]], dim=0)
            vc = torch.cat([v_int8[:p], v[p : p + e]], dim=0)
        qf = q[p : p + e].float().transpose(0, 1).unsqueeze(0)
        kf = kc.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
        vf = vc.float().repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
        causal = torch.arange(p + e, device=q.device)[None, :] <= (p + torch.arange(e, device=q.device))[:, None]
        o = F.scaled_dot_product_attention(
            qf, kf, vf, attn_mask=causal.view(1, 1, e, p + e), scale=1.0 / math.sqrt(d)
        )
        outs.append(o.squeeze(0).transpose(0, 1).reshape(e, hq * d).to(q.dtype))
        p += e
    return torch.cat(outs, dim=0)


class StreamingHarness:
    """Self-contained harness driving OasisKV SGLang pool, allocator, coordinator, and backend."""

    def __init__(
        self,
        cfg: OasisConfig,
        *,
        num_pages: int = 120,
        device: torch.device | str = "cpu",
        seed: int = 0,
        max_host_slabs: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.pool = OasisMHATokenToKVPool(
            cfg,
            num_pages=num_pages,
            device=self.device,
            max_host_slabs=max_host_slabs,
        )
        self.alloc = OasisTokenToKVPoolAllocator(
            logical_size=cfg.batch_size * cfg.max_seq_len * 2,
            kvcache=self.pool,
        )
        rng = random.Random(seed)
        rng.shuffle(self.alloc.free_phys_pages)
        rng.shuffle(self.alloc.free_logical_pages)
        self.req_to_token = torch.zeros((cfg.batch_size, cfg.max_seq_len), dtype=torch.int64, device=self.device)
        self.coord = OasisKVCoordinator(self.pool, self.alloc, self.req_to_token, max_bs=8, max_draft_tokens=4)
        runner = SimpleNamespace(
            token_to_kv_pool=self.pool,
            oasiskv_coordinator=self.coord,
            req_to_token_pool=SimpleNamespace(req_to_token=self.req_to_token),
        )
        self.backend = OasisKVAttnBackend(runner)
        self.reqs: dict[int, SimpleNamespace] = {}

    def run_extend_step(
        self,
        items: list[tuple[int, int, int]],
        q_by_layer: list[torch.Tensor],
        k_by_layer: list[torch.Tensor],
        v_by_layer: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Run one possibly heterogeneous extend batch: `items = [(row, p, e), ...]`."""
        pre = [p for _, p, _ in items]
        seq = [p + e for _, p, e in items]
        last = [
            int(self.req_to_token[row, p - 1].item()) if p > 0 else -1
            for row, p, _ in items
        ]
        total_e = sum(e for _, _, e in items)
        locs = self.alloc.alloc_extend(
            torch.tensor(pre, dtype=torch.int64, device=self.device),
            torch.tensor(pre, dtype=torch.int64),
            torch.tensor(seq, dtype=torch.int64, device=self.device),
            torch.tensor(seq, dtype=torch.int64),
            torch.tensor(last, dtype=torch.int64, device=self.device),
            total_e,
        )
        assert locs is not None, "alloc_extend returned None unexpectedly"
        off = 0
        for row, p, e in items:
            self.req_to_token[row, p : p + e] = locs[off : off + e]
            off += e

        fb = SimpleNamespace(
            forward_mode=Mode("extend"),
            batch_size=len(items),
            req_pool_indices=torch.tensor([r for r, _, _ in items], dtype=torch.int64, device=self.device),
            extend_prefix_lens_cpu=pre,
            extend_seq_lens_cpu=[e for _, _, e in items],
            out_cache_loc=locs,
        )
        self.backend.init_forward_metadata(fb)
        outs = []
        for l in range(self.cfg.num_layers):
            o = self.backend.forward_extend(
                q_by_layer[l],
                k_by_layer[l],
                v_by_layer[l],
                layer_obj(l, hq=self.cfg.num_q_heads, d=self.cfg.head_dim),
                fb,
            )
            outs.append(o)
        return outs

    def prefill_with_tensors(
        self,
        row: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        chunks: list[int],
        *,
        admit: bool = True,
    ) -> list[torch.Tensor]:
        S = sum(chunks)
        assert q.shape[1] == S
        outs = [[] for _ in range(self.cfg.num_layers)]
        p = 0
        for e in chunks:
            step_outs = self.run_extend_step(
                [(row, p, e)],
                [q[l, p : p + e] for l in range(self.cfg.num_layers)],
                [k[l, p : p + e] for l in range(self.cfg.num_layers)],
                [v[l, p : p + e] for l in range(self.cfg.num_layers)],
            )
            for l in range(self.cfg.num_layers):
                outs[l].append(step_outs[l])
            p += e
        req = SimpleNamespace(rid=f"r{row}", kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=S), extend_end=S)
        self.reqs[row] = req
        if admit:
            self.coord.admit_request_into_staging(req)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            assert self.coord.move_ready_reqs() == [req]
        return [torch.cat(o, dim=0) for o in outs]

    def decode_step_with_tensors(
        self,
        rows: list[int],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        seq_lens_override: list[int] | None = None,
    ) -> list[torch.Tensor]:
        bs = len(rows)
        seq_lens = []
        for i, row in enumerate(rows):
            s = seq_lens_override[i] if seq_lens_override is not None else (self.pool.seq_lens[row] + 1)
            loc = self.alloc.alloc_decode(
                torch.tensor([s], dtype=torch.int64, device=self.device),
                torch.tensor([s], dtype=torch.int64),
                self.req_to_token[row, s - 2 : s - 1],
            )
            assert loc is not None
            self.req_to_token[row, s - 1] = loc[0]
            seq_lens.append(s)
        fb = SimpleNamespace(
            forward_mode=Mode("decode"),
            batch_size=bs,
            real_batch_size=bs,
            req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=self.device),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        )
        self.backend.init_forward_metadata(fb)
        return [
            self.backend.forward_decode(
                q[l],
                k[l],
                v[l],
                layer_obj(l, hq=self.cfg.num_q_heads, d=self.cfg.head_dim),
                fb,
            )
            for l in range(self.cfg.num_layers)
        ]

    def finish(self, row: int, alloc_len: int | None = None) -> None:
        req = self.reqs.pop(row, SimpleNamespace(rid=f"r{row}", kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=0), extend_end=0))
        n = alloc_len if alloc_len is not None else (self.pool.seq_lens[row] or req.extend_end)
        self.coord.release_request(req)
        if n > 0:
            self.alloc.free(self.req_to_token[row, :n])
        self.req_to_token[row].zero_()


# ======================================================================================
# 1. Config & Builder Surface
# ======================================================================================
def test_config_defaults_and_builder_parsing():
    default_cfg = OasisConfig(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    assert default_cfg.streaming_prefill is False
    assert default_cfg.prefill_tile_tokens == 16384

    with pytest.raises(ValueError, match="prefill_tile_tokens"):
        OasisConfig(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16, prefill_tile_tokens=0)

    pool = build_oasiskv_pool(
        max_total_num_tokens=64 * B,
        page_size=B,
        kv_dtype=torch.float32,
        num_q_heads=HQ,
        num_kv_heads=H,
        head_dim=D,
        num_layers=L,
        start_layer=0,
        max_context_len=MAX_CTX,
        num_rows=ROWS,
        device="cpu",
        config_json=json.dumps({
            "resident_tokens": 8 * B,
            "sink_blocks": 1,
            "local_blocks": 3,
            "streaming_prefill": True,
            "prefill_tile_tokens": 32,
            "lazy_cpu_alloc": True,
            "cpu_chunk_blocks": 4,
        }),
    )
    assert pool.cfg.streaming_prefill is True
    assert pool.cfg.prefill_tile_tokens == 32
    assert pool.lazy_host_slabs is True


# ======================================================================================
# 2. Exact Numerical Parity: Single-Chunk, Aligned, Unaligned, Sub-Block, Multi-Tile
# ======================================================================================
@pytest.mark.parametrize(
    "chunks,tile_tokens",
    [
        ([3], 16),                      # tiny single chunk (< sink_blocks * B)
        ([37], 16),                     # single chunk (p == 0)
        ([16, 16, 16, 16], 16),         # multi-chunk aligned, multi-tile (p = 48 = 3 * T_tile)
        ([13, 13, 11], 8),              # multi-chunk UNALIGNED (straddling B=4 blocks), multi-tile
        ([1, 2, 1, 3, 5, 13], 7),       # sub-block chunks + non-B-aligned tile size T_tile=7
        ([25, 30, 27, 28], 11),         # long prompt S=110 (> 3 * T_tile and > W * B = 32), unaligned
    ],
)
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
def test_streaming_prefill_attention_parity_and_invariants(
    chunks, tile_tokens, pcie_quant, index_quant, lazy_cpu_alloc
):
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=tile_tokens,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        lazy_cpu_alloc=lazy_cpu_alloc,
    )
    h = StreamingHarness(cfg, num_pages=24, seed=7)
    S = sum(chunks)
    gen = torch.Generator().manual_seed(101 + S)
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)

    outs = h.prefill_with_tensors(1, q, k, v, chunks=chunks)
    for l in range(L):
        if pcie_quant == "none":
            ref = dense_causal(q[l], k[l], v[l])
            torch.testing.assert_close(outs[l], ref, atol=1e-5, rtol=1e-5)
        else:
            ref_i8 = dense_causal_chunked_int8_prior(q[l], k[l], v[l], chunks)
            torch.testing.assert_close(outs[l], ref_i8, atol=1e-5, rtol=1e-5)
            ref_fp = dense_causal(q[l], k[l], v[l])
            torch.testing.assert_close(outs[l], ref_fp, atol=4e-2, rtol=4e-2)

    W = cfg.resident_blocks
    assert h.alloc.phys_available_pages() == h.pool.num_pages - W
    assert int((h.alloc.logical_to_phys_page != PAD_PAGE).sum()) == 0
    h.pool.verify_invariants()


def test_streaming_prefill_bfloat16_parity():
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=16,
        pcie_quant="none",
        index_quant="int8",
        lazy_cpu_alloc=True,
        kv_dtype=torch.bfloat16,
    )
    h = StreamingHarness(cfg, num_pages=24, seed=13)
    chunks = [19, 23, 31, 17]
    S = sum(chunks)
    gen = torch.Generator().manual_seed(42)
    q = torch.randn(L, S, HQ, D, generator=gen).to(torch.bfloat16)
    k = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)
    v = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)

    outs = h.prefill_with_tensors(0, q, k, v, chunks=chunks)
    for l in range(L):
        ref = dense_causal(q[l], k[l], v[l])
        torch.testing.assert_close(outs[l].float(), ref.float(), atol=2e-2, rtol=2e-2)
    h.pool.verify_invariants()


# ======================================================================================
# 3. Heterogeneous Multi-Request Batches in One forward_extend Call
# ======================================================================================
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
def test_heterogeneous_batch_forward_extend_parity(pcie_quant, lazy_cpu_alloc):
    """Mix fresh (p=0) and continuing unaligned (p=55, p=13) requests in the SAME forward_extend call."""
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=12,
        pcie_quant=pcie_quant,
        index_quant="int8",
        lazy_cpu_alloc=lazy_cpu_alloc,
    )
    h = StreamingHarness(cfg, num_pages=3 * cfg.resident_blocks + 2, seed=19)
    gen = torch.Generator().manual_seed(202)

    # Full prompts for 3 rows with different total lengths and chunk schedules
    specs = {
        0: [20, 25],          # starts at step 2 (p=0, e=20) inside heterogeneous batch!
        1: [27, 28, 17],      # at step 2 has p=55, e=17
        2: [13, 19, 14],      # at step 2 has p=13, e=19
    }
    q_full = {r: torch.randn(L, sum(ch), HQ, D, generator=gen) for r, ch in specs.items()}
    k_full = {r: torch.randn(L, sum(ch), H, D, generator=gen) for r, ch in specs.items()}
    v_full = {r: torch.randn(L, sum(ch), H, D, generator=gen) for r, ch in specs.items()}
    outs = {r: [[] for _ in range(L)] for r in specs}

    def _run_batch(batch_items: list[tuple[int, int, int]]) -> None:
        qb = [torch.cat([q_full[r][l, p : p + e] for r, p, e in batch_items], dim=0) for l in range(L)]
        kb = [torch.cat([k_full[r][l, p : p + e] for r, p, e in batch_items], dim=0) for l in range(L)]
        vb = [torch.cat([v_full[r][l, p : p + e] for r, p, e in batch_items], dim=0) for l in range(L)]
        step_out = h.run_extend_step(batch_items, qb, kb, vb)
        for l in range(L):
            off = 0
            for r, _, e in batch_items:
                outs[r][l].append(step_out[l][off : off + e])
                off += e

    # Step 0: start row 1 (p=0, e=27) and row 2 (p=0, e=13)
    _run_batch([(1, 0, 27), (2, 0, 13)])
    # Step 1: advance row 1 (p=27, e=28)
    _run_batch([(1, 27, 28)])
    # Step 2 (HETEROGENEOUS!): row 0 fresh (p=0, e=20), row 1 continuing (p=55, e=17), row 2 continuing (p=13, e=19)
    _run_batch([(0, 0, 20), (1, 55, 17), (2, 13, 19)])
    # Step 3: finish row 0 (p=20, e=25) and row 2 (p=32, e=14)
    _run_batch([(0, 20, 25), (2, 32, 14)])

    for r, ch in specs.items():
        S = sum(ch)
        req = SimpleNamespace(rid=f"r{r}", kv=SimpleNamespace(req_pool_idx=r, kv_allocated_len=S), extend_end=S)
        h.reqs[r] = req
        h.coord.admit_request_into_staging(req)
        assert h.coord.move_ready_reqs() == [req]
        for l in range(L):
            got = torch.cat(outs[r][l], dim=0)
            if pcie_quant == "none":
                torch.testing.assert_close(got, dense_causal(q_full[r][l], k_full[r][l], v_full[r][l]), atol=1e-5, rtol=1e-5)
            else:
                ref_i8 = dense_causal_chunked_int8_prior(q_full[r][l], k_full[r][l], v_full[r][l], ch)
                torch.testing.assert_close(got, ref_i8, atol=1e-5, rtol=1e-5)

    h.pool.verify_invariants()
    assert h.alloc.phys_available_pages() == h.pool.num_pages - 3 * cfg.resident_blocks


# ======================================================================================
# 4. Exact Post-Prefill State & 12-Step Decode Parity vs Non-Streaming Prefill
# ======================================================================================
@pytest.mark.parametrize("chunks", [[14], [13, 13, 11], [29, 31, 30]])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
def test_state_and_decode_parity_vs_non_streaming(chunks, pcie_quant, index_quant, lazy_cpu_alloc):
    """Streaming prefill must yield identical tables, Quest summaries, and 12-step decode trajectory."""
    S = sum(chunks)
    cfg_stream = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=12,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        lazy_cpu_alloc=lazy_cpu_alloc,
    )
    cfg_base = make_cfg(
        streaming_prefill=False,
        pcie_quant=pcie_quant,
        index_quant=index_quant,
        lazy_cpu_alloc=lazy_cpu_alloc,
    )
    hs = StreamingHarness(cfg_stream, num_pages=120, seed=31)
    hb = StreamingHarness(cfg_base, num_pages=120, seed=31)

    gen = torch.Generator().manual_seed(303)
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)

    hs.prefill_with_tensors(2, q, k, v, chunks=chunks)
    hb.prefill_with_tensors(2, q, k, v, chunks=chunks)

    # Bit-exact table and Quest index parity immediately after prefill finalization!
    row_hs = hs.pool._hs(2)
    assert hs.pool.seq_lens[2] == hb.pool.seq_lens[2] == S
    assert torch.equal(hs.pool.gpu_to_cpu[:, row_hs], hb.pool.gpu_to_cpu[:, row_hs])
    assert torch.equal(hs.pool.cpu_to_gpu[:, row_hs], hb.pool.cpu_to_gpu[:, row_hs])
    assert torch.equal(hs.pool.k_min[:, row_hs], hb.pool.k_min[:, row_hs])
    assert torch.equal(hs.pool.k_max[:, row_hs], hb.pool.k_max[:, row_hs])
    if index_quant == "int8":
        assert torch.equal(hs.pool.k_min_scale[:, row_hs], hb.pool.k_min_scale[:, row_hs])
        assert torch.equal(hs.pool.k_max_scale[:, row_hs], hb.pool.k_max_scale[:, row_hs])
        assert torch.equal(hs.pool._tail_k_min[:, row_hs], hb.pool._tail_k_min[:, row_hs])
        assert torch.equal(hs.pool._tail_k_max[:, row_hs], hb.pool._tail_k_max[:, row_hs])

    # Run 12 decode steps (crossing 3 full block boundaries and triggering lookahead prefetch).
    for step in range(12):
        qd = torch.randn(L, 1, HQ, D, generator=gen)
        kd = torch.randn(L, 1, H, D, generator=gen)
        vd = torch.randn(L, 1, H, D, generator=gen)
        os_step = hs.decode_step_with_tensors([2], qd, kd, vd)
        ob_step = hb.decode_step_with_tensors([2], qd, kd, vd)
        assert torch.equal(hs.pool.gpu_to_cpu[:, row_hs], hb.pool.gpu_to_cpu[:, row_hs]), f"g2c drift step {step}"
        assert torch.equal(hs.pool.cpu_to_gpu[:, row_hs], hb.pool.cpu_to_gpu[:, row_hs]), f"c2g drift step {step}"
        assert torch.equal(hs.pool.k_min[:, row_hs], hb.pool.k_min[:, row_hs]), f"k_min drift step {step}"
        assert torch.equal(hs.pool.k_max[:, row_hs], hb.pool.k_max[:, row_hs]), f"k_max drift step {step}"
        for l in range(L):
            if pcie_quant == "none":
                torch.testing.assert_close(os_step[l], ob_step[l], atol=1e-5, rtol=1e-5, msg=f"step {step} l={l}")
            else:
                # In streaming INT8, seeded resident pages round-tripped through INT8 (same as sparse fetches).
                torch.testing.assert_close(os_step[l], ob_step[l], atol=4e-2, rtol=4e-2, msg=f"step {step} l={l}")

    hs.pool.verify_invariants()
    hb.pool.verify_invariants()


def test_streaming_prefill_overlap_inline_decode_admission():
    """SGLang overlap mode can launch decode step 1 before admit_request_into_staging runs."""
    cfg = make_cfg(streaming_prefill=True, prefill_tile_tokens=16, lazy_cpu_alloc=True)
    h = StreamingHarness(cfg, num_pages=20, seed=41)
    gen = torch.Generator().manual_seed(404)
    chunks = [19, 25, 22]
    S = sum(chunks)
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)

    # Skip explicit admit_request_into_staging!
    outs = h.prefill_with_tensors(0, q, k, v, chunks=chunks, admit=False)
    assert h.pool.seq_lens[0] == 0
    for l in range(L):
        torch.testing.assert_close(outs[l], dense_causal(q[l], k[l], v[l]), atol=1e-5, rtol=1e-5)

    # First decode step admits inline via _finalize_streaming_row!
    qd = torch.randn(L, 1, HQ, D, generator=gen)
    kd = torch.randn(L, 1, H, D, generator=gen)
    vd = torch.randn(L, 1, H, D, generator=gen)
    h.decode_step_with_tensors([0], qd, kd, vd, seq_lens_override=[S + 1])
    assert h.pool.seq_lens[0] == S + 1

    # Subsequent admit_request_into_staging call is a clean idempotent no-op.
    req = h.reqs[0]
    h.coord.admit_request_into_staging(req)
    assert req.oasiskv_staging is False
    h.pool.verify_invariants()


# ======================================================================================
# 5. Proof of O(1) Physical GPU Page Usage (No O(L_prompt) Staging Exhaustion!)
# ======================================================================================
def test_o1_physical_gpu_pages_prefills_10x_prompt_without_staging_exhaustion():
    """With num_pages = 2 * W + 4 (far smaller than prompt_len // B = 10 * W),
    non-streaming fails immediately while streaming prefills TWO 10*W*B prompts cleanly!"""
    W = 8
    num_pages = 2 * W + 4  # 20 physical pages = 80 token slots total
    prompt_len = 10 * W * B  # 320 tokens = 80 pages (4x the ENTIRE GPU pool per request!)

    # Baseline non-streaming MUST fail to allocate a 320-token prompt on 20 physical pages.
    cfg_base = make_cfg(streaming_prefill=False, resident_tokens=W * B, max_seq_len=512)
    hb = StreamingHarness(cfg_base, num_pages=num_pages, seed=55)
    assert (
        hb.alloc.alloc_extend(
            torch.tensor([0]), torch.tensor([0]),
            torch.tensor([prompt_len]), torch.tensor([prompt_len]),
            torch.tensor([-1]), prompt_len,
        )
        is None
    )

    # Streaming prefill succeeds for TWO concurrent 320-token prompts on the exact same 20 physical pages!
    cfg_stream = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=32,
        resident_tokens=W * B,
        max_seq_len=512,
        lazy_cpu_alloc=True,
        cpu_chunk_blocks=8,
    )
    hs = StreamingHarness(cfg_stream, num_pages=num_pages, seed=55)
    gen = torch.Generator().manual_seed(505)

    # Unaligned chunk schedule summing to 320 tokens
    chunks0 = [61, 67, 59, 63, 70]
    chunks1 = [64, 64, 64, 64, 64]
    assert sum(chunks0) == prompt_len and sum(chunks1) == prompt_len

    q0, k0, v0 = (torch.randn(L, prompt_len, HQ, D, generator=gen),
                  torch.randn(L, prompt_len, H, D, generator=gen),
                  torch.randn(L, prompt_len, H, D, generator=gen))
    q1, k1, v1 = (torch.randn(L, prompt_len, HQ, D, generator=gen),
                  torch.randn(L, prompt_len, H, D, generator=gen),
                  torch.randn(L, prompt_len, H, D, generator=gen))

    outs0 = [[] for _ in range(L)]
    outs1 = [[] for _ in range(L)]
    p0 = p1 = 0
    for step_idx, (e0, e1) in enumerate(zip(chunks0, chunks1)):
        qb = [torch.cat([q0[l, p0 : p0 + e0], q1[l, p1 : p1 + e1]], dim=0) for l in range(L)]
        kb = [torch.cat([k0[l, p0 : p0 + e0], k1[l, p1 : p1 + e1]], dim=0) for l in range(L)]
        vb = [torch.cat([v0[l, p0 : p0 + e0], v1[l, p1 : p1 + e1]], dim=0) for l in range(L)]
        so = hs.run_extend_step([(0, p0, e0), (1, p1, e1)], qb, kb, vb)
        for l in range(L):
            outs0[l].append(so[l][:e0])
            outs1[l].append(so[l][e0:])
        p0 += e0
        p1 += e1
        # Physical pages consumed MUST be strictly 2 * W across ALL chunks (0 extra pages for chunks 1..4)!
        assert hs.alloc.phys_available_pages() == num_pages - 2 * W, f"chunk {step_idx} leaked physical pages"
        assert int((hs.alloc.logical_to_phys_page != PAD_PAGE).sum()) == 0

    # A 3rd fresh request (p == 0) needs W=8 physical pages, only 4 remain -> cleanly refused without leaking logical pages!
    logical_before = len(hs.alloc.free_logical_pages)
    assert (
        hs.alloc.alloc_extend(
            torch.tensor([0]), torch.tensor([0]),
            torch.tensor([32]), torch.tensor([32]),
            torch.tensor([-1]), 32,
        )
        is None
    )
    assert len(hs.alloc.free_logical_pages) == logical_before
    assert hs.alloc.phys_available_pages() == num_pages - 2 * W

    for row, q, k, v, o_list in ((0, q0, k0, v0, outs0), (1, q1, k1, v1, outs1)):
        req = SimpleNamespace(rid=f"r{row}", kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=prompt_len), extend_end=prompt_len)
        hs.reqs[row] = req
        hs.coord.admit_request_into_staging(req)
        assert hs.coord.move_ready_reqs() == [req]
        for l in range(L):
            torch.testing.assert_close(torch.cat(o_list[l], dim=0), dense_causal(q[l], k[l], v[l]), atol=1e-5, rtol=1e-5)

    # Decode both long prompts cleanly on the exact same 20 physical pages!
    for _ in range(6):
        qd = torch.randn(L, 2, HQ, D, generator=gen)
        kd = torch.randn(L, 2, H, D, generator=gen)
        vd = torch.randn(L, 2, H, D, generator=gen)
        hs.decode_step_with_tensors([0, 1], qd, kd, vd)
    hs.pool.verify_invariants()

    # Release both and verify 100% restoration.
    hs.finish(0)
    hs.finish(1)
    hs.pool.reclaim_recycled_slabs(force_all=True)
    assert hs.alloc.phys_available_pages() == num_pages
    assert hs.pool.allocated_host_slabs == 0
    assert hs.pool.reserved_host_slabs == 0


# ======================================================================================
# 6. Mid-Prefill Abort & Resource Cleanup
# ======================================================================================
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
def test_mid_prefill_abort_frees_pages_slabs_and_events(lazy_cpu_alloc):
    """Aborting after chunk 2 of 5, before chunk 0 forward, or between alloc and forward leaks nothing."""
    W = 8
    num_pages = 20
    max_host_slabs = 16 if lazy_cpu_alloc else None
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=12,
        lazy_cpu_alloc=lazy_cpu_alloc,
        cpu_chunk_blocks=4,
        resident_tokens=W * B,
    )
    h = StreamingHarness(cfg, num_pages=num_pages, seed=77, max_host_slabs=max_host_slabs)
    avail0 = h.alloc.available_size()
    phys0 = h.alloc.phys_available_pages()
    gen = torch.Generator().manual_seed(707)

    # Case A: Abort after chunk 2 of 5 (unaligned chunks, never admitted).
    chunks = [13, 19, 17, 15, 16]
    S = sum(chunks)
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)
    p = 0
    for e in chunks[:2]:
        h.run_extend_step([(1, p, e)], [q[l, p : p + e] for l in range(L)], [k[l, p : p + e] for l in range(L)], [v[l, p : p + e] for l in range(L)])
        p += e
    assert h.alloc.phys_available_pages() == phys0 - W
    if lazy_cpu_alloc:
        assert h.pool.allocated_host_slabs > 0

    req_abort = SimpleNamespace(rid="abort_a", kv=SimpleNamespace(req_pool_idx=1, kv_allocated_len=p), extend_end=p)
    h.coord.release_request(req_abort)
    h.alloc.free(h.req_to_token[1, :p])
    h.req_to_token[1].zero_()
    h.pool.reclaim_recycled_slabs(force_all=True)

    assert h.alloc.phys_available_pages() == phys0
    assert h.alloc.available_size() == avail0
    assert h.pool.allocated_host_slabs == 0
    assert h.pool.reserved_host_slabs == 0
    assert len(h.coord._stream_d2h_done) == 0
    assert len(h.coord._stream_h2d_done) == 0
    assert len(h.alloc._streaming_reserved_phys) == 0

    # Case B: Abort AFTER alloc_extend(chunk 0) BEFORE forward_extend(chunk 0) ever runs!
    locs0 = h.alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([25]), torch.tensor([25]), torch.tensor([-1]), 25
    )
    assert locs0 is not None
    assert h.alloc.phys_available_pages() == phys0 - W
    req_abort_b = SimpleNamespace(rid="abort_b", kv=SimpleNamespace(req_pool_idx=2, kv_allocated_len=25), extend_end=25)
    h.coord.release_request(req_abort_b)
    h.alloc.free(locs0)
    h.pool.reclaim_recycled_slabs(force_all=True)
    assert h.alloc.phys_available_pages() == phys0
    assert h.alloc.available_size() == avail0
    assert h.pool.allocated_host_slabs == 0
    assert h.pool.reserved_host_slabs == 0
    assert len(h.alloc._streaming_reserved_phys) == 0

    # Case C: Abort AFTER forward_extend(chunk 0) + alloc_extend(chunk 1) BEFORE forward_extend(chunk 1)!
    h.run_extend_step([(0, 0, 18)], [q[l, :18] for l in range(L)], [k[l, :18] for l in range(L)], [v[l, :18] for l in range(L)])
    locs1 = h.alloc.alloc_extend(
        torch.tensor([18]), torch.tensor([18]), torch.tensor([40]), torch.tensor([40]),
        h.req_to_token[0, 17:18], 22,
    )
    assert locs1 is not None
    h.req_to_token[0, 18:40] = locs1
    req_abort_c = SimpleNamespace(rid="abort_c", kv=SimpleNamespace(req_pool_idx=0, kv_allocated_len=40), extend_end=40)
    h.coord.release_request(req_abort_c)
    h.alloc.free(h.req_to_token[0, :40])
    h.req_to_token[0].zero_()
    h.pool.reclaim_recycled_slabs(force_all=True)
    assert h.alloc.phys_available_pages() == phys0
    assert h.alloc.available_size() == avail0
    assert h.pool.allocated_host_slabs == 0
    assert h.pool.reserved_host_slabs == 0
    assert len(h.alloc._streaming_reserved_phys) == 0

    # Reuse row 1 for a full normal prefill + decode after all aborts to prove zero lingering corruption.
    outs = h.prefill_with_tensors(1, q, k, v, chunks=[21, 29, 30])
    for l in range(L):
        torch.testing.assert_close(outs[l], dense_causal(q[l], k[l], v[l]), atol=1e-5, rtol=1e-5)
    h.pool.verify_invariants()
    h.finish(1)
    h.pool.reclaim_recycled_slabs(force_all=True)
    assert h.alloc.phys_available_pages() == phys0
    assert h.alloc.available_size() == avail0


# ======================================================================================
# 7. Review Fix Tests: M1 Exact BF16 Sink/Local, M2 Multi-Tile FP32 Accum, M3 Guard, L2 Assert
# ======================================================================================
@pytest.mark.parametrize("chunks", [[14], [5, 19, 13, 17], [1, 2, 1, 3, 5, 13, 21]])
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
def test_m1_exact_unquantized_sink_and_local_windows_under_int8(chunks, lazy_cpu_alloc):
    """Under pcie_quant='int8', sink blocks and local+tail blocks must be seeded bit-exact (no INT8 roundtrip)."""
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=11,
        pcie_quant="int8",
        index_quant="int8",
        lazy_cpu_alloc=lazy_cpu_alloc,
        kv_dtype=torch.bfloat16,
    )
    h = StreamingHarness(cfg, num_pages=4 * cfg.resident_blocks, seed=123)
    S = sum(chunks)
    gen = torch.Generator().manual_seed(1234)
    q = torch.randn(L, S, HQ, D, generator=gen).to(torch.bfloat16)
    k = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)
    v = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)

    h.prefill_with_tensors(0, q, k, v, chunks=chunks)
    nb = (S + B - 1) // B
    pad = nb * B - S
    exact_blks = set(range(min(nb, cfg.sink_blocks))) | set(range(max(cfg.sink_blocks, nb - cfg.local_blocks), nb))
    for l in range(L):
        kh = k[l].transpose(0, 1)
        vh = v[l].transpose(0, 1)
        if pad:
            kh = torch.cat([kh, kh.new_zeros((H, pad, D))], dim=1)
            vh = torch.cat([vh, vh.new_zeros((H, pad, D))], dim=1)
        k_blks = kh.reshape(H, nb, B, D)
        v_blks = vh.reshape(H, nb, B, D)
        for b in exact_blks:
            slot = int(h.pool.cpu_to_gpu[l, 0, b].item())
            assert slot >= 0
            page = h.pool._block_table_host[0][slot]
            assert torch.equal(h.pool.k_buffer[l][page], k_blks[:, b]), f"sink/local K quantized l={l} blk={b}"
            assert torch.equal(h.pool.v_buffer[l][page], v_blks[:, b]), f"sink/local V quantized l={l} blk={b}"
    h.pool.verify_invariants()


def test_m2_bfloat16_many_tiles_fp32_accumulation():
    """12+ tiles in BF16 must not compound BF16 rounding error across online-softmax merges."""
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=8,
        pcie_quant="none",
        lazy_cpu_alloc=True,
        kv_dtype=torch.bfloat16,
    )
    h = StreamingHarness(cfg, num_pages=4 * cfg.resident_blocks, seed=124)
    chunks = [24, 24, 24, 24, 24]  # final chunk attends over p=96 = 12 tiles of 8 tokens!
    S = sum(chunks)
    gen = torch.Generator().manual_seed(1245)
    q = torch.randn(L, S, HQ, D, generator=gen).to(torch.bfloat16)
    k = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)
    v = torch.randn(L, S, H, D, generator=gen).to(torch.bfloat16)

    outs = h.prefill_with_tensors(0, q, k, v, chunks=chunks)
    for l in range(L):
        ref = dense_causal(q[l], k[l], v[l])
        torch.testing.assert_close(outs[l].float(), ref.float(), atol=1.5e-2, rtol=1.5e-2)


def test_m3_streaming_capacity_warning_and_available_size_guard():
    """num_pages < batch_size * W warns; available_size() returns 0 when < W phys pages left and no active prefill."""
    W = 8
    cfg = make_cfg(streaming_prefill=True, resident_tokens=W * B, batch_size=4)
    with pytest.warns(RuntimeWarning, match="concurrent requests will be capped"):
        h = StreamingHarness(cfg, num_pages=2 * W + 2, seed=125)

    gen = torch.Generator().manual_seed(1256)
    S = 36
    q = torch.randn(L, S, HQ, D, generator=gen)
    k = torch.randn(L, S, H, D, generator=gen)
    v = torch.randn(L, S, H, D, generator=gen)

    # Start two concurrent chunked prefills -> 2 phys pages left (< W), but active prefill in progress -> available_size() > 0!
    h.run_extend_step([(0, 0, 18), (1, 0, 18)], [torch.cat([q[l, :18], q[l, :18]]) for l in range(L)],
                      [torch.cat([k[l, :18], k[l, :18]]) for l in range(L)],
                      [torch.cat([v[l, :18], v[l, :18]]) for l in range(L)])
    assert h.alloc.phys_available_pages() == 2
    assert h.alloc.available_size() > 0

    # Finish & admit both -> now both are in decode (no active prefill) and only 2 < W phys pages left -> available_size() == 0!
    h.run_extend_step([(0, 18, 18), (1, 18, 18)], [torch.cat([q[l, 18:], q[l, 18:]]) for l in range(L)],
                      [torch.cat([k[l, 18:], k[l, 18:]]) for l in range(L)],
                      [torch.cat([v[l, 18:], v[l, 18:]]) for l in range(L)])
    for r in (0, 1):
        req = SimpleNamespace(rid=f"r{r}", kv=SimpleNamespace(req_pool_idx=r, kv_allocated_len=S), extend_end=S)
        h.reqs[r] = req
        h.coord.admit_request_into_staging(req)
        assert h.coord.move_ready_reqs() == [req]
    assert h.alloc.phys_available_pages() == 2
    assert h.alloc.available_size() == 0

    # Finishing one request frees W pages (>= W) -> available_size() > 0 again!
    h.finish(0)
    assert h.alloc.phys_available_pages() == W + 2
    assert h.alloc.available_size() > 0
    h.finish(1)


def test_l2_read_host_tile_asserts_allocated_chunks():
    """read_host_tile must assert if a lazy host chunk is unallocated instead of silently reading dummy_slab."""
    cfg = make_cfg(streaming_prefill=True, lazy_cpu_alloc=True, cpu_chunk_blocks=4)
    h = StreamingHarness(cfg, num_pages=4 * cfg.resident_blocks, seed=126)
    dst_k = torch.empty((8, H, D), dtype=torch.float32)
    dst_v = torch.empty((8, H, D), dtype=torch.float32)
    with pytest.raises(AssertionError, match="not allocated"):
        h.pool.read_host_tile(0, 0, 0, 8, dst_k, dst_v)


# ======================================================================================
# 8. CUDA-Only Test: Real UVA Streaming Kernels + Multi-Stream Ping-Pong Overlap
# ======================================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("lazy_cpu_alloc", [True, False])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float16])
def test_cuda_streaming_prefill_uva_kernels_and_ping_pong_overlap(pcie_quant, lazy_cpu_alloc, kv_dtype):
    """Exercise real `uva_store_prefill_chunk_*`, `uva_load_prefill_tile_*`, and 3-stream overlap on GPU."""
    cfg = make_cfg(
        streaming_prefill=True,
        prefill_tile_tokens=32,
        pcie_quant=pcie_quant,
        index_quant="int8",
        lazy_cpu_alloc=lazy_cpu_alloc,
        cpu_chunk_blocks=4,
        kv_dtype=kv_dtype,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        max_seq_len=512,
        resident_tokens=6 * 16,
        sink_blocks=1,
        local_blocks=2,
    )
    W = cfg.resident_blocks
    num_pages = 2 * W + 2  # O(1) GPU pages, far smaller than 320-token prompt!
    h = StreamingHarness(cfg, num_pages=num_pages, device="cuda", seed=99)
    assert h.pool._uva_ext is not None

    chunks = [55, 67, 73, 61, 64]  # unaligned straddling B=16 blocks, > 6 tiles!
    S = sum(chunks)
    gen = torch.Generator(device="cuda").manual_seed(909)
    q = torch.randn(L, S, cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)
    k = torch.randn(L, S, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)
    v = torch.randn(L, S, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)

    outs = h.prefill_with_tensors(0, q, k, v, chunks=chunks)
    torch.cuda.synchronize()

    for l in range(L):
        ref = dense_causal(q[l], k[l], v[l], hq=cfg.num_q_heads, h=cfg.num_kv_heads, d=cfg.head_dim)
        tol = 5e-2 if pcie_quant == "int8" else 2e-2
        torch.testing.assert_close(outs[l].float(), ref.float(), atol=tol, rtol=tol)

    assert h.alloc.phys_available_pages() == num_pages - W
    h.pool.verify_invariants()

    # Run 8 decode steps on CUDA after streaming prefill.
    for _ in range(8):
        qd = torch.randn(L, 1, cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)
        kd = torch.randn(L, 1, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)
        vd = torch.randn(L, 1, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=kv_dtype, generator=gen)
        h.decode_step_with_tensors([0], qd, kd, vd)
    torch.cuda.synchronize()
    h.pool.verify_invariants()

    # Clean finish + recycle check.
    h.finish(0)
    torch.cuda.synchronize()
    h.pool.reclaim_recycled_slabs(force_all=True)
    assert h.alloc.phys_available_pages() == num_pages
    assert h.pool.allocated_host_slabs == 0
    assert len(h.coord._stream_d2h_done) == 0
    assert len(h.coord._stream_h2d_done) == 0
