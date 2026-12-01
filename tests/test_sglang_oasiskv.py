"""Tests for the OasisKV SGLang integration (integrations/sglang/), runnable without SGLang or a GPU.

The reference for decode behaviour is the native `oasiskv.TieredKVPool` +
`AsyncPrefetchCoordinator` + `sparse_working_set_attention`: the integration must produce the
same attention outputs and the same head-wise tables while storing KV in shared, capped,
non-contiguous physical pages.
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
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool, sparse_working_set_attention  # noqa: E402

from integrations.sglang import (  # noqa: E402
    SGLANG_AVAILABLE,
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)
from integrations.sglang.oasiskv_backend import LOCAL_ATTENTION_BACKENDS  # noqa: E402
from integrations.sglang.oasiskv_memory_pool import PAD_PAGE  # noqa: E402

L, HQ, H, D, B = 2, 4, 2, 16, 4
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


def make_cfg(pcie_quant: str = "none", **kw) -> OasisConfig:
    base = dict(
        num_layers=L, num_q_heads=HQ, num_kv_heads=H, head_dim=D, block_size=B, max_seq_len=MAX_CTX,
        resident_tokens=8 * B, sink_blocks=1, local_blocks=3, transfer_cap_c=2,
        kv_dtype=torch.float32, pcie_quant=pcie_quant, batch_size=ROWS,
    )
    base.update(kw)
    return OasisConfig(**base)


def layer_obj(l: int) -> SimpleNamespace:
    return SimpleNamespace(layer_id=l, scaling=1.0 / math.sqrt(D), tp_q_head_num=HQ, v_head_dim=D)


class Harness:
    """Integration stack + optional native-OasisKV reference driven with identical inputs."""

    def __init__(self, pcie_quant: str = "none", num_pages: int = 120, seed: int = 0, reference: bool = True, max_draft: int = 4, pool_kw: dict | None = None, **cfg_kw):
        self.cfg = make_cfg(pcie_quant, **cfg_kw)
        self.pool = OasisMHATokenToKVPool(self.cfg, num_pages=num_pages, **(pool_kw or {}))
        self.alloc = OasisTokenToKVPoolAllocator(logical_size=ROWS * MAX_CTX * 2, kvcache=self.pool)
        # Shuffle free lists: nothing may assume a request's pages are contiguous or ordered.
        rng = random.Random(seed)
        rng.shuffle(self.alloc.free_phys_pages)
        rng.shuffle(self.alloc.free_logical_pages)
        self.req_to_token = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64)
        self.coord = OasisKVCoordinator(self.pool, self.alloc, self.req_to_token, max_bs=8, max_draft_tokens=max_draft)
        runner = SimpleNamespace(
            token_to_kv_pool=self.pool, oasiskv_coordinator=self.coord,
            req_to_token_pool=SimpleNamespace(req_to_token=self.req_to_token),
        )
        self.backend = OasisKVAttnBackend(runner)
        self.reqs: dict[int, SimpleNamespace] = {}
        self.truth_k: dict[int, list[torch.Tensor]] = {}
        self.truth_v: dict[int, list[torch.Tensor]] = {}
        self.ref = self.ref_coord = None
        if reference:
            self.ref = TieredKVPool(self.cfg)
            self.ref_coord = AsyncPrefetchCoordinator(self.ref)

    # --------------------------------------------------------------- prefill
    def prefill(self, row: int, S: int, chunks: list[int] | None = None, gen: torch.Generator | None = None):
        chunks = chunks or [S]
        assert sum(chunks) == S
        k = torch.randn(L, S, H, D, generator=gen)
        v = torch.randn(L, S, H, D, generator=gen)
        q = torch.randn(L, S, HQ, D, generator=gen)
        outs = [[] for _ in range(L)]
        p = 0
        for e in chunks:
            last_loc = self.req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
            locs = self.alloc.alloc_extend(
                torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last_loc, e
            )
            assert locs is not None
            self.req_to_token[row, p : p + e] = locs
            fb = SimpleNamespace(
                forward_mode=Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([row]),
                extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[e], out_cache_loc=locs,
            )
            self.backend.init_forward_metadata(fb)
            for l in range(L):
                o = self.backend.forward_extend(q[l, p : p + e], k[l, p : p + e], v[l, p : p + e], layer_obj(l), fb)
                outs[l].append(o)
            p += e
        req = SimpleNamespace(rid=f"r{row}", kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=S), extend_end=S)
        self.reqs[row] = req
        self.coord.admit_request_into_staging(req)
        assert self.coord.move_ready_reqs() == [req]
        self.truth_k[row] = [k[l] for l in range(L)]
        self.truth_v[row] = [v[l] for l in range(L)]
        if self.ref is not None:
            orig_cap = self.ref.cfg.transfer_cap_c
            c_prime = min(64, self.ref.cfg.sparse_slots)
            for l in range(L):
                self.ref.prefill_layer(l, k[l].transpose(0, 1), v[l].transpose(0, 1), req_idx=row)
                if self.ref.is_sparse_active_for_layer(l, req_idx=row) and c_prime > 0:
                    object.__setattr__(self.ref.cfg, "transfer_cap_c", c_prime)
                    self.ref_coord.submit_lookahead(l, q[l, -1], step=max(self.coord.step, 1), req_idx=row)
                    object.__setattr__(self.ref.cfg, "transfer_cap_c", orig_cap)
        return [torch.cat(o) for o in outs], q, k, v

    # --------------------------------------------------------------- decode
    def decode_step(self, rows: list[int], gen: torch.Generator | None = None, padded_bs: int | None = None):
        bs = len(rows)
        k = torch.randn(L, bs, H, D, generator=gen)
        v = torch.randn(L, bs, H, D, generator=gen)
        q = torch.randn(L, bs, HQ, D, generator=gen)
        seq_lens = []
        for i, row in enumerate(rows):
            s = self.pool.seq_lens[row] + 1
            loc = self.alloc.alloc_decode(torch.tensor([s]), torch.tensor([s]), self.req_to_token[row, s - 2 : s - 1])
            self.req_to_token[row, s - 1] = loc[0]
            seq_lens.append(s)
        pb = padded_bs or bs
        pad = pb - bs
        fb = SimpleNamespace(
            forward_mode=Mode("decode"), batch_size=pb, real_batch_size=bs,
            req_pool_indices=torch.tensor(rows + [0] * pad), seq_lens_cpu=torch.tensor(seq_lens + [1] * pad),
        )
        self.backend.init_forward_metadata(fb)
        kp = torch.cat([k, torch.zeros(L, pad, H, D)], 1)
        vp = torch.cat([v, torch.zeros(L, pad, H, D)], 1)
        qp = torch.cat([q, torch.zeros(L, pad, HQ, D)], 1)
        outs = [self.backend.forward_decode(qp[l], kp[l], vp[l], layer_obj(l), fb)[:bs] for l in range(L)]
        for i, row in enumerate(rows):
            for l in range(L):
                self.truth_k[row][l] = torch.cat([self.truth_k[row][l], k[l, i : i + 1]])
                self.truth_v[row][l] = torch.cat([self.truth_v[row][l], v[l, i : i + 1]])
        ref_outs = None
        if self.ref is not None:
            ref_outs = [torch.empty(bs, HQ * D) for _ in range(L)]
            for i, row in enumerate(rows):
                for l in range(L):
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

    def state(self) -> dict[str, torch.Tensor]:
        p = self.pool
        st = {f"k{l}": p.k_buffer[l].clone() for l in range(L)}
        st.update({f"v{l}": p.v_buffer[l].clone() for l in range(L)})
        st.update(
            k_min=p.k_min.clone(), k_max=p.k_max.clone(),
            g2c=p.gpu_to_cpu.clone(), c2g=p.cpu_to_gpu.clone(), lrs=p.last_selected_step.clone(),
            block_table=p.block_table.clone(), seq_lens=torch.tensor(p.seq_lens),
        )
        if p.host_k is not None and p.host_v is not None:
            st.update(host_k=p.host_k.clone(), host_v=p.host_v.clone())
        if p.host_k_scale is not None:
            st.update(host_ks=p.host_k_scale.clone(), host_vs=p.host_v_scale.clone())
        if p.host_chunk_ptrs is not None:
            st.update(host_chunk_ptrs=p.host_chunk_ptrs.clone())
        if p._dummy_slab is not None:
            st.update(dummy_slab=p._dummy_slab.raw.clone())
        if p.k_min_scale is not None:
            st.update(
                k_min_scale=p.k_min_scale.clone(), k_max_scale=p.k_max_scale.clone(),
                tail_k_min=p._tail_k_min.clone(), tail_k_max=p._tail_k_max.clone(),
            )
        return st


def assert_state_equal(a: dict, b: dict, skip: tuple[str, ...] = ()) -> None:
    assert a.keys() == b.keys()
    for key in a:
        if key not in skip:
            assert torch.equal(a[key], b[key]), f"state '{key}' changed"


def dense_causal(q, k, v):
    """q: (S, Hq, D); k/v: (S, H, D) -> (S, Hq*D)."""
    S = q.shape[0]
    g = HQ // H
    ke = k.repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    ve = v.repeat_interleave(g, dim=1).transpose(0, 1).unsqueeze(0)
    o = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), ke, ve, is_causal=True, scale=1 / math.sqrt(D))
    return o.squeeze(0).transpose(0, 1).reshape(S, HQ * D)


# ======================================================================================
def test_backend_registered_and_contract_surface():
    assert "oasiskv" in LOCAL_ATTENTION_BACKENDS or SGLANG_AVAILABLE
    for name in (
        "init_forward_metadata", "init_forward_metadata_out_graph", "init_forward_metadata_in_graph",
        "init_forward_metadata_capture_cuda_graph", "init_forward_metadata_replay_cuda_graph",
        "on_after_cuda_graph_warmup", "forward_extend", "forward_decode", "init_cuda_graph_state",
        "get_cuda_graph_seq_len_fill_value",
    ):
        assert callable(getattr(OasisKVAttnBackend, name)), name
    h = Harness(reference=False)
    if not SGLANG_AVAILABLE:
        assert isinstance(LOCAL_ATTENTION_BACKENDS["oasiskv"](
            SimpleNamespace(token_to_kv_pool=h.pool, oasiskv_coordinator=h.coord,
                            req_to_token_pool=SimpleNamespace(req_to_token=h.req_to_token))
        ), OasisKVAttnBackend)


@pytest.mark.parametrize("chunks", [[37], [12, 25], [8, 8, 21]])
def test_prefill_staging_chunked_extend_matches_dense_causal(chunks):
    h = Harness(reference=False)
    gen = torch.Generator().manual_seed(1)
    outs, q, k, v = h.prefill(1, sum(chunks), chunks=chunks, gen=gen)
    for l in range(L):
        torch.testing.assert_close(outs[l], dense_causal(q[l], k[l], v[l]), atol=1e-5, rtol=1e-5)
    # Admission keeps exactly W pages, frees every surplus staging page, and unmaps logical pages.
    W = h.cfg.resident_blocks
    pages = h.pool._block_table_host[1]
    assert len(set(pages)) == W and PAD_PAGE not in pages
    assert h.alloc.phys_available_pages() == h.pool.num_pages - W
    assert int((h.alloc.logical_to_phys_page != PAD_PAGE).sum()) == 0
    h.pool.verify_invariants()


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_decode_parity_with_native_tiered_pool_multi_request(pcie_quant):
    """Dense row, sparse row and a dense->sparse row decode through block boundaries in one batch."""
    h = Harness(pcie_quant)
    gen = torch.Generator().manual_seed(2)
    h.prefill(0, 14, gen=gen)           # dense (4 blocks)
    h.prefill(2, 90, gen=gen)           # sparse from the start (23 blocks > W=8)
    h.prefill(3, 29, gen=gen)           # dense, crosses into sparse after 4 decode tokens
    rows = [0, 2, 3]
    for step in range(3 * B + 3):
        outs, ref = h.decode_step(rows, gen=gen, padded_bs=5)
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5, msg=f"step {step} layer {l}")
        for row in rows:
            hs = slice(row * H, (row + 1) * H)
            assert torch.equal(h.pool.gpu_to_cpu[:, hs], h.ref.gpu_to_cpu[:, hs]), f"g2c drift row {row} step {step}"
            assert torch.equal(h.pool.cpu_to_gpu[:, hs], h.ref.cpu_to_gpu[:, hs]), f"c2g drift row {row} step {step}"
    assert all(h.pool.is_sparse(r) for r in (2, 3)) and not h.pool.is_sparse(0)
    h.pool.verify_invariants()


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_headwise_logical_to_logical_indirection_over_shared_block_table(pcie_quant):
    """Heads of one request hold DIFFERENT logical blocks in the SAME physical pages."""
    h = Harness(pcie_quant, reference=False)
    gen = torch.Generator().manual_seed(3)
    W, S = h.cfg.resident_blocks, 120
    for row in (1, 3):
        h.prefill(row, S, gen=gen)
    for _ in range(4):
        h.decode_step([1, 3], gen=gen)

    pool = h.pool
    # (1) capped, disjoint, sink-free page ownership
    t1, t3 = pool._block_table_host[1], pool._block_table_host[3]
    assert len(t1) == len(t3) == W and not (set(t1) & set(t3)) and PAD_PAGE not in t1 + t3
    # (2) per-head divergence exists inside shared pages
    g2c = pool.gpu_to_cpu.view(L, pool.num_rows, H, W)
    assert any(not torch.equal(g2c[l, r, 0], g2c[l, r, 1]) for l in range(L) for r in (1, 3)), "heads never diverged"
    # (3) every head's slice of every shared page holds exactly the KV of the block its table names
    tol = dict(atol=6e-2, rtol=0) if pcie_quant == "int8" else dict(atol=0, rtol=0)
    for r in (1, 3):
        n = pool.seq_lens[r]
        nb = (n + B - 1) // B
        for l in range(L):
            tk = torch.cat([h.truth_k[r][l], torch.zeros(nb * B - n, H, D)]).view(nb, B, H, D)
            tv = torch.cat([h.truth_v[r][l], torch.zeros(nb * B - n, H, D)]).view(nb, B, H, D)
            for hh in range(H):
                for slot in range(W):
                    blk = int(g2c[l, r, hh, slot])
                    assert blk >= 0
                    page = pool._block_table_host[r][slot]
                    torch.testing.assert_close(pool.k_buffer[l][page, hh], tk[blk, :, hh], **tol)
                    torch.testing.assert_close(pool.v_buffer[l][page, hh], tv[blk, :, hh], **tol)
    pool.verify_invariants()


def test_multi_request_lifecycle_allocate_extend_decode_finish_retract_reuse():
    h = Harness()
    gen = torch.Generator().manual_seed(4)
    W = h.cfg.resident_blocks
    free0, logical0 = h.alloc.phys_available_pages(), h.alloc.available_size()

    h.prefill(0, 50, chunks=[20, 30], gen=gen)
    h.prefill(1, 70, gen=gen)
    assert h.alloc.phys_available_pages() == free0 - 2 * W
    for _ in range(5):
        h.decode_step([0, 1], gen=gen)

    # Finish row 0: its W pages come back; row 1 keeps decoding with parity.
    h.finish(0)
    assert h.alloc.phys_available_pages() == free0 - W
    assert h.pool.seq_lens[0] == 0 and int((h.pool.gpu_to_cpu[:, 0:H] >= 0).sum()) == 0
    for _ in range(3):
        outs, ref = h.decode_step([1], gen=gen)
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)

    # Reuse row 0 for a new request (fresh reference row too) and decode alongside row 1.
    h.ref.req_layer_seq_len[0] = [0] * L
    h.prefill(0, 33, gen=gen)
    for _ in range(B + 1):
        outs, ref = h.decode_step([1, 0], gen=gen)
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)

    # Retract row 1 mid-decode (KV dropped, resumable by re-prefill) then re-prefill it.
    h.finish(1)
    h.ref.req_layer_seq_len[1] = [0] * L
    h.prefill(1, 41, gen=gen)
    h.decode_step([0, 1], gen=gen)
    h.pool.verify_invariants()

    # Release while staging is still queued: surplus staging pages must not leak.
    locs = h.alloc.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([60]), torch.tensor([60]), torch.tensor([-1]), 60)
    h.req_to_token[2, :60] = locs
    req = SimpleNamespace(rid="r2", kv=SimpleNamespace(req_pool_idx=2, kv_allocated_len=60), extend_end=60)
    h.coord.admit_request_into_staging(req)
    h.coord.release_request(req)
    h.alloc.free(h.req_to_token[2, :60])
    assert h.coord.ack_staging_queue == []

    for row in list(h.reqs):
        h.finish(row)
    assert h.alloc.phys_available_pages() == free0
    assert h.alloc.available_size() == logical0
    assert int((h.alloc.logical_to_phys_page != PAD_PAGE).sum()) == 0
    assert all(p == PAD_PAGE for row in range(ROWS) for p in h.pool._block_table_host[row])


def test_alloc_extend_refuses_when_physical_staging_pages_run_out():
    h = Harness(num_pages=10, reference=False)
    assert h.alloc.alloc_extend(torch.tensor([0]), torch.tensor([0]), torch.tensor([44]), torch.tensor([44]), torch.tensor([-1]), 44) is None
    assert h.alloc.phys_available_pages() == 10


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_graph_warmup_reset_invariance(pcie_quant):
    """Capture-time warmup forwards must leave live requests and pool state bit-identical."""
    gen_a, gen_b = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    a, b = Harness(pcie_quant, reference=False), Harness(pcie_quant, reference=False)
    for hh, g in ((a, gen_a), (b, gen_b)):
        hh.prefill(0, 60, gen=g)
        hh.prefill(2, 21, gen=g)
        hh.decode_step([0, 2], gen=g)
    before = a.state()

    # Capture path: out_graph(in_capture=True) -> two warmup forwards -> post-warmup hook.
    bs = 4
    fb = SimpleNamespace(forward_mode=Mode("decode"), batch_size=bs, real_batch_size=bs,
                         req_pool_indices=torch.zeros(bs, dtype=torch.int64), seq_lens_cpu=torch.ones(bs, dtype=torch.int64))
    a.backend.init_forward_metadata_out_graph(fb, in_capture=True)
    a.backend.init_forward_metadata_in_graph(fb)
    wg = torch.Generator().manual_seed(99)
    for _ in range(2):
        for l in range(L):
            a.backend.forward_decode(torch.randn(bs, HQ * D, generator=wg), torch.randn(bs, H * D, generator=wg),
                                     torch.randn(bs, H * D, generator=wg), layer_obj(l), fb)
    dirty = a.state()
    assert not all(torch.equal(dirty[k], before[k]) for k in before), "warmup should touch the padding sink"
    a.backend.on_after_cuda_graph_warmup()
    assert_state_equal(a.state(), before)

    # Replay after capture behaves exactly like a stack that was never warmed up.
    oa, _ = a.decode_step([0, 2], gen=gen_a, padded_bs=4)
    ob, _ = b.decode_step([0, 2], gen=gen_b, padded_bs=4)
    for l in range(L):
        assert torch.equal(oa[l], ob[l])
    assert_state_equal(a.state(), b.state())


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_unverified_draft_tokens_never_mutate_pool_and_commit_only_accepted(pcie_quant):
    h = Harness(pcie_quant)
    gen = torch.Generator().manual_seed(6)
    S = 12 * B + 2  # sparse; after one decode step the next token lands at offset B-1
    h.prefill(1, S, gen=gen)
    h.decode_step([1], gen=gen)  # one normal step so lookahead tables are non-trivial
    committed = h.pool.seq_lens[1]
    assert committed % B == B - 1  # draft 0 fills the block, draft 1 starts a new one

    T = 3
    k = torch.randn(L, T, H, D, generator=gen)
    v = torch.randn(L, T, H, D, generator=gen)
    k[:, 2] = 100.0  # rejected draft: would dominate k_max if it ever leaked into Quest summaries
    v[:, 2] = 100.0
    q = torch.randn(L, T, HQ, D, generator=gen)
    before = h.state()

    fb = SimpleNamespace(forward_mode=Mode("verify"), batch_size=1, req_pool_indices=torch.tensor([1]))
    h.backend.init_forward_metadata(fb)
    outs = [h.backend.forward_extend(q[l], k[l], v[l], layer_obj(l), fb) for l in range(L)]
    assert_state_equal(h.state(), before)  # pages, host tier, k_min/k_max, tables, seq_lens untouched

    # Parity with OasisKV's extra-causal verification: token 0 appended natively, drafts 1.. as extras.
    pos0 = committed
    assert pos0 % B != 0
    for l in range(L):
        h.ref.append_token_layer(l, k[l, 0], v[l, 0], req_idx=1)
        ref = sparse_working_set_attention(q[l], h.ref, l, extra_k=k[l, 1:].transpose(0, 1), extra_v=v[l, 1:].transpose(0, 1),
                                           extra_causal=True, req_idx=1)
        torch.testing.assert_close(outs[l], ref.reshape(T, HQ * D), atol=1e-5, rtol=1e-5)

    # Accept 2 of 3 (second accepted token starts a new block -> rotation inside commit).
    h.coord.commit_spec_accept_tokens([1], [2])
    assert h.pool.seq_lens[1] == committed + 2
    assert float(h.pool.k_max.abs().max()) < 50.0 and float(h.pool.k_min.abs().max()) < 50.0
    assert float(max(b.abs().max() for b in h.pool.k_buffer)) < 50.0
    # Quest summaries of the touched blocks equal min/max over committed tokens only.
    full_k = [torch.cat([h.truth_k[1][l], k[l, :2]]) for l in range(L)]
    n = committed + 2
    for l in range(L):
        for blk in ((committed - 1) // B, (n - 1) // B):
            toks = full_k[l][blk * B : min(n, (blk + 1) * B)]  # (t, H, D)
            hs = slice(1 * H, 2 * H)
            torch.testing.assert_close(h.pool.k_min[l, hs, blk], toks.amin(0), atol=0, rtol=0)
            torch.testing.assert_close(h.pool.k_max[l, hs, blk], toks.amax(0), atol=0, rtol=0)
    h.pool.verify_invariants()

    # Decoding continues from the committed length with parity against the reference
    # (commit_spec_accept_tokens refreshed lookahead from the last accepted query q[l, 1]).
    for l in range(L):
        h.ref.append_token_layer(l, k[l, 1], v[l, 1], req_idx=1)
        h.ref_coord.submit_lookahead(l, q[l, 1], step=h.coord.step, req_idx=1)
    h.truth_k[1] = full_k
    h.truth_v[1] = [torch.cat([h.truth_v[1][l], v[l, :2]]) for l in range(L)]
    outs, ref = h.decode_step([1], gen=gen)
    for l in range(L):
        torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)


def test_target_verify_capture_warmup_never_touches_live_rows():
    """Spec-decode graph capture feeds req_pool_indices=0; that must map to the dummy row."""
    h = Harness(reference=False)
    gen = torch.Generator().manual_seed(7)
    h.prefill(0, 45, gen=gen)
    h.decode_step([0], gen=gen)
    before = h.state()
    spec_before = h.coord.spec_k[:, 0].clone()
    bs, T = 3, 3
    fb = SimpleNamespace(forward_mode=Mode("verify"), batch_size=bs, req_pool_indices=torch.zeros(bs, dtype=torch.int64))
    h.backend.init_forward_metadata_out_graph(fb, in_capture=True)
    h.backend.init_forward_metadata_in_graph(fb)
    for l in range(L):
        out = h.backend.forward_extend(torch.randn(bs * T, HQ * D, generator=gen), torch.randn(bs * T, H * D, generator=gen),
                                       torch.randn(bs * T, H * D, generator=gen), layer_obj(l), fb)
        assert torch.isfinite(out).all()
    h.backend.on_after_cuda_graph_warmup()
    assert_state_equal(h.state(), before)
    assert torch.equal(h.coord.spec_k[:, 0], spec_before)


def test_occupied_pages_host_matches_device_slot_valid_across_transitions():
    """Host-tracked FlashInfer page lists must match on-device slot occupancy through all regimes."""
    h = Harness(reference=False)
    gen = torch.Generator().manual_seed(11)
    h.prefill(0, 10, gen=gen)   # dense (3 blocks < W=8)
    h.prefill(1, 29, gen=gen)   # near boundary (8 blocks == W=8)
    h.prefill(2, 80, gen=gen)   # sparse (20 blocks > W=8)

    def check(row: int) -> None:
        g2c0 = h.pool.gpu_to_cpu[0, row * H].tolist()
        expected = [h.pool._block_table_host[row][s] for s, b in enumerate(g2c0) if b >= 0]
        got = h.pool.occupied_pages_host(row)
        assert got == expected, f"row {row}: host={got} vs device={expected}"
        if expected:
            assert got[-1] == h.pool._block_table_host[row][h.pool.tail_slot] or h.pool.num_blocks(row) <= h.cfg.sink_blocks

    for r in (0, 1, 2):
        check(r)
    for _ in range(2 * B + 2):
        h.decode_step([0, 1, 2], gen=gen)
        for r in (0, 1, 2):
            check(r)


def test_forward_extend_batched_direct_kv_matches_staged_and_dense_causal():
    """Multi-request p==0 extend uses contiguous k/v directly and matches staged reads + dense causal."""
    h = Harness(reference=False)
    gen = torch.Generator().manual_seed(12)
    s0, s1 = 13, 19
    locs = h.alloc.alloc_extend(
        torch.tensor([0, 0]), torch.tensor([0, 0]),
        torch.tensor([s0, s1]), torch.tensor([s0, s1]),
        torch.tensor([-1, -1]), s0 + s1,
    )
    assert locs is not None
    h.req_to_token[0, :s0] = locs[:s0]
    h.req_to_token[1, :s1] = locs[s0:]
    q = torch.randn(s0 + s1, HQ, D, generator=gen)
    k = torch.randn(s0 + s1, H, D, generator=gen)
    v = torch.randn(s0 + s1, H, D, generator=gen)
    fb = SimpleNamespace(
        forward_mode=Mode("extend"), batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        extend_prefix_lens_cpu=[0, 0], extend_seq_lens_cpu=[s0, s1],
        out_cache_loc=locs,
    )
    out_direct = h.backend.forward_extend(q, k, v, layer_obj(0), fb, save_kv_cache=True)
    out_staged = h.backend.forward_extend(q, k, v, layer_obj(0), fb, save_kv_cache=False)
    ref0 = dense_causal(q[:s0], k[:s0], v[:s0])
    ref1 = dense_causal(q[s0:], k[s0:], v[s0:])
    torch.testing.assert_close(out_direct, out_staged, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_direct[:s0], ref0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_direct[s0:], ref1, atol=1e-5, rtol=1e-5)


def test_available_size_idle_logical_vs_active_physical_backpressure():
    """Idle allocator reports full logical size_full; active allocator caps by free physical staging pages."""
    h = Harness(num_pages=20, reference=False)
    assert h.alloc.size_full == h.alloc.size
    assert h.alloc.available_size() == h.alloc.size_full
    # Allocate 12 staging pages (48 tokens): active available_size must reflect 8 free physical pages (32 tokens).
    locs = h.alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([48]), torch.tensor([48]), torch.tensor([-1]), 48
    )
    assert locs is not None
    assert h.alloc.available_size() == (20 - 12) * B
    h.alloc.free(locs)
    assert h.alloc.available_size() == h.alloc.size_full


def test_hybrid_linear_kv_pool_wrapper_noncontiguous_layer_ids():
    """HybridLinearKVPool wrapping OasisMHATokenToKVPool maps non-contiguous global layer IDs cleanly."""
    from integrations.sglang.oasiskv_backend import OasisKVAttnBackend
    from integrations.sglang.oasiskv_coordinator import OasisKVCoordinator
    from integrations.sglang.oasiskv_memory_pool import OasisMHATokenToKVPool, OasisTokenToKVPoolAllocator
    from oasiskv.config import OasisConfig

    full_layer_ids = [3, 7]  # mirrors Qwen3.8-27B (every 4th layer is full_attention)
    cfg = OasisConfig(
        num_layers=len(full_layer_ids), num_q_heads=HQ, num_kv_heads=H, head_dim=D,
        block_size=B, max_seq_len=MAX_CTX, resident_tokens=8 * B,
        sink_blocks=2, local_blocks=2, transfer_cap_c=2,
        kv_dtype=torch.float32, batch_size=ROWS,
    )
    inner = OasisMHATokenToKVPool(cfg, num_pages=64, device="cpu", start_layer=0)

    class _MockHybridLinearKVPool:
        def __init__(self, full_kv_pool, full_ids):
            self.full_kv_pool = full_kv_pool
            self.full_attention_layer_id_mapping = {gid: idx for idx, gid in enumerate(full_ids)}

        def register_mapping(self, mapping):
            self.full_kv_pool.register_mapping(mapping)

    wrapper = _MockHybridLinearKVPool(inner, full_layer_ids)
    alloc = OasisTokenToKVPoolAllocator(inner.logical_size, kvcache=wrapper)
    assert alloc.get_kvcache() is wrapper
    assert alloc._oasis_pool is inner

    req_to_token = torch.zeros((ROWS, MAX_CTX), dtype=torch.int32)
    coord = OasisKVCoordinator(inner, alloc, req_to_token, max_bs=ROWS)
    runner = SimpleNamespace(
        token_to_kv_pool=wrapper,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        oasiskv_coordinator=coord,
    )
    backend = OasisKVAttnBackend(runner)
    assert backend.token_to_kv_pool is wrapper
    assert backend.pool is inner
    assert backend.needs_cpu_seq_lens is True
    assert backend.use_captured_forward_metadata_for_breakable_cuda_graph is False

    # Prefill with non-contiguous global layer IDs (3, 7) and KVWriteLoc wrapper on set_kv_buffer
    gen = torch.Generator().manual_seed(99)
    seq_len = 40
    locs = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([seq_len]), torch.tensor([seq_len]),
        torch.tensor([-1]), seq_len,
    )
    assert locs is not None
    req_to_token[0, :seq_len] = locs
    # Direct KVWriteLoc unwrap check on set_kv_buffer
    wrapped_loc = SimpleNamespace(loc=locs)
    inner.set_kv_buffer(
        layer_obj(full_layer_ids[0]), wrapped_loc,
        torch.zeros(seq_len, H, D), torch.zeros(seq_len, H, D),
        layer_id_override=0,
    )

    fb = SimpleNamespace(
        forward_mode=Mode("extend"), batch_size=1,
        req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[seq_len],
        out_cache_loc=locs,
    )
    # Prefill with distinct per-layer K/V on non-contiguous global layer IDs (3, 7)
    ref_pool = TieredKVPool(cfg, device="cpu")
    ref_coord = AsyncPrefetchCoordinator(ref_pool)
    prefill_q: list[torch.Tensor] = []
    for idx, gid in enumerate(full_layer_ids):
        q = torch.randn(seq_len, HQ, D, generator=gen)
        # Scale layer 1 distinctly so mapping both global IDs to the same local slot fails loudly.
        scale = 1.0 if idx == 0 else -2.5
        k = torch.randn(seq_len, H, D, generator=gen) * scale
        v = torch.randn(seq_len, H, D, generator=gen) * scale
        out = backend.forward_extend(q, k, v, layer_obj(gid), fb, save_kv_cache=True)
        torch.testing.assert_close(out, dense_causal(q, k, v), atol=1e-5, rtol=1e-5)
        ref_pool.prefill_layer(idx, k.transpose(0, 1), v.transpose(0, 1), req_idx=0)
        prefill_q.append(q[-1])

    # Confirm the two non-contiguous global layer IDs wrote into distinct compact physical buffers.
    assert not torch.allclose(inner.k_buffer[0], inner.k_buffer[1])
    assert not torch.allclose(inner.v_buffer[0], inner.v_buffer[1])

    req = SimpleNamespace(req_pool_idx=0, extend_end=seq_len)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()
    for idx in range(len(full_layer_ids)):
        ref_coord.submit_lookahead(idx, prefill_q[idx], step=0, req_idx=0)
        ref_coord.wait_layer_ready(idx)

    # Decode step on global layer IDs (3, 7) must match per-layer TieredKVPool reference exactly.
    dec_loc = alloc.alloc_decode(torch.tensor([seq_len + 1]), torch.tensor([seq_len + 1]), locs[-1:])
    assert dec_loc is not None
    req_to_token[0, seq_len] = dec_loc[0]
    fb_dec = SimpleNamespace(
        forward_mode=Mode("decode"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([0]), req_pool_indices_cpu=torch.tensor([0]),
        seq_lens_cpu=torch.tensor([seq_len + 1]),
    )
    backend.init_forward_metadata(fb_dec)
    outs_dec = []
    for idx, gid in enumerate(full_layer_ids):
        q = torch.randn(1, HQ, D, generator=gen)
        k = torch.randn(1, H, D, generator=gen) * (1.0 if idx == 0 else -2.5)
        v = torch.randn(1, H, D, generator=gen) * (1.0 if idx == 0 else -2.5)
        out = backend.forward_decode(q, k, v, layer_obj(gid), fb_dec, save_kv_cache=True)
        ref_pool.append_token_layer(idx, k[0], v[0], req_idx=0)
        ref_out = sparse_working_set_attention(q[0], ref_pool, idx, req_idx=0).reshape(1, HQ * D)
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
        outs_dec.append(out)
    assert not torch.allclose(outs_dec[0], outs_dec[1])
    inner.verify_invariants([0])
    coord.release_request(req)
    alloc.free(req_to_token[0, : seq_len + 1])
    assert alloc.available_size() == alloc.size_full


@pytest.mark.parametrize("quest_alpha", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("gqa_reduce", ["max", "mean"])
def test_coordinator_fused_scorer_dispatch_matches_reference(quest_alpha, gqa_reduce):
    """Coordinator dispatches to `_uva_ext.quest_score_indexed` without row-copying and matches reference."""
    from oasiskv.selector import quest_score_blocks

    class _MockFusedScorerExt:
        def __init__(self) -> None:
            self.calls = 0

        def quest_score_indexed(
            self, q, k_min_layer, k_max_layer, rows, positions, active, scores_out, *,
            block_size, resident_blocks, sink_blocks, local_blocks, quest_alpha=1.0, gqa_reduce="max",
            k_min_scale_layer=None, k_max_scale_layer=None,
        ) -> None:
            self.calls += 1
            bs, h_q, d = q.shape
            h_kv = scores_out.size(0) // bs
            m = k_min_layer.size(1)
            r1 = k_min_layer.size(0) // h_kv
            kmn = k_min_layer.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
            kmx = k_max_layer.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
            raw = quest_score_blocks(
                q.reshape(1, bs * h_q, d), kmn, kmx, num_valid_blocks=m,
                gqa_reduce=gqa_reduce, quest_alpha=quest_alpha,
            )
            n = torch.where(positions >= 0, (positions + block_size) // block_size, torch.zeros_like(positions))
            b = torch.arange(m, device=q.device).unsqueeze(0)
            elig = (
                active.unsqueeze(1)
                & (n > resident_blocks).unsqueeze(1)
                & (b >= sink_blocks)
                & (b < (n - local_blocks).unsqueeze(1))
            ).repeat_interleave(h_kv, dim=0)
            scores_out.copy_(torch.where(elig, raw, float("-inf")))

        # Stub paged-HND hooks so CPU test exercises only the scorer dispatch cleanly
        def append_decode_paged_hnd(self, k_buf, v_buf, k_min, k_max, block_table, k_new, v_new, rows, positions, sink, tail):
            bs, h_kv, d = k_new.shape
            b = k_buf.size(2)
            for i in range(bs):
                r = int(rows[i])
                p = int(positions[i])
                if r == block_table.size(0) - 1 and any(int(rows[j]) == r for j in range(i)):
                    continue
                blk, off = p // b, p % b
                slot = blk if blk < sink else tail
                page = int(block_table[r, slot])
                k_buf[page, :, off] = k_new[i]
                v_buf[page, :, off] = v_new[i]
                hs = slice(r * h_kv, (r + 1) * h_kv)
                if off == 0:
                    k_min[hs, blk] = k_new[i]
                    k_max[hs, blk] = k_new[i]
                else:
                    k_min[hs, blk] = torch.minimum(k_min[hs, blk], k_new[i])
                    k_max[hs, blk] = torch.maximum(k_max[hs, blk], k_new[i])

    # Run reference vs mock-fused coordinator on identical mixed dense/sparse/padded batch.
    gen_ref = torch.Generator().manual_seed(41)
    gen_fus = torch.Generator().manual_seed(41)
    h_ref = Harness(reference=False, quest_alpha=quest_alpha, gqa_reduce=gqa_reduce)
    h_fus = Harness(reference=False, quest_alpha=quest_alpha, gqa_reduce=gqa_reduce)
    mock_ext = _MockFusedScorerExt()
    h_fus.pool._uva_ext = mock_ext
    from integrations.sglang.oasiskv_coordinator import batched_delta_select

    def _mock_fused_select_gather(
        top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all,
        src_buf, dst_buf, val_buf, block_table, dev_ck, dev_cv, k_buf, v_buf, sink, lstart, step_buf,
    ):
        bs = rows.numel()
        r1 = block_table.size(0)
        h_kv = g2c_all.size(0) // r1
        w = g2c_all.size(1)
        m = c2g_all.size(1)
        # Reconstruct sparse scores matrix only for top_b entries to mirror exact top-k delta select
        sc = torch.full((bs * h_kv, m), float("-inf"), dtype=torch.float32)
        sc.scatter_(1, top_b, top_v)
        g2c = g2c_all.view(r1, h_kv, w)[rows].reshape(bs * h_kv, w)
        c2g = c2g_all.view(r1, h_kv, m)[rows].reshape(bs * h_kv, m)
        lrs = lrs_all.view(r1, h_kv, w)[rows].reshape(bs * h_kv, w)
        src, dst, admit = batched_delta_select(sc, g2c, c2g, lrs, step_buf, sink, lstart, src_buf.size(1))
        g2c_all.view(r1, h_kv, w)[rows] = g2c.view(bs, h_kv, w)
        c2g_all.view(r1, h_kv, m)[rows] = c2g.view(bs, h_kv, m)
        lrs_all.view(r1, h_kv, w)[rows] = lrs.view(bs, h_kv, w)
        layer_idx = [i for i, kb in enumerate(h_fus.pool.k_buffer) if kb is k_buf][0]
        h_fus.pool.gather_blocks_to_slots(layer_idx, rows, src.view(bs, h_kv, -1), dst.view(bs, h_kv, -1), admit.view(bs, h_kv, -1))

    mock_ext.fused_select_and_gather_paged_hnd_raw_dev = _mock_fused_select_gather
    h_fus.pool._host_k_dev_ptrs = [0] * L
    h_fus.pool._host_v_dev_ptrs = [0] * L

    for h, g in ((h_ref, gen_ref), (h_fus, gen_fus)):
        h.prefill(0, 14, gen=g)  # dense
        h.prefill(2, 90, gen=g)  # sparse
        h.prefill(3, 29, gen=g)  # crosses dense -> sparse

    for _ in range(2 * B + 2):
        o_ref, _ = h_ref.decode_step([0, 2, 3], gen=gen_ref, padded_bs=5)
        o_fus, _ = h_fus.decode_step([0, 2, 3], gen=gen_fus, padded_bs=5)
        for l in range(L):
            torch.testing.assert_close(o_fus[l], o_ref[l], atol=1e-6, rtol=1e-6)
    assert mock_ext.calls == (2 * B + 2) * L
    assert_state_equal(h_fus.state(), h_ref.state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused Quest scorer kernel test")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("quest_alpha", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("gqa_reduce", ["max", "mean"])
def test_cuda_quest_score_indexed_float_parity(dtype, quest_alpha, gqa_reduce):
    """Fused CUDA row-indexed Quest scorer matches `quest_score_blocks` + eligibility across shapes/edges."""
    from oasiskv.selector import quest_score_blocks
    from oasiskv.uva_gather import get_uva_extension

    ext = get_uva_extension()
    dev = torch.device("cuda")
    torch.manual_seed(123)

    # Test Qwen3.8-27B (D=256, G=6), Qwen3.6-35B (D=256, G=8), multi-chunk G=16 (D=256), odd D=19, non-mult-32 M=37
    configs = [
        (4, 24, 4, 65, 256),
        (3, 16, 2, 37, 256),
        (2, 32, 2, 41, 256),  # G=16 -> exercises multi-chunk G loop!
        (3, 6, 2, 37, 19),    # odd unaligned D -> scalar path
        (2, 8, 2, 40, 128),   # D=128 -> uint2/float4 path
    ]
    for bs, h_q, h_kv, m, d in configs:
        r1 = bs + 3
        block_size, resident_blocks, sink_blocks, local_blocks = 16, 8, 2, 2
        q = torch.randn((bs, h_q, d), dtype=dtype, device=dev)
        k_blks = torch.randn((r1 * h_kv, m, 4, d), dtype=dtype, device=dev)
        k_min = k_blks.amin(dim=2).contiguous()
        k_max = k_blks.amax(dim=2).contiguous()
        # Mix active sparse, active dense, inactive padded (repeated dummy row), and pos=-1
        rows_list = [(i * 2) % (r1 - 1) for i in range(bs)]
        if bs >= 2:
            rows_list[-1] = r1 - 1
        rows = torch.tensor(rows_list, dtype=torch.int64, device=dev)
        pos_list = [m * block_size - 5 if i % 2 == 0 else resident_blocks * block_size - 1 for i in range(bs)]
        if bs >= 3:
            pos_list[1] = (resident_blocks + 3) * block_size + 2  # partial eligible range inside M
        if bs >= 4:
            pos_list[-1] = -1
        positions = torch.tensor(pos_list, dtype=torch.int64, device=dev)
        active = torch.tensor([i < bs - 1 or bs == 1 for i in range(bs)], dtype=torch.bool, device=dev)

        scores_got = torch.full((bs * h_kv, m), 12345.0, dtype=torch.float32, device=dev)
        ext.quest_score_indexed(
            q, k_min, k_max, rows, positions, active, scores_got,
            block_size=block_size, resident_blocks=resident_blocks,
            sink_blocks=sink_blocks, local_blocks=local_blocks,
            quest_alpha=quest_alpha, gqa_reduce=gqa_reduce,
        )

        # Reference
        kmn_sel = k_min.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
        kmx_sel = k_max.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
        raw_ref = quest_score_blocks(
            q.reshape(1, bs * h_q, d), kmn_sel, kmx_sel, num_valid_blocks=m,
            gqa_reduce=gqa_reduce, quest_alpha=quest_alpha,
        )
        n = torch.where(positions >= 0, (positions + block_size) // block_size, torch.zeros_like(positions))
        b = torch.arange(m, device=dev).unsqueeze(0)
        elig = (
            active.unsqueeze(1)
            & (n > resident_blocks).unsqueeze(1)
            & (b >= sink_blocks)
            & (b < (n - local_blocks).unsqueeze(1))
        ).repeat_interleave(h_kv, dim=0)
        scores_ref = torch.where(elig, raw_ref, float("-inf"))

        assert torch.equal(torch.isinf(scores_got), torch.isinf(scores_ref))
        fin = torch.isfinite(scores_ref)
        if fin.any():
            if dtype == torch.bfloat16 and quest_alpha == 1.0:
                # Reference runs BF16 BMM at alpha=1.0 while the fused kernel accumulates in FP32.
                torch.testing.assert_close(scores_got[fin], scores_ref[fin], atol=0.35, rtol=0.02)
            elif dtype == torch.float16 and quest_alpha == 1.0:
                # Reference runs FP16 BMM at alpha=1.0 while the fused kernel accumulates in FP32.
                torch.testing.assert_close(scores_got[fin], scores_ref[fin], atol=0.05, rtol=2e-3)
            else:
                tol = 1e-3 if dtype == torch.bfloat16 else 2e-4
                torch.testing.assert_close(scores_got[fin], scores_ref[fin], atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for INT8 Quest scorer kernel test")
def test_cuda_quest_score_indexed_int8_and_overflow_guards():
    """INT8 fused Quest scorer matches reference and resists FP16 cancel & huge-q/tiny-scale overflow."""
    from oasiskv.selector import quest_score_blocks
    from oasiskv.uva_gather import get_uva_extension

    ext = get_uva_extension()
    dev = torch.device("cuda")
    torch.manual_seed(77)

    # 1. INT8 parity across D=256 (uint2), D=12 (char4), D=19 (scalar)
    for d, h_q, h_kv in ((256, 24, 4), (12, 6, 2), (19, 4, 2)):
        bs, r1, m = 3, 5, 45
        q = torch.randn((bs, h_q, d), dtype=torch.bfloat16, device=dev)
        k_min_i8 = torch.randint(-127, 128, (r1 * h_kv, m, d), dtype=torch.int8, device=dev)
        k_max_i8 = torch.randint(-127, 128, (r1 * h_kv, m, d), dtype=torch.int8, device=dev)
        s_min = (torch.rand((r1 * h_kv, m, 1), dtype=torch.float32, device=dev) + 0.01) * 0.05
        s_max = (torch.rand((r1 * h_kv, m, 1), dtype=torch.float32, device=dev) + 0.01) * 0.05
        rows = torch.tensor([2, 0, 4], dtype=torch.int64, device=dev)
        positions = torch.tensor([m * 16 - 1, 16 * 20, 16 * 5], dtype=torch.int64, device=dev)
        active = torch.tensor([True, True, False], dtype=torch.bool, device=dev)
        got = torch.empty((bs * h_kv, m), dtype=torch.float32, device=dev)
        ext.quest_score_indexed(
            q, k_min_i8, k_max_i8, rows, positions, active, got,
            block_size=16, resident_blocks=8, sink_blocks=2, local_blocks=2,
            quest_alpha=0.25, gqa_reduce="max",
            k_min_scale_layer=s_min, k_max_scale_layer=s_max,
        )
        kmn_sel = k_min_i8.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
        kmx_sel = k_max_i8.view(r1, h_kv, m, d)[rows].reshape(bs * h_kv, m, d)
        smn_sel = s_min.view(r1, h_kv, m, 1)[rows].reshape(bs * h_kv, m, 1)
        smx_sel = s_max.view(r1, h_kv, m, 1)[rows].reshape(bs * h_kv, m, 1)
        raw_ref = quest_score_blocks(
            q.reshape(1, bs * h_q, d), kmn_sel, kmx_sel, num_valid_blocks=m,
            k_min_scale=smn_sel, k_max_scale=smx_sel, quest_alpha=0.25, gqa_reduce="max",
        )
        n = (positions + 16) // 16
        b = torch.arange(m, device=dev).unsqueeze(0)
        elig = (active.unsqueeze(1) & (n > 8).unsqueeze(1) & (b >= 2) & (b < (n - 2).unsqueeze(1))).repeat_interleave(h_kv, dim=0)
        ref = torch.where(elig, raw_ref, float("-inf"))
        assert torch.equal(torch.isinf(got), torch.isinf(ref))
        fin = torch.isfinite(ref)
        torch.testing.assert_close(got[fin], ref[fin], atol=1e-4, rtol=1e-4)

    # 2. Overflow guard: huge BF16 q with tiny INT8 scale stays finite
    q_huge = torch.full((1, 2, 16), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16, device=dev)
    ki8 = torch.full((1, 16, 16), 127, dtype=torch.int8, device=dev)
    sc = torch.full((1, 16, 1), 0.001 / 127.0, dtype=torch.float32, device=dev)
    out_h = torch.empty((1, 16), dtype=torch.float32, device=dev)
    ext.quest_score_indexed(
        q_huge, ki8, ki8,
        torch.tensor([0], dtype=torch.int64, device=dev),
        torch.tensor([16 * 16 - 1], dtype=torch.int64, device=dev),
        torch.tensor([True], dtype=torch.bool, device=dev),
        out_h,
        block_size=16, resident_blocks=8, sink_blocks=2, local_blocks=2,
        quest_alpha=0.25, gqa_reduce="max", k_min_scale_layer=sc, k_max_scale_layer=sc,
    )
    assert torch.isfinite(out_h[:, 2:14]).all()

    # 3. CUDA Graph capture + replay safety
    g_q = torch.randn((2, 24, 256), dtype=torch.bfloat16, device=dev)
    g_kmin = torch.randn((4 * 4, 64, 256), dtype=torch.bfloat16, device=dev)
    g_kmax = g_kmin + 0.5
    g_rows = torch.tensor([1, 2], dtype=torch.int64, device=dev)
    g_pos = torch.tensor([64 * 16 - 1, 20 * 16], dtype=torch.int64, device=dev)
    g_act = torch.tensor([True, True], dtype=torch.bool, device=dev)
    g_out = torch.empty((2 * 4, 64), dtype=torch.float32, device=dev)
    g_ref = torch.empty_like(g_out)
    ext.quest_score_indexed(
        g_q, g_kmin, g_kmax, g_rows, g_pos, g_act, g_ref,
        block_size=16, resident_blocks=8, sink_blocks=2, local_blocks=2, quest_alpha=0.25,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ext.quest_score_indexed(
            g_q, g_kmin, g_kmax, g_rows, g_pos, g_act, g_out,
            block_size=16, resident_blocks=8, sink_blocks=2, local_blocks=2, quest_alpha=0.25,
        )
    g_out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_out, g_ref, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("quest_alpha", [0.25, 1.0])
def test_sglang_int8_index_quant_parity_and_warmup_invariance(pcie_quant, quest_alpha):
    """Graph-safe `index_quant='int8'` in SGLang matches native TieredKVPool and preserves warmup invariance."""
    from integrations.sglang.oasiskv_memory_pool import build_oasiskv_pool

    # Verify build_oasiskv_pool accepts index_quant
    built = build_oasiskv_pool(
        max_total_num_tokens=64 * B, page_size=B, kv_dtype=torch.bfloat16,
        num_q_heads=HQ, num_kv_heads=H, head_dim=D, num_layers=L, start_layer=0,
        max_context_len=MAX_CTX, num_rows=ROWS, device="cpu",
        config_json='{"resident_tokens": 32, "sink_blocks": 1, "local_blocks": 3, "index_quant": "int8", "quest_alpha": 0.25}',
    )
    assert built.k_min.dtype == torch.int8 and built.k_min_scale is not None

    gen = torch.Generator().manual_seed(303)
    h = Harness(pcie_quant=pcie_quant, index_quant="int8", quest_alpha=quest_alpha)
    h.prefill(0, 14, gen=gen)   # dense
    h.prefill(2, 90, gen=gen)   # sparse
    h.prefill(3, 29, gen=gen)   # crosses dense -> sparse
    rows = [0, 2, 3]
    for step in range(3 * B + 2):
        outs, ref = h.decode_step(rows, gen=gen, padded_bs=5)
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5, msg=f"step {step} layer {l}")
        for row in rows:
            hs = slice(row * H, (row + 1) * H)
            assert torch.equal(h.pool.gpu_to_cpu[:, hs], h.ref.gpu_to_cpu[:, hs]), f"g2c drift row {row} step {step}"
            assert torch.equal(h.pool.cpu_to_gpu[:, hs], h.ref.cpu_to_gpu[:, hs]), f"c2g drift row {row} step {step}"
    h.pool.verify_invariants()

    # Warmup snapshot/restore must preserve k_min_scale/k_max_scale/_tail_k_min/_tail_k_max too.
    before = h.state()
    bs = 4
    fb = SimpleNamespace(
        forward_mode=Mode("decode"), batch_size=bs, real_batch_size=bs,
        req_pool_indices=torch.zeros(bs, dtype=torch.int64), seq_lens_cpu=torch.ones(bs, dtype=torch.int64),
    )
    h.backend.init_forward_metadata_out_graph(fb, in_capture=True)
    h.backend.init_forward_metadata_in_graph(fb)
    for l in range(L):
        h.backend.forward_decode(torch.randn(bs, HQ * D), torch.randn(bs, H * D), torch.randn(bs, H * D), layer_obj(l), fb)
    h.backend.on_after_cuda_graph_warmup()
    assert_state_equal(h.state(), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for batched boundary kernel test")
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
@pytest.mark.parametrize("index_quant", ["none", "int8"])
def test_cuda_batched_boundary_flush_rotate_and_int8_index_parity(pcie_quant, index_quant):
    """Fused 1-launch CUDA `begin_new_blocks` + `append_decode_paged_hnd_tail_f32` matches CPU reference.

    Exercises mixed dense->sparse crossing, non-page-aligned prefill (S % B != 0), sparse crossing,
    and exact bit-identical INT8 Quest index sealing (`floor(x/scale)` / `ceil(x/scale)`).
    """
    dev = torch.device("cuda")
    cfg = make_cfg(pcie_quant=pcie_quant, index_quant=index_quant, kv_dtype=torch.bfloat16, quest_alpha=0.25)
    pool_gpu = OasisMHATokenToKVPool(cfg, num_pages=120, device=dev)
    pool_cpu = OasisMHATokenToKVPool(cfg, num_pages=120, device="cpu")

    W = cfg.resident_blocks
    for r in (0, 1, 2):
        pages = list(range(1 + r * W, 1 + (r + 1) * W))
        pool_gpu.bind_request(r, pages)
        pool_cpu.bind_request(r, pages)

    gen = torch.Generator().manual_seed(777)
    # Row 0: sparse at exact block boundary (14*B)
    # Row 1: dense right before sparse transition (W*B - 1 -> crosses dense->sparse mid-loop!)
    # Row 2: sparse non-aligned (13*B + 2)
    init_lens = {0: 14 * B, 1: W * B - 1, 2: 13 * B + 2}
    for r, S in init_lens.items():
        k = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16)
        v = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16)
        for l in range(L):
            pool_cpu.commit_prefill_layer(l, r, k[l], v[l])
            pool_gpu.commit_prefill_layer(l, r, k[l].to(dev), v[l].to(dev))
        pool_cpu.seq_lens[r] = S
        pool_gpu.seq_lens[r] = S
    if pcie_quant == "int8":
        # Align prefill host tier (eliminates ATen CPU-vs-CUDA `absmax / 127.0` 1-ULP tie in prefill)
        # while verifying every fused CUDA spec-commit, all-layers INT8 flush, and UVA gather bit-identically.
        pool_gpu.host_k.copy_(pool_cpu.host_k)
        pool_gpu.host_v.copy_(pool_cpu.host_v)
        pool_gpu.host_k_scale.copy_(pool_cpu.host_k_scale)
        pool_gpu.host_v_scale.copy_(pool_cpu.host_v_scale)

    rows = [0, 1, 2]
    rows_t_cpu = torch.tensor(rows, dtype=torch.int64)
    rows_t_gpu = rows_t_cpu.to(dev)
    for _ in range(3 * B + 1):
        ps = [pool_cpu.seq_lens[r] for r in rows]
        crossing = [(r, p // B) for r, p in zip(rows, ps) if p % B == 0]
        if crossing:
            pool_cpu.begin_new_blocks(crossing)
            pool_gpu.begin_new_blocks(crossing)
        pos_cpu = torch.tensor(ps, dtype=torch.int64)
        pos_gpu = pos_cpu.to(dev)
        kn = torch.randn((L, len(rows), H, D), generator=gen).to(torch.bfloat16)
        vn = torch.randn((L, len(rows), H, D), generator=gen).to(torch.bfloat16)
        for l in range(L):
            pool_cpu.append_decode_tokens(l, rows_t_cpu, pos_cpu, kn[l], vn[l])
            pool_gpu.append_decode_tokens(l, rows_t_gpu, pos_gpu, kn[l].to(dev), vn[l].to(dev))
        for r, p in zip(rows, ps):
            pool_cpu.seq_lens[r] = p + 1
            pool_gpu.seq_lens[r] = p + 1

    torch.cuda.synchronize()
    pool_gpu.verify_invariants(rows)
    assert torch.equal(pool_gpu.gpu_to_cpu.cpu(), pool_cpu.gpu_to_cpu)
    assert torch.equal(pool_gpu.cpu_to_gpu.cpu(), pool_cpu.cpu_to_gpu)
    for l in range(L):
        torch.testing.assert_close(pool_gpu.k_buffer[l].cpu(), pool_cpu.k_buffer[l], atol=0, rtol=0)
        torch.testing.assert_close(pool_gpu.v_buffer[l].cpu(), pool_cpu.v_buffer[l], atol=0, rtol=0)
    # Check flushed host blocks match across all rows
    for r in rows:
        n_full = (pool_cpu.seq_lens[r] - 1) // B
        for blk in range(max(0, n_full - 3), n_full):
            if pcie_quant == "int8":
                assert (pool_gpu.host_k[:, r, :, blk].int() - pool_cpu.host_k[:, r, :, blk].int()).abs().max().item() <= 1
                assert (pool_gpu.host_v[:, r, :, blk].int() - pool_cpu.host_v[:, r, :, blk].int()).abs().max().item() <= 1
                torch.testing.assert_close(pool_gpu.host_k_scale[:, r, :, blk], pool_cpu.host_k_scale[:, r, :, blk], atol=1e-5, rtol=1e-5)
            else:
                torch.testing.assert_close(pool_gpu.host_k[:, r, :, blk], pool_cpu.host_k[:, r, :, blk], atol=0, rtol=0)
                torch.testing.assert_close(pool_gpu.host_v[:, r, :, blk], pool_cpu.host_v[:, r, :, blk], atol=0, rtol=0)
    # Check sealed INT8 Quest summaries match CPU reference BIT-EXACTLY (preserves Quest upper bound!)
    if index_quant == "int8":
        for r in rows:
            hs = slice(r * H, (r + 1) * H)
            n_full = (pool_cpu.seq_lens[r] - 1) // B
            for blk in range(max(0, n_full - 3), n_full):
                assert torch.equal(pool_gpu.k_min[:, hs, blk].cpu(), pool_cpu.k_min[:, hs, blk])
                assert torch.equal(pool_gpu.k_max[:, hs, blk].cpu(), pool_cpu.k_max[:, hs, blk])
                torch.testing.assert_close(pool_gpu.k_min_scale[:, hs, blk].cpu(), pool_cpu.k_min_scale[:, hs, blk], atol=0, rtol=0)
                torch.testing.assert_close(pool_gpu.k_max_scale[:, hs, blk].cpu(), pool_cpu.k_max_scale[:, hs, blk], atol=0, rtol=0)


# ======================================================================================
# Hybrid MTP / linear speculative decoding tests (Track 2)
# ======================================================================================
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_speculative_verify_zero_partial_full_and_heterogeneous_batch(index_quant, pcie_quant):
    """Verify + batched commit matches native TieredKVPool for 0, partial (1/4, 2/4), full (4/4)
    acceptance, heterogeneous multi-row accept_lens, block crossings, and row release/reuse."""
    h = Harness(pcie_quant=pcie_quant, index_quant=index_quant, quest_alpha=0.25, max_draft=4)
    gen = torch.Generator().manual_seed(501)

    # Row 0: sparse, aligned so token 0 starts a new block (will accept 0 of 4 -> untouched)
    # Row 1: dense near sparse transition (W*B - 1 = 31 -> 1st accepted fills block, 2nd crosses dense->sparse!)
    # Row 2: sparse, offset B - 1 (55 -> 1st fills block, 2nd crosses into new block, 4/4 full accept!)
    h.prefill(0, 13 * B, gen=gen)
    h.prefill(1, h.cfg.resident_blocks * B - 1, gen=gen)
    h.prefill(2, 14 * B - 1, gen=gen)
    # One ordinary decode step on row 0 so all rows have active lookahead state
    h.decode_step([0], gen=gen)

    rows = [0, 1, 2]
    T = 4

    def run_verify_and_commit(batch_rows: list[int], accept_lens: list[int], padded_bs: int | None = None) -> None:
        bs = len(batch_rows)
        pb = padded_bs or bs
        pad = pb - bs
        k = torch.randn(L, bs, T, H, D, generator=gen)
        v = torch.randn(L, bs, T, H, D, generator=gen)
        q = torch.randn(L, bs, T, HQ, D, generator=gen)
        # Poison rejected slots with huge values to prove zero leakage into pool or Quest summaries
        for i, n_acc in enumerate(accept_lens):
            if n_acc < T:
                k[:, i, n_acc:] = 250.0
                v[:, i, n_acc:] = 250.0
        before = h.state()
        seq_before = [h.pool.seq_lens[r] for r in batch_rows]
        fb = SimpleNamespace(
            forward_mode=Mode("verify"),
            batch_size=pb,
            real_batch_size=bs,
            req_pool_indices=torch.tensor(batch_rows + [0] * pad),
            req_pool_indices_cpu=torch.tensor(batch_rows + [0] * pad),
            seq_lens_cpu=torch.tensor(seq_before + [1] * pad),
            spec_info=SimpleNamespace(draft_token_num=T),
        )
        h.backend.init_forward_metadata(fb)
        kp = torch.cat([k, torch.zeros(L, pad, T, H, D)], dim=1)
        vp = torch.cat([v, torch.zeros(L, pad, T, H, D)], dim=1)
        qp = torch.cat([q, torch.zeros(L, pad, T, HQ, D)], dim=1)
        outs = [
            h.backend.forward_extend(
                qp[l].reshape(pb * T, HQ * D),
                kp[l].reshape(pb * T, H * D),
                vp[l].reshape(pb * T, H * D),
                layer_obj(l),
                fb,
            ).reshape(pb, T, HQ * D)[:bs]
            for l in range(L)
        ]
        # Verify forward MUST NOT mutate pool state at all
        assert_state_equal(h.state(), before)

        # Reference verify attention: attend over native TieredKVPool's unmodified resident slots + causal drafts 0..T-1
        for i, r in enumerate(batch_rows):
            hs = slice(r * H, (r + 1) * H)
            W_r = h.cfg.resident_blocks
            for l in range(L):
                k_res = h.ref.gpu_k[l, hs].view(H, W_r * B, D)
                v_res = h.ref.gpu_v[l, hs].view(H, W_r * B, D)
                s_len = h.ref.req_layer_seq_len[r][l]
                rem = s_len % B
                last_valid = B if rem == 0 else rem
                slot_valid = (h.ref.gpu_to_cpu[l, r * H] >= 0)  # (W,)
                last_slot = int(torch.where(slot_valid, torch.arange(W_r), torch.full((W_r,), -1)).max().item())
                tok_idx = torch.arange(B).view(1, B)
                res_m = (slot_valid.unsqueeze(1) & ((torch.arange(W_r).unsqueeze(1) != last_slot) | (tok_idx < last_valid))).reshape(-1)
                k_all = torch.cat([k_res, k[l, i].transpose(0, 1)], dim=1).unsqueeze(0)
                v_all = torch.cat([v_res, v[l, i].transpose(0, 1)], dim=1).unsqueeze(0)
                m = torch.cat([res_m.view(1, 1, 1, -1).expand(1, 1, T, -1), torch.ones((1, 1, T, T), dtype=torch.bool).tril()], dim=-1)
                ref_o = F.scaled_dot_product_attention(
                    q[l, i].transpose(0, 1).unsqueeze(0), k_all, v_all, attn_mask=m, scale=1.0 / math.sqrt(D), enable_gqa=(HQ != H)
                ).squeeze(0).transpose(0, 1).reshape(T, HQ * D)
                torch.testing.assert_close(outs[l][i], ref_o, atol=1e-5, rtol=1e-5)

        # Batched commit
        h.coord.commit_spec_accept_tokens(batch_rows, accept_lens)
        # No poisoned values in resident KV or Quest summaries
        assert float(max(b.abs().max() for b in h.pool.k_buffer)) < 100.0
        if index_quant == "none":
            assert float(h.pool.k_max.abs().max()) < 100.0
            assert float(h.pool.k_min.abs().max()) < 100.0

        # Advance native reference identically (append accepted tokens + lookahead from last accepted q)
        for i, (r, n_acc) in enumerate(zip(batch_rows, accept_lens)):
            assert h.pool.seq_lens[r] == seq_before[i] + n_acc
            assert int(h.coord.spec_layer_len[:, r].max().item()) == 0
            assert not bool(h.coord._spec_has_q[:, r].any().item())
            if n_acc > 0:
                for l in range(L):
                    for t in range(n_acc):
                        h.ref.append_token_layer(l, k[l, i, t], v[l, i, t], req_idx=r)
                    h.ref_coord.submit_lookahead(l, q[l, i, n_acc - 1], step=h.coord.step, req_idx=r)
                for l in range(L):
                    h.truth_k[r][l] = torch.cat([h.truth_k[r][l], k[l, i, :n_acc]])
                    h.truth_v[r][l] = torch.cat([h.truth_v[r][l], v[l, i, :n_acc]])
            hs = slice(r * H, (r + 1) * H)
            assert torch.equal(h.pool.gpu_to_cpu[:, hs], h.ref.gpu_to_cpu[:, hs])
            assert torch.equal(h.pool.cpu_to_gpu[:, hs], h.ref.cpu_to_gpu[:, hs])
        h.pool.verify_invariants()

    # Step 1: Heterogeneous batch [0, 2, 4] (0 accepted, partial 2/4 crossing dense->sparse, full 4/4 crossing block!)
    run_verify_and_commit(rows, [0, 2, 4], padded_bs=5)
    assert h.pool.is_sparse(1) and h.pool.is_sparse(2)

    # Step 2: Partial 1/4, 0/4, full 4/4 across another block boundary
    run_verify_and_commit(rows, [1, 0, 4], padded_bs=4)

    # Step 3: Ordinary decode continues with exact parity against native TieredKVPool
    for _ in range(B + 1):
        outs, ref = h.decode_step(rows, gen=gen, padded_bs=5)
        for l in range(L):
            torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)

    # Step 4: Release row 1, reuse it with a fresh request, and run another speculative verify + commit
    h.finish(1)
    assert int(h.coord.spec_layer_len[:, 1].max().item()) == 0
    assert not bool(h.coord._spec_has_q[:, 1].any().item())
    h.ref.req_layer_seq_len[1] = [0] * L
    h.prefill(1, 12 * B + 3, gen=gen)
    run_verify_and_commit([1, 2], [3, 1], padded_bs=4)
    outs, ref = h.decode_step([1, 2], gen=gen)
    for l in range(L):
        torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)
    h.pool.verify_invariants()


def test_speculative_commit_lookahead_uses_last_accepted_query_not_rejected():
    """After commit_spec_accept_tokens, lookahead prefetches from q[n_acc - 1] (NOT rejected drafts, and NOT when n_acc=0)."""
    h = Harness(pcie_quant="none", index_quant="int8", quest_alpha=0.25, max_draft=4, reference=False)
    gen = torch.Generator().manual_seed(606)

    # Sparse prefill: 14 blocks (56 tokens > W=8). Blocks 1..10 are middle blocks; seed fills tail of middle
    # (blocks 7..10 -> sparse slots 1..4), leaving blocks 2, 3, 4, 5, 6 cold on host!
    S = 14 * B
    k_raw = torch.randn(L, S, H, D, generator=gen) * 0.05
    v_raw = torch.randn(L, S, H, D, generator=gen) * 0.05
    q_pref = torch.randn(L, S, HQ, D, generator=gen) * 0.05

    # Two orthogonal needle directions in cold blocks 2 and 5
    dir_acc = torch.zeros(D)
    dir_acc[0] = 1.0
    dir_rej = torch.zeros(D)
    dir_rej[1] = 1.0
    k_raw[:, 2 * B : 3 * B, :, :] = dir_acc * 10.0  # block 2 -> target of accepted query
    k_raw[:, 5 * B : 6 * B, :, :] = dir_rej * 10.0  # block 5 -> target of rejected draft query
    # Ensure prefill priming strongly picks blocks 7..10 (leaving blocks 2 and 5 cold on host)
    k_raw[:, 7 * B : 11 * B, :, 2] = 5.0
    q_pref[:, -1, :, :] = 0.0
    q_pref[:, -1, :, 2] = 1.0

    for row in (0, 1):
        locs = h.alloc.alloc_extend(
            torch.tensor([0]), torch.tensor([0]), torch.tensor([S]), torch.tensor([S]), torch.tensor([-1]), S
        )
        assert locs is not None
        h.req_to_token[row, :S] = locs
        fb = SimpleNamespace(
            forward_mode=Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([row]),
            extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[S], out_cache_loc=locs,
        )
        for l in range(L):
            h.backend.forward_extend(q_pref[l], k_raw[l], v_raw[l], layer_obj(l), fb)
        req = SimpleNamespace(rid=f"r{row}", kv=SimpleNamespace(req_pool_idx=row, kv_allocated_len=S), extend_end=S)
        h.reqs[row] = req
        h.coord.admit_request_into_staging(req)
        h.coord.move_ready_reqs()

    # Confirm blocks 2 and 5 are NOT resident before verify
    for row in (0, 1):
        hs = slice(row * H, (row + 1) * H)
        assert (h.pool.cpu_to_gpu[:, hs, 2] == -1).all()
        assert (h.pool.cpu_to_gpu[:, hs, 5] == -1).all()

    T = 4
    q_ver = torch.zeros(L, 2, T, HQ, D)
    # Row 0 (accept_len=2): token 1 (last accepted!) points at block 2; token 3 (rejected!) points at block 5
    q_ver[:, 0, 1, :, :] = dir_acc * 5.0
    q_ver[:, 0, 3, :, :] = dir_rej * 50.0
    # Row 1 (accept_len=0): token 0 points strongly at block 2 (must NOT trigger lookahead since accept_len=0!)
    q_ver[:, 1, 0, :, :] = dir_acc * 50.0
    k_ver = torch.randn(L, 2, T, H, D, generator=gen) * 0.05
    v_ver = torch.randn(L, 2, T, H, D, generator=gen) * 0.05

    fb_ver = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=2, real_batch_size=2,
        req_pool_indices=torch.tensor([0, 1]), req_pool_indices_cpu=torch.tensor([0, 1]),
        seq_lens_cpu=torch.tensor([S, S]), spec_info=SimpleNamespace(draft_token_num=T),
    )
    h.backend.init_forward_metadata(fb_ver)
    for l in range(L):
        h.backend.forward_extend(
            q_ver[l].reshape(2 * T, HQ * D), k_ver[l].reshape(2 * T, H * D), v_ver[l].reshape(2 * T, H * D),
            layer_obj(l), fb_ver,
        )

    h.coord.commit_spec_accept_tokens([0, 1], [2, 0])

    # Row 0: block 2 MUST be prefetched (from last accepted query q[1]); block 5 MUST remain cold (rejected query q[3])!
    hs0 = slice(0, H)
    assert (h.pool.cpu_to_gpu[:, hs0, 2] >= 0).all(), "last accepted query did not prefetch needle block 2"
    assert (h.pool.cpu_to_gpu[:, hs0, 5] == -1).all(), "rejected draft query leaked into lookahead prefetch"
    # Row 1 (accept_len=0): block 2 MUST remain cold!
    hs1 = slice(H, 2 * H)
    assert (h.pool.cpu_to_gpu[:, hs1, 2] == -1).all(), "accept_len=0 must not trigger lookahead"


@pytest.mark.parametrize("index_quant", ["none", "int8"])
def test_target_verify_zero_sync_stash_and_warmup_restore_invariance(index_quant, monkeypatch):
    """Verify forward / stash_draft_kv performs ZERO .cpu()/.tolist() syncs and warmup restores bit-identically."""
    h = Harness(pcie_quant="int8", index_quant=index_quant, quest_alpha=0.25, max_draft=4, reference=False)
    gen = torch.Generator().manual_seed(707)
    h.prefill(0, 45, gen=gen)
    h.decode_step([0], gen=gen)

    # Also test overlap-mode inline admission directly inside prepare_verify
    S1 = 38
    locs1 = h.alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([S1]), torch.tensor([S1]), torch.tensor([-1]), S1
    )
    assert locs1 is not None
    h.req_to_token[1, :S1] = locs1
    fb_ext = SimpleNamespace(
        forward_mode=Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([1]),
        extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[S1], out_cache_loc=locs1,
    )
    for l in range(L):
        h.backend.forward_extend(
            torch.randn(S1, HQ, D, generator=gen), torch.randn(S1, H, D, generator=gen),
            torch.randn(S1, H, D, generator=gen), layer_obj(l), fb_ext,
        )
    # Row 1 has NOT called admit_request_into_staging yet; prepare_verify must admit it inline!
    assert h.pool.seq_lens[1] == 0
    fb_ov = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([1]), req_pool_indices_cpu=torch.tensor([1]),
        seq_lens_cpu=torch.tensor([S1]), spec_info=SimpleNamespace(draft_token_num=3),
    )
    h.backend.init_forward_metadata(fb_ov)
    assert h.pool.seq_lens[1] == S1
    h.coord.move_ready_reqs()

    # Check update_verify_buffers_to_fill_after_draft is a clean no-op
    assert h.backend.update_verify_buffers_to_fill_after_draft(SimpleNamespace(), cuda_graph_bs=4) is None

    # Snapshot full state including spec scratch before verify CUDA-graph warmup
    before = h.state()
    spec_before = {
        "k": h.coord.spec_k.clone(),
        "v": h.coord.spec_v.clone(),
        "q": h.coord.spec_q.clone(),
        "layer_len": h.coord.spec_layer_len.clone(),
        "has_q": h.coord._spec_has_q.clone(),
        "step": h.coord.step,
        "step_buf": h.coord.step_buf.clone(),
    }

    bs, T = 3, 4
    fb_cap = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=bs, real_batch_size=bs,
        req_pool_indices=torch.zeros(bs, dtype=torch.int64),
        req_pool_indices_cpu=torch.zeros(bs, dtype=torch.int64),
        seq_lens_cpu=torch.ones(bs, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    h.backend.init_forward_metadata_out_graph(fb_cap, in_capture=True)
    h.backend.init_forward_metadata_in_graph(fb_cap)

    # Hard-forbid ANY Tensor.cpu() or Tensor.tolist() sync during _forward_verify / stash_draft_kv!
    q_in = [torch.randn(bs * T, HQ * D, generator=gen) for _ in range(L)]
    k_in = [torch.randn(bs * T, H * D, generator=gen) for _ in range(L)]
    v_in = [torch.randn(bs * T, H * D, generator=gen) for _ in range(L)]

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("forbidden CPU sync inside _forward_verify / stash_draft_kv!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        for _ in range(2):
            for l in range(L):
                out = h.backend.forward_extend(q_in[l], k_in[l], v_in[l], layer_obj(l), fb_cap)
                assert torch.isfinite(out).all()

    # Warmup touched dummy row spec scratch; on_after_cuda_graph_warmup must restore EVERYTHING bit-identically
    assert int(h.coord.spec_layer_len[:, h.pool.dummy_row].max().item()) == T
    h.backend.on_after_cuda_graph_warmup()
    assert_state_equal(h.state(), before)
    assert torch.equal(h.coord.spec_k, spec_before["k"])
    assert torch.equal(h.coord.spec_v, spec_before["v"])
    assert torch.equal(h.coord.spec_q, spec_before["q"])
    assert torch.equal(h.coord.spec_layer_len, spec_before["layer_len"])
    assert torch.equal(h.coord._spec_has_q, spec_before["has_q"])
    assert h.coord.step == spec_before["step"]
    assert torch.equal(h.coord.step_buf, spec_before["step_buf"])


def test_hybrid_mtp_alloc_logical_only_and_draft_addressability():
    """alloc_logical_only reserves logical IDs inside size_full with zero physical pages; hybrid non-contiguous MTP works."""
    full_layer_ids = [3, 7]
    cfg = OasisConfig(
        num_layers=len(full_layer_ids), num_q_heads=HQ, num_kv_heads=H, head_dim=D,
        block_size=B, max_seq_len=MAX_CTX, resident_tokens=8 * B,
        sink_blocks=1, local_blocks=3, transfer_cap_c=2,
        kv_dtype=torch.float32, index_quant="int8", quest_alpha=0.25, batch_size=ROWS,
    )
    inner = OasisMHATokenToKVPool(cfg, num_pages=64, device="cpu", start_layer=0)

    class _MockHybridLinearKVPool:
        def __init__(self, full_kv_pool, full_ids):
            self.full_kv_pool = full_kv_pool
            self.full_attention_layer_id_mapping = {gid: idx for idx, gid in enumerate(full_ids)}

        def register_mapping(self, mapping):
            self.full_kv_pool.register_mapping(mapping)

    wrapper = _MockHybridLinearKVPool(inner, full_layer_ids)
    alloc = OasisTokenToKVPoolAllocator(inner.logical_size, kvcache=wrapper)
    assert alloc.is_oasiskv is True
    assert alloc.size_full == inner.logical_size

    # Draft pool sized to draft_virtual_id_space = alloc.size_full (total_slots = size_full + B)
    draft_total_slots = alloc.size_full + B
    req_to_token = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64)
    coord = OasisKVCoordinator(inner, alloc, req_to_token, max_bs=ROWS, max_draft_tokens=4)
    runner = SimpleNamespace(
        token_to_kv_pool=wrapper,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        oasiskv_coordinator=coord,
    )
    backend = OasisKVAttnBackend(runner)

    # Prefill row 0 (sparse: 40 tokens)
    gen = torch.Generator().manual_seed(808)
    S = 40
    locs = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([S]), torch.tensor([S]), torch.tensor([-1]), S
    )
    assert locs is not None and int(locs.max().item()) < draft_total_slots
    req_to_token[0, :S] = locs
    fb_ext = SimpleNamespace(
        forward_mode=Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([0]),
        extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[S], out_cache_loc=locs,
    )
    for gid in full_layer_ids:
        backend.forward_extend(
            torch.randn(S, HQ, D, generator=gen), torch.randn(S, H, D, generator=gen),
            torch.randn(S, H, D, generator=gen), layer_obj(gid), fb_ext,
        )
    req = SimpleNamespace(req_pool_idx=0, extend_end=S)
    coord.admit_request_into_staging(req)
    coord.move_ready_reqs()

    # Speculative decode reserves 8 extra logical slots (2 pages) via alloc_logical_only -> ZERO physical pages used!
    phys_before = alloc.phys_available_pages()
    log_before = len(alloc.free_logical_pages)
    spec_locs = alloc.alloc_logical_only(
        torch.tensor([S]), torch.tensor([S]), torch.tensor([S + 8]), torch.tensor([S + 8]),
        req_to_token[0, S - 1 : S], 8,
    )
    assert spec_locs is not None and spec_locs.numel() == 8
    assert alloc.phys_available_pages() == phys_before, "alloc_logical_only must not consume physical staging pages"
    assert len(alloc.free_logical_pages) == log_before - 2
    assert int(spec_locs.max().item()) < draft_total_slots, "logical IDs must fit draft_virtual_id_space"
    assert (alloc.logical_to_phys_page[spec_locs // B] == PAD_PAGE).all()
    req_to_token[0, S : S + 8] = spec_locs

    # Run verify + commit on non-contiguous full layer IDs [3, 7]
    T = 4
    fb_ver = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([0]), req_pool_indices_cpu=torch.tensor([0]),
        seq_lens_cpu=torch.tensor([S]), spec_info=SimpleNamespace(draft_token_num=T),
    )
    backend.init_forward_metadata(fb_ver)
    for gid in full_layer_ids:
        out = backend.forward_extend(
            torch.randn(T, HQ * D, generator=gen), torch.randn(T, H * D, generator=gen),
            torch.randn(T, H * D, generator=gen), layer_obj(gid), fb_ver,
        )
        assert out.shape == (T, HQ * D) and torch.isfinite(out).all()
    coord.commit_spec_accept_tokens([0], [3])
    assert inner.seq_lens[0] == S + 3
    inner.verify_invariants([0])

    # Release + free all allocated logical slots (including alloc_logical_only slots): zero leaks or double-frees
    coord.release_request(req)
    alloc.free(req_to_token[0, : S + 8])
    assert alloc.phys_available_pages() == inner.num_pages
    assert alloc.available_size() == alloc.size_full


@pytest.mark.parametrize("index_quant", ["none", "int8"])
def test_speculative_commit_multi_block_crossing_and_int8_rejected_isolation(index_quant):
    """T > B (2 block crossings in a single commit) matches native TieredKVPool and never leaks
    rejected draft tokens into `_tail_k_min`, `_tail_k_max`, `k_min_scale`, or `k_max_scale`."""
    # B = 4, T = 11 -> accepting 10 tokens from offset 3 finishes blk 12, fills blk 13 & 14, and starts blk 15!
    T = 11
    h = Harness(pcie_quant="int8", index_quant=index_quant, quest_alpha=0.25, max_draft=T)
    gen = torch.Generator().manual_seed(909)
    S = 12 * B + 3  # offset 3 (B-1): tok 0 finishes blk 12, 1..4 fill blk 13, 5..8 fill blk 14, tok 9 opens blk 15!
    h.prefill(0, S, gen=gen)

    k = torch.randn(L, 1, T, H, D, generator=gen)
    v = torch.randn(L, 1, T, H, D, generator=gen)
    q = torch.randn(L, 1, T, HQ, D, generator=gen)
    # Poison the final rejected token (index 10) with extreme +/-1e4 magnitude
    n_acc = 10
    k[:, 0, n_acc:] = 1.0e4
    v[:, 0, n_acc:] = -1.0e4

    fb = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([0]), req_pool_indices_cpu=torch.tensor([0]),
        seq_lens_cpu=torch.tensor([S]), spec_info=SimpleNamespace(draft_token_num=T),
    )
    h.backend.init_forward_metadata(fb)
    for l in range(L):
        h.backend.forward_extend(
            q[l].reshape(T, HQ * D), k[l].reshape(T, H * D), v[l].reshape(T, H * D), layer_obj(l), fb,
        )

    h.coord.commit_spec_accept_tokens([0], [n_acc])
    assert h.pool.seq_lens[0] == S + n_acc  # crossed from blk 12 -> blk 13 -> blk 14 -> blk 15!

    # Verify native reference parity across both block crossings + post-commit lookahead
    for l in range(L):
        for t in range(n_acc):
            h.ref.append_token_layer(l, k[l, 0, t], v[l, 0, t], req_idx=0)
        h.ref_coord.submit_lookahead(l, q[l, 0, n_acc - 1], step=h.coord.step, req_idx=0)
    hs0 = slice(0, H)
    assert torch.equal(h.pool.gpu_to_cpu[:, hs0], h.ref.gpu_to_cpu[:, hs0])
    assert torch.equal(h.pool.cpu_to_gpu[:, hs0], h.ref.cpu_to_gpu[:, hs0])

    # Under index_quant="int8", rejected token (+1e4) must NOT poison tail extrema or sealed scales!
    if index_quant == "int8":
        assert float(h.pool._tail_k_min[:, hs0].abs().max().item()) < 100.0
        assert float(h.pool._tail_k_max[:, hs0].abs().max().item()) < 100.0
        assert float(h.pool.k_min_scale[:, hs0].abs().max().item()) < 10.0
        assert float(h.pool.k_max_scale[:, hs0].abs().max().item()) < 10.0
        # Sealed blocks 12, 13, 14 match TieredKVPool reference bit-identically
        for blk in (12, 13, 14):
            assert torch.equal(h.pool.k_min[:, hs0, blk], h.ref.k_min[:, hs0, blk])
            assert torch.equal(h.pool.k_max[:, hs0, blk], h.ref.k_max[:, hs0, blk])
            torch.testing.assert_close(h.pool.k_min_scale[:, hs0, blk], h.ref.k_min_scale[:, hs0, blk], atol=0, rtol=0)
            torch.testing.assert_close(h.pool.k_max_scale[:, hs0, blk], h.ref.k_max_scale[:, hs0, blk], atol=0, rtol=0)
    else:
        assert float(h.pool.k_min[:, hs0].abs().max().item()) < 100.0
        assert float(h.pool.k_max[:, hs0].abs().max().item()) < 100.0

    # Subsequent decode step maintains exact parity
    h.truth_k[0] = [torch.cat([h.truth_k[0][l], k[l, 0, :n_acc]]) for l in range(L)]
    h.truth_v[0] = [torch.cat([h.truth_v[0][l], v[l, 0, :n_acc]]) for l in range(L)]
    outs, ref = h.decode_step([0], gen=gen)
    for l in range(L):
        torch.testing.assert_close(outs[l], ref[l], atol=1e-5, rtol=1e-5)
    h.pool.verify_invariants()


def test_prepare_verify_unadmitted_guard_and_padded_replay_no_phantom_admit():
    """prepare_verify raises on unadmitted row when seq_lens=None; padded replay rows (including real_bs=0)
    never inline-admit phantom row 0."""
    h = Harness(reference=False, max_draft=4)
    gen = torch.Generator().manual_seed(910)

    # Unadmitted row 2 with seq_lens=None must raise loudly (never silently run at pos=-1)
    with pytest.raises(RuntimeError, match="unadmitted row"):
        h.coord.prepare_verify([2], padded_bs=1, in_capture=False, seq_lens=None)

    # Invalid expected_len <= 0 with seq_lens provided must also raise loudly
    with pytest.raises(RuntimeError, match="invalid verify prefix len"):
        h.coord.prepare_verify([2], padded_bs=1, in_capture=False, seq_lens=[0])

    # Prefill row 0 into staging ONLY (not yet admitted) and stage row 1 cleanly
    S0 = 24
    locs0 = h.alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([S0]), torch.tensor([S0]), torch.tensor([-1]), S0
    )
    assert locs0 is not None
    h.req_to_token[0, :S0] = locs0
    assert h.pool.seq_lens[0] == 0

    # Legacy replay hook with real_batch_size=0 and padded row 0 must NOT admit row 0!
    h.backend.init_forward_metadata_replay_cuda_graph(
        bs=3,
        req_pool_indices=torch.zeros(3, dtype=torch.int64),
        seq_lens=torch.full((3,), S0, dtype=torch.int64),
        seq_lens_sum=3 * S0,
        encoder_lens=None,
        forward_mode=Mode("verify"),
        spec_info=SimpleNamespace(draft_token_num=3),
        seq_lens_cpu=torch.full((3,), S0, dtype=torch.int64),
        real_batch_size=0,
    )
    assert h.pool.seq_lens[0] == 0, "padded replay with real_batch_size=0 must never inline-admit row 0"
    assert not bool(h.coord.active.any().item())
    assert (h.coord.rows == h.pool.dummy_row).all()

    # Prefill row 1 and replay with real_batch_size=1, padded_bs=3 where padding slots carry row 0 -> row 0 stays unadmitted
    h.prefill(1, 36, gen=gen)
    h.backend.init_forward_metadata_replay_cuda_graph(
        bs=3,
        req_pool_indices=torch.tensor([1, 0, 0], dtype=torch.int64),
        seq_lens=torch.tensor([36, S0, S0], dtype=torch.int64),
        seq_lens_sum=36 + 2 * S0,
        encoder_lens=None,
        forward_mode=Mode("verify"),
        spec_info=SimpleNamespace(draft_token_num=3),
        seq_lens_cpu=torch.tensor([36, S0, S0], dtype=torch.int64),
        real_batch_size=1,
    )
    assert h.pool.seq_lens[0] == 0, "padding slots past real_batch_size must never inline-admit row 0"
    assert h.coord.rows.tolist() == [1, h.pool.dummy_row, h.pool.dummy_row]
    assert h.coord.active.tolist() == [True, False, False]


def test_oasiskv_spec_reserved_bytes_covers_draft_virtual_id_space_and_scratch():
    """Shared reservation helper matches `build_oasiskv_pool`'s logical_size and covers verify scratch exactly."""
    from integrations.sglang.oasiskv_memory_pool import build_oasiskv_pool, oasiskv_spec_reserved_bytes

    req_rows, ctx, extra_ctx, page = 17, 65536, 32, 16
    target_layers, draft_layers = 16, 1
    hq, hkv, d, max_draft = 24, 4, 256, 4
    total_b, draft_tokens, scratch_b = oasiskv_spec_reserved_bytes(
        req_rows=req_rows,
        context_len=ctx,
        extra_context_len=extra_ctx,
        page_size=page,
        draft_num_layers=draft_layers,
        draft_num_kv_heads=hkv,
        draft_head_dim=d,
        target_num_layers=target_layers,
        target_num_q_heads=hq,
        target_num_kv_heads=hkv,
        target_head_dim=d,
        max_draft_tokens=max_draft,
        kv_dtype=torch.bfloat16,
    )
    # Must cover the exact logical_size produced by build_oasiskv_pool (with small geometry check)
    max_seq = ((ctx + extra_ctx + page - 1) // page) * page
    assert draft_tokens == req_rows * max_seq
    expected_draft_b = (draft_tokens + page) * draft_layers * 2 * hkv * d * 2
    expected_scratch_b = target_layers * (req_rows + 1) * max_draft * (2 * hkv + hq) * d * 2
    assert scratch_b == expected_scratch_b
    assert total_b == expected_draft_b + expected_scratch_b

    # Direct parity with build_oasiskv_pool + OasisKVCoordinator scratch tensor sizes on small CPU shape
    p_small = build_oasiskv_pool(
        max_total_num_tokens=64 * B, page_size=B, kv_dtype=torch.bfloat16,
        num_q_heads=HQ, num_kv_heads=H, head_dim=D, num_layers=L, start_layer=0,
        max_context_len=MAX_CTX + 6, num_rows=ROWS, device="cpu",
        config_json='{"resident_tokens": 32, "sink_blocks": 1, "local_blocks": 3}',
    )
    alloc = OasisTokenToKVPoolAllocator(p_small.logical_size, kvcache=p_small)
    coord = OasisKVCoordinator(p_small, alloc, torch.zeros((ROWS, MAX_CTX + 6), dtype=torch.int64), max_bs=ROWS, max_draft_tokens=4)
    tot_s, d_toks, scr_s = oasiskv_spec_reserved_bytes(
        req_rows=ROWS, context_len=MAX_CTX, extra_context_len=6, page_size=B,
        draft_num_layers=1, draft_num_kv_heads=H, draft_head_dim=D,
        target_num_layers=L, target_num_q_heads=HQ, target_num_kv_heads=H, target_head_dim=D,
        max_draft_tokens=4, kv_dtype=torch.bfloat16,
    )
    assert d_toks == alloc.size_full
    actual_scratch = (
        coord.spec_k.numel() * coord.spec_k.element_size()
        + coord.spec_v.numel() * coord.spec_v.element_size()
        + coord.spec_q.numel() * coord.spec_q.element_size()
    )
    assert scr_s == actual_scratch
    assert tot_s > actual_scratch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for verify+commit+fused lookahead parity test")
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_speculative_verify_commit_and_fused_lookahead_parity(index_quant, pcie_quant):
    """GPU end-to-end parity: CUDA verify + batched commit + fused post-commit lookahead + CUDA-graph verify warmup."""
    dev = torch.device("cuda")
    T = 4
    cfg = make_cfg(
        pcie_quant=pcie_quant, index_quant=index_quant, kv_dtype=torch.bfloat16, quest_alpha=0.25,
    )
    pool_gpu = OasisMHATokenToKVPool(cfg, num_pages=120, device=dev)
    pool_cpu = OasisMHATokenToKVPool(cfg, num_pages=120, device="cpu")
    alloc_gpu = OasisTokenToKVPoolAllocator(pool_gpu.logical_size, kvcache=pool_gpu)
    alloc_cpu = OasisTokenToKVPoolAllocator(pool_cpu.logical_size, kvcache=pool_cpu)
    r2t_gpu = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64, device=dev)
    r2t_cpu = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64)
    coord_gpu = OasisKVCoordinator(pool_gpu, alloc_gpu, r2t_gpu, max_bs=6, max_draft_tokens=T)
    coord_cpu = OasisKVCoordinator(pool_cpu, alloc_cpu, r2t_cpu, max_bs=6, max_draft_tokens=T)
    be_gpu = OasisKVAttnBackend(SimpleNamespace(token_to_kv_pool=pool_gpu, oasiskv_coordinator=coord_gpu, req_to_token_pool=SimpleNamespace(req_to_token=r2t_gpu)))
    be_cpu = OasisKVAttnBackend(SimpleNamespace(token_to_kv_pool=pool_cpu, oasiskv_coordinator=coord_cpu, req_to_token_pool=SimpleNamespace(req_to_token=r2t_cpu)))

    W = cfg.resident_blocks
    gen = torch.Generator().manual_seed(911)
    init_lens = {0: 13 * B, 1: W * B - 1, 2: 14 * B - 1}
    for r, S in init_lens.items():
        pages = list(range(1 + r * W, 1 + (r + 1) * W))
        pool_gpu.bind_request(r, pages)
        pool_cpu.bind_request(r, pages)
        k = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16)
        v = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16)
        for l in range(L):
            pool_cpu.commit_prefill_layer(l, r, k[l], v[l])
            pool_gpu.commit_prefill_layer(l, r, k[l].to(dev), v[l].to(dev))
        pool_cpu.seq_lens[r] = S
        pool_gpu.seq_lens[r] = S
    if pcie_quant == "int8":
        # Align prefill host tier (eliminates ATen CPU-vs-CUDA `absmax / 127.0` 1-ULP tie in prefill)
        # while verifying every fused CUDA spec-commit, all-layers INT8 flush, and UVA gather bit-identically.
        pool_gpu.host_k.copy_(pool_cpu.host_k)
        pool_gpu.host_v.copy_(pool_cpu.host_v)
        pool_gpu.host_k_scale.copy_(pool_cpu.host_k_scale)
        pool_gpu.host_v_scale.copy_(pool_cpu.host_v_scale)

    rows = [0, 1, 2]
    accept_lens = [0, 2, 4]
    pb = 4
    pad = pb - len(rows)
    k_v = torch.randn((L, len(rows), T, H, D), generator=gen).to(torch.bfloat16)
    v_v = torch.randn((L, len(rows), T, H, D), generator=gen).to(torch.bfloat16)
    q_v = torch.randn((L, len(rows), T, HQ, D), generator=gen).to(torch.bfloat16)
    kp = torch.cat([k_v, torch.zeros((L, pad, T, H, D), dtype=torch.bfloat16)], dim=1)
    vp = torch.cat([v_v, torch.zeros((L, pad, T, H, D), dtype=torch.bfloat16)], dim=1)
    qp = torch.cat([q_v, torch.zeros((L, pad, T, HQ, D), dtype=torch.bfloat16)], dim=1)

    seq_before = [pool_cpu.seq_lens[r] for r in rows]
    fb_cpu = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(rows),
        req_pool_indices=torch.tensor(rows + [0] * pad),
        req_pool_indices_cpu=torch.tensor(rows + [0] * pad),
        seq_lens_cpu=torch.tensor(seq_before + [1] * pad),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    fb_gpu = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(rows),
        req_pool_indices=torch.tensor(rows + [0] * pad, device=dev),
        req_pool_indices_cpu=torch.tensor(rows + [0] * pad),
        seq_lens_cpu=torch.tensor(seq_before + [1] * pad),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    be_cpu.init_forward_metadata(fb_cpu)
    be_gpu.init_forward_metadata(fb_gpu)
    for l in range(L):
        o_cpu = be_cpu.forward_extend(qp[l].reshape(pb * T, HQ * D), kp[l].reshape(pb * T, H * D), vp[l].reshape(pb * T, H * D), layer_obj(l), fb_cpu)
        o_gpu = be_gpu.forward_extend(qp[l].to(dev).reshape(pb * T, HQ * D), kp[l].to(dev).reshape(pb * T, H * D), vp[l].to(dev).reshape(pb * T, H * D), layer_obj(l), fb_gpu)
        torch.testing.assert_close(o_gpu[: len(rows) * T].cpu(), o_cpu[: len(rows) * T], atol=2e-2, rtol=2e-2)

    # Batched commit + fused post-commit lookahead on GPU vs CPU reference
    coord_cpu.commit_spec_accept_tokens(rows, accept_lens)
    coord_gpu.commit_spec_accept_tokens(rows, accept_lens)
    coord_gpu.wait_all()
    torch.cuda.synchronize()

    pool_gpu.verify_invariants(rows)
    assert pool_gpu.seq_lens[:3] == pool_cpu.seq_lens[:3]
    assert torch.equal(pool_gpu.gpu_to_cpu[:, : 3 * H].cpu(), pool_cpu.gpu_to_cpu[:, : 3 * H])
    assert torch.equal(pool_gpu.cpu_to_gpu[:, : 3 * H].cpu(), pool_cpu.cpu_to_gpu[:, : 3 * H])

    # Verify CUDA-graph capture + replay of `_forward_verify` (including zero-sync `stash_draft_kv`)!
    g_fb = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=pb,
        req_pool_indices=torch.zeros(pb, dtype=torch.int64, device=dev),
        req_pool_indices_cpu=torch.zeros(pb, dtype=torch.int64),
        seq_lens_cpu=torch.ones(pb, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    be_gpu.init_forward_metadata_out_graph(g_fb, in_capture=True)
    be_gpu.init_forward_metadata_in_graph(g_fb)
    gq = qp[0].to(dev).reshape(pb * T, HQ * D)
    gk = kp[0].to(dev).reshape(pb * T, H * D)
    gv = vp[0].to(dev).reshape(pb * T, H * D)
    be_gpu.forward_extend(gq, gk, gv, layer_obj(0), g_fb)  # warmup
    torch.cuda.synchronize()
    be_gpu.on_after_cuda_graph_warmup()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = be_gpu.forward_extend(gq, gk, gv, layer_obj(0), g_fb)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(g_out).all()
    be_gpu.on_after_cuda_graph_warmup()


# ======================================================================================
# Zero-copy FlashInfer verify + exact online-softmax draft merge tests
# ======================================================================================

def _reference_resident_attn_with_lse(
    qd: torch.Tensor,         # (bs, T, Hq, D)
    kr: torch.Tensor,         # (bs, H, K_res, D)
    vr: torch.Tensor,         # (bs, H, K_res, D)
    res_mask: torch.Tensor,   # (bs, K_res) bool
    sm_scale: float,
    lse_base: str = "log2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 non-causal resident attention returning `(out_res, lse_res)` for tests."""
    bs, T, Hq, D = qd.shape
    H = kr.shape[1]
    G = Hq // H
    q_f = qd.float().permute(0, 2, 1, 3)  # (bs, Hq, T, D)
    k_f = kr.float().repeat_interleave(G, dim=1)  # (bs, Hq, K_res, D)
    v_f = vr.float().repeat_interleave(G, dim=1)  # (bs, Hq, K_res, D)
    if k_f.shape[2] == 0:
        out = torch.zeros((bs * T, Hq, D), dtype=qd.dtype, device=qd.device)
        lse = torch.full((bs * T, Hq), float("-inf"), dtype=torch.float32, device=qd.device)
        return out, lse
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * sm_scale  # (bs, Hq, T, K_res)
    m_mask = res_mask.view(bs, 1, 1, -1)
    has_any = res_mask.any(dim=-1).view(bs, 1, 1, 1)
    scores = scores.masked_fill(~m_mask, float("-inf"))
    m = torch.where(has_any, scores.amax(dim=-1, keepdim=True), torch.zeros_like(scores[..., :1]))
    exp_s = torch.where(m_mask, torch.exp(scores - m), torch.zeros_like(scores))
    denom = exp_s.sum(dim=-1, keepdim=True)
    probs = exp_s / torch.where(denom > 0.0, denom, torch.ones_like(denom))
    out = torch.matmul(probs, v_f).transpose(1, 2).reshape(bs * T, Hq, D).to(qd.dtype)
    lse_ln = torch.where(has_any, m + torch.log(torch.where(denom > 0.0, denom, torch.ones_like(denom))), float("-inf"))
    lse_ln = lse_ln.squeeze(-1).transpose(1, 2).reshape(bs * T, Hq)
    lse = lse_ln * (1.0 / math.log(2.0)) if lse_base == "log2" else lse_ln
    return out, lse


@pytest.mark.parametrize("T", [1, 4, 8, 16])
@pytest.mark.parametrize("hq_h_d", [(24, 4, 64), (4, 2, 16), (4, 4, 32)])
@pytest.mark.parametrize("lse_base", ["log2", "ln"])
def test_online_softmax_verify_merge_matches_full_masked_sdpa(T, hq_h_d, lse_base):
    """Two-part online-softmax merge (resident + causal draft) matches concatenated masked SDPA
    across T=1/4/8/16, GQA (24:4), empty resident (seq_len=0), partial/full pages, and padded batches."""
    from integrations.sglang.oasiskv_backend import _causal_draft_attn_with_lse, _merge_attn_states

    Hq, H, D = hq_h_d
    page_size = 16
    W = 4
    K_cap = W * page_size
    # Rows cover: empty resident (0), partial last page (7, 37), full last page (16, 64), padded inactive (0)
    seq_lens = [0, 7, 16, 37, 64, 0]
    active = [True, True, True, True, True, False]
    bs = len(seq_lens)
    sm_scale = 1.0 / math.sqrt(D)

    gen = torch.Generator().manual_seed(1000 + T * 31 + Hq)
    qd = torch.randn((bs, T, Hq, D), generator=gen)
    kd = torch.randn((bs, T, H, D), generator=gen)
    vd = torch.randn((bs, T, H, D), generator=gen)
    kr = torch.randn((bs, H, K_cap, D), generator=gen)
    vr = torch.randn((bs, H, K_cap, D), generator=gen)

    res_mask = torch.zeros((bs, K_cap), dtype=torch.bool)
    for i, (s, act) in enumerate(zip(seq_lens, active)):
        if act and s > 0:
            res_mask[i, :s] = True

    # Reference: concatenated [resident, draft] with full 4D boolean mask SDPA.
    k_all = torch.cat([kr, kd.transpose(1, 2)], dim=2)
    v_all = torch.cat([vr, vd.transpose(1, 2)], dim=2)
    draft_mask = torch.ones((T, T), dtype=torch.bool).tril().view(1, 1, T, T).expand(bs, 1, T, T)
    full_mask = torch.cat([res_mask.view(bs, 1, 1, K_cap).expand(bs, 1, T, K_cap), draft_mask], dim=-1)
    ref_out = (
        F.scaled_dot_product_attention(
            qd.transpose(1, 2), k_all, v_all, attn_mask=full_mask, scale=sm_scale, enable_gqa=(Hq != H)
        )
        .transpose(1, 2)
        .reshape(bs * T, Hq, D)
    )

    # Two-part split: non-causal resident + FP32 causal draft + exact online-softmax merge.
    out_res, lse_res = _reference_resident_attn_with_lse(qd, kr, vr, res_mask, sm_scale, lse_base=lse_base)
    # Poison out_res on empty/inactive rows with NaN to prove -inf LSE guards against 0 * NaN = NaN.
    for i, (s, act) in enumerate(zip(seq_lens, active)):
        if not act or s == 0:
            out_res[i * T : (i + 1) * T] = float("nan")
            assert torch.isneginf(lse_res[i * T : (i + 1) * T]).all()

    out_draft, lse_draft = _causal_draft_attn_with_lse(qd, kd, vd, sm_scale, lse_base=lse_base)
    merged = _merge_attn_states(out_res, lse_res, out_draft, lse_draft, lse_base=lse_base, use_flashinfer=False)

    assert torch.isfinite(merged).all()
    torch.testing.assert_close(merged, ref_out, atol=1e-5, rtol=1e-5)

    # Also check both-empty guard (-inf, -inf) produces finite zeros without NaN.
    neg_inf = torch.full((T, Hq), float("-inf"), dtype=torch.float32)
    nan_v = torch.full((T, Hq, D), float("nan"), dtype=torch.float32)
    both_empty = _merge_attn_states(nan_v, neg_inf, nan_v, neg_inf, lse_base=lse_base, use_flashinfer=False)
    assert torch.isfinite(both_empty).all() and torch.equal(both_empty, torch.zeros_like(both_empty))


def test_flashinfer_verify_mock_planning_ring_and_capture_replay_parity(monkeypatch):
    """End-to-end CPU verification of `_plan_flashinfer_verify`, 4-slot ring rotation, per-(bs, T)
    CUDA-graph wrapper reuse, zero-sync `_forward_verify`, and exact parity against SDPA."""
    import integrations.sglang.oasiskv_backend as be_mod

    class _MockPagedPrefillWrapper:
        """Simulates FlashInfer BatchPrefillWithPagedKVCacheWrapper (HND layout, base-2 LSE)."""

        instances: list["_MockPagedPrefillWrapper"] = []

        def __init__(
            self,
            workspace_buffer,
            kv_layout="NHD",
            use_cuda_graph=False,
            qo_indptr_buf=None,
            paged_kv_indptr_buf=None,
            paged_kv_indices_buf=None,
            paged_kv_last_page_len_buf=None,
        ):
            assert kv_layout == "HND"
            self.use_cuda_graph = use_cuda_graph
            self.qo_indptr_buf = qo_indptr_buf
            self.paged_kv_indptr_buf = paged_kv_indptr_buf
            self.paged_kv_indices_buf = paged_kv_indices_buf
            self.paged_kv_last_page_len_buf = paged_kv_last_page_len_buf
            self.plan_calls = 0
            self.run_calls = 0
            self._fixed_bs = (len(qo_indptr_buf) - 1) if (use_cuda_graph and qo_indptr_buf is not None) else None
            self._max_total_rows = None
            _MockPagedPrefillWrapper.instances.append(self)

        def plan(
            self,
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            page_size,
            *,
            causal=False,
            pos_encoding_mode="NONE",
            sm_scale=None,
            q_data_type=None,
            kv_data_type=None,
        ):
            assert causal is False
            assert pos_encoding_mode == "NONE"
            bs = len(qo_indptr) - 1
            total_rows = int(qo_indptr[-1].item())
            if self.use_cuda_graph:
                assert bs == self._fixed_bs
                if self._max_total_rows is None:
                    self._max_total_rows = total_rows
                else:
                    assert total_rows <= self._max_total_rows
                assert len(paged_kv_indices) <= len(self.paged_kv_indices_buf)
                self.qo_indptr_buf.copy_(qo_indptr)
                self.paged_kv_indptr_buf.copy_(paged_kv_indptr)
                self.paged_kv_indices_buf[: len(paged_kv_indices)].copy_(paged_kv_indices)
                self.paged_kv_last_page_len_buf.copy_(paged_kv_last_page_len)
            else:
                self.qo_indptr_buf = qo_indptr.clone()
                self.paged_kv_indptr_buf = paged_kv_indptr.clone()
                self.paged_kv_indices_buf = paged_kv_indices.clone()
                self.paged_kv_last_page_len_buf = paged_kv_last_page_len.clone()
            self.num_qo_heads = num_qo_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim_qk = head_dim_qk
            self.page_size = page_size
            self.sm_scale = sm_scale
            self.plan_calls += 1

        def run(self, q_flat, paged_kv_cache, return_lse=False):
            assert return_lse is True
            k_buf, v_buf = paged_kv_cache
            # k_buf/v_buf: (num_pages+1, H, B, D) HND
            bs = len(self.qo_indptr_buf) - 1
            Hq, H, D, page_size = self.num_qo_heads, self.num_kv_heads, self.head_dim_qk, self.page_size
            G = Hq // H
            outs, lses = [], []
            for i in range(bs):
                q0, q1 = int(self.qo_indptr_buf[i]), int(self.qo_indptr_buf[i + 1])
                p0, p1 = int(self.paged_kv_indptr_buf[i]), int(self.paged_kv_indptr_buf[i + 1])
                last_len = int(self.paged_kv_last_page_len_buf[i])
                assert p1 > p0 and 1 <= last_len <= page_size
                pages = self.paged_kv_indices_buf[p0:p1].to(torch.int64)
                kv_len = (p1 - p0 - 1) * page_size + last_len
                ki = k_buf[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :kv_len].float()
                vi = v_buf[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :kv_len].float()
                qi = q_flat[q0:q1].float().transpose(0, 1)  # (Hq, q_len, D)
                sc = torch.matmul(qi, ki.repeat_interleave(G, dim=0).transpose(-2, -1)) * self.sm_scale
                m = sc.amax(dim=-1, keepdim=True)
                ex = torch.exp(sc - m)
                den = ex.sum(dim=-1, keepdim=True)
                oi = torch.matmul(ex / den, vi.repeat_interleave(G, dim=0)).transpose(0, 1).to(q_flat.dtype)
                lse_log2 = ((m + torch.log(den)).squeeze(-1).transpose(0, 1)) * (1.0 / math.log(2.0))
                outs.append(oi)
                lses.append(lse_log2)
            self.run_calls += 1
            return torch.cat(outs, dim=0), torch.cat(lses, dim=0)

    monkeypatch.setattr(be_mod, "_FlashInferPrefillWrapper", _MockPagedPrefillWrapper)

    gen = torch.Generator().manual_seed(2026)
    h_ref = Harness(reference=False, max_draft=4)
    h_fi = Harness(reference=False, max_draft=4)
    # Manually enable FlashInfer verify on the CPU harness with unpinned ring buffers.
    be = h_fi.backend
    n = h_fi.coord.max_bs
    W = h_fi.cfg.resident_blocks
    be._use_flashinfer_verify = True
    be._fi_workspace = torch.empty(16, dtype=torch.uint8)
    be._fi_verify_eager_wrapper = _MockPagedPrefillWrapper(be._fi_workspace, kv_layout="HND", use_cuda_graph=False)
    be._fi_verify_qo_indptr_ring = [torch.empty((n + 1,), dtype=torch.int32) for _ in range(4)]
    be._fi_verify_indptr_ring = [torch.empty((n + 1,), dtype=torch.int32) for _ in range(4)]
    be._fi_verify_indices_ring = [torch.empty((n * W,), dtype=torch.int32) for _ in range(4)]
    be._fi_verify_last_len_ring = [torch.empty((n,), dtype=torch.int32) for _ in range(4)]

    # Prefill 4 rows spanning dense partial, dense full-page, boundary, and sparse regimes.
    for row, S in ((0, 7), (1, 16), (2, 32), (3, 75)):
        g1 = torch.Generator().manual_seed(300 + row)
        g2 = torch.Generator().manual_seed(300 + row)
        h_ref.prefill(row, S, gen=g1)
        h_fi.prefill(row, S, gen=g2)

    # 1. Eager verify parity (padded batch: 3 real rows in padded_bs=4, T=4).
    T, pb = 4, 4
    rows_e = [0, 1, 3]
    lens_e = [h_ref.pool.seq_lens[r] for r in rows_e]
    fb_e = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(rows_e),
        req_pool_indices=torch.tensor(rows_e + [0]), req_pool_indices_cpu=torch.tensor(rows_e + [0]),
        seq_lens_cpu=torch.tensor(lens_e + [1]), spec_info=SimpleNamespace(draft_token_num=T),
    )
    h_ref.backend.init_forward_metadata(fb_e)
    be.init_forward_metadata(fb_e)
    assert be._active_fi_verify_wrapper is be._fi_verify_eager_wrapper
    assert be.forward_metadata is None  # skipped in-graph page_table_for / token_mask

    q_e = torch.randn((L, pb * T, HQ * D), generator=gen)
    k_e = torch.randn((L, pb * T, H * D), generator=gen)
    v_e = torch.randn((L, pb * T, H * D), generator=gen)
    for l in range(L):
        o_ref = h_ref.backend.forward_extend(q_e[l], k_e[l], v_e[l], layer_obj(l), fb_e)
        o_fi = be.forward_extend(q_e[l], k_e[l], v_e[l], layer_obj(l), fb_e)
        assert torch.isfinite(o_fi).all()
        n_act = len(rows_e) * T
        torch.testing.assert_close(o_fi[:n_act], o_ref[:n_act], atol=1e-5, rtol=1e-5)
    assert be._fi_verify_eager_wrapper.run_calls == L

    # 2. Capture (pb=4, T=4) and (pb=4, T=1) -> distinct graph wrappers; warmup restores state cleanly.
    before_fi = h_fi.state()
    fb_cap4 = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=pb,
        req_pool_indices=torch.zeros(pb, dtype=torch.int64),
        req_pool_indices_cpu=torch.zeros(pb, dtype=torch.int64),
        seq_lens_cpu=torch.ones(pb, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=4),
    )
    be.init_forward_metadata_out_graph(fb_cap4, in_capture=True)
    be.init_forward_metadata_in_graph(fb_cap4)
    w_4_4 = be._fi_verify_graph_wrappers[(4, 4)]
    assert be._active_fi_verify_wrapper is w_4_4
    for l in range(L):
        out_w = be.forward_extend(q_e[l], k_e[l], v_e[l], layer_obj(l), fb_cap4)
        assert torch.isfinite(out_w).all()
    be.on_after_cuda_graph_warmup()
    assert_state_equal(h_fi.state(), before_fi)

    fb_cap1 = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=pb,
        req_pool_indices=torch.zeros(pb, dtype=torch.int64),
        req_pool_indices_cpu=torch.zeros(pb, dtype=torch.int64),
        seq_lens_cpu=torch.ones(pb, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=1),
    )
    be.init_forward_metadata_out_graph(fb_cap1, in_capture=True)
    be.init_forward_metadata_in_graph(fb_cap1)
    assert (4, 1) in be._fi_verify_graph_wrappers and be._fi_verify_graph_wrappers[(4, 1)] is not w_4_4
    be.on_after_cuda_graph_warmup()

    # 3. Five sequential replays of (4, 4) across varying row subsets (wraps 4-slot ring!), including real_bs=0.
    replay_batches = [[0, 2], [3, 1, 0, 2], [1], [], [2, 3, 0]]
    for step_idx, r_list in enumerate(replay_batches):
        pad = pb - len(r_list)
        lens_r = [h_ref.pool.seq_lens[r] for r in r_list]
        fb_r = SimpleNamespace(
            forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(r_list),
            req_pool_indices=torch.tensor(r_list + [0] * pad, dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor(r_list + [0] * pad, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(lens_r + [1] * pad, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=4),
        )
        h_ref.backend.init_forward_metadata(fb_r)
        be.init_forward_metadata_out_graph(fb_r, in_capture=False)
        be.init_forward_metadata_in_graph(fb_r)
        assert be._active_fi_verify_wrapper is w_4_4
        qr = torch.randn((L, pb * 4, HQ * D), generator=gen)
        kr = torch.randn((L, pb * 4, H * D), generator=gen)
        vr = torch.randn((L, pb * 4, H * D), generator=gen)
        for l in range(L):
            o_ref = h_ref.backend.forward_extend(qr[l], kr[l], vr[l], layer_obj(l), fb_r)
            o_fi = be.forward_extend(qr[l], kr[l], vr[l], layer_obj(l), fb_r)
            assert torch.isfinite(o_fi).all(), f"non-finite output on replay {step_idx} layer {l}"
            n_act = len(r_list) * 4
            if n_act > 0:
                torch.testing.assert_close(
                    o_fi[:n_act], o_ref[:n_act], atol=1e-5, rtol=1e-5, msg=f"replay {step_idx} layer {l}"
                )

    # 4. Mismatched layer.scaling falls back lazily to SDPA without error even though forward_metadata was None.
    weird_layer = SimpleNamespace(layer_id=0, scaling=0.5, tp_q_head_num=HQ, v_head_dim=D)
    o_ref_w = h_ref.backend.forward_extend(q_e[0], k_e[0], v_e[0], weird_layer, fb_r)
    o_fi_w = be.forward_extend(q_e[0], k_e[0], v_e[0], weird_layer, fb_r)
    torch.testing.assert_close(o_fi_w, o_ref_w, atol=1e-5, rtol=1e-5)

    # 5. Subsequent decode step clears `_active_fi_verify_wrapper`.
    h_fi.decode_step([0], gen=gen)
    assert be._active_fi_verify_wrapper is None and be._active_fi_verify_T == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlashInfer verify parity test")
@pytest.mark.parametrize("kv_dtype,atol", [(torch.bfloat16, 2e-2), (torch.float16, 1e-2)])
@pytest.mark.parametrize("T", [1, 4])
def test_cuda_flashinfer_verify_eager_and_cuda_graph_replay_parity(kv_dtype, atol, T, monkeypatch):
    """Real GPU test: FlashInfer zero-copy `_forward_verify` matches SDPA reference both eagerly
    and across multiple sequential `torch.cuda.CUDAGraph` replays with changing rows and seq_lens."""
    from integrations.sglang.oasiskv_backend import FLASHINFER_AVAILABLE

    if not FLASHINFER_AVAILABLE:
        pytest.skip("FlashInfer not installed")

    dev = torch.device("cuda")
    hq_g, h_g, d_g, b_g = 24, 4, 256, 16  # Qwen3.8-27B geometry
    n_layers, n_rows, w_blks = 2, 6, 8
    max_ctx = 512
    cfg = OasisConfig(
        num_layers=n_layers, num_q_heads=hq_g, num_kv_heads=h_g, head_dim=d_g,
        block_size=b_g, max_seq_len=max_ctx, resident_tokens=w_blks * b_g,
        sink_blocks=2, local_blocks=2, transfer_cap_c=2, kv_dtype=kv_dtype, batch_size=n_rows,
    )

    def _make_stack(disable_fi: bool):
        monkeypatch.setenv("OASISKV_SGLANG_DISABLE_FLASHINFER", "1" if disable_fi else "0")
        pool = OasisMHATokenToKVPool(cfg, num_pages=96, device=dev)
        alloc = OasisTokenToKVPoolAllocator(pool.logical_size, kvcache=pool)
        r2t = torch.zeros((n_rows, max_ctx), dtype=torch.int64, device=dev)
        coord = OasisKVCoordinator(pool, alloc, r2t, max_bs=6, max_draft_tokens=max(4, T))
        be = OasisKVAttnBackend(
            SimpleNamespace(
                token_to_kv_pool=pool,
                oasiskv_coordinator=coord,
                req_to_token_pool=SimpleNamespace(req_to_token=r2t),
            )
        )
        return pool, coord, be

    pool_fi, coord_fi, be_fi = _make_stack(disable_fi=False)
    pool_ref, coord_ref, be_ref = _make_stack(disable_fi=True)
    assert be_fi._use_flashinfer_verify is True
    assert be_ref._use_flashinfer_verify is False

    gen = torch.Generator().manual_seed(2027 + T)
    # Cover dense partial (7), dense full (32), boundary (128), sparse partial (213), sparse full (256).
    init_lens = {0: 7, 1: 32, 2: 128, 3: 213, 4: 256}
    for r, S in init_lens.items():
        pages = list(range(1 + r * w_blks, 1 + (r + 1) * w_blks))
        pool_fi.bind_request(r, pages)
        pool_ref.bind_request(r, pages)
        k = torch.randn((n_layers, S, h_g, d_g), generator=gen).to(kv_dtype).to(dev)
        v = torch.randn((n_layers, S, h_g, d_g), generator=gen).to(kv_dtype).to(dev)
        for l in range(n_layers):
            pool_fi.commit_prefill_layer(l, r, k[l], v[l])
            pool_ref.commit_prefill_layer(l, r, k[l], v[l])
        pool_fi.seq_lens[r] = S
        pool_ref.seq_lens[r] = S

    def _layer(l: int):
        return SimpleNamespace(layer_id=l, scaling=1.0 / math.sqrt(d_g), tp_q_head_num=hq_g, v_head_dim=d_g)

    # 1. Eager verify parity (padded batch: 3 real rows in pb=4).
    pb = 4
    rows_e = [0, 2, 3]
    lens_e = [pool_fi.seq_lens[r] for r in rows_e]
    fb_e = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(rows_e),
        req_pool_indices=torch.tensor(rows_e + [0], dtype=torch.int64, device=dev),
        req_pool_indices_cpu=torch.tensor(rows_e + [0], dtype=torch.int64),
        seq_lens_cpu=torch.tensor(lens_e + [1], dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    be_fi.init_forward_metadata(fb_e)
    be_ref.init_forward_metadata(fb_e)
    assert be_fi._active_fi_verify_wrapper is be_fi._fi_verify_eager_wrapper

    q_e = torch.randn((n_layers, pb * T, hq_g * d_g), generator=gen).to(kv_dtype).to(dev)
    k_e = torch.randn((n_layers, pb * T, h_g * d_g), generator=gen).to(kv_dtype).to(dev)
    v_e = torch.randn((n_layers, pb * T, h_g * d_g), generator=gen).to(kv_dtype).to(dev)
    for l in range(n_layers):
        o_fi = be_fi.forward_extend(q_e[l], k_e[l], v_e[l], _layer(l), fb_e)
        o_ref = be_ref.forward_extend(q_e[l], k_e[l], v_e[l], _layer(l), fb_e)
        assert torch.isfinite(o_fi).all()
        n_act = len(rows_e) * T
        torch.testing.assert_close(o_fi[:n_act], o_ref[:n_act], atol=atol, rtol=atol)

    # 2. CUDA Graph capture + 5 sequential replays (rotates 4-slot pinned ring + updates device buffers).
    gq = torch.zeros((pb * T, hq_g * d_g), dtype=kv_dtype, device=dev)
    gk = torch.zeros((pb * T, h_g * d_g), dtype=kv_dtype, device=dev)
    gv = torch.zeros((pb * T, h_g * d_g), dtype=kv_dtype, device=dev)
    fb_cap = SimpleNamespace(
        forward_mode=Mode("verify"), batch_size=pb, real_batch_size=pb,
        req_pool_indices=torch.zeros(pb, dtype=torch.int64, device=dev),
        req_pool_indices_cpu=torch.zeros(pb, dtype=torch.int64),
        seq_lens_cpu=torch.ones(pb, dtype=torch.int64),
        spec_info=SimpleNamespace(draft_token_num=T),
    )
    be_fi.init_forward_metadata_out_graph(fb_cap, in_capture=True)
    be_fi.init_forward_metadata_in_graph(fb_cap)
    # Warmup outside capture (triggers FlashInfer JIT if needed).
    be_fi.forward_extend(gq, gk, gv, _layer(0), fb_cap)
    torch.cuda.synchronize()
    be_fi.on_after_cuda_graph_warmup()

    be_fi.init_forward_metadata_out_graph(fb_cap, in_capture=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        be_fi.init_forward_metadata_in_graph(fb_cap)
        g_out = be_fi.forward_extend(gq, gk, gv, _layer(0), fb_cap)
    torch.cuda.synchronize()
    be_fi.on_after_cuda_graph_warmup()

    replay_batches = [[0, 1], [4, 3, 2, 0], [3], [], [1, 4, 2]]
    for step_idx, r_list in enumerate(replay_batches):
        pad = pb - len(r_list)
        lens_r = [pool_fi.seq_lens[r] for r in r_list]
        fb_r = SimpleNamespace(
            forward_mode=Mode("verify"), batch_size=pb, real_batch_size=len(r_list),
            req_pool_indices=torch.tensor(r_list + [0] * pad, dtype=torch.int64, device=dev),
            req_pool_indices_cpu=torch.tensor(r_list + [0] * pad, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(lens_r + [1] * pad, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=T),
        )
        gq.copy_(torch.randn((pb * T, hq_g * d_g), generator=gen).to(kv_dtype).to(dev))
        gk.copy_(torch.randn((pb * T, h_g * d_g), generator=gen).to(kv_dtype).to(dev))
        gv.copy_(torch.randn((pb * T, h_g * d_g), generator=gen).to(kv_dtype).to(dev))

        be_fi.init_forward_metadata_out_graph(fb_r, in_capture=False)
        graph.replay()
        torch.cuda.synchronize()

        be_ref.init_forward_metadata(fb_r)
        o_ref = be_ref.forward_extend(gq, gk, gv, _layer(0), fb_r)
        assert torch.isfinite(g_out).all()
        n_act = len(r_list) * T
        if n_act > 0:
            torch.testing.assert_close(
                g_out[:n_act], o_ref[:n_act], atol=atol, rtol=atol, msg=f"cuda-graph replay {step_idx}"
            )


# ======================================================================================
# Fused all-layers multi-token speculative commit + hot-path zero-sync tests
# ======================================================================================

@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_fused_spec_commit_segment_dispatch_launch_count_and_zero_sync(index_quant, pcie_quant, monkeypatch):
    """Fused multi-token speculative commit dispatches 1 all-layers launch for non-crossing batches
    (minimal segments for T > B crossings), performs ZERO .cpu()/.tolist() syncs on both eager
    verify and simulated CUDA-graph verify replay, isolates rejected tokens, and matches TieredKVPool."""
    T_max = 11
    n_layers = 4
    blk_sz = 4
    h_ref = Harness(
        pcie_quant=pcie_quant, index_quant=index_quant, quest_alpha=0.25,
        max_draft=T_max, num_layers=n_layers, block_size=blk_sz,
        resident_tokens=8 * blk_sz, num_pages=160,
    )
    h_fus = Harness(
        pcie_quant=pcie_quant, index_quant=index_quant, quest_alpha=0.25,
        max_draft=T_max, num_layers=n_layers, block_size=blk_sz,
        resident_tokens=8 * blk_sz, num_pages=160, reference=False,
    )

    class _MockFusedSpecExt:
        """Simulates the all-layers `append_spec_tokens_paged_hnd` CUDA kernel on CPU and counts launches."""

        def __init__(self, pool: OasisMHATokenToKVPool) -> None:
            self.pool = pool
            self.k_by_ptr = {int(t.data_ptr()): t for t in pool.k_buffer}
            self.v_by_ptr = {int(t.data_ptr()): t for t in pool.v_buffer}
            self.spec_calls = 0
            self.decode_calls = 0
            self.last_segments: list[tuple[int, int, int, int]] = []

        def append_decode_paged_hnd(self, *args, **kwargs):
            self.decode_calls += 1
            raise AssertionError("commit_spec_accept_tokens should not fall back to per-layer append_decode")

        def append_decode_paged_hnd_tail_f32(self, *args, **kwargs):
            self.decode_calls += 1
            raise AssertionError("commit_spec_accept_tokens should not fall back to per-layer append_decode_tail_f32")

        def append_spec_tokens_paged_hnd(
            self,
            k_buf_ptrs_dev,
            v_buf_ptrs_dev,
            ext_min_all,
            ext_max_all,
            block_table,
            spec_k,
            spec_v,
            seg_rows,
            seg_pos0,
            seg_t0,
            seg_cnt,
            *,
            num_pages_plus_1: int,
            block_size: int,
            max_blocks: int,
            sink_blocks: int,
            tail_slot: int,
            tail_f32: bool,
        ) -> None:
            self.spec_calls += 1
            L_s, R1, T_m, H_s, D_s = spec_k.shape
            n = int(seg_rows.numel())
            self.last_segments = [
                (int(seg_rows[i]), int(seg_pos0[i]), int(seg_t0[i]), int(seg_cnt[i])) for i in range(n)
            ]
            # Validate pointer table matches k_buffer/v_buffer layers
            k_bufs = [self.k_by_ptr[int(k_buf_ptrs_dev[l].item())] for l in range(L_s)]
            v_bufs = [self.v_by_ptr[int(v_buf_ptrs_dev[l].item())] for l in range(L_s)]
            for i in range(n):
                row = int(seg_rows[i].item())
                pos0 = int(seg_pos0[i].item())
                t0 = int(seg_t0[i].item())
                cnt = int(seg_cnt[i].item())
                assert 0 <= row < R1 and pos0 >= 0 and cnt > 0 and t0 >= 0 and t0 + cnt <= T_m
                blk = pos0 // block_size
                off0 = pos0 - blk * block_size
                assert 0 <= blk < max_blocks and off0 + cnt <= block_size
                slot = blk if blk < sink_blocks else tail_slot
                page = int(block_table[row, slot].item())
                assert 0 <= page < num_pages_plus_1
                hs = slice(row * H_s, (row + 1) * H_s)
                for l in range(L_s):
                    k_seg = spec_k[l, row, t0 : t0 + cnt].permute(1, 0, 2)  # (H, cnt, D)
                    v_seg = spec_v[l, row, t0 : t0 + cnt].permute(1, 0, 2)
                    k_bufs[l][page, :, off0 : off0 + cnt] = k_seg
                    v_bufs[l][page, :, off0 : off0 + cnt] = v_seg
                    seg_min = k_seg.amin(dim=1)
                    seg_max = k_seg.amax(dim=1)
                    if tail_f32:
                        smn_f, smx_f = seg_min.float(), seg_max.float()
                        if off0 == 0:
                            ext_min_all[l, hs] = smn_f
                            ext_max_all[l, hs] = smx_f
                        else:
                            ext_min_all[l, hs] = torch.minimum(ext_min_all[l, hs], smn_f)
                            ext_max_all[l, hs] = torch.maximum(ext_max_all[l, hs], smx_f)
                    else:
                        if off0 == 0:
                            ext_min_all[l, hs, blk] = seg_min
                            ext_max_all[l, hs, blk] = seg_max
                        else:
                            ext_min_all[l, hs, blk] = torch.minimum(ext_min_all[l, hs, blk], seg_min)
                            ext_max_all[l, hs, blk] = torch.maximum(ext_max_all[l, hs, blk], seg_max)

    mock_ext = _MockFusedSpecExt(h_fus.pool)
    h_fus.pool._uva_ext = mock_ext

    # Helper to prefill identically across both harnesses (note: Harness uses module-global L=2, so prefill directly)
    gen_r = torch.Generator().manual_seed(4201)
    gen_f = torch.Generator().manual_seed(4201)
    init_lens = {
        0: 12 * blk_sz + 0,  # aligned (0 accepted in round 1 -> must NOT cross!)
        1: 12 * blk_sz + 1,  # offset 1 -> room for 3 tokens without crossing
        2: 12 * blk_sz + 2,  # offset 2 -> room for 2 tokens without crossing
        3: 8 * blk_sz - 1,   # dense right before sparse boundary (offset 3)
    }

    def _prefill_both(row: int, S: int) -> None:
        kr = torch.randn(n_layers, S, H, D, generator=gen_r)
        vr = torch.randn(n_layers, S, H, D, generator=gen_r)
        kf = torch.randn(n_layers, S, H, D, generator=gen_f)
        vf = torch.randn(n_layers, S, H, D, generator=gen_f)
        assert torch.equal(kr, kf) and torch.equal(vr, vf)
        W_r = h_ref.cfg.resident_blocks
        pages = list(range(1 + row * W_r, 1 + (row + 1) * W_r))
        h_ref.pool.bind_request(row, pages)
        h_fus.pool.bind_request(row, pages)
        for l in range(n_layers):
            h_ref.pool.commit_prefill_layer(l, row, kr[l], vr[l])
            h_fus.pool.commit_prefill_layer(l, row, kf[l], vf[l])
            h_ref.ref.prefill_layer(l, kr[l].transpose(0, 1), vr[l].transpose(0, 1), req_idx=row)
        h_ref.pool.seq_lens[row] = S
        h_fus.pool.seq_lens[row] = S

    for r, S in init_lens.items():
        _prefill_both(r, S)

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("forbidden GPU->CPU sync (.cpu() / .tolist()) inside commit_spec_accept_tokens!")

    def _run_round(rows: list[int], accept_lens: list[int], T: int, expected_spec_launches: int) -> None:
        bs = len(rows)
        k_v = torch.randn(n_layers, bs, T, H, D, generator=gen_r)
        v_v = torch.randn(n_layers, bs, T, H, D, generator=gen_r)
        q_v = torch.randn(n_layers, bs, T, HQ, D, generator=gen_r)
        # Poison rejected slots with +1e4 to verify zero leakage into KV, tail extrema, or INT8 scales
        for i, n_acc in enumerate(accept_lens):
            if n_acc < T:
                k_v[:, i, n_acc:] = 1.0e4
                v_v[:, i, n_acc:] = -1.0e4
        seq_before = [h_ref.pool.seq_lens[r] for r in rows]
        fb = SimpleNamespace(
            forward_mode=Mode("verify"), batch_size=bs, real_batch_size=bs,
            req_pool_indices=torch.tensor(rows, dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor(rows, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(seq_before, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=T),
        )
        h_ref.backend.init_forward_metadata(fb)
        h_fus.backend.init_forward_metadata(fb)
        for l in range(n_layers):
            h_ref.backend.forward_extend(
                q_v[l].reshape(bs * T, HQ * D), k_v[l].reshape(bs * T, H * D), v_v[l].reshape(bs * T, H * D),
                layer_obj(l), fb,
            )
            h_fus.backend.forward_extend(
                q_v[l].reshape(bs * T, HQ * D), k_v[l].reshape(bs * T, H * D), v_v[l].reshape(bs * T, H * D),
                layer_obj(l), fb,
            )

        calls_before = mock_ext.spec_calls
        h_ref.coord.commit_spec_accept_tokens(rows, accept_lens)
        # Fused commit MUST perform ZERO .cpu() / .tolist() syncs after eager verify!
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "cpu", _forbid_sync)
            mp.setattr(torch.Tensor, "tolist", _forbid_sync)
            h_fus.coord.commit_spec_accept_tokens(rows, accept_lens)

        assert mock_ext.spec_calls - calls_before == expected_spec_launches
        assert mock_ext.decode_calls == 0

        # Advance native TieredKVPool reference identically
        for i, (r, n_acc) in enumerate(zip(rows, accept_lens)):
            assert h_fus.pool.seq_lens[r] == seq_before[i] + n_acc
            if n_acc > 0:
                for l in range(n_layers):
                    for t in range(n_acc):
                        h_ref.ref.append_token_layer(l, k_v[l, i, t], v_v[l, i, t], req_idx=r)
                    h_ref.ref_coord.submit_lookahead(l, q_v[l, i, n_acc - 1], step=h_fus.coord.step, req_idx=r)
            hs = slice(r * H, (r + 1) * H)
            assert torch.equal(h_fus.pool.gpu_to_cpu[:, hs], h_ref.ref.gpu_to_cpu[:, hs])
            assert torch.equal(h_fus.pool.cpu_to_gpu[:, hs], h_ref.ref.cpu_to_gpu[:, hs])
            if index_quant == "int8":
                assert float(h_fus.pool._tail_k_min[:, hs].abs().max().item()) < 100.0
                assert float(h_fus.pool._tail_k_max[:, hs].abs().max().item()) < 100.0
                assert float(h_fus.pool.k_min_scale[:, hs].abs().max().item()) < 10.0
                assert float(h_fus.pool.k_max_scale[:, hs].abs().max().item()) < 10.0
                assert torch.equal(h_fus.pool._tail_k_min[:, hs], h_ref.pool._tail_k_min[:, hs])
                assert torch.equal(h_fus.pool._tail_k_max[:, hs], h_ref.pool._tail_k_max[:, hs])
                assert torch.equal(h_fus.pool.k_min[:, hs], h_ref.pool.k_min[:, hs])
                assert torch.equal(h_fus.pool.k_max[:, hs], h_ref.pool.k_max[:, hs])
                assert torch.equal(h_fus.pool.k_min_scale[:, hs], h_ref.pool.k_min_scale[:, hs])
                assert torch.equal(h_fus.pool.k_max_scale[:, hs], h_ref.pool.k_max_scale[:, hs])
            else:
                assert float(h_fus.pool.k_min[:, hs].abs().max().item()) < 100.0
                assert float(h_fus.pool.k_max[:, hs].abs().max().item()) < 100.0
                assert torch.equal(h_fus.pool.k_min[:, hs], h_ref.pool.k_min[:, hs])
                assert torch.equal(h_fus.pool.k_max[:, hs], h_ref.pool.k_max[:, hs])
        for l in range(n_layers):
            assert torch.equal(h_fus.pool.k_buffer[l], h_ref.pool.k_buffer[l])
            assert torch.equal(h_fus.pool.v_buffer[l], h_ref.pool.v_buffer[l])
        h_fus.pool.verify_invariants(rows)

    # Round 1: Non-crossing heterogeneous [0, 3, 2, 1] -> EXACTLY 1 all-layers launch!
    # (Row 0 has n_acc=0 at offset 0 -> must NOT trigger boundary; rows 1,2,3 fit in current blocks.)
    _run_round([0, 1, 2, 3], [0, 3, 2, 1], T=4, expected_spec_launches=1)

    # Round 2: Heterogeneous multi-block crossing [0, 1, 2, 10] with T=11 > B=4!
    # Row 3 starts at 8*B = 32 (dense -> sparse transition on blk 8, then fills blk 8 [4], blk 9 [4], blk 10 [2] -> 3 segments!).
    # Rows 1 & 2 start at offset 0 (finish in segment 1 with cnt=1 and cnt=2!).
    _run_round([0, 1, 2, 3], [0, 1, 2, 10], T=11, expected_spec_launches=3)
    assert h_fus.pool.is_sparse(3)

    # Round 3: All-zero accept_lens -> 0 launches!
    _run_round([0, 1, 2, 3], [0, 0, 0, 0], T=4, expected_spec_launches=0)

    # Round 4: Simulated full-L CUDA-graph verify replay (prepare_verify only, graph writes spec_k/v/q on GPU
    # without Python entering stash_draft_kv) -> STILL zero .cpu()/.tolist() syncs!
    h_fus.coord._graph_verify_captured[2] = True
    rows_g = [1, 2]
    seq_g = [h_fus.pool.seq_lens[r] for r in rows_g]
    h_fus.coord.prepare_verify(rows_g, padded_bs=2, in_capture=False, seq_lens=seq_g, num_draft_tokens=2)
    h_fus.coord.spec_k[:, rows_g, :2] = torch.randn(n_layers, 2, 2, H, D, generator=gen_r)
    h_fus.coord.spec_v[:, rows_g, :2] = torch.randn(n_layers, 2, 2, H, D, generator=gen_r)
    h_fus.coord.spec_q[:, rows_g, :2] = torch.randn(n_layers, 2, 2, HQ, D, generator=gen_r)
    h_fus.coord.spec_layer_len[:, rows_g] = 2
    h_fus.coord._spec_has_q[:, rows_g] = True
    calls_before = mock_ext.spec_calls
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        h_fus.coord.commit_spec_accept_tokens(rows_g, [1, 2])
    assert mock_ext.spec_calls - calls_before == 1
    assert h_fus.pool.seq_lens[1] == seq_g[0] + 1 and h_fus.pool.seq_lens[2] == seq_g[1] + 2

    # Double commit without a new verify must fail loudly (no stale scratch reuse)!
    with pytest.raises(ValueError, match="exceeds stashed draft length 0"):
        h_fus.coord.commit_spec_accept_tokens([1], [1])


@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("device_kind", ["cpu", "cuda"])
def test_append_spec_segments_matches_per_token_append_decode_t_gt_b(index_quant, device_kind):
    """Direct parity: `append_spec_segments` interleaved with `begin_new_blocks` matches the reference
    per-token `begin_new_blocks` + `append_decode_tokens` loop bit-identically on `T > B` with mixed
    block offsets (0, 1, 2, 3) across both CPU and CUDA."""
    if device_kind == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU variant")
    dev = torch.device(device_kind)
    n_layers, b_sz, t_max = 4, 4, 11
    kv_dtype = torch.bfloat16 if device_kind == "cuda" else torch.float32
    cfg = make_cfg(
        pcie_quant="int8", index_quant=index_quant, kv_dtype=kv_dtype, quest_alpha=0.25,
        num_layers=n_layers, block_size=b_sz, resident_tokens=8 * b_sz,
    )
    pool_seg = OasisMHATokenToKVPool(cfg, num_pages=160, device=dev)
    pool_tok = OasisMHATokenToKVPool(cfg, num_pages=160, device=dev)
    W = cfg.resident_blocks
    gen = torch.Generator().manual_seed(5151)

    # Mixed initial block offsets: 0, 1, 2, 3 (including dense->sparse transition on row 1!)
    init_lens = {0: 12 * b_sz + 0, 1: W * b_sz - 3, 2: 13 * b_sz + 2, 3: 14 * b_sz + 3}
    for r, S in init_lens.items():
        pages = list(range(1 + r * W, 1 + (r + 1) * W))
        pool_seg.bind_request(r, pages)
        pool_tok.bind_request(r, pages)
        k = torch.randn((n_layers, S, H, D), generator=gen).to(kv_dtype).to(dev)
        v = torch.randn((n_layers, S, H, D), generator=gen).to(kv_dtype).to(dev)
        for l in range(n_layers):
            pool_seg.commit_prefill_layer(l, r, k[l], v[l])
            pool_tok.commit_prefill_layer(l, r, k[l], v[l])
        pool_seg.seq_lens[r] = S
        pool_tok.seq_lens[r] = S

    rows = [0, 1, 2, 3]
    accept_lens = [9, 6, 10, 11]  # all > B=4, heterogeneous, multiple crossings each
    spec_k = torch.randn((n_layers, pool_seg.num_rows, t_max, H, D), generator=gen).to(kv_dtype).to(dev)
    spec_v = torch.randn((n_layers, pool_seg.num_rows, t_max, H, D), generator=gen).to(kv_dtype).to(dev)
    # Poison rejected tail tokens on rows with accept < t_max
    for r, n_acc in zip(rows, accept_lens):
        if n_acc < t_max:
            spec_k[:, r, n_acc:] = 1.0e4
            spec_v[:, r, n_acc:] = -1.0e4

    # 1. Reference per-token `begin_new_blocks` + `append_decode_tokens` loop
    for t in range(max(accept_lens)):
        step_rows = [r for r, n_acc in zip(rows, accept_lens) if t < n_acc]
        step_pos = [pool_tok.seq_lens[r] for r in step_rows]
        crossing = [(r, p // b_sz) for r, p in zip(step_rows, step_pos) if p % b_sz == 0]
        if crossing:
            pool_tok.begin_new_blocks(crossing)
        r_t = torch.tensor(step_rows, dtype=torch.int64, device=dev)
        p_t = torch.tensor(step_pos, dtype=torch.int64, device=dev)
        for l in range(n_layers):
            pool_tok.append_decode_tokens(
                l, r_t, p_t, spec_k[l, r_t, t].contiguous(), spec_v[l, r_t, t].contiguous()
            )
        for r, p in zip(step_rows, step_pos):
            pool_tok.seq_lens[r] = p + 1

    # 2. Maximal within-block `append_spec_segments` loop
    cur_t = [0] * len(rows)
    cur_pos = [pool_seg.seq_lens[r] for r in rows]
    while True:
        crossing = []
        seg_rows, seg_pos0, seg_t0, seg_cnt, seg_idx = [], [], [], [], []
        for i, r in enumerate(rows):
            rem = accept_lens[i] - cur_t[i]
            if rem <= 0:
                continue
            p = cur_pos[i]
            off = p % b_sz
            if off == 0:
                crossing.append((r, p // b_sz))
            cnt = min(rem, b_sz - off)
            seg_rows.append(r)
            seg_pos0.append(p)
            seg_t0.append(cur_t[i])
            seg_cnt.append(cnt)
            seg_idx.append(i)
        if not seg_rows:
            break
        if crossing:
            pool_seg.begin_new_blocks(crossing)
        pool_seg.append_spec_segments(spec_k, spec_v, seg_rows, seg_pos0, seg_t0, seg_cnt)
        for k_i, i in enumerate(seg_idx):
            c = seg_cnt[k_i]
            cur_t[i] += c
            cur_pos[i] += c
            pool_seg.seq_lens[rows[i]] = cur_pos[i]

    if device_kind == "cuda":
        torch.cuda.synchronize()
    assert pool_seg.seq_lens == pool_tok.seq_lens
    assert torch.equal(pool_seg.gpu_to_cpu.cpu(), pool_tok.gpu_to_cpu.cpu())
    assert torch.equal(pool_seg.cpu_to_gpu.cpu(), pool_tok.cpu_to_gpu.cpu())
    for l in range(n_layers):
        assert torch.equal(pool_seg.k_buffer[l].cpu(), pool_tok.k_buffer[l].cpu())
        assert torch.equal(pool_seg.v_buffer[l].cpu(), pool_tok.v_buffer[l].cpu())
    if index_quant == "int8":
        assert torch.equal(pool_seg._tail_k_min.cpu(), pool_tok._tail_k_min.cpu())
        assert torch.equal(pool_seg._tail_k_max.cpu(), pool_tok._tail_k_max.cpu())
        assert torch.equal(pool_seg.k_min.cpu(), pool_tok.k_min.cpu())
        assert torch.equal(pool_seg.k_max.cpu(), pool_tok.k_max.cpu())
        assert torch.equal(pool_seg.k_min_scale.cpu(), pool_tok.k_min_scale.cpu())
        assert torch.equal(pool_seg.k_max_scale.cpu(), pool_tok.k_max_scale.cpu())
    else:
        assert torch.equal(pool_seg.k_min.cpu(), pool_tok.k_min.cpu())
        assert torch.equal(pool_seg.k_max.cpu(), pool_tok.k_max.cpu())
    pool_seg.verify_invariants(rows)


def test_graph_verify_per_T_capture_tracking_fallback_and_dirty_reset(monkeypatch):
    """Per-draft-count `_graph_verify_captured[T]` isolates `q=None` vs `q!=None` across distinct `T`,
    falls back to D2H for uncaptured `T`, preserves capture state across `restore_after_warmup`, and
    re-enables zero-sync fast path after dirty rows are committed or released."""
    h = Harness(pcie_quant="none", index_quant="int8", quest_alpha=0.25, max_draft=6, reference=False)
    gen = torch.Generator().manual_seed(6161)
    h.prefill(0, 12 * B + 1, gen=gen)
    h.prefill(1, 12 * B + 1, gen=gen)

    # Simulate CUDA-graph capture of T=4 WITH q and T=2 WITHOUT q on the same coordinator
    h.coord.prepare_verify([0], padded_bs=1, in_capture=True, num_draft_tokens=4)
    with monkeypatch.context() as mp:
        mp.setattr(h.coord, "use_cuda", True)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        for l in range(L):
            h.coord.stash_draft_kv(
                l, h.coord.rows, torch.randn(1, 4, H, D), torch.randn(1, 4, H, D), q=torch.randn(1, 4, HQ, D)
            )
        # Capture T=2 with q=None -> must NOT clobber T=4's has_q=True!
        for l in range(L):
            h.coord.stash_draft_kv(
                l, h.coord.rows, torch.randn(1, 2, H, D), torch.randn(1, 2, H, D), q=None
            )
        # Partial capture of T=5 (only layer 0) -> must NOT mark T=5 captured!
        h.coord.stash_draft_kv(
            0, h.coord.rows, torch.randn(1, 5, H, D), torch.randn(1, 5, H, D), q=torch.randn(1, 5, HQ, D)
        )
    assert h.coord._graph_verify_captured == {4: True, 2: False}
    assert 5 not in h.coord._graph_verify_captured

    # restore_after_warmup must preserve _graph_verify_captured while restoring dummy state
    h.coord.restore_after_warmup()
    assert h.coord._graph_verify_captured == {4: True, 2: False}

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("forbidden D2H sync on zero-sync graph-replay fast path!")

    # 1. Replay T=4 (captured with q!=None) -> zero-sync fast path AND advances lookahead step!
    step_before = h.coord.step
    h.coord.prepare_verify([0], padded_bs=1, in_capture=False, seq_lens=[h.pool.seq_lens[0]], num_draft_tokens=4)
    h.coord.spec_k[:, 0, :4] = torch.randn(L, 4, H, D, generator=gen)
    h.coord.spec_v[:, 0, :4] = torch.randn(L, 4, H, D, generator=gen)
    h.coord.spec_q[:, 0, :4] = torch.randn(L, 4, HQ, D, generator=gen)
    h.coord.spec_layer_len[:, 0] = 4
    h.coord._spec_has_q[:, 0] = True
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        h.coord.commit_spec_accept_tokens([0], [2])
    assert h.coord.step == step_before + 1, "T=4 captured with q!=None must run lookahead"

    # 2. Replay T=2 (captured with q=None) -> zero-sync fast path and does NOT advance lookahead step!
    step_before = h.coord.step
    h.coord.prepare_verify([0], padded_bs=1, in_capture=False, seq_lens=[h.pool.seq_lens[0]], num_draft_tokens=2)
    h.coord.spec_k[:, 0, :2] = torch.randn(L, 2, H, D, generator=gen)
    h.coord.spec_v[:, 0, :2] = torch.randn(L, 2, H, D, generator=gen)
    h.coord.spec_layer_len[:, 0] = 2
    h.coord._spec_has_q[:, 0] = False
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        h.coord.commit_spec_accept_tokens([0], [1])
    assert h.coord.step == step_before, "T=2 captured with q=None must skip lookahead"

    # 3. Uncaptured T=3 (and partial T=5) MUST fall back to exact D2H read (not trust _last_verify_T blindly)!
    h.coord.prepare_verify([0], padded_bs=1, in_capture=False, seq_lens=[h.pool.seq_lens[0]], num_draft_tokens=3)
    with pytest.raises(ValueError, match="exceeds stashed draft length 0"):
        h.coord.commit_spec_accept_tokens([0], [1])
    h.coord.prepare_verify([0], padded_bs=1, in_capture=False, seq_lens=[h.pool.seq_lens[0]], num_draft_tokens=5)
    with pytest.raises(ValueError, match="exceeds stashed draft length 0"):
        h.coord.commit_spec_accept_tokens([0], [1])

    # 4. Direct stash_draft_kv marks ONLY touched row dirty; committing/releasing resets dirty so
    #    zero-sync fast path automatically re-engages on the very next verify!
    custom_r = torch.tensor([1], dtype=torch.int64)
    for l in range(L):
        h.coord.stash_draft_kv(l, custom_r, torch.randn(1, 2, H, D), torch.randn(1, 2, H, D), q=None)
    assert 1 in h.coord._host_spec_dirty_rows and 0 not in h.coord._host_spec_dirty_rows
    # Committing row 1 uses D2H fallback and clears row 1 from _host_spec_dirty_rows
    h.coord.commit_spec_accept_tokens([1], [1])
    assert 1 not in h.coord._host_spec_dirty_rows
    # Next normal eager verify + commit on row 1 runs with ZERO D2H syncs!
    h.coord.prepare_verify([1], padded_bs=1, in_capture=False, seq_lens=[h.pool.seq_lens[1]], num_draft_tokens=2)
    for l in range(L):
        h.coord.stash_draft_kv(
            l, h.coord.rows, torch.randn(1, 2, H, D), torch.randn(1, 2, H, D), q=torch.randn(1, 2, HQ, D)
        )
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", _forbid_sync)
        mp.setattr(torch.Tensor, "tolist", _forbid_sync)
        h.coord.commit_spec_accept_tokens([1], [2])
    # Direct stash on row 1 followed by release_request also clears dirty bit cleanly
    for l in range(L):
        h.coord.stash_draft_kv(l, custom_r, torch.randn(1, 1, H, D), torch.randn(1, 1, H, D), q=None)
    assert 1 in h.coord._host_spec_dirty_rows
    h.finish(1)
    assert 1 not in h.coord._host_spec_dirty_rows


@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("device_kind", ["cpu", "cuda"])
def test_head_dim_gt_256_multipass_append_decode_and_spec_commit(index_quant, device_kind):
    """D=320 > 256 exercises the multi-pass head-dim loop (`d = threadIdx.x; d < D; d += 256`) in
    both `append_decode_paged_hnd_kernel` (standard decode) and `append_spec_tokens_paged_hnd_kernel`
    (speculative commit), verifying upper channels `d >= 256` match exact CPU reference."""
    if device_kind == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU D=320 kernel test")
    dev = torch.device(device_kind)
    D_big, H_big, HQ_big, L_big, B_big = 320, 2, 4, 2, 4
    kv_dtype = torch.bfloat16 if device_kind == "cuda" else torch.float32
    cfg = OasisConfig(
        num_layers=L_big, num_q_heads=HQ_big, num_kv_heads=H_big, head_dim=D_big, block_size=B_big,
        max_seq_len=128, resident_tokens=8 * B_big, sink_blocks=1, local_blocks=3,
        transfer_cap_c=2, kv_dtype=kv_dtype, pcie_quant="int8", index_quant=index_quant,
        quest_alpha=0.25, batch_size=3,
    )
    pool_dev = OasisMHATokenToKVPool(cfg, num_pages=64, device=dev)
    pool_ref = OasisMHATokenToKVPool(cfg, num_pages=64, device="cpu")
    alloc_dev = OasisTokenToKVPoolAllocator(pool_dev.logical_size, kvcache=pool_dev)
    alloc_ref = OasisTokenToKVPoolAllocator(pool_ref.logical_size, kvcache=pool_ref)
    r2t_dev = torch.zeros((3, 128), dtype=torch.int64, device=dev)
    r2t_ref = torch.zeros((3, 128), dtype=torch.int64)
    coord_dev = OasisKVCoordinator(pool_dev, alloc_dev, r2t_dev, max_bs=3, max_draft_tokens=6)
    coord_ref = OasisKVCoordinator(pool_ref, alloc_ref, r2t_ref, max_bs=3, max_draft_tokens=6)

    W = cfg.resident_blocks
    gen = torch.Generator().manual_seed(3200)
    for r, S in ((0, 12 * B_big + 1), (1, 13 * B_big + 3)):
        pages = list(range(1 + r * W, 1 + (r + 1) * W))
        pool_dev.bind_request(r, pages)
        pool_ref.bind_request(r, pages)
        k = torch.randn((L_big, S, H_big, D_big), generator=gen).to(kv_dtype)
        v = torch.randn((L_big, S, H_big, D_big), generator=gen).to(kv_dtype)
        for l in range(L_big):
            pool_ref.commit_prefill_layer(l, r, k[l], v[l])
            pool_dev.commit_prefill_layer(l, r, k[l].to(dev), v[l].to(dev))
        pool_ref.seq_lens[r] = S
        pool_dev.seq_lens[r] = S
    if device_kind == "cuda" and cfg.pcie_quant == "int8":
        # PyTorch ATen CUDA `absmax / 127.0` multiplies by `1/127.0f` (1-ULP diff vs CPU `/ 127.0f`
        # during prefill quantization); align prefill host tier so every fused CUDA decode/spec/flush/gather
        # kernel is still verified bit-identically (`torch.equal`) against the CPU reference.
        pool_dev.host_k.copy_(pool_ref.host_k)
        pool_dev.host_v.copy_(pool_ref.host_v)
        pool_dev.host_k_scale.copy_(pool_ref.host_k_scale)
        pool_dev.host_v_scale.copy_(pool_ref.host_v_scale)

    # 1. Standard decode append with distinct signal in upper channels d >= 256
    rows = [0, 1]
    kd = torch.randn((L_big, 2, H_big, D_big), generator=gen).to(kv_dtype)
    vd = torch.randn((L_big, 2, H_big, D_big), generator=gen).to(kv_dtype)
    kd[..., 256:] += 5.0
    vd[..., 256:] -= 5.0
    pos_list = [pool_ref.seq_lens[r] for r in rows]
    coord_ref.prepare_decode(rows, [p + 1 for p in pos_list], padded_bs=2)
    coord_dev.prepare_decode(rows, [p + 1 for p in pos_list], padded_bs=2)
    for l in range(L_big):
        pool_ref.append_decode_tokens(l, coord_ref.rows, coord_ref.positions, kd[l], vd[l])
        pool_dev.append_decode_tokens(l, coord_dev.rows, coord_dev.positions, kd[l].to(dev), vd[l].to(dev))

    # 2. Multi-token speculative commit across block boundary with distinct signal in d >= 256
    T = 6
    ks = torch.randn((L_big, 2, T, H_big, D_big), generator=gen).to(kv_dtype)
    vs = torch.randn((L_big, 2, T, H_big, D_big), generator=gen).to(kv_dtype)
    qs = torch.randn((L_big, 2, T, HQ_big, D_big), generator=gen).to(kv_dtype)
    ks[..., 256:] -= 7.0
    vs[..., 256:] += 7.0
    coord_ref.prepare_verify(rows, padded_bs=2, seq_lens=[pool_ref.seq_lens[r] for r in rows], num_draft_tokens=T)
    coord_dev.prepare_verify(rows, padded_bs=2, seq_lens=[pool_dev.seq_lens[r] for r in rows], num_draft_tokens=T)
    for l in range(L_big):
        coord_ref.stash_draft_kv(l, coord_ref.rows, ks[l], vs[l], q=qs[l])
        coord_dev.stash_draft_kv(l, coord_dev.rows, ks[l].to(dev), vs[l].to(dev), q=qs[l].to(dev))
    coord_ref.commit_spec_accept_tokens(rows, [5, 3])
    coord_dev.commit_spec_accept_tokens(rows, [5, 3])
    coord_dev.wait_all()
    if device_kind == "cuda":
        torch.cuda.synchronize()

    for l in range(L_big):
        assert torch.equal(pool_dev.k_buffer[l].cpu(), pool_ref.k_buffer[l])
        assert torch.equal(pool_dev.v_buffer[l].cpu(), pool_ref.v_buffer[l])
        # Confirm upper channels d >= 256 actually received the non-zero tail writes!
        assert float(pool_dev.k_buffer[l][:, :, :, 256:].abs().max().item()) > 4.0
    if index_quant == "int8":
        assert torch.equal(pool_dev._tail_k_min.cpu(), pool_ref._tail_k_min)
        assert torch.equal(pool_dev._tail_k_max.cpu(), pool_ref._tail_k_max)
        assert torch.equal(pool_dev.k_min.cpu(), pool_ref.k_min)
        assert torch.equal(pool_dev.k_max.cpu(), pool_ref.k_max)
        assert torch.equal(pool_dev.k_min_scale.cpu(), pool_ref.k_min_scale)
        assert torch.equal(pool_dev.k_max_scale.cpu(), pool_ref.k_max_scale)
    else:
        assert torch.equal(pool_dev.k_min.cpu(), pool_ref.k_min)
        assert torch.equal(pool_dev.k_max.cpu(), pool_ref.k_max)
    pool_dev.verify_invariants(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused all-layers spec commit kernel test")
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_fused_spec_commit_parity_heterogeneous_multiblock_and_launch_count(index_quant, pcie_quant):
    """Real CUDA kernel test: 1-launch all-layers `append_spec_tokens_paged_hnd` + 1-launch all-layers
    `flush_rotate_zero_rebind_paged_hnd_all_layers` match CPU reference bit-identically across
    heterogeneous accept_lens `[0, 1, 2, 4]` and `T > B` multi-block crossings with poisoned rejected drafts."""
    dev = torch.device("cuda")
    n_layers, b_sz, t_max = 4, 4, 11
    cfg = make_cfg(
        pcie_quant=pcie_quant, index_quant=index_quant, kv_dtype=torch.bfloat16, quest_alpha=0.25,
        num_layers=n_layers, block_size=b_sz, resident_tokens=8 * b_sz,
    )
    pool_gpu = OasisMHATokenToKVPool(cfg, num_pages=160, device=dev)
    pool_cpu = OasisMHATokenToKVPool(cfg, num_pages=160, device="cpu")
    alloc_gpu = OasisTokenToKVPoolAllocator(pool_gpu.logical_size, kvcache=pool_gpu)
    alloc_cpu = OasisTokenToKVPoolAllocator(pool_cpu.logical_size, kvcache=pool_cpu)
    r2t_gpu = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64, device=dev)
    r2t_cpu = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64)
    coord_gpu = OasisKVCoordinator(pool_gpu, alloc_gpu, r2t_gpu, max_bs=6, max_draft_tokens=t_max)
    coord_cpu = OasisKVCoordinator(pool_cpu, alloc_cpu, r2t_cpu, max_bs=6, max_draft_tokens=t_max)

    W = cfg.resident_blocks
    gen = torch.Generator().manual_seed(9911)
    init_lens = {
        0: 12 * b_sz,          # sparse aligned (accept 0 in round 1)
        1: 12 * b_sz + 1,      # sparse offset 1 (accept 2 non-crossing)
        2: W * b_sz - 1,       # dense -> sparse transition
        3: 13 * b_sz + 3,      # sparse offset B-1 (accept 10 across 3 block boundaries!)
    }
    for r, S in init_lens.items():
        pages = list(range(1 + r * W, 1 + (r + 1) * W))
        pool_gpu.bind_request(r, pages)
        pool_cpu.bind_request(r, pages)
        k = torch.randn((n_layers, S, H, D), generator=gen).to(torch.bfloat16)
        v = torch.randn((n_layers, S, H, D), generator=gen).to(torch.bfloat16)
        for l in range(n_layers):
            pool_cpu.commit_prefill_layer(l, r, k[l], v[l])
            pool_gpu.commit_prefill_layer(l, r, k[l].to(dev), v[l].to(dev))
        pool_cpu.seq_lens[r] = S
        pool_gpu.seq_lens[r] = S
    if pcie_quant == "int8":
        # Align prefill host tier (eliminates ATen CPU-vs-CUDA `absmax / 127.0` 1-ULP tie in prefill)
        # while verifying every fused CUDA spec-commit, all-layers INT8 flush, and UVA gather bit-identically.
        pool_gpu.host_k.copy_(pool_cpu.host_k)
        pool_gpu.host_v.copy_(pool_cpu.host_v)
        pool_gpu.host_k_scale.copy_(pool_cpu.host_k_scale)
        pool_gpu.host_v_scale.copy_(pool_cpu.host_v_scale)

    # Instrument real CUDA extension launch counters
    ext = pool_gpu._uva_ext
    assert ext is not None
    counts = {"spec": 0, "boundary_all": 0}
    orig_spec = ext.append_spec_tokens_paged_hnd
    orig_bnd = ext.flush_rotate_zero_rebind_paged_hnd_all_layers

    def _wrap_spec(*args, **kwargs):
        counts["spec"] += 1
        return orig_spec(*args, **kwargs)

    def _wrap_bnd(*args, **kwargs):
        counts["boundary_all"] += 1
        return orig_bnd(*args, **kwargs)

    ext.append_spec_tokens_paged_hnd = _wrap_spec  # type: ignore[method-assign]
    ext.flush_rotate_zero_rebind_paged_hnd_all_layers = _wrap_bnd  # type: ignore[method-assign]
    try:
        rows = [0, 1, 2, 3]
        # Round 1: Non-crossing heterogeneous [0, 2, 1, 1] -> MUST be 1 single spec launch & 0 boundary launches!
        T1 = 4
        k1 = torch.randn((n_layers, 4, T1, H, D), generator=gen).to(torch.bfloat16)
        v1 = torch.randn((n_layers, 4, T1, H, D), generator=gen).to(torch.bfloat16)
        q1 = torch.randn((n_layers, 4, T1, HQ, D), generator=gen).to(torch.bfloat16)
        acc1 = [0, 2, 1, 1]
        for i, n_acc in enumerate(acc1):
            if n_acc < T1:
                k1[:, i, n_acc:] = 1.0e4
                v1[:, i, n_acc:] = -1.0e4
        coord_cpu.prepare_verify(rows, padded_bs=4, seq_lens=[pool_cpu.seq_lens[r] for r in rows], num_draft_tokens=T1)
        coord_gpu.prepare_verify(rows, padded_bs=4, seq_lens=[pool_gpu.seq_lens[r] for r in rows], num_draft_tokens=T1)
        for l in range(n_layers):
            coord_cpu.stash_draft_kv(l, coord_cpu.rows, k1[l], v1[l], q=q1[l])
            coord_gpu.stash_draft_kv(l, coord_gpu.rows, k1[l].to(dev), v1[l].to(dev), q=q1[l].to(dev))
        coord_cpu.commit_spec_accept_tokens(rows, acc1)
        coord_gpu.commit_spec_accept_tokens(rows, acc1)
        coord_gpu.wait_all()
        torch.cuda.synchronize()
        assert counts["spec"] == 1 and counts["boundary_all"] == 0

        # Round 2: Multi-block crossing T=11 > B=4 with heterogeneous [0, 1, 2, 10] + poisoned rejected slots
        T2 = 11
        k2 = torch.randn((n_layers, 4, T2, H, D), generator=gen).to(torch.bfloat16)
        v2 = torch.randn((n_layers, 4, T2, H, D), generator=gen).to(torch.bfloat16)
        q2 = torch.randn((n_layers, 4, T2, HQ, D), generator=gen).to(torch.bfloat16)
        acc2 = [0, 1, 2, 10]
        for i, n_acc in enumerate(acc2):
            if n_acc < T2:
                k2[:, i, n_acc:] = 1.0e4
                v2[:, i, n_acc:] = -1.0e4
        coord_cpu.prepare_verify(rows, padded_bs=4, seq_lens=[pool_cpu.seq_lens[r] for r in rows], num_draft_tokens=T2)
        coord_gpu.prepare_verify(rows, padded_bs=4, seq_lens=[pool_gpu.seq_lens[r] for r in rows], num_draft_tokens=T2)
        for l in range(n_layers):
            coord_cpu.stash_draft_kv(l, coord_cpu.rows, k2[l], v2[l], q=q2[l])
            coord_gpu.stash_draft_kv(l, coord_gpu.rows, k2[l].to(dev), v2[l].to(dev), q=q2[l].to(dev))
        spec_before = counts["spec"]
        bnd_before = counts["boundary_all"]
        coord_cpu.commit_spec_accept_tokens(rows, acc2)
        coord_gpu.commit_spec_accept_tokens(rows, acc2)
        coord_gpu.wait_all()
        torch.cuda.synchronize()
        # Row 3 starts at 14*B (offset 0) and commits 10 tokens across blks 14, 15, 16 -> 3 segments & 3 all-layer boundary launches
        assert counts["spec"] - spec_before == 3
        assert counts["boundary_all"] - bnd_before == 3
    finally:
        ext.append_spec_tokens_paged_hnd = orig_spec  # type: ignore[method-assign]
        ext.flush_rotate_zero_rebind_paged_hnd_all_layers = orig_bnd  # type: ignore[method-assign]

    pool_gpu.verify_invariants(rows)
    assert pool_gpu.seq_lens[:4] == pool_cpu.seq_lens[:4]
    assert torch.equal(pool_gpu.gpu_to_cpu[:, : 4 * H].cpu(), pool_cpu.gpu_to_cpu[:, : 4 * H])
    assert torch.equal(pool_gpu.cpu_to_gpu[:, : 4 * H].cpu(), pool_cpu.cpu_to_gpu[:, : 4 * H])
    for l in range(n_layers):
        torch.testing.assert_close(pool_gpu.k_buffer[l].cpu(), pool_cpu.k_buffer[l], atol=0, rtol=0)
        torch.testing.assert_close(pool_gpu.v_buffer[l].cpu(), pool_cpu.v_buffer[l], atol=0, rtol=0)
    if index_quant == "int8":
        assert float(pool_gpu._tail_k_min[:, : 4 * H].abs().max().item()) < 100.0
        assert float(pool_gpu._tail_k_max[:, : 4 * H].abs().max().item()) < 100.0
        assert float(pool_gpu.k_min_scale[:, : 4 * H].abs().max().item()) < 10.0
        assert float(pool_gpu.k_max_scale[:, : 4 * H].abs().max().item()) < 10.0
        torch.testing.assert_close(pool_gpu._tail_k_min[:, : 4 * H].cpu(), pool_cpu._tail_k_min[:, : 4 * H], atol=0, rtol=0)
        torch.testing.assert_close(pool_gpu._tail_k_max[:, : 4 * H].cpu(), pool_cpu._tail_k_max[:, : 4 * H], atol=0, rtol=0)
        for r in rows:
            hs = slice(r * H, (r + 1) * H)
            n_full = (pool_cpu.seq_lens[r] - 1) // b_sz
            for blk in range(max(0, n_full - 3), n_full):
                assert torch.equal(pool_gpu.k_min[:, hs, blk].cpu(), pool_cpu.k_min[:, hs, blk])
                assert torch.equal(pool_gpu.k_max[:, hs, blk].cpu(), pool_cpu.k_max[:, hs, blk])
                torch.testing.assert_close(pool_gpu.k_min_scale[:, hs, blk].cpu(), pool_cpu.k_min_scale[:, hs, blk], atol=0, rtol=0)
                torch.testing.assert_close(pool_gpu.k_max_scale[:, hs, blk].cpu(), pool_cpu.k_max_scale[:, hs, blk], atol=0, rtol=0)
    else:
        assert float(pool_gpu.k_min[:, : 4 * H].abs().max().item()) < 100.0
        assert float(pool_gpu.k_max[:, : 4 * H].abs().max().item()) < 100.0
        torch.testing.assert_close(pool_gpu.k_min[:, : 4 * H].cpu(), pool_cpu.k_min[:, : 4 * H], atol=0, rtol=0)
        torch.testing.assert_close(pool_gpu.k_max[:, : 4 * H].cpu(), pool_cpu.k_max[:, : 4 * H], atol=0, rtol=0)

    # Isolated GPU timing sanity check: Qwen3.8-27B-like non-crossing 1-launch commit (L=16, B=16, bs=16, T=4)
    if index_quant == "int8" and pcie_quant == "int8":
        cfg_t = OasisConfig(
            num_layers=16, num_q_heads=24, num_kv_heads=4, head_dim=256, block_size=16,
            max_seq_len=256, resident_tokens=128, sink_blocks=2, local_blocks=2,
            transfer_cap_c=2, kv_dtype=torch.bfloat16, index_quant="int8", pcie_quant="int8",
            batch_size=16, lazy_cpu_alloc=True,
        )
        p_t = OasisMHATokenToKVPool(cfg_t, num_pages=144, device=dev)
        for r in range(16):
            p_t.bind_request(r, list(range(1 + r * 8, 1 + (r + 1) * 8)))
            p_t.seq_lens[r] = 160
        sk_t = torch.randn((16, 17, 4, 4, 256), dtype=torch.bfloat16, device=dev)
        sv_t = torch.randn_like(sk_t)
        r_d = torch.arange(16, dtype=torch.int64, device=dev)
        p0_d = torch.full((16,), 161, dtype=torch.int64, device=dev)
        t0_d = torch.zeros((16,), dtype=torch.int64, device=dev)
        cnt_d = torch.tensor([1, 2, 3, 4] * 4, dtype=torch.int64, device=dev)
        # Warmup
        p_t.append_spec_segments(sk_t, sv_t, list(range(16)), [161] * 16, [0] * 16, [1, 2, 3, 4] * 4,
                                 seg_rows_dev=r_d, seg_pos0_dev=p0_d, seg_t0_dev=t0_d, seg_cnt_dev=cnt_d)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(20):
            p_t.append_spec_segments(sk_t, sv_t, list(range(16)), [161] * 16, [0] * 16, [1, 2, 3, 4] * 4,
                                     seg_rows_dev=r_d, seg_pos0_dev=p0_d, seg_t0_dev=t0_d, seg_cnt_dev=cnt_d)
        ev1.record()
        torch.cuda.synchronize()
        avg_ms = ev0.elapsed_time(ev1) / 20.0
        assert avg_ms < 5.0, f"fused 1-launch 16-layer spec commit unexpectedly slow: {avg_ms:.3f} ms"


# ======================================================================================
# Milestone 3: CUDA-Graph-Safe Lazy Host Slabs (PinnedSlabAllocator + host_chunk_ptrs)
# ======================================================================================

@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_lazy_host_slabs_bit_exact_parity_prefill_decode_spec_gather(index_quant, pcie_quant):
    """Bit-exact parity between eager host tier (`lazy_cpu_alloc=False`) and lazy packed slabs
    (`lazy_cpu_alloc=True`, `cpu_chunk_blocks=4`) across chunked prefill, multi-chunk decode,
    UVA gather / lookahead prefetch, and speculative verify + multi-block/multi-chunk commit."""
    c_blk = 4  # 16 tokens/slab at B=4 -> forces frequent chunk crossings
    gen_e = torch.Generator().manual_seed(301)
    gen_l = torch.Generator().manual_seed(301)
    h_eager = Harness(
        pcie_quant=pcie_quant, index_quant=index_quant, reference=False, max_draft=6,
        lazy_cpu_alloc=False, cpu_chunk_blocks=c_blk, quest_alpha=0.25,
    )
    h_lazy = Harness(
        pcie_quant=pcie_quant, index_quant=index_quant, reference=False, max_draft=6,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk, quest_alpha=0.25,
    )
    assert h_eager.pool.host_k is not None
    assert h_lazy.pool.host_k is None and h_lazy.pool.host_v is None
    assert h_lazy.pool.host_chunk_ptrs is not None
    assert tuple(h_lazy.pool.host_chunk_ptrs.shape) == (L, ROWS + 1, MAX_CTX // (B * c_blk))
    assert h_lazy.pool.allocated_host_slabs == 0

    # 1. Chunked & single-shot prefills covering dense, dense->sparse, and sparse multi-chunk regimes.
    for hh, g in ((h_eager, gen_e), (h_lazy, gen_l)):
        o0, _, _, _ = hh.prefill(0, 14, gen=g)              # dense (4 blks = 1 chunk)
        o1, _, _, _ = hh.prefill(1, 45, chunks=[17, 28], gen=g)  # sparse (12 blks = 3 chunks)
        o2, _, _, _ = hh.prefill(2, 29, gen=g)              # dense -> crosses into sparse & chunk 2
        o3, _, _, _ = hh.prefill(3, 90, gen=g)              # sparse (23 blks = 6 chunks)
        if hh is h_eager:
            eager_prefill = (o0, o1, o2, o3)
        else:
            lazy_prefill = (o0, o1, o2, o3)
    for oe, ol in zip(eager_prefill, lazy_prefill):
        for l in range(L):
            assert torch.equal(oe[l], ol[l])

    # Expected allocated chunks after prefill: 1 + 3 + 2 + 6 = 12 chunks -> 12 * L slabs.
    assert h_lazy.pool.allocated_host_slabs == (1 + 3 + 2 + 6) * L

    # 2. Decode 20 steps (5 full blocks -> crosses multiple C_blk=4 chunk boundaries + padded batch).
    rows = [0, 1, 2, 3]
    for step in range(20):
        oe, _ = h_eager.decode_step(rows, gen=gen_e, padded_bs=6)
        ol, _ = h_lazy.decode_step(rows, gen=gen_l, padded_bs=6)
        for l in range(L):
            assert torch.equal(oe[l], ol[l]), f"decode mismatch step={step} layer={l}"

    # 3. Speculative verify + commit crossing BOTH a block boundary AND a C_blk=4 chunk boundary!
    T = 6
    ks_e = torch.randn(L, len(rows), T, H, D, generator=gen_e)
    vs_e = torch.randn(L, len(rows), T, H, D, generator=gen_e)
    qs_e = torch.randn(L, len(rows), T, HQ, D, generator=gen_e)
    ks_l = torch.randn(L, len(rows), T, H, D, generator=gen_l)
    vs_l = torch.randn(L, len(rows), T, H, D, generator=gen_l)
    qs_l = torch.randn(L, len(rows), T, HQ, D, generator=gen_l)
    assert torch.equal(ks_e, ks_l) and torch.equal(vs_e, vs_l) and torch.equal(qs_e, qs_l)
    accepts = [5, 6, 4, 3]
    for i, n_acc in enumerate(accepts):
        if n_acc < T:
            ks_e[:, i, n_acc:] = 999.0
            vs_e[:, i, n_acc:] = -999.0
            ks_l[:, i, n_acc:] = 999.0
            vs_l[:, i, n_acc:] = -999.0

    for hh, ks, vs, qs in ((h_eager, ks_e, vs_e, qs_e), (h_lazy, ks_l, vs_l, qs_l)):
        fb_v = SimpleNamespace(
            forward_mode=Mode("verify"), batch_size=len(rows),
            req_pool_indices=torch.tensor(rows),
            seq_lens_cpu=torch.tensor([hh.pool.seq_lens[r] for r in rows]),
        )
        hh.backend.init_forward_metadata(fb_v)
        outs_v = [
            hh.backend.forward_extend(
                qs[l].reshape(len(rows) * T, HQ * D),
                ks[l].reshape(len(rows) * T, H * D),
                vs[l].reshape(len(rows) * T, H * D),
                layer_obj(l),
                fb_v,
            )
            for l in range(L)
        ]
        hh.coord.commit_spec_accept_tokens(rows, accepts)
        if hh is h_eager:
            ver_e = outs_v
        else:
            ver_l = outs_v
    for l in range(L):
        assert torch.equal(ver_e[l], ver_l[l])

    # One more decode step after spec commit (exercises lookahead gathered from newly-committed chunks).
    oe_post, _ = h_eager.decode_step(rows, gen=gen_e, padded_bs=6)
    ol_post, _ = h_lazy.decode_step(rows, gen=gen_l, padded_bs=6)
    for l in range(L):
        assert torch.equal(oe_post[l], ol_post[l])

    # 4. Bit-exact GPU + metadata + host-tier block parity across all rows and layers.
    pe, pl = h_eager.pool, h_lazy.pool
    assert pe.seq_lens == pl.seq_lens
    assert torch.equal(pe.gpu_to_cpu, pl.gpu_to_cpu)
    assert torch.equal(pe.cpu_to_gpu, pl.cpu_to_gpu)
    assert torch.equal(pe.last_selected_step, pl.last_selected_step)
    assert torch.equal(pe.k_min, pl.k_min) and torch.equal(pe.k_max, pl.k_max)
    if index_quant == "int8":
        assert torch.equal(pe.k_min_scale, pl.k_min_scale)
        assert torch.equal(pe.k_max_scale, pl.k_max_scale)
        assert torch.equal(pe._tail_k_min, pl._tail_k_min)
        assert torch.equal(pe._tail_k_max, pl._tail_k_max)
    for l in range(L):
        assert torch.equal(pe.k_buffer[l], pl.k_buffer[l])
        assert torch.equal(pe.v_buffer[l], pl.v_buffer[l])
        for r in rows:
            # Verify every flushed/prefilled block in the host tier matches bit-for-bit.
            n_full = (pe.seq_lens[r] - 1) // B
            for blk in range(n_full):
                ek, ev, eks, evs = pe.read_host_block(l, r, blk)
                lk, lv, lks, lvs = pl.read_host_block(l, r, blk)
                assert torch.equal(ek, lk), f"host K mismatch l={l} r={r} blk={blk}"
                assert torch.equal(ev, lv), f"host V mismatch l={l} r={r} blk={blk}"
                if pcie_quant == "int8":
                    assert torch.equal(eks, lks) and torch.equal(evs, lvs)
    pl.verify_invariants()


def test_lazy_host_slabs_ram_savings_and_build_config():
    """16 rows with max_ctx=2048 where only 2 rows have 256 tokens allocates only the needed slabs."""
    import json
    from integrations.sglang.oasiskv_memory_pool import build_oasiskv_pool

    n_rows, max_ctx, blk_sz, c_blk, n_layers = 16, 2048, 16, 4, 2
    h_kv, h_q, d_head = 2, 4, 32
    cfg_json = json.dumps({
        "resident_tokens": 8 * blk_sz,
        "sink_blocks": 1,
        "local_blocks": 3,
        "transfer_cap_c": 2,
        "pcie_quant": "int8",
        "lazy_host_slabs": True,
        "host_chunk_blocks": c_blk,
    })
    pool = build_oasiskv_pool(
        max_total_num_tokens=64 * blk_sz,
        page_size=blk_sz,
        kv_dtype=torch.bfloat16,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=d_head,
        num_layers=n_layers,
        start_layer=0,
        max_context_len=max_ctx,
        num_rows=n_rows,
        device="cpu",
        config_json=cfg_json,
    )
    assert pool.lazy_host_slabs is True
    assert pool.host_chunk_blocks == c_blk
    assert pool.host_k is None and pool.host_v is None
    assert pool.allocated_host_slabs == 0
    assert pool.slab_allocator is not None
    assert pool.slab_allocator.provisioned_slabs == 0

    # Eager capacity would be (n_rows + 1) * (max_ctx // (blk_sz * c_blk)) * n_layers = 17 * 32 * 2 = 1088 slabs!
    eager_slabs = (n_rows + 1) * (max_ctx // (blk_sz * c_blk)) * n_layers
    eager_bytes = eager_slabs * pool.slab_allocator.slab_bytes

    W = pool.cfg.resident_blocks
    gen = torch.Generator().manual_seed(404)
    for r in (2, 11):
        pool.bind_request(r, list(range(1 + r * W, 1 + (r + 1) * W)) if r == 2 else list(range(1 + W, 1 + 2 * W)))
        k = torch.randn((n_layers, 256, h_kv, d_head), generator=gen).to(torch.bfloat16)
        v = torch.randn((n_layers, 256, h_kv, d_head), generator=gen).to(torch.bfloat16)
        for l in range(n_layers):
            pool.commit_prefill_layer(l, r, k[l], v[l])
        pool.seq_lens[r] = 256

    # 256 tokens = 16 blocks = 4 chunks per row -> 2 rows * 4 chunks * 2 layers = 16 slabs (vs 1088 eager!)
    expected_slabs = 2 * (256 // (blk_sz * c_blk)) * n_layers
    assert pool.allocated_host_slabs == expected_slabs
    assert pool.slab_allocator.bytes_allocated * 60 < eager_bytes
    assert pool.slab_allocator.bytes_provisioned * 30 < eager_bytes


def test_lazy_host_slabs_recycling_reuse_zero_leaks_and_warmup_invariance():
    """Releasing rows recycles slabs with zero leaks, reuses free-stack slabs without growing
    superblocks, and capture-time warmup leaves live rows and slab counts invariant."""
    c_blk = 4
    h = Harness(
        pcie_quant="int8", index_quant="int8", reference=False,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"slabs_per_superblock": 8},
    )
    pool = h.pool
    assert pool.slab_allocator is not None
    gen = torch.Generator().manual_seed(505)

    h.prefill(0, 60, gen=gen)   # 15 blks -> 4 chunks -> 8 slabs
    h.prefill(2, 40, gen=gen)   # 10 blks -> 3 chunks -> 6 slabs
    for _ in range(10):
        h.decode_step([0, 2], gen=gen)
    slabs_live = pool.allocated_host_slabs
    assert slabs_live > 0
    superblocks_peak = pool.slab_allocator.num_superblocks

    # Warmup capture invariance on lazy pool: must leave slab counts, host_chunk_ptrs, and live rows untouched.
    before = h.state()
    bs = 4
    fb = SimpleNamespace(
        forward_mode=Mode("decode"), batch_size=bs, real_batch_size=bs,
        req_pool_indices=torch.zeros(bs, dtype=torch.int64),
        seq_lens_cpu=torch.ones(bs, dtype=torch.int64),
    )
    h.backend.init_forward_metadata_out_graph(fb, in_capture=True)
    h.backend.init_forward_metadata_in_graph(fb)
    wg = torch.Generator().manual_seed(99)
    for _ in range(2):
        for l in range(L):
            h.backend.forward_decode(
                torch.randn(bs, HQ * D, generator=wg),
                torch.randn(bs, H * D, generator=wg),
                torch.randn(bs, H * D, generator=wg),
                layer_obj(l),
                fb,
            )
    assert pool.allocated_host_slabs == slabs_live
    h.backend.on_after_cuda_graph_warmup()
    assert_state_equal(h.state(), before)
    assert pool.allocated_host_slabs == slabs_live

    # Release row 0: host_chunk_ptrs[:, 0, :] resets to dummy_ptr and slabs queue for deferred recycle.
    h.finish(0)
    assert torch.all(pool.host_chunk_ptrs[:, 0, :] == pool._dummy_slab_ptr_i64)
    assert pool.pending_recycle_slabs > 0
    h.coord.move_ready_reqs()
    assert pool.pending_recycle_slabs == 0
    assert pool.allocated_host_slabs < slabs_live

    # Release row 2 and reclaim -> zero leaked slabs!
    h.finish(2)
    h.coord.move_ready_reqs()
    assert pool.allocated_host_slabs == 0
    assert pool.pending_recycle_slabs == 0

    # Reuse rows 0 and 2 for new requests: slabs come straight off the free stack (zero new superblocks!).
    h.prefill(0, 48, gen=gen)
    h.prefill(2, 36, gen=gen)
    for _ in range(6):
        h.decode_step([0, 2], gen=gen)
    assert pool.slab_allocator.num_superblocks == superblocks_peak
    pool.verify_invariants()

    for r in list(h.reqs):
        h.finish(r)
    h.coord.move_ready_reqs()
    assert pool.allocated_host_slabs == 0
    assert pool.pending_recycle_slabs == 0
    assert h.alloc.available_size() == h.alloc.size_full


def test_lazy_host_slabs_host_ram_backpressure_cap():
    """`max_host_slabs` / `host_ram_gb` caps `free_host_tokens()`, `available_size()`, and `alloc_extend`."""
    c_blk = 4  # 4 blocks * B=4 = 16 tokens/chunk, L=2 -> 2 slabs/chunk
    # Cap at 12 slabs = 6 chunks = 96 tokens total host capacity.
    h = Harness(
        pcie_quant="int8", reference=False, num_pages=80,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 12, "slabs_per_superblock": 4},
    )
    pool, alloc = h.pool, h.alloc
    assert pool.has_host_slab_cap is True
    assert pool.max_host_tokens() == 96
    assert pool.free_host_tokens() == 96
    assert alloc.size_full == 96
    assert alloc.available_size() == 96

    gen = torch.Generator().manual_seed(606)
    h.prefill(0, 48, gen=gen)  # 12 blocks = 3 chunks = 6 slabs -> 3 chunks (48 tokens) free
    assert pool.allocated_host_slabs == 6
    assert pool.free_host_tokens() == 48
    assert alloc.available_size() == 48

    # Requesting 64 tokens (4 chunks = 8 slabs > 6 remaining) is refused cleanly instead of OOM-killing.
    refused = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([64]), torch.tensor([64]),
        torch.tensor([-1]), 64,
    )
    assert refused is None
    assert pool.allocated_host_slabs == 6

    # Direct over-allocation via ensure_host_chunk raises MemoryError cleanly without corrupting state.
    h.prefill(1, 48, gen=gen)  # fills remaining 6 slabs (12/12 used)
    assert pool.allocated_host_slabs == 12
    assert pool.free_host_tokens() == 0
    assert alloc.available_size() == 0
    with pytest.raises(MemoryError):
        pool.ensure_host_chunk(2, 0)
    assert pool.allocated_host_slabs == 12

    # Release row 0 -> available_size() reclaims recycled slabs and restores 48 tokens of headroom!
    h.finish(0)
    assert alloc.available_size() == 48
    assert pool.free_host_tokens() == 48
    h.finish(1)
    assert alloc.available_size() == 96
    assert pool.allocated_host_slabs == 0

    # Confirm host_ram_gb converts cleanly to a finite max_slabs cap.
    cfg_gb = make_cfg("int8", lazy_cpu_alloc=True, cpu_chunk_blocks=4)
    p_gb = OasisMHATokenToKVPool(cfg_gb, num_pages=32, host_ram_gb=0.0001)
    assert p_gb.slab_allocator is not None and p_gb.slab_allocator.max_slabs is not None
    expected_cap = int(0.0001 * (1024 ** 3)) // p_gb.slab_allocator.slab_bytes
    assert p_gb.slab_allocator.max_slabs == expected_cap


def test_pinned_slab_pow2_superblock_packing_and_live_mem_guard(monkeypatch):
    """Verify M2 pow2 superblock packing (avoids ~2x PyTorch CachingHostAllocator bloat),
    M3 live MemAvailable admission cap, and L2 `_grow(0)` no-op."""
    import integrations.sglang.oasiskv_memory_pool as mp

    # Qwen3.8-27B INT8 slab: H=4, c_blk=64, B=16, D=256 -> 2,129,920 B (~2.03125 MiB).
    # 32 slabs = 65.0 MiB -> PyTorch rounds up to 128 MiB (1.97x waste).
    # Auto-fit packs 31 slabs = 62.97 MiB <= 64 MiB (1.02x, saving ~48% real pinned RAM!).
    _, _, _, _, _, _, slab_bytes = mp._compute_slab_layout(4, 64, 16, 256, torch.bfloat16, "int8")
    assert mp._pow2_ceil(32 * slab_bytes) == 128 * 1024 * 1024
    fitted = mp._fit_pow2_superblock_slabs(32, slab_bytes)
    assert fitted == 31
    assert mp._pow2_ceil(fitted * slab_bytes) == 64 * 1024 * 1024

    # Live MemAvailable guard: simulate tiny available host RAM and verify both
    # `available_slabs()` backpressure and `_grow()` refusal (and `_grow(0)` no-op).
    alloc = mp.PinnedSlabAllocator(
        num_kv_heads=2, chunk_blocks=4, block_size=4, head_dim=32,
        kv_dtype=torch.float32, pcie_quant="int8", pin_memory=False,
        max_slabs=100, slabs_per_superblock=8,
    )
    alloc._grow(0)
    assert alloc.provisioned_slabs == 0

    # Pretend pin_memory=True for accounting tests without calling CUDA driver on CPU box.
    alloc.pin_memory = True
    monkeypatch.setattr(mp, "_host_os_reserve_bytes", lambda: 1024 * 1024)
    monkeypatch.setattr(mp, "_read_host_mem_available_bytes", lambda: 1024 * 1024 + 2 * alloc.slab_bytes)
    alloc._mem_cache_avail = None
    assert alloc.available_slabs() == 2
    with pytest.raises(MemoryError, match="protect host OS"):
        alloc._grow(4)


@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_lazy_host_slabs_mock_fused_chunked_dispatch_cpu(pcie_quant):
    """Verify coordinator's fused chunked dispatch (`fused_select_and_gather_paged_hnd_*_chunked`)
    reads `host_chunk_ptrs` + `chunk_blk_shift` + offsets and matches unfused lazy path bit-identically."""
    from integrations.sglang.oasiskv_coordinator import batched_delta_select
    from oasiskv.pool import _dequantize_int8_per_token

    c_blk = 4
    gen_ref = torch.Generator().manual_seed(707)
    gen_fus = torch.Generator().manual_seed(707)
    h_ref = Harness(pcie_quant=pcie_quant, reference=False, lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk)
    h_fus = Harness(pcie_quant=pcie_quant, reference=False, lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk)

    # Give each slab a synthetic non-zero "UVA pointer" mapping back to its _HostSlab so the mock
    # kernel actually dereferences `host_chunk_ptrs[row, src_b >> shift]` just like the CUDA kernel!
    slab_by_ptr: dict[int, Any] = {}
    next_ptr = [0x10000000]
    raw_to_ptr: dict[int, int] = {}

    def _fake_dev_ptr(t: torch.Tensor) -> int:
        key = t.data_ptr()
        if key not in raw_to_ptr:
            raw_to_ptr[key] = next_ptr[0]
            next_ptr[0] += max(4096, t.numel() * t.element_size() + 4096)
        return raw_to_ptr[key]

    # Rebuild h_fus pool with synthetic dev_ptr_fn so host_chunk_ptrs stores real synthetic addresses.
    h_fus.pool.slab_allocator._dev_ptr_fn = _fake_dev_ptr
    h_fus.pool._dummy_slab = h_fus.pool.slab_allocator.alloc_dummy_slab()
    h_fus.pool._dummy_slab_ptr = h_fus.pool._dummy_slab.dev_ptr
    h_fus.pool._dummy_slab_ptr_i64 = h_fus.pool._dummy_slab_ptr
    h_fus.pool.host_chunk_ptrs.fill_(h_fus.pool._dummy_slab_ptr_i64)
    slab_by_ptr[h_fus.pool._dummy_slab_ptr] = h_fus.pool._dummy_slab

    orig_alloc = h_fus.pool.slab_allocator.alloc

    def _track_alloc(count: int = 1):
        slabs = orig_alloc(count)
        for s in slabs:
            slab_by_ptr[s.dev_ptr] = s
        return slabs

    h_fus.pool.slab_allocator.alloc = _track_alloc  # type: ignore[method-assign]

    calls = {"raw": 0, "int8": 0}

    class _MockChunkedExt:
        def _common(self, top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all, src_buf, dst_buf, val_buf,
                    block_table, host_chunk_ptrs_layer, chunk_blk_shift, off_v, off_ks, off_vs,
                    k_buf, v_buf, sink, lstart, step_buf, is_int8: bool):
            assert host_chunk_ptrs_layer.shape == (h_fus.pool.num_rows, h_fus.pool.num_chunks)
            assert chunk_blk_shift == h_fus.pool.chunk_blk_shift
            assert off_v == h_fus.pool.slab_allocator.off_v
            if is_int8:
                assert off_ks == h_fus.pool.slab_allocator.off_ks
                assert off_vs == h_fus.pool.slab_allocator.off_vs
            bs = rows.numel()
            r1, w = block_table.shape
            h_kv = g2c_all.size(0) // r1
            m = c2g_all.size(1)
            sc = torch.full((bs * h_kv, m), float("-inf"), dtype=torch.float32)
            sc.scatter_(1, top_b, top_v)
            g2c = g2c_all.view(r1, h_kv, w)[rows].reshape(bs * h_kv, w)
            c2g = c2g_all.view(r1, h_kv, m)[rows].reshape(bs * h_kv, m)
            lrs = lrs_all.view(r1, h_kv, w)[rows].reshape(bs * h_kv, w)
            src, dst, admit = batched_delta_select(sc, g2c, c2g, lrs, step_buf, sink, lstart, src_buf.size(1))
            g2c_all.view(r1, h_kv, w)[rows] = g2c.view(bs, h_kv, w)
            c2g_all.view(r1, h_kv, m)[rows] = c2g.view(bs, h_kv, m)
            lrs_all.view(r1, h_kv, w)[rows] = lrs.view(bs, h_kv, w)
            C = src.size(1)
            mask = (1 << chunk_blk_shift) - 1
            for bi in range(bs):
                r = int(rows[bi])
                for hi in range(h_kv):
                    bh = bi * h_kv + hi
                    for ci in range(C):
                        if not bool(admit[bh, ci]):
                            continue
                        sb = int(src[bh, ci])
                        ds = int(dst[bh, ci])
                        page = int(block_table[r, ds])
                        if page <= 0:
                            continue
                        c_id = sb >> chunk_blk_shift
                        c_loc = sb & mask
                        ptr = int(host_chunk_ptrs_layer[r, c_id])
                        assert ptr != h_fus.pool._dummy_slab_ptr, f"read unallocated chunk r={r} c_id={c_id}"
                        slab = slab_by_ptr[ptr]
                        if is_int8:
                            k_buf[page, hi] = _dequantize_int8_per_token(slab.k[hi, c_loc], slab.ks[hi, c_loc], k_buf.dtype)
                            v_buf[page, hi] = _dequantize_int8_per_token(slab.v[hi, c_loc], slab.vs[hi, c_loc], v_buf.dtype)
                        else:
                            k_buf[page, hi] = slab.k[hi, c_loc]
                            v_buf[page, hi] = slab.v[hi, c_loc]

        def fused_select_and_gather_paged_hnd_raw_chunked(
            self, top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all, src_buf, dst_buf, val_buf,
            block_table, host_chunk_ptrs_layer, chunk_blk_shift, off_v, k_buf, v_buf, sink, lstart, step_buf,
        ):
            calls["raw"] += 1
            self._common(
                top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all, src_buf, dst_buf, val_buf,
                block_table, host_chunk_ptrs_layer, chunk_blk_shift, off_v, 0, 0,
                k_buf, v_buf, sink, lstart, step_buf, is_int8=False,
            )

        def fused_select_and_gather_paged_hnd_int8_chunked(
            self, top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all, src_buf, dst_buf, val_buf,
            block_table, host_chunk_ptrs_layer, chunk_blk_shift, off_v, off_ks, off_vs,
            k_buf, v_buf, sink, lstart, step_buf,
        ):
            calls["int8"] += 1
            self._common(
                top_v, top_b, rows, active, g2c_all, c2g_all, lrs_all, src_buf, dst_buf, val_buf,
                block_table, host_chunk_ptrs_layer, chunk_blk_shift, off_v, off_ks, off_vs,
                k_buf, v_buf, sink, lstart, step_buf, is_int8=True,
            )

        def append_decode_paged_hnd(self, k_buf, v_buf, k_min, k_max, block_table, k_new, v_new, rows, positions, sink, tail):
            bs, h_kv, _d = k_new.shape
            b = k_buf.size(2)
            for i in range(bs):
                r = int(rows[i])
                p = int(positions[i])
                if r == block_table.size(0) - 1 and any(int(rows[j]) == r for j in range(i)):
                    continue
                blk, off = p // b, p % b
                slot = blk if blk < sink else tail
                page = int(block_table[r, slot])
                k_buf[page, :, off] = k_new[i]
                v_buf[page, :, off] = v_new[i]
                hs = slice(r * h_kv, (r + 1) * h_kv)
                if off == 0:
                    k_min[hs, blk] = k_new[i]
                    k_max[hs, blk] = k_new[i]
                else:
                    k_min[hs, blk] = torch.minimum(k_min[hs, blk], k_new[i])
                    k_max[hs, blk] = torch.maximum(k_max[hs, blk], k_new[i])

    h_fus.pool._uva_ext = _MockChunkedExt()
    for hh, g in ((h_ref, gen_ref), (h_fus, gen_fus)):
        hh.prefill(0, 60, gen=g)
        hh.prefill(2, 44, gen=g)

    steps = 12
    for _ in range(steps):
        o_ref, _ = h_ref.decode_step([0, 2], gen=gen_ref, padded_bs=4)
        o_fus, _ = h_fus.decode_step([0, 2], gen=gen_fus, padded_bs=4)
        for l in range(L):
            assert torch.equal(o_ref[l], o_fus[l])
    assert calls["int8" if pcie_quant == "int8" else "raw"] == steps * L
    assert calls["raw" if pcie_quant == "int8" else "int8"] == 0
    for l in range(L):
        assert torch.equal(h_ref.pool.k_buffer[l], h_fus.pool.k_buffer[l])
        assert torch.equal(h_ref.pool.v_buffer[l], h_fus.pool.v_buffer[l])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for lazy slab kernel + CUDAGraph tests")
@pytest.mark.parametrize("index_quant", ["none", "int8"])
@pytest.mark.parametrize("pcie_quant", ["none", "int8"])
def test_cuda_lazy_host_slabs_parity_and_cudagraph_capture_replay(index_quant, pcie_quant):
    """Real CUDA kernel test:
    1. Bit-exact parity between eager and lazy packed slabs across prefill, multi-chunk decode
       (`flush_rotate_zero_rebind_paged_hnd_all_layers_chunked` + `fused_select_and_gather_paged_hnd_*_chunked`),
       and speculative commit.
    2. `torch.cuda.CUDAGraph` capture BEFORE a new chunk is allocated, followed by replay AFTER
       allocating new chunk(s) out-of-graph via `ensure_host_chunk` — proving `host_chunk_ptrs`
       indirection is 100% CUDA-graph safe with zero re-capture and zero leaked slabs."""
    dev = torch.device("cuda")
    c_blk = 4  # 16 tokens/slab at B=4
    cfg_e = make_cfg(
        pcie_quant=pcie_quant, index_quant=index_quant, kv_dtype=torch.bfloat16,
        quest_alpha=0.25, lazy_cpu_alloc=False, cpu_chunk_blocks=c_blk,
    )
    cfg_l = make_cfg(
        pcie_quant=pcie_quant, index_quant=index_quant, kv_dtype=torch.bfloat16,
        quest_alpha=0.25, lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
    )
    pool_e = OasisMHATokenToKVPool(cfg_e, num_pages=120, device=dev)
    pool_l = OasisMHATokenToKVPool(cfg_l, num_pages=120, device=dev)
    alloc_e = OasisTokenToKVPoolAllocator(pool_e.logical_size, kvcache=pool_e)
    alloc_l = OasisTokenToKVPoolAllocator(pool_l.logical_size, kvcache=pool_l)
    r2t_e = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64, device=dev)
    r2t_l = torch.zeros((ROWS, MAX_CTX), dtype=torch.int64, device=dev)
    coord_e = OasisKVCoordinator(pool_e, alloc_e, r2t_e, max_bs=4, max_draft_tokens=6)
    coord_l = OasisKVCoordinator(pool_l, alloc_l, r2t_l, max_bs=4, max_draft_tokens=6)

    W = cfg_l.resident_blocks
    gen = torch.Generator().manual_seed(808)
    # Row 0 starts at S=40 (10 blocks -> chunks 0, 1, 2 allocated; chunk 3 NOT yet allocated!).
    # Row 1 starts at S=50 (13 blocks -> chunks 0..3 allocated).
    for r, S in ((0, 40), (1, 50)):
        pages_e = [alloc_e.free_phys_pages.pop(0) for _ in range(W)]
        pages_l = [alloc_l.free_phys_pages.pop(0) for _ in range(W)]
        assert pages_e == pages_l
        pool_e.bind_request(r, pages_e)
        pool_l.bind_request(r, pages_l)
        k = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16).to(dev)
        v = torch.randn((L, S, H, D), generator=gen).to(torch.bfloat16).to(dev)
        for l in range(L):
            pool_e.commit_prefill_layer(l, r, k[l], v[l])
            pool_l.commit_prefill_layer(l, r, k[l], v[l])
        pool_e.seq_lens[r] = S
        pool_l.seq_lens[r] = S

    assert pool_l.host_chunk_ptrs is not None
    assert torch.all(pool_l.host_chunk_ptrs[:, 0, 3] == pool_l._dummy_slab_ptr_i64)
    torch.cuda.synchronize()

    # Capture ONE CUDA graph for padded_bs=4 on the lazy pool BEFORE row 0 allocates chunk 3!
    padded_bs = 4
    static_k = torch.zeros((L, padded_bs, H, D), dtype=torch.bfloat16, device=dev)
    static_v = torch.zeros((L, padded_bs, H, D), dtype=torch.bfloat16, device=dev)
    static_q = torch.zeros((L, padded_bs, HQ, D), dtype=torch.bfloat16, device=dev)

    # Warmup (in_capture=True) + snapshot restore
    coord_l.prepare_decode([0, 1], [41, 51], padded_bs=padded_bs, in_capture=True)
    for l in range(L):
        pool_l.append_decode_tokens(l, coord_l.rows, coord_l.positions, static_k[l], static_v[l])
        coord_l.submit_lookahead(l, static_q[l])
    coord_l.restore_after_warmup()
    torch.cuda.synchronize()

    # Capture graph
    coord_l.prepare_decode([0, 1], [41, 51], padded_bs=padded_bs, in_capture=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for l in range(L):
            pool_l.append_decode_tokens(l, coord_l.rows, coord_l.positions, static_k[l], static_v[l])
            coord_l.submit_lookahead(l, static_q[l])
    coord_l.restore_after_warmup()
    torch.cuda.synchronize()

    # Replay the EXACT SAME captured graph for 20 steps: row 0 crosses from chunk 2 -> chunk 3 -> chunk 4!
    rows = [0, 1]
    for _step in range(20):
        kd = torch.randn((L, 2, H, D), generator=gen).to(torch.bfloat16).to(dev)
        vd = torch.randn((L, 2, H, D), generator=gen).to(torch.bfloat16).to(dev)
        qd = torch.randn((L, 2, HQ, D), generator=gen).to(torch.bfloat16).to(dev)
        next_lens = [pool_e.seq_lens[r] + 1 for r in rows]

        # Eager reference step
        coord_e.prepare_decode(rows, next_lens, padded_bs=padded_bs)
        for l in range(L):
            coord_e.wait_layer_ready(l)
            pool_e.append_decode_tokens(
                l, coord_e.rows, coord_e.positions,
                torch.cat([kd[l], torch.zeros((2, H, D), dtype=torch.bfloat16, device=dev)], dim=0),
                torch.cat([vd[l], torch.zeros((2, H, D), dtype=torch.bfloat16, device=dev)], dim=0),
            )
            coord_e.submit_lookahead(
                l, torch.cat([qd[l], torch.zeros((2, HQ, D), dtype=torch.bfloat16, device=dev)], dim=0)
            )
        coord_e.wait_all()

        # Lazy CUDA-graphed step: out-of-graph prepare_decode allocates chunks & updates host_chunk_ptrs,
        # then g.replay() executes the ALREADY-CAPTURED graph!
        coord_l.prepare_decode(rows, next_lens, padded_bs=padded_bs)
        static_k[:, :2].copy_(kd)
        static_v[:, :2].copy_(vd)
        static_q[:, :2].copy_(qd)
        static_k[:, 2:].zero_()
        static_v[:, 2:].zero_()
        static_q[:, 2:].zero_()
        g.replay()

    torch.cuda.synchronize()
    # Row 0 is now at 60 tokens (15 blocks -> chunks 0, 1, 2, 3 all allocated and populated!).
    assert torch.all(pool_l.host_chunk_ptrs[:, 0, 3] != pool_l._dummy_slab_ptr_i64)
    assert pool_e.seq_lens[:2] == pool_l.seq_lens[:2]
    assert torch.equal(pool_e.gpu_to_cpu[:, : 2 * H].cpu(), pool_l.gpu_to_cpu[:, : 2 * H].cpu())
    assert torch.equal(pool_e.cpu_to_gpu[:, : 2 * H].cpu(), pool_l.cpu_to_gpu[:, : 2 * H].cpu())
    for l in range(L):
        assert torch.equal(pool_e.k_buffer[l].cpu(), pool_l.k_buffer[l].cpu())
        assert torch.equal(pool_e.v_buffer[l].cpu(), pool_l.v_buffer[l].cpu())
    pool_l.verify_invariants(rows)

    # Release rows via coordinator -> event-deferred recycle -> zero leaked slabs!
    for r in rows:
        req = SimpleNamespace(rid=f"r{r}", kv=SimpleNamespace(req_pool_idx=r, kv_allocated_len=pool_l.seq_lens[r]), extend_end=pool_l.seq_lens[r])
        coord_l.release_request(req)
    torch.cuda.synchronize()
    coord_l.move_ready_reqs()
    assert pool_l.allocated_host_slabs == 0
    assert pool_l.pending_recycle_slabs == 0
    assert torch.all(pool_l.host_chunk_ptrs == pool_l._dummy_slab_ptr_i64)


def test_lazy_host_slabs_concurrent_cross_stream_upload_isolation():
    """H1: Interleaved chunk-pointer uploads across staging admission + decode crossings on
    different rows (wrapping the 4-slot ring) use dedicated per-slot device staging buffers
    and never corrupt another row's `host_chunk_ptrs` entries."""
    c_blk = 4
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_cfg(
        pcie_quant="int8", kv_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk, batch_size=6, max_seq_len=256,
    )
    pool = OasisMHATokenToKVPool(cfg, num_pages=96, device=dev)
    assert pool.host_chunk_ptrs is not None and pool.slab_allocator is not None
    # Verify all 4 ring slots own distinct device staging buffers (no shared `_chunk_ptr_dev` race).
    assert len(pool._chunk_ptr_dev_ring) == 4
    assert len({t.data_ptr() for t in pool._chunk_ptr_dev_ring}) == 4

    if dev.type != "cuda":
        # Give synthetic unique dev_ptrs on CPU so every uploaded pointer value is distinct & verifiable.
        next_ptr = [0x20000000]

        def _fake_ptr(t: torch.Tensor) -> int:
            p = next_ptr[0]
            next_ptr[0] += max(4096, t.numel() * t.element_size() + 4096)
            return p

        pool.slab_allocator._dev_ptr_fn = _fake_ptr
        pool._dummy_slab = pool.slab_allocator.alloc_dummy_slab()
        pool._dummy_slab_ptr = pool._dummy_slab.dev_ptr
        pool._dummy_slab_ptr_i64 = pool._dummy_slab_ptr
        pool.host_chunk_ptrs.fill_(pool._dummy_slab_ptr_i64)

    # Interleave multi-chunk prefill admissions (staging stream on CUDA) with single-chunk decode
    # crossings (main stream) across 6 rows (>4 uploads to wrap the 4-slot ring multiple times!).
    if dev.type == "cuda":
        s_stage = torch.cuda.Stream(device=dev)
        s_main = torch.cuda.current_stream(dev)
        with torch.cuda.stream(s_stage):
            pool.ensure_host_chunks_for_range(0, 0, 12)  # chunks 0..2
        pool.ensure_host_chunk(1, 0)
        with torch.cuda.stream(s_stage):
            pool.ensure_host_chunks_for_range(2, 0, 16)  # chunks 0..3
        pool.ensure_host_chunk(1, 1)
        pool.ensure_host_chunk(3, 0)
        with torch.cuda.stream(s_stage):
            pool.ensure_host_chunks_for_range(4, 0, 8)   # chunks 0..1
        pool.ensure_host_chunk(1, 2)
        pool.ensure_host_chunk(3, 1)
        pool.ensure_host_chunk(5, 0)
        s_main.wait_stream(s_stage)
        torch.cuda.synchronize()
    else:
        pool.ensure_host_chunks_for_range(0, 0, 12)
        pool.ensure_host_chunk(1, 0)
        pool.ensure_host_chunks_for_range(2, 0, 16)
        pool.ensure_host_chunk(1, 1)
        pool.ensure_host_chunk(3, 0)
        pool.ensure_host_chunks_for_range(4, 0, 8)
        pool.ensure_host_chunk(1, 2)
        pool.ensure_host_chunk(3, 1)
        pool.ensure_host_chunk(5, 0)

    # Every (layer, row, chunk) in GPU `host_chunk_ptrs` MUST match the CPU shadow allocator record!
    import ctypes
    ptrs_cpu = pool.host_chunk_ptrs.cpu()
    for r in range(pool.num_rows):
        for c in range(pool.num_chunks):
            layer_slabs = pool._row_chunk_slabs[r][c]
            for l in range(L):
                expected = (
                    pool._dummy_slab_ptr_i64
                    if layer_slabs is None
                    else ctypes.c_int64(int(layer_slabs[l].dev_ptr)).value
                )
                assert int(ptrs_cpu[l, r, c]) == expected, f"pointer mismatch l={l} r={r} c={c}"


def test_lazy_host_slabs_cap_reservation_prefill_and_decode_retraction():
    """H2: Host-RAM slab reservation accounting prevents over-commit across concurrent prefills
    BEFORE admission and causes `alloc_decode` to return `None` cleanly on chunk crossing instead
    of crashing with `MemoryError` inside `prepare_decode`."""
    c_blk = 4  # 16 tokens/chunk, L=2 -> 2 slabs/chunk
    # Case A: Two concurrent prefills exceeding max_host_slabs BEFORE either admits.
    h = Harness(
        pcie_quant="int8", reference=False, num_pages=80,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 12, "slabs_per_superblock": 4},  # 6 chunks = 96 tokens
    )
    pool, alloc = h.pool, h.alloc
    assert pool.reserved_host_slabs == 0
    assert pool.free_host_tokens() == 96

    # Prefill 1 reserves 4 chunks (64 tokens = 8 slabs) without admitting yet.
    locs1 = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([64]), torch.tensor([64]),
        torch.tensor([-1]), 64,
    )
    assert locs1 is not None
    assert pool.allocated_host_slabs == 0
    assert pool.reserved_host_slabs == 8
    assert pool.free_host_tokens() == 32
    assert alloc.available_size() == 32

    # Prefill 2 asks for 48 tokens (3 chunks = 6 slabs > 4 remaining) BEFORE prefill 1 admits -> None!
    locs2 = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([48]), torch.tensor([48]),
        torch.tensor([-1]), 48,
    )
    assert locs2 is None
    assert pool.reserved_host_slabs == 8

    # Aborting unadmitted prefill 1 frees its staging pages AND releases all 8 reserved slabs!
    alloc.free(locs1)
    assert pool.reserved_host_slabs == 0
    assert pool.free_host_tokens() == 96
    assert alloc.available_size() == 96

    # Case B: Two admitted rows both crossing a chunk boundary with only 1 chunk left!
    h2 = Harness(
        pcie_quant="int8", reference=False, num_pages=80,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 6, "slabs_per_superblock": 4},  # 3 chunks = 48 tokens
    )
    pool2, alloc2 = h2.pool, h2.alloc
    gen = torch.Generator().manual_seed(909)
    h2.prefill(0, 16, gen=gen)  # 1 chunk = 2 slabs (pos 0..15)
    h2.prefill(1, 16, gen=gen)  # 1 chunk = 2 slabs (pos 0..15)
    assert pool2.allocated_host_slabs == 4 and pool2.reserved_host_slabs == 0
    assert pool2.free_host_tokens() == 16  # exactly 1 chunk left!

    # Both rows stepping to seq_len=17 (pos=16) cross into chunk 1 -> needs 2 chunks (4 slabs > 2 left).
    # alloc_decode MUST return None cleanly so SGLang retracts instead of crashing in prepare_decode!
    last_both = torch.stack([h2.req_to_token[0, 15], h2.req_to_token[1, 15]])
    dec_both = alloc2.alloc_decode(torch.tensor([17, 17]), torch.tensor([17, 17]), last_both)
    assert dec_both is None
    assert pool2.reserved_host_slabs == 0

    # Retracting row 1 leaves row 0 alone: single row crossing to seq_len=17 needs 1 chunk -> succeeds!
    dec_one = alloc2.alloc_decode(torch.tensor([17]), torch.tensor([17]), h2.req_to_token[0, 15:16])
    assert dec_one is not None
    assert pool2.reserved_host_slabs == 2
    assert pool2.free_host_tokens() == 0
    # If that decode token is aborted before prepare_decode, freeing it releases the decode reservation!
    alloc2.free(dec_one)
    assert pool2.reserved_host_slabs == 0
    assert pool2.free_host_tokens() == 16

    # Now actually run decode step on row 0 across chunk boundary -> consumes reservation cleanly!
    h2.decode_step([0], gen=gen)
    assert pool2.allocated_host_slabs == 6
    assert pool2.reserved_host_slabs == 0
    assert pool2.free_host_tokens() == 0

    h2.finish(0)
    h2.finish(1)
    assert alloc2.available_size() == alloc2.size_full == 48
    assert pool2.allocated_host_slabs == 0 and pool2.reserved_host_slabs == 0


def test_lazy_host_slabs_idle_available_size_syncs_pending_recycle_events():
    """M1: When idle (all logical & physical pages free), `available_size()` synchronizes any
    still-pending deferred-recycle events so SGLang's idle StateCheck always sees `size_full`."""
    c_blk = 4
    h = Harness(
        pcie_quant="int8", reference=False, num_pages=64,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 12, "slabs_per_superblock": 4},
    )
    pool, alloc = h.pool, h.alloc
    gen = torch.Generator().manual_seed(1010)
    h.prefill(0, 48, gen=gen)  # 3 chunks = 6 slabs
    assert pool.allocated_host_slabs == 6

    # Release row 0 and inject a mock pending GPU recycle event whose query() stays False until synced!
    h.finish(0)
    assert len(pool._slab_recycle_queue) == 1
    _orig_ev, slabs = pool._slab_recycle_queue[0]

    class _PendingEvent:
        def __init__(self) -> None:
            self.synced = False

        def query(self) -> bool:
            return self.synced

        def synchronize(self) -> None:
            self.synced = True

    mock_ev = _PendingEvent()
    pool._slab_recycle_queue[0] = (mock_ev, slabs)

    # Non-blocking reclaim leaves the pending event queued.
    assert pool.reclaim_recycled_slabs() == 0
    assert pool.pending_recycle_slabs == 6
    assert not mock_ev.synced

    # Now all logical & physical pages are free (idle): available_size() MUST sync & reclaim so
    # SGLang's idle StateCheck sees `available_size() == size_full`!
    assert alloc.available_size() == alloc.size_full == 96
    assert mock_ev.synced is True
    assert pool.pending_recycle_slabs == 0
    assert pool.allocated_host_slabs == 0


def test_lazy_host_slabs_begin_new_blocks_asserts_flushed_chunk_allocated():
    """L1: `begin_new_blocks` in lazy mode fails loudly if a flushed block's chunk is unallocated."""
    cfg = make_cfg("int8", lazy_cpu_alloc=True, cpu_chunk_blocks=4)
    pool = OasisMHATokenToKVPool(cfg, num_pages=48)
    W = cfg.resident_blocks
    pool.bind_request(0, list(range(1, W + 1)))
    pool.seq_lens[0] = 4 * B  # claims 4 blocks exist, but chunk 0 was never allocated!
    with pytest.raises(AssertionError, match="flushed chunk"):
        pool.begin_new_blocks([(0, 4)])


def test_host_slab_cap_aligns_allocator_size_for_hybrid_ssm_state_check(monkeypatch):
    """Hybrid SSM StateCheck reads `allocator.size` (not `size_full`) and compares it against the
    conservation view (`conserve_available_size`), while scheduler admission uses live `available_size()`.

    Verifies:
      1. `alloc.size == alloc.size_full == alloc.available_size() == alloc.conserve_available_size()` when idle.
      2. Under transient OS `MemAvailable` pressure at idle, `available_size()` drops to 0 (so PrefillAdder
         never over-admits and crashes with Prefill OOM), while `conserve_available_size()` stays `== alloc.size`.
      3. Any real leaked host slab (even 1 slab < `layer_num`, and even when `max_host_tokens() > alloc.size`)
         drops `conserve_available_size()` strictly below `alloc.size`.
    """
    import integrations.sglang.oasiskv_memory_pool as mp

    c_blk = 4  # 16 tokens/chunk, L=2 -> 2 slabs/chunk; 12 slabs = 96 tokens < logical_size (4*64=256)
    h = Harness(
        pcie_quant="int8", reference=False, num_pages=64,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 12, "slabs_per_superblock": 4},
    )
    pool, alloc = h.pool, h.alloc
    assert pool.logical_size > 96
    # Hybrid SSM invariant: `alloc.size` matches `alloc.size_full`, `available_size()`, and `conserve_available_size()`.
    assert alloc.size == alloc.size_full == 96
    assert alloc.available_size() == alloc.size == 96
    assert alloc.conserve_available_size() == alloc.size == 96
    assert alloc.num_logical_pages == 96 // B

    # Simulate a transient OS MemAvailable dip on a pinned allocator while idle (0 slabs leaked).
    sa = pool.slab_allocator
    assert sa is not None
    sa.pin_memory = True
    monkeypatch.setattr(mp, "_read_host_mem_available_bytes", lambda: 1)
    monkeypatch.setattr(mp, "_host_os_reserve_bytes", lambda: 0)
    sa._mem_cache_ts = 0.0
    assert pool.free_host_tokens() == 0  # live OS headroom is tight
    assert alloc.available_size() == 0  # scheduler admission sees 0 -> no Prefill OOM crash!
    assert alloc.conserve_available_size() == alloc.size == 96  # StateCheck sees 0 leaked slabs
    refused = alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]),
        torch.tensor([16]), torch.tensor([16]),
        torch.tensor([-1]), 16,
    )
    assert refused is None

    # A genuine leaked host slab at idle (even 1 slab < layer_num) MUST drop conserve_available_size() < size.
    sa.pin_memory = False
    leaked_one = sa.alloc(1)
    try:
        assert alloc.conserve_available_size() == 96 - c_blk * B
        assert alloc.conserve_available_size() < alloc.size
    finally:
        sa.free(leaked_one)
    assert alloc.conserve_available_size() == alloc.size == 96

    # Even when max_host_tokens() > alloc.size (e.g. 3200 > 2048), a leaked chunk is still caught!
    h_big = Harness(
        pcie_quant="int8", reference=False, num_pages=64,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 400, "slabs_per_superblock": 4},  # 400/2 * 16 = 3200 > 2048
    )
    assert h_big.pool.max_host_tokens() == 3200 > h_big.alloc.size
    assert h_big.alloc.size == h_big.alloc.size_full == ROWS * MAX_CTX * 2
    leaked_big = h_big.pool.slab_allocator.alloc(h_big.pool.layer_num)
    try:
        assert h_big.alloc.conserve_available_size() < h_big.alloc.size
    finally:
        h_big.pool.slab_allocator.free(leaked_big)
    assert h_big.alloc.conserve_available_size() == h_big.alloc.size

    # Edge case: max_host_slabs=0 -> size == size_full == available_size() == conserve_available_size() == 0.
    h0 = Harness(
        pcie_quant="int8", reference=False, num_pages=32,
        lazy_cpu_alloc=True, cpu_chunk_blocks=c_blk,
        pool_kw={"max_host_slabs": 0, "slabs_per_superblock": 4},
    )
    assert h0.alloc.size == h0.alloc.size_full == h0.alloc.available_size() == h0.alloc.conserve_available_size() == 0


def test_prefill_priming_clock_eviction_order_and_cross_row_safety(tmp_path):
    """Natural 65-sparse-slot priming leaves slot 65 at LRS=0 and slots 1..64 at LRS=1 so first decode
    evicts slot 65 before slot 1; priming & session restore never race `step_buf` against lookahead."""
    from oasiskv.prefix_cache import OasisPrefixCache, PrefixCacheConfig

    # 1) Natural 65-sparse-slot fixture (c_prime=64 < sparse_slots=65): ZERO manual LRS writes!
    #    W = 69 (1 sink + 65 sparse slots [1..65] + 3 local), n_blks = 136 (S = 544, eligible = [1..132]).
    #    Tail seeds occupy slots [1..65] with blocks [68..132] at LRS=0.
    #    Strong prefill query matches 64 misses (blocks [1..64]), so priming fills slots [1..64] at LRS=1
    #    and naturally leaves slot 65 holding unprimed tail seed blk 132 at LRS=0.
    W_big = 69
    max_ctx_big = 144 * B
    S_big = 136 * B
    cfg_big = OasisConfig(
        num_layers=1, num_q_heads=HQ, num_kv_heads=H, head_dim=D, block_size=B,
        max_seq_len=max_ctx_big, resident_tokens=W_big * B, sink_blocks=1, local_blocks=3,
        transfer_cap_c=1, kv_dtype=torch.float32, pcie_quant="none", batch_size=2,
    )
    pool_big = OasisMHATokenToKVPool(cfg_big, num_pages=260)
    alloc_big = OasisTokenToKVPoolAllocator(logical_size=2 * max_ctx_big * 2, kvcache=pool_big)
    r2t_big = torch.zeros((2, max_ctx_big), dtype=torch.int64)
    coord_big = OasisKVCoordinator(pool_big, alloc_big, r2t_big, max_bs=4, max_draft_tokens=1)
    runner_big = SimpleNamespace(
        token_to_kv_pool=pool_big, oasiskv_coordinator=coord_big,
        req_to_token_pool=SimpleNamespace(req_to_token=r2t_big),
    )
    backend_big = OasisKVAttnBackend(runner_big)
    assert coord_big.step == 1 and int(coord_big.step_buf.item()) == 1

    q_big = torch.zeros(S_big, HQ, D)
    k_big = torch.zeros(S_big, H, D)
    v_big = torch.zeros(S_big, H, D)
    q_big[-1, :, 0] = 10.0
    # Blocks 1..64 match dim 0 strongly -> 64 misses primed into slots 1..64 (LRS=1), leaving slot 65 at LRS=0.
    k_big[1 * B : 65 * B, :, 0] = 10.0
    # Blocks 65..129 (all non-resident after priming!) match dim 1 strongly for decode step 1.
    k_big[65 * B : 130 * B, :, 1] = 10.0

    req_big = SimpleNamespace(
        rid="r_big", req_pool_idx=0, extend_end=S_big,
        kv=SimpleNamespace(req_pool_idx=0, kv_allocated_len=S_big),
    )
    locs_big = alloc_big.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([S_big]), torch.tensor([S_big]),
        torch.tensor([-1]), S_big,
    )
    assert locs_big is not None
    r2t_big[0, :S_big] = locs_big
    fb_big = SimpleNamespace(
        forward_mode=Mode("extend"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([0]), seq_lens_cpu=torch.tensor([S_big]),
        extend_seq_lens_cpu=[S_big], extend_prefix_lens_cpu=[0], out_cache_loc=locs_big,
    )
    backend_big.init_forward_metadata(fb_big)
    backend_big.forward_extend(q_big, k_big, v_big, layer_obj(0), fb_big)
    coord_big.admit_request_into_staging(req_big)
    assert coord_big.move_ready_reqs() == [req_big]
    assert coord_big.step == 1 and int(coord_big.step_buf.item()) == 1

    hs0 = pool_big._hs(0)
    # Naturally primed slots 1..64 have LRS == 1; naturally unprimed tail seed in slot 65 has LRS == 0!
    assert (pool_big.last_selected_step[0, hs0, 1:65] == 1).all()
    assert (pool_big.last_selected_step[0, hs0, 65] == 0).all()
    assert (pool_big.gpu_to_cpu[0, hs0, 65] == 132).all()
    saved_slot1 = pool_big.gpu_to_cpu[0, hs0, 1].clone()

    # First real decode step queries dim 1 (blocks 65..129, all non-resident -> all 65 sparse slots unprotected).
    # With transfer_cap_c=1, slot 65 (unprimed LRS=0) MUST be evicted while slot 1 (primed LRS=1) survives!
    q_d = torch.zeros(1, HQ, D)
    q_d[:, :, 1] = 10.0
    k_d = torch.zeros(1, H, D)
    v_d = torch.zeros(1, H, D)
    s_new = pool_big.seq_lens[0] + 1
    loc_d = alloc_big.alloc_decode(
        torch.tensor([s_new]), torch.tensor([s_new]), r2t_big[0, s_new - 2 : s_new - 1]
    )
    r2t_big[0, s_new - 1] = loc_d[0]
    fb_d = SimpleNamespace(
        forward_mode=Mode("decode"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([0]), seq_lens_cpu=torch.tensor([s_new]),
    )
    backend_big.init_forward_metadata(fb_d)
    backend_big.forward_decode(q_d, k_d, v_d, layer_obj(0), fb_d)

    assert coord_big.step == 2 and int(coord_big.step_buf.item()) == 2
    assert torch.equal(pool_big.gpu_to_cpu[0, hs0, 1], saved_slot1)
    assert (pool_big.gpu_to_cpu[0, hs0, 65] != 132).all()
    assert (pool_big.last_selected_step[0, hs0, 65] == 2).all()

    # 2) Cross-row ordering: after row 1 advances clock to 4, priming row 2 leaves coord.step and step_buf
    #    untouched and stamps row 2's primed blocks with 4.
    h = Harness(pcie_quant="none", reference=False)
    gen = torch.Generator().manual_seed(321)
    S = 90
    h.prefill(1, S, gen=gen)
    h.decode_step([1], gen=gen)
    h.decode_step([1], gen=gen)
    h.decode_step([1], gen=gen)
    assert h.coord.step == 4 and int(h.coord.step_buf.item()) == 4
    h.prefill(2, S, gen=gen)
    assert h.coord.step == 4 and int(h.coord.step_buf.item()) == 4
    hs2 = h.pool._hs(2)
    assert int(h.pool.last_selected_step[:, hs2, 1:5].max().item()) == 4

    # 3) Exact session restore advances ONLY host coord.step (zero race on step_buf with background lookahead);
    #    the next decode step publishes step + 1 to step_buf after wait_all().
    pc = OasisPrefixCache(PrefixCacheConfig(cache_mode="ram", ram_budget_bytes=64 << 20, nvme_dir=str(tmp_path)))
    h.coord.prefix_cache = pc
    h.coord.prefix_cache_model_id = "test-clock-model"
    h.coord.spill_session("sess-clock", 1)
    h_fresh = Harness(pcie_quant="none", reference=False)
    h_fresh.coord.prefix_cache = pc
    h_fresh.coord.prefix_cache_model_id = "test-clock-model"
    assert h_fresh.coord.step == 1 and int(h_fresh.coord.step_buf.item()) == 1
    restored = h_fresh.coord.restore_session("sess-clock", row=0, delete_after_restore=True)
    assert restored is not None
    assert h_fresh.coord.step >= 4
    assert int(h_fresh.coord.step_buf.item()) == 1, "restore_session must not race step_buf before decode wait_all()"
    # Next decode step publishes strictly larger clock to both host and device step_buf.
    h_fresh.truth_k[0] = [torch.zeros(restored[0], H, D) for _ in range(L)]
    h_fresh.truth_v[0] = [torch.zeros(restored[0], H, D) for _ in range(L)]
    h_fresh.decode_step([0], gen=gen)
    assert h_fresh.coord.step >= 5 and int(h_fresh.coord.step_buf.item()) == h_fresh.coord.step
