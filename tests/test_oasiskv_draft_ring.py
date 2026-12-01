"""Comprehensive CPU unit tests for OasisKV static ring-mapped draft KV pool (Milestones 1 & 2)."""

from __future__ import annotations

import ast
import json
import py_compile
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SGLANG_INT_DIR = REPO_ROOT / "integrations" / "sglang"
if str(SGLANG_INT_DIR) not in sys.path:
    sys.path.insert(0, str(SGLANG_INT_DIR))

from oasiskv_draft_ring import (  # noqa: E402
    DraftRingLayout,
    DraftRingReqToTokenPool,
    build_draft_extend_ring_kv_indices,
    build_draft_ring_table,
    build_text_mrope_positions,
    compute_draft_ring_layout,
    draft_ring_pool_bytes,
    gather_draft_ring_locs,
    oasiskv_draft_ring_reserved_bytes,
    parse_draft_ring_config,
    select_prefill_ring_keep_indices,
    strip_draft_ring_config,
)
from oasiskv_memory_pool import oasiskv_spec_reserved_bytes  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Config parsing & stripping
# ---------------------------------------------------------------------------


class TestDraftRingConfig:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (None, (False, 0, 0)),
            ("", (False, 0, 0)),
            ("{}", (False, 0, 0)),
            ('{"resident_tokens": 2048}', (False, 0, 0)),
            ('{"draft_ring_window": 0}', (False, 0, 0)),
            ('{"draft_ring_window": 0, "draft_ring_sink": 64}', (False, 0, 0)),
            ('{"draft_ring_window": 4096}', (True, 4096, 64)),
            ('{"draft_ring_window": 2048, "draft_ring_sink": 64}', (True, 2048, 64)),
            ('{"draft_ring_window": 2048, "draft_ring_sink": 0}', (True, 2048, 0)),
            ('{"draft_ring_window": 4096, "draft_ring_sink": 128}', (True, 4096, 128)),
        ],
    )
    def test_parse_valid(self, raw: str | None, expected: tuple[bool, int, int]) -> None:
        assert parse_draft_ring_config(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            '{"draft_ring_window": -16}',
            '{"draft_ring_window": 2048, "draft_ring_sink": -16}',
            "[1, 2, 3]",
        ],
    )
    def test_parse_invalid(self, raw: str) -> None:
        with pytest.raises(ValueError):
            parse_draft_ring_config(raw)

    def test_strip_draft_ring_config(self) -> None:
        assert strip_draft_ring_config(None) is None
        assert strip_draft_ring_config("") == ""
        raw = json.dumps(
            {
                "resident_tokens": 2048,
                "pcie_quant": "int8",
                "draft_ring_window": 4096,
                "draft_ring_sink": 64,
            }
        )
        stripped = json.loads(strip_draft_ring_config(raw) or "{}")
        assert stripped == {"resident_tokens": 2048, "pcie_quant": "int8"}


# ---------------------------------------------------------------------------
# 2. Layout math & VRAM budget accounting (Milestones 1 & 2)
# ---------------------------------------------------------------------------


class TestDraftRingLayoutAndVRAM:
    def test_layout_validation(self) -> None:
        with pytest.raises(ValueError):
            compute_draft_ring_layout(0, 1024, 16, 64, 2048, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 0, 16, 64, 2048, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 1024, 0, 64, 2048, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 1024, 16, 50, 2048, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 1024, 16, 64, 2001, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 1024, 16, 64, 0, 4)
        with pytest.raises(ValueError):
            compute_draft_ring_layout(4, 1024, 16, 64, 2048, 0)

    def test_layout_formula_exact(self) -> None:
        # B=16, S=64, W=4096, T=4 -> S_blk=4, guard_blk=ceil(19/16)+1=3, L_ring=256+3=259, W_blk=263
        layout = compute_draft_ring_layout(
            num_rows=19,
            max_ctx=131072,
            page_size=16,
            sink_tokens=64,
            window_tokens=4096,
            max_draft_tokens=4,
        )
        assert layout.sink_blocks == 4
        assert layout.guard_blocks == 3
        assert layout.ring_blocks == 259
        assert layout.blocks_per_row == 263
        assert layout.draft_ring_tokens == 19 * 263 * 16

    @pytest.mark.parametrize("ctx_len", [65536, 131072])
    @pytest.mark.parametrize("window", [2048, 4096])
    @pytest.mark.parametrize("draft_dtype", [torch.bfloat16, torch.float8_e4m3fn])
    def test_vram_budget_qwen27b(
        self, ctx_len: int, window: int, draft_dtype: torch.dtype
    ) -> None:
        """Verify Qwen/Qwen3.8-27B VRAM numbers: O(1) pool bytes, FP8=0.5x BF16, huge savings."""
        common = dict(
            req_rows=19,
            context_len=ctx_len,
            extra_context_len=0,
            page_size=16,
            draft_num_layers=1,
            draft_num_kv_heads=4,
            draft_head_dim=256,
            target_num_layers=16,
            target_num_q_heads=24,
            target_num_kv_heads=4,
            target_head_dim=256,
            max_draft_tokens=4,
            kv_dtype=torch.bfloat16,
        )
        # Milestone 1: full draft BF16 vs FP8
        full_bf16, full_toks, scratch_bf16 = oasiskv_spec_reserved_bytes(
            **common, draft_kv_dtype=torch.bfloat16
        )
        full_fp8, _, scratch_fp8 = oasiskv_spec_reserved_bytes(
            **common, draft_kv_dtype=torch.float8_e4m3fn
        )
        assert scratch_bf16 == scratch_fp8
        assert (full_bf16 - scratch_bf16) == 2 * (full_fp8 - scratch_fp8)

        # Milestone 2: static ring pool + table + scratch
        ring_total, ring_tokens, ring_scratch, layout = oasiskv_draft_ring_reserved_bytes(
            **common,
            sink_tokens=64,
            window_tokens=window,
            draft_kv_dtype=draft_dtype,
        )
        assert ring_scratch == scratch_bf16
        assert ring_tokens == layout.draft_ring_tokens
        d_total, pool_b, table_b = draft_ring_pool_bytes(
            layout,
            draft_num_layers=1,
            draft_num_kv_heads=4,
            draft_head_dim=256,
            draft_kv_dtype=draft_dtype,
        )
        assert ring_total == d_total + ring_scratch
        assert table_b == 19 * ctx_len * 4

        # Check expected footprint bounds (MiB)
        pool_mib = pool_b / (1 << 20)
        if draft_dtype == torch.float8_e4m3fn and window == 2048:
            assert 75.0 < pool_mib < 90.0
        elif draft_dtype == torch.float8_e4m3fn and window == 4096:
            assert 150.0 < pool_mib < 170.0
        elif draft_dtype == torch.bfloat16 and window == 2048:
            assert 150.0 < pool_mib < 180.0
        elif draft_dtype == torch.bfloat16 and window == 4096:
            assert 300.0 < pool_mib < 340.0

        # Savings vs BF16 full draft (>4.2 GiB at 64K, >8.7 GiB at 128K for FP8 ring)
        saved_gib = (full_bf16 - ring_total) / (1 << 30)
        if draft_dtype == torch.float8_e4m3fn:
            assert saved_gib > (4.3 if ctx_len == 65536 else 8.9)

    def test_pool_bytes_invariant_to_context_length(self) -> None:
        l64 = compute_draft_ring_layout(19, 65536, 16, 64, 4096, 4)
        l128 = compute_draft_ring_layout(19, 131072, 16, 64, 4096, 4)
        l256 = compute_draft_ring_layout(19, 262144, 16, 64, 4096, 4)
        _, p64, _ = draft_ring_pool_bytes(
            l64, draft_num_layers=1, draft_num_kv_heads=4, draft_head_dim=256, draft_kv_dtype=torch.float8_e4m3fn
        )
        _, p128, _ = draft_ring_pool_bytes(
            l128, draft_num_layers=1, draft_num_kv_heads=4, draft_head_dim=256, draft_kv_dtype=torch.float8_e4m3fn
        )
        _, p256, _ = draft_ring_pool_bytes(
            l256, draft_num_layers=1, draft_num_kv_heads=4, draft_head_dim=256, draft_kv_dtype=torch.float8_e4m3fn
        )
        assert p64 == p128 == p256


# ---------------------------------------------------------------------------
# 3. Ring table invariants & exhaustive zero-collision proofs
# ---------------------------------------------------------------------------


class TestDraftRingTable:
    @pytest.mark.parametrize(
        "num_rows,max_ctx,page_size,sink_tokens,window_tokens,max_draft",
        [
            (4, 16384, 16, 64, 2048, 4),
            (4, 16384, 16, 0, 2048, 4),
            (3, 8192, 16, 64, 512, 16),
            (3, 4096, 1, 16, 128, 4),
        ],
    )
    def test_bounds_alignment_disjointness_and_sink(
        self,
        num_rows: int,
        max_ctx: int,
        page_size: int,
        sink_tokens: int,
        window_tokens: int,
        max_draft: int,
    ) -> None:
        table, layout = build_draft_ring_table(
            num_rows=num_rows,
            max_ctx=max_ctx,
            page_size=page_size,
            sink_tokens=sink_tokens,
            window_tokens=window_tokens,
            max_draft_tokens=max_draft,
            device="cpu",
        )
        assert table.shape == (num_rows, max_ctx)
        assert table.dtype == torch.int32
        assert table.is_contiguous()

        # Bounds: [B, draft_ring_tokens + B) (page 0 reserved as padding)
        assert int(table.min()) == page_size
        assert int(table.max()) <= layout.draft_ring_tokens + page_size - 1

        # 100% page alignment
        n_full_blks = max_ctx // page_size
        reshaped = table[:, : n_full_blks * page_size].view(num_rows, n_full_blks, page_size)
        base = reshaped[:, :, :1]
        assert torch.all(base % page_size == 0)
        expected_offs = torch.arange(page_size, dtype=torch.int32).view(1, 1, page_size)
        assert torch.equal(reshaped, base + expected_offs)

        # Cross-row page disjointness
        row_pages = [set((table[r] // page_size).tolist()) for r in range(num_rows)]
        for r1 in range(num_rows):
            for r2 in range(r1 + 1, num_rows):
                assert row_pages[r1].isdisjoint(row_pages[r2])

        # Sink pages never reused for pos >= sink_tokens
        if sink_tokens > 0:
            for r in range(num_rows):
                sink_pages = set((table[r, :sink_tokens] // page_size).tolist())
                ring_pages = set((table[r, sink_tokens:] // page_size).tolist())
                assert len(sink_pages) == sink_tokens // page_size
                assert sink_pages.isdisjoint(ring_pages)

    @pytest.mark.parametrize("max_draft", [4, 16])
    @pytest.mark.parametrize("window", [2048, 4096])
    def test_zero_page_collisions_exhaustive_128k(
        self, window: int, max_draft: int
    ) -> None:
        """Exhaustively verify ZERO page collisions across seq_len in [0, 131072]."""
        max_ctx = 131072 + max_draft
        page_size = 16
        sink = 64
        table, layout = build_draft_ring_table(
            num_rows=1,
            max_ctx=max_ctx,
            page_size=page_size,
            sink_tokens=sink,
            window_tokens=window,
            max_draft_tokens=max_draft,
            device="cpu",
        )
        # Extract physical page per logical block for row 0
        num_blks = (max_ctx + page_size - 1) // page_size
        blk_pages = (table[0, ::page_size] // page_size).tolist()
        assert len(blk_pages) >= num_blks

        # Exhaustively verify EVERY seq_len in [0, 131072] (all 131,073 values!):
        # Check BOTH exact window start max(sink, seq_len - window) AND page-rounded
        # window start max(sink, (seq_len - window) // page_size * page_size) so
        # page-aligned kernels (e.g., generate_draft_decode_kv_indices) never wrap either!
        for seq_len in range(0, 131073):
            for tail_lo in (
                max(sink, seq_len - window),
                max(sink, ((seq_len - window) // page_size) * page_size),
            ):
                tail_hi = seq_len + max_draft
                if tail_lo < tail_hi:
                    lo_blk = tail_lo // page_size
                    hi_blk = (tail_hi - 1) // page_size
                    assert lo_blk >= layout.sink_blocks
                    assert (hi_blk - lo_blk + 1) <= layout.ring_blocks, (
                        f"Ring span overflow at seq_len={seq_len}, tail_lo={tail_lo}: "
                        f"{hi_blk - lo_blk + 1} > {layout.ring_blocks}"
                    )

        # Also verify explicit physical-page set uniqueness on dense wrap & boundary points
        wrap_period = layout.ring_blocks * page_size
        check_points = set(range(0, 6000))
        for k in range(1, 40):
            center = sink + k * wrap_period
            for delta in range(-48, 49):
                p = center + delta
                if 0 <= p <= 131072:
                    check_points.add(p)
        for p in range(131072 - 128, 131073):
            check_points.add(p)
        for p in range(0, 131073, 17):
            check_points.add(p)

        for seq_len in sorted(check_points):
            sink_end = min(sink, seq_len)
            sink_blks = list(range(0, (sink_end + page_size - 1) // page_size))
            tail_lo = max(sink, seq_len - window)
            tail_hi = seq_len + max_draft  # exclusive
            if tail_lo < tail_hi:
                lo_blk = tail_lo // page_size
                hi_blk = (tail_hi - 1) // page_size
                tail_blks = list(range(lo_blk, hi_blk + 1))
            else:
                tail_blks = []
            # All logical blocks touched are distinct and must map to distinct physical pages
            all_logical_blks = sink_blks + tail_blks
            assert len(all_logical_blks) == len(set(all_logical_blks))
            phys_pages = [blk_pages[b] for b in all_logical_blks]
            assert len(phys_pages) == len(set(phys_pages)), (
                f"Collision at seq_len={seq_len}, window={window}, max_draft={max_draft}!"
            )


# ---------------------------------------------------------------------------
# 4. DraftRingReqToTokenPool proxy & gather_draft_ring_locs
# ---------------------------------------------------------------------------


class TestProxyAndGather:
    def test_proxy_delegates_without_mutating_base(self) -> None:
        base_table = torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
        alloc_calls: list[int] = []

        class FakeReqPool:
            def __init__(self) -> None:
                self.req_to_token = base_table
                self.size = 2
                self.max_context_len = 512
                self.mamba_pool = "sentinel_mamba"

            def alloc(self, n: int) -> list[int]:
                alloc_calls.append(n)
                return list(range(n))

        base = FakeReqPool()
        ring_table, layout = build_draft_ring_table(2, 512, 16, 64, 128, 4)
        proxy = DraftRingReqToTokenPool(base, ring_table, layout)

        assert proxy.is_draft_ring is True
        assert proxy.req_to_token is ring_table
        assert base.req_to_token is base_table  # target untouched!
        assert not getattr(base, "is_draft_ring", False)
        assert proxy.draft_window_size == 128
        assert proxy.draft_sink_size == 64
        assert proxy.draft_ring_layout == layout
        assert proxy.size == 2
        assert proxy.max_context_len == 512
        assert proxy.mamba_pool == "sentinel_mamba"
        assert proxy.alloc(2) == [0, 1]
        assert alloc_calls == [2]

    def test_gather_draft_ring_locs_non_aligned_and_wrap(self) -> None:
        table, layout = build_draft_ring_table(8, 16384, 16, 64, 512, 4)
        # Empty cases
        empty = gather_draft_ring_locs(
            table, torch.empty((0,), dtype=torch.int32), torch.empty((0,), dtype=torch.int32), 4
        )
        assert empty.shape == (0,) and empty.dtype == torch.int64
        empty2 = gather_draft_ring_locs(
            table, torch.tensor([0, 1]), torch.tensor([10, 20]), 0
        )
        assert empty2.shape == (0,) and empty2.dtype == torch.int64

        # Non-aligned seq_lens straddling page boundaries and wrap boundaries
        wrap = 64 + layout.ring_blocks * 16
        req_ids = torch.tensor([0, 3, 5, 7, 1, 2], dtype=torch.int32)
        seq_lens = torch.tensor([0, 14, 62, wrap - 2, wrap + 15, 12345], dtype=torch.int32)
        locs = gather_draft_ring_locs(table, req_ids, seq_lens, num_tokens=4)
        assert locs.shape == (6 * 4,)
        assert locs.dtype == torch.int64
        assert locs.is_contiguous()
        for i, (r, s) in enumerate(zip(req_ids.tolist(), seq_lens.tolist(), strict=True)):
            expected = [int(table[r, s + k]) for k in range(4)]
            assert locs[i * 4 : (i + 1) * 4].tolist() == expected


# ---------------------------------------------------------------------------
# 5. build_draft_extend_ring_kv_indices (Anchor D)
# ---------------------------------------------------------------------------


class TestDraftExtendRingKVIndices:
    def test_mixed_lengths_and_causal_alignment(self) -> None:
        sink, win, t = 64, 256, 4
        table, _ = build_draft_ring_table(8, 16384, 16, sink, win, t)

        # Empty batch
        kv0, indptr0 = build_draft_extend_ring_kv_indices(
            table,
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            sink_tokens=sink,
            window_tokens=win,
            num_tokens_per_req=t,
        )
        assert kv0.shape == (0,) and indptr0.tolist() == [0]

        # Mix: L < S (20), S < L < S+W+T (200), L == S+W+T (324), L > S+W+T (5000, 12349)
        req_ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
        post_lens = torch.tensor([20, 200, sink + win + t, 5000, 12349], dtype=torch.int32)
        kv_indices, cum_kv = build_draft_extend_ring_kv_indices(
            table,
            req_ids,
            post_lens,
            sink_tokens=sink,
            window_tokens=win,
            num_tokens_per_req=t,
        )
        assert kv_indices.dtype == torch.int32
        assert cum_kv.dtype == torch.int32
        max_keep = sink + win + t
        assert kv_indices.shape == (len(req_ids) * max_keep,)
        assert cum_kv.tolist() == [0, 20, 220, 220 + max_keep, 220 + 2 * max_keep, 220 + 3 * max_keep]
        # Trailing unused slots past cum_kv[-1] are deterministically 0 (padding slot 0)
        assert torch.all(kv_indices[cum_kv[-1].item() :] == 0)

        for i, (r, L) in enumerate(zip(req_ids.tolist(), post_lens.tolist(), strict=True)):
            seg = kv_indices[cum_kv[i] : cum_kv[i + 1]].tolist()
            if L <= max_keep:
                expected_pos = list(range(0, L))
            else:
                expected_pos = list(range(0, sink)) + list(range(L - (win + t), L))
            expected_locs = [int(table[r, p]) for p in expected_pos]
            assert seg == expected_locs
            # Last T entries are exact query write slots [L-T .. L-1] (causal alignment)
            assert seg[-t:] == [int(table[r, p]) for p in range(L - t, L)]
            # ZERO duplicate physical pages in the read stream!
            pages = sorted(set(loc // 16 for loc in seg))
            # Check no two distinct logical blocks collided onto the same physical page
            logical_blks = sorted(set(p // 16 for p in expected_pos))
            assert len(pages) == len(logical_blks)

    def test_prefill_final_token_exact_window(self) -> None:
        """Sub-pass 2 uses num_tokens_per_req=1 and window_tokens=W-1 -> exact [0:S] U [P-W:P]."""
        sink, win = 64, 4096
        p = 131072
        table, _ = build_draft_ring_table(2, p + 16, 16, sink, win, 4)
        kv, cum = build_draft_extend_ring_kv_indices(
            table,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([p], dtype=torch.int32),
            sink_tokens=sink,
            window_tokens=win - 1,
            num_tokens_per_req=1,
        )
        assert cum.tolist() == [0, sink + win]
        expected_pos = list(range(0, sink)) + list(range(p - win, p))
        assert kv[: cum[-1].item()].tolist() == [int(table[0, pos]) for pos in expected_pos]

    def test_zero_sync_no_cpu_tolist_item_nonzero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify build_draft_extend_ring_kv_indices and gather_draft_ring_locs never sync."""
        sink, win, t = 64, 256, 4
        table, _ = build_draft_ring_table(8, 16384, 16, sink, win, t)
        req_ids = torch.tensor([0, 2, 5, 7], dtype=torch.int32)
        post_lens = torch.tensor([12, 200, 324, 9000], dtype=torch.int32)
        pre_lens = torch.tensor([8, 196, 320, 8996], dtype=torch.int32)

        def _forbid(*args, **kwargs):
            raise AssertionError("Forbidden host-sync / dynamic-shape op called!")

        monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
        monkeypatch.setattr(torch.Tensor, "tolist", _forbid)
        monkeypatch.setattr(torch.Tensor, "item", _forbid)
        monkeypatch.setattr(torch.Tensor, "nonzero", _forbid)
        monkeypatch.setattr(torch, "nonzero", _forbid)

        kv, cum = build_draft_extend_ring_kv_indices(
            table,
            req_ids,
            post_lens,
            sink_tokens=sink,
            window_tokens=win,
            num_tokens_per_req=t,
        )
        locs = gather_draft_ring_locs(table, req_ids, pre_lens, num_tokens=t)
        assert kv.shape == (4 * (sink + win + t),)
        assert cum.shape == (5,)
        assert locs.shape == (4 * t,)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_graph_capture_and_replay(self) -> None:
        """Real torch.cuda.CUDAGraph capture + replay with mutated req_ids/seq_lens."""
        sink, win, t = 64, 256, 4
        max_keep = sink + win + t
        table, _ = build_draft_ring_table(8, 16384, 16, sink, win, t, device="cuda")
        req_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([16, 100, 500, 8000], dtype=torch.int32, device="cuda")

        # Warmup
        _ = build_draft_extend_ring_kv_indices(
            table, req_ids, seq_lens, sink_tokens=sink, window_tokens=win, num_tokens_per_req=t
        )
        _ = gather_draft_ring_locs(table, req_ids, seq_lens, num_tokens=t)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_kv, out_cum = build_draft_extend_ring_kv_indices(
                table, req_ids, seq_lens, sink_tokens=sink, window_tokens=win, num_tokens_per_req=t
            )
            out_locs = gather_draft_ring_locs(table, req_ids, seq_lens, num_tokens=t)

        # Replay with different req_ids and seq_lens
        req_ids.copy_(torch.tensor([4, 5, 6, 7], dtype=torch.int32, device="cuda"))
        seq_lens.copy_(torch.tensor([40, 324, 2000, 12345], dtype=torch.int32, device="cuda"))
        g.replay()
        torch.cuda.synchronize()

        ref_kv, ref_cum = build_draft_extend_ring_kv_indices(
            table, req_ids, seq_lens, sink_tokens=sink, window_tokens=win, num_tokens_per_req=t
        )
        ref_locs = gather_draft_ring_locs(table, req_ids, seq_lens, num_tokens=t)
        assert out_kv.shape == (4 * max_keep,)
        assert torch.equal(out_cum, ref_cum)
        assert torch.equal(out_kv[: int(out_cum[-1])], ref_kv[: int(ref_cum[-1])])
        assert torch.equal(out_locs, ref_locs)

    def test_subpass1_text_mrope_positions_alignment(self) -> None:
        """Verify Sub-pass 1 MRoPE positions stay contiguous (3, N) and track true logical positions."""
        # Simulate mixed bs=2 batch: req 0 has sink [0..63] + tail [126976..131070],
        # req 1 is an intermediate chunk with 0 kept tokens (1-token dummy at pos 0).
        pos_list = list(range(0, 64)) + list(range(126976, 131071)) + [0]
        flat_pos = torch.tensor(pos_list, dtype=torch.int64)
        mrope = build_text_mrope_positions(flat_pos)
        assert mrope.shape == (3, len(pos_list))
        assert mrope.dtype == torch.int64
        assert mrope.is_contiguous()
        for dim in range(3):
            assert torch.equal(mrope[dim], flat_pos)


# ---------------------------------------------------------------------------
# 6. select_prefill_ring_keep_indices (Anchor E / Trap #2)
# ---------------------------------------------------------------------------


class TestSelectPrefillRingKeepIndices:
    @pytest.mark.parametrize(
        "total_p,chunk_size,sink,win",
        [
            (32, 8192, 64, 4096),        # P < S
            (500, 8192, 64, 4096),       # S < P < S + W
            (4160, 8192, 64, 4096),      # P == S + W
            (6000, 8192, 64, 4096),      # single chunk > S + W (both sink & tail in one chunk!)
            (131072, 8192, 64, 4096),    # exact 128K with 16 chunks of 8192
            (124000, 8192, 64, 4096),    # P - W straddles penultimate & final chunks!
            (131072, 8192, 0, 2048),     # sink=0 pure sliding window
            (10000, 1000, 64, 2048),     # tail spans 3 chunks
            (65537, 8192, 64, 4096),     # final chunk has extend_len == 1!
        ],
    )
    def test_chunked_prefill_exact_keep_set_and_zero_collisions(
        self, total_p: int, chunk_size: int, sink: int, win: int
    ) -> None:
        table, _ = build_draft_ring_table(1, max(total_p + 16, 256), 16, sink, win, 4)
        written_logical: list[int] = []
        skipped_chunks = 0
        total_chunks = 0

        pos = 0
        while pos < total_p:
            ext = min(chunk_size, total_p - pos)
            total_chunks += 1
            local_idx = select_prefill_ring_keep_indices(pos, ext, total_p, sink, win)
            # Local indices are strictly sorted, unique, and in [0, ext)
            assert local_idx == sorted(set(local_idx))
            assert all(0 <= j < ext for j in local_idx)
            if not local_idx:
                skipped_chunks += 1
            written_logical.extend(pos + j for j in local_idx)
            pos += ext

        expected = list(range(0, min(sink, total_p))) + list(
            range(max(sink, total_p - win), total_p)
        )
        assert written_logical == expected
        assert len(written_logical) == min(total_p, sink + win)
        assert len(written_logical) <= sink + win

        # For 128K with 8K chunks, chunks 1..14 (14 chunks!) must be completely skipped!
        if total_p == 131072 and chunk_size == 8192 and win == 4096 and sink == 64:
            assert total_chunks == 16
            assert skipped_chunks == 14

        # Verify ZERO physical page collisions across ALL writes of the entire prefill!
        written_blks = sorted(set(p // 16 for p in written_logical))
        written_phys_pages = [int(table[0, b * 16]) // 16 for b in written_blks]
        assert len(written_phys_pages) == len(set(written_phys_pages))

    def test_edge_and_invalid_inputs(self) -> None:
        assert select_prefill_ring_keep_indices(0, 0, 100, 64, 256) == []
        with pytest.raises(ValueError):
            select_prefill_ring_keep_indices(-1, 10, 100, 64, 256)
        with pytest.raises(ValueError):
            select_prefill_ring_keep_indices(0, -1, 100, 64, 256)
        with pytest.raises(ValueError):
            select_prefill_ring_keep_indices(50, 60, 100, 64, 256)
        with pytest.raises(ValueError):
            select_prefill_ring_keep_indices(0, 10, 100, -1, 256)
        with pytest.raises(ValueError):
            select_prefill_ring_keep_indices(0, 10, 100, 64, 0)


# ---------------------------------------------------------------------------
# 7. Upstream SGLang anchor & py_compile verification
# ---------------------------------------------------------------------------


_UPSTREAM_TMP_MAP = {
    "arg_groups/hisparse_hook.py": Path("/tmp/sglang_hisparse_hook.py"),
    "arg_groups/overrides.py": Path("/tmp/sglang_overrides.py"),
    "layers/attention/attention_registry.py": Path("/tmp/sglang_attention_registry.py"),
    "mem_cache/kv_cache_configurator.py": Path("/tmp/sglang_kv_cache_configurator.py"),
    "mem_cache/allocation.py": Path("/tmp/sglang_allocation.py"),
    "model_executor/model_runner.py": Path("/tmp/sglang_model_runner.py"),
    "model_executor/runner/decode_cuda_graph_runner.py": Path(
        "/tmp/sglang_decode_cuda_graph_runner.py"
    ),
    "speculative/eagle_worker_common.py": Path("/tmp/sglang_eagle_worker_common.py"),
    "speculative/eagle_worker_v2.py": Path("/tmp/sglang_eagle_worker_v2.py"),
    "speculative/eagle_info.py": Path("/tmp/sglang_eagle_info.py"),
    "speculative/spec_utils.py": Path("/tmp/sglang_spec_utils.py"),
}


def _extract_apply_wiring_edits() -> list[tuple[str, str, str, int]]:
    """Parse all top-level edit(rel, old, new[, count]) calls from apply_wiring.py."""
    tree = ast.parse((SGLANG_INT_DIR / "apply_wiring.py").read_text())
    edits: list[tuple[str, str, str, int]] = []
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "edit"
        ):
            args = [ast.literal_eval(a) for a in node.value.args]
            count = 1
            for kw in node.value.keywords:
                if kw.arg == "count":
                    count = ast.literal_eval(kw.value)
            if len(args) == 4:
                count = args[3]
            edits.append((args[0], args[1], args[2], count))
    return edits


class TestApplyWiringAnchorsAndCompile:
    def test_module_and_script_compile(self) -> None:
        py_compile.compile(str(SGLANG_INT_DIR / "oasiskv_draft_ring.py"), doraise=True)
        py_compile.compile(str(SGLANG_INT_DIR / "apply_wiring.py"), doraise=True)

    def test_all_upstream_anchors_match_once_and_compile(self, tmp_path: Path) -> None:
        """Apply every edit targeting files present in /tmp/sglang_*.py and compile every output."""
        missing = [k for k, v in _UPSTREAM_TMP_MAP.items() if not v.exists()]
        if missing:
            pytest.skip(f"Upstream snapshots missing in /tmp: {missing}")

        sandbox = tmp_path / "srt"
        for rel, src in _UPSTREAM_TMP_MAP.items():
            dst = sandbox / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

        edits = _extract_apply_wiring_edits()
        applied_files: set[str] = set()
        for rel, old, new, count in edits:
            if rel not in _UPSTREAM_TMP_MAP:
                continue
            p = sandbox / rel
            text = p.read_text()
            hits = text.count(old)
            assert hits == count, (
                f"Anchor mismatch in {rel}: found {hits}x, expected {count}x.\nAnchor:\n{old[:300]}"
            )
            p.write_text(text.replace(old, new))
            applied_files.add(rel)

        # Verify all 5 draft-ring anchor target files were actually patched & compile cleanly
        for required in (
            "mem_cache/kv_cache_configurator.py",
            "speculative/spec_utils.py",
            "speculative/eagle_worker_v2.py",
            "speculative/eagle_worker_common.py",
            "speculative/eagle_info.py",
        ):
            assert required in applied_files
        for rel in sorted(applied_files):
            py_compile.compile(str(sandbox / rel), doraise=True)

        # Verify key Milestone 1 & 2 hooks and review guards are present in the patched files
        cfg_src = (sandbox / "mem_cache/kv_cache_configurator.py").read_text()
        assert "configure_kv_cache_dtype" in cfg_src
        assert "_draft_quant_config(draft_cfg)" in cfg_src
        assert "draft_kv_dtype=draft_kv_dtype" in cfg_src
        assert "oasiskv_draft_ring_reserved_bytes" in cfg_src
        assert "DraftRingReqToTokenPool" in cfg_src
        assert "strip_draft_ring_config" in cfg_src
        assert "draft_layers != 1" in cfg_src
        assert "self.layer_info.num_effective_layers != 1" in cfg_src
        assert '"is_translating"' in cfg_src

        spec_src = (sandbox / "speculative/spec_utils.py").read_text()
        assert 'getattr(_ring_pool, "is_draft_ring", False)' in spec_src

        ew_src = (sandbox / "speculative/eagle_worker_v2.py").read_text()
        assert "_draft_extend_for_prefill_ring" in ew_src
        assert "target_translator=(" in ew_src
        assert "build_text_mrope_positions" in ew_src
        assert "mrope_positions" in ew_src
        assert "multimodal inputs" in ew_src
        assert "fill_ids" in ew_src

        ewc_src = (sandbox / "speculative/eagle_worker_common.py").read_text()
        assert "gather_draft_ring_locs" in ewc_src
        assert "num_front_tokens == 0" in ewc_src
        assert "draft_ring_table = _ring_pool.req_to_token" in ewc_src

        ei_src = (sandbox / "speculative/eagle_info.py").read_text()
        assert "build_draft_extend_ring_kv_indices" in ei_src
        assert "draft_ring_window_size: int = -1" in ei_src
        assert "draft_ring_table: Optional[torch.Tensor] = None" in ei_src
        assert "read_source(" not in ei_src

        # Also verify DP/PP guard added to validate_oasiskv in apply_wiring.py
        wiring_src = (SGLANG_INT_DIR / "apply_wiring.py").read_text()
        assert "enable_dp_attention" in wiring_src
        assert "pp_size" in wiring_src

    def test_resolve_draft_decode_window_contract(self) -> None:
        """Smoke-check DraftRingReqToTokenPool attributes match resolve_draft_decode_window hook."""
        table, layout = build_draft_ring_table(4, 2048, 16, 64, 512, 4)
        base = SimpleNamespace(req_to_token=torch.zeros((4, 2048), dtype=torch.int32))
        ring_pool = DraftRingReqToTokenPool(base, table, layout)
        runner = SimpleNamespace(req_to_token_pool=ring_pool)
        assert getattr(runner.req_to_token_pool, "is_draft_ring", False) is True
        assert (
            int(runner.req_to_token_pool.draft_window_size),
            int(runner.req_to_token_pool.draft_sink_size),
        ) == (512, 64)
