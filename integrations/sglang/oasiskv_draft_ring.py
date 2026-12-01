"""Static ring-mapped sink+local KV pool for 1-layer EAGLE/NEXTN draft workers in SGLang.

Shrinks the 1-layer MTP draft KV pool from O(R * max_ctx) to O(R * W_draft) with zero
custom attention kernels and zero host RAM:

* Each request row ``r in [0, R)`` owns ``W_blk = S_blk + L_ring_blk`` contiguous physical
  pages of size ``B = page_size`` in the draft ``MHATokenToKVPool`` (plus padding page 0):
  - ``S_blk = sink_tokens // B`` dedicated sink pages (never overwritten once ``pos >= S``).
  - ``L_ring_blk = (window_tokens // B) + guard_blk`` ring pages, where
    ``guard_blk = ceil((max_draft_tokens + B - 1) / B) + 1``.
* A read-only ``(R, max_ctx)`` int32 static table ``draft_req_to_token`` maps every logical
  position ``pos`` to its page-aligned physical token ID:
      slot = blk if blk < S_blk else S_blk + ((blk - S_blk) % L_ring_blk)
      ring[r, pos] = (1 + r * W_blk + slot) * B + (pos % B)
* ``DraftRingReqToTokenPool`` wraps the shared ``req_to_token_pool`` for the draft runner
  only, exposing ``req_to_token = ring_table`` while delegating all request lifecycle ops to
  the target pool.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import torch

DRAFT_RING_CONFIG_KEYS = frozenset({"draft_ring_window", "draft_ring_sink"})


@dataclass(frozen=True)
class DraftRingLayout:
    """Geometry of a static page-aligned sink+local draft KV ring."""

    num_rows: int
    max_ctx: int
    page_size: int
    sink_tokens: int
    window_tokens: int
    max_draft_tokens: int
    sink_blocks: int
    guard_blocks: int
    ring_blocks: int
    blocks_per_row: int
    draft_ring_tokens: int


def parse_draft_ring_config(
    oasiskv_config_json: str | None,
) -> tuple[bool, int, int]:
    """Parse ``(enabled, window_tokens, sink_tokens)`` from ``--oasiskv-config`` JSON.

    Defaults to disabled ``(False, 0, 0)`` when ``draft_ring_window`` is absent or ``0``
    so Milestone 1 (full-address-space FP8 draft KV) stays backwards-compatible.
    """
    if not oasiskv_config_json:
        return False, 0, 0
    cfg = json.loads(oasiskv_config_json)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"--oasiskv-config must decode to a JSON object, got {type(cfg).__name__}."
        )
    raw_window = cfg.get("draft_ring_window", 0)
    window_tokens = 0 if raw_window is None else int(raw_window)
    if window_tokens < 0:
        raise ValueError(
            f"draft_ring_window must be >= 0, got {window_tokens}."
        )
    if window_tokens == 0:
        return False, 0, 0
    raw_sink = cfg.get("draft_ring_sink", 64)
    sink_tokens = 64 if raw_sink is None else int(raw_sink)
    if sink_tokens < 0:
        raise ValueError(f"draft_ring_sink must be >= 0, got {sink_tokens}.")
    return True, window_tokens, sink_tokens


def strip_draft_ring_config(oasiskv_config_json: str | None) -> str | None:
    """Return ``oasiskv_config_json`` with draft-ring keys removed for target pool init."""
    if not oasiskv_config_json:
        return oasiskv_config_json
    cfg = json.loads(oasiskv_config_json)
    if not isinstance(cfg, dict):
        return oasiskv_config_json
    filtered = {k: v for k, v in cfg.items() if k not in DRAFT_RING_CONFIG_KEYS}
    return json.dumps(filtered)


def compute_draft_ring_layout(
    num_rows: int,
    max_ctx: int,
    page_size: int,
    sink_tokens: int,
    window_tokens: int,
    max_draft_tokens: int,
) -> DraftRingLayout:
    """Validate parameters and compute exact block/token counts for the draft ring."""
    num_rows = int(num_rows)
    max_ctx = int(max_ctx)
    page_size = int(page_size)
    sink_tokens = int(sink_tokens)
    window_tokens = int(window_tokens)
    max_draft_tokens = int(max_draft_tokens)

    if num_rows < 1:
        raise ValueError(f"num_rows must be >= 1, got {num_rows}.")
    if max_ctx < 1:
        raise ValueError(f"max_ctx must be >= 1, got {max_ctx}.")
    if page_size < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}.")
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}.")
    if sink_tokens % page_size != 0:
        raise ValueError(
            f"sink_tokens ({sink_tokens}) must be a multiple of page_size ({page_size})."
        )
    if window_tokens <= 0:
        raise ValueError(f"window_tokens must be > 0, got {window_tokens}.")
    if window_tokens % page_size != 0:
        raise ValueError(
            f"window_tokens ({window_tokens}) must be a multiple of page_size ({page_size})."
        )
    if max_draft_tokens < 1:
        raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens}.")

    s_blk = sink_tokens // page_size
    guard_blk = math.ceil((max_draft_tokens + page_size - 1) / page_size) + 1
    l_ring_blk = (window_tokens // page_size) + guard_blk
    w_blk = s_blk + l_ring_blk
    draft_ring_tokens = num_rows * w_blk * page_size
    if draft_ring_tokens + page_size >= (1 << 31):
        raise ValueError(
            f"draft_ring_tokens + page_size ({draft_ring_tokens + page_size}) exceeds int32."
        )

    return DraftRingLayout(
        num_rows=num_rows,
        max_ctx=max_ctx,
        page_size=page_size,
        sink_tokens=sink_tokens,
        window_tokens=window_tokens,
        max_draft_tokens=max_draft_tokens,
        sink_blocks=s_blk,
        guard_blocks=guard_blk,
        ring_blocks=l_ring_blk,
        blocks_per_row=w_blk,
        draft_ring_tokens=draft_ring_tokens,
    )


def draft_ring_pool_bytes(
    layout: DraftRingLayout,
    *,
    draft_num_layers: int,
    draft_num_kv_heads: int,
    draft_head_dim: int,
    draft_kv_dtype: torch.dtype,
) -> tuple[int, int, int]:
    """Compute ``(total_draft_bytes, pool_bytes, table_bytes)`` for the draft KV ring.

    Includes ``layout.page_size`` padding tokens (page 0 in ``MHATokenToKVPool``) and
    the ``(num_rows, max_ctx)`` int32 static ring table.
    """
    draft_elem_bytes = torch.empty((), dtype=draft_kv_dtype).element_size()
    pool_bytes = (
        (layout.draft_ring_tokens + layout.page_size)
        * max(0, int(draft_num_layers))
        * 2
        * int(draft_num_kv_heads)
        * int(draft_head_dim)
        * draft_elem_bytes
    )
    table_bytes = layout.num_rows * layout.max_ctx * 4
    return pool_bytes + table_bytes, pool_bytes, table_bytes


def oasiskv_draft_ring_reserved_bytes(
    *,
    req_rows: int,
    context_len: int,
    extra_context_len: int,
    page_size: int,
    sink_tokens: int,
    window_tokens: int,
    draft_num_layers: int,
    draft_num_kv_heads: int,
    draft_head_dim: int,
    target_num_layers: int,
    target_num_q_heads: int,
    target_num_kv_heads: int,
    target_head_dim: int,
    max_draft_tokens: int,
    kv_dtype: torch.dtype,
    draft_kv_dtype: torch.dtype | None = None,
) -> tuple[int, int, int, DraftRingLayout]:
    """Compute ``(total_reserved_bytes, draft_ring_tokens, verify_scratch_bytes, layout)``.

    Drop-in counterpart to ``oasiskv_spec_reserved_bytes`` when the static draft KV ring
    is active, charging ``pool_bytes + ring_table_bytes + verify_scratch_bytes`` instead
    of the full ``O(R * max_ctx)`` draft logical space.
    """
    page = max(int(page_size), 1)
    max_seq = ((int(context_len) + int(extra_context_len) + page - 1) // page) * page
    t_slots = max(1, int(max_draft_tokens))
    layout = compute_draft_ring_layout(
        num_rows=int(req_rows),
        max_ctx=max_seq,
        page_size=page,
        sink_tokens=int(sink_tokens),
        window_tokens=int(window_tokens),
        max_draft_tokens=t_slots,
    )
    d_dtype = kv_dtype if draft_kv_dtype is None else draft_kv_dtype
    draft_total_bytes, _, _ = draft_ring_pool_bytes(
        layout,
        draft_num_layers=draft_num_layers,
        draft_num_kv_heads=draft_num_kv_heads,
        draft_head_dim=draft_head_dim,
        draft_kv_dtype=d_dtype,
    )
    target_elem_bytes = torch.empty((), dtype=kv_dtype).element_size()
    verify_scratch_bytes = (
        max(0, int(target_num_layers))
        * (int(req_rows) + 1)
        * t_slots
        * (2 * int(target_num_kv_heads) + int(target_num_q_heads))
        * int(target_head_dim)
        * target_elem_bytes
    )
    return (
        draft_total_bytes + verify_scratch_bytes,
        layout.draft_ring_tokens,
        verify_scratch_bytes,
        layout,
    )


def build_draft_ring_table(
    num_rows: int,
    max_ctx: int,
    page_size: int,
    sink_tokens: int,
    window_tokens: int,
    max_draft_tokens: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, DraftRingLayout]:
    """Pre-fill the static ``(num_rows, max_ctx)`` int32 page-aligned ring table."""
    layout = compute_draft_ring_layout(
        num_rows=num_rows,
        max_ctx=max_ctx,
        page_size=page_size,
        sink_tokens=sink_tokens,
        window_tokens=window_tokens,
        max_draft_tokens=max_draft_tokens,
    )
    dev = torch.device(device)
    b = layout.page_size
    s_blk = layout.sink_blocks
    l_ring_blk = layout.ring_blocks
    w_blk = layout.blocks_per_row

    pos = torch.arange(layout.max_ctx, dtype=torch.int64, device=dev)
    blk = pos // b
    off = pos % b
    slot = torch.where(blk < s_blk, blk, s_blk + ((blk - s_blk) % l_ring_blk))
    row_page_base = (
        1 + torch.arange(layout.num_rows, dtype=torch.int64, device=dev) * w_blk
    ).unsqueeze(1)
    ring_table = (
        ((row_page_base + slot.unsqueeze(0)) * b + off.unsqueeze(0))
        .to(torch.int32)
        .contiguous()
    )
    return ring_table, layout


class DraftRingReqToTokenPool:
    """Thin proxy over the target ``req_to_token_pool`` for the draft runner only.

    Overrides ``req_to_token`` with the static ring table so ``RunnerIds``,
    ``prepare_for_draft``, and draft attention backends index the small ring pool while
    all request slot allocation and state-pool methods delegate to the target pool.
    """

    def __init__(
        self,
        base_pool: Any,
        ring_table: torch.Tensor,
        layout: DraftRingLayout,
    ) -> None:
        self._base_pool = base_pool
        self.req_to_token = ring_table
        self.is_draft_ring = True
        self.draft_window_size = layout.window_tokens
        self.draft_sink_size = layout.sink_tokens
        self.draft_ring_layout = layout

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_pool, name)


def gather_draft_ring_locs(
    ring_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Vectorized, zero-sync gather of ``(bs * num_tokens,)`` int64 ring write locs.

    For request ``i``, gathers ``ring_table[req_pool_indices[i], seq_lens[i] + 0..num_tokens-1]``.
    Safe inside CUDA graph capture / plan streams (no host syncs).
    """
    num_tokens = int(num_tokens)
    bs = int(req_pool_indices.shape[0])
    if bs == 0 or num_tokens == 0:
        return torch.empty((0,), dtype=torch.int64, device=ring_table.device)
    rows = req_pool_indices.to(dtype=torch.int64, device=ring_table.device).unsqueeze(1)
    offsets = torch.arange(
        num_tokens, dtype=torch.int64, device=ring_table.device
    ).unsqueeze(0)
    pos = seq_lens.to(dtype=torch.int64, device=ring_table.device).unsqueeze(1) + offsets
    return ring_table[rows, pos].reshape(-1).to(torch.int64).contiguous()


def build_text_mrope_positions(positions: torch.Tensor) -> torch.Tensor:
    """Build contiguous ``(3, N)`` text-only MRoPE positions from 1-D ``(N,)`` positions."""
    pos_1d = positions.to(dtype=torch.int64).reshape(-1)
    return pos_1d.unsqueeze(0).expand(3, -1).contiguous()


def build_draft_extend_ring_kv_indices(
    ring_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sink_tokens: int,
    window_tokens: int,
    num_tokens_per_req: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed-shape, zero-sync, CUDA-graph-safe ``(kv_indices, cum_kv_seq_len)`` for ``DRAFT_EXTEND_V2``.

    ``seq_lens`` is post-write length (includes the ``T = num_tokens_per_req`` queries).
    Each request ``i`` with post-write length ``L_i`` attends to:
        ``[0, S) U [max(S, L_i - (W_win + T)), L_i)``
    which has length ``min(L_i, S + W_win + T)``. Because the last ``T`` entries are
    always logical positions ``L_i - T .. L_i - 1``, standard causal masking aligns
    every query ``0..T-1`` exactly without a custom mask or ring wraparound.

    Uses a static-shape ``scatter_`` into a ``(bs * max_keep + 1,)`` buffer (with an extra
    dump slot at index ``bs * max_keep`` for masked-out positions) and returns ``out[:-1]``
    of fixed shape ``(bs * max_keep,)`` with zero D2H syncs or dynamic shapes.
    """
    device = ring_table.device
    bs = int(req_pool_indices.shape[0])
    if bs == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )
    s = int(sink_tokens)
    w = int(window_tokens)
    t = int(num_tokens_per_req)
    max_keep = s + w + t
    if max_keep <= 0:
        raise ValueError(
            f"sink_tokens ({s}) + window_tokens ({w}) + num_tokens_per_req ({t}) must be > 0."
        )

    seq_lens_i64 = seq_lens.to(dtype=torch.int64, device=device)
    clipped_lens = seq_lens_i64.clamp(min=0, max=max_keep)
    cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
    cum_kv_seq_len[1:] = torch.cumsum(clipped_lens.to(torch.int32), dim=0)

    pos_in_row = torch.arange(max_keep, dtype=torch.int64, device=device).unsqueeze(0)
    shift = (seq_lens_i64 - max_keep).clamp(min=0).unsqueeze(1)
    logical_pos = torch.where(pos_in_row < s, pos_in_row, pos_in_row + shift)
    logical_pos_safe = logical_pos.clamp(min=0, max=ring_table.shape[1] - 1)

    rows = req_pool_indices.to(dtype=torch.int64, device=device).unsqueeze(1)
    gathered = ring_table[rows, logical_pos_safe].to(torch.int32)
    valid = pos_in_row < clipped_lens.unsqueeze(1)

    total_cap = bs * max_keep
    row_base = cum_kv_seq_len[:-1].to(torch.int64).unsqueeze(1)
    dest = torch.where(valid, row_base + pos_in_row, total_cap)
    out = torch.zeros((total_cap + 1,), dtype=torch.int32, device=device)
    out.scatter_(0, dest.reshape(-1), gathered.reshape(-1))
    return out[:-1], cum_kv_seq_len


def select_prefill_ring_keep_indices(
    prefix_len: int,
    extend_len: int,
    total_prompt_len: int,
    sink_tokens: int,
    window_tokens: int,
) -> list[int]:
    """Return local offsets in ``[0, extend_len)`` that fall in the prompt's ring keep set.

    A prompt of total length ``P = total_prompt_len`` only retains logical positions in
        ``Keep = [0, S) U [max(S, P - W_win), P)``
    once decode starts. Returning only the intersection with ``[prefix_len, prefix_len + extend_len)``
    guarantees:
    - Total ring writes across all chunks of the prompt are ``min(P, S + W_win) <= S + W_win``.
    - Intermediate chunks outside ``Keep`` return ``[]`` and can skip draft prefill completely.
    - Zero ring page wraparound ever occurs during chunked prefill.
    """
    prefix_len = int(prefix_len)
    extend_len = int(extend_len)
    total_prompt_len = int(total_prompt_len)
    sink_tokens = int(sink_tokens)
    window_tokens = int(window_tokens)

    if prefix_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}.")
    if extend_len < 0:
        raise ValueError(f"extend_len must be >= 0, got {extend_len}.")
    chunk_end = prefix_len + extend_len
    if total_prompt_len < chunk_end:
        raise ValueError(
            f"total_prompt_len ({total_prompt_len}) < prefix_len + extend_len ({chunk_end})."
        )
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}.")
    if window_tokens <= 0:
        raise ValueError(f"window_tokens must be > 0, got {window_tokens}.")
    if extend_len == 0:
        return []

    keep: list[int] = []

    # Interval 1: sink [0, min(S, P))
    sink_hi = min(sink_tokens, total_prompt_len)
    lo1 = max(prefix_len, 0)
    hi1 = min(chunk_end, sink_hi)
    if lo1 < hi1:
        keep.extend(range(lo1 - prefix_len, hi1 - prefix_len))

    # Interval 2: local tail [max(S, P - W_win), P)
    tail_lo = max(sink_tokens, total_prompt_len - window_tokens)
    lo2 = max(prefix_len, tail_lo)
    hi2 = min(chunk_end, total_prompt_len)
    if lo2 < hi2:
        keep.extend(range(lo2 - prefix_len, hi2 - prefix_len))

    return keep
