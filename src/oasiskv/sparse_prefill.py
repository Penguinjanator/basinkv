"""SphereIndex-driven block-sparse prefill (cold-prefill TTFT; analysis-next-breakthroughs-and-walls.md §2.2 Path 1).

During streaming chunked prefill, chunk `k` covers queries `[p, p + e)` and must attend to all prior tokens
`[0, p)` that already live in host slabs, plus causal self-attention over `[p, p + e)`. The SphereIndex INT4
centroids for every sealed prior block are already resident on the GPU, so we can score them cheaply and fetch /
attend only a subset of prior blocks:

  1. Partition the chunk into `B_q`-token query blocks and score each block's mean query against all sealed prior
     SphereIndex blocks in one launch (`score_qblocks_against_sphere`, optionally with the `__dp4a` kernel).
  2. Per KV head, always keep `Sink(sink_tokens)` and `Local(local_window)` (the most recent prior tokens, which
     also covers the partially sealed last block). Among the remaining candidates, pick a chunk-level union budget
     of `union_topk_tokens` blocks shared across heads (round-robin by per-head rank), then a per-query-block
     `Top-K(topk_tokens)` restricted to that union.
  3. The chunk fetches only the union of selected prior blocks from host memory (PCIe traffic), and each query
     block attends only to its own selected blocks (attention FLOPs), with an exact online-softmax merge against
     causal self-attention over the current chunk.

Strict causality: scoring reads only sealed blocks `[0, prior_len // B)`; selection never references a block at or
beyond `ceil(prior_len / B)`, and gathered tokens are clipped to `< prior_len`.

`block_sparse_prefill_attention` is an exact PyTorch reference (it matches dense causal attention bit-for-bit up to
FP32 rounding when every prior block is selected). It applies the block mask densely, so it proves semantics, not
speed: realizing the attention-FLOP savings on GPU needs a block-sparse (BSR) FlashInfer/Triton kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import torch
import torch.nn.functional as F

from .sphere_index_cuda import score_qblocks_against_sphere

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/no-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_LOG2E = 1.0 / math.log(2.0)
_LN2 = math.log(2.0)
_TRITON_SUPPORTED_HEAD_DIMS = (64, 128, 256, 512)

__all__ = [
    "SparsePrefillConfig",
    "SparsePrefillSelection",
    "select_sparse_prefill_blocks",
    "block_sparse_prefill_attention",
    "masked_prefill_attn_with_lse",
    "triton_masked_prefill_attn_with_lse",
    "merge_attn_states_lse",
    "gather_union_kv",
]


@dataclass(frozen=True)
class SparsePrefillConfig:
    """Block-sparse prefill knobs. All lengths are in tokens and rounded up to whole KV blocks.

    `union_topk_tokens` is the chunk-level budget of Top-K prior tokens fetched from host memory, shared across
    all KV heads (host slabs are read token-major across heads). `None` resolves to `2 * topk_tokens`.
    Sparse selection runs only when `enabled`, `layer_id >= dense_first_n_layers` and
    `prior_len >= min_context_for_sparse`; otherwise callers keep the exact dense path.
    """

    enabled: bool = False
    q_block_size: int = 128
    sink_tokens: int = 64
    local_window: int = 8192
    topk_tokens: int = 8192
    dense_first_n_layers: int = 2
    min_context_for_sparse: int = 16384
    use_dp4a: bool = True
    union_topk_tokens: int | None = None
    gqa_reduce: str = "max"

    def __post_init__(self) -> None:
        if self.q_block_size <= 0:
            raise ValueError(f"q_block_size must be >= 1, got {self.q_block_size}")
        for name in ("sink_tokens", "local_window", "topk_tokens", "dense_first_n_layers", "min_context_for_sparse"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.union_topk_tokens is not None and self.union_topk_tokens < 0:
            raise ValueError(f"union_topk_tokens must be >= 0 or None, got {self.union_topk_tokens}")
        if self.gqa_reduce not in ("max", "mean"):
            raise ValueError(f"gqa_reduce must be 'max' or 'mean', got {self.gqa_reduce!r}")

    @property
    def resolved_union_topk_tokens(self) -> int:
        return 2 * self.topk_tokens if self.union_topk_tokens is None else int(self.union_topk_tokens)

    def dense_reason(self, layer_id: int | None, prior_len: int) -> str | None:
        """Why this (layer, chunk) must stay dense, or `None` when sparse selection applies."""
        if not self.enabled:
            return "disabled"
        if prior_len <= 0:
            return "first_chunk"
        if layer_id is not None and layer_id < self.dense_first_n_layers:
            return "dense_layer"
        if prior_len < self.min_context_for_sparse:
            return "short_context"
        return None


@dataclass
class SparsePrefillSelection:
    """Result of `select_sparse_prefill_blocks` for one chunk and one layer.

    - `union_blocks`: `(U,)` int64 sorted unique prior block ids, unified across KV heads and query blocks
      (exactly the blocks to fetch from host memory). When `dense` is True it is every prior block.
    - `union_block_lens`: `(U,)` int64 valid tokens per union block (only the last prior block can be partial).
    - `qblock_mask`: `(N_qblk, H_kv, U)` bool, which union blocks each query block / KV head attends to.
      `None` means every query attends every union block (always the case when `dense`).
    """

    dense: bool
    dense_reason: str | None
    prior_len: int
    kv_block_size: int
    q_block_size: int
    union_blocks: torch.Tensor
    union_block_lens: torch.Tensor
    qblock_mask: torch.Tensor | None
    telemetry: dict[str, Any]

    @property
    def union_tokens(self) -> int:
        return int(self.telemetry["union_tokens"])

    def token_runs(self) -> list[tuple[int, int]]:
        """Merge consecutive union blocks into `(tok_start, n_tok)` host reads clipped to `prior_len`."""
        blocks = self.union_blocks.tolist()
        B, p = self.kv_block_size, self.prior_len
        runs: list[tuple[int, int]] = []
        run_start = run_end = -1
        for b in blocks:
            if b == run_end:
                run_end = b + 1
                continue
            if run_start >= 0:
                runs.append((run_start * B, min(run_end * B, p) - run_start * B))
            run_start, run_end = b, b + 1
        if run_start >= 0:
            runs.append((run_start * B, min(run_end * B, p) - run_start * B))
        return runs

    def token_union_index(self) -> torch.Tensor:
        """`(T_u,)` int64: union position of each gathered token, in `token_runs()` order."""
        idx = torch.arange(self.union_blocks.numel(), dtype=torch.int64, device=self.union_blocks.device)
        return torch.repeat_interleave(idx, self.union_block_lens)


def _block_lens(blocks: torch.Tensor, kv_block_size: int, prior_len: int) -> torch.Tensor:
    starts = blocks * kv_block_size
    return (torch.clamp(starts + kv_block_size, max=prior_len) - starts).to(torch.int64)


def _dense_selection(
    reason: str,
    prior_len: int,
    kv_block_size: int,
    q_block_size: int,
    n_qblk: int,
    chunk_len: int,
    device: torch.device,
) -> SparsePrefillSelection:
    m_prior = (prior_len + kv_block_size - 1) // kv_block_size
    blocks = torch.arange(m_prior, dtype=torch.int64, device=device)
    lens = _block_lens(blocks, kv_block_size, prior_len)
    telemetry = {
        "dense": True,
        "dense_reason": reason,
        "prior_len": prior_len,
        "chunk_len": chunk_len,
        "n_qblocks": n_qblk,
        "total_prior_blocks": m_prior,
        "union_selected_blocks": m_prior,
        "union_tokens": prior_len,
        "per_head_union_blocks_mean": float(m_prior),
        "pcie_reduction_ratio": 0.0,
        "attn_flop_reduction_ratio": 0.0,
        "prior_attn_flop_reduction_ratio": 0.0,
    }
    return SparsePrefillSelection(
        dense=True,
        dense_reason=reason,
        prior_len=prior_len,
        kv_block_size=kv_block_size,
        q_block_size=q_block_size,
        union_blocks=blocks,
        union_block_lens=lens,
        qblock_mask=None,
        telemetry=telemetry,
    )


def _rank_single_qblock_candidates(qb_scores: torch.Tensor, keep_n: int, eligible: torch.Tensor) -> torch.Tensor:
    """Head-balanced priority selection within a single query block `qb_scores: (H_kv, n_cand)`.

    Strictly depends ONLY on `qb_scores` and `eligible` (never on future query blocks).
    Returns `(n_cand,)` bool marking at most `keep_n` newly admitted blocks.
    """
    n_cand = qb_scores.shape[-1]
    out = torch.zeros((n_cand,), dtype=torch.bool, device=qb_scores.device)
    if keep_n <= 0 or not bool(eligible.any().item()):
        return out
    elig_idx = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
    n_elig = int(elig_idx.numel())
    if keep_n >= n_elig:
        out[elig_idx] = True
        return out
    sub = qb_scores[:, elig_idx].double()  # (H_kv, n_elig)
    order = torch.argsort(sub, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    ar = torch.arange(n_elig, dtype=order.dtype, device=order.device).expand_as(order)
    rank.scatter_(1, order, ar)
    best_rank = rank.amin(dim=0).double()
    finite = torch.isfinite(sub)
    lo = torch.where(finite, sub, torch.inf).amin(dim=1, keepdim=True)
    hi = torch.where(finite, sub, -torch.inf).amax(dim=1, keepdim=True)
    span = torch.clamp(hi - lo, min=1e-30)
    norm = torch.where(finite, (sub - lo) / span, 0.0).amax(dim=0)
    priority = -best_rank + 0.5 * norm
    chosen = elig_idx[torch.topk(priority, keep_n).indices]
    out[chosen] = True
    return out


def _select_causal_union_and_masks(
    scores: torch.Tensor,
    k_eff: int,
    u_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly prefix-causal block selection with bounded chunk-level H2D union.

    Processes query blocks in strict causal order `qb = 0, 1, ..., N_qblk - 1`, maintaining a
    monotonically growing prefix pool `U_qb` capped at `u_blocks`:
      1. `qb` proposes its unconstrained Top-K `k_eff` blocks per KV head from `scores[qb]`.
      2. Newly requested blocks enter `U_qb` up to the remaining union budget (if the budget fills
         inside `qb`, ties are ranked solely by `scores[qb]`).
      3. `qb` picks its final Top-K `k_eff` blocks inside `U_qb`.
    Because `U_qb` depends ONLY on query blocks `0..qb`, perturbing any later query block `qb' > qb`
    cannot change `U_qb` or `cand_sel[qb]` by a single bit, while every `qb` still receives `k_eff`
    blocks whenever `u_blocks >= k_eff`.
    """
    n_qblk, h_kv, n_cand = scores.shape
    dev = scores.device
    cand_sel = torch.zeros((n_qblk, h_kv, n_cand), dtype=torch.bool, device=dev)
    if k_eff <= 0 or u_blocks <= 0 or n_cand == 0:
        return torch.zeros((n_cand,), dtype=torch.bool, device=dev), cand_sel

    raw_top = torch.topk(scores, k_eff, dim=-1).indices  # (N_qblk, H_kv, k_eff)
    raw_sel = torch.zeros((n_qblk, h_kv, n_cand), dtype=torch.bool, device=dev)
    raw_sel.scatter_(-1, raw_top, True)
    raw_union = raw_sel.any(dim=(0, 1))
    if u_blocks >= n_cand or int(raw_union.sum().item()) <= u_blocks:
        return raw_union, raw_sel

    union_cand = torch.zeros((n_cand,), dtype=torch.bool, device=dev)
    remaining = int(u_blocks)
    for qb in range(n_qblk):
        if remaining > 0:
            newly_wanted = raw_sel[qb].any(dim=0) & (~union_cand)
            n_new = int(newly_wanted.sum().item())
            if n_new > 0:
                if n_new <= remaining:
                    union_cand |= newly_wanted
                    remaining -= n_new
                    # Every block in raw_sel[qb] is now in union_cand.
                    cand_sel[qb] = raw_sel[qb]
                    continue
                union_cand |= _rank_single_qblock_candidates(scores[qb], remaining, newly_wanted)
                remaining = 0
        # Budget saturated before or during qb: select qb's Top-K strictly inside causal prefix pool U_qb.
        n_pool = int(union_cand.sum().item())
        k_qb = min(k_eff, n_pool)
        if k_qb > 0:
            masked_qb = scores[qb].masked_fill(~union_cand.view(1, n_cand), -torch.inf)
            top_qb = torch.topk(masked_qb, k_qb, dim=-1).indices
            cand_sel[qb].scatter_(-1, top_qb, True)
            cand_sel[qb] &= union_cand.view(1, n_cand)
    return union_cand, cand_sel


@torch.no_grad()
def select_sparse_prefill_blocks(
    q_chunk: torch.Tensor,
    sphere_k_int4: torch.Tensor,
    sphere_scales: torch.Tensor,
    sphere_radii: torch.Tensor,
    prior_len: int,
    kv_block_size: int,
    cfg: SparsePrefillConfig,
    *,
    signs: torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    layer_id: int | None = None,
) -> SparsePrefillSelection:
    """Select `Sink U Local U Top-K` prior blocks for every query block of a prefill chunk.

    Args:
      q_chunk: `(chunk_len, H_q, D)` queries of the current chunk (positions `[prior_len, prior_len + chunk_len)`).
      sphere_k_int4 / sphere_scales / sphere_radii: the request's SphereIndex for this layer,
        `(H_kv, M_max, D//2)` uint8, `(H_kv, M_max)` float32, `(H_kv, M_max, 2)` float16.
      prior_len: number of prior tokens already in host memory (`p`).
      kv_block_size: tokens per SphereIndex block (`B`).
      signs / rope_dim / beta: SphereIndex RWHT signs, RoPE split and radius weight (same as decode scoring).
      layer_id: full-attention layer index, used for `dense_first_n_layers`.

    Returns a `SparsePrefillSelection`. When the configuration says dense, or the budget already covers every
    prior block, it returns `dense=True` with all prior blocks so callers can keep the exact dense path.
    Host syncs: one `.item()`-style readback for telemetry; prefill is eager, so this is acceptable.
    """
    if q_chunk.ndim != 3:
        raise ValueError(f"q_chunk must be 3D (chunk_len, H_q, D), got {tuple(q_chunk.shape)}")
    if sphere_k_int4.ndim != 3:
        raise ValueError(f"sphere_k_int4 must be 3D (H_kv, M_max, D//2), got {tuple(sphere_k_int4.shape)}")
    if kv_block_size <= 0:
        raise ValueError(f"kv_block_size must be >= 1, got {kv_block_size}")
    if prior_len < 0:
        raise ValueError(f"prior_len must be >= 0, got {prior_len}")
    chunk_len, h_q, d = q_chunk.shape
    h_kv, m_max, d_half = sphere_k_int4.shape
    if d_half * 2 != d or h_q % h_kv != 0:
        raise ValueError(f"q_chunk {tuple(q_chunk.shape)} incompatible with SphereIndex {tuple(sphere_k_int4.shape)}")
    B, Bq = int(kv_block_size), int(cfg.q_block_size)
    m_prior = (prior_len + B - 1) // B
    m_sealed = prior_len // B
    if m_prior > m_max:
        raise ValueError(f"prior_len={prior_len} needs {m_prior} blocks but SphereIndex holds only M_max={m_max}")
    n_qblk = (chunk_len + Bq - 1) // Bq
    dev = q_chunk.device

    reason = cfg.dense_reason(layer_id, prior_len)
    if reason is None and chunk_len == 0:
        reason = "empty_chunk"

    sink_end = min((cfg.sink_tokens + B - 1) // B, m_prior)
    # Local window always reaches the newest prior block, including a partially sealed one at index m_sealed.
    local_start = min(max(0, prior_len - cfg.local_window) // B, m_sealed)
    cand_end = max(sink_end, min(local_start, m_sealed))
    n_cand = cand_end - sink_end
    k_blocks = (cfg.topk_tokens + B - 1) // B
    u_blocks = (cfg.resolved_union_topk_tokens + B - 1) // B
    if reason is None and n_cand <= min(k_blocks, u_blocks):
        reason = "budget_covers_context"
    if reason is not None:
        return _dense_selection(reason, prior_len, B, Bq, n_qblk, chunk_len, dev)

    # 1. Score every query block against sealed candidate blocks only (strictly causal:
    #    blocks < m_sealed and intra-block representative q[qb * Bq], so no future token
    #    inside or after a query block can influence an earlier token's block mask).
    scores = score_qblocks_against_sphere(
        q_chunk,
        sphere_k_int4,
        sphere_scales,
        sphere_radii,
        signs,
        cand_end,
        rope_dim,
        q_block_size=Bq,
        beta=beta,
        gqa_reduce=cfg.gqa_reduce,
        use_dp4a=cfg.use_dp4a,
        causal_rep=True,
    )[:, :, sink_end:cand_end]
    scores = torch.nan_to_num(scores, nan=-torch.inf)

    # 2. Prefix-causal selection with bounded chunk-level H2D union
    #    (later query blocks can NEVER change an earlier query block's pool or Top-K picks).
    k_eff = min(k_blocks, n_cand)
    union_cand, cand_sel = _select_causal_union_and_masks(scores, k_eff, u_blocks)

    full = torch.zeros((n_qblk, h_kv, m_prior), dtype=torch.bool, device=dev)
    full[..., :sink_end] = True
    full[..., local_start:] = True
    full[..., sink_end:cand_end] |= cand_sel

    # 3. Unified union across heads and query blocks (= host blocks to fetch), and compact per-qblock mask.
    union_any = full.any(dim=1).any(dim=0)
    union_blocks = torch.nonzero(union_any, as_tuple=False).flatten().to(torch.int64)
    union_lens = _block_lens(union_blocks, B, prior_len)
    qblock_mask = full[:, :, union_blocks].contiguous()

    # 4. Telemetry (PCIe traffic and attention (query, key) pair counts per KV head).
    all_lens = _block_lens(torch.arange(m_prior, dtype=torch.int64, device=dev), B, prior_len)
    q_cnt = torch.full((n_qblk,), Bq, dtype=torch.int64, device=dev)
    q_cnt[-1] = chunk_len - (n_qblk - 1) * Bq
    sel_tok = (full.to(torch.int64) * all_lens.view(1, 1, m_prior)).sum(dim=-1)  # (N, H_kv)
    sparse_prior_pairs = int((q_cnt.view(n_qblk, 1) * sel_tok).sum().item())
    dense_prior_pairs = chunk_len * h_kv * prior_len
    chunk_pairs = h_kv * chunk_len * (chunk_len + 1) // 2
    union_tokens = int(union_lens.sum().item())
    telemetry = {
        "dense": False,
        "dense_reason": None,
        "prior_len": prior_len,
        "chunk_len": chunk_len,
        "n_qblocks": n_qblk,
        "total_prior_blocks": m_prior,
        "union_selected_blocks": int(union_blocks.numel()),
        "union_tokens": union_tokens,
        "per_head_union_blocks_mean": float(full.any(dim=0).sum(dim=-1).float().mean().item()),
        "pcie_reduction_ratio": 1.0 - union_tokens / prior_len,
        "attn_flop_reduction_ratio": 1.0 - (sparse_prior_pairs + chunk_pairs) / (dense_prior_pairs + chunk_pairs),
        "prior_attn_flop_reduction_ratio": 1.0 - sparse_prior_pairs / max(dense_prior_pairs, 1),
    }
    return SparsePrefillSelection(
        dense=False,
        dense_reason=None,
        prior_len=prior_len,
        kv_block_size=B,
        q_block_size=Bq,
        union_blocks=union_blocks,
        union_block_lens=union_lens,
        qblock_mask=qblock_mask,
        telemetry=telemetry,
    )


def gather_union_kv(
    k_prior: torch.Tensor,
    v_prior: torch.Tensor,
    selection: SparsePrefillSelection,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather union tokens from dense `(>= prior_len, H, D)` prior K/V in `token_runs()` order (tests/benchmarks)."""
    runs = selection.token_runs()
    if not runs:
        empty = k_prior[:0]
        return empty, v_prior[:0]
    ks = torch.cat([k_prior[s : s + n] for s, n in runs], dim=0)
    vs = torch.cat([v_prior[s : s + n] for s, n in runs], dim=0)
    return ks, vs


def merge_attn_states_lse(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    lse_base: str = "ln",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact NaN-safe online-softmax merge of two FP32 partial states; `-inf` LSE marks an empty segment."""
    if lse_base not in ("ln", "log2"):
        raise ValueError(f"unsupported lse_base: {lse_base!r}")
    exp = torch.exp if lse_base == "ln" else torch.exp2
    log = torch.log if lse_base == "ln" else torch.log2
    a = lse_a.float()
    b = lse_b.float()
    m = torch.maximum(a, b)
    fa = torch.isfinite(a)
    fb = torch.isfinite(b)
    m_safe = torch.where(torch.isfinite(m), m, 0.0)
    wa = torch.where(fa, exp(a - m_safe), 0.0)
    wb = torch.where(fb, exp(b - m_safe), 0.0)
    den = wa + wb
    den_safe = torch.where(den > 0.0, den, 1.0)
    lse = torch.where(fa | fb, m_safe + log(den_safe), -torch.inf)
    o = (wa / den_safe).unsqueeze(-1) * o_a.float() + (wb / den_safe).unsqueeze(-1) * o_b.float()
    return o, lse


if _HAS_TRITON:

    @triton.jit
    def _triton_masked_prefill_attn_kernel(
        Q,
        K,
        V,
        Out,
        Lse,
        BlkAny,
        BlkAll,
        KeyMask,
        sq_m,
        sq_h,
        sq_d,
        sk_n,
        sk_h,
        sk_d,
        sv_n,
        sv_h,
        sv_d,
        so_m,
        so_h,
        so_d,
        sl_m,
        sl_h,
        sba_q,
        sba_h,
        sba_nb,
        sbl_q,
        sbl_h,
        sbl_nb,
        skm_q,
        skm_h,
        skm_n,
        qk_scale,
        e,
        t_len,
        n_nb,
        G,
        q_block_size,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_MASK: tl.constexpr,
        CAUSAL: tl.constexpr,
        LSE_LN: tl.constexpr,
    ):
        # Grid: (H_q, cdiv(e, BLOCK_M)). Varying H_q fastest keeps GQA query heads sharing
        # the same h_kv co-resident in L2 for K/V tile reuse.
        h_q = tl.program_id(0)
        pid_m = tl.program_id(1)
        h_kv = h_q // G

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < e
        qb = start_m // q_block_size

        q_ptrs = Q + offs_m[:, None] * sq_m + h_q * sq_h + offs_d[None, :] * sq_d
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        has_seen = tl.zeros([BLOCK_M], dtype=tl.int32)

        if CAUSAL:
            max_row = tl.minimum(start_m + BLOCK_M - 1, e - 1)
            max_k = max_row + (t_len - e)
            nb_end = tl.where(max_k < 0, 0, tl.minimum(n_nb, (max_k // BLOCK_N) + 1))
        else:
            nb_end = n_nb

        for nb in range(0, nb_end):
            if HAS_MASK:
                do_tile = tl.load(BlkAny + qb * sba_q + h_kv * sba_h + nb * sba_nb) != 0
            else:
                do_tile = True
            if do_tile:
                start_n = nb * BLOCK_N
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < t_len

                k_ptrs = K + offs_n[:, None] * sk_n + h_kv * sk_h + offs_d[None, :] * sk_d
                k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
                qk = tl.dot(q, tl.trans(k)) * qk_scale

                valid = mask_n[None, :]
                if HAS_MASK:
                    is_all = tl.load(BlkAll + qb * sbl_q + h_kv * sbl_h + nb * sbl_nb)
                    if is_all == 0:
                        km = tl.load(
                            KeyMask + qb * skm_q + h_kv * skm_h + offs_n * skm_n,
                            mask=mask_n,
                            other=0,
                        ) != 0
                        valid = valid & km[None, :]
                if CAUSAL:
                    valid = valid & (offs_n[None, :] <= (offs_m[:, None] + (t_len - e)))

                has_seen = has_seen | tl.max(valid.to(tl.int32), 1)
                qk = tl.where(valid, qk, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
                p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij_safe))

                v_ptrs = V + offs_n[:, None] * sv_n + h_kv * sv_h + offs_d[None, :] * sv_d
                v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, 1)
                m_i = m_ij

        valid_row = has_seen != 0
        l_safe = tl.where(valid_row, l_i, 1.0)
        out = tl.where(valid_row[:, None], acc / l_safe[:, None], 0.0)
        lse_log2 = tl.where(valid_row, m_i + tl.math.log2(l_safe), float("-inf"))
        if LSE_LN:
            lse_out = tl.where(valid_row, lse_log2 * 0.6931471805599453, float("-inf"))
        else:
            lse_out = lse_log2

        out_ptrs = Out + offs_m[:, None] * so_m + h_q * so_h + offs_d[None, :] * so_d
        tl.store(out_ptrs, out, mask=mask_m[:, None])
        lse_ptrs = Lse + offs_m * sl_m + h_q * sl_h
        tl.store(lse_ptrs, lse_out, mask=mask_m)


def _select_triton_block_m(q_block_size: int, has_mask: bool, head_dim: int = 0) -> int | None:
    if head_dim >= 512:
        if not has_mask:
            return 16
        return 16 if (q_block_size >= 16 and q_block_size % 16 == 0) else None
    if not has_mask:
        return 64
    for bm in (64, 32, 16):
        if q_block_size >= bm and q_block_size % bm == 0:
            return bm
    return None


def _can_use_triton_masked_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor | None,
    q_block_size: int,
) -> bool:
    if not _HAS_TRITON or not q.is_cuda or not k.is_cuda or not v.is_cuda:
        return False
    if os.environ.get("OASISKV_DISABLE_TRITON_SPARSE_PREFILL", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    d = int(q.shape[-1])
    if d not in _TRITON_SUPPORTED_HEAD_DIMS:
        return False
    if _select_triton_block_m(q_block_size, key_mask is not None, d) is None:
        return False
    return True


def triton_masked_prefill_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    *,
    key_mask: torch.Tensor | None = None,
    q_block_size: int = 128,
    causal: bool = False,
    lse_base: str = "ln",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton FlashAttention-2 block-sparse prefill attention returning FP32 `(out, lse)`.

    Skips inactive `BLOCK_N` key tiles completely via a two-level `(blk_any, blk_all)` block mask and
    handles empty rows (zero visible keys) NaN-safely with `out = 0`, `lse = -inf`.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    if lse_base not in ("ln", "log2"):
        raise ValueError(f"unsupported lse_base: {lse_base!r}")
    e, h_q, d = q.shape
    t_len, h_kv, dk = k.shape
    if dk != d or v.shape != (t_len, h_kv, d):
        raise ValueError(f"incompatible Q/K/V shapes: {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("triton_masked_prefill_attn_with_lse requires CUDA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(f"triton_masked_prefill_attn_with_lse requires matching fp16/bf16 Q/K/V, got {q.dtype}/{k.dtype}/{v.dtype}")
    if d not in _TRITON_SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be in {_TRITON_SUPPORTED_HEAD_DIMS}, got {d}")

    has_mask = key_mask is not None
    block_m = _select_triton_block_m(q_block_size, has_mask, d)
    if block_m is None:
        raise ValueError(f"q_block_size={q_block_size} must be a multiple of 16/32/64 for Triton masked prefill")

    n_qblk = (e + q_block_size - 1) // q_block_size
    if has_mask and tuple(key_mask.shape) != (n_qblk, h_kv, t_len):
        raise ValueError(f"key_mask must have shape {(n_qblk, h_kv, t_len)}, got {tuple(key_mask.shape)}")

    out = torch.zeros((e, h_q, d), dtype=torch.float32, device=q.device)
    lse = torch.full((e, h_q), -torch.inf, dtype=torch.float32, device=q.device)
    if e == 0 or t_len == 0:
        return out, lse

    # Keep shared memory and register pressure comfortable on sm_75..sm_90 (T4/L4/A100/H100).
    # Use num_stages=1 when HAS_MASK=True (avoids Triton 3 pipeliner miscompile around dynamic
    # tile-skip branches) or when d >= 512 (keeps SMEM <= 64 KB).
    block_n = 32 if d >= 256 else 64
    num_warps = 8 if (d == 256 and block_m >= 64) else 4
    num_stages = 1 if (has_mask or d >= 512) else 2
    n_nb = (t_len + block_n - 1) // block_n

    if has_mask:
        assert key_mask is not None
        km_u8 = key_mask.to(device=q.device, dtype=torch.uint8).contiguous()
        pad = n_nb * block_n - t_len
        km_pad = F.pad(km_u8, (0, pad), value=0) if pad > 0 else km_u8
        km_blk = km_pad.view(n_qblk, h_kv, n_nb, block_n)
        blk_any = km_blk.any(dim=-1).to(torch.uint8).contiguous()
        blk_all = km_blk.all(dim=-1).to(torch.uint8).contiguous()
        sba_q, sba_h, sba_nb = blk_any.stride()
        sbl_q, sbl_h, sbl_nb = blk_all.stride()
        skm_q, skm_h, skm_n = km_u8.stride()
    else:
        blk_any = blk_all = km_u8 = q
        sba_q = sba_h = sba_nb = 0
        sbl_q = sbl_h = sbl_nb = 0
        skm_q = skm_h = skm_n = 0

    grid = (h_q, (e + block_m - 1) // block_m)
    _triton_masked_prefill_attn_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        blk_any,
        blk_all,
        km_u8,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        sba_q,
        sba_h,
        sba_nb,
        sbl_q,
        sbl_h,
        sbl_nb,
        skm_q,
        skm_h,
        skm_n,
        float(sm_scale) * _LOG2E,
        e,
        t_len,
        n_nb,
        h_q // h_kv,
        q_block_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=d,
        HAS_MASK=has_mask,
        CAUSAL=causal,
        LSE_LN=(lse_base == "ln"),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def masked_prefill_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    *,
    key_mask: torch.Tensor | None = None,
    q_block_size: int = 128,
    causal: bool = False,
    lse_base: str = "ln",
    max_score_elems: int = 1 << 25,
    use_triton: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact attention of `q (e, H_q, D)` over `k / v (T, H_kv, D)` with an optional per-query-block key mask.

    - `key_mask`: `(ceil(e / q_block_size), H_kv, T)` bool; query `i` of KV head `h` sees key `t` iff
      `key_mask[i // q_block_size, h, t]`.
    - `causal`: bottom-right aligned causal mask (query `i` sees keys `t <= i + T - e`).
    - `use_triton`: `None` (default) auto-dispatches to the fused Triton block-sparse kernel on CUDA for
      matching fp16/bf16 tensors with `D in (64, 128, 256, 512)` and `q_block_size` a multiple of 16; `True`
      forces Triton; `False` forces the PyTorch FP32 reference.

    Returns `(out (e, H_q, D) float32, lse (e, H_q) float32)`. Rows with no visible key get `out = 0`,
    `lse = -inf`, so they merge as empty segments.
    """
    if use_triton is True or (use_triton is None and _can_use_triton_masked_prefill(q, k, v, key_mask, q_block_size)):
        return triton_masked_prefill_attn_with_lse(
            q,
            k,
            v,
            sm_scale,
            key_mask=key_mask,
            q_block_size=q_block_size,
            causal=causal,
            lse_base=lse_base,
        )
    if lse_base not in ("ln", "log2"):
        raise ValueError(f"unsupported lse_base: {lse_base!r}")
    e, h_q, d = q.shape
    t_len, h_kv, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    g = h_q // h_kv
    n_qblk = (e + q_block_size - 1) // q_block_size
    if key_mask is not None and tuple(key_mask.shape) != (n_qblk, h_kv, t_len):
        raise ValueError(f"key_mask must have shape {(n_qblk, h_kv, t_len)}, got {tuple(key_mask.shape)}")
    out = torch.zeros((e, h_q, d), dtype=torch.float32, device=q.device)
    lse = torch.full((e, h_q), -torch.inf, dtype=torch.float32, device=q.device)
    if e == 0 or t_len == 0:
        return out, lse

    kf = k.float().permute(1, 0, 2)  # (H_kv, T, D)
    vf = v.float().permute(1, 0, 2)
    per_blk = max(1, h_q * q_block_size * t_len)
    blks_per_group = max(1, max_score_elems // per_blk)
    t_idx = torch.arange(t_len, device=q.device)
    for b0 in range(0, n_qblk, blks_per_group):
        b1 = min(n_qblk, b0 + blks_per_group)
        r0, r1 = b0 * q_block_size, min(e, b1 * q_block_size)
        r = r1 - r0
        qf = q[r0:r1].float().view(r, h_kv, g, d).permute(1, 2, 0, 3)  # (H_kv, G, r, D)
        s = torch.einsum("hgrd,htd->hgrt", qf, kf) * sm_scale
        vis = torch.ones((h_kv, 1, r, t_len), dtype=torch.bool, device=q.device)
        if key_mask is not None:
            row_blk = (torch.arange(r0, r1, device=q.device) // q_block_size) - b0
            km = key_mask[b0:b1].permute(1, 0, 2)  # (H_kv, nb, T)
            vis = vis & km[:, row_blk, :].unsqueeze(1)
        if causal:
            rows = torch.arange(r0, r1, device=q.device).view(r, 1) + (t_len - e)
            vis = vis & (t_idx.view(1, t_len) <= rows).view(1, 1, r, t_len)
        s = s.masked_fill(~vis, -torch.inf)
        m = s.amax(dim=-1, keepdim=True)
        m_safe = torch.where(torch.isfinite(m), m, 0.0)
        p = torch.exp(s - m_safe)
        den = p.sum(dim=-1, keepdim=True)
        den_safe = torch.where(den > 0.0, den, 1.0)
        o = torch.einsum("hgrt,htd->hgrd", p, vf) / den_safe
        l_ln = torch.where(den > 0.0, m_safe + torch.log(den_safe), -torch.inf).squeeze(-1)  # (H_kv, G, r)
        out[r0:r1] = o.permute(2, 0, 1, 3).reshape(r, h_q, d)
        l_out = l_ln.permute(2, 0, 1).reshape(r, h_q)
        lse[r0:r1] = l_out * _LOG2E if lse_base == "log2" else l_out
    return out, lse


@torch.no_grad()
def block_sparse_prefill_attention(
    q_chunk: torch.Tensor,
    k_union: torch.Tensor,
    v_union: torch.Tensor,
    block_mask_or_indices: SparsePrefillSelection | torch.Tensor | None,
    *,
    k_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    sm_scale: float | None = None,
    union_block_lens: torch.Tensor | None = None,
    kv_block_size: int | None = None,
    q_block_size: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact block-sparse prefill attention for one chunk (PyTorch reference).

    Computes online-softmax attention of `q_chunk (e, H_q, D)` over the gathered prior union tokens
    `k_union / v_union (T_u, H_kv, D)` (restricted per query block and KV head by the block mask), merged with
    causal self-attention over the current chunk `k_chunk / v_chunk (e, H_kv, D)` (positions
    `[prior_len, prior_len + e)`). With every prior block selected it equals dense causal attention.

    `block_mask_or_indices` may be:
      - a `SparsePrefillSelection` (mask, block lengths and `q_block_size` are taken from it),
      - a `(N_qblk, H_kv, U)` bool tensor over union blocks, with `union_block_lens (U,)` or `kv_block_size`
        (every block full) describing how many gathered tokens each union block contributes,
      - `None`: every query attends every gathered union token.

    Returns `(e, H_q, D)` in `out_dtype` (default `q_chunk.dtype`).
    """
    e, h_q, d = q_chunk.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)
    mask: torch.Tensor | None
    if isinstance(block_mask_or_indices, SparsePrefillSelection):
        sel = block_mask_or_indices
        mask = sel.qblock_mask
        lens = sel.union_block_lens
        q_block_size = sel.q_block_size
    else:
        mask = block_mask_or_indices
        lens = union_block_lens
        if mask is not None and lens is None:
            if kv_block_size is None:
                raise ValueError("union_block_lens or kv_block_size is required with a tensor block mask")
            lens = torch.full((mask.shape[-1],), int(kv_block_size), dtype=torch.int64, device=mask.device)
    t_u = k_union.shape[0]
    tok_mask: torch.Tensor | None = None
    if mask is not None:
        assert lens is not None
        if int(lens.sum().item()) != t_u:
            raise ValueError(f"union block lengths sum to {int(lens.sum().item())} but k_union has {t_u} tokens")
        tok_mask = torch.repeat_interleave(mask, lens.to(mask.device), dim=-1)

    o_p, l_p = masked_prefill_attn_with_lse(
        q_chunk, k_union, v_union, sm_scale, key_mask=tok_mask, q_block_size=q_block_size, causal=False
    )
    o_c, l_c = masked_prefill_attn_with_lse(
        q_chunk, k_chunk, v_chunk, sm_scale, key_mask=None, q_block_size=q_block_size, causal=True
    )
    o, _ = merge_attn_states_lse(o_p, l_p, o_c, l_c)
    return o.to(out_dtype if out_dtype is not None else q_chunk.dtype)
