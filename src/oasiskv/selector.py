"""Quest compressed-key block scoring and 100% vectorized GPU/CPU delta selection + capped eviction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch


@dataclass
class TransferPlan:
    """Per-layer transfer plan across all KV heads (capped at C blocks/head).

    When produced by `delta_select_and_evict_tensor`, tensors remain on-device (GPU/CPU)
    with shape `(H_kv, C_eff)` so zero host-device synchronization occurs in the hot loop.
    """

    src_cpu_blocks: torch.Tensor   # (H_kv, C_eff) int64
    dst_gpu_slots: torch.Tensor    # (H_kv, C_eff) int64
    admit_valid: torch.Tensor      # (H_kv, C_eff) bool
    predicted_topk: torch.Tensor   # (H_kv, K) int64
    # Optional scalar counts (None in zero-sync GPU fast path unless stats synced)
    total_misses: int | None = None
    admitted: int | None = None
    cache_hits: int | None = None
    # Legacy flat accessors for unit tests
    head_indices: torch.Tensor | None = None


@torch.no_grad()
def propagate_successor_scores(
    scores: torch.Tensor,
    *,
    in_place: bool = False,
    neg_inf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Propagate each eligible block's score one hop to its eligible successor `b + 1`.

    Prevents induction-head logit inversions when a multi-token cue straddles a block
    boundary (`b` ends with the prefix and `b + 1` begins with the continuation): whenever
    `b` ranks in the top-K, `b + 1` is lifted to `nextafter(score[b], -inf)` (strictly
    below `b` so `b` keeps priority under tight transfer caps, yet above lower-scoring
    blocks).

    Invariants:
    - Strictly 1-hop (snapshots original `scores[..., :-1]` before writing, no transitive smearing).
    - Never promotes an ineligible (`-inf` or `NaN`) block into a finite score.
    - 100% static-shape, zero H2D transfer, zero host-device sync, CUDA-graph safe.
    """
    if scores.ndim < 1 or scores.shape[-1] <= 1:
        return scores
    prev = scores[..., :-1].clone() if in_place else scores[..., :-1]
    cur = scores[..., 1:]
    valid_both = torch.isfinite(prev) & torch.isfinite(cur)
    if neg_inf is None:
        neg_inf = torch.full((), float("-inf"), dtype=scores.dtype, device=scores.device)
    prop = torch.nextafter(prev, neg_inf)
    updated = torch.where(valid_both, torch.maximum(cur, prop), cur)
    if in_place:
        scores[..., 1:].copy_(updated)
        return scores
    out = scores.clone()
    out[..., 1:] = updated
    return out


@torch.no_grad()
def quest_score_blocks(
    q: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    num_valid_blocks: int,
    gqa_reduce: Literal["max", "mean"] = "max",
    k_min_scale: torch.Tensor | None = None,
    k_max_scale: torch.Tensor | None = None,
    quest_alpha: float = 1.0,
) -> torch.Tensor:
    """Compute (Shrunk-Box) Quest attention score per (kv_head, block).

    Score = q . k_mid + quest_alpha * |q| . k_rad = q_hi @ k_max^T + q_lo @ k_min^T, where
    q_hi = 0.5 * (q + alpha * |q|) and q_lo = 0.5 * (q - alpha * |q|).
    - quest_alpha = 1.0: exact Quest upper bound (q_pos @ k_max^T + q_neg @ k_min^T).
    - quest_alpha = 0.25: suppresses high-dimensional (D=256 / partial-RoPE) box slack while
      preserving 1-token outlier sensitivity, using the exact same k_min/k_max buffers.
    - quest_alpha = 0.0: pure box-midpoint dot product q . (k_min + k_max) / 2.

    INT8 index (`index_quant="int8"`): pass `k_min`/`k_max` as int8 `(H, M, D)` plus per-block
    FP32 scales `(H, M, 1)`. Keys are dequantized in FP32 before `bmm` so BF16 rounding cannot
    underestimate the score or overflow on large |q|.
    """
    if (k_min_scale is None) != (k_max_scale is None):
        raise ValueError("k_min_scale and k_max_scale must be passed together")
    if not math.isfinite(quest_alpha) or not (0.0 <= quest_alpha <= 1.0):
        raise ValueError(f"quest_alpha must be in [0.0, 1.0], got {quest_alpha}")
    if num_valid_blocks <= 0:
        return torch.empty((k_min.shape[0], 0), dtype=torch.float32, device=q.device)

    if q.ndim == 2:
        q_3d = q.unsqueeze(0)
    elif q.ndim == 3:
        q_3d = q
    else:
        raise ValueError(f"Expected q with 2 or 3 dims, got shape {tuple(q.shape)}")

    q_toks, h_q, d = q_3d.shape
    h_kv = k_min.shape[0]
    g = h_q // h_kv

    q_grouped = q_3d.view(q_toks, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, q_toks * g, d)

    if k_min_scale is None:
        kmx = k_max[:, :num_valid_blocks, :]
        kmn = k_min[:, :num_valid_blocks, :]
        if quest_alpha == 1.0:
            q_hi = q_grouped.clamp(min=0).to(k_max.dtype)
            q_lo = q_grouped.clamp(max=0).to(k_min.dtype)
            scores = torch.bmm(q_hi, kmx.transpose(1, 2)).float()
            scores.add_(torch.bmm(q_lo, kmn.transpose(1, 2)).float())
        else:
            # Form shrunk-box weights directly via convex coefficients in [0, 1] so large |q|
            # never overflows before halving, and accumulate in FP32 so FP16 matmuls cannot
            # overflow +/-65504 to inf/NaN when q_hi@k_max and q_lo@k_min cancel.
            c_hi = 0.5 * (1.0 + quest_alpha)
            c_lo = 0.5 * (1.0 - quest_alpha)
            q_pos = q_grouped.clamp(min=0).float()
            q_neg = q_grouped.clamp(max=0).float()
            q_hi = c_hi * q_pos + c_lo * q_neg
            q_lo = c_hi * q_neg + c_lo * q_pos
            scores = torch.bmm(q_hi, kmx.float().transpose(1, 2))
            scores.add_(torch.bmm(q_lo, kmn.float().transpose(1, 2)))
    else:
        assert k_max_scale is not None
        # Scale INT8 codes in FP32 before the dot product so BF16 rounding cannot underestimate
        # the Quest upper bound and large |q| * 127 products cannot overflow before scaling.
        # deliberate: unfused cast materializes a transient (H, N, D) FP32 copy; a fused
        # int8 GEMV kernel removes it if Quest scoring time matters at 256K+.
        q_pos = q_grouped.clamp(min=0).float()
        q_neg = q_grouped.clamp(max=0).float()
        if quest_alpha == 1.0:
            q_hi = q_pos
            q_lo = q_neg
        else:
            c_hi = 0.5 * (1.0 + quest_alpha)
            c_lo = 0.5 * (1.0 - quest_alpha)
            q_hi = c_hi * q_pos + c_lo * q_neg
            q_lo = c_hi * q_neg + c_lo * q_pos
        s_max = k_max_scale[:, :num_valid_blocks, :].float()  # (H, N, 1)
        s_min = k_min_scale[:, :num_valid_blocks, :].float()
        kmx = k_max[:, :num_valid_blocks, :].float() * s_max
        kmn = k_min[:, :num_valid_blocks, :].float() * s_min

        scores = torch.bmm(q_hi, kmx.transpose(1, 2))
        scores.add_(torch.bmm(q_lo, kmn.transpose(1, 2)))
    scores = scores.view(h_kv, q_toks, g, num_valid_blocks)

    if gqa_reduce == "max":
        scores = scores.max(dim=2).values
    else:
        scores = scores.mean(dim=2)

    if q_toks > 1:
        scores = scores.max(dim=1).values
    else:
        scores = scores.squeeze(1)

    return scores  # (H_kv, num_valid_blocks)


@torch.no_grad()
def delta_select_and_evict_device(
    scores: torch.Tensor,
    gpu_to_cpu: torch.Tensor,
    cpu_to_gpu: torch.Tensor,
    last_selected_step: torch.Tensor,
    step: int,
    sink_blocks: int,
    local_slot_start: int,
    local_start_blk: int,
    num_valid_blocks: int,
    transfer_cap_c: int,
    update_tables: bool = True,
    compute_host_stats: bool = False,
) -> TransferPlan:
    """100% vectorized, zero-sync Delta Selection + Capped LRS Eviction on GPU or CPU.

    Performs zero `.item()` / `.tolist()` calls when `compute_host_stats=False`, allowing the
    entire prediction -> eviction -> UVA gather chain to run asynchronously on background CUDA streams.
    """
    dev = scores.device
    h_kv, num_valid = scores.shape
    w_res = gpu_to_cpu.shape[1]
    m_max = cpu_to_gpu.shape[1]
    s_cnt = local_slot_start - sink_blocks

    # Mask sink blocks [0, sink_blocks) and local window [local_start_blk, num_valid_blocks)
    masked = scores.clone()
    if sink_blocks > 0:
        masked[:, : min(sink_blocks, num_valid)] = float("-inf")
    if local_start_blk < num_valid:
        masked[:, max(0, local_start_blk) : num_valid] = float("-inf")

    num_eligible = max(0, min(local_start_blk, num_valid) - sink_blocks)
    k = min(s_cnt, num_eligible)
    if k == 0 or transfer_cap_c == 0:
        empty_i = torch.empty((h_kv, 0), dtype=torch.int64, device=dev)
        empty_b = torch.empty((h_kv, 0), dtype=torch.bool, device=dev)
        # Still refresh hit timestamps if k > 0 and transfer_cap_c == 0
        hits_count = 0
        misses_count = 0
        topk_cpu = torch.empty((h_kv, 0), dtype=torch.int64, device=dev)
        if k > 0:
            topk_cpu = masked.topk(k=k, dim=1, largest=True, sorted=True).indices
            res_slots = cpu_to_gpu.gather(1, topk_cpu)
            is_hit = (res_slots >= sink_blocks) & (res_slots < local_slot_start)
            safe_hit_rel = torch.where(is_hit, res_slots - sink_blocks, s_cnt)
            lrs_pad = torch.cat(
                [last_selected_step[:, sink_blocks:local_slot_start], torch.zeros((h_kv, 1), dtype=torch.int64, device=dev)],
                dim=1,
            )
            lrs_pad.scatter_(1, safe_hit_rel, step)
            last_selected_step[:, sink_blocks:local_slot_start] = lrs_pad[:, :s_cnt]
            if compute_host_stats:
                hits_count = int(is_hit.sum().item())
                misses_count = int((res_slots < 0).sum().item())
        return TransferPlan(
            src_cpu_blocks=empty_i,
            dst_gpu_slots=empty_i,
            admit_valid=empty_b,
            predicted_topk=topk_cpu,
            total_misses=misses_count if compute_host_stats else None,
            admitted=0 if compute_host_stats else None,
            cache_hits=hits_count if compute_host_stats else None,
        )

    # 1. Top-K predicted blocks per KV head (descending importance)
    topk_cpu = masked.topk(k=k, dim=1, largest=True, sorted=True).indices  # (H, k)

    # 2. O(1) intersection against resident sparse slots
    res_slots = cpu_to_gpu.gather(1, topk_cpu)  # (H, k)
    is_hit = (res_slots >= sink_blocks) & (res_slots < local_slot_start)
    is_miss = res_slots < 0

    # 3. Mark resident hits as protected and update their LRS timestamp (dummy col avoids overwrite)
    safe_hit_rel = torch.where(is_hit, res_slots - sink_blocks, s_cnt)
    prot_pad = torch.zeros((h_kv, s_cnt + 1), dtype=torch.bool, device=dev)
    prot_pad.scatter_(1, safe_hit_rel, True)
    protected = prot_pad[:, :s_cnt]  # (H, s_cnt)

    lrs_pad = torch.cat(
        [last_selected_step[:, sink_blocks:local_slot_start], torch.zeros((h_kv, 1), dtype=torch.int64, device=dev)],
        dim=1,
    )
    lrs_pad.scatter_(1, safe_hit_rel, step)
    last_selected_step[:, sink_blocks:local_slot_start] = lrs_pad[:, :s_cnt]

    # 4. Select top-C highest-priority misses per head
    c_eff = min(transfer_cap_c, k, s_cnt)
    ranks = torch.arange(k, dtype=torch.int64, device=dev).unsqueeze(0).expand(h_kv, k)
    miss_key = torch.where(is_miss, ranks, k + 1)
    miss_vals, miss_pos = miss_key.topk(k=c_eff, dim=1, largest=False, sorted=True)
    src_cpu = topk_cpu.gather(1, miss_pos)  # (H, c_eff)
    miss_valid = miss_vals < k  # (H, c_eff)

    # 5. Select up to C victim sparse slots: empty slots first (-1), then oldest unprotected LRS
    sparse_g2c = gpu_to_cpu[:, sink_blocks:local_slot_start]  # (H, s_cnt)
    is_empty = sparse_g2c < 0
    big_val = 1 << 60
    # Tie-break equal LRS by slot index using (lrs * (s_cnt + 1) + slot_idx)
    slot_tie = torch.arange(s_cnt, dtype=torch.int64, device=dev).unsqueeze(0)
    lrs_key = last_selected_step[:, sink_blocks:local_slot_start] * (s_cnt + 1) + slot_tie
    evict_key = torch.where(
        is_empty,
        slot_tie - (s_cnt + 1),  # negative -> always picked before any occupied slot
        torch.where(protected, torch.full_like(lrs_key, big_val), lrs_key),
    )
    vic_vals, vic_rel = evict_key.topk(k=c_eff, dim=1, largest=False, sorted=True)
    vic_valid = vic_vals < big_val
    admit_valid = miss_valid & vic_valid  # (H, c_eff)
    dst_slot = vic_rel + sink_blocks  # (H, c_eff)

    # 6. Atomically rebind gpu_to_cpu, cpu_to_gpu, and last_selected_step on-device
    if update_tables:
        old_cpu = gpu_to_cpu.gather(1, dst_slot)  # (H, c_eff)
        clear_old = admit_valid & (old_cpu >= 0)
        safe_old_cpu = torch.where(clear_old, old_cpu, m_max)
        c2g_pad = torch.cat(
            [cpu_to_gpu, torch.full((h_kv, 1), -1, dtype=torch.int64, device=dev)], dim=1
        )
        c2g_pad.scatter_(1, safe_old_cpu, -1)

        safe_src_cpu = torch.where(admit_valid, src_cpu, m_max)
        c2g_pad.scatter_(1, safe_src_cpu, dst_slot)
        cpu_to_gpu.copy_(c2g_pad[:, :m_max])

        safe_dst_slot = torch.where(admit_valid, dst_slot, w_res)
        g2c_pad = torch.cat(
            [gpu_to_cpu, torch.full((h_kv, 1), -1, dtype=torch.int64, device=dev)], dim=1
        )
        g2c_pad.scatter_(1, safe_dst_slot, src_cpu)
        gpu_to_cpu.copy_(g2c_pad[:, :w_res])

        lrs_full_pad = torch.cat(
            [last_selected_step, torch.zeros((h_kv, 1), dtype=torch.int64, device=dev)], dim=1
        )
        lrs_full_pad.scatter_(1, safe_dst_slot, step)
        last_selected_step.copy_(lrs_full_pad[:, :w_res])

    hits_c = misses_c = adm_c = None
    if compute_host_stats:
        hits_c = int(is_hit.sum().item())
        misses_c = int(is_miss.sum().item())
        adm_c = int(admit_valid.sum().item())

    return TransferPlan(
        src_cpu_blocks=src_cpu,
        dst_gpu_slots=dst_slot,
        admit_valid=admit_valid,
        predicted_topk=topk_cpu,
        total_misses=misses_c,
        admitted=adm_c,
        cache_hits=hits_c,
    )


@torch.no_grad()
def delta_select_and_evict(
    scores: torch.Tensor,
    gpu_to_cpu: torch.Tensor,
    cpu_to_gpu: torch.Tensor,
    last_selected_step: torch.Tensor,
    step: int,
    sink_blocks: int,
    local_slot_start: int,
    local_cpu_blocks: set[int] | torch.Tensor,
    transfer_cap_c: int,
) -> TransferPlan:
    """Convenience wrapper returning flat `(head_indices, src_cpu_blocks, dst_gpu_slots)` for tests."""
    num_valid = scores.shape[1]
    if isinstance(local_cpu_blocks, torch.Tensor):
        local_list = local_cpu_blocks.tolist()
    else:
        local_list = list(local_cpu_blocks)
    local_start_blk = min(local_list) if local_list else num_valid

    plan = delta_select_and_evict_device(
        scores=scores,
        gpu_to_cpu=gpu_to_cpu,
        cpu_to_gpu=cpu_to_gpu,
        last_selected_step=last_selected_step,
        step=step,
        sink_blocks=sink_blocks,
        local_slot_start=local_slot_start,
        local_start_blk=local_start_blk,
        num_valid_blocks=num_valid,
        transfer_cap_c=transfer_cap_c,
        update_tables=False,
        compute_host_stats=True,
    )
    valid = plan.admit_valid
    h_idx, _ = valid.nonzero(as_tuple=True)
    return TransferPlan(
        head_indices=h_idx.cpu(),
        src_cpu_blocks=plan.src_cpu_blocks[valid].cpu(),
        dst_gpu_slots=plan.dst_gpu_slots[valid].cpu(),
        admit_valid=valid.cpu(),
        predicted_topk=plan.predicted_topk.cpu(),
        total_misses=plan.total_misses,
        admitted=plan.admitted,
        cache_hits=plan.cache_hits,
    )
