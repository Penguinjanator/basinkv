"""Zero-sync asynchronous multi-stream lookahead prefetch coordinator & sparse attention."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F

from .pool import TieredKVPool
from .selector import TransferPlan, delta_select_and_evict_device, propagate_successor_scores


@dataclass
class PrefetchStats:
    total_steps: int = 0
    total_cache_hits: int = 0
    total_misses: int = 0
    total_admitted: int = 0
    total_pcie_bytes: int = 0
    per_layer_admitted: list[int] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        denom = self.total_cache_hits + self.total_misses
        return (self.total_cache_hits / denom) if denom > 0 else 1.0


@torch.no_grad()
def sparse_working_set_attention(
    q: torch.Tensor,
    pool: TieredKVPool,
    layer: int,
    extra_k: torch.Tensor | None = None,
    extra_v: torch.Tensor | None = None,
    scale: float | None = None,
    extra_causal: bool = False,
    req_idx: int = 0,
) -> torch.Tensor:
    """Zero-copy GQA attention over layer `layer`'s bounded resident GPU KV working set.

    When `extra_k`/`extra_v` are supplied (shape `(H_kv, D)` or `(H_kv, E, D)`) with
    `extra_causal=True`, query `r` attends to the full resident working set plus only
    `extra[:r]` (strictly causal suffix verification for `[normal, draft_1, ..., draft_E]`).
    """
    squeeze_out = q.ndim == 2
    q_3d = q.unsqueeze(0) if squeeze_out else q  # (Q_toks, H_q, D)
    q_toks, h_q, d = q_3d.shape
    cfg = pool.cfg
    h_kv = cfg.num_kv_heads
    g = cfg.gqa_group_size
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    hs = pool._req_head_slice(req_idx)
    W, B = cfg.resident_blocks, cfg.block_size
    k_res = pool.gpu_k[layer, hs].view(h_kv, W * B, d)
    v_res = pool.gpu_v[layer, hs].view(h_kv, W * B, d)

    # Contiguous FlashAttention fast path: in sparse mode, slots [0 .. W-2] are always 100% full
    # and the active partial tail block lives at slot W-1, so valid tokens are ONE contiguous slice
    # [0 .. (W-1)*B + last_valid) -> attn_mask=None (100% FlashAttention2 on every decode step!).
    is_sparse = pool.is_sparse_active_for_layer(layer, req_idx=req_idx)
    if is_sparse:
        s_len = pool.req_layer_seq_len[req_idx][layer]
        rem = s_len % B
        last_valid = B if rem == 0 else rem
        valid_len = (W - 1) * B + last_valid
        k_res = k_res[:, :valid_len, :]
        v_res = v_res[:, :valid_len, :]
    else:
        valid_len = W * B

    extra_len = 0
    if extra_k is not None and extra_v is not None:
        ek = extra_k.unsqueeze(1) if extra_k.ndim == 2 else extra_k  # (H_kv, E, D)
        ev = extra_v.unsqueeze(1) if extra_v.ndim == 2 else extra_v
        extra_len = ek.size(1)
        if extra_causal and q_toks != extra_len + 1:
            raise ValueError(f"extra_causal requires q_toks == extra_len + 1, got q_toks={q_toks}, extra_len={extra_len}")
        k_res = torch.cat([k_res, ek.to(k_res.dtype)], dim=1)
        v_res = torch.cat([v_res, ev.to(v_res.dtype)], dim=1)

    q_sdpa = q_3d.transpose(0, 1).unsqueeze(0).to(k_res.dtype)  # (1, H_q, Q_toks, D)
    k_sdpa = k_res.unsqueeze(0)  # (1, H_kv, S_res + E, D)
    v_sdpa = v_res.unsqueeze(0)  # (1, H_kv, S_res + E, D)

    if is_sparse:
        if extra_len > 0 and extra_causal:
            # Row r sees all resident tokens [0..valid_len) plus extra cols c < r - (q_toks - 1 - extra_len)
            row_idx = torch.arange(q_toks, device=q_sdpa.device).unsqueeze(1)
            col_idx = torch.arange(extra_len, device=q_sdpa.device).unsqueeze(0)
            offset = q_toks - 1 - extra_len
            extra_allow = col_idx < (row_idx - offset)  # (Q_toks, E)
            pool_allow = torch.ones((q_toks, valid_len), dtype=torch.bool, device=q_sdpa.device)
            mask_exp = torch.cat([pool_allow, extra_allow], dim=1).unsqueeze(0).unsqueeze(0)
        else:
            mask_exp = None
    else:
        valid_mask = pool.valid_token_mask_for_layer(layer, req_idx=req_idx)  # (H_kv, W * B) on-device
        base_exp = valid_mask.unsqueeze(1).expand(h_kv, g, -1).reshape(1, h_q, 1, valid_len)
        base_exp = base_exp.expand(1, h_q, q_toks, valid_len)
        if extra_len > 0:
            if extra_causal:
                row_idx = torch.arange(q_toks, device=valid_mask.device).unsqueeze(1)
                col_idx = torch.arange(extra_len, device=valid_mask.device).unsqueeze(0)
                offset = q_toks - 1 - extra_len
                extra_allow = (col_idx < (row_idx - offset)).view(1, 1, q_toks, extra_len).expand(1, h_q, q_toks, extra_len)
            else:
                extra_allow = torch.ones((1, h_q, q_toks, extra_len), dtype=torch.bool, device=valid_mask.device)
            mask_exp = torch.cat([base_exp, extra_allow], dim=-1)
        else:
            mask_exp = base_exp

    out = F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa, attn_mask=mask_exp, scale=scale, enable_gqa=(h_q != h_kv)
    )
    out = out.squeeze(0).transpose(0, 1)
    return out.squeeze(0) if squeeze_out else out


class AsyncPrefetchCoordinator:
    """Zero-CPU-sync OasisKV coordinator using GPU-resident eviction + CUDA UVA gather.

    Background stream executes:
      1. Quest upper-bound block scoring
      2. Vectorized GPU Delta Selection + Capped LRS Eviction + Page-Table Rebind
      3. Direct CUDA UVA Gather kernel reading pinned host RAM over PCIe into GPU slots

    Foreground stream NEVER synchronizes with CPU; per-layer CUDA events ensure:
      - `wait_layer_ready(l)` before layer `l` attention at step `t+1` waits ONLY on layer `l`'s
        background gather from step `t`.
      - Background gather for layer `l` at step `t` waits ONLY on layer `l`'s foreground attention
        completion at step `t` so resident slots are never overwritten while being read.
    """

    def __init__(self, pool: TieredKVPool, track_host_stats: bool = False) -> None:
        self.pool = pool
        self.cfg = pool.cfg
        self.use_cuda = pool.device.type == "cuda"
        self.track_host_stats = track_host_stats
        self.stats = PrefetchStats(per_layer_admitted=[0] * self.cfg.num_layers)
        # GPU-side async counters & exact-sized steady-state scratch plan buffers (zero per-step alloc)
        self._gpu_admitted_acc = torch.zeros(1, dtype=torch.int64, device=pool.device)
        c_buf = max(1, min(64, self.cfg.transfer_cap_c))
        h_tot = self.cfg.total_kv_heads
        self._plan_src = torch.empty((self.cfg.num_layers, h_tot, c_buf), dtype=torch.int64, device=pool.device)
        self._plan_dst = torch.empty((self.cfg.num_layers, h_tot, c_buf), dtype=torch.int64, device=pool.device)
        self._plan_valid = torch.empty((self.cfg.num_layers, h_tot, c_buf), dtype=torch.bool, device=pool.device)
        self._neg_inf_scalar = torch.full((), float("-inf"), dtype=torch.float32, device=pool.device)

        if self.use_cuda:
            self.bg_stream = torch.cuda.Stream(device=pool.device)
            self.fg_attn_done = [
                [torch.cuda.Event() for _ in range(self.cfg.num_layers)] for _ in range(self.cfg.batch_size)
            ]
            self.transfer_done = [
                [torch.cuda.Event() for _ in range(self.cfg.num_layers)] for _ in range(self.cfg.batch_size)
            ]
            self._graph_fg_attn_done = [torch.cuda.Event() for _ in range(self.cfg.num_layers)]
            self._bg_all_done = torch.cuda.Event()
            self._pending = [[False] * self.cfg.num_layers for _ in range(self.cfg.batch_size)]
        else:
            self.bg_stream = None
            self.fg_attn_done = []
            self.transfer_done = []
            self._graph_fg_attn_done = []
            self._bg_all_done = None
            self._pending = [[False] * self.cfg.num_layers for _ in range(self.cfg.batch_size)]

    def wait_layer_ready(self, layer: int, req_idx: int = 0) -> None:
        """Foreground stream waits ONLY on `(req_idx, layer)`'s async UVA gather from step t-1."""
        if self.use_cuda and self._pending[req_idx][layer]:
            torch.cuda.current_stream(self.pool.device).wait_event(self.transfer_done[req_idx][layer])
            self._pending[req_idx][layer] = False

    def submit_lookahead(
        self,
        layer: int,
        q_lookahead: torch.Tensor,
        step: int,
        req_idx: int = 0,
    ) -> TransferPlan | None:
        """Enqueue full async predict -> select -> rebind -> UVA PCIe gather for layer `layer`.

        Call immediately after layer `layer`'s foreground attention so the gather overlaps
        with layer `layer`'s FFN + all other layers with zero data race and zero CPU sync.
        """
        pool = self.pool
        cfg = self.cfg
        if not pool.is_sparse_active_for_layer(layer, req_idx=req_idx):
            return None

        hs = pool._req_head_slice(req_idx)
        num_blocks = pool.num_logical_blocks_for_layer(layer, req_idx=req_idx)
        local_start_blk = pool.local_window_start_block(layer, req_idx=req_idx)

        def _run_bg() -> TransferPlan | None:
            scores = pool.quest_scores(q_lookahead, layer, num_valid_blocks=num_blocks, hs=hs)
            if cfg.sink_blocks > 0:
                scores[:, : min(cfg.sink_blocks, num_blocks)] = float("-inf")
            if local_start_blk < num_blocks:
                scores[:, max(0, local_start_blk) : num_blocks] = float("-inf")
            if cfg.successor_cofetch:
                propagate_successor_scores(scores, in_place=True, neg_inf=self._neg_inf_scalar)
            # Fast fused CUDA path: 1 topk + 1 fused select/evict/rebind + 1 UVA gather kernel!
            # (Lazy host chunks have no single per-layer base pointer -> generic select + chunked gather.)
            if (
                self.use_cuda
                and pool._uva_ext is not None
                and not self.track_host_stats
                and not cfg.lazy_cpu_alloc
            ):
                num_eligible = max(0, min(local_start_blk, num_blocks) - cfg.sink_blocks)
                k = min(cfg.sparse_slots, num_eligible)
                if k == 0 or cfg.transfer_cap_c == 0:
                    return None
                topk_cpu = scores.topk(k=k, dim=1, largest=True, sorted=True).indices.contiguous()
                c_use = min(cfg.transfer_cap_c, 64)
                if c_use == self._plan_src.shape[2]:
                    src_b = self._plan_src[layer, hs]
                    dst_s = self._plan_dst[layer, hs]
                    adm_v = self._plan_valid[layer, hs]
                else:
                    src_b = torch.empty((cfg.num_kv_heads, c_use), dtype=torch.int64, device=pool.device)
                    dst_s = torch.empty((cfg.num_kv_heads, c_use), dtype=torch.int64, device=pool.device)
                    adm_v = torch.empty((cfg.num_kv_heads, c_use), dtype=torch.bool, device=pool.device)
                if cfg.pcie_quant == "int8":
                    assert pool.cpu_k_scale is not None and pool.cpu_v_scale is not None
                    pool._uva_ext.fused_select_and_gather_int8_fp16(
                        topk_cpu,
                        pool.gpu_to_cpu[layer, hs],
                        pool.cpu_to_gpu[layer, hs],
                        pool.last_selected_step[layer, hs],
                        src_b, dst_s, adm_v, self._gpu_admitted_acc,
                        pool.cpu_k[layer, hs], pool.cpu_v[layer, hs],
                        pool.cpu_k_scale[layer, hs].squeeze(-1),
                        pool.cpu_v_scale[layer, hs].squeeze(-1),
                        pool.gpu_k[layer, hs], pool.gpu_v[layer, hs],
                        cfg.sink_blocks, cfg.local_slot_start, step,
                    )
                else:
                    pool._uva_ext.fused_select_and_gather_raw(
                        topk_cpu,
                        pool.gpu_to_cpu[layer, hs],
                        pool.cpu_to_gpu[layer, hs],
                        pool.last_selected_step[layer, hs],
                        src_b, dst_s, adm_v, self._gpu_admitted_acc,
                        pool.cpu_k[layer, hs], pool.cpu_v[layer, hs],
                        pool.gpu_k[layer, hs], pool.gpu_v[layer, hs],
                        cfg.sink_blocks, cfg.local_slot_start, step,
                    )
                return None

            plan = delta_select_and_evict_device(
                scores=scores,
                gpu_to_cpu=pool.gpu_to_cpu[layer, hs],
                cpu_to_gpu=pool.cpu_to_gpu[layer, hs],
                last_selected_step=pool.last_selected_step[layer, hs],
                step=step,
                sink_blocks=cfg.sink_blocks,
                local_slot_start=cfg.local_slot_start,
                local_start_blk=local_start_blk,
                num_valid_blocks=num_blocks,
                transfer_cap_c=cfg.transfer_cap_c,
                update_tables=True,
                compute_host_stats=self.track_host_stats,
            )
            pool.fetch_blocks_uva(
                layer=layer,
                src_cpu_blocks=plan.src_cpu_blocks,
                dst_gpu_slots=plan.dst_gpu_slots,
                admit_valid=plan.admit_valid,
                stream=None,  # already inside bg_stream context
                req_idx=req_idx,
            )
            self._gpu_admitted_acc.add_(plan.admit_valid.sum())
            return plan

        if self.use_cuda:
            assert self.bg_stream is not None
            fg_stream = torch.cuda.current_stream(pool.device)
            # Prevent foreground caching allocator from recycling q_lookahead before bg_stream reads it
            q_lookahead.record_stream(self.bg_stream)
            self.fg_attn_done[req_idx][layer].record(fg_stream)
            self.bg_stream.wait_event(self.fg_attn_done[req_idx][layer])
            with torch.cuda.stream(self.bg_stream):
                plan = _run_bg()
            self.transfer_done[req_idx][layer].record(self.bg_stream)
            self._pending[req_idx][layer] = True
        else:
            plan = _run_bg()

        if self.track_host_stats and plan is not None and plan.admitted is not None:
            self.stats.total_cache_hits += plan.cache_hits or 0
            self.stats.total_misses += plan.total_misses or 0
            self.stats.total_admitted += plan.admitted
            self.stats.per_layer_admitted[layer] += plan.admitted
        if layer == cfg.num_layers - 1:
            self.stats.total_steps += 1

        return plan

    def sync_stats(self) -> int:
        """Read GPU-accumulated admitted block count and compute exact PCIe bytes moved."""
        self.flush_all()
        if self.use_cuda:
            torch.cuda.synchronize(self.pool.device)
        admitted = int(self._gpu_admitted_acc.item())
        self.stats.total_admitted = admitted
        cfg = self.cfg
        if cfg.pcie_quant == "int8":
            bytes_per_blk = 2 * cfg.block_size * (cfg.head_dim * 1 + 4)  # int8 + fp32 scale
        else:
            elem = torch.empty((), dtype=cfg.kv_dtype).element_size()
            bytes_per_blk = 2 * cfg.block_size * cfg.head_dim * elem
        self.stats.total_pcie_bytes = admitted * bytes_per_blk
        return admitted

    def reset_stats(self) -> None:
        self._gpu_admitted_acc.zero_()
        self.stats = PrefetchStats(per_layer_admitted=[0] * self.cfg.num_layers)

    def flush_all(self) -> None:
        if self.use_cuda:
            for r in range(self.cfg.batch_size):
                for l in range(self.cfg.num_layers):
                    self.wait_layer_ready(l, req_idx=r)

    @torch.no_grad()
    def submit_lookahead_graph_safe(
        self,
        layer: int,
        q_lookahead: torch.Tensor,
        step_buf: torch.Tensor,
        eligible_mask: torch.Tensor,
    ) -> None:
        """CUDA-Graph-safe async lookahead prefetch using pre-mapped UVA pointers & GPU `step_buf`.

        Forks from the capturing foreground stream onto `self.bg_stream` after layer `layer`'s
        attention. Call `join_bg_stream_graph_safe()` once at the end of the captured graph so
        the multi-stream DAG is 100% self-contained and all prefetches finish before the next step.
        """
        if self.cfg.lazy_cpu_alloc:
            # Graph capture bakes in pre-mapped host pointers; lazily allocated chunks have none yet.
            raise NotImplementedError("submit_lookahead_graph_safe requires lazy_cpu_alloc=False")
        assert self.use_cuda and self.bg_stream is not None and self.pool._uva_ext is not None
        pool = self.pool
        cfg = self.cfg
        if cfg.transfer_cap_c <= 0 or cfg.sparse_slots <= 0:
            return
        M = cfg.max_blocks
        valid_shapes = ((cfg.batch_size, M), (1, M), (M,)) if cfg.batch_size > 1 else ((1, M), (M,))
        if eligible_mask.dtype != torch.bool or eligible_mask.shape not in valid_shapes:
            raise ValueError(f"eligible_mask must be bool with shape in {valid_shapes}, got {eligible_mask.dtype} {tuple(eligible_mask.shape)}")

        fg_stream = torch.cuda.current_stream(pool.device)
        # Dedicated graph-only event list so eager prefill never re-records a captured event
        self._graph_fg_attn_done[layer].record(fg_stream)
        self.bg_stream.wait_event(self._graph_fg_attn_done[layer])
        with torch.cuda.stream(self.bg_stream):
            # Flatten request axis only when batch_size > 1; preserve (Q_toks, H_q, D) for batch_size == 1
            if cfg.batch_size > 1:
                if q_lookahead.shape != (cfg.batch_size, cfg.num_q_heads, cfg.head_dim):
                    raise ValueError(
                        f"Expected batched q_lookahead shape {(cfg.batch_size, cfg.num_q_heads, cfg.head_dim)}, "
                        f"got {tuple(q_lookahead.shape)}"
                    )
                q_flat = q_lookahead.reshape(cfg.total_q_heads, cfg.head_dim)
            else:
                q_flat = q_lookahead
            scores = pool.quest_scores(q_flat, layer, num_valid_blocks=M)
            if eligible_mask.shape == (cfg.batch_size, M) and cfg.batch_size > 1:
                elig_scores = eligible_mask.repeat_interleave(cfg.num_kv_heads, dim=0)
            else:
                elig_scores = eligible_mask.view(1, M)
            scores = torch.where(elig_scores, scores, float("-inf"))
            if cfg.successor_cofetch:
                propagate_successor_scores(scores, in_place=True, neg_inf=self._neg_inf_scalar)
            topk_cpu = scores.topk(k=cfg.sparse_slots, dim=1, largest=True, sorted=True).indices.contiguous()
            src_b = self._plan_src[layer]
            dst_s = self._plan_dst[layer]
            adm_v = self._plan_valid[layer]
            elig_c = eligible_mask.contiguous()
            if cfg.pcie_quant == "int8":
                assert pool._dev_cpu_ks is not None and pool._dev_cpu_vs is not None
                pool._uva_ext.fused_select_and_gather_int8_fp16_dev(
                    topk_cpu,
                    pool.gpu_to_cpu[layer],
                    pool.cpu_to_gpu[layer],
                    pool.last_selected_step[layer],
                    src_b, dst_s, adm_v, self._gpu_admitted_acc,
                    pool._dev_cpu_k[layer], pool._dev_cpu_v[layer],
                    pool._dev_cpu_ks[layer], pool._dev_cpu_vs[layer],
                    pool.gpu_k[layer], pool.gpu_v[layer],
                    cfg.sink_blocks, cfg.local_slot_start, step_buf, elig_c,
                    h_per_req=cfg.num_kv_heads,
                )
            else:
                pool._uva_ext.fused_select_and_gather_raw_dev(
                    topk_cpu,
                    pool.gpu_to_cpu[layer],
                    pool.cpu_to_gpu[layer],
                    pool.last_selected_step[layer],
                    src_b, dst_s, adm_v, self._gpu_admitted_acc,
                    pool._dev_cpu_k[layer], pool._dev_cpu_v[layer],
                    pool.gpu_k[layer], pool.gpu_v[layer],
                    cfg.sink_blocks, cfg.local_slot_start, step_buf, elig_c,
                    h_per_req=cfg.num_kv_heads,
                )

    @torch.no_grad()
    def join_bg_stream_graph_safe(self) -> None:
        """Join `self.bg_stream` back into the capturing foreground stream at graph end."""
        assert self.use_cuda and self.bg_stream is not None and self._bg_all_done is not None
        self._bg_all_done.record(self.bg_stream)
        torch.cuda.current_stream(self.pool.device).wait_event(self._bg_all_done)
