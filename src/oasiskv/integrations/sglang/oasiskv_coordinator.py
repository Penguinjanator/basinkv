"""OasisKV request coordinator for SGLang (analogue of `managers/hisparse_coordinator.py`).

Targets upstream SGLang commit a3f0bff5babfe18d3862e134449cd8fd11fcb84a.

Responsibilities
* Prefill staging: after a request's prefill, copy its staged KV to the host tier, seed the
  W-slot working set and keep W physical pages (`admit_request_into_staging` ->
  `move_ready_reqs`), on a dedicated staging stream on CUDA.
* Decode step prep (out of graph): block-boundary tail rotation from host-known seq lens,
  then fill the static `rows/positions/active/step` buffers read by the captured graph.
* Lookahead prefetch: Quest scoring -> head-wise delta select + capped LRS eviction ->
  host->page gather, forked onto `bg_stream` after each layer's attention. Eager mode
  synchronizes per layer with events; capture mode uses dedicated graph-only events and
  joins `bg_stream` on the last layer so the captured DAG is self-contained.
* Finish / retract cleanup (`release_request`).
* Speculative decode: draft KV is stashed in a scratch buffer and never touches pages,
  host tier or `k_min`/`k_max`; only accepted tokens are committed after verification.
* CUDA-graph warmup: snapshot the dummy row + sink page before warmup and restore them in
  `on_after_cuda_graph_warmup`.
"""

from __future__ import annotations

from dataclasses import replace
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import torch

from oasiskv.prefix_cache import (
    _DTYPE_TO_NAME,
    CacheMode,
    CacheTier,
    OasisPrefixCache,
    PrefixCacheConfig,
    build_config_sig,
    swa_window_covers,
)
from oasiskv.selector import (
    delta_select_and_evict_device,
    propagate_successor_scores,
    quest_score_blocks,
)
from oasiskv.sphere_index_cuda import sphere_score_blocks

from .oasiskv_memory_pool import (
    OasisMHATokenToKVPool,
    OasisSWATokenToKVPoolAllocator,
    OasisTokenToKVPoolAllocator,
    min_local_blocks_for_rel_extent,
)

logger = logging.getLogger(__name__)


def parse_prefix_cache_config(
    config_json: str | None,
    *,
    model_id: str = "",
    tp_rank: int = 0,
    tp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
) -> tuple[PrefixCacheConfig | None, int, str]:
    """Parse prefix/NVMe cache flags from `--oasiskv-config` JSON.

    Supports `cache_mode` in `{"off", "ram", "nvme", "mixed"}`:
      - `"off"` (or omitted with no `prefix_cache_dir` / `prefix_cache_ram_gb`): disabled -> returns `None`.
      - `"ram"`: pure DDR5 RAM LRU (never touches NVMe disk).
      - `"nvme"`: pure NVMe Tier-3 (`ram_budget_bytes=0`, requires `prefix_cache_dir`).
      - `"mixed"`: 2-tier DDR5 RAM LRU <-> NVMe SSD spill (requires `prefix_cache_dir`).
    """
    extra = json.loads(config_json) if config_json else {}
    raw_mode = extra.get("cache_mode")
    nvme_dir = extra.get("prefix_cache_dir")
    ram_gb = extra.get("prefix_cache_ram_gb")
    nvme_gb = extra.get("prefix_cache_nvme_gb")
    min_blocks = int(extra.get("prefix_cache_min_blocks", 4))
    verify_crc = bool(extra.get("prefix_cache_verify_crc", True))
    fsync_nvme = bool(extra.get("prefix_cache_fsync", True))
    eff_model_id = str(extra.get("prefix_cache_model_id") or model_id or "")
    # Isolate TP/PP KV shards in both namespace signature and NVMe subdirectory so two ranks
    # sharing one filesystem never overwrite or restore each other's head/layer shards.
    if tp_size > 1 or pp_size > 1:
        rank_tag = f"tp{tp_rank}_of_{tp_size}_pp{pp_rank}_of_{pp_size}"
        eff_model_id = f"{eff_model_id}|{rank_tag}" if eff_model_id else rank_tag
        if nvme_dir is not None:
            nvme_dir = str(Path(str(nvme_dir)) / rank_tag)

    if raw_mode is None:
        if nvme_dir is None and ram_gb is None:
            return None, min_blocks, eff_model_id
        mode: CacheMode = "mixed" if (nvme_dir is not None and (ram_gb is None or float(ram_gb) > 0)) else (
            "nvme" if nvme_dir is not None else "ram"
        )
    else:
        mode = str(raw_mode).strip().lower()  # type: ignore[assignment]
        if mode not in ("off", "ram", "nvme", "mixed"):
            raise ValueError(f"Unsupported OasisKV cache_mode: {raw_mode!r} (expected off|ram|nvme|mixed)")
        if mode == "off":
            return None, min_blocks, eff_model_id

    ram_bytes = int(float(4.0 if ram_gb is None else ram_gb) * (1024 ** 3))
    nvme_bytes = int(float(64.0 if nvme_gb is None else nvme_gb) * (1024 ** 3))
    if mode == "nvme":
        ram_bytes = 0
    elif mode == "ram":
        nvme_bytes = 0
    cfg = PrefixCacheConfig(
        ram_budget_bytes=ram_bytes,
        nvme_dir=nvme_dir,
        nvme_budget_bytes=nvme_bytes,
        cache_mode=mode,
        verify_crc=verify_crc,
        fsync_nvme=fsync_nvme,
    )
    return cfg, max(1, min_blocks), eff_model_id


def _req_pool_idx(req: Any) -> int:
    kv = getattr(req, "kv", None)
    return int(kv.req_pool_idx if kv is not None else req.req_pool_idx)


def _prefill_len(req: Any) -> int:
    n = getattr(req, "extend_end", None)
    if n is None:
        n = req.kv.kv_allocated_len
    return int(n)


@torch.no_grad()
def batched_delta_select(
    scores: torch.Tensor,      # (N, M) float, -inf where ineligible
    gpu_to_cpu: torch.Tensor,  # (N, W) updated in place
    cpu_to_gpu: torch.Tensor,  # (N, M) updated in place
    last_step: torch.Tensor,   # (N, W) updated in place
    step: torch.Tensor,        # (1,) int64 on device
    sink_blocks: int,
    local_slot_start: int,
    transfer_cap_c: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static-shape port of `oasiskv.selector.delta_select_and_evict_device` with an eligibility mask.

    Eligibility is carried by -inf scores, so the top-k width is fixed at `sparse_slots` and no
    host-side block counts are needed (CUDA-graph safe). Picks with -inf score are neither hits
    nor misses. Returns `(src_blk, dst_slot, admit_valid)`, each `(N, C)`.
    """
    dev = scores.device
    n, m = scores.shape
    w = gpu_to_cpu.shape[1]
    s_cnt = local_slot_start - sink_blocks
    c_eff = min(transfer_cap_c, s_cnt)
    top_v, top_b = scores.topk(k=s_cnt, dim=1, largest=True, sorted=True)
    finite = torch.isfinite(top_v)
    res = cpu_to_gpu.gather(1, top_b)
    is_hit = finite & (res >= sink_blocks) & (res < local_slot_start)
    is_miss = finite & (res < 0)

    step_k = step.view(1, 1).expand(n, s_cnt)
    hit_rel = torch.where(is_hit, res - sink_blocks, s_cnt)
    prot = torch.zeros((n, s_cnt + 1), dtype=torch.bool, device=dev)
    prot.scatter_(1, hit_rel, True)
    protected = prot[:, :s_cnt]
    lrs = torch.cat([last_step[:, sink_blocks:local_slot_start], torch.zeros((n, 1), dtype=torch.int64, device=dev)], 1)
    lrs.scatter_(1, hit_rel, step_k)
    last_step[:, sink_blocks:local_slot_start] = lrs[:, :s_cnt]

    ranks = torch.arange(s_cnt, dtype=torch.int64, device=dev).expand(n, s_cnt)
    miss_key = torch.where(is_miss, ranks, s_cnt + 1)
    miss_vals, miss_pos = miss_key.topk(k=c_eff, dim=1, largest=False, sorted=True)
    src = top_b.gather(1, miss_pos)
    miss_valid = miss_vals < s_cnt

    sparse_g2c = gpu_to_cpu[:, sink_blocks:local_slot_start]
    tie = torch.arange(s_cnt, dtype=torch.int64, device=dev).unsqueeze(0)
    big = 1 << 60
    lrs_key = last_step[:, sink_blocks:local_slot_start] * (s_cnt + 1) + tie
    evict_key = torch.where(sparse_g2c < 0, tie - (s_cnt + 1), torch.where(protected, torch.full_like(lrs_key, big), lrs_key))
    vic_vals, vic_rel = evict_key.topk(k=c_eff, dim=1, largest=False, sorted=True)
    admit = miss_valid & (vic_vals < big)
    dst = vic_rel + sink_blocks

    old = gpu_to_cpu.gather(1, dst)
    c2g = torch.cat([cpu_to_gpu, torch.full((n, 1), -1, dtype=torch.int64, device=dev)], 1)
    c2g.scatter_(1, torch.where(admit & (old >= 0), old, m), -1)
    c2g.scatter_(1, torch.where(admit, src, m), dst)
    cpu_to_gpu.copy_(c2g[:, :m])
    safe_dst = torch.where(admit, dst, w)
    g2c = torch.cat([gpu_to_cpu, torch.full((n, 1), -1, dtype=torch.int64, device=dev)], 1)
    g2c.scatter_(1, safe_dst, src)
    gpu_to_cpu.copy_(g2c[:, :w])
    lrs_full = torch.cat([last_step, torch.zeros((n, 1), dtype=torch.int64, device=dev)], 1)
    lrs_full.scatter_(1, safe_dst, step.view(1, 1).expand(n, c_eff))
    last_step.copy_(lrs_full[:, :w])
    return src, dst, admit


class OasisKVCoordinator:
    def __init__(
        self,
        pool: OasisMHATokenToKVPool,
        allocator: OasisTokenToKVPoolAllocator | OasisSWATokenToKVPoolAllocator,
        req_to_token: torch.Tensor,
        max_bs: int,
        max_draft_tokens: int = 0,
        *,
        prefix_cache: OasisPrefixCache | None = None,
        prefix_cache_min_blocks: int = 4,
        prefix_cache_model_id: str = "",
        config_json: str | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_rank: int = 0,
        pp_size: int = 1,
        rel_extent: int = 0,
        sliding_window_size: int | None = None,
        swa_max_snapshot_tokens: int | None = None,
    ) -> None:
        self.pool = pool
        self.allocator = allocator
        self.cfg = pool.cfg
        self.rel_extent = max(int(rel_extent or 0), int(getattr(pool, "rel_extent", 0) or 0))
        if self.rel_extent > 0:
            min_local = min_local_blocks_for_rel_extent(self.rel_extent, self.cfg.block_size)
            if self.cfg.local_blocks < min_local:
                raise ValueError(
                    f"rel_extent={self.rel_extent} requires local_blocks >= {min_local} "
                    f"(ceil(({self.rel_extent} - 1) / {self.cfg.block_size}) + 1), got {self.cfg.local_blocks}"
                )
        self.req_to_token = req_to_token
        self.device = pool.device
        self.use_cuda = self.device.type == "cuda"
        self.max_bs = max_bs
        self._has_swa_window_pool = bool(getattr(allocator, "has_window_pool", False))
        # Hybrid SWA: the sliding-window KV lives in a separate native SGLang pool that prefix/session
        # snapshots must co-save (lossless) next to the compressed full-attention KV.
        self._swa_kv_pool: Any = None
        self._swa_window_size: int | None = None
        self._swa_max_snapshot_tokens: int | None = (
            int(swa_max_snapshot_tokens) if swa_max_snapshot_tokens is not None else None
        )
        self._swa_geo_cache: dict[str, Any] | None = None
        if self._has_swa_window_pool:
            kvcache = allocator.get_kvcache() if hasattr(allocator, "get_kvcache") else None
            self._swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)
            raw_win = sliding_window_size
            if raw_win is None:
                raw_win = getattr(kvcache, "sliding_window_size", None)
            if raw_win is None:
                raw_win = getattr(self._swa_kv_pool, "sliding_window_size", None)
            self._swa_window_size = int(raw_win) if raw_win is not None else None
        if prefix_cache is None and config_json is not None:
            pc_cfg, pc_min_blks, pc_model_id = parse_prefix_cache_config(
                config_json,
                model_id=prefix_cache_model_id,
                tp_rank=tp_rank,
                tp_size=tp_size,
                pp_rank=pp_rank,
                pp_size=pp_size,
            )
            if pc_cfg is not None and (pc_cfg.cache_mode or "off") != "off":
                # Validate BEFORE constructing OasisPrefixCache so a rejected launch never scans/evicts NVMe.
                self._check_swa_prefix_cache_supported(allocator)
            self.prefix_cache: OasisPrefixCache | None = (
                OasisPrefixCache(pc_cfg) if pc_cfg is not None else None
            )
            self.prefix_cache_min_blocks = pc_min_blks
            self.prefix_cache_model_id = pc_model_id
        else:
            if (
                prefix_cache is not None
                and (getattr(getattr(prefix_cache, "cfg", None), "cache_mode", None) or "off") != "off"
            ):
                self._check_swa_prefix_cache_supported(allocator)
            self.prefix_cache = prefix_cache
            self.prefix_cache_min_blocks = max(1, int(prefix_cache_min_blocks))
            self.prefix_cache_model_id = str(prefix_cache_model_id)
        self._restored_prefix_len: dict[int, int] = {}
        self._restored_locs_by_row: dict[int, torch.Tensor] = {}
        L = self.cfg.num_layers
        dummy = pool.dummy_row

        # Static, graph-stable per-step inputs (sliced to [:bs] per captured batch size).
        pin = self.use_cuda
        self.rows_buf = torch.full((max_bs,), dummy, dtype=torch.int64, device=self.device)
        self.positions_buf = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
        self.active_buf = torch.zeros((max_bs,), dtype=torch.bool, device=self.device)
        # Start the logical LRS clock at 1 (strictly above 0-initialized unprimed tail seeds) so
        # `_prime_row_after_prefill` can stamp primed blocks read-only without mutating `step_buf`
        # from the staging stream.
        self.step_buf = torch.ones((1,), dtype=torch.int64, device=self.device)
        # 4-slot pinned host rings + zero-copy numpy views & per-slot CUDA events eliminate pageable H2D copies.
        self._rows_ring = [torch.empty((max_bs,), dtype=torch.int64, pin_memory=pin) for _ in range(4)]
        self._pos_ring = [torch.empty((max_bs,), dtype=torch.int64, pin_memory=pin) for _ in range(4)]
        self._act_ring = [torch.empty((max_bs,), dtype=torch.bool, pin_memory=pin) for _ in range(4)]
        self._rows_ring_np = [b.numpy() for b in self._rows_ring]
        self._pos_ring_np = [b.numpy() for b in self._pos_ring]
        self._act_ring_np = [b.numpy() for b in self._act_ring]
        self._step_events = [torch.cuda.Event() for _ in range(4)] if pin else []
        self._step_event_recorded = [False] * 4
        self._step_ring_idx = 0
        # 8-slot pinned host ring for batched multi-token speculative commit segments (4 * num_rows int64) +
        # post-commit lookahead flattened (row * T + idx) gather indices.
        self._spec_seg_ring = [torch.empty((4 * pool.num_rows,), dtype=torch.int64, pin_memory=pin) for _ in range(8)]
        self._spec_seg_ring_np = [b.numpy() for b in self._spec_seg_ring]
        self._spec_seg_events = [torch.cuda.Event() for _ in range(8)] if pin else []
        self._spec_seg_event_recorded = [False] * 8
        self._spec_seg_ring_idx = 0
        self._spec_seg_dev = torch.empty((4 * pool.num_rows,), dtype=torch.int64, device=self.device)
        self._la_idx_ring = [torch.empty((max_bs,), dtype=torch.int64, pin_memory=pin) for _ in range(4)]
        self._la_idx_ring_np = [b.numpy() for b in self._la_idx_ring]
        self._la_idx_events = [torch.cuda.Event() for _ in range(4)] if pin else []
        self._la_idx_event_recorded = [False] * 4
        self._la_idx_ring_idx = 0
        self._la_idx_dev = torch.empty((max_bs,), dtype=torch.int64, device=self.device)
        self.bs = 0
        self.step = 1

        # Speculative draft scratch: (L, rows+1, T, H, D) + verify queries (L, rows+1, T, H_q, D);
        # never aliases pool pages, and all per-layer length/q flags stay on-device (zero sync, graph-safe).
        self.max_draft_tokens = max_draft_tokens
        T = max(1, max_draft_tokens)
        H, D = pool.head_num, pool.head_dim
        self.spec_k = torch.zeros((L, pool.num_rows, T, H, D), dtype=self.cfg.kv_dtype, device=self.device)
        self.spec_v = torch.zeros_like(self.spec_k)
        self.spec_q = torch.zeros((L, pool.num_rows, T, self.cfg.num_q_heads, D), dtype=self.cfg.kv_dtype, device=self.device)
        self.spec_len = [0] * pool.num_rows
        self.spec_layer_len = torch.zeros((L, pool.num_rows), dtype=torch.int64, device=self.device)
        self._spec_has_q = torch.zeros((L, pool.num_rows), dtype=torch.bool, device=self.device)
        # Host mirror of per-layer stashed length & query availability eliminates the D2H sync in
        # commit_spec_accept_tokens on both eager verify and full-L CUDA-graph verify replay.
        self._host_spec_layer_len: list[list[int]] = [[0] * pool.num_rows for _ in range(L)]
        self._host_spec_has_q: list[list[bool]] = [[False] * pool.num_rows for _ in range(L)]
        self._host_spec_dirty_rows: set[int] = set()
        self._in_capture_prepare: bool = False
        self._last_verify_rows: list[int] = []
        self._last_verify_bs: int = 0
        self._last_verify_T: int | None = None
        self._last_verify_saw_eager_layer: bool = False
        # Per-draft-count graph-capture tracking: T -> {layer: has_q}; promoted to
        # `_graph_verify_captured[T] = all(has_q)` once all L layers are captured for T.
        self._graph_verify_layer_q_by_T: dict[int, dict[int, bool]] = {}
        self._graph_verify_captured: dict[int, bool] = {}
        # Last prefill query per (layer, row) so sparse admission primes the working set before decode step 1.
        self._prefill_last_q = torch.zeros((L, pool.num_rows, self.cfg.num_q_heads, D), dtype=self.cfg.kv_dtype, device=self.device)
        self._has_prefill_q = [False] * pool.num_rows
        # Static lookahead transfer-plan scratch buffers (reused across layers on bg_stream; graph-safe).
        c_max = max(1, min(self.cfg.transfer_cap_c, max(1, self.cfg.sparse_slots)))
        self._la_src = torch.empty((max_bs * H, c_max), dtype=torch.int64, device=self.device)
        self._la_dst = torch.empty((max_bs * H, c_max), dtype=torch.int64, device=self.device)
        self._la_valid = torch.empty((max_bs * H, c_max), dtype=torch.bool, device=self.device)
        self._la_scores = torch.empty((max_bs * H, self.cfg.max_blocks), dtype=torch.float32, device=self.device)
        self._elig_h_buf = torch.zeros((max_bs * H, self.cfg.max_blocks), dtype=torch.bool, device=self.device)
        self._neg_inf_scalar = torch.full((), float("-inf"), dtype=torch.float32, device=self.device)
        # Per-layer static query snapshot copied on fg before forking bg_stream so CUDA-graph
        # memory reuse on fg can never clobber q while bg_stream scores Quest blocks.
        self._la_q = torch.empty((L, max_bs, self.cfg.num_q_heads, D), dtype=self.cfg.kv_dtype, device=self.device)

        # Staging queue of (finish_event | None, req, surplus_pages).
        self.ack_staging_queue: list[tuple[Any, Any, list[int]]] = []
        # Row -> staging finish event; the first forward touching the row waits on it GPU-side.
        self._staging_event_by_row: dict[int, Any] = {}
        # Architecture 2A streaming prefill per-(layer, row) D2H events and per-row H2D events.
        self._stream_d2h_done: dict[tuple[int, int], Any] = {}
        self._stream_h2d_done: dict[int, Any] = {}

        if self.use_cuda:
            self.bg_stream = torch.cuda.Stream(device=self.device)
            self.staging_stream = torch.cuda.Stream(device=self.device)
            self.fg_attn_done = [torch.cuda.Event() for _ in range(L)]
            self.transfer_done = [torch.cuda.Event() for _ in range(L)]
            # Graph-only events: eager steps never re-record an event a captured graph uses.
            self.graph_fg_attn_done = [torch.cuda.Event() for _ in range(L)]
            self.graph_bg_join = torch.cuda.Event()
        else:
            self.bg_stream = None
            self.staging_stream = None
        self._pending = [False] * L
        self._warmup_snapshot: dict[str, Any] | None = None
        # The scheduler's forward stream (SGLang overlap mode runs forwards off the current stream).
        self.decode_producer_stream = None
        if hasattr(self.allocator, "set_reclaim_callback"):
            self.allocator.set_reclaim_callback(self.reclaim_staging_pages)

    def set_decode_producer_stream(self, stream) -> None:
        self.decode_producer_stream = stream

    def _after_producer(self) -> None:
        """Order the current stream after in-flight forwards before touching rows or pages."""
        if self.use_cuda and self.decode_producer_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.decode_producer_stream)

    # ------------------------------------------------------------------ streaming prefill event helpers
    def record_stream_d2h_event(self, layer: int, row: int, ev: Any) -> None:
        self._stream_d2h_done[(int(layer), int(row))] = ev

    def pop_stream_d2h_event(self, layer: int, row: int) -> Any:
        return self._stream_d2h_done.pop((int(layer), int(row)), None)

    def peek_stream_d2h_event(self, layer: int, row: int) -> Any:
        return self._stream_d2h_done.get((int(layer), int(row)), None)

    def record_stream_h2d_event(self, row: int, ev: Any) -> None:
        self._stream_h2d_done[int(row)] = ev

    def wait_stream_events_for_row(self, row: int, stream: Any = None) -> None:
        """Order `stream` (default current stream) after all streaming prefill D2H/H2D events for `row`."""
        row_i = int(row)
        evs: list[Any] = []
        for l in range(self.cfg.num_layers):
            ev = self._stream_d2h_done.pop((l, row_i), None)
            if ev is not None:
                evs.append(ev)
        ev_h2d = self._stream_h2d_done.pop(row_i, None)
        if ev_h2d is not None:
            evs.append(ev_h2d)
        if self.use_cuda and evs:
            target = stream if stream is not None else torch.cuda.current_stream(self.device)
            for ev in evs:
                target.wait_event(ev)

    def clear_stream_events_for_row(self, row: int) -> None:
        """Drop any tracked streaming prefill events for `row`."""
        row_i = int(row)
        for l in range(self.cfg.num_layers):
            self._stream_d2h_done.pop((l, row_i), None)
        self._stream_h2d_done.pop(row_i, None)

    # ================================================================== request lifecycle
    @torch.no_grad()
    def record_prefill_q(self, layer: int, row: int, q_last: torch.Tensor) -> None:
        """Save the final prefill query `(H_q, D)` for `row` so sparse admission can prime GPU slots."""
        if 0 <= row < self.pool.num_rows:
            self._prefill_last_q[layer, row].copy_(q_last.to(self._prefill_last_q.dtype))
            if layer == self.pool.layer_num - 1:
                self._has_prefill_q[row] = True

    @torch.no_grad()
    def _prime_row_after_prefill(self, row: int, S: int) -> None:
        """Prime a sparse request's working set with its final prefill query before decode step 1."""
        cfg, pool = self.cfg, self.pool
        B, M, H, W = cfg.block_size, cfg.max_blocks, pool.head_num, cfg.resident_blocks
        n_blks = (S + B - 1) // B
        if n_blks <= W or cfg.sparse_slots <= 0 or not self._has_prefill_q[row]:
            return
        local_start = n_blks - cfg.local_blocks
        if local_start <= cfg.sink_blocks:
            return
        elig = torch.zeros((1, M), dtype=torch.bool, device=self.device)
        elig[0, cfg.sink_blocks : local_start] = True
        elig_h = elig.expand(H, M)
        c_prime = min(64, cfg.sparse_slots)
        # Stamp primed prompt blocks with the current clock (>= 1) so they outrank unprimed
        # tail-adjacent seeds (`last_selected_step == 0`) without mutating `step_buf` on staging.
        prime_step = max(self.step, 1)
        row_t = torch.tensor([row], dtype=torch.int64, device=self.device)
        hs = pool._hs(row)
        for l in range(pool.layer_num):
            c_l = pool.kv_source_idx(l)
            q_last = self._prefill_last_q[l, row]  # (H_q, D)
            if cfg.index_quant == "sphere_int4":
                assert (
                    pool.sphere_packed is not None
                    and pool.sphere_scale is not None
                    and pool.sphere_radii is not None
                    and pool.sphere_signs is not None
                )
                scores = sphere_score_blocks(
                    q_last,
                    pool.sphere_packed[c_l, row],
                    pool.sphere_scale[c_l, row],
                    pool.sphere_radii[c_l, row],
                    pool.sphere_signs,
                    num_valid=local_start,
                    rope_dim=cfg.resolved_sphere_rope_dim,
                    beta=cfg.sphere_beta,
                    m_cap=M,
                )
            else:
                assert pool.k_min is not None and pool.k_max is not None
                scores = quest_score_blocks(
                    q_last.unsqueeze(0),
                    pool.k_min[c_l, hs],
                    pool.k_max[c_l, hs],
                    num_valid_blocks=M,
                    gqa_reduce=cfg.gqa_reduce,
                    k_min_scale=pool.k_min_scale[c_l, hs] if pool.k_min_scale is not None else None,
                    k_max_scale=pool.k_max_scale[c_l, hs] if pool.k_max_scale is not None else None,
                    quest_alpha=cfg.quest_alpha,
                )
            scores = torch.where(elig_h, scores, float("-inf"))
            if cfg.successor_cofetch:
                propagate_successor_scores(scores, in_place=True)
            plan = delta_select_and_evict_device(
                scores=scores,
                gpu_to_cpu=pool.gpu_to_cpu[l, hs],
                cpu_to_gpu=pool.cpu_to_gpu[l, hs],
                last_selected_step=pool.last_selected_step[l, hs],
                step=prime_step,
                sink_blocks=cfg.sink_blocks,
                local_slot_start=cfg.local_slot_start,
                local_start_blk=M,
                num_valid_blocks=M,
                transfer_cap_c=c_prime,
                update_tables=True,
                compute_host_stats=False,
            )
            pool.gather_blocks_to_slots(
                l,
                row_t,
                plan.src_cpu_blocks.view(1, H, -1),
                plan.dst_gpu_slots.view(1, H, -1),
                plan.admit_valid.view(1, H, -1),
            )
        self._has_prefill_q[row] = False

    @torch.no_grad()
    def _finalize_streaming_row(self, row: int, S: int) -> list[int]:
        """Finalize a streaming-prefilled row directly into its already-bound W resident GPU pages."""
        pool, alloc = self.pool, self.allocator
        self.wait_stream_events_for_row(row)
        if not pool.is_row_bound(row):
            lp0 = int(self.req_to_token[row, 0].item()) // pool.page_size
            kept = alloc.claim_streaming_pages(lp0)
            if kept is None:
                raise RuntimeError(
                    f"OasisKV streaming prefill: row {row} is not bound and lp0={lp0} has no reserved pages"
                )
            pool.bind_request(row, kept)
        pool.seed_resident_from_host(row, S)
        pool.seq_lens[row] = S
        self._prime_row_after_prefill(row, S)
        return []

    # ================================================================== prefix cache & NVMe Tier-3 session spill
    @property
    def cache_mode(self) -> CacheMode:
        if self.prefix_cache is None or self.prefix_cache.cfg.cache_mode is None:
            return "off"
        return self.prefix_cache.cfg.cache_mode

    def _check_swa_prefix_cache_supported(self, allocator: Any) -> None:
        """Fail loudly at launch when prefix/session caching cannot be lossless on this hybrid SWA layout."""
        if not self._has_swa_window_pool:
            return
        what = "OasisKV prefix/session cache on hybrid SWA models"
        if getattr(allocator, "swa_req_ring", False):
            raise ValueError(
                f"{what} does not support per-request SWA rings (swa_req_ring=True); set cache_mode='off'."
            )
        if self.rel_extent > 0:
            raise ValueError(
                f"{what} does not support rel_extent={self.rel_extent} (Inkling 2 looped ShortConv state is not "
                "snapshotted); set cache_mode='off'."
            )
        if self._swa_kv_pool is None:
            raise ValueError(
                f"{what} requires allocator.get_kvcache().swa_kv_pool to co-save sliding-window KV; "
                "set cache_mode='off'."
            )
        if self._swa_window_size is None or self._swa_window_size <= 0:
            raise ValueError(
                f"{what} requires a positive sliding_window_size (got {self._swa_window_size!r}); pass "
                "OasisKVCoordinator(sliding_window_size=...) or set cache_mode='off'."
            )
        self._swa_geometry()

    def _swa_geometry(self) -> dict[str, Any]:
        """Exact SWA pool geometry recorded in the config signature (cached; raises on unsupported layouts)."""
        if self._swa_geo_cache is not None:
            return self._swa_geo_cache
        pool = self._swa_kv_pool
        n_layers = int(getattr(pool, "layer_num", 0) or 0)
        if n_layers <= 0:
            raise ValueError(f"Hybrid SWA prefix cache: swa_kv_pool.layer_num must be positive, got {n_layers}")
        start_layer = int(getattr(pool, "start_layer", 0) or 0)
        k0, v0 = pool.get_kv_buffer(start_layer)
        if k0.ndim not in (3, 4) or v0.ndim != k0.ndim:
            raise ValueError(f"Hybrid SWA prefix cache: unsupported SWA KV buffer ndim k={k0.ndim} v={v0.ndim}")
        if int(k0.shape[1]) != int(v0.shape[1]) or k0.dtype != v0.dtype:
            raise ValueError("Hybrid SWA prefix cache: SWA K/V buffers disagree on head count or dtype")
        dtype_name = _DTYPE_TO_NAME.get(k0.dtype)
        if dtype_name is None:
            raise ValueError(f"Hybrid SWA prefix cache: SWA KV dtype {k0.dtype} cannot be snapshotted losslessly")
        kvcache = self.allocator.get_kvcache() if hasattr(self.allocator, "get_kvcache") else None
        mapping = getattr(kvcache, "layers_mapping", None)
        swa_ids = (
            sorted(int(gid) for gid, (_idx, is_swa) in mapping.items() if is_swa)
            if isinstance(mapping, dict)
            else []
        )
        geo = {
            "swa_num_layers": n_layers,
            "swa_num_kv_heads": int(k0.shape[1]),
            "swa_head_dim_k": int(k0.shape[-1]),
            "swa_head_dim_v": int(v0.shape[-1]),
            "swa_dtype": dtype_name,
            "swa_window_size": int(self._swa_window_size or 0),
            "swa_start_layer": start_layer,
            "swa_layer_ids": swa_ids,
        }
        self._swa_geo_cache = geo
        return geo

    def _prefix_config_sig(self) -> dict[str, Any]:
        sig = build_config_sig(self.cfg, model_id=self.prefix_cache_model_id)
        if self.pool.has_shared_kv:
            sig["layer_kv_source"] = list(self.pool.layer_kv_source)
        if self._has_swa_window_pool:
            sig.update(self._swa_geometry())
        return sig

    def _swa_hit_validator(self):
        """Match-time check that a candidate snapshot's saved SWA span covers the window ending at the match."""
        if not self._has_swa_window_pool or self.prefix_cache is None:
            return None
        pc = self.prefix_cache
        window = int(self._swa_window_size or 0)

        def _covers(key: str, cand_len: int, _tier: CacheTier) -> bool:
            return swa_window_covers(pc.get_snapshot_resident_meta(key), cand_len, window)

        return _covers

    def _cache_match(self, token_ids: Sequence[int]) -> tuple[int, str, CacheTier] | None:
        assert self.prefix_cache is not None
        return self.prefix_cache.match_prefix(
            token_ids,
            self._prefix_config_sig(),
            min_blocks=self.prefix_cache_min_blocks,
            validator=self._swa_hit_validator(),
        )

    # ---- SWA window KV IO (mirrors OasisKVAttnBackend._swa_read_kv addressing for 3D / 4D buffers)
    def _swa_gather(self, layer: int, swa_locs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k_buf, v_buf = self._swa_kv_pool.get_kv_buffer(layer)
        idx = swa_locs.to(device=k_buf.device, dtype=torch.int64)
        if k_buf.ndim == 3:
            return k_buf[idx], v_buf[idx]
        page_sz = k_buf.shape[2]
        pg, off = idx // page_sz, idx % page_sz
        return k_buf[pg, :, off, :], v_buf[pg, :, off, :]

    def _swa_scatter(self, layer: int, swa_locs: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        k_buf, v_buf = self._swa_kv_pool.get_kv_buffer(layer)
        idx = swa_locs.to(device=k_buf.device, dtype=torch.int64)
        k = k.to(device=k_buf.device)
        v = v.to(device=v_buf.device)
        if k_buf.ndim == 3:
            k_buf[idx] = k
            v_buf[idx] = v
            return
        page_sz = k_buf.shape[2]
        pg, off = idx // page_sz, idx % page_sz
        k_buf[pg, :, off, :] = k
        v_buf[pg, :, off, :] = v

    def _swa_required_tokens(self, seq_len: int) -> int:
        """Tokens a query at position `seq_len` reads from the SWA pool: keys `[seq_len - window, seq_len)`.

        The backend attends `k_pos >= q_pos - window_left`, so passing the layer's `sliding_window_size`
        (`window_left`) is exact; passing HF `sliding_window` (`window_left + 1`) keeps one extra token.
        """
        return min(int(seq_len), int(self._swa_window_size or 0))

    def _swa_bytes_per_token(self, geo: dict[str, Any]) -> int:
        start_layer = int(geo.get("swa_start_layer", 0))
        k0, _ = self._swa_kv_pool.get_kv_buffer(start_layer)
        elem_bytes = int(k0.element_size())
        return (
            int(geo["swa_num_layers"])
            * int(geo["swa_num_kv_heads"])
            * (int(geo["swa_head_dim_k"]) + int(geo["swa_head_dim_v"]))
            * elem_bytes
        )

    def _prefix_cache_max_snapshot_bytes(self) -> int:
        if self.prefix_cache is None:
            return 0
        cfg = self.prefix_cache.cfg
        mode = cfg.cache_mode
        if mode == "ram":
            return int(cfg.ram_budget_bytes)
        if mode == "nvme":
            return int(cfg.nvme_budget_bytes)
        if mode == "mixed":
            return max(int(cfg.ram_budget_bytes), int(cfg.nvme_budget_bytes))
        return 0

    @torch.no_grad()
    def _extract_swa_snapshot_window(
        self, row: int, eff_len: int, *, exact_only: bool = False
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]] | None:
        """Copy a bounded trailing live SWA span `[save_start, eff_len)` of `row` to CPU, or None if unavailable.

        - `exact_only=True` (`spill_session`): saves only the exact required window `[eff_len - req, eff_len)`,
          because sessions are never sliced to shorter sub-prefixes.
        - `exact_only=False` (`cache_request_prefix`): caps saved SWA history to `swa_max_snapshot_tokens`
          (default: `ceil_align(2 * window, block_size)`) and respects the active cache byte budget before
          allocating host memory, preventing multi-GB spikes on long prompts whose SWA pages are not yet evicted.
        """
        geo = self._swa_geometry()
        full_locs = self.req_to_token[int(row), :eff_len].to(torch.int64)
        swa_locs = self.allocator.translate_loc_from_full_to_swa(
            full_locs.to(self.allocator.full_to_swa_index_mapping.device)
        ).to(torch.int64)
        dead = torch.nonzero(swa_locs <= 0).flatten()
        live_start = int(dead[-1].item()) + 1 if dead.numel() > 0 else 0
        req_tokens = self._swa_required_tokens(eff_len)
        if eff_len - live_start < req_tokens or live_start >= eff_len:
            if not exact_only:
                logger.warning(
                    "OasisKV prefix cache skipped for row %d: SWA window ending at %d tokens was already evicted",
                    int(row),
                    int(eff_len),
                )
            return None
        if exact_only:
            save_start = max(live_start, int(eff_len) - req_tokens)
        else:
            window = int(self._swa_window_size or 0)
            B = max(1, int(self.cfg.block_size))
            if self._swa_max_snapshot_tokens is not None:
                cap_toks = max(req_tokens, int(self._swa_max_snapshot_tokens))
            else:
                cap_toks = max(req_tokens, ((2 * window + B - 1) // B) * B)
            bytes_per_tok = self._swa_bytes_per_token(geo)
            max_budget = self._prefix_cache_max_snapshot_bytes()
            if max_budget > 0 and bytes_per_tok > 0:
                if req_tokens * bytes_per_tok > max_budget:
                    logger.warning(
                        "OasisKV prefix cache skipped for row %d: required SWA window (%d tokens, %d B) "
                        "exceeds cache budget (%d B)",
                        int(row),
                        req_tokens,
                        req_tokens * bytes_per_tok,
                        max_budget,
                    )
                    return None
                budget_cap_toks = max(req_tokens, (max_budget // 2) // bytes_per_tok)
                cap_toks = min(cap_toks, budget_cap_toks)
            save_start = max(live_start, int(eff_len) - cap_toks)
        live = swa_locs[save_start:eff_len]
        start_layer = int(geo.get("swa_start_layer", 0))
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for l in range(geo["swa_num_layers"]):
            k_l, v_l = self._swa_gather(start_layer + l, live)
            ks.append(k_l)
            vs.append(v_l)
        # torch.stack allocates a fresh tensor; .cpu() produces a fresh host copy when on GPU (no redundant .clone()).
        swa_tensors = {
            "k": torch.stack(ks, dim=0).cpu().contiguous(),
            "v": torch.stack(vs, dim=0).cpu().contiguous(),
        }
        swa_meta = {
            "live_start": save_start,
            "live_end": int(eff_len),
            "window_tokens": int(self._swa_window_size or 0),
            "num_swa_layers": geo["swa_num_layers"],
            "num_swa_kv_heads": geo["swa_num_kv_heads"],
            "swa_head_dim_k": geo["swa_head_dim_k"],
            "swa_head_dim_v": geo["swa_head_dim_v"],
            "swa_dtype": geo["swa_dtype"],
        }
        return swa_tensors, swa_meta

    def _attach_swa_window(self, snap: Any, ext: tuple[dict[str, torch.Tensor], dict[str, Any]]) -> Any:
        swa_tensors, swa_meta = ext
        meta = dict(snap.resident_meta or {})
        meta["swa"] = swa_meta
        return replace(snap, config_sig=self._prefix_config_sig(), swa_tensors=swa_tensors, resident_meta=meta)

    def _validate_swa_snapshot(self, snap: Any, target_len: int) -> int:
        """Check a snapshot's SWA payload against this pool BEFORE any allocation; return its `live_start`."""
        if snap.swa_tensors is None:
            raise ValueError("snapshot has no SWA window KV (saved without hybrid SWA support)")
        swa = snap.swa_meta()
        if swa is None:
            raise ValueError("snapshot has swa_tensors but no valid resident_meta['swa']")
        geo = self._swa_geometry()
        mismatches = [
            f"{k}: snapshot={snap.config_sig.get(k)!r} != pool={v!r}"
            for k, v in geo.items()
            if snap.config_sig.get(k) != v
        ]
        if mismatches:
            raise ValueError("SWA geometry mismatch: " + "; ".join(mismatches))
        live_start, live_end = swa["live_start"], swa["live_end"]
        if swa["window_tokens"] != geo["swa_window_size"]:
            raise ValueError(f"SWA window mismatch: snapshot={swa['window_tokens']} != pool={geo['swa_window_size']}")
        if live_end != int(target_len):
            raise ValueError(f"SWA live_end ({live_end}) != restore length ({target_len})")
        if live_start > int(target_len) - self._swa_required_tokens(target_len):
            raise ValueError(
                f"SWA live span [{live_start}, {live_end}) does not cover the window required at {target_len}"
            )
        T = live_end - live_start
        k, v = snap.swa_tensors["k"], snap.swa_tensors["v"]
        exp_k = (geo["swa_num_layers"], T, geo["swa_num_kv_heads"], geo["swa_head_dim_k"])
        exp_v = (geo["swa_num_layers"], T, geo["swa_num_kv_heads"], geo["swa_head_dim_v"])
        if tuple(k.shape) != exp_k or tuple(v.shape) != exp_v:
            raise ValueError(f"SWA tensor shape mismatch: got {tuple(k.shape)}/{tuple(v.shape)}, expected {exp_k}/{exp_v}")
        if _DTYPE_TO_NAME.get(k.dtype) != geo["swa_dtype"] or v.dtype != k.dtype:
            raise ValueError(f"SWA tensor dtype mismatch: got {k.dtype}/{v.dtype}, expected {geo['swa_dtype']}")
        return live_start

    @torch.no_grad()
    def _restore_swa_snapshot_window(self, locs: torch.Tensor, target_len: int, snap: Any, live_start: int) -> None:
        """Write the validated SWA span `[live_start, target_len)` into the SWA slots mapped from `locs`."""
        live_full = locs[live_start:target_len].to(
            device=self.allocator.full_to_swa_index_mapping.device, dtype=torch.int64
        )
        swa_locs = self.allocator.translate_loc_from_full_to_swa(live_full).to(torch.int64)
        if not bool((swa_locs > 0).all()):
            raise RuntimeError("restored prefix has unmapped SWA slots inside the required window")
        k, v = snap.swa_tensors["k"], snap.swa_tensors["v"]
        start_layer = int(self._swa_geometry().get("swa_start_layer", 0))
        for l in range(k.shape[0]):
            self._swa_scatter(start_layer + l, swa_locs, k[l], v[l])

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        leave_last_token: bool = True,
    ) -> tuple[int, str, CacheTier] | None:
        """Find longest block-aligned cached prefix for `token_ids` (RAM or NVMe per `cache_mode`).

        On hybrid SWA models a candidate is served only if its saved SWA span covers the window ending at
        the matched length; otherwise the search falls back to other parents and then shorter prefixes.
        """
        if self.prefix_cache is None or self.cache_mode == "off":
            return None
        search_ids = token_ids[:-1] if (leave_last_token and len(token_ids) > 1) else token_ids
        if len(search_ids) < self.prefix_cache_min_blocks * self.cfg.block_size:
            return None
        return self._cache_match(search_ids)

    @torch.no_grad()
    def try_restore_prefix(
        self,
        token_ids: Sequence[int],
        row: int,
        *,
        leave_last_token: bool = True,
    ) -> tuple[int, torch.Tensor | None]:
        """Match and restore the longest cached prefix into `row` (RAM or NVMe).

        Returns `(matched_tokens, logical_locs)`. When `matched_tokens > 0`, `row` is already
        bound to W GPU pages with `[0, matched_tokens)` loaded into host slabs + compressed index
        (and, on hybrid SWA models, the SWA window ending at `matched_tokens` written into the SWA
        pool), so the caller only runs `forward_extend` on the uncached suffix `[matched_tokens, S)`.
        """
        hit = self.match_prefix(token_ids, leave_last_token=leave_last_token)
        if hit is None or self.prefix_cache is None:
            return 0, None
        matched_len, key, _tier = hit
        try:
            snap = self.prefix_cache.get(key)
        except (ValueError, OSError):
            return 0, None
        if snap is None or snap.seq_len < matched_len:
            return 0, None
        swa_live_start = 0
        try:
            if snap.seq_len > matched_len:
                snap = snap.slice_blocks(matched_len // self.cfg.block_size)
            if self._has_swa_window_pool:
                swa_live_start = self._validate_swa_snapshot(snap, matched_len)
        except ValueError as exc:
            logger.warning("OasisKV prefix restore declined for key %s (falling back to prefill): %s", key, exc)
            return 0, None
        if self._has_swa_window_pool:
            alloc_res = self.allocator.alloc_restored_prefix(matched_len, swa_live_start=swa_live_start)
        else:
            alloc_res = self.allocator.alloc_restored_prefix(matched_len)
        if alloc_res is None:
            return 0, None
        locs, kept_pages = alloc_res
        row_i = int(row)
        try:
            self.req_to_token[row_i, :matched_len].copy_(locs.to(self.req_to_token.device))
            self.pool.restore_snapshot(
                row_i,
                snap,
                model_id=self.prefix_cache_model_id,
                pages=kept_pages,
                restore_resident_exact=False,
                seed_resident=True,
            )
            if self._has_swa_window_pool:
                self._restore_swa_snapshot_window(locs, matched_len, snap, swa_live_start)
        except Exception as exc:
            bound = self.pool.unbind_request(row_i)
            self.allocator.free_phys_pages_list(bound if bound else kept_pages)
            self.pool.release_host_chunks(row_i)
            self.allocator.free(locs)
            self.req_to_token[row_i, : min(matched_len, self.req_to_token.shape[1])].zero_()
            logger.warning(
                "OasisKV prefix restore failed for row %d (falling back to prefill): %s",
                row_i,
                exc,
            )
            return 0, None
        self._restored_prefix_len[row_i] = matched_len
        self._restored_locs_by_row[row_i] = locs
        return matched_len, locs

    @torch.no_grad()
    def cache_request_prefix(
        self,
        row: int,
        token_ids: Sequence[int],
        *,
        persist_nvme: bool = False,
        seq_len_override: int | None = None,
    ) -> str | None:
        """Export a block-aligned prefix snapshot of `row` and insert into `prefix_cache`.

        On hybrid SWA models the live SWA window is co-saved losslessly; if it no longer covers the window
        ending at the aligned length (evicted before caching), caching is skipped and None is returned.
        """
        if self.prefix_cache is None or self.cache_mode == "off":
            return None
        row_i = int(row)
        B = self.cfg.block_size
        live_len = int(self.pool.seq_lens[row_i])
        eff_len = live_len if seq_len_override is None else min(int(seq_len_override), live_len)
        eff_len = min(eff_len, len(token_ids))
        aligned = (eff_len // B) * B
        if aligned < self.prefix_cache_min_blocks * B:
            return None
        self._after_producer()
        self.wait_all()
        self.wait_staging([row_i])
        self.wait_stream_events_for_row(row_i)
        swa_ext = None
        if self._has_swa_window_pool:
            swa_ext = self._extract_swa_snapshot_window(row_i, aligned)
            if swa_ext is None:
                return None
        snap = self.pool.export_snapshot(
            row_i,
            model_id=self.prefix_cache_model_id,
            include_resident_exact=False,
            align_to_block=True,
            seq_len_override=aligned,
        )
        if swa_ext is not None:
            snap = self._attach_swa_window(snap, swa_ext)
        return self.prefix_cache.put_prefix(token_ids[:aligned], snap, persist_nvme=persist_nvme)

    @torch.no_grad()
    def spill_session(
        self,
        session_id: str,
        req_or_row: Any,
        *,
        recurrent_state: bytes | None = None,
        free_logical_locs: bool = True,
    ) -> Path | None:
        """Export full-precision session state to Tier-3 NVMe (or RAM in `ram` mode) and free 100% of DDR5 slabs + W GPU pages."""
        if self.prefix_cache is None or self.cache_mode == "off":
            raise RuntimeError("spill_session requires an active OasisPrefixCache (cache_mode != 'off')")
        row = int(req_or_row) if isinstance(req_or_row, int) else _req_pool_idx(req_or_row)
        self._after_producer()
        self.wait_all()
        self.wait_staging([row])
        self.wait_stream_events_for_row(row)
        S = int(self.pool.seq_lens[row])
        if S <= 0:
            raise ValueError(f"Cannot spill empty row {row} (seq_len={S})")
        swa_ext = None
        if self._has_swa_window_pool:
            swa_ext = self._extract_swa_snapshot_window(row, S, exact_only=True)
            if swa_ext is None:
                raise ValueError(
                    f"Cannot spill session {session_id!r}: row {row}'s live SWA span no longer covers the "
                    f"window ending at {S} tokens"
                )
        snap = self.pool.export_snapshot(
            row,
            key=str(session_id),
            model_id=self.prefix_cache_model_id,
            include_resident_exact=True,
            recurrent_state=recurrent_state,
            align_to_block=False,
        )
        if swa_ext is not None:
            snap = self._attach_swa_window(snap, swa_ext)
        dst = self.prefix_cache.spill_session(str(session_id), snap)
        # Reclaim all active host slabs and GPU pages immediately.
        self.pool.release_host_chunks(row)
        self.pool.reclaim_recycled_slabs(force_all=True)
        self.allocator.free_phys_pages_list(self.pool.unbind_request(row))
        if free_logical_locs:
            locs = self.req_to_token[row, :S].to(torch.int64)
            self.allocator.free(locs)
            self.req_to_token[row, :S].zero_()
        self._restored_prefix_len.pop(row, None)
        self._restored_locs_by_row.pop(row, None)
        self._has_prefill_q[row] = False
        return dst

    @torch.no_grad()
    def restore_session(
        self,
        session_id: str,
        row: int,
        *,
        delete_after_restore: bool = True,
    ) -> tuple[int, torch.Tensor, bytes | None] | None:
        """Restore a spilled multi-turn session into `row`, returning `(seq_len, logical_locs, recurrent_state)`."""
        if self.prefix_cache is None or self.cache_mode == "off":
            return None
        claim = self.prefix_cache.begin_session_restore(str(session_id), consume=delete_after_restore)
        if claim is None:
            return None
        snap = claim.snap
        row_i = int(row)
        locs: torch.Tensor | None = None
        kept_pages: list[int] | None = None
        committed = False
        try:
            swa_live_start = 0
            if self._has_swa_window_pool:
                swa_live_start = self._validate_swa_snapshot(snap, snap.seq_len)
                alloc_res = self.allocator.alloc_restored_prefix(snap.seq_len, swa_live_start=swa_live_start)
            else:
                if snap.swa_tensors is not None:
                    raise ValueError("session snapshot carries SWA window KV but this model has no SWA pool")
                alloc_res = self.allocator.alloc_restored_prefix(snap.seq_len)
            if alloc_res is None:
                return None
            locs, kept_pages = alloc_res
            self.req_to_token[row_i, : snap.seq_len].copy_(locs.to(self.req_to_token.device))
            restored_len = self.pool.restore_snapshot(
                row_i,
                snap,
                model_id=self.prefix_cache_model_id,
                pages=kept_pages,
                restore_resident_exact=True,
                seed_resident=True,
            )
            if self._has_swa_window_pool:
                self._restore_swa_snapshot_window(locs, snap.seq_len, snap, swa_live_start)
            if delete_after_restore:
                if not self.prefix_cache.commit_session_restore(claim):
                    bound = self.pool.unbind_request(row_i)
                    self.allocator.free_phys_pages_list(bound if bound else kept_pages)
                    self.pool.release_host_chunks(row_i)
                    self.allocator.free(locs)
                    self.req_to_token[row_i, : min(snap.seq_len, self.req_to_token.shape[1])].zero_()
                    return None
            committed = True
        except Exception:
            if kept_pages is not None:
                bound = self.pool.unbind_request(row_i)
                self.allocator.free_phys_pages_list(bound if bound else kept_pages)
                self.pool.release_host_chunks(row_i)
            if locs is not None:
                self.allocator.free(locs)
                self.req_to_token[row_i, : min(snap.seq_len, self.req_to_token.shape[1])].zero_()
            raise
        finally:
            if not committed:
                self.prefix_cache.abort_session_restore(claim)
        self._restored_prefix_len[row_i] = restored_len
        self._restored_locs_by_row[row_i] = locs
        # Keep the host coordinator clock monotonic above restored exact LRS timestamps so the
        # next decode/spec-commit step publishes a strictly larger `step_buf` after `wait_all()`
        # (never mutating `step_buf` here while an unrelated row's background lookahead may read it).
        if snap.resident_exact is not None and "last_selected_step" in snap.resident_exact:
            lrs_t = snap.resident_exact["last_selected_step"]
            if lrs_t.numel() > 0:
                max_lrs = int(lrs_t.max().item())
                if max_lrs > self.step:
                    self.step = max_lrs
        return restored_len, locs, snap.recurrent_state

    @torch.no_grad()
    def _admit_row_from_staging(self, row: int, S: int) -> list[int]:
        """Copy row `row`'s `S` staged prefill tokens to host + W-slot working set; return surplus pages.

        When `row` was pre-restored from `OasisPrefixCache` to `prev_len < S`, `[0, prev_len)`
        already live in host slabs and `row` already owns its W GPU pages; only the suffix
        `[prev_len, S)` is appended from staging pages and all suffix staging pages are returned.
        """
        if self.cfg.streaming_prefill:
            return self._finalize_streaming_row(row, S)
        pool, alloc = self.pool, self.allocator
        prev_len = int(self._restored_prefix_len.pop(int(row), 0))
        if prev_len > 0 and pool.is_row_bound(row) and pool.seq_lens[row] == prev_len and S > prev_len:
            suffix_locs = self.req_to_token[row, prev_len:S].to(device=self.device, dtype=torch.int64)
            page, off = pool.translate_loc_to_phys(suffix_locs)
            h = pool._h_arange[None, :]
            surplus = alloc.release_staging_pages_for_locs(suffix_locs)
            if pool.lazy_host_slabs:
                blk_start = prev_len // pool.page_size
                blk_end = (S + pool.page_size - 1) // pool.page_size
                pool.ensure_host_chunks_for_range(row, blk_start, blk_end)
            for l in pool.owner_layers:
                k_suf = pool.k_buffer[l][page[:, None], h, off[:, None]]
                v_suf = pool.v_buffer[l][page[:, None], h, off[:, None]]
                pool.store_prefill_chunk(l, row, prev_len, k_suf, v_suf)
            pool.seed_resident_from_host(row, S)
            pool.seq_lens[row] = S
            self._prime_row_after_prefill(row, S)
            return surplus
        locs = self.req_to_token[row, :S].to(device=self.device, dtype=torch.int64)
        page, off = pool.translate_loc_to_phys(locs)
        h = pool._h_arange[None, :]
        kept, surplus = alloc.alloc_device_buffer(locs)
        pool.bind_request(row, kept)
        if pool.lazy_host_slabs and S > 0:
            n_blks = (S + pool.page_size - 1) // pool.page_size
            pool.ensure_host_chunks_for_range(row, 0, n_blks)
        staged_owner_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(pool.layer_num):
            # Gather into temporaries first: kept pages are also staging pages being read.
            src_l = pool.layer_kv_source[l]
            if src_l == l:
                k = pool.k_buffer[l][page[:, None], h, off[:, None]]
                v = pool.v_buffer[l][page[:, None], h, off[:, None]]
                if pool.shared_dependents[l]:
                    staged_owner_kv[l] = (k, v)
            else:
                k, v = staged_owner_kv[src_l]
            pool.commit_prefill_layer(l, row, k, v)
        pool.seq_lens[row] = S
        self._prime_row_after_prefill(row, S)
        return surplus

    @staticmethod
    def _is_cacheable_req(req: Any) -> bool:
        """Fail closed for requests whose KV depends on non-token inputs (multimodal, embeds, LoRA, salt)."""
        mm = getattr(req, "multimodal_inputs", None)
        if mm is not None:
            checker = getattr(mm, "contains_mm_input", None)
            if not callable(checker) or checker():
                return False
        if getattr(req, "input_embeds", None) is not None:
            return False
        if getattr(req, "positional_embed_overrides", None) is not None:
            return False
        if getattr(req, "lora_path", None) or getattr(req, "lora_id", None):
            return False
        if getattr(req, "cache_salt", None):
            return False
        return True

    @torch.no_grad()
    def _maybe_auto_cache_prefix(self, req: Any, row: int, S: int) -> None:
        if self.prefix_cache is None or self.cache_mode == "off" or req is None:
            return
        if not self._is_cacheable_req(req):
            return
        toks = (
            getattr(req, "full_untruncated_fill_ids", None)
            or getattr(req, "fill_ids", None)
            or getattr(req, "origin_input_ids", None)
        )
        if toks is None:
            return
        B = self.cfg.block_size
        aligned = (min(int(S), len(toks)) // B) * B
        if aligned < self.prefix_cache_min_blocks * B:
            return
        # Avoid re-exporting and rewriting an identical prefix already present in cache.
        hit = self._cache_match(toks[:aligned])
        if hit is not None and hit[0] >= aligned:
            return
        try:
            self.cache_request_prefix(row, toks[:aligned], seq_len_override=aligned)
        except MemoryError:
            # Oversized snapshot exceeds both RAM and NVMe budgets; skip caching without failing request.
            pass

    @torch.no_grad()
    def admit_request_into_staging(self, req: Any) -> None:
        """Move a prefilled request from staging pages to (host tier + W-slot working set)."""
        row = _req_pool_idx(req)
        S = _prefill_len(req)
        # In SGLang overlap mode, decode step 1 may have already admitted this row inline.
        # Note: a prefix-restored row has pool.seq_lens[row] == prev_len < S and STILL needs suffix admission!
        if self.pool.seq_lens[row] >= S:
            req.oasiskv_staging = False
            self._maybe_auto_cache_prefix(req, row, S)
            return
        req.oasiskv_staging = True

        if self.use_cuda:
            self._after_producer()
            start = torch.cuda.Event()
            finish = torch.cuda.Event()
            start.record()
            with torch.cuda.stream(self.staging_stream):
                self.staging_stream.wait_event(start)
                surplus = self._admit_row_from_staging(row, S)
                finish.record(self.staging_stream)
            self.ack_staging_queue.append((finish, row, req, surplus))
            self._staging_event_by_row[row] = finish
        else:
            self.ack_staging_queue.append((None, row, req, self._admit_row_from_staging(row, S)))
            self._maybe_auto_cache_prefix(req, row, S)

    def wait_staging(self, rows: Sequence[int]) -> None:
        """Order the current stream after any in-flight staging copy of `rows` (no host sync).

        This is what makes it safe to decode a request before `move_ready_reqs` reports it.
        """
        if not self.use_cuda:
            return
        cur = torch.cuda.current_stream(self.device)
        for r in rows:
            ev = self._staging_event_by_row.pop(int(r), None)
            if ev is not None:
                cur.wait_event(ev)

    def reclaim_staging_pages(self, min_pages: int = 1) -> int:
        """Synchronize queued staging events only if needed to free surplus physical pages for prefill."""
        before = self.allocator.phys_available_pages()
        self.move_ready_reqs()
        freed = self.allocator.phys_available_pages() - before
        if min_pages <= 0 or freed >= min_pages:
            return freed
        while self.ack_staging_queue and freed < min_pages:
            ev, _row, req, surplus = self.ack_staging_queue.pop(0)
            if ev is not None:
                ev.synchronize()
            self.allocator.free_phys_pages_list(surplus)
            freed += len(surplus)
            if req is not None:
                req.oasiskv_staging = False
        return freed

    def move_ready_reqs(self) -> list[Any]:
        """Return requests whose staging finished; frees their surplus staging pages.

        deliberate: per-rank event polling; multi-TP deployments must all-reduce the ready
        count like HiSparse does before acting on it.
        """
        ready, keep = [], []
        for ev, row, req, surplus in self.ack_staging_queue:
            if ev is None or ev.query():
                self.allocator.free_phys_pages_list(surplus)
                if req is not None:
                    req.oasiskv_staging = False
                    if self.use_cuda and self.prefix_cache is not None and self.cache_mode != "off":
                        self._maybe_auto_cache_prefix(req, row, self.pool.seq_lens[row])
                    ready.append(req)
            else:
                keep.append((ev, row, req, surplus))
        self.ack_staging_queue = keep
        self.pool.reclaim_recycled_slabs()
        return ready

    def release_request(self, req: Any) -> None:
        """Free a finished, aborted or retracted request's capped pages and per-row state.

        The caller still frees the logical token locs through `allocator.free` (SGLang's
        `release_kv_cache`), which also returns any staging pages of an unadmitted request.
        """
        row = _req_pool_idx(req)
        self._after_producer()
        for i, (ev, r_row, r, surplus) in enumerate(self.ack_staging_queue):
            if r is req or r_row == row:
                if ev is not None:
                    ev.synchronize()
                self.allocator.free_phys_pages_list(surplus)
                del self.ack_staging_queue[i]
                break
        req.oasiskv_staging = False
        self.wait_all()
        self.wait_staging([row])
        self.wait_stream_events_for_row(row)
        # Ensure completed prompts (including max_new_tokens=1 / early-EOS requests released before
        # move_ready_reqs or admit_request_into_staging) persist their prefix before slabs are freed.
        if self.prefix_cache is not None and self.cache_mode != "off" and getattr(req, "output_ids", None):
            S_prefill = _prefill_len(req)
            if self.pool.seq_lens[row] < S_prefill and S_prefill >= self.prefix_cache_min_blocks * self.cfg.block_size:
                toks_chk = (
                    getattr(req, "full_untruncated_fill_ids", None)
                    or getattr(req, "fill_ids", None)
                    or getattr(req, "origin_input_ids", None)
                )
                B = self.cfg.block_size
                aligned_chk = (min(int(S_prefill), len(toks_chk)) // B) * B if toks_chk is not None else 0
                already = (
                    self._cache_match(toks_chk[:aligned_chk])
                    if aligned_chk >= self.prefix_cache_min_blocks * B
                    else None
                )
                if already is None or already[0] < aligned_chk:
                    surplus_rel = self._admit_row_from_staging(row, S_prefill)
                    if surplus_rel:
                        if self.use_cuda:
                            torch.cuda.current_stream(self.device).synchronize()
                        self.allocator.free_phys_pages_list(surplus_rel)
            if self.pool.seq_lens[row] >= self.prefix_cache_min_blocks * self.cfg.block_size:
                self._maybe_auto_cache_prefix(req, row, int(self.pool.seq_lens[row]))
        self.pool.release_host_chunks(row)
        self.allocator.free_phys_pages_list(self.pool.unbind_request(row))
        self.spec_len[row] = 0
        self.spec_layer_len[:, row] = 0
        self._spec_has_q[:, row] = False
        for l in range(self.cfg.num_layers):
            self._host_spec_layer_len[l][row] = 0
            self._host_spec_has_q[l][row] = False
        self._host_spec_dirty_rows.discard(row)
        if row in self._last_verify_rows:
            self._last_verify_rows = [r for r in self._last_verify_rows if r != row]
        self._restored_prefix_len.pop(row, None)
        self._restored_locs_by_row.pop(row, None)
        self._has_prefill_q[row] = False

    def _upload_step_buffers(
        self, rows: Sequence[int], pos: Sequence[int], act: Sequence[bool], padded: int
    ) -> None:
        """Async H2D copy of per-step `(rows, pos, active)` through a 4-slot pinned host ring."""
        if padded <= 0:
            return
        slot = self._step_ring_idx
        self._step_ring_idx = (slot + 1) & 3
        if self._step_events and self._step_event_recorded[slot]:
            ev = self._step_events[slot]
            if not ev.query():
                ev.synchronize()
        self._rows_ring_np[slot][:padded] = rows
        self._pos_ring_np[slot][:padded] = pos
        self._act_ring_np[slot][:padded] = act
        self.rows_buf[:padded].copy_(self._rows_ring[slot][:padded], non_blocking=True)
        self.positions_buf[:padded].copy_(self._pos_ring[slot][:padded], non_blocking=True)
        self.active_buf[:padded].copy_(self._act_ring[slot][:padded], non_blocking=True)
        if self._step_events:
            self._step_events[slot].record()
            self._step_event_recorded[slot] = True

    def _wait_spec_seg_slot(self, slot: int) -> None:
        if self._spec_seg_events and self._spec_seg_event_recorded[slot]:
            ev = self._spec_seg_events[slot]
            if not ev.query():
                ev.synchronize()

    def _upload_spec_i64(self, vals: Sequence[int]) -> torch.Tensor:
        """Async H2D copy of a small int64 vector through an 8-slot pinned host ring."""
        n = len(vals)
        slot = self._spec_seg_ring_idx
        self._spec_seg_ring_idx = (slot + 1) & 7
        self._wait_spec_seg_slot(slot)
        self._spec_seg_ring_np[slot][:n] = vals
        dev = self._spec_seg_dev[:n]
        dev.copy_(self._spec_seg_ring[slot][:n], non_blocking=True)
        if self._spec_seg_events:
            self._spec_seg_events[slot].record()
            self._spec_seg_event_recorded[slot] = True
        return dev

    def _upload_spec_segment(
        self,
        seg_rows: Sequence[int],
        seg_pos0: Sequence[int],
        seg_t0: Sequence[int],
        seg_cnt: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single async pinned H2D DMA for `(rows, pos0, t0, cnt)` of a speculative commit segment."""
        n = len(seg_rows)
        slot = self._spec_seg_ring_idx
        self._spec_seg_ring_idx = (slot + 1) & 7
        self._wait_spec_seg_slot(slot)
        np_view = self._spec_seg_ring_np[slot][: 4 * n].reshape(4, n)
        np_view[0] = seg_rows
        np_view[1] = seg_pos0
        np_view[2] = seg_t0
        np_view[3] = seg_cnt
        flat_dev = self._spec_seg_dev[: 4 * n]
        flat_dev.copy_(self._spec_seg_ring[slot][: 4 * n], non_blocking=True)
        if self._spec_seg_events:
            self._spec_seg_events[slot].record()
            self._spec_seg_event_recorded[slot] = True
        dev = flat_dev.view(4, n)
        return dev[0], dev[1], dev[2], dev[3]

    # ================================================================== decode step preparation (out of graph)
    @torch.no_grad()
    def prepare_decode(
        self,
        req_pool_indices: Sequence[int],
        seq_lens: Sequence[int],
        padded_bs: int | None = None,
        in_capture: bool = False,
    ) -> int:
        """Rotate tails at block boundaries and fill the static graph inputs.

        `seq_lens` follows SGLang decode semantics: it already counts the token being decoded,
        so that token's position is `seq_len - 1`. During capture all entries point at the
        dummy row so warmup/capture never mutate live requests.
        """
        bs = len(req_pool_indices)
        padded = bs if padded_bs is None else padded_bs
        if padded > self.max_bs:
            raise ValueError(f"batch {padded} exceeds max_bs {self.max_bs}")
        self.wait_all()
        self.wait_staging(req_pool_indices)
        pool = self.pool
        B = pool.page_size
        rows = [pool.dummy_row] * padded
        pos = [0] * padded
        act = [False] * padded
        self._in_capture_prepare = bool(in_capture)
        if in_capture:
            if self._warmup_snapshot is None:
                self._warmup_snapshot = self._snapshot()
        else:
            self._warmup_snapshot = None
            self._last_verify_rows = []
            self._last_verify_bs = 0
            self._last_verify_T = None
            self._last_verify_saw_eager_layer = False
            crossing: list[tuple[int, int]] = []
            for i, (row, s) in enumerate(zip(req_pool_indices, seq_lens)):
                row = int(row)
                p = int(s) - 1
                if (pool.seq_lens[row] == 0 and p > 0) or (
                    row in self._restored_prefix_len and pool.seq_lens[row] < p
                ):
                    # SGLang overlap scheduler launches decode step 1 before batch_result_processor
                    # calls admit_request_into_staging; admit inline on the current stream (ordered
                    # after prefill) and queue surplus staging pages for async reclamation.
                    surplus = self._admit_row_from_staging(row, p)
                    if surplus:
                        ev = None
                        if self.use_cuda:
                            ev = torch.cuda.Event()
                            ev.record()
                        self.ack_staging_queue.append((ev, row, None, surplus))
                if pool.seq_lens[row] != p:
                    raise RuntimeError(f"row {row}: pool has {pool.seq_lens[row]} committed tokens, decode position {p}")
                if p % B == 0:
                    crossing.append((row, p // B))
                rows[i], pos[i], act[i] = row, p, True
            if crossing:
                if pool.lazy_host_slabs:
                    c_blk = pool.host_chunk_blocks
                    for r_c, b_c in crossing:
                        if b_c > 0:
                            pool.ensure_host_chunk(r_c, (b_c - 1) // c_blk)
                        pool.ensure_host_chunk(r_c, b_c // c_blk)
                pool.begin_new_blocks(crossing)
            for i in range(bs):
                pool.seq_lens[rows[i]] = pos[i] + 1
            self.step += 1
        self._upload_step_buffers(rows, pos, act, padded)
        self.step_buf.fill_(self.step)
        self.bs = padded
        if not self._uses_fused_scorer(padded):
            self._elig_h_buf[: padded * pool.head_num].copy_(self.eligibility().repeat_interleave(pool.head_num, dim=0))
        return padded

    @torch.no_grad()
    def prepare_verify(
        self,
        req_pool_indices: Sequence[int],
        padded_bs: int | None = None,
        in_capture: bool = False,
        seq_lens: Sequence[int] | None = None,
        num_draft_tokens: int | None = None,
    ) -> int:
        """Target-verify prep: no rotation and no seq_len change (drafts are not committed)."""
        bs = len(req_pool_indices)
        padded = bs if padded_bs is None else padded_bs
        if padded > self.max_bs:
            raise ValueError(f"batch {padded} exceeds max_bs {self.max_bs}")
        if num_draft_tokens is not None and int(num_draft_tokens) > self.spec_k.shape[2]:
            raise ValueError(
                f"{int(num_draft_tokens)} draft tokens exceed max_draft_tokens={self.spec_k.shape[2]}"
            )
        self.wait_all()
        pool = self.pool
        rows = [pool.dummy_row] * padded
        pos = [0] * padded
        act = [False] * padded
        self._in_capture_prepare = bool(in_capture)
        if in_capture:
            if self._warmup_snapshot is None:
                self._warmup_snapshot = self._snapshot()
        else:
            self._warmup_snapshot = None
            self.wait_staging(req_pool_indices)
            active_rows: list[int] = []
            for i, row in enumerate(req_pool_indices):
                row_i = int(row)
                if seq_lens is not None:
                    expected_len = int(seq_lens[i])
                    if expected_len <= 0:
                        raise RuntimeError(
                            f"row {row_i}: invalid verify prefix len {expected_len} (must be > 0)"
                        )
                    if pool.seq_lens[row_i] == 0 or (
                        row_i in self._restored_prefix_len and pool.seq_lens[row_i] < expected_len
                    ):
                        # Overlap scheduler may launch first TARGET_VERIFY before
                        # batch_result_processor calls admit_request_into_staging.
                        surplus = self._admit_row_from_staging(row_i, expected_len)
                        if surplus:
                            ev = None
                            if self.use_cuda:
                                ev = torch.cuda.Event()
                                ev.record()
                            self.ack_staging_queue.append((ev, row_i, None, surplus))
                    if pool.seq_lens[row_i] != expected_len:
                        raise RuntimeError(
                            f"row {row_i}: pool has {pool.seq_lens[row_i]} committed tokens, verify prefix len {expected_len}"
                        )
                elif pool.seq_lens[row_i] <= 0:
                    raise RuntimeError(
                        f"row {row_i}: cannot prepare_verify on unadmitted row (pool.seq_lens={pool.seq_lens[row_i]}) without seq_lens"
                    )
                rows[i], pos[i], act[i] = row_i, pool.seq_lens[row_i] - 1, True
                active_rows.append(row_i)
                if num_draft_tokens is not None:
                    self.spec_len[row_i] = int(num_draft_tokens)
            self._last_verify_rows = active_rows
            self._last_verify_bs = padded
            self._last_verify_T = int(num_draft_tokens) if num_draft_tokens is not None else None
            self._last_verify_saw_eager_layer = False
        self._upload_step_buffers(rows, pos, act, padded)
        self.bs = padded
        return padded

    @property
    def rows(self) -> torch.Tensor:
        return self.rows_buf[: self.bs]

    @property
    def positions(self) -> torch.Tensor:
        return self.positions_buf[: self.bs]

    @property
    def active(self) -> torch.Tensor:
        return self.active_buf[: self.bs]

    # ================================================================== lookahead prefetch
    def wait_layer_ready(self, layer: int) -> None:
        """Eager: the foreground stream waits only on `layer`'s previous-step gather."""
        if self.use_cuda and self._pending[layer]:
            torch.cuda.current_stream(self.device).wait_event(self.transfer_done[layer])
            self._pending[layer] = False

    def wait_all(self) -> None:
        for l in range(self.cfg.num_layers):
            self.wait_layer_ready(l)

    @torch.no_grad()
    def submit_lookahead(self, layer: int, q: torch.Tensor) -> None:
        """Fork predict->select->gather for `layer` onto `bg_stream` after its attention."""
        if not self.use_cuda:
            self._lookahead(layer, q)
            return
        if self.bs == 0:
            return
        q_snap = self._la_q[layer, : self.bs]
        q_view = q.reshape(self.bs, self.cfg.num_q_heads, -1)
        if q_view.data_ptr() != q_snap.data_ptr():
            q_snap.copy_(q_view)
        fg = torch.cuda.current_stream(self.device)
        capturing = torch.cuda.is_current_stream_capturing()
        ev = self.graph_fg_attn_done[layer] if capturing else self.fg_attn_done[layer]
        ev.record(fg)
        self.bg_stream.wait_event(ev)
        with torch.cuda.stream(self.bg_stream):
            self._lookahead(layer, q_snap)
        if capturing:
            if layer == self.cfg.num_layers - 1:
                self.graph_bg_join.record(self.bg_stream)
                fg.wait_event(self.graph_bg_join)
        else:
            self.transfer_done[layer].record(self.bg_stream)
            self._pending[layer] = True

    def eligibility(self) -> torch.Tensor:
        """`(bs, M)` bool: block is a sparse-selection candidate (sparse mode, not sink/local)."""
        cfg = self.cfg
        B, M = cfg.block_size, cfg.max_blocks
        n = (self.positions + 1 + B - 1) // B
        b = torch.arange(M, device=self.device).unsqueeze(0)
        return (
            self.active.unsqueeze(1)
            & (n > cfg.resident_blocks).unsqueeze(1)
            & (b >= cfg.sink_blocks)
            & (b < (n - cfg.local_blocks).unsqueeze(1))
        )

    def _uses_fused_scorer(self, bs: int) -> bool:
        pool, cfg = self.pool, self.cfg
        if cfg.index_quant == "sphere_int4":
            return True
        return (
            pool._uva_ext is not None
            and hasattr(pool._uva_ext, "quest_score_indexed")
            and pool.head_dim <= 2048
            and bs * pool.head_num <= 65535
            and cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    @torch.no_grad()
    def _lookahead(self, layer: int, q: torch.Tensor) -> None:
        cfg, pool = self.cfg, self.pool
        if cfg.transfer_cap_c <= 0 or cfg.sparse_slots <= 0 or self.bs == 0:
            return
        bs = self.bs
        H, W, M, D = pool.head_num, cfg.resident_blocks, cfg.max_blocks, pool.head_dim
        R1 = pool.num_rows
        rows = self.rows
        q3 = q.reshape(bs, cfg.num_q_heads, D)
        if cfg.index_quant == "sphere_int4":
            scores = self._la_scores[: bs * H]
            pool.score_blocks(
                layer,
                q3,
                rows,
                self.positions,
                self.active,
                out_scores=scores.view(bs, H, M),
            )
        elif self._uses_fused_scorer(bs):
            scores = self._la_scores[: bs * H]
            q_in = q3 if q3.dtype == cfg.kv_dtype else q3.to(cfg.kv_dtype)
            c_l = pool.kv_source_idx(layer)
            assert pool.k_min is not None and pool.k_max is not None
            pool._uva_ext.quest_score_indexed(
                q_in,
                pool.k_min[c_l],
                pool.k_max[c_l],
                rows,
                self.positions,
                self.active,
                scores,
                block_size=cfg.block_size,
                resident_blocks=W,
                sink_blocks=cfg.sink_blocks,
                local_blocks=cfg.local_blocks,
                quest_alpha=cfg.quest_alpha,
                gqa_reduce=cfg.gqa_reduce,
                k_min_scale_layer=pool.k_min_scale[c_l] if pool.k_min_scale is not None else None,
                k_max_scale_layer=pool.k_max_scale[c_l] if pool.k_max_scale is not None else None,
            )
        else:
            c_l = pool.kv_source_idx(layer)
            assert pool.k_min is not None and pool.k_max is not None
            kmn = pool.k_min[c_l].view(R1, H, M, D)[rows].reshape(bs * H, M, D)
            kmx = pool.k_max[c_l].view(R1, H, M, D)[rows].reshape(bs * H, M, D)
            smn = (
                pool.k_min_scale[c_l].view(R1, H, M, 1)[rows].reshape(bs * H, M, 1)
                if pool.k_min_scale is not None
                else None
            )
            smx = (
                pool.k_max_scale[c_l].view(R1, H, M, 1)[rows].reshape(bs * H, M, 1)
                if pool.k_max_scale is not None
                else None
            )
            scores = quest_score_blocks(
                q3.reshape(1, bs * cfg.num_q_heads, D),
                kmn,
                kmx,
                num_valid_blocks=M,
                gqa_reduce=cfg.gqa_reduce,
                k_min_scale=smn,
                k_max_scale=smx,
                quest_alpha=cfg.quest_alpha,
            )
            elig = self._elig_h_buf[: bs * H]
            scores = torch.where(elig, scores, float("-inf"))

        if cfg.successor_cofetch:
            propagate_successor_scores(scores, in_place=True, neg_inf=self._neg_inf_scalar)

        s_cnt = cfg.local_slot_start - cfg.sink_blocks
        c_eff = min(cfg.transfer_cap_c, s_cnt)
        if pool.lazy_host_slabs:
            has_fused_gather = (
                cfg.pcie_quant != "wht_int4"
                and pool._uva_ext is not None
                and hasattr(pool._uva_ext, "fused_select_and_gather_paged_hnd_raw_chunked")
                and s_cnt <= 2048
                and c_eff <= 64
                and (cfg.pcie_quant != "int8" or cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32))
            )
        else:
            has_fused_gather = (
                cfg.pcie_quant != "wht_int4"
                and pool._uva_ext is not None
                and hasattr(pool._uva_ext, "fused_select_and_gather_paged_hnd_raw_dev")
                and s_cnt <= 2048
                and c_eff <= 64
                and (cfg.pcie_quant != "int8" or cfg.kv_dtype in (torch.float16, torch.bfloat16))
            )
        if has_fused_gather:
            top_v, top_b = scores.topk(k=s_cnt, dim=1, largest=True, sorted=True)
            n_bh = bs * H
            assert c_eff == self._la_src.size(1)
            src_buf = self._la_src[:n_bh]
            dst_buf = self._la_dst[:n_bh]
            val_buf = self._la_valid[:n_bh]
            if pool.lazy_host_slabs:
                assert pool.host_chunk_ptrs is not None and pool.slab_allocator is not None
                if cfg.pcie_quant == "int8":
                    pool._uva_ext.fused_select_and_gather_paged_hnd_int8_chunked(
                        top_v, top_b, rows, self.active,
                        pool.gpu_to_cpu[layer], pool.cpu_to_gpu[layer], pool.last_selected_step[layer],
                        src_buf, dst_buf, val_buf, pool.block_table,
                        pool.host_chunk_ptrs[layer], pool.chunk_blk_shift,
                        pool.slab_allocator.off_v, pool.slab_allocator.off_ks, pool.slab_allocator.off_vs,
                        pool.k_buffer[layer], pool.v_buffer[layer],
                        cfg.sink_blocks, cfg.local_slot_start, self.step_buf,
                    )
                else:
                    pool._uva_ext.fused_select_and_gather_paged_hnd_raw_chunked(
                        top_v, top_b, rows, self.active,
                        pool.gpu_to_cpu[layer], pool.cpu_to_gpu[layer], pool.last_selected_step[layer],
                        src_buf, dst_buf, val_buf, pool.block_table,
                        pool.host_chunk_ptrs[layer], pool.chunk_blk_shift,
                        pool.slab_allocator.off_v,
                        pool.k_buffer[layer], pool.v_buffer[layer],
                        cfg.sink_blocks, cfg.local_slot_start, self.step_buf,
                    )
            elif cfg.pcie_quant == "int8":
                pool._uva_ext.fused_select_and_gather_paged_hnd_int8_dev(
                    top_v, top_b, rows, self.active,
                    pool.gpu_to_cpu[layer], pool.cpu_to_gpu[layer], pool.last_selected_step[layer],
                    src_buf, dst_buf, val_buf, pool.block_table,
                    pool._host_k_dev_ptrs[layer], pool._host_v_dev_ptrs[layer],
                    pool._host_ks_dev_ptrs[layer], pool._host_vs_dev_ptrs[layer],
                    pool.k_buffer[layer], pool.v_buffer[layer],
                    cfg.sink_blocks, cfg.local_slot_start, self.step_buf,
                )
            else:
                pool._uva_ext.fused_select_and_gather_paged_hnd_raw_dev(
                    top_v, top_b, rows, self.active,
                    pool.gpu_to_cpu[layer], pool.cpu_to_gpu[layer], pool.last_selected_step[layer],
                    src_buf, dst_buf, val_buf, pool.block_table,
                    pool._host_k_dev_ptrs[layer], pool._host_v_dev_ptrs[layer],
                    pool.k_buffer[layer], pool.v_buffer[layer],
                    cfg.sink_blocks, cfg.local_slot_start, self.step_buf,
                )
            return

        g2c = pool.gpu_to_cpu[layer].view(R1, H, W)[rows].reshape(bs * H, W)
        c2g = pool.cpu_to_gpu[layer].view(R1, H, M)[rows].reshape(bs * H, M)
        lrs = pool.last_selected_step[layer].view(R1, H, W)[rows].reshape(bs * H, W)
        src, dst, admit = batched_delta_select(
            scores, g2c, c2g, lrs, self.step_buf, cfg.sink_blocks, cfg.local_slot_start, cfg.transfer_cap_c
        )
        # Padding rows all alias the dummy row and are inactive, so these scatters are idempotent.
        pool.gpu_to_cpu[layer].view(R1, H, W)[rows] = g2c.view(bs, H, W)
        pool.cpu_to_gpu[layer].view(R1, H, M)[rows] = c2g.view(bs, H, M)
        pool.last_selected_step[layer].view(R1, H, W)[rows] = lrs.view(bs, H, W)
        C = src.shape[1]
        pool.gather_blocks_to_slots(layer, rows, src.view(bs, H, C), dst.view(bs, H, C), admit.view(bs, H, C))

    # ================================================================== speculative decoding
    @torch.no_grad()
    def stash_draft_kv(
        self,
        layer: int,
        rows: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor | None = None,
    ) -> None:
        """Keep target-verify KV `(bs, T, H, D)` and optional queries `(bs, T, H_q, D)` in scratch.

        100% zero-sync and CUDA-graph capturable: pool pages, host tier and Quest summaries remain
        untouched until `commit_spec_accept_tokens`.
        """
        T = int(k.shape[1])
        if T > self.spec_k.shape[2]:
            raise ValueError(f"{T} draft tokens exceed max_draft_tokens={self.spec_k.shape[2]}")
        k_in = k if k.dtype == self.spec_k.dtype else k.to(self.spec_k.dtype)
        v_in = v if v.dtype == self.spec_v.dtype else v.to(self.spec_v.dtype)
        self.spec_k[layer, rows, :T] = k_in
        self.spec_v[layer, rows, :T] = v_in
        if q is not None:
            q_in = q if q.dtype == self.spec_q.dtype else q.to(self.spec_q.dtype)
            self.spec_q[layer, rows, :T] = q_in
            self._spec_has_q[layer].index_fill_(0, rows, True)
        else:
            self._spec_has_q[layer].index_fill_(0, rows, False)
        self.spec_layer_len[layer].index_fill_(0, rows, T)

        capturing = self.use_cuda and torch.cuda.is_current_stream_capturing()
        if capturing or self._in_capture_prepare:
            if capturing:
                lq = self._graph_verify_layer_q_by_T.setdefault(T, {})
                lq[int(layer)] = q is not None
                if len(lq) == self.cfg.num_layers:
                    self._graph_verify_captured[T] = all(lq.values())
        elif (
            rows.data_ptr() == self.rows_buf.data_ptr()
            and rows.numel() == self._last_verify_bs
            and self._last_verify_bs > 0
        ):
            self._last_verify_saw_eager_layer = True
            has_q = q is not None
            llen = self._host_spec_layer_len[layer]
            hq = self._host_spec_has_q[layer]
            for r in self._last_verify_rows:
                llen[r] = T
                hq[r] = has_q
        else:
            if not self.use_cuda:
                self._host_spec_dirty_rows.update(int(r) for r in rows.tolist())
            else:
                self._host_spec_dirty_rows.update(range(self.pool.num_rows))

    @torch.no_grad()
    def commit_spec_accept_tokens(self, req_pool_indices: Sequence[int], accept_lens: Sequence[int]) -> None:
        """Append only the verified prefix of each row's stashed tokens (linear speculation),
        fused across all layers per within-block segment, then refresh lookahead from each row's
        last accepted query."""
        if not req_pool_indices:
            return
        if len(req_pool_indices) != len(accept_lens):
            raise ValueError(
                f"req_pool_indices length ({len(req_pool_indices)}) != accept_lens length ({len(accept_lens)})"
            )
        rows_int = [int(r) for r in req_pool_indices]
        accept_int = [int(n) for n in accept_lens]
        if len(set(rows_int)) != len(rows_int):
            raise ValueError(f"duplicate req_pool_indices in commit_spec_accept_tokens: {rows_int}")

        self.wait_all()
        self.wait_staging(rows_int)
        pool = self.pool
        L = pool.layer_num
        B = pool.page_size
        max_stash = self.spec_k.shape[2]

        # Zero-sync host mirror fast path (covers eager verify and full-L captured CUDA graph replay);
        # falls back to a single batched D2H read if stash_draft_kv was invoked directly or partially.
        rows_clean = not any(r in self._host_spec_dirty_rows for r in rows_int)
        if rows_clean and self._last_verify_saw_eager_layer:
            stashed_all = [min(self._host_spec_layer_len[l][r] for l in range(L)) for r in rows_int]
            has_q_all = [all(self._host_spec_has_q[l][r] for l in range(L)) for r in rows_int]
        elif (
            rows_clean
            and self._last_verify_T is not None
            and self._last_verify_T in self._graph_verify_captured
            and self._last_verify_rows
            and set(rows_int).issubset(self._last_verify_rows)
        ):
            stashed_all = [self._last_verify_T] * len(rows_int)
            has_q_all = [self._graph_verify_captured[self._last_verify_T]] * len(rows_int)
        else:
            rows_check_dev = self._upload_spec_i64(rows_int)
            meta = torch.stack(
                [
                    self.spec_layer_len[:, rows_check_dev].amin(dim=0),
                    self._spec_has_q[:, rows_check_dev].all(dim=0).to(torch.int64),
                ],
                dim=0,
            ).cpu().tolist()
            stashed_all = meta[0]
            has_q_all = [bool(x) for x in meta[1]]

        # Validate every row BEFORE mutating pool or seq_lens.
        for row, n_acc, stashed in zip(rows_int, accept_int, stashed_all):
            if n_acc < 0 or n_acc > max_stash:
                raise ValueError(f"accept_len {n_acc} out of range for stash size {max_stash}")
            if n_acc > stashed:
                raise ValueError(f"row {row}: accept_len {n_acc} exceeds stashed draft length {stashed}")

        # Maximal within-block segment decomposition:
        # Commits heterogeneous accept_lens across ALL L layers in 1 CUDA launch per non-crossing segment
        # (1 launch total in the common non-crossing case), invoking fused all-layers `begin_new_blocks`
        # only when at least one active row starts a new block.
        n_batch = len(rows_int)
        cur_t = [0] * n_batch
        cur_pos = [pool.seq_lens[r] for r in rows_int]
        use_dev_seg = (
            self.cfg.index_quant != "sphere_int4"
            and pool._uva_ext is not None
            and hasattr(pool._uva_ext, "append_spec_tokens_paged_hnd")
            and self.cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        while True:
            crossing: list[tuple[int, int]] = []
            seg_rows: list[int] = []
            seg_pos0: list[int] = []
            seg_t0: list[int] = []
            seg_cnt: list[int] = []
            seg_indices: list[int] = []
            for i in range(n_batch):
                rem = accept_int[i] - cur_t[i]
                if rem <= 0:
                    continue
                r = rows_int[i]
                p = cur_pos[i]
                off = p % B
                if off == 0:
                    crossing.append((r, p // B))
                cnt = rem if rem < (B - off) else (B - off)
                seg_rows.append(r)
                seg_pos0.append(p)
                seg_t0.append(cur_t[i])
                seg_cnt.append(cnt)
                seg_indices.append(i)
            if not seg_rows:
                break
            if crossing:
                if pool.lazy_host_slabs:
                    c_blk = pool.host_chunk_blocks
                    for r_c, b_c in crossing:
                        if b_c > 0:
                            pool.ensure_host_chunk(r_c, (b_c - 1) // c_blk)
                        pool.ensure_host_chunk(r_c, b_c // c_blk)
                pool.begin_new_blocks(crossing)
            if use_dev_seg:
                r_dev, p0_dev, t0_dev, cnt_dev = self._upload_spec_segment(seg_rows, seg_pos0, seg_t0, seg_cnt)
                pool.append_spec_segments(
                    self.spec_k,
                    self.spec_v,
                    seg_rows,
                    seg_pos0,
                    seg_t0,
                    seg_cnt,
                    seg_rows_dev=r_dev,
                    seg_pos0_dev=p0_dev,
                    seg_t0_dev=t0_dev,
                    seg_cnt_dev=cnt_dev,
                )
            else:
                pool.append_spec_segments(self.spec_k, self.spec_v, seg_rows, seg_pos0, seg_t0, seg_cnt)
            for idx_in_seg, i in enumerate(seg_indices):
                c = seg_cnt[idx_in_seg]
                cur_t[i] += c
                cur_pos[i] += c
                pool.seq_lens[rows_int[i]] = cur_pos[i]

        # Batched lookahead refresh using each accepted row's last accepted target query.
        la_rows = [r for r, n_acc, hq in zip(rows_int, accept_int, has_q_all) if n_acc >= 1 and hq]
        la_idx = [n_acc - 1 for n_acc, hq in zip(accept_int, has_q_all) if n_acc >= 1 and hq]
        if la_rows:
            self.step += 1
            self.step_buf.fill_(self.step)
            spec_q_flat = self.spec_q.view(L, pool.num_rows * max_stash, self.cfg.num_q_heads, pool.head_dim)
            for start in range(0, len(la_rows), self.max_bs):
                if start > 0:
                    # Wait for previous chunk's bg_stream before reusing static lookahead buffers.
                    self.wait_all()
                c_rows = la_rows[start : start + self.max_bs]
                c_idx = la_idx[start : start + self.max_bs]
                c_bs = len(c_rows)
                c_pos = [pool.seq_lens[r] - 1 for r in c_rows]
                self._upload_step_buffers(c_rows, c_pos, [True] * c_bs, c_bs)
                self.bs = c_bs

                la_slot = self._la_idx_ring_idx
                self._la_idx_ring_idx = (la_slot + 1) & 3
                if self._la_idx_events and self._la_idx_event_recorded[la_slot]:
                    ev = self._la_idx_events[la_slot]
                    if not ev.query():
                        ev.synchronize()
                self._la_idx_ring_np[la_slot][:c_bs] = [r * max_stash + idx for r, idx in zip(c_rows, c_idx)]
                flat_dev = self._la_idx_dev[:c_bs]
                flat_dev.copy_(self._la_idx_ring[la_slot][:c_bs], non_blocking=True)
                if self._la_idx_events:
                    self._la_idx_events[la_slot].record()
                    self._la_idx_event_recorded[la_slot] = True

                if not self._uses_fused_scorer(c_bs):
                    self._elig_h_buf[: c_bs * pool.head_num].copy_(
                        self.eligibility().repeat_interleave(pool.head_num, dim=0)
                    )
                # 1 zero-alloc gather across ALL L layers directly into static _la_q scratch.
                torch.index_select(spec_q_flat, 1, flat_dev, out=self._la_q[:, :c_bs])
                for l in range(L):
                    self.submit_lookahead(l, self._la_q[l, :c_bs])

        rows_clear_dev = self._upload_spec_i64(rows_int)
        self.spec_layer_len.index_fill_(1, rows_clear_dev, 0)
        self._spec_has_q.index_fill_(1, rows_clear_dev, False)
        for l in range(L):
            llen = self._host_spec_layer_len[l]
            hq = self._host_spec_has_q[l]
            for row in rows_int:
                llen[row] = 0
                hq[row] = False
        self._host_spec_dirty_rows.difference_update(rows_int)
        for row in rows_int:
            self.spec_len[row] = 0
        self._last_verify_rows = []
        self._last_verify_bs = 0
        self._last_verify_T = None
        self._last_verify_saw_eager_layer = False

    # ================================================================== CUDA-graph warmup reset
    def _snapshot(self) -> dict[str, Any]:
        pool = self.pool
        hs = pool._hs(pool.dummy_row)
        d = pool.dummy_row
        snap: dict[str, Any] = {
            "k_page0": [k[0].clone() for k in pool.k_buffer],
            "v_page0": [v[0].clone() for v in pool.v_buffer],
            "k_min": pool.k_min[:, hs].clone() if pool.k_min is not None else None,
            "k_max": pool.k_max[:, hs].clone() if pool.k_max is not None else None,
            "k_min_scale": pool.k_min_scale[:, hs].clone() if pool.k_min_scale is not None else None,
            "k_max_scale": pool.k_max_scale[:, hs].clone() if pool.k_max_scale is not None else None,
            "tail_k_min": pool._tail_k_min[:, hs].clone() if pool._tail_k_min is not None else None,
            "tail_k_max": pool._tail_k_max[:, hs].clone() if pool._tail_k_max is not None else None,
            "sphere_packed": pool.sphere_packed[:, d].clone() if pool.sphere_packed is not None else None,
            "sphere_scale": pool.sphere_scale[:, d].clone() if pool.sphere_scale is not None else None,
            "sphere_radii": pool.sphere_radii[:, d].clone() if pool.sphere_radii is not None else None,
            "g2c": pool.gpu_to_cpu[:, hs].clone(),
            "c2g": pool.cpu_to_gpu[:, hs].clone(),
            "lrs": pool.last_selected_step[:, hs].clone(),
            "spec_k": self.spec_k[:, d].clone(),
            "spec_v": self.spec_v[:, d].clone(),
            "spec_q": self.spec_q[:, d].clone(),
            "spec_layer_len": self.spec_layer_len[:, d].clone(),
            "spec_has_q": self._spec_has_q[:, d].clone(),
            "step": self.step,
            "step_buf": self.step_buf.clone(),
            "seq_len": pool.seq_lens[d],
            "host_chunk_ptrs_dummy": (
                pool.host_chunk_ptrs[:, d, :].clone()
                if pool.lazy_host_slabs and pool.host_chunk_ptrs is not None
                else None
            ),
        }
        return snap

    @torch.no_grad()
    def restore_after_warmup(self) -> None:
        """Undo every mutation the warmup forward made (dummy row + sink page only).

        Warmup never writes the host tier (flushes happen only in eager tail rotation, which
        capture skips), so pinned host memory is deliberately not snapshotted.
        """
        snap = self._warmup_snapshot
        if snap is None:
            return
        self.wait_all()
        if self.use_cuda:
            torch.cuda.current_stream(self.device).wait_stream(self.bg_stream)
        pool = self.pool
        hs = pool._hs(pool.dummy_row)
        d = pool.dummy_row
        for l in range(pool.layer_num):
            pool.k_buffer[l][0].copy_(snap["k_page0"][l])
            pool.v_buffer[l][0].copy_(snap["v_page0"][l])
        if pool.k_min is not None and snap["k_min"] is not None:
            pool.k_min[:, hs] = snap["k_min"]
            pool.k_max[:, hs] = snap["k_max"]
        if pool.k_min_scale is not None and snap["k_min_scale"] is not None:
            pool.k_min_scale[:, hs] = snap["k_min_scale"]
            pool.k_max_scale[:, hs] = snap["k_max_scale"]
        if pool._tail_k_min is not None and snap["tail_k_min"] is not None:
            pool._tail_k_min[:, hs] = snap["tail_k_min"]
            pool._tail_k_max[:, hs] = snap["tail_k_max"]
        if pool.sphere_packed is not None and snap["sphere_packed"] is not None:
            assert pool.sphere_scale is not None and pool.sphere_radii is not None
            pool.sphere_packed[:, d] = snap["sphere_packed"]
            pool.sphere_scale[:, d] = snap["sphere_scale"]
            pool.sphere_radii[:, d] = snap["sphere_radii"]
        pool.gpu_to_cpu[:, hs] = snap["g2c"]
        pool.cpu_to_gpu[:, hs] = snap["c2g"]
        pool.last_selected_step[:, hs] = snap["lrs"]
        self.spec_k[:, d] = snap["spec_k"]
        self.spec_v[:, d] = snap["spec_v"]
        self.spec_q[:, d] = snap["spec_q"]
        self.spec_layer_len[:, d] = snap["spec_layer_len"]
        self._spec_has_q[:, d] = snap["spec_has_q"]
        self.step = snap["step"]
        self.step_buf.copy_(snap["step_buf"])
        pool.seq_lens[d] = snap["seq_len"]
        if pool.lazy_host_slabs and pool.host_chunk_ptrs is not None:
            pool.release_host_chunks(d)
            if snap["host_chunk_ptrs_dummy"] is not None:
                pool.host_chunk_ptrs[:, d, :].copy_(snap["host_chunk_ptrs_dummy"])
        self.spec_len[d] = 0
        for l in range(pool.layer_num):
            self._host_spec_layer_len[l][d] = 0
            self._host_spec_has_q[l][d] = False
        self._host_spec_dirty_rows.discard(d)
        self._in_capture_prepare = False
        # Preserve _warmup_snapshot across SGLang's two consecutive warmup hooks; cleared on first live forward.
