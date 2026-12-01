"""vLLM V1 `AttentionBackend` + `AttentionMetadataBuilder` + `AttentionImpl` + `OasisVllmCoordinator`.

Provides true O(1)-VRAM sparse decode + async lookahead prefetch + `SphereIndex` INT4 +
`WHT-INT4` / `INT8` lazy pinned host slabs + `OasisPrefixCache` (`OKVP1`) for vLLM V1 by
adapting `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`, and `OasisKVCoordinator`
with ZERO duplicated CUDA kernels.

Inherits real upstream `vllm.v1.attention.backend.{AttentionBackend, AttentionMetadata,
AttentionMetadataBuilder, AttentionImpl, CommonAttentionMetadata, AttentionCGSupport}`
when `vllm` is installed, and falls back to faithful shims when running standalone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from pathlib import Path
import re
from typing import Any, ClassVar, Generic, Sequence, TypeVar

import torch
import torch.nn.functional as F

from integrations.sglang.oasiskv_backend import (
    FLASHINFER_AVAILABLE,
    _FlashInferDecodeWrapper,
    _flashinfer_single_prefill,
    _merge_attn_states_with_lse,
    _tile_attn_with_lse,
)
from integrations.sglang.oasiskv_coordinator import OasisKVCoordinator
from integrations.sglang.oasiskv_memory_pool import (
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)
from oasiskv.prefix_cache import OasisPrefixCache, PrefixCacheStats
from oasiskv.sphere_index_cuda import SUPPORTED_HEAD_DIMS

from .oasiskv_config import OasisVllmConfig

logger = logging.getLogger(__name__)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h|decoder_layers)\.(\d+)(?:\.|$)")

try:  # pragma: no cover - inherit real vLLM V1 attention base classes when vllm is installed
    from vllm.v1.attention.backend import (
        AttentionBackend as _AttentionBackendBase,
        AttentionCGSupport as AttentionCGSupport,
        AttentionImpl as _AttentionImplBase,
        AttentionMetadata as _AttentionMetadataBase,
        AttentionMetadataBuilder as _AttentionMetadataBuilderBase,
        AttentionType as AttentionType,
        CommonAttentionMetadata as CommonAttentionMetadata,
    )

    VLLM_ATTN_AVAILABLE = True
except ImportError:  # standalone mode (no vllm installed)
    VLLM_ATTN_AVAILABLE = False

    class AttentionType(str, Enum):  # type: ignore[no-redef]
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"
        ENCODER_DECODER = "encoder_decoder"

    class AttentionCGSupport(Enum):  # type: ignore[no-redef]
        ALWAYS = 3
        UNIFORM_BATCH = 2
        UNIFORM_SINGLE_TOKEN_DECODE = 1
        NEVER = 0

    class _AttentionMetadataBase:  # type: ignore[no-redef]
        pass

    @dataclass
    class CommonAttentionMetadata:  # type: ignore[no-redef]
        query_start_loc: torch.Tensor
        query_start_loc_cpu: torch.Tensor
        seq_lens: torch.Tensor
        num_reqs: int
        num_actual_tokens: int
        max_query_len: int
        max_seq_len: int
        block_table_tensor: torch.Tensor
        slot_mapping: torch.Tensor
        causal: bool | torch.Tensor = True
        is_prefilling: torch.Tensor | None = None
        seq_lens_cpu_upper_bound: torch.Tensor | None = None
        req_idx: Any = None
        req_ids: list[str] | None = None
        num_reqs_padded: int | None = None

        def batch_size(self) -> int:
            return int(self.seq_lens.shape[0])

    _M = TypeVar("_M")

    class _AttentionBackendBase:  # type: ignore[no-redef]
        supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16, torch.float32]
        supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16", "bfloat16", "float32"]
        forward_includes_kv_cache_update: bool = True

    class _AttentionMetadataBuilderBase(Generic[_M]):  # type: ignore[no-redef]
        _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER
        reorder_batch_threshold: int | None = None
        supports_update_block_table: bool = False

        def __init__(
            self,
            kv_cache_spec: Any,
            layer_names: list[str],
            vllm_config: Any,
            device: torch.device,
        ) -> None:
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

        @classmethod
        def get_cudagraph_support(cls, vllm_config: Any, kv_cache_spec: Any) -> AttentionCGSupport:
            return cls._cudagraph_support

        def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> _M:
            return self.build(common_prefix_len=0, common_attn_metadata=common_attn_metadata)  # type: ignore[attr-defined]

    class _AttentionImplBase(Generic[_M]):  # type: ignore[no-redef]
        is_sparse: ClassVar[bool] = False
        supports_dense_mha_prefill: bool = True
        supports_pcp: bool = False
        supports_dcp: bool = False


# Process-local active coordinator pointer used when vLLM instantiates AttentionMetadataBuilder
# and AttentionImpl without passing a custom coordinator object directly.
_ACTIVE_COORDINATOR: "OasisVllmCoordinator | None" = None


def set_active_vllm_coordinator(coordinator: "OasisVllmCoordinator | None") -> None:
    global _ACTIVE_COORDINATOR
    _ACTIVE_COORDINATOR = coordinator


def get_active_vllm_coordinator() -> "OasisVllmCoordinator | None":
    return _ACTIVE_COORDINATOR


def _extract_layer_index_from_name(layer_name: str) -> int:
    """Parse transformer layer index from a vLLM `layer.layer_name` (H5)."""
    try:  # pragma: no cover - prefer upstream vLLM helper when installed
        from vllm.model_executor.models.utils import extract_layer_index

        return int(extract_layer_index(layer_name))
    except (ImportError, ValueError, AssertionError):
        pass

    m = _LAYER_IDX_RE.search(layer_name)
    if m is not None:
        return int(m.group(1))
    raise ValueError(
        f"Cannot parse layer index from layer_name={layer_name!r}; "
        "expected a standard pattern like 'model.layers.<idx>.self_attn.attn'"
    )


@dataclass
class RequestRegistration:
    """Result of `OasisVllmCoordinator.register_request()`."""

    req_id: str
    row: int
    matched_prefix_tokens: int = 0


@dataclass
class KVBlockTableRemap:
    """Mapping from vLLM's logical block table to OasisKV's capped `W`-page GPU working set."""

    rows: torch.Tensor                  # (bs,) int64 OasisKV row indices
    resident_block_table: torch.Tensor  # (bs, W) int64 shared GPU physical pages
    slot_valid: torch.Tensor            # (bs, W) bool
    last_page_len: torch.Tensor         # (bs,) int64 valid tokens in the tail slot
    token_mask: torch.Tensor            # (bs, W * B) bool valid token mask
    logical_block_table: torch.Tensor | None = None


@dataclass
class OasisVllmAttentionMetadata(_AttentionMetadataBase):
    """Per-step attention metadata consumed by `OasisVllmAttentionImpl.forward()`."""

    num_actual_tokens: int
    num_reqs: int
    is_decode: bool
    is_mixed: bool = False
    in_capture: bool = False

    # Decode segment metadata (capped W-page GPU working set)
    decode_num_reqs: int = 0
    decode_rows: torch.Tensor | None = None           # (bs_dec,) int64
    resident_block_table: torch.Tensor | None = None  # (bs_dec, W) int64
    slot_valid: torch.Tensor | None = None            # (bs_dec, W) bool
    last_page_len: torch.Tensor | None = None         # (bs_dec,) int64
    token_mask: torch.Tensor | None = None            # (bs_dec, W * B) bool

    # Prefill / chunked-prefill segment metadata
    prefill_token_offset: int = 0
    prefill_rows: list[int] = field(default_factory=list)
    prefill_prefix_lens: list[int] = field(default_factory=list)
    prefill_query_lens: list[int] = field(default_factory=list)
    prefill_out_cache_loc: torch.Tensor | None = None  # (num_prefill_tokens,) int64 logical slots

    # Optional passthrough of vLLM's logical block table for observability/debugging
    logical_block_table: torch.Tensor | None = None


class OasisVllmCoordinator:
    """vLLM V1 coordinator wrapping `OasisMHATokenToKVPool`, `OasisTokenToKVPoolAllocator`,
    and `OasisKVCoordinator` for true O(1)-VRAM sparse decode + `OKVP1` prefix/session caching.

    Bridges vLLM's string `request_id` and unbounded logical `KVBlockTable` to OasisKV's
    dense request rows `[0, max_num_seqs)` and capped `W`-page GPU working set.
    """

    def __init__(
        self,
        *,
        oasis_vllm_cfg: OasisVllmConfig,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        num_gpu_pages: int,
        max_num_seqs: int = 16,
        kv_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        prefix_cache: OasisPrefixCache | None = None,
        model_id: str = "",
    ) -> None:
        self.vllm_oasis_cfg = oasis_vllm_cfg
        self.device = torch.device(device)
        self.max_num_seqs = int(max_num_seqs)
        self.model_id = str(oasis_vllm_cfg.prefix_cache_model_id or model_id)

        self.cfg = oasis_vllm_cfg.to_oasis_config(
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            batch_size=self.max_num_seqs,
        )
        self.pool = OasisMHATokenToKVPool(
            self.cfg,
            num_pages=int(num_gpu_pages),
            device=self.device,
            lazy_host_slabs=oasis_vllm_cfg.lazy_host_slabs,
            host_chunk_blocks=oasis_vllm_cfg.host_chunk_blocks,
            host_ram_gb=oasis_vllm_cfg.host_ram_gb,
            max_host_slabs=oasis_vllm_cfg.max_host_slabs,
        )
        self.allocator = OasisTokenToKVPoolAllocator(self.pool.logical_size, self.pool)
        self.req_to_token = torch.zeros(
            (self.pool.num_rows, self.cfg.max_seq_len),
            dtype=torch.int64,
            device=self.device,
        )

        if prefix_cache is not None:
            pc = prefix_cache
        else:
            pc_cfg = oasis_vllm_cfg.to_prefix_cache_config()
            pc = OasisPrefixCache(pc_cfg) if pc_cfg is not None else None

        self.core = OasisKVCoordinator(
            self.pool,
            self.allocator,
            self.req_to_token,
            max_bs=self.max_num_seqs,
            prefix_cache=pc,
            prefix_cache_min_blocks=oasis_vllm_cfg.prefix_cache_min_blocks,
            prefix_cache_model_id=self.model_id,
        )

        # Persistent graph-stable decode metadata buffers (M8: zero per-step GPU allocation).
        W, B = self.cfg.resident_blocks, self.cfg.block_size
        self._dec_page_ids = torch.zeros((self.max_num_seqs, W), dtype=torch.int64, device=self.device)
        self._dec_slot_valid = torch.zeros((self.max_num_seqs, W), dtype=torch.bool, device=self.device)
        self._dec_last_len = torch.zeros((self.max_num_seqs,), dtype=torch.int64, device=self.device)
        self._dec_token_mask = torch.zeros((self.max_num_seqs, W * B), dtype=torch.bool, device=self.device)

        # Request ID <-> dense OasisKV row mapping.
        self._free_rows: list[int] = list(range(self.max_num_seqs - 1, -1, -1))
        self.req_id_to_row: dict[str, int] = {}
        self.row_to_req_id: dict[int, str] = {}
        self._req_alloc_len: dict[str, int] = {}
        self._req_admitted: dict[str, bool] = {}

        # Optional FlashInfer HND decode wrapper for CUDA fast path.
        self._use_flashinfer = (
            FLASHINFER_AVAILABLE
            and self.device.type == "cuda"
            and self.pool.head_dim in (64, 128, 256)
            and self.pool.dtype in (torch.float16, torch.bfloat16)
        )
        self._fi_workspace: torch.Tensor | None = None
        self._fi_eager_wrapper: Any = None
        self._fi_graph_wrappers: dict[int, Any] = {}
        self._active_fi_wrapper: Any = None
        self._fi_sm_scale = float(self.pool.head_dim) ** -0.5
        if self._use_flashinfer and _FlashInferDecodeWrapper is not None:
            self._fi_workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
            use_tc = (self.cfg.num_q_heads // max(1, self.pool.head_num)) >= 4
            self._fi_eager_wrapper = _FlashInferDecodeWrapper(
                self._fi_workspace,
                kv_layout="HND",
                use_cuda_graph=False,
                use_tensor_cores=use_tc,
            )

        # Architecture 2A streaming prefill shared 2-slot ping-pong tile buffer (O(1) GPU VRAM).
        self._prefill_tile_tokens = max(1, min(self.cfg.prefill_tile_tokens, self.cfg.max_seq_len))
        self._stream_tile_k: torch.Tensor | None = None
        self._stream_tile_v: torch.Tensor | None = None
        if self.cfg.streaming_prefill:
            self._stream_tile_k = torch.empty(
                (2, self._prefill_tile_tokens, self.pool.head_num, self.pool.head_dim),
                dtype=self.pool.dtype,
                device=self.device,
            )
            self._stream_tile_v = torch.empty(
                (2, self._prefill_tile_tokens, self.pool.head_num, self.pool.head_dim),
                dtype=self.pool.dtype,
                device=self.device,
            )

    @property
    def prefix_cache(self) -> OasisPrefixCache | None:
        return self.core.prefix_cache

    def cache_stats(self) -> PrefixCacheStats | None:
        return self.core.prefix_cache.stats() if self.core.prefix_cache is not None else None

    def get_row(self, req_id: str) -> int:
        if req_id not in self.req_id_to_row:
            raise KeyError(f"Unknown vLLM request_id {req_id!r}; call register_request() first")
        return self.req_id_to_row[req_id]

    def active_requests(self) -> list[str]:
        return list(self.req_id_to_row.keys())

    # ------------------------------------------------------------------ Request lifecycle
    @torch.no_grad()
    def register_request(
        self,
        req_id: str,
        *,
        token_ids: Sequence[int] | None = None,
        try_prefix_cache: bool = True,
        leave_last_token: bool = True,
    ) -> RequestRegistration:
        """Bind a new vLLM `req_id` to an OasisKV row and optionally restore its cached prefix."""
        if req_id in self.req_id_to_row:
            raise ValueError(f"Request {req_id!r} is already registered on row {self.req_id_to_row[req_id]}")
        if not self._free_rows:
            raise RuntimeError(f"OasisVllmCoordinator exhausted max_num_seqs={self.max_num_seqs}")
        row = self._free_rows.pop()
        matched = 0
        try:
            if try_prefix_cache and token_ids is not None and self.core.prefix_cache is not None:
                matched, _locs = self.core.try_restore_prefix(
                    token_ids, row, leave_last_token=leave_last_token
                )
        except Exception:
            self._free_rows.append(row)
            raise
        self.req_id_to_row[req_id] = row
        self.row_to_req_id[row] = req_id
        self._req_alloc_len[req_id] = matched
        self._req_admitted[req_id] = False
        return RequestRegistration(req_id=req_id, row=row, matched_prefix_tokens=matched)

    @torch.no_grad()
    def allocate_prefill_chunk(
        self,
        req_id: str,
        prefix_len: int,
        extend_len: int,
    ) -> torch.Tensor:
        """Allocate logical (+ staging) slots for `[prefix_len, prefix_len + extend_len)`."""
        if extend_len <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        row = self.get_row(req_id)
        p = int(prefix_len)
        s = p + int(extend_len)
        if s > self.cfg.max_seq_len:
            raise ValueError(f"Request {req_id!r} length {s} exceeds max_seq_len={self.cfg.max_seq_len}")
        last_loc_val = int(self.req_to_token[row, p - 1].item()) if p > 0 else 0
        pre_cpu = torch.tensor([p], dtype=torch.int64)
        seq_cpu = torch.tensor([s], dtype=torch.int64)
        last_t = torch.tensor([last_loc_val], dtype=torch.int64, device=self.device)
        locs = self.allocator.alloc_extend(
            pre_cpu.to(self.device),
            pre_cpu,
            seq_cpu.to(self.device),
            seq_cpu,
            last_t,
            int(extend_len),
        )
        if locs is None:
            raise MemoryError(
                f"OasisVllmCoordinator out of KV capacity allocating chunk [{p}, {s}) for {req_id!r}"
            )
        self.req_to_token[row, p:s].copy_(locs)
        self._req_alloc_len[req_id] = max(self._req_alloc_len.get(req_id, 0), s)
        return locs

    @torch.no_grad()
    def prepare_prefill_batch(
        self,
        req_ids: Sequence[str],
        prefix_lens: Sequence[int],
        query_lens: Sequence[int],
        *,
        logical_block_table: torch.Tensor | None = None,
    ) -> OasisVllmAttentionMetadata:
        """Allocate chunk staging slots and build `OasisVllmAttentionMetadata` for prefill/extend."""
        if not (len(req_ids) == len(prefix_lens) == len(query_lens)):
            raise ValueError("req_ids, prefix_lens, and query_lens must have identical length")
        rows: list[int] = []
        loc_parts: list[torch.Tensor] = []
        p_list = [int(p) for p in prefix_lens]
        e_list = [int(e) for e in query_lens]
        for rid, p, e in zip(req_ids, p_list, e_list):
            row = self.get_row(rid)
            rows.append(row)
            cur_alloc = self._req_alloc_len.get(rid, 0)
            if p + e > cur_alloc:
                if cur_alloc > p:
                    new_locs = self.allocate_prefill_chunk(rid, cur_alloc, (p + e) - cur_alloc)
                    loc_parts.append(torch.cat([self.req_to_token[row, p:cur_alloc], new_locs], dim=0))
                else:
                    loc_parts.append(self.allocate_prefill_chunk(rid, p, e))
            else:
                loc_parts.append(self.req_to_token[row, p : p + e])
        out_locs = torch.cat(loc_parts, dim=0) if loc_parts else torch.empty((0,), dtype=torch.int64, device=self.device)
        return OasisVllmAttentionMetadata(
            num_actual_tokens=sum(e_list),
            num_reqs=len(rows),
            is_decode=False,
            is_mixed=False,
            in_capture=False,
            prefill_token_offset=0,
            prefill_rows=rows,
            prefill_prefix_lens=p_list,
            prefill_query_lens=e_list,
            prefill_out_cache_loc=out_locs,
            logical_block_table=logical_block_table,
        )

    @torch.no_grad()
    def finalize_prefill(
        self,
        req_id: str,
        total_seq_len: int,
        *,
        token_ids: Sequence[int] | None = None,
        cache_prefix: bool = True,
        persist_nvme: bool = False,
    ) -> int:
        """Admit a prefilled request into host slabs + capped `W` GPU pages and free surplus staging pages.

        Returns the number of surplus staging GPU pages reclaimed.
        """
        row = self.get_row(req_id)
        S = int(total_seq_len)
        surplus = self.core._admit_row_from_staging(row, S)
        reclaimed = len(surplus)
        if surplus:
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            self.allocator.free_phys_pages_list(surplus)
        self._req_admitted[req_id] = True
        self._req_alloc_len[req_id] = max(self._req_alloc_len.get(req_id, 0), S)
        if cache_prefix and token_ids is not None and self.core.prefix_cache is not None:
            try:
                self.core.cache_request_prefix(
                    row,
                    token_ids,
                    persist_nvme=persist_nvme,
                    seq_len_override=S,
                )
            except MemoryError:
                pass
        return reclaimed

    @torch.no_grad()
    def remap_block_table(
        self,
        req_ids: Sequence[str],
        seq_lens: Sequence[int] | None = None,
        *,
        logical_block_table: torch.Tensor | None = None,
    ) -> KVBlockTableRemap:
        """Remap vLLM logical `KVBlockTable` rows to OasisKV's capped `W`-page GPU working set."""
        rows_list = [self.get_row(rid) for rid in req_ids]
        rows_t = torch.tensor(rows_list, dtype=torch.int64, device=self.device)
        if seq_lens is None:
            lens_list = [int(self.pool.seq_lens[r]) for r in rows_list]
        else:
            lens_list = [int(s) for s in seq_lens]
        kv_lens_t = torch.tensor(lens_list, dtype=torch.int64, device=self.device)
        page_ids, slot_valid, last_len = self.pool.page_table_for(rows_t, kv_lens_t)
        mask = self.pool.token_mask(slot_valid, last_len)
        return KVBlockTableRemap(
            rows=rows_t,
            resident_block_table=page_ids,
            slot_valid=slot_valid,
            last_page_len=last_len,
            token_mask=mask,
            logical_block_table=logical_block_table,
        )

    @torch.no_grad()
    def prepare_decode(
        self,
        req_ids: Sequence[str],
        seq_lens: Sequence[int],
        *,
        padded_bs: int | None = None,
        in_capture: bool = False,
        logical_block_table: torch.Tensor | None = None,
    ) -> OasisVllmAttentionMetadata:
        """Prepare one decode step (logical slot alloc, tail rotation, static buffers, `W`-page remap).

        `seq_lens[i]` includes the token being decoded on this step (vLLM V1 convention:
        token position is `seq_lens[i] - 1`). Uses persistent static metadata buffers so
        addresses stay stable for CUDA Graph capture/replay (M8).
        """
        rows_list = [self.get_row(rid) for rid in req_ids]
        lens_list = [int(s) for s in seq_lens]

        if not in_capture and rows_list:
            need_alloc_idx: list[int] = []
            for idx, (rid, row, s) in enumerate(zip(req_ids, rows_list, lens_list)):
                if not self._req_admitted.get(rid, False) and self.pool.seq_lens[row] < s - 1:
                    self.finalize_prefill(rid, s - 1, cache_prefix=False)
                if s > self._req_alloc_len.get(rid, 0):
                    need_alloc_idx.append(idx)
            if need_alloc_idx:
                alloc_lens = [lens_list[i] for i in need_alloc_idx]
                last_locs = [
                    int(self.req_to_token[rows_list[i], lens_list[i] - 2].item())
                    if lens_list[i] >= 2
                    else 0
                    for i in need_alloc_idx
                ]
                seq_cpu = torch.tensor(alloc_lens, dtype=torch.int64)
                last_t = torch.tensor(last_locs, dtype=torch.int64, device=self.device)
                new_locs = self.allocator.alloc_decode(seq_cpu.to(self.device), seq_cpu, last_t)
                if new_locs is None:
                    raise MemoryError("OasisVllmCoordinator out of logical/host-slab capacity during decode")
                for j, i in enumerate(need_alloc_idx):
                    r = rows_list[i]
                    pos = lens_list[i] - 1
                    self.req_to_token[r, pos] = new_locs[j]
                    self._req_alloc_len[req_ids[i]] = lens_list[i]

        bs = self.core.prepare_decode(
            rows_list,
            lens_list,
            padded_bs=padded_bs,
            in_capture=in_capture,
        )
        kv_lens = torch.where(self.core.active, self.core.positions + 1, torch.zeros_like(self.core.positions))
        page_ids, slot_valid, last_len = self.pool.page_table_for(self.core.rows, kv_lens)
        slot_valid = slot_valid & self.core.active.unsqueeze(1)
        token_mask = self.pool.token_mask(slot_valid, last_len)

        # Copy into persistent graph-stable decode buffers (M8).
        self._dec_page_ids[:bs].copy_(page_ids)
        self._dec_slot_valid[:bs].copy_(slot_valid)
        self._dec_last_len[:bs].copy_(last_len)
        self._dec_token_mask[:bs].copy_(token_mask)

        self._plan_flashinfer_decode(rows_list, padded_bs=bs, in_capture=in_capture)

        return OasisVllmAttentionMetadata(
            num_actual_tokens=bs,
            num_reqs=bs,
            is_decode=True,
            is_mixed=False,
            in_capture=in_capture,
            decode_num_reqs=bs,
            decode_rows=self.core.rows,
            resident_block_table=self._dec_page_ids[:bs],
            slot_valid=self._dec_slot_valid[:bs],
            last_page_len=self._dec_last_len[:bs],
            token_mask=self._dec_token_mask[:bs],
            logical_block_table=logical_block_table,
        )

    def _plan_flashinfer_decode(self, rows: Sequence[int], *, padded_bs: int, in_capture: bool) -> None:
        if not self._use_flashinfer or _FlashInferDecodeWrapper is None:
            self._active_fi_wrapper = None
            return
        pool, cfg = self.pool, self.cfg
        W, B, H, Hq, D = cfg.resident_blocks, pool.page_size, pool.head_num, cfg.num_q_heads, pool.head_dim
        real_bs = len(rows)
        indptr = torch.zeros((padded_bs + 1,), dtype=torch.int32)
        indices_list: list[int] = []
        last_len = torch.ones((padded_bs,), dtype=torch.int32)
        off = 0
        for i in range(padded_bs):
            if not in_capture and i < real_bs:
                r = int(rows[i])
                pages = pool.occupied_pages_host(r)
                if pages:
                    s = pool.seq_lens[r]
                    rem = s % B
                    indices_list.extend(pages)
                    last_len[i] = B if rem == 0 else rem
                    off += len(pages)
                else:
                    indices_list.append(0)
                    last_len[i] = 1
                    off += 1
            elif in_capture:
                indices_list.extend([0] * W)
                last_len[i] = 1
                off += W
            else:
                indices_list.append(0)
                last_len[i] = 1
                off += 1
            indptr[i + 1] = off
        indices = torch.tensor(indices_list, dtype=torch.int32)
        if in_capture:
            wrapper = self._fi_graph_wrappers.get(padded_bs)
            if wrapper is None:
                use_tc = (Hq // max(1, H)) >= 4
                wrapper = _FlashInferDecodeWrapper(
                    self._fi_workspace,
                    kv_layout="HND",
                    use_cuda_graph=True,
                    use_tensor_cores=use_tc,
                    paged_kv_indptr_buffer=torch.empty((padded_bs + 1,), dtype=torch.int32, device=self.device),
                    paged_kv_indices_buffer=torch.empty((padded_bs * W,), dtype=torch.int32, device=self.device),
                    paged_kv_last_page_len_buffer=torch.empty((padded_bs,), dtype=torch.int32, device=self.device),
                )
                self._fi_graph_wrappers[padded_bs] = wrapper
        elif padded_bs in self._fi_graph_wrappers:
            wrapper = self._fi_graph_wrappers[padded_bs]
        else:
            wrapper = self._fi_eager_wrapper
        wrapper.plan(
            indptr,
            indices,
            last_len,
            num_qo_heads=Hq,
            num_kv_heads=H,
            head_dim=D,
            page_size=B,
            pos_encoding_mode="NONE",
            sm_scale=self._fi_sm_scale,
            q_data_type=pool.dtype,
            kv_data_type=pool.dtype,
        )
        self._active_fi_wrapper = wrapper

    @torch.no_grad()
    def finish_request(
        self,
        req_id: str,
        *,
        token_ids: Sequence[int] | None = None,
        cache_prefix: bool = True,
    ) -> None:
        """Free 100% of GPU pages, logical pages, and lazy host slabs for `req_id`."""
        row = self.req_id_to_row.pop(req_id, None)
        if row is None:
            return
        self.row_to_req_id.pop(row, None)
        alloc_len = self._req_alloc_len.pop(req_id, 0)
        self._req_admitted.pop(req_id, None)

        self.core.wait_all()
        self.core.wait_staging([row])
        self.core.wait_stream_events_for_row(row)

        if (
            cache_prefix
            and token_ids is not None
            and self.core.prefix_cache is not None
            and self.core.cache_mode != "off"
            and self.pool.seq_lens[row] >= self.core.prefix_cache_min_blocks * self.cfg.block_size
        ):
            try:
                self.core.cache_request_prefix(row, token_ids)
            except MemoryError:
                pass

        self.pool.release_host_chunks(row)
        self.pool.reclaim_recycled_slabs(force_all=True)
        bound_pages = self.pool.unbind_request(row)
        if bound_pages:
            self.allocator.free_phys_pages_list(bound_pages)
        if alloc_len > 0:
            locs = self.req_to_token[row, :alloc_len].to(torch.int64)
            self.allocator.free(locs)
            self.req_to_token[row, :alloc_len].zero_()
        self.core._restored_prefix_len.pop(row, None)
        self.core._restored_locs_by_row.pop(row, None)
        self.core._has_prefill_q[row] = False
        self._free_rows.append(row)

    @torch.no_grad()
    def spill_session(
        self,
        session_id: str,
        req_id: str,
        *,
        recurrent_state: bytes | None = None,
    ) -> Path | None:
        """Spill full-precision session to `OasisPrefixCache` (NVMe/RAM) and free 100% of GPU pages & host slabs."""
        row = self.get_row(req_id)
        alloc_len = self._req_alloc_len.get(req_id, int(self.pool.seq_lens[row]))
        dst = self.core.spill_session(
            session_id,
            row,
            recurrent_state=recurrent_state,
            free_logical_locs=False,
        )
        if alloc_len > 0:
            locs = self.req_to_token[row, :alloc_len].to(torch.int64)
            self.allocator.free(locs)
            self.req_to_token[row, :alloc_len].zero_()
        self.req_id_to_row.pop(req_id, None)
        self.row_to_req_id.pop(row, None)
        self._req_alloc_len.pop(req_id, None)
        self._req_admitted.pop(req_id, None)
        self._free_rows.append(row)
        return dst

    @torch.no_grad()
    def restore_session(
        self,
        session_id: str,
        req_id: str,
        *,
        delete_after_restore: bool = True,
    ) -> tuple[int, bytes | None] | None:
        """Restore a spilled session into a fresh row; returns `(seq_len, recurrent_state)` or `None`."""
        if req_id in self.req_id_to_row:
            raise ValueError(f"Request {req_id!r} is already registered on row {self.req_id_to_row[req_id]}")
        if not self._free_rows:
            raise RuntimeError(f"OasisVllmCoordinator exhausted max_num_seqs={self.max_num_seqs}")
        row = self._free_rows.pop()
        try:
            res = self.core.restore_session(session_id, row, delete_after_restore=delete_after_restore)
        except Exception:
            self._free_rows.append(row)
            raise
        if res is None:
            self._free_rows.append(row)
            return None
        restored_len, _locs, rec_state = res
        self.req_id_to_row[req_id] = row
        self.row_to_req_id[row] = req_id
        self._req_alloc_len[req_id] = restored_len
        self._req_admitted[req_id] = True
        return restored_len, rec_state

    def on_after_cuda_graph_warmup(self) -> None:
        self.core.restore_after_warmup()


class OasisVllmAttentionMetadataBuilder(_AttentionMetadataBuilderBase[OasisVllmAttentionMetadata]):
    """vLLM V1 `AttentionMetadataBuilder` mapping `CommonAttentionMetadata` -> `OasisVllmAttentionMetadata`."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    reorder_batch_threshold: int | None = 1
    supports_update_block_table: bool = False

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: list[str],
        vllm_config: Any,
        device: torch.device,
        *,
        coordinator: OasisVllmCoordinator | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._coordinator = coordinator

    @property
    def coordinator(self) -> OasisVllmCoordinator:
        coord = self._coordinator if self._coordinator is not None else get_active_vllm_coordinator()
        if coord is None:
            raise RuntimeError(
                "OasisVllmAttentionMetadataBuilder requires an OasisVllmCoordinator "
                "(pass coordinator= or call set_active_vllm_coordinator())."
            )
        return coord

    def _resolve_req_ids(self, common_attn_metadata: CommonAttentionMetadata) -> list[str]:
        """Resolve real request IDs from `common_attn_metadata`; never fabricate fake IDs (M6)."""
        n = int(common_attn_metadata.num_reqs)
        if n == 0:
            return []
        req_ids = getattr(common_attn_metadata, "req_ids", None)
        if req_ids is not None:
            if len(req_ids) < n:
                raise ValueError(
                    f"common_attn_metadata.req_ids length ({len(req_ids)}) < num_reqs ({n})"
                )
            return [str(r) for r in req_ids[:n]]
        req_idx = getattr(common_attn_metadata, "req_idx", None)
        if req_idx is not None:
            coord = self.coordinator
            out: list[str] = []
            for idx in list(req_idx)[:n]:
                idx_i = int(idx)
                rid = coord.row_to_req_id.get(idx_i)
                if rid is None:
                    raise ValueError(
                        f"common_attn_metadata.req_idx contains unregistered row {idx_i}; "
                        "pass real request IDs via common_attn_metadata.req_ids or register_request() first."
                    )
                out.append(rid)
            return out
        raise ValueError(
            "OasisVllmAttentionMetadataBuilder requires real request IDs via "
            "common_attn_metadata.req_ids (or registered common_attn_metadata.req_idx); "
            "wire req_ids from GPUModelRunner instead of relying on positional batch indices."
        )

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> OasisVllmAttentionMetadata:
        num_padded = getattr(common_attn_metadata, "num_reqs_padded", None)
        bs = int(num_padded) if num_padded is not None else int(common_attn_metadata.num_reqs)
        return self.coordinator.prepare_decode(
            req_ids=[],
            seq_lens=[],
            padded_bs=bs,
            in_capture=True,
            logical_block_table=common_attn_metadata.block_table_tensor,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> OasisVllmAttentionMetadata:
        del common_prefix_len, fast_build
        coord = self.coordinator
        q_starts = [int(x) for x in common_attn_metadata.query_start_loc_cpu.tolist()]
        num_reqs = int(common_attn_metadata.num_reqs)
        num_padded_attr = getattr(common_attn_metadata, "num_reqs_padded", None)
        padded_bs = int(num_padded_attr) if num_padded_attr is not None else num_reqs
        seq_lens = [int(x) for x in common_attn_metadata.seq_lens.cpu().tolist()[:num_reqs]]
        q_lens = [q_starts[i + 1] - q_starts[i] for i in range(num_reqs)]
        req_ids = self._resolve_req_ids(common_attn_metadata)

        for rid in req_ids:
            if rid not in coord.req_id_to_row:
                coord.register_request(rid, try_prefix_cache=False)

        is_pref_t = getattr(common_attn_metadata, "is_prefilling", None)
        is_pref_flags = (
            [bool(x) for x in is_pref_t.cpu().tolist()[:num_reqs]]
            if is_pref_t is not None
            else [
                (ql > 1) or (not coord._req_admitted.get(rid, False) and sl == ql)
                for rid, ql, sl in zip(req_ids, q_lens, seq_lens)
            ]
        )

        # Pure decode batch (respects graph-padded batch size num_reqs_padded: M8).
        if num_reqs > 0 and not any(is_pref_flags) and all(ql == 1 for ql in q_lens):
            return coord.prepare_decode(
                req_ids,
                seq_lens,
                padded_bs=max(num_reqs, padded_bs),
                in_capture=False,
                logical_block_table=common_attn_metadata.block_table_tensor,
            )

        # Pure prefill / chunked-prefill batch.
        if not any(not pf for pf in is_pref_flags):
            prefix_lens = [sl - ql for sl, ql in zip(seq_lens, q_lens)]
            return coord.prepare_prefill_batch(
                req_ids,
                prefix_lens,
                q_lens,
                logical_block_table=common_attn_metadata.block_table_tensor,
            )

        # Mixed batch (vLLM V1 reorder_batch places decode requests [0:n_dec) ahead of prefill [n_dec:]).
        n_dec = 0
        while n_dec < num_reqs and (not is_pref_flags[n_dec]) and q_lens[n_dec] == 1:
            n_dec += 1
        dec_meta = coord.prepare_decode(
            req_ids[:n_dec],
            seq_lens[:n_dec],
            padded_bs=n_dec,
            in_capture=False,
            logical_block_table=common_attn_metadata.block_table_tensor[:n_dec],
        )
        pref_ids = req_ids[n_dec:]
        pref_q = q_lens[n_dec:]
        pref_p = [sl - ql for sl, ql in zip(seq_lens[n_dec:], pref_q)]
        pref_meta = coord.prepare_prefill_batch(
            pref_ids,
            pref_p,
            pref_q,
            logical_block_table=common_attn_metadata.block_table_tensor[n_dec:],
        )
        return OasisVllmAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            is_decode=False,
            is_mixed=True,
            in_capture=False,
            decode_num_reqs=dec_meta.decode_num_reqs,
            decode_rows=dec_meta.decode_rows,
            resident_block_table=dec_meta.resident_block_table,
            slot_valid=dec_meta.slot_valid,
            last_page_len=dec_meta.last_page_len,
            token_mask=dec_meta.token_mask,
            prefill_token_offset=n_dec,
            prefill_rows=pref_meta.prefill_rows,
            prefill_prefix_lens=pref_meta.prefill_prefix_lens,
            prefill_query_lens=pref_meta.prefill_query_lens,
            prefill_out_cache_loc=pref_meta.prefill_out_cache_loc,
            logical_block_table=common_attn_metadata.block_table_tensor,
        )


class OasisVllmAttentionImpl(_AttentionImplBase[OasisVllmAttentionMetadata]):
    """vLLM V1 `AttentionImpl` executing OasisKV sparse decode + prefill + lookahead prefetch."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        *,
        coordinator: OasisVllmCoordinator | None = None,
        layer_idx: int | None = None,
    ) -> None:
        if alibi_slopes is not None:
            raise NotImplementedError("OasisVllmAttentionImpl does not support ALiBi slopes")
        if sliding_window is not None:
            raise NotImplementedError("OasisVllmAttentionImpl does not support sliding_window")
        if logits_soft_cap is not None:
            raise NotImplementedError("OasisVllmAttentionImpl does not support logits_soft_cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(f"OasisVllmAttentionImpl only supports DECODER attention, got {attn_type!r}")
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        self.scale = float(scale)
        self.num_kv_heads = int(num_heads if num_kv_heads is None else num_kv_heads)
        self.kv_cache_dtype = str(kv_cache_dtype)
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self._coordinator = coordinator
        self.layer_idx = layer_idx

    @property
    def coordinator(self) -> OasisVllmCoordinator:
        coord = self._coordinator if self._coordinator is not None else get_active_vllm_coordinator()
        if coord is None:
            raise RuntimeError(
                "OasisVllmAttentionImpl requires an OasisVllmCoordinator "
                "(pass coordinator= or call set_active_vllm_coordinator())."
            )
        return coord

    def _resolve_layer_idx(self, layer: Any) -> int:
        """Resolve layer index strictly from `self.layer_idx`, `layer.layer_idx`/`layer_id`, or
        `layer.layer_name` (H5). Raises `ValueError` instead of silently defaulting to 0."""
        if self.layer_idx is not None:
            return int(self.layer_idx)
        if layer is not None:
            for attr in ("layer_idx", "layer_id"):
                val = getattr(layer, attr, None)
                if val is not None:
                    return int(val)
            for name_attr in ("layer_name", "prefix"):
                lname = getattr(layer, name_attr, None)
                if isinstance(lname, str) and lname:
                    return _extract_layer_index_from_name(lname)
        raise ValueError(
            f"OasisVllmAttentionImpl cannot resolve layer index from layer={layer!r}; "
            "pass layer_idx= at construction or expose layer.layer_name / layer.layer_idx."
        )

    def _forward_decode_segment(
        self,
        l: int,
        q: torch.Tensor,  # (bs, Hq, D)
        k: torch.Tensor,  # (bs, H, D)
        v: torch.Tensor,  # (bs, H, D)
        meta: OasisVllmAttentionMetadata,
    ) -> torch.Tensor:
        coord = self.coordinator
        core = coord.core
        pool = coord.pool
        bs = int(meta.decode_num_reqs)
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size

        core.wait_layer_ready(l)
        pool.append_decode_tokens(l, core.rows, core.positions, k, v)

        if (
            coord._active_fi_wrapper is not None
            and abs(self.scale - coord._fi_sm_scale) <= 1e-6
            and q.is_cuda
        ):
            out = coord._active_fi_wrapper.run(q.to(pool.dtype), (pool.k_buffer[l], pool.v_buffer[l]))
            core.submit_lookahead(l, q)
            return out.to(q.dtype)

        assert meta.resident_block_table is not None and meta.token_mask is not None
        W, B = pool.cfg.resident_blocks, pool.page_size
        kr = pool.k_buffer[l][meta.resident_block_table].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        vr = pool.v_buffer[l][meta.resident_block_table].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        q4 = q.unsqueeze(2).to(kr.dtype)
        mask = meta.token_mask.view(bs, 1, 1, -1)
        out = F.scaled_dot_product_attention(
            q4, kr, vr, attn_mask=mask, scale=self.scale, enable_gqa=(Hq != H)
        ).squeeze(2)
        core.submit_lookahead(l, q)
        return out.to(q.dtype)

    def _forward_prefill_segment(
        self,
        l: int,
        q: torch.Tensor,  # (N_pref, Hq, D)
        k: torch.Tensor,  # (N_pref, H, D)
        v: torch.Tensor,  # (N_pref, H, D)
        meta: OasisVllmAttentionMetadata,
    ) -> torch.Tensor:
        coord = self.coordinator
        core = coord.core
        pool = coord.pool
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size

        if pool.cfg.streaming_prefill:
            return self._forward_prefill_streaming(l, q, k, v, meta)

        if meta.prefill_out_cache_loc is not None and meta.prefill_out_cache_loc.numel() > 0:
            pool.set_kv_buffer(None, meta.prefill_out_cache_loc, k, v, layer_id_override=l)

        outs: list[torch.Tensor] = []
        start = 0
        for row, p, e in zip(meta.prefill_rows, meta.prefill_prefix_lens, meta.prefill_query_lens):
            if e <= 0:
                continue
            restored_r = int(core._restored_prefix_len.get(int(row), 0))
            if p == 0:
                ks = k[start : start + e].to(pool.dtype)
                vs = v[start : start + e].to(pool.dtype)
            elif p > 0 and restored_r > 0 and p >= restored_r and pool.is_row_bound(row) and pool.seq_lens[row] >= restored_r:
                k_pre = torch.empty((restored_r, H, D), dtype=pool.dtype, device=q.device)
                v_pre = torch.empty((restored_r, H, D), dtype=pool.dtype, device=q.device)
                pool.read_host_tile(l, int(row), 0, restored_r, k_pre, v_pre)
                k_parts = [k_pre]
                v_parts = [v_pre]
                if p > restored_r:
                    locs_mid = coord.req_to_token[row, restored_r:p].to(torch.int64)
                    if not bool((locs_mid > 0).all().item()):
                        raise RuntimeError(
                            f"OasisVllmAttentionImpl: row {row} has uninitialized staged prefix slots in [{restored_r}, {p})"
                        )
                    k_mid, v_mid = pool.read_staged_tokens(l, locs_mid)
                    k_parts.append(k_mid)
                    v_parts.append(v_mid)
                k_parts.append(k[start : start + e].to(pool.dtype))
                v_parts.append(v[start : start + e].to(pool.dtype))
                ks = torch.cat(k_parts, dim=0)
                vs = torch.cat(v_parts, dim=0)
            elif p > 0 and pool.seq_lens[row] >= p and pool.is_row_bound(row):
                k_pre = torch.empty((p, H, D), dtype=pool.dtype, device=q.device)
                v_pre = torch.empty((p, H, D), dtype=pool.dtype, device=q.device)
                pool.read_host_tile(l, int(row), 0, p, k_pre, v_pre)
                ks = torch.cat([k_pre, k[start : start + e].to(pool.dtype)], dim=0)
                vs = torch.cat([v_pre, v[start : start + e].to(pool.dtype)], dim=0)
            else:
                # M7: never silently read zero-filled padding pages for an uninitialized row!
                locs_prev = coord.req_to_token[row, :p].to(torch.int64)
                if not bool((locs_prev > 0).all().item()):
                    raise RuntimeError(
                        f"OasisVllmAttentionImpl: row {row} has prefix_len={p} > 0 but neither bound host KV "
                        "nor initialized staging slots (refusing to silently attend over zeros)."
                    )
                k_prev, v_prev = pool.read_staged_tokens(l, locs_prev)
                ks = torch.cat([k_prev, k[start : start + e].to(pool.dtype)], dim=0)
                vs = torch.cat([v_prev, v[start : start + e].to(pool.dtype)], dim=0)

            if coord._use_flashinfer and _flashinfer_single_prefill is not None and q.is_cuda:
                o_nhd = _flashinfer_single_prefill(
                    q[start : start + e].to(ks.dtype).contiguous(),
                    ks.contiguous(),
                    vs.contiguous(),
                    causal=True,
                    kv_layout="NHD",
                    sm_scale=self.scale,
                )
                outs.append(o_nhd.to(q.dtype))
            else:
                qi = q[start : start + e].transpose(0, 1).unsqueeze(0).to(ks.dtype)
                ki = ks.transpose(0, 1).unsqueeze(0)
                vi = vs.transpose(0, 1).unsqueeze(0)
                if p == 0:
                    o = F.scaled_dot_product_attention(
                        qi, ki, vi, attn_mask=None, is_causal=True, scale=self.scale, enable_gqa=(Hq != H)
                    )
                elif e == 1:
                    o = F.scaled_dot_product_attention(
                        qi, ki, vi, attn_mask=None, is_causal=False, scale=self.scale, enable_gqa=(Hq != H)
                    )
                else:
                    causal = torch.arange(p + e, device=q.device)[None, :] <= (
                        p + torch.arange(e, device=q.device)
                    )[:, None]
                    o = F.scaled_dot_product_attention(
                        qi, ki, vi, attn_mask=causal.view(1, 1, e, p + e), scale=self.scale, enable_gqa=(Hq != H)
                    )
                outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))

            core.record_prefill_q(l, int(row), q[start + e - 1])
            start += e
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, Hq, D))

    def _forward_prefill_streaming(
        self,
        l: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: OasisVllmAttentionMetadata,
    ) -> torch.Tensor:
        coord = self.coordinator
        core = coord.core
        pool = coord.pool
        Hq, H, D, B = self.num_heads, self.num_kv_heads, self.head_size, pool.page_size
        T_tile = coord._prefill_tile_tokens
        assert coord._stream_tile_k is not None and coord._stream_tile_v is not None

        outs: list[torch.Tensor] = []
        start = 0
        for row, p, e in zip(meta.prefill_rows, meta.prefill_prefix_lens, meta.prefill_query_lens):
            if e <= 0:
                continue
            # M7: in streaming mode every chunk with p > 0 MUST already have its row bound.
            if p > 0 and not pool.is_row_bound(row):
                raise RuntimeError(
                    f"OasisVllmAttentionImpl(streaming_prefill=True): row {row} has prefix_len={p} > 0 "
                    "but is not bound to host/GPU working set."
                )
            if l == 0:
                if p == 0 and not pool.is_row_bound(row):
                    lp0 = int(coord.req_to_token[row, 0].item()) // B
                    pages = coord.allocator.claim_streaming_pages(lp0)
                    if pages is None:
                        raise RuntimeError(f"streaming_prefill: row {row} (lp0={lp0}) missing reserved W pages")
                    pool.bind_request(row, pages)
                if pool.lazy_host_slabs:
                    if meta.prefill_out_cache_loc is not None:
                        coord.allocator.promote_extend_slab_reservations(
                            meta.prefill_out_cache_loc[start : start + e], p, e
                        )
                    pool.ensure_host_chunks_for_range(row, p // B, (p + e + B - 1) // B)

            q_cur = q[start : start + e].to(pool.dtype)
            k_cur = k[start : start + e].to(pool.dtype).contiguous()
            v_cur = v[start : start + e].to(pool.dtype).contiguous()
            pool.store_prefill_chunk(l, row, p, k_cur, v_cur)

            if p == 0:
                qi = q_cur.transpose(0, 1).unsqueeze(0)
                ki = k_cur.transpose(0, 1).unsqueeze(0)
                vi = v_cur.transpose(0, 1).unsqueeze(0)
                o = F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=None, is_causal=True, scale=self.scale, enable_gqa=(Hq != H)
                )
                outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))
            else:
                n_tiles = (p + T_tile - 1) // T_tile
                o_acc: torch.Tensor | None = None
                lse_acc: torch.Tensor | None = None
                for j in range(n_tiles):
                    t_start = j * T_tile
                    t_len = min(T_tile, p - t_start)
                    buf = j & 1
                    tk = coord._stream_tile_k[buf, :t_len]
                    tv = coord._stream_tile_v[buf, :t_len]
                    pool.read_host_tile(l, row, t_start, t_len, tk, tv)
                    o_t, lse_t = _tile_attn_with_lse(
                        q_cur, tk, tv, self.scale, causal=False, lse_base="log2", use_flashinfer=False, out_dtype=torch.float32
                    )
                    if o_acc is None:
                        o_acc, lse_acc = o_t, lse_t
                    else:
                        assert lse_acc is not None
                        o_acc, lse_acc = _merge_attn_states_with_lse(
                            o_acc, lse_acc, o_t, lse_t, lse_base="log2", use_flashinfer=False
                        )
                o_c, lse_c = _tile_attn_with_lse(
                    q_cur, k_cur, v_cur, self.scale, causal=True, lse_base="log2", use_flashinfer=False, out_dtype=torch.float32
                )
                assert o_acc is not None and lse_acc is not None
                o_final, _ = _merge_attn_states_with_lse(
                    o_acc, lse_acc, o_c, lse_c, lse_base="log2", use_flashinfer=False
                )
                outs.append(o_final.to(q.dtype))

            core.record_prefill_q(l, int(row), q[start + e - 1])
            start += e
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, Hq, D))

    @torch.no_grad()
    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Any,
        attn_metadata: OasisVllmAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """vLLM V1 `AttentionImpl.forward` entrypoint (writes into `output` in place and returns it)."""
        del kv_cache, output_scale, output_block_scale
        if attn_metadata is None:
            if output is None:
                return torch.empty_like(query)
            return output

        l = self._resolve_layer_idx(layer)
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size
        n_toks = int(attn_metadata.num_actual_tokens)

        q3 = query[:n_toks].reshape(n_toks, Hq, D)
        k3 = key[:n_toks].reshape(n_toks, H, D)
        v3 = value[:n_toks].reshape(n_toks, H, D)

        if attn_metadata.is_decode:
            res = self._forward_decode_segment(l, q3, k3, v3, attn_metadata)
        elif attn_metadata.is_mixed:
            split = int(attn_metadata.prefill_token_offset)
            out_dec = self._forward_decode_segment(l, q3[:split], k3[:split], v3[:split], attn_metadata)
            out_pref = self._forward_prefill_segment(l, q3[split:], k3[split:], v3[split:], attn_metadata)
            res = torch.cat([out_dec, out_pref], dim=0)
        else:
            res = self._forward_prefill_segment(l, q3, k3, v3, attn_metadata)

        if output is None:
            return res.reshape(query.shape)
        if output.ndim == 2:
            output[:n_toks].copy_(res.reshape(n_toks, Hq * D))
        else:
            output[:n_toks].copy_(res.reshape(output[:n_toks].shape))
        return output


class OasisVllmAttentionBackend(_AttentionBackendBase):
    """vLLM V1 `AttentionBackend` for OasisKV O(1)-VRAM sparse decode + lookahead prefetch."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16, torch.float32]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16", "bfloat16", "float32"]

    @staticmethod
    def get_name() -> str:
        return "OASISKV"

    @staticmethod
    def get_impl_cls() -> type[OasisVllmAttentionImpl]:
        return OasisVllmAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[OasisVllmAttentionMetadataBuilder]:
        return OasisVllmAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        # HND layout: matches FlashInfer HND decode and OasisMHATokenToKVPool.
        return (2, num_blocks, num_kv_heads, block_size, head_size)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return list(SUPPORTED_HEAD_DIMS)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int]:
        del kv_cache_spec
        return [16]

    @classmethod
    def is_sparse(cls) -> bool:
        # In vLLM V1, `is_sparse() == True` restricts the backend to model architectures declaring
        # native sparse MLA indexers (e.g. DeepSeek V3.2). Dense GQA/MHA models using OasisKV's
        # transparent sparse KV working-set offload require `is_sparse() == False`.
        return False

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # M7: Mode 2 manages its own capped W-page GPU pool and integrated `OasisPrefixCache`;
        # external KV connectors writing directly into vLLM's paged KV cache are incompatible.
        return False
