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

from oasiskv.integrations.sglang.oasiskv_backend import (
    FLASHINFER_AVAILABLE,
    _FlashInferDecodeWrapper,
    _apply_sinks_to_merged,
    _exact_sdpa_with_mods,
    _flashinfer_single_prefill,
    _flashinfer_supports_head_dim,
    _merge_attn_states_with_lse,
    _slice_sinks_for_range,
    _tile_attn_with_lse,
)
from oasiskv.integrations.sglang.oasiskv_coordinator import OasisKVCoordinator
from oasiskv.integrations.sglang.oasiskv_memory_pool import (
    OasisMHATokenToKVPool,
    OasisTokenToKVPoolAllocator,
)
from oasiskv.prefix_cache import OasisPrefixCache, PrefixCacheStats
from oasiskv.sphere_index_cuda import SUPPORTED_HEAD_DIMS

from .oasiskv_config import OasisVllmConfig

logger = logging.getLogger(__name__)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h|decoder_layers)\.(\d+)(?:\.|$)")
_FI_DECODE_HEAD_DIM_CACHE: dict[tuple[int, torch.dtype, int, int, int, str], bool] = {}


def _spec_is_swa(kv_cache_spec: Any) -> bool:
    """Return True if a vLLM `KVCacheSpec` describes a sliding-window attention group."""
    if kv_cache_spec is None:
        return False
    inner_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
    if isinstance(inner_specs, dict) and inner_specs:
        return any(_spec_is_swa(s) for s in inner_specs.values())
    cls_low = type(kv_cache_spec).__name__.lower()
    if "slidingwindow" in cls_low or "sliding_window" in cls_low:
        return True
    raw_sw = getattr(kv_cache_spec, "sliding_window", None)
    if raw_sw is None or isinstance(raw_sw, bool):
        return False
    if isinstance(raw_sw, (tuple, list)):
        return len(raw_sw) > 0 and raw_sw[0] is not None and int(raw_sw[0]) > 0
    return int(raw_sw) > 0


def _resolve_device_key(device: torch.device) -> str:
    if device.type == "cuda":
        if device.index is not None:
            return f"cuda:{int(device.index)}"
        try:
            return f"cuda:{int(torch.cuda.current_device())}"
        except Exception:
            return "cuda:0"
    return str(device)


def _probe_flashinfer_decode_head_dim(
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
) -> bool:
    """Dynamically check whether installed FlashInfer supports paged decode at `head_dim`."""
    if (
        not FLASHINFER_AVAILABLE
        or _FlashInferDecodeWrapper is None
        or device.type != "cuda"
        or dtype not in (torch.float16, torch.bfloat16)
    ):
        return False
    d = int(head_dim)
    if d in (64, 128, 256):
        return True
    if d != 512:
        return False
    key = (d, dtype, int(num_q_heads), int(num_kv_heads), int(page_size), _resolve_device_key(device))
    cached = _FI_DECODE_HEAD_DIM_CACHE.get(key)
    if cached is not None:
        return cached
    supported = False
    if _flashinfer_supports_head_dim(d, dtype, device):
        try:  # pragma: no cover - GPU runtime probe
            ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=device)
            use_tc = (int(num_q_heads) // max(1, int(num_kv_heads))) >= 4
            w = _FlashInferDecodeWrapper(
                ws,
                kv_layout="HND",
                use_cuda_graph=False,
                use_tensor_cores=use_tc,
            )
            w.plan(
                torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                num_qo_heads=int(num_q_heads),
                num_kv_heads=int(num_kv_heads),
                head_dim=d,
                page_size=int(page_size),
                pos_encoding_mode="NONE",
                sm_scale=1.0,
                q_data_type=dtype,
                kv_data_type=dtype,
            )
            supported = True
        except Exception:
            supported = False
    _FI_DECODE_HEAD_DIM_CACHE[key] = supported
    return supported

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
    decode_seq_lens: list[int] = field(default_factory=list)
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

    # Passthrough of vLLM's logical block table & token slot mapping (also consumed by SWA layers)
    logical_block_table: torch.Tensor | None = None
    slot_mapping: torch.Tensor | None = None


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
        layer_id_map: dict[int, int] | None = None,
        sm_scale: float | None = None,
        logits_soft_cap: float | None = None,
    ) -> None:
        self.vllm_oasis_cfg = oasis_vllm_cfg
        self.device = torch.device(device)
        self.max_num_seqs = int(max_num_seqs)
        self.model_id = str(oasis_vllm_cfg.prefix_cache_model_id or model_id)
        if layer_id_map is not None:
            mapped = {int(k): int(v) for k, v in layer_id_map.items()}
            for gk, lv in mapped.items():
                if lv < 0 or lv >= int(num_layers):
                    raise ValueError(
                        f"layer_id_map[{gk}]={lv} out of range [0, {int(num_layers)})"
                    )
            self.layer_id_map: dict[int, int] | None = mapped
        else:
            self.layer_id_map = None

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

        # Optional FlashInfer HND decode wrapper for CUDA fast path (dynamically probes D=512).
        self._use_flashinfer = _probe_flashinfer_decode_head_dim(
            self.pool.head_dim,
            self.pool.dtype,
            self.device,
            num_q_heads=self.cfg.num_q_heads,
            num_kv_heads=self.pool.head_num,
            page_size=self.pool.page_size,
        )
        self._fi_workspace: torch.Tensor | None = None
        self._fi_eager_wrapper: Any = None
        self._fi_graph_wrappers: dict[int, Any] = {}
        self._active_fi_wrapper: Any = None
        self._active_fi_planned_params: tuple[float, float] | None = None
        self._fi_sm_scale = (
            float(sm_scale) if sm_scale is not None else (float(self.pool.head_dim) ** -0.5)
        )
        self._fi_logit_cap = float(logits_soft_cap) if logits_soft_cap else 0.0
        self._last_fi_decode_plan_args: tuple[list[int], int, bool] | None = None
        self._last_prepared_decode: tuple[tuple[str, ...], tuple[int, ...], int, bool, OasisVllmAttentionMetadata] | None = None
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

    def resolve_pool_layer_idx(self, global_layer_idx: int) -> int:
        """Map a sparse global model layer ID to dense `OasisMHATokenToKVPool` index `[0, num_layers)`."""
        gid = int(global_layer_idx)
        if self.layer_id_map is None:
            return gid
        if gid not in self.layer_id_map:
            raise KeyError(
                f"Global layer index {gid} is not in OasisVllmCoordinator.layer_id_map={self.layer_id_map}"
            )
        return self.layer_id_map[gid]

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
        slot_mapping: torch.Tensor | None = None,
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
        self._last_prepared_decode = None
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
            slot_mapping=slot_mapping,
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
        slot_mapping: torch.Tensor | None = None,
    ) -> OasisVllmAttentionMetadata:
        """Prepare one decode step (logical slot alloc, tail rotation, static buffers, `W`-page remap).

        `seq_lens[i]` includes the token being decoded on this step (vLLM V1 convention:
        token position is `seq_lens[i] - 1`). Uses persistent static metadata buffers so
        addresses stay stable for CUDA Graph capture/replay (M8).
        """
        rows_list = [self.get_row(rid) for rid in req_ids]
        lens_list = [int(s) for s in seq_lens]
        eff_padded_bs = len(rows_list) if padded_bs is None else int(padded_bs)

        # Idempotency guard: if two full-attention builders share one coordinator in the same
        # forward pass and invoke prepare_decode for the exact same (req_ids, seq_lens, padded_bs),
        # return metadata for the already-prepared step instead of advancing pool.seq_lens twice.
        if (
            not in_capture
            and rows_list
            and self._last_prepared_decode is not None
            and self._last_prepared_decode[:4] == (tuple(req_ids), tuple(lens_list), eff_padded_bs, False)
            and all(int(self.pool.seq_lens[r]) == s for r, s in zip(rows_list, lens_list))
        ):
            prev = self._last_prepared_decode[4]
            return OasisVllmAttentionMetadata(
                num_actual_tokens=prev.num_actual_tokens,
                num_reqs=prev.num_reqs,
                is_decode=True,
                is_mixed=False,
                in_capture=False,
                decode_num_reqs=prev.decode_num_reqs,
                decode_rows=prev.decode_rows,
                decode_seq_lens=list(prev.decode_seq_lens),
                resident_block_table=prev.resident_block_table,
                slot_valid=prev.slot_valid,
                last_page_len=prev.last_page_len,
                token_mask=prev.token_mask,
                logical_block_table=(
                    logical_block_table if logical_block_table is not None else prev.logical_block_table
                ),
                slot_mapping=slot_mapping if slot_mapping is not None else prev.slot_mapping,
            )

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

        out_meta = OasisVllmAttentionMetadata(
            num_actual_tokens=bs,
            num_reqs=bs,
            is_decode=True,
            is_mixed=False,
            in_capture=in_capture,
            decode_num_reqs=bs,
            decode_rows=self.core.rows,
            decode_seq_lens=list(lens_list),
            resident_block_table=self._dec_page_ids[:bs],
            slot_valid=self._dec_slot_valid[:bs],
            last_page_len=self._dec_last_len[:bs],
            token_mask=self._dec_token_mask[:bs],
            logical_block_table=logical_block_table,
            slot_mapping=slot_mapping,
        )
        if not in_capture and rows_list:
            self._last_prepared_decode = (tuple(req_ids), tuple(lens_list), bs, False, out_meta)
        else:
            self._last_prepared_decode = None
        return out_meta

    def sync_flashinfer_decode_params(
        self,
        sm_scale: float,
        logit_cap: float,
        *,
        in_capture: bool = False,
    ) -> None:
        """Lazily sync FlashInfer decode `sm_scale` (e.g. Gemma 4 `scale=1.0`) and `logits_soft_cap`.

        Never claims a wrapper matches the new parameters unless it is actually replanned:
        `_active_fi_planned_params` always reflects the exact `(sm_scale, logit_cap)` passed to
        `_active_fi_wrapper.plan(...)`, so a stale CUDA-graph/capture plan is never executed.
        """
        s = float(sm_scale)
        c = float(logit_cap)
        capturing = in_capture or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        if not capturing:
            self._fi_sm_scale = s
            self._fi_logit_cap = c
        planned = self._active_fi_planned_params
        if (
            self._active_fi_wrapper is not None
            and planned is not None
            and abs(s - planned[0]) <= 1e-6
            and abs(c - planned[1]) <= 1e-6
        ):
            return
        if (
            not capturing
            and self._active_fi_wrapper is not None
            and self._active_fi_wrapper is self._fi_eager_wrapper
            and self._last_fi_decode_plan_args is not None
        ):
            rows_p, padded_bs_p, in_cap_p = self._last_fi_decode_plan_args
            self._plan_flashinfer_decode(rows_p, padded_bs=padded_bs_p, in_capture=in_cap_p)

    def _plan_flashinfer_decode(self, rows: Sequence[int], *, padded_bs: int, in_capture: bool) -> None:
        if not self._use_flashinfer or _FlashInferDecodeWrapper is None:
            self._active_fi_wrapper = None
            self._active_fi_planned_params = None
            self._last_fi_decode_plan_args = None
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
        planned_scale = float(self._fi_sm_scale)
        planned_cap = float(self._fi_logit_cap)
        plan_kw: dict[str, Any] = dict(
            num_qo_heads=Hq,
            num_kv_heads=H,
            head_dim=D,
            page_size=B,
            pos_encoding_mode="NONE",
            sm_scale=planned_scale,
            q_data_type=pool.dtype,
            kv_data_type=pool.dtype,
        )
        if planned_cap > 0.0:
            plan_kw["logits_soft_cap"] = planned_cap
        try:
            wrapper.plan(
                indptr,
                indices,
                last_len,
                **plan_kw,
            )
            self._active_fi_wrapper = wrapper
            self._active_fi_planned_params = (planned_scale, planned_cap)
            self._last_fi_decode_plan_args = (list(rows), padded_bs, in_capture)
        except (TypeError, RuntimeError):
            self._active_fi_wrapper = None
            self._active_fi_planned_params = None
            self._last_fi_decode_plan_args = None

    @torch.no_grad()
    def finish_request(
        self,
        req_id: str,
        *,
        token_ids: Sequence[int] | None = None,
        cache_prefix: bool = True,
    ) -> None:
        """Free 100% of GPU pages, logical pages, and lazy host slabs for `req_id`."""
        self._last_prepared_decode = None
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
        self._last_prepared_decode = None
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
        is_swa_group: bool | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._coordinator = coordinator
        self.is_swa_group: bool = _spec_is_swa(kv_cache_spec) if is_swa_group is None else bool(is_swa_group)

    @classmethod
    def get_cudagraph_support(cls, vllm_config: Any, kv_cache_spec: Any) -> AttentionCGSupport:
        del vllm_config
        # SWA layers currently use host-indexed variable-length window reads; disable CUDA graph capture for SWA groups.
        if _spec_is_swa(kv_cache_spec):
            return AttentionCGSupport.NEVER
        return cls._cudagraph_support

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
        if self.is_swa_group:
            raise RuntimeError(
                "SWA OasisVllmAttentionMetadataBuilder does not support CUDA graph capture "
                "(get_cudagraph_support returns AttentionCGSupport.NEVER for SlidingWindowSpec)."
            )
        num_padded = getattr(common_attn_metadata, "num_reqs_padded", None)
        bs = int(num_padded) if num_padded is not None else int(common_attn_metadata.num_reqs)
        return self.coordinator.prepare_decode(
            req_ids=[],
            seq_lens=[],
            padded_bs=bs,
            in_capture=True,
            logical_block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
        )

    def _build_swa_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> OasisVllmAttentionMetadata:
        """Build SWA-only metadata purely from `common_attn_metadata` without touching `OasisVllmCoordinator`."""
        q_starts = [int(x) for x in common_attn_metadata.query_start_loc_cpu.tolist()]
        num_reqs = int(common_attn_metadata.num_reqs)
        num_padded_attr = getattr(common_attn_metadata, "num_reqs_padded", None)
        padded_bs = int(num_padded_attr) if num_padded_attr is not None else num_reqs
        seq_lens = [int(x) for x in common_attn_metadata.seq_lens.cpu().tolist()[:num_reqs]]
        q_lens = [q_starts[i + 1] - q_starts[i] for i in range(num_reqs)]
        is_pref_t = getattr(common_attn_metadata, "is_prefilling", None)
        is_pref_flags = (
            [bool(x) for x in is_pref_t.cpu().tolist()[:num_reqs]]
            if is_pref_t is not None
            else [(ql > 1) or (sl == ql) for ql, sl in zip(q_lens, seq_lens)]
        )
        bt = common_attn_metadata.block_table_tensor
        sm = common_attn_metadata.slot_mapping

        if num_reqs > 0 and not any(is_pref_flags) and all(ql == 1 for ql in q_lens):
            bs = max(num_reqs, padded_bs)
            return OasisVllmAttentionMetadata(
                num_actual_tokens=bs,
                num_reqs=bs,
                is_decode=True,
                is_mixed=False,
                in_capture=False,
                decode_num_reqs=bs,
                decode_seq_lens=list(seq_lens),
                logical_block_table=bt,
                slot_mapping=sm,
            )

        if not any(not pf for pf in is_pref_flags):
            prefix_lens = [sl - ql for sl, ql in zip(seq_lens, q_lens)]
            return OasisVllmAttentionMetadata(
                num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
                num_reqs=num_reqs,
                is_decode=False,
                is_mixed=False,
                in_capture=False,
                prefill_token_offset=0,
                prefill_prefix_lens=prefix_lens,
                prefill_query_lens=q_lens,
                logical_block_table=bt,
                slot_mapping=sm,
            )

        n_dec = 0
        while n_dec < num_reqs and (not is_pref_flags[n_dec]) and q_lens[n_dec] == 1:
            n_dec += 1
        pref_q = q_lens[n_dec:]
        pref_p = [sl - ql for sl, ql in zip(seq_lens[n_dec:], pref_q)]
        return OasisVllmAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            is_decode=False,
            is_mixed=True,
            in_capture=False,
            decode_num_reqs=n_dec,
            decode_seq_lens=list(seq_lens[:n_dec]),
            prefill_token_offset=n_dec,
            prefill_prefix_lens=pref_p,
            prefill_query_lens=pref_q,
            logical_block_table=bt,
            slot_mapping=sm,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> OasisVllmAttentionMetadata:
        del common_prefix_len, fast_build
        if self.is_swa_group:
            return self._build_swa_metadata(common_attn_metadata)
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
                slot_mapping=common_attn_metadata.slot_mapping,
            )

        # Pure prefill / chunked-prefill batch.
        if not any(not pf for pf in is_pref_flags):
            prefix_lens = [sl - ql for sl, ql in zip(seq_lens, q_lens)]
            return coord.prepare_prefill_batch(
                req_ids,
                prefix_lens,
                q_lens,
                logical_block_table=common_attn_metadata.block_table_tensor,
                slot_mapping=common_attn_metadata.slot_mapping,
            )

        # Mixed batch (vLLM V1 reorder_batch places decode requests [0:n_dec) ahead of prefill [n_dec:]).
        n_dec = 0
        while n_dec < num_reqs and (not is_pref_flags[n_dec]) and q_lens[n_dec] == 1:
            n_dec += 1
        sm = common_attn_metadata.slot_mapping
        dec_meta = coord.prepare_decode(
            req_ids[:n_dec],
            seq_lens[:n_dec],
            padded_bs=n_dec,
            in_capture=False,
            logical_block_table=common_attn_metadata.block_table_tensor[:n_dec],
            slot_mapping=sm[:n_dec] if sm is not None else None,
        )
        pref_ids = req_ids[n_dec:]
        pref_q = q_lens[n_dec:]
        pref_p = [sl - ql for sl, ql in zip(seq_lens[n_dec:], pref_q)]
        pref_meta = coord.prepare_prefill_batch(
            pref_ids,
            pref_p,
            pref_q,
            logical_block_table=common_attn_metadata.block_table_tensor[n_dec:],
            slot_mapping=sm[n_dec:] if sm is not None else None,
        )
        return OasisVllmAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            is_decode=False,
            is_mixed=True,
            in_capture=False,
            decode_num_reqs=dec_meta.decode_num_reqs,
            decode_rows=dec_meta.decode_rows,
            decode_seq_lens=list(dec_meta.decode_seq_lens),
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
            slot_mapping=sm,
        )


class OasisVllmAttentionImpl(_AttentionImplBase[OasisVllmAttentionMetadata]):
    """vLLM V1 `AttentionImpl` executing OasisKV sparse decode + prefill + lookahead prefetch,
    plus exact sliding-window attention (SWA), `logits_soft_cap`, and learned attention `sinks`."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        *,
        sinks: torch.Tensor | None = None,
        coordinator: OasisVllmCoordinator | None = None,
        layer_idx: int | None = None,
        kv_layout: str | None = None,
    ) -> None:
        if alibi_slopes is not None:
            raise NotImplementedError("OasisVllmAttentionImpl does not support ALiBi slopes")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(f"OasisVllmAttentionImpl only supports DECODER attention, got {attn_type!r}")
        if logits_soft_cap is not None and float(logits_soft_cap) < 0.0:
            raise ValueError(f"logits_soft_cap must be non-negative, got {logits_soft_cap}")

        if sliding_window is None:
            self.sliding_window: int | None = None
            self._window_left: int = -1
        elif isinstance(sliding_window, tuple):
            if len(sliding_window) != 2 or int(sliding_window[0]) < 0:
                raise ValueError(f"Invalid sliding_window tuple: {sliding_window!r}")
            self._window_left = int(sliding_window[0])
            self.sliding_window = self._window_left + 1
        else:
            sw_i = int(sliding_window)
            if sw_i <= 0:
                raise ValueError(f"sliding_window must be positive, got {sliding_window!r}")
            self.sliding_window = sw_i
            self._window_left = sw_i - 1

        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        self.scale = float(scale)
        self.num_kv_heads = int(num_heads if num_kv_heads is None else num_kv_heads)
        self.kv_cache_dtype = str(kv_cache_dtype)
        self.logits_soft_cap: float = float(logits_soft_cap) if logits_soft_cap else 0.0
        self.sinks: torch.Tensor | None = sinks
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self._coordinator = coordinator
        self.layer_idx = layer_idx
        if kv_layout is None:
            self.kv_layout: str | None = None
        else:
            norm_layout = str(kv_layout).upper()
            if norm_layout not in ("HND", "NHD"):
                raise ValueError(f"kv_layout must be 'HND', 'NHD', or None, got {kv_layout!r}")
            self.kv_layout = norm_layout

    @property
    def coordinator(self) -> OasisVllmCoordinator:
        coord = self._coordinator if self._coordinator is not None else get_active_vllm_coordinator()
        if coord is None:
            raise RuntimeError(
                "OasisVllmAttentionImpl requires an OasisVllmCoordinator "
                "(pass coordinator= or call set_active_vllm_coordinator())."
            )
        return coord

    def _resolve_logit_cap(self, layer: Any) -> float:
        if self.logits_soft_cap > 0.0:
            return self.logits_soft_cap
        if layer is not None:
            cap = getattr(layer, "logits_soft_cap", None)
            if cap is None:
                cap = getattr(layer, "logit_cap", None)
            if cap:
                return float(cap)
        return 0.0

    def _resolve_sinks(self, layer: Any) -> torch.Tensor | None:
        if self.sinks is not None:
            return self.sinks
        if layer is not None:
            s = getattr(layer, "sinks", None)
            if isinstance(s, torch.Tensor):
                return s
        return None

    def _resolve_global_layer_idx(self, layer: Any) -> int:
        """Resolve raw global layer index strictly from `self.layer_idx`, `layer.layer_idx`/`layer_id`, or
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

    def _resolve_layer_idx(self, layer: Any) -> int:
        """Resolve dense pool layer index (applying `coordinator.layer_id_map` when configured)."""
        global_idx = self._resolve_global_layer_idx(layer)
        if self.sliding_window is None:
            coord = self._coordinator if self._coordinator is not None else get_active_vllm_coordinator()
            if coord is not None and coord.layer_id_map is not None:
                return coord.resolve_pool_layer_idx(global_idx)
        return global_idx

    # ------------------------------------------------------------------ SWA layer execution (layer kv_cache)
    def _unpack_swa_kv_cache(
        self, kv_cache: Any, *, kv_layout: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        """Extract `(k_buf, v_buf, layout, block_size)` from vLLM's per-layer `kv_cache` tensor."""
        if kv_cache is None:
            raise ValueError("SWA OasisVllmAttentionImpl requires the layer's vLLM kv_cache tensor")
        pref = self.kv_layout if kv_layout is None else str(kv_layout).upper()
        if pref is not None and pref not in ("HND", "NHD"):
            raise ValueError(f"kv_layout must be 'HND', 'NHD', or None, got {kv_layout!r}")
        if isinstance(kv_cache, (tuple, list)):
            if len(kv_cache) != 2:
                raise ValueError(f"Expected (k_cache, v_cache) tuple of length 2, got len={len(kv_cache)}")
            k_buf, v_buf = kv_cache[0], kv_cache[1]
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 5:
            if kv_cache.shape[0] == 2:
                k_buf, v_buf = kv_cache[0], kv_cache[1]
            elif kv_cache.shape[1] == 2:
                k_buf, v_buf = kv_cache[:, 0], kv_cache[:, 1]
            else:
                raise ValueError(f"5D kv_cache must have K/V axis of size 2 at dim 0 or 1, got {tuple(kv_cache.shape)}")
        elif isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 4:
            # vLLM 0.34.0 `create_kv_cache_views` always allocates logical 4D `[P, H, B, C]` (HND) views:
            # - FlashAttn / default packed-C HND: (P, H, B, 2*D)
            # - FlashInfer packed-H HND:          (P, 2*H, B, D)
            # Explicit `kv_layout="NHD"` (or unambiguous non-HND shapes) also supports:
            # - Packed-C NHD:                     (P, B, H, 2*D)
            # - Packed-H NHD:                     (P, B, 2*H, D)
            s1, s2, s3 = int(kv_cache.shape[1]), int(kv_cache.shape[2]), int(kv_cache.shape[3])
            if pref in (None, "HND"):
                if s3 == 2 * self.head_size and s1 == self.num_kv_heads:
                    kb, vb = kv_cache.split(self.head_size, dim=-1)
                    return kb, vb, "HND", s2
                if s3 == self.head_size and s1 == 2 * self.num_kv_heads:
                    kb, vb = kv_cache.split(self.num_kv_heads, dim=1)
                    return kb, vb, "HND", s2
            if pref in (None, "NHD"):
                if s3 == 2 * self.head_size and s2 == self.num_kv_heads:
                    kb, vb = kv_cache.split(self.head_size, dim=-1)
                    return kb, vb, "NHD", s1
                if s3 == self.head_size and s2 == 2 * self.num_kv_heads:
                    kb, vb = kv_cache.split(self.num_kv_heads, dim=2)
                    return kb, vb, "NHD", s1
            raise ValueError(
                f"Cannot unpack 4D SWA kv_cache shape {tuple(kv_cache.shape)} "
                f"(expected num_kv_heads={self.num_kv_heads}, head_size={self.head_size}, kv_layout={pref!r})"
            )
        else:
            raise TypeError(f"Unsupported SWA kv_cache type/shape: {type(kv_cache).__name__}")

        if k_buf.ndim != 4 or v_buf.shape != k_buf.shape:
            raise ValueError(f"Expected matching 4D K/V caches, got K={tuple(k_buf.shape)}, V={tuple(v_buf.shape)}")
        if int(k_buf.shape[-1]) != self.head_size:
            raise ValueError(f"SWA kv_cache head_dim ({k_buf.shape[-1]}) != head_size ({self.head_size})")

        # Prefer HND when H == B because `OasisVllmAttentionBackend.get_kv_cache_shape` uses HND,
        # unless explicit `kv_layout` was specified.
        d1, d2 = int(k_buf.shape[1]), int(k_buf.shape[2])
        if pref == "HND":
            if d1 == self.num_kv_heads:
                return k_buf, v_buf, "HND", d2
        elif pref == "NHD":
            if d2 == self.num_kv_heads:
                return k_buf, v_buf, "NHD", d1
        else:
            if d1 == self.num_kv_heads:
                return k_buf, v_buf, "HND", d2
            if d2 == self.num_kv_heads:
                return k_buf, v_buf, "NHD", d1
        raise ValueError(
            f"Cannot infer HND/NHD layout for SWA kv_cache shape {tuple(k_buf.shape)} "
            f"(expected num_kv_heads={self.num_kv_heads}, head_size={self.head_size}, kv_layout={pref!r})"
        )

    @staticmethod
    def _swa_write_slots(
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layout: str,
        block_size: int,
        slots: torch.Tensor,
        k3: torch.Tensor,
        v3: torch.Tensor,
    ) -> None:
        s = slots.to(device=k_buf.device, dtype=torch.int64)
        valid = s >= 0
        if not bool(valid.any().item()):
            return
        vs = s[valid]
        blk_idx = vs // block_size
        blk_off = vs % block_size
        kv_k = k3[valid].to(device=k_buf.device, dtype=k_buf.dtype)
        kv_v = v3[valid].to(device=v_buf.device, dtype=v_buf.dtype)
        if layout == "HND":
            k_buf[blk_idx, :, blk_off, :] = kv_k
            v_buf[blk_idx, :, blk_off, :] = kv_v
        else:
            k_buf[blk_idx, blk_off, :, :] = kv_k
            v_buf[blk_idx, blk_off, :, :] = kv_v

    @staticmethod
    def _swa_read_range(
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layout: str,
        block_size: int,
        bt_row: torch.Tensor,
        pos_start: int,
        pos_end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(pos_start, pos_end, dtype=torch.int64, device=k_buf.device)
        blks = bt_row.to(device=k_buf.device, dtype=torch.int64)[pos // block_size]
        offs = pos % block_size
        if layout == "HND":
            return k_buf[blks, :, offs, :], v_buf[blks, :, offs, :]
        return k_buf[blks, offs, :, :], v_buf[blks, offs, :, :]

    def _swa_write_from_block_table(
        self,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layout: str,
        block_size: int,
        k3: torch.Tensor,
        v3: torch.Tensor,
        meta: OasisVllmAttentionMetadata,
    ) -> None:
        bt = meta.logical_block_table
        if bt is None:
            return
        dev = k_buf.device
        bt_dev = bt.to(device=dev, dtype=torch.int64)
        if meta.is_decode or meta.is_mixed:
            for i, s_len in enumerate(meta.decode_seq_lens):
                if meta.in_capture or s_len <= 0:
                    continue
                pos = s_len - 1
                blk = int(bt_dev[i, pos // block_size].item())
                off = pos % block_size
                if layout == "HND":
                    k_buf[blk, :, off, :] = k3[i].to(device=dev, dtype=k_buf.dtype)
                    v_buf[blk, :, off, :] = v3[i].to(device=dev, dtype=v_buf.dtype)
                else:
                    k_buf[blk, off, :, :] = k3[i].to(device=dev, dtype=k_buf.dtype)
                    v_buf[blk, off, :, :] = v3[i].to(device=dev, dtype=v_buf.dtype)
        if not meta.is_decode:
            bt_base = int(meta.decode_num_reqs) if meta.is_mixed else 0
            tok_off = int(meta.prefill_token_offset) if meta.is_mixed else 0
            for j, (p, e) in enumerate(zip(meta.prefill_prefix_lens, meta.prefill_query_lens)):
                if e <= 0:
                    continue
                pos = torch.arange(p, p + e, dtype=torch.int64, device=dev)
                blks = bt_dev[bt_base + j, pos // block_size]
                offs = pos % block_size
                slots = blks * block_size + offs
                self._swa_write_slots(
                    k_buf, v_buf, layout, block_size, slots,
                    k3[tok_off : tok_off + e], v3[tok_off : tok_off + e],
                )
                tok_off += e

    def _forward_swa_decode_segment(
        self,
        q: torch.Tensor,  # (bs, Hq, D)
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layout: str,
        block_size: int,
        meta: OasisVllmAttentionMetadata,
        *,
        logit_cap: float,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size
        bs = int(meta.decode_num_reqs)
        if bs == 0:
            return q.new_empty((0, Hq, D))
        bt = meta.logical_block_table
        if bt is None and not meta.in_capture:
            raise ValueError("SWA decode requires logical_block_table on OasisVllmAttentionMetadata")

        outs: list[torch.Tensor] = []
        for i in range(bs):
            if meta.in_capture or i >= len(meta.decode_seq_lens) or meta.decode_seq_lens[i] <= 0:
                outs.append(torch.zeros((1, Hq, D), dtype=q.dtype, device=q.device))
                continue
            s_len = int(meta.decode_seq_lens[i])
            q_pos = s_len - 1
            k_start = max(0, q_pos - self._window_left)
            assert bt is not None
            ks, vs = self._swa_read_range(k_buf, v_buf, layout, block_size, bt[i], k_start, s_len)
            qi = q[i : i + 1].transpose(0, 1).unsqueeze(0).to(ks.dtype)  # (1, Hq, 1, D)
            ki = ks.transpose(0, 1).unsqueeze(0)                         # (1, H, W_cur, D)
            vi = vs.transpose(0, 1).unsqueeze(0)
            sinks_i = _slice_sinks_for_range(sinks, i, i + 1)
            if logit_cap == 0.0 and sinks_i is None:
                o = F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=None, is_causal=False, scale=self.scale, enable_gqa=(Hq != H)
                )
            else:
                o = _exact_sdpa_with_mods(
                    qi, ki, vi, self.scale, attn_mask=None, logit_cap=logit_cap, sinks=sinks_i, out_dtype=q.dtype
                )
            outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))
        return torch.cat(outs, dim=0)

    def _forward_swa_prefill_segment(
        self,
        q: torch.Tensor,  # (N_pref, Hq, D)
        k: torch.Tensor,  # (N_pref, H, D)
        v: torch.Tensor,  # (N_pref, H, D)
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layout: str,
        block_size: int,
        meta: OasisVllmAttentionMetadata,
        *,
        logit_cap: float,
        sinks: torch.Tensor | None,
    ) -> torch.Tensor:
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size
        bt = meta.logical_block_table
        bt_base = int(meta.decode_num_reqs) if meta.is_mixed else 0
        outs: list[torch.Tensor] = []
        start = 0
        swa_q_tile = 256

        for j, (p, e) in enumerate(zip(meta.prefill_prefix_lens, meta.prefill_query_lens)):
            if e <= 0:
                continue
            k_start = max(0, p - self._window_left)
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            if p > k_start:
                if bt is None:
                    raise ValueError("SWA chunked prefill (prefix_len > 0) requires logical_block_table")
                kp, vp = self._swa_read_range(k_buf, v_buf, layout, block_size, bt[bt_base + j], k_start, p)
                k_parts.append(kp)
                v_parts.append(vp)
            k_parts.append(k[start : start + e].to(device=k_buf.device, dtype=k_buf.dtype))
            v_parts.append(v[start : start + e].to(device=v_buf.device, dtype=v_buf.dtype))
            ks = torch.cat(k_parts, dim=0) if len(k_parts) > 1 else k_parts[0]
            vs = torch.cat(v_parts, dim=0) if len(v_parts) > 1 else v_parts[0]
            kv_len = ks.shape[0]
            q_req = q[start : start + e]
            sinks_req = _slice_sinks_for_range(sinks, start, start + e)

            fi_done = False
            if (
                q.is_cuda
                and _flashinfer_single_prefill is not None
                and sinks_req is None
                and ks.dtype in (torch.float16, torch.bfloat16)
                and _flashinfer_supports_head_dim(D, ks.dtype, q.device)
            ):
                fi_kw: dict[str, Any] = dict(
                    causal=True,
                    kv_layout="NHD",
                    sm_scale=self.scale,
                    window_left=self._window_left,
                )
                if logit_cap > 0.0:
                    fi_kw["logits_soft_cap"] = float(logit_cap)
                try:
                    o_nhd = _flashinfer_single_prefill(
                        q_req.to(ks.dtype).contiguous(),
                        ks.contiguous(),
                        vs.contiguous(),
                        **fi_kw,
                    )
                    outs.append(o_nhd.to(q.dtype))
                    fi_done = True
                except (TypeError, RuntimeError):
                    fi_done = False

            if not fi_done:
                tile_outs: list[torch.Tensor] = []
                for q0 in range(0, e, swa_q_tile):
                    q1 = min(e, q0 + swa_q_tile)
                    q_abs0 = p + q0
                    q_abs1 = p + q1
                    k_abs0 = max(k_start, q_abs0 - self._window_left)
                    k_abs1 = min(k_start + kv_len, q_abs1)
                    ks_t = ks[k_abs0 - k_start : k_abs1 - k_start]
                    vs_t = vs[k_abs0 - k_start : k_abs1 - k_start]
                    t_kv_len = ks_t.shape[0]
                    t_e = q1 - q0

                    q_pos = q_abs0 + torch.arange(t_e, dtype=torch.int64, device=q.device)[:, None]
                    k_pos = k_abs0 + torch.arange(t_kv_len, dtype=torch.int64, device=q.device)[None, :]
                    mask = (k_pos <= q_pos) & ((q_pos - k_pos) <= self._window_left)

                    qi = q_req[q0:q1].transpose(0, 1).unsqueeze(0).to(ks_t.dtype)
                    ki = ks_t.transpose(0, 1).unsqueeze(0)
                    vi = vs_t.transpose(0, 1).unsqueeze(0)
                    sinks_t = _slice_sinks_for_range(sinks_req, q0, q1)
                    if logit_cap == 0.0 and sinks_t is None:
                        o_t = F.scaled_dot_product_attention(
                            qi, ki, vi, attn_mask=mask.view(1, 1, t_e, t_kv_len), scale=self.scale, enable_gqa=(Hq != H)
                        )
                    else:
                        o_t = _exact_sdpa_with_mods(
                            qi, ki, vi, self.scale, attn_mask=mask.view(1, 1, t_e, t_kv_len),
                            logit_cap=logit_cap, sinks=sinks_t, out_dtype=q.dtype,
                        )
                    tile_outs.append(o_t.squeeze(0).transpose(0, 1).to(q.dtype))
                outs.append(torch.cat(tile_outs, dim=0) if len(tile_outs) > 1 else tile_outs[0])
            start += e
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, Hq, D))

    def _forward_swa(
        self,
        layer: Any,
        q3: torch.Tensor,
        k3: torch.Tensor,
        v3: torch.Tensor,
        kv_cache: Any,
        meta: OasisVllmAttentionMetadata,
    ) -> torch.Tensor:
        """Exact sliding-window attention using vLLM's per-layer `kv_cache` (never touches `OasisMHATokenToKVPool`)."""
        if meta.in_capture:
            raise RuntimeError(
                "SWA OasisVllmAttentionImpl does not support CUDA graph capture "
                "(disable capture via AttentionCGSupport.NEVER for SlidingWindowSpec groups)."
            )
        k_buf, v_buf, layout, block_size = self._unpack_swa_kv_cache(kv_cache)
        n_toks = q3.shape[0]
        if not meta.in_capture and n_toks > 0:
            if meta.slot_mapping is not None:
                self._swa_write_slots(k_buf, v_buf, layout, block_size, meta.slot_mapping[:n_toks], k3, v3)
            elif meta.logical_block_table is not None:
                self._swa_write_from_block_table(k_buf, v_buf, layout, block_size, k3, v3, meta)

        logit_cap = self._resolve_logit_cap(layer)
        sinks = self._resolve_sinks(layer)
        if meta.is_decode:
            return self._forward_swa_decode_segment(
                q3, k_buf, v_buf, layout, block_size, meta, logit_cap=logit_cap, sinks=sinks
            )
        if meta.is_mixed:
            split = int(meta.prefill_token_offset)
            sinks_dec = _slice_sinks_for_range(sinks, 0, split)
            sinks_pref = _slice_sinks_for_range(sinks, split, n_toks)
            out_dec = self._forward_swa_decode_segment(
                q3[:split], k_buf, v_buf, layout, block_size, meta, logit_cap=logit_cap, sinks=sinks_dec
            )
            out_pref = self._forward_swa_prefill_segment(
                q3[split:], k3[split:], v3[split:], k_buf, v_buf, layout, block_size, meta,
                logit_cap=logit_cap, sinks=sinks_pref,
            )
            return torch.cat([out_dec, out_pref], dim=0)
        return self._forward_swa_prefill_segment(
            q3, k3, v3, k_buf, v_buf, layout, block_size, meta, logit_cap=logit_cap, sinks=sinks
        )

    # ------------------------------------------------------------------ Full-attention OasisKV execution
    def _forward_decode_segment(
        self,
        l: int,
        q: torch.Tensor,  # (bs, Hq, D)
        k: torch.Tensor,  # (bs, H, D)
        v: torch.Tensor,  # (bs, H, D)
        meta: OasisVllmAttentionMetadata,
        *,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coord = self.coordinator
        core = coord.core
        pool = coord.pool
        bs = int(meta.decode_num_reqs)
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size

        core.wait_layer_ready(l)
        pool.append_decode_tokens(l, core.rows, core.positions, k, v)

        # Lazily sync FlashInfer sm_scale & logit_cap (e.g. Gemma 4 scale=1.0, Gemma 2 softcap).
        coord.sync_flashinfer_decode_params(self.scale, logit_cap, in_capture=meta.in_capture)

        planned = coord._active_fi_planned_params
        if (
            sinks is None
            and coord._active_fi_wrapper is not None
            and planned is not None
            and abs(self.scale - planned[0]) <= 1e-6
            and abs(logit_cap - planned[1]) <= 1e-6
            and q.is_cuda
        ):
            try:
                out = coord._active_fi_wrapper.run(q.to(pool.dtype), (pool.k_buffer[l], pool.v_buffer[l]))
                core.submit_lookahead(l, q)
                return out.to(q.dtype)
            except RuntimeError:
                pass

        assert meta.resident_block_table is not None and meta.token_mask is not None
        W, B = pool.cfg.resident_blocks, pool.page_size
        kr = pool.k_buffer[l][meta.resident_block_table].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        vr = pool.v_buffer[l][meta.resident_block_table].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        q4 = q.unsqueeze(2).to(kr.dtype)
        mask = meta.token_mask.view(bs, 1, 1, -1)
        sinks_dec = _slice_sinks_for_range(sinks, 0, bs)
        if logit_cap == 0.0 and sinks_dec is None:
            out = F.scaled_dot_product_attention(
                q4, kr, vr, attn_mask=mask, scale=self.scale, enable_gqa=(Hq != H)
            ).squeeze(2)
        else:
            out = _exact_sdpa_with_mods(
                q4, kr, vr, self.scale, attn_mask=mask, logit_cap=logit_cap, sinks=sinks_dec, out_dtype=q.dtype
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
        *,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coord = self.coordinator
        core = coord.core
        pool = coord.pool
        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size

        if pool.cfg.streaming_prefill:
            return self._forward_prefill_streaming(l, q, k, v, meta, logit_cap=logit_cap, sinks=sinks)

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

            sinks_req = _slice_sinks_for_range(sinks, start, start + e)
            fi_done = False
            if (
                coord._use_flashinfer
                and _flashinfer_single_prefill is not None
                and q.is_cuda
                and sinks_req is None
            ):
                fi_kw: dict[str, Any] = dict(
                    causal=True,
                    kv_layout="NHD",
                    sm_scale=self.scale,
                )
                if logit_cap > 0.0:
                    fi_kw["logits_soft_cap"] = float(logit_cap)
                try:
                    o_nhd = _flashinfer_single_prefill(
                        q[start : start + e].to(ks.dtype).contiguous(),
                        ks.contiguous(),
                        vs.contiguous(),
                        **fi_kw,
                    )
                    outs.append(o_nhd.to(q.dtype))
                    fi_done = True
                except (TypeError, RuntimeError):
                    fi_done = False

            if not fi_done:
                qi = q[start : start + e].transpose(0, 1).unsqueeze(0).to(ks.dtype)
                ki = ks.transpose(0, 1).unsqueeze(0)
                vi = vs.transpose(0, 1).unsqueeze(0)
                if logit_cap == 0.0 and sinks_req is None:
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
                else:
                    if e == 1:
                        mask = None
                    else:
                        causal = torch.arange(p + e, device=q.device)[None, :] <= (
                            p + torch.arange(e, device=q.device)
                        )[:, None]
                        mask = causal.view(1, 1, e, p + e)
                    o = _exact_sdpa_with_mods(
                        qi, ki, vi, self.scale, attn_mask=mask, logit_cap=logit_cap, sinks=sinks_req, out_dtype=q.dtype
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
        *,
        logit_cap: float = 0.0,
        sinks: torch.Tensor | None = None,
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
            sinks_req = _slice_sinks_for_range(sinks, start, start + e)

            if p == 0:
                qi = q_cur.transpose(0, 1).unsqueeze(0)
                ki = k_cur.transpose(0, 1).unsqueeze(0)
                vi = v_cur.transpose(0, 1).unsqueeze(0)
                if logit_cap == 0.0 and sinks_req is None:
                    o = F.scaled_dot_product_attention(
                        qi, ki, vi, attn_mask=None, is_causal=True, scale=self.scale, enable_gqa=(Hq != H)
                    )
                else:
                    causal = torch.arange(e, device=q.device)[None, :] <= torch.arange(e, device=q.device)[:, None]
                    o = _exact_sdpa_with_mods(
                        qi, ki, vi, self.scale, attn_mask=causal.view(1, 1, e, e),
                        logit_cap=logit_cap, sinks=sinks_req, out_dtype=q.dtype,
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
                        q_cur, tk, tv, self.scale, causal=False, lse_base="log2",
                        use_flashinfer=False, out_dtype=torch.float32, logit_cap=logit_cap,
                    )
                    if o_acc is None:
                        o_acc, lse_acc = o_t, lse_t
                    else:
                        assert lse_acc is not None
                        o_acc, lse_acc = _merge_attn_states_with_lse(
                            o_acc, lse_acc, o_t, lse_t, lse_base="log2", use_flashinfer=False
                        )
                o_c, lse_c = _tile_attn_with_lse(
                    q_cur, k_cur, v_cur, self.scale, causal=True, lse_base="log2",
                    use_flashinfer=False, out_dtype=torch.float32, logit_cap=logit_cap,
                )
                assert o_acc is not None and lse_acc is not None
                o_final, lse_final = _merge_attn_states_with_lse(
                    o_acc, lse_acc, o_c, lse_c, lse_base="log2", use_flashinfer=False
                )
                if sinks_req is not None:
                    o_final = _apply_sinks_to_merged(o_final, lse_final, sinks_req, lse_base="log2")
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
        del output_scale, output_block_scale
        if attn_metadata is None:
            if output is None:
                return torch.empty_like(query)
            return output

        Hq, H, D = self.num_heads, self.num_kv_heads, self.head_size
        n_toks = int(attn_metadata.num_actual_tokens)

        q3 = query[:n_toks].reshape(n_toks, Hq, D)
        k3 = key[:n_toks].reshape(n_toks, H, D)
        v3 = value[:n_toks].reshape(n_toks, H, D)

        if self.sliding_window is not None:
            res = self._forward_swa(layer, q3, k3, v3, kv_cache, attn_metadata)
        else:
            l = self._resolve_layer_idx(layer)
            logit_cap = self._resolve_logit_cap(layer)
            sinks = self._resolve_sinks(layer)
            if attn_metadata.is_decode:
                res = self._forward_decode_segment(
                    l, q3, k3, v3, attn_metadata, logit_cap=logit_cap, sinks=sinks
                )
            elif attn_metadata.is_mixed:
                split = int(attn_metadata.prefill_token_offset)
                sinks_dec = _slice_sinks_for_range(sinks, 0, split)
                sinks_pref = _slice_sinks_for_range(sinks, split, n_toks)
                out_dec = self._forward_decode_segment(
                    l, q3[:split], k3[:split], v3[:split], attn_metadata,
                    logit_cap=logit_cap, sinks=sinks_dec,
                )
                out_pref = self._forward_prefill_segment(
                    l, q3[split:], k3[split:], v3[split:], attn_metadata,
                    logit_cap=logit_cap, sinks=sinks_pref,
                )
                res = torch.cat([out_dec, out_pref], dim=0)
            else:
                res = self._forward_prefill_segment(
                    l, q3, k3, v3, attn_metadata, logit_cap=logit_cap, sinks=sinks
                )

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
        # Must match AttentionBackendEnum.CUSTOM used by `oasiskv.integrations.vllm.register()`
        # (opt-in via OASISKV_REGISTER_CUSTOM_BACKEND=1).
        return "CUSTOM"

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

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_logits_soft_cap(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER
