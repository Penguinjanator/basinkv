"""Zero-fork vLLM V1 `KVConnectorBase_V1` backed by OasisKV's compressed `OKVP1` cache.

Allows ANY unmodified vLLM V1 server (v0.8 - v0.11+) to use OasisKV's Tier-2 (DDR5 RAM LRU)
and Tier-3 (4 KB-aligned NVMe `OKVP1` with CRC32) compressed prefix cache using `WHT-INT4`
(~4x smaller than BF16, ~2x smaller than INT8), `INT8`, or lossless (`none`) compression:

    vllm serve <MODEL> \
      --kv-transfer-config '{
        "kv_connector": "OasisKVConnector",
        "kv_connector_module_path": "integrations.vllm.oasiskv_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "cache_mode": "mixed",
          "pcie_quant": "wht_int4",
          "prefix_cache_dir": "/nvme/oasiskv_cache",
          "prefix_cache_ram_gb": 16,
          "prefix_cache_nvme_gb": 256
        }
      }'

Inherits the real `vllm.distributed.kv_transfer.kv_connector.v1.base.KVConnectorBase_V1`
when `vllm` is installed, and falls back to a faithful standalone shim base class when
running unit tests without `vllm` installed.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import enum
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import torch

from oasiskv.pool import _dequantize_int8_per_token, _quantize_int8_per_token
from oasiskv.prefix_cache import (
    CacheTier,
    OasisKVSnapshot,
    OasisPrefixCache,
    PrefixCacheConfig,
    PrefixCacheStats,
    _safe_filename,
    build_config_sig,
    chain_block_hashes,
    config_sig_namespace,
)
from oasiskv.wht_int4_kv import (
    dequantize_wht_int4_per_token,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
)

from .oasiskv_config import OasisVllmConfig

logger = logging.getLogger(__name__)

_NEG_CACHE_MAX_ENTRIES = 4096
_DEFAULT_NVME_RESCAN_COOLDOWN_S = 1.0

try:  # pragma: no cover - inherit real vLLM V1 classes when vllm is installed
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1 as _KVConnectorBase,
        KVConnectorMetadata as _KVConnectorMetadataBase,
        KVConnectorRole as KVConnectorRole,
    )

    try:
        from vllm.v1.metrics.cache_hit_source import CacheHitSource as _CacheHitSource
    except ImportError:
        _CacheHitSource = None

    VLLM_KV_CONNECTOR_AVAILABLE = True
except ImportError:  # standalone mode (no vllm installed)
    VLLM_KV_CONNECTOR_AVAILABLE = False
    _CacheHitSource = None

    class KVConnectorRole(enum.Enum):  # type: ignore[no-redef]
        SCHEDULER = 0
        WORKER = 1

    class _KVConnectorMetadataBase:  # type: ignore[no-redef]
        pass

    class _KVConnectorBase:  # type: ignore[no-redef]
        """Minimal standalone stand-in for `vllm...KVConnectorBase_V1`."""

        def __init__(
            self,
            vllm_config: Any,
            role: KVConnectorRole,
            kv_cache_config: Any = None,
        ) -> None:
            self._connector_metadata: _KVConnectorMetadataBase | None = None
            self._vllm_config = vllm_config
            self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
            self._kv_cache_config = kv_cache_config
            self._kv_cache_manager = None
            self._role = role

        @property
        def role(self) -> KVConnectorRole:
            return self._role

        def bind_connector_metadata(self, connector_metadata: _KVConnectorMetadataBase) -> None:
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

        def _get_connector_metadata(self) -> _KVConnectorMetadataBase:
            assert self._connector_metadata is not None, "connector_metadata is not bound"
            return self._connector_metadata

        def has_connector_metadata(self) -> bool:
            return self._connector_metadata is not None


# Process-local registry so an in-process SCHEDULER + WORKER pair sharing the same
# configuration automatically shares the exact same `OasisPrefixCache` RAM LRU & NVMe index.
_SHARED_CACHE_LOCK = threading.Lock()
_SHARED_CACHES: dict[tuple[Any, ...], OasisPrefixCache] = {}


def _cache_registry_key(pc_cfg: PrefixCacheConfig, rank_key: tuple[int, int, int, int]) -> tuple[Any, ...]:
    nvme_resolved = str(Path(pc_cfg.nvme_dir).resolve()) if pc_cfg.nvme_dir is not None else None
    return (
        pc_cfg.cache_mode,
        nvme_resolved,
        int(pc_cfg.ram_budget_bytes),
        int(pc_cfg.nvme_budget_bytes),
        bool(pc_cfg.verify_crc),
        bool(pc_cfg.fsync_nvme),
        rank_key,
    )


def _get_or_create_shared_cache(
    pc_cfg: PrefixCacheConfig, rank_key: tuple[int, int, int, int]
) -> OasisPrefixCache:
    key = _cache_registry_key(pc_cfg, rank_key)
    with _SHARED_CACHE_LOCK:
        cache = _SHARED_CACHES.get(key)
        if cache is None:
            cache = OasisPrefixCache(pc_cfg)
            _SHARED_CACHES[key] = cache
        return cache


def clear_shared_connector_caches() -> None:
    """Clear the process-local shared `OasisPrefixCache` registry (useful in tests / restart simulation)."""
    with _SHARED_CACHE_LOCK:
        _SHARED_CACHES.clear()


@dataclass
class OasisLoadReqMeta:
    """Scheduler -> Worker instruction to restore `matched_tokens` into `block_ids`."""

    req_id: str
    cache_key: str
    matched_tokens: int
    matched_blocks: int
    block_ids: list[int]
    tier: CacheTier = "ram"
    start_block_idx: int = 0
    is_async: bool = False
    token_ids: list[int] = field(default_factory=list)
    failed: bool = False


@dataclass
class OasisSaveReqMeta:
    """Scheduler -> Worker instruction to compress and persist `[0, num_blocks_to_save)`."""

    req_id: str
    token_ids: list[int]  # length == num_blocks_to_save * block_size
    block_ids: list[int]  # length >= num_blocks_to_save
    num_blocks_to_save: int
    persist_nvme: bool = False


@dataclass
class OasisKVConnectorMetadata(_KVConnectorMetadataBase):
    """Per-step metadata broadcast from Scheduler `OasisKVConnector` to Worker `OasisKVConnector`."""

    loads: list[OasisLoadReqMeta] = field(default_factory=list)
    saves: list[OasisSaveReqMeta] = field(default_factory=list)


@dataclass
class _PendingSchedulerLoad:
    req_id: str
    cache_key: str
    matched_tokens: int
    num_computed_tokens: int
    tier: CacheTier
    is_async: bool
    token_ids: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)


@dataclass
class _TrackedRequest:
    req_id: str
    token_ids: list[int]
    block_ids: list[int]
    num_computed_tokens: int = 0
    saved_blocks: int = 0


def _extract_dtype(vllm_config: Any) -> torch.dtype:
    cache_cfg = getattr(vllm_config, "cache_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    raw = getattr(cache_cfg, "cache_dtype", None)
    if raw in (None, "auto"):
        raw = getattr(model_cfg, "dtype", None)
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if raw.lower() in mapping:
            return mapping[raw.lower()]
    return torch.bfloat16


def _extract_parallel_topology(vllm_config: Any, role: KVConnectorRole) -> tuple[int, int, int, int]:
    """Return `(tp_rank, tp_size, pp_rank, pp_size)`.

    The scheduler process always operates in rank-0 `(tp_rank=0, pp_rank=0)` namespace so it
    can query rank-0's NVMe index; each worker resolves its own TP/PP rank so multi-rank
    workers never collide or overwrite each other's `.okvp1` files.
    """
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = max(1, int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1))
    pp_size = max(1, int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1))
    if role == KVConnectorRole.SCHEDULER:
        return 0, tp_size, 0, pp_size

    tp_rank = getattr(parallel_cfg, "tp_rank", None)
    pp_rank = getattr(parallel_cfg, "pp_rank", None)
    if tp_rank is None or pp_rank is None:
        try:  # pragma: no cover - live distributed vLLM worker
            from vllm.distributed.parallel_state import (
                get_pp_group,
                get_tensor_model_parallel_rank,
            )

            if tp_rank is None:
                tp_rank = int(get_tensor_model_parallel_rank())
            if pp_rank is None:
                pp_rank = int(get_pp_group().rank_in_group)
        except Exception:
            pass

    if tp_rank is None:
        rank_fallback = getattr(parallel_cfg, "rank", 0)
        tp_rank = int(rank_fallback or 0) % tp_size
    if pp_rank is None:
        rank_fallback = getattr(parallel_cfg, "rank", 0)
        pp_rank = (int(rank_fallback or 0) // tp_size) % pp_size
    return int(tp_rank), tp_size, int(pp_rank), pp_size


def _extract_model_geometry(vllm_config: Any, kv_cache_config: Any = None) -> tuple[int, int, int, int, int, str]:
    """Extract `(num_layers, num_q_heads, num_kv_heads, head_dim, block_size, model_id)` from vLLM configs."""
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)

    block_size = int(getattr(cache_cfg, "block_size", 16) or 16)
    tp_size = max(1, int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1))
    model_id = str(getattr(model_cfg, "model", "") or "")

    num_layers: int | None = None
    num_kv_heads: int | None = None
    num_q_heads: int | None = None
    head_dim: int | None = None

    if model_cfg is not None:
        if callable(getattr(model_cfg, "get_num_layers", None)) and parallel_cfg is not None:
            try:
                num_layers = int(model_cfg.get_num_layers(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_num_kv_heads", None)) and parallel_cfg is not None:
            try:
                num_kv_heads = int(model_cfg.get_num_kv_heads(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_num_attention_heads", None)) and parallel_cfg is not None:
            try:
                num_q_heads = int(model_cfg.get_num_attention_heads(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_head_size", None)):
            try:
                head_dim = int(model_cfg.get_head_size())
            except Exception:
                pass

    if kv_cache_config is not None and hasattr(kv_cache_config, "kv_cache_groups"):
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
        if len(groups) > 1:
            raise ValueError(
                f"OasisKVConnector supports single-group KV caches only (got {len(groups)} KV cache groups); "
                "hybrid multi-group models require SupportsHMA."
            )
        if groups:
            g0 = groups[0]
            spec = getattr(g0, "kv_cache_spec", None)
            layer_names = getattr(g0, "layer_names", None)
            if num_layers is None and layer_names:
                num_layers = len(layer_names)
            if spec is not None:
                if num_kv_heads is None and hasattr(spec, "num_kv_heads"):
                    num_kv_heads = int(spec.num_kv_heads)
                if head_dim is None and hasattr(spec, "head_size"):
                    head_dim = int(spec.head_size)
                if hasattr(spec, "block_size"):
                    block_size = int(spec.block_size)

    if num_layers is None:
        num_layers = int(
            getattr(model_cfg, "num_layers", None)
            or getattr(hf_cfg, "num_hidden_layers", None)
            or 1
        )
    if num_kv_heads is None:
        raw_hkv = (
            getattr(model_cfg, "num_kv_heads", None)
            or getattr(hf_cfg, "num_key_value_heads", None)
            or getattr(hf_cfg, "num_attention_heads", None)
            or 1
        )
        num_kv_heads = max(1, int(raw_hkv) // tp_size) if int(raw_hkv) >= tp_size else int(raw_hkv)
    if num_q_heads is None:
        raw_hq = (
            getattr(model_cfg, "num_q_heads", None)
            or getattr(hf_cfg, "num_attention_heads", None)
            or num_kv_heads
        )
        num_q_heads = max(num_kv_heads, int(raw_hq) // tp_size) if int(raw_hq) >= tp_size else int(raw_hq)
    if head_dim is None:
        head_dim = int(
            getattr(model_cfg, "head_size", None)
            or getattr(model_cfg, "head_dim", None)
            or getattr(hf_cfg, "head_dim", None)
            or 128
        )

    return num_layers, num_q_heads, num_kv_heads, head_dim, block_size, model_id


def _normalize_block_ids(blocks: Any) -> list[int]:
    """Extract flat `list[int]` block IDs from vLLM's `KVCacheBlocks` or single-group list/tuple.

    Validates single KV cache group (L1): raises `ValueError` if multiple KV cache groups are
    supplied instead of silently dropping groups `1..N-1`.
    """
    if blocks is None:
        return []
    if hasattr(blocks, "get_block_ids"):
        raw = blocks.get_block_ids()
    else:
        raw = blocks
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
        if len(raw) > 1:
            raise ValueError(
                f"OasisKVConnector supports single-group KV caches only (got {len(raw)} KV cache groups); "
                "hybrid multi-group KV caches require SupportsHMA."
            )
        return [int(b) for b in raw[0]]
    return [int(b) for b in raw]


def _split_and_detect_kv_layer(
    kv_layer: Any,
    *,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    layout_hint: str,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Return `(k_buf, v_buf, layout)` where `layout` is `'NHD'` `(P, B, H, D)` or `'HND'` `(P, H, B, D)`."""
    if isinstance(kv_layer, (tuple, list)):
        if len(kv_layer) != 2:
            raise ValueError(f"Expected (k_cache, v_cache) tuple of length 2, got len={len(kv_layer)}")
        k_buf, v_buf = kv_layer[0], kv_layer[1]
    elif isinstance(kv_layer, torch.Tensor):
        if kv_layer.ndim == 5:
            if kv_layer.shape[0] == 2:
                k_buf, v_buf = kv_layer[0], kv_layer[1]
            elif kv_layer.shape[1] == 2:
                k_buf, v_buf = kv_layer[:, 0], kv_layer[:, 1]
            else:
                raise ValueError(
                    f"5D kv_layer must have K/V axis of size 2 at dim 0 or 1, got shape {tuple(kv_layer.shape)}"
                )
        else:
            raise ValueError(f"Expected 5D paged KV cache tensor, got shape {tuple(kv_layer.shape)}")
    else:
        raise TypeError(f"Unsupported kv_layer type: {type(kv_layer).__name__}")

    if k_buf.ndim != 4 or v_buf.shape != k_buf.shape:
        raise ValueError(f"Expected matching 4D K/V caches, got K={tuple(k_buf.shape)}, V={tuple(v_buf.shape)}")
    if k_buf.shape[-1] != head_dim:
        raise ValueError(f"kv_layer head_dim ({k_buf.shape[-1]}) != configured head_dim ({head_dim})")

    d1, d2 = int(k_buf.shape[1]), int(k_buf.shape[2])
    if layout_hint == "NHD":
        if d1 != block_size or d2 != num_kv_heads:
            raise ValueError(
                f"kv_layout='NHD' expects (*, {block_size}, {num_kv_heads}, {head_dim}), got {tuple(k_buf.shape)}"
            )
        return k_buf, v_buf, "NHD"
    if layout_hint == "HND":
        if d1 != num_kv_heads or d2 != block_size:
            raise ValueError(
                f"kv_layout='HND' expects (*, {num_kv_heads}, {block_size}, {head_dim}), got {tuple(k_buf.shape)}"
            )
        return k_buf, v_buf, "HND"

    if d1 == block_size and d2 == num_kv_heads:
        return k_buf, v_buf, "NHD"
    if d1 == num_kv_heads and d2 == block_size:
        return k_buf, v_buf, "HND"
    raise ValueError(
        f"Cannot infer NHD/HND layout from kv_layer shape {tuple(k_buf.shape)} "
        f"(expected block_size={block_size}, num_kv_heads={num_kv_heads})"
    )


class OasisKVConnector(_KVConnectorBase):
    """vLLM V1 `KVConnectorBase_V1` backed by `OasisPrefixCache` (`OKVP1`) + `WHT-INT4`/`INT8`.

    - **Scheduler role:** matches block-aligned prefixes via `OasisPrefixCache.match_prefix()`
      against rank-0's namespace, handles preemption/resume block-table replacement, tracks
      allocated blocks in `update_state_after_alloc()`, and emits per-step
      `OasisKVConnectorMetadata(loads, saves)` in `build_connector_meta()`.
    - **Worker role:** loads compressed `OKVP1` snapshots in `start_load_kv()` (dequantizing
      `WHT-INT4` / `INT8` / raw into vLLM's paged KV cache, pipelined per layer via CUDA events
      when on GPU), synchronizes per layer in `wait_for_layer_load()`, extracts + compresses
      layers asynchronously in `save_kv_layer()` (non-blocking pinned D2H on CUDA), and commits
      atomic `OKVP1` snapshots in `wait_for_save()`.
    """

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any = None,
        *,
        prefix_cache: OasisPrefixCache | None = None,
        oasis_vllm_config: OasisVllmConfig | None = None,
        share_process_cache: bool = True,
        nvme_rescan_cooldown_s: float = _DEFAULT_NVME_RESCAN_COOLDOWN_S,
    ) -> None:
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)

        kv_xfer = getattr(vllm_config, "kv_transfer_config", None)
        extra_cfg = getattr(kv_xfer, "kv_connector_extra_config", None) or {}
        if oasis_vllm_config is not None:
            self.oasis_cfg = oasis_vllm_config
        else:
            self.oasis_cfg = OasisVllmConfig.from_sources(extra_cfg)

        self._kv_role = str(getattr(kv_xfer, "kv_role", "kv_both") or "kv_both")
        self._can_read = self._kv_role in ("kv_both", "kv_consumer")
        self._can_write = self._kv_role in ("kv_both", "kv_producer")

        self._tp_rank, self._tp_size, self._pp_rank, self._pp_size = _extract_parallel_topology(
            vllm_config, role
        )
        self._world_size = self._tp_size * self._pp_size
        self._share_process_cache = bool(share_process_cache)

        # Reject RAM-only caching when multi-process workers cannot share RAM with the scheduler.
        multiproc_v1 = (
            VLLM_KV_CONNECTOR_AVAILABLE
            and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1").strip() != "0"
        )
        if self.oasis_cfg.cache_mode == "ram" and (self._world_size > 1 or (multiproc_v1 and not share_process_cache)):
            raise ValueError(
                "OasisKVConnector cache_mode='ram' cannot share worker-local RAM across multi-process "
                f"TP/PP ranks (tp_size={self._tp_size}, pp_size={self._pp_size}) or separate scheduler/worker "
                "processes. Use cache_mode='nvme' or 'mixed' with a shared prefix_cache_dir, or run "
                "single-rank with VLLM_ENABLE_V1_MULTIPROCESSING=0."
            )

        (
            self._num_layers,
            self._num_q_heads,
            self._num_kv_heads,
            self._head_dim,
            self._block_size,
            model_id,
        ) = _extract_model_geometry(vllm_config, kv_cache_config)
        self._kv_dtype = _extract_dtype(vllm_config)
        self._model_id = self.oasis_cfg.prefix_cache_model_id or model_id

        # Connector snapshots store KV layers only (no OasisKV sparse block index), so we fix
        # `index_quant="none"` in the compatibility signature to ensure `slice_blocks()` never
        # looks for sparse index tensors. Include TP/PP topology so ranks never collide (H4).
        self._core_cfg = self.oasis_cfg.to_oasis_config(
            num_layers=self._num_layers,
            num_q_heads=self._num_q_heads,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            kv_dtype=self._kv_dtype,
            batch_size=1,
            block_size=self._block_size,
            index_quant_override="none",
        )
        self._config_sig = build_config_sig(self._core_cfg, model_id=self._model_id)
        self._config_sig["vllm_connector"] = "okvp1_kv_v2"
        self._config_sig["tp_rank"] = self._tp_rank
        self._config_sig["tp_size"] = self._tp_size
        self._config_sig["pp_rank"] = self._pp_rank
        self._config_sig["pp_size"] = self._pp_size
        self._namespace = config_sig_namespace(self._config_sig)

        # Tier-2 RAM LRU + Tier-3 NVMe OKVP1 store (per-rank subdirectory when TP/PP > 1).
        if prefix_cache is not None:
            self.prefix_cache: OasisPrefixCache | None = prefix_cache
        else:
            pc_cfg = self.oasis_cfg.to_prefix_cache_config()
            if pc_cfg is None:
                self.prefix_cache = None
            else:
                if pc_cfg.nvme_dir is not None and self._world_size > 1:
                    pc_cfg = PrefixCacheConfig(
                        ram_budget_bytes=pc_cfg.ram_budget_bytes,
                        nvme_dir=Path(pc_cfg.nvme_dir) / f"tp{self._tp_rank}_pp{self._pp_rank}",
                        nvme_budget_bytes=pc_cfg.nvme_budget_bytes,
                        cache_mode=pc_cfg.cache_mode,
                        verify_crc=pc_cfg.verify_crc,
                        fsync_nvme=pc_cfg.fsync_nvme,
                    )
                rank_key = (self._tp_rank, self._tp_size, self._pp_rank, self._pp_size)
                if share_process_cache:
                    self.prefix_cache = _get_or_create_shared_cache(pc_cfg, rank_key)
                else:
                    self.prefix_cache = OasisPrefixCache(pc_cfg)

        # Cached WHT signs per device (created lazily on first quant/dequant on that device).
        self._wht_signs_by_dev: dict[torch.device, torch.Tensor] = {}

        # Scheduler-side state.
        self._matched_hints: dict[str, _PendingSchedulerLoad] = {}
        self._pending_loads: dict[str, _PendingSchedulerLoad] = {}
        self._tracked_reqs: dict[str, _TrackedRequest] = {}
        self._last_hit_sources: dict[str, tuple[CacheTier, int]] = {}

        # Worker-side state.
        self._registered_kv_caches: dict[str, Any] = {}
        self._layer_name_to_idx: dict[str, int] = {}
        self._layer_load_events: dict[str, tuple[Any, torch.device] | None] = {}
        self._load_stream: Any = None
        self._save_stream: Any = None
        self._pending_save_layers: dict[
            str, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]]
        ] = {}
        self._pending_save_meta: dict[str, OasisSaveReqMeta] = {}
        # Async load completion tracking (H3 & M2): never used for synchronous loads or sends (H1).
        self._inflight_async_recvs: dict[str, tuple[Any, torch.device] | None] = {}
        self._ready_async_recvs: set[str] = set()
        self._failed_load_blocks: set[int] = set()
        self._uncacheable_reqs: set[str] = set()

        # Rate-limited cross-process NVMe discovery & negative lookup cache (M5).
        self._nvme_rescan_cooldown_s = max(0.0, float(nvme_rescan_cooldown_s))
        self._last_nvme_rescan_ts: float = 0.0
        self._last_nvme_dir_mtime_ns: int = self._read_nvme_dir_mtime_ns()
        self._neg_hash_cache: OrderedDict[str, int] = OrderedDict()

        # Pre-seed layer ordering from kv_cache_config if available.
        if kv_cache_config is not None and hasattr(kv_cache_config, "kv_cache_groups"):
            idx = 0
            for group in getattr(kv_cache_config, "kv_cache_groups", None) or []:
                for lname in getattr(group, "layer_names", None) or []:
                    if lname not in self._layer_name_to_idx:
                        self._layer_name_to_idx[lname] = idx
                        idx += 1

    # ------------------------------------------------------------------ metadata / class hooks
    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return True

    @property
    def requires_kv_delivery(self) -> bool:
        # Prefix cache saves are best-effort; a dropped save is merely a future miss.
        return False

    @property
    def cache_mode(self) -> str:
        return self.oasis_cfg.cache_mode

    @property
    def config_sig(self) -> dict[str, Any]:
        return dict(self._config_sig)

    def cache_stats(self) -> PrefixCacheStats | None:
        return self.prefix_cache.stats() if self.prefix_cache is not None else None

    def _get_wht_signs(self, device: torch.device) -> torch.Tensor:
        signs = self._wht_signs_by_dev.get(device)
        if signs is None:
            signs = make_wht_kv_signs(self._head_dim, device=device)
            self._wht_signs_by_dev[device] = signs
        return signs

    def _read_nvme_dir_mtime_ns(self) -> int:
        if self.prefix_cache is None or not self.prefix_cache._nvme_enabled():
            return -1
        nvme_dir = self.prefix_cache.cfg.nvme_dir
        if nvme_dir is None:
            return -1
        try:
            return Path(nvme_dir).stat().st_mtime_ns
        except OSError:
            return -1

    def _record_neg_miss(self, terminal_hash: str, mtime_ns: int) -> None:
        self._neg_hash_cache[terminal_hash] = mtime_ns
        self._neg_hash_cache.move_to_end(terminal_hash)
        while len(self._neg_hash_cache) > _NEG_CACHE_MAX_ENTRIES:
            self._neg_hash_cache.popitem(last=False)

    def _refresh_nvme_miss_if_needed(self, token_ids: Sequence[int]) -> bool:
        """Rate-limited cross-process NVMe discovery on miss (M5).

        Returns True iff the NVMe index was refreshed and the caller should retry `match_prefix`.
        Avoids redundant rescans after self-writes and caches negative lookups while `dir_mtime_ns`
        is unchanged.
        """
        if self.prefix_cache is None or not self.prefix_cache._nvme_enabled():
            return False
        nvme_dir = self.prefix_cache.cfg.nvme_dir
        if nvme_dir is None:
            return False
        nvme_root = Path(nvme_dir)
        try:
            dir_mtime_ns = nvme_root.stat().st_mtime_ns
        except OSError:
            return False

        hashes = chain_block_hashes(token_ids, self._block_size, self._namespace)
        if not hashes:
            return False
        term = hashes[-1]

        now = time.monotonic()
        shared_mtime = getattr(self.prefix_cache, "_vllm_last_mtime_ns", self._last_nvme_dir_mtime_ns)
        if dir_mtime_ns != shared_mtime and dir_mtime_ns != self._last_nvme_dir_mtime_ns:
            self._neg_hash_cache.clear()
            if (now - self._last_nvme_rescan_ts) >= self._nvme_rescan_cooldown_s:
                self._last_nvme_dir_mtime_ns = dir_mtime_ns
                setattr(self.prefix_cache, "_vllm_last_mtime_ns", dir_mtime_ns)
                self._last_nvme_rescan_ts = now
                self.prefix_cache.refresh_nvme_index()
                return True
            return False
        self._last_nvme_dir_mtime_ns = dir_mtime_ns

        # Directory mtime unchanged: fast-path negative lookup cache prevents O(blocks) stat storms.
        if self._neg_hash_cache.get(term) == dir_mtime_ns:
            return False

        # Single O(1) stat on the terminal hash handles coarse filesystem mtime granularity.
        if (nvme_root / _safe_filename(term)).is_file():
            if (now - self._last_nvme_rescan_ts) >= self._nvme_rescan_cooldown_s:
                self._last_nvme_rescan_ts = now
                self.prefix_cache.refresh_nvme_index()
                return True
            return False

        self._record_neg_miss(term, dir_mtime_ns)
        return False

    # ------------------------------------------------------------------ Scheduler-side API
    @staticmethod
    def _is_cacheable_request(request: Any) -> bool:
        """Fail closed for requests whose KV depends on LoRA adapters, multimodal inputs, embeds, or cache salts."""
        if getattr(request, "lora_request", None) is not None:
            return False
        if getattr(request, "cache_salt", None):
            return False
        if getattr(request, "prompt_embeds", None) is not None:
            return False
        for attr in ("mm_features", "mm_inputs", "mm_hashes", "mm_positions", "multi_modal_data", "mm_kwargs"):
            val = getattr(request, attr, None)
            if val is not None and (not isinstance(val, (list, tuple, dict, set)) or len(val) > 0):
                return False
        return True

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Return `(num_new_matched_tokens, load_kv_async)` beyond `num_computed_tokens`.

        Side-effect free with respect to cache eviction; leaves the final token uncached so
        vLLM always runs at least one token forward to emit logits.
        """
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        if not self._is_cacheable_request(request):
            if req_id:
                self._uncacheable_reqs.add(req_id)
            return 0, False

        if self.prefix_cache is None or self.cache_mode == "off" or not self._can_read:
            return 0, False

        prompt_ids = list(getattr(request, "prompt_token_ids", None) or ())
        if len(prompt_ids) <= 1:
            return 0, False
        searchable = prompt_ids[:-1]
        min_blocks = self.oasis_cfg.prefix_cache_min_blocks
        if len(searchable) < min_blocks * self._block_size:
            return 0, False

        hit = self.prefix_cache.match_prefix(searchable, self._config_sig, min_blocks=min_blocks)
        if hit is None and self._refresh_nvme_miss_if_needed(searchable):
            hit = self.prefix_cache.match_prefix(searchable, self._config_sig, min_blocks=min_blocks)
        if hit is None:
            return 0, False

        matched_tokens, cache_key, tier = hit
        if matched_tokens <= int(num_computed_tokens):
            return 0, False

        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        is_async = bool(self.oasis_cfg.async_load)
        self._matched_hints[req_id] = _PendingSchedulerLoad(
            req_id=req_id,
            cache_key=cache_key,
            matched_tokens=matched_tokens,
            num_computed_tokens=int(num_computed_tokens),
            tier=tier,
            is_async=is_async,
            token_ids=list(prompt_ids[:matched_tokens]),
        )
        new_tokens = matched_tokens - int(num_computed_tokens)
        return new_tokens, is_async

    def get_external_cache_hit_sources(
        self,
        request: Any,
        num_external_tokens: int,
    ) -> dict[Any, int]:
        if num_external_tokens <= 0:
            return {}
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        info = self._last_hit_sources.get(req_id)
        tier = info[0] if info is not None else "ram"
        if _CacheHitSource is not None:
            src = _CacheHitSource.DISK if tier == "nvme" else _CacheHitSource.HOST
            return {src: int(num_external_tokens)}
        return {tier: int(num_external_tokens)}

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        """Record allocated block IDs for a request scheduled to load from `OasisPrefixCache`."""
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        if not self._is_cacheable_request(request):
            if req_id:
                self._uncacheable_reqs.add(req_id)
            self._matched_hints.pop(req_id, None)
            return
        hint = self._matched_hints.pop(req_id, None)
        if int(num_external_tokens) <= 0 or hint is None:
            return
        block_ids = _normalize_block_ids(blocks)
        total_matched = hint.num_computed_tokens + int(num_external_tokens)
        hint.matched_tokens = total_matched
        hint.block_ids = block_ids
        if len(hint.token_ids) < total_matched:
            prompt_ids = list(getattr(request, "prompt_token_ids", None) or ())
            hint.token_ids = prompt_ids[:total_matched]
        self._pending_loads[req_id] = hint
        self._last_hit_sources[req_id] = (hint.tier, int(num_external_tokens))

    def _build_load_meta(
        self,
        pending: _PendingSchedulerLoad,
        full_block_ids: list[int] | None = None,
    ) -> OasisLoadReqMeta:
        """Build an `OasisLoadReqMeta`, emitting `failed=True` instead of silently dropping on mismatch (H3)."""
        B = self._block_size
        matched_blocks = pending.matched_tokens // B
        start_blk = pending.num_computed_tokens // B
        need_new_blks = matched_blocks - start_blk
        full_blks = full_block_ids or []

        if need_new_blks <= 0:
            return OasisLoadReqMeta(
                req_id=pending.req_id,
                cache_key=pending.cache_key,
                matched_tokens=0,
                matched_blocks=matched_blocks,
                block_ids=[],
                tier=pending.tier,
                start_block_idx=start_blk,
                is_async=pending.is_async,
                token_ids=list(pending.token_ids),
                failed=True,
            )

        if len(full_blks) >= matched_blocks:
            load_blks = list(full_blks[start_blk:matched_blocks])
        elif len(pending.block_ids) >= matched_blocks:
            load_blks = list(pending.block_ids[start_blk:matched_blocks])
        elif len(pending.block_ids) >= need_new_blks:
            load_blks = list(pending.block_ids[:need_new_blks])
        else:
            # Insufficient blocks allocated: mark failed so worker reports load error + finishes async recv (H3).
            err_blks = list(pending.block_ids) if pending.block_ids else list(full_blks)
            return OasisLoadReqMeta(
                req_id=pending.req_id,
                cache_key=pending.cache_key,
                matched_tokens=matched_blocks * B,
                matched_blocks=matched_blocks,
                block_ids=err_blks,
                tier=pending.tier,
                start_block_idx=start_blk,
                is_async=pending.is_async,
                token_ids=list(pending.token_ids),
                failed=True,
            )

        return OasisLoadReqMeta(
            req_id=pending.req_id,
            cache_key=pending.cache_key,
            matched_tokens=matched_blocks * B,
            matched_blocks=matched_blocks,
            block_ids=load_blks,
            tier=pending.tier,
            start_block_idx=start_blk,
            is_async=pending.is_async,
            token_ids=list(pending.token_ids),
            failed=False,
        )

    def build_connector_meta(self, scheduler_output: Any) -> OasisKVConnectorMetadata:
        """Build per-step load & save metadata for workers and clear per-step scheduler staging."""
        meta = OasisKVConnectorMetadata()
        min_blocks = self.oasis_cfg.prefix_cache_min_blocks
        num_sched_map: dict[str, int] = dict(getattr(scheduler_output, "num_scheduled_tokens", None) or {})

        # 1. Process newly scheduled requests (may carry load, save, or both).
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", None) or []:
            req_id = str(getattr(new_req, "req_id", getattr(new_req, "request_id", "")))
            if req_id in self._uncacheable_reqs or not self._is_cacheable_request(new_req):
                self._uncacheable_reqs.add(req_id)
                self._pending_loads.pop(req_id, None)
                continue
            token_ids = list(getattr(new_req, "prompt_token_ids", None) or ())
            block_ids = _normalize_block_ids(getattr(new_req, "block_ids", None))
            num_computed = int(getattr(new_req, "num_computed_tokens", 0) or 0)
            sched_toks = int(num_sched_map.get(req_id, max(0, len(token_ids) - num_computed)))

            pending = self._pending_loads.pop(req_id, None)
            loaded_blocks = 0
            if pending is not None and pending.matched_tokens > 0:
                if not pending.token_ids and token_ids:
                    pending.token_ids = list(token_ids[: pending.matched_tokens])
                load_meta = self._build_load_meta(pending, full_block_ids=block_ids)
                meta.loads.append(load_meta)
                if not load_meta.failed:
                    loaded_blocks = load_meta.matched_blocks

            tracked = _TrackedRequest(
                req_id=req_id,
                token_ids=token_ids,
                block_ids=list(block_ids),
                num_computed_tokens=num_computed + sched_toks,
                saved_blocks=loaded_blocks,
            )
            self._tracked_reqs[req_id] = tracked
            self._maybe_enqueue_save(meta, tracked, min_blocks)

        # 2. Process cached/continuing requests (chunked prefill completion + preemption resume).
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            self._process_cached_reqs(meta, cached, num_sched_map, min_blocks)

        # 3. Clean up finished request bookkeeping.
        for fin_id in getattr(scheduler_output, "finished_req_ids", None) or ():
            self._tracked_reqs.pop(str(fin_id), None)
            self._matched_hints.pop(str(fin_id), None)
            self._pending_loads.pop(str(fin_id), None)
            self._last_hit_sources.pop(str(fin_id), None)
            self._uncacheable_reqs.discard(str(fin_id))

        # 4. Drain any pending async loads not in scheduled_new_reqs (no-forward async load steps).
        # Never silently drop (H3): emit failed=True if block allocation was incomplete.
        for _req_id, pending in list(self._pending_loads.items()):
            meta.loads.append(self._build_load_meta(pending, full_block_ids=None))
        self._pending_loads.clear()
        return meta

    def _process_cached_reqs(
        self,
        meta: OasisKVConnectorMetadata,
        cached: Any,
        num_sched_map: dict[str, int],
        min_blocks: int,
    ) -> None:
        # Handle both vLLM V1 CachedRequestData (parallel lists) and list-of-objects test fixtures.
        if hasattr(cached, "req_ids"):
            req_ids = list(getattr(cached, "req_ids", None) or ())
            new_blocks_list = list(getattr(cached, "new_block_ids", None) or ())
            num_computed_list = list(getattr(cached, "num_computed_tokens", None) or ())
            resumed_flags = getattr(cached, "resumed_from_preemption", None)
            resumed_id_set = set(str(x) for x in (getattr(cached, "resumed_req_ids", None) or ()))

            for i, raw_id in enumerate(req_ids):
                req_id = str(raw_id)
                tracked = self._tracked_reqs.get(req_id)
                if tracked is None:
                    continue
                is_resumed = (req_id in resumed_id_set) or (
                    resumed_flags is not None and i < len(resumed_flags) and bool(resumed_flags[i])
                )
                if i < len(new_blocks_list) and new_blocks_list[i] is not None:
                    norm_blks = _normalize_block_ids(new_blocks_list[i])
                    if is_resumed:
                        # H2: preemption freed prior blocks; REPLACE with the new block table!
                        tracked.block_ids = norm_blks
                        tracked.saved_blocks = 0
                    else:
                        tracked.block_ids.extend(norm_blks)
                elif is_resumed:
                    tracked.block_ids = []
                    tracked.saved_blocks = 0
                base_comp = int(num_computed_list[i]) if i < len(num_computed_list) else tracked.num_computed_tokens
                tracked.num_computed_tokens = base_comp + int(num_sched_map.get(req_id, 0))
                self._maybe_enqueue_save(meta, tracked, min_blocks)
        elif isinstance(cached, Sequence):
            for item in cached:
                req_id = str(getattr(item, "req_id", getattr(item, "request_id", "")))
                tracked = self._tracked_reqs.get(req_id)
                if tracked is None:
                    continue
                is_resumed = bool(getattr(item, "resumed_from_preemption", False))
                new_blks = getattr(item, "new_block_ids", None)
                if new_blks is not None:
                    norm_blks = _normalize_block_ids(new_blks)
                    if is_resumed:
                        tracked.block_ids = norm_blks
                        tracked.saved_blocks = 0
                    else:
                        tracked.block_ids.extend(norm_blks)
                elif is_resumed:
                    tracked.block_ids = []
                    tracked.saved_blocks = 0
                base_comp = int(getattr(item, "num_computed_tokens", tracked.num_computed_tokens))
                tracked.num_computed_tokens = base_comp + int(num_sched_map.get(req_id, 0))
                self._maybe_enqueue_save(meta, tracked, min_blocks)

    def _maybe_enqueue_save(
        self,
        meta: OasisKVConnectorMetadata,
        tracked: _TrackedRequest,
        min_blocks: int,
    ) -> None:
        if self.prefix_cache is None or self.cache_mode == "off" or not self._can_write:
            return
        B = self._block_size
        prompt_len = len(tracked.token_ids)
        computed_prompt = min(tracked.num_computed_tokens, prompt_len)
        # MEDIUM-2: save once when prompt prefill completes (avoids O(chunks^2) re-saves during chunked prefill).
        if computed_prompt < prompt_len:
            return
        aligned_blocks = min(computed_prompt // B, len(tracked.block_ids))
        if aligned_blocks < min_blocks or aligned_blocks <= tracked.saved_blocks:
            return
        aligned_tokens = aligned_blocks * B
        hit = self.prefix_cache.match_prefix(
            tracked.token_ids[:aligned_tokens],
            self._config_sig,
            min_blocks=min_blocks,
        )
        if hit is not None and hit[0] >= aligned_tokens:
            tracked.saved_blocks = aligned_blocks
            return
        # HIGH-1: in multi-process TP/PP or separate scheduler/worker processes, mixed mode must
        # write-through to NVMe so the scheduler process can discover worker-saved prefixes.
        force_write_through = self.cache_mode == "mixed" and (
            self._world_size > 1 or not self._share_process_cache
        )
        meta.saves.append(
            OasisSaveReqMeta(
                req_id=tracked.req_id,
                token_ids=list(tracked.token_ids[:aligned_tokens]),
                block_ids=list(tracked.block_ids[:aligned_blocks]),
                num_blocks_to_save=aligned_blocks,
                persist_nvme=bool(self.oasis_cfg.persist_nvme) or force_write_through,
            )
        )
        tracked.saved_blocks = aligned_blocks

    def request_finished(
        self,
        request: Any,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        self._tracked_reqs.pop(req_id, None)
        self._matched_hints.pop(req_id, None)
        self._pending_loads.pop(req_id, None)
        self._last_hit_sources.pop(req_id, None)
        self._uncacheable_reqs.discard(req_id)
        return False, None

    # ------------------------------------------------------------------ Worker-side API
    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Register vLLM's per-layer paged KV cache tensors on the worker."""
        self._registered_kv_caches = dict(kv_caches)
        self._layer_name_to_idx = {name: i for i, name in enumerate(kv_caches.keys())}
        self._num_layers = len(kv_caches)

    def _resolve_layer_kv_caches(self, forward_context: Any) -> list[tuple[str, Any]]:
        """Collect ordered `(layer_name, kv_cache)` pairs from `forward_context` or `register_kv_caches`."""
        pairs: list[tuple[str, Any]] = []
        if forward_context is not None:
            no_compile = getattr(forward_context, "no_compile_layers", None)
            if isinstance(no_compile, dict) and no_compile:
                for lname, layer in no_compile.items():
                    kv = getattr(layer, "kv_cache", None)
                    if kv is None:
                        continue
                    if isinstance(kv, list) and len(kv) > 0 and isinstance(kv[0], torch.Tensor):
                        ve = int(getattr(forward_context, "virtual_engine", 0) or 0)
                        kv = kv[ve]
                    pairs.append((lname, kv))
            elif isinstance(getattr(forward_context, "kv_caches", None), dict):
                for lname, kv in forward_context.kv_caches.items():
                    pairs.append((lname, kv))
        if not pairs and self._registered_kv_caches:
            pairs = list(self._registered_kv_caches.items())
        if self._registered_kv_caches:
            # MEDIUM-3: skip unregistered layers (e.g., KV-sharing alias layers) so load/save layer counts stay exact.
            pairs = [(lname, kv) for lname, kv in pairs if lname in self._layer_name_to_idx]
        else:
            for lname, _ in pairs:
                if lname not in self._layer_name_to_idx:
                    self._layer_name_to_idx[lname] = len(self._layer_name_to_idx)
        return pairs

    def _drain_outstanding_load_events(self) -> None:
        """Ensure current CUDA stream waits on any un-awaited layer load events before clearing (H3)."""
        if not self._layer_load_events:
            return
        for item in self._layer_load_events.values():
            if item is not None:
                ev, dev = item
                torch.cuda.current_stream(dev).wait_event(ev)
        self._layer_load_events.clear()

    def _quantize_layer_blocks(
        self,
        k_hbd: torch.Tensor,  # (H, nb, B, D)
        v_hbd: torch.Tensor,  # (H, nb, B, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]:
        """Quantize one layer's `(H, nb, B, D)` K/V blocks on-device and stage D2H.

        On CUDA (M4), runs non-blocking D2H copies into pinned host buffers on a dedicated
        `_save_stream` and returns a `torch.cuda.Event` joined once in `wait_for_save()`,
        avoiding any blocking `.cpu()` sync inside `save_kv_layer()`.
        """
        mode = self.oasis_cfg.pcie_quant
        if mode == "wht_int4":
            signs = self._get_wht_signs(k_hbd.device)
            kq, ks = quantize_wht_int4_per_token(k_hbd, signs)
            vq, vs = quantize_wht_int4_per_token(v_hbd, signs)
        elif mode == "int8":
            kq, ks = _quantize_int8_per_token(k_hbd)
            vq, vs = _quantize_int8_per_token(v_hbd)
        else:
            kq = k_hbd.to(self._kv_dtype).contiguous()
            vq = v_hbd.to(self._kv_dtype).contiguous()
            ks = None
            vs = None

        if kq.device.type != "cuda":
            return (
                kq.contiguous(),
                vq.contiguous(),
                ks.contiguous() if ks is not None else None,
                vs.contiguous() if vs is not None else None,
                None,
            )

        dev = kq.device
        if self._save_stream is None:
            self._save_stream = torch.cuda.Stream(device=dev)
        cur_stream = torch.cuda.current_stream(dev)
        ev_ready = torch.cuda.Event()
        ev_ready.record(cur_stream)

        kq_host = torch.empty(kq.shape, dtype=kq.dtype, pin_memory=True)
        vq_host = torch.empty(vq.shape, dtype=vq.dtype, pin_memory=True)
        ks_host = torch.empty(ks.shape, dtype=ks.dtype, pin_memory=True) if ks is not None else None
        vs_host = torch.empty(vs.shape, dtype=vs.dtype, pin_memory=True) if vs is not None else None

        kq.record_stream(self._save_stream)
        vq.record_stream(self._save_stream)
        if ks is not None:
            ks.record_stream(self._save_stream)
        if vs is not None:
            vs.record_stream(self._save_stream)

        with torch.cuda.stream(self._save_stream):
            self._save_stream.wait_event(ev_ready)
            kq_host.copy_(kq, non_blocking=True)
            vq_host.copy_(vq, non_blocking=True)
            if ks is not None and ks_host is not None:
                ks_host.copy_(ks, non_blocking=True)
            if vs is not None and vs_host is not None:
                vs_host.copy_(vs, non_blocking=True)
            ev_done = torch.cuda.Event()
            ev_done.record(self._save_stream)
        return kq_host, vq_host, ks_host, vs_host, ev_done

    def _dequantize_layer_blocks(
        self,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        ks_src: torch.Tensor | None,
        vs_src: torch.Tensor | None,
        *,
        device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfer compressed layer blocks to `device` and dequantize to `(H, nb, B, D)` `out_dtype`."""
        k_dev = k_src.to(device=device, non_blocking=True)
        v_dev = v_src.to(device=device, non_blocking=True)
        mode = self.oasis_cfg.pcie_quant
        if mode == "wht_int4":
            assert ks_src is not None and vs_src is not None
            ks_dev = ks_src.to(device=device, non_blocking=True)
            vs_dev = vs_src.to(device=device, non_blocking=True)
            signs = self._get_wht_signs(device)
            return (
                dequantize_wht_int4_per_token(k_dev, ks_dev, signs, out_dtype),
                dequantize_wht_int4_per_token(v_dev, vs_dev, signs, out_dtype),
            )
        if mode == "int8":
            assert ks_src is not None and vs_src is not None
            ks_dev = ks_src.to(device=device, non_blocking=True)
            vs_dev = vs_src.to(device=device, non_blocking=True)
            return (
                _dequantize_int8_per_token(k_dev, ks_dev, out_dtype),
                _dequantize_int8_per_token(v_dev, vs_dev, out_dtype),
            )
        return k_dev.to(out_dtype), v_dev.to(out_dtype)

    def _resolve_worker_snapshot(self, req_meta: OasisLoadReqMeta) -> OasisKVSnapshot:
        """Fetch the rank-local `OasisKVSnapshot` for `req_meta` (resolving TP/PP rank key if needed)."""
        assert self.prefix_cache is not None
        key = req_meta.cache_key
        if (self._tp_rank, self._pp_rank) != (0, 0):
            if len(req_meta.token_ids) < req_meta.matched_tokens:
                raise ValueError(
                    f"Non-zero rank (tp={self._tp_rank}, pp={self._pp_rank}) load requires token_ids "
                    f"(got {len(req_meta.token_ids)} < {req_meta.matched_tokens})"
                )
            toks = req_meta.token_ids[: req_meta.matched_tokens]
            hit = self.prefix_cache.match_prefix(toks, self._config_sig, min_blocks=1)
            if hit is None and self._refresh_nvme_miss_if_needed(toks):
                hit = self.prefix_cache.match_prefix(toks, self._config_sig, min_blocks=1)
            if hit is None or hit[0] < req_meta.matched_tokens:
                raise FileNotFoundError(
                    f"Rank (tp={self._tp_rank}, pp={self._pp_rank}) missing prefix shard for req {req_meta.req_id!r}"
                )
            key = hit[1]

        snap = self.prefix_cache.get(key)
        if snap is None:
            raise FileNotFoundError(f"Prefix cache key {key!r} evicted before load")
        snap.validate_compatible(self._config_sig)
        if snap.n_blocks < req_meta.matched_blocks:
            raise ValueError(
                f"Snapshot {key!r} has {snap.n_blocks} blocks < needed {req_meta.matched_blocks}"
            )
        if snap.n_blocks > req_meta.matched_blocks:
            snap = snap.slice_blocks(req_meta.matched_blocks)
        return snap

    @torch.no_grad()
    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        """Load matched `OKVP1` prefixes from `OasisPrefixCache` into vLLM's paged KV buffers."""
        # H3: never drop an un-awaited CUDA event from a prior no-forward step before clearing.
        self._drain_outstanding_load_events()
        self._failed_load_blocks.clear()
        if not self.has_connector_metadata() or self.prefix_cache is None or self.cache_mode == "off":
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, OasisKVConnectorMetadata)
        if not meta.loads:
            return

        # Handle scheduler-flagged failed loads first so async waiters never hang (H3).
        active_loads: list[OasisLoadReqMeta] = []
        for req_meta in meta.loads:
            if req_meta.failed:
                self._failed_load_blocks.update(req_meta.block_ids)
                if req_meta.is_async:
                    self._ready_async_recvs.add(req_meta.req_id)
            else:
                active_loads.append(req_meta)

        if not active_loads:
            return

        layer_pairs = self._resolve_layer_kv_caches(forward_context)
        if not layer_pairs:
            logger.warning("OasisKVConnector.start_load_kv: no KV caches found in forward_context or registry")
            for req_meta in active_loads:
                self._failed_load_blocks.update(req_meta.block_ids)
                if req_meta.is_async:
                    self._ready_async_recvs.add(req_meta.req_id)
            return

        loaded_snaps: list[tuple[OasisLoadReqMeta, OasisKVSnapshot]] = []
        for req_meta in active_loads:
            try:
                snap = self._resolve_worker_snapshot(req_meta)
                loaded_snaps.append((req_meta, snap))
            except Exception as exc:
                logger.warning("OasisKVConnector load failed for req %s: %s", req_meta.req_id, exc)
                self._failed_load_blocks.update(req_meta.block_ids)
                if req_meta.is_async:
                    self._ready_async_recvs.add(req_meta.req_id)

        if not loaded_snaps:
            return

        first_k, _, _ = _split_and_detect_kv_layer(
            layer_pairs[0][1],
            block_size=self._block_size,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            layout_hint=self.oasis_cfg.kv_layout,
        )
        use_cuda = first_k.device.type == "cuda"
        if use_cuda and self._load_stream is None:
            self._load_stream = torch.cuda.Stream(device=first_k.device)

        def _load_one_layer(l_idx: int, kv_layer: Any) -> None:
            k_buf, v_buf, layout = _split_and_detect_kv_layer(
                kv_layer,
                block_size=self._block_size,
                num_kv_heads=self._num_kv_heads,
                head_dim=self._head_dim,
                layout_hint=self.oasis_cfg.kv_layout,
            )
            dev = k_buf.device
            out_dtype = k_buf.dtype
            for req_meta, snap in loaded_snaps:
                sb = req_meta.start_block_idx
                eb = req_meta.matched_blocks
                if sb >= eb:
                    continue
                target_block_ids = req_meta.block_ids
                if len(target_block_ids) != (eb - sb):
                    target_block_ids = req_meta.block_ids[sb:eb]
                blk_t = torch.tensor(target_block_ids, dtype=torch.int64, device=dev)
                k_hbd, v_hbd = self._dequantize_layer_blocks(
                    snap.host_k[l_idx, :, sb:eb],
                    snap.host_v[l_idx, :, sb:eb],
                    snap.host_k_scale[l_idx, :, sb:eb] if snap.host_k_scale is not None else None,
                    snap.host_v_scale[l_idx, :, sb:eb] if snap.host_v_scale is not None else None,
                    device=dev,
                    out_dtype=out_dtype,
                )
                if layout == "NHD":
                    k_buf[blk_t] = k_hbd.permute(1, 2, 0, 3)
                    v_buf[blk_t] = v_hbd.permute(1, 2, 0, 3)
                else:
                    k_buf[blk_t] = k_hbd.permute(1, 0, 2, 3)
                    v_buf[blk_t] = v_hbd.permute(1, 0, 2, 3)

        try:
            if use_cuda and self._load_stream is not None:
                cur_stream = torch.cuda.current_stream(first_k.device)
                self._load_stream.wait_stream(cur_stream)
                for lname, kv_layer in layer_pairs:
                    # M1: look up snapshot layer index via `_layer_name_to_idx[lname]`, never enumerate position.
                    l_idx = self._layer_name_to_idx[lname]
                    with torch.cuda.stream(self._load_stream):
                        _load_one_layer(l_idx, kv_layer)
                        ev = torch.cuda.Event()
                        ev.record(self._load_stream)
                        self._layer_load_events[lname] = (ev, first_k.device)
                # H3 & M2: record completion event for async loads only; poll ev.query() in get_finished().
                async_reqs = [req_meta.req_id for req_meta, _ in loaded_snaps if req_meta.is_async]
                if async_reqs:
                    with torch.cuda.stream(self._load_stream):
                        req_done_ev = torch.cuda.Event()
                        req_done_ev.record(self._load_stream)
                    for rid in async_reqs:
                        self._inflight_async_recvs[rid] = (req_done_ev, first_k.device)
            else:
                for lname, kv_layer in layer_pairs:
                    l_idx = self._layer_name_to_idx[lname]
                    _load_one_layer(l_idx, kv_layer)
                    self._layer_load_events[lname] = None
                for req_meta, _ in loaded_snaps:
                    if req_meta.is_async:
                        # Synchronous completion on CPU: mark ready for next get_finished() poll.
                        self._inflight_async_recvs[req_meta.req_id] = None
        except Exception as exc:
            logger.warning("OasisKVConnector KV copy failed during start_load_kv: %s", exc)
            for req_meta, _ in loaded_snaps:
                self._failed_load_blocks.update(req_meta.block_ids)
                if req_meta.is_async:
                    self._inflight_async_recvs.pop(req_meta.req_id, None)
                    self._ready_async_recvs.add(req_meta.req_id)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Ensure layer `layer_name`'s KV blocks have finished loading before attention runs."""
        item = self._layer_load_events.pop(layer_name, None)
        if item is not None:
            ev, dev = item
            torch.cuda.current_stream(dev).wait_event(ev)

    @torch.no_grad()
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        """Extract & compress `layer_name`'s KV blocks for every request scheduled to save."""
        del attn_metadata, kwargs
        if not self.has_connector_metadata() or self.prefix_cache is None or self.cache_mode == "off":
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, OasisKVConnectorMetadata)
        if not meta.saves:
            return

        if self._registered_kv_caches and layer_name not in self._layer_name_to_idx:
            # MEDIUM-3: skip unregistered KV-sharing alias layers so expected_layers stays exact.
            return
        if layer_name not in self._layer_name_to_idx:
            self._layer_name_to_idx[layer_name] = len(self._layer_name_to_idx)
        l_idx = self._layer_name_to_idx[layer_name]

        k_buf, v_buf, layout = _split_and_detect_kv_layer(
            kv_layer,
            block_size=self._block_size,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            layout_hint=self.oasis_cfg.kv_layout,
        )
        dev = k_buf.device

        for req_meta in meta.saves:
            blk_ids = req_meta.block_ids[: req_meta.num_blocks_to_save]
            blk_t = torch.tensor(blk_ids, dtype=torch.int64, device=dev)
            k_sel = k_buf[blk_t]
            v_sel = v_buf[blk_t]
            if layout == "NHD":
                k_hbd = k_sel.permute(2, 0, 1, 3).contiguous()
                v_hbd = v_sel.permute(2, 0, 1, 3).contiguous()
            else:
                k_hbd = k_sel.permute(1, 0, 2, 3).contiguous()
                v_hbd = v_sel.permute(1, 0, 2, 3).contiguous()

            quant_tuple = self._quantize_layer_blocks(k_hbd, v_hbd)
            self._pending_save_layers.setdefault(req_meta.req_id, {})[l_idx] = quant_tuple
            self._pending_save_meta[req_meta.req_id] = req_meta

    @torch.no_grad()
    def wait_for_save(self) -> None:
        """Join async D2H save events, assemble compressed `OasisKVSnapshot`s, and commit to cache.

        Best-effort (M3): logs and swallows transient I/O or capacity errors instead of crashing
        the engine step. Never populates `finished_sending` (H1).
        """
        if not self._pending_save_layers or self.prefix_cache is None or self.cache_mode == "off":
            self._pending_save_layers.clear()
            self._pending_save_meta.clear()
            return

        expected_layers = max(self._num_layers, len(self._layer_name_to_idx))
        for req_id, layer_map in list(self._pending_save_layers.items()):
            req_meta = self._pending_save_meta.pop(req_id, None)
            if req_meta is None:
                continue
            try:
                if len(layer_map) < expected_layers:
                    logger.warning(
                        "OasisKVConnector.wait_for_save: req %s collected %d/%d layers; skipping incomplete snapshot",
                        req_id,
                        len(layer_map),
                        expected_layers,
                    )
                    continue
                ordered = [layer_map[l] for l in range(expected_layers)]
                # M4: synchronize async CUDA D2H events once before touching pinned host tensors.
                for item in ordered:
                    ev_done = item[4]
                    if ev_done is not None:
                        ev_done.synchronize()
                host_k = torch.stack([t[0] for t in ordered], dim=0).contiguous()
                host_v = torch.stack([t[1] for t in ordered], dim=0).contiguous()
                has_scales = ordered[0][2] is not None
                host_ks = torch.stack([t[2] for t in ordered], dim=0).contiguous() if has_scales else None
                host_vs = torch.stack([t[3] for t in ordered], dim=0).contiguous() if has_scales else None

                seq_len = req_meta.num_blocks_to_save * self._block_size
                snap = OasisKVSnapshot(
                    key="",
                    seq_len=seq_len,
                    n_blocks=req_meta.num_blocks_to_save,
                    config_sig=dict(self._config_sig),
                    host_k=host_k,
                    host_v=host_v,
                    host_k_scale=host_ks,
                    host_v_scale=host_vs,
                    index_tensors={},
                    kind="prefix",
                )
                self.prefix_cache.put_prefix(
                    req_meta.token_ids[:seq_len],
                    snap,
                    persist_nvme=req_meta.persist_nvme,
                )
                # M5: update recorded dir mtime on both self and shared cache so self-writes never trigger rescan.
                self._last_nvme_dir_mtime_ns = self._read_nvme_dir_mtime_ns()
                setattr(self.prefix_cache, "_vllm_last_mtime_ns", self._last_nvme_dir_mtime_ns)
                self._neg_hash_cache.clear()
            except Exception as exc:
                logger.warning("OasisKVConnector.wait_for_save: skipping prefix save for %s: %s", req_id, exc)

        self._pending_save_layers.clear()
        self._pending_save_meta.clear()

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        """Return `(None, finished_recving)` for completed asynchronous loads.

        - H1: `finished_sending` is ALWAYS `None` because `request_finished()` returns `False`.
        - M2: synchronous loads never populate `finished_recving`.
        - H3: CUDA async loads are reported only once their completion event reports `ev.query() == True`.
        """
        del finished_req_ids
        recving: set[str] = set(self._ready_async_recvs)
        self._ready_async_recvs.clear()

        for req_id, item in list(self._inflight_async_recvs.items()):
            if item is None:
                recving.add(req_id)
                self._inflight_async_recvs.pop(req_id, None)
            else:
                ev, _dev = item
                if ev.query():
                    recving.add(req_id)
                    self._inflight_async_recvs.pop(req_id, None)

        return None, (recving or None)

    def get_block_ids_with_load_errors(self) -> set[int]:
        out = set(self._failed_load_blocks)
        self._failed_load_blocks.clear()
        return out

    def reset_cache(self) -> bool:
        if self.prefix_cache is None:
            return False
        with self.prefix_cache._lock:
            for k in list(self.prefix_cache._ram.keys()) + list(self.prefix_cache._nvme.keys()):
                self.prefix_cache.delete(k)
        self._neg_hash_cache.clear()
        self._last_nvme_dir_mtime_ns = self._read_nvme_dir_mtime_ns()
        return True

    def shutdown(self) -> None:
        self._drain_outstanding_load_events()
        self._pending_save_layers.clear()
        self._pending_save_meta.clear()
        self._inflight_async_recvs.clear()
        self._ready_async_recvs.clear()
        self._tracked_reqs.clear()
        self._matched_hints.clear()
        self._pending_loads.clear()
        self._neg_hash_cache.clear()
