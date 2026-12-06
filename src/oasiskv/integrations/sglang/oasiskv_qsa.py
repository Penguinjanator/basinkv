"""Native QSA-Guided BasinKV for SGLang v1.0.0 (`Qwen4-35B-A3B` / `Qwen4ExpModel`).

Keeps SGLang's exact `QSAIndexer` (compressed GPU indexer keys at 640 B/tok BF16
or 320 B/tok FP8 + per-request pending ring), `MambaPool` (30 GDN layers), and
host-staged `PLE` tables completely untouched, while replacing the GPU full-KV
buffer inside `QSATokenToKVPool` with:

1. `OasisQSAFullKVPool`: lazy pinned host INT8 (default for Qwen4) or BF16/FP16
   page pool (`page_size = 64`) addressed by `full_slot // page_size` over
   zero-copy PCIe UVA, paired with a bounded per-request GPU CLOCK hot working
   set (`W = 4,096` tokens = `1,024` 4-token pools = `80 MiB/req` across 10
   QSA layers in BF16) and a single reusable 1-layer GPU prefill scratch.
2. `OasisQSAPagedAllocator`: thin subclass of SGLang's `PagedTokenToKVPoolAllocator`
   that guarantees every page in `free_pages` is backed by a pinned host page
   before any forward kernel executes (zero host sync on decode; lazy
   `MemAvailable`-guarded host growth feeding cleanly into SGLang backpressure).
3. `OasisQSAAttnBackend`: thin subclass of SGLang's `QwenSparseAttnBackend` that
   inherits all indexer metadata, CUDA-graph capture, and MTP wiring unchanged,
   and routes full-KV store/gather through `OasisQSAFullKVPool` + unmodified
   SGLang sparse prefill & FlashAttention varlen / TRTLLM decode kernels.
"""

from __future__ import annotations

import atexit
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import queue
import struct
import sys
import tempfile
import threading
from typing import Any, Sequence
import weakref
import zlib

import torch
import torch.nn.functional as F

from oasiskv.qsa_sglang_cuda import (
    compute_qsa_host_page_layout,
    get_qsa_sglang_cuda_lib,
    ref_dequantize_int8_vec,
    ref_quantize_int8_vec,
)

from .oasiskv_memory_pool import (
    _fit_pow2_superblock_slabs,
    _host_os_reserve_bytes,
    _read_host_mem_available_bytes,
)

logger = logging.getLogger(__name__)

_QSA_MAX_MISS_PER_REQ = 1024

try:  # pragma: no cover - inherit real SGLang bases when installed
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE as _GPU_MEM_TYPE_KV_CACHE
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_fwd_interface_triton,
        sparse_gqa_fwd_interface_triton_ck,
        sparse_gqa_packed_decode_triton,
    )
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend as _QwenSparseAttnBackendBase,
        _TRTLLM_SPARSE_PAGE_SIZE,
        _resolve_flash_attn_varlen_func,
        _resolve_trtllm_sparse_decode,
    )
    from sglang.srt.layers.cp.utils import is_cp_active as _is_cp_active
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        UnquantizedKVCacheMethod as _UnquantizedKVCacheMethod,
    )
    from sglang.srt.mem_cache.allocator.paged import (
        PagedTokenToKVPoolAllocator as _SglangPagedAllocatorBase,
    )
    from sglang.srt.mem_cache.memory_pool import KVCache as _KVCacheBase
    from sglang.srt.utils import is_hip as _is_hip
    _HAS_SGLANG_QSA = True
except ImportError:
    _GPU_MEM_TYPE_KV_CACHE = None
    _QwenSparseAttnBackendBase = object  # type: ignore[misc,assignment]
    _SglangPagedAllocatorBase = object  # type: ignore[misc,assignment]
    _KVCacheBase = object  # type: ignore[misc,assignment]
    _UnquantizedKVCacheMethod = None  # type: ignore[assignment]
    _TRTLLM_SPARSE_PAGE_SIZE = 64
    _resolve_flash_attn_varlen_func = None  # type: ignore[assignment]
    _resolve_trtllm_sparse_decode = None  # type: ignore[assignment]
    sparse_gqa_fwd_interface_triton = None  # type: ignore[assignment]
    sparse_gqa_fwd_interface_triton_ck = None  # type: ignore[assignment]
    sparse_gqa_packed_decode_triton = None  # type: ignore[assignment]
    _is_cp_active = lambda _fb: False  # noqa: E731
    _is_hip = lambda: False  # noqa: E731
    _HAS_SGLANG_QSA = False


@dataclass(frozen=True)
class OasisQSAConfig:
    """Validated BasinKV configuration for native QSA (`Qwen4-Exp`) models."""

    resident_tokens: int = 4096
    pcie_quant: str = "int8"
    host_ram_gb: float | None = None
    compress_ratio: int = 4
    indexer_budget: int = 2048
    initial_host_pages: int = 256
    grow_chunk_pages: int = 512
    cache_mode: str = "off"
    prefix_cache_dir: str | None = None
    prefix_cache_ram_gb: float = 4.0
    prefix_cache_nvme_gb: float = 64.0
    prefix_cache_min_tokens: int = 4096
    prefix_cache_verify_crc: bool = True
    prefix_cache_fsync: bool = True
    prefix_cache_model_id: str = ""

    @property
    def resident_pools(self) -> int:
        return self.resident_tokens // self.compress_ratio


_QSA_KNOWN_KEYS = frozenset({
    "resident_tokens",
    "pcie_quant",
    "host_ram_gb",
    "initial_host_pages",
    "grow_chunk_pages",
    "cache_mode",
    "prefix_cache_dir",
    "prefix_cache_ram_gb",
    "prefix_cache_nvme_gb",
    "prefix_cache_min_tokens",
    "prefix_cache_min_blocks",
    "prefix_cache_verify_crc",
    "prefix_cache_fsync",
    "prefix_cache_model_id",
    # Non-QSA OasisKV keys accepted harmlessly if a user shares one config blob
    "lazy_host_slabs",
    "streaming_prefill",
    "draft_ring_window",
    "draft_ring_sink",
    "sink_blocks",
    "local_blocks",
    "transfer_cap_c",
    "index_quant",
    "quest_alpha",
    "sphere_beta",
    "successor_cofetch",
    "max_draft_tokens",
})


def _parse_bool_flag(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
    raise ValueError(f"{name} must be a boolean, got {val!r}")


def parse_qsa_oasiskv_config(
    config_json: str | None,
    *,
    compress_ratio: int = 4,
    indexer_budget: int = 2048,
) -> OasisQSAConfig:
    """Parse and validate `--oasiskv-config` JSON for native QSA models."""
    extra = json.loads(config_json) if config_json else {}
    if not isinstance(extra, dict):
        raise ValueError(f"--oasiskv-config must be a JSON object, got {type(extra).__name__}")
    unknown = sorted(set(extra.keys()) - _QSA_KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown --oasiskv-config keys for QSA: {unknown}")

    raw_mode = extra.get("cache_mode")
    pc_dir_raw = extra.get("prefix_cache_dir")
    prefix_cache_dir = str(pc_dir_raw) if pc_dir_raw is not None and str(pc_dir_raw).strip() else None
    prefix_cache_ram_gb = float(extra.get("prefix_cache_ram_gb", 4.0))
    prefix_cache_nvme_gb = float(extra.get("prefix_cache_nvme_gb", 64.0))
    if raw_mode is None:
        if prefix_cache_dir is not None:
            cache_mode = "mixed" if prefix_cache_ram_gb > 0 else "nvme"
        elif "prefix_cache_ram_gb" in extra and prefix_cache_ram_gb > 0:
            cache_mode = "ram"
        else:
            cache_mode = "off"
    else:
        cache_mode = str(raw_mode or "off").strip().lower()
    if cache_mode not in ("off", "ram", "nvme", "mixed"):
        raise ValueError(
            f"OasisKV QSA cache_mode must be one of off|ram|nvme|mixed, got {cache_mode!r}."
        )
    if cache_mode in ("ram", "mixed") and prefix_cache_ram_gb <= 0:
        raise ValueError(f"cache_mode={cache_mode!r} requires prefix_cache_ram_gb > 0, got {prefix_cache_ram_gb}")
    if cache_mode in ("nvme", "mixed"):
        if prefix_cache_dir is None:
            raise ValueError(f"cache_mode={cache_mode!r} requires prefix_cache_dir to be set.")
        if prefix_cache_nvme_gb <= 0:
            raise ValueError(f"cache_mode={cache_mode!r} requires prefix_cache_nvme_gb > 0, got {prefix_cache_nvme_gb}")
    prefix_cache_min_tokens = int(
        extra.get("prefix_cache_min_tokens", int(extra.get("prefix_cache_min_blocks", 64)) * 64)
    )
    if prefix_cache_min_tokens < 64:
        raise ValueError(f"prefix_cache_min_tokens must be >= 64, got {prefix_cache_min_tokens}")
    prefix_cache_verify_crc = _parse_bool_flag(
        extra.get("prefix_cache_verify_crc", True), "prefix_cache_verify_crc"
    )
    prefix_cache_fsync = _parse_bool_flag(
        extra.get("prefix_cache_fsync", True), "prefix_cache_fsync"
    )
    prefix_cache_model_id = str(extra.get("prefix_cache_model_id", "") or "")

    pcie_quant = str(extra.get("pcie_quant", "int8") or "int8").strip().lower()
    if pcie_quant not in ("int8", "none"):
        raise ValueError(
            f"OasisKV QSA supports pcie_quant in {{'int8', 'none'}}, got {pcie_quant!r}. "
            "(Keep 'int8' on Qwen4: unnormalized V has 6.1x outliers that degrade 4-bit coding quality.)"
        )

    min_resident = int(indexer_budget) + int(compress_ratio)
    default_resident = max(4096, ((min_resident + 255) // 256) * 256)
    resident_tokens = int(extra.get("resident_tokens", default_resident))
    if resident_tokens < min_resident:
        raise ValueError(
            f"OasisKV QSA resident_tokens ({resident_tokens}) must be >= indexer_budget + compress_ratio "
            f"({min_resident}) so one step's selected pools fit inside the GPU CLOCK working set."
        )
    if resident_tokens % compress_ratio != 0:
        raise ValueError(
            f"OasisKV QSA resident_tokens ({resident_tokens}) must be divisible by compress_ratio ({compress_ratio})."
        )
    if resident_tokens // compress_ratio > 8192:
        raise ValueError(
            f"OasisKV QSA resident_tokens ({resident_tokens}) exceeds max 8,192 CLOCK pools ({8192 * compress_ratio} tokens)."
        )

    host_ram_raw = extra.get("host_ram_gb")
    host_ram_gb = None if host_ram_raw is None else float(host_ram_raw)
    if host_ram_gb is not None and host_ram_gb <= 0:
        raise ValueError(f"host_ram_gb must be positive, got {host_ram_gb}")

    initial_host_pages = max(16, int(extra.get("initial_host_pages", 256)))
    grow_chunk_pages = max(16, int(extra.get("grow_chunk_pages", 512)))

    return OasisQSAConfig(
        resident_tokens=resident_tokens,
        pcie_quant=pcie_quant,
        host_ram_gb=host_ram_gb,
        compress_ratio=int(compress_ratio),
        indexer_budget=int(indexer_budget),
        initial_host_pages=initial_host_pages,
        grow_chunk_pages=grow_chunk_pages,
        cache_mode=cache_mode,
        prefix_cache_dir=prefix_cache_dir,
        prefix_cache_ram_gb=prefix_cache_ram_gb,
        prefix_cache_nvme_gb=prefix_cache_nvme_gb,
        prefix_cache_min_tokens=prefix_cache_min_tokens,
        prefix_cache_verify_crc=prefix_cache_verify_crc,
        prefix_cache_fsync=prefix_cache_fsync,
        prefix_cache_model_id=prefix_cache_model_id,
    )


def estimate_qsa_gpu_fixed_bytes(
    *,
    num_rows: int,
    max_context_len: int,
    num_qsa_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    qsa_cfg: OasisQSAConfig,
) -> int:
    """Fixed GPU bytes consumed by `OasisQSAFullKVPool` (CLOCK hot slabs + tables + scratch)."""
    elem_bytes = torch.empty((), dtype=kv_dtype).element_size()
    hot_kv_bytes = (
        int(num_qsa_layers)
        * int(num_rows)
        * int(qsa_cfg.resident_tokens)
        * 2  # K + V
        * int(num_kv_heads)
        * int(head_dim)
        * elem_bytes
    )
    max_pools = (int(max_context_len) + qsa_cfg.compress_ratio - 1) // qsa_cfg.compress_ratio
    w_pools = qsa_cfg.resident_pools
    table_bytes = int(num_qsa_layers) * int(num_rows) * (
        max_pools * 4 + w_pools * 5 + 4
    )
    miss_bytes = int(num_rows) * _QSA_MAX_MISS_PER_REQ * 16 + int(num_rows) * 4
    # Reserve 1-layer prefill scratch headroom for batched chunked prefill (2x max_context_len).
    prefill_scratch_bytes = (
        2 * int(max_context_len) * 2 * int(num_kv_heads) * int(head_dim) * elem_bytes
    )
    return hot_kv_bytes + table_bytes + miss_bytes + prefill_scratch_bytes


class OasisQSAFullKVPool(_KVCacheBase):
    """Host-offloaded paged full-KV pool with bounded per-request GPU CLOCK hot working set."""

    is_oasiskv: bool = False
    is_oasiskv_qsa: bool = True
    is_quantized_kv_cache: bool = False

    def __init__(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str | torch.device,
        num_rows: int,
        max_context_len: int,
        qsa_cfg: OasisQSAConfig,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: int = 0,
        quant_method: Any = None,
        post_capture_active: bool = False,
    ) -> None:
        if quant_method is not None:
            raise ValueError(
                "OasisKV QSA does not support FP4/quantized GPU KV methods; use --kv-cache-dtype auto (BF16/FP16)."
            )
        if post_capture_active:
            raise ValueError(
                "OasisKV QSA does not support post-capture KV resizing."
            )
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"OasisKV QSA requires BF16 or FP16 full-KV dtype (indexer may still use fp8_e4m3), got {dtype}."
            )
        if page_size <= 0 or page_size % qsa_cfg.compress_ratio != 0:
            raise ValueError(
                f"OasisKV QSA requires page_size divisible by compress_ratio={qsa_cfg.compress_ratio}, got {page_size}."
            )

        dev = torch.device(device)
        if _HAS_SGLANG_QSA and _KVCacheBase is not object:
            super().__init__(
                size=size,
                page_size=page_size,
                dtype=dtype,
                layer_num=layer_num,
                device=str(dev),
                enable_memory_saver=enable_memory_saver,
                start_layer=start_layer,
            )
        else:
            self.size = int(size)
            self.page_size = int(page_size)
            self.dtype = dtype
            self.store_dtype = dtype
            self.layer_num = int(layer_num)
            self.start_layer = int(start_layer)
            self.end_layer = self.start_layer + self.layer_num - 1
            self.device = dev
            self.memory_saver_adapter = None
            self.enable_custom_mem_pool = False
            self.custom_mem_pool = None
            self.mem_usage = 0.0

        self.dev = dev
        self.quant_method = (
            _UnquantizedKVCacheMethod() if _UnquantizedKVCacheMethod is not None else None
        )
        self.head_num = int(head_num)
        self.head_dim = int(head_dim)
        self.num_rows = int(num_rows)
        self.max_context_len = int(max_context_len)
        self.qsa_cfg = qsa_cfg
        self.compress_ratio = int(qsa_cfg.compress_ratio)
        self.W_pools = int(qsa_cfg.resident_pools)
        self.max_pools = (self.max_context_len + self.compress_ratio - 1) // self.compress_ratio
        self.post_capture_active = bool(post_capture_active)

        (
            self.quant_tag,
            self.off_v,
            self.off_ks,
            self.off_vs,
            self.host_page_bytes,
        ) = compute_qsa_host_page_layout(
            page_size=self.page_size,
            num_kv_heads=self.head_num,
            head_dim=self.head_dim,
            kv_dtype=self.dtype,
            pcie_quant=qsa_cfg.pcie_quant,
        )

        # Exact page count [0 .. total_pages] where page 0 is the dummy guard page.
        self.max_pages = 1 + (int(size) // self.page_size)
        self._cuda_lib = get_qsa_sglang_cuda_lib(dev) if dev.type == "cuda" else None
        if dev.type == "cuda" and self._cuda_lib is None:
            raise RuntimeError(
                "OasisQSAFullKVPool on CUDA requires the compiled QSA CUDA extension (nvcc); "
                "refusing to fall back to per-token Python loops on GPU."
            )
        self._pin_memory = dev.type == "cuda" and self._cuda_lib is not None
        self._sm_count = (
            int(torch.cuda.get_device_properties(dev).multi_processor_count)
            if dev.type == "cuda" and torch.cuda.is_available()
            else 1
        )
        self._fill_blocks = min(1024, max(32, 4 * self._sm_count))

        # Host pinned page backing (page 0 is zeroed dummy guard page)
        self._host_superblocks: list[torch.Tensor] = []
        self._sb_page_starts: list[int] = []
        self._cpu_host_pages: list[dict[int, torch.Tensor]] = [
            {} for _ in range(self.layer_num)
        ]
        self.host_page_ptrs = torch.zeros(
            (self.layer_num, self.max_pages), dtype=torch.int64, device=dev
        )
        self.backed_pages: int = 0
        self.host_bytes_allocated: int = 0
        self._host_ram_cap_bytes: int | None = (
            int(qsa_cfg.host_ram_gb * (1024 ** 3))
            if qsa_cfg.host_ram_gb is not None
            else None
        )
        # Coordinated host-RAM peer list (populated when MTP draft pool attaches to target allocator)
        self._host_ram_group: list[OasisQSAFullKVPool] = [self]
        # Allocate dummy page 0 first
        self._alloc_dummy_page0()

        # Bounded per-request GPU CLOCK hot working set
        from contextlib import nullcontext

        _mem_ctx = (
            self.memory_saver_adapter.region(_GPU_MEM_TYPE_KV_CACHE)
            if self.memory_saver_adapter is not None and _GPU_MEM_TYPE_KV_CACHE is not None
            else nullcontext()
        )
        with _mem_ctx:
            self.hot_k = torch.zeros(
                (self.layer_num, self.num_rows, self.W_pools, self.compress_ratio, self.head_num, self.head_dim),
                dtype=self.dtype,
                device=dev,
            )
            self.hot_v = torch.zeros(
                (self.layer_num, self.num_rows, self.W_pools, self.compress_ratio, self.head_num, self.head_dim),
                dtype=self.dtype,
                device=dev,
            )
            self.pool_to_slot = torch.full(
                (self.layer_num, self.num_rows, self.max_pools),
                -1,
                dtype=torch.int32,
                device=dev,
            )
            self.slot_to_pool = torch.full(
                (self.layer_num, self.num_rows, self.W_pools),
                -1,
                dtype=torch.int32,
                device=dev,
            )
            self.ref_bit = torch.zeros(
                (self.layer_num, self.num_rows, self.W_pools),
                dtype=torch.uint8,
                device=dev,
            )
            self.clock_hand = torch.zeros(
                (self.layer_num, self.num_rows),
                dtype=torch.int32,
                device=dev,
            )

        # Static CUDA-graph scratch buffers for CLOCK miss fill, per-launch owner claim,
        # per-request max seq_len (across duplicate speculative rows), and compacted valid top-k.
        self._miss_items = torch.zeros(
            (self.num_rows * _QSA_MAX_MISS_PER_REQ, 4), dtype=torch.int32, device=dev
        )
        self._d_total_misses = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._req_owner = torch.full((self.num_rows,), -1, dtype=torch.int32, device=dev)
        self._req_max_slen = torch.zeros((self.num_rows,), dtype=torch.int32, device=dev)
        init_ctk_elems = max(self.num_rows * 8, 256) * max(int(qsa_cfg.indexer_budget), 2048)
        self._compacted_topk = torch.empty((init_ctk_elems,), dtype=torch.int32, device=dev)
        # Keep any replaced buffers alive so previously captured CUDA graphs never write freed VRAM
        self._retired_compacted_topk: list[torch.Tensor] = []

        # Shared 1-layer GPU prefill scratch (lazily grown, released on decode)
        self._prefill_k: torch.Tensor | None = None
        self._prefill_v: torch.Tensor | None = None
        self._prefill_cap: int = 0
        self._used_bits: torch.Tensor | None = None
        # Ping-pong 2nd scratch slot (total <= 2 * max_context_len) + async prefetch stream
        self._prefill_k_alt: torch.Tensor | None = None
        self._prefill_v_alt: torch.Tensor | None = None
        self._prefill_alt_cap: int = 0
        self._prefetch_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=dev)
            if dev.type == "cuda" and self._cuda_lib is not None
            else None
        )
        self._prefetch_start_events: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._prefetch_stream is not None else []
        )
        self._prefetch_ready_events: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._prefetch_stream is not None else []
        )
        self._prefetch_consumed_events: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._prefetch_stream is not None else []
        )
        self._prefetch_slot_has_consumed: list[bool] = [False, False]
        self._prefetch_pending: tuple[int, int, int] | None = None  # (d_layer, slot, total_k)
        # Bounded SM footprint (~50% SMs, capped at 64 blocks) so async prefetch overlaps cleanly
        # with GDN + MoE GEMMs on main_stream while saturating PCIe Gen5 read bandwidth.
        self._prefetch_blocks: int = min(64, max(16, self._sm_count // 2))

        # Views for any introspection expecting k_buffer / v_buffer lists (zero extra VRAM)
        self.k_buffer = [
            self.hot_k[l].view(-1, self.head_num, self.head_dim)
            for l in range(self.layer_num)
        ]
        self.v_buffer = [
            self.hot_v[l].view(-1, self.head_num, self.head_dim)
            for l in range(self.layer_num)
        ]

        # Track per-layer global->dense mapping if parent wrapper sets model_layer_ids
        self.model_layer_ids: tuple[int, ...] | None = None
        self._global_to_dense: dict[int, int] = {}

        k_b, v_b = self.get_kv_size_bytes()
        self.mem_usage = (k_b + v_b) / (1 << 30)
        logger.info(
            "OasisQSAFullKVPool initialized: layers=%d rows=%d W=%d tok (%d pools) "
            "pcie_quant=%s page_size=%d max_pages=%d GPU_hot=%.2f GiB",
            self.layer_num,
            self.num_rows,
            qsa_cfg.resident_tokens,
            self.W_pools,
            qsa_cfg.pcie_quant,
            self.page_size,
            self.max_pages,
            self.mem_usage,
        )

    def set_model_layer_ids(self, layer_ids: Sequence[int]) -> None:
        self.model_layer_ids = tuple(int(i) for i in layer_ids)
        self._global_to_dense = {gid: i for i, gid in enumerate(self.model_layer_ids)}

    def _dense_layer_idx(self, layer_id: int) -> int:
        if self._global_to_dense:
            if layer_id not in self._global_to_dense:
                raise KeyError(
                    f"Unknown global QSA layer_id={layer_id}; expected one of {self.model_layer_ids}"
                )
            return self._global_to_dense[layer_id]
        idx = int(layer_id) - self.start_layer
        if 0 <= idx < self.layer_num:
            return idx
        raise KeyError(f"Unknown QSA layer_id={layer_id} (layer_num={self.layer_num})")

    def _dense_buffer_idx(self, layer_id: int) -> int:
        idx = int(layer_id) - self.start_layer
        if 0 <= idx < self.layer_num:
            return idx
        if layer_id in self._global_to_dense:
            return self._global_to_dense[layer_id]
        raise KeyError(f"Unknown QSA layer_id={layer_id} (layer_num={self.layer_num})")

    def _alloc_dummy_page0(self) -> None:
        raw = torch.zeros(
            (1, self.layer_num, self.host_page_bytes),
            dtype=torch.uint8,
            pin_memory=self._pin_memory,
        )
        self._host_superblocks.append(raw)
        self._sb_page_starts.append(0)
        if self._cuda_lib is not None:
            base_ptr = self._cuda_lib.get_host_device_pointer(raw)
            ptrs = torch.tensor(
                [base_ptr + l * self.host_page_bytes for l in range(self.layer_num)],
                dtype=torch.int64,
            )
            self.host_page_ptrs[:, 0].copy_(ptrs.to(self.dev))
        else:
            for l in range(self.layer_num):
                self._cpu_host_pages[l][0] = raw[0, l]
        self.backed_pages = 1

    def get_kv_cache_quant_method(self) -> Any:
        return self.quant_method

    def max_growable_host_pages(self, *, check_os_mem: bool = True) -> int:
        """Upper bound on additional host pages permitted under host_ram_gb and (optionally) MemAvailable.

        For a shared target+draft host RAM group, accounts for marginal catch-up cost: pages
        already backed on a peer do not charge that peer again, while growth past a peer's
        backed horizon reserves budget for the peer to catch up in lockstep.
        """
        rem_slots = max(0, self.max_pages - self.backed_pages)
        if rem_slots == 0:
            return 0
        group = self._host_ram_group if self._host_ram_group else [self]
        self_bpp = self.layer_num * self.host_page_bytes
        peers = [(p.backed_pages, p.layer_num * p.host_page_bytes) for p in group if p is not self]
        total_allocated = sum(p.host_bytes_allocated for p in group)

        def _max_k_for_budget(rem_bytes: int) -> int:
            if rem_bytes <= 0:
                return 0
            if not peers:
                return min(rem_slots, rem_bytes // self_bpp)
            lo, hi = 0, rem_slots
            cur_backed = self.backed_pages
            while lo < hi:
                mid = (lo + hi + 1) // 2
                horizon = cur_backed + mid
                cost = mid * self_bpp
                for pb, pbpp in peers:
                    if horizon > pb:
                        cost += (horizon - pb) * pbpp
                if cost <= rem_bytes:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        cap = rem_slots
        if self._host_ram_cap_bytes is not None:
            rem_cap = max(0, self._host_ram_cap_bytes - total_allocated)
            cap = min(cap, _max_k_for_budget(rem_cap))
        if check_os_mem:
            avail = _read_host_mem_available_bytes()
            if avail is not None:
                reserve = _host_os_reserve_bytes()
                usable = max(0, avail - reserve)
                cap = min(cap, _max_k_for_budget(usable))
        return max(0, int(cap))

    def grow_host_pages(self, min_new_pages: int, chunk_pages: int | None = None) -> int:
        """Lazily pin and register `[backed_pages .. backed_pages + actual)` host pages.

        Returns the number of newly backed pages (0 if host RAM cap / max_pages reached).
        """
        if min_new_pages <= 0:
            return 0
        allow = self.max_growable_host_pages()
        if allow < min_new_pages:
            return 0
        default_chunk = max(int(self.qsa_cfg.grow_chunk_pages), min(4096, int(self.backed_pages)))
        target = max(
            int(min_new_pages),
            int(chunk_pages if chunk_pages is not None else default_chunk),
        )
        n_pages = min(target, allow)

        bytes_per_logical_page = self.layer_num * self.host_page_bytes
        # Fit superblock size inside power-of-two PyTorch CachingHostAllocator bucket
        if n_pages > min_new_pages:
            fitted = _fit_pow2_superblock_slabs(n_pages, bytes_per_logical_page)
            if fitted >= min_new_pages:
                n_pages = fitted

        try:
            sb = torch.empty(
                (n_pages, self.layer_num, self.host_page_bytes),
                dtype=torch.uint8,
                pin_memory=self._pin_memory,
            )
        except RuntimeError as exc:
            logger.warning(
                "OasisQSAFullKVPool failed to pin %d pages (%.2f MiB): %s",
                n_pages,
                (n_pages * bytes_per_logical_page) / (1 << 20),
                exc,
            )
            return 0

        start_page = self.backed_pages
        end_page = start_page + n_pages
        self._host_superblocks.append(sb)
        self._sb_page_starts.append(start_page)
        self.host_bytes_allocated += n_pages * bytes_per_logical_page

        if self._cuda_lib is not None:
            base_ptr = self._cuda_lib.get_host_device_pointer(sb)
            # sb layout: [n_pages, layer_num, host_page_bytes]
            p_idx = torch.arange(n_pages, dtype=torch.int64).unsqueeze(0)  # [1, n_pages]
            l_idx = torch.arange(self.layer_num, dtype=torch.int64).unsqueeze(1)  # [L, 1]
            ptrs = base_ptr + (p_idx * self.layer_num + l_idx) * self.host_page_bytes
            self.host_page_ptrs[:, start_page:end_page].copy_(ptrs.to(self.dev))
            # Ensure pointer table update is visible to every CUDA stream (incl. forward_stream).
            torch.cuda.current_stream(self.dev).synchronize()
        else:
            for p_off in range(n_pages):
                pid = start_page + p_off
                for l in range(self.layer_num):
                    self._cpu_host_pages[l][pid] = sb[p_off, l]

        self.backed_pages = end_page
        return n_pages

    def ensure_backed_pages(self, min_pages: int) -> None:
        if min_pages > self.backed_pages:
            need = min_pages - self.backed_pages
            added = self.grow_host_pages(need)
            if self.backed_pages < min_pages:
                raise RuntimeError(
                    f"OasisQSAFullKVPool could not back {min_pages} pages "
                    f"(backed={self.backed_pages}, added={added}, max_pages={self.max_pages})."
                )

    def _locate_host_page(self, pid: int) -> tuple[torch.Tensor, int]:
        if pid < 0 or pid >= self.backed_pages:
            raise IndexError(f"Host page id {pid} out of backed range [0, {self.backed_pages})")
        if len(self._sb_page_starts) != len(self._host_superblocks):
            raise RuntimeError(
                f"Host superblock index mismatch: {len(self._sb_page_starts)} vs {len(self._host_superblocks)}"
            )
        sb_idx = bisect_right(self._sb_page_starts, pid) - 1
        return self._host_superblocks[sb_idx], pid - self._sb_page_starts[sb_idx]

    def snapshot_host_pages(self, page_ids: Sequence[int]) -> torch.Tensor:
        """Copy host pages `[n_pages, layer_num, host_page_bytes]` uint8 on CPU (zero GPU sync)."""
        n = len(page_ids)
        out = torch.empty((n, self.layer_num, self.host_page_bytes), dtype=torch.uint8)
        for i, raw_pid in enumerate(page_ids):
            sb, off = self._locate_host_page(int(raw_pid))
            out[i].copy_(sb[off])
        return out

    def restore_host_pages(self, page_ids: Sequence[int], data: torch.Tensor) -> None:
        """Restore `[n_pages, layer_num, host_page_bytes]` uint8 directly into pinned host slabs."""
        if data.dtype != torch.uint8 or data.shape != (len(page_ids), self.layer_num, self.host_page_bytes):
            raise ValueError(
                f"Invalid host page snapshot shape/dtype: got {tuple(data.shape)} {data.dtype}, "
                f"expected {(len(page_ids), self.layer_num, self.host_page_bytes)} uint8"
            )
        for i, raw_pid in enumerate(page_ids):
            sb, off = self._locate_host_page(int(raw_pid))
            sb[off].copy_(data[i])

    def get_kv_size_bytes(self) -> tuple[int, int]:
        k_bytes = self.hot_k.numel() * self.hot_k.element_size()
        v_bytes = self.hot_v.numel() * self.hot_v.element_size()
        meta_bytes = (
            self.pool_to_slot.numel() * self.pool_to_slot.element_size()
            + self.slot_to_pool.numel() * self.slot_to_pool.element_size()
            + self.ref_bit.numel() * self.ref_bit.element_size()
            + self.clock_hand.numel() * self.clock_hand.element_size()
            + self.host_page_ptrs.numel() * self.host_page_ptrs.element_size()
            + self._miss_items.numel() * self._miss_items.element_size()
            + self._req_owner.numel() * self._req_owner.element_size()
            + self._req_max_slen.numel() * self._req_max_slen.element_size()
            + self._compacted_topk.numel() * self._compacted_topk.element_size()
            + sum(t.numel() * t.element_size() for t in self._retired_compacted_topk)
        )
        return int(k_bytes + meta_bytes), int(v_bytes)

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.k_buffer[self._dense_buffer_idx(layer_id)]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.v_buffer[self._dense_buffer_idx(layer_id)]

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        d = self._dense_buffer_idx(layer_id)
        return self.k_buffer[d], self.v_buffer[d]

    def set_kv_buffer(
        self,
        layer: Any,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Any = None,
        v_scale: Any = None,
    ) -> None:
        layer_id = int(layer.layer_id) if hasattr(layer, "layer_id") else int(layer)
        self.store_tokens_uva(layer_id, loc, cache_k, cache_v)

    def reset_request_rows(self, indices: Sequence[int]) -> None:
        """Reset GPU CLOCK state for retired or newly started request slots."""
        valid = [int(r) for r in indices if 0 <= int(r) < self.num_rows]
        if not valid:
            return
        if len(valid) == 1:
            r = valid[0]
            self.pool_to_slot[:, r, :].fill_(-1)
            self.slot_to_pool[:, r, :].fill_(-1)
            self.ref_bit[:, r, :].zero_()
            self.clock_hand[:, r].zero_()
        else:
            idx = torch.tensor(valid, dtype=torch.long, device=self.dev)
            self.pool_to_slot[:, idx, :] = -1
            self.slot_to_pool[:, idx, :] = -1
            self.ref_bit[:, idx, :] = 0
            self.clock_hand[:, idx] = 0

    def reset_request_rows_tensor(
        self, req_pool_indices: torch.Tensor, positions: Sequence[int]
    ) -> None:
        """Reset GPU CLOCK state for fresh request slots without any GPU->CPU `.item()` sync."""
        if not positions:
            return
        pos_t = torch.tensor(positions, dtype=torch.long, device=req_pool_indices.device)
        idx = req_pool_indices.index_select(0, pos_t).to(device=self.dev, dtype=torch.long)
        idx = idx.clamp(0, self.num_rows - 1)
        self.pool_to_slot[:, idx, :] = -1
        self.slot_to_pool[:, idx, :] = -1
        self.ref_bit[:, idx, :] = 0
        self.clock_hand[:, idx] = 0

    def clear(self) -> None:
        self.pool_to_slot.fill_(-1)
        self.slot_to_pool.fill_(-1)
        self.ref_bit.zero_()
        self.clock_hand.zero_()
        self.release_prefill_scratch()

    def release_prefill_scratch(self) -> None:
        if self._prefetch_stream is not None and (
            self._prefetch_pending is not None
            or self._prefill_k is not None
            or self._prefill_k_alt is not None
        ):
            torch.cuda.current_stream(self.dev).wait_stream(self._prefetch_stream)
            self._prefetch_pending = None
            self._prefetch_slot_has_consumed = [False, False]
        if self._prefill_k is not None:
            self._prefill_k = None
            self._prefill_v = None
            self._prefill_cap = 0
            self._used_bits = None
        if self._prefill_k_alt is not None:
            self._prefill_k_alt = None
            self._prefill_v_alt = None
            self._prefill_alt_cap = 0

    def _release_alt_prefill_scratch(self) -> None:
        if self._prefill_k_alt is not None:
            if self._prefetch_stream is not None:
                torch.cuda.current_stream(self.dev).wait_stream(self._prefetch_stream)
                if self._prefetch_pending is not None and self._prefetch_pending[1] == 1:
                    self._prefetch_pending = None
                self._prefetch_slot_has_consumed[1] = False
            self._prefill_k_alt = None
            self._prefill_v_alt = None
            self._prefill_alt_cap = 0

    def _next_scratch_cap(self, total_k: int) -> int:
        tk = int(total_k)
        if tk <= self.max_context_len:
            floor = min(4096, self.max_context_len)
            eff = max(floor, tk)
            pow2 = 1 << (eff - 1).bit_length()
            return min(self.max_context_len, pow2)
        return tk

    def _get_prefill_scratch_slot(self, slot: int, total_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = int(slot) & 1
        if s == 0:
            if total_k > self.max_context_len and self._prefill_k_alt is not None:
                # Hard VRAM invariant: total scratch across slots <= 2 * max_context_len.
                self._release_alt_prefill_scratch()
            if total_k > self._prefill_cap or self._prefill_k is None or self._prefill_v is None:
                new_cap = self._next_scratch_cap(total_k)
                self._prefill_k = torch.empty(
                    (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
                )
                self._prefill_v = torch.empty(
                    (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
                )
                self._prefill_cap = new_cap
            return self._prefill_k[:total_k], self._prefill_v[:total_k]
        if total_k > self.max_context_len:
            raise ValueError(
                f"Ping-pong alt prefill scratch requires total_k ({total_k}) <= max_context_len ({self.max_context_len})."
            )
        if total_k > self._prefill_alt_cap or self._prefill_k_alt is None or self._prefill_v_alt is None:
            new_cap = self._next_scratch_cap(total_k)
            if self._prefill_cap + new_cap > 2 * self.max_context_len and self._prefill_k is not None:
                # Hard VRAM invariant: total scratch across slots <= 2 * max_context_len.
                if self._prefetch_stream is not None:
                    torch.cuda.current_stream(self.dev).wait_stream(self._prefetch_stream)
                    if self._prefetch_pending is not None and self._prefetch_pending[1] == 0:
                        self._prefetch_pending = None
                    self._prefetch_slot_has_consumed[0] = False
                self._prefill_k = None
                self._prefill_v = None
                self._prefill_cap = 0
            self._prefill_k_alt = torch.empty(
                (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
            )
            self._prefill_v_alt = torch.empty(
                (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
            )
            self._prefill_alt_cap = new_cap
        return self._prefill_k_alt[:total_k], self._prefill_v_alt[:total_k]

    def _get_prefill_scratch(self, total_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_prefill_scratch_slot(0, total_k)

    def _get_used_bits(self, B: int, max_words: int) -> torch.Tensor:
        need = max(int(B), 1) * max(int(max_words), 1)
        if self._used_bits is None or self._used_bits.numel() < need:
            self._used_bits = torch.zeros((max(need, 64),), dtype=torch.int32, device=self.dev)
        return self._used_bits[:need].view(int(B), int(max_words))

    def _get_compacted_topk(self, batch: int, topk: int) -> torch.Tensor:
        need = int(batch) * int(topk)
        if self._compacted_topk.numel() < need:
            if self.dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"OasisQSAFullKVPool compacted_topk capacity ({self._compacted_topk.numel()}) < "
                    f"batch*topk ({need}) during CUDA graph capture."
                )
            # Retain the replaced buffer so previously captured CUDA graphs never touch freed VRAM.
            self._retired_compacted_topk.append(self._compacted_topk)
            self._compacted_topk = torch.empty((need,), dtype=torch.int32, device=self.dev)
        return self._compacted_topk[:need].view(int(batch), int(topk))

    # ------------------------------------------------------------------
    # Host page CPU reference helpers (used when _cuda_lib is None)
    # ------------------------------------------------------------------
    def _cpu_write_token(
        self, d_layer: int, page_id: int, tip: int, k_tok: torch.Tensor, v_tok: torch.Tensor
    ) -> None:
        raw = self._cpu_host_pages[d_layer][page_id]
        H, D = self.head_num, self.head_dim
        if self.quant_tag == 1:
            kq, ks = ref_quantize_int8_vec(k_tok)
            vq, vs = ref_quantize_int8_vec(v_tok)
            k_arr = raw[: self.page_size * H * D].view(torch.int8).view(self.page_size, H, D)
            v_arr = raw[self.off_v : self.off_v + self.page_size * H * D].view(torch.int8).view(self.page_size, H, D)
            ks_arr = raw[self.off_ks : self.off_ks + self.page_size * H * 4].view(torch.float32).view(self.page_size, H)
            vs_arr = raw[self.off_vs : self.off_vs + self.page_size * H * 4].view(torch.float32).view(self.page_size, H)
            k_arr[tip].copy_(kq.cpu())
            v_arr[tip].copy_(vq.cpu())
            ks_arr[tip].copy_(ks.cpu())
            vs_arr[tip].copy_(vs.cpu())
        else:
            eb = torch.empty((), dtype=self.dtype).element_size()
            k_bytes = self.page_size * H * D * eb
            k_arr = raw[:k_bytes].view(self.dtype).view(self.page_size, H, D)
            v_arr = raw[self.off_v : self.off_v + k_bytes].view(self.dtype).view(self.page_size, H, D)
            k_arr[tip].copy_(k_tok.to(self.dtype).cpu())
            v_arr[tip].copy_(v_tok.to(self.dtype).cpu())

    def _cpu_read_token(self, d_layer: int, page_id: int, tip: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self._cpu_host_pages[d_layer][page_id]
        H, D = self.head_num, self.head_dim
        if self.quant_tag == 1:
            k_arr = raw[: self.page_size * H * D].view(torch.int8).view(self.page_size, H, D)
            v_arr = raw[self.off_v : self.off_v + self.page_size * H * D].view(torch.int8).view(self.page_size, H, D)
            ks_arr = raw[self.off_ks : self.off_ks + self.page_size * H * 4].view(torch.float32).view(self.page_size, H)
            vs_arr = raw[self.off_vs : self.off_vs + self.page_size * H * 4].view(torch.float32).view(self.page_size, H)
            k_out = ref_dequantize_int8_vec(k_arr[tip], ks_arr[tip], self.dtype).to(self.dev)
            v_out = ref_dequantize_int8_vec(v_arr[tip], vs_arr[tip], self.dtype).to(self.dev)
            return k_out, v_out
        eb = torch.empty((), dtype=self.dtype).element_size()
        k_bytes = self.page_size * H * D * eb
        k_arr = raw[:k_bytes].view(self.dtype).view(self.page_size, H, D)
        v_arr = raw[self.off_v : self.off_v + k_bytes].view(self.dtype).view(self.page_size, H, D)
        return k_arr[tip].to(self.dev), v_arr[tip].to(self.dev)

    # ------------------------------------------------------------------
    # Core Data-Path Operations (CUDA fast path + exact PyTorch fallback)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def store_tokens_uva(
        self,
        layer_id: int,
        out_cache_loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        req_pool_indices: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Write newly computed `(k, v)` tokens to pinned host pages (+ resident CLOCK slots)."""
        d_layer = self._dense_layer_idx(layer_id)
        k3 = k.reshape(-1, self.head_num, self.head_dim)
        v3 = v.reshape(-1, self.head_num, self.head_dim)
        N = min(int(k3.shape[0]), int(out_cache_loc.shape[0]))
        if N <= 0:
            return
        k3 = k3[:N].to(self.dtype)
        v3 = v3[:N].to(self.dtype)
        loc = out_cache_loc[:N]
        if req_pool_indices is not None and int(req_pool_indices.numel()) < N:
            raise ValueError(
                f"store_tokens_uva requires req_pool_indices numel >= N ({N}), got {req_pool_indices.numel()}"
            )
        if positions is not None and int(positions.numel()) < N:
            raise ValueError(
                f"store_tokens_uva requires positions numel >= N ({N}), got {positions.numel()}"
            )

        if self._cuda_lib is not None and k3.is_cuda:
            self._cuda_lib.store_tokens_uva(
                k3,
                v3,
                loc,
                self.host_page_ptrs,
                layer_idx=d_layer,
                page_size=self.page_size,
                quant_tag=self.quant_tag,
                off_v=self.off_v,
                off_ks=self.off_ks,
                off_vs=self.off_vs,
                req_pool_indices=req_pool_indices[:N] if req_pool_indices is not None else None,
                positions=positions[:N] if positions is not None else None,
                pool_to_slot=self.pool_to_slot[d_layer],
                hot_k=self.hot_k[d_layer],
                hot_v=self.hot_v[d_layer],
                compress_ratio=self.compress_ratio,
            )
            return

        # Exact CPU / PyTorch fallback
        loc_cpu = loc.detach().cpu().tolist()
        r_cpu = req_pool_indices[:N].detach().cpu().tolist() if req_pool_indices is not None else None
        pos_cpu = positions[:N].detach().cpu().tolist() if positions is not None else None
        for i in range(N):
            slot = int(loc_cpu[i])
            if slot < self.page_size:
                continue
            pid = slot // self.page_size
            tip = slot % self.page_size
            if 0 <= pid < self.backed_pages:
                self._cpu_write_token(d_layer, pid, tip, k3[i], v3[i])
            if r_cpu is not None and pos_cpu is not None:
                r = int(r_cpu[i])
                pos = int(pos_cpu[i])
                if 0 < r < self.num_rows and pos >= 0:
                    p = pos // self.compress_ratio
                    c = pos % self.compress_ratio
                    if p < self.max_pools:
                        hslot = int(self.pool_to_slot[d_layer, r, p].item())
                        if 0 <= hslot < self.W_pools:
                            self.hot_k[d_layer, r, hslot, c].copy_(k3[i])
                            self.hot_v[d_layer, r, hslot, c].copy_(v3[i])

    def _copy_current_chunk_into_scratch(
        self,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        extend_lens: Sequence[int],
        sequence_lens: Sequence[int],
        prefix_lens: Sequence[int],
    ) -> None:
        k_c = k_chunk.reshape(-1, self.head_num, self.head_dim)
        v_c = v_chunk.reshape(-1, self.head_num, self.head_dim)
        if k_c.dtype != self.dtype:
            k_c = k_c.to(self.dtype)
        if v_c.dtype != self.dtype:
            v_c = v_c.to(self.dtype)
        q_off = 0
        k_off = 0
        for b in range(len(sequence_lens)):
            elen = int(extend_lens[b])
            plen = int(prefix_lens[b])
            if elen > 0:
                packed_k[k_off + plen : k_off + plen + elen].copy_(k_c[q_off : q_off + elen])
                packed_v[k_off + plen : k_off + plen + elen].copy_(v_c[q_off : q_off + elen])
            q_off += elen
            k_off += int(sequence_lens[b])

    @torch.no_grad()
    def start_prefetch_prefill_layer(
        self,
        *,
        layer_id: int,
        slot: int,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        prefix_lens_t: torch.Tensor,
        max_prefix: int,
        total_k: int,
    ) -> bool:
        """Asynchronously reconstruct full prefix `[0..prefix_len)` on `_prefetch_stream`."""
        if (
            self._prefetch_stream is None
            or self._cuda_lib is None
            or max_prefix <= 0
            or total_k <= 0
            or total_k > self.max_context_len
        ):
            return False
        d_layer = self._dense_layer_idx(layer_id)
        s = int(slot) & 1
        if s == 1:
            req_alt_cap = max(self._prefill_alt_cap, self._next_scratch_cap(total_k))
            if self._prefill_cap + req_alt_cap > 2 * self.max_context_len:
                return False
        main_stream = torch.cuda.current_stream(self.dev)

        packed_k, packed_v = self._get_prefill_scratch_slot(s, total_k)
        packed_k.record_stream(self._prefetch_stream)
        packed_v.record_stream(self._prefetch_stream)

        req_i32 = (
            req_indices
            if req_indices.dtype == torch.int32 and req_indices.is_contiguous()
            else req_indices.to(dtype=torch.int32).contiguous()
        )
        cuk_i32 = (
            cu_seqlens_k
            if cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.is_contiguous()
            else cu_seqlens_k.to(dtype=torch.int32).contiguous()
        )
        plen_i32 = (
            prefix_lens_t
            if prefix_lens_t.dtype == torch.int32 and prefix_lens_t.is_contiguous()
            else prefix_lens_t.to(dtype=torch.int32).contiguous()
        )
        req_i32.record_stream(self._prefetch_stream)
        cuk_i32.record_stream(self._prefetch_stream)
        plen_i32.record_stream(self._prefetch_stream)

        # Record AFTER all main_stream allocations/casts (e.g. int64->int32 req_indices) so
        # _prefetch_stream strictly observes initialized inputs and prior store_tokens_uva writes.
        ev_start = self._prefetch_start_events[s]
        ev_start.record(main_stream)

        with torch.cuda.stream(self._prefetch_stream):
            self._prefetch_stream.wait_event(ev_start)
            if self._prefetch_slot_has_consumed[s]:
                self._prefetch_stream.wait_event(self._prefetch_consumed_events[s])
            self._cuda_lib.reconstruct_prefill_dense_uva(
                host_page_ptrs=self.host_page_ptrs,
                layer_idx=d_layer,
                req_to_token=req_to_token,
                req_indices=req_i32,
                cu_seqlens_k=cuk_i32,
                prefix_lens=plen_i32,
                max_prefix=max_prefix,
                out_k=packed_k,
                out_v=packed_v,
                page_size=self.page_size,
                quant_tag=self.quant_tag,
                off_v=self.off_v,
                off_ks=self.off_ks,
                off_vs=self.off_vs,
                max_blocks=self._prefetch_blocks,
            )
            self._prefetch_ready_events[s].record(self._prefetch_stream)

        self._prefetch_pending = (d_layer, s, total_k)
        return True

    @torch.no_grad()
    def finish_prefetched_prefill_layer(
        self,
        *,
        layer_id: int,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        extend_lens: Sequence[int],
        sequence_lens: Sequence[int],
        prefix_lens: Sequence[int],
        output_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Join an in-flight prefetch for `layer_id`, copy current chunk, and return `(k, v, slot)`."""
        if self._prefetch_pending is None or self._prefetch_stream is None:
            return None
        d_layer = self._dense_layer_idx(layer_id)
        pend_layer, s, pend_total_k = self._prefetch_pending
        total_k = int(sum(sequence_lens))
        if pend_layer != d_layer or pend_total_k != total_k:
            torch.cuda.current_stream(self.dev).wait_event(self._prefetch_ready_events[s])
            self._prefetch_pending = None
            return None

        self._prefetch_pending = None
        torch.cuda.current_stream(self.dev).wait_event(self._prefetch_ready_events[s])
        packed_k, packed_v = self._get_prefill_scratch_slot(s, total_k)
        self._copy_current_chunk_into_scratch(
            packed_k, packed_v, k_chunk, v_chunk, extend_lens, sequence_lens, prefix_lens
        )
        if output_dtype != self.dtype:
            return packed_k.to(output_dtype), packed_v.to(output_dtype), s
        return packed_k, packed_v, s

    def mark_prefill_slot_consumed(self, slot: int) -> None:
        if self._prefetch_stream is not None:
            s = int(slot) & 1
            self._prefetch_consumed_events[s].record(torch.cuda.current_stream(self.dev))
            self._prefetch_slot_has_consumed[s] = True

    @torch.no_grad()
    def reconstruct_prefill_layer(
        self,
        *,
        layer_id: int,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        topk_indices: torch.Tensor,
        token_to_batch_idx: torch.Tensor,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        extend_lens: Sequence[int],
        sequence_lens: Sequence[int],
        cu_seqlens_k: torch.Tensor,
        output_dtype: torch.dtype,
        prefix_lens_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct 1-layer `[sum(seq_lens), H_kv, D]` K/V for chunked prefill.

        Reads ONLY prefix pools referenced by `topk_indices` over UVA, then copies
        current-chunk `[prefix_len .. seq_len)` directly from GPU `(k_chunk, v_chunk)`.
        """
        d_layer = self._dense_layer_idx(layer_id)
        total_k = int(sum(sequence_lens))
        prefix_lens = [int(s) - int(e) for s, e in zip(sequence_lens, extend_lens)]
        max_prefix = max(prefix_lens, default=0)
        if self._prefetch_pending is not None and self._prefetch_stream is not None:
            _, pend_s, _ = self._prefetch_pending
            torch.cuda.current_stream(self.dev).wait_event(self._prefetch_ready_events[pend_s])
            self._prefetch_pending = None
        packed_k, packed_v = self._get_prefill_scratch(total_k)

        B = len(sequence_lens)
        max_prefix_pools = (max_prefix + self.compress_ratio - 1) // self.compress_ratio
        if max_prefix_pools > 0:
            if prefix_lens_t is None:
                prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device=self.dev)
            if self._cuda_lib is not None and packed_k.is_cuda:
                max_words = (max_prefix_pools + 31) // 32
                used_bits = self._get_used_bits(B, max_words)
                self._cuda_lib.reconstruct_prefill_uva(
                    topk_indices=topk_indices,
                    token_to_batch_idx=token_to_batch_idx,
                    host_page_ptrs=self.host_page_ptrs,
                    layer_idx=d_layer,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                    cu_seqlens_k=cu_seqlens_k,
                    prefix_lens=prefix_lens_t,
                    used_bits=used_bits,
                    max_prefix_pools=max_prefix_pools,
                    out_k=packed_k,
                    out_v=packed_v,
                    page_size=self.page_size,
                    compress_ratio=self.compress_ratio,
                    quant_tag=self.quant_tag,
                    off_v=self.off_v,
                    off_ks=self.off_ks,
                    off_vs=self.off_vs,
                )
            else:
                # Exact PyTorch CPU reference with same used-pool bitset filter
                t2b_cpu = token_to_batch_idx.detach().cpu().tolist()
                tk_cpu = topk_indices.detach().cpu().tolist()
                used_sets: list[set[int]] = [set() for _ in range(B)]
                for q_i, row in enumerate(tk_cpu):
                    b = int(t2b_cpu[q_i])
                    plen = prefix_lens[b]
                    for tok in row:
                        if 0 <= tok < plen:
                            used_sets[b].add(tok // self.compress_ratio)
                req_cpu = req_indices.detach().cpu().tolist()
                cuk_cpu = cu_seqlens_k.detach().cpu().tolist()
                max_ctx = int(req_to_token.shape[1])
                for b in range(B):
                    r = int(req_cpu[b])
                    if r < 0 or r >= self.num_rows:
                        continue
                    base = int(cuk_cpu[b])
                    plen = prefix_lens[b]
                    for p in used_sets[b]:
                        for c in range(self.compress_ratio):
                            t = p * self.compress_ratio + c
                            if t >= plen or t >= max_ctx:
                                break
                            slot = int(req_to_token[r, t].item())
                            if slot < self.page_size:
                                continue
                            pid = slot // self.page_size
                            if pid < 0 or pid >= self.backed_pages:
                                continue
                            kt, vt = self._cpu_read_token(d_layer, pid, slot % self.page_size)
                            packed_k[base + t].copy_(kt)
                            packed_v[base + t].copy_(vt)

        # Copy current chunk [prefix_len .. seq_len) straight from GPU (k_chunk, v_chunk)
        self._copy_current_chunk_into_scratch(
            packed_k, packed_v, k_chunk, v_chunk, extend_lens, sequence_lens, prefix_lens
        )

        if output_dtype != self.dtype:
            return packed_k.to(output_dtype), packed_v.to(output_dtype)
        return packed_k, packed_v

    @torch.no_grad()
    def clock_admit_fill_and_pack(
        self,
        *,
        layer_id: int,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        row_req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        valid_counts: torch.Tensor,
        cu_seqlens_k: torch.Tensor | None,
        out_k: torch.Tensor,
        out_v: torch.Tensor,
        rows_per_req: int = 1,
        zero_fill_cols: int = 0,
    ) -> None:
        """CUDA-graph-safe CLOCK admission + UVA miss fill + compact pack into `(out_k, out_v)`."""
        d_layer = self._dense_layer_idx(layer_id)
        if out_k.is_cuda:
            if self._cuda_lib is None:
                raise RuntimeError("QSA CUDA extension is unavailable on CUDA device.")
            if out_k.dtype != self.dtype or out_v.dtype != self.dtype:
                raise ValueError(
                    f"OasisQSAFullKVPool out_k/out_v dtype ({out_k.dtype}/{out_v.dtype}) "
                    f"must match pool dtype ({self.dtype}) on CUDA."
                )
            batch, topk = int(topk_indices.shape[0]), int(topk_indices.shape[1])
            compacted_topk = self._get_compacted_topk(batch, topk) if batch > 0 and topk > 0 else None
            self._cuda_lib.clock_admit_fill_and_pack(
                topk_indices=topk_indices,
                seq_lens=seq_lens,
                row_req_pool_indices=row_req_pool_indices,
                rows_per_req=rows_per_req,
                zero_fill_cols=zero_fill_cols,
                compress_ratio=self.compress_ratio,
                pool_to_slot=self.pool_to_slot[d_layer],
                slot_to_pool=self.slot_to_pool[d_layer],
                ref_bit=self.ref_bit[d_layer],
                clock_hand=self.clock_hand[d_layer],
                req_owner=self._req_owner,
                req_max_slen=self._req_max_slen,
                miss_items=self._miss_items,
                d_total_misses=self._d_total_misses,
                host_page_ptrs=self.host_page_ptrs,
                layer_idx=d_layer,
                req_to_token=req_to_token,
                hot_k=self.hot_k[d_layer],
                hot_v=self.hot_v[d_layer],
                valid_counts=valid_counts,
                compacted_topk=compacted_topk,
                cu_seqlens_k=cu_seqlens_k,
                out_k=out_k,
                out_v=out_v,
                page_size=self.page_size,
                quant_tag=self.quant_tag,
                off_v=self.off_v,
                off_ks=self.off_ks,
                off_vs=self.off_vs,
                fill_blocks=self._fill_blocks,
            )
            return

        # Exact CPU / PyTorch reference implementation (matches CUDA 2-sweep CLOCK,
        # global per-request max_slen across duplicate rows, and compacted valid top-k).
        batch, topk = int(topk_indices.shape[0]), int(topk_indices.shape[1])
        max_ctx = int(req_to_token.shape[1])
        tk_cpu = topk_indices.detach().cpu().tolist()
        sl_cpu = seq_lens.detach().cpu().tolist()
        rr_cpu = row_req_pool_indices.detach().cpu().tolist()
        vc_list = [0] * batch
        compacted_rows: list[list[int]] = [[] for _ in range(batch)]

        req_max_slen: dict[int, int] = {}
        for row in range(batch):
            r_row = int(rr_cpu[row])
            if 0 < r_row < self.num_rows:
                sl = int(sl_cpu[row])
                if sl > req_max_slen.get(r_row, 0):
                    req_max_slen[r_row] = sl

        claimed_reqs: set[int] = set()
        # Group consecutive rows per request
        step = max(1, int(rows_per_req))
        for row0 in range(0, batch, step):
            row_end = min(batch, row0 + step)
            r = int(rr_cpu[row0])
            if r <= 0 or r >= self.num_rows:
                continue
            owns_clock = r not in claimed_reqs
            if owns_clock:
                claimed_reqs.add(r)
            pinned: set[int] = set()
            misses: list[int] = []
            seen_miss: set[int] = set()
            max_slen = 0
            for row in range(row0, row_end):
                r_row = int(rr_cpu[row])
                slen = int(sl_cpu[row]) if 0 < r_row < self.num_rows else 0
                admit_row = owns_clock and (r_row == r)
                if admit_row:
                    max_slen = max(max_slen, slen)
                comp_row: list[int] = []
                for tok in tk_cpu[row]:
                    if 0 <= tok < slen:
                        comp_row.append(int(tok))
                        if admit_row:
                            p = tok // self.compress_ratio
                            if p < self.max_pools:
                                hslot = int(self.pool_to_slot[d_layer, r, p].item())
                                if 0 <= hslot < self.W_pools:
                                    self.ref_bit[d_layer, r, hslot] = 1
                                    pinned.add(hslot)
                                elif p not in seen_miss:
                                    seen_miss.add(p)
                                    misses.append(p)
                compacted_rows[row] = comp_row
                vc_list[row] = len(comp_row)

            if not owns_clock or not misses:
                continue

            fill_slen = min(max(max_slen, req_max_slen.get(r, 0)), max_ctx)
            hand = int(self.clock_hand[d_layer, r].item()) % self.W_pools
            for p in misses:
                victim = -1
                used_s2 = False
                best_s1 = self.W_pools
                best_s2 = self.W_pools
                for off in range(self.W_pools):
                    s = (hand + off) % self.W_pools
                    if s not in pinned:
                        if best_s2 == self.W_pools:
                            best_s2 = off
                        if int(self.ref_bit[d_layer, r, s].item()) == 0 and best_s1 == self.W_pools:
                            best_s1 = off
                            break
                if best_s1 < self.W_pools:
                    v_off = best_s1
                elif best_s2 < self.W_pools:
                    v_off = best_s2
                    used_s2 = True
                else:
                    continue  # overflow: pack uses direct host read below
                clear_lim = self.W_pools if used_s2 else v_off
                for off in range(clear_lim):
                    s = (hand + off) % self.W_pools
                    if s not in pinned:
                        self.ref_bit[d_layer, r, s] = 0
                victim = (hand + v_off) % self.W_pools
                old_p = int(self.slot_to_pool[d_layer, r, victim].item())
                if 0 <= old_p < self.max_pools:
                    self.pool_to_slot[d_layer, r, old_p] = -1
                self.slot_to_pool[d_layer, r, victim] = p
                self.pool_to_slot[d_layer, r, p] = victim
                self.ref_bit[d_layer, r, victim] = 1
                pinned.add(victim)
                hand = (victim + 1) % self.W_pools
                # Fill pool from host up to global per-request max_slen
                tok0 = p * self.compress_ratio
                for c in range(self.compress_ratio):
                    t = tok0 + c
                    if t >= fill_slen:
                        break
                    slot = int(req_to_token[r, t].item())
                    if slot < self.page_size:
                        continue
                    kt, vt = self._cpu_read_token(d_layer, slot // self.page_size, slot % self.page_size)
                    self.hot_k[d_layer, r, victim, c].copy_(kt)
                    self.hot_v[d_layer, r, victim, c].copy_(vt)
            self.clock_hand[d_layer, r] = hand

        valid_counts.copy_(torch.tensor(vc_list, dtype=torch.int32, device=valid_counts.device))
        cu_list = [0]
        acc = 0
        for vc in vc_list:
            acc += vc
            cu_list.append(acc)
        if cu_seqlens_k is not None and zero_fill_cols == 0:
            cu_seqlens_k.copy_(torch.tensor(cu_list, dtype=torch.int32, device=cu_seqlens_k.device))

        for row in range(batch):
            r = int(rr_cpu[row])
            slen = int(sl_cpu[row])
            vc = vc_list[row]
            out_base = row * zero_fill_cols if zero_fill_cols > 0 else cu_list[row]
            if zero_fill_cols > 0 and vc < zero_fill_cols:
                out_k[out_base + vc : out_base + zero_fill_cols].zero_()
                out_v[out_base + vc : out_base + zero_fill_cols].zero_()
            if r <= 0 or r >= self.num_rows:
                continue
            comp_row = compacted_rows[row]
            for col in range(min(vc, topk)):
                tok = comp_row[col]
                if tok < 0 or tok >= slen or tok >= max_ctx:
                    out_k[out_base + col].zero_()
                    out_v[out_base + col].zero_()
                    continue
                p = tok // self.compress_ratio
                c = tok % self.compress_ratio
                hslot = int(self.pool_to_slot[d_layer, r, p].item()) if p < self.max_pools else -1
                if 0 <= hslot < self.W_pools:
                    out_k[out_base + col].copy_(self.hot_k[d_layer, r, hslot, c].to(out_k.dtype))
                    out_v[out_base + col].copy_(self.hot_v[d_layer, r, hslot, c].to(out_v.dtype))
                else:
                    slot = int(req_to_token[r, tok].item())
                    if slot >= self.page_size:
                        kt, vt = self._cpu_read_token(d_layer, slot // self.page_size, slot % self.page_size)
                        out_k[out_base + col].copy_(kt.to(out_k.dtype))
                        out_v[out_base + col].copy_(vt.to(out_v.dtype))
                    else:
                        out_k[out_base + col].zero_()
                        out_v[out_base + col].zero_()


class OasisQSAPagedAllocator(_SglangPagedAllocatorBase):
    """Paged allocator that lazily pins host pages so every page in `free_pages` is UVA-backed."""

    is_oasiskv_qsa: bool = True

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: Any,
        need_sort: bool = False,
        **kwargs: Any,
    ) -> None:
        self._qsa_full_pool: OasisQSAFullKVPool = (
            kvcache.full_kv_pool
            if hasattr(kvcache, "full_kv_pool")
            else kvcache
        )
        assert getattr(self._qsa_full_pool, "is_oasiskv_qsa", False), (
            "OasisQSAPagedAllocator requires OasisQSAFullKVPool"
        )
        self._total_pages = int(size) // int(page_size)
        self._draft_qsa_pools: list[OasisQSAFullKVPool] = []
        self._tp_size = 1
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            self._tp_size = max(1, int(get_tp_group().world_size))
        except Exception:
            self._tp_size = 1
        # Initialize before super().__init__ because upstream PagedTokenToKVPoolAllocator.__init__
        # invokes self.clear().
        self._unbacked_next = 1
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            device=device,
            kvcache=kvcache,
            need_sort=need_sort,
            **kwargs,
        )
        # Replace free_pages with ONLY initially backed pages [1 .. _unbacked_next - 1],
        # clipped strictly to 1 + _total_pages so small pools never hand out OOB page IDs.
        init_pages = min(self._total_pages, self._qsa_full_pool.qsa_cfg.initial_host_pages)
        self._qsa_full_pool.ensure_backed_pages(1 + init_pages)
        self._unbacked_next = min(self._qsa_full_pool.backed_pages, 1 + self._total_pages)
        self.free_pages = torch.arange(
            1, self._unbacked_next, dtype=torch.int64, device=self.device
        )

    def register_draft_pool(self, draft_pool: OasisQSAFullKVPool) -> None:
        """Attach a 1-layer MTP draft `OasisQSAFullKVPool` so it shares page backing with target."""
        if not getattr(draft_pool, "is_oasiskv_qsa", False):
            raise TypeError(f"Expected OasisQSAFullKVPool, got {type(draft_pool).__name__}")
        if draft_pool in self._draft_qsa_pools:
            return
        if draft_pool.max_pages < 1 + self._total_pages:
            raise ValueError(
                f"Draft OasisQSAFullKVPool max_pages ({draft_pool.max_pages}) < "
                f"target allocator pages ({1 + self._total_pages})."
            )
        # Share one aggregate host RAM budget across target + draft pools so both stay in lockstep
        group = [self._qsa_full_pool, *self._draft_qsa_pools, draft_pool]
        for p in group:
            p._host_ram_group = group
        draft_pool.ensure_backed_pages(self._unbacked_next)
        self._draft_qsa_pools.append(draft_pool)

    def _min_backed_pages(self) -> int:
        backed = self._qsa_full_pool.backed_pages
        for dp in self._draft_qsa_pools:
            if dp.backed_pages < backed:
                backed = dp.backed_pages
        return backed

    def _maybe_grow_for(self, need_pages: int) -> None:
        if need_pages <= len(self.free_pages):
            return
        if self.num_staged_pages > 0:
            self.merge_and_sort_free()
        if need_pages <= len(self.free_pages):
            return
        rem_total = max(0, (1 + self._total_pages) - self._unbacked_next)
        if rem_total <= 0:
            return
        # If host pages beyond _unbacked_next were already backed on all pools, expose them first
        already_backed = min(1 + self._total_pages, self._min_backed_pages())
        if already_backed > self._unbacked_next:
            new_ids = torch.arange(self._unbacked_next, already_backed, dtype=torch.int64, device=self.device)
            self.free_pages = torch.cat((self.free_pages, new_ids), dim=0)
            self._unbacked_next = already_backed
            if need_pages <= len(self.free_pages):
                return
            rem_total = max(0, (1 + self._total_pages) - self._unbacked_next)
            if rem_total <= 0:
                return
        deficit = need_pages - len(self.free_pages)
        # Never refuse growth simply because a loose upper-bound `deficit` exceeds remaining
        # unbacked pages or remaining host budget: grow as much as possible up to `min(deficit, rem_total)`.
        grow_need = min(deficit, rem_total)
        target_backed = min(1 + self._total_pages, self._unbacked_next + grow_need)
        if self._qsa_full_pool.backed_pages < target_backed:
            need_t = target_backed - self._qsa_full_pool.backed_pages
            added = self._qsa_full_pool.grow_host_pages(need_t)
            if added == 0 and need_t > 1:
                self._qsa_full_pool.grow_host_pages(1, chunk_pages=need_t)
        # Grow every attached draft pool to match target's backed horizon so page IDs stay in lockstep.
        desired = min(1 + self._total_pages, self._qsa_full_pool.backed_pages)
        for dp in self._draft_qsa_pools:
            if dp.backed_pages < desired:
                need_d = desired - dp.backed_pages
                added_d = dp.grow_host_pages(need_d, chunk_pages=need_d)
                if added_d == 0 and need_d > 1:
                    dp.grow_host_pages(1, chunk_pages=need_d)
        end = min(1 + self._total_pages, self._min_backed_pages())
        if end > self._unbacked_next:
            new_ids = torch.arange(self._unbacked_next, end, dtype=torch.int64, device=self.device)
            self.free_pages = torch.cat((self.free_pages, new_ids), dim=0)
            self._unbacked_next = end

    @property
    def size_full(self) -> int:
        return int(self.size)

    def conserve_available_size(self) -> int:
        """Stable logical conservation view for SGLang's idle StateCheck invariant checker."""
        rem_unbacked = max(0, (1 + self._total_pages) - self._unbacked_next)
        return (len(self.free_pages) + self.num_staged_pages + rem_unbacked) * self.page_size

    def available_size(self) -> int:
        """Live schedulable capacity bounded by current host_ram_gb (and OS MemAvailable on TP=1).

        When tp_size > 1, omit per-rank OS MemAvailable polling so every TP rank observes the
        exact same deterministic schedulable capacity and schedules identical batches.
        """
        rem_unbacked = max(0, (1 + self._total_pages) - self._unbacked_next)
        if rem_unbacked <= 0:
            return (len(self.free_pages) + self.num_staged_pages) * self.page_size
        pools = (self._qsa_full_pool, *self._draft_qsa_pools)
        check_os_mem = self._tp_size <= 1
        reachable = min(p.backed_pages + p.max_growable_host_pages(check_os_mem=check_os_mem) for p in pools)
        growable_unbacked = min(rem_unbacked, max(0, reachable - self._unbacked_next))
        return (len(self.free_pages) + self.num_staged_pages + growable_unbacked) * self.page_size

    def alloc(self, need_size: int):
        num_pages = (int(need_size) + self.page_size - 1) // self.page_size
        self._maybe_grow_for(num_pages)
        return super().alloc(need_size)

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        bs = len(prefix_lens)
        max_new_pages = extend_num_tokens // self.page_size + bs + 1
        self._maybe_grow_for(max_new_pages)
        return super().alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_new_pages,
        )

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        bs = len(seq_lens)
        self._maybe_grow_for(bs)
        return super().alloc_decode(seq_lens, seq_lens_cpu, last_loc)

    def clear(self):
        super().clear()
        self.free_pages = torch.arange(
            1, self._unbacked_next, dtype=torch.int64, device=self.device
        )
        self._qsa_full_pool.clear()
        for dp in getattr(self, "_draft_qsa_pools", ()):
            dp.clear()


def _detect_uniform_rows_per_req(row_req_pool_indices: torch.Tensor, forward_batch: Any) -> int:
    """Return uniform consecutive rows per request (`K` for TARGET_VERIFY, `1` otherwise).

    DRAFT_EXTEND_V2 can carry ragged per-request row counts across a batch; returning 1
    lets `qsa_clock_admit_kernel`'s `req_owner` CAS safely serialize duplicate rows per request
    without assuming uniform grouping.
    """
    batch = int(row_req_pool_indices.shape[0])
    if batch <= 1:
        return 1
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or not fm.is_target_verify():
        return 1
    spec_info = getattr(forward_batch, "spec_info", None)
    draft_num = getattr(spec_info, "draft_token_num", None) if spec_info is not None else None
    if draft_num is not None and int(draft_num) > 0 and batch % int(draft_num) == 0:
        return int(draft_num)
    bs = int(getattr(forward_batch, "batch_size", 0) or 0)
    if bs > 0 and batch % bs == 0:
        return batch // bs
    return 1


class OasisQSAAttnBackend(_QwenSparseAttnBackendBase):
    """QSA sparse-attention backend backed by `OasisQSAFullKVPool` (CLOCK + UVA INT8)."""

    def __init__(self, model_runner: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(model_runner, *args, **kwargs)
        self._qsa_full_pool: OasisQSAFullKVPool = self.token_to_kv_pool.full_kv_pool
        assert getattr(self._qsa_full_pool, "is_oasiskv_qsa", False), (
            "OasisQSAAttnBackend requires QSATokenToKVPool with OasisQSAFullKVPool"
        )
        self._first_qsa_layer_id: int | None = (
            self._qsa_full_pool.model_layer_ids[0]
            if self._qsa_full_pool.model_layer_ids
            else None
        )
        # Disable upstream fused GPU-pool store unconditionally
        self._fused_kv_pool_eligible = False
        self._prefill_step_cache: dict[str, Any] | None = None
        self._triton_ck_accepts_max_q: bool = (
            sparse_gqa_fwd_interface_triton_ck is not None
            and "max_q" in inspect.signature(sparse_gqa_fwd_interface_triton_ck).parameters
        )

    def _try_fused_kv_attention(self, *args: Any, **kwargs: Any):
        return None

    def _layer_schedule(self) -> tuple[int | None, dict[int, int]]:
        q_pool = self._qsa_full_pool
        ids = (
            tuple(q_pool.model_layer_ids)
            if q_pool.model_layer_ids
            else tuple(range(q_pool.start_layer, q_pool.start_layer + q_pool.layer_num))
        )
        first_id = ids[0] if ids else None
        nxt = {ids[i]: ids[i + 1] for i in range(len(ids) - 1)}
        return first_id, nxt

    def _should_dense_prefetch(self, extend_lens: Sequence[int], prefix_lens: Sequence[int]) -> bool:
        total_pref = sum(prefix_lens)
        if total_pref <= 0:
            return False
        total_ext = sum(extend_lens)
        budget = int(self._qsa_full_pool.qsa_cfg.indexer_budget)
        # Chunked prefill (large extend_len) references nearly all prefix pools, so async full-prefix
        # prefetch hides PCIe latency behind GDN + MoE layers; small-extend prefix-cache hits stay on
        # the sparse used_bits path so only referenced pools cross PCIe.
        return total_ext >= 256 and (total_ext * budget >= total_pref * 2)

    def _build_prefill_step_cache(
        self, forward_batch: Any, device: torch.device
    ) -> dict[str, Any]:
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
        prefix_lens = [s - e for s, e in zip(sequence_lens, extend_lens)]
        B = len(sequence_lens)
        cu_q_list = [0]
        acc_q = 0
        for e in extend_lens:
            acc_q += e
            cu_q_list.append(acc_q)
        cu_k_list = [0]
        acc_k = 0
        for s in sequence_lens:
            acc_k += s
            cu_k_list.append(acc_k)
        # Pack all 4 small int32 metadata vectors into ONE H2D transfer per forward step.
        packed_meta = torch.tensor(
            cu_q_list + cu_k_list + sequence_lens + prefix_lens,
            dtype=torch.int32,
            device=device,
        )
        cu_seqlens_q = packed_meta[: B + 1]
        cu_seqlens_k = packed_meta[B + 1 : 2 * B + 2]
        sequence_lens_tensor = packed_meta[2 * B + 2 : 3 * B + 2]
        prefix_lens_t = packed_meta[3 * B + 2 : 4 * B + 2]
        req_raw = forward_batch.req_pool_indices[:B]
        req_indices_i32 = (
            req_raw
            if req_raw.dtype == torch.int32 and req_raw.is_contiguous()
            else req_raw.to(device=device, dtype=torch.int32).contiguous()
        )
        max_prefix = max(prefix_lens, default=0)
        total_k = acc_k
        q_pool = self._qsa_full_pool
        use_dense_prefetch = (
            q_pool._prefetch_stream is not None
            and max_prefix > 0
            and total_k <= q_pool.max_context_len
            and self._should_dense_prefetch(extend_lens, prefix_lens)
        )
        try:
            fb_ref = weakref.ref(forward_batch)
        except TypeError:
            fb_ref = None
        return {
            "fb_id": id(forward_batch),
            "fb_ref": fb_ref,
            "extend_lens": extend_lens,
            "sequence_lens": sequence_lens,
            "prefix_lens": prefix_lens,
            "max_q": max(extend_lens, default=1),
            "max_prefix": max_prefix,
            "total_k": total_k,
            "packed_meta": packed_meta,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "sequence_lens_tensor": sequence_lens_tensor,
            "prefix_lens_t": prefix_lens_t,
            "req_indices_i32": req_indices_i32,
            "use_dense_prefetch": use_dense_prefetch,
        }

    def _get_prefill_step_cache(
        self, forward_batch: Any, device: torch.device
    ) -> dict[str, Any]:
        c = self._prefill_step_cache
        if c is not None and c["fb_id"] == id(forward_batch):
            ref = c["fb_ref"]
            if ref is None or ref() is forward_batch:
                return c
        c = self._build_prefill_step_cache(forward_batch, device)
        self._prefill_step_cache = c
        return c

    def _prepare_prefill_step(self, forward_batch: Any) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        self._prefill_step_cache = None
        fm = getattr(forward_batch, "forward_mode", None)
        if fm is None or fm.is_decode_or_idle() or self._is_speculative_paged_mode(fm):
            return
        if getattr(forward_batch, "attn_cp_metadata", None) is not None and _is_cp_active(forward_batch):
            return
        if (
            getattr(forward_batch, "extend_seq_lens_cpu", None) is None
            or getattr(forward_batch, "seq_lens_cpu", None) is None
            or getattr(forward_batch, "req_pool_indices", None) is None
        ):
            return
        q_pool = self._qsa_full_pool
        step = self._build_prefill_step_cache(forward_batch, q_pool.dev)
        self._prefill_step_cache = step
        if step["use_dense_prefetch"]:
            if q_pool._prefill_cap > q_pool.max_context_len:
                # Reclaim oversized sync-path slot 0 before starting ping-pong dense prefetch
                q_pool.release_prefill_scratch()
            first_lid, _ = self._layer_schedule()
            if first_lid is not None:
                q_pool.start_prefetch_prefill_layer(
                    layer_id=first_lid,
                    slot=0,
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_indices=step["req_indices_i32"],
                    cu_seqlens_k=step["cu_seqlens_k"],
                    prefix_lens_t=step["prefix_lens_t"],
                    max_prefix=step["max_prefix"],
                    total_k=step["total_k"],
                )

    def init_forward_metadata(self, forward_batch: Any) -> None:
        parent_init = getattr(super(), "init_forward_metadata", None)
        if callable(parent_init):
            parent_init(forward_batch)
        self._prepare_prefill_step(forward_batch)

    def _call_triton_ck(
        self,
        q: torch.Tensor,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        topk_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        sequence_lens_tensor: torch.Tensor,
        scaling: float,
        max_q: int,
    ) -> torch.Tensor:
        if self._triton_ck_accepts_max_q:
            return sparse_gqa_fwd_interface_triton_ck(
                q,
                packed_k,
                packed_v,
                topk_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                sequence_lens_tensor,
                scaling,
                max_q=max_q,
            )
        return sparse_gqa_fwd_interface_triton_ck(
            q,
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            scaling,
        )

    def on_after_cuda_graph_warmup(self) -> None:
        # Clear any CLOCK entries touched on dummy padding row 0 during warmup
        self._qsa_full_pool.reset_request_rows([0])
        parent_hook = getattr(super(), "on_after_cuda_graph_warmup", None)
        if callable(parent_hook):
            parent_hook()

    def _apply_output_gate(
        self,
        output: torch.Tensor,
        dtype: torch.dtype,
        output_gate: torch.Tensor | None,
    ) -> torch.Tensor:
        finish = getattr(self, "_finish_output", None)
        if callable(finish):
            return finish(output, dtype, output_gate)
        if output_gate is not None:
            return (output.to(dtype) * torch.sigmoid(output_gate.to(dtype))).to(dtype)
        return output

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        output = self._forward_extend_oasis(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            topk_indices=topk_indices,
            **kwargs,
        )
        return self._apply_output_gate(output, q.dtype, output_gate)

    def _forward_extend_oasis(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("OasisKV QSA sparse attention requires topk_indices")
        if getattr(forward_batch, "attn_cp_metadata", None) is not None and _is_cp_active(forward_batch):
            raise NotImplementedError(
                "OasisKV QSA does not support context-parallel (CP) prefill yet."
            )

        q_pool = self._qsa_full_pool
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = int(q.shape[0])
        num_valid_rows = int(topk_indices.shape[0])
        if num_valid_rows > num_output_rows:
            raise ValueError(
                f"QSA top-k rows exceed query rows: topk={num_valid_rows}, query={num_output_rows}"
            )

        is_spec_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        if is_spec_paged:
            self._prefill_step_cache = None
            if num_valid_rows == 0:
                return q.new_zeros((num_output_rows, layer.tp_q_head_num * layer.head_dim))
            metadata = self._resolve_metadata(forward_batch)
            if not metadata.is_cuda_graph and (
                q_pool._prefill_k is not None
                or q_pool._prefill_k_alt is not None
                or q_pool._prefetch_pending is not None
            ):
                q_pool.release_prefill_scratch()
            if save_kv_cache:
                pos = metadata.indexer_metadata.decode_logical_positions
                row_reqs = (
                    metadata.row_req_pool_indices
                    if metadata.row_req_pool_indices is not None
                    else forward_batch.req_pool_indices
                )
                q_pool.store_tokens_uva(
                    layer.layer_id,
                    forward_batch.out_cache_loc[:num_valid_rows],
                    k[:num_valid_rows],
                    v[:num_valid_rows],
                    req_pool_indices=row_reqs[:num_valid_rows] if row_reqs is not None else None,
                    positions=pos[:num_valid_rows] if pos is not None else None,
                )
            q_valid = q[:num_valid_rows]
            output = self._forward_paged_attention(q_valid, layer, forward_batch, topk_indices)
            return self._pad_extend_output(output, num_output_rows)

        step = self._get_prefill_step_cache(forward_batch, q.device)
        extend_lens = step["extend_lens"]
        sequence_lens = step["sequence_lens"]
        prefix_lens = step["prefix_lens"]
        first_lid, next_map = self._layer_schedule()
        if self._first_qsa_layer_id is None and first_lid is not None:
            self._first_qsa_layer_id = first_lid

        # Defense-in-depth: clear CLOCK state on fresh request prefill (prefix_len == 0), zero host sync
        if self._first_qsa_layer_id is None or layer.layer_id == self._first_qsa_layer_id:
            fresh_pos = [i for i, plen in enumerate(prefix_lens) if plen == 0]
            if fresh_pos:
                q_pool.reset_request_rows_tensor(forward_batch.req_pool_indices, fresh_pos)

        # If this layer's prefix was prefetched on _prefetch_stream, join it BEFORE store_tokens_uva
        # so host-page reads for this layer complete strictly before any host-page writes for this layer
        # (eliminates even sub-page cacheline sharing when prefix_len is not page-aligned).
        prefetched_pair: tuple[torch.Tensor, torch.Tensor, int] | None = None
        if step["use_dense_prefetch"] and (step["total_k"] <= max(2 * q_pool.max_context_len, max(sequence_lens, default=1)) or len(sequence_lens) <= 1):
            prefetched_pair = q_pool.finish_prefetched_prefill_layer(
                layer_id=layer.layer_id,
                k_chunk=k[:num_valid_rows],
                v_chunk=v[:num_valid_rows],
                extend_lens=extend_lens,
                sequence_lens=sequence_lens,
                prefix_lens=prefix_lens,
                output_dtype=q.dtype,
            )

        if save_kv_cache:
            q_pool.store_tokens_uva(layer.layer_id, forward_batch.out_cache_loc, k, v)

        q = q[:num_valid_rows]
        topk_indices = (
            topk_indices
            if topk_indices.dtype == torch.int32 and topk_indices.is_contiguous()
            else topk_indices.to(torch.int32).contiguous()
        )
        cu_seqlens_q = step["cu_seqlens_q"]

        if step["max_prefix"] <= 0:
            output = sparse_gqa_fwd_interface_triton(
                q.contiguous(),
                k[:num_valid_rows].reshape(-1, layer.tp_k_head_num, layer.head_dim).contiguous(),
                v[:num_valid_rows].reshape(-1, layer.tp_v_head_num, layer.head_dim).contiguous(),
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            )
            if layer.layer_id not in next_map:
                self._prefill_step_cache = None
            return self._pad_extend_output(output, num_output_rows)

        # Chunked prefill (prefix_len > 0):
        # 1) Dense chunked prefill (total_k <= max_context_len): consume async inter-layer
        #    prefetched prefix from ping/pong slot and immediately overlap next QSA layer's
        #    prefix UVA transfer with this layer's attention + downstream GDN/MoE compute.
        # 2) Sparse prefix-cache hits or oversized batches: reconstruct ONLY referenced prefix
        #    pools via used_bits, sub-batching above 2 * max_context_len to keep VRAM bounded.
        scratch_cap = max(2 * q_pool.max_context_len, max(sequence_lens, default=1))
        total_k_all = step["total_k"]
        B = len(sequence_lens)
        if total_k_all <= scratch_cap or B <= 1:
            sequence_lens_tensor = step["sequence_lens_tensor"]
            cu_seqlens_k = step["cu_seqlens_k"]
            prefix_lens_t = step["prefix_lens_t"]
            next_lid = next_map.get(layer.layer_id)
            used_slot: int | None = None

            if prefetched_pair is not None:
                packed_k, packed_v, used_slot = prefetched_pair

            if used_slot is None:
                metadata = self._resolve_metadata(forward_batch)
                packed_k, packed_v = q_pool.reconstruct_prefill_layer(
                    layer_id=layer.layer_id,
                    k_chunk=k[:num_valid_rows],
                    v_chunk=v[:num_valid_rows],
                    topk_indices=topk_indices,
                    token_to_batch_idx=metadata.indexer_metadata.token_to_batch_idx,
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_indices=step["req_indices_i32"],
                    extend_lens=extend_lens,
                    sequence_lens=sequence_lens,
                    cu_seqlens_k=cu_seqlens_k,
                    output_dtype=q.dtype,
                    prefix_lens_t=prefix_lens_t,
                )
                if step["use_dense_prefetch"]:
                    used_slot = 0

            # Overlap next QSA layer's prefix reconstruction on _prefetch_stream while
            # this layer runs attention + MLP + 3 GDN layers on main_stream.
            if step["use_dense_prefetch"] and next_lid is not None and used_slot is not None:
                q_pool.start_prefetch_prefill_layer(
                    layer_id=next_lid,
                    slot=1 - used_slot,
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_indices=step["req_indices_i32"],
                    cu_seqlens_k=cu_seqlens_k,
                    prefix_lens_t=prefix_lens_t,
                    max_prefix=step["max_prefix"],
                    total_k=total_k_all,
                )

            output = self._call_triton_ck(
                q.contiguous(),
                packed_k,
                packed_v,
                topk_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                sequence_lens_tensor,
                layer.scaling,
                max_q=step["max_q"],
            )
            if used_slot is not None:
                q_pool.mark_prefill_slot_consumed(used_slot)
            if next_lid is None:
                self._prefill_step_cache = None
            return self._pad_extend_output(output, num_output_rows)

        metadata = self._resolve_metadata(forward_batch)
        output = torch.empty(
            (num_valid_rows, layer.tp_q_head_num, layer.head_dim),
            dtype=q.dtype,
            device=q.device,
        )
        t2b_all = metadata.indexer_metadata.token_to_batch_idx
        req_all = forward_batch.req_pool_indices[:B]
        k_valid = k[:num_valid_rows]
        v_valid = v[:num_valid_rows]
        b_start = 0
        q_start = 0
        n_reqs = B
        while b_start < n_reqs:
            b_end = b_start + 1
            grp_k = sequence_lens[b_start]
            grp_q = extend_lens[b_start]
            while b_end < n_reqs and grp_k + sequence_lens[b_end] <= scratch_cap:
                grp_k += sequence_lens[b_end]
                grp_q += extend_lens[b_end]
                b_end += 1
            q_end = q_start + grp_q
            sub_seq = sequence_lens[b_start:b_end]
            sub_ext = extend_lens[b_start:b_end]
            sub_pref = prefix_lens[b_start:b_end]
            sub_seq_t = torch.tensor(sub_seq, dtype=torch.int32, device=q.device)
            sub_pref_t = torch.tensor(sub_pref, dtype=torch.int32, device=q.device)
            sub_cuk = F.pad(sub_seq_t.cumsum(0), (1, 0)).contiguous()
            sub_cuq = (cu_seqlens_q[b_start : b_end + 1] - cu_seqlens_q[b_start]).contiguous()
            sub_topk = topk_indices[q_start:q_end].contiguous()
            sub_t2b = (t2b_all[q_start:q_end] - b_start).to(torch.int32).contiguous()
            packed_k, packed_v = q_pool.reconstruct_prefill_layer(
                layer_id=layer.layer_id,
                k_chunk=k_valid[q_start:q_end],
                v_chunk=v_valid[q_start:q_end],
                topk_indices=sub_topk,
                token_to_batch_idx=sub_t2b,
                req_to_token=self.req_to_token_pool.req_to_token,
                req_indices=req_all[b_start:b_end],
                extend_lens=sub_ext,
                sequence_lens=sub_seq,
                cu_seqlens_k=sub_cuk,
                output_dtype=q.dtype,
                prefix_lens_t=sub_pref_t,
            )
            sub_out = self._call_triton_ck(
                q[q_start:q_end].contiguous(),
                packed_k,
                packed_v,
                sub_topk,
                sub_cuq,
                sub_cuk,
                sub_seq_t,
                layer.scaling,
                max_q=max(sub_ext, default=1),
            )
            output[q_start:q_end].copy_(sub_out.reshape(grp_q, layer.tp_q_head_num, layer.head_dim))
            b_start = b_end
            q_start = q_end
        if layer.layer_id not in next_map:
            self._prefill_step_cache = None
        return self._pad_extend_output(output, num_output_rows)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("OasisKV QSA sparse attention requires topk_indices")
        self._prefill_step_cache = None
        metadata = self._resolve_metadata(forward_batch)
        q_pool = self._qsa_full_pool
        if not metadata.is_cuda_graph and (
            q_pool._prefill_k is not None
            or q_pool._prefill_k_alt is not None
            or q_pool._prefetch_pending is not None
        ):
            q_pool.release_prefill_scratch()
        if save_kv_cache:
            row_reqs = (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            )
            pos = metadata.indexer_metadata.decode_logical_positions
            q_pool.store_tokens_uva(
                layer.layer_id,
                forward_batch.out_cache_loc,
                k,
                v,
                req_pool_indices=row_reqs,
                positions=pos,
            )
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        output = self._forward_paged_attention(q, layer, forward_batch, topk_indices)
        return self._apply_output_gate(output, q.dtype, output_gate)

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        q_pool = self._qsa_full_pool
        metadata = self._resolve_metadata(forward_batch)
        topk_indices = self._expand_block_indices(topk_indices, metadata)
        topk_indices = topk_indices.to(torch.int32).contiguous()

        batch, topk = int(topk_indices.shape[0]), int(topk_indices.shape[1])
        sequence_lens = metadata.sequence_lengths
        row_requests = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        rows_per_req = _detect_uniform_rows_per_req(row_requests, forward_batch)

        trtllm_decode = _resolve_trtllm_sparse_decode() if _resolve_trtllm_sparse_decode is not None else None
        if trtllm_decode is not None and q.is_cuda:
            page = _TRTLLM_SPARSE_PAGE_SIZE
            pages_per_row = (topk + page - 1) // page
            stride = pages_per_row * page
            valid_counts = (
                metadata.fa2_valid_counts
                if metadata.is_cuda_graph
                else torch.empty(batch, dtype=torch.int32, device=q.device)
            )
            _, block_tables = self._get_trtllm_sparse_tables(batch, pages_per_row, page, q.device)
            capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            packed_k, packed_v = self._get_fa2_scratch(
                max(capacity_rows, batch) * stride,
                q_pool.head_num,
                q_pool.head_dim,
                q.dtype,
                q.device,
            )
            q_pool.clock_admit_fill_and_pack(
                layer_id=layer.layer_id,
                topk_indices=topk_indices,
                seq_lens=sequence_lens,
                row_req_pool_indices=row_requests,
                req_to_token=self.req_to_token_pool.req_to_token,
                valid_counts=valid_counts,
                cu_seqlens_k=None,
                out_k=packed_k,
                out_v=packed_v,
                rows_per_req=rows_per_req,
                zero_fill_cols=stride,
            )
            kc = packed_k[: batch * stride].view(-1, page, q_pool.head_num, q_pool.head_dim).permute(0, 2, 1, 3)
            vc = packed_v[: batch * stride].view(-1, page, q_pool.head_num, q_pool.head_dim).permute(0, 2, 1, 3)
            if self._trtllm_workspace is None:
                self._trtllm_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            key = (batch, q.shape[1], q.device)
            if key not in self._trtllm_counters:
                size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    batch, q.shape[1], torch.cuda.get_device_properties(q.device).multi_processor_count
                )
                self._trtllm_counters[key] = torch.zeros(size, dtype=torch.uint8, device=q.device)
            output = trtllm_decode(
                query=q.contiguous(),
                kv_cache=(kc, vc),
                workspace_buffer=self._trtllm_workspace,
                block_tables=block_tables,
                seq_lens=valid_counts,
                max_seq_len=stride,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                multi_ctas_kv_counter_buffer=self._trtllm_counters[key],
            )
            return output.reshape(q.shape[0], -1)

        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)

        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            q_pool.head_num,
            q_pool.head_dim,
            q.dtype,
            q.device,
        )
        q_pool.clock_admit_fill_and_pack(
            layer_id=layer.layer_id,
            topk_indices=topk_indices,
            seq_lens=sequence_lens,
            row_req_pool_indices=row_requests,
            req_to_token=self.req_to_token_pool.req_to_token,
            valid_counts=valid_counts,
            cu_seqlens_k=cu_seqlens_k,
            out_k=packed_k,
            out_v=packed_v,
            rows_per_req=rows_per_req,
            zero_fill_cols=0,
        )

        if _is_hip():
            relative_indices = torch.arange(topk, dtype=torch.int32, device=q.device).expand(batch, -1)
            relative_indices = relative_indices.masked_fill(
                relative_indices >= valid_counts[:, None], -1
            ).contiguous()
            output = sparse_gqa_packed_decode_triton(
                q.contiguous(),
                packed_k,
                packed_v,
                relative_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                valid_counts,
                layer.scaling,
            )
            return output.reshape(q.shape[0], -1)

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)


def build_oasiskv_qsa_full_pool(
    *,
    max_total_num_tokens: int,
    page_size: int,
    kv_dtype: torch.dtype,
    num_kv_heads: int,
    head_dim: int,
    full_attention_layer_ids: Sequence[int],
    num_rows: int,
    max_context_len: int,
    device: str | torch.device,
    config_json: str | None,
    compress_ratio: int,
    indexer_budget: int,
    enable_memory_saver: bool = False,
) -> OasisQSAFullKVPool:
    qsa_cfg = parse_qsa_oasiskv_config(
        config_json,
        compress_ratio=compress_ratio,
        indexer_budget=indexer_budget,
    )
    pool = OasisQSAFullKVPool(
        size=max_total_num_tokens,
        page_size=page_size,
        dtype=kv_dtype,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=len(full_attention_layer_ids),
        device=device,
        num_rows=num_rows,
        max_context_len=max_context_len,
        qsa_cfg=qsa_cfg,
        enable_memory_saver=enable_memory_saver,
        start_layer=0,
    )
    pool.set_model_layer_ids(full_attention_layer_ids)
    return pool


# =============================================================================
# Tiered RAM / NVMe QSA Prefix Cache (OKQ2 format) & Coordinator
# =============================================================================

_OKQ2_MAGIC = b"OKQ2\x00\x00\x00\x01"  # 8 bytes
_OKQ2_VERSION = 2
_OKQ2_PREAMBLE_LEN = 20  # 8B magic + 4B version + 4B json_len + 4B header_crc32
_OKQ2_ALIGN = 4096

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bool": torch.bool,
}
for _fp8_name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"):
    if hasattr(torch, _fp8_name):
        _STR_TO_DTYPE[_fp8_name] = getattr(torch, _fp8_name)
_DTYPE_TO_STR: dict[torch.dtype, str] = {v: k for k, v in _STR_TO_DTYPE.items()}


def _flatten_nested_tensors(
    obj: Any, prefix: str, out_tensors: dict[str, torch.Tensor]
) -> Any:
    """Convert nested Tensor/None/list/tuple structures into a JSON schema + flat tensor dict."""
    if obj is None:
        return {"t": "none"}
    if isinstance(obj, torch.Tensor):
        name = prefix
        out_tensors[name] = obj.detach().cpu().contiguous()
        return {"t": "tensor", "k": name}
    if isinstance(obj, list):
        return {
            "t": "list",
            "v": [_flatten_nested_tensors(x, f"{prefix}_{i}", out_tensors) for i, x in enumerate(obj)],
        }
    if isinstance(obj, tuple):
        return {
            "t": "tuple",
            "v": [_flatten_nested_tensors(x, f"{prefix}_{i}", out_tensors) for i, x in enumerate(obj)],
        }
    raise TypeError(f"Unsupported Mamba state entry type for OKQ2 serialization: {type(obj).__name__}")


def _unflatten_nested_tensors(schema: Any, tensors: dict[str, torch.Tensor]) -> Any:
    kind = schema["t"]
    if kind == "none":
        return None
    if kind == "tensor":
        return tensors[schema["k"]]
    if kind == "list":
        return [_unflatten_nested_tensors(x, tensors) for x in schema["v"]]
    if kind == "tuple":
        return tuple(_unflatten_nested_tensors(x, tensors) for x in schema["v"])
    raise ValueError(f"Unknown OKQ2 schema kind: {kind!r}")


def _tensor_raw_bytes(t: torch.Tensor) -> memoryview:
    c = t.detach().cpu().contiguous()
    if c.numel() == 0:
        return memoryview(b"")
    # View as uint8 so BF16/FP8 (and 0-D scalar) dtypes serialize cleanly without numpy dtype gaps
    return memoryview(c.reshape(-1).view(torch.uint8).numpy())


def _okq2_write_file(
    path: Path,
    *,
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    fsync: bool = True,
) -> int:
    """Atomically write a 4 KB-aligned CRC32-protected `OKQ2` checkpoint file."""
    tensor_entries: list[dict[str, Any]] = []
    ordered_views: list[memoryview] = []
    crc = 0
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        dname = _DTYPE_TO_STR.get(t.dtype)
        if dname is None:
            raise ValueError(f"Unsupported OKQ2 tensor dtype {t.dtype} for {name!r}")
        mv = _tensor_raw_bytes(t)
        nbytes = len(mv)
        crc = zlib.crc32(mv, crc)
        tensor_entries.append({
            "name": name,
            "dtype": dname,
            "shape": list(t.shape),
            "offset": offset,
            "nbytes": nbytes,
        })
        ordered_views.append(mv)
        offset += nbytes

    header_obj = {
        **meta,
        "byteorder": sys.byteorder,
        "payload_bytes": offset,
        "crc32": crc & 0xFFFFFFFF,
        "tensors": tensor_entries,
    }
    header_json = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    hdr_crc = zlib.crc32(header_json) & 0xFFFFFFFF
    raw_prefix_len = _OKQ2_PREAMBLE_LEN + len(header_json)
    header_total = ((raw_prefix_len + _OKQ2_ALIGN - 1) // _OKQ2_ALIGN) * _OKQ2_ALIGN
    pad_len = header_total - raw_prefix_len
    prefix = _OKQ2_MAGIC + struct.pack("<III", _OKQ2_VERSION, len(header_json), hdr_crc)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".okq2_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(prefix)
            f.write(header_json)
            if pad_len:
                f.write(b"\x00" * pad_len)
            for mv in ordered_views:
                if len(mv):
                    f.write(mv)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp_path, path)
        if fsync:
            try:
                dir_fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        return header_total + offset
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _okq2_read_header(path: Path) -> tuple[dict[str, Any], int, int]:
    """Read and validate an `OKQ2` file header (including header CRC32). Returns `(header, header_total, file_size)`."""
    file_size = path.stat().st_size
    if file_size < _OKQ2_PREAMBLE_LEN:
        raise ValueError(f"OKQ2 file too small ({file_size} B): {path}")
    with path.open("rb") as f:
        prefix = f.read(_OKQ2_PREAMBLE_LEN)
        if len(prefix) != _OKQ2_PREAMBLE_LEN:
            raise ValueError(f"Truncated OKQ2 prefix: {path}")
        if prefix[:8] != _OKQ2_MAGIC:
            raise ValueError(f"Invalid OKQ2 magic {prefix[:8]!r}: {path}")
        ver, json_len, expected_hdr_crc = struct.unpack("<III", prefix[8:20])
        if ver != _OKQ2_VERSION:
            raise ValueError(f"Unsupported OKQ2 version {ver}: {path}")
        raw_prefix_len = _OKQ2_PREAMBLE_LEN + json_len
        header_total = ((raw_prefix_len + _OKQ2_ALIGN - 1) // _OKQ2_ALIGN) * _OKQ2_ALIGN
        if header_total > file_size:
            raise ValueError(f"Truncated OKQ2 header in {path}")
        json_bytes = f.read(json_len)
        if len(json_bytes) != json_len:
            raise ValueError(f"Truncated OKQ2 header JSON in {path}")
        got_hdr_crc = zlib.crc32(json_bytes) & 0xFFFFFFFF
        if got_hdr_crc != expected_hdr_crc:
            raise ValueError(
                f"Corrupted OKQ2 header in {path}: crc32=0x{got_hdr_crc:08x} != expected 0x{expected_hdr_crc:08x}"
            )
        header = json.loads(json_bytes.decode("utf-8"))
    if header.get("byteorder") != sys.byteorder:
        raise ValueError(f"OKQ2 byteorder mismatch in {path}")
    payload_bytes = int(header.get("payload_bytes", -1))
    if payload_bytes < 0 or header_total + payload_bytes != file_size:
        raise ValueError(
            f"OKQ2 file size mismatch in {path}: size={file_size}, expected={header_total + payload_bytes}"
        )
    return header, header_total, file_size


def _okq2_read_file(path: Path, *, verify_crc: bool = True) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Stream-load an `OKQ2` checkpoint file with optional CRC32 verification."""
    header, header_total, _ = _okq2_read_header(path)
    tensors: dict[str, torch.Tensor] = {}
    crc = 0
    expected_off = 0
    with path.open("rb") as f:
        f.seek(header_total)
        for entry in header["tensors"]:
            name = str(entry["name"])
            dtype = _STR_TO_DTYPE.get(str(entry["dtype"]))
            if dtype is None:
                raise ValueError(f"Unsupported OKQ2 dtype {entry['dtype']!r} in {path}")
            shape = tuple(int(d) for d in entry["shape"])
            off = int(entry["offset"])
            nbytes = int(entry["nbytes"])
            if off != expected_off or any(d < 0 for d in shape):
                raise ValueError(f"Non-contiguous OKQ2 entry {name!r} in {path}")
            elem_size = torch.empty((), dtype=dtype).element_size()
            numel = 1
            for d in shape:
                numel *= d
            if numel * elem_size != nbytes:
                raise ValueError(f"OKQ2 byte length mismatch for {name!r} in {path}")
            raw = torch.empty((nbytes,), dtype=torch.uint8)
            if nbytes > 0:
                mv = memoryview(raw.numpy())
                got = f.readinto(mv)
                if got != nbytes:
                    raise ValueError(f"Truncated OKQ2 tensor {name!r} in {path}: {got} != {nbytes}")
                if verify_crc:
                    crc = zlib.crc32(mv, crc)
            tensors[name] = raw.view(dtype).reshape(shape)
            expected_off += nbytes
    if expected_off != int(header["payload_bytes"]):
        raise ValueError(f"OKQ2 payload coverage mismatch in {path}")
    if verify_crc and (crc & 0xFFFFFFFF) != (int(header["crc32"]) & 0xFFFFFFFF):
        raise ValueError(
            f"Corrupted OKQ2 payload in {path}: crc32=0x{crc & 0xFFFFFFFF:08x} != "
            f"expected 0x{int(header['crc32']) & 0xFFFFFFFF:08x}"
        )
    return header, tensors


@dataclass
class _QSACacheEntry:
    key: str
    num_tokens: int
    nbytes: int
    meta: dict[str, Any]
    tensors: dict[str, torch.Tensor]


class OasisQSAPrefixCache:
    """Tiered RAM + async NVMe (`OKQ2`) prefix cache for QSA + Mamba/PLE state."""

    def __init__(
        self,
        *,
        cache_mode: str,
        namespace: str,
        page_size: int,
        ram_budget_bytes: int = 0,
        nvme_budget_bytes: int = 0,
        cache_dir: str | Path | None = None,
        verify_crc: bool = True,
        fsync: bool = True,
        async_nvme: bool = True,
        max_pending_nvme_bytes: int | None = None,
    ) -> None:
        self.cache_mode = str(cache_mode).strip().lower()
        if self.cache_mode not in ("off", "ram", "nvme", "mixed"):
            raise ValueError(f"Invalid QSA cache_mode: {cache_mode!r}")
        self.namespace = str(namespace)
        self.ns_hash = hashlib.sha256(f"OKQ2-NS:{self.namespace}".encode("utf-8")).hexdigest()
        self._ns_seed = hashlib.sha256(f"OKQ2-NS:{self.namespace}".encode("utf-8")).digest()
        self.page_size = int(page_size)
        self.ram_budget_bytes = max(0, int(ram_budget_bytes))
        self.nvme_budget_bytes = max(0, int(nvme_budget_bytes))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.verify_crc = bool(verify_crc)
        self.fsync = bool(fsync)
        self._async_nvme = bool(async_nvme)
        self._max_pending_nvme_bytes: int = (
            max(0, int(max_pending_nvme_bytes))
            if max_pending_nvme_bytes is not None
            else max(self.ram_budget_bytes, 2 << 30)
        )

        self._lock = threading.RLock()
        self._ram: OrderedDict[str, _QSACacheEntry] = OrderedDict()
        self._ram_bytes: int = 0
        # key -> (path, num_tokens, file_size)
        self._nvme: OrderedDict[str, tuple[Path, int, int]] = OrderedDict()
        # Stale foreign-namespace .okq2 files tracked so the cache dir stays bounded
        self._foreign_nvme: OrderedDict[Path, int] = OrderedDict()
        self._nvme_bytes: int = 0
        # Entries currently queued/writing on the background NVMe thread (immediately readable!)
        self._pending_nvme: dict[str, _QSACacheEntry] = {}
        self._pending_nvme_bytes: int = 0
        # num_tokens -> active distinct-key count across RAM + NVMe + pending
        self._known_lengths: dict[int, int] = {}

        self._write_queue: queue.Queue[_QSACacheEntry | None] | None = None
        self._writer_thread: threading.Thread | None = None
        self._closed: bool = False

        if self.cache_mode in ("nvme", "mixed") and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._scan_nvme_dir()
            if self._async_nvme:
                self._write_queue = queue.Queue(maxsize=16)
                self._writer_thread = threading.Thread(
                    target=self._nvme_writer_loop,
                    name="oasiskv-qsa-okq2-writer",
                    daemon=True,
                )
                self._writer_thread.start()
                ref = weakref.ref(self)

                def _atexit_close() -> None:
                    inst = ref()
                    if inst is not None:
                        inst.close()

                atexit.register(_atexit_close)

    def _is_present_locked(self, key: str) -> bool:
        return key in self._ram or key in self._nvme or key in self._pending_nvme

    def _inc_length(self, num_tokens: int) -> None:
        self._known_lengths[num_tokens] = self._known_lengths.get(num_tokens, 0) + 1

    def _dec_length(self, num_tokens: int) -> None:
        cur = self._known_lengths.get(num_tokens, 0)
        if cur <= 1:
            self._known_lengths.pop(num_tokens, None)
        else:
            self._known_lengths[num_tokens] = cur - 1

    def _entry_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{self.ns_hash[:16]}_{key}.okq2"

    def _seed_for_extra_key(self, extra_key: str | None) -> bytes:
        if not extra_key:
            return self._ns_seed
        return hashlib.sha256(self._ns_seed + b"EK:" + str(extra_key).encode("utf-8")).digest()

    def _scan_nvme_dir(self) -> None:
        assert self.cache_dir is not None
        # Clean up any crash-left temporary files first
        for tmp in self.cache_dir.glob(".okq2_*.tmp"):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

        entries: list[tuple[float, Path]] = []
        for p in self.cache_dir.glob("*.okq2"):
            try:
                entries.append((p.stat().st_mtime, p))
            except OSError:
                continue
        entries.sort(key=lambda x: x[0])  # oldest first so LRU order matches mtime
        for _, p in entries:
            try:
                hdr, _, fsize = _okq2_read_header(p)
                hdr_ns = str(hdr.get("ns_hash", ""))
                key = str(hdr["key"])
                num_tokens = int(hdr["num_tokens"])
                expected_stem = f"{hdr_ns[:16]}_{key}"
                if p.stem != expected_stem:
                    raise ValueError(f"filename stem {p.stem!r} != header {expected_stem!r}")
            except Exception as exc:
                logger.warning("Removing invalid/corrupted OKQ2 file %s: %s", p, exc)
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if hdr_ns == self.ns_hash:
                if key in self._nvme:
                    continue
                was_present = self._is_present_locked(key)
                self._nvme[key] = (p, num_tokens, fsize)
                self._nvme_bytes += fsize
                if not was_present:
                    self._inc_length(num_tokens)
            else:
                self._foreign_nvme[p] = fsize
                self._nvme_bytes += fsize
        self._evict_nvme_to_budget()

    def flush(self) -> None:
        """Wait for all queued background NVMe writes to complete."""
        q = self._write_queue
        if q is not None:
            q.join()

    def close(self) -> None:
        """Flush pending NVMe writes and stop the background writer thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            q = self._write_queue
            t = self._writer_thread
            self._write_queue = None
            self._writer_thread = None
        if q is not None:
            q.join()
            q.put(None)
        if t is not None and t.is_alive():
            t.join(timeout=10.0)

    def _nvme_writer_loop(self) -> None:
        q = self._write_queue
        if q is None:
            return
        while True:
            entry = q.get()
            try:
                if entry is None:
                    return
                self._write_nvme_sync(entry, from_pending=True)
            except Exception as exc:
                logger.warning("Background OKQ2 write failed: %s", exc)
            finally:
                q.task_done()

    def compute_key(self, token_ids: Sequence[int], *, extra_key: str | None = None) -> str:
        """Compute block-chained SHA-256 prefix key for `token_ids` (isolated by `extra_key`)."""
        n = len(token_ids)
        ps = self.page_size
        n_full = n // ps
        h_bytes = self._seed_for_extra_key(extra_key)
        for b in range(n_full):
            blk = struct.pack(f"<{ps}q", *token_ids[b * ps : (b + 1) * ps])
            h_bytes = hashlib.sha256(h_bytes + blk).digest()
        rem = n - n_full * ps
        if rem > 0:
            tail = struct.pack(f"<{rem}q", *token_ids[n_full * ps : n])
            h_bytes = hashlib.sha256(h_bytes + b"T" + tail).digest()
        return h_bytes.hex()

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        leave_last_token: bool = True,
        extra_key: str | None = None,
        max_prefix_len: int | None = None,
    ) -> tuple[int, str] | None:
        """Return longest cached `(num_tokens, key)` matching `token_ids` in a single hash pass."""
        if self.cache_mode == "off":
            return None
        max_len = len(token_ids) - (1 if leave_last_token else 0)
        if max_prefix_len is not None:
            max_len = min(max_len, int(max_prefix_len))
        if max_len <= 0:
            return None
        with self._lock:
            if not self._known_lengths:
                return None
            cands = sorted(L for L in self._known_lengths.keys() if 0 < L <= max_len)
        if not cands:
            return None

        ps = self.page_size
        max_cand = cands[-1]
        n_full_max = max_cand // ps
        aligned_cands = {L for L in cands if L % ps == 0}
        tail_by_block: dict[int, list[int]] = {}
        for L in cands:
            if L % ps != 0:
                tail_by_block.setdefault(L // ps, []).append(L)

        best: tuple[int, str] | None = None
        h_bytes = self._seed_for_extra_key(extra_key)

        with self._lock:
            if 0 in tail_by_block:
                for L in tail_by_block[0]:
                    tail = struct.pack(f"<{L}q", *token_ids[:L])
                    k = hashlib.sha256(h_bytes + b"T" + tail).hexdigest()
                    if self._is_present_locked(k):
                        best = (L, k)

            for b in range(n_full_max):
                blk = struct.pack(f"<{ps}q", *token_ids[b * ps : (b + 1) * ps])
                h_bytes = hashlib.sha256(h_bytes + blk).digest()
                pos = (b + 1) * ps
                if pos in aligned_cands:
                    k = h_bytes.hex()
                    if self._is_present_locked(k):
                        best = (pos, k)
                if (b + 1) in tail_by_block:
                    for L in tail_by_block[b + 1]:
                        rem = L - pos
                        tail = struct.pack(f"<{rem}q", *token_ids[pos:L])
                        k = hashlib.sha256(h_bytes + b"T" + tail).hexdigest()
                        if self._is_present_locked(k):
                            best = (L, k)
        return best

    def _evict_nvme_to_budget(self) -> None:
        # Evict foreign-namespace files first, then active LRU entries.
        # Only decrement _nvme_bytes when unlink actually succeeds (or file is gone).
        while self._foreign_nvme and self._nvme_bytes > self.nvme_budget_bytes:
            old_p, old_sz = self._foreign_nvme.popitem(last=False)
            try:
                old_p.unlink(missing_ok=True)
                self._nvme_bytes = max(0, self._nvme_bytes - old_sz)
            except OSError as exc:
                logger.warning("Failed to unlink foreign OKQ2 file %s: %s", old_p, exc)
                self._foreign_nvme[old_p] = old_sz
                break

        while self._nvme and self._nvme_bytes > self.nvme_budget_bytes:
            old_k, (old_p, old_len, old_sz) = self._nvme.popitem(last=False)
            try:
                old_p.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to unlink OKQ2 file %s: %s", old_p, exc)
                self._nvme[old_k] = (old_p, old_len, old_sz)
                break
            self._nvme_bytes = max(0, self._nvme_bytes - old_sz)
            if not self._is_present_locked(old_k):
                self._dec_length(old_len)

    def _pop_pending_locked(self, key: str) -> _QSACacheEntry | None:
        popped = self._pending_nvme.pop(key, None)
        if popped is not None:
            self._pending_nvme_bytes = max(0, self._pending_nvme_bytes - popped.nbytes)
        return popped

    def _write_nvme_sync(self, entry: _QSACacheEntry, *, from_pending: bool = False) -> bool:
        if self.cache_dir is None or self.nvme_budget_bytes <= 0:
            if from_pending:
                with self._lock:
                    if self._pop_pending_locked(entry.key) is not None and not self._is_present_locked(entry.key):
                        self._dec_length(entry.num_tokens)
            return False
        with self._lock:
            if entry.key in self._nvme:
                self._nvme.move_to_end(entry.key)
                if from_pending:
                    self._pop_pending_locked(entry.key)
                return True
        path = self._entry_path(entry.key)
        meta = {
            **entry.meta,
            "ns_hash": self.ns_hash,
            "key": entry.key,
            "num_tokens": entry.num_tokens,
        }
        try:
            fsize = _okq2_write_file(path, meta=meta, tensors=entry.tensors, fsync=self.fsync)
        except Exception as exc:
            logger.warning("Failed to write OKQ2 file %s: %s", path, exc)
            if from_pending:
                with self._lock:
                    if self._pop_pending_locked(entry.key) is not None and not self._is_present_locked(entry.key):
                        self._dec_length(entry.num_tokens)
            return False
        if fsize > self.nvme_budget_bytes:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            if from_pending:
                with self._lock:
                    if self._pop_pending_locked(entry.key) is not None and not self._is_present_locked(entry.key):
                        self._dec_length(entry.num_tokens)
            return False
        with self._lock:
            was_present = self._is_present_locked(entry.key)
            self._nvme[entry.key] = (path, entry.num_tokens, fsize)
            self._nvme_bytes += fsize
            if from_pending:
                self._pop_pending_locked(entry.key)
            if not was_present:
                self._inc_length(entry.num_tokens)
            self._evict_nvme_to_budget()
        return True

    def _enqueue_nvme_write_locked(self, entry: _QSACacheEntry) -> bool:
        if self.cache_dir is None or self.nvme_budget_bytes <= 0:
            return False
        if entry.nbytes > self.nvme_budget_bytes:
            return False
        if entry.key in self._nvme:
            self._nvme.move_to_end(entry.key)
            return True
        if entry.key in self._pending_nvme:
            return True
        q = self._write_queue
        if q is None or self._closed:
            return self._write_nvme_sync(entry, from_pending=False)
        if self._max_pending_nvme_bytes > 0 and (
            self._pending_nvme_bytes + entry.nbytes > self._max_pending_nvme_bytes
        ):
            logger.warning(
                "OKQ2 background NVMe staging byte cap reached (%d + %d > %d B); skipping NVMe persist for key=%s",
                self._pending_nvme_bytes,
                entry.nbytes,
                self._max_pending_nvme_bytes,
                entry.key,
            )
            return False
        was_present = self._is_present_locked(entry.key)
        self._pending_nvme[entry.key] = entry
        self._pending_nvme_bytes += entry.nbytes
        if not was_present:
            self._inc_length(entry.num_tokens)
        try:
            q.put_nowait(entry)
            return True
        except queue.Full:
            self._pop_pending_locked(entry.key)
            if not self._is_present_locked(entry.key):
                self._dec_length(entry.num_tokens)
            logger.warning("OKQ2 background NVMe write queue full; skipping NVMe persist for key=%s", entry.key)
            return False

    def put(
        self,
        token_ids: Sequence[int],
        *,
        meta: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        allow_nvme: bool = True,
        extra_key: str | None = None,
    ) -> str | None:
        """Insert a checkpoint into RAM and/or NVMe tiers according to `cache_mode`."""
        if self.cache_mode == "off":
            return None
        key = self.compute_key(token_ids, extra_key=extra_key)
        num_tokens = len(token_ids)
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        entry = _QSACacheEntry(
            key=key,
            num_tokens=num_tokens,
            nbytes=nbytes,
            meta=meta,
            tensors=tensors,
        )

        with self._lock:
            if self.cache_mode == "nvme":
                if allow_nvme and self._enqueue_nvme_write_locked(entry):
                    return key
                return None

            # "ram" or "mixed"
            if key in self._ram:
                self._ram.move_to_end(key)
                if self.cache_mode == "mixed" and allow_nvme:
                    self._enqueue_nvme_write_locked(entry)
                return key

            if nbytes <= self.ram_budget_bytes:
                while self._ram and (self._ram_bytes + nbytes > self.ram_budget_bytes):
                    ev_k, ev_e = self._ram.popitem(last=False)
                    self._ram_bytes -= ev_e.nbytes
                    if not self._is_present_locked(ev_k):
                        self._dec_length(ev_e.num_tokens)
                    if self.cache_mode == "mixed" and allow_nvme and ev_k not in self._nvme and ev_k not in self._pending_nvme:
                        # Spill evicted RAM entry to NVMe asynchronously (only when allow_nvme=True)
                        self._enqueue_nvme_write_locked(ev_e)
                was_present = self._is_present_locked(key)
                self._ram[key] = entry
                self._ram_bytes += nbytes
                if not was_present:
                    self._inc_length(num_tokens)
                if self.cache_mode == "mixed" and allow_nvme:
                    # Async write-through to NVMe so cross-restart reload works without stalling decode
                    self._enqueue_nvme_write_locked(entry)
                return key

            # Entry exceeds RAM budget alone: spill directly to NVMe if mixed
            if self.cache_mode == "mixed" and allow_nvme and self._enqueue_nvme_write_locked(entry):
                return key
            return None

    def get(self, key: str) -> _QSACacheEntry | None:
        with self._lock:
            if key in self._ram:
                entry = self._ram[key]
                self._ram.move_to_end(key)
                return entry
            if key in self._pending_nvme:
                return self._pending_nvme[key]
            nvme_info = self._nvme.get(key)
        if nvme_info is None:
            return None
        path, num_tokens, fsize = nvme_info
        try:
            hdr, tensors = _okq2_read_file(path, verify_crc=self.verify_crc)
            if hdr.get("ns_hash") != self.ns_hash or hdr.get("key") != key:
                raise ValueError("OKQ2 header namespace/key mismatch")
        except Exception as exc:
            logger.warning("Dropping corrupted/invalid OKQ2 entry %s (%s): %s", key, path, exc)
            with self._lock:
                if self._nvme.get(key) == nvme_info:
                    self._nvme.pop(key, None)
                    try:
                        path.unlink(missing_ok=True)
                        self._nvme_bytes = max(0, self._nvme_bytes - fsize)
                    except OSError:
                        pass
                    if not self._is_present_locked(key):
                        self._dec_length(num_tokens)
            return None
        try:
            os.utime(path, None)
        except OSError:
            pass
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        entry = _QSACacheEntry(
            key=key,
            num_tokens=int(hdr["num_tokens"]),
            nbytes=nbytes,
            meta=hdr,
            tensors=tensors,
        )
        with self._lock:
            if key in self._nvme:
                self._nvme.move_to_end(key)
            # Promote into RAM LRU in mixed mode if it fits
            if self.cache_mode == "mixed" and nbytes <= self.ram_budget_bytes and key not in self._ram:
                while self._ram and (self._ram_bytes + nbytes > self.ram_budget_bytes):
                    ev_k, ev_e = self._ram.popitem(last=False)
                    self._ram_bytes -= ev_e.nbytes
                    if not self._is_present_locked(ev_k):
                        self._dec_length(ev_e.num_tokens)
                was_present = self._is_present_locked(key)
                self._ram[key] = entry
                self._ram_bytes += nbytes
                if not was_present:
                    self._inc_length(entry.num_tokens)
        return entry


class OasisQSAPrefixCoordinator:
    """Lightweight QSA-native prefix cache coordinator (compatible with SGLang scheduler hooks).

    MTP (`NEXTN`/`EAGLE`): when constructed with `expect_draft=True`, checkpoints also carry
    the 1-layer draft `QSATokenToKVPool` (host pages + compressed indexer K), and entries are
    keyed on the prefix plus the one token the draft consumed at the last cached position
    (draft KV at position `p` encodes `(target_hidden[p], embed(token[p + 1]))`, the same
    reason SGLang's radix cache uses bigram keys under EAGLE). Caching stays disabled until
    `register_draft_qsa_kv_pool` attaches the draft pool.

    TP > 1: hit lengths are agreed with `all_reduce(MIN)` over the TP CPU group before any
    rank restores, and a post-restore `all_reduce(MIN)` barrier rolls every rank back if one
    rank's restore failed, so all ranks always schedule identical extend batches.
    """

    is_oasiskv_qsa: bool = True

    def __init__(
        self,
        *,
        qsa_kv_pool: Any,
        allocator: OasisQSAPagedAllocator,
        req_to_token: torch.Tensor,
        qsa_cfg: OasisQSAConfig,
        model_id: str = "",
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_rank: int = 0,
        pp_size: int = 1,
        expect_draft: bool = False,
        tp_group: Any = None,
    ) -> None:
        self.qsa_kv_pool = qsa_kv_pool
        self.full_pool: OasisQSAFullKVPool = qsa_kv_pool.full_kv_pool
        self.allocator = allocator
        self.req_to_token = req_to_token
        self.qsa_cfg = qsa_cfg
        self.cache_mode = qsa_cfg.cache_mode
        self.device = self.full_pool.dev
        self.forward_stream: Any = None
        self.min_tokens = int(qsa_cfg.prefix_cache_min_tokens)
        self.stats = {
            "saves": 0,
            "hits": 0,
            "misses": 0,
            "tokens_restored": 0,
            "tp_consensus_rounds": 0,
            "tp_rollbacks": 0,
        }
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.pp_rank = int(pp_rank)
        self.pp_size = int(pp_size)
        if self.pp_size > 1 and self.cache_mode != "off":
            raise ValueError("OasisQSAPrefixCoordinator does not support pipeline parallelism (pp_size > 1)")
        self._tp_group = tp_group
        self.expect_draft = bool(expect_draft)
        self.draft_kv_pool: Any = None
        self.draft_full_pool: OasisQSAFullKVPool | None = None
        self._warned_no_draft = False

        mamba_pool = getattr(qsa_kv_pool, "mamba_pool", None)
        mamba_sig = "none"
        if mamba_pool is not None:
            mc = getattr(mamba_pool, "mamba_cache", None)
            conv_sig = [
                (list(c.shape[0:1]) + list(c.shape[2:]), str(c.dtype))
                for c in (getattr(mc, "conv", None) or [])
            ]
            temp = getattr(mc, "temporal", None)
            temp_sig = (list(temp.shape[0:1]) + list(temp.shape[2:]), str(temp.dtype)) if temp is not None else None
            sib_sig = [type(s).__name__ for s in (getattr(mamba_pool, "_slot_siblings", None) or [])]
            mamba_sig = json.dumps({"conv": conv_sig, "temp": temp_sig, "sib": sib_sig}, sort_keys=True)

        eff_model_id = qsa_cfg.prefix_cache_model_id or str(model_id or "")
        # Non-MTP namespace is byte-identical to Phase 2 so existing OKQ2 caches stay valid.
        self._ns_base: dict[str, Any] = {
            "v": 2,
            "model": eff_model_id,
            "tp": [self.tp_rank, self.tp_size],
            "pp": [self.pp_rank, self.pp_size],
            "page_size": self.full_pool.page_size,
            "compress_ratio": self.full_pool.compress_ratio,
            "layers": self.full_pool.layer_num,
            "head_num": self.full_pool.head_num,
            "head_dim": self.full_pool.head_dim,
            "dtype": str(self.full_pool.dtype),
            "pcie_quant": self.full_pool.qsa_cfg.pcie_quant,
            "qsa_comp_dtype": str(getattr(qsa_kv_pool, "qsa_compressed_dtype", "")),
            "qsa_idx_heads": int(getattr(qsa_kv_pool, "qsa_index_kv_heads", 0)),
            "qsa_idx_dim": int(getattr(qsa_kv_pool, "qsa_index_head_dim", 0)),
            "mamba": mamba_sig,
        }
        self._rank_dir: Path | None = None
        if qsa_cfg.prefix_cache_dir is not None:
            self._rank_dir = Path(qsa_cfg.prefix_cache_dir)
            if self.tp_size > 1 or self.pp_size > 1:
                self._rank_dir = self._rank_dir / f"tp{self.tp_rank}_pp{self.pp_rank}"

        if self.expect_draft:
            # Placeholder until the draft pool registers: never scans/evicts the cache dir
            # and never matches, so target-only entries cannot be served to an MTP server.
            self.cache = OasisQSAPrefixCache(
                cache_mode="off", namespace="pending-mtp-draft", page_size=self.full_pool.page_size
            )
        else:
            self.cache = self._build_cache()

        # Let the draft worker's KV configurator find this coordinator through the shared allocator.
        try:
            setattr(allocator, "_oasiskv_qsa_prefix_coordinator", self)
        except AttributeError:
            pass
        for dkv in list(getattr(allocator, "_oasiskv_qsa_draft_kv_pools", None) or []):
            self.register_draft_qsa_kv_pool(dkv)

    # ------------------------------------------------------------------ namespace / draft

    def _namespace(self) -> str:
        ns = dict(self._ns_base)
        if self.expect_draft:
            dkv = self.draft_kv_pool
            dfp = self.draft_full_pool
            ns["mtp"] = {
                "bigram": 1,
                "draft_layers": int(dfp.layer_num) if dfp is not None else -1,
                "draft_head_num": int(dfp.head_num) if dfp is not None else -1,
                "draft_head_dim": int(dfp.head_dim) if dfp is not None else -1,
                "draft_dtype": str(dfp.dtype) if dfp is not None else "",
                "draft_pcie_quant": dfp.qsa_cfg.pcie_quant if dfp is not None else "",
                "draft_comp_layers": len(getattr(dkv, "qsa_compressed_k_buffer_pool", None) or []),
                "draft_comp_dtype": str(getattr(dkv, "qsa_compressed_dtype", "")),
                "draft_idx_heads": int(getattr(dkv, "qsa_index_kv_heads", 0)),
                "draft_idx_dim": int(getattr(dkv, "qsa_index_head_dim", 0)),
            }
        return json.dumps(ns, sort_keys=True)

    def _build_cache(self) -> OasisQSAPrefixCache:
        return OasisQSAPrefixCache(
            cache_mode=self.qsa_cfg.cache_mode,
            namespace=self._namespace(),
            page_size=self.full_pool.page_size,
            ram_budget_bytes=int(self.qsa_cfg.prefix_cache_ram_gb * (1 << 30)),
            nvme_budget_bytes=int(self.qsa_cfg.prefix_cache_nvme_gb * (1 << 30)),
            cache_dir=self._rank_dir,
            verify_crc=self.qsa_cfg.prefix_cache_verify_crc,
            fsync=self.qsa_cfg.prefix_cache_fsync,
        )

    def register_draft_qsa_kv_pool(self, draft_kv_pool: Any) -> None:
        """Attach the 1-layer MTP draft `QSATokenToKVPool` so its pages checkpoint with the target."""
        if draft_kv_pool is self.draft_kv_pool:
            return
        if self.draft_kv_pool is not None:
            raise RuntimeError("OasisQSAPrefixCoordinator supports exactly one MTP draft pool")
        dfp = getattr(draft_kv_pool, "full_kv_pool", None)
        if not getattr(dfp, "is_oasiskv_qsa", False):
            raise TypeError(
                f"Draft pool must wrap OasisQSAFullKVPool, got {type(dfp).__name__}"
            )
        if dfp.page_size != self.full_pool.page_size or dfp.compress_ratio != self.full_pool.compress_ratio:
            raise ValueError(
                f"Draft QSA pool page_size/compress_ratio ({dfp.page_size}/{dfp.compress_ratio}) "
                f"!= target ({self.full_pool.page_size}/{self.full_pool.compress_ratio})"
            )
        if dfp.num_rows != self.full_pool.num_rows:
            raise ValueError(
                f"Draft QSA pool num_rows ({dfp.num_rows}) != target ({self.full_pool.num_rows})"
            )
        if dfp is self.full_pool:
            raise ValueError("Draft QSA pool must be distinct from the target pool")
        self.draft_kv_pool = draft_kv_pool
        self.draft_full_pool = dfp
        self.expect_draft = True
        old = self.cache
        self.cache = self._build_cache()
        old.close()
        logger.info(
            "OasisQSAPrefixCoordinator: MTP draft pool registered (layers=%d, comp_layers=%d); "
            "OKQ2 namespace=%s",
            dfp.layer_num,
            len(getattr(draft_kv_pool, "qsa_compressed_k_buffer_pool", None) or []),
            self.cache.ns_hash[:16],
        )

    @property
    def _draft_ready(self) -> bool:
        return not self.expect_draft or self.draft_kv_pool is not None

    def _check_draft_ready(self) -> bool:
        if self._draft_ready:
            return True
        if not self._warned_no_draft:
            self._warned_no_draft = True
            logger.warning(
                "OasisQSAPrefixCoordinator: MTP is enabled but no draft QSA pool was registered; "
                "QSA prefix caching is disabled for this server."
            )
        return False

    # ------------------------------------------------------------------ scheduler hooks

    def set_forward_stream(self, stream: Any) -> None:
        self.forward_stream = stream

    set_decode_producer_stream = set_forward_stream

    def move_ready_reqs(self) -> None:
        return

    def release_request(self, req: Any) -> None:
        return

    def flush(self) -> None:
        self.cache.flush()

    def close(self) -> None:
        self.cache.close()

    def _sync_forward(self) -> None:
        if self.device.type == "cuda":
            if self.forward_stream is not None:
                self.forward_stream.synchronize()
            else:
                torch.cuda.current_stream(self.device).synchronize()

    @staticmethod
    def _req_is_cacheable(req: Any) -> bool:
        mm = getattr(req, "multimodal_inputs", None)
        if mm is not None:
            fn = getattr(mm, "contains_mm_input", None)
            if not (callable(fn) and not fn()):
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

    # ------------------------------------------------------------------ snapshot / restore

    @staticmethod
    def _ring_slots(kv_pool: Any, row: int, base_pos: int, rem: int, cr: int, device: Any) -> torch.Tensor:
        ring_size = int(getattr(kv_pool, "qsa_ring_size", cr))
        return torch.tensor(
            [row * ring_size + ((base_pos + j) % ring_size) for j in range(rem)],
            dtype=torch.long,
            device=device,
        )

    def _snapshot_qsa_pool(
        self,
        kv_pool: Any,
        full_pool: OasisQSAFullKVPool,
        prefix: str,
        *,
        row: int,
        row_locs: torch.Tensor,
        page_ids: Sequence[int],
        num_tokens: int,
        tensors: dict[str, torch.Tensor],
    ) -> None:
        cr = full_pool.compress_ratio
        tensors[f"{prefix}host_pages"] = full_pool.snapshot_host_pages(page_ids)

        # GPU compressed QSA indexer K for all completed compress_ratio groups
        n_comp = num_tokens // cr
        comp_bufs = getattr(kv_pool, "qsa_compressed_k_buffer_pool", None) or []
        if n_comp > 0 and comp_bufs:
            comp_slots = (row_locs[0 : n_comp * cr : cr] // cr).to(torch.long)
            tensors[f"{prefix}qsa_compressed_k"] = torch.stack(
                [buf[comp_slots].detach().cpu().contiguous() for buf in comp_bufs], dim=0
            )

        # Pending QSA ring if num_tokens is not a multiple of compress_ratio
        rem = num_tokens % cr
        pend_bufs = getattr(kv_pool, "qsa_key_state_buffer_pool", None) or []
        if rem > 0 and pend_bufs:
            ring_slots = self._ring_slots(kv_pool, row, n_comp * cr, rem, cr, self.device)
            tensors[f"{prefix}qsa_pending_k"] = torch.stack(
                [buf[ring_slots].detach().cpu().contiguous() for buf in pend_bufs], dim=0
            )
            tensors[f"{prefix}qsa_pending_pos"] = (
                kv_pool.qsa_rope_position_buffer[ring_slots].detach().cpu().contiguous()
            )

    def _restore_qsa_pool(
        self,
        kv_pool: Any,
        full_pool: OasisQSAFullKVPool,
        prefix: str,
        *,
        entry: _QSACacheEntry,
        row: int,
        locs: torch.Tensor,
        page_ids: Sequence[int],
        matched_len: int,
    ) -> None:
        cr = full_pool.compress_ratio
        host_key = f"{prefix}host_pages"
        if host_key not in entry.tensors:
            raise RuntimeError(f"OKQ2 entry is missing {host_key!r}")
        # 1. Full KV directly into pinned host slabs (zero GPU H2D)
        full_pool.restore_host_pages(page_ids, entry.tensors[host_key])

        # 2. GPU compressed QSA indexer K
        n_comp = matched_len // cr
        comp_bufs = getattr(kv_pool, "qsa_compressed_k_buffer_pool", None) or []
        if n_comp > 0 and comp_bufs:
            comp_key = f"{prefix}qsa_compressed_k"
            comp_k = entry.tensors.get(comp_key)
            if comp_k is None or comp_k.shape[0] != len(comp_bufs) or comp_k.shape[1] != n_comp:
                raise RuntimeError(
                    f"OKQ2 entry {comp_key!r} shape {None if comp_k is None else tuple(comp_k.shape)} "
                    f"does not match {len(comp_bufs)} layers x {n_comp} groups"
                )
            comp_slots = (locs[0 : n_comp * cr : cr] // cr).to(torch.long)
            for l_idx, buf in enumerate(comp_bufs):
                buf[comp_slots] = comp_k[l_idx].to(buf.device, non_blocking=True)

        # 3. Pending QSA ring if non-multiple of compress_ratio
        rem = matched_len % cr
        pend_bufs = getattr(kv_pool, "qsa_key_state_buffer_pool", None) or []
        if rem > 0 and pend_bufs:
            pend_k = entry.tensors.get(f"{prefix}qsa_pending_k")
            pend_pos = entry.tensors.get(f"{prefix}qsa_pending_pos")
            if pend_k is None or pend_pos is None:
                raise RuntimeError(f"OKQ2 entry is missing {prefix}qsa_pending_k/pos for rem={rem}")
            ring_slots = self._ring_slots(kv_pool, row, n_comp * cr, rem, cr, self.device)
            for l_idx, buf in enumerate(pend_bufs):
                buf[ring_slots] = pend_k[l_idx].to(buf.device, non_blocking=True)
            kv_pool.qsa_rope_position_buffer[ring_slots] = pend_pos.to(
                kv_pool.qsa_rope_position_buffer.device, non_blocking=True
            )

    def _save_req_prefix(
        self,
        req: Any,
        *,
        num_tokens: int,
        allow_nvme: bool,
        tail_token: int | None = None,
    ) -> bool:
        if self.cache_mode == "off" or num_tokens < self.min_tokens:
            return False
        if not self._check_draft_ready():
            return False
        # Upstream SGLang QSA extend assumes group- and page-aligned prefixes
        # (`prefix_len % page_size == 0`, implying `prefix_len % compress_ratio == 0`);
        # unaligned prefix_len produces negative `compress_member_rows` in qsa_indexer.py.
        if num_tokens % self.full_pool.page_size != 0:
            return False
        if not self._req_is_cacheable(req):
            return False
        if getattr(req, "is_retracted", False):
            return False
        mtp = self.draft_kv_pool is not None
        if mtp and tail_token is None:
            # Without the token the draft consumed at position num_tokens-1 the draft KV
            # there cannot be keyed safely.
            return False
        kv = getattr(req, "kv", None)
        kv_alloc_len = getattr(kv, "kv_allocated_len", None) if kv is not None else None
        if kv_alloc_len is not None and int(kv_alloc_len) != num_tokens:
            # Guard against retracted-and-resumed requests whose Mamba state has already
            # advanced past `origin_input_ids[:num_tokens]` into generated `output_ids`.
            return False
        row = getattr(kv, "req_pool_idx", getattr(req, "req_pool_idx", None))
        if row is None or int(row) <= 0:
            return False
        row = int(row)
        full_ids = getattr(req, "origin_input_ids", None)
        if full_ids is None or len(full_ids) < num_tokens:
            return False
        token_ids = [int(x) for x in full_ids[:num_tokens]]
        key_ids = token_ids + [int(tail_token)] if mtp else token_ids
        extra_key = getattr(req, "extra_key", None)

        try:
            # Wait for forward stream (target forward AND the draft extend that follows it on
            # the same stream) before reading host KV pages, GPU compressed K, and Mamba state.
            self._sync_forward()

            ps = self.full_pool.page_size
            n_pages = (num_tokens + ps - 1) // ps
            row_locs = self.req_to_token[row, :num_tokens]
            page_locs = row_locs[0::ps].detach().cpu().tolist()
            if len(page_locs) != n_pages or any(int(s) < ps for s in page_locs):
                return False
            page_ids = [int(s) // ps for s in page_locs]

            mamba_schema: Any = None
            mamba_pool = getattr(self.qsa_kv_pool, "mamba_pool", None)
            mamba_idx = getattr(kv, "mamba_pool_idx", None) if kv is not None else None
            if mamba_pool is not None and mamba_idx is None:
                logger.warning("QSA prefix save skipped: mamba_pool is active but mamba_pool_idx is None")
                return False

            tensors: dict[str, torch.Tensor] = {}
            self._snapshot_qsa_pool(
                self.qsa_kv_pool, self.full_pool, "",
                row=row, row_locs=row_locs, page_ids=page_ids, num_tokens=num_tokens, tensors=tensors,
            )
            if mtp:
                assert self.draft_full_pool is not None
                self._snapshot_qsa_pool(
                    self.draft_kv_pool, self.draft_full_pool, "draft_",
                    row=row, row_locs=row_locs, page_ids=page_ids, num_tokens=num_tokens, tensors=tensors,
                )

            # Snapshot full Mamba + PLE sibling state via SGLang's exact get_cpu_copy
            if mamba_pool is not None:
                assert mamba_idx is not None
                idx_1 = mamba_idx.unsqueeze(0) if mamba_idx.ndim == 0 else mamba_idx.reshape(1)
                mamba_cpu = mamba_pool.get_cpu_copy(idx_1)
                mamba_schema = _flatten_nested_tensors(mamba_cpu, "mamba", tensors)

            cr = self.full_pool.compress_ratio
            meta = {
                "n_pages": n_pages,
                "n_comp": num_tokens // cr,
                "rem": num_tokens % cr,
                "mamba_schema": mamba_schema,
                "prefix_len": num_tokens,
                "draft": 1 if mtp else 0,
            }
            key = self.cache.put(
                key_ids,
                meta=meta,
                tensors=tensors,
                allow_nvme=allow_nvme,
                extra_key=extra_key,
            )
            if key is not None:
                self.stats["saves"] += 1
                return True
            return False
        except (OSError, ValueError, RuntimeError, IndexError) as exc:
            logger.warning("QSA prefix save failed (num_tokens=%d): %s", num_tokens, exc)
            return False

    def on_prefill_chunk_done(self, req: Any, *, chunk_size: int = 8192) -> bool:
        """Checkpoint intermediate chunked-prefill boundaries (`is_middle_chunk`).

        Saves at the final middle chunk before prompt completion (RAM + async NVMe)
        and at periodic 32K milestones (RAM only) to avoid quadratic memcpy on 128K+ prompts.
        Under MTP the draft extend of this chunk ran on the same forward stream before this
        hook and used `origin_input_ids[extend_end]` as its last-position tail token
        (`ScheduleBatch.chunked_req_next_prompt_token`), which becomes the bigram key token.
        """
        if self.cache_mode == "off":
            return False
        if len(getattr(req, "output_ids", None) or []) > 0:
            # Retracted request re-prefilling with prior output_ids: skip chunk checkpoint
            return False
        end_pos = getattr(req, "extend_end", None)
        full_ids = getattr(req, "origin_input_ids", None)
        if end_pos is None or full_ids is None:
            return False
        end_pos = int(end_pos)
        if end_pos <= 0 or end_pos >= len(full_ids):
            return False
        eff_chunk = max(int(chunk_size), self.full_pool.page_size)
        remaining = len(full_ids) - end_pos
        is_final_middle = remaining <= eff_chunk
        if self.cache_mode == "nvme" and not is_final_middle:
            return False
        if not is_final_middle:
            # Periodic RAM checkpoint every 32K tokens (or at the first chunk >= min_tokens)
            stride = max(32768, eff_chunk)
            prev_pos = max(0, end_pos - eff_chunk)
            crossed_milestone = (end_pos // stride) > (prev_pos // stride)
            if not crossed_milestone:
                return False
        return self._save_req_prefix(
            req,
            num_tokens=end_pos,
            allow_nvme=is_final_middle,
            tail_token=int(full_ids[end_pos]),
        )

    def admit_request_into_staging(self, req: Any) -> bool:
        """Called on prefill completion: save exact full-prompt checkpoint for multi-turn reuse.

        Under MTP the final-chunk draft extend consumed the first sampled token
        (`req.output_ids[0]`, appended before this hook runs) at the last prompt position.
        """
        if self.cache_mode == "off":
            return False
        full_ids = getattr(req, "origin_input_ids", None)
        if full_ids is None or len(full_ids) < self.min_tokens:
            return False
        out_ids = getattr(req, "output_ids", None) or []
        if len(out_ids) > 1:
            # Retracted-and-resumed request whose fill_ids/Mamba state already includes prior
            # generated tokens beyond `origin_input_ids`.
            return False
        full_fill = getattr(req, "full_untruncated_fill_ids", None)
        if full_fill and len(full_fill) != len(full_ids):
            return False
        tail: int | None = None
        if self.draft_kv_pool is not None:
            if len(out_ids) < 1:
                return False
            tail = int(out_ids[0])
        return self._save_req_prefix(req, num_tokens=len(full_ids), allow_nvme=True, tail_token=tail)

    # ------------------------------------------------------------------ TP consensus

    def _get_tp_group(self) -> Any:
        if self._tp_group is None:
            from sglang.srt.distributed.parallel_state import get_tp_group

            self._tp_group = get_tp_group().cpu_group
        return self._tp_group

    def _all_reduce_min(self, value: int) -> int:
        """1-int `all_reduce(MIN)` over the TP CPU (gloo) group; identity when tp_size == 1."""
        if self.tp_size <= 1:
            return int(value)
        import torch.distributed as dist

        t = torch.tensor([int(value)], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self._get_tp_group())
        return int(t.item())

    def _local_match(
        self,
        token_ids: Sequence[int],
        *,
        leave_last_token: bool,
        extra_key: str | None,
        max_prefix_len: int | None,
    ) -> tuple[int, str] | None:
        """Longest local `(prefix_len, key)`; `prefix_len` excludes the MTP bigram tail token."""
        if not self._draft_ready:
            return None
        cap = len(token_ids) - (1 if leave_last_token else 0)
        if max_prefix_len is not None:
            cap = min(cap, int(max_prefix_len))
        if cap <= 0:
            return None
        if self.draft_kv_pool is not None:
            # Entry for prefix L is keyed on token_ids[:L + 1]; token_ids[L] must exist.
            hit = self.cache.match_prefix(
                token_ids,
                leave_last_token=False,
                extra_key=extra_key,
                max_prefix_len=min(cap + 1, len(token_ids)),
            )
            if hit is None:
                return None
            hit = (hit[0] - 1, hit[1])
        else:
            hit = self.cache.match_prefix(
                token_ids,
                leave_last_token=False,
                extra_key=extra_key,
                max_prefix_len=cap,
            )
        if hit is None or hit[0] <= 0 or hit[0] % self.full_pool.page_size != 0:
            return None
        return hit

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        leave_last_token: bool = True,
        extra_key: str | None = None,
        max_prefix_len: int | None = None,
    ) -> tuple[int, str] | None:
        """Longest restorable prefix. With tp_size > 1 this is a COLLECTIVE call: every TP rank
        must call it for the same request in the same order; all ranks return the same length."""
        hit = self._local_match(
            token_ids, leave_last_token=leave_last_token, extra_key=extra_key, max_prefix_len=max_prefix_len
        )
        if self.tp_size <= 1:
            return hit
        # Agree on the largest length that EVERY rank holds. Each round is one all_reduce on
        # every rank and the loop condition only depends on reduced values, so ranks stay in
        # lockstep; `agreed` strictly decreases until it stabilises or reaches 0.
        agreed = self._all_reduce_min(hit[0] if hit is not None else 0)
        self.stats["tp_consensus_rounds"] += 1
        while agreed > 0:
            if hit is None or hit[0] != agreed:
                cap = agreed if max_prefix_len is None else min(int(max_prefix_len), agreed)
                hit = self._local_match(
                    token_ids, leave_last_token=leave_last_token, extra_key=extra_key, max_prefix_len=cap
                )
            new_agreed = self._all_reduce_min(hit[0] if hit is not None else 0)
            self.stats["tp_consensus_rounds"] += 1
            if new_agreed == agreed:
                # Every local length is <= agreed and their min equals agreed -> all equal.
                return hit
            agreed = new_agreed
        return None

    def try_restore_prefix(
        self,
        token_ids: Sequence[int],
        row: int,
        *,
        mamba_pool_idx: torch.Tensor | None = None,
        leave_last_token: bool = True,
        extra_key: str | None = None,
        max_prefix_len: int | None = None,
        prematched: tuple[int, str] | None = None,
        min_free_after_restore: int = 0,
    ) -> tuple[int, torch.Tensor | None]:
        """Restore longest cached QSA (+ MTP draft) + Mamba/PLE prefix into `row` and `mamba_pool_idx`.

        With tp_size > 1 this is COLLECTIVE (pass `prematched` from the collective `match_prefix`,
        or None to run it here); a rank whose restore succeeded rolls back if any rank failed.
        """
        hit = (
            prematched
            if prematched is not None
            else self.match_prefix(
                token_ids,
                leave_last_token=leave_last_token,
                extra_key=extra_key,
                max_prefix_len=max_prefix_len,
            )
        )
        if hit is None:
            # Under TP the hit is globally agreed (all ranks None together): no barrier needed.
            self.stats["misses"] += 1
            return 0, None

        matched_len, locs, alloc_locs = self._restore_local(
            hit, row, mamba_pool_idx, min_free_after_restore=min_free_after_restore
        )

        if self.tp_size > 1:
            agreed = self._all_reduce_min(matched_len)
            if agreed != matched_len or agreed <= 0:
                if alloc_locs is not None:
                    logger.warning(
                        "QSA prefix restore rolled back on tp_rank=%d (local=%d, group min=%d)",
                        self.tp_rank,
                        matched_len,
                        agreed,
                    )
                    self._rollback_restore(row, alloc_locs)
                    self.stats["hits"] -= 1
                    self.stats["tokens_restored"] -= matched_len
                    self.stats["misses"] += 1
                    self.stats["tp_rollbacks"] += 1
                return 0, None
        return matched_len, locs

    def _rollback_restore(self, row: int, alloc_locs: torch.Tensor) -> None:
        self.full_pool.reset_request_rows([row])
        if self.draft_full_pool is not None:
            self.draft_full_pool.reset_request_rows([row])
        self.allocator.free(alloc_locs)

    def _validate_pool_entry(
        self,
        kv_pool: Any,
        full_pool: OasisQSAFullKVPool,
        prefix: str,
        *,
        entry: _QSACacheEntry,
        n_pages: int,
        matched_len: int,
    ) -> None:
        host_key = f"{prefix}host_pages"
        host_t = entry.tensors.get(host_key)
        expected_host = (n_pages, full_pool.layer_num, full_pool.host_page_bytes)
        if host_t is None or host_t.dtype != torch.uint8 or tuple(host_t.shape) != expected_host:
            raise ValueError(
                f"OKQ2 entry {host_key!r} shape/dtype {None if host_t is None else (tuple(host_t.shape), host_t.dtype)} "
                f"!= expected {(expected_host, torch.uint8)}"
            )
        cr = full_pool.compress_ratio
        n_comp = matched_len // cr
        comp_bufs = getattr(kv_pool, "qsa_compressed_k_buffer_pool", None) or []
        if n_comp > 0 and comp_bufs:
            comp_key = f"{prefix}qsa_compressed_k"
            comp_k = entry.tensors.get(comp_key)
            expected_comp = (len(comp_bufs), n_comp, *comp_bufs[0].shape[1:])
            if comp_k is None or tuple(comp_k.shape) != expected_comp:
                raise ValueError(
                    f"OKQ2 entry {comp_key!r} shape {None if comp_k is None else tuple(comp_k.shape)} "
                    f"!= expected {expected_comp}"
                )
        rem = matched_len % cr
        pend_bufs = getattr(kv_pool, "qsa_key_state_buffer_pool", None) or []
        if rem > 0 and pend_bufs:
            pend_k = entry.tensors.get(f"{prefix}qsa_pending_k")
            pend_pos = entry.tensors.get(f"{prefix}qsa_pending_pos")
            expected_pk = (len(pend_bufs), rem, *pend_bufs[0].shape[1:])
            if pend_k is None or tuple(pend_k.shape) != expected_pk:
                raise ValueError(
                    f"OKQ2 entry {prefix}qsa_pending_k shape {None if pend_k is None else tuple(pend_k.shape)} "
                    f"!= expected {expected_pk}"
                )
            if pend_pos is None or tuple(pend_pos.shape) != (rem,):
                raise ValueError(
                    f"OKQ2 entry {prefix}qsa_pending_pos shape {None if pend_pos is None else tuple(pend_pos.shape)} "
                    f"!= expected {(rem,)}"
                )

    def _restore_local(
        self,
        hit: tuple[int, str],
        row: int,
        mamba_pool_idx: torch.Tensor | None,
        *,
        min_free_after_restore: int = 0,
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
        """Rank-local restore. Never raises; returns `(0, None, None)` on any failure with
        every allocated page returned to the allocator."""
        matched_len, key = int(hit[0]), hit[1]
        if matched_len <= 0 or matched_len % self.full_pool.page_size != 0:
            self.stats["misses"] += 1
            return 0, None, None
        try:
            entry = self.cache.get(key)
        except Exception as exc:  # cache.get handles I/O/CRC itself; this guards the TP barrier
            logger.warning("QSA prefix cache lookup failed for key=%s: %s", key, exc)
            entry = None
        if entry is None:
            self.stats["misses"] += 1
            return 0, None, None
        entry_prefix = int(entry.meta.get("prefix_len", entry.num_tokens))
        entry_has_draft = bool(int(entry.meta.get("draft", 0) or 0))
        if entry_prefix != matched_len or entry_has_draft != (self.draft_kv_pool is not None):
            logger.warning(
                "QSA prefix entry key=%s mismatch (prefix_len=%d vs %d, draft=%s); ignoring",
                key, entry_prefix, matched_len, entry_has_draft,
            )
            self.stats["misses"] += 1
            return 0, None, None

        ps = self.full_pool.page_size
        n_pages = (matched_len + ps - 1) // ps
        mamba_schema = entry.meta.get("mamba_schema")
        mamba_pool = getattr(self.qsa_kv_pool, "mamba_pool", None)
        # Validate entry shapes & Mamba metadata BEFORE allocating pages or mutating request state
        try:
            self._validate_pool_entry(
                self.qsa_kv_pool, self.full_pool, "", entry=entry, n_pages=n_pages, matched_len=matched_len
            )
            if self.draft_kv_pool is not None:
                assert self.draft_full_pool is not None
                self._validate_pool_entry(
                    self.draft_kv_pool, self.draft_full_pool, "draft_", entry=entry, n_pages=n_pages, matched_len=matched_len
                )
            if mamba_pool is not None:
                if mamba_schema is None:
                    raise ValueError("OKQ2 entry missing mamba_schema on hybrid Mamba model")
                if mamba_pool_idx is None:
                    raise ValueError("QSA prefix restore requires mamba_pool_idx on hybrid Mamba model")
                mamba_cpu = _unflatten_nested_tensors(mamba_schema, entry.tensors)
            else:
                mamba_cpu = None
        except Exception as exc:
            logger.warning("QSA prefix entry key=%s validation failed: %s; falling back to prefill", key, exc)
            self.stats["misses"] += 1
            return 0, None, None

        # Ensure sufficient headroom remains for the follow-up extend chunk after restore
        if min_free_after_restore > 0 and hasattr(self.allocator, "available_size"):
            need_total = n_pages * ps + int(min_free_after_restore)
            if int(self.allocator.available_size()) < need_total:
                logger.warning(
                    "QSA prefix restore skipped for key=%s: available_size=%d < restore(%d)+headroom(%d)",
                    key,
                    int(self.allocator.available_size()),
                    n_pages * ps,
                    int(min_free_after_restore),
                )
                self.stats["misses"] += 1
                return 0, None, None

        alloc_locs = None
        try:
            # Order behind any in-flight forward/decode batch before reusing recycled pages/rows
            self._sync_forward()

            alloc_locs = self.allocator.alloc(n_pages * ps)
            if alloc_locs is None:
                self.stats["misses"] += 1
                return 0, None, None

            locs = alloc_locs[:matched_len]
            page_ids = [int(s) // ps for s in alloc_locs[0::ps].detach().cpu().tolist()]
            if len(page_ids) != n_pages:
                raise RuntimeError("Allocated page count mismatch during QSA prefix restore")

            # 1-3. Target full KV host pages, compressed indexer K, pending ring
            self._restore_qsa_pool(
                self.qsa_kv_pool, self.full_pool, "",
                entry=entry, row=row, locs=locs, page_ids=page_ids, matched_len=matched_len,
            )
            # 1-3 (MTP). Draft pages + compressed K in lockstep on the SAME page ids
            if self.draft_kv_pool is not None:
                assert self.draft_full_pool is not None
                self._restore_qsa_pool(
                    self.draft_kv_pool, self.draft_full_pool, "draft_",
                    entry=entry, row=row, locs=locs, page_ids=page_ids, matched_len=matched_len,
                )

            # 4. req_to_token row (shared by target and draft runners)
            self.req_to_token[row, :matched_len] = locs.to(self.req_to_token.dtype)

            # 5. Full Mamba + PLE sibling state
            if mamba_pool is not None:
                assert mamba_pool_idx is not None and mamba_cpu is not None
                idx_1 = (
                    mamba_pool_idx.unsqueeze(0)
                    if mamba_pool_idx.ndim == 0
                    else mamba_pool_idx.reshape(1)
                )
                mamba_pool.load_cpu_copy(mamba_cpu, idx_1)

            # 6. Clear CLOCK tables for this row (target + draft) and sync H2D copies
            self.full_pool.reset_request_rows([row])
            if self.draft_full_pool is not None:
                self.draft_full_pool.reset_request_rows([row])
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
        except Exception as exc:
            logger.warning("QSA prefix restore failed for key=%s: %s; falling back to prefill", key, exc)
            if alloc_locs is not None:
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                self.allocator.free(alloc_locs)
            self.stats["misses"] += 1
            return 0, None, None

        self.stats["hits"] += 1
        self.stats["tokens_restored"] += matched_len
        return matched_len, locs, alloc_locs
