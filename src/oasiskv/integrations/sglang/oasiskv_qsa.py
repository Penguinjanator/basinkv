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

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Sequence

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

    cache_mode = str(extra.get("cache_mode", "off") or "off").strip().lower()
    if cache_mode != "off":
        raise ValueError(
            f"OasisKV QSA in SGLang currently requires cache_mode='off', got {cache_mode!r}."
        )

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

        # Static CUDA-graph scratch buffers for CLOCK miss fill & per-launch owner claim
        self._miss_items = torch.zeros(
            (self.num_rows * _QSA_MAX_MISS_PER_REQ, 4), dtype=torch.int32, device=dev
        )
        self._d_total_misses = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._req_owner = torch.full((self.num_rows,), -1, dtype=torch.int32, device=dev)

        # Shared 1-layer GPU prefill scratch (lazily grown, released on decode)
        self._prefill_k: torch.Tensor | None = None
        self._prefill_v: torch.Tensor | None = None
        self._prefill_cap: int = 0
        self._used_bits: torch.Tensor | None = None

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
            (self.layer_num, self.host_page_bytes),
            dtype=torch.uint8,
            pin_memory=self._pin_memory,
        )
        self._host_superblocks.append(raw)
        if self._cuda_lib is not None:
            base_ptr = self._cuda_lib.get_host_device_pointer(raw)
            ptrs = torch.tensor(
                [base_ptr + l * self.host_page_bytes for l in range(self.layer_num)],
                dtype=torch.int64,
            )
            self.host_page_ptrs[:, 0].copy_(ptrs.to(self.dev))
        else:
            for l in range(self.layer_num):
                self._cpu_host_pages[l][0] = raw[l]
        self.backed_pages = 1

    def max_growable_host_pages(self) -> int:
        """Upper bound on additional host pages permitted under host_ram_gb and MemAvailable."""
        rem_slots = max(0, self.max_pages - self.backed_pages)
        if rem_slots == 0:
            return 0
        bytes_per_logical_page = self.layer_num * self.host_page_bytes
        cap = rem_slots
        if self._host_ram_cap_bytes is not None:
            rem_cap = max(0, self._host_ram_cap_bytes - self.host_bytes_allocated)
            cap = min(cap, rem_cap // bytes_per_logical_page)
        avail = _read_host_mem_available_bytes()
        if avail is not None:
            reserve = _host_os_reserve_bytes()
            usable = max(0, avail - reserve)
            cap = min(cap, usable // bytes_per_logical_page)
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

    def clear(self) -> None:
        self.pool_to_slot.fill_(-1)
        self.slot_to_pool.fill_(-1)
        self.ref_bit.zero_()
        self.clock_hand.zero_()
        self.release_prefill_scratch()

    def release_prefill_scratch(self) -> None:
        if self._prefill_k is not None:
            self._prefill_k = None
            self._prefill_v = None
            self._prefill_cap = 0
            self._used_bits = None

    def _get_prefill_scratch(self, total_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        if total_k > self._prefill_cap or self._prefill_k is None or self._prefill_v is None:
            # Allocate exact needed capacity (floor 4096) to stay within fixed GPU reservation.
            new_cap = max(4096, int(total_k))
            self._prefill_k = torch.empty(
                (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
            )
            self._prefill_v = torch.empty(
                (new_cap, self.head_num, self.head_dim), dtype=self.dtype, device=self.dev
            )
            self._prefill_cap = new_cap
        return self._prefill_k[:total_k], self._prefill_v[:total_k]

    def _get_used_bits(self, B: int, max_words: int) -> torch.Tensor:
        if (
            self._used_bits is None
            or self._used_bits.shape[0] < B
            or self._used_bits.shape[1] < max_words
        ):
            self._used_bits = torch.zeros(
                (max(B, 1), max(max_words, 64)), dtype=torch.int32, device=self.dev
            )
        return self._used_bits[:B, :max_words]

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
            if slot <= 0:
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct 1-layer `[sum(seq_lens), H_kv, D]` K/V for chunked prefill.

        Reads ONLY prefix pools referenced by `topk_indices` over UVA, then copies
        current-chunk `[prefix_len .. seq_len)` directly from GPU `(k_chunk, v_chunk)`.
        """
        d_layer = self._dense_layer_idx(layer_id)
        total_k = int(sum(sequence_lens))
        prefix_lens = [int(s) - int(e) for s, e in zip(sequence_lens, extend_lens)]
        max_prefix = max(prefix_lens, default=0)
        packed_k, packed_v = self._get_prefill_scratch(total_k)

        B = len(sequence_lens)
        max_prefix_pools = (max_prefix + self.compress_ratio - 1) // self.compress_ratio
        if max_prefix_pools > 0:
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
                for b in range(B):
                    r = int(req_cpu[b])
                    base = int(cuk_cpu[b])
                    plen = prefix_lens[b]
                    for p in used_sets[b]:
                        for c in range(self.compress_ratio):
                            t = p * self.compress_ratio + c
                            if t >= plen:
                                break
                            slot = int(req_to_token[r, t].item())
                            if slot <= 0:
                                continue
                            kt, vt = self._cpu_read_token(d_layer, slot // self.page_size, slot % self.page_size)
                            packed_k[base + t].copy_(kt)
                            packed_v[base + t].copy_(vt)

        # Copy current chunk [prefix_len .. seq_len) straight from GPU (k_chunk, v_chunk)
        k_c = k_chunk.reshape(-1, self.head_num, self.head_dim).to(self.dtype)
        v_c = v_chunk.reshape(-1, self.head_num, self.head_dim).to(self.dtype)
        q_off = 0
        k_off = 0
        for b in range(B):
            elen = int(extend_lens[b])
            plen = prefix_lens[b]
            if elen > 0:
                packed_k[k_off + plen : k_off + plen + elen].copy_(k_c[q_off : q_off + elen])
                packed_v[k_off + plen : k_off + plen + elen].copy_(v_c[q_off : q_off + elen])
            q_off += elen
            k_off += int(sequence_lens[b])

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
                miss_items=self._miss_items,
                d_total_misses=self._d_total_misses,
                host_page_ptrs=self.host_page_ptrs,
                layer_idx=d_layer,
                req_to_token=req_to_token,
                hot_k=self.hot_k[d_layer],
                hot_v=self.hot_v[d_layer],
                valid_counts=valid_counts,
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

        # Exact CPU / PyTorch reference implementation (matches CUDA 2-sweep CLOCK)
        batch, topk = int(topk_indices.shape[0]), int(topk_indices.shape[1])
        tk_cpu = topk_indices.detach().cpu().tolist()
        sl_cpu = seq_lens.detach().cpu().tolist()
        rr_cpu = row_req_pool_indices.detach().cpu().tolist()
        vc_list = [0] * batch

        # Group consecutive rows per request
        step = max(1, int(rows_per_req))
        for row0 in range(0, batch, step):
            row_end = min(batch, row0 + step)
            r = int(rr_cpu[row0])
            if r <= 0 or r >= self.num_rows:
                continue
            pinned: set[int] = set()
            misses: list[int] = []
            seen_miss: set[int] = set()
            max_slen = 0
            for row in range(row0, row_end):
                slen = int(sl_cpu[row])
                max_slen = max(max_slen, slen)
                vc = 0
                for tok in tk_cpu[row]:
                    if 0 <= tok < slen:
                        vc += 1
                        p = tok // self.compress_ratio
                        if p < self.max_pools:
                            hslot = int(self.pool_to_slot[d_layer, r, p].item())
                            if 0 <= hslot < self.W_pools:
                                self.ref_bit[d_layer, r, hslot] = 1
                                pinned.add(hslot)
                            elif p not in seen_miss:
                                seen_miss.add(p)
                                misses.append(p)
                vc_list[row] = vc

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
                # Fill pool from host
                tok0 = p * self.compress_ratio
                for c in range(self.compress_ratio):
                    t = tok0 + c
                    if t >= max_slen:
                        break
                    slot = int(req_to_token[r, t].item())
                    if slot <= 0:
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
            num_cols = zero_fill_cols if zero_fill_cols > 0 else vc
            if zero_fill_cols > 0 and vc < zero_fill_cols:
                out_k[out_base + vc : out_base + zero_fill_cols].zero_()
                out_v[out_base + vc : out_base + zero_fill_cols].zero_()
            if r <= 0 or r >= self.num_rows:
                continue
            for col in range(min(vc, topk)):
                tok = int(tk_cpu[row][col])
                if tok < 0 or tok >= slen:
                    if zero_fill_cols > 0:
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
                    if slot > 0:
                        kt, vt = self._cpu_read_token(d_layer, slot // self.page_size, slot % self.page_size)
                        out_k[out_base + col].copy_(kt.to(out_k.dtype))
                        out_v[out_base + col].copy_(vt.to(out_v.dtype))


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

    def _maybe_grow_for(self, need_pages: int) -> None:
        if need_pages <= len(self.free_pages):
            return
        if self.num_staged_pages > 0:
            self.merge_and_sort_free()
        if need_pages <= len(self.free_pages):
            return
        deficit = need_pages - len(self.free_pages)
        rem_total = max(0, (1 + self._total_pages) - self._unbacked_next)
        if rem_total < deficit:
            return
        # If host pages beyond _unbacked_next were already backed earlier, expose them first
        already_backed = min(1 + self._total_pages, self._qsa_full_pool.backed_pages)
        if already_backed > self._unbacked_next:
            new_ids = torch.arange(self._unbacked_next, already_backed, dtype=torch.int64, device=self.device)
            self.free_pages = torch.cat((self.free_pages, new_ids), dim=0)
            self._unbacked_next = already_backed
            if need_pages <= len(self.free_pages):
                return
            deficit = need_pages - len(self.free_pages)
        added = self._qsa_full_pool.grow_host_pages(deficit)
        if added > 0:
            start = self._unbacked_next
            end = min(1 + self._total_pages, self._qsa_full_pool.backed_pages)
            if end > start:
                new_ids = torch.arange(start, end, dtype=torch.int64, device=self.device)
                self.free_pages = torch.cat((self.free_pages, new_ids), dim=0)
                self._unbacked_next = end

    def available_size(self) -> int:
        # Report stable logical capacity (zero /proc/meminfo polling; satisfies SGLang's
        # idle invariant checker even under transient host RAM pressure).
        rem_unbacked = max(0, (1 + self._total_pages) - self._unbacked_next)
        return (len(self.free_pages) + self.num_staged_pages + rem_unbacked) * self.page_size

    def alloc(self, need_size: int):
        num_pages = int(need_size) // self.page_size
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


def _detect_uniform_rows_per_req(row_req_pool_indices: torch.Tensor, forward_batch: Any) -> int:
    """Return uniform consecutive rows per request (`1` for decode, `K` for verify)."""
    batch = int(row_req_pool_indices.shape[0])
    if batch <= 1:
        return 1
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is not None and fm.is_decode():
        return 1
    spec_info = getattr(forward_batch, "spec_info", None)
    draft_num = getattr(spec_info, "draft_token_num", None) if spec_info is not None else None
    if draft_num is not None and int(draft_num) > 0:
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

    def _try_fused_kv_attention(self, *args: Any, **kwargs: Any):
        return None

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
            metadata = self._resolve_metadata(forward_batch)
            if save_kv_cache:
                pos = metadata.indexer_metadata.decode_logical_positions
                row_reqs = (
                    metadata.row_req_pool_indices
                    if metadata.row_req_pool_indices is not None
                    else forward_batch.req_pool_indices
                )
                q_pool.store_tokens_uva(
                    layer.layer_id,
                    forward_batch.out_cache_loc,
                    k,
                    v,
                    req_pool_indices=row_reqs,
                    positions=pos,
                )
            q_valid = q[:num_valid_rows]
            output = self._forward_paged_attention(q_valid, layer, forward_batch, topk_indices)
            return self._pad_extend_output(output, num_output_rows)

        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
        prefix_lens = [s - e for s, e in zip(sequence_lens, extend_lens)]

        # Defense-in-depth: clear CLOCK state on fresh request prefill (prefix_len == 0)
        if self._first_qsa_layer_id is None or layer.layer_id == self._first_qsa_layer_id:
            fresh_reqs = [
                int(forward_batch.req_pool_indices[i].item())
                for i, plen in enumerate(prefix_lens)
                if plen == 0
            ]
            if fresh_reqs:
                q_pool.reset_request_rows(fresh_reqs)

        if save_kv_cache:
            q_pool.store_tokens_uva(layer.layer_id, forward_batch.out_cache_loc, k, v)

        q = q[:num_valid_rows]
        topk_indices = topk_indices.to(torch.int32).contiguous()
        cu_seqlens_q = F.pad(
            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
            (1, 0),
        ).contiguous()

        if not any(prefix_lens):
            output = sparse_gqa_fwd_interface_triton(
                q.contiguous(),
                k[:num_valid_rows].reshape(-1, layer.tp_k_head_num, layer.head_dim).contiguous(),
                v[:num_valid_rows].reshape(-1, layer.tp_v_head_num, layer.head_dim).contiguous(),
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        # Chunked prefill (prefix_len > 0): reconstruct ONLY referenced prefix pools via UVA
        sequence_lens_tensor = torch.tensor(sequence_lens, dtype=torch.int32, device=q.device)
        cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
        metadata = self._resolve_metadata(forward_batch)
        packed_k, packed_v = q_pool.reconstruct_prefill_layer(
            layer_id=layer.layer_id,
            k_chunk=k[:num_valid_rows],
            v_chunk=v[:num_valid_rows],
            topk_indices=topk_indices,
            token_to_batch_idx=metadata.indexer_metadata.token_to_batch_idx,
            req_to_token=self.req_to_token_pool.req_to_token,
            req_indices=forward_batch.req_pool_indices[: len(sequence_lens)],
            extend_lens=extend_lens,
            sequence_lens=sequence_lens,
            cu_seqlens_k=cu_seqlens_k,
            output_dtype=q.dtype,
        )
        output = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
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
        metadata = self._resolve_metadata(forward_batch)
        q_pool = self._qsa_full_pool
        if not metadata.is_cuda_graph and q_pool._prefill_k is not None:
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
