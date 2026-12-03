"""OasisKV paged KV pool + allocator for SGLang (extends the HiSparse design, PR #20343).

Targets upstream SGLang commit a3f0bff5babfe18d3862e134449cd8fd11fcb84a.

Head-Wise Logical-to-Logical Indirection over a capped shared block table
-------------------------------------------------------------------------
* Every admitted request row ``r`` owns exactly ``W = cfg.resident_blocks`` physical GPU
  pages, ``block_table[r, 0:W]``. The page list is SHARED by all KV heads, so a stock
  paged-decode kernel (FlashInfer HND) reads it unmodified.
* Per-head divergence lives only in the GPU-resident tables
  ``gpu_to_cpu[l, r*H + h, slot]`` / ``cpu_to_gpu[l, r*H + h, blk]``: head ``h``'s slice of
  physical page ``block_table[r, slot]`` holds logical host block ``gpu_to_cpu[l, r*H+h, slot]``.
  Attention is a set operation over keys (RoPE is applied before caching), so per-head
  contents may differ while the page list stays shared.
* The full logical sequence lives in pinned host RAM (``host_k[l, r, h, blk]``), optionally
  INT8 + FP32 per-token scales so PCIe moves ~half the bytes.
* Prefill writes into transient *staging* pages (one physical page per logical page, like
  HiSparse's full device pool during prefill). At admission the coordinator copies the
  prompt to host, seeds the W-slot working set, keeps the first W staging pages as the
  request's capped buffer, and frees the surplus.

Slot semantics (sink / sparse / local ring / tail) intentionally mirror
``oasiskv.pool.TieredKVPool`` so the selector and the parity tests carry over.

Physical page 0 is a padding sink (never owned by a request), and row ``R = cfg.batch_size``
is a dummy padding row: CUDA-graph padding entries point at it, so captured writes never
touch live requests.
"""

from __future__ import annotations

from collections import deque
import ctypes
import json
import math
import os
import time
from typing import Any, Sequence
import warnings

import torch

from oasiskv.config import OasisConfig
from oasiskv.prefix_cache import OasisKVSnapshot, build_config_sig
from oasiskv.pool import _dequantize_int8_per_token, _quantize_index_int8, _quantize_int8_per_token
from oasiskv.wht_int4_kv import (
    dequantize_wht_int4_per_token,
    get_wht_kv_cuda_lib,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
)
from oasiskv.sphere_index_cuda import (
    _use_cuda_kernel as _use_sphere_cuda,
    get_sphere_extension,
    make_randomized_wht_signs,
    sphere_score_blocks_batched,
    sphere_seal_blocks,
    sphere_seal_single_blocks,
)

try:  # pragma: no cover - inherit real SGLang bases when installed
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator as _AllocatorBase
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator as _SglangPagedAllocator
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator as _SWAAllocatorBase
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator as _SglangTokenAllocator
    from sglang.srt.mem_cache.memory_pool import KVCache as _KVCacheBase
    _HAS_SGLANG_SWA_ALLOC = True
except ImportError:
    _AllocatorBase = object  # type: ignore[misc,assignment]
    _SWAAllocatorBase = object  # type: ignore[misc,assignment]
    _SglangPagedAllocator = None  # type: ignore[misc,assignment]
    _SglangTokenAllocator = None  # type: ignore[misc,assignment]
    _KVCacheBase = object  # type: ignore[misc,assignment]
    _HAS_SGLANG_SWA_ALLOC = False

PAD_PAGE = 0


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _compute_slab_layout(
    num_kv_heads: int,
    chunk_blocks: int,
    block_size: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    pcie_quant: str,
) -> tuple[torch.dtype, int, int, int, int, int, int]:
    """Return `(host_dtype, k_bytes, scale_bytes, off_v, off_ks, off_vs, slab_bytes)`."""
    if pcie_quant == "wht_int4":
        host_dtype = torch.uint8
        host_dim = int(head_dim) // 2
    elif pcie_quant == "int8":
        host_dtype = torch.int8
        host_dim = int(head_dim)
    else:
        host_dtype = kv_dtype
        host_dim = int(head_dim)
    elem_bytes = torch.empty((), dtype=host_dtype).element_size()
    k_bytes = int(num_kv_heads) * int(chunk_blocks) * int(block_size) * host_dim * elem_bytes
    off_v = _align256(k_bytes)
    if pcie_quant in ("int8", "wht_int4"):
        scale_bytes = int(num_kv_heads) * int(chunk_blocks) * int(block_size) * 4
        off_ks = _align256(off_v + k_bytes)
        off_vs = _align256(off_ks + scale_bytes)
        slab_bytes = _align256(off_vs + scale_bytes)
    else:
        scale_bytes = 0
        off_ks = 0
        off_vs = 0
        slab_bytes = _align256(off_v + k_bytes)
    return host_dtype, k_bytes, scale_bytes, off_v, off_ks, off_vs, slab_bytes


class _HostSlab:
    """One packed contiguous host slab holding `(H, C_blk, B, D)` K/V (+ optional INT8 scales)."""

    __slots__ = ("raw", "dev_ptr", "k", "v", "ks", "vs")

    def __init__(
        self,
        raw: torch.Tensor,
        dev_ptr: int,
        k: torch.Tensor,
        v: torch.Tensor,
        ks: torch.Tensor | None,
        vs: torch.Tensor | None,
    ) -> None:
        self.raw = raw
        self.dev_ptr = dev_ptr
        self.k = k
        self.v = v
        self.ks = ks
        self.vs = vs


def _pow2_ceil(n: int) -> int:
    if n <= 1:
        return max(1, n)
    return 1 << (n - 1).bit_length()


def _read_cgroup_mem_available_bytes() -> int | None:
    """Read Linux cgroup v2 remaining memory (`memory.max - memory.current`), or None if unbounded/unavailable."""
    try:
        with open("/sys/fs/cgroup/memory.max", "r", encoding="ascii") as f:
            raw_max = f.read().strip()
        if not raw_max or raw_max == "max":
            return None
        limit = int(raw_max)
        with open("/sys/fs/cgroup/memory.current", "r", encoding="ascii") as f:
            cur = int(f.read().strip())
        return max(0, limit - cur)
    except (OSError, ValueError):
        return None


def _read_host_mem_available_bytes() -> int | None:
    """Read minimum of `/proc/meminfo` `MemAvailable` and cgroup v2 headroom in bytes."""
    meminfo_avail: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        meminfo_avail = int(parts[1]) * 1024
                        break
    except OSError:
        pass
    cg_avail = _read_cgroup_mem_available_bytes()
    if meminfo_avail is None:
        return cg_avail
    if cg_avail is None:
        return meminfo_avail
    return min(meminfo_avail, cg_avail)


def _fit_pow2_superblock_slabs(requested: int, slab_bytes: int) -> int:
    """Fit `slabs_per_superblock` inside a power-of-two PyTorch caching host allocator bucket.

    PyTorch's `CachingHostAllocator` rounds `torch.empty(..., pin_memory=True)` sizes up to the
    next power of two. An INT8 KV slab (e.g. 2.03125 MiB = 2 MiB K/V + 32 KiB scales) multiplied
    by 32 equals 65.0 MiB, which PyTorch rounds up to 128 MiB (1.97x bloat). Packing 31 slabs
    (62.97 MiB <= 64 MiB) eliminates that ~2x pinned-RAM waste.
    """
    if requested <= 1 or slab_bytes <= 0:
        return max(1, requested)
    raw = requested * slab_bytes
    if (raw & (raw - 1)) == 0:
        return requested
    prev_pow2 = 1 << (raw.bit_length() - 1)
    fitted = prev_pow2 // slab_bytes
    if fitted >= max(1, requested // 2):
        return fitted
    return requested


def _host_os_reserve_bytes() -> int:
    """Minimum unpinned host RAM reserved for OS/kernel/sshd before refusing `cudaHostAlloc`."""
    reserve = 6 * (1024 ** 3)  # 6 GiB floor on server hosts
    try:
        phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if phys > 0:
            reserve = min(reserve, int(0.15 * phys))
    except (AttributeError, ValueError, OSError):
        pass
    return reserve


class PinnedSlabAllocator:
    """Pre-sliced super-block pinned host slab pool (zero `cudaHostAlloc` on decode hot path).

    Each slab is one contiguous `uint8` buffer packing K, V, and optional FP32 K_scale/V_scale at
    256-byte-aligned offsets `(0, off_v, off_ks, off_vs)` so a single 64-bit UVA device pointer
    addresses all arrays inside CUDA kernels.
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        chunk_blocks: int,
        block_size: int,
        head_dim: int,
        kv_dtype: torch.dtype,
        pcie_quant: str,
        pin_memory: bool,
        dev_ptr_fn=None,
        max_slabs: int | None = None,
        slabs_per_superblock: int = 32,
    ) -> None:
        if chunk_blocks <= 0 or (chunk_blocks & (chunk_blocks - 1)) != 0:
            raise ValueError(f"chunk_blocks must be a positive power of 2, got {chunk_blocks}")
        if max_slabs is not None and max_slabs < 0:
            raise ValueError(f"max_slabs must be non-negative, got {max_slabs}")
        if slabs_per_superblock <= 0:
            raise ValueError(f"slabs_per_superblock must be positive, got {slabs_per_superblock}")

        self.num_kv_heads = int(num_kv_heads)
        self.chunk_blocks = int(chunk_blocks)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.kv_dtype = kv_dtype
        self.pcie_quant = pcie_quant
        self.pin_memory = bool(pin_memory)
        self._dev_ptr_fn = dev_ptr_fn
        self.max_slabs = None if max_slabs is None else int(max_slabs)

        (
            self.host_dtype,
            self.k_bytes,
            self.scale_bytes,
            self.off_v,
            self.off_ks,
            self.off_vs,
            self.slab_bytes,
        ) = _compute_slab_layout(num_kv_heads, chunk_blocks, block_size, head_dim, kv_dtype, pcie_quant)
        self.off_k = 0
        self.slabs_per_superblock = (
            _fit_pow2_superblock_slabs(int(slabs_per_superblock), self.slab_bytes)
            if self.pin_memory
            else int(slabs_per_superblock)
        )
        self._mem_cache_ts: float = 0.0
        self._mem_cache_avail: int | None = None

        self._superblocks: list[torch.Tensor] = []
        self._free_stack: list[_HostSlab] = []
        self.provisioned_slabs: int = 0
        self.allocated_slabs: int = 0

    def _wrap_raw(self, raw: torch.Tensor, dev_ptr: int) -> _HostSlab:
        H, C_blk, B, D = self.num_kv_heads, self.chunk_blocks, self.block_size, self.head_dim
        host_dim = D // 2 if self.pcie_quant == "wht_int4" else D
        k = raw[0 : self.k_bytes].view(self.host_dtype).view(H, C_blk, B, host_dim)
        v = raw[self.off_v : self.off_v + self.k_bytes].view(self.host_dtype).view(H, C_blk, B, host_dim)
        if self.pcie_quant in ("int8", "wht_int4"):
            ks = raw[self.off_ks : self.off_ks + self.scale_bytes].view(torch.float32).view(H, C_blk, B, 1)
            vs = raw[self.off_vs : self.off_vs + self.scale_bytes].view(torch.float32).view(H, C_blk, B, 1)
        else:
            ks = None
            vs = None
        return _HostSlab(raw=raw, dev_ptr=dev_ptr, k=k, v=v, ks=ks, vs=vs)

    def alloc_dummy_slab(self) -> _HostSlab:
        """Allocate ONE zeroed pinned guard slab outside `max_slabs`/`allocated_slabs` accounting."""
        raw = torch.zeros((self.slab_bytes,), dtype=torch.uint8, pin_memory=self.pin_memory)
        dev_ptr = int(self._dev_ptr_fn(raw)) if self._dev_ptr_fn is not None else 0
        return self._wrap_raw(raw, dev_ptr)

    def _grow(self, min_needed: int = 1) -> None:
        if min_needed <= 0:
            return
        n = max(int(min_needed), self.slabs_per_superblock)
        if self.max_slabs is not None:
            rem = self.max_slabs - self.provisioned_slabs
            if rem < min_needed:
                raise MemoryError(
                    f"OasisKV host slab capacity exhausted: need {min_needed} more slabs, "
                    f"provisioned={self.provisioned_slabs}, allocated={self.allocated_slabs}, "
                    f"max_slabs={self.max_slabs}"
                )
            n = min(n, rem)
        if self.pin_memory:
            avail = _read_host_mem_available_bytes()
            self._mem_cache_avail = avail
            self._mem_cache_ts = time.monotonic()
            if avail is not None:
                reserve = _host_os_reserve_bytes()
                usable = avail - reserve
                # Account for PyTorch CachingHostAllocator power-of-two rounding on pinned allocations.
                min_pinned = _pow2_ceil(int(min_needed) * self.slab_bytes)
                if usable < min_pinned:
                    raise MemoryError(
                        f"OasisKV refusing pinned cudaHostAlloc to protect host OS: "
                        f"need {min_pinned / (1024**3):.2f} GiB (pow2-rounded), "
                        f"MemAvailable={avail / (1024**3):.2f} GiB, "
                        f"reserve={reserve / (1024**3):.2f} GiB"
                    )
                while n > min_needed and _pow2_ceil(n * self.slab_bytes) > usable:
                    n = max(int(min_needed), (1 << (_pow2_ceil(n * self.slab_bytes).bit_length() - 2)) // self.slab_bytes)
        sb = torch.empty((n, self.slab_bytes), dtype=torch.uint8, pin_memory=self.pin_memory)
        base_ptr = int(self._dev_ptr_fn(sb)) if self._dev_ptr_fn is not None else 0
        self._superblocks.append(sb)
        for i in range(n - 1, -1, -1):
            dev_ptr = (base_ptr + i * self.slab_bytes) if base_ptr else 0
            self._free_stack.append(self._wrap_raw(sb[i], dev_ptr))
        self.provisioned_slabs += n

    def alloc(self, count: int = 1) -> list[_HostSlab]:
        if count <= 0:
            return []
        if len(self._free_stack) < count:
            self._grow(count - len(self._free_stack))
        out = [self._free_stack.pop() for _ in range(count)]
        self.allocated_slabs += count
        return out

    def free(self, slabs: Sequence[_HostSlab]) -> None:
        n = len(slabs)
        if n == 0:
            return
        self._free_stack.extend(slabs)
        self.allocated_slabs -= n
        assert self.allocated_slabs >= 0, "PinnedSlabAllocator double free"

    def available_slabs(self) -> int | None:
        cap_rem: int | None = None
        if self.max_slabs is not None:
            cap_rem = max(0, self.max_slabs - self.allocated_slabs)
        if not self.pin_memory:
            return cap_rem
        now = time.monotonic()
        if (now - self._mem_cache_ts) > 0.1 or self._mem_cache_avail is None:
            self._mem_cache_avail = _read_host_mem_available_bytes()
            self._mem_cache_ts = now
        avail = self._mem_cache_avail
        if avail is None:
            return cap_rem
        usable = max(0, avail - _host_os_reserve_bytes())
        # Slabs already sitting in _free_stack require 0 new cudaHostAlloc bytes.
        sb_bytes = _pow2_ceil(self.slabs_per_superblock * self.slab_bytes)
        new_sb = usable // sb_bytes
        rem_bytes = usable - new_sb * sb_bytes
        live_rem = len(self._free_stack) + new_sb * self.slabs_per_superblock + (rem_bytes // self.slab_bytes)
        if cap_rem is None:
            return int(live_rem)
        return min(cap_rem, int(live_rem))

    @property
    def num_superblocks(self) -> int:
        return len(self._superblocks)

    @property
    def bytes_provisioned(self) -> int:
        return self.provisioned_slabs * self.slab_bytes

    @property
    def bytes_allocated(self) -> int:
        return self.allocated_slabs * self.slab_bytes


class _CudaArrayAlias:
    """`__cuda_array_interface__` shim exposing pinned host memory as a CUDA tensor (UVA)."""

    def __init__(self, dev_ptr: int, t: torch.Tensor) -> None:
        typestr = {
            torch.float16: "<f2",
            torch.int16: "<i2",  # bfloat16 is aliased through an int16 view
            torch.float32: "<f4",
            torch.int8: "|i1",
            torch.uint8: "|u1",
        }[t.dtype]
        self.__cuda_array_interface__ = {
            "shape": tuple(t.shape),
            "typestr": typestr,
            "data": (dev_ptr, False),
            "strides": tuple(s * t.element_size() for s in t.stride()),
            "version": 3,
        }


def _device_alias_of_host(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Zero-copy device view of a pinned host tensor (identity on CPU).

    On CUDA the returned tensor aliases pinned host RAM through its UVA device pointer, so
    ordinary PyTorch indexing on it is a zero-sync, CUDA-Graph-capturable PCIe gather/scatter.
    GPU-UNVALIDATED in this lane (no local GPU): verify on L4 before relying on it.
    """
    if device.type != "cuda":
        return t
    from oasiskv.uva_gather import get_uva_extension

    dev_ptr = get_uva_extension().host_to_device_ptr(t)
    if t.dtype == torch.bfloat16:
        alias = torch.as_tensor(_CudaArrayAlias(dev_ptr, t.view(torch.int16)), device=device)
        return alias.view(torch.bfloat16)
    return torch.as_tensor(_CudaArrayAlias(dev_ptr, t), device=device)


def oasiskv_spec_reserved_bytes(
    *,
    req_rows: int,
    context_len: int,
    extra_context_len: int,
    page_size: int,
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
) -> tuple[int, int, int]:
    """Compute `(total_reserved_bytes, draft_logical_tokens, verify_scratch_bytes)` for OasisKV + spec decode.

    Single source of truth shared between SGLang's upfront KV budget reservation and draft pool
    virtual-space verification:
    - `draft_logical_tokens` matches `OasisMHATokenToKVPool.logical_size` (`req_rows * aligned_ctx`)
      so a direct-indexed draft pool spans the entire target logical ID space (`+ page_size` padding).
    - `verify_scratch_bytes` covers the coordinator's `spec_k`, `spec_v`, and `spec_q` GPU scratch
      tensors (`L_target * (req_rows + 1) * T * (2 * H_kv + H_q) * D * elem_bytes`).
    """
    page = max(int(page_size), 1)
    max_seq = ((int(context_len) + int(extra_context_len) + page - 1) // page) * page
    draft_logical_tokens = int(req_rows) * max_seq
    d_dtype = kv_dtype if draft_kv_dtype is None else draft_kv_dtype
    draft_elem_bytes = torch.empty((), dtype=d_dtype).element_size()
    target_elem_bytes = torch.empty((), dtype=kv_dtype).element_size()
    # SGLang MHATokenToKVPool allocates `size + page_size` slots (page 0 is reserved padding).
    draft_pool_bytes = (
        (draft_logical_tokens + page)
        * max(0, int(draft_num_layers))
        * 2
        * int(draft_num_kv_heads)
        * int(draft_head_dim)
        * draft_elem_bytes
    )
    t_slots = max(1, int(max_draft_tokens))
    verify_scratch_bytes = (
        max(0, int(target_num_layers))
        * (int(req_rows) + 1)
        * t_slots
        * (2 * int(target_num_kv_heads) + int(target_num_q_heads))
        * int(target_head_dim)
        * target_elem_bytes
    )
    return draft_pool_bytes + verify_scratch_bytes, draft_logical_tokens, verify_scratch_bytes


def min_local_blocks_for_rel_extent(rel_extent: int, block_size: int) -> int:
    """Minimum local_blocks so every token with `dist < rel_extent` stays in the local ring.

    At a block boundary (`q_pos % B == 0`), the open block holds only 1 token and `L - 1` prior
    full blocks hold `(L - 1) * B` tokens, so the newest evicted block has minimum distance
    `(L - 1) * B + 1`. Requiring `(L - 1) * B + 1 >= rel_extent` gives
    `L >= ceil((rel_extent - 1) / B) + 1`.
    """
    if rel_extent <= 0:
        return 0
    return math.ceil((int(rel_extent) - 1) / int(block_size)) + 1


def build_oasiskv_pool(
    *,
    max_total_num_tokens: int,
    page_size: int,
    kv_dtype: torch.dtype,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    start_layer: int,
    max_context_len: int,
    num_rows: int,
    device: torch.device | str,
    config_json: str | None,
    rel_extent: int = 0,
    layer_kv_source: Sequence[int] | None = None,
) -> "OasisMHATokenToKVPool":
    """SGLang glue: `--oasiskv-config` JSON + model geometry -> pool.

    `max_total_num_tokens` sizes the shared physical page pool (staging + W pages per request);
    the logical (host-backed) space is `num_rows * max_context_len` tokens.
    """
    extra = json.loads(config_json) if config_json else {}
    allowed = {
        "resident_tokens",
        "sink_blocks",
        "local_blocks",
        "rel_extent",
        "transfer_cap_c",
        "pcie_quant",
        "index_quant",
        "sphere_beta",
        "sphere_rope_dim",
        "gqa_reduce",
        "quest_alpha",
        "max_draft_tokens",
        "lazy_cpu_alloc",
        "cpu_chunk_blocks",
        "lazy_host_slabs",
        "host_chunk_blocks",
        "host_ram_gb",
        "max_host_slabs",
        "streaming_prefill",
        "prefill_tile_tokens",
        "successor_cofetch",
        # Prefix / NVMe Tier-3 cache keys (consumed by OasisKVCoordinator)
        "cache_mode",
        "prefix_cache_dir",
        "prefix_cache_ram_gb",
        "prefix_cache_nvme_gb",
        "prefix_cache_min_blocks",
        "prefix_cache_verify_crc",
        "prefix_cache_fsync",
        "prefix_cache_model_id",
        # Optional SphereIndex block-sparse prefill keys (consumed by OasisKVAttnBackend)
        "sparse_prefill",
        "sparse_prefill_q_block_size",
        "sparse_prefill_sink_tokens",
        "sparse_prefill_local_window",
        "sparse_prefill_topk_tokens",
        "sparse_prefill_union_topk_tokens",
        "sparse_prefill_dense_first_n_layers",
        "sparse_prefill_min_context_for_sparse",
        "sparse_prefill_use_dp4a",
        "sparse_prefill_gqa_reduce",
    }
    unknown = set(extra) - allowed
    if unknown:
        raise ValueError(f"unknown --oasiskv-config keys: {sorted(unknown)}")
    extra.pop("max_draft_tokens", None)  # consumed by the coordinator
    for _pc_key in (
        "cache_mode",
        "prefix_cache_dir",
        "prefix_cache_ram_gb",
        "prefix_cache_nvme_gb",
        "prefix_cache_min_blocks",
        "prefix_cache_verify_crc",
        "prefix_cache_fsync",
        "prefix_cache_model_id",
    ):
        extra.pop(_pc_key, None)
    _sp_enabled = bool(extra.pop("sparse_prefill", False))
    _sp_kwargs: dict[str, Any] = {}
    for _sp_field in (
        "q_block_size",
        "sink_tokens",
        "local_window",
        "topk_tokens",
        "union_topk_tokens",
        "dense_first_n_layers",
        "min_context_for_sparse",
        "use_dp4a",
        "gqa_reduce",
    ):
        _k = f"sparse_prefill_{_sp_field}"
        if _k in extra:
            _sp_kwargs[_sp_field] = extra.pop(_k)
    sparse_prefill_cfg = None
    if _sp_enabled:
        from oasiskv.sparse_prefill import SparsePrefillConfig
        sparse_prefill_cfg = SparsePrefillConfig(enabled=True, **_sp_kwargs)
    lazy_host_slabs = extra.pop("lazy_host_slabs", None)
    host_chunk_blocks = extra.pop("host_chunk_blocks", None)
    host_ram_gb = extra.pop("host_ram_gb", None)
    max_host_slabs = extra.pop("max_host_slabs", None)
    # Default safe pinned-RAM ceiling on CUDA serving when lazy_host_slabs is active and no explicit
    # cap was configured, sized from post-model-load MemAvailable (leaving >=35% / >=16 GiB unpinned)
    # so unbounded cudaHostAlloc can never starve the host OS kernel.
    _dev_obj = torch.device(device)
    _lazy_eff = bool(extra.get("lazy_cpu_alloc", False) if lazy_host_slabs is None else lazy_host_slabs)
    if _dev_obj.type == "cuda" and _lazy_eff and host_ram_gb is None and max_host_slabs is None:
        _avail_bytes = _read_host_mem_available_bytes()
        if _avail_bytes is not None and _avail_bytes > 0:
            _avail_gb = _avail_bytes / (1024 ** 3)
            host_ram_gb = max(1.0, round(min(0.65 * _avail_gb, max(0.5 * _avail_gb, _avail_gb - 16.0)), 2))
        else:
            try:
                _phys_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                if _phys_bytes > 0:
                    host_ram_gb = max(1.0, round(0.40 * (_phys_bytes / (1024 ** 3)), 2))
            except (AttributeError, ValueError, OSError):
                pass
    eff_rel_extent = max(int(rel_extent or 0), int(extra.pop("rel_extent", 0) or 0))
    if eff_rel_extent > 0:
        min_local = min_local_blocks_for_rel_extent(eff_rel_extent, page_size)
        eff_local = max(int(extra.get("local_blocks", 8)), min_local)
        extra["local_blocks"] = eff_local
        eff_sink = int(extra.get("sink_blocks", 4))
        if "resident_tokens" not in extra:
            default_res_blocks = 2048 // page_size
            if default_res_blocks <= eff_sink + eff_local:
                extra["resident_tokens"] = (eff_sink + eff_local + max(16, eff_local)) * page_size
        else:
            req_res_tokens = int(extra["resident_tokens"])
            if req_res_tokens // page_size <= eff_sink + eff_local:
                raise ValueError(
                    f"rel_extent={eff_rel_extent} requires local_blocks >= {min_local}; "
                    f"resident_tokens={req_res_tokens} (blocks={req_res_tokens // page_size}) "
                    f"must exceed sink_blocks ({eff_sink}) + local_blocks ({eff_local})."
                )
    max_seq = -(-max_context_len // page_size) * page_size
    cfg = OasisConfig(
        num_layers=num_layers, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=page_size, max_seq_len=max_seq, kv_dtype=kv_dtype, batch_size=num_rows, **extra,
    )
    num_pages = max_total_num_tokens // page_size
    pool = OasisMHATokenToKVPool(
        cfg,
        num_pages=num_pages,
        device=device,
        start_layer=start_layer,
        lazy_host_slabs=lazy_host_slabs,
        host_chunk_blocks=host_chunk_blocks,
        host_ram_gb=host_ram_gb,
        max_host_slabs=max_host_slabs,
        rel_extent=eff_rel_extent,
        layer_kv_source=layer_kv_source,
    )
    pool.sparse_prefill_cfg = sparse_prefill_cfg
    return pool


class OasisMHATokenToKVPool(_KVCacheBase):
    """Paged GPU working set (capped at W pages/request) + pinned host tier + head-wise tables.

    GPU KV layout is page-major HND: ``k_buffer[l]`` is ``(num_pages + 1, H_kv, B, D)``.
    ``cfg.batch_size`` is the number of request rows (SGLang ``req_to_token_pool`` size).
    """

    def __init__(
        self,
        cfg: OasisConfig,
        num_pages: int,
        device: torch.device | str = "cpu",
        start_layer: int = 0,
        *,
        lazy_host_slabs: bool | None = None,
        host_chunk_blocks: int | None = None,
        host_ram_gb: float | None = None,
        max_host_slabs: int | None = None,
        slabs_per_superblock: int = 32,
        rel_extent: int = 0,
        layer_kv_source: Sequence[int] | None = None,
    ) -> None:
        if rel_extent < 0:
            raise ValueError(f"rel_extent must be non-negative, got {rel_extent}")
        if rel_extent > 0:
            min_local = min_local_blocks_for_rel_extent(rel_extent, cfg.block_size)
            if cfg.local_blocks < min_local:
                raise ValueError(
                    f"rel_extent={rel_extent} requires local_blocks >= {min_local} "
                    f"(ceil(({rel_extent} - 1) / {cfg.block_size}) + 1), got {cfg.local_blocks}"
                )
        if num_pages < cfg.resident_blocks:
            raise ValueError(f"num_pages ({num_pages}) must hold at least one request (W={cfg.resident_blocks})")
        if cfg.streaming_prefill and num_pages < cfg.batch_size * cfg.resident_blocks:
            warnings.warn(
                f"OasisMHATokenToKVPool(streaming_prefill=True): num_pages ({num_pages}) < "
                f"batch_size ({cfg.batch_size}) * resident_blocks ({cfg.resident_blocks}) = "
                f"{cfg.batch_size * cfg.resident_blocks}; concurrent requests will be capped at "
                f"{num_pages // cfg.resident_blocks}.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.cfg = cfg
        self.device = torch.device(device)
        self.start_layer = start_layer
        self.end_layer = start_layer + cfg.num_layers
        self.layer_num = cfg.num_layers
        self.page_size = cfg.block_size
        self.head_num = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.dtype = cfg.kv_dtype
        self.store_dtype = cfg.kv_dtype
        self.num_pages = num_pages
        self.size = num_pages * cfg.block_size
        self.dummy_row = cfg.batch_size
        self.num_rows = cfg.batch_size + 1  # + dummy padding row
        self.is_oasiskv = True
        self.requires_physical_write_loc = False
        self.logical_size = cfg.batch_size * cfg.max_seq_len
        # SGLang KVCache base-class surface attributes
        self.rel_extent: int = int(rel_extent)
        self.layer_shard_enabled = False
        self.post_capture_active = False
        self.rows_are_dcp_collapsed = False
        self.hicache_write_back_staging = None
        self.cpu_copy_carries_mamba = False
        self.follows_target_swa_ids = False
        self.layer_transfer_counter = None
        self.cpu_offloading_chunk_size = 8192

        L, H, B, D = cfg.num_layers, cfg.num_kv_heads, cfg.block_size, cfg.head_dim
        M, W, R1 = cfg.max_blocks, cfg.resident_blocks, self.num_rows
        dev = self.device
        pin = dev.type == "cuda"

        # Shared-KV tail layer aliasing (e.g. Gemma 4 E2B/E4B, Gemma 3n): shared layers get private
        # GPU hot slabs + selection tables so each layer attends with its own query, while aliasing
        # the owner's host cold slabs and block index (zero extra host RAM or index VRAM).
        if layer_kv_source is None:
            norm_src = list(range(L))
        else:
            if len(layer_kv_source) != L:
                raise ValueError(
                    f"layer_kv_source length ({len(layer_kv_source)}) != num_layers ({L})"
                )
            norm_src = []
            for l_idx, raw_s in enumerate(layer_kv_source):
                s = l_idx if int(raw_s) < 0 else int(raw_s)
                if s < 0 or s > l_idx:
                    raise ValueError(
                        f"layer_kv_source[{l_idx}]={raw_s} must reference an earlier layer in [0, {l_idx}]"
                    )
                if s != l_idx and norm_src[s] != s:
                    raise ValueError(
                        f"layer_kv_source[{l_idx}]={s} cannot chain through shared layer {s} "
                        f"(owner is {norm_src[s]})"
                    )
                norm_src.append(s)
        self.layer_kv_source: tuple[int, ...] = tuple(norm_src)
        self.is_shared_layer: tuple[bool, ...] = tuple(self.layer_kv_source[l] != l for l in range(L))
        self.has_shared_kv: bool = any(self.is_shared_layer)
        self.owner_layers: tuple[int, ...] = tuple(l for l in range(L) if not self.is_shared_layer[l])
        self.owner_layer_num: int = len(self.owner_layers)
        if self.owner_layer_num == 0:
            raise ValueError("layer_kv_source must have at least one owner layer")
        self._owner_to_compact: dict[int, int] = {l: idx for idx, l in enumerate(self.owner_layers)}
        self._layer_to_compact: tuple[int, ...] = tuple(
            self._owner_to_compact[self.layer_kv_source[l]] for l in range(L)
        )
        self.shared_dependents: tuple[tuple[int, ...], ...] = tuple(
            tuple(d for d in range(L) if d != l and self.layer_kv_source[d] == l) for l in range(L)
        )
        L_own = self.owner_layer_num

        self.lazy_host_slabs = bool(cfg.lazy_cpu_alloc if lazy_host_slabs is None else lazy_host_slabs)
        self.host_chunk_blocks = int(cfg.cpu_chunk_blocks if host_chunk_blocks is None else host_chunk_blocks)
        self.host_ram_gb = host_ram_gb

        # Shared physical GPU pages (page 0 = padding sink).
        self.k_buffer = [torch.zeros((num_pages + 1, H, B, D), dtype=cfg.kv_dtype, device=dev) for _ in range(L)]
        self.v_buffer = [torch.zeros((num_pages + 1, H, B, D), dtype=cfg.kv_dtype, device=dev) for _ in range(L)]

        # Pre-resolved UVA device pointers + fused paged-HND CUDA kernels (zero sync, graph-safe).
        self._use_fused_cuda = (
            dev.type == "cuda"
            and os.environ.get("OASISKV_SGLANG_DISABLE_FUSED_KERNELS", "0") != "1"
        )
        self._uva_ext = None
        self._host_k_dev_ptrs: list[int] = []
        self._host_v_dev_ptrs: list[int] = []
        self._host_ks_dev_ptrs: list[int] = []
        self._host_vs_dev_ptrs: list[int] = []
        self._k_buf_ptrs_dev: torch.Tensor | None = None
        self._v_buf_ptrs_dev: torch.Tensor | None = None
        self._host_k_ptrs_dev: torch.Tensor | None = None
        self._host_v_ptrs_dev: torch.Tensor | None = None
        self._host_ks_ptrs_dev: torch.Tensor | None = None
        self._host_vs_ptrs_dev: torch.Tensor | None = None

        def _ptr_tensor(ptrs: Sequence[int]) -> torch.Tensor:
            return torch.tensor(
                [ctypes.c_int64(int(p)).value for p in ptrs],
                dtype=torch.int64,
                device=dev,
            )

        if self._use_fused_cuda:
            from oasiskv.uva_gather import get_uva_extension

            self._uva_ext = get_uva_extension()
            self._k_buf_ptrs_dev = _ptr_tensor([t.data_ptr() for t in self.k_buffer])
            self._v_buf_ptrs_dev = _ptr_tensor([t.data_ptr() for t in self.v_buffer])

        # Host tier: either CUDA-graph-safe lazy packed slabs or monolithic eager pinned buffers.
        self.slab_allocator: PinnedSlabAllocator | None = None
        self._dummy_slab: _HostSlab | None = None
        self._dummy_slab_ptr: int = 0
        self._dummy_slab_ptr_i64: int = 0
        self.host_chunk_ptrs: torch.Tensor | None = None
        self.num_chunks: int = 0
        self.chunk_blk_shift: int = 0
        self._row_chunk_slabs: list[list[list[_HostSlab] | None]] = []
        self._slab_recycle_queue: list[tuple[Any, list[_HostSlab]]] = []
        self._chunk_ptr_ring: list[torch.Tensor] = []
        self._chunk_ptr_ring_np: list[Any] = []
        self._chunk_ptr_dev_ring: list[torch.Tensor] = []
        self._chunk_ptr_events: list[Any] = []
        self._chunk_ptr_event_recorded: list[bool] = [False] * 4
        self._chunk_ptr_ring_idx: int = 0
        self._extend_reserved_slabs: int = 0
        self._admitting_reserved_slabs: int = 0
        self._decode_reserved_slabs: int = 0
        self._decode_consume_cb = None

        if self.lazy_host_slabs:
            if dev.type == "cuda" and self._uva_ext is None:
                raise RuntimeError(
                    "OasisMHATokenToKVPool(lazy_host_slabs=True) on CUDA requires fused UVA kernels "
                    "(unset OASISKV_SGLANG_DISABLE_FUSED_KERNELS)"
                )
            c_blk = self.host_chunk_blocks
            if c_blk <= 0 or (c_blk & (c_blk - 1)) != 0:
                raise ValueError(f"host_chunk_blocks must be a positive power of 2 in lazy mode, got {c_blk}")
            self.chunk_blk_shift = c_blk.bit_length() - 1
            self.num_chunks = (M + c_blk - 1) // c_blk

            _, _, _, _, _, _, slab_bytes = _compute_slab_layout(H, c_blk, B, D, cfg.kv_dtype, cfg.pcie_quant)
            eff_max_slabs: int | None
            if max_host_slabs is not None:
                eff_max_slabs = int(max_host_slabs)
            elif host_ram_gb is not None:
                if host_ram_gb < 0:
                    raise ValueError(f"host_ram_gb must be non-negative, got {host_ram_gb}")
                eff_max_slabs = int(float(host_ram_gb) * (1024 ** 3)) // slab_bytes
            else:
                eff_max_slabs = None

            dev_ptr_fn = self._uva_ext.host_to_device_ptr if self._uva_ext is not None else None
            self.slab_allocator = PinnedSlabAllocator(
                num_kv_heads=H,
                chunk_blocks=c_blk,
                block_size=B,
                head_dim=D,
                kv_dtype=cfg.kv_dtype,
                pcie_quant=cfg.pcie_quant,
                pin_memory=pin,
                dev_ptr_fn=dev_ptr_fn,
                max_slabs=eff_max_slabs,
                slabs_per_superblock=slabs_per_superblock,
            )
            self._dummy_slab = self.slab_allocator.alloc_dummy_slab()
            self._dummy_slab_ptr = int(self._dummy_slab.dev_ptr)
            self._dummy_slab_ptr_i64 = ctypes.c_int64(self._dummy_slab_ptr).value
            self.host_chunk_ptrs = torch.full(
                (L, R1, self.num_chunks),
                self._dummy_slab_ptr_i64,
                dtype=torch.int64,
                device=dev,
            )
            self._row_chunk_slabs = [[None] * self.num_chunks for _ in range(R1)]
            ring_elems = L * self.num_chunks
            self._chunk_ptr_ring = [torch.empty((ring_elems,), dtype=torch.int64, pin_memory=pin) for _ in range(4)]
            self._chunk_ptr_ring_np = [buf.numpy() for buf in self._chunk_ptr_ring]
            # Dedicated per-slot device staging buffer prevents cross-stream races between
            # staging_stream (prefill admission) and main_stream (decode chunk crossings).
            self._chunk_ptr_dev_ring = [torch.empty((ring_elems,), dtype=torch.int64, device=dev) for _ in range(4)]
            self._chunk_ptr_events = [torch.cuda.Event() for _ in range(4)] if pin else []

            self.host_k = None
            self.host_v = None
            self.host_k_scale = None
            self.host_v_scale = None
            self._hk = None
            self._hv = None
            self._hks = None
            self._hvs = None
        else:
            # Full logical host tier per request row (eager mode).
            if cfg.pcie_quant == "wht_int4":
                host_dtype = torch.uint8
                host_dim = D // 2
            elif cfg.pcie_quant == "int8":
                host_dtype = torch.int8
                host_dim = D
            else:
                host_dtype = cfg.kv_dtype
                host_dim = D
            self.host_k = torch.zeros((L_own, R1, H, M, B, host_dim), dtype=host_dtype, pin_memory=pin)
            self.host_v = torch.zeros((L_own, R1, H, M, B, host_dim), dtype=host_dtype, pin_memory=pin)
            if cfg.pcie_quant in ("int8", "wht_int4"):
                self.host_k_scale = torch.zeros((L_own, R1, H, M, B, 1), dtype=torch.float32, pin_memory=pin)
                self.host_v_scale = torch.zeros((L_own, R1, H, M, B, 1), dtype=torch.float32, pin_memory=pin)
            else:
                self.host_k_scale = None
                self.host_v_scale = None
            self._hk = _device_alias_of_host(self.host_k, dev)
            self._hv = _device_alias_of_host(self.host_v, dev)
            self._hks = _device_alias_of_host(self.host_k_scale, dev) if self.host_k_scale is not None else None
            self._hvs = _device_alias_of_host(self.host_v_scale, dev) if self.host_v_scale is not None else None
            if self._uva_ext is not None:
                ext = self._uva_ext
                own_k_ptrs = [ext.host_to_device_ptr(self.host_k[c]) for c in range(L_own)]
                own_v_ptrs = [ext.host_to_device_ptr(self.host_v[c]) for c in range(L_own)]
                self._host_k_dev_ptrs = [own_k_ptrs[self._layer_to_compact[l]] for l in range(L)]
                self._host_v_dev_ptrs = [own_v_ptrs[self._layer_to_compact[l]] for l in range(L)]
                self._host_k_ptrs_dev = _ptr_tensor(self._host_k_dev_ptrs)
                self._host_v_ptrs_dev = _ptr_tensor(self._host_v_dev_ptrs)
                if self.host_k_scale is not None and self.host_v_scale is not None:
                    own_ks_ptrs = [ext.host_to_device_ptr(self.host_k_scale[c]) for c in range(L_own)]
                    own_vs_ptrs = [ext.host_to_device_ptr(self.host_v_scale[c]) for c in range(L_own)]
                    self._host_ks_dev_ptrs = [own_ks_ptrs[self._layer_to_compact[l]] for l in range(L)]
                    self._host_vs_dev_ptrs = [own_vs_ptrs[self._layer_to_compact[l]] for l in range(L)]
                    self._host_ks_ptrs_dev = _ptr_tensor(self._host_ks_dev_ptrs)
                    self._host_vs_ptrs_dev = _ptr_tensor(self._host_vs_dev_ptrs)

        # WHT-INT4 host KV signs and optional fused CUDA kernel library.
        if cfg.pcie_quant == "wht_int4":
            self.wht_kv_signs: torch.Tensor | None = make_wht_kv_signs(D, device=dev)
            self._wht_kv_lib = get_wht_kv_cuda_lib(dev) if dev.type == "cuda" else None
        else:
            self.wht_kv_signs = None
            self._wht_kv_lib = None

        # Page-index summaries + head-wise logical-to-logical tables (all on device, zero sync).
        # Index summaries are sized to `L_own` (shared tail layers alias their owner's index).
        if cfg.index_quant == "sphere_int4":
            self.k_min = None
            self.k_max = None
            self.k_min_scale = None
            self.k_max_scale = None
            self._tail_k_min = None
            self._tail_k_max = None
            self.sphere_packed = torch.zeros((L_own, R1, H, M, D // 2), dtype=torch.uint8, device=dev)
            self.sphere_scale = torch.zeros((L_own, R1, H, M), dtype=torch.float32, device=dev)
            self.sphere_radii = torch.zeros((L_own, R1, H, M, 2), dtype=torch.float16, device=dev)
            self.sphere_signs = make_randomized_wht_signs(D, seed=2026, device=dev)
            if _use_sphere_cuda(dev):
                get_sphere_extension(dev)
        elif cfg.index_quant == "int8":
            self.k_min = torch.zeros((L_own, R1 * H, M, D), dtype=torch.int8, device=dev)
            self.k_max = torch.zeros((L_own, R1 * H, M, D), dtype=torch.int8, device=dev)
            self.k_min_scale = torch.zeros((L_own, R1 * H, M, 1), dtype=torch.float32, device=dev)
            self.k_max_scale = torch.zeros((L_own, R1 * H, M, 1), dtype=torch.float32, device=dev)
            # Exact FP32 open-tail extrema so decode appends never compound INT8 rounding error across B tokens.
            self._tail_k_min = torch.zeros((L_own, R1 * H, D), dtype=torch.float32, device=dev)
            self._tail_k_max = torch.zeros((L_own, R1 * H, D), dtype=torch.float32, device=dev)
            self.sphere_packed = None
            self.sphere_scale = None
            self.sphere_radii = None
            self.sphere_signs = None
        else:
            self.k_min = torch.zeros((L_own, R1 * H, M, D), dtype=cfg.kv_dtype, device=dev)
            self.k_max = torch.zeros((L_own, R1 * H, M, D), dtype=cfg.kv_dtype, device=dev)
            self.k_min_scale = None
            self.k_max_scale = None
            self._tail_k_min = None
            self._tail_k_max = None
            self.sphere_packed = None
            self.sphere_scale = None
            self.sphere_radii = None
            self.sphere_signs = None
        self.gpu_to_cpu = torch.full((L, R1 * H, W), -1, dtype=torch.int64, device=dev)
        self.cpu_to_gpu = torch.full((L, R1 * H, M), -1, dtype=torch.int64, device=dev)
        self.last_selected_step = torch.zeros((L, R1 * H, W), dtype=torch.int64, device=dev)

        # Capped shared block table: W physical pages per row; 0 = padding sink.
        self.block_table = torch.zeros((R1, W), dtype=torch.int64, device=dev)
        self._block_table_host: list[list[int]] = [[PAD_PAGE] * W for _ in range(R1)]
        self._slot_valid_host: list[list[bool]] = [[False] * W for _ in range(R1)]
        self._occupied_pages_cache: list[list[int] | None] = [None] * R1
        self._occupied_pages_i32_cache: list[torch.Tensor | None] = [None] * R1
        # 4-slot ring of contiguous pinned CPU buffers + zero-copy numpy views & per-slot CUDA events.
        self._boundary_ops_ring = [torch.empty((8 * R1,), dtype=torch.int64, pin_memory=pin) for _ in range(4)]
        self._boundary_ops_ring_np = [buf.numpy() for buf in self._boundary_ops_ring]
        self._boundary_ops_events = [torch.cuda.Event() for _ in range(4)] if pin else []
        self._boundary_ops_event_recorded = [False] * 4
        self._boundary_ops_ring_idx = 0
        self._boundary_ops_dev = torch.empty((8 * R1,), dtype=torch.int64, device=dev)
        # Committed tokens per row (all layers advance in lockstep inside one forward).
        self.seq_lens: list[int] = [0] * R1
        # Streaming prefill exact-dtype resident staging trackers (sink + trailing local_blocks ring).
        self._stream_sink_seeded: list[bool] = [False] * R1
        self._stream_ring_blk: list[list[int]] = [[-1] * cfg.local_blocks for _ in range(R1)]
        self._h_arange = torch.arange(H, dtype=torch.int64, device=dev)

        # Logical token loc -> physical staging page (registered by the allocator).
        self.logical_to_phys_page: torch.Tensor | None = None
        k_bytes, v_bytes = self.get_kv_size_bytes()
        self.mem_usage = (k_bytes + v_bytes) / (1024 ** 3)
        self._layer_router = None

    # ------------------------------------------------------------------ SGLang KVCache surface
    @property
    def backing_owner(self):
        return self

    @property
    def layer_router(self):
        if self._layer_router is None:
            try:
                from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
                from sglang.srt.mem_cache.kv.router import PlainPoolRouter

                self._layer_router = PlainPoolRouter(self, IdSpaceKind.FULL)
            except ImportError:
                class _StubRouter:
                    def __init__(self, pool):
                        self._pool = pool
                    def sub_pool(self, kind):
                        return self._pool if str(kind).lower().endswith("full") else None
                self._layer_router = _StubRouter(self)
        return self._layer_router

    def get_kv_size_bytes(self) -> tuple[int, int]:
        k_bytes = sum(t.numel() * t.element_size() for t in self.k_buffer)
        v_bytes = sum(t.numel() * t.element_size() for t in self.v_buffer)
        return k_bytes, v_bytes

    @property
    def post_capture_backed_bytes(self) -> int:
        k_bytes, v_bytes = self.get_kv_size_bytes()
        return k_bytes + v_bytes

    @property
    def index_bytes(self) -> int:
        """Exact device bytes held by the page index (Quest or SphereIndex INT4 WHT)."""
        if self.cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            return (
                self.sphere_packed.nbytes
                + self.sphere_scale.nbytes
                + self.sphere_radii.nbytes
                + self.sphere_signs.nbytes
            )
        assert self.k_min is not None and self.k_max is not None
        n = self.k_min.nbytes + self.k_max.nbytes
        if self.k_min_scale is not None and self.k_max_scale is not None:
            n += self.k_min_scale.nbytes + self.k_max_scale.nbytes
        return n

    def clear(self) -> None:
        for kb, vb in zip(self.k_buffer, self.v_buffer):
            kb.zero_()
            vb.zero_()

    def register_mapping(self, logical_to_phys_page: torch.Tensor) -> None:
        self.logical_to_phys_page = logical_to_phys_page

    def register_layer_transfer_counter(self, layer_transfer_counter) -> None:
        self.layer_transfer_counter = layer_transfer_counter

    def _local_layer(self, layer_id: int) -> int:
        return layer_id - self.start_layer

    def kv_source_idx(self, layer: int) -> int:
        """Compact owner index in `[0, owner_layer_num)` backing host slabs and block index for `layer`."""
        return self._layer_to_compact[layer]

    def get_key_buffer(self, layer_id: int, scale: float | None = None) -> torch.Tensor:
        return self.k_buffer[self._local_layer(layer_id)]

    def get_value_buffer(self, layer_id: int, scale: float | None = None) -> torch.Tensor:
        return self.v_buffer[self._local_layer(layer_id)]

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def translate_loc_to_phys(self, loc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logical token locs -> (physical page, in-page offset). Unmapped pages hit the sink."""
        assert self.logical_to_phys_page is not None, "allocator must register_mapping() first"
        B = self.page_size
        loc = getattr(loc, "loc", loc).to(torch.int64)
        return self.logical_to_phys_page[loc // B], loc % B

    @torch.no_grad()
    def set_kv_buffer(
        self,
        layer,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        *args,
        layer_id_override: int | None = None,
        **kwargs,
    ) -> None:
        """Extend/prefill write into staging pages. Decode writes go through `append_decode_tokens`."""
        l = layer_id_override if layer_id_override is not None else self._local_layer(layer.layer_id)
        page, off = self.translate_loc_to_phys(loc)
        H = self.head_num
        k = cache_k.view(-1, H, self.head_dim).to(self.dtype)
        v = cache_v.view(-1, H, self.head_dim).to(self.dtype)
        self.k_buffer[l][page[:, None], self._h_arange[None, :], off[:, None]] = k
        self.v_buffer[l][page[:, None], self._h_arange[None, :], off[:, None]] = v

    def read_staged_tokens(self, layer: int, loc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather staged prefill KV `(S, H, D)` for logical token locs (local layer index)."""
        page, off = self.translate_loc_to_phys(loc)
        k = self.k_buffer[layer][page[:, None], self._h_arange[None, :], off[:, None]]
        v = self.v_buffer[layer][page[:, None], self._h_arange[None, :], off[:, None]]
        return k, v

    def get_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("OasisMHATokenToKVPool keeps its own host tier; use --disable-radix-cache")

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("OasisMHATokenToKVPool keeps its own host tier; use --disable-radix-cache")

    # ------------------------------------------------------------------ slot geometry (mirrors TieredKVPool)
    @property
    def tail_slot(self) -> int:
        return self.cfg.resident_blocks - 1

    def _local_slot_for(self, blk: int) -> int:
        cfg = self.cfg
        if cfg.local_blocks == 1:
            return cfg.resident_blocks - 1
        return cfg.local_slot_start + (blk % (cfg.local_blocks - 1))

    def num_blocks(self, row: int) -> int:
        s = self.seq_lens[row]
        return (s + self.page_size - 1) // self.page_size

    def is_sparse(self, row: int) -> bool:
        return self.num_blocks(row) > self.cfg.resident_blocks

    def _hs(self, row: int) -> slice:
        H = self.head_num
        return slice(row * H, (row + 1) * H)

    def _page(self, row: int, slot: int) -> int:
        return self._block_table_host[row][slot]

    def _invalidate_row_pages_cache(self, row: int) -> None:
        self._occupied_pages_cache[row] = None
        self._occupied_pages_i32_cache[row] = None

    def occupied_pages_host(self, row: int) -> list[int]:
        """Host-only list of occupied physical pages for `row` in slot order (tail always last)."""
        cached = self._occupied_pages_cache[row]
        if cached is not None:
            return cached
        pages = [p for p, ok in zip(self._block_table_host[row], self._slot_valid_host[row]) if ok and p != PAD_PAGE]
        self._occupied_pages_cache[row] = pages
        return pages

    def occupied_pages_i32_cpu(self, row: int) -> torch.Tensor:
        """Cached contiguous CPU int32 tensor of occupied physical pages for `row` (FlashInfer fast path)."""
        cached = self._occupied_pages_i32_cache[row]
        if cached is not None:
            return cached
        t = torch.tensor(self.occupied_pages_host(row), dtype=torch.int32)
        self._occupied_pages_i32_cache[row] = t
        return t

    # ------------------------------------------------------------------ request row binding
    def is_row_bound(self, row: int) -> bool:
        """Return True iff live row `row` currently owns its W physical GPU pages."""
        return 0 <= row < self.cfg.batch_size and any(p != PAD_PAGE for p in self._block_table_host[row])

    @torch.no_grad()
    def bind_request(self, row: int, pages: Sequence[int]) -> None:
        """Attach a request row to exactly W physical pages and reset its per-row state."""
        W = self.cfg.resident_blocks
        if len(pages) != W:
            raise ValueError(f"expected {W} pages, got {len(pages)}")
        if row == self.dummy_row:
            raise ValueError("cannot bind the dummy padding row")
        if any(p == PAD_PAGE for p in pages):
            raise ValueError("page 0 is the padding sink and cannot be owned")
        self._block_table_host[row] = [int(p) for p in pages]
        self.block_table[row] = torch.tensor(self._block_table_host[row], dtype=torch.int64, device=self.device)
        self._reset_row_state(row)

    @torch.no_grad()
    def unbind_request(self, row: int) -> list[int]:
        """Detach a row; returns its W physical pages for the allocator to free."""
        pages = [p for p in self._block_table_host[row] if p != PAD_PAGE]
        self._block_table_host[row] = [PAD_PAGE] * self.cfg.resident_blocks
        self.block_table[row].fill_(PAD_PAGE)
        self._reset_row_state(row)
        return pages

    def _reset_row_state(self, row: int) -> None:
        self.release_host_chunks(row)
        hs = self._hs(row)
        self.gpu_to_cpu[:, hs].fill_(-1)
        self.cpu_to_gpu[:, hs].fill_(-1)
        self.last_selected_step[:, hs].zero_()
        if self.sphere_packed is not None:
            assert self.sphere_scale is not None and self.sphere_radii is not None
            self.sphere_packed[:, row].zero_()
            self.sphere_scale[:, row].zero_()
            self.sphere_radii[:, row].zero_()
        if self.k_min is not None and self.k_max is not None:
            self.k_min[:, hs].zero_()
            self.k_max[:, hs].zero_()
        if self.k_min_scale is not None and self.k_max_scale is not None:
            self.k_min_scale[:, hs].zero_()
            self.k_max_scale[:, hs].zero_()
        if self._tail_k_min is not None and self._tail_k_max is not None:
            self._tail_k_min[:, hs].zero_()
            self._tail_k_max[:, hs].zero_()
        self.seq_lens[row] = 0
        self._stream_sink_seeded[row] = False
        self._stream_ring_blk[row] = [-1] * self.cfg.local_blocks
        self._slot_valid_host[row] = [False] * self.cfg.resident_blocks
        self._invalidate_row_pages_cache(row)

    # ------------------------------------------------------------------ lazy host slab management
    @property
    def allocated_host_slabs(self) -> int:
        return self.slab_allocator.allocated_slabs if self.slab_allocator is not None else 0

    @property
    def reserved_host_slabs(self) -> int:
        return self._extend_reserved_slabs + self._admitting_reserved_slabs + self._decode_reserved_slabs

    @property
    def pending_recycle_slabs(self) -> int:
        return sum(len(slabs) for _, slabs in self._slab_recycle_queue)

    @property
    def has_host_slab_cap(self) -> bool:
        return self.slab_allocator is not None and self.slab_allocator.max_slabs is not None

    def set_decode_consume_callback(self, cb) -> None:
        self._decode_consume_cb = cb

    def _reserve_extend_slabs(self, n_slabs: int) -> None:
        if n_slabs > 0:
            self._extend_reserved_slabs += n_slabs

    def _unreserve_extend_slabs(self, n_slabs: int) -> None:
        if n_slabs > 0:
            self._extend_reserved_slabs = max(0, self._extend_reserved_slabs - n_slabs)

    def _promote_extend_to_admitting_slabs(self, n_slabs: int) -> None:
        if n_slabs > 0:
            moved = min(n_slabs, self._extend_reserved_slabs)
            self._extend_reserved_slabs -= moved
            self._admitting_reserved_slabs += moved

    def _reserve_decode_slabs(self, n_slabs: int) -> None:
        if n_slabs > 0:
            self._decode_reserved_slabs += n_slabs

    def _unreserve_decode_slabs(self, n_slabs: int) -> None:
        if n_slabs > 0:
            self._decode_reserved_slabs = max(0, self._decode_reserved_slabs - n_slabs)

    def _consume_reserved_host_slabs(self, n_slabs: int) -> None:
        """Spend up to `n_slabs` from outstanding reservations as real slabs are allocated."""
        rem = n_slabs
        if rem > 0 and self._admitting_reserved_slabs > 0:
            take = min(rem, self._admitting_reserved_slabs)
            self._admitting_reserved_slabs -= take
            rem -= take
        if rem > 0 and self._decode_reserved_slabs > 0:
            take = min(rem, self._decode_reserved_slabs)
            self._decode_reserved_slabs -= take
            rem -= take
            if self._decode_consume_cb is not None:
                self._decode_consume_cb(take // self.owner_layer_num)
        if rem > 0 and self._extend_reserved_slabs > 0:
            take = min(rem, self._extend_reserved_slabs)
            self._extend_reserved_slabs -= take

    def _reset_host_slab_reservations(self) -> None:
        self._extend_reserved_slabs = 0
        self._admitting_reserved_slabs = 0
        self._decode_reserved_slabs = 0

    def unreserved_free_host_slabs(self) -> int | None:
        """Remaining allocatable host slabs under `max_slabs` and live OS `MemAvailable`,
        subtracting live, pending-recycle, and reserved-but-not-yet-allocated slabs."""
        if not self.lazy_host_slabs or self.slab_allocator is None:
            return None
        # `slab_allocator.available_slabs()` already subtracts `allocated_slabs` (which includes
        # `pending_recycle_slabs`) and folds in live `/proc/meminfo` + cgroup headroom on CUDA.
        avail = self.slab_allocator.available_slabs()
        if avail is None:
            return None
        assert self.slab_allocator.allocated_slabs >= self.pending_recycle_slabs
        return max(0, avail - self.reserved_host_slabs)

    def max_host_tokens(self) -> int:
        if not self.lazy_host_slabs or self.slab_allocator is None or self.slab_allocator.max_slabs is None:
            return self.logical_size
        return (self.slab_allocator.max_slabs // self.owner_layer_num) * self.host_chunk_blocks * self.page_size

    def free_host_tokens(self) -> int:
        """Tokens that can still be backed by host slabs (respects `max_host_slabs`,
        `reserved_host_slabs`, and `pending_recycle_slabs`)."""
        if not self.lazy_host_slabs or self.slab_allocator is None:
            return self.logical_size
        self.reclaim_recycled_slabs()
        avail_slabs = self.unreserved_free_host_slabs()
        if avail_slabs is not None:
            return (avail_slabs // self.owner_layer_num) * self.host_chunk_blocks * self.page_size
        total_chunks = self.cfg.batch_size * self.num_chunks
        used_slabs = self.slab_allocator.allocated_slabs + self.reserved_host_slabs
        used_chunks = (used_slabs + self.owner_layer_num - 1) // self.owner_layer_num
        return max(0, total_chunks - used_chunks) * self.host_chunk_blocks * self.page_size

    def reclaim_recycled_slabs(self, force_min_slabs: int = 0, force_all: bool = False) -> int:
        """Drain completed recycle events non-blockingly (`ev.query()`).

        Only synchronizes queued events when `force_all=True` (idle StateCheck) or when
        `force_min_slabs > 0` and non-blocking drain did not free enough slabs for a hard cap.
        """
        if not self.lazy_host_slabs or self.slab_allocator is None or not self._slab_recycle_queue:
            return 0
        freed = 0
        keep: list[tuple[Any, list[_HostSlab]]] = []
        for ev, slabs in self._slab_recycle_queue:
            if ev is None or ev.query():
                self.slab_allocator.free(slabs)
                freed += len(slabs)
            else:
                keep.append((ev, slabs))
        self._slab_recycle_queue = keep
        while self._slab_recycle_queue and (force_all or (force_min_slabs > 0 and freed < force_min_slabs)):
            ev, slabs = self._slab_recycle_queue.pop(0)
            if ev is not None:
                ev.synchronize()
            self.slab_allocator.free(slabs)
            freed += len(slabs)
        return freed

    def _upload_chunk_ptrs(self, row: int, c_start: int, c_end: int) -> None:
        """Async H2D publish of `host_chunk_ptrs[:, row, c_start:c_end]` via 4-slot pinned+device ring.

        Each slot owns both its pinned CPU buffer and its dedicated device staging buffer, and the
        per-slot event is recorded AFTER the scatter into `host_chunk_ptrs`, preventing any race
        between concurrent `staging_stream` prefill admissions and `main_stream` decode crossings.
        """
        assert self.host_chunk_ptrs is not None and self._chunk_ptr_dev_ring
        L = self.layer_num
        k = c_end - c_start
        if k <= 0:
            return
        slot = self._chunk_ptr_ring_idx
        self._chunk_ptr_ring_idx = (slot + 1) & 3
        if self._chunk_ptr_events and self._chunk_ptr_event_recorded[slot]:
            ev = self._chunk_ptr_events[slot]
            if not ev.query():
                ev.synchronize()
        np_view = self._chunk_ptr_ring_np[slot][: L * k].reshape(L, k)
        row_chunks = self._row_chunk_slabs[row]
        dummy_i64 = self._dummy_slab_ptr_i64
        for col, c_id in enumerate(range(c_start, c_end)):
            layer_slabs = row_chunks[c_id]
            if layer_slabs is None:
                np_view[:, col] = dummy_i64
            else:
                for l in range(L):
                    np_view[l, col] = ctypes.c_int64(int(layer_slabs[self._layer_to_compact[l]].dev_ptr)).value
        dev_flat = self._chunk_ptr_dev_ring[slot][: L * k]
        dev_flat.copy_(self._chunk_ptr_ring[slot][: L * k], non_blocking=True)
        self.host_chunk_ptrs[:, row, c_start:c_end].copy_(dev_flat.view(L, k))
        if self._chunk_ptr_events:
            self._chunk_ptr_events[slot].record(torch.cuda.current_stream(self.device))
            self._chunk_ptr_event_recorded[slot] = True

    @torch.no_grad()
    def ensure_host_chunk(self, row: int, chunk_id: int) -> None:
        """Out-of-graph allocation of `L` slabs for `(row, chunk_id)` + async pointer-table publish."""
        if not self.lazy_host_slabs:
            return
        if row < 0 or row >= self.cfg.batch_size:
            raise ValueError(f"ensure_host_chunk: invalid live row {row} (batch_size={self.cfg.batch_size})")
        if chunk_id < 0 or chunk_id >= self.num_chunks:
            raise IndexError(f"chunk_id {chunk_id} out of range [0, {self.num_chunks})")
        if self._row_chunk_slabs[row][chunk_id] is not None:
            return
        self.ensure_host_chunks_for_range(row, chunk_id << self.chunk_blk_shift, (chunk_id + 1) << self.chunk_blk_shift)

    @torch.no_grad()
    def ensure_host_chunks_for_range(self, row: int, blk_start: int, blk_end: int) -> None:
        """Out-of-graph allocation of all host chunks covering logical blocks `[blk_start, blk_end)`."""
        if not self.lazy_host_slabs or blk_end <= blk_start:
            return
        assert self.slab_allocator is not None
        if row < 0 or row >= self.cfg.batch_size:
            raise ValueError(f"ensure_host_chunks_for_range: invalid live row {row} (batch_size={self.cfg.batch_size})")
        c0 = blk_start >> self.chunk_blk_shift
        c1 = ((blk_end - 1) >> self.chunk_blk_shift) + 1
        if c0 < 0 or c1 > self.num_chunks:
            raise IndexError(f"chunk range [{c0}, {c1}) out of bounds [0, {self.num_chunks})")
        row_chunks = self._row_chunk_slabs[row]
        missing = [c for c in range(c0, c1) if row_chunks[c] is None]
        if not missing:
            return
        if self._slab_recycle_queue:
            self.reclaim_recycled_slabs()
        L_own = self.owner_layer_num
        need = len(missing) * L_own
        avail = self.slab_allocator.available_slabs()
        if avail is not None and need > avail and self._slab_recycle_queue:
            self.reclaim_recycled_slabs(force_min_slabs=need - avail)
        slabs = self.slab_allocator.alloc(need)
        self._consume_reserved_host_slabs(need)
        for i, c in enumerate(missing):
            row_chunks[c] = slabs[i * L_own : (i + 1) * L_own]
        self._upload_chunk_ptrs(row, missing[0], missing[-1] + 1)

    @torch.no_grad()
    def release_host_chunks(self, row: int) -> None:
        """Reset `host_chunk_ptrs[:, row, :] = dummy_ptr` and enqueue slabs for event-deferred recycling."""
        if not self.lazy_host_slabs or self.host_chunk_ptrs is None:
            return
        if row < 0 or row >= self.num_rows:
            return
        row_chunks = self._row_chunk_slabs[row]
        slabs_to_free: list[_HostSlab] = []
        for c in range(self.num_chunks):
            layer_slabs = row_chunks[c]
            if layer_slabs is not None:
                slabs_to_free.extend(layer_slabs)
                row_chunks[c] = None
        if not slabs_to_free:
            return
        self.host_chunk_ptrs[:, row, :].fill_(self._dummy_slab_ptr_i64)
        ev = None
        if self.device.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
        self._slab_recycle_queue.append((ev, slabs_to_free))

    def read_host_block(
        self, layer: int, row: int, blk: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(k, v, ks, vs)` host tensors of shape `(H, B, D)` / `(H, B, 1)` for `(layer, row, blk)`."""
        c_l = self._layer_to_compact[layer]
        if not self.lazy_host_slabs:
            assert self.host_k is not None and self.host_v is not None
            ks = self.host_k_scale[c_l, row, :, blk] if self.host_k_scale is not None else None
            vs = self.host_v_scale[c_l, row, :, blk] if self.host_v_scale is not None else None
            return self.host_k[c_l, row, :, blk], self.host_v[c_l, row, :, blk], ks, vs
        c_id = blk >> self.chunk_blk_shift
        c_loc = blk & ((1 << self.chunk_blk_shift) - 1)
        layer_slabs = self._row_chunk_slabs[row][c_id]
        slab = self._dummy_slab if layer_slabs is None else layer_slabs[c_l]
        assert slab is not None
        ks = slab.ks[:, c_loc] if slab.ks is not None else None
        vs = slab.vs[:, c_loc] if slab.vs is not None else None
        return slab.k[:, c_loc], slab.v[:, c_loc], ks, vs

    # ------------------------------------------------------------------ table maintenance
    def _bind_slot_all_heads(self, layer: int, row: int, slot: int, new_blk: int) -> None:
        """Zero-sync in-place rebinding of `slot` -> `new_blk` across row `row`'s KV heads (no full-M copy)."""
        hs = self._hs(row)
        g2c = self.gpu_to_cpu[layer, hs]
        c2g = self.cpu_to_gpu[layer, hs]
        old_cpu = g2c[:, slot]
        valid_old = old_cpu >= 0
        safe_old = torch.where(valid_old, old_cpu, torch.zeros_like(old_cpu))
        cur_inv = c2g[self._h_arange, safe_old]
        should_clear = valid_old & (cur_inv == slot)
        c2g[self._h_arange, safe_old] = torch.where(should_clear, torch.full_like(cur_inv, -1), cur_inv)
        if new_blk >= 0:
            prev_slot = c2g[:, new_blk]
            has_prev = (prev_slot >= 0) & (prev_slot != slot)
            safe_prev = torch.where(has_prev, prev_slot, torch.zeros_like(prev_slot))
            cur_g2c = g2c[self._h_arange, safe_prev]
            g2c[self._h_arange, safe_prev] = torch.where(has_prev, torch.full_like(cur_g2c, -1), cur_g2c)
            c2g[:, new_blk] = slot
        g2c[:, slot] = new_blk
        if layer == 0:
            new_valid = new_blk >= 0
            if self._slot_valid_host[row][slot] != new_valid:
                self._slot_valid_host[row][slot] = new_valid
                self._invalidate_row_pages_cache(row)

    def _write_host_blocks(self, layer: int, row: int, blk0: int, k_blks: torch.Tensor, v_blks: torch.Tensor) -> None:
        """Write `(H, n, B, D)` blocks starting at logical block `blk0` into the host tier."""
        n = k_blks.shape[1]
        if n <= 0:
            return
        c_l = self._layer_to_compact[layer]
        if not self.lazy_host_slabs:
            sl = slice(blk0, blk0 + n)
            if self.cfg.pcie_quant == "wht_int4":
                assert self.wht_kv_signs is not None
                qk, sk = quantize_wht_int4_per_token(k_blks, self.wht_kv_signs)
                qv, sv = quantize_wht_int4_per_token(v_blks, self.wht_kv_signs)
                self._hk[c_l, row, :, sl] = qk
                self._hv[c_l, row, :, sl] = qv
                self._hks[c_l, row, :, sl] = sk
                self._hvs[c_l, row, :, sl] = sv
            elif self.cfg.pcie_quant == "int8":
                qk, sk = _quantize_int8_per_token(k_blks)
                qv, sv = _quantize_int8_per_token(v_blks)
                self._hk[c_l, row, :, sl] = qk
                self._hv[c_l, row, :, sl] = qv
                self._hks[c_l, row, :, sl] = sk
                self._hvs[c_l, row, :, sl] = sv
            else:
                self._hk[c_l, row, :, sl] = k_blks.to(self._hk.dtype)
                self._hv[c_l, row, :, sl] = v_blks.to(self._hv.dtype)
            return

        assert self.slab_allocator is not None
        self.ensure_host_chunks_for_range(row, blk0, blk0 + n)
        c_blk = self.host_chunk_blocks
        shift = self.chunk_blk_shift
        mask = c_blk - 1
        row_chunks = self._row_chunk_slabs[row]
        if self.cfg.pcie_quant in ("int8", "wht_int4"):
            if self.cfg.pcie_quant == "wht_int4":
                assert self.wht_kv_signs is not None
                qk, sk = quantize_wht_int4_per_token(k_blks, self.wht_kv_signs)
                qv, sv = quantize_wht_int4_per_token(v_blks, self.wht_kv_signs)
            else:
                qk, sk = _quantize_int8_per_token(k_blks)
                qv, sv = _quantize_int8_per_token(v_blks)
            pos = 0
            while pos < n:
                cur = blk0 + pos
                c_id = cur >> shift
                c_loc = cur & mask
                take = min(n - pos, c_blk - c_loc)
                layer_slabs = row_chunks[c_id]
                assert layer_slabs is not None
                slab = layer_slabs[c_l]
                assert slab.ks is not None and slab.vs is not None
                dst_sl = slice(c_loc, c_loc + take)
                src_sl = slice(pos, pos + take)
                slab.k[:, dst_sl].copy_(qk[:, src_sl], non_blocking=True)
                slab.v[:, dst_sl].copy_(qv[:, src_sl], non_blocking=True)
                slab.ks[:, dst_sl].copy_(sk[:, src_sl], non_blocking=True)
                slab.vs[:, dst_sl].copy_(sv[:, src_sl], non_blocking=True)
                pos += take
        else:
            k_cast = k_blks if k_blks.dtype == self.slab_allocator.host_dtype else k_blks.to(self.slab_allocator.host_dtype)
            v_cast = v_blks if v_blks.dtype == self.slab_allocator.host_dtype else v_blks.to(self.slab_allocator.host_dtype)
            pos = 0
            while pos < n:
                cur = blk0 + pos
                c_id = cur >> shift
                c_loc = cur & mask
                take = min(n - pos, c_blk - c_loc)
                layer_slabs = row_chunks[c_id]
                assert layer_slabs is not None
                slab = layer_slabs[c_l]
                dst_sl = slice(c_loc, c_loc + take)
                src_sl = slice(pos, pos + take)
                slab.k[:, dst_sl].copy_(k_cast[:, src_sl], non_blocking=True)
                slab.v[:, dst_sl].copy_(v_cast[:, src_sl], non_blocking=True)
                pos += take

    def _flush_slot_to_host(self, layer: int, row: int, slot: int, blk: int) -> None:
        page = self._page(row, slot)
        self._write_host_blocks(
            layer, row, blk, self.k_buffer[layer][page].unsqueeze(1), self.v_buffer[layer][page].unsqueeze(1)
        )

    # ------------------------------------------------------------------ prefill commit (staging -> host + seed)
    @torch.no_grad()
    def commit_prefill_layer(self, layer: int, row: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Host-store the full prompt and seed the W-slot working set. `k`/`v` are token-major `(S, H, D)`.

        Slot assignment mirrors `TieredKVPool.prefill_layer` exactly.
        """
        cfg = self.cfg
        S, H, D = k.shape
        B = cfg.block_size
        if S == 0:
            raise ValueError("empty prefill")
        if S > cfg.max_seq_len:
            raise ValueError(f"seq_len {S} exceeds max_seq_len {cfg.max_seq_len}")
        if (H, D) != (self.head_num, self.head_dim):
            raise ValueError(f"shape mismatch {(H, D)} vs {(self.head_num, self.head_dim)}")
        hs = self._hs(row)
        nb = (S + B - 1) // B
        pad = nb * B - S
        k_h = k.to(device=self.device, dtype=cfg.kv_dtype).transpose(0, 1)
        v_h = v.to(device=self.device, dtype=cfg.kv_dtype).transpose(0, 1)
        if pad:
            k_h = torch.cat([k_h, k_h.new_zeros((H, pad, D))], dim=1)
            v_h = torch.cat([v_h, v_h.new_zeros((H, pad, D))], dim=1)
        k_blks = k_h.reshape(H, nb, B, D)
        v_blks = v_h.reshape(H, nb, B, D)

        last_valid = S - (nb - 1) * B
        if not self.is_shared_layer[layer]:
            c_l = self._layer_to_compact[layer]
            if cfg.index_quant == "sphere_int4":
                assert (
                    self.sphere_packed is not None
                    and self.sphere_scale is not None
                    and self.sphere_radii is not None
                    and self.sphere_signs is not None
                )
                rope_dim = cfg.resolved_sphere_rope_dim
                if last_valid == B:
                    p_out, s_out, r_out = sphere_seal_blocks(k_blks, self.sphere_signs, rope_dim)
                    self.sphere_packed[c_l, row, :, :nb].copy_(p_out)
                    self.sphere_scale[c_l, row, :, :nb].copy_(s_out)
                    self.sphere_radii[c_l, row, :, :nb].copy_(r_out)
                else:
                    if nb > 1:
                        p_out, s_out, r_out = sphere_seal_blocks(k_blks[:, : nb - 1], self.sphere_signs, rope_dim)
                        self.sphere_packed[c_l, row, :, : nb - 1].copy_(p_out)
                        self.sphere_scale[c_l, row, :, : nb - 1].copy_(s_out)
                        self.sphere_radii[c_l, row, :, : nb - 1].copy_(r_out)
                    p_last, s_last, r_last = sphere_seal_blocks(
                        k_blks[:, nb - 1, :last_valid], self.sphere_signs, rope_dim
                    )
                    self.sphere_packed[c_l, row, :, nb - 1].copy_(p_last)
                    self.sphere_scale[c_l, row, :, nb - 1].copy_(s_last)
                    self.sphere_radii[c_l, row, :, nb - 1].copy_(r_last)
            else:
                assert self.k_min is not None and self.k_max is not None
                blk_min = torch.empty((H, nb, D), dtype=cfg.kv_dtype, device=self.device)
                blk_max = torch.empty((H, nb, D), dtype=cfg.kv_dtype, device=self.device)
                if nb > 1:
                    blk_min[:, : nb - 1] = k_blks[:, : nb - 1].amin(dim=2)
                    blk_max[:, : nb - 1] = k_blks[:, : nb - 1].amax(dim=2)
                blk_min[:, nb - 1] = k_blks[:, nb - 1, :last_valid].amin(dim=1)
                blk_max[:, nb - 1] = k_blks[:, nb - 1, :last_valid].amax(dim=1)
                if self.k_min_scale is not None and self.k_max_scale is not None:
                    qmn, smn, qmx, smx = _quantize_index_int8(blk_min, blk_max)
                    self.k_min[c_l, hs, :nb] = qmn
                    self.k_min_scale[c_l, hs, :nb] = smn
                    self.k_max[c_l, hs, :nb] = qmx
                    self.k_max_scale[c_l, hs, :nb] = smx
                    assert self._tail_k_min is not None and self._tail_k_max is not None
                    self._tail_k_min[c_l, hs] = blk_min[:, nb - 1].float()
                    self._tail_k_max[c_l, hs] = blk_max[:, nb - 1].float()
                else:
                    self.k_min[c_l, hs, :nb] = blk_min
                    self.k_max[c_l, hs, :nb] = blk_max
            self._write_host_blocks(layer, row, 0, k_blks, v_blks)

        self.gpu_to_cpu[layer, hs].fill_(-1)
        self.cpu_to_gpu[layer, hs].fill_(-1)
        self.last_selected_step[layer, hs].zero_()

        pairs: list[tuple[int, int]] = []
        last_blk = nb - 1
        if nb <= cfg.resident_blocks:
            local_start = max(cfg.sink_blocks, nb - cfg.local_blocks)
            for b in range(nb):
                if b < cfg.sink_blocks:
                    pairs.append((b, b))
                elif b == last_blk:
                    pairs.append((self.tail_slot, b))
                elif b >= local_start:
                    pairs.append((self._local_slot_for(b), b))
                else:
                    pairs.append((b, b))
        else:
            for b in range(cfg.sink_blocks):
                pairs.append((b, b))
            local_start = nb - cfg.local_blocks
            for b in range(local_start, nb):
                pairs.append((self.tail_slot if b == last_blk else self._local_slot_for(b), b))
            seed_start = max(cfg.sink_blocks, local_start - cfg.sparse_slots)
            for i, b in enumerate(range(seed_start, local_start)):
                pairs.append((cfg.sparse_slot_start + i, b))

        slots = [s for s, _ in pairs]
        blks = [b for _, b in pairs]
        pages = [self._page(row, s) for s in slots]
        pages_t = torch.tensor(pages, dtype=torch.int64, device=self.device)
        slots_t = torch.tensor(slots, dtype=torch.int64, device=self.device)
        blks_t = torch.tensor(blks, dtype=torch.int64, device=self.device)
        self.k_buffer[layer][pages_t] = k_blks[:, blks_t].transpose(0, 1)
        self.v_buffer[layer][pages_t] = v_blks[:, blks_t].transpose(0, 1)
        self.gpu_to_cpu[layer, hs, slots_t] = blks_t.unsqueeze(0)
        self.cpu_to_gpu[layer, hs, blks_t] = slots_t.unsqueeze(0)
        if layer == 0:
            self._slot_valid_host[row] = [False] * cfg.resident_blocks
            for s in slots:
                self._slot_valid_host[row][s] = True
            self._invalidate_row_pages_cache(row)

    # ------------------------------------------------------------------ Architecture 2A: streaming prefill helpers
    def _write_host_token_slice(
        self,
        layer: int,
        row: int,
        blk: int,
        off_start: int,
        off_end: int,
        k_sl: torch.Tensor,
        v_sl: torch.Tensor,
        ks_sl: torch.Tensor | None,
        vs_sl: torch.Tensor | None,
    ) -> None:
        """Write `(H, off_end - off_start, D)` (and optional scales) into a single block's token slice."""
        c_l = self._layer_to_compact[layer]
        tok_sl = slice(off_start, off_end)
        if not self.lazy_host_slabs:
            assert self._hk is not None and self._hv is not None
            self._hk[c_l, row, :, blk, tok_sl] = k_sl
            self._hv[c_l, row, :, blk, tok_sl] = v_sl
            if ks_sl is not None and vs_sl is not None:
                assert self._hks is not None and self._hvs is not None
                self._hks[c_l, row, :, blk, tok_sl] = ks_sl
                self._hvs[c_l, row, :, blk, tok_sl] = vs_sl
            return
        c_id = blk >> self.chunk_blk_shift
        c_loc = blk & (self.host_chunk_blocks - 1)
        layer_slabs = self._row_chunk_slabs[row][c_id]
        assert layer_slabs is not None, f"host chunk ({row}, {c_id}) not allocated"
        slab = layer_slabs[c_l]
        slab.k[:, c_loc, tok_sl].copy_(k_sl, non_blocking=True)
        slab.v[:, c_loc, tok_sl].copy_(v_sl, non_blocking=True)
        if ks_sl is not None and vs_sl is not None:
            assert slab.ks is not None and slab.vs is not None
            slab.ks[:, c_loc, tok_sl].copy_(ks_sl, non_blocking=True)
            slab.vs[:, c_loc, tok_sl].copy_(vs_sl, non_blocking=True)

    @torch.no_grad()
    def store_prefill_chunk(
        self,
        layer: int,
        row: int,
        p: int,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
    ) -> None:
        """Write token range `[p, p + e)` directly to host tier and incrementally update Quest k_min/k_max.

        Handles arbitrary unaligned `p` and `e` (including blocks straddling consecutive chunks)
        without clobbering neighboring tokens or compounding INT8 index quantization error.
        `k_cur` and `v_cur` are token-major `(e, H, D)`.
        """
        cfg = self.cfg
        if self.is_shared_layer[layer]:
            raise ValueError(
                f"store_prefill_chunk called on shared-KV layer {layer} (owner is {self.layer_kv_source[layer]})"
            )
        c_l = self._layer_to_compact[layer]
        e, H, D = k_cur.shape
        if e == 0:
            return
        B = cfg.block_size
        if p < 0 or p + e > cfg.max_seq_len:
            raise ValueError(f"chunk [{p}, {p + e}) out of range [0, {cfg.max_seq_len}]")
        if (H, D) != (self.head_num, self.head_dim):
            raise ValueError(f"shape mismatch {(H, D)} vs {(self.head_num, self.head_dim)}")

        blk_start = p // B
        blk_end = (p + e + B - 1) // B
        if self.lazy_host_slabs:
            c0 = blk_start >> self.chunk_blk_shift
            c1 = ((blk_end - 1) >> self.chunk_blk_shift) + 1
            row_chunks = self._row_chunk_slabs[row]
            if any(row_chunks[c] is None for c in range(c0, c1)):
                self.ensure_host_chunks_for_range(row, blk_start, blk_end)

        k_dev = k_cur.to(device=self.device, dtype=cfg.kv_dtype).contiguous()
        v_dev = v_cur.to(device=self.device, dtype=cfg.kv_dtype).contiguous()
        pcie_int8 = cfg.pcie_quant == "int8"
        pcie_wht4 = cfg.pcie_quant == "wht_int4"

        # 1. Host KV write (zero-copy UVA CUDA kernel or vectorized CPU/WHT-INT4 path).
        if (
            not pcie_wht4
            and self._uva_ext is not None
            and self.device.type == "cuda"
            and cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            if self.lazy_host_slabs:
                assert self.host_chunk_ptrs is not None and self.slab_allocator is not None
                self._uva_ext.uva_store_prefill_chunk_chunked(
                    self.host_chunk_ptrs[layer],
                    self.chunk_blk_shift,
                    self.slab_allocator.off_v,
                    self.slab_allocator.off_ks,
                    self.slab_allocator.off_vs,
                    k_dev,
                    v_dev,
                    row,
                    p,
                    B,
                    cfg.max_blocks,
                    pcie_int8=pcie_int8,
                )
            else:
                self._uva_ext.uva_store_prefill_chunk_flat(
                    self._host_k_dev_ptrs[layer],
                    self._host_v_dev_ptrs[layer],
                    self._host_ks_dev_ptrs[layer] if pcie_int8 else 0,
                    self._host_vs_dev_ptrs[layer] if pcie_int8 else 0,
                    k_dev,
                    v_dev,
                    row,
                    p,
                    B,
                    cfg.max_blocks,
                    self.num_rows,
                    pcie_int8=pcie_int8,
                )
        else:
            k_h_raw = k_dev.transpose(0, 1)  # (H, e, D)
            v_h_raw = v_dev.transpose(0, 1)
            if pcie_wht4:
                assert self.wht_kv_signs is not None
                k_store, ks_store = quantize_wht_int4_per_token(k_h_raw, self.wht_kv_signs)
                v_store, vs_store = quantize_wht_int4_per_token(v_h_raw, self.wht_kv_signs)
            elif pcie_int8:
                k_store, ks_store = _quantize_int8_per_token(k_h_raw)
                v_store, vs_store = _quantize_int8_per_token(v_h_raw)
            else:
                host_dtype = self.slab_allocator.host_dtype if self.slab_allocator is not None else self._hk.dtype
                k_store = k_h_raw.to(host_dtype)
                v_store = v_h_raw.to(host_dtype)
                ks_store = None
                vs_store = None

            tok_idx = 0
            pos_cur = p
            if pos_cur % B != 0:
                head_blk = pos_cur // B
                head_off = pos_cur % B
                head_cnt = min(e, B - head_off)
                self._write_host_token_slice(
                    layer, row, head_blk, head_off, head_off + head_cnt,
                    k_store[:, :head_cnt], v_store[:, :head_cnt],
                    ks_store[:, :head_cnt] if ks_store is not None else None,
                    vs_store[:, :head_cnt] if vs_store is not None else None,
                )
                tok_idx = head_cnt
                pos_cur += head_cnt

            n_full = (e - tok_idx) // B
            if n_full > 0:
                blk0 = pos_cur // B
                host_dim = k_store.shape[-1]
                k_mid = k_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, host_dim)
                v_mid = v_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, host_dim)
                if not self.lazy_host_slabs:
                    sl = slice(blk0, blk0 + n_full)
                    self._hk[c_l, row, :, sl] = k_mid
                    self._hv[c_l, row, :, sl] = v_mid
                    if ks_store is not None and vs_store is not None:
                        self._hks[c_l, row, :, sl] = ks_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, 1)
                        self._hvs[c_l, row, :, sl] = vs_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, 1)
                else:
                    ks_mid = ks_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, 1) if ks_store is not None else None
                    vs_mid = vs_store[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, 1) if vs_store is not None else None
                    c_blk = self.host_chunk_blocks
                    shift = self.chunk_blk_shift
                    mask = c_blk - 1
                    row_chunks = self._row_chunk_slabs[row]
                    bpos = 0
                    while bpos < n_full:
                        cur_b = blk0 + bpos
                        c_id = cur_b >> shift
                        c_loc = cur_b & mask
                        take = min(n_full - bpos, c_blk - c_loc)
                        layer_slabs = row_chunks[c_id]
                        assert layer_slabs is not None
                        slab = layer_slabs[c_l]
                        dst_sl = slice(c_loc, c_loc + take)
                        src_sl = slice(bpos, bpos + take)
                        slab.k[:, dst_sl].copy_(k_mid[:, src_sl], non_blocking=True)
                        slab.v[:, dst_sl].copy_(v_mid[:, src_sl], non_blocking=True)
                        if ks_mid is not None and vs_mid is not None:
                            assert slab.ks is not None and slab.vs is not None
                            slab.ks[:, dst_sl].copy_(ks_mid[:, src_sl], non_blocking=True)
                            slab.vs[:, dst_sl].copy_(vs_mid[:, src_sl], non_blocking=True)
                        bpos += take
                tok_idx += n_full * B
                pos_cur += n_full * B

            if tok_idx < e:
                tail_blk = pos_cur // B
                tail_cnt = e - tok_idx
                self._write_host_token_slice(
                    layer, row, tail_blk, 0, tail_cnt,
                    k_store[:, tok_idx:e], v_store[:, tok_idx:e],
                    ks_store[:, tok_idx:e] if ks_store is not None else None,
                    vs_store[:, tok_idx:e] if vs_store is not None else None,
                )

        # 2. Exact 3-region incremental page-index update (bit-exact with commit_prefill_layer).
        hs = self._hs(row)
        k_h = k_dev.transpose(0, 1)  # (H, e, D)
        if cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            rope_dim = cfg.resolved_sphere_rope_dim
            tok_idx = 0
            pos_cur = p

            # Region 1: leading straddling block (p % B != 0)
            if pos_cur % B != 0:
                head_blk = pos_cur // B
                head_off = pos_cur % B
                head_cnt = min(e, B - head_off)
                k_head = k_h[:, :head_cnt]
                # Reconstruct prior tokens [0, head_off) from the exact resident mirror when
                # available (bit-exact even under pcie_quant="int8"), else from host tier.
                k_prev: torch.Tensor | None = None
                if self.is_row_bound(row):
                    if head_blk < cfg.sink_blocks and self._stream_sink_seeded[row]:
                        k_prev = self.k_buffer[layer][self._page(row, head_blk), :, :head_off]
                    elif (
                        head_blk >= cfg.sink_blocks
                        and self._stream_ring_blk[row][head_blk % cfg.local_blocks] == head_blk
                    ):
                        ring_page = self._page(row, cfg.local_slot_start + (head_blk % cfg.local_blocks))
                        k_prev = self.k_buffer[layer][ring_page, :, :head_off]
                if k_prev is None:
                    tmp_k = torch.empty((head_off, H, D), dtype=cfg.kv_dtype, device=self.device)
                    tmp_v = torch.empty((head_off, H, D), dtype=cfg.kv_dtype, device=self.device)
                    self.read_host_tile(layer, row, head_blk * B, head_off, tmp_k, tmp_v)
                    k_prev = tmp_k.transpose(0, 1)
                k_full_head = torch.cat([k_prev, k_head], dim=1)
                p_h, s_h, r_h = sphere_seal_blocks(k_full_head, self.sphere_signs, rope_dim)
                self.sphere_packed[c_l, row, :, head_blk].copy_(p_h)
                self.sphere_scale[c_l, row, :, head_blk].copy_(s_h)
                self.sphere_radii[c_l, row, :, head_blk].copy_(r_h)
                tok_idx = head_cnt
                pos_cur += head_cnt

            # Region 2: aligned full blocks
            rem = e - tok_idx
            n_full = rem // B
            if n_full > 0:
                blk0 = pos_cur // B
                k_mid = k_h[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, D)
                p_m, s_m, r_m = sphere_seal_blocks(k_mid, self.sphere_signs, rope_dim)
                self.sphere_packed[c_l, row, :, blk0 : blk0 + n_full].copy_(p_m)
                self.sphere_scale[c_l, row, :, blk0 : blk0 + n_full].copy_(s_m)
                self.sphere_radii[c_l, row, :, blk0 : blk0 + n_full].copy_(r_m)
                tok_idx += n_full * B
                pos_cur += n_full * B

            # Region 3: trailing partial block
            if tok_idx < e:
                tail_blk = pos_cur // B
                k_tail = k_h[:, tok_idx:e]
                p_t, s_t, r_t = sphere_seal_blocks(k_tail, self.sphere_signs, rope_dim)
                self.sphere_packed[c_l, row, :, tail_blk].copy_(p_t)
                self.sphere_scale[c_l, row, :, tail_blk].copy_(s_t)
                self.sphere_radii[c_l, row, :, tail_blk].copy_(r_t)
        else:
            assert self.k_min is not None and self.k_max is not None
            use_i8_idx = self.k_min_scale is not None and self.k_max_scale is not None
            tok_idx = 0
            pos_cur = p

            # Region 1: leading straddling block (p % B != 0)
            if pos_cur % B != 0:
                head_blk = pos_cur // B
                head_off = pos_cur % B
                head_cnt = min(e, B - head_off)
                k_head = k_h[:, :head_cnt]
                h_min = k_head.amin(dim=1)
                h_max = k_head.amax(dim=1)
                if use_i8_idx:
                    assert self._tail_k_min is not None and self._tail_k_max is not None
                    cur_min = torch.minimum(self._tail_k_min[c_l, hs], h_min.float())
                    cur_max = torch.maximum(self._tail_k_max[c_l, hs], h_max.float())
                    self._tail_k_min[c_l, hs] = cur_min
                    self._tail_k_max[c_l, hs] = cur_max
                    qmn, smn, qmx, smx = _quantize_index_int8(cur_min, cur_max)
                    self.k_min[c_l, hs, head_blk] = qmn
                    self.k_min_scale[c_l, hs, head_blk] = smn
                    self.k_max[c_l, hs, head_blk] = qmx
                    self.k_max_scale[c_l, hs, head_blk] = smx
                else:
                    self.k_min[c_l, hs, head_blk] = torch.minimum(self.k_min[c_l, hs, head_blk], h_min)
                    self.k_max[c_l, hs, head_blk] = torch.maximum(self.k_max[c_l, hs, head_blk], h_max)
                tok_idx = head_cnt
                pos_cur += head_cnt

            # Region 2: aligned full blocks
            rem = e - tok_idx
            n_full = rem // B
            if n_full > 0:
                blk0 = pos_cur // B
                k_mid = k_h[:, tok_idx : tok_idx + n_full * B].reshape(H, n_full, B, D)
                m_min = k_mid.amin(dim=2)
                m_max = k_mid.amax(dim=2)
                if use_i8_idx:
                    assert self._tail_k_min is not None and self._tail_k_max is not None
                    qmn, smn, qmx, smx = _quantize_index_int8(m_min, m_max)
                    self.k_min[c_l, hs, blk0 : blk0 + n_full] = qmn
                    self.k_min_scale[c_l, hs, blk0 : blk0 + n_full] = smn
                    self.k_max[c_l, hs, blk0 : blk0 + n_full] = qmx
                    self.k_max_scale[c_l, hs, blk0 : blk0 + n_full] = smx
                    if rem == n_full * B:
                        self._tail_k_min[c_l, hs] = m_min[:, n_full - 1].float()
                        self._tail_k_max[c_l, hs] = m_max[:, n_full - 1].float()
                else:
                    self.k_min[c_l, hs, blk0 : blk0 + n_full] = m_min
                    self.k_max[c_l, hs, blk0 : blk0 + n_full] = m_max
                tok_idx += n_full * B
                pos_cur += n_full * B

            # Region 3: trailing partial block
            if tok_idx < e:
                tail_blk = pos_cur // B
                k_tail = k_h[:, tok_idx:e]
                t_min = k_tail.amin(dim=1)
                t_max = k_tail.amax(dim=1)
                if use_i8_idx:
                    assert self._tail_k_min is not None and self._tail_k_max is not None
                    self._tail_k_min[c_l, hs] = t_min.float()
                    self._tail_k_max[c_l, hs] = t_max.float()
                    qmn, smn, qmx, smx = _quantize_index_int8(t_min, t_max)
                    self.k_min[c_l, hs, tail_blk] = qmn
                    self.k_min_scale[c_l, hs, tail_blk] = smn
                    self.k_max[c_l, hs, tail_blk] = qmx
                    self.k_max_scale[c_l, hs, tail_blk] = smx
                else:
                    self.k_min[c_l, hs, tail_blk] = t_min
                    self.k_max[c_l, hs, tail_blk] = t_max

        # 3. Mirror exact unquantized sink blocks and trailing local_blocks ring directly into
        #    the row's bound W GPU pages (for this owner and any dependent shared-KV layers) so
        #    `seed_resident_from_host` preserves exact BF16/FP16 sink & local/tail windows even
        #    under `pcie_quant="int8"`.
        if self.is_row_bound(row):
            mirror_layers = (layer, *self.shared_dependents[layer])
            is_last_owner = layer == self.owner_layers[-1]
            k_h_exact = k_dev.transpose(0, 1)  # (H, e, D)
            v_h_exact = v_dev.transpose(0, 1)
            sink_tok_end = cfg.sink_blocks * B
            if p < sink_tok_end:
                s_end = min(p + e, sink_tok_end)
                for b in range(p // B, (s_end + B - 1) // B):
                    b_start = max(p, b * B)
                    b_end = min(s_end, (b + 1) * B)
                    off0 = b_start - b * B
                    off1 = b_end - b * B
                    src0 = b_start - p
                    src1 = b_end - p
                    page = self._page(row, b)
                    for ml in mirror_layers:
                        self.k_buffer[ml][page, :, off0:off1].copy_(k_h_exact[:, src0:src1])
                        self.v_buffer[ml][page, :, off0:off1].copy_(v_h_exact[:, src0:src1])
                if is_last_owner:
                    self._stream_sink_seeded[row] = True

            local_tok_start = max(p, sink_tok_end, (blk_end - cfg.local_blocks) * B)
            if local_tok_start < p + e:
                ring_base = cfg.local_slot_start
                lb = cfg.local_blocks
                ring_blks = self._stream_ring_blk[row]
                for b in range(local_tok_start // B, blk_end):
                    b_start = max(local_tok_start, b * B)
                    b_end = min(p + e, (b + 1) * B)
                    off0 = b_start - b * B
                    off1 = b_end - b * B
                    src0 = b_start - p
                    src1 = b_end - p
                    rel = b % lb
                    page = self._page(row, ring_base + rel)
                    for ml in mirror_layers:
                        self.k_buffer[ml][page, :, off0:off1].copy_(k_h_exact[:, src0:src1])
                        self.v_buffer[ml][page, :, off0:off1].copy_(v_h_exact[:, src0:src1])
                    if is_last_owner:
                        ring_blks[rel] = b

    @torch.no_grad()
    def read_host_tile(
        self,
        layer: int,
        row: int,
        tok_start: int,
        n_tok: int,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
    ) -> None:
        """Load token range `[tok_start, tok_start + n_tok)` from host tier into contiguous GPU `(n_tok, H, D)`."""
        if n_tok <= 0:
            return
        cfg = self.cfg
        B, H, D = cfg.block_size, self.head_num, self.head_dim
        if tok_start < 0 or tok_start + n_tok > cfg.max_seq_len:
            raise ValueError(f"tile [{tok_start}, {tok_start + n_tok}) out of range [0, {cfg.max_seq_len}]")
        if dst_k.shape != (n_tok, H, D) or dst_v.shape != (n_tok, H, D):
            raise ValueError(f"dst_k/dst_v must have shape {(n_tok, H, D)}, got {dst_k.shape}/{dst_v.shape}")
        if self.lazy_host_slabs:
            c0 = (tok_start // B) >> self.chunk_blk_shift
            c1 = (((tok_start + n_tok - 1) // B) >> self.chunk_blk_shift) + 1
            row_chunks = self._row_chunk_slabs[row]
            for c_id in range(c0, c1):
                assert row_chunks[c_id] is not None, (
                    f"read_host_tile: chunk ({row}, {c_id}) is not allocated (would silently read dummy_slab)"
                )
        pcie_int8 = cfg.pcie_quant == "int8"
        pcie_wht4 = cfg.pcie_quant == "wht_int4"

        if (
            not pcie_wht4
            and self._uva_ext is not None
            and self.device.type == "cuda"
            and dst_k.is_cuda
            and dst_k.is_contiguous()
            and dst_v.is_contiguous()
            and dst_k.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            if self.lazy_host_slabs:
                assert self.host_chunk_ptrs is not None and self.slab_allocator is not None
                self._uva_ext.uva_load_prefill_tile_chunked(
                    self.host_chunk_ptrs[layer],
                    self.chunk_blk_shift,
                    self.slab_allocator.off_v,
                    self.slab_allocator.off_ks,
                    self.slab_allocator.off_vs,
                    dst_k,
                    dst_v,
                    row,
                    tok_start,
                    B,
                    cfg.max_blocks,
                    pcie_int8=pcie_int8,
                )
            else:
                self._uva_ext.uva_load_prefill_tile_flat(
                    self._host_k_dev_ptrs[layer],
                    self._host_v_dev_ptrs[layer],
                    self._host_ks_dev_ptrs[layer] if pcie_int8 else 0,
                    self._host_vs_dev_ptrs[layer] if pcie_int8 else 0,
                    dst_k,
                    dst_v,
                    row,
                    tok_start,
                    B,
                    cfg.max_blocks,
                    self.num_rows,
                    pcie_int8=pcie_int8,
                )
            return

        # CPU / fallback path over lazy slabs or eager host tier.
        c_l = self._layer_to_compact[layer]
        blk0 = tok_start // B
        blk1 = (tok_start + n_tok + B - 1) // B
        off0 = tok_start - blk0 * B
        dev = dst_k.device
        out_dtype = dst_k.dtype

        if not self.lazy_host_slabs:
            assert self._hk is not None and self._hv is not None
            k_blks = self._hk[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
            v_blks = self._hv[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
            if pcie_wht4:
                assert self._hks is not None and self._hvs is not None and self.wht_kv_signs is not None
                ks_blks = self._hks[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
                vs_blks = self._hvs[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
                k_blks = dequantize_wht_int4_per_token(k_blks, ks_blks, self.wht_kv_signs, out_dtype)
                v_blks = dequantize_wht_int4_per_token(v_blks, vs_blks, self.wht_kv_signs, out_dtype)
            elif pcie_int8:
                assert self._hks is not None and self._hvs is not None
                ks_blks = self._hks[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
                vs_blks = self._hvs[c_l, row, :, blk0:blk1].to(device=dev, non_blocking=True)
                k_blks = _dequantize_int8_per_token(k_blks, ks_blks, out_dtype)
                v_blks = _dequantize_int8_per_token(v_blks, vs_blks, out_dtype)
            else:
                k_blks = k_blks.to(out_dtype)
                v_blks = v_blks.to(out_dtype)
        else:
            c_blk = self.host_chunk_blocks
            shift = self.chunk_blk_shift
            mask = c_blk - 1
            row_chunks = self._row_chunk_slabs[row]
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            cur = blk0
            while cur < blk1:
                c_id = cur >> shift
                c_loc = cur & mask
                take = min(blk1 - cur, c_blk - c_loc)
                layer_slabs = row_chunks[c_id]
                slab = self._dummy_slab if layer_slabs is None else layer_slabs[c_l]
                assert slab is not None
                kp = slab.k[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                vp = slab.v[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                if pcie_wht4:
                    assert slab.ks is not None and slab.vs is not None and self.wht_kv_signs is not None
                    ksp = slab.ks[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                    vsp = slab.vs[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                    kp = dequantize_wht_int4_per_token(kp, ksp, self.wht_kv_signs, out_dtype)
                    vp = dequantize_wht_int4_per_token(vp, vsp, self.wht_kv_signs, out_dtype)
                elif pcie_int8:
                    assert slab.ks is not None and slab.vs is not None
                    ksp = slab.ks[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                    vsp = slab.vs[:, c_loc : c_loc + take].to(device=dev, non_blocking=True)
                    kp = _dequantize_int8_per_token(kp, ksp, out_dtype)
                    vp = _dequantize_int8_per_token(vp, vsp, out_dtype)
                else:
                    kp = kp.to(out_dtype)
                    vp = vp.to(out_dtype)
                k_parts.append(kp)
                v_parts.append(vp)
                cur += take
            k_blks = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=1)
            v_blks = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)

        k_tok = k_blks.reshape(H, (blk1 - blk0) * B, D)[:, off0 : off0 + n_tok, :].transpose(0, 1)
        v_tok = v_blks.reshape(H, (blk1 - blk0) * B, D)[:, off0 : off0 + n_tok, :].transpose(0, 1)
        dst_k.copy_(k_tok)
        dst_v.copy_(v_tok)

    def read_host_blocks(
        self,
        layer: int,
        row: int,
        block_ids: torch.Tensor,
        n_tok: int,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
        *,
        prior_len: int | None = None,
        block_ids_cpu: Sequence[int] | None = None,
    ) -> None:
        """Load selected host blocks `block_ids (U_tile,)` into contiguous GPU `(n_tok, H, D)` buffers.

        Every block except possibly the final block contributes `B = page_size` full tokens; the final
        block is clipped so total output tokens equal `n_tok` (`(U_tile - 1) * B < n_tok <= U_tile * B`).
        On CUDA with lazy WHT-INT4 slabs and UVA, performs a single fused kernel launch instead of
        per-run host reads.
        """
        if n_tok < 0:
            raise ValueError(f"n_tok must be non-negative, got {n_tok}")
        if block_ids.ndim != 1:
            raise ValueError(f"block_ids must be 1D, got shape {tuple(block_ids.shape)}")
        u_tile = int(block_ids.numel())
        if n_tok == 0:
            return
        cfg = self.cfg
        B, H, D = cfg.block_size, self.head_num, self.head_dim
        if u_tile == 0 or n_tok > u_tile * B or n_tok <= (u_tile - 1) * B:
            raise ValueError(
                f"invalid gather geometry: n_tok={n_tok} for {u_tile} blocks of size {B}"
            )
        if row < 0 or row >= self.num_rows:
            raise ValueError(f"row {row} out of range [0, {self.num_rows})")
        if dst_k.shape != (n_tok, H, D) or dst_v.shape != (n_tok, H, D):
            raise ValueError(f"dst_k/dst_v must have shape {(n_tok, H, D)}, got {dst_k.shape}/{dst_v.shape}")

        blocks = list(block_ids_cpu) if block_ids_cpu is not None else block_ids.tolist()
        if len(blocks) != u_tile:
            raise ValueError(f"block_ids_cpu length {len(blocks)} != block_ids length {u_tile}")
        max_blk = cfg.max_blocks if prior_len is None else min(cfg.max_blocks, (prior_len + B - 1) // B)
        row_chunks = self._row_chunk_slabs[row] if self.lazy_host_slabs else None
        shift = self.chunk_blk_shift if self.lazy_host_slabs else 0
        for b in blocks:
            if b < 0 or b >= max_blk:
                raise ValueError(f"block id {b} out of range [0, {max_blk})")
            if row_chunks is not None:
                c_id = b >> shift
                if c_id < 0 or c_id >= self.num_chunks or row_chunks[c_id] is None:
                    raise RuntimeError(
                        f"read_host_blocks: chunk ({row}, {c_id}) for block {b} is not allocated"
                    )

        if (
            self.lazy_host_slabs
            and cfg.pcie_quant == "wht_int4"
            and self._wht_kv_lib is not None
            and self._uva_ext is not None
            and self._dummy_slab_ptr != 0
            and self.wht_kv_signs is not None
            and self.device.type == "cuda"
            and dst_k.is_cuda
            and dst_k.is_contiguous()
            and dst_v.is_contiguous()
            and dst_k.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            assert self.host_chunk_ptrs is not None and self.slab_allocator is not None
            self._wht_kv_lib.uva_load_prefill_blocks_chunked(
                self.host_chunk_ptrs[layer],
                self.chunk_blk_shift,
                self.slab_allocator.off_v,
                self.slab_allocator.off_ks,
                self.slab_allocator.off_vs,
                self.wht_kv_signs,
                dst_k,
                dst_v,
                block_ids,
                row,
                B,
                cfg.max_blocks,
            )
            return

        # Fallback: merge consecutive block_ids into contiguous runs and delegate to read_host_tile.
        off = 0
        rem = n_tok
        run_start = run_end = -1
        for b in blocks:
            if b == run_end:
                run_end = b + 1
                continue
            if run_start >= 0:
                take = min((run_end - run_start) * B, rem)
                if take > 0:
                    self.read_host_tile(
                        layer, row, run_start * B, take,
                        dst_k[off : off + take], dst_v[off : off + take],
                    )
                    off += take
                    rem -= take
            run_start, run_end = b, b + 1
        if run_start >= 0 and rem > 0:
            take = min((run_end - run_start) * B, rem)
            if take > 0:
                self.read_host_tile(
                    layer, row, run_start * B, take,
                    dst_k[off : off + take], dst_v[off : off + take],
                )
                off += take
        if off != n_tok:
            raise RuntimeError(f"read_host_blocks wrote {off} tokens, expected {n_tok}")

    @torch.no_grad()
    def seed_resident_from_host(self, row: int, S: int) -> None:
        """Seed row `row`'s bound W resident GPU pages directly from the host tier after streaming prefill.

        Slot assignment matches `commit_prefill_layer` identically; any unused tail positions in a
        partial final block are explicitly zeroed so GPU pages match non-streaming prefill.
        """
        cfg = self.cfg
        B, H = cfg.block_size, self.head_num
        if S <= 0:
            raise ValueError("empty prefill")
        if S > cfg.max_seq_len:
            raise ValueError(f"seq_len {S} exceeds max_seq_len {cfg.max_seq_len}")
        if not self.is_row_bound(row):
            raise RuntimeError(f"row {row} must be bound to W physical pages before seed_resident_from_host")

        nb = (S + B - 1) // B
        last_blk = nb - 1
        last_valid = S - last_blk * B

        pairs: list[tuple[int, int]] = []
        if nb <= cfg.resident_blocks:
            local_start = max(cfg.sink_blocks, nb - cfg.local_blocks)
            for b in range(nb):
                if b < cfg.sink_blocks:
                    pairs.append((b, b))
                elif b == last_blk:
                    pairs.append((self.tail_slot, b))
                elif b >= local_start:
                    pairs.append((self._local_slot_for(b), b))
                else:
                    pairs.append((b, b))
        else:
            for b in range(cfg.sink_blocks):
                pairs.append((b, b))
            local_start = nb - cfg.local_blocks
            for b in range(local_start, nb):
                pairs.append((self.tail_slot if b == last_blk else self._local_slot_for(b), b))
            seed_start = max(cfg.sink_blocks, local_start - cfg.sparse_slots)
            for i, b in enumerate(range(seed_start, local_start)):
                pairs.append((cfg.sparse_slot_start + i, b))

        slots = [s for s, _ in pairs]
        blks = [b for _, b in pairs]

        # Zero-copy O(1) permutation of local-ring page IDs so exact unquantized sink & local/tail
        # blocks mirrored during `store_prefill_chunk` land in their canonical decode slots without
        # round-tripping through INT8 host slabs.
        exact_blks: set[int] = set()
        if self._stream_sink_seeded[row]:
            exact_blks.update(range(min(nb, cfg.sink_blocks)))
        lb = cfg.local_blocks
        ring_base = cfg.local_slot_start
        ring_blks = self._stream_ring_blk[row]
        local_range = range(max(cfg.sink_blocks, nb - lb), nb)
        exact_local_blks = [b for b in local_range if ring_blks[b % lb] == b]
        if exact_local_blks:
            old_local_pages = list(self._block_table_host[row][ring_base : cfg.resident_blocks])
            new_local_pages: list[int | None] = [None] * lb
            used_old: set[int] = set()
            for b in exact_local_blks:
                old_rel = b % lb
                tgt_slot = self.tail_slot if b == last_blk else self._local_slot_for(b)
                tgt_rel = tgt_slot - ring_base
                new_local_pages[tgt_rel] = old_local_pages[old_rel]
                used_old.add(old_rel)
            rem_pages = iter(old_local_pages[i] for i in range(lb) if i not in used_old)
            final_local_pages = [p if p is not None else next(rem_pages) for p in new_local_pages]
            self._block_table_host[row][ring_base : cfg.resident_blocks] = final_local_pages
            self.block_table[row, ring_base : cfg.resident_blocks] = torch.tensor(
                final_local_pages, dtype=torch.int64, device=self.device
            )
            exact_blks.update(exact_local_blks)

        self._stream_sink_seeded[row] = False
        self._stream_ring_blk[row] = [-1] * lb

        gather_pairs = [(s, b) for s, b in pairs if b not in exact_blks]
        row_t = torch.tensor([row], dtype=torch.int64, device=self.device)
        slots_t = torch.tensor(slots, dtype=torch.int64, device=self.device)
        blks_t = torch.tensor(blks, dtype=torch.int64, device=self.device)
        if gather_pairs:
            g_slots = torch.tensor([s for s, _ in gather_pairs], dtype=torch.int64, device=self.device)
            g_blks = torch.tensor([b for _, b in gather_pairs], dtype=torch.int64, device=self.device)
            k_gather = len(gather_pairs)
            src_blk = g_blks.view(1, 1, k_gather).expand(1, H, k_gather).contiguous()
            dst_slot = g_slots.view(1, 1, k_gather).expand(1, H, k_gather).contiguous()
            valid = torch.ones((1, H, k_gather), dtype=torch.bool, device=self.device)
        else:
            src_blk = dst_slot = valid = None
        last_slot = last_blk if last_blk < cfg.sink_blocks else self.tail_slot
        last_page = self._page(row, last_slot)
        hs = self._hs(row)

        for l in range(cfg.num_layers):
            self.gpu_to_cpu[l, hs].fill_(-1)
            self.cpu_to_gpu[l, hs].fill_(-1)
            self.last_selected_step[l, hs].zero_()
            if src_blk is not None and dst_slot is not None and valid is not None:
                self.gather_blocks_to_slots(l, row_t, src_blk, dst_slot, valid)
            if last_valid < B:
                self.k_buffer[l][last_page, :, last_valid:].zero_()
                self.v_buffer[l][last_page, :, last_valid:].zero_()
            self.gpu_to_cpu[l, hs, slots_t] = blks_t.unsqueeze(0)
            self.cpu_to_gpu[l, hs, blks_t] = slots_t.unsqueeze(0)

        self._slot_valid_host[row] = [False] * cfg.resident_blocks
        for s in slots:
            self._slot_valid_host[row][s] = True
        self._invalidate_row_pages_cache(row)

    # ------------------------------------------------------------------ persistent prefix cache & NVMe spill
    @torch.no_grad()
    def export_snapshot(
        self,
        row: int,
        *,
        key: str = "",
        model_id: str = "",
        include_resident_exact: bool = True,
        recurrent_state: bytes | None = None,
        align_to_block: bool = False,
        seq_len_override: int | None = None,
    ) -> OasisKVSnapshot:
        """Export a compressed, GPU-independent snapshot of request `row` for DDR5/NVMe prefix
        caching or paused multi-turn session spilling."""
        cfg = self.cfg
        L, H, B, D = cfg.num_layers, self.head_num, cfg.block_size, cfg.head_dim
        L_own = self.owner_layer_num
        live_seq_len = int(self.seq_lens[row])
        raw_seq_len = live_seq_len if seq_len_override is None else int(seq_len_override)
        if raw_seq_len <= 0:
            raise ValueError(f"Cannot export empty row {row} (seq_len={raw_seq_len})")
        if raw_seq_len > cfg.max_seq_len:
            raise ValueError(f"Row {row} seq_len ({raw_seq_len}) exceeds max_seq_len ({cfg.max_seq_len})")
        if seq_len_override is not None and raw_seq_len > live_seq_len:
            raise ValueError(f"seq_len_override ({raw_seq_len}) exceeds row {row} live seq_len ({live_seq_len})")

        export_seq_len = (raw_seq_len // B) * B if align_to_block else raw_seq_len
        if export_seq_len <= 0:
            raise ValueError(
                f"Cannot export block-aligned prefix for row {row}: seq_len ({raw_seq_len}) < block_size ({B})"
            )
        nb = (export_seq_len + B - 1) // B
        is_exact_live_len = export_seq_len == live_seq_len
        has_host_scales = cfg.pcie_quant in ("int8", "wht_int4")
        if cfg.pcie_quant == "wht_int4":
            host_dtype = torch.uint8
            host_dim = D // 2
        elif cfg.pcie_quant == "int8":
            host_dtype = torch.int8
            host_dim = D
        else:
            host_dtype = cfg.kv_dtype
            host_dim = D

        # Ensure any unflushed live decode tail block (and its index entry) is flushed to host
        # before snapshotting host slabs, without mutating live decode positions/tables.
        hs = self._hs(row)
        if self.is_row_bound(row):
            tail_blk = (live_seq_len - 1) // B
            if tail_blk < nb:
                tail_slot = tail_blk if tail_blk < cfg.sink_blocks else self.tail_slot
                sphere_row_t = (
                    torch.tensor([row], dtype=torch.int64, device=self.device)
                    if cfg.index_quant == "sphere_int4"
                    else None
                )
                sphere_blk_t = (
                    torch.tensor([tail_blk], dtype=torch.int64, device=self.device)
                    if cfg.index_quant == "sphere_int4"
                    else None
                )
                for c_l, l in enumerate(self.owner_layers):
                    self._flush_slot_to_host(l, row, tail_slot, tail_blk)
                    if cfg.index_quant == "sphere_int4":
                        assert (
                            self.sphere_packed is not None
                            and self.sphere_scale is not None
                            and self.sphere_radii is not None
                            and self.sphere_signs is not None
                            and sphere_row_t is not None
                            and sphere_blk_t is not None
                        )
                        tail_page = self._page(row, tail_slot)
                        sphere_seal_single_blocks(
                            self.k_buffer[l][tail_page].unsqueeze(0),
                            self.sphere_packed[c_l],
                            self.sphere_scale[c_l],
                            self.sphere_radii[c_l],
                            sphere_row_t,
                            sphere_blk_t,
                            self.sphere_signs,
                            cfg.resolved_sphere_rope_dim,
                        )
                    elif self.k_min_scale is not None and self.k_max_scale is not None:
                        assert self._tail_k_min is not None and self._tail_k_max is not None
                        assert self.k_min is not None and self.k_max is not None
                        qmn, smn, qmx, smx = _quantize_index_int8(self._tail_k_min[c_l, hs], self._tail_k_max[c_l, hs])
                        self.k_min[c_l, hs, tail_blk] = qmn
                        self.k_min_scale[c_l, hs, tail_blk] = smn
                        self.k_max[c_l, hs, tail_blk] = qmx
                        self.k_max_scale[c_l, hs, tail_blk] = smx

        # Ensure any in-flight GPU->host writes on current stream are visible on CPU.
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

        if not self.lazy_host_slabs:
            assert self.host_k is not None and self.host_v is not None
            host_k = self.host_k[:, row, :, :nb].detach().cpu().contiguous().clone()
            host_v = self.host_v[:, row, :, :nb].detach().cpu().contiguous().clone()
            if has_host_scales:
                assert self.host_k_scale is not None and self.host_v_scale is not None
                host_ks: torch.Tensor | None = self.host_k_scale[:, row, :, :nb].detach().cpu().contiguous().clone()
                host_vs: torch.Tensor | None = self.host_v_scale[:, row, :, :nb].detach().cpu().contiguous().clone()
            else:
                host_ks = None
                host_vs = None
        else:
            host_k = torch.empty((L_own, H, nb, B, host_dim), dtype=host_dtype)
            host_v = torch.empty((L_own, H, nb, B, host_dim), dtype=host_dtype)
            host_ks = torch.empty((L_own, H, nb, B, 1), dtype=torch.float32) if has_host_scales else None
            host_vs = torch.empty((L_own, H, nb, B, 1), dtype=torch.float32) if has_host_scales else None
            c_blk = self.host_chunk_blocks
            shift = self.chunk_blk_shift
            mask = c_blk - 1
            row_chunks = self._row_chunk_slabs[row]
            cur = 0
            while cur < nb:
                c_id = cur >> shift
                c_loc = cur & mask
                take = min(nb - cur, c_blk - c_loc)
                layer_slabs = row_chunks[c_id]
                if layer_slabs is None:
                    raise RuntimeError(f"export_snapshot: row {row} missing host chunk slab c_id={c_id}")
                for c_l in range(L_own):
                    slab = layer_slabs[c_l]
                    host_k[c_l, :, cur : cur + take].copy_(slab.k[:, c_loc : c_loc + take])
                    host_v[c_l, :, cur : cur + take].copy_(slab.v[:, c_loc : c_loc + take])
                    if has_host_scales:
                        assert host_ks is not None and host_vs is not None
                        assert slab.ks is not None and slab.vs is not None
                        host_ks[c_l, :, cur : cur + take].copy_(slab.ks[:, c_loc : c_loc + take])
                        host_vs[c_l, :, cur : cur + take].copy_(slab.vs[:, c_loc : c_loc + take])
                cur += take

        # Zero any trailing padding tokens in an unaligned final exported block so stale data never leaks.
        tail_rem = export_seq_len % B
        if tail_rem > 0:
            host_k[:, :, nb - 1, tail_rem:, :].zero_()
            host_v[:, :, nb - 1, tail_rem:, :].zero_()
            if host_ks is not None and host_vs is not None:
                host_ks[:, :, nb - 1, tail_rem:, :].zero_()
                host_vs[:, :, nb - 1, tail_rem:, :].zero_()

        index_tensors: dict[str, torch.Tensor] = {}
        if cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
            )
            index_tensors["sphere_packed"] = self.sphere_packed[:, row, :, :nb].contiguous().cpu().clone()
            index_tensors["sphere_scale"] = self.sphere_scale[:, row, :, :nb].contiguous().cpu().clone()
            index_tensors["sphere_radii"] = self.sphere_radii[:, row, :, :nb].contiguous().cpu().clone()
        elif cfg.index_quant == "int8":
            assert (
                self.k_min is not None
                and self.k_max is not None
                and self.k_min_scale is not None
                and self.k_max_scale is not None
                and self._tail_k_min is not None
                and self._tail_k_max is not None
            )
            k_min_exp = self.k_min[:, hs, :nb].contiguous().cpu().clone()
            k_max_exp = self.k_max[:, hs, :nb].contiguous().cpu().clone()
            k_min_sc_exp = self.k_min_scale[:, hs, :nb].contiguous().cpu().clone()
            k_max_sc_exp = self.k_max_scale[:, hs, :nb].contiguous().cpu().clone()
            index_tensors["k_min"] = k_min_exp
            index_tensors["k_max"] = k_max_exp
            index_tensors["k_min_scale"] = k_min_sc_exp
            index_tensors["k_max_scale"] = k_max_sc_exp
            if is_exact_live_len:
                index_tensors["tail_k_min"] = self._tail_k_min[:, hs].contiguous().cpu().clone()
                index_tensors["tail_k_max"] = self._tail_k_max[:, hs].contiguous().cpu().clone()
            else:
                # Truncated/aligned export: derive FP32 tail stats for block `nb - 1` so subsequent
                # `begin_new_block` re-sealing never overwrites block `nb - 1` with dropped-block bounds.
                index_tensors["tail_k_min"] = (
                    k_min_exp[:, :, nb - 1].float() * k_min_sc_exp[:, :, nb - 1].float()
                ).contiguous()
                index_tensors["tail_k_max"] = (
                    k_max_exp[:, :, nb - 1].float() * k_max_sc_exp[:, :, nb - 1].float()
                ).contiguous()
        else:
            assert self.k_min is not None and self.k_max is not None
            index_tensors["k_min"] = self.k_min[:, hs, :nb].contiguous().cpu().clone()
            index_tensors["k_max"] = self.k_max[:, hs, :nb].contiguous().cpu().clone()

        resident_exact: dict[str, torch.Tensor] | None = None
        resident_meta: dict[str, Any] | None = None
        if include_resident_exact and is_exact_live_len and self.is_row_bound(row):
            W = cfg.resident_blocks
            pages_t = self.block_table[row, :W]
            hot_k = torch.stack([self.k_buffer[l][pages_t].contiguous().cpu() for l in range(L)], dim=0)
            hot_v = torch.stack([self.v_buffer[l][pages_t].contiguous().cpu() for l in range(L)], dim=0)
            g2c_cpu = self.gpu_to_cpu[:, hs, :W].contiguous().cpu().clone()
            # Derive per-(layer, slot, head) validity directly from `gpu_to_cpu >= 0` (sparse admission
            # updates `gpu_to_cpu` on GPU without touching `_slot_valid_host`), and mask in-place so
            # valid sparse slots are never erased and unassigned per-head slots never leak stale KV.
            valid_lsh = (g2c_cpu >= 0).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # [L, W, H, 1, 1]
            hot_k.masked_fill_(~valid_lsh, 0)
            hot_v.masked_fill_(~valid_lsh, 0)
            slot_valid_list = [
                bool(self._slot_valid_host[row][s] or bool((g2c_cpu[:, :, s] >= 0).any().item()))
                for s in range(W)
            ]
            if tail_rem > 0:
                tail_blk = (live_seq_len - 1) // B
                t_slot = tail_blk if tail_blk < cfg.sink_blocks else self.tail_slot
                hot_k[:, t_slot, :, tail_rem:, :].zero_()
                hot_v[:, t_slot, :, tail_rem:, :].zero_()
            resident_exact = {
                "hot_k": hot_k,
                "hot_v": hot_v,
                "gpu_to_cpu": g2c_cpu,
                "cpu_to_gpu": self.cpu_to_gpu[:, hs, :nb].contiguous().cpu().clone(),
                "last_selected_step": self.last_selected_step[:, hs, :W].contiguous().cpu().clone(),
            }
            resident_meta = {
                "slot_valid": slot_valid_list,
            }

        sig = build_config_sig(cfg, model_id=model_id)
        if self.has_shared_kv:
            sig["layer_kv_source"] = list(self.layer_kv_source)
        return OasisKVSnapshot(
            key=key,
            seq_len=export_seq_len,
            n_blocks=nb,
            config_sig=sig,
            host_k=host_k,
            host_v=host_v,
            host_k_scale=host_ks,
            host_v_scale=host_vs,
            index_tensors=index_tensors,
            resident_exact=resident_exact,
            resident_meta=resident_meta,
            recurrent_state=recurrent_state,
            kind="prefix" if align_to_block else "session",
        )

    @torch.no_grad()
    def restore_snapshot(
        self,
        row: int,
        snap: OasisKVSnapshot,
        *,
        model_id: str = "",
        pages: Sequence[int] | None = None,
        restore_resident_exact: bool = True,
        seed_resident: bool = True,
    ) -> int:
        """Restore a cached prefix or spilled session into request `row`.

        Only the compressed block index and `W` resident GPU pages are uploaded to VRAM; the full
        KV cache stays in host RAM. Returns the restored `seq_len` so the caller can immediately
        decode or stream-extend remaining suffix tokens starting at `p = restored_seq_len`.
        """
        cfg = self.cfg
        L, H, B, D = cfg.num_layers, self.head_num, cfg.block_size, cfg.head_dim
        L_own = self.owner_layer_num
        expected_sig = build_config_sig(cfg, model_id=model_id)
        if self.has_shared_kv:
            expected_sig["layer_kv_source"] = list(self.layer_kv_source)
        snap.validate_compatible(expected_sig)
        if snap.seq_len > cfg.max_seq_len:
            raise ValueError(f"Snapshot seq_len ({snap.seq_len}) exceeds pool max_seq_len ({cfg.max_seq_len})")
        nb = (snap.seq_len + B - 1) // B
        if snap.n_blocks != nb:
            raise ValueError(f"Snapshot n_blocks ({snap.n_blocks}) != ceil(seq_len/B) ({nb})")

        if pages is not None:
            self.bind_request(row, pages)

        # Validate exact tensor shapes before mutating row state.
        has_host_scales = cfg.pcie_quant in ("int8", "wht_int4")
        host_dim = D // 2 if cfg.pcie_quant == "wht_int4" else D
        exp_kv_shape = (L_own, H, nb, B, host_dim)
        if tuple(snap.host_k.shape) != exp_kv_shape or tuple(snap.host_v.shape) != exp_kv_shape:
            raise ValueError(
                f"Snapshot host_k/host_v shape mismatch: got {tuple(snap.host_k.shape)}/{tuple(snap.host_v.shape)}, "
                f"expected {exp_kv_shape}"
            )
        if has_host_scales:
            exp_sc_shape = (L_own, H, nb, B, 1)
            if (
                snap.host_k_scale is None
                or snap.host_v_scale is None
                or tuple(snap.host_k_scale.shape) != exp_sc_shape
                or tuple(snap.host_v_scale.shape) != exp_sc_shape
            ):
                raise ValueError(f"Snapshot host scales missing or wrong shape (expected {exp_sc_shape})")

        # Ensure any prior async GPU work referencing row's slabs has finished before CPU writes.
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

        hs = self._hs(row)
        self.gpu_to_cpu[:, hs].fill_(-1)
        self.cpu_to_gpu[:, hs].fill_(-1)
        self.last_selected_step[:, hs].zero_()
        self.seq_lens[row] = 0
        self._stream_sink_seeded[row] = False
        self._stream_ring_blk[row] = [-1] * cfg.local_blocks
        self._slot_valid_host[row] = [False] * cfg.resident_blocks

        if not self.lazy_host_slabs:
            assert self.host_k is not None and self.host_v is not None
            self.host_k[:, row, :, :nb].copy_(snap.host_k)
            self.host_v[:, row, :, :nb].copy_(snap.host_v)
            if has_host_scales:
                assert self.host_k_scale is not None and self.host_v_scale is not None
                assert snap.host_k_scale is not None and snap.host_v_scale is not None
                self.host_k_scale[:, row, :, :nb].copy_(snap.host_k_scale)
                self.host_v_scale[:, row, :, :nb].copy_(snap.host_v_scale)
        else:
            # Release any stale chunks beyond `needed_chunks` if restoring into a reused row.
            c_blk = self.host_chunk_blocks
            needed_chunks = (nb + c_blk - 1) // c_blk
            row_chunks = self._row_chunk_slabs[row]
            stale_slabs: list[_HostSlab] = []
            stale_cids: list[int] = []
            for c_id in range(needed_chunks, self.num_chunks):
                if row_chunks[c_id] is not None:
                    stale_slabs.extend(row_chunks[c_id])  # type: ignore[arg-type]
                    row_chunks[c_id] = None
                    stale_cids.append(c_id)
            if stale_slabs:
                assert self.slab_allocator is not None
                self.slab_allocator.free(stale_slabs)
                self._upload_chunk_ptrs(row, stale_cids[0], stale_cids[-1] + 1)

            self.ensure_host_chunks_for_range(row, 0, nb)
            shift = self.chunk_blk_shift
            mask = c_blk - 1
            cur = 0
            while cur < nb:
                c_id = cur >> shift
                c_loc = cur & mask
                take = min(nb - cur, c_blk - c_loc)
                layer_slabs = row_chunks[c_id]
                assert layer_slabs is not None
                for c_l in range(L_own):
                    slab = layer_slabs[c_l]
                    slab.k[:, c_loc : c_loc + take].copy_(snap.host_k[c_l, :, cur : cur + take])
                    slab.v[:, c_loc : c_loc + take].copy_(snap.host_v[c_l, :, cur : cur + take])
                    if has_host_scales:
                        assert slab.ks is not None and slab.vs is not None
                        assert snap.host_k_scale is not None and snap.host_v_scale is not None
                        slab.ks[:, c_loc : c_loc + take].copy_(snap.host_k_scale[c_l, :, cur : cur + take])
                        slab.vs[:, c_loc : c_loc + take].copy_(snap.host_v_scale[c_l, :, cur : cur + take])
                cur += take

        # Upload compressed block index to device (zero index recomputation; clear stale tail entries).
        dev = self.device
        idx = snap.index_tensors
        if cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
            )
            if (
                tuple(idx["sphere_packed"].shape) != (L_own, H, nb, D // 2)
                or tuple(idx["sphere_scale"].shape) != (L_own, H, nb)
                or tuple(idx["sphere_radii"].shape) != (L_own, H, nb, 2)
            ):
                raise ValueError("Snapshot SphereIndex tensor shape mismatch")
            self.sphere_packed[:, row, :, nb:].zero_()
            self.sphere_scale[:, row, :, nb:].zero_()
            self.sphere_radii[:, row, :, nb:].zero_()
            self.sphere_packed[:, row, :, :nb].copy_(idx["sphere_packed"].to(dev, non_blocking=True))
            self.sphere_scale[:, row, :, :nb].copy_(idx["sphere_scale"].to(dev, non_blocking=True))
            self.sphere_radii[:, row, :, :nb].copy_(idx["sphere_radii"].to(dev, non_blocking=True))
        elif cfg.index_quant == "int8":
            assert (
                self.k_min is not None
                and self.k_max is not None
                and self.k_min_scale is not None
                and self.k_max_scale is not None
                and self._tail_k_min is not None
                and self._tail_k_max is not None
            )
            if (
                tuple(idx["k_min"].shape) != (L_own, H, nb, D)
                or tuple(idx["k_max"].shape) != (L_own, H, nb, D)
                or tuple(idx["k_min_scale"].shape) != (L_own, H, nb, 1)
                or tuple(idx["k_max_scale"].shape) != (L_own, H, nb, 1)
                or tuple(idx["tail_k_min"].shape) != (L_own, H, D)
                or tuple(idx["tail_k_max"].shape) != (L_own, H, D)
            ):
                raise ValueError("Snapshot INT8 Quest index tensor shape mismatch")
            self.k_min[:, hs, nb:].zero_()
            self.k_max[:, hs, nb:].zero_()
            self.k_min_scale[:, hs, nb:].zero_()
            self.k_max_scale[:, hs, nb:].zero_()
            self.k_min[:, hs, :nb].copy_(idx["k_min"].to(dev, non_blocking=True))
            self.k_max[:, hs, :nb].copy_(idx["k_max"].to(dev, non_blocking=True))
            self.k_min_scale[:, hs, :nb].copy_(idx["k_min_scale"].to(dev, non_blocking=True))
            self.k_max_scale[:, hs, :nb].copy_(idx["k_max_scale"].to(dev, non_blocking=True))
            self._tail_k_min[:, hs].copy_(idx["tail_k_min"].to(dev, non_blocking=True))
            self._tail_k_max[:, hs].copy_(idx["tail_k_max"].to(dev, non_blocking=True))
        else:
            assert self.k_min is not None and self.k_max is not None
            if tuple(idx["k_min"].shape) != (L_own, H, nb, D) or tuple(idx["k_max"].shape) != (L_own, H, nb, D):
                raise ValueError("Snapshot Quest index tensor shape mismatch")
            self.k_min[:, hs, nb:].zero_()
            self.k_max[:, hs, nb:].zero_()
            self.k_min[:, hs, :nb].copy_(idx["k_min"].to(dev, non_blocking=True))
            self.k_max[:, hs, :nb].copy_(idx["k_max"].to(dev, non_blocking=True))

        # Restore or seed the W-page GPU working set.
        if restore_resident_exact and snap.resident_exact is not None and self.is_row_bound(row):
            W = cfg.resident_blocks
            res = snap.resident_exact
            pages_t = self.block_table[row, :W]
            for l in range(L):
                self.k_buffer[l][pages_t] = res["hot_k"][l].to(dev, non_blocking=True)
                self.v_buffer[l][pages_t] = res["hot_v"][l].to(dev, non_blocking=True)
            self.gpu_to_cpu[:, hs, :W].copy_(res["gpu_to_cpu"].to(dev, non_blocking=True))
            self.cpu_to_gpu[:, hs, :nb].copy_(res["cpu_to_gpu"].to(dev, non_blocking=True))
            self.last_selected_step[:, hs, :W].copy_(res["last_selected_step"].to(dev, non_blocking=True))
            if snap.resident_meta is not None:
                sv = snap.resident_meta.get("slot_valid")
                if sv is not None and len(sv) == W:
                    self._slot_valid_host[row] = [bool(x) for x in sv]
                else:
                    self._slot_valid_host[row] = [
                        bool((self.gpu_to_cpu[0, hs, s] >= 0).any().item()) for s in range(W)
                    ]
            else:
                self._slot_valid_host[row] = [
                    bool((self.gpu_to_cpu[0, hs, s] >= 0).any().item()) for s in range(W)
                ]
            self.seq_lens[row] = snap.seq_len
            self._invalidate_row_pages_cache(row)
        elif seed_resident and self.is_row_bound(row):
            self.seed_resident_from_host(row, snap.seq_len)
            self.seq_lens[row] = snap.seq_len
        else:
            self.seq_lens[row] = snap.seq_len
            self._invalidate_row_pages_cache(row)

        return snap.seq_len

    # ------------------------------------------------------------------ decode: block-boundary tail rotation (eager)
    def id_spaces(self) -> dict[str, Any]:
        """Match SGLang RunnerIds non-translating KV pool contract."""
        try:
            from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind

            return {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        except ImportError:
            return {"full": None}

    @torch.no_grad()
    def begin_new_blocks(self, row_blk_pairs: Sequence[tuple[int, int]]) -> None:
        """Batched block-boundary flush, tail->ring rotation, zeroing, INT8 index seal, and rebind.

        Sparse crossing rows execute in 1 fused CUDA kernel launch per layer (zero per-row host
        quantization loops, zero length-M table copies). Dense crossing rows fall back to
        `begin_new_block` to preserve sparse-slot preservation of displaced ring blocks.
        """
        if not row_blk_pairs:
            return
        cfg = self.cfg
        if self.lazy_host_slabs:
            c_blk = self.host_chunk_blocks
            for row, blk in row_blk_pairs:
                r_i, b_i = int(row), int(blk)
                if b_i > 0:
                    prev_c = (b_i - 1) // c_blk
                    assert self._row_chunk_slabs[r_i][prev_c] is not None, (
                        f"begin_new_blocks: flushed chunk ({r_i}, {prev_c}) is not allocated (would write dummy_slab)"
                    )
                self.ensure_host_chunk(r_i, b_i // c_blk)
        row_ids = [int(r) for r, _ in row_blk_pairs]
        if len(set(row_ids)) != len(row_ids):
            # Duplicate row in one call: execute sequentially in exact caller order.
            for row, blk in row_blk_pairs:
                self.begin_new_block(int(row), int(blk))
            return

        sparse_ops: list[tuple[int, int]] = []
        fallback_ops: list[tuple[int, int]] = []
        can_fuse = (
            not self.has_shared_kv
            and cfg.pcie_quant != "wht_int4"
            and self._uva_ext is not None
            and self.device.type == "cuda"
            and cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        for row, blk in row_blk_pairs:
            row_i, blk_i = int(row), int(blk)
            if can_fuse and self.num_blocks(row_i) > cfg.resident_blocks and blk_i > 0:
                sparse_ops.append((row_i, blk_i))
            else:
                fallback_ops.append((row_i, blk_i))

        for row_i, blk_i in fallback_ops:
            self.begin_new_block(row_i, blk_i)

        if not sparse_ops:
            return

        n = len(sparse_ops)
        ring_idx = self._boundary_ops_ring_idx
        self._boundary_ops_ring_idx = (ring_idx + 1) & 3
        if self._boundary_ops_events and self._boundary_ops_event_recorded[ring_idx]:
            ev = self._boundary_ops_events[ring_idx]
            if not ev.query():
                ev.synchronize()
        r_list: list[int] = []
        pp_list: list[int] = []
        pb_list: list[int] = []
        rp_list: list[int] = []
        rs_list: list[int] = []
        np_list: list[int] = []
        ns_list: list[int] = []
        nb_list: list[int] = []
        for row_i, blk_i in sparse_ops:
            prev_blk = blk_i - 1
            prev_slot = prev_blk if prev_blk < cfg.sink_blocks else self.tail_slot
            prev_page = self._page(row_i, prev_slot)
            new_slot = blk_i if blk_i < cfg.sink_blocks else self.tail_slot
            new_page = self._page(row_i, new_slot)
            if new_slot == self.tail_slot and prev_blk >= cfg.sink_blocks and cfg.local_blocks > 1:
                ring_slot = self._local_slot_for(prev_blk)
                ring_page = self._page(row_i, ring_slot)
            else:
                ring_slot = -1
                ring_page = 0
            r_list.append(row_i)
            pp_list.append(prev_page)
            pb_list.append(prev_blk)
            rp_list.append(ring_page)
            rs_list.append(ring_slot)
            np_list.append(new_page)
            ns_list.append(new_slot)
            nb_list.append(blk_i)
            if ring_slot >= 0 and not self._slot_valid_host[row_i][ring_slot]:
                self._slot_valid_host[row_i][ring_slot] = True
                self._invalidate_row_pages_cache(row_i)
            if not self._slot_valid_host[row_i][new_slot]:
                self._slot_valid_host[row_i][new_slot] = True
                self._invalidate_row_pages_cache(row_i)

        ops_np = self._boundary_ops_ring_np[ring_idx][: 8 * n].reshape(8, n)
        ops_np[0] = r_list
        ops_np[1] = pp_list
        ops_np[2] = pb_list
        ops_np[3] = rp_list
        ops_np[4] = rs_list
        ops_np[5] = np_list
        ops_np[6] = ns_list
        ops_np[7] = nb_list

        ops_dev_flat = self._boundary_ops_dev[: 8 * n]
        ops_dev_flat.copy_(self._boundary_ops_ring[ring_idx][: 8 * n], non_blocking=True)
        if self._boundary_ops_events:
            self._boundary_ops_events[ring_idx].record()
            self._boundary_ops_event_recorded[ring_idx] = True
        ops_dev = ops_dev_flat.view(8, n)
        op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot, op_new_page, op_new_slot, op_new_blk = (
            ops_dev[0], ops_dev[1], ops_dev[2], ops_dev[3], ops_dev[4], ops_dev[5], ops_dev[6], ops_dev[7]
        )
        # Seal completed prev_blk BEFORE flush_rotate_zero_rebind zeroes new_page (which aliases prev_page on tail).
        if cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            rope_dim = cfg.resolved_sphere_rope_dim
            for l in range(cfg.num_layers):
                k_hot = self.k_buffer[l].index_select(0, op_prev_page)
                sphere_seal_single_blocks(
                    k_hot,
                    self.sphere_packed[l],
                    self.sphere_scale[l],
                    self.sphere_radii[l],
                    op_rows,
                    op_prev_blk,
                    self.sphere_signs,
                    rope_dim,
                )
        pcie_int8 = cfg.pcie_quant == "int8"
        seal_i8 = self.k_min_scale is not None
        assert self._uva_ext is not None
        if self.lazy_host_slabs:
            assert self.host_chunk_ptrs is not None and self.slab_allocator is not None
            for row_i, blk_i in sparse_ops:
                prev_c = (blk_i - 1) >> self.chunk_blk_shift
                assert self._row_chunk_slabs[row_i][prev_c] is not None, (
                    f"begin_new_blocks: flushed chunk ({row_i}, {prev_c}) is not allocated (would write dummy_slab)"
                )
            if (
                hasattr(self._uva_ext, "flush_rotate_zero_rebind_paged_hnd_all_layers_chunked")
                and self._k_buf_ptrs_dev is not None
                and self._v_buf_ptrs_dev is not None
            ):
                self._uva_ext.flush_rotate_zero_rebind_paged_hnd_all_layers_chunked(
                    self._k_buf_ptrs_dev,
                    self._v_buf_ptrs_dev,
                    self.host_chunk_ptrs,
                    self.chunk_blk_shift,
                    self.slab_allocator.off_v,
                    self.slab_allocator.off_ks,
                    self.slab_allocator.off_vs,
                    self.gpu_to_cpu,
                    self.cpu_to_gpu,
                    op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
                    op_new_page, op_new_slot, op_new_blk,
                    num_pages_plus_1=self.num_pages + 1,
                    num_kv_heads=self.head_num,
                    block_size=cfg.block_size,
                    head_dim=self.head_dim,
                    kv_dtype=cfg.kv_dtype,
                    pcie_int8=pcie_int8,
                    tail_k_min_all=self._tail_k_min if seal_i8 else None,
                    tail_k_max_all=self._tail_k_max if seal_i8 else None,
                    idx_k_min_all=self.k_min if seal_i8 else None,
                    idx_k_max_all=self.k_max if seal_i8 else None,
                    idx_k_min_scale_all=self.k_min_scale if seal_i8 else None,
                    idx_k_max_scale_all=self.k_max_scale if seal_i8 else None,
                )
                return
            for l in range(cfg.num_layers):
                self._uva_ext.flush_rotate_zero_rebind_paged_hnd_chunked(
                    self.k_buffer[l],
                    self.v_buffer[l],
                    self.host_chunk_ptrs[l],
                    self.chunk_blk_shift,
                    self.slab_allocator.off_v,
                    self.slab_allocator.off_ks,
                    self.slab_allocator.off_vs,
                    self.gpu_to_cpu[l],
                    self.cpu_to_gpu[l],
                    op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
                    op_new_page, op_new_slot, op_new_blk,
                    pcie_int8=pcie_int8,
                    tail_k_min_layer=self._tail_k_min[l] if seal_i8 else None,
                    tail_k_max_layer=self._tail_k_max[l] if seal_i8 else None,
                    idx_k_min_layer=self.k_min[l] if seal_i8 else None,
                    idx_k_max_layer=self.k_max[l] if seal_i8 else None,
                    idx_k_min_scale_layer=self.k_min_scale[l] if seal_i8 else None,
                    idx_k_max_scale_layer=self.k_max_scale[l] if seal_i8 else None,
                )
            return
        if (
            hasattr(self._uva_ext, "flush_rotate_zero_rebind_paged_hnd_all_layers")
            and self._k_buf_ptrs_dev is not None
            and self._v_buf_ptrs_dev is not None
            and self._host_k_ptrs_dev is not None
            and self._host_v_ptrs_dev is not None
            and (not pcie_int8 or (self._host_ks_ptrs_dev is not None and self._host_vs_ptrs_dev is not None))
        ):
            self._uva_ext.flush_rotate_zero_rebind_paged_hnd_all_layers(
                self._k_buf_ptrs_dev,
                self._v_buf_ptrs_dev,
                self._host_k_ptrs_dev,
                self._host_v_ptrs_dev,
                self._host_ks_ptrs_dev if pcie_int8 else None,
                self._host_vs_ptrs_dev if pcie_int8 else None,
                self.gpu_to_cpu,
                self.cpu_to_gpu,
                op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
                op_new_page, op_new_slot, op_new_blk,
                num_pages_plus_1=self.num_pages + 1,
                num_kv_heads=self.head_num,
                block_size=cfg.block_size,
                head_dim=self.head_dim,
                kv_dtype=cfg.kv_dtype,
                pcie_int8=pcie_int8,
                tail_k_min_all=self._tail_k_min if seal_i8 else None,
                tail_k_max_all=self._tail_k_max if seal_i8 else None,
                idx_k_min_all=self.k_min if seal_i8 else None,
                idx_k_max_all=self.k_max if seal_i8 else None,
                idx_k_min_scale_all=self.k_min_scale if seal_i8 else None,
                idx_k_max_scale_all=self.k_max_scale if seal_i8 else None,
            )
            return
        for l in range(cfg.num_layers):
            self._uva_ext.flush_rotate_zero_rebind_paged_hnd(
                self.k_buffer[l],
                self.v_buffer[l],
                self._host_k_dev_ptrs[l],
                self._host_v_dev_ptrs[l],
                self._host_ks_dev_ptrs[l] if pcie_int8 else 0,
                self._host_vs_dev_ptrs[l] if pcie_int8 else 0,
                self.gpu_to_cpu[l],
                self.cpu_to_gpu[l],
                op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
                op_new_page, op_new_slot, op_new_blk,
                pcie_int8=pcie_int8,
                tail_k_min_layer=self._tail_k_min[l] if seal_i8 else None,
                tail_k_max_layer=self._tail_k_max[l] if seal_i8 else None,
                idx_k_min_layer=self.k_min[l] if seal_i8 else None,
                idx_k_max_layer=self.k_max[l] if seal_i8 else None,
                idx_k_min_scale_layer=self.k_min_scale[l] if seal_i8 else None,
                idx_k_max_scale_layer=self.k_max_scale[l] if seal_i8 else None,
            )

    @torch.no_grad()
    def begin_new_block(self, row: int, blk: int) -> None:
        """Flush the finished tail block to host, rotate it into the local ring, bind a fresh tail.

        Called out-of-graph (host knows seq_lens) when the next token starts block `blk`.
        Mirrors `TieredKVPool.prepare_new_tail_block` + its end-of-block flush.
        """
        cfg = self.cfg
        if self.lazy_host_slabs:
            c_blk = self.host_chunk_blocks
            if blk > 0:
                self.ensure_host_chunk(row, (blk - 1) // c_blk)
            self.ensure_host_chunk(row, blk // c_blk)
        hs = self._hs(row)
        h0 = hs.start
        n_before = self.num_blocks(row)
        dense = n_before <= cfg.resident_blocks
        sphere_row_t = (
            torch.tensor([row], dtype=torch.int64, device=self.device)
            if cfg.index_quant == "sphere_int4" and blk > 0
            else None
        )
        sphere_prev_t = (
            torch.tensor([blk - 1], dtype=torch.int64, device=self.device)
            if cfg.index_quant == "sphere_int4" and blk > 0
            else None
        )
        for l in range(cfg.num_layers):
            if blk > 0 and not self.is_shared_layer[l]:
                c_l = self._layer_to_compact[l]
                prev = blk - 1
                prev_slot = prev if prev < cfg.sink_blocks else self.tail_slot
                self._flush_slot_to_host(l, row, prev_slot, prev)
                if cfg.index_quant == "sphere_int4":
                    assert (
                        self.sphere_packed is not None
                        and self.sphere_scale is not None
                        and self.sphere_radii is not None
                        and self.sphere_signs is not None
                        and sphere_row_t is not None
                        and sphere_prev_t is not None
                    )
                    prev_page = self._page(row, prev_slot)
                    sphere_seal_single_blocks(
                        self.k_buffer[l][prev_page].unsqueeze(0),
                        self.sphere_packed[c_l],
                        self.sphere_scale[c_l],
                        self.sphere_radii[c_l],
                        sphere_row_t,
                        sphere_prev_t,
                        self.sphere_signs,
                        cfg.resolved_sphere_rope_dim,
                    )
                elif self.k_min_scale is not None and self.k_max_scale is not None:
                    assert self._tail_k_min is not None and self._tail_k_max is not None
                    qmn, smn, qmx, smx = _quantize_index_int8(self._tail_k_min[c_l, hs], self._tail_k_max[c_l, hs])
                    self.k_min[c_l, hs, prev] = qmn
                    self.k_min_scale[c_l, hs, prev] = smn
                    self.k_max[c_l, hs, prev] = qmx
                    self.k_max_scale[c_l, hs, prev] = smx
            slot = blk if blk < cfg.sink_blocks else self.tail_slot
            if slot == self.tail_slot:
                prev_tail = (blk - 1) if blk > cfg.sink_blocks else -1
                if prev_tail >= cfg.sink_blocks and cfg.local_blocks > 1:
                    ring = self._local_slot_for(prev_tail)
                    ring_page = self._page(row, ring)
                    if dense:
                        displaced = int(self.gpu_to_cpu[l, h0, ring].item())
                        if displaced >= 0:
                            sparse_row = self.gpu_to_cpu[l, h0, cfg.sparse_slot_start : cfg.sparse_slot_end]
                            empties = (sparse_row < 0).nonzero(as_tuple=False)
                            if empties.numel() > 0:
                                dst = cfg.sparse_slot_start + int(empties[0].item())
                                dst_page = self._page(row, dst)
                                self.k_buffer[l][dst_page].copy_(self.k_buffer[l][ring_page])
                                self.v_buffer[l][dst_page].copy_(self.v_buffer[l][ring_page])
                                self._bind_slot_all_heads(l, row, dst, displaced)
                    tail_page = self._page(row, self.tail_slot)
                    self.k_buffer[l][ring_page].copy_(self.k_buffer[l][tail_page])
                    self.v_buffer[l][ring_page].copy_(self.v_buffer[l][tail_page])
                    self._bind_slot_all_heads(l, row, ring, prev_tail)
                elif prev_tail >= cfg.sink_blocks and cfg.local_blocks == 1 and dense:
                    # Preserve committed tail page into an empty sparse slot while still in dense regime
                    sparse_row = self.gpu_to_cpu[l, h0, cfg.sparse_slot_start : cfg.sparse_slot_end]
                    empties = (sparse_row < 0).nonzero(as_tuple=False)
                    if empties.numel() > 0:
                        dst = cfg.sparse_slot_start + int(empties[0].item())
                        dst_page = self._page(row, dst)
                        tail_page = self._page(row, self.tail_slot)
                        self.k_buffer[l][dst_page].copy_(self.k_buffer[l][tail_page])
                        self.v_buffer[l][dst_page].copy_(self.v_buffer[l][tail_page])
                        self._bind_slot_all_heads(l, row, dst, prev_tail)
            page = self._page(row, slot)
            self.k_buffer[l][page].zero_()
            self.v_buffer[l][page].zero_()
            self._bind_slot_all_heads(l, row, slot, blk)

    # ------------------------------------------------------------------ decode: graph-safe token append
    @torch.no_grad()
    def append_decode_tokens(
        self, layer: int, rows: torch.Tensor, positions: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> None:
        """CUDA-Graph-safe append of one token per row at `positions` (static shapes, zero sync).

        `rows`/`positions` are `(bs,)` int64 on device; `k`/`v` are `(bs, H, D)`. Block-boundary
        rotation must already have run (`begin_new_block`). Padding entries use the dummy row.
        """
        if self.is_shared_layer[layer]:
            raise ValueError(
                f"append_decode_tokens called on shared-KV layer {layer} (owner is {self.layer_kv_source[layer]})"
            )
        c_l = self._layer_to_compact[layer]
        deps = self.shared_dependents[layer]
        cfg = self.cfg
        H = self.head_num
        B = cfg.block_size
        if self._uva_ext is not None and cfg.index_quant != "sphere_int4":
            if self._tail_k_min is not None and self._tail_k_max is not None:
                self._uva_ext.append_decode_paged_hnd_tail_f32(
                    self.k_buffer[layer],
                    self.v_buffer[layer],
                    self._tail_k_min[c_l],
                    self._tail_k_max[c_l],
                    self.block_table,
                    k,
                    v,
                    rows,
                    positions,
                    cfg.sink_blocks,
                    self.tail_slot,
                    cfg.max_blocks,
                )
            else:
                assert self.k_min is not None and self.k_max is not None
                self._uva_ext.append_decode_paged_hnd(
                    self.k_buffer[layer],
                    self.v_buffer[layer],
                    self.k_min[c_l],
                    self.k_max[c_l],
                    self.block_table,
                    k,
                    v,
                    rows,
                    positions,
                    cfg.sink_blocks,
                    self.tail_slot,
                )
            if deps:
                blk = positions // B
                off = positions % B
                slot = torch.where(blk < cfg.sink_blocks, blk, torch.full_like(blk, self.tail_slot))
                page = self.block_table[rows, slot]
                kd = k.reshape(-1, H, self.head_dim).to(cfg.kv_dtype)
                vd = v.reshape(-1, H, self.head_dim).to(cfg.kv_dtype)
                h = self._h_arange[None, :]
                for dep in deps:
                    self.k_buffer[dep][page[:, None], h, off[:, None]] = kd
                    self.v_buffer[dep][page[:, None], h, off[:, None]] = vd
            return
        blk = positions // B
        off = positions % B
        slot = torch.where(blk < cfg.sink_blocks, blk, torch.full_like(blk, self.tail_slot))
        page = self.block_table[rows, slot]
        kd = k.reshape(-1, H, self.head_dim).to(cfg.kv_dtype)
        vd = v.reshape(-1, H, self.head_dim).to(cfg.kv_dtype)
        h = self._h_arange[None, :]
        self.k_buffer[layer][page[:, None], h, off[:, None]] = kd
        self.v_buffer[layer][page[:, None], h, off[:, None]] = vd
        for dep in deps:
            self.k_buffer[dep][page[:, None], h, off[:, None]] = kd
            self.v_buffer[dep][page[:, None], h, off[:, None]] = vd
        if cfg.index_quant == "sphere_int4":
            return

        rh = rows[:, None] * H + h  # (bs, H)
        first = (off == 0)[:, None, None]
        if self._tail_k_min is not None and self._tail_k_max is not None:
            kf = kd.float()
            old_min = self._tail_k_min[c_l][rh]
            old_max = self._tail_k_max[c_l][rh]
            self._tail_k_min[c_l][rh] = torch.where(first, kf, torch.minimum(old_min, kf))
            self._tail_k_max[c_l][rh] = torch.where(first, kf, torch.maximum(old_max, kf))
        else:
            assert self.k_min is not None and self.k_max is not None
            b2 = blk[:, None].expand_as(rh)
            old_min = self.k_min[c_l][rh, b2]
            old_max = self.k_max[c_l][rh, b2]
            self.k_min[c_l][rh, b2] = torch.where(first, kd, torch.minimum(old_min, kd))
            self.k_max[c_l][rh, b2] = torch.where(first, kd, torch.maximum(old_max, kd))

    @torch.no_grad()
    def append_spec_segments(
        self,
        spec_k: torch.Tensor,
        spec_v: torch.Tensor,
        seg_rows: Sequence[int],
        seg_pos0: Sequence[int],
        seg_t0: Sequence[int],
        seg_cnt: Sequence[int],
        *,
        seg_rows_dev: torch.Tensor | None = None,
        seg_pos0_dev: torch.Tensor | None = None,
        seg_t0_dev: torch.Tensor | None = None,
        seg_cnt_dev: torch.Tensor | None = None,
    ) -> None:
        """Commit a batch of within-block contiguous speculative segments across ALL layers in 1 launch.

        Each entry `i` commits `seg_cnt[i]` tokens `[seg_t0[i] .. seg_t0[i] + seg_cnt[i] - 1]` for
        `seg_rows[i]` starting at sequence position `seg_pos0[i]`, guaranteed not to cross a block
        boundary (`(seg_pos0[i] % B) + seg_cnt[i] <= B`) and with distinct rows.
        """
        n = len(seg_rows)
        if n == 0:
            return
        cfg = self.cfg
        if (
            not self.has_shared_kv
            and cfg.index_quant != "sphere_int4"
            and self._uva_ext is not None
            and hasattr(self._uva_ext, "append_spec_tokens_paged_hnd")
            and cfg.kv_dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            k_ptrs = self._k_buf_ptrs_dev
            v_ptrs = self._v_buf_ptrs_dev
            if k_ptrs is None or v_ptrs is None:
                k_ptrs = torch.tensor(
                    [ctypes.c_int64(int(t.data_ptr())).value for t in self.k_buffer],
                    dtype=torch.int64,
                    device=self.device,
                )
                v_ptrs = torch.tensor(
                    [ctypes.c_int64(int(t.data_ptr())).value for t in self.v_buffer],
                    dtype=torch.int64,
                    device=self.device,
                )
            r_dev = seg_rows_dev if seg_rows_dev is not None else torch.tensor(seg_rows, dtype=torch.int64, device=self.device)
            p_dev = seg_pos0_dev if seg_pos0_dev is not None else torch.tensor(seg_pos0, dtype=torch.int64, device=self.device)
            t_dev = seg_t0_dev if seg_t0_dev is not None else torch.tensor(seg_t0, dtype=torch.int64, device=self.device)
            c_dev = seg_cnt_dev if seg_cnt_dev is not None else torch.tensor(seg_cnt, dtype=torch.int64, device=self.device)
            tail_f32 = self._tail_k_min is not None and self._tail_k_max is not None
            ext_min = self._tail_k_min if tail_f32 else self.k_min
            ext_max = self._tail_k_max if tail_f32 else self.k_max
            assert ext_min is not None and ext_max is not None
            self._uva_ext.append_spec_tokens_paged_hnd(
                k_ptrs,
                v_ptrs,
                ext_min,
                ext_max,
                self.block_table,
                spec_k,
                spec_v,
                r_dev,
                p_dev,
                t_dev,
                c_dev,
                num_pages_plus_1=self.num_pages + 1,
                block_size=cfg.block_size,
                max_blocks=cfg.max_blocks,
                sink_blocks=cfg.sink_blocks,
                tail_slot=self.tail_slot,
                tail_f32=tail_f32,
            )
            return

        # Vectorized CPU / fallback path: zero temporary `.contiguous()` copies, 1 all-layers reduction per row.
        B = cfg.block_size
        L = cfg.num_layers
        use_tail = self._tail_k_min is not None and self._tail_k_max is not None
        for row, pos0, t0, cnt in zip(seg_rows, seg_pos0, seg_t0, seg_cnt):
            row_i, pos_i, t_i, cnt_i = int(row), int(pos0), int(t0), int(cnt)
            if cnt_i <= 0:
                continue
            blk = pos_i // B
            off0 = pos_i - blk * B
            if off0 + cnt_i > B:
                raise ValueError(f"spec segment crosses block boundary: pos0={pos_i}, cnt={cnt_i}, B={B}")
            slot = blk if blk < cfg.sink_blocks else self.tail_slot
            page = self._page(row_i, slot)
            k_seg = spec_k[:, row_i, t_i : t_i + cnt_i].permute(0, 2, 1, 3)  # (L, H, cnt, D)
            v_seg = spec_v[:, row_i, t_i : t_i + cnt_i].permute(0, 2, 1, 3)
            if k_seg.dtype != cfg.kv_dtype:
                k_seg = k_seg.to(cfg.kv_dtype)
            if v_seg.dtype != cfg.kv_dtype:
                v_seg = v_seg.to(cfg.kv_dtype)
            off_sl = slice(off0, off0 + cnt_i)
            for l in range(L):
                src_l = self.layer_kv_source[l]
                self.k_buffer[l][page, :, off_sl] = k_seg[src_l]
                self.v_buffer[l][page, :, off_sl] = v_seg[src_l]
            if cfg.index_quant == "sphere_int4":
                continue

            owner_idx_t = torch.tensor(self.owner_layers, dtype=torch.int64, device=k_seg.device) if self.has_shared_kv else None
            k_seg_own = k_seg.index_select(0, owner_idx_t) if owner_idx_t is not None else k_seg
            seg_min = k_seg_own.amin(dim=2)  # (L_own, H, D)
            seg_max = k_seg_own.amax(dim=2)
            hs = self._hs(row_i)
            if use_tail:
                assert self._tail_k_min is not None and self._tail_k_max is not None
                smn_f = seg_min.float()
                smx_f = seg_max.float()
                if off0 == 0:
                    self._tail_k_min[:, hs] = smn_f
                    self._tail_k_max[:, hs] = smx_f
                else:
                    self._tail_k_min[:, hs] = torch.minimum(self._tail_k_min[:, hs], smn_f)
                    self._tail_k_max[:, hs] = torch.maximum(self._tail_k_max[:, hs], smx_f)
            else:
                if off0 == 0:
                    self.k_min[:, hs, blk] = seg_min
                    self.k_max[:, hs, blk] = seg_max
                else:
                    self.k_min[:, hs, blk] = torch.minimum(self.k_min[:, hs, blk], seg_min)
                    self.k_max[:, hs, blk] = torch.maximum(self.k_max[:, hs, blk], seg_max)

    # ------------------------------------------------------------------ lookahead: SphereIndex scoring + host -> head slices
    @torch.no_grad()
    def score_blocks(
        self,
        layer: int,
        q: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        active: torch.Tensor,
        out_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CUDA-graph-safe batched SphereIndex INT4 WHT block scoring for lookahead selection.

        Returns `(bs, H_kv, M_max)` float32 scores with inactive rows, dense rows, sink blocks,
        and local/unwritten blocks masked to `-inf` (matching `OasisKVCoordinator.eligibility()`).
        """
        cfg = self.cfg
        if cfg.index_quant != "sphere_int4":
            raise RuntimeError(f"score_blocks requires index_quant='sphere_int4', got {cfg.index_quant!r}")
        assert (
            self.sphere_packed is not None
            and self.sphere_scale is not None
            and self.sphere_radii is not None
            and self.sphere_signs is not None
        )
        M, B = cfg.max_blocks, cfg.block_size
        n = (positions + B) // B
        is_sparse = active & (n > cfg.resident_blocks)
        local_start = (n - cfg.local_blocks).clamp(min=0)
        num_valid = torch.where(is_sparse, local_start, torch.zeros_like(local_start))
        q_in = q if q.dtype in (torch.float16, torch.bfloat16, torch.float32) else q.to(cfg.kv_dtype)
        c_l = self._layer_to_compact[layer]
        scores_3d = sphere_score_blocks_batched(
            q_in,
            self.sphere_packed[c_l],
            self.sphere_scale[c_l],
            self.sphere_radii[c_l],
            self.sphere_signs,
            rows,
            num_valid,
            rope_dim=cfg.resolved_sphere_rope_dim,
            beta=cfg.sphere_beta,
            m_cap=M,
            out_scores=out_scores,
        )
        if cfg.sink_blocks > 0:
            scores_3d[:, :, : cfg.sink_blocks].fill_(float("-inf"))
        return scores_3d

    @torch.no_grad()
    def gather_blocks_to_slots(
        self,
        layer: int,
        rows: torch.Tensor,      # (bs,)
        src_blk: torch.Tensor,   # (bs, H, C)
        dst_slot: torch.Tensor,  # (bs, H, C)
        valid: torch.Tensor,     # (bs, H, C) bool
    ) -> None:
        """Write each head's admitted host block into THAT HEAD's slice of `block_table[r, slot]`.

        Static-shape and sync-free: rejected entries are redirected to the padding sink page /
        dummy host row instead of being filtered with `nonzero`.
        """
        bs, H, C = src_blk.shape
        if self.lazy_host_slabs:
            assert self.host_chunk_ptrs is not None and self.slab_allocator is not None
            if (
                self.cfg.pcie_quant == "wht_int4"
                and self._wht_kv_lib is not None
                and self._uva_ext is not None
                and self._dummy_slab_ptr != 0
                and self.wht_kv_signs is not None
                and self.device.type == "cuda"
            ):
                src_2d = src_blk.reshape(bs * H, C)
                dst_2d = dst_slot.reshape(bs * H, C)
                val_2d = valid.reshape(bs * H, C)
                self._wht_kv_lib.uva_gather_paged_hnd_chunked(
                    self.host_chunk_ptrs[layer],
                    self.chunk_blk_shift,
                    self.slab_allocator.off_v,
                    self.slab_allocator.off_ks,
                    self.slab_allocator.off_vs,
                    self.wht_kv_signs,
                    self.k_buffer[layer],
                    self.v_buffer[layer],
                    self.block_table,
                    rows,
                    src_2d,
                    dst_2d,
                    val_2d,
                    self.cfg.max_blocks,
                )
                return
            if (
                self.cfg.pcie_quant != "wht_int4"
                and self._uva_ext is not None
                and self.device.type == "cuda"
                and hasattr(self._uva_ext, "uva_gather_paged_hnd_raw_chunked")
            ):
                src_2d = src_blk.reshape(bs * H, C)
                dst_2d = dst_slot.reshape(bs * H, C)
                val_2d = valid.reshape(bs * H, C)
                if self.cfg.pcie_quant == "int8":
                    self._uva_ext.uva_gather_paged_hnd_int8_chunked(
                        self.host_chunk_ptrs[layer],
                        self.chunk_blk_shift,
                        self.slab_allocator.off_v,
                        self.slab_allocator.off_ks,
                        self.slab_allocator.off_vs,
                        self.k_buffer[layer],
                        self.v_buffer[layer],
                        self.block_table,
                        rows,
                        src_2d,
                        dst_2d,
                        val_2d,
                        self.cfg.max_blocks,
                    )
                else:
                    self._uva_ext.uva_gather_paged_hnd_raw_chunked(
                        self.host_chunk_ptrs[layer],
                        self.chunk_blk_shift,
                        self.slab_allocator.off_v,
                        self.k_buffer[layer],
                        self.v_buffer[layer],
                        self.block_table,
                        rows,
                        src_2d,
                        dst_2d,
                        val_2d,
                        self.cfg.max_blocks,
                    )
                return

            # CPU / fallback path over lazy slabs.
            rows_cpu = rows.cpu().tolist()
            src_cpu = src_blk.cpu().tolist()
            dst_cpu = dst_slot.cpu().tolist()
            val_cpu = valid.cpu().tolist()
            shift = self.chunk_blk_shift
            mask = self.host_chunk_blocks - 1
            W = self.cfg.resident_blocks
            M = self.cfg.max_blocks
            R1 = self.num_rows
            pcie_int8 = self.cfg.pcie_quant == "int8"
            pcie_wht4 = self.cfg.pcie_quant == "wht_int4"
            dev = self.device
            k_buf = self.k_buffer[layer]
            v_buf = self.v_buffer[layer]
            c_l = self._layer_to_compact[layer]
            for bi in range(bs):
                r = int(rows_cpu[bi])
                if r < 0 or r >= R1:
                    continue
                bt_row = self._block_table_host[r]
                row_chunks = self._row_chunk_slabs[r]
                for hi in range(H):
                    for ci in range(C):
                        if not val_cpu[bi][hi][ci]:
                            continue
                        sb = int(src_cpu[bi][hi][ci])
                        ds = int(dst_cpu[bi][hi][ci])
                        if sb < 0 or sb >= M or ds < 0 or ds >= W:
                            continue
                        page = bt_row[ds]
                        if page <= 0:
                            continue
                        c_id = sb >> shift
                        c_loc = sb & mask
                        layer_slabs = row_chunks[c_id]
                        slab = self._dummy_slab if layer_slabs is None else layer_slabs[c_l]
                        assert slab is not None
                        k_src = slab.k[hi, c_loc].to(device=dev, non_blocking=True)
                        v_src = slab.v[hi, c_loc].to(device=dev, non_blocking=True)
                        if pcie_wht4:
                            assert slab.ks is not None and slab.vs is not None and self.wht_kv_signs is not None
                            ks_src = slab.ks[hi, c_loc].to(device=dev, non_blocking=True)
                            vs_src = slab.vs[hi, c_loc].to(device=dev, non_blocking=True)
                            k_src = dequantize_wht_int4_per_token(k_src, ks_src, self.wht_kv_signs, self.cfg.kv_dtype)
                            v_src = dequantize_wht_int4_per_token(v_src, vs_src, self.wht_kv_signs, self.cfg.kv_dtype)
                        elif pcie_int8:
                            assert slab.ks is not None and slab.vs is not None
                            ks_src = slab.ks[hi, c_loc].to(device=dev, non_blocking=True)
                            vs_src = slab.vs[hi, c_loc].to(device=dev, non_blocking=True)
                            k_src = _dequantize_int8_per_token(k_src, ks_src, self.cfg.kv_dtype)
                            v_src = _dequantize_int8_per_token(v_src, vs_src, self.cfg.kv_dtype)
                        else:
                            k_src = k_src.to(self.cfg.kv_dtype)
                            v_src = v_src.to(self.cfg.kv_dtype)
                        k_buf[page, hi] = k_src
                        v_buf[page, hi] = v_src
            return

        c_l = self._layer_to_compact[layer]
        rows3 = rows.view(bs, 1, 1).expand(bs, H, C)
        h3 = self._h_arange.view(1, H, 1).expand(bs, H, C)
        page = self.block_table[rows3, dst_slot.clamp(0, self.cfg.resident_blocks - 1)]
        page = torch.where(valid, page, torch.full_like(page, PAD_PAGE))
        src_row = torch.where(valid, rows3, torch.full_like(rows3, self.dummy_row))
        src = torch.where(valid, src_blk, torch.zeros_like(src_blk))
        k_g = self._hk[c_l][src_row, h3, src]
        v_g = self._hv[c_l][src_row, h3, src]
        if self.cfg.pcie_quant == "wht_int4":
            assert self.wht_kv_signs is not None
            k_g = dequantize_wht_int4_per_token(k_g, self._hks[c_l][src_row, h3, src], self.wht_kv_signs, self.cfg.kv_dtype)
            v_g = dequantize_wht_int4_per_token(v_g, self._hvs[c_l][src_row, h3, src], self.wht_kv_signs, self.cfg.kv_dtype)
        elif self.cfg.pcie_quant == "int8":
            k_g = _dequantize_int8_per_token(k_g, self._hks[c_l][src_row, h3, src], self.cfg.kv_dtype)
            v_g = _dequantize_int8_per_token(v_g, self._hvs[c_l][src_row, h3, src], self.cfg.kv_dtype)
        self.k_buffer[layer][page, h3] = k_g.to(self.cfg.kv_dtype)
        self.v_buffer[layer][page, h3] = v_g.to(self.cfg.kv_dtype)

    # ------------------------------------------------------------------ attention metadata
    def page_table_for(self, rows: torch.Tensor, kv_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared page list per row: `(page_ids (bs, W), slot_valid (bs, W), last_page_len (bs,))`.

        Occupancy is identical across heads and layers (only per-head *contents* differ), so it
        is read from layer 0 / head 0. The highest occupied slot always holds the partial block.
        """
        H, W, B = self.head_num, self.cfg.resident_blocks, self.page_size
        g2c = self.gpu_to_cpu[0].view(self.num_rows, H, W)[rows, 0]
        slot_valid = g2c >= 0
        page_ids = self.block_table[rows]
        rem = kv_lens % B
        last_page_len = torch.where(rem == 0, torch.full_like(rem, B), rem)
        last_page_len = torch.where(kv_lens > 0, last_page_len, torch.zeros_like(rem))
        return page_ids, slot_valid, last_page_len

    def token_mask(self, slot_valid: torch.Tensor, last_page_len: torch.Tensor) -> torch.Tensor:
        """`(bs, W*B)` key-validity mask; dummy rows get one sink key so softmax never NaNs."""
        bs, W = slot_valid.shape
        B = self.page_size
        slot_idx = torch.arange(W, device=slot_valid.device).expand(bs, W)
        last_slot = torch.where(slot_valid, slot_idx, torch.full_like(slot_idx, -1)).amax(dim=1)
        tok = torch.arange(B, device=slot_valid.device).view(1, 1, B)
        is_last = (slot_idx == last_slot[:, None]).unsqueeze(-1)
        within = (~is_last) | (tok < last_page_len.view(bs, 1, 1))
        mask = (slot_valid.unsqueeze(-1) & within).reshape(bs, W * B)
        mask[:, 0] |= ~slot_valid.any(dim=1)
        return mask

    def verify_invariants(self, rows: Sequence[int] | None = None) -> None:
        """Bijection of gpu_to_cpu/cpu_to_gpu per (layer, row, head) + block-table ownership."""
        H = self.head_num
        rows = list(range(self.cfg.batch_size)) if rows is None else list(rows)
        g2c = self.gpu_to_cpu.cpu()
        c2g = self.cpu_to_gpu.cpu()
        owned: set[int] = set()
        for r in rows:
            pages = [p for p in self._block_table_host[r] if p != PAD_PAGE]
            assert not (set(pages) & owned), f"row {r} shares a physical page with another row"
            owned |= set(pages)
            for l in range(self.cfg.num_layers):
                for h in range(r * H, (r + 1) * H):
                    seen: set[int] = set()
                    for s, c in enumerate(g2c[l, h].tolist()):
                        if c >= 0:
                            assert c not in seen, f"dup block {c} l={l} rh={h}"
                            seen.add(c)
                            assert int(c2g[l, h, c]) == s, f"inverse mismatch l={l} rh={h} blk={c}"
                    nz = set((c2g[l, h] >= 0).nonzero().flatten().tolist())
                    assert nz == seen, f"dangling cpu_to_gpu entries l={l} rh={h}"


class OasisTokenToKVPoolAllocator(_AllocatorBase):
    """Logical token allocator over the full (host-backed) space + capped physical page allocator.

    Mirrors `HiSparseTokenToKVPoolAllocator`: prefill (`alloc_extend`) maps every logical page to a
    transient physical staging page; decode (`alloc_decode`) is logical-only; admission
    (`alloc_device_buffer`) keeps W physical pages per request and frees the surplus.
    """

    def __init__(self, logical_size: int, kvcache: OasisMHATokenToKVPool) -> None:
        # Support both plain OasisMHATokenToKVPool and HybridLinearKVPool wrapping one.
        oasis_pool = (
            kvcache.full_kv_pool
            if hasattr(kvcache, "full_kv_pool") and getattr(kvcache.full_kv_pool, "is_oasiskv", False)
            else kvcache
        )
        self._kvcache = kvcache
        self._oasis_pool: OasisMHATokenToKVPool = oasis_pool
        self.page_size = oasis_pool.page_size
        self.device = oasis_pool.device
        self.dtype = oasis_pool.dtype
        self.need_sort = False
        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.hands_out_virtual_ids = False
        self.is_oasiskv = True
        self._free_group_depth = 0
        self._free_group_buf: list[torch.Tensor] = []
        if logical_size % self.page_size:
            raise ValueError("logical_size must be page aligned")
        eff_size = logical_size
        if oasis_pool.has_host_slab_cap:
            eff_size = (min(logical_size, oasis_pool.max_host_tokens()) // self.page_size) * self.page_size
        self.size = eff_size
        self.num_logical_pages = eff_size // self.page_size
        self._reclaim_cb = None
        # Index 0 is the reserved logical page (SGLang convention: loc 0..B-1 is padding).
        self.logical_to_phys_page = torch.zeros(self.num_logical_pages + 1, dtype=torch.int64, device=self.device)
        self._reserved_extend_lpages: set[int] = set()
        self._reserved_decode_lpages: deque[int] = deque()
        # Streaming prefill: first logical page of a fresh request (p == 0) -> its W reserved GPU pages.
        self._streaming_reserved_phys: dict[int, list[int]] = {}
        self.clear()
        oasis_pool.register_mapping(self.logical_to_phys_page)
        if kvcache is not oasis_pool and not hasattr(kvcache, "swa_kv_pool") and hasattr(kvcache, "register_mapping"):
            kvcache.register_mapping(self.logical_to_phys_page)
        oasis_pool.set_decode_consume_callback(self._on_decode_chunks_consumed)

    def _on_decode_chunks_consumed(self, n_chunks: int) -> None:
        for _ in range(min(n_chunks, len(self._reserved_decode_lpages))):
            self._reserved_decode_lpages.popleft()

    @property
    def size_full(self) -> int:
        if self._oasis_pool.has_host_slab_cap:
            return min(self.size, self._oasis_pool.max_host_tokens())
        return self.size

    def set_reclaim_callback(self, cb) -> None:
        """Register coordinator callback `cb(need_pages)` to reclaim completed staging pages on demand."""
        self._reclaim_cb = cb

    def alloc(self, need_size: int) -> torch.Tensor | None:
        """Allocate `need_size` logical+physical staging tokens (page-granular)."""
        if need_size <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        B = self.page_size
        n_pages = (need_size + B - 1) // B
        if n_pages > len(self.free_logical_pages) or n_pages > len(self.free_phys_pages):
            return None
        lpages = self._take(self.free_logical_pages, n_pages)
        ppages = self._take(self.free_phys_pages, n_pages)
        self.logical_to_phys_page[torch.tensor(lpages, device=self.device)] = torch.tensor(ppages, device=self.device)
        out = [lp * B + off for lp in lpages for off in range(B)][:need_size]
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def get_kvcache(self) -> OasisMHATokenToKVPool:
        return self._kvcache

    def clear(self) -> None:
        self.free_logical_pages: list[int] = list(range(1, self.num_logical_pages + 1))
        self.free_phys_pages: list[int] = list(range(1, self._oasis_pool.num_pages + 1))
        self.logical_to_phys_page.zero_()
        self._free_group_depth = 0
        self._free_group_buf.clear()
        self._reserved_extend_lpages.clear()
        self._reserved_decode_lpages.clear()
        self._streaming_reserved_phys.clear()
        self._oasis_pool._reset_host_slab_reservations()

    def claim_streaming_pages(self, first_lpage: int) -> list[int] | None:
        """Pop and return the W GPU pages reserved on chunk 0 (`p == 0`) for `first_lpage`."""
        return self._streaming_reserved_phys.pop(int(first_lpage), None)

    def promote_extend_slab_reservations(self, logical_locs: torch.Tensor, p: int, e: int) -> None:
        """Promote host-slab reservations for any chunk-start logical pages in `[p, p + e)` before slab alloc."""
        if not self._oasis_pool.lazy_host_slabs or not self._reserved_extend_lpages or e <= 0:
            return
        B = self.page_size
        chunk_toks = self._oasis_pool.host_chunk_blocks * B
        first_b = ((p + chunk_toks - 1) // chunk_toks) * chunk_toks
        if first_b >= p + e:
            return
        offsets = list(range(first_b - p, e, chunk_toks))
        lps = [int(logical_locs[o].item()) // B for o in offsets]
        admitted = [lp for lp in lps if lp in self._reserved_extend_lpages]
        if admitted:
            self._reserved_extend_lpages.difference_update(admitted)
            self._oasis_pool._promote_extend_to_admitting_slabs(len(admitted) * self._oasis_pool.owner_layer_num)

    def conserve_available_size(self) -> int:
        """Conservation view of free tokens for SGLang's StateCheck invariant checker.

        Unlike `available_size()` (which reflects live OS `MemAvailable` backpressure for scheduler
        admission), this checks only logical page conservation plus actual allocated/reserved host
        slabs after draining pending deferred-recycle events. Any real slab leak (>= 1 slab) drops
        this strictly below `self.size` at idle, while transient OS page-cache dips do not trigger
        false memory-leak errors.
        """
        is_idle = (
            len(self.free_logical_pages) == self.num_logical_pages
            and len(self.free_phys_pages) == self._oasis_pool.num_pages
        )
        if self._oasis_pool.lazy_host_slabs:
            if is_idle and self._oasis_pool._slab_recycle_queue:
                self._oasis_pool.reclaim_recycled_slabs(force_all=True)
            else:
                self._oasis_pool.reclaim_recycled_slabs()
        logical_free = len(self.free_logical_pages) * self.page_size
        if is_idle and self._oasis_pool.lazy_host_slabs and self._oasis_pool.slab_allocator is not None:
            leaked_slabs = (
                self._oasis_pool.slab_allocator.allocated_slabs
                + self._oasis_pool.reserved_host_slabs
            )
            if leaked_slabs > 0:
                leaked_chunks = (leaked_slabs + self._oasis_pool.owner_layer_num - 1) // self._oasis_pool.owner_layer_num
                leaked_tokens = leaked_chunks * self._oasis_pool.host_chunk_blocks * self.page_size
                return max(0, logical_free - leaked_tokens)
        return logical_free

    def available_size(self) -> int:
        # Report live schedulable capacity (including live OS MemAvailable headroom) so SGLang's
        # PrefillAdder never admits a request that `alloc_extend` would immediately refuse.
        # Synchronize pending deferred-recycle events when idle so reclaimed slabs return promptly.
        is_idle = (
            len(self.free_logical_pages) == self.num_logical_pages
            and len(self.free_phys_pages) == self._oasis_pool.num_pages
        )
        if self._oasis_pool.lazy_host_slabs:
            if is_idle and self._oasis_pool._slab_recycle_queue:
                self._oasis_pool.reclaim_recycled_slabs(force_all=True)
            else:
                self._oasis_pool.reclaim_recycled_slabs()
        if is_idle:
            if self._oasis_pool.has_host_slab_cap:
                return min(self.size, self._oasis_pool.free_host_tokens())
            return self.size
        if self._reclaim_cb is not None:
            self._reclaim_cb(0)
        if self._oasis_pool.cfg.streaming_prefill:
            W = self._oasis_pool.cfg.resident_blocks
            has_active_prefill = bool(self._streaming_reserved_phys) or any(
                self._oasis_pool.is_row_bound(r) and self._oasis_pool.seq_lens[r] == 0
                for r in range(self._oasis_pool.cfg.batch_size)
            )
            if len(self.free_phys_pages) < W and not has_active_prefill:
                return 0
            avail = len(self.free_logical_pages) * self.page_size
        else:
            avail = min(len(self.free_logical_pages), len(self.free_phys_pages)) * self.page_size
        if self._oasis_pool.has_host_slab_cap:
            avail = min(avail, self._oasis_pool.free_host_tokens())
        return avail

    def phys_available_pages(self) -> int:
        return len(self.free_phys_pages)

    def _take(self, pool: list[int], n: int) -> list[int]:
        out = pool[:n]
        del pool[:n]
        return out

    def get_extend_allocation_demand(
        self,
        prefix_lens_cpu: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        conservative_num_tokens: int = 0,
        shard_size: int = 1,
    ) -> int:
        """Exact logical/staging token demand for SGLang KVStorage.alloc_extend."""
        B = self.page_size
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        new_pages = sum((s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq))
        return max(new_pages * B, 0)

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        consumer: Any = None,
        num_new_pages: int | None = None,
    ) -> torch.Tensor | None:
        """Paged extend allocation (SGLang signature). Returns logical token locs or None."""
        del num_new_pages
        B = self.page_size
        W = self._oasis_pool.cfg.resident_blocks
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        last = [int(x) for x in last_loc.cpu().tolist()]
        new_pages = [(s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq)]
        need = sum(new_pages)
        streaming = self._oasis_pool.cfg.streaming_prefill
        if streaming:
            # Architecture 2A: allocate W physical pages ONCE on chunk 0 (p == 0); 0 on chunks k >= 1.
            admit_phys_need = sum(W for p, s in zip(pre, seq) if p == 0 and s > 0)
        else:
            # Every fresh prefill (p == 0) will need at least W physical pages at admission,
            # so refuse extend early if free physical pages cannot admit the batch.
            admit_phys_need = sum(max(n_new, W) if p == 0 else n_new for p, n_new in zip(pre, new_pages))
        if admit_phys_need > len(self.free_phys_pages) and self._reclaim_cb is not None:
            self._reclaim_cb(admit_phys_need - len(self.free_phys_pages))
        if need > len(self.free_logical_pages) or admit_phys_need > len(self.free_phys_pages):
            return None
        if self._oasis_pool.lazy_host_slabs and self._oasis_pool.has_host_slab_cap:
            c_blk = self._oasis_pool.host_chunk_blocks
            new_chunks = 0
            for p, s in zip(pre, seq):
                if s <= p:
                    continue
                end_chunk = ((s - 1) // B) // c_blk
                if p == 0:
                    new_chunks += end_chunk + 1
                else:
                    prev_chunk = ((p - 1) // B) // c_blk
                    if end_chunk > prev_chunk:
                        new_chunks += end_chunk - prev_chunk
            need_slabs = new_chunks * self._oasis_pool.owner_layer_num
            if need_slabs > 0:
                self._oasis_pool.reclaim_recycled_slabs()
                avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs and self._oasis_pool._slab_recycle_queue:
                    self._oasis_pool.reclaim_recycled_slabs(force_min_slabs=need_slabs - avail_slabs)
                    avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs:
                    return None
        out: list[int] = []
        new_l: list[int] = []
        new_p: list[int] = []
        track_res = self._oasis_pool.lazy_host_slabs
        chunk_toks = self._oasis_pool.host_chunk_blocks * B if track_res else 0
        reserved_lps: list[int] = []
        for p, s, ll, n_new in zip(pre, seq, last, new_pages):
            pages = self._take(self.free_logical_pages, n_new)
            if streaming:
                if p == 0 and s > 0:
                    self._streaming_reserved_phys[pages[0]] = self._take(self.free_phys_pages, W)
            else:
                phys = self._take(self.free_phys_pages, n_new)
                new_l += pages
                new_p += phys
            it = iter(pages)
            cur = ll // B if p % B else None
            for pos in range(p, s):
                if pos % B == 0:
                    cur = next(it)
                    if track_res and pos % chunk_toks == 0:
                        reserved_lps.append(cur)
                out.append(cur * B + pos % B)
        if reserved_lps:
            self._reserved_extend_lpages.update(reserved_lps)
            self._oasis_pool._reserve_extend_slabs(len(reserved_lps) * self._oasis_pool.owner_layer_num)
        if new_l:
            self.logical_to_phys_page[torch.tensor(new_l, device=self.device)] = torch.tensor(new_p, device=self.device)
        assert len(out) == extend_num_tokens, (len(out), extend_num_tokens)
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def alloc_logical_only(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ) -> torch.Tensor | None:
        """Logical-only extend allocation for speculative decode reservations (zero physical staging pages)."""
        B = self.page_size
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        last = [int(x) for x in last_loc.cpu().tolist()]
        new_pages = [(s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq)]
        need = sum(new_pages)
        if need > len(self.free_logical_pages):
            return None
        track_res = self._oasis_pool.lazy_host_slabs
        chunk_toks = self._oasis_pool.host_chunk_blocks * B if track_res else 0
        if track_res and self._oasis_pool.has_host_slab_cap:
            c_blk = self._oasis_pool.host_chunk_blocks
            new_chunks = 0
            for p, s in zip(pre, seq):
                if s <= p:
                    continue
                end_chunk = ((s - 1) // B) // c_blk
                if p == 0:
                    new_chunks += end_chunk + 1
                else:
                    prev_chunk = ((p - 1) // B) // c_blk
                    if end_chunk > prev_chunk:
                        new_chunks += end_chunk - prev_chunk
            need_slabs = new_chunks * self._oasis_pool.owner_layer_num
            if need_slabs > 0:
                self._oasis_pool.reclaim_recycled_slabs()
                avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs and self._oasis_pool._slab_recycle_queue:
                    self._oasis_pool.reclaim_recycled_slabs(force_min_slabs=need_slabs - avail_slabs)
                    avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs:
                    return None
        out: list[int] = []
        reserved_lps: list[int] = []
        for p, s, ll, n_new in zip(pre, seq, last, new_pages):
            pages = self._take(self.free_logical_pages, n_new)
            it = iter(pages)
            cur = ll // B if p % B else None
            for pos in range(p, s):
                if pos % B == 0:
                    cur = next(it)
                    if track_res and pos % chunk_toks == 0:
                        reserved_lps.append(cur)
                out.append(cur * B + pos % B)
        if reserved_lps:
            self._reserved_decode_lpages.extend(reserved_lps)
            self._oasis_pool._reserve_decode_slabs(len(reserved_lps) * self._oasis_pool.owner_layer_num)
        assert len(out) == extend_num_tokens, (len(out), extend_num_tokens)
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def alloc_decode(self, seq_lens: torch.Tensor, seq_lens_cpu: torch.Tensor, last_loc: torch.Tensor) -> torch.Tensor | None:
        """Logical-only decode allocation; the token itself is written into the request's tail slot."""
        B = self.page_size
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        last = [int(x) for x in last_loc.cpu().tolist()]
        need = sum(1 for s in seq if (s - 1) % B == 0)
        if need > len(self.free_logical_pages):
            return None
        track_res = self._oasis_pool.lazy_host_slabs
        chunk_toks = self._oasis_pool.host_chunk_blocks * B if track_res else 0
        if track_res and self._oasis_pool.has_host_slab_cap:
            new_chunks = sum(1 for s in seq if (s - 1) % chunk_toks == 0)
            need_slabs = new_chunks * self._oasis_pool.owner_layer_num
            if need_slabs > 0:
                self._oasis_pool.reclaim_recycled_slabs()
                avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs and self._oasis_pool._slab_recycle_queue:
                    self._oasis_pool.reclaim_recycled_slabs(force_min_slabs=need_slabs - avail_slabs)
                    avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
                if avail_slabs is not None and need_slabs > avail_slabs:
                    return None
        out = []
        reserved_lps: list[int] = []
        for s, ll in zip(seq, last):
            if (s - 1) % B == 0:
                lp = self._take(self.free_logical_pages, 1)[0]
                if track_res and (s - 1) % chunk_toks == 0:
                    reserved_lps.append(lp)
                out.append(lp * B)
            else:
                out.append(ll + 1)
        if reserved_lps:
            self._reserved_decode_lpages.extend(reserved_lps)
            self._oasis_pool._reserve_decode_slabs(len(reserved_lps) * self._oasis_pool.owner_layer_num)
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def alloc_device_buffer(self, logical_locs: torch.Tensor) -> tuple[list[int], list[int]]:
        """Keep W physical pages for a prefilled request; return `(kept_pages, surplus_pages)`.

        The surplus still holds staged KV until the admission copy finishes, so the caller frees
        it (`free_phys_pages_list`) only after staging completes.
        """
        W = self._oasis_pool.cfg.resident_blocks
        B = self.page_size
        lpages = (logical_locs[::B].to(torch.int64) // B)
        lpages_list = [int(p) for p in lpages.tolist()]
        phys = [int(p) for p in self.logical_to_phys_page[lpages].tolist() if p != PAD_PAGE]
        kept, surplus = phys[:W], phys[W:]
        extra = max(0, W - len(kept))
        if extra > len(self.free_phys_pages) and self._reclaim_cb is not None:
            self._reclaim_cb(extra - len(self.free_phys_pages))
        if extra > len(self.free_phys_pages):
            # Fail BEFORE clearing logical_to_phys_page so staged KV stays intact and retryable.
            raise RuntimeError("OasisKV: not enough physical pages for the capped device buffer")
        self.logical_to_phys_page[lpages] = PAD_PAGE
        if self._oasis_pool.lazy_host_slabs and self._reserved_extend_lpages:
            admitted = [lp for lp in lpages_list if lp in self._reserved_extend_lpages]
            if admitted:
                self._reserved_extend_lpages.difference_update(admitted)
                self._oasis_pool._promote_extend_to_admitting_slabs(len(admitted) * self._oasis_pool.owner_layer_num)
        if extra > 0:
            kept += self._take(self.free_phys_pages, extra)
        return kept, surplus

    def alloc_restored_prefix(self, prefix_len: int) -> tuple[torch.Tensor, list[int]] | None:
        """Allocate logical token locs + W physical GPU pages for a restored prefix/session snapshot.

        Unlike `alloc_extend`, this reserves ZERO staging pages for `[0, prefix_len)` because the
        restored KV lives directly in host slabs and the W resident GPU pages owned by `pool.bind_request`.
        """
        if prefix_len <= 0:
            raise ValueError(f"prefix_len must be positive, got {prefix_len}")
        B = self.page_size
        W = self._oasis_pool.cfg.resident_blocks
        n_pages = (prefix_len + B - 1) // B
        if W > len(self.free_phys_pages) and self._reclaim_cb is not None:
            self._reclaim_cb(W - len(self.free_phys_pages))
        if n_pages > len(self.free_logical_pages) or W > len(self.free_phys_pages):
            return None
        if self._oasis_pool.lazy_host_slabs and self._oasis_pool.has_host_slab_cap:
            c_blk = self._oasis_pool.host_chunk_blocks
            need_chunks = (n_pages + c_blk - 1) // c_blk
            need_slabs = need_chunks * self._oasis_pool.owner_layer_num
            self._oasis_pool.reclaim_recycled_slabs()
            avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
            if avail_slabs is not None and need_slabs > avail_slabs and self._oasis_pool._slab_recycle_queue:
                self._oasis_pool.reclaim_recycled_slabs(force_min_slabs=need_slabs - avail_slabs)
                avail_slabs = self._oasis_pool.unreserved_free_host_slabs()
            if avail_slabs is not None and need_slabs > avail_slabs:
                return None
        lpages = self._take(self.free_logical_pages, n_pages)
        kept_phys: list[int] = []
        try:
            kept_phys = self._take(self.free_phys_pages, W)
            out: list[int] = []
            for pos in range(prefix_len):
                out.append(lpages[pos // B] * B + (pos % B))
            return torch.tensor(out, dtype=torch.int64, device=self.device), kept_phys
        except BaseException:
            self.free_logical_pages.extend(lpages)
            if kept_phys:
                self.free_phys_pages.extend(kept_phys)
            raise

    def release_staging_pages_for_locs(self, logical_locs: torch.Tensor) -> list[int]:
        """Detach staging physical pages mapped to `logical_locs` and return them for deferred free."""
        if logical_locs.numel() == 0:
            return []
        B = self.page_size
        lpages = torch.unique(logical_locs.to(torch.int64) // B)
        lpages = lpages[lpages > 0]
        if lpages.numel() == 0:
            return []
        phys = [int(p) for p in self.logical_to_phys_page[lpages].tolist() if p != PAD_PAGE]
        self.logical_to_phys_page[lpages] = PAD_PAGE
        if self._oasis_pool.lazy_host_slabs and self._reserved_extend_lpages:
            lpages_list = [int(p) for p in lpages.tolist()]
            admitted = [lp for lp in lpages_list if lp in self._reserved_extend_lpages]
            if admitted:
                self._reserved_extend_lpages.difference_update(admitted)
                self._oasis_pool._promote_extend_to_admitting_slabs(len(admitted) * self._oasis_pool.owner_layer_num)
        return phys

    def free_phys_pages_list(self, pages: Sequence[int]) -> None:
        pages = [int(p) for p in pages if p != PAD_PAGE]
        assert not (set(pages) & set(self.free_phys_pages)), "double free of physical page"
        self.free_phys_pages.extend(pages)

    def free_group_begin(self) -> None:
        self._free_group_depth += 1

    def free_group_end(self) -> None:
        if self._free_group_depth <= 0:
            return
        self._free_group_depth -= 1
        if self._free_group_depth == 0 and self._free_group_buf:
            combined = torch.cat(self._free_group_buf)
            self._free_group_buf.clear()
            self._free_now(combined)

    def free(self, free_index: torch.Tensor) -> None:
        """Free logical token locs (page granularity) and any still-mapped staging pages."""
        if free_index.numel() == 0:
            return
        if self._free_group_depth > 0:
            self._free_group_buf.append(free_index.to(torch.int64))
            return
        self._free_now(free_index)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int = 0) -> None:
        del start_pos
        self.free(free_index)

    def _free_now(self, free_index: torch.Tensor) -> None:
        lpages = torch.unique(free_index.to(torch.int64) // self.page_size)
        lpages = lpages[lpages > 0]
        phys = self.logical_to_phys_page[lpages]
        self.free_phys_pages_list(phys[phys != PAD_PAGE].tolist())
        self.logical_to_phys_page[lpages] = PAD_PAGE
        pages = [int(p) for p in lpages.tolist()]
        if self._streaming_reserved_phys and pages:
            for lp in pages:
                reserved = self._streaming_reserved_phys.pop(lp, None)
                if reserved:
                    self.free_phys_pages_list(reserved)
        if self._oasis_pool.lazy_host_slabs and pages:
            pages_set = set(pages)
            if self._reserved_extend_lpages:
                unspent_ext = pages_set & self._reserved_extend_lpages
                if unspent_ext:
                    self._reserved_extend_lpages.difference_update(unspent_ext)
                    self._oasis_pool._unreserve_extend_slabs(len(unspent_ext) * self._oasis_pool.owner_layer_num)
            if self._reserved_decode_lpages:
                removed = 0
                new_dq: deque[int] = deque()
                for lp in self._reserved_decode_lpages:
                    if lp in pages_set:
                        removed += 1
                    else:
                        new_dq.append(lp)
                if removed:
                    self._reserved_decode_lpages = new_dq
                    self._oasis_pool._unreserve_decode_slabs(removed * self._oasis_pool.owner_layer_num)
        assert not (set(pages) & set(self.free_logical_pages)), "double free of logical page"
        self.free_logical_pages.extend(pages)


class _SimplePagedSWAAllocator(_AllocatorBase):
    """Minimal page-granular SWA allocator fallback when SGLang's paged allocator is not installed."""

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        kvcache: Any = None,
    ) -> None:
        self.size = int(size)
        self.page_size = int(page_size)
        self.dtype = dtype
        self.device = torch.device(device)
        self._kvcache = kvcache
        self.debug_mode = False
        self.num_pages = self.size // self.page_size
        self.clear()

    def clear(self) -> None:
        self.free_pages_list: list[int] = list(range(1, self.num_pages + 1))

    def available_size(self) -> int:
        return len(self.free_pages_list) * self.page_size

    def _take(self, n: int) -> list[int]:
        out = self.free_pages_list[:n]
        del self.free_pages_list[:n]
        return out

    def alloc(self, need_size: int) -> torch.Tensor | None:
        if need_size <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        B = self.page_size
        n_pages = (need_size + B - 1) // B
        if n_pages > len(self.free_pages_list):
            return None
        pages = self._take(n_pages)
        out = [p * B + off for p in pages for off in range(B)][:need_size]
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int | None = None,
    ) -> torch.Tensor | None:
        del prefix_lens, seq_lens, num_new_pages
        B = self.page_size
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        last = [int(x) for x in last_loc.cpu().tolist()]
        new_pages = [(s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq)]
        need = sum(new_pages)
        if need > len(self.free_pages_list):
            return None
        out: list[int] = []
        for p, s, ll, n_new in zip(pre, seq, last, new_pages):
            pages = self._take(n_new)
            it = iter(pages)
            cur = ll // B if p % B else None
            for pos in range(p, s):
                if pos % B == 0:
                    cur = next(it)
                out.append(cur * B + pos % B)
        assert len(out) == extend_num_tokens, (len(out), extend_num_tokens)
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ) -> torch.Tensor | None:
        del seq_lens
        B = self.page_size
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        last = [int(x) for x in last_loc.cpu().tolist()]
        need = sum(1 for s in seq if (s - 1) % B == 0)
        if need > len(self.free_pages_list):
            return None
        out: list[int] = []
        for s, ll in zip(seq, last):
            if (s - 1) % B == 0:
                p = self._take(1)[0]
                out.append(p * B)
            else:
                out.append(ll + 1)
        return torch.tensor(out, dtype=torch.int64, device=self.device)

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        pages = torch.unique(free_index.to(torch.int64) // self.page_size)
        pages = pages[pages > 0]
        self.free_page_ids(pages)

    def free_page_ids(self, page_ids: torch.Tensor) -> None:
        if page_ids.numel() == 0:
            return
        pids = [int(p) for p in torch.unique(page_ids.to(torch.int64)).tolist() if int(p) > 0]
        if not pids:
            return
        assert not (set(pids) & set(self.free_pages_list)), "double free of SWA page"
        self.free_pages_list.extend(pids)


class OasisSWATokenToKVPoolAllocator(_SWAAllocatorBase):
    """Hybrid SWA + OasisKV allocator wrapping `OasisTokenToKVPoolAllocator` (full) + native SWA allocator.

    Inherits from `SWATokenToKVPoolAllocator` when SGLang is installed so upstream SWA helpers
    (`SWAPrefillBudget`, `is_swa_req_ring`, `id_spaces`, `window_pool_names`) work transparently,
    while providing a complete standalone fallback for CPU unit tests.
    """

    _swa_req_ring = False

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        kvcache: Any,
        need_sort: bool = False,
        req_to_token_pool: Any = None,
        *,
        swa_attn_allocator: Any = None,
    ) -> None:
        full_kv_pool = getattr(kvcache, "full_kv_pool", None)
        if full_kv_pool is None or not getattr(full_kv_pool, "is_oasiskv", False):
            raise TypeError(
                "OasisSWATokenToKVPoolAllocator requires a SWAKVPool whose full_kv_pool is an OasisMHATokenToKVPool"
            )
        swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)
        self._kvcache = kvcache
        self._oasis_pool: OasisMHATokenToKVPool = full_kv_pool
        self.dtype = dtype
        self.device = torch.device(device)
        self.page_size = int(page_size)
        self.need_sort = bool(need_sort)
        self.is_oasiskv = True
        self.hands_out_virtual_ids = False
        self.supports_fused_decode_write = False
        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.swa_free_group: list[torch.Tensor] = []
        self.swa_page_ids_group: list[torch.Tensor] = []
        self._free_group_depth = 0

        self.full_attn_allocator = OasisTokenToKVPoolAllocator(int(size), kvcache=full_kv_pool)
        self._size_full = self.full_attn_allocator.size
        self._size_swa = int(size_swa)

        if swa_attn_allocator is not None:
            self.swa_attn_allocator = swa_attn_allocator
        elif _HAS_SGLANG_SWA_ALLOC:
            if self.page_size == 1:
                self.swa_attn_allocator = _SglangTokenAllocator(
                    int(size_swa),
                    dtype,
                    str(device),
                    swa_kv_pool,
                    need_sort,
                )
            else:
                from sglang.srt.platforms import current_platform

                paged_cls = current_platform.get_paged_allocator_cls() or _SglangPagedAllocator
                self.swa_attn_allocator = paged_cls(
                    int(size_swa),
                    self.page_size,
                    dtype,
                    str(device),
                    swa_kv_pool,
                    need_sort,
                )
        else:
            self.swa_attn_allocator = _SimplePagedSWAAllocator(
                int(size_swa),
                self.page_size,
                dtype,
                self.device,
                swa_kv_pool,
            )

        # Covers full logical IDs 0 .. _size_full + page_size - 1, plus trailing -1 sentinel.
        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.zeros(
                    self._size_full + self.page_size,
                    dtype=torch.int64,
                    device=self.device,
                ),
                torch.tensor([-1], dtype=torch.int64, device=self.device),
            ]
        )

        ring_size = getattr(kvcache, "swa_req_ring_size", None)
        self._swa_req_ring = ring_size is not None
        self._req_to_token_pool = req_to_token_pool
        if self._swa_req_ring:
            assert req_to_token_pool is not None, (
                "per-request SWA ring: capacity is counted in req slots"
            )
            self._swa_ring_cost = ((int(ring_size) + self.page_size - 1) // self.page_size) * self.page_size
            self._size_swa = req_to_token_pool.available_size() * self._swa_ring_cost
        else:
            self._swa_ring_cost = 0

        self.clear()
        self._kvcache.register_mapping(self.full_to_swa_index_mapping)

    @property
    def has_window_pool(self) -> bool:
        return True

    @property
    def swa_req_ring(self) -> bool:
        return self._swa_req_ring

    @property
    def swa_ring_cost_tokens(self) -> int:
        return self._swa_ring_cost

    @property
    def size(self) -> int:
        return min(self.size_full, self._size_swa)

    @property
    def size_full(self) -> int:
        return self.full_attn_allocator.size_full

    @property
    def size_swa(self) -> int:
        return self._size_swa

    def get_kvcache(self) -> Any:
        return self._kvcache

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return self._kvcache.translate_loc_from_full_to_swa(kv_indices)

    def set_full_to_swa_mapping(self, full_indices: torch.Tensor, swa_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        assert full_indices.numel() == swa_indices.numel()
        self.full_to_swa_index_mapping[full_indices.to(torch.int64)] = swa_indices.to(
            self.full_to_swa_index_mapping.dtype
        )

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        self.full_to_swa_index_mapping.index_fill_(0, full_indices.to(torch.int64), 0)

    def full_available_size(self) -> int:
        return self.full_attn_allocator.available_size()

    def swa_available_size(self) -> int:
        if self._swa_req_ring:
            return self._req_to_token_pool.available_size() * self._swa_ring_cost
        return self.swa_attn_allocator.available_size()

    def owner_available_size(self) -> int:
        return self.full_available_size()

    def available_size(self) -> int:
        if self._swa_req_ring:
            return self.full_attn_allocator.available_size()
        return min(
            self.full_attn_allocator.available_size(),
            self.swa_attn_allocator.available_size(),
        )

    def conserve_available_size(self) -> int:
        return self.full_attn_allocator.conserve_available_size()

    def swa_capacity_and_available(
        self, *, full_capacity: int, swa_capacity: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Report OasisKV's capped logical full capacity (`size_full`) instead of the raw GPU-sized
        `full_max_total_num_tokens` so SGLang's idle pool invariant check matches `conserve_available_size()`."""
        del full_capacity
        return (
            (self.size_full, self.full_available_size()),
            (swa_capacity, self.swa_available_size()),
        )

    def resize(self, config: Any) -> None:
        """Resize only the SWA sub-allocator after post-capture; keep OasisKV's logical full capacity intact."""
        size_swa = int(config.swa_max_total_num_tokens)
        if not self._swa_req_ring:
            self._size_swa = size_swa
        self.swa_attn_allocator.size = size_swa
        if self.page_size > 1 and hasattr(self.swa_attn_allocator, "num_pages"):
            self.swa_attn_allocator.num_pages = size_swa // self.page_size
        self.clear()

    finalize_post_capture = resize

    def new_pages_available(self, num_full_pages: int, num_swa_pages: int) -> bool:
        full_ok = num_full_pages <= self.full_attn_allocator.available_size() // self.page_size
        if self._swa_req_ring:
            return full_ok
        return full_ok and (num_swa_pages <= self.swa_attn_allocator.available_size() // self.page_size)

    def alloc(self, need_size: int) -> torch.Tensor | None:
        alloc_full = self.full_attn_allocator.alloc(need_size)
        if alloc_full is None:
            return None
        if self._swa_req_ring:
            return alloc_full
        alloc_swa = self.swa_attn_allocator.alloc(need_size)
        if alloc_swa is None:
            self.full_attn_allocator.free(alloc_full)
            return None
        self.set_full_to_swa_mapping(alloc_full, alloc_swa)
        return alloc_full

    def _rollback_full_alloc(self, alloc_full: torch.Tensor) -> None:
        """Roll back ONLY newly allocated full pages/slots from a failed hybrid alloc call.

        When `page_size > 1`, continuation tokens on pre-existing live pages have `loc % B != 0`,
        while every newly allocated logical page begins at `loc % B == 0`. Freeing only those
        newly allocated page heads leaves all pre-existing live pages and mappings intact.
        """
        if alloc_full.numel() == 0:
            return
        B = self.page_size
        if B == 1:
            self.full_attn_allocator.free(alloc_full)
            return
        new_page_heads = alloc_full[(alloc_full.to(torch.int64) % B) == 0]
        if new_page_heads.numel() > 0:
            self.full_attn_allocator.free(new_page_heads)

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        consumer: Any = None,
    ) -> torch.Tensor | None:
        if self._swa_req_ring:
            return self.full_attn_allocator.alloc_extend(
                prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens, consumer=consumer
            )
        B = self.page_size
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        num_new_pages = sum((s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq))
        if num_new_pages > self.swa_attn_allocator.available_size() // B:
            return None
        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        alloc_full = self.full_attn_allocator.alloc_extend(
            prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens, consumer=consumer
        )
        if alloc_full is None:
            return None
        if self.page_size == 1:
            alloc_swa = self.swa_attn_allocator.alloc(extend_num_tokens)
        else:
            try:
                alloc_swa = self.swa_attn_allocator.alloc_extend(
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    swa_last_loc,
                    extend_num_tokens,
                    num_new_pages=num_new_pages,
                )
            except TypeError:
                alloc_swa = self.swa_attn_allocator.alloc_extend(
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    swa_last_loc,
                    extend_num_tokens,
                )
        if alloc_swa is None:
            self._rollback_full_alloc(alloc_full)
            return None
        self.set_full_to_swa_mapping(alloc_full, alloc_swa)
        return alloc_full

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor | None,
        req_to_token_write: Any = None,
    ) -> torch.Tensor | None:
        del req_to_token_write
        if last_loc is None:
            raise ValueError("OasisSWATokenToKVPoolAllocator.alloc_decode requires last_loc")
        if self._swa_req_ring:
            return self.full_attn_allocator.alloc_decode(seq_lens, seq_lens_cpu, last_loc)
        B = self.page_size
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        num_new_swa_pages = len(seq) if B == 1 else sum(1 for s in seq if (s - 1) % B == 0)
        if num_new_swa_pages > self.swa_attn_allocator.available_size() // B:
            return None
        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        alloc_full = self.full_attn_allocator.alloc_decode(seq_lens, seq_lens_cpu, last_loc)
        if alloc_full is None:
            return None
        if self.page_size == 1:
            alloc_swa = self.swa_attn_allocator.alloc(int(alloc_full.numel()))
        else:
            alloc_swa = self.swa_attn_allocator.alloc_decode(seq_lens, seq_lens_cpu, swa_last_loc)
        if alloc_swa is None:
            self._rollback_full_alloc(alloc_full)
            return None
        self.set_full_to_swa_mapping(alloc_full, alloc_swa)
        return alloc_full

    def alloc_logical_only(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ) -> torch.Tensor | None:
        """Reserve logical full-layer slots (zero OasisKV staging pages) + peer SWA slots for spec decode."""
        if self._swa_req_ring:
            return self.full_attn_allocator.alloc_logical_only(
                prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens
            )
        B = self.page_size
        pre = [int(x) for x in prefix_lens_cpu.tolist()]
        seq = [int(x) for x in seq_lens_cpu.tolist()]
        num_new_pages = sum((s + B - 1) // B - (p + B - 1) // B for p, s in zip(pre, seq))
        if num_new_pages > self.swa_attn_allocator.available_size() // B:
            return None
        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        alloc_full = self.full_attn_allocator.alloc_logical_only(
            prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc, extend_num_tokens
        )
        if alloc_full is None:
            return None
        if self.page_size == 1:
            alloc_swa = self.swa_attn_allocator.alloc(extend_num_tokens)
        else:
            try:
                alloc_swa = self.swa_attn_allocator.alloc_extend(
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    swa_last_loc,
                    extend_num_tokens,
                    num_new_pages=num_new_pages,
                )
            except TypeError:
                alloc_swa = self.swa_attn_allocator.alloc_extend(
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    swa_last_loc,
                    extend_num_tokens,
                )
        if alloc_swa is None:
            self._rollback_full_alloc(alloc_full)
            return None
        self.set_full_to_swa_mapping(alloc_full, alloc_swa)
        return alloc_full

    def _expand_pages(self, indices: torch.Tensor) -> torch.Tensor:
        base = (indices.to(torch.int64) // self.page_size) * self.page_size
        offsets = torch.arange(self.page_size, dtype=torch.int64, device=indices.device)
        return (base[:, None] + offsets[None, :]).reshape(-1)

    def free_swa(self, free_index: torch.Tensor) -> None:
        if self._swa_req_ring or free_index.numel() == 0:
            return
        if self.page_size == 1:
            mapping_indices = free_index.to(torch.int64)
        else:
            mapping_indices = self._expand_pages(free_index)
        swa_indices = self.full_to_swa_index_mapping[mapping_indices]
        self.clear_full_to_swa_mapping(mapping_indices)
        if self._free_group_depth > 0:
            self.swa_free_group.append(swa_indices)
            return
        valid = swa_indices[swa_indices > 0]
        if valid.numel() > 0:
            self.swa_attn_allocator.free(valid)

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int = 0) -> None:
        del start_pos
        self.free_swa(free_index)

    def free_full(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        self.full_attn_allocator.free(free_index)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int = 0) -> None:
        del start_pos
        self.free_full(free_index)

    def free(self, free_index: torch.Tensor) -> None:
        if free_index.numel() == 0:
            return
        self.free_swa(free_index)
        self.free_full(free_index)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int = 0) -> None:
        del start_pos
        self.free(free_index)

    def free_group_begin(self) -> None:
        self._free_group_depth += 1
        self.full_attn_allocator.free_group_begin()

    def free_group_end(self) -> None:
        if self._free_group_depth <= 0:
            return
        self._free_group_depth -= 1
        if self._free_group_depth == 0:
            if self.swa_free_group:
                combined = torch.cat(self.swa_free_group)
                self.swa_free_group.clear()
                valid = combined[combined > 0]
                if valid.numel() > 0:
                    self.swa_attn_allocator.free(valid)
            if self.swa_page_ids_group:
                combined_p = torch.cat(self.swa_page_ids_group)
                self.swa_page_ids_group.clear()
                if not self._swa_req_ring:
                    self.swa_attn_allocator.free_page_ids(combined_p)
        self.full_attn_allocator.free_group_end()

    def clear(self) -> None:
        self.swa_attn_allocator.clear()
        self.full_attn_allocator.clear()
        self.full_to_swa_index_mapping[:-1].fill_(0)
        self.free_group = None
        self.swa_free_group = []
        self.swa_page_ids_group = []
        self._free_group_depth = 0

    # ---- OasisKV coordinator delegation helpers (operate on the full OasisKV side) ----
    def set_reclaim_callback(self, cb) -> None:
        self.full_attn_allocator.set_reclaim_callback(cb)

    def phys_available_pages(self) -> int:
        return self.full_attn_allocator.phys_available_pages()

    def get_extend_allocation_demand(
        self,
        prefix_lens_cpu: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        conservative_num_tokens: int = 0,
        shard_size: int = 1,
    ) -> int:
        return self.full_attn_allocator.get_extend_allocation_demand(
            prefix_lens_cpu, seq_lens_cpu, conservative_num_tokens=conservative_num_tokens, shard_size=shard_size
        )

    def alloc_device_buffer(self, logical_locs: torch.Tensor) -> tuple[list[int], list[int]]:
        return self.full_attn_allocator.alloc_device_buffer(logical_locs)

    def alloc_restored_prefix(
        self, prefix_len: int, *, swa_live_start: int = 0
    ) -> tuple[torch.Tensor, list[int]] | None:
        """Allocate full logical locs + W physical pages + peer SWA slots for a restored prefix/session.

        Whole SWA pages are allocated covering `[swa_alloc_start, prefix_len)` where `swa_alloc_start`
        is `swa_live_start` rounded down to a page, but ONLY `[swa_live_start, prefix_len)` is mapped in
        `full_to_swa_index_mapping` (with matching in-page offset `p % page_size`); `[0, swa_live_start)`
        maps to SWA slot 0 so unwritten rounded-slack slots before `swa_live_start` can never be read or
        mistaken for live data on a later re-cache. For an unaligned `prefix_len`, the tail of the last
        SWA page stays owned by this request and `alloc_decode` / `alloc_extend` (which continue at
        `translate(last_loc) + 1`) write into it seamlessly. Because `swa_alloc_start <= swa_live_start
        < prefix_len`, every allocated SWA page has at least one mapped token in `[swa_live_start,
        prefix_len)`, so `free()` / `free_swa()` return all of them. Returns None (with nothing leaked)
        when capacity is short or the request is unsupported.
        """
        if self._swa_req_ring or prefix_len <= 0 or not (0 <= swa_live_start < prefix_len):
            return None
        B = self.page_size
        swa_live_i = int(swa_live_start)
        swa_alloc_start = (swa_live_i // B) * B
        swa_need = int(prefix_len) - swa_alloc_start
        n_swa_pages = (swa_need + B - 1) // B
        if n_swa_pages * B > self.swa_attn_allocator.available_size():
            return None
        res = self.full_attn_allocator.alloc_restored_prefix(int(prefix_len))
        if res is None:
            return None
        locs, kept_phys = res
        swa_locs: torch.Tensor | None = None
        try:
            swa_locs = self.swa_attn_allocator.alloc(n_swa_pages * B)
            if swa_locs is None:
                raise MemoryError("SWA allocator could not provide restored-prefix pages")
            swa_locs = swa_locs.to(device=self.device, dtype=torch.int64)
            if B > 1:
                # Paged SWA allocators hand out whole pages in order; the in-page offset must match.
                offs = torch.arange(n_swa_pages * B, dtype=torch.int64, device=self.device) % B
                if not bool(((swa_locs % B) == offs).all()):
                    raise RuntimeError("SWA allocator returned non page-ordered slots for a restored prefix")
            locs_i = locs.to(torch.int64)
            if swa_live_i > 0:
                self.clear_full_to_swa_mapping(locs_i[:swa_live_i])
            slack = swa_live_i - swa_alloc_start
            self.set_full_to_swa_mapping(locs_i[swa_live_i:], swa_locs[slack:swa_need])
        except BaseException as exc:
            if swa_locs is not None:
                self.clear_full_to_swa_mapping(locs.to(torch.int64))
                self.swa_attn_allocator.free(swa_locs)
            self.full_attn_allocator.free_phys_pages_list(kept_phys)
            self.full_attn_allocator.free(locs)
            if isinstance(exc, MemoryError):
                return None
            raise
        return locs, kept_phys

    def release_staging_pages_for_locs(self, logical_locs: torch.Tensor) -> list[int]:
        return self.full_attn_allocator.release_staging_pages_for_locs(logical_locs)

    def free_phys_pages_list(self, pages: Sequence[int]) -> None:
        self.full_attn_allocator.free_phys_pages_list(pages)

    def claim_streaming_pages(self, first_lpage: int) -> list[int] | None:
        return self.full_attn_allocator.claim_streaming_pages(first_lpage)

    def promote_extend_slab_reservations(self, logical_locs: torch.Tensor, p: int, e: int) -> None:
        self.full_attn_allocator.promote_extend_slab_reservations(logical_locs, p, e)
