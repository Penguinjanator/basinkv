"""3-Tier NVMe SSD Offload Prototype for OasisKV (GPU HBM L1 -> Host RAM L2 -> 4 KB NVMe L3).

Provides:
  1. Strict 4096-byte sector-aligned INT8 KV block packing/unpacking (`pack_kv_block_aligned`,
     `unpack_kv_block_aligned`, `aligned_block_bytes`) with three explicit layout modes:
       - ``"padded"``: lossless self-contained INT8 + FP32 per-token scales padded to a 4 KB multiple.
       - ``"compact_int7"``: self-contained single-sector zero-spill mode (7-bit packed K/V +
         exact FP32 per-token scales -> exact 4,096 B for B=16, D=128 and exact 8,192 B for
         B=16, D=256, immune to BF16 >8.32e6 scale overflow).
       - ``"split_scales"``: lossless zero-spill INT8 payload (exact 4,096 B for B=16, D=128 and
         exact 8,192 B for B=16, D=256) with FP32 per-token scales kept out-of-band in DRAM.
  2. `AlignedBuffer` (4096-byte aligned via `posix_memalign` with `mmap` fallback) and
     `NVMeBlockStore`: async multi-threaded `pread`/`pwrite` block store with auto-detected
     `O_DIRECT` support and clean buffered fallback.
  3. `ThreeTierKVManager`: wraps an unmodified `TieredKVPool` with a bounded DRAM L2 LRU ring
     in front of `NVMeBlockStore` L3, async L2->L3 eviction flushes, batched async L3->L2
     prefetch/staging ahead of `pool.fetch_blocks_uva`, and detailed telemetry.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import ctypes.util
from dataclasses import dataclass, field
import errno
import math
import mmap
import os
import queue
import struct
import threading
import time
from typing import Literal, Sequence

import numpy as np
import torch

from .pool import TieredKVPool

SECTOR_BYTES = 4096
PackMode = Literal["padded", "compact_int7", "split_scales"]

_HEADER_MAGIC = b"OKV1"
_HEADER_FMT = "<4sBBHII"  # magic(4), mode_id(1), reserved(1), B(2), D(4), payload_crc/flags(4) = 16 bytes
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MODE_TO_ID: dict[PackMode, int] = {
    "padded": 1,
    "compact_int7": 2,
    "split_scales": 3,
}
_ID_TO_MODE: dict[int, PackMode] = {v: k for k, v in _MODE_TO_ID.items()}

BlockKey = tuple[int, int, int]  # (layer, abs_kv_head, block_id)


# ---------------------------------------------------------------------------
# Low-level libc bindings for O_DIRECT-compatible aligned pread/pwrite
# ---------------------------------------------------------------------------


def _load_libc() -> ctypes.CDLL | None:
    for candidate in ("libc.so.6", ctypes.util.find_library("c")):
        if not candidate:
            continue
        try:
            lib = ctypes.CDLL(candidate, use_errno=True)
            if hasattr(lib, "pread") and hasattr(lib, "pwrite"):
                pread_fn = getattr(lib, "pread64", lib.pread)
                pwrite_fn = getattr(lib, "pwrite64", lib.pwrite)
                pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
                pread_fn.restype = ctypes.c_ssize_t
                pwrite_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
                pwrite_fn.restype = ctypes.c_ssize_t
                if hasattr(lib, "posix_memalign") and hasattr(lib, "free"):
                    lib.posix_memalign.argtypes = [
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.c_size_t,
                        ctypes.c_size_t,
                    ]
                    lib.posix_memalign.restype = ctypes.c_int
                    lib.free.argtypes = [ctypes.c_void_p]
                    lib.free.restype = None
                return lib
        except OSError:
            continue
    return None


_LIBC = _load_libc()
_LIBC_PREAD = getattr(_LIBC, "pread64", getattr(_LIBC, "pread", None)) if _LIBC is not None else None
_LIBC_PWRITE = getattr(_LIBC, "pwrite64", getattr(_LIBC, "pwrite", None)) if _LIBC is not None else None


class AlignedBuffer:
    """Page/sector-aligned mutable byte buffer suitable for Linux `O_DIRECT` I/O."""

    def __init__(self, size: int, alignment: int = SECTOR_BYTES) -> None:
        if size <= 0:
            raise ValueError(f"AlignedBuffer size must be positive, got {size}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        self.size = int(size)
        self.alignment = int(alignment)
        self._closed = False
        self._mmap: mmap.mmap | None = None
        self._raw_ptr: ctypes.c_void_p | None = None
        self._ctype_arr: ctypes.Array[ctypes.c_ubyte] | None = None

        if _LIBC is not None and hasattr(_LIBC, "posix_memalign"):
            ptr = ctypes.c_void_p()
            rc = _LIBC.posix_memalign(ctypes.byref(ptr), self.alignment, self.size)
            if rc != 0 or not ptr.value:
                raise MemoryError(f"posix_memalign({self.alignment}, {self.size}) failed with rc={rc}")
            self._raw_ptr = ptr
            self.ptr = int(ptr.value)
            arr_type = ctypes.c_ubyte * self.size
            self._ctype_arr = arr_type.from_address(self.ptr)
            self._np_view = np.ctypeslib.as_array(self._ctype_arr)
        else:
            # Fallback to anonymous mmap (OS page-aligned, 4096 B on Linux x86_64/arm64)
            alloc_size = ((self.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
            mm = mmap.mmap(-1, alloc_size)
            self._mmap = mm
            self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            self._np_view = np.frombuffer(mm, dtype=np.uint8, count=self.size)

        if (self.ptr % self.alignment) != 0:
            self.close()
            raise RuntimeError(f"Buffer address {hex(self.ptr)} is not {self.alignment}-byte aligned")

    @property
    def array(self) -> np.ndarray:
        if self._closed:
            raise RuntimeError("AlignedBuffer is closed")
        return self._np_view

    def as_memoryview(self) -> memoryview:
        return memoryview(self.array)

    def close(self) -> None:
        if self._closed:
            return
        if self._mmap is not None:
            # Release our internal numpy view first; if an external caller still holds a live
            # memoryview, mmap.close() raises BufferError and _closed stays False so retry works.
            self._np_view = None  # type: ignore[assignment]
            self._mmap.close()
            self._mmap = None
        if self._raw_ptr is not None and _LIBC is not None:
            self._np_view = None  # type: ignore[assignment]
            self._ctype_arr = None
            _LIBC.free(self._raw_ptr)
            self._raw_ptr = None
        self._closed = True

    def __enter__(self) -> AlignedBuffer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _libc_pwrite_all(fd: int, ptr: int, nbytes: int, offset: int, *, direct: bool = False) -> int:
    assert _LIBC_PWRITE is not None
    written = 0
    while written < nbytes:
        rc = int(_LIBC_PWRITE(fd, ptr + written, nbytes - written, offset + written))
        if rc < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if rc == 0:
            raise OSError(errno.EIO, "Short pwrite returned 0 bytes")
        written += rc
        if direct and written < nbytes and (rc % SECTOR_BYTES) != 0:
            raise OSError(errno.EIO, f"Unaligned short O_DIRECT pwrite ({rc} bytes)")
    return written


def _libc_pread_all(fd: int, ptr: int, nbytes: int, offset: int, *, direct: bool = False) -> int:
    assert _LIBC_PREAD is not None
    read_total = 0
    while read_total < nbytes:
        rc = int(_LIBC_PREAD(fd, ptr + read_total, nbytes - read_total, offset + read_total))
        if rc < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if rc == 0:
            raise EOFError(
                f"Unexpected EOF during pread at offset={offset + read_total} (wanted {nbytes}, got {read_total})"
            )
        read_total += rc
        if direct and read_total < nbytes and (rc % SECTOR_BYTES) != 0:
            raise OSError(errno.EIO, f"Unaligned short O_DIRECT pread ({rc} bytes)")
    return read_total


def _os_pwrite_all(fd: int, data: bytes | bytearray | memoryview, offset: int) -> int:
    mv = memoryview(data)
    nbytes = len(mv)
    written = 0
    while written < nbytes:
        rc = os.pwrite(fd, mv[written:], offset + written)
        if rc <= 0:
            raise OSError(errno.EIO, f"Short os.pwrite at offset={offset + written}")
        written += rc
    return written


# ---------------------------------------------------------------------------
# Strict 4096-byte sector-aligned INT8 KV block packer / unpacker
# ---------------------------------------------------------------------------


def _ceil_sector(nbytes: int, alignment: int = SECTOR_BYTES) -> int:
    return ((nbytes + alignment - 1) // alignment) * alignment


def _packed_int7_nbytes(num_elems: int) -> int:
    groups = (num_elems + 7) // 8
    return groups * 7


def aligned_block_bytes(
    block_size: int,
    head_dim: int,
    mode: PackMode = "padded",
    alignment: int = SECTOR_BYTES,
) -> int:
    """Return the exact sector-aligned on-disk byte size for one `(B, D)` INT8 KV block.

    Layout sizes for common Qwen geometries (`alignment=4096`):
      - ``B=16, D=128`` (Qwen3-8B):
          - ``"padded"``:       `16 + 4096 + 128 = 4240` -> **8,192 B** (2 sectors, bit-exact INT8+FP32)
          - ``"compact_int7"``: `16 + 3584 + 128 = 3728` -> **4,096 B** (1 sector, zero spill, inline FP32 scales)
          - ``"split_scales"``: `4096`                   -> **4,096 B** (1 sector, zero spill, bit-exact INT8, DRAM FP32 scales)
      - ``B=16, D=256`` (Qwen3.8-27B):
          - ``"padded"``:       `16 + 8192 + 128 = 8336` -> **12,288 B** (3 sectors)
          - ``"compact_int7"``: `16 + 7168 + 128 = 7312` -> **8,192 B** (2 sectors, zero spill, inline FP32 scales)
          - ``"split_scales"``: `8192`                   -> **8,192 B** (2 sectors, zero spill, bit-exact INT8, DRAM FP32 scales)
    """
    if block_size <= 0 or head_dim <= 0:
        raise ValueError(f"block_size ({block_size}) and head_dim ({head_dim}) must be positive")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    if mode == "padded":
        raw = _HEADER_SIZE + 2 * block_size * head_dim + 2 * block_size * 4
        return _ceil_sector(raw, alignment)
    if mode == "compact_int7":
        raw = _HEADER_SIZE + _packed_int7_nbytes(2 * block_size * head_dim) + 2 * block_size * 4
        return _ceil_sector(raw, alignment)
    if mode == "split_scales":
        raw = 2 * block_size * head_dim
        return _ceil_sector(raw, alignment)
    raise ValueError(f"Unsupported pack mode: {mode!r}")


def _to_numpy_int8(x: torch.Tensor | np.ndarray, expected_shape: tuple[int, int]) -> np.ndarray:
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if arr.dtype != np.int8:
        raise TypeError(f"Expected int8 array/tensor, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {arr.shape}")
    return np.ascontiguousarray(arr)


def _to_numpy_scale_f32(x: torch.Tensor | np.ndarray, block_size: int) -> np.ndarray:
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if arr.shape == (block_size, 1):
        arr = arr.reshape(block_size)
    elif arr.shape != (block_size,):
        raise ValueError(f"Expected scale shape ({block_size}, 1) or ({block_size},), got {arr.shape}")
    return np.ascontiguousarray(arr)


def _pack_signed_int7(q7: np.ndarray) -> np.ndarray:
    """Bit-pack signed 7-bit integers in `[-63, 63]` into `ceil(N / 8) * 7` uint8 bytes."""
    flat = np.ascontiguousarray(q7, dtype=np.int16).ravel()
    u = (flat + 63).astype(np.uint8)
    n = u.size
    rem = n % 8
    if rem:
        u = np.pad(u, (0, 8 - rem), mode="constant", constant_values=0)
    g = u.reshape(-1, 8)
    out = np.empty((g.shape[0], 7), dtype=np.uint8)
    out[:, 0] = g[:, 0] | ((g[:, 1] & 0x01) << 7)
    out[:, 1] = (g[:, 1] >> 1) | ((g[:, 2] & 0x03) << 6)
    out[:, 2] = (g[:, 2] >> 2) | ((g[:, 3] & 0x07) << 5)
    out[:, 3] = (g[:, 3] >> 3) | ((g[:, 4] & 0x0F) << 4)
    out[:, 4] = (g[:, 4] >> 4) | ((g[:, 5] & 0x1F) << 3)
    out[:, 5] = (g[:, 5] >> 5) | ((g[:, 6] & 0x3F) << 2)
    out[:, 6] = (g[:, 6] >> 6) | ((g[:, 7] & 0x7F) << 1)
    return out.ravel()


def _unpack_signed_int7(packed: np.ndarray, num_elems: int) -> np.ndarray:
    """Unpack `ceil(num_elems / 8) * 7` uint8 bytes back to signed int16 in `[-63, 63]`."""
    groups = (num_elems + 7) // 8
    b = np.ascontiguousarray(packed[: groups * 7], dtype=np.uint8).reshape(groups, 7)
    u = np.empty((groups, 8), dtype=np.uint8)
    u[:, 0] = b[:, 0] & 0x7F
    u[:, 1] = ((b[:, 0] >> 7) | ((b[:, 1] & 0x3F) << 1)) & 0x7F
    u[:, 2] = ((b[:, 1] >> 6) | ((b[:, 2] & 0x1F) << 2)) & 0x7F
    u[:, 3] = ((b[:, 2] >> 5) | ((b[:, 3] & 0x0F) << 3)) & 0x7F
    u[:, 4] = ((b[:, 3] >> 4) | ((b[:, 4] & 0x07) << 4)) & 0x7F
    u[:, 5] = ((b[:, 4] >> 3) | ((b[:, 5] & 0x03) << 5)) & 0x7F
    u[:, 6] = ((b[:, 5] >> 2) | ((b[:, 6] & 0x01) << 6)) & 0x7F
    u[:, 7] = (b[:, 6] >> 1) & 0x7F
    return u.ravel()[:num_elems].astype(np.int16) - 63


def pack_kv_block_aligned(
    k_int8: torch.Tensor | np.ndarray,
    v_int8: torch.Tensor | np.ndarray,
    k_scale_f32: torch.Tensor | np.ndarray,
    v_scale_f32: torch.Tensor | np.ndarray,
    *,
    mode: PackMode = "padded",
    alignment: int = SECTOR_BYTES,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Pack one `(B, D)` INT8 KV block + FP32 per-token scales into an exact 4096-byte multiple.

    Returns a contiguous `uint8` 1-D NumPy array of length `aligned_block_bytes(B, D, mode, alignment)`.
    In ``"split_scales"`` mode, only `(K_int8, V_int8)` are written into the sector-aligned buffer
    so `(B=16, D=128)` occupies exactly 4,096 B and `(B=16, D=256)` occupies exactly 8,192 B;
    callers pass the out-of-band FP32 scales back to `unpack_kv_block_aligned(..., k_scale_f32=..., v_scale_f32=...)`.
    """
    k_arr = k_int8.detach().cpu().numpy() if isinstance(k_int8, torch.Tensor) else np.asarray(k_int8)
    if k_arr.ndim != 2:
        raise ValueError(f"Expected 2-D (B, D) k_int8, got shape {k_arr.shape}")
    B, D = int(k_arr.shape[0]), int(k_arr.shape[1])
    k_np = _to_numpy_int8(k_arr, (B, D))
    v_np = _to_numpy_int8(v_int8, (B, D))
    ks_np = _to_numpy_scale_f32(k_scale_f32, B)
    vs_np = _to_numpy_scale_f32(v_scale_f32, B)

    total_bytes = aligned_block_bytes(B, D, mode=mode, alignment=alignment)
    if out is not None:
        if out.dtype != np.uint8 or out.shape != (total_bytes,):
            raise ValueError(f"out buffer must be uint8 with shape ({total_bytes},), got {out.dtype} {out.shape}")
        buf = out
        buf.fill(0)
    else:
        buf = np.zeros(total_bytes, dtype=np.uint8)

    if mode == "split_scales":
        kv_nbytes = B * D
        buf[:kv_nbytes] = k_np.view(np.uint8).ravel()
        buf[kv_nbytes : 2 * kv_nbytes] = v_np.view(np.uint8).ravel()
        return buf

    header = struct.pack(_HEADER_FMT, _HEADER_MAGIC, _MODE_TO_ID[mode], 0, B, D, 0)
    buf[:_HEADER_SIZE] = np.frombuffer(header, dtype=np.uint8)
    pos = _HEADER_SIZE

    if mode == "padded":
        kv_nbytes = B * D
        buf[pos : pos + kv_nbytes] = k_np.view(np.uint8).ravel()
        pos += kv_nbytes
        buf[pos : pos + kv_nbytes] = v_np.view(np.uint8).ravel()
        pos += kv_nbytes
        s_nbytes = B * 4
        buf[pos : pos + s_nbytes] = ks_np.view(np.uint8).ravel()
        pos += s_nbytes
        buf[pos : pos + s_nbytes] = vs_np.view(np.uint8).ravel()
        return buf

    if mode == "compact_int7":
        # Rescale int8 [-127, 127] with FP32 scale s_8 -> signed int7 [-63, 63] with FP32 scale s_7.
        # On unpack, (2 * q_7) in [-126, 126] paired with (0.5 * s_7) incurs ZERO additional rounding loss
        # and keeps full FP32 exponent range (immune to BF16 >8.32e6 outliers).
        scale_ratio = np.float32(127.0 / 63.0)
        inv_ratio = np.float32(63.0 / 127.0)
        kv_cat = np.concatenate([k_np.ravel(), v_np.ravel()])
        q7 = np.clip(np.rint(kv_cat.astype(np.float32) * inv_ratio), -63, 63).astype(np.int16)
        packed_kv = _pack_signed_int7(q7)
        buf[pos : pos + packed_kv.size] = packed_kv
        pos += packed_kv.size

        ks7 = (ks_np * scale_ratio).astype(np.float32)
        vs7 = (vs_np * scale_ratio).astype(np.float32)
        s_nbytes = B * 4
        buf[pos : pos + s_nbytes] = ks7.view(np.uint8).ravel()
        pos += s_nbytes
        buf[pos : pos + s_nbytes] = vs7.view(np.uint8).ravel()
        return buf

    raise ValueError(f"Unsupported pack mode: {mode!r}")


def unpack_kv_block_aligned(
    buf: bytes | bytearray | memoryview | np.ndarray,
    block_size: int,
    head_dim: int,
    *,
    mode: PackMode = "padded",
    alignment: int = SECTOR_BYTES,
    k_scale_f32: torch.Tensor | np.ndarray | None = None,
    v_scale_f32: torch.Tensor | np.ndarray | None = None,
    as_torch: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Unpack a sector-aligned KV block back to `(K_int8, V_int8, K_scale_f32, V_scale_f32)`.

    Output shapes match `TieredKVPool`: `(B, D)` int8 for K/V and `(B, 1)` float32 for scales.
    """
    raw = np.frombuffer(buf, dtype=np.uint8) if not isinstance(buf, np.ndarray) else np.ascontiguousarray(buf, dtype=np.uint8).ravel()
    expected = aligned_block_bytes(block_size, head_dim, mode=mode, alignment=alignment)
    if raw.size != expected:
        raise ValueError(f"Aligned block buffer length {raw.size} != expected {expected} for mode={mode!r}")
    if raw.size % alignment != 0:
        raise ValueError(f"Buffer length {raw.size} is not a multiple of alignment={alignment}")

    B, D = block_size, head_dim

    if mode == "split_scales":
        if k_scale_f32 is None or v_scale_f32 is None:
            raise ValueError("split_scales unpack requires out-of-band k_scale_f32 and v_scale_f32")
        kv_nbytes = B * D
        k_np = raw[:kv_nbytes].view(np.int8).reshape(B, D).copy()
        v_np = raw[kv_nbytes : 2 * kv_nbytes].view(np.int8).reshape(B, D).copy()
        ks_np = _to_numpy_scale_f32(k_scale_f32, B).reshape(B, 1).copy()
        vs_np = _to_numpy_scale_f32(v_scale_f32, B).reshape(B, 1).copy()
    else:
        magic, mode_id, _res, hdr_b, hdr_d, _flags = struct.unpack(_HEADER_FMT, raw[:_HEADER_SIZE].tobytes())
        if magic != _HEADER_MAGIC:
            raise ValueError(f"Corrupt block header magic: {magic!r}")
        if _ID_TO_MODE.get(mode_id) != mode:
            raise ValueError(f"Block mode mismatch: header has {_ID_TO_MODE.get(mode_id)!r}, expected {mode!r}")
        if hdr_b != B or hdr_d != D:
            raise ValueError(f"Block geometry mismatch: header has ({hdr_b}, {hdr_d}), expected ({B}, {D})")
        pos = _HEADER_SIZE

        if mode == "padded":
            kv_nbytes = B * D
            k_np = raw[pos : pos + kv_nbytes].view(np.int8).reshape(B, D).copy()
            pos += kv_nbytes
            v_np = raw[pos : pos + kv_nbytes].view(np.int8).reshape(B, D).copy()
            pos += kv_nbytes
            s_nbytes = B * 4
            ks_np = raw[pos : pos + s_nbytes].view(np.float32).reshape(B, 1).copy()
            pos += s_nbytes
            vs_np = raw[pos : pos + s_nbytes].view(np.float32).reshape(B, 1).copy()
        elif mode == "compact_int7":
            kv_packed_nbytes = _packed_int7_nbytes(2 * B * D)
            q7 = _unpack_signed_int7(raw[pos : pos + kv_packed_nbytes], 2 * B * D)
            pos += kv_packed_nbytes
            q8_all = (q7 * 2).astype(np.int8)
            k_np = q8_all[: B * D].reshape(B, D).copy()
            v_np = q8_all[B * D :].reshape(B, D).copy()
            s_nbytes = B * 4
            ks_np = (raw[pos : pos + s_nbytes].view(np.float32).reshape(B, 1) * np.float32(0.5)).copy()
            pos += s_nbytes
            vs_np = (raw[pos : pos + s_nbytes].view(np.float32).reshape(B, 1) * np.float32(0.5)).copy()
        else:
            raise ValueError(f"Unsupported pack mode: {mode!r}")

    if as_torch:
        return (
            torch.from_numpy(k_np),
            torch.from_numpy(v_np),
            torch.from_numpy(ks_np),
            torch.from_numpy(vs_np),
        )
    return k_np, v_np, ks_np, vs_np


# ---------------------------------------------------------------------------
# Async Multi-Threaded O_DIRECT NVMe Block Store
# ---------------------------------------------------------------------------


class NVMeBlockStore:
    """Async multi-threaded `pread`/`pwrite` block store backed by a pre-allocated flat file.

    Automatically detects `O_DIRECT` support on the target directory (testing a real 4096-byte
    aligned I/O) and falls back cleanly to buffered I/O with `self.o_direct_active = False`.
    Uses `ctypes` bindings to `libc.pread`/`libc.pwrite` (which release the Python GIL) over
    pooled 4096-byte aligned buffers so multi-threaded batches saturate real NVMe queues.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        block_bytes: int,
        capacity_blocks: int,
        *,
        num_workers: int = 16,
        use_o_direct: bool = True,
        preallocate: bool = True,
        max_coalesced_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if block_bytes <= 0 or (block_bytes % SECTOR_BYTES) != 0:
            raise ValueError(f"block_bytes must be a positive multiple of {SECTOR_BYTES}, got {block_bytes}")
        if capacity_blocks <= 0:
            raise ValueError(f"capacity_blocks must be positive, got {capacity_blocks}")
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")

        self.path = os.fspath(path)
        self.block_bytes = int(block_bytes)
        self.capacity_blocks = int(capacity_blocks)
        self.total_bytes = self.block_bytes * self.capacity_blocks
        self.num_workers = int(num_workers)
        self.max_coalesced_bytes = max(self.block_bytes, (int(max_coalesced_bytes) // SECTOR_BYTES) * SECTOR_BYTES)
        self._closed = False

        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        self.o_direct_active = False
        self.o_direct_fallback_reason: str | None = None
        self._fd = self._open_backing_file(use_o_direct=use_o_direct, preallocate=preallocate)

        self._use_libc_io = _LIBC_PREAD is not None and _LIBC_PWRITE is not None
        self._buf_pool: queue.SimpleQueue[AlignedBuffer] = queue.SimpleQueue()
        self._all_buffers: list[AlignedBuffer] = []
        self._buf_lock = threading.Lock()
        for _ in range(self.num_workers):
            ab = AlignedBuffer(self.block_bytes, alignment=SECTOR_BYTES)
            self._all_buffers.append(ab)
            self._buf_pool.put(ab)

        self._executor = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="oasiskv-nvme")

    def _open_backing_file(self, *, use_o_direct: bool, preallocate: bool) -> int:
        base_flags = os.O_CREAT | os.O_RDWR
        fd: int | None = None
        if use_o_direct and hasattr(os, "O_DIRECT") and _LIBC_PREAD is not None and _LIBC_PWRITE is not None:
            try:
                fd = os.open(self.path, base_flags | os.O_DIRECT, 0o644)
                st = os.fstat(fd)
                # Verify an actual 4096-byte aligned O_DIRECT I/O succeeds on this filesystem
                with AlignedBuffer(SECTOR_BYTES, alignment=SECTOR_BYTES) as probe:
                    if st.st_size >= SECTOR_BYTES:
                        _libc_pread_all(fd, probe.ptr, SECTOR_BYTES, 0)
                    elif st.st_size == 0:
                        probe.array.fill(0)
                        _libc_pwrite_all(fd, probe.ptr, SECTOR_BYTES, 0)
                    else:
                        # Non-empty sub-sector file: extend cleanly via ftruncate before aligned read probe
                        os.ftruncate(fd, SECTOR_BYTES)
                        _libc_pread_all(fd, probe.ptr, SECTOR_BYTES, 0)
                self.o_direct_active = True
            except OSError as exc:
                self.o_direct_fallback_reason = f"O_DIRECT probe failed ({exc})"
                if fd is not None:
                    os.close(fd)
                    fd = None
        elif not use_o_direct:
            self.o_direct_fallback_reason = "O_DIRECT disabled by caller"
        elif not hasattr(os, "O_DIRECT"):
            self.o_direct_fallback_reason = "os.O_DIRECT unavailable on this platform"
        else:
            self.o_direct_fallback_reason = "libc pread/pwrite unavailable"

        if fd is None:
            fd = os.open(self.path, base_flags, 0o644)
            self.o_direct_active = False

        if preallocate:
            st = os.fstat(fd)
            if st.st_size < self.total_bytes:
                allocated = False
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(fd, 0, self.total_bytes)
                        allocated = True
                    except OSError:
                        allocated = False
                if not allocated:
                    os.ftruncate(fd, self.total_bytes)
        return fd

    def _validate_slot(self, slot_id: int) -> int:
        s = int(slot_id)
        if s < 0 or s >= self.capacity_blocks:
            raise IndexError(f"slot_id {s} out of range [0, {self.capacity_blocks})")
        return s

    def _borrow_buffer(self, min_bytes: int) -> AlignedBuffer:
        buf = self._buf_pool.get()
        if buf.size >= min_bytes:
            return buf
        # Grow this worker's reusable aligned buffer on demand (e.g., for large coalesced writes)
        new_size = _ceil_sector(min_bytes, SECTOR_BYTES)
        new_buf = AlignedBuffer(new_size, alignment=SECTOR_BYTES)
        with self._buf_lock:
            try:
                self._all_buffers.remove(buf)
            except ValueError:
                pass
            self._all_buffers.append(new_buf)
        buf.close()
        return new_buf

    def _write_slot_sync(self, slot_id: int, payload: bytes | bytearray | memoryview | np.ndarray) -> int:
        s = self._validate_slot(slot_id)
        arr = (
            np.ascontiguousarray(payload, dtype=np.uint8).ravel()
            if isinstance(payload, np.ndarray)
            else np.frombuffer(payload, dtype=np.uint8)
        )
        if arr.size != self.block_bytes:
            raise ValueError(f"Payload length {arr.size} != block_bytes {self.block_bytes}")
        offset = s * self.block_bytes

        if self._use_libc_io:
            buf = self._borrow_buffer(self.block_bytes)
            try:
                buf.array[: self.block_bytes] = arr
                return _libc_pwrite_all(
                    self._fd, buf.ptr, self.block_bytes, offset, direct=self.o_direct_active
                )
            finally:
                self._buf_pool.put(buf)
        return _os_pwrite_all(self._fd, arr.tobytes(), offset)

    def _read_slot_into_sync(self, slot_id: int, dst_row: np.ndarray) -> None:
        s = self._validate_slot(slot_id)
        offset = s * self.block_bytes
        if self._use_libc_io:
            buf = self._borrow_buffer(self.block_bytes)
            try:
                _libc_pread_all(
                    self._fd, buf.ptr, self.block_bytes, offset, direct=self.o_direct_active
                )
                dst_row[:] = buf.array[: self.block_bytes]
            finally:
                self._buf_pool.put(buf)
        else:
            data = os.pread(self._fd, self.block_bytes, offset)
            if len(data) != self.block_bytes:
                raise EOFError(f"Short pread at slot={s}: wanted {self.block_bytes}, got {len(data)}")
            dst_row[:] = np.frombuffer(data, dtype=np.uint8)

    def write_block(self, slot_id: int, payload: bytes | bytearray | memoryview | np.ndarray) -> int:
        """Synchronously write one sector-aligned block at `slot_id`."""
        if self._closed:
            raise RuntimeError("NVMeBlockStore is closed")
        return self._write_slot_sync(slot_id, payload)

    def read_block(self, slot_id: int) -> np.ndarray:
        """Synchronously read one sector-aligned block at `slot_id` into a `(block_bytes,)` uint8 array."""
        if self._closed:
            raise RuntimeError("NVMeBlockStore is closed")
        out = np.empty(self.block_bytes, dtype=np.uint8)
        self._read_slot_into_sync(slot_id, out)
        return out

    def write_blocks_async(
        self,
        slot_ids: Sequence[int] | np.ndarray,
        payloads: Sequence[bytes | bytearray | memoryview | np.ndarray] | np.ndarray,
    ) -> Future[int]:
        """Asynchronously write a batch of blocks; returns a Future resolving to total bytes written.

        When `payloads` is a contiguous `(N, block_bytes)` uint8 ndarray and `slot_ids` forms a
        contiguous ascending run, writes are automatically coalesced into multi-megabyte aligned
        chunks across workers for full sequential NVMe bandwidth.
        """
        if self._closed:
            raise RuntimeError("NVMeBlockStore is closed")
        slots = np.asarray(slot_ids, dtype=np.int64).ravel()
        n = int(slots.size)
        if n == 0:
            fut: Future[int] = Future()
            fut.set_result(0)
            return fut

        # Validate slot bounds up front
        if int(slots.min()) < 0 or int(slots.max()) >= self.capacity_blocks:
            raise IndexError(f"slot_ids out of range [0, {self.capacity_blocks})")

        # Fast contiguous coalesced write path (for sequential prefill throughput!)
        is_2d_np = (
            isinstance(payloads, np.ndarray)
            and payloads.dtype == np.uint8
            and payloads.ndim == 2
            and payloads.shape == (n, self.block_bytes)
        )
        is_contiguous_slots = n == 1 or bool(np.all(np.diff(slots) == 1))
        if is_2d_np and is_contiguous_slots and self._use_libc_io:
            data_2d = np.ascontiguousarray(payloads)
            start_slot = int(slots[0])
            chunk_blks = max(1, self.max_coalesced_bytes // self.block_bytes)
            chunks: list[tuple[int, int, int]] = []
            for blk_off in range(0, n, chunk_blks):
                cnt = min(chunk_blks, n - blk_off)
                chunks.append((start_slot + blk_off, blk_off, cnt))

            def _write_chunk(item: tuple[int, int, int]) -> int:
                s0, b0, cnt = item
                nbytes = cnt * self.block_bytes
                offset = s0 * self.block_bytes
                view = data_2d[b0 : b0 + cnt].ravel()
                buf = self._borrow_buffer(nbytes)
                try:
                    buf.array[:nbytes] = view
                    return _libc_pwrite_all(self._fd, buf.ptr, nbytes, offset)
                finally:
                    self._buf_pool.put(buf)

            # Dispatch chunks directly onto executor workers and aggregate in a lightweight Future
            chunk_futs = [self._executor.submit(_write_chunk, c) for c in chunks]
            return self._aggregate_int_futures(chunk_futs)

        # General scattered batch write path: partition across workers to minimize Python future overhead
        if isinstance(payloads, np.ndarray) and payloads.ndim == 2:
            if payloads.shape != (n, self.block_bytes) or payloads.dtype != np.uint8:
                raise ValueError(
                    f"2-D ndarray payloads must have shape ({n}, {self.block_bytes}) uint8, "
                    f"got {payloads.shape} {payloads.dtype}"
                )
            items_src: Sequence[bytes | bytearray | memoryview | np.ndarray] | np.ndarray = payloads
        else:
            if len(payloads) != n:
                raise ValueError(f"slot_ids length ({n}) != payloads length ({len(payloads)})")
            items_src = payloads

        n_shards = min(self.num_workers, n)
        shard_size = (n + n_shards - 1) // n_shards

        def _write_shard(start: int, end: int) -> int:
            total = 0
            buf = self._borrow_buffer(self.block_bytes) if self._use_libc_io else None
            try:
                for i in range(start, end):
                    s = int(slots[i])
                    p = items_src[i]
                    arr = (
                        np.ascontiguousarray(p, dtype=np.uint8).ravel()
                        if isinstance(p, np.ndarray)
                        else np.frombuffer(p, dtype=np.uint8)
                    )
                    if arr.size != self.block_bytes:
                        raise ValueError(f"Payload[{i}] length {arr.size} != block_bytes {self.block_bytes}")
                    offset = s * self.block_bytes
                    if buf is not None:
                        buf.array[: self.block_bytes] = arr
                        total += _libc_pwrite_all(
                            self._fd, buf.ptr, self.block_bytes, offset, direct=self.o_direct_active
                        )
                    else:
                        total += _os_pwrite_all(self._fd, arr.tobytes(), offset)
            finally:
                if buf is not None:
                    self._buf_pool.put(buf)
            return total

        shard_futs = [
            self._executor.submit(_write_shard, i, min(n, i + shard_size))
            for i in range(0, n, shard_size)
        ]
        return self._aggregate_int_futures(shard_futs)

    def read_blocks_async(
        self,
        slot_ids: Sequence[int] | np.ndarray,
        *,
        out: np.ndarray | None = None,
    ) -> Future[np.ndarray]:
        """Asynchronously read a batch of `N` blocks; returns a Future resolving to `(N, block_bytes)` uint8."""
        if self._closed:
            raise RuntimeError("NVMeBlockStore is closed")
        slots = np.asarray(slot_ids, dtype=np.int64).ravel()
        n = int(slots.size)
        if out is None:
            result_arr = np.empty((n, self.block_bytes), dtype=np.uint8)
        else:
            if out.dtype != np.uint8 or out.shape != (n, self.block_bytes):
                raise ValueError(
                    f"out must be uint8 with shape ({n}, {self.block_bytes}), got {out.dtype} {out.shape}"
                )
            result_arr = out

        if n == 0:
            fut: Future[np.ndarray] = Future()
            fut.set_result(result_arr)
            return fut

        if int(slots.min()) < 0 or int(slots.max()) >= self.capacity_blocks:
            raise IndexError(f"slot_ids out of range [0, {self.capacity_blocks})")

        n_shards = min(self.num_workers, n)
        shard_size = (n + n_shards - 1) // n_shards

        def _read_shard(start: int, end: int) -> None:
            buf = self._borrow_buffer(self.block_bytes) if self._use_libc_io else None
            try:
                for i in range(start, end):
                    s = int(slots[i])
                    offset = s * self.block_bytes
                    if buf is not None:
                        _libc_pread_all(self._fd, buf.ptr, self.block_bytes, offset)
                        result_arr[i] = buf.array[: self.block_bytes]
                    else:
                        data = os.pread(self._fd, self.block_bytes, offset)
                        if len(data) != self.block_bytes:
                            raise EOFError(f"Short pread at slot={s}: wanted {self.block_bytes}, got {len(data)}")
                        result_arr[i] = np.frombuffer(data, dtype=np.uint8)
            finally:
                if buf is not None:
                    self._buf_pool.put(buf)

        shard_futs = [
            self._executor.submit(_read_shard, i, min(n, i + shard_size))
            for i in range(0, n, shard_size)
        ]
        return self._aggregate_read_futures(shard_futs, result_arr)

    @staticmethod
    def _aggregate_int_futures(futs: list[Future[int]]) -> Future[int]:
        if len(futs) == 1:
            return futs[0]
        agg: Future[int] = Future()
        lock = threading.Lock()
        state = {"remaining": len(futs), "total": 0, "done": False}

        def _on_done(f: Future[int]) -> None:
            with lock:
                if state["done"]:
                    return
                exc = f.exception()
                if exc is not None:
                    state["done"] = True
                    agg.set_exception(exc)
                    return
                state["total"] += f.result()
                state["remaining"] -= 1
                if state["remaining"] == 0:
                    state["done"] = True
                    agg.set_result(state["total"])

        for f in futs:
            f.add_done_callback(_on_done)
        return agg

    @staticmethod
    def _aggregate_read_futures(futs: list[Future[None]], result_arr: np.ndarray) -> Future[np.ndarray]:
        agg: Future[np.ndarray] = Future()
        lock = threading.Lock()
        state = {"remaining": len(futs), "done": False}

        def _on_done(f: Future[None]) -> None:
            with lock:
                if state["done"]:
                    return
                exc = f.exception()
                if exc is not None:
                    state["done"] = True
                    agg.set_exception(exc)
                    return
                state["remaining"] -= 1
                if state["remaining"] == 0:
                    state["done"] = True
                    agg.set_result(result_arr)

        for f in futs:
            f.add_done_callback(_on_done)
        return agg

    def sync(self) -> None:
        """Flush file data to storage device."""
        if not self._closed:
            os.fsync(self._fd)

    def drop_page_cache(self) -> bool:
        """Evict OS page cache for this backing file (useful when `O_DIRECT` is inactive)."""
        if self._closed:
            return False
        os.fsync(self._fd)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
                return True
            except OSError:
                return False
        return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        with self._buf_lock:
            for ab in self._all_buffers:
                ab.close()
            self._all_buffers.clear()
        os.close(self._fd)

    def __enter__(self) -> NVMeBlockStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self.close()


# ---------------------------------------------------------------------------
# 3-Tier KV Manager (GPU HBM L1 -> DRAM L2 LRU Ring -> NVMe SSD L3)
# ---------------------------------------------------------------------------


@dataclass
class ThreeTierStats:
    l2_hits: int = 0
    l3_misses: int = 0
    l3_reads: int = 0
    l3_writes: int = 0
    l3_bytes_read: int = 0
    l3_bytes_written: int = 0
    l2_evictions: int = 0
    l2_clean_drops: int = 0
    fetch_latencies_ms: list[float] = field(default_factory=list)

    @property
    def total_lookups(self) -> int:
        return self.l2_hits + self.l3_misses

    @property
    def l2_hit_rate(self) -> float:
        denom = self.total_lookups
        return (self.l2_hits / denom) if denom > 0 else 1.0

    def _percentile(self, q: float) -> float:
        if not self.fetch_latencies_ms:
            return 0.0
        return float(np.percentile(self.fetch_latencies_ms, q))

    @property
    def p50_fetch_ms(self) -> float:
        return self._percentile(50.0)

    @property
    def p95_fetch_ms(self) -> float:
        return self._percentile(95.0)

    @property
    def p99_fetch_ms(self) -> float:
        return self._percentile(99.0)

    def summary(self) -> dict[str, float | int]:
        return {
            "l2_hits": self.l2_hits,
            "l3_misses": self.l3_misses,
            "l2_hit_rate": self.l2_hit_rate,
            "l3_reads": self.l3_reads,
            "l3_writes": self.l3_writes,
            "l3_bytes_read": self.l3_bytes_read,
            "l3_bytes_written": self.l3_bytes_written,
            "l2_evictions": self.l2_evictions,
            "l2_clean_drops": self.l2_clean_drops,
            "p50_fetch_ms": self.p50_fetch_ms,
            "p95_fetch_ms": self.p95_fetch_ms,
            "p99_fetch_ms": self.p99_fetch_ms,
        }


class ThreeTierKVManager:
    """3-tier KV cache coordinator: GPU HBM L1 -> bounded DRAM L2 LRU ring -> NVMe SSD L3.

    Wraps an existing `TieredKVPool` (without modifying `pool.py`) configured with
    `pcie_quant="int8"`. Evicted L2 blocks are flushed asynchronously to `NVMeBlockStore` L3;
    immutable blocks already persisted to L3 are dropped cleanly without redundant SSD writes.
    On GPU gather, L2 hits are served directly from DRAM and L3 misses are fetched in one
    batched async NVMe read into L2 staging slots before invoking `pool.fetch_blocks_uva`.
    """

    def __init__(
        self,
        pool: TieredKVPool,
        store: NVMeBlockStore,
        *,
        l2_capacity_blocks: int,
        pack_mode: PackMode = "padded",
        strict_l2_isolation: bool = True,
    ) -> None:
        if pool.cfg.pcie_quant != "int8":
            raise ValueError("ThreeTierKVManager requires TieredKVPool with pcie_quant='int8'")
        if l2_capacity_blocks <= 0:
            raise ValueError(f"l2_capacity_blocks must be positive, got {l2_capacity_blocks}")

        expected_bytes = aligned_block_bytes(pool.cfg.block_size, pool.cfg.head_dim, mode=pack_mode)
        if store.block_bytes != expected_bytes:
            raise ValueError(
                f"NVMeBlockStore block_bytes ({store.block_bytes}) != aligned_block_bytes "
                f"({expected_bytes}) for B={pool.cfg.block_size}, D={pool.cfg.head_dim}, mode={pack_mode!r}"
            )

        self.pool = pool
        self.cfg = pool.cfg
        self.store = store
        self.l2_capacity_blocks = int(l2_capacity_blocks)
        self.pack_mode: PackMode = pack_mode
        self.strict_l2_isolation = bool(strict_l2_isolation)

        B, D = self.cfg.block_size, self.cfg.head_dim
        pin = pool.device.type == "cuda"

        # Bounded DRAM L2 LRU ring buffers
        self.l2_k = torch.empty((self.l2_capacity_blocks, B, D), dtype=torch.int8, pin_memory=pin)
        self.l2_v = torch.empty((self.l2_capacity_blocks, B, D), dtype=torch.int8, pin_memory=pin)
        self.l2_k_scale = torch.empty((self.l2_capacity_blocks, B, 1), dtype=torch.float32, pin_memory=pin)
        self.l2_v_scale = torch.empty((self.l2_capacity_blocks, B, 1), dtype=torch.float32, pin_memory=pin)

        # Zero-copy NumPy views avoid PyTorch OpenMP thread-pool contention inside NVMe I/O callbacks
        self._l2_k_np = self.l2_k.numpy()
        self._l2_v_np = self.l2_v.numpy()
        self._l2_ks_np = self.l2_k_scale.numpy()
        self._l2_vs_np = self.l2_v_scale.numpy()
        assert self.pool.cpu_k_scale is not None and self.pool.cpu_v_scale is not None
        self._pool_k_np = self.pool.cpu_k.numpy()
        self._pool_v_np = self.pool.cpu_v.numpy()
        self._pool_ks_np = self.pool.cpu_k_scale.numpy()
        self._pool_vs_np = self.pool.cpu_v_scale.numpy()

        # L2 LRU directory: BlockKey -> l2_slot (oldest/LRU first, newest/MRU last)
        self._l2_lru: OrderedDict[BlockKey, int] = OrderedDict()
        self._l2_free_slots: list[int] = list(range(self.l2_capacity_blocks - 1, -1, -1))
        self._l2_dirty: set[BlockKey] = set()
        self._published_in_pool: set[BlockKey] = set()

        # L3 NVMe directory: committed slots (readable on SSD) vs reserved slots (allocated for in-flight write)
        self._l3_slot_map: dict[BlockKey, int] = {}
        self._l3_reserved_slots: dict[BlockKey, int] = {}
        self._next_l3_slot: int = 0

        # Monotonic per-key version prevents delayed L3 reads from clobbering newer L2 writes
        self._key_version: dict[BlockKey, int] = {}
        # Lease refcounts pin staged blocks in L2 until GPU UVA gather finishes
        self._pinned_keys: dict[BlockKey, int] = {}

        # Out-of-band FP32 scales in DRAM (used only when pack_mode == "split_scales"), versioned with payload
        self._split_scales: dict[BlockKey, tuple[int, np.ndarray, np.ndarray]] = {}

        # In-flight async L2->L3 write tracking + recoverable backups until write commits cleanly
        self._inflight_writes: dict[BlockKey, Future[int]] = {}
        self._inflight_backups: dict[
            BlockKey, tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._failed_backups: dict[
            BlockKey, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._pending_write_futures: list[Future[int]] = []
        self._lock = threading.RLock()

        self.stats = ThreeTierStats()

    @property
    def l2_occupancy(self) -> int:
        return len(self._l2_lru)

    @property
    def l3_resident_count(self) -> int:
        return len(self._l3_slot_map)

    def is_in_l2(self, key: BlockKey) -> bool:
        return key in self._l2_lru

    def is_in_l3(self, key: BlockKey) -> bool:
        return key in self._l3_slot_map

    def _reserve_l3_slot(self, key: BlockKey) -> int:
        existing = self._l3_slot_map.get(key)
        if existing is not None:
            return existing
        reserved = self._l3_reserved_slots.get(key)
        if reserved is not None:
            return reserved
        if self._next_l3_slot >= self.store.capacity_blocks:
            raise RuntimeError(
                f"NVMeBlockStore capacity ({self.store.capacity_blocks} blocks) exhausted"
            )
        slot = self._next_l3_slot
        self._next_l3_slot += 1
        self._l3_reserved_slots[key] = slot
        return slot

    def _pin_keys(self, keys: Sequence[BlockKey]) -> None:
        with self._lock:
            for k in keys:
                self._pinned_keys[k] = self._pinned_keys.get(k, 0) + 1

    def _unpin_keys(self, keys: Sequence[BlockKey]) -> None:
        with self._lock:
            for k in keys:
                cnt = self._pinned_keys.get(k, 0)
                if cnt <= 1:
                    self._pinned_keys.pop(k, None)
                else:
                    self._pinned_keys[k] = cnt - 1

    def _poison_pool_cpu_slot(self, key: BlockKey) -> None:
        """Zero out `pool.cpu_*` for an evicted block when `strict_l2_isolation=True`."""
        self._published_in_pool.discard(key)
        if not self.strict_l2_isolation:
            return
        layer, head, blk = key
        self._pool_k_np[layer, head, blk] = 0
        self._pool_v_np[layer, head, blk] = 0
        self._pool_ks_np[layer, head, blk] = 0.0
        self._pool_vs_np[layer, head, blk] = 0.0

    def _publish_l2_slot_to_pool(self, key: BlockKey, l2_slot: int, *, force: bool = False) -> None:
        """Stage a DRAM L2 block into `pool.cpu_*` for zero-modification `pool.fetch_blocks_uva`."""
        if not force and key in self._published_in_pool:
            return
        layer, head, blk = key
        self._pool_k_np[layer, head, blk] = self._l2_k_np[l2_slot]
        self._pool_v_np[layer, head, blk] = self._l2_v_np[l2_slot]
        self._pool_ks_np[layer, head, blk] = self._l2_ks_np[l2_slot]
        self._pool_vs_np[layer, head, blk] = self._l2_vs_np[l2_slot]
        self._published_in_pool.add(key)

    def _evict_one_l2_victim(
        self,
        protected: set[BlockKey],
        pending_flush_slots: list[int],
        pending_flush_payloads: list[np.ndarray],
        pending_flush_keys: list[BlockKey],
        pending_flush_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> int:
        victim_key: BlockKey | None = None
        for k in self._l2_lru:
            if k not in protected and self._pinned_keys.get(k, 0) == 0:
                victim_key = k
                break
        if victim_key is None:
            raise RuntimeError(
                f"Cannot evict from L2 (capacity={self.l2_capacity_blocks}): "
                f"all resident blocks are protected or pinned"
            )

        l2_slot = self._l2_lru[victim_key]
        needs_write = (victim_key not in self._l3_slot_map) or (victim_key in self._l2_dirty)
        if needs_write:
            # Reserve L3 slot BEFORE removing victim from L2 so capacity exhaustion leaves L2 intact
            l3_slot = self._reserve_l3_slot(victim_key)
            packed = pack_kv_block_aligned(
                self.l2_k[l2_slot],
                self.l2_v[l2_slot],
                self.l2_k_scale[l2_slot],
                self.l2_v_scale[l2_slot],
                mode=self.pack_mode,
            )
            ver = self._key_version.get(victim_key, 0)
            k_copy = self._l2_k_np[l2_slot].copy()
            v_copy = self._l2_v_np[l2_slot].copy()
            ks_copy = self._l2_ks_np[l2_slot].copy()
            vs_copy = self._l2_vs_np[l2_slot].copy()
            pending_flush_slots.append(l3_slot)
            pending_flush_payloads.append(packed)
            pending_flush_keys.append(victim_key)
            pending_flush_meta.append((ver, k_copy, v_copy, ks_copy, vs_copy))
            self._l2_dirty.discard(victim_key)
        else:
            self.stats.l2_clean_drops += 1

        self._l2_lru.pop(victim_key)
        self.stats.l2_evictions += 1
        self._poison_pool_cpu_slot(victim_key)
        return l2_slot

    def _submit_eviction_flushes(
        self,
        flush_slots: list[int],
        flush_payloads: list[np.ndarray],
        flush_keys: list[BlockKey],
        flush_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> Future[int] | None:
        """Submit async NVMe eviction flushes while holding `self._lock`. Never blocks inside lock."""
        if not flush_slots:
            return None
        # Deduplicate repeated l3_slots within one batch (keep latest payload) to prevent write-write races
        dedup: dict[
            int, tuple[np.ndarray, BlockKey, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = {}
        for s_id, payload, key, meta in zip(flush_slots, flush_payloads, flush_keys, flush_meta):
            dedup[s_id] = (payload, key, meta)
        unique_slots = list(dedup.keys())
        unique_payloads = [dedup[s][0] for s in unique_slots]
        unique_keys = [dedup[s][1] for s in unique_slots]
        unique_meta = [dedup[s][2] for s in unique_slots]

        batch_arr = np.stack(unique_payloads, axis=0)
        fut = self.store.write_blocks_async(unique_slots, batch_arr)
        self.stats.l3_writes += len(unique_slots)
        self.stats.l3_bytes_written += len(unique_slots) * self.store.block_bytes
        for s_id, k, meta in zip(unique_slots, unique_keys, unique_meta):
            ver, k_c, v_c, ks_c, vs_c = meta
            self._inflight_writes[k] = fut
            self._inflight_backups[k] = (ver, s_id, k_c, v_c, ks_c, vs_c)
        self._pending_write_futures.append(fut)

        def _cleanup_done(
            f: Future[int],
            slots_u: list[int] = unique_slots,
            keys_u: list[BlockKey] = unique_keys,
            meta_u: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = unique_meta,
        ) -> None:
            exc = f.exception()
            with self._lock:
                for s_id, k, (ver, k_c, v_c, ks_c, vs_c) in zip(slots_u, keys_u, meta_u):
                    if self._inflight_writes.get(k) is f:
                        self._inflight_writes.pop(k, None)
                    backup = self._inflight_backups.get(k)
                    if backup is not None and backup[0] == ver and backup[1] == s_id:
                        self._inflight_backups.pop(k, None)
                    if exc is None:
                        # Commit L3 residency ONLY after NVMe write succeeded
                        self._l3_slot_map[k] = s_id
                        self._l3_reserved_slots.pop(k, None)
                        if self.pack_mode == "split_scales":
                            cur_s = self._split_scales.get(k)
                            if cur_s is None or ver >= cur_s[0]:
                                self._split_scales[k] = (ver, ks_c, vs_c)
                        if k in self._failed_backups and self._failed_backups[k][0] <= ver:
                            self._failed_backups.pop(k, None)
                    else:
                        # Write failed: retain recoverable copy in _failed_backups if no newer version overwrote it
                        if self._key_version.get(k, 0) == ver and k not in self._l2_lru:
                            self._failed_backups[k] = (ver, k_c, v_c, ks_c, vs_c)

        fut.add_done_callback(_cleanup_done)
        return fut

    def _wait_inflight_keys(self, keys: Sequence[BlockKey]) -> None:
        futs_to_wait: list[Future[int]] = []
        with self._lock:
            seen_ids: set[int] = set()
            for k in keys:
                f = self._inflight_writes.get(k)
                if f is not None and id(f) not in seen_ids:
                    seen_ids.add(id(f))
                    futs_to_wait.append(f)
        for f in futs_to_wait:
            f.result()

    def flush_pending_writes(self) -> None:
        """Wait for all in-flight asynchronous L2->L3 eviction writes to complete."""
        with self._lock:
            futs = list(self._pending_write_futures)
            self._pending_write_futures.clear()
        for f in futs:
            f.result()

    def _prune_completed_write_futures(self) -> None:
        if len(self._pending_write_futures) > 64:
            self._pending_write_futures = [f for f in self._pending_write_futures if not f.done()]

    def put_block(
        self,
        layer: int,
        head: int,
        block_id: int,
        k_int8: torch.Tensor,
        v_int8: torch.Tensor,
        k_scale_f32: torch.Tensor,
        v_scale_f32: torch.Tensor,
        *,
        sync_evictions: bool = False,
    ) -> Future[int] | None:
        """Insert or update one quantized KV block in the DRAM L2 ring, spilling LRU victims to L3."""
        return self.put_blocks_batch(
            [(layer, head, block_id)],
            [k_int8],
            [v_int8],
            [k_scale_f32],
            [v_scale_f32],
            sync_evictions=sync_evictions,
        )

    def put_blocks_batch(
        self,
        keys: Sequence[BlockKey],
        k_list: Sequence[torch.Tensor],
        v_list: Sequence[torch.Tensor],
        ks_list: Sequence[torch.Tensor],
        vs_list: Sequence[torch.Tensor],
        *,
        sync_evictions: bool = False,
    ) -> Future[int] | None:
        """Insert a batch of quantized KV blocks into L2 and asynchronously flush evicted victims to L3."""
        n = len(keys)
        if not (len(k_list) == len(v_list) == len(ks_list) == len(vs_list) == n):
            raise ValueError("All input sequences to put_blocks_batch must have identical length")
        if n == 0:
            return None

        flush_slots: list[int] = []
        flush_payloads: list[np.ndarray] = []
        flush_keys: list[BlockKey] = []
        flush_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        # Wait on any in-flight write for keys being overwritten so older writes can't race newer ones
        self._wait_inflight_keys(keys)

        fut: Future[int] | None = None
        with self._lock:
            self._prune_completed_write_futures()
            for idx, key in enumerate(keys):
                if key in self._l2_lru:
                    l2_slot = self._l2_lru[key]
                    self._l2_lru.move_to_end(key)
                elif self._l2_free_slots:
                    l2_slot = self._l2_free_slots.pop()
                    self._l2_lru[key] = l2_slot
                else:
                    l2_slot = self._evict_one_l2_victim(
                        protected=set(),
                        pending_flush_slots=flush_slots,
                        pending_flush_payloads=flush_payloads,
                        pending_flush_keys=flush_keys,
                        pending_flush_meta=flush_meta,
                    )
                    self._l2_lru[key] = l2_slot

                self._key_version[key] = self._key_version.get(key, 0) + 1
                self._failed_backups.pop(key, None)
                self._l2_k_np[l2_slot] = k_list[idx].detach().cpu().numpy()
                self._l2_v_np[l2_slot] = v_list[idx].detach().cpu().numpy()
                self._l2_ks_np[l2_slot] = ks_list[idx].detach().cpu().numpy().reshape(self.cfg.block_size, 1)
                self._l2_vs_np[l2_slot] = vs_list[idx].detach().cpu().numpy().reshape(self.cfg.block_size, 1)
                self._l2_dirty.add(key)
                self._publish_l2_slot_to_pool(key, l2_slot, force=True)

            fut = self._submit_eviction_flushes(flush_slots, flush_payloads, flush_keys, flush_meta)

        # Wait strictly OUTSIDE self._lock so worker callbacks can acquire self._lock without deadlock
        if sync_evictions and fut is not None:
            try:
                fut.result()
            finally:
                with self._lock:
                    try:
                        self._pending_write_futures.remove(fut)
                    except ValueError:
                        pass
        return fut

    @torch.no_grad()
    def prefill_layer(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        req_idx: int = 0,
        sync_evictions: bool = False,
    ) -> Future[int] | None:
        """Prefill `pool` for `layer`, then ingest its quantized blocks into the L2/L3 hierarchy."""
        self.pool.prefill_layer(layer, k, v, req_idx=req_idx)
        return self.ingest_from_pool(layer, req_idx=req_idx, sync_evictions=sync_evictions)

    @torch.no_grad()
    def ingest_from_pool(
        self,
        layer: int,
        *,
        block_ids: Sequence[int] | None = None,
        req_idx: int = 0,
        sync_evictions: bool = False,
    ) -> Future[int] | None:
        """Copy quantized blocks from `pool.cpu_*` into L2 and spill excess blocks to NVMe L3."""
        assert self.pool.cpu_k_scale is not None and self.pool.cpu_v_scale is not None
        hs = self.pool._req_head_slice(req_idx)
        heads = list(range(hs.start, hs.stop))
        if block_ids is None:
            num_blks = self.pool.num_logical_blocks_for_layer(layer, req_idx=req_idx)
            blks = list(range(num_blks))
        else:
            blks = [int(b) for b in block_ids]

        keys: list[BlockKey] = []
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        ks_list: list[torch.Tensor] = []
        vs_list: list[torch.Tensor] = []
        for h in heads:
            for b in blks:
                keys.append((layer, h, b))
                k_list.append(self.pool.cpu_k[layer, h, b].clone())
                v_list.append(self.pool.cpu_v[layer, h, b].clone())
                ks_list.append(self.pool.cpu_k_scale[layer, h, b].clone())
                vs_list.append(self.pool.cpu_v_scale[layer, h, b].clone())

        return self.put_blocks_batch(
            keys, k_list, v_list, ks_list, vs_list, sync_evictions=sync_evictions
        )

    def flush_all_l2_to_l3(self, *, evict_from_l2: bool = False) -> Future[int] | None:
        """Persist all dirty/unpersisted L2 blocks to NVMe L3 (optionally clearing L2)."""
        flush_slots: list[int] = []
        flush_payloads: list[np.ndarray] = []
        flush_keys: list[BlockKey] = []
        flush_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        with self._lock:
            keys_snapshot = list(self._l2_lru.keys())
            for key in keys_snapshot:
                l2_slot = self._l2_lru[key]
                needs_write = (key not in self._l3_slot_map) or (key in self._l2_dirty)
                if needs_write:
                    l3_slot = self._reserve_l3_slot(key)
                    packed = pack_kv_block_aligned(
                        self.l2_k[l2_slot],
                        self.l2_v[l2_slot],
                        self.l2_k_scale[l2_slot],
                        self.l2_v_scale[l2_slot],
                        mode=self.pack_mode,
                    )
                    ver = self._key_version.get(key, 0)
                    flush_slots.append(l3_slot)
                    flush_payloads.append(packed)
                    flush_keys.append(key)
                    flush_meta.append((
                        ver,
                        self._l2_k_np[l2_slot].copy(),
                        self._l2_v_np[l2_slot].copy(),
                        self._l2_ks_np[l2_slot].copy(),
                        self._l2_vs_np[l2_slot].copy(),
                    ))
                    self._l2_dirty.discard(key)
                if evict_from_l2:
                    self._l2_lru.pop(key)
                    self._l2_free_slots.append(l2_slot)
                    self._poison_pool_cpu_slot(key)

            fut = self._submit_eviction_flushes(flush_slots, flush_payloads, flush_keys, flush_meta)

        if fut is not None:
            try:
                fut.result()
            finally:
                with self._lock:
                    try:
                        self._pending_write_futures.remove(fut)
                    except ValueError:
                        pass
        return fut

    def ensure_blocks_in_l2_async(
        self,
        keys: Sequence[BlockKey],
        *,
        publish_to_pool: bool = True,
    ) -> Future[tuple[int, int]]:
        """Ensure all requested `keys` are resident in DRAM L2 (and staged in `pool.cpu_*`).

        L2 hits are served immediately in RAM; L3 misses are read concurrently in one batched
        `NVMeBlockStore.read_blocks_async` call, unpacked, inserted into L2 (evicting unprotected
        LRU victims asynchronously to L3), and staged into `pool.cpu_*`.

        Returns a Future resolving to `(num_l2_hits, num_l3_misses)`.
        """
        t0 = time.perf_counter()
        # Deduplicate while preserving request order
        unique_keys: list[BlockKey] = list(dict.fromkeys(keys))
        if not unique_keys:
            fut: Future[tuple[int, int]] = Future()
            fut.set_result((0, 0))
            return fut

        if len(unique_keys) > self.l2_capacity_blocks:
            raise ValueError(
                f"Batch requests {len(unique_keys)} unique blocks, exceeding L2 capacity {self.l2_capacity_blocks}"
            )

        protected = set(unique_keys)
        # Ensure any in-flight L2->L3 flush for requested keys has landed before classifying hits/misses
        self._wait_inflight_keys(unique_keys)

        hits: list[BlockKey] = []
        misses: list[BlockKey] = []
        miss_l3_slots: list[int] = []
        miss_versions: list[int] = []
        miss_scales: list[tuple[np.ndarray, np.ndarray] | None] = []
        flush_slots_pre: list[int] = []
        flush_payloads_pre: list[np.ndarray] = []
        flush_keys_pre: list[BlockKey] = []
        flush_meta_pre: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        with self._lock:
            self._prune_completed_write_futures()
            for key in unique_keys:
                if key in self._l2_lru:
                    l2_slot = self._l2_lru[key]
                    self._l2_lru.move_to_end(key)
                    if publish_to_pool:
                        self._publish_l2_slot_to_pool(key, l2_slot)
                    hits.append(key)
                elif key in self._failed_backups:
                    # Recover block whose earlier L3 spill failed cleanly back into L2 (still dirty)
                    ver_b, k_c, v_c, ks_c, vs_c = self._failed_backups.pop(key)
                    if self._l2_free_slots:
                        l2_slot = self._l2_free_slots.pop()
                    else:
                        l2_slot = self._evict_one_l2_victim(
                            protected=protected,
                            pending_flush_slots=flush_slots_pre,
                            pending_flush_payloads=flush_payloads_pre,
                            pending_flush_keys=flush_keys_pre,
                            pending_flush_meta=flush_meta_pre,
                        )
                    self._l2_lru[key] = l2_slot
                    self._l2_k_np[l2_slot] = k_c
                    self._l2_v_np[l2_slot] = v_c
                    self._l2_ks_np[l2_slot] = ks_c
                    self._l2_vs_np[l2_slot] = vs_c
                    self._l2_dirty.add(key)
                    if publish_to_pool:
                        self._publish_l2_slot_to_pool(key, l2_slot, force=True)
                    hits.append(key)
                else:
                    l3_slot = self._l3_slot_map.get(key)
                    if l3_slot is None:
                        raise KeyError(f"Requested block {key} is neither in L2 DRAM nor in L3 NVMe")
                    misses.append(key)
                    miss_l3_slots.append(l3_slot)
                    miss_versions.append(self._key_version.get(key, 0))
                    if self.pack_mode == "split_scales":
                        sc_ver, ks_oob, vs_oob = self._split_scales[key]
                        miss_scales.append((ks_oob.copy(), vs_oob.copy()))
                    else:
                        miss_scales.append(None)

            self._submit_eviction_flushes(flush_slots_pre, flush_payloads_pre, flush_keys_pre, flush_meta_pre)
            self.stats.l2_hits += len(hits)
            self.stats.l3_misses += len(misses)

        if not misses:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.stats.fetch_latencies_ms.append(elapsed_ms)
            fut = Future()
            fut.set_result((len(hits), 0))
            return fut

        read_fut = self.store.read_blocks_async(miss_l3_slots)
        result_fut: Future[tuple[int, int]] = Future()

        def _on_read_complete(rf: Future[np.ndarray]) -> None:
            try:
                raw_batch = rf.result()  # (num_misses, block_bytes) uint8
                B, D = self.cfg.block_size, self.cfg.head_dim
                unpacked: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                for idx, key in enumerate(misses):
                    if self.pack_mode == "split_scales":
                        sc = miss_scales[idx]
                        assert sc is not None
                        item = unpack_kv_block_aligned(
                            raw_batch[idx],
                            B,
                            D,
                            mode="split_scales",
                            k_scale_f32=sc[0],
                            v_scale_f32=sc[1],
                            as_torch=False,
                        )
                    else:
                        item = unpack_kv_block_aligned(
                            raw_batch[idx],
                            B,
                            D,
                            mode=self.pack_mode,
                            as_torch=False,
                        )
                    unpacked.append(item)  # type: ignore[arg-type]

                flush_slots: list[int] = []
                flush_payloads: list[np.ndarray] = []
                flush_keys: list[BlockKey] = []
                flush_meta: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

                with self._lock:
                    self.stats.l3_reads += len(misses)
                    self.stats.l3_bytes_read += len(misses) * self.store.block_bytes

                    for key, read_ver, (k_np, v_np, ks_np, vs_np) in zip(misses, miss_versions, unpacked):
                        # Guard against delayed read clobbering a newer put() that happened mid-read!
                        if self._key_version.get(key, 0) != read_ver:
                            continue
                        if key in self._l2_lru:
                            l2_slot = self._l2_lru[key]
                            self._l2_lru.move_to_end(key)
                            if publish_to_pool:
                                self._publish_l2_slot_to_pool(key, l2_slot)
                            continue
                        if self._l2_free_slots:
                            l2_slot = self._l2_free_slots.pop()
                            self._l2_lru[key] = l2_slot
                        else:
                            l2_slot = self._evict_one_l2_victim(
                                protected=protected,
                                pending_flush_slots=flush_slots,
                                pending_flush_payloads=flush_payloads,
                                pending_flush_keys=flush_keys,
                                pending_flush_meta=flush_meta,
                            )
                            self._l2_lru[key] = l2_slot

                        self._l2_k_np[l2_slot] = k_np
                        self._l2_v_np[l2_slot] = v_np
                        self._l2_ks_np[l2_slot] = ks_np
                        self._l2_vs_np[l2_slot] = vs_np
                        self._l2_dirty.discard(key)  # clean copy straight from L3!
                        if publish_to_pool:
                            self._publish_l2_slot_to_pool(key, l2_slot, force=True)

                    self._submit_eviction_flushes(flush_slots, flush_payloads, flush_keys, flush_meta)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.stats.fetch_latencies_ms.append(elapsed_ms)

                result_fut.set_result((len(hits), len(misses)))
            except BaseException as exc:
                result_fut.set_exception(exc)

        read_fut.add_done_callback(_on_read_complete)
        return result_fut

    def stage_for_gpu_gather_async(
        self,
        layer: int,
        src_cpu_blocks: torch.Tensor,
        admit_valid: torch.Tensor,
        *,
        req_idx: int = 0,
    ) -> Future[tuple[int, int]]:
        """Stage all valid blocks in `(src_cpu_blocks, admit_valid)` from L3 -> L2 -> `pool.cpu_*`."""
        hs = self.pool._req_head_slice(req_idx)
        h_idx, c_idx = admit_valid.detach().cpu().nonzero(as_tuple=True)
        if h_idx.numel() == 0:
            fut: Future[tuple[int, int]] = Future()
            fut.set_result((0, 0))
            return fut
        src_cpu = src_cpu_blocks.detach().cpu()
        keys: list[BlockKey] = [
            (layer, int(h_idx[i].item()) + hs.start, int(src_cpu[h_idx[i], c_idx[i]].item()))
            for i in range(h_idx.numel())
        ]
        return self.ensure_blocks_in_l2_async(keys, publish_to_pool=True)

    @torch.no_grad()
    def fetch_to_gpu(
        self,
        layer: int,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        *,
        stream: torch.cuda.Stream | None = None,
        req_idx: int = 0,
    ) -> tuple[int, int]:
        """Full 3-tier fetch: NVMe L3 -> DRAM L2 staging -> GPU HBM L1 via `pool.fetch_blocks_uva`."""
        hs = self.pool._req_head_slice(req_idx)
        h_idx, c_idx = admit_valid.detach().cpu().nonzero(as_tuple=True)
        if h_idx.numel() == 0:
            return 0, 0
        src_cpu = src_cpu_blocks.detach().cpu()
        keys: list[BlockKey] = list(
            dict.fromkeys(
                (layer, int(h_idx[i].item()) + hs.start, int(src_cpu[h_idx[i], c_idx[i]].item()))
                for i in range(h_idx.numel())
            )
        )
        # Hold L2 lease on staged keys across UVA gather so concurrent evictions cannot zero pool.cpu_*
        self._pin_keys(keys)
        try:
            hits, misses = self.ensure_blocks_in_l2_async(keys, publish_to_pool=True).result()
            self.pool.fetch_blocks_uva(
                layer=layer,
                src_cpu_blocks=src_cpu_blocks,
                dst_gpu_slots=dst_gpu_slots,
                admit_valid=admit_valid,
                stream=stream,
                req_idx=req_idx,
            )
            if self.strict_l2_isolation and self.pool.device.type == "cuda":
                s = stream if stream is not None else torch.cuda.current_stream(self.pool.device)
                s.synchronize()
            return hits, misses
        finally:
            self._unpin_keys(keys)

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = ThreeTierStats()

    def close(self) -> None:
        self.flush_pending_writes()
        self.store.close()

    def __enter__(self) -> ThreeTierKVManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
