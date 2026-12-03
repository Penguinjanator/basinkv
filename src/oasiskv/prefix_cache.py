"""Persistent Compressed KV Prefix Cache & NVMe Tier-3 Session Spill for OasisKV.

Solves two systems walls simultaneously:
  1. **Prefill TTFT (50x-3,600x for coding agents):** Content-hashed block-aligned prefix cache
     storing OasisKV's compressed INT8 host slabs + compressed block index (`SphereIndex` INT4
     WHT or `Quest` INT8) + optional recurrent/GDN state. Resuming a 128K-256K repo only uploads
     `W` hot GPU pages + the tiny index (~85-345 MiB) to VRAM while keeping the full KV in host
     RAM, with zero re-prefill and zero index recomputation.
  2. **Expensive DDR5 Host RAM (NVMe Tier-3 Session Spill):** Hard byte budgets for both DDR5
     RAM LRU and NVMe SSD (`OKVP1` 4 KB-aligned atomic checkpoints with streaming CRC32 integrity
     and zero-copy `readinto` loading). LRU-evicted prefixes and paused multi-turn sessions spill
     sequentially to NVMe outside the cache lock so pinned DDR5 slabs are freed immediately and
     restored bit-identically on the next turn.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Callable, Literal, Sequence
import zlib

import torch

from .config import OasisConfig

SECTOR_BYTES = 4096
_IO_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming chunks for CRC32 & writes
_OKVP_MAGIC = b"OKVP1\x00\x00\x00"  # 8 bytes
_OKVP_VERSION = 1
# magic(8s), version(I), header_json_len(I), payload_crc32(I), flags(I), payload_bytes(Q) = 32 bytes
_OKVP_PREFIX_FMT = "<8sIIIIQ"
_OKVP_PREFIX_SIZE = struct.calcsize(_OKVP_PREFIX_FMT)
_FLAG_HAS_CRC = 1
_SPHERE_SIGN_SEED = 2026

from oasiskv.wht_int4_kv import _WHT_KV_SIGN_SEED

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}

CacheTier = Literal["ram", "nvme"]
CacheMode = Literal["off", "ram", "nvme", "mixed"]
# `recurrent` snapshots hold lossless recurrent (Mamba / GDN conv + SSM) state that is valid ONLY at
# exactly `seq_len` tokens: they are never sliced, never sub-prefix indexed, and only exact-key lookups
# (`put_exact` / `lookup_exact_keys`) may serve them.
SnapshotKind = Literal["prefix", "session", "recurrent"]


def _align_up(n: int, align: int = SECTOR_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _tensor_uint8_mv(t: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
    """Return `(cpu_u8_owner, memoryview)` over a tensor's raw contiguous bytes (zero extra copy when CPU contiguous)."""
    t_cpu = t.detach().contiguous().cpu()
    if t_cpu.numel() == 0:
        return t_cpu, memoryview(b"")
    u8 = t_cpu.view(torch.uint8).reshape(-1)
    return u8, memoryview(u8.numpy())


def _crc32_mv(mv: memoryview, crc: int = 0) -> int:
    n = len(mv)
    pos = 0
    while pos < n:
        end = min(n, pos + _IO_CHUNK_BYTES)
        crc = zlib.crc32(mv[pos:end], crc)
        pos = end
    return crc


def _write_mv(f, mv: memoryview) -> None:
    n = len(mv)
    pos = 0
    while pos < n:
        end = min(n, pos + _IO_CHUNK_BYTES)
        f.write(mv[pos:end])
        pos = end


def _read_exact_into(f, mv: memoryview, path: Path) -> None:
    """Fill `mv` completely from file `f` via `readinto`, failing loudly on short read."""
    n = len(mv)
    pos = 0
    while pos < n:
        got = f.readinto(mv[pos:])
        if not got:
            raise ValueError(f"Truncated OKVP1 payload in {path}: read {pos} != {n} bytes")
        pos += got


def build_config_sig(cfg: OasisConfig, *, model_id: str = "") -> dict[str, Any]:
    """Build the canonical geometry + quantization compatibility signature for a snapshot."""
    kv_name = _DTYPE_TO_NAME.get(cfg.kv_dtype)
    if kv_name is None:
        raise ValueError(f"Unsupported kv_dtype for prefix caching: {cfg.kv_dtype}")
    return {
        "model_id": str(model_id),
        "byteorder": sys.byteorder,
        "num_layers": int(cfg.num_layers),
        "num_kv_heads": int(cfg.num_kv_heads),
        "block_size": int(cfg.block_size),
        "head_dim": int(cfg.head_dim),
        "kv_dtype": kv_name,
        "pcie_quant": str(cfg.pcie_quant),
        "index_quant": str(cfg.index_quant),
        "sphere_beta": float(cfg.sphere_beta),
        "sphere_rope_dim": int(cfg.resolved_sphere_rope_dim) if cfg.index_quant == "sphere_int4" else 0,
        "sphere_sign_seed": _SPHERE_SIGN_SEED if cfg.index_quant == "sphere_int4" else 0,
        "wht_kv_sign_seed": _WHT_KV_SIGN_SEED if cfg.pcie_quant == "wht_int4" else 0,
        "resident_blocks": int(cfg.resident_blocks),
        "sink_blocks": int(cfg.sink_blocks),
        "local_blocks": int(cfg.local_blocks),
    }


def config_sig_namespace(config_sig: dict[str, Any]) -> str:
    """Stable SHA-256 namespace salt derived from `config_sig`."""
    canonical = json.dumps(config_sig, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:32]


def chain_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    namespace: str,
) -> list[str]:
    """Compute chained SHA-256 hex digests for every complete `block_size`-token prefix block.

    `hashes[k]` uniquely identifies the exact prefix `token_ids[: (k + 1) * block_size]`
    within `namespace` (model + geometry + quant config).
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    n_full = len(token_ids) // block_size
    if n_full == 0:
        return []
    prev = hashlib.sha256(f"OKVP1-NS:{namespace}:{block_size}".encode("utf-8")).digest()
    out: list[str] = []
    pack_fmt = f"<{block_size}q"
    for b in range(n_full):
        start = b * block_size
        block_bytes = struct.pack(pack_fmt, *(int(t) for t in token_ids[start : start + block_size]))
        h = hashlib.sha256(prev + block_bytes).digest()
        out.append(h.hex())
        prev = h
    return out


def swa_meta_from_resident_meta(resident_meta: Any) -> dict[str, Any] | None:
    """Parse `resident_meta["swa"]` into ints; None when absent or malformed (callers then fail closed)."""
    if not isinstance(resident_meta, dict):
        return None
    raw = resident_meta.get("swa")
    if not isinstance(raw, dict):
        return None
    try:
        vals = (raw["live_start"], raw["live_end"], raw["window_tokens"])
        if any(isinstance(v, bool) or (isinstance(v, float) and not math.isfinite(v)) for v in vals):
            return None
        live_start, live_end, window = (int(v) for v in vals)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if live_start < 0 or live_end <= live_start or window <= 0:
        return None
    return {**raw, "live_start": live_start, "live_end": live_end, "window_tokens": window}


def swa_window_covers(resident_meta: Any, seq_len: int, window_tokens: int) -> bool:
    """True iff the saved live SWA span covers the window `[max(0, seq_len - window_tokens), seq_len)`."""
    swa = swa_meta_from_resident_meta(resident_meta)
    if swa is None or seq_len <= 0:
        return False
    if swa["window_tokens"] != int(window_tokens):
        return False
    return swa["live_start"] <= max(0, seq_len - int(window_tokens)) and seq_len <= swa["live_end"]


@dataclass
class OasisKVSnapshot:
    """Compressed, GPU-independent snapshot of an OasisKV prefix or paused multi-turn session.

    All tensors are stored contiguous on CPU so snapshots can live in DDR5 RAM or serialize
    directly to NVMe (`OKVP1`) without holding any GPU VRAM or pinned host slabs.
    """

    key: str
    seq_len: int
    n_blocks: int
    config_sig: dict[str, Any]
    host_k: torch.Tensor
    host_v: torch.Tensor
    host_k_scale: torch.Tensor | None = None
    host_v_scale: torch.Tensor | None = None
    index_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    resident_exact: dict[str, torch.Tensor] | None = None
    resident_meta: dict[str, Any] | None = None
    recurrent_state: bytes | None = None
    kind: SnapshotKind = "prefix"
    prefix_hashes: list[str] | None = None
    # Lossless exact-dtype recurrent state tensors (serialized as `recurrent.<name>`); only for kind="recurrent".
    recurrent_tensors: dict[str, torch.Tensor] | None = None
    # Lossless exact-dtype sliding-window (SWA) KV for hybrid SWA models (serialized as `swa.<name>`):
    # `"k"`: (L_swa, T_live, H_swa, D_k) and `"v"`: (L_swa, T_live, H_swa, D_v) covering token positions
    # `[resident_meta["swa"]["live_start"], resident_meta["swa"]["live_end"])`.
    swa_tensors: dict[str, torch.Tensor] | None = None

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError(f"OasisKVSnapshot seq_len must be positive, got {self.seq_len}")
        if self.n_blocks <= 0:
            raise ValueError(f"OasisKVSnapshot n_blocks must be positive, got {self.n_blocks}")
        if self.recurrent_tensors and self.kind != "recurrent":
            raise ValueError("OasisKVSnapshot recurrent_tensors require kind='recurrent'")
        if self.swa_tensors is not None:
            if self.kind == "recurrent":
                raise ValueError("OasisKVSnapshot swa_tensors are not supported on kind='recurrent' snapshots")
            if set(self.swa_tensors) != {"k", "v"}:
                raise ValueError(
                    f"OasisKVSnapshot swa_tensors must have exactly keys {{'k', 'v'}}, got {sorted(self.swa_tensors)}"
                )

    def swa_meta(self) -> dict[str, Any] | None:
        """Return validated `resident_meta["swa"]` (`live_start`, `live_end`, `window_tokens`, ...) or None."""
        return swa_meta_from_resident_meta(self.resident_meta)

    def slice_blocks(self, n_blocks: int) -> "OasisKVSnapshot":
        """Return a block-aligned prefix view/copy of the first `n_blocks` blocks (`1 <= n_blocks <= self.n_blocks`)."""
        if n_blocks <= 0 or n_blocks > self.n_blocks:
            raise ValueError(f"slice_blocks: n_blocks ({n_blocks}) out of range [1, {self.n_blocks}]")
        if self.kind == "recurrent":
            if n_blocks == self.n_blocks:
                return self
            raise ValueError(
                "slice_blocks: recurrent snapshots are valid only at their exact saved boundary "
                f"({self.seq_len} tokens); refusing to slice to {n_blocks} blocks"
            )
        block_size = int(self.config_sig["block_size"])
        new_seq_len = n_blocks * block_size
        if n_blocks == self.n_blocks and self.seq_len == new_seq_len:
            return self
        new_swa: dict[str, torch.Tensor] | None = None
        new_meta: dict[str, Any] | None = None
        if self.swa_tensors is not None:
            swa = self.swa_meta()
            if swa is None:
                raise ValueError("slice_blocks: snapshot has swa_tensors but no valid resident_meta['swa']")
            live_start, live_end, window = swa["live_start"], swa["live_end"], swa["window_tokens"]
            req_start = max(0, new_seq_len - window)
            if live_start > req_start or new_seq_len > live_end:
                raise ValueError(
                    f"slice_blocks: required SWA window [{req_start}, {new_seq_len}) is not inside the saved "
                    f"live SWA span [{live_start}, {live_end}) (evicted before save)"
                )
            lo, hi = req_start - live_start, new_seq_len - live_start
            new_swa = {name: t[:, lo:hi].contiguous().clone() for name, t in self.swa_tensors.items()}
            new_meta = {"swa": {**swa, "live_start": req_start, "live_end": new_seq_len}}
        new_idx: dict[str, torch.Tensor] = {}
        idx_quant = self.config_sig.get("index_quant", "none")
        for k, v in self.index_tensors.items():
            if k in ("tail_k_min", "tail_k_max"):
                continue
            # All per-block index tensors have shape (L, H, nb, ...)
            new_idx[k] = v[:, :, :n_blocks].contiguous().clone()
        if idx_quant == "int8":
            # Derive exact FP32 tail stats for block n_blocks - 1 (Opus HIGH-1 invariant).
            new_idx["tail_k_min"] = (
                new_idx["k_min"][:, :, n_blocks - 1].float()
                * new_idx["k_min_scale"][:, :, n_blocks - 1].float()
            ).contiguous()
            new_idx["tail_k_max"] = (
                new_idx["k_max"][:, :, n_blocks - 1].float()
                * new_idx["k_max_scale"][:, :, n_blocks - 1].float()
            ).contiguous()
        new_hashes = self.prefix_hashes[:n_blocks] if self.prefix_hashes is not None else None
        new_key = new_hashes[-1] if new_hashes else self.key
        return OasisKVSnapshot(
            key=new_key,
            seq_len=new_seq_len,
            n_blocks=n_blocks,
            config_sig=dict(self.config_sig),
            host_k=self.host_k[:, :, :n_blocks].contiguous().clone(),
            host_v=self.host_v[:, :, :n_blocks].contiguous().clone(),
            host_k_scale=self.host_k_scale[:, :, :n_blocks].contiguous().clone() if self.host_k_scale is not None else None,
            host_v_scale=self.host_v_scale[:, :, :n_blocks].contiguous().clone() if self.host_v_scale is not None else None,
            index_tensors=new_idx,
            resident_exact=None,
            resident_meta=new_meta,
            recurrent_state=None,
            kind="prefix",
            prefix_hashes=new_hashes,
            swa_tensors=new_swa,
        )

    def validate_compatible(self, expected_sig: dict[str, Any]) -> None:
        """Fail loudly if snapshot geometry/quantization does not match target pool."""
        mismatches: list[str] = []
        for k, expected in expected_sig.items():
            actual = self.config_sig.get(k)
            if actual != expected:
                mismatches.append(f"{k}: snapshot={actual!r} != expected={expected!r}")
        if mismatches:
            raise ValueError("OasisKVSnapshot config mismatch: " + "; ".join(mismatches))

    def _named_tensors(self) -> list[tuple[str, torch.Tensor]]:
        items: list[tuple[str, torch.Tensor]] = [
            ("host_k", self.host_k),
            ("host_v", self.host_v),
        ]
        if self.host_k_scale is not None:
            items.append(("host_k_scale", self.host_k_scale))
        if self.host_v_scale is not None:
            items.append(("host_v_scale", self.host_v_scale))
        for name in sorted(self.index_tensors):
            items.append((f"index.{name}", self.index_tensors[name]))
        if self.resident_exact is not None:
            for name in sorted(self.resident_exact):
                items.append((f"resident.{name}", self.resident_exact[name]))
        if self.recurrent_tensors is not None:
            for name in sorted(self.recurrent_tensors):
                items.append((f"recurrent.{name}", self.recurrent_tensors[name]))
        if self.swa_tensors is not None:
            for name in sorted(self.swa_tensors):
                items.append((f"swa.{name}", self.swa_tensors[name]))
        return items

    def nbytes(self) -> int:
        total = sum(t.numel() * t.element_size() for _, t in self._named_tensors())
        if self.recurrent_state is not None:
            total += len(self.recurrent_state)
        return total

    def estimate_okvp1_size(self) -> int:
        """Exact or tight upper-bound 4 KB-aligned `OKVP1` file size before writing to disk."""
        payload_bytes = self.nbytes()
        payload_total = _align_up(payload_bytes, SECTOR_BYTES) if payload_bytes > 0 else 0
        # Build header manifest metadata without touching tensor bytes.
        tensor_manifest = []
        cursor = 0
        for name, tensor in self._named_tensors():
            dtype_name = _DTYPE_TO_NAME.get(tensor.dtype)
            if dtype_name is None:
                raise ValueError(f"Unsupported tensor dtype {tensor.dtype} for {name}")
            n_b = tensor.numel() * tensor.element_size()
            tensor_manifest.append(
                {
                    "name": name,
                    "dtype": dtype_name,
                    "shape": list(tensor.shape),
                    "offset": cursor,
                    "length": n_b,
                }
            )
            cursor += n_b
        rec_manifest = None
        if self.recurrent_state is not None:
            rec_manifest = {"offset": cursor, "length": len(self.recurrent_state)}
        manifest = {
            "key": self.key,
            "kind": self.kind,
            "byteorder": sys.byteorder,
            "seq_len": self.seq_len,
            "n_blocks": self.n_blocks,
            "config_sig": self.config_sig,
            "resident_meta": self.resident_meta,
            "prefix_hashes": self.prefix_hashes,
            "tensors": tensor_manifest,
            "recurrent_state": rec_manifest,
        }
        header_json = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        header_total = _align_up(_OKVP_PREFIX_SIZE + len(header_json), SECTOR_BYTES)
        return header_total + payload_total

    def save_okvp1_staged(
        self,
        path: str | Path,
        *,
        verify_crc: bool = True,
        fsync: bool = True,
    ) -> tuple[Path, int]:
        """Write and optionally fsync a 4 KB-aligned `OKVP1` file to a unique sibling temp path without renaming."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}")

        views: list[tuple[Any, memoryview]] = []
        tensor_manifest: list[dict[str, Any]] = []
        cursor = 0
        crc = 0

        for name, tensor in self._named_tensors():
            dtype_name = _DTYPE_TO_NAME.get(tensor.dtype)
            if dtype_name is None:
                raise ValueError(f"Unsupported tensor dtype {tensor.dtype} for {name}")
            owner, mv = _tensor_uint8_mv(tensor)
            tensor_manifest.append(
                {
                    "name": name,
                    "dtype": dtype_name,
                    "shape": list(tensor.shape),
                    "offset": cursor,
                    "length": len(mv),
                }
            )
            views.append((owner, mv))
            if verify_crc and len(mv) > 0:
                crc = _crc32_mv(mv, crc)
            cursor += len(mv)

        rec_manifest: dict[str, int] | None = None
        if self.recurrent_state is not None:
            rec_bytes = bytes(self.recurrent_state)
            rec_mv = memoryview(rec_bytes)
            rec_manifest = {"offset": cursor, "length": len(rec_mv)}
            views.append((rec_bytes, rec_mv))
            if verify_crc and len(rec_mv) > 0:
                crc = _crc32_mv(rec_mv, crc)
            cursor += len(rec_mv)

        payload_bytes = cursor
        manifest = {
            "key": self.key,
            "kind": self.kind,
            "byteorder": sys.byteorder,
            "seq_len": self.seq_len,
            "n_blocks": self.n_blocks,
            "config_sig": self.config_sig,
            "resident_meta": self.resident_meta,
            "prefix_hashes": self.prefix_hashes,
            "tensors": tensor_manifest,
            "recurrent_state": rec_manifest,
        }
        header_json = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        header_total = _align_up(_OKVP_PREFIX_SIZE + len(header_json), SECTOR_BYTES)
        header_pad = b"\x00" * (header_total - _OKVP_PREFIX_SIZE - len(header_json))
        payload_total = _align_up(payload_bytes, SECTOR_BYTES) if payload_bytes > 0 else 0
        payload_pad = b"\x00" * (payload_total - payload_bytes)
        flags = _FLAG_HAS_CRC if verify_crc else 0
        prefix = struct.pack(
            _OKVP_PREFIX_FMT,
            _OKVP_MAGIC,
            _OKVP_VERSION,
            len(header_json),
            crc & 0xFFFFFFFF,
            flags,
            payload_bytes,
        )

        try:
            with open(tmp, "wb") as f:
                f.write(prefix)
                f.write(header_json)
                f.write(header_pad)
                for _, mv in views:
                    if len(mv) > 0:
                        _write_mv(f, mv)
                if payload_pad:
                    f.write(payload_pad)
                f.flush()
                if fsync:
                    os.fsync(f.fileno())
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return tmp, header_total + payload_total

    def save_okvp1(self, path: str | Path, *, verify_crc: bool = True, fsync: bool = True) -> int:
        """Atomically stream snapshot to 4 KB-aligned `OKVP1` file (1x memory, zero full-payload copy)."""
        dst = Path(path)
        tmp, total_bytes = self.save_okvp1_staged(dst, verify_crc=verify_crc, fsync=fsync)
        try:
            os.replace(tmp, dst)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return total_bytes

    @classmethod
    def read_header_okvp1_file(
        cls, f: Any, *, source_name: str | Path = "<fd>"
    ) -> tuple[dict[str, Any], int, int, int, int]:
        """Read and validate an `OKVP1` header from an already-open binary file object."""
        p = Path(source_name)
        file_size = os.fstat(f.fileno()).st_size
        if file_size < _OKVP_PREFIX_SIZE:
            raise ValueError(f"OKVP1 file too small ({file_size} B): {p}")
        f.seek(0)
        prefix = f.read(_OKVP_PREFIX_SIZE)
        if len(prefix) < _OKVP_PREFIX_SIZE:
            raise ValueError(f"OKVP1 file too small ({len(prefix)} B): {p}")
        magic, ver, hdr_len, expected_crc, flags, payload_bytes = struct.unpack(_OKVP_PREFIX_FMT, prefix)
        if magic != _OKVP_MAGIC:
            raise ValueError(f"Invalid OKVP1 magic {magic!r} in {p}")
        if ver != _OKVP_VERSION:
            raise ValueError(f"Unsupported OKVP1 version {ver} in {p}")
        header_total = _align_up(_OKVP_PREFIX_SIZE + hdr_len, SECTOR_BYTES)
        if file_size < header_total + payload_bytes:
            raise ValueError(
                f"Truncated OKVP1 file {p}: size={file_size}, expected >= {header_total + payload_bytes}"
            )
        hdr_raw = f.read(hdr_len)
        manifest = json.loads(hdr_raw.decode("utf-8"))
        file_bo = manifest.get("byteorder")
        if file_bo is not None and file_bo != sys.byteorder:
            raise ValueError(f"OKVP1 byteorder mismatch in {p}: file={file_bo!r} != host={sys.byteorder!r}")
        return manifest, header_total, payload_bytes, expected_crc, flags

    @classmethod
    def read_header_okvp1(cls, path: str | Path) -> tuple[dict[str, Any], int, int, int, int]:
        """Read and validate only the header of an `OKVP1` file (fast startup indexing)."""
        p = Path(path)
        with open(p, "rb") as f:
            return cls.read_header_okvp1_file(f, source_name=p)

    @classmethod
    def load_okvp1_file(
        cls,
        f: Any,
        *,
        source_name: str | Path = "<fd>",
        verify_crc: bool = True,
    ) -> "OasisKVSnapshot":
        """Stream-load and validate an `OKVP1` snapshot from an already-open binary file object."""
        p = Path(source_name)
        manifest, header_total, payload_bytes, expected_crc, flags = cls.read_header_okvp1_file(f, source_name=p)
        check_crc = bool(verify_crc and (flags & _FLAG_HAS_CRC))

        host_k: torch.Tensor | None = None
        host_v: torch.Tensor | None = None
        host_k_scale: torch.Tensor | None = None
        host_v_scale: torch.Tensor | None = None
        index_tensors: dict[str, torch.Tensor] = {}
        resident_exact: dict[str, torch.Tensor] = {}
        recurrent_tensors: dict[str, torch.Tensor] = {}
        swa_tensors: dict[str, torch.Tensor] = {}
        rec_state: bytes | None = None

        crc = 0
        expected_off = 0
        f.seek(header_total)
        for entry in manifest["tensors"]:
            name = str(entry["name"])
            off = int(entry["offset"])
            length = int(entry["length"])
            dtype_name = str(entry["dtype"])
            shape_t = tuple(int(s) for s in entry["shape"])
            if dtype_name not in _NAME_TO_DTYPE:
                raise ValueError(f"Unsupported tensor dtype in OKVP1 checkpoint: {dtype_name!r}")
            dtype = _NAME_TO_DTYPE[dtype_name]
            numel = 1
            for s in shape_t:
                if s < 0:
                    raise ValueError(f"Invalid negative dimension in OKVP1 shape: {shape_t}")
                numel *= s
            expected_len = numel * torch.empty((), dtype=dtype).element_size()
            if length != expected_len:
                raise ValueError(
                    f"OKVP1 tensor byte length mismatch for {name} ({dtype_name}{shape_t}): "
                    f"got {length}, expected {expected_len}"
                )
            if off < 0 or length < 0 or off + length > payload_bytes:
                raise ValueError(f"Out-of-bounds tensor {name!r} slice [{off}:{off + length}] in {p}")
            if off != expected_off:
                if check_crc:
                    raise ValueError(f"Non-contiguous OKVP1 tensor layout at {name!r} in {p}")
                f.seek(header_total + off)

            if length == 0:
                t = torch.empty(shape_t, dtype=dtype)
            else:
                u8 = torch.empty((length,), dtype=torch.uint8)
                mv = memoryview(u8.numpy())
                _read_exact_into(f, mv, p)
                if check_crc:
                    crc = _crc32_mv(mv, crc)
                t = u8.view(dtype).reshape(shape_t)
            expected_off = off + length

            if name == "host_k":
                host_k = t
            elif name == "host_v":
                host_v = t
            elif name == "host_k_scale":
                host_k_scale = t
            elif name == "host_v_scale":
                host_v_scale = t
            elif name.startswith("index."):
                index_tensors[name[len("index.") :]] = t
            elif name.startswith("resident."):
                resident_exact[name[len("resident.") :]] = t
            elif name.startswith("recurrent."):
                recurrent_tensors[name[len("recurrent.") :]] = t
            elif name.startswith("swa."):
                swa_tensors[name[len("swa.") :]] = t
            else:
                raise ValueError(f"Unknown OKVP1 tensor name {name!r} in {p}")

        rec_meta = manifest.get("recurrent_state")
        if rec_meta is not None:
            r_off = int(rec_meta["offset"])
            r_len = int(rec_meta["length"])
            if r_off < 0 or r_len < 0 or r_off + r_len > payload_bytes:
                raise ValueError(f"Out-of-bounds recurrent_state slice in {p}")
            if r_off != expected_off:
                if check_crc:
                    raise ValueError(f"Non-contiguous OKVP1 recurrent_state layout in {p}")
                f.seek(header_total + r_off)
            if r_len == 0:
                rec_state = b""
            else:
                buf = bytearray(r_len)
                mv = memoryview(buf)
                _read_exact_into(f, mv, p)
                if check_crc:
                    crc = _crc32_mv(mv, crc)
                rec_state = bytes(buf)
            expected_off = r_off + r_len

        if check_crc:
            if expected_off != payload_bytes:
                raise ValueError(
                    f"OKVP1 payload coverage mismatch in {p}: covered {expected_off} != {payload_bytes}"
                )
            actual_crc = crc & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise ValueError(
                    f"Corrupted OKVP1 payload in {p}: crc32=0x{actual_crc:08x} != expected 0x{expected_crc:08x}"
                )

        if host_k is None or host_v is None:
            raise ValueError(f"OKVP1 file {p} missing required host_k/host_v tensors")

        return cls(
            key=str(manifest["key"]),
            seq_len=int(manifest["seq_len"]),
            n_blocks=int(manifest["n_blocks"]),
            config_sig=dict(manifest["config_sig"]),
            host_k=host_k,
            host_v=host_v,
            host_k_scale=host_k_scale,
            host_v_scale=host_v_scale,
            index_tensors=index_tensors,
            resident_exact=resident_exact if resident_exact else None,
            resident_meta=manifest.get("resident_meta"),
            recurrent_state=rec_state,
            kind=manifest.get("kind", "prefix"),
            prefix_hashes=manifest.get("prefix_hashes"),
            recurrent_tensors=recurrent_tensors if recurrent_tensors else None,
            swa_tensors=swa_tensors if swa_tensors else None,
        )

    @classmethod
    def load_okvp1(cls, path: str | Path, *, verify_crc: bool = True) -> "OasisKVSnapshot":
        """Stream-load and validate an `OKVP1` file directly into target tensors (`readinto`, 1x memory)."""
        p = Path(path)
        with open(p, "rb") as f:
            return cls.load_okvp1_file(f, source_name=p, verify_crc=verify_crc)


@dataclass
class PrefixCacheConfig:
    """Configuration for the 2-tier (DDR5 RAM LRU <-> NVMe SSD) `OasisPrefixCache`.

    `cache_mode`:
      - `"off"`:   disabled (0 RAM, 0 NVMe).
      - `"ram"`:   pure DDR5 RAM LRU (never touches NVMe disk even if `nvme_dir` is provided).
      - `"nvme"`:  pure NVMe Tier-3 (`ram_budget_bytes` forced to 0; every prefix/session writes
                   directly to NVMe and reads bypass RAM promotion).
      - `"mixed"`: 2-tier DDR5 RAM LRU <-> NVMe SSD spill (default when `nvme_dir` is set).
    """

    ram_budget_bytes: int = 4 * (1024 ** 3)  # 4 GiB default warm DDR5 cache
    nvme_dir: Path | str | None = None
    nvme_budget_bytes: int = 64 * (1024 ** 3)  # 64 GiB default cold NVMe cache
    cache_mode: CacheMode | None = None
    verify_crc: bool = True
    fsync_nvme: bool = True
    read_only: bool = False

    def __post_init__(self) -> None:
        if self.ram_budget_bytes < 0:
            raise ValueError(f"ram_budget_bytes must be >= 0, got {self.ram_budget_bytes}")
        if self.nvme_budget_bytes < 0:
            raise ValueError(f"nvme_budget_bytes must be >= 0, got {self.nvme_budget_bytes}")
        if self.nvme_dir is not None:
            self.nvme_dir = Path(self.nvme_dir)
        if self.cache_mode is None:
            if self.nvme_dir is not None and self.nvme_budget_bytes > 0:
                self.cache_mode = "mixed" if self.ram_budget_bytes > 0 else "nvme"
            elif self.ram_budget_bytes > 0:
                self.cache_mode = "ram"
            else:
                self.cache_mode = "off"
        elif self.cache_mode not in ("off", "ram", "nvme", "mixed"):
            raise ValueError(f"Unsupported cache_mode: {self.cache_mode!r} (expected off|ram|nvme|mixed)")
        if self.cache_mode == "off":
            self.ram_budget_bytes = 0
            self.nvme_budget_bytes = 0
        elif self.cache_mode == "ram":
            self.nvme_budget_bytes = 0
            if self.ram_budget_bytes <= 0:
                raise ValueError("cache_mode='ram' requires ram_budget_bytes > 0")
        elif self.cache_mode == "nvme":
            self.ram_budget_bytes = 0
            if self.nvme_dir is None or self.nvme_budget_bytes <= 0:
                raise ValueError("cache_mode='nvme' requires nvme_dir and nvme_budget_bytes > 0")
        elif self.cache_mode == "mixed":
            if self.nvme_dir is None or self.nvme_budget_bytes <= 0:
                raise ValueError("cache_mode='mixed' requires nvme_dir and nvme_budget_bytes > 0")
            if self.ram_budget_bytes <= 0:
                raise ValueError("cache_mode='mixed' requires ram_budget_bytes > 0 (use 'nvme' for 0-RAM mode)")


@dataclass
class PrefixCacheStats:
    ram_bytes: int = 0
    nvme_bytes: int = 0
    ram_entries: int = 0
    nvme_entries: int = 0
    ram_hits: int = 0
    nvme_hits: int = 0
    misses: int = 0
    spills_to_nvme: int = 0
    ram_evictions: int = 0
    nvme_evictions: int = 0
    corrupt_evictions: int = 0
    nvme_save_count: int = 0
    nvme_load_count: int = 0
    nvme_save_ms_total: float = 0.0
    nvme_load_ms_total: float = 0.0

    @property
    def avg_nvme_save_ms(self) -> float:
        return self.nvme_save_ms_total / self.nvme_save_count if self.nvme_save_count else 0.0

    @property
    def avg_nvme_load_ms(self) -> float:
        return self.nvme_load_ms_total / self.nvme_load_count if self.nvme_load_count else 0.0


@dataclass
class _DiskEntry:
    key: str
    path: Path
    file_bytes: int
    seq_len: int
    n_blocks: int
    kind: SnapshotKind
    config_sig: dict[str, Any]
    generation: int = 0
    # Small manifest metadata kept in memory so match-time validators never re-read NVMe headers.
    resident_meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class SessionRestoreClaim:
    """In-flight restore claim for a spilled session (commit on success, abort on failure)."""

    key: str
    snap: OasisKVSnapshot
    generation: int
    consume: bool
    token: int


def _safe_filename(key: str) -> str:
    """Map any session ID or content hash to a collision-free, case-insensitive-safe filename."""
    # Always hash arbitrary keys (and lowercase 64-char SHA-256 hex keys stay readable directly).
    if len(key) == 64 and all(c in "0123456789abcdef" for c in key):
        return f"{key}.okvp1"
    return f"k_{hashlib.sha256(key.encode('utf-8')).hexdigest()}.okvp1"


class OasisPrefixCache:
    """Thread-safe 2-tier (DDR5 RAM LRU <-> NVMe SSD) compressed KV prefix & session spill store.

    Disk reads, writes, and fsyncs run outside `self._lock` so multi-GiB NVMe I/O never stalls
    concurrent `match_prefix()` or warm RAM hits. Assumes single-process ownership of `nvme_dir`.
    """

    def __init__(self, cfg: PrefixCacheConfig) -> None:
        self.cfg = cfg
        self._lock = threading.RLock()
        self._ram: OrderedDict[str, tuple[OasisKVSnapshot, int]] = OrderedDict()
        self._ram_gen: dict[str, int] = {}
        self._nvme: OrderedDict[str, _DiskEntry] = OrderedDict()
        self._subprefix: dict[str, set[str]] = {}
        self._key_hashes: dict[str, list[str]] = {}
        self._gen_counter = 0
        self._claim_counter = 0
        self._active_session_claims: dict[str, tuple[int, int]] = {}
        self._ram_bytes = 0
        self._nvme_bytes = 0
        self._stats = PrefixCacheStats()
        if self._nvme_enabled():
            assert self.cfg.nvme_dir is not None
            if self.cfg.read_only:
                self.refresh_nvme_index()
            else:
                Path(self.cfg.nvme_dir).mkdir(parents=True, exist_ok=True)
                self.load_existing_nvme_index()

    def _current_generation_locked(self, key: str) -> int:
        if key in self._ram:
            return self._ram_gen.get(key, 0)
        disk_entry = self._nvme.get(key)
        if disk_entry is not None:
            return disk_entry.generation
        return 0

    def _index_prefix_hashes_locked(self, key: str, hashes: list[str] | None) -> None:
        if not hashes:
            return
        old = self._key_hashes.get(key)
        if old == hashes:
            return
        if old is not None:
            for h in old:
                s = self._subprefix.get(h)
                if s is not None:
                    s.discard(key)
                    if not s:
                        self._subprefix.pop(h, None)
        self._key_hashes[key] = list(hashes)
        for h in hashes:
            self._subprefix.setdefault(h, set()).add(key)

    def _unindex_if_gone_locked(self, key: str) -> None:
        if key in self._ram or key in self._nvme:
            return
        old = self._key_hashes.pop(key, None)
        if old is not None:
            for h in old:
                s = self._subprefix.get(h)
                if s is not None:
                    s.discard(key)
                    if not s:
                        self._subprefix.pop(h, None)

    def _nvme_enabled(self) -> bool:
        return (
            self.cfg.cache_mode in ("nvme", "mixed")
            and self.cfg.nvme_dir is not None
            and self.cfg.nvme_budget_bytes > 0
        )

    def _ram_enabled(self) -> bool:
        return self.cfg.cache_mode in ("ram", "mixed") and self.cfg.ram_budget_bytes > 0

    def _entry_path(self, key: str) -> Path:
        assert self.cfg.nvme_dir is not None
        return Path(self.cfg.nvme_dir) / _safe_filename(key)

    def load_existing_nvme_index(self) -> int:
        """Scan `nvme_dir/*.okvp1` on startup to recover persisted prefixes & spilled sessions,
        and sweep any leftover `.tmp.*` files from a prior crash."""
        if not self._nvme_enabled():
            return 0
        if self.cfg.read_only:
            return self.refresh_nvme_index()
        assert self.cfg.nvme_dir is not None
        nvme_root = Path(self.cfg.nvme_dir)
        for stale_tmp in nvme_root.glob(".*.tmp.*"):
            try:
                stale_tmp.unlink(missing_ok=True)
            except OSError:
                pass
        with self._lock:
            self._nvme.clear()
            self._nvme_bytes = 0
            files = sorted(
                nvme_root.glob("*.okvp1"),
                key=lambda p: p.stat().st_mtime,
            )
            loaded = 0
            for p in files:
                try:
                    manifest, _, _, _, _ = OasisKVSnapshot.read_header_okvp1(p)
                    key = str(manifest["key"])
                    fsize = p.stat().st_size
                    self._gen_counter += 1
                    entry = _DiskEntry(
                        key=key,
                        path=p,
                        file_bytes=fsize,
                        seq_len=int(manifest["seq_len"]),
                        n_blocks=int(manifest["n_blocks"]),
                        kind=manifest.get("kind", "prefix"),
                        config_sig=dict(manifest["config_sig"]),
                        generation=self._gen_counter,
                        resident_meta=manifest.get("resident_meta"),
                    )
                    if key in self._nvme:
                        self._nvme_bytes -= self._nvme[key].file_bytes
                    self._nvme[key] = entry
                    self._nvme.move_to_end(key)
                    self._nvme_bytes += fsize
                    self._index_prefix_hashes_locked(key, manifest.get("prefix_hashes"))
                    loaded += 1
                except Exception:
                    self._stats.corrupt_evictions += 1
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            self._evict_nvme_to_budget()
            return loaded

    def refresh_nvme_index(self) -> int:
        """Incrementally discover newly committed `.okvp1` files written by peer processes.

        Unlike `load_existing_nvme_index()` (startup-only), this method NEVER sweeps `.*.tmp.*`
        staging files (avoiding races with concurrent writers in another process) and only reads
        headers for `.okvp1` paths not already tracked in `self._nvme`.
        """
        if not self._nvme_enabled():
            return 0
        nvme_root = Path(self.cfg.nvme_dir)  # type: ignore[arg-type]
        if not nvme_root.exists():
            return 0
        with self._lock:
            existing_paths = {e.path for e in self._nvme.values()}
            disk_files = list(nvme_root.glob("*.okvp1"))
            disk_set = set(disk_files)
            # Prune entries whose backing file was evicted/deleted by another process.
            for k in [k for k, e in self._nvme.items() if e.path not in disk_set]:
                old = self._nvme.pop(k)
                self._nvme_bytes = max(0, self._nvme_bytes - old.file_bytes)
                self._unindex_if_gone_locked(k)
            new_files = [p for p in disk_files if p not in existing_paths]
        if not new_files:
            return 0
        parsed: list[tuple[Path, dict[str, Any], int]] = []
        for p in new_files:
            try:
                manifest, _, _, _, _ = OasisKVSnapshot.read_header_okvp1(p)
                fsize = p.stat().st_size
                parsed.append((p, manifest, fsize))
            except Exception:
                # Skip transient/unreadable files without deleting peer files on runtime refresh.
                continue
        added = 0
        with self._lock:
            for p, manifest, fsize in parsed:
                key = str(manifest["key"])
                self._gen_counter += 1
                entry = _DiskEntry(
                    key=key,
                    path=p,
                    file_bytes=fsize,
                    seq_len=int(manifest["seq_len"]),
                    n_blocks=int(manifest["n_blocks"]),
                    kind=manifest.get("kind", "prefix"),
                    config_sig=dict(manifest["config_sig"]),
                    generation=self._gen_counter,
                    resident_meta=manifest.get("resident_meta"),
                )
                if key in self._nvme:
                    self._nvme_bytes -= self._nvme[key].file_bytes
                self._nvme[key] = entry
                self._nvme.move_to_end(key)
                self._nvme_bytes += fsize
                self._active_session_claims.pop(key, None)
                self._index_prefix_hashes_locked(key, manifest.get("prefix_hashes"))
                added += 1
            if not self.cfg.read_only:
                self._evict_nvme_to_budget()
        return added

    def _evict_nvme_to_budget(self) -> None:
        if self.cfg.read_only:
            return
        while self._nvme and self._nvme_bytes > self.cfg.nvme_budget_bytes:
            old_key, old = self._nvme.popitem(last=False)
            self._nvme_bytes = max(0, self._nvme_bytes - old.file_bytes)
            self._stats.nvme_evictions += 1
            self._active_session_claims.pop(old_key, None)
            self._unindex_if_gone_locked(old_key)
            try:
                old.path.unlink(missing_ok=True)
            except OSError:
                pass

    def _write_nvme_unlocked(self, snap: OasisKVSnapshot) -> tuple[Path, Path, int, float]:
        """Pre-check NVMe budget and stage `snap` to a unique temp file outside `self._lock`.

        The caller publishes `(staged_tmp -> dst)` inside `self._lock` via `_commit_nvme_entry_locked`
        so file replacement and generation updates are atomic with concurrent restore/delete calls.
        """
        if not self._nvme_enabled():
            raise MemoryError("OasisPrefixCache NVMe tier is disabled (set nvme_dir and nvme_budget_bytes > 0)")
        est_size = snap.estimate_okvp1_size()
        if est_size > self.cfg.nvme_budget_bytes:
            raise MemoryError(
                f"Snapshot {snap.key!r} ({est_size} B) exceeds nvme_budget_bytes ({self.cfg.nvme_budget_bytes} B)"
            )
        dst = self._entry_path(snap.key)
        t0 = time.perf_counter()
        staged_tmp, fsize = snap.save_okvp1_staged(dst, verify_crc=self.cfg.verify_crc, fsync=self.cfg.fsync_nvme)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return staged_tmp, dst, fsize, dt_ms

    def _commit_nvme_entry_locked(
        self,
        snap: OasisKVSnapshot,
        staged_tmp: Path,
        dst: Path,
        fsize: int,
        dt_ms: float,
        *,
        count_as_spill: bool = False,
        generation: int | None = None,
    ) -> int:
        os.replace(staged_tmp, dst)
        self._stats.nvme_save_count += 1
        self._stats.nvme_save_ms_total += dt_ms
        if count_as_spill:
            self._stats.spills_to_nvme += 1
        if snap.key in self._nvme:
            self._nvme_bytes = max(0, self._nvme_bytes - self._nvme[snap.key].file_bytes)
        if generation is None:
            self._gen_counter += 1
            gen = self._gen_counter
        else:
            gen = generation
        self._nvme[snap.key] = _DiskEntry(
            key=snap.key,
            path=dst,
            file_bytes=fsize,
            seq_len=snap.seq_len,
            n_blocks=snap.n_blocks,
            kind=snap.kind,
            config_sig=dict(snap.config_sig),
            generation=gen,
            resident_meta=snap.resident_meta,
        )
        self._nvme.move_to_end(snap.key)
        self._nvme_bytes += fsize
        active_claim = self._active_session_claims.get(snap.key)
        if active_claim is not None and active_claim[1] != gen:
            self._active_session_claims.pop(snap.key, None)
        self._index_prefix_hashes_locked(snap.key, snap.prefix_hashes)
        self._evict_nvme_to_budget()
        return gen

    def _pop_ram_victims_locked(self) -> list[tuple[OasisKVSnapshot, int]]:
        victims: list[tuple[OasisKVSnapshot, int]] = []
        while self._ram and self._ram_bytes > self.cfg.ram_budget_bytes:
            old_key, (old_snap, old_sz) = self._ram.popitem(last=False)
            old_gen = self._ram_gen.pop(old_key, 0)
            self._ram_bytes = max(0, self._ram_bytes - old_sz)
            self._stats.ram_evictions += 1
            if self._nvme_enabled() and old_key not in self._nvme:
                victims.append((old_snap, old_gen))
            else:
                self._unindex_if_gone_locked(old_key)
        return victims

    def _spill_victims_unlocked(self, victims: list[tuple[OasisKVSnapshot, int]]) -> None:
        if self.cfg.read_only:
            return
        for v_snap, v_gen in victims:
            try:
                staged_tmp, dst, fsize, dt_ms = self._write_nvme_unlocked(v_snap)
            except MemoryError:
                continue
            committed = False
            try:
                with self._lock:
                    # Only commit if not superseded by a newer RAM/NVMe entry in the meantime.
                    if v_snap.key not in self._ram and v_snap.key not in self._nvme:
                        self._commit_nvme_entry_locked(
                            v_snap, staged_tmp, dst, fsize, dt_ms, count_as_spill=True, generation=v_gen
                        )
                        committed = True
            finally:
                if not committed:
                    try:
                        staged_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass

    def put(self, snap: OasisKVSnapshot, *, persist_nvme: bool = False) -> str:
        """Insert a snapshot into RAM LRU (spilling LRU victims to NVMe outside the lock).

        If the snapshot exceeds `ram_budget_bytes`, removes any stale RAM entry and writes directly
        to NVMe (or raises `MemoryError` if NVMe is disabled). Setting `persist_nvme=True` also
        writes through to NVMe immediately.
        """
        if self.cfg.read_only:
            raise RuntimeError("Cannot call put() on a read-only OasisPrefixCache observer")
        if self.cfg.cache_mode == "off":
            return snap.key
        sz = snap.nbytes()
        if self._ram_enabled() and sz <= self.cfg.ram_budget_bytes:
            staged_tmp: Path | None = None
            dst: Path | None = None
            fsize = 0
            dt_ms = 0.0
            if persist_nvme and self._nvme_enabled():
                staged_tmp, dst, fsize, dt_ms = self._write_nvme_unlocked(snap)
            committed = False
            try:
                with self._lock:
                    if snap.key in self._ram:
                        _, prev_sz = self._ram.pop(snap.key)
                        self._ram_gen.pop(snap.key, None)
                        self._ram_bytes = max(0, self._ram_bytes - prev_sz)
                    # Invalidate any stale NVMe entry for this key if we are not writing through now.
                    if dst is None and snap.key in self._nvme:
                        old_disk = self._nvme.pop(snap.key)
                        self._nvme_bytes = max(0, self._nvme_bytes - old_disk.file_bytes)
                        try:
                            old_disk.path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self._gen_counter += 1
                    gen = self._gen_counter
                    self._ram[snap.key] = (snap, sz)
                    self._ram_gen[snap.key] = gen
                    self._ram.move_to_end(snap.key)
                    self._ram_bytes += sz
                    self._active_session_claims.pop(snap.key, None)
                    self._index_prefix_hashes_locked(snap.key, snap.prefix_hashes)
                    if staged_tmp is not None and dst is not None:
                        self._commit_nvme_entry_locked(
                            snap, staged_tmp, dst, fsize, dt_ms, count_as_spill=False, generation=gen
                        )
                        committed = True
                    victims = self._pop_ram_victims_locked()
            finally:
                if staged_tmp is not None and not committed:
                    try:
                        staged_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
            if victims:
                self._spill_victims_unlocked(victims)
            return snap.key

        if self._nvme_enabled():
            staged_tmp, dst, fsize, dt_ms = self._write_nvme_unlocked(snap)
            committed = False
            try:
                with self._lock:
                    if snap.key in self._ram:
                        _, prev_sz = self._ram.pop(snap.key)
                        self._ram_gen.pop(snap.key, None)
                        self._ram_bytes = max(0, self._ram_bytes - prev_sz)
                    self._commit_nvme_entry_locked(snap, staged_tmp, dst, fsize, dt_ms, count_as_spill=True)
                    committed = True
            finally:
                if not committed:
                    try:
                        staged_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
            return snap.key

        raise MemoryError(
            f"Snapshot {snap.key!r} ({sz} B) exceeds ram_budget_bytes ({self.cfg.ram_budget_bytes} B) "
            "and NVMe tier is disabled"
        )

    def put_prefix(
        self,
        token_ids: Sequence[int],
        snap: OasisKVSnapshot,
        *,
        persist_nvme: bool = False,
    ) -> str:
        """Key a shallow copy of `snap` by the chained block hash of `token_ids[:snap.seq_len]` and store it."""
        if snap.kind == "recurrent" or snap.recurrent_tensors:
            raise ValueError(
                "put_prefix() would sub-prefix index an exact-boundary recurrent snapshot; use put_exact()"
            )
        block_size = int(snap.config_sig["block_size"])
        if snap.seq_len % block_size != 0:
            raise ValueError(
                f"Prefix cache snapshot seq_len ({snap.seq_len}) must be a multiple of block_size ({block_size}); "
                "use export_snapshot(..., align_to_block=True) for prefix caching or spill_session() for arbitrary lengths"
            )
        if len(token_ids) < snap.seq_len:
            raise ValueError(f"len(token_ids) ({len(token_ids)}) < snap.seq_len ({snap.seq_len})")
        ns = config_sig_namespace(snap.config_sig)
        hashes = chain_block_hashes(token_ids[: snap.seq_len], block_size, ns)
        if not hashes:
            raise ValueError("Cannot cache empty prefix")
        keyed_snap = replace(snap, key=hashes[-1], kind="prefix", prefix_hashes=hashes)
        return self.put(keyed_snap, persist_nvme=persist_nvme)

    def put_exact(
        self,
        token_ids: Sequence[int],
        snap: OasisKVSnapshot,
        *,
        persist_nvme: bool = False,
    ) -> str:
        """Store `snap` keyed ONLY by the exact terminal chain hash of `token_ids[:snap.seq_len]`.

        Unlike `put_prefix()`, no intermediate block hashes are indexed, so `match_prefix()` can never
        serve this entry as a parent of a shorter prefix. Used for recurrent (Mamba / GDN) state that is
        valid only at exactly `seq_len` tokens.
        """
        block_size = int(snap.config_sig["block_size"])
        if snap.seq_len % block_size != 0:
            raise ValueError(
                f"Exact snapshot seq_len ({snap.seq_len}) must be a multiple of block_size ({block_size})"
            )
        if len(token_ids) < snap.seq_len:
            raise ValueError(f"len(token_ids) ({len(token_ids)}) < snap.seq_len ({snap.seq_len})")
        ns = config_sig_namespace(snap.config_sig)
        hashes = chain_block_hashes(token_ids[: snap.seq_len], block_size, ns)
        if not hashes:
            raise ValueError("Cannot cache empty prefix")
        keyed_snap = replace(snap, key=hashes[-1], prefix_hashes=None)
        return self.put(keyed_snap, persist_nvme=persist_nvme)

    def lookup_exact_keys(self, keys: Sequence[str]) -> dict[str, CacheTier]:
        """Return `{key: tier}` for every key stored exactly (RAM first, then live NVMe); no sub-prefix matching."""
        out: dict[str, CacheTier] = {}
        with self._lock:
            for key in keys:
                if key in self._ram:
                    out[key] = "ram"
                elif key in self._nvme and self._is_live_nvme_locked(key):
                    out[key] = "nvme"
        return out

    def _is_live_nvme_locked(self, key: str) -> bool:
        """Verify an indexed NVMe entry's backing `.okvp1` file still exists on disk; prune if gone."""
        entry = self._nvme.get(key)
        if entry is None:
            return False
        if entry.path.is_file():
            return True
        self._nvme.pop(key, None)
        self._nvme_bytes = max(0, self._nvme_bytes - entry.file_bytes)
        self._unindex_if_gone_locked(key)
        return False

    def match_prefix(
        self,
        token_ids: Sequence[int],
        config_sig: dict[str, Any],
        *,
        min_blocks: int = 1,
        validator: Callable[[str, int, CacheTier], bool] | None = None,
    ) -> tuple[int, str, CacheTier] | None:
        """Find the longest cached block-aligned prefix matching `token_ids` and `config_sig`.

        Supports both exact terminal hits and block-granular sub-prefix hits into longer cached
        snapshots. Returns `(matched_tokens, key, tier)` where `tier` is `"ram"` or `"nvme"`, or `None`.

        `validator(key, matched_tokens, tier)` (optional) must return True for a candidate to be
        served; rejected candidates fall through to other parents and then to shorter prefixes. It is
        called under the cache lock, so it must be cheap and non-blocking (e.g.
        `get_snapshot_resident_meta`, which never reads tensor payloads).
        """
        if min_blocks < 1:
            raise ValueError(f"min_blocks must be >= 1, got {min_blocks}")
        block_size = int(config_sig["block_size"])
        ns = config_sig_namespace(config_sig)
        hashes = chain_block_hashes(token_ids, block_size, ns)
        if len(hashes) < min_blocks:
            return None

        def _ok(k: str, n: int, tier: CacheTier) -> bool:
            return validator is None or bool(validator(k, n, tier))

        with self._lock:
            for idx in range(len(hashes) - 1, min_blocks - 2, -1):
                key = hashes[idx]
                matched_toks = (idx + 1) * block_size
                if key in self._ram and _ok(key, matched_toks, "ram"):
                    return matched_toks, key, "ram"
                if key in self._nvme and self._is_live_nvme_locked(key) and _ok(key, matched_toks, "nvme"):
                    return matched_toks, key, "nvme"
                parents = self._subprefix.get(key)
                if parents:
                    # Prefer a warm RAM parent over a cold NVMe parent.
                    nvme_parent: str | None = None
                    for pk in list(parents):
                        if pk in self._ram:
                            if _ok(pk, matched_toks, "ram"):
                                return matched_toks, pk, "ram"
                        elif pk in self._nvme and nvme_parent is None:
                            if self._is_live_nvme_locked(pk) and _ok(pk, matched_toks, "nvme"):
                                nvme_parent = pk
                    if nvme_parent is not None:
                        return matched_toks, nvme_parent, "nvme"
        return None

    def get_snapshot_resident_meta(self, key: str) -> dict[str, Any] | None:
        """Return a stored snapshot's `resident_meta` (RAM or NVMe manifest) without reading tensor payloads."""
        with self._lock:
            item = self._ram.get(key)
            if item is not None:
                return item[0].resident_meta
            entry = self._nvme.get(key)
            if entry is not None:
                return entry.resident_meta
        return None

    def get(self, key: str, *, promote_to_ram: bool = True) -> OasisKVSnapshot | None:
        """Fetch snapshot by key from RAM (O(1)) or NVMe (disk read runs outside `self._lock`)."""
        with self._lock:
            if key in self._ram:
                snap, _ = self._ram[key]
                self._ram.move_to_end(key)
                self._stats.ram_hits += 1
                return snap
            entry = self._nvme.get(key)
            if entry is None:
                self._stats.misses += 1
                return None
            disk_path = entry.path
            entry_gen = entry.generation

        t0 = time.perf_counter()
        try:
            snap = OasisKVSnapshot.load_okvp1(disk_path, verify_crc=self.cfg.verify_crc)
        except (ValueError, OSError):
            with self._lock:
                cur = self._nvme.get(key)
                if cur is not None and cur.path == disk_path and cur.generation == entry_gen:
                    self._nvme.pop(key, None)
                    self._nvme_bytes = max(0, self._nvme_bytes - cur.file_bytes)
                    self._unindex_if_gone_locked(key)
                    if not self.cfg.read_only:
                        try:
                            disk_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                self._stats.corrupt_evictions += 1
            raise
        dt_ms = (time.perf_counter() - t0) * 1000.0

        victims: list[tuple[OasisKVSnapshot, int]] = []
        with self._lock:
            self._stats.nvme_load_count += 1
            self._stats.nvme_load_ms_total += dt_ms
            self._stats.nvme_hits += 1
            cur_disk = self._nvme.get(key)
            if cur_disk is not None:
                self._nvme.move_to_end(key)
            if (
                promote_to_ram
                and self._ram_enabled()
                and snap.nbytes() <= self.cfg.ram_budget_bytes
                and (cur_disk is None or cur_disk.generation == entry_gen)
            ):
                sz = snap.nbytes()
                if key in self._ram:
                    _, prev_sz = self._ram.pop(key)
                    self._ram_gen.pop(key, None)
                    self._ram_bytes = max(0, self._ram_bytes - prev_sz)
                self._ram[key] = (snap, sz)
                self._ram_gen[key] = entry_gen
                self._ram.move_to_end(key)
                self._ram_bytes += sz
                victims = self._pop_ram_victims_locked()
        if victims:
            self._spill_victims_unlocked(victims)
        return snap

    def spill_session(self, session_id: str, snap: OasisKVSnapshot) -> Path | None:
        """Spill a paused multi-turn session straight to NVMe (or RAM LRU in pure `ram` mode; no caller mutation)."""
        if self.cfg.read_only:
            raise RuntimeError("Cannot call spill_session() on a read-only OasisPrefixCache observer")
        if self.cfg.cache_mode == "off":
            return None
        keyed_snap = replace(snap, key=str(session_id), kind="session")
        if self.cfg.cache_mode == "ram":
            self.put(keyed_snap, persist_nvme=False)
            return None
        staged_tmp, dst, fsize, dt_ms = self._write_nvme_unlocked(keyed_snap)
        committed = False
        try:
            with self._lock:
                if keyed_snap.key in self._ram:
                    _, prev_sz = self._ram.pop(keyed_snap.key)
                    self._ram_gen.pop(keyed_snap.key, None)
                    self._ram_bytes = max(0, self._ram_bytes - prev_sz)
                self._commit_nvme_entry_locked(keyed_snap, staged_tmp, dst, fsize, dt_ms, count_as_spill=True)
                committed = True
        finally:
            if not committed:
                try:
                    staged_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return dst

    def begin_session_restore(
        self,
        session_id: str,
        *,
        consume: bool = True,
    ) -> SessionRestoreClaim | None:
        """Load a spilled session with an optional exclusive claim; commit on success or abort on failure.

        When `consume=True`, at most one concurrent caller can hold the claim for `session_id`'s
        current generation while keeping the saved entry intact until `commit_session_restore()`.
        """
        if consume and self.cfg.read_only:
            raise RuntimeError("Cannot consume session on a read-only OasisPrefixCache observer")
        key = str(session_id)
        with self._lock:
            if key in self._ram:
                if consume and key in self._active_session_claims:
                    return None
                snap, _ = self._ram[key]
                gen = self._ram_gen.get(key, 0)
                self._ram.move_to_end(key)
                self._stats.ram_hits += 1
                token = 0
                if consume:
                    self._claim_counter += 1
                    token = self._claim_counter
                    self._active_session_claims[key] = (token, gen)
                return SessionRestoreClaim(key=key, snap=snap, generation=gen, consume=consume, token=token)
            entry = self._nvme.get(key)
            if entry is None:
                self._stats.misses += 1
                return None
            if consume and key in self._active_session_claims:
                return None
            disk_path = entry.path
            gen = entry.generation
            try:
                pinned_file = open(disk_path, "rb")
            except OSError:
                self._stats.corrupt_evictions += 1
                self._nvme.pop(key, None)
                self._nvme_bytes = max(0, self._nvme_bytes - entry.file_bytes)
                self._unindex_if_gone_locked(key)
                raise
            token = 0
            if consume:
                self._claim_counter += 1
                token = self._claim_counter
                self._active_session_claims[key] = (token, gen)

        t0 = time.perf_counter()
        try:
            with pinned_file:
                snap = OasisKVSnapshot.load_okvp1_file(
                    pinned_file, source_name=disk_path, verify_crc=self.cfg.verify_crc
                )
        except (ValueError, OSError):
            with self._lock:
                if consume and self._active_session_claims.get(key) == (token, gen):
                    self._active_session_claims.pop(key, None)
                self._stats.corrupt_evictions += 1
                cur = self._nvme.get(key)
                if cur is not None and cur.generation == gen:
                    self._nvme.pop(key, None)
                    self._nvme_bytes = max(0, self._nvme_bytes - cur.file_bytes)
                    self._unindex_if_gone_locked(key)
                    if not self.cfg.read_only:
                        try:
                            disk_path.unlink(missing_ok=True)
                        except OSError:
                            pass
            raise
        except BaseException:
            if consume:
                with self._lock:
                    if self._active_session_claims.get(key) == (token, gen):
                        self._active_session_claims.pop(key, None)
            raise
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._stats.nvme_load_count += 1
            self._stats.nvme_load_ms_total += dt_ms
            self._stats.nvme_hits += 1
            if consume and (
                self._active_session_claims.get(key) != (token, gen)
                or self._current_generation_locked(key) != gen
            ):
                return None
        return SessionRestoreClaim(key=key, snap=snap, generation=gen, consume=consume, token=token)

    def commit_session_restore(self, claim: SessionRestoreClaim) -> bool:
        """Finalize a session restore claim, deleting the session only if `consume=True` and generation still matches."""
        with self._lock:
            if not claim.consume:
                return True
            if self._active_session_claims.get(claim.key) != (claim.token, claim.generation):
                return False
            self._active_session_claims.pop(claim.key, None)
            if self._current_generation_locked(claim.key) != claim.generation:
                return False
            return self.delete(claim.key)

    def abort_session_restore(self, claim: SessionRestoreClaim) -> None:
        """Release an exclusive session restore claim on failure, leaving the saved session intact."""
        if not claim.consume:
            return
        with self._lock:
            if self._active_session_claims.get(claim.key) == (claim.token, claim.generation):
                self._active_session_claims.pop(claim.key, None)

    def peek_session(self, session_id: str) -> tuple[OasisKVSnapshot, int] | None:
        """Read a spilled session without deleting it, returning `(snap, generation)` for safe post-restore deletion."""
        claim = self.begin_session_restore(session_id, consume=False)
        if claim is None:
            return None
        return claim.snap, claim.generation

    def delete_session_if_generation(self, session_id: str, expected_gen: int) -> bool:
        """Delete a spilled session only if its generation still matches `expected_gen` (never unlinks newer spills)."""
        key = str(session_id)
        with self._lock:
            if self._current_generation_locked(key) != expected_gen:
                return False
            return self.delete(key)

    def restore_session(
        self,
        session_id: str,
        *,
        delete_after_restore: bool = False,
    ) -> OasisKVSnapshot | None:
        """Restore a spilled multi-turn session from NVMe without promoting to RAM LRU.

        When `delete_after_restore=True`, claims the entry atomically under `self._lock` so two
        concurrent callers cannot both restore the same session.
        """
        key = str(session_id)
        if not delete_after_restore:
            return self.get(key, promote_to_ram=False)
        claim = self.begin_session_restore(key, consume=True)
        if claim is None:
            return None
        self.commit_session_restore(claim)
        return claim.snap

    def delete(self, key: str) -> bool:
        """Remove an entry from both RAM and NVMe tiers."""
        if self.cfg.read_only:
            raise RuntimeError("Cannot call delete() on a read-only OasisPrefixCache observer")
        removed = False
        with self._lock:
            self._active_session_claims.pop(key, None)
            if key in self._ram:
                _, prev_sz = self._ram.pop(key)
                self._ram_gen.pop(key, None)
                self._ram_bytes = max(0, self._ram_bytes - prev_sz)
                removed = True
            entry = self._nvme.pop(key, None)
            if entry is not None:
                self._nvme_bytes = max(0, self._nvme_bytes - entry.file_bytes)
                try:
                    entry.path.unlink(missing_ok=True)
                except OSError:
                    pass
                removed = True
            if removed:
                self._unindex_if_gone_locked(key)
        return removed

    def stats(self) -> PrefixCacheStats:
        with self._lock:
            return PrefixCacheStats(
                ram_bytes=self._ram_bytes,
                nvme_bytes=self._nvme_bytes,
                ram_entries=len(self._ram),
                nvme_entries=len(self._nvme),
                ram_hits=self._stats.ram_hits,
                nvme_hits=self._stats.nvme_hits,
                misses=self._stats.misses,
                spills_to_nvme=self._stats.spills_to_nvme,
                ram_evictions=self._stats.ram_evictions,
                nvme_evictions=self._stats.nvme_evictions,
                corrupt_evictions=self._stats.corrupt_evictions,
                nvme_save_count=self._stats.nvme_save_count,
                nvme_load_count=self._stats.nvme_load_count,
                nvme_save_ms_total=self._stats.nvme_save_ms_total,
                nvme_load_ms_total=self._stats.nvme_load_ms_total,
            )
