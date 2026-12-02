"""Configuration parser & validator for OasisKV <-> vLLM V1 integration.

Supports loading from the `OASISKV_VLLM_CONFIG` environment variable (JSON object or
comma-separated `key=value` pairs) overlaid by vLLM's `kv_connector_extra_config` dict.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
import os
from typing import Any, Literal, Mapping

import torch

from oasiskv.config import OasisConfig
from oasiskv.prefix_cache import CacheMode, PrefixCacheConfig
from oasiskv.sphere_index_cuda import SUPPORTED_HEAD_DIMS

IndexQuant = Literal["sphere_int4", "int8", "none"]
PcieQuant = Literal["int8", "wht_int4", "none"]
GqaReduce = Literal["max", "mean"]
KvLayoutHint = Literal["auto", "NHD", "HND"]

DEFAULT_ENV_VAR = "OASISKV_VLLM_CONFIG"


def _parse_bool(val: Any, key: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"OasisVllmConfig.{key} expects a boolean, got {val!r}")


def _parse_env_payload(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"{DEFAULT_ENV_VAR} JSON must be an object, got {type(parsed).__name__}")
        return parsed
    # Compact fallback: key1=val1,key2=val2
    out: dict[str, Any] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid {DEFAULT_ENV_VAR} entry {item!r}; expected JSON object or key=value pairs")
        k, v = item.split("=", 1)
        k = k.strip()
        v_str = v.strip()
        try:
            out[k] = json.loads(v_str)
        except json.JSONDecodeError:
            out[k] = v_str
    return out


@dataclass(frozen=True)
class OasisVllmConfig:
    """Unified configuration for OasisKV vLLM V1 `KVConnectorBase_V1` & `AttentionBackend`."""

    # Sparse GPU working set
    resident_tokens: int = 2048
    sink_blocks: int = 4
    local_blocks: int = 8
    transfer_cap_c: int = 4
    block_size: int = 16
    max_seq_len: int = 65536
    streaming_prefill: bool = False
    prefill_tile_tokens: int = 16384

    # Index & host KV quantization
    index_quant: IndexQuant = "sphere_int4"
    pcie_quant: PcieQuant = "wht_int4"
    sphere_beta: float = 0.10
    sphere_rope_dim: int | None = None
    quest_alpha: float = 1.0
    gqa_reduce: GqaReduce = "max"
    lazy_host_slabs: bool = True
    host_chunk_blocks: int = 64
    host_ram_gb: float | None = None
    max_host_slabs: int | None = None

    # Tiered compressed prefix / session cache (OKVP1)
    cache_mode: CacheMode = "ram"
    prefix_cache_dir: str | None = None
    prefix_cache_ram_gb: float = 4.0
    prefix_cache_nvme_gb: float = 64.0
    prefix_cache_min_blocks: int = 4
    prefix_cache_verify_crc: bool = True
    prefix_cache_fsync: bool = True
    prefix_cache_model_id: str = ""

    # vLLM connector execution hints
    kv_layout: KvLayoutHint = "auto"
    async_load: bool = False
    persist_nvme: bool = False

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.resident_tokens <= 0 or self.resident_tokens % self.block_size != 0:
            raise ValueError(
                f"resident_tokens ({self.resident_tokens}) must be a positive multiple of block_size ({self.block_size})"
            )
        if self.sink_blocks < 0 or self.local_blocks < 0:
            raise ValueError(
                f"sink_blocks ({self.sink_blocks}) and local_blocks ({self.local_blocks}) must be non-negative"
            )
        if self.resident_blocks <= self.sink_blocks + self.local_blocks:
            raise ValueError(
                f"resident_blocks ({self.resident_blocks}) must exceed "
                f"sink_blocks ({self.sink_blocks}) + local_blocks ({self.local_blocks})"
            )
        if self.transfer_cap_c < 0:
            raise ValueError(f"transfer_cap_c must be non-negative, got {self.transfer_cap_c}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.prefill_tile_tokens <= 0:
            raise ValueError(f"prefill_tile_tokens must be positive, got {self.prefill_tile_tokens}")

        if self.index_quant not in ("sphere_int4", "int8", "none"):
            raise ValueError(f"Unsupported index_quant: {self.index_quant!r} (expected sphere_int4|int8|none)")
        if self.pcie_quant not in ("int8", "wht_int4", "none"):
            raise ValueError(f"Unsupported pcie_quant: {self.pcie_quant!r} (expected int8|wht_int4|none)")
        if self.gqa_reduce not in ("max", "mean"):
            raise ValueError(f"Unsupported gqa_reduce: {self.gqa_reduce!r} (expected max|mean)")
        if self.index_quant == "sphere_int4":
            if self.gqa_reduce != "max":
                raise ValueError(f"index_quant='sphere_int4' requires gqa_reduce='max', got {self.gqa_reduce!r}")
            if self.local_blocks < 1:
                raise ValueError(f"index_quant='sphere_int4' requires local_blocks >= 1, got {self.local_blocks}")
        if not math.isfinite(self.sphere_beta) or self.sphere_beta < 0.0:
            raise ValueError(f"sphere_beta must be finite and >= 0.0, got {self.sphere_beta}")
        if self.sphere_rope_dim is not None and self.sphere_rope_dim < 0:
            raise ValueError(f"sphere_rope_dim must be non-negative, got {self.sphere_rope_dim}")
        if not math.isfinite(self.quest_alpha) or not (0.0 <= self.quest_alpha <= 1.0):
            raise ValueError(f"quest_alpha must be in [0.0, 1.0], got {self.quest_alpha}")

        if self.host_chunk_blocks <= 0:
            raise ValueError(f"host_chunk_blocks must be positive, got {self.host_chunk_blocks}")
        if self.lazy_host_slabs and (self.host_chunk_blocks & (self.host_chunk_blocks - 1)) != 0:
            raise ValueError(
                f"host_chunk_blocks must be a power of 2 when lazy_host_slabs=True, got {self.host_chunk_blocks}"
            )
        if self.host_ram_gb is not None and (not math.isfinite(self.host_ram_gb) or self.host_ram_gb < 0.0):
            raise ValueError(f"host_ram_gb must be finite and >= 0.0, got {self.host_ram_gb}")
        if self.max_host_slabs is not None and self.max_host_slabs < 0:
            raise ValueError(f"max_host_slabs must be non-negative, got {self.max_host_slabs}")

        if self.cache_mode not in ("off", "ram", "nvme", "mixed"):
            raise ValueError(f"Unsupported cache_mode: {self.cache_mode!r} (expected off|ram|nvme|mixed)")
        if not math.isfinite(self.prefix_cache_ram_gb) or self.prefix_cache_ram_gb < 0.0:
            raise ValueError(f"prefix_cache_ram_gb must be finite and >= 0.0, got {self.prefix_cache_ram_gb}")
        if not math.isfinite(self.prefix_cache_nvme_gb) or self.prefix_cache_nvme_gb < 0.0:
            raise ValueError(f"prefix_cache_nvme_gb must be finite and >= 0.0, got {self.prefix_cache_nvme_gb}")
        if self.prefix_cache_min_blocks < 1:
            raise ValueError(f"prefix_cache_min_blocks must be >= 1, got {self.prefix_cache_min_blocks}")
        if self.cache_mode == "ram" and self.prefix_cache_ram_gb <= 0.0:
            raise ValueError("cache_mode='ram' requires prefix_cache_ram_gb > 0")
        if self.cache_mode in ("nvme", "mixed"):
            if not self.prefix_cache_dir:
                raise ValueError(f"cache_mode={self.cache_mode!r} requires prefix_cache_dir to be set")
            if self.prefix_cache_nvme_gb <= 0.0:
                raise ValueError(f"cache_mode={self.cache_mode!r} requires prefix_cache_nvme_gb > 0")
        if self.cache_mode == "mixed" and self.prefix_cache_ram_gb <= 0.0:
            raise ValueError("cache_mode='mixed' requires prefix_cache_ram_gb > 0 (use 'nvme' for 0-RAM mode)")

        if self.kv_layout not in ("auto", "NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {self.kv_layout!r} (expected auto|NHD|HND)")

    @property
    def resident_blocks(self) -> int:
        return self.resident_tokens // self.block_size

    @property
    def sparse_slots(self) -> int:
        return self.resident_blocks - self.sink_blocks - self.local_blocks

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(f.name for f in fields(cls))

    @classmethod
    def from_sources(
        cls,
        extra_config: Mapping[str, Any] | None = None,
        *,
        env_var: str = DEFAULT_ENV_VAR,
        environ: Mapping[str, str] | None = None,
    ) -> "OasisVllmConfig":
        """Build an `OasisVllmConfig` by merging `env_var` JSON/kv defaults with `extra_config`.

        `extra_config` (typically vLLM's `kv_transfer_config.kv_connector_extra_config`) takes
        precedence over the environment variable. Raises `ValueError` on any unknown key.
        """
        env_map = os.environ if environ is None else environ
        merged: dict[str, Any] = {}
        raw_env = env_map.get(env_var, "")
        if raw_env:
            merged.update(_parse_env_payload(raw_env))
        if extra_config:
            merged.update(dict(extra_config))

        allowed = cls.field_names()
        unknown = set(merged) - allowed
        if unknown:
            raise ValueError(f"Unknown OasisVllmConfig keys: {sorted(unknown)}")

        # Normalize scalar types cleanly (handles strings from env vars or CLI overrides).
        int_fields = {
            "resident_tokens",
            "sink_blocks",
            "local_blocks",
            "transfer_cap_c",
            "block_size",
            "max_seq_len",
            "prefill_tile_tokens",
            "host_chunk_blocks",
            "prefix_cache_min_blocks",
        }
        opt_int_fields = {"sphere_rope_dim", "max_host_slabs"}
        float_fields = {"sphere_beta", "quest_alpha", "prefix_cache_ram_gb", "prefix_cache_nvme_gb"}
        opt_float_fields = {"host_ram_gb"}
        bool_fields = {
            "streaming_prefill",
            "lazy_host_slabs",
            "prefix_cache_verify_crc",
            "prefix_cache_fsync",
            "async_load",
            "persist_nvme",
        }

        coerced: dict[str, Any] = {}
        for k, v in merged.items():
            if k in int_fields:
                coerced[k] = int(v)
            elif k in opt_int_fields:
                coerced[k] = None if v is None else int(v)
            elif k in float_fields:
                coerced[k] = float(v)
            elif k in opt_float_fields:
                coerced[k] = None if v is None else float(v)
            elif k in bool_fields:
                coerced[k] = _parse_bool(v, k)
            elif k in ("index_quant", "pcie_quant", "gqa_reduce", "cache_mode"):
                coerced[k] = str(v).strip().lower()
            elif k == "kv_layout":
                s = str(v).strip()
                coerced[k] = "auto" if s.lower() == "auto" else s.upper()
            elif k == "prefix_cache_dir":
                coerced[k] = None if (v is None or str(v).strip() == "") else str(v)
            elif k == "prefix_cache_model_id":
                coerced[k] = "" if v is None else str(v)
            else:
                coerced[k] = v

        # When cache_mode is omitted and prefix_cache_dir is explicitly provided, default to
        # "mixed" (if ram_gb > 0) or "nvme" (if ram_gb == 0), matching SGLang's ergonomic behavior.
        if "cache_mode" not in coerced and coerced.get("prefix_cache_dir"):
            ram_gb = coerced.get("prefix_cache_ram_gb", cls.prefix_cache_ram_gb)
            coerced["cache_mode"] = "mixed" if ram_gb > 0 else "nvme"

        return cls(**coerced)

    def to_oasis_config(
        self,
        *,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        block_size: int | None = None,
        index_quant_override: IndexQuant | None = None,
    ) -> OasisConfig:
        """Convert to a core `oasiskv.config.OasisConfig` validated against model geometry."""
        eff_block = self.block_size if block_size is None else int(block_size)
        eff_max_seq = self.max_seq_len if max_seq_len is None else int(max_seq_len)
        aligned_max_seq = ((eff_max_seq + eff_block - 1) // eff_block) * eff_block
        eff_resident_tokens = self.resident_tokens
        if eff_block != self.block_size:
            min_res_blocks = self.sink_blocks + self.local_blocks + 1
            cur_res_blocks = max(min_res_blocks, (self.resident_tokens + eff_block - 1) // eff_block)
            eff_resident_tokens = cur_res_blocks * eff_block
        eff_index_quant = self.index_quant if index_quant_override is None else index_quant_override
        if self.pcie_quant == "wht_int4" and head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"pcie_quant='wht_int4' requires head_dim in {SUPPORTED_HEAD_DIMS}, got {head_dim}"
            )
        if eff_index_quant == "sphere_int4" and head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"index_quant='sphere_int4' requires head_dim in {SUPPORTED_HEAD_DIMS}, got {head_dim}"
            )
        return OasisConfig(
            num_layers=int(num_layers),
            num_q_heads=int(num_q_heads),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            block_size=eff_block,
            max_seq_len=aligned_max_seq,
            resident_tokens=eff_resident_tokens,
            sink_blocks=self.sink_blocks,
            local_blocks=self.local_blocks,
            transfer_cap_c=self.transfer_cap_c,
            kv_dtype=kv_dtype,
            pcie_quant=self.pcie_quant,
            gqa_reduce=self.gqa_reduce,
            batch_size=int(batch_size),
            index_quant=eff_index_quant,
            sphere_beta=self.sphere_beta,
            sphere_rope_dim=self.sphere_rope_dim,
            lazy_cpu_alloc=self.lazy_host_slabs,
            cpu_chunk_blocks=self.host_chunk_blocks,
            quest_alpha=self.quest_alpha,
            streaming_prefill=self.streaming_prefill,
            prefill_tile_tokens=self.prefill_tile_tokens,
        )

    def to_prefix_cache_config(self) -> PrefixCacheConfig | None:
        """Build `PrefixCacheConfig` for `OasisPrefixCache`, or `None` when `cache_mode='off'`."""
        if self.cache_mode == "off":
            return None
        ram_bytes = 0 if self.cache_mode == "nvme" else int(self.prefix_cache_ram_gb * (1024**3))
        nvme_bytes = 0 if self.cache_mode == "ram" else int(self.prefix_cache_nvme_gb * (1024**3))
        return PrefixCacheConfig(
            ram_budget_bytes=ram_bytes,
            nvme_dir=self.prefix_cache_dir if self.cache_mode in ("nvme", "mixed") else None,
            nvme_budget_bytes=nvme_bytes,
            cache_mode=self.cache_mode,
            verify_crc=self.prefix_cache_verify_crc,
            fsync_nvme=self.prefix_cache_fsync,
        )
