"""Configuration for the OasisKV lookahead sparse KV prefetch engine."""

from dataclasses import dataclass
import math
from typing import Literal

import torch

from .sphere_index_cuda import SUPPORTED_HEAD_DIMS


@dataclass(frozen=True)
class OasisConfig:
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int = 16
    max_seq_len: int = 65536
    resident_tokens: int = 2048
    sink_blocks: int = 4
    local_blocks: int = 8
    transfer_cap_c: int = 4
    kv_dtype: torch.dtype = torch.float16
    pcie_quant: Literal["none", "int8", "wht_int4"] = "none"
    gqa_reduce: Literal["max", "mean"] = "max"
    batch_size: int = 1
    # Page-index storage:
    # - "none": Quest k_min/k_max in kv_dtype (4*D bytes/block for BF16/FP16)
    # - "int8": Quest k_min/k_max in INT8 + FP32 scales (2*D + 8 bytes/block)
    # - "sphere_int4": SphereIndex INT4 WHT centroid + FP32 scale + 2x FP16 radii (D//2 + 8 bytes/block)
    index_quant: Literal["none", "int8", "sphere_int4"] = "none"
    # SphereIndex radius weight (>= 0.0) and RoPE split dimension (None -> min(64, D) if D >= 256 else D).
    sphere_beta: float = 0.10
    sphere_rope_dim: int | None = None
    # Allocate host KV in (H_kv, cpu_chunk_blocks, B, D) chunks per (layer, request) on first write
    # instead of one eager (L, H, max_blocks, B, D) pinned buffer. Not CUDA-Graph capturable.
    lazy_cpu_alloc: bool = False
    cpu_chunk_blocks: int = 64
    # Shrunk-Box Quest radius weight in [0.0, 1.0]: score = q.k_mid + quest_alpha * |q|.k_rad.
    # 1.0 = exact Quest upper bound; 0.25 suppresses D=256 / partial-RoPE box slack (~35% -> ~95% Top-8).
    quest_alpha: float = 1.0
    # Architecture 2A: Direct-to-host streaming tile-pipelined chunked prefill (O(1) prefill GPU VRAM).
    streaming_prefill: bool = False
    prefill_tile_tokens: int = 16384
    # Block-boundary induction-head co-fetch: propagate each eligible block's score one hop
    # to its eligible successor `b + 1` (by 1 ULP below `b`) before top-k selection so multi-token
    # cues straddling a 16-token block boundary do not fetch `b` without `b + 1`.
    successor_cofetch: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.resident_tokens % self.block_size != 0:
            raise ValueError("resident_tokens must be a multiple of block_size")
        if self.resident_blocks <= self.sink_blocks + self.local_blocks:
            raise ValueError(
                f"resident_blocks ({self.resident_blocks}) must exceed "
                f"sink_blocks ({self.sink_blocks}) + local_blocks ({self.local_blocks})"
            )
        if self.transfer_cap_c < 0:
            raise ValueError("transfer_cap_c must be non-negative")
        if self.pcie_quant not in ("none", "int8", "wht_int4"):
            raise ValueError(f"Unsupported pcie_quant: {self.pcie_quant}")
        if self.pcie_quant == "wht_int4" and self.head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"pcie_quant='wht_int4' requires head_dim in {SUPPORTED_HEAD_DIMS}, got {self.head_dim}"
            )
        if self.index_quant not in ("none", "int8", "sphere_int4"):
            raise ValueError(f"Unsupported index_quant: {self.index_quant}")
        if not math.isfinite(self.sphere_beta) or self.sphere_beta < 0.0:
            raise ValueError(f"sphere_beta must be finite and >= 0.0, got {self.sphere_beta}")
        if self.sphere_rope_dim is not None and not (0 <= self.sphere_rope_dim <= self.head_dim):
            raise ValueError(
                f"sphere_rope_dim must be in [0, head_dim ({self.head_dim})], got {self.sphere_rope_dim}"
            )
        if self.index_quant == "sphere_int4":
            if self.head_dim not in SUPPORTED_HEAD_DIMS:
                raise ValueError(
                    f"index_quant='sphere_int4' requires head_dim in {SUPPORTED_HEAD_DIMS}, got {self.head_dim}"
                )
            if self.gqa_reduce != "max":
                raise ValueError(
                    f"index_quant='sphere_int4' only supports gqa_reduce='max', got {self.gqa_reduce!r}"
                )
            if self.local_blocks < 1:
                raise ValueError(
                    f"index_quant='sphere_int4' requires local_blocks >= 1, got {self.local_blocks}"
                )
        if self.cpu_chunk_blocks <= 0:
            raise ValueError("cpu_chunk_blocks must be positive")
        if not math.isfinite(self.quest_alpha) or not (0.0 <= self.quest_alpha <= 1.0):
            raise ValueError(f"quest_alpha must be in [0.0, 1.0], got {self.quest_alpha}")
        if self.prefill_tile_tokens <= 0:
            raise ValueError("prefill_tile_tokens must be positive")

    @property
    def resolved_sphere_rope_dim(self) -> int:
        if self.sphere_rope_dim is not None:
            return self.sphere_rope_dim
        return min(64, self.head_dim) if self.head_dim >= 256 else self.head_dim

    @property
    def total_kv_heads(self) -> int:
        return self.batch_size * self.num_kv_heads

    @property
    def total_q_heads(self) -> int:
        return self.batch_size * self.num_q_heads

    @property
    def gqa_group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_blocks(self) -> int:
        return (self.max_seq_len + self.block_size - 1) // self.block_size

    @property
    def resident_blocks(self) -> int:
        return self.resident_tokens // self.block_size

    @property
    def sparse_slots(self) -> int:
        return self.resident_blocks - self.sink_blocks - self.local_blocks

    @property
    def sparse_slot_start(self) -> int:
        return self.sink_blocks

    @property
    def sparse_slot_end(self) -> int:
        return self.resident_blocks - self.local_blocks

    @property
    def local_slot_start(self) -> int:
        return self.resident_blocks - self.local_blocks
