"""Principled window auto-sizing and 2-group head-aware W_h allocation for OasisKV.

Implements:
  1. Architecture-aware window auto-sizing `auto_window_size(n_full_layers, n_total_layers)`
     to hold cumulative sparse error constant across hybrid GDN/SWA models and pure dense
     Transformers (e.g., 2048 for Qwen3.5-9B / Qwen3.6-35B-A3B, 2304 for Qwen3.8-27B,
     4096 for Qwen3-8B / Llama-3-70B).
  2. Iso-VRAM 2-group KV-head partitioning (`HeadGroupPlan` + `plan_two_group_allocation`)
     classifying each `(layer, kv_head)` into retrieval (`1`, window `w_ret`) vs local-only
     (`0`, window `local_window`, skipping SphereIndex scoring and host KV offload/gather).
  3. Compact JSON serialization and uint64 per-layer bitmask packing compatible with
     `integrations/llamacpp/oasiskv_ggml.h`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np

MAX_BITMASK_KV_HEADS = 64


def auto_window_size(
    n_full_layers: int,
    n_total_layers: int,
    min_w: int = 2048,
    max_w: int = 4096,
) -> int:
    """Compute principled OasisKV hot-slab window size W* (multiple of 256).

    Formula anchored to the validated Qwen3.6-35B-A3B operating point
    (L_full = 10, r_full = 0.25 -> W = 2048):

        W* = clamp(round_256(2048 * (L_full / 10)^0.35 * (r_full / 0.25)^0.25),
                   min_w, max_w)

    where ``r_full = n_full_layers / n_total_layers``.
    """
    if n_full_layers <= 0:
        raise ValueError(f"n_full_layers must be positive, got {n_full_layers}")
    if n_total_layers <= 0:
        raise ValueError(f"n_total_layers must be positive, got {n_total_layers}")
    if n_full_layers > n_total_layers:
        raise ValueError(
            f"n_full_layers ({n_full_layers}) cannot exceed n_total_layers ({n_total_layers})"
        )
    if min_w <= 0 or max_w < min_w:
        raise ValueError(f"Require 0 < min_w <= max_w, got min_w={min_w}, max_w={max_w}")

    r_full = float(n_full_layers) / float(n_total_layers)
    raw = 2048.0 * ((float(n_full_layers) / 10.0) ** 0.35) * ((r_full / 0.25) ** 0.25)
    rounded = int(math.floor(raw / 256.0 + 0.5)) * 256
    return max(min_w, min(max_w, rounded))


def pack_layer_bitmasks(head_is_retrieval: Sequence[Sequence[int]]) -> list[int]:
    """Pack per-layer 0/1 retrieval flags into uint64 bitmasks for C++/llama.cpp."""
    masks: list[int] = []
    for layer_idx, row in enumerate(head_is_retrieval):
        n_heads = len(row)
        if n_heads > MAX_BITMASK_KV_HEADS:
            raise ValueError(
                f"Layer {layer_idx} has {n_heads} KV heads, exceeding uint64 bitmask limit ({MAX_BITMASK_KV_HEADS})"
            )
        mask = 0
        for h, flag in enumerate(row):
            if int(flag) != 0:
                mask |= 1 << h
        masks.append(mask)
    return masks


def unpack_layer_bitmasks(bitmasks: Sequence[int], n_kv_heads: int) -> list[list[int]]:
    """Unpack per-layer uint64 bitmasks into `[n_layers][n_kv_heads]` 0/1 flags."""
    if n_kv_heads <= 0 or n_kv_heads > MAX_BITMASK_KV_HEADS:
        raise ValueError(
            f"n_kv_heads must be in [1, {MAX_BITMASK_KV_HEADS}], got {n_kv_heads}"
        )
    rows: list[list[int]] = []
    for layer_idx, mask in enumerate(bitmasks):
        m = int(mask)
        if m < 0 or m >= (1 << 64):
            raise ValueError(f"Layer {layer_idx} bitmask out of uint64 range: {m}")
        rows.append([1 if ((m >> h) & 1) else 0 for h in range(n_kv_heads)])
    return rows


@dataclass(frozen=True)
class HeadGroupPlan:
    """2-group head-aware KV window plan (retrieval heads vs local-only heads).

    Note: `vram_ratio`, `index_reduction_ratio`, and `pcie_reduction_ratio` are projected
    estimates for a compact two-pool slab allocator (where retrieval and local-only heads
    own separate hot-slab capacities `w_ret` and `local_window`). The current rectangular
    single-slab `llama.cpp` runtime allocates the uniform slab and uses `layer_bitmasks`
    to skip index scoring, Top-K admission, and PCIe gather on local-only heads.
    """

    n_layers: int
    n_kv_heads: int
    baseline_window: int
    local_window: int
    w_ret: int
    block_size: int
    per_layer_uniform: bool
    head_is_retrieval: list[list[int]]
    layer_bitmasks: list[int]
    n_retrieval_heads: int
    n_local_heads: int
    vram_ratio: float
    index_reduction_ratio: float
    pcie_reduction_ratio: float
    retrieval_scores: list[list[float]] | None = None

    @property
    def total_heads(self) -> int:
        return self.n_layers * self.n_kv_heads

    @property
    def baseline_hot_tokens(self) -> int:
        return self.total_heads * self.baseline_window

    @property
    def planned_hot_tokens(self) -> int:
        return self.n_retrieval_heads * self.w_ret + self.n_local_heads * self.local_window

    @property
    def retrieval_head_fraction(self) -> float:
        return float(self.n_retrieval_heads) / float(self.total_heads)

    @property
    def layer_retrieval_counts(self) -> list[int]:
        return [sum(row) for row in self.head_is_retrieval]

    def to_dict(self, include_scores: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "n_layers": self.n_layers,
            "n_kv_heads": self.n_kv_heads,
            "baseline_window": self.baseline_window,
            "local_window": self.local_window,
            "w_ret": self.w_ret,
            "block_size": self.block_size,
            "per_layer_uniform": self.per_layer_uniform,
            "layer_bitmasks": list(self.layer_bitmasks),
            "n_retrieval_heads": self.n_retrieval_heads,
            "n_local_heads": self.n_local_heads,
            "vram_ratio": self.vram_ratio,
            "index_reduction_ratio": self.index_reduction_ratio,
            "pcie_reduction_ratio": self.pcie_reduction_ratio,
        }
        if include_scores and self.retrieval_scores is not None:
            payload["retrieval_scores"] = [
                [float(v) for v in row] for row in self.retrieval_scores
            ]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HeadGroupPlan:
        version = int(data.get("schema_version", 1))
        if version != 1:
            raise ValueError(f"Unsupported HeadGroupPlan schema_version: {version}")

        n_layers = int(data["n_layers"])
        n_kv_heads = int(data["n_kv_heads"])
        baseline_window = int(data["baseline_window"])
        local_window = int(data["local_window"])
        w_ret = int(data["w_ret"])
        block_size = int(data["block_size"])
        per_layer_uniform = bool(data["per_layer_uniform"])

        if "layer_bitmasks" in data:
            layer_bitmasks = [int(m) for m in data["layer_bitmasks"]]
            if len(layer_bitmasks) != n_layers:
                raise ValueError(
                    f"layer_bitmasks length ({len(layer_bitmasks)}) != n_layers ({n_layers})"
                )
            head_is_retrieval = unpack_layer_bitmasks(layer_bitmasks, n_kv_heads)
        elif "head_is_retrieval" in data:
            head_is_retrieval = [
                [1 if int(v) != 0 else 0 for v in row]
                for row in data["head_is_retrieval"]
            ]
            if len(head_is_retrieval) != n_layers or any(
                len(row) != n_kv_heads for row in head_is_retrieval
            ):
                raise ValueError("head_is_retrieval shape does not match (n_layers, n_kv_heads)")
            layer_bitmasks = pack_layer_bitmasks(head_is_retrieval)
        else:
            raise ValueError("HeadGroupPlan dict requires 'layer_bitmasks' or 'head_is_retrieval'")

        total_heads = n_layers * n_kv_heads
        n_retrieval_heads = sum(sum(row) for row in head_is_retrieval)
        n_local_heads = total_heads - n_retrieval_heads
        baseline_hot = total_heads * baseline_window
        planned_hot = n_retrieval_heads * w_ret + n_local_heads * local_window
        vram_ratio = float(planned_hot) / float(baseline_hot)
        reduction_ratio = 1.0 - (float(n_retrieval_heads) / float(total_heads))

        raw_scores = data.get("retrieval_scores")
        scores: list[list[float]] | None = None
        if raw_scores is not None:
            scores = [[float(v) for v in row] for row in raw_scores]

        return cls(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            baseline_window=baseline_window,
            local_window=local_window,
            w_ret=w_ret,
            block_size=block_size,
            per_layer_uniform=per_layer_uniform,
            head_is_retrieval=head_is_retrieval,
            layer_bitmasks=layer_bitmasks,
            n_retrieval_heads=n_retrieval_heads,
            n_local_heads=n_local_heads,
            vram_ratio=vram_ratio,
            index_reduction_ratio=reduction_ratio,
            pcie_reduction_ratio=reduction_ratio,
            retrieval_scores=scores,
        )

    def to_json(self, include_scores: bool = False, indent: int | None = None) -> str:
        if indent is None:
            return json.dumps(self.to_dict(include_scores=include_scores), separators=(",", ":"))
        return json.dumps(self.to_dict(include_scores=include_scores), indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> HeadGroupPlan:
        return cls.from_dict(json.loads(raw))


def _coerce_scores_2d(
    retrieval_scores: Any,
    n_layers: int,
    n_kv_heads: int,
) -> np.ndarray:
    if hasattr(retrieval_scores, "detach") and hasattr(retrieval_scores, "cpu"):
        arr = retrieval_scores.detach().cpu().to(dtype=None).numpy()
    else:
        arr = np.asarray(retrieval_scores, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (n_layers, n_kv_heads):
        raise ValueError(
            f"retrieval_scores shape {arr.shape} does not match expected ({n_layers}, {n_kv_heads})"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("retrieval_scores must contain only finite values")
    return arr


def plan_two_group_allocation(
    retrieval_scores: Any,
    n_layers: int,
    n_kv_heads: int,
    baseline_window: int = 2048,
    local_window: int = 256,
    retrieval_fraction: float = 0.30,
    block_size: int = 16,
    per_layer_uniform: bool = False,
) -> HeadGroupPlan:
    """Partition KV heads into retrieval (W_ret) vs local-only (W_loc) under an iso-VRAM cap.

    Args:
        retrieval_scores: 2D array-like of shape `(n_layers, n_kv_heads)` giving each KV head's
            long-range retrieval importance (higher = more likely to be a retrieval head).
        n_layers: Number of full-attention layers.
        n_kv_heads: Number of KV heads per layer (<= 64 for uint64 bitmask export).
        baseline_window: Uniform baseline hot-slab window in tokens (multiple of `block_size`).
        local_window: Local-only head hot window in tokens (multiple of `block_size`,
            `<= baseline_window`).
        retrieval_fraction: Target fraction of heads assigned to the retrieval group in `[0, 1]`.
        block_size: Block alignment granularity in tokens (e.g., 16 or 256).
        per_layer_uniform: If True, select the exact same number of retrieval heads in every
            layer (ideal for rectangular FlashAttention head slicing); if False, select the top
            heads globally across all `(layer, kv_head)` pairs.

    Returns:
        `HeadGroupPlan` with block-aligned `w_ret` strictly satisfying
        `planned_hot_tokens <= baseline_hot_tokens` (`vram_ratio <= 1.0`).
    """
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    if n_kv_heads <= 0 or n_kv_heads > MAX_BITMASK_KV_HEADS:
        raise ValueError(
            f"n_kv_heads must be in [1, {MAX_BITMASK_KV_HEADS}], got {n_kv_heads}"
        )
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if local_window < block_size or (local_window % block_size) != 0:
        raise ValueError(
            f"local_window ({local_window}) must be a positive multiple of block_size ({block_size})"
        )
    if baseline_window < local_window or (baseline_window % block_size) != 0:
        raise ValueError(
            f"baseline_window ({baseline_window}) must be >= local_window ({local_window}) "
            f"and a multiple of block_size ({block_size})"
        )
    if not math.isfinite(retrieval_fraction) or not (0.0 <= retrieval_fraction <= 1.0):
        raise ValueError(f"retrieval_fraction must be in [0.0, 1.0], got {retrieval_fraction}")

    scores = _coerce_scores_2d(retrieval_scores, n_layers, n_kv_heads)
    head_is_retrieval = [[0 for _ in range(n_kv_heads)] for _ in range(n_layers)]
    total_heads = n_layers * n_kv_heads

    if per_layer_uniform:
        if retrieval_fraction == 0.0:
            k_per_layer = 0
        else:
            k_per_layer = min(
                n_kv_heads,
                max(1, int(math.floor(n_kv_heads * retrieval_fraction + 0.5))),
            )
        for l_idx in range(n_layers):
            ranked = sorted(
                range(n_kv_heads),
                key=lambda h: (-float(scores[l_idx, h]), h),
            )
            for h in ranked[:k_per_layer]:
                head_is_retrieval[l_idx][h] = 1
    else:
        if retrieval_fraction == 0.0:
            k_total = 0
        else:
            k_total = min(
                total_heads,
                max(1, int(math.floor(total_heads * retrieval_fraction + 0.5))),
            )
        ranked_all = sorted(
            ((l_idx, h) for l_idx in range(n_layers) for h in range(n_kv_heads)),
            key=lambda lh: (-float(scores[lh[0], lh[1]]), lh[0], lh[1]),
        )
        for l_idx, h in ranked_all[:k_total]:
            head_is_retrieval[l_idx][h] = 1

    n_ret = sum(sum(row) for row in head_is_retrieval)
    n_loc = total_heads - n_ret
    baseline_hot = total_heads * baseline_window

    if n_ret == 0:
        w_ret = local_window
    else:
        rem_budget = baseline_hot - n_loc * local_window
        w_ret = (rem_budget // n_ret // block_size) * block_size

    planned_hot = n_ret * w_ret + n_loc * local_window
    vram_ratio = float(planned_hot) / float(baseline_hot)
    reduction_ratio = 1.0 - (float(n_ret) / float(total_heads))
    layer_bitmasks = pack_layer_bitmasks(head_is_retrieval)

    return HeadGroupPlan(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        baseline_window=baseline_window,
        local_window=local_window,
        w_ret=w_ret,
        block_size=block_size,
        per_layer_uniform=per_layer_uniform,
        head_is_retrieval=head_is_retrieval,
        layer_bitmasks=layer_bitmasks,
        n_retrieval_heads=n_ret,
        n_local_heads=n_loc,
        vram_ratio=vram_ratio,
        index_reduction_ratio=reduction_ratio,
        pcie_reduction_ratio=reduction_ratio,
        retrieval_scores=[[float(scores[l, h]) for h in range(n_kv_heads)] for l in range(n_layers)],
    )
