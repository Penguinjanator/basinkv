"""`oasiskv` attention backend for SGLang.

Targets upstream SGLang commit a3f0bff5babfe18d3862e134449cd8fd11fcb84a, whose
`AttentionBackend` contract is `init_forward_metadata` / `init_forward_metadata_out_graph(fb,
in_capture)` / `init_forward_metadata_in_graph(fb)` / `on_after_cuda_graph_warmup`. The legacy
`init_forward_metadata_capture_cuda_graph` / `..._replay_cuda_graph` hooks were removed from the
upstream ABC; they are kept here as thin shims for older SGLang trees.

Decode path per layer (all static-shape, captured into the decode CUDA graph):
  wait for this layer's previous-step prefetch -> append token into the tail slot ->
  paged attention over the request's W shared pages -> fork the lookahead prefetch.

The attention kernels here are the PyTorch SDPA reference (paged gather + mask), which is exact
and runs on CPU for tests. The production decode kernel is FlashInfer's paged decode in HND
layout over the same `(page_ids, last_page_len)` metadata; see WIRING_PATCH.md (GPU follow-up).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F

from oasiskv.sparse_prefill import (
    SparsePrefillConfig,
    SparsePrefillSelection,
    masked_prefill_attn_with_lse,
    select_sparse_prefill_blocks,
)

from .oasiskv_coordinator import OasisKVCoordinator
from .oasiskv_memory_pool import OasisMHATokenToKVPool

_LOG2E = 1.0 / math.log(2.0)
_LN2 = math.log(2.0)
_FI_HEAD_DIM_CACHE: dict[tuple[int, torch.dtype, int], bool] = {}


def _flashinfer_supports_head_dim(head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Dynamically check whether installed FlashInfer supports `head_dim` on `(device, dtype)`."""
    if not FLASHINFER_AVAILABLE or device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return False
    d = int(head_dim)
    if d in (64, 128, 256):
        return True
    if d != 512:
        return False
    dev_idx = 0 if device.index is None else int(device.index)
    key = (d, dtype, dev_idx)
    cached = _FI_HEAD_DIM_CACHE.get(key)
    if cached is not None:
        return cached
    supported = False
    try:  # pragma: no cover - GPU runtime probe
        if _flashinfer_single_prefill is not None:
            q_probe = torch.zeros((1, 2, d), dtype=dtype, device=device)
            k_probe = torch.zeros((1, 1, d), dtype=dtype, device=device)
            v_probe = torch.zeros((1, 1, d), dtype=dtype, device=device)
            _flashinfer_single_prefill(
                q_probe,
                k_probe,
                v_probe,
                causal=False,
                kv_layout="NHD",
                sm_scale=1.0,
            )
            supported = True
    except Exception:
        supported = False
    _FI_HEAD_DIM_CACHE[key] = supported
    return supported


def _layer_logit_cap(layer: Any) -> float:
    cap = getattr(layer, "logit_cap", 0.0)
    return float(cap) if cap else 0.0


def _layer_sinks(layer: Any, kwargs: dict[str, Any] | None = None) -> torch.Tensor | None:
    """Resolve learned attention sinks (`(Hq,)` or per-query `(N_tok, Hq)`), preferring forward `kwargs['sinks']`."""
    if kwargs is not None:
        kw_sinks = kwargs.get("sinks")
        if isinstance(kw_sinks, torch.Tensor):
            return kw_sinks
    sinks = getattr(layer, "sinks", None)
    return sinks if isinstance(sinks, torch.Tensor) else None


def _slice_sinks_for_range(sinks: torch.Tensor | None, start: int, end: int) -> torch.Tensor | None:
    """Slice per-query `(N_tok, Hq)` or batched `(bs, Tq, Hq)` sinks to `[start:end]`; keep `(Hq,)` static."""
    if sinks is None or sinks.ndim <= 1:
        return sinks
    if sinks.ndim > 2:
        sinks = sinks.reshape(-1, sinks.shape[-1])
    return sinks[start:end]


def _reshape_sinks_4d(
    sinks: torch.Tensor, bsz: int, hq: int, tq: int, device: torch.device
) -> torch.Tensor:
    """Broadcast `(Hq,)`, `(bsz*tq, Hq)`, or `(bsz, tq, Hq)` sinks to `(bsz, hq, tq, 1)` float32."""
    s = sinks.to(device=device, dtype=torch.float32)
    if s.ndim == 1:
        if s.shape[0] != hq:
            raise ValueError(f"1D sinks length ({s.shape[0]}) != num_q_heads ({hq})")
        return s.view(1, hq, 1, 1).expand(bsz, hq, tq, 1)
    if s.ndim == 2:
        if s.shape == (bsz * tq, hq):
            return s.view(bsz, tq, hq).transpose(1, 2).unsqueeze(-1)
        if s.shape == (bsz, hq) and tq == 1:
            return s.view(bsz, hq, 1, 1)
        if s.shape == (tq, hq) and bsz == 1:
            return s.transpose(0, 1).view(1, hq, tq, 1)
        raise ValueError(f"2D sinks shape {tuple(s.shape)} incompatible with (bsz={bsz}, tq={tq}, hq={hq})")
    if s.ndim == 3 and s.shape == (bsz, tq, hq):
        return s.transpose(1, 2).unsqueeze(-1)
    raise ValueError(f"Unsupported sinks shape {tuple(s.shape)} for (bsz={bsz}, tq={tq}, hq={hq})")


def _extract_rel_logits(kwargs: dict[str, Any]) -> torch.Tensor | None:
    rel = kwargs.get("rel_bias")
    if isinstance(rel, torch.Tensor):
        return rel
    aux = kwargs.get("aux_tensors")
    if aux is not None and len(aux) > 0 and isinstance(aux[0], torch.Tensor):
        return aux[0]
    return None


def _rel_bias_for_extend(
    rel_logits_req: torch.Tensor,  # (e, Hq, E)
    prefix_len: int,
    k_start_pos: int,
    kv_len: int,
) -> torch.Tensor:
    """Compute `(1, Hq, e, kv_len)` float32 Inkling relative position bias for extend queries."""
    e, hq, extent = rel_logits_req.shape
    dev = rel_logits_req.device
    if e == 0 or kv_len == 0 or extent <= 0:
        return torch.zeros((1, hq, e, kv_len), dtype=torch.float32, device=dev)
    q_pos = torch.arange(e, dtype=torch.int64, device=dev)[:, None] + int(prefix_len)
    k_pos = torch.arange(kv_len, dtype=torch.int64, device=dev)[None, :] + int(k_start_pos)
    dist = q_pos - k_pos  # (e, kv_len)
    in_range = (dist >= 0) & (dist < extent)
    idx = dist.clamp(0, extent - 1).unsqueeze(0).expand(hq, e, kv_len)
    src = rel_logits_req.float().transpose(0, 1)  # (Hq, e, E)
    bias = torch.gather(src, dim=-1, index=idx)
    bias = torch.where(in_range.unsqueeze(0), bias, torch.zeros_like(bias))
    return bias.unsqueeze(0)


def _rel_bias_for_decode_positions(
    rel_logits_bs: torch.Tensor,   # (bs, Hq, E)
    q_pos: torch.Tensor,           # (bs,) int64
    k_pos: torch.Tensor,           # (bs, Hkv_or_1, Tk) int64
    k_valid: torch.Tensor | None = None,  # (bs, Hkv_or_1, Tk) bool
) -> torch.Tensor:
    """Compute `(bs, Hq, 1, Tk)` float32 Inkling relative position bias for arbitrary key positions."""
    bs, hq, extent = rel_logits_bs.shape
    tk = k_pos.shape[-1]
    dev = rel_logits_bs.device
    if bs == 0 or tk == 0 or extent <= 0:
        return torch.zeros((bs, hq, 1, tk), dtype=torch.float32, device=dev)
    h_k = k_pos.shape[1]
    if h_k == 1:
        k_pos_hq = k_pos.expand(bs, hq, tk)
        k_val_hq = k_valid.expand(bs, hq, tk) if k_valid is not None else None
    elif h_k == hq:
        k_pos_hq = k_pos
        k_val_hq = k_valid
    else:
        g = hq // h_k
        k_pos_hq = k_pos.repeat_interleave(g, dim=1)
        k_val_hq = k_valid.repeat_interleave(g, dim=1) if k_valid is not None else None
    dist = q_pos.to(dtype=torch.int64, device=dev).view(bs, 1, 1) - k_pos_hq.to(dtype=torch.int64, device=dev)
    in_range = (dist >= 0) & (dist < extent)
    if k_val_hq is not None:
        in_range = in_range & k_val_hq.to(device=dev)
    idx = dist.clamp(0, extent - 1)
    bias = torch.gather(rel_logits_bs.float(), dim=-1, index=idx)
    bias = torch.where(in_range, bias, torch.zeros_like(bias))
    return bias.unsqueeze(2)


def _apply_sinks_to_merged(
    out: torch.Tensor,        # (..., Hq, Dv)
    lse: torch.Tensor,        # (..., Hq)
    sinks: torch.Tensor,      # (Hq,) or (..., Hq)
    *,
    lse_base: str = "log2",
) -> torch.Tensor:
    """Fold per-head `(Hq,)` or per-query `(..., Hq)` learned attention sinks into merged `(out, lse)`."""
    lse_ln = lse.float() * _LN2 if lse_base == "log2" else lse.float()
    s = sinks.to(device=out.device, dtype=torch.float32)
    if s.ndim == 1:
        sink_f = s.reshape(*([1] * (lse_ln.ndim - 1)), -1)
    else:
        sink_f = s.reshape(lse_ln.shape)
    # exp(L) / (exp(L) + exp(sink)) = sigmoid(L - sink); handles L = -inf -> 0.0 cleanly.
    scale = torch.where(torch.isfinite(lse_ln), torch.sigmoid(lse_ln - sink_f), torch.zeros_like(lse_ln))
    return (out.float() * scale.unsqueeze(-1)).to(out.dtype)


def _exact_sdpa_with_mods(
    q: torch.Tensor,          # (B_sz, Hq, Tq, D)
    k: torch.Tensor,          # (B_sz, Hkv, Tk, D)
    v: torch.Tensor,          # (B_sz, Hkv, Tk, Dv)
    sm_scale: float,
    *,
    attn_mask: torch.Tensor | None = None,    # bool (B_sz, 1|Hq, Tq, Tk), True=valid
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,        # (Hq,)
    rel_bias_4d: torch.Tensor | None = None,  # float (B_sz, Hq, Tq, Tk)
    return_lse: bool = False,
    lse_base: str = "log2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 attention supporting GQA, causal/window masks, logit softcap, sinks, and rel_bias."""
    bsz, hq, tq, d = q.shape
    hkv = k.shape[1]
    tk = k.shape[2]
    dv = v.shape[3]
    if hq % hkv != 0:
        raise ValueError(f"num_q_heads ({hq}) must be divisible by num_kv_heads ({hkv})")
    g = hq // hkv
    q_f = q.float().reshape(bsz * hkv, g * tq, d)
    k_f = k.float().reshape(bsz * hkv, tk, d)
    v_f = v.float().reshape(bsz * hkv, tk, dv)
    scores = torch.bmm(q_f, k_f.transpose(1, 2)).mul_(float(sm_scale)).view(bsz, hq, tq, tk)
    if rel_bias_4d is not None:
        scores = scores + rel_bias_4d.to(device=scores.device, dtype=torch.float32)
    if logit_cap > 0.0:
        cap = float(logit_cap)
        scores = cap * torch.tanh(scores / cap)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask.to(device=scores.device), float("-inf"))

    if sinks is not None:
        sink_col = _reshape_sinks_4d(sinks, bsz, hq, tq, scores.device)
        m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink_col)
        exp_s = torch.exp(scores - m)
        exp_sink = torch.exp(sink_col - m)
        denom = exp_s.sum(dim=-1, keepdim=True) + exp_sink
        probs = (exp_s / denom).reshape(bsz * hkv, g * tq, tk)
        lse_ln = (m + torch.log(denom)).squeeze(-1)
    else:
        m = scores.amax(dim=-1, keepdim=True)
        finite_m = torch.isfinite(m)
        safe_m = torch.where(finite_m, m, torch.zeros_like(m))
        exp_s = torch.where(finite_m, torch.exp(scores - safe_m), torch.zeros_like(scores))
        denom = exp_s.sum(dim=-1, keepdim=True)
        safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        probs = (exp_s / safe_denom).reshape(bsz * hkv, g * tq, tk)
        lse_ln = torch.where(finite_m, safe_m + torch.log(safe_denom), torch.full_like(m, float("-inf"))).squeeze(-1)

    out = torch.bmm(probs, v_f).view(bsz, hq, tq, dv)
    dst_dtype = q.dtype if out_dtype is None else out_dtype
    out = out.to(dst_dtype)
    if not return_lse:
        return out
    lse = (lse_ln * _LOG2E) if lse_base == "log2" else lse_ln
    return out, lse

try:  # pragma: no cover - GPU fast path when FlashInfer is installed
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper as _FlashInferDecodeWrapper,
        BatchPrefillWithPagedKVCacheWrapper as _FlashInferPrefillWrapper,
        single_prefill_with_kv_cache as _flashinfer_single_prefill,
    )

    try:
        from flashinfer.cascade import merge_state as _flashinfer_merge_state
    except ImportError:
        _flashinfer_merge_state = None

    FLASHINFER_AVAILABLE = True
except ImportError:
    _FlashInferDecodeWrapper = None
    _FlashInferPrefillWrapper = None
    _flashinfer_single_prefill = None
    _flashinfer_merge_state = None
    FLASHINFER_AVAILABLE = False

try:  # pragma: no cover - exercised only where SGLang is installed
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend as _AttentionBackendBase

    SGLANG_AVAILABLE = True
except ImportError:  # local venv: no SGLang, keep the same method surface
    SGLANG_AVAILABLE = False

    class _AttentionBackendBase:  # type: ignore[no-redef]
        """Minimal stand-in for `sglang...base_attn_backend.AttentionBackend`."""

        forward_metadata: Optional[object] = None

        def init_forward_metadata(self, forward_batch: Any) -> None:
            self.init_forward_metadata_out_graph(forward_batch)
            self.init_forward_metadata_in_graph(forward_batch)

        def init_forward_metadata_out_graph(self, forward_batch: Any, in_capture: bool = False) -> None:
            pass

        def init_forward_metadata_in_graph(self, forward_batch: Any) -> None:
            pass

        def on_after_cuda_graph_warmup(self) -> None:
            pass

        def forward(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
            if forward_batch.forward_mode.is_idle():
                return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
            if forward_batch.forward_mode.is_decode():
                return self.forward_decode(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
            return self.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)


LOCAL_ATTENTION_BACKENDS: dict[str, Any] = {}


@dataclass
class OasisDecodeMetadata:
    page_ids: torch.Tensor       # (bs, W) shared physical pages per row
    slot_valid: torch.Tensor     # (bs, W)
    last_page_len: torch.Tensor  # (bs,)
    token_mask: torch.Tensor     # (bs, W*B)


def _causal_draft_attn_with_lse(
    qd: torch.Tensor,
    kd: torch.Tensor,
    vd: torch.Tensor,
    sm_scale: float,
    *,
    causal_upper: torch.Tensor | None = None,
    lse_base: str = "log2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 causal self-attention over `(bs, T, Hq/H, D)` draft tokens with LSE.

    Returns `(out_draft, lse_draft)` where `out_draft` is `(bs * T, Hq, D)` in `qd.dtype`
    and `lse_draft` is `(bs * T, Hq)` float32 in `lse_base` (`"log2"` matching FlashInfer or `"ln"`).
    Zero host syncs and CUDA-graph capturable.
    """
    bs, T, Hq, D = qd.shape
    H = kd.shape[2]
    if Hq % H != 0:
        raise ValueError(f"num_q_heads ({Hq}) must be divisible by num_kv_heads ({H})")
    G = Hq // H
    q_f = qd.float().permute(0, 2, 1, 3).reshape(bs * H, G * T, D)
    k_f = kd.float().permute(0, 2, 1, 3).reshape(bs * H, T, D)
    v_f = vd.float().permute(0, 2, 1, 3).reshape(bs * H, T, D)

    scores = torch.bmm(q_f, k_f.transpose(1, 2)).mul_(sm_scale).view(bs, Hq, T, T)
    if T > 1:
        if causal_upper is None:
            causal_upper = torch.triu(
                torch.ones((T, T), dtype=torch.bool, device=qd.device), diagonal=1
            )
        scores = scores.masked_fill(causal_upper, float("-inf"))

    m = scores.amax(dim=-1, keepdim=True)
    exp_s = torch.exp(scores - m)
    denom = exp_s.sum(dim=-1, keepdim=True)
    probs = (exp_s / denom).reshape(bs * H, G * T, T)

    out_draft = (
        torch.bmm(probs, v_f)
        .view(bs, Hq, T, D)
        .transpose(1, 2)
        .reshape(bs * T, Hq, D)
        .to(qd.dtype)
    )
    lse_ln = (m + torch.log(denom)).squeeze(-1).transpose(1, 2).reshape(bs * T, Hq)
    if lse_base == "log2":
        lse_draft = lse_ln * _LOG2E
    elif lse_base == "ln":
        lse_draft = lse_ln
    else:
        raise ValueError(f"unsupported lse_base: {lse_base!r}")
    return out_draft, lse_draft


def _merge_attn_states_with_lse(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    *,
    lse_base: str = "log2",
    use_flashinfer: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax merge of two KV segments `(v_a, s_a)` and `(v_b, s_b)`, returning `(v_merged, s_merged)`.

    `v_*` have shape `(N, Hq, D)` and `s_*` have shape `(N, Hq)` float32 LSE in `lse_base`
    (`-inf` represents an empty segment). Uses FlashInfer's fused `merge_state` CUDA kernel
    when available and within its thread-block limits, with an exact NaN-safe PyTorch fallback.
    """
    if (
        use_flashinfer
        and _flashinfer_merge_state is not None
        and lse_base == "log2"
        and v_a.is_cuda
        and v_b.is_cuda
        and v_a.dtype == v_b.dtype
        and v_a.dtype in (torch.float16, torch.bfloat16)
    ):
        _, hq, d = v_a.shape
        if d in (64, 128, 256, 512):
            # FlashInfer MergeStateKernel launches (bdx, hq) threads per block; guard <= 1024.
            vec_size = max(16 // v_a.element_size(), d // 32)
            if (d // vec_size) * hq <= 1024:
                merged, s_merged = _flashinfer_merge_state(
                    v_a.contiguous(),
                    s_a.to(torch.float32).contiguous(),
                    v_b.contiguous(),
                    s_b.to(torch.float32).contiguous(),
                )
                return merged, s_merged.to(torch.float32)

    s_a_f = s_a.to(torch.float32)
    s_b_f = s_b.to(torch.float32)
    s_max = torch.maximum(s_a_f, s_b_f)
    finite_a = torch.isfinite(s_a_f)
    finite_b = torch.isfinite(s_b_f)
    either_finite = finite_a | finite_b
    diff_a = torch.where(finite_a, s_a_f - s_max, float("-inf"))
    diff_b = torch.where(finite_b, s_b_f - s_max, float("-inf"))
    if lse_base == "log2":
        w_a = torch.exp2(diff_a)
        w_b = torch.exp2(diff_b)
        denom = w_a + w_b
        safe_denom = torch.where(denom > 0.0, denom, 1.0)
        s_merged = torch.where(either_finite, s_max + torch.log2(safe_denom), float("-inf"))
    elif lse_base == "ln":
        w_a = torch.exp(diff_a)
        w_b = torch.exp(diff_b)
        denom = w_a + w_b
        safe_denom = torch.where(denom > 0.0, denom, 1.0)
        s_merged = torch.where(either_finite, s_max + torch.log(safe_denom), float("-inf"))
    else:
        raise ValueError(f"unsupported lse_base: {lse_base!r}")
    scale_a = (w_a / safe_denom).unsqueeze(-1)
    scale_b = (w_b / safe_denom).unsqueeze(-1)
    term_a = torch.where(finite_a.unsqueeze(-1), scale_a * v_a.float(), 0.0)
    term_b = torch.where(finite_b.unsqueeze(-1), scale_b * v_b.float(), 0.0)
    return (term_a + term_b).to(v_a.dtype), s_merged


def _merge_attn_states(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    *,
    lse_base: str = "log2",
    use_flashinfer: bool = True,
) -> torch.Tensor:
    """Exact online-softmax merge of two KV segments `(v_a, s_a)` and `(v_b, s_b)`."""
    merged, _ = _merge_attn_states_with_lse(
        v_a, s_a, v_b, s_b, lse_base=lse_base, use_flashinfer=use_flashinfer
    )
    return merged


def _tile_attn_with_lse(
    q_cur: torch.Tensor,
    k_tile: torch.Tensor,
    v_tile: torch.Tensor,
    sm_scale: float,
    *,
    causal: bool,
    lse_base: str = "log2",
    use_flashinfer: bool = False,
    out_dtype: torch.dtype | None = None,
    logit_cap: float = 0.0,
    rel_bias_4d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-request attention over one KV tile `(kv_len, H, D)` returning `(out (e, Hq, D), lse (e, Hq))`."""
    if (
        use_flashinfer
        and _flashinfer_single_prefill is not None
        and lse_base == "log2"
        and rel_bias_4d is None
        and q_cur.is_cuda
        and q_cur.dtype in (torch.float16, torch.bfloat16)
    ):
        fi_kw: dict[str, Any] = dict(
            causal=causal,
            kv_layout="NHD",
            sm_scale=sm_scale,
            return_lse=True,
        )
        if logit_cap > 0.0:
            fi_kw["logits_soft_cap"] = float(logit_cap)
        try:
            o_nhd, lse = _flashinfer_single_prefill(
                q_cur.contiguous(),
                k_tile.contiguous(),
                v_tile.contiguous(),
                **fi_kw,
            )
            return (o_nhd if out_dtype is None else o_nhd.to(out_dtype)), lse.to(torch.float32)
        except (TypeError, RuntimeError):
            pass

    e, Hq, D = q_cur.shape
    kv_len, H, _ = k_tile.shape
    if Hq % H != 0:
        raise ValueError(f"num_q_heads ({Hq}) must be divisible by num_kv_heads ({H})")
    attn_mask = None
    if causal and e > 1:
        row_idx = torch.arange(e, device=q_cur.device)[:, None] + (kv_len - e)
        col_idx = torch.arange(kv_len, device=q_cur.device)[None, :]
        attn_mask = (col_idx <= row_idx).view(1, 1, e, kv_len)
    out_4d, lse_3d = _exact_sdpa_with_mods(
        q_cur.transpose(0, 1).unsqueeze(0),
        k_tile.transpose(0, 1).unsqueeze(0),
        v_tile.transpose(0, 1).unsqueeze(0),
        sm_scale,
        attn_mask=attn_mask,
        logit_cap=logit_cap,
        sinks=None,
        rel_bias_4d=rel_bias_4d,
        return_lse=True,
        lse_base=lse_base,
        out_dtype=out_dtype,
    )
    out = out_4d.squeeze(0).transpose(0, 1).contiguous()
    lse = lse_3d.squeeze(0).transpose(0, 1).contiguous()
    return out, lse


class OasisKVAttnBackend(_AttentionBackendBase):
    """Attention backend over `OasisMHATokenToKVPool` (capped shared pages + head-wise indirection)."""

    supports_draft_extend_metadata_staging: bool = False
    supports_ragged_verify_graph: bool = False
    supports_full_cuda_graph_chunked_prefix: bool = False

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        return False

    def __init__(self, model_runner: Any) -> None:
        raw_pool = model_runner.token_to_kv_pool
        self._swa_kv_pool: Any = None
        self._swa_layer_id_map: dict[int, int] = {}
        if hasattr(raw_pool, "full_kv_pool") and getattr(raw_pool.full_kv_pool, "is_oasiskv", False):
            self.pool: OasisMHATokenToKVPool = raw_pool.full_kv_pool
            if hasattr(raw_pool, "layers_mapping"):
                self._layer_id_map: dict[int, int] | None = {
                    int(gid): int(idx)
                    for gid, (idx, is_swa) in raw_pool.layers_mapping.items()
                    if not is_swa
                }
                self._swa_layer_id_map = {
                    int(gid): int(idx)
                    for gid, (idx, is_swa) in raw_pool.layers_mapping.items()
                    if is_swa
                }
                self._swa_kv_pool = getattr(raw_pool, "swa_kv_pool", None)
            else:
                self._layer_id_map = dict(raw_pool.full_attention_layer_id_mapping)
        else:
            self.pool = raw_pool
            self._layer_id_map = None
        # Optional graph_layer_id -> dense OasisKV layer index map (used when Shared-KV tail layers
        # have layer.layer_id == owner_id and layer.graph_layer_id == dependent_id, e.g. Gemma 4 E2B/E4B).
        _graph_lids = getattr(self.pool, "model_graph_layer_ids", None)
        self._graph_layer_id_map: dict[int, int] | None = (
            {int(gid): int(idx) for idx, gid in enumerate(_graph_lids)}
            if _graph_lids is not None
            else None
        )
        self._shared_extend_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # SGLang AttentionBackend / HybridLinearAttnBackend surface attributes
        self.token_to_kv_pool = raw_pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.runner_ids = getattr(model_runner, "runner_ids", None)
        self.needs_cpu_seq_lens = True
        self.use_captured_forward_metadata_for_breakable_cuda_graph = False
        self.data_type = self.pool.dtype
        self.kv_cache_dtype = self.pool.dtype
        self.coordinator: OasisKVCoordinator = model_runner.oasiskv_coordinator
        self.req_to_token: torch.Tensor = model_runner.req_to_token_pool.req_to_token
        self.device = self.pool.device
        self.cfg = self.pool.cfg
        self.forward_metadata = None
        W, B = self.cfg.resident_blocks, self.cfg.block_size
        n = self.coordinator.max_bs
        # Graph-stable metadata buffers, filled in place by `init_forward_metadata_in_graph`.
        self._page_ids = torch.zeros((n, W), dtype=torch.int64, device=self.device)
        self._slot_valid = torch.zeros((n, W), dtype=torch.bool, device=self.device)
        self._last_len = torch.zeros((n,), dtype=torch.int64, device=self.device)
        self._mask = torch.zeros((n, W * B), dtype=torch.bool, device=self.device)

        # FlashInfer zero-copy HND paged decode fast path (CUDA + supported head_dim/dtype).
        disable_fi = os.environ.get("OASISKV_SGLANG_DISABLE_FLASHINFER", "0") == "1"
        self._use_flashinfer = (
            not disable_fi
            and _flashinfer_supports_head_dim(self.pool.head_dim, self.pool.dtype, self.device)
        )
        self._fi_workspace: torch.Tensor | None = None
        self._fi_use_tensor_cores = (self.cfg.num_q_heads // max(1, self.pool.head_num)) >= 4
        model_cfg = getattr(model_runner, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None)
        hf_text_cfg = getattr(model_cfg, "hf_text_config", None) or getattr(hf_cfg, "text_config", None) or hf_cfg
        model_type = str(getattr(hf_text_cfg, "model_type", None) or getattr(hf_cfg, "model_type", None) or "")
        qpas = getattr(hf_text_cfg, "query_pre_attn_scalar", None)
        if qpas is None:
            qpas = getattr(hf_cfg, "query_pre_attn_scalar", None)
        if model_type in ("gemma4", "gemma4_text"):
            self._fi_sm_scale = 1.0
        elif qpas is not None:
            self._fi_sm_scale = float(qpas) ** -0.5
        else:
            self._fi_sm_scale = float(self.pool.head_dim) ** -0.5
        self._fi_logit_cap = float(
            getattr(hf_text_cfg, "attn_logit_softcapping", None)
            or getattr(hf_cfg, "attn_logit_softcapping", None)
            or 0.0
        )
        self._last_fi_decode_plan_args: tuple[list[int], int, bool] | None = None
        self._last_fi_verify_plan_args: tuple[list[int], int, int, bool] | None = None
        self._fi_eager_wrapper: Any = None
        self._fi_graph_wrappers: dict[int, Any] = {}
        self._active_fi_wrapper: Any = None
        self._fi_ring_idx = 0
        self._fi_indptr_ring: list[torch.Tensor] = []
        self._fi_indices_ring: list[torch.Tensor] = []
        self._fi_last_len_ring: list[torch.Tensor] = []

        # FlashInfer zero-copy HND paged verify fast path (resident prefill + online-softmax draft merge).
        self._use_flashinfer_verify = self._use_flashinfer and _FlashInferPrefillWrapper is not None
        self._fi_verify_eager_wrapper: Any = None
        self._fi_verify_graph_wrappers: dict[tuple[int, int], Any] = {}
        self._active_fi_verify_wrapper: Any = None
        self._active_fi_verify_T: int = 0
        self._fi_verify_ring_idx = 0
        self._fi_verify_qo_indptr_ring: list[torch.Tensor] = []
        self._fi_verify_indptr_ring: list[torch.Tensor] = []
        self._fi_verify_indices_ring: list[torch.Tensor] = []
        self._fi_verify_last_len_ring: list[torch.Tensor] = []
        self._verify_causal_masks: dict[int, torch.Tensor] = {}

        if self._use_flashinfer:
            self._fi_workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
            self._fi_eager_wrapper = _FlashInferDecodeWrapper(
                self._fi_workspace,
                kv_layout="HND",
                use_cuda_graph=False,
                use_tensor_cores=self._fi_use_tensor_cores,
            )
            # 4-slot ring of pinned CPU buffers avoids per-step pageable allocations & H2D overwrite races.
            for _ in range(4):
                self._fi_indptr_ring.append(torch.empty((n + 1,), dtype=torch.int32, pin_memory=True))
                self._fi_indices_ring.append(torch.empty((n * W,), dtype=torch.int32, pin_memory=True))
                self._fi_last_len_ring.append(torch.empty((n,), dtype=torch.int32, pin_memory=True))
            if self._use_flashinfer_verify:
                self._fi_verify_eager_wrapper = _FlashInferPrefillWrapper(
                    self._fi_workspace,
                    kv_layout="HND",
                    use_cuda_graph=False,
                )
                for _ in range(4):
                    self._fi_verify_qo_indptr_ring.append(torch.empty((n + 1,), dtype=torch.int32, pin_memory=True))
                    self._fi_verify_indptr_ring.append(torch.empty((n + 1,), dtype=torch.int32, pin_memory=True))
                    self._fi_verify_indices_ring.append(torch.empty((n * W,), dtype=torch.int32, pin_memory=True))
                    self._fi_verify_last_len_ring.append(torch.empty((n,), dtype=torch.int32, pin_memory=True))

        # Architecture 2A: O(1) shared 2-slot ping-pong GPU tile buffers + dedicated H2D stream.
        self._prefill_tile_tokens: int = 0
        self._stream_tile_k: torch.Tensor | None = None
        self._stream_tile_v: torch.Tensor | None = None
        self._h2d_stream: Any = None
        self._tile_ready: list[Any] = []
        self._tile_done: list[Any] = []
        self._tile_done_recorded: list[bool] = [False, False]
        if self.cfg.streaming_prefill:
            t_eff = min(int(self.cfg.prefill_tile_tokens), int(self.cfg.max_seq_len))
            self._prefill_tile_tokens = max(1, t_eff)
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
            if self.device.type == "cuda":
                self._h2d_stream = torch.cuda.Stream(device=self.device)
                self._tile_ready = [torch.cuda.Event(), torch.cuda.Event()]
                self._tile_done = [torch.cuda.Event(), torch.cuda.Event()]

        # Optional SphereIndex block-sparse prefill (off by default; opt in via
        # `--oasiskv-config '{"sparse_prefill": true, ...}'` or
        # `model_runner.oasiskv_sparse_prefill_cfg = SparsePrefillConfig(enabled=True, ...)`).
        # `model_runner.oasiskv_use_dp4a_scoring` (bool) overrides `use_dp4a` for prefill block scoring.
        sp_cfg: Optional[SparsePrefillConfig] = getattr(model_runner, "oasiskv_sparse_prefill_cfg", None)
        if sp_cfg is None:
            sp_cfg = getattr(self.pool, "sparse_prefill_cfg", None)
        dp4a_override = getattr(model_runner, "oasiskv_use_dp4a_scoring", None)
        self.use_dp4a_scoring: Optional[bool] = None if dp4a_override is None else bool(dp4a_override)
        if sp_cfg is not None and sp_cfg.enabled:
            if not self.cfg.streaming_prefill:
                raise ValueError("sparse prefill requires streaming_prefill=True (Architecture 2A)")
            if self.cfg.index_quant != "sphere_int4" or getattr(self.pool, "sphere_packed", None) is None:
                raise ValueError("sparse prefill requires index_quant='sphere_int4' (SphereIndex block scoring)")
            if self.use_dp4a_scoring is not None:
                sp_cfg = replace(sp_cfg, use_dp4a=self.use_dp4a_scoring)
        self.sparse_prefill_cfg: Optional[SparsePrefillConfig] = sp_cfg
        self.sparse_prefill_stats: dict[str, int] = {
            "sparse_calls": 0,
            "dense_calls": 0,
            "prior_tokens_total": 0,
            "prior_tokens_fetched": 0,
        }

    def _plan_flashinfer_decode(
        self,
        rows: list[int],
        padded_bs: int,
        in_capture: bool,
    ) -> None:
        """Plan FlashInfer HND paged decode outside CUDA graph capture (zero GPU sync)."""
        if not self._use_flashinfer:
            self._active_fi_wrapper = None
            return
        pool, cfg = self.pool, self.cfg
        W, B, H, Hq, D = cfg.resident_blocks, pool.page_size, pool.head_num, cfg.num_q_heads, pool.head_dim
        real_bs = len(rows)

        slot_idx = self._fi_ring_idx
        self._fi_ring_idx = (slot_idx + 1) & 3
        indptr_buf = self._fi_indptr_ring[slot_idx]
        indices_buf = self._fi_indices_ring[slot_idx]
        last_buf = self._fi_last_len_ring[slot_idx]

        indptr_buf[0] = 0
        off = 0
        for i in range(padded_bs):
            if not in_capture and i < real_bs:
                r = int(rows[i])
                pages_t = pool.occupied_pages_i32_cpu(r)
                lp = int(pages_t.numel())
                if lp > 0:
                    s = pool.seq_lens[r]
                    rem = s % B
                    indices_buf[off : off + lp].copy_(pages_t)
                    last_buf[i] = B if rem == 0 else rem
                    off += lp
                else:
                    indices_buf[off] = 0
                    last_buf[i] = 1
                    off += 1
            elif in_capture:
                # Capture with W sink pages per row so FlashInfer plans for full working-set capacity.
                indices_buf[off : off + W].zero_()
                last_buf[i] = 1
                off += W
            else:
                indices_buf[off] = 0
                last_buf[i] = 1
                off += 1
            indptr_buf[i + 1] = off

        if in_capture:
            wrapper = self._fi_graph_wrappers.get(padded_bs)
            if wrapper is None:
                wrapper = _FlashInferDecodeWrapper(
                    self._fi_workspace,
                    kv_layout="HND",
                    use_cuda_graph=True,
                    use_tensor_cores=self._fi_use_tensor_cores,
                    paged_kv_indptr_buffer=torch.empty((padded_bs + 1,), dtype=torch.int32, device=self.device),
                    paged_kv_indices_buffer=torch.empty((padded_bs * W,), dtype=torch.int32, device=self.device),
                    paged_kv_last_page_len_buffer=torch.empty((padded_bs,), dtype=torch.int32, device=self.device),
                )
                self._fi_graph_wrappers[padded_bs] = wrapper
        elif padded_bs in self._fi_graph_wrappers:
            wrapper = self._fi_graph_wrappers[padded_bs]
        else:
            wrapper = self._fi_eager_wrapper

        plan_kw: dict[str, Any] = dict(
            num_qo_heads=Hq,
            num_kv_heads=H,
            head_dim=D,
            page_size=B,
            pos_encoding_mode="NONE",
            sm_scale=self._fi_sm_scale,
            q_data_type=pool.dtype,
            kv_data_type=pool.dtype,
        )
        if self._fi_logit_cap > 0.0:
            plan_kw["logits_soft_cap"] = float(self._fi_logit_cap)
        try:
            wrapper.plan(
                indptr_buf[: padded_bs + 1],
                indices_buf[:off],
                last_buf[:padded_bs],
                **plan_kw,
            )
            self._active_fi_wrapper = wrapper
            self._last_fi_decode_plan_args = (list(rows), padded_bs, in_capture)
        except (TypeError, RuntimeError):
            self._active_fi_wrapper = None
            self._last_fi_decode_plan_args = None

    def _plan_flashinfer_verify(
        self,
        rows: list[int],
        padded_bs: int,
        num_draft_tokens: int | None,
        in_capture: bool,
    ) -> None:
        """Plan FlashInfer HND paged prefill (`causal=False`) for TARGET_VERIFY outside CUDA graph capture."""
        if (
            not self._use_flashinfer_verify
            or padded_bs <= 0
            or num_draft_tokens is None
            or int(num_draft_tokens) <= 0
        ):
            self._active_fi_verify_wrapper = None
            self._active_fi_verify_T = 0
            return
        pool, cfg = self.pool, self.cfg
        W, B, H, Hq, D = cfg.resident_blocks, pool.page_size, pool.head_num, cfg.num_q_heads, pool.head_dim
        T = int(num_draft_tokens)
        real_bs = len(rows)

        slot_idx = self._fi_verify_ring_idx
        self._fi_verify_ring_idx = (slot_idx + 1) & 3
        qo_indptr_buf = self._fi_verify_qo_indptr_ring[slot_idx]
        indptr_buf = self._fi_verify_indptr_ring[slot_idx]
        indices_buf = self._fi_verify_indices_ring[slot_idx]
        last_buf = self._fi_verify_last_len_ring[slot_idx]

        qo_indptr_buf[0] = 0
        indptr_buf[0] = 0
        off = 0
        for i in range(padded_bs):
            qo_indptr_buf[i + 1] = (i + 1) * T
            if not in_capture and i < real_bs:
                r = int(rows[i])
                pages_t = pool.occupied_pages_i32_cpu(r)
                lp = int(pages_t.numel())
                if lp > 0:
                    s = pool.seq_lens[r]
                    rem = s % B
                    indices_buf[off : off + lp].copy_(pages_t)
                    last_buf[i] = B if rem == 0 else rem
                    off += lp
                else:
                    # Empty resident prefix: pass 1 sink page (zeros) and mask out via lse_res = -inf.
                    indices_buf[off] = 0
                    last_buf[i] = 1
                    off += 1
            elif in_capture:
                # Capture with full W sink pages * B tokens so FlashInfer plans full working-set capacity.
                indices_buf[off : off + W].zero_()
                last_buf[i] = B
                off += W
            else:
                indices_buf[off] = 0
                last_buf[i] = 1
                off += 1
            indptr_buf[i + 1] = off

        key = (padded_bs, T)
        if in_capture:
            wrapper = self._fi_verify_graph_wrappers.get(key)
            if wrapper is None:
                wrapper = _FlashInferPrefillWrapper(
                    self._fi_workspace,
                    kv_layout="HND",
                    use_cuda_graph=True,
                    qo_indptr_buf=torch.empty((padded_bs + 1,), dtype=torch.int32, device=self.device),
                    paged_kv_indptr_buf=torch.empty((padded_bs + 1,), dtype=torch.int32, device=self.device),
                    paged_kv_indices_buf=torch.empty((padded_bs * W,), dtype=torch.int32, device=self.device),
                    paged_kv_last_page_len_buf=torch.empty((padded_bs,), dtype=torch.int32, device=self.device),
                )
                self._fi_verify_graph_wrappers[key] = wrapper
        elif key in self._fi_verify_graph_wrappers:
            wrapper = self._fi_verify_graph_wrappers[key]
        else:
            wrapper = self._fi_verify_eager_wrapper

        plan_kw: dict[str, Any] = dict(
            causal=False,
            pos_encoding_mode="NONE",
            sm_scale=self._fi_sm_scale,
            q_data_type=pool.dtype,
            kv_data_type=pool.dtype,
        )
        if self._fi_logit_cap > 0.0:
            plan_kw["logits_soft_cap"] = float(self._fi_logit_cap)
        try:
            wrapper.plan(
                qo_indptr_buf[: padded_bs + 1],
                indptr_buf[: padded_bs + 1],
                indices_buf[:off],
                last_buf[:padded_bs],
                Hq,
                H,
                D,
                B,
                **plan_kw,
            )
        except (TypeError, RuntimeError):
            self._active_fi_verify_wrapper = None
            self._active_fi_verify_T = 0
            self._last_fi_verify_plan_args = None
            return
        if T > 1 and T not in self._verify_causal_masks:
            self._verify_causal_masks[T] = torch.triu(
                torch.ones((T, T), dtype=torch.bool, device=self.device), diagonal=1
            )
        self._active_fi_verify_wrapper = wrapper
        self._active_fi_verify_T = T
        self._last_fi_verify_plan_args = (list(rows), padded_bs, T, in_capture)

    # ------------------------------------------------------------------ metadata
    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if max_bs > self.coordinator.max_bs:
            raise ValueError(f"cuda graph max_bs {max_bs} > coordinator max_bs {self.coordinator.max_bs}")

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def init_forward_metadata(self, forward_batch: Any) -> None:
        self.init_forward_metadata_out_graph(forward_batch)
        self.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata_out_graph(self, forward_batch: Any, in_capture: bool = False) -> None:
        """Host work: tail rotation + static input buffers. Never captured."""
        self._shared_extend_kv.clear()
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return
        bs = forward_batch.batch_size
        real_bs_attr = getattr(forward_batch, "real_batch_size", None)
        if real_bs_attr is not None:
            real_bs = int(real_bs_attr)
        else:
            real_bs = bs - int(getattr(forward_batch, "num_padding", 0) or 0)
        real_bs = max(0, min(bs, real_bs))
        # Host copy avoids a device sync; the replay view carries it after the wiring patch.
        rows_src = getattr(forward_batch, "req_pool_indices_cpu", None)
        rows_src = forward_batch.req_pool_indices if rows_src is None else rows_src
        rows = rows_src[:real_bs].tolist() if real_bs > 0 else []
        if mode.is_decode():
            self._active_fi_verify_wrapper = None
            self._active_fi_verify_T = 0
            lens = forward_batch.seq_lens_cpu[:real_bs].tolist() if real_bs > 0 else []
            self.coordinator.prepare_decode(rows, lens, padded_bs=bs, in_capture=in_capture)
            self._plan_flashinfer_decode(rows, padded_bs=bs, in_capture=in_capture)
        else:
            self._active_fi_wrapper = None
            lens_src = getattr(forward_batch, "seq_lens_cpu", None)
            lens = (lens_src[:real_bs].tolist() if real_bs > 0 else []) if lens_src is not None else None
            spec_info = getattr(forward_batch, "spec_info", None)
            num_draft = getattr(spec_info, "draft_token_num", None) if spec_info is not None else None
            if num_draft is None and spec_info is not None:
                ntpr = getattr(spec_info, "num_tokens_per_req", None)
                if ntpr is not None and int(ntpr) > 0:
                    num_draft = int(ntpr)
            if num_draft is None and bs > 0:
                in_ids = getattr(forward_batch, "input_ids", None)
                if in_ids is not None and in_ids.numel() > 0 and in_ids.numel() % bs == 0:
                    num_draft = int(in_ids.numel() // bs)
            self.coordinator.prepare_verify(
                rows,
                padded_bs=bs,
                in_capture=in_capture,
                seq_lens=lens,
                num_draft_tokens=num_draft,
            )
            self._plan_flashinfer_verify(
                rows,
                padded_bs=bs,
                num_draft_tokens=num_draft,
                in_capture=in_capture,
            )

    def init_forward_metadata_in_graph(self, forward_batch: Any) -> None:
        """Graph-recordable: shared page list + key mask from on-device tables."""
        if not (forward_batch.forward_mode.is_decode() or forward_batch.forward_mode.is_target_verify()):
            self.forward_metadata = None
            return
        if forward_batch.forward_mode.is_decode() and self._active_fi_wrapper is not None:
            # FlashInfer already planned paged_kv_indptr/indices/last_page_len out-of-graph.
            self.forward_metadata = None
            return
        if forward_batch.forward_mode.is_target_verify() and self._active_fi_verify_wrapper is not None:
            # FlashInfer verify already planned qo_indptr/paged_kv_* out-of-graph.
            self.forward_metadata = None
            return
        coord = self.coordinator
        bs = coord.bs
        kv_lens = torch.where(coord.active, coord.positions + 1, torch.zeros_like(coord.positions))
        page_ids, slot_valid, last_len = self.pool.page_table_for(coord.rows, kv_lens)
        slot_valid = slot_valid & coord.active.unsqueeze(1)
        self._page_ids[:bs].copy_(page_ids)
        self._slot_valid[:bs].copy_(slot_valid)
        self._last_len[:bs].copy_(last_len)
        self._mask[:bs].copy_(self.pool.token_mask(slot_valid, last_len))
        self.forward_metadata = OasisDecodeMetadata(
            self._page_ids[:bs], self._slot_valid[:bs], self._last_len[:bs], self._mask[:bs]
        )

    # Legacy (pre-out_graph/in_graph) SGLang hooks.
    def init_forward_metadata_capture_cuda_graph(
        self, bs, num_tokens, req_pool_indices, seq_lens, encoder_lens, forward_mode, spec_info
    ) -> None:
        rows_cpu = req_pool_indices.cpu()
        if (
            spec_info is None
            and forward_mode.is_target_verify()
            and bs > 0
            and num_tokens
            and num_tokens % bs == 0
        ):
            spec_info = SimpleNamespace(draft_token_num=num_tokens // bs)
        fb = SimpleNamespace(
            forward_mode=forward_mode, batch_size=bs, req_pool_indices=rows_cpu,
            req_pool_indices_cpu=rows_cpu, seq_lens_cpu=seq_lens.cpu(),
            real_batch_size=bs, spec_info=spec_info,
        )
        self.init_forward_metadata_out_graph(fb, in_capture=True)
        self.init_forward_metadata_in_graph(fb)

    def init_forward_metadata_replay_cuda_graph(
        self, bs, req_pool_indices, seq_lens, seq_lens_sum, encoder_lens, forward_mode, spec_info,
        seq_lens_cpu=None, real_batch_size=None,
    ) -> None:
        rows_cpu = req_pool_indices.cpu()
        real_bs = bs if real_batch_size is None else int(real_batch_size)
        fb = SimpleNamespace(
            forward_mode=forward_mode, batch_size=bs, req_pool_indices=rows_cpu,
            req_pool_indices_cpu=rows_cpu,
            seq_lens_cpu=(seq_lens_cpu if seq_lens_cpu is not None else seq_lens.cpu()),
            real_batch_size=real_bs, spec_info=spec_info,
        )
        self.init_forward_metadata_out_graph(fb)
        self.init_forward_metadata_in_graph(fb)

    def on_after_cuda_graph_warmup(self) -> None:
        self.coordinator.restore_after_warmup()

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: Any, cuda_graph_bs: Optional[int]
    ) -> None:
        """Linear speculation (topk=1) uses a fixed causal tril draft mask; no post-draft buffer fixup needed."""
        return None

    # ------------------------------------------------------------------ attention
    def _is_swa_layer(self, layer: Any) -> bool:
        lid = getattr(layer, "layer_id", None)
        if lid is not None and int(lid) in self._swa_layer_id_map:
            return True
        if self._swa_kv_pool is not None:
            sw = getattr(layer, "sliding_window_size", -1)
            if sw is not None and int(sw) >= 0:
                return True
        return False

    def _swa_layer_id(self, layer: Any) -> int:
        lid = int(layer.layer_id)
        if lid in self._swa_layer_id_map:
            return self._swa_layer_id_map[lid]
        return lid - int(getattr(self._swa_kv_pool, "start_layer", 0))

    def _local_layer_id(self, layer: Any) -> int:
        if self._graph_layer_id_map is not None:
            glid = getattr(layer, "graph_layer_id", None)
            if glid is not None and int(glid) in self._graph_layer_id_map:
                return self._graph_layer_id_map[int(glid)]
        if self._layer_id_map is not None:
            return self._layer_id_map[layer.layer_id]
        return layer.layer_id - self.pool.start_layer

    def _translate_to_swa_loc(self, loc_info: Any) -> torch.Tensor:
        wlocs = getattr(loc_info, "window_locs", None)
        if isinstance(wlocs, dict) and "swa" in wlocs:
            return wlocs["swa"].to(torch.int64)
        full_loc = getattr(loc_info, "loc", loc_info).to(torch.int64)
        if hasattr(self.token_to_kv_pool, "translate_loc_from_full_to_swa"):
            return self.token_to_kv_pool.translate_loc_from_full_to_swa(full_loc).to(torch.int64)
        return full_loc

    def _swa_write_kv(self, swa_l: int, loc_info: Any, k: torch.Tensor, v: torch.Tensor) -> None:
        swa_loc = self._translate_to_swa_loc(loc_info)
        self._swa_kv_pool.set_kv_buffer(None, swa_loc, k, v, layer_id_override=swa_l)

    def _swa_read_kv(self, swa_l: int, swa_locs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k_buf, v_buf = self._swa_kv_pool.get_kv_buffer(swa_l)
        idx = swa_locs.to(device=k_buf.device, dtype=torch.int64)
        if k_buf.ndim == 3:
            return k_buf[idx], v_buf[idx]
        if k_buf.ndim == 4:
            page_sz = k_buf.shape[2]
            pg = idx // page_sz
            off = idx % page_sz
            return k_buf[pg, :, off, :], v_buf[pg, :, off, :]
        raise ValueError(f"Unsupported SWA KV buffer ndim={k_buf.ndim}")

    def _forward_swa_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Graph-safe, zero-sync sliding-window decode delegated to `SWAKVPool.swa_kv_pool`."""
        assert self._swa_kv_pool is not None, "SWA layer reached OasisKVAttnBackend without swa_kv_pool"
        swa_l = self._swa_layer_id(layer)
        bs = int(getattr(forward_batch, "batch_size", q.shape[0]))
        k_buf_shape = self._swa_kv_pool.get_key_buffer(swa_l).shape
        v_buf_shape = self._swa_kv_pool.get_value_buffer(swa_l).shape
        H_swa = int(getattr(layer, "tp_k_head_num", k_buf_shape[1]))
        D_k = int(getattr(layer, "head_dim", k_buf_shape[-1]))
        D_v = int(getattr(layer, "v_head_dim", v_buf_shape[-1]))
        Hq = int(getattr(layer, "tp_q_head_num", q.numel() // max(1, bs * D_k)))
        if bs == 0:
            return q.new_empty((0, Hq * D_v))

        dev = q.device
        max_ctx = int(self.req_to_token.shape[1])
        window_left = int(getattr(layer, "sliding_window_size", -1))
        if window_left < 0:
            raise ValueError(f"SWA decode requires sliding_window_size >= 0, got {window_left}")
        W_win = window_left + 1

        # Static-shape device tensors only (zero `.tolist()` / `.item()` -> CUDA-graph capturable & replay-safe).
        req_rows = forward_batch.req_pool_indices[:bs].to(device=dev, dtype=torch.int64)
        seq_lens = forward_batch.seq_lens[:bs].to(device=dev, dtype=torch.int64)
        row_active = seq_lens > 0
        # Coordinator's device `active` buffer is updated out-of-graph on every replay so padded
        # graph rows (which SGLang sets to seq_len=1) are cleanly masked off during replay too.
        if self.coordinator is not None and getattr(self.coordinator, "bs", 0) == bs:
            row_active = row_active & self.coordinator.active.to(device=dev, dtype=torch.bool)
        capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        real_bs_attr = getattr(forward_batch, "real_batch_size", None)
        if not capturing and real_bs_attr is not None:
            real_bs = max(0, min(bs, int(real_bs_attr)))
            if real_bs < bs:
                row_active = row_active & (torch.arange(bs, device=dev, dtype=torch.int64) < real_bs)

        safe_rows = torch.where(row_active, req_rows, torch.zeros_like(req_rows))
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if save_kv_cache and k is not None and v is not None:
            if out_cache_loc is not None:
                self._swa_write_kv(swa_l, out_cache_loc, k.reshape(-1, H_swa, D_k), v.reshape(-1, H_swa, D_v))
            else:
                write_pos = (seq_lens - 1).clamp(0, max_ctx - 1)
                full_locs_w = torch.where(
                    row_active,
                    self.req_to_token[safe_rows, write_pos].to(device=dev, dtype=torch.int64),
                    torch.zeros_like(write_pos),
                )
                self._swa_write_kv(swa_l, full_locs_w, k.reshape(bs, H_swa, D_k), v.reshape(bs, H_swa, D_v))

        q_pos = seq_lens - 1  # (bs,)
        win_offsets = torch.arange(W_win - 1, -1, -1, dtype=torch.int64, device=dev)
        k_pos = q_pos.unsqueeze(1) - win_offsets.unsqueeze(0)  # (bs, W_win)
        valid = row_active.unsqueeze(1) & (k_pos >= 0) & (k_pos < max_ctx)
        safe_k_pos = k_pos.clamp(0, max_ctx - 1)
        full_locs = torch.where(
            valid,
            self.req_to_token[safe_rows.unsqueeze(1), safe_k_pos].to(device=dev, dtype=torch.int64),
            torch.zeros_like(safe_k_pos),
        )
        swa_locs = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_locs).clamp(min=0)
        ks_flat, vs_flat = self._swa_read_kv(swa_l, swa_locs.reshape(-1))
        ki = ks_flat.view(bs, W_win, H_swa, D_k).transpose(1, 2)  # (bs, H_swa, W_win, D_k)
        vi = vs_flat.view(bs, W_win, H_swa, D_v).transpose(1, 2)  # (bs, H_swa, W_win, D_v)
        # Zero invalid gathered K/V slots before attention so any NaN in dummy slot 0 cannot taint live rows.
        valid_kv = valid.view(bs, 1, W_win, 1)
        ki = torch.where(valid_kv, ki, torch.zeros_like(ki))
        vi = torch.where(valid_kv, vi, torch.zeros_like(vi))
        q4 = q.reshape(bs, Hq, 1, D_k)

        logit_cap = _layer_logit_cap(layer)
        sinks = _slice_sinks_for_range(_layer_sinks(layer, kwargs), 0, bs)
        rel_logits = _extract_rel_logits(kwargs)
        rel_4d = None
        if rel_logits is not None:
            rel_4d = _rel_bias_for_decode_positions(
                rel_logits[:bs], q_pos, k_pos.unsqueeze(1), k_valid=valid.unsqueeze(1)
            )

        if logit_cap == 0.0 and sinks is None and rel_4d is None and D_k == D_v:
            # Ensure inactive padding rows have >=1 True mask bit so SDPA never emits NaN, then zero them.
            last_col = torch.arange(W_win, device=dev, dtype=torch.int64).unsqueeze(0) == (W_win - 1)
            safe_mask = valid | (~row_active.unsqueeze(1) & last_col)
            o = F.scaled_dot_product_attention(
                q4.to(ki.dtype),
                ki,
                vi,
                attn_mask=safe_mask.view(bs, 1, 1, W_win),
                is_causal=False,
                scale=float(layer.scaling),
                enable_gqa=(Hq != H_swa),
            )
        else:
            o = _exact_sdpa_with_mods(
                q4,
                ki,
                vi,
                float(layer.scaling),
                attn_mask=valid.view(bs, 1, 1, W_win),
                logit_cap=logit_cap,
                sinks=sinks,
                rel_bias_4d=rel_4d,
                out_dtype=q.dtype,
            )
        out_2d = o.squeeze(2).reshape(bs, Hq * D_v).to(q.dtype)
        return torch.where(row_active.view(bs, 1), out_2d, torch.zeros_like(out_2d))

    def _forward_swa_target_verify(
        self,
        q: torch.Tensor,
        k3: torch.Tensor | None,
        v3: torch.Tensor | None,
        layer: Any,
        forward_batch: Any,
        *,
        swa_l: int,
        Hq: int,
        H_swa: int,
        D_k: int,
        D_v: int,
        kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Graph-safe, zero-sync sliding-window target verify over fixed window `(W_pre + T)`."""
        dev = q.device
        total_toks = q.shape[0]
        bs = int(forward_batch.req_pool_indices.shape[0])
        if bs == 0 or total_toks == 0:
            return q.new_empty((0, Hq * D_v))
        T = total_toks // bs
        assert bs * T == total_toks, f"SWA target verify tokens ({total_toks}) not divisible by bs ({bs})"
        max_ctx = int(self.req_to_token.shape[1])
        window_left = int(getattr(layer, "sliding_window_size", -1))
        if window_left < 0:
            raise ValueError(f"SWA target verify requires sliding_window_size >= 0, got {window_left}")
        W_pre = window_left

        req_rows = forward_batch.req_pool_indices[:bs].to(device=dev, dtype=torch.int64)
        prefix_lens = forward_batch.seq_lens[:bs].to(device=dev, dtype=torch.int64)
        row_active = prefix_lens >= 0
        if self.coordinator is not None and getattr(self.coordinator, "bs", 0) == bs:
            row_active = row_active & self.coordinator.active.to(device=dev, dtype=torch.bool)
        capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        real_bs_attr = getattr(forward_batch, "real_batch_size", None)
        if not capturing and real_bs_attr is not None:
            real_bs = max(0, min(bs, int(real_bs_attr)))
            if real_bs < bs:
                row_active = row_active & (torch.arange(bs, device=dev, dtype=torch.int64) < real_bs)
        safe_rows = torch.where(row_active, req_rows, torch.zeros_like(req_rows))

        q_pos = prefix_lens.unsqueeze(1) + torch.arange(T, dtype=torch.int64, device=dev).unsqueeze(0)  # (bs, T)
        if k3 is not None and v3 is not None:
            kc = k3.view(bs, T, H_swa, D_k).to(self._swa_kv_pool.dtype)
            vc = v3.view(bs, T, H_swa, D_v).to(self._swa_kv_pool.dtype)
        else:
            safe_q_pos = q_pos.clamp(0, max_ctx - 1)
            full_cur = self.req_to_token[safe_rows.unsqueeze(1), safe_q_pos].to(device=dev, dtype=torch.int64)
            swa_cur = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_cur).clamp(min=0)
            kc_f, vc_f = self._swa_read_kv(swa_l, swa_cur.reshape(-1))
            kc = kc_f.view(bs, T, H_swa, D_k)
            vc = vc_f.view(bs, T, H_swa, D_v)
        kc = torch.where(row_active.view(bs, 1, 1, 1), kc, torch.zeros_like(kc))
        vc = torch.where(row_active.view(bs, 1, 1, 1), vc, torch.zeros_like(vc))

        if W_pre > 0:
            pre_offsets = torch.arange(W_pre, 0, -1, dtype=torch.int64, device=dev)
            pre_pos = prefix_lens.unsqueeze(1) - pre_offsets.unsqueeze(0)  # (bs, W_pre)
            pre_valid = row_active.unsqueeze(1) & (pre_pos >= 0) & (pre_pos < max_ctx)
            safe_pre_pos = pre_pos.clamp(0, max_ctx - 1)
            full_pre = torch.where(
                pre_valid,
                self.req_to_token[safe_rows.unsqueeze(1), safe_pre_pos].to(device=dev, dtype=torch.int64),
                torch.zeros_like(safe_pre_pos),
            )
            swa_pre = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_pre).clamp(min=0)
            kp_f, vp_f = self._swa_read_kv(swa_l, swa_pre.reshape(-1))
            kp = kp_f.view(bs, W_pre, H_swa, D_k)
            vp = vp_f.view(bs, W_pre, H_swa, D_v)
            # Zero invalid gathered prefix K/V slots so dummy slot 0 NaNs cannot taint live rows.
            kp = torch.where(pre_valid.view(bs, W_pre, 1, 1), kp, torch.zeros_like(kp))
            vp = torch.where(pre_valid.view(bs, W_pre, 1, 1), vp, torch.zeros_like(vp))
            ks = torch.cat([kp, kc], dim=1)  # (bs, W_pre + T, H_swa, D_k)
            vs = torch.cat([vp, vc], dim=1)
            k_pos = torch.cat([pre_pos, q_pos], dim=1)  # (bs, W_pre + T)
            k_valid = torch.cat([pre_valid, row_active.unsqueeze(1).expand(bs, T)], dim=1)
        else:
            ks, vs = kc, vc
            k_pos = q_pos
            k_valid = row_active.unsqueeze(1).expand(bs, T)

        dist = q_pos.unsqueeze(2) - k_pos.unsqueeze(1)  # (bs, T, W_pre + T)
        mask = row_active.view(bs, 1, 1) & k_valid.unsqueeze(1) & (dist >= 0) & (dist <= window_left)
        q4 = q.reshape(bs, T, Hq, D_k).transpose(1, 2)  # (bs, Hq, T, D_k)
        ki = ks.transpose(1, 2)  # (bs, H_swa, W_pre + T, D_k)
        vi = vs.transpose(1, 2)

        logit_cap = _layer_logit_cap(layer)
        sinks = _slice_sinks_for_range(_layer_sinks(layer, kwargs), 0, total_toks)
        rel_logits = _extract_rel_logits(kwargs)
        rel_4d = None
        if rel_logits is not None:
            rel_bt = rel_logits[:total_toks].reshape(bs, T, Hq, -1)
            extent = rel_bt.shape[-1]
            if extent > 0:
                in_range = row_active.view(bs, 1, 1) & k_valid.unsqueeze(1) & (dist >= 0) & (dist < extent)  # (bs, T, Tk)
                idx = dist.clamp(0, extent - 1).unsqueeze(1).expand(bs, Hq, T, dist.shape[-1])
                src = rel_bt.float().transpose(1, 2)  # (bs, Hq, T, E)
                rel_4d = torch.gather(src, dim=-1, index=idx)
                rel_4d = torch.where(in_range.unsqueeze(1), rel_4d, torch.zeros_like(rel_4d))

        if logit_cap == 0.0 and sinks is None and rel_4d is None and D_k == D_v:
            # Ensure inactive padding rows have >=1 True mask bit so SDPA never emits NaN, then zero them.
            tk_tot = dist.shape[-1]
            last_col = torch.arange(tk_tot, device=dev, dtype=torch.int64).view(1, 1, tk_tot) == (tk_tot - 1)
            safe_mask = mask | (~row_active.view(bs, 1, 1) & last_col)
            o = F.scaled_dot_product_attention(
                q4.to(ki.dtype),
                ki,
                vi,
                attn_mask=safe_mask.unsqueeze(1),
                scale=float(layer.scaling),
                enable_gqa=(Hq != H_swa),
            )
        else:
            o = _exact_sdpa_with_mods(
                q4,
                ki,
                vi,
                float(layer.scaling),
                attn_mask=mask.unsqueeze(1),
                logit_cap=logit_cap,
                sinks=sinks,
                rel_bias_4d=rel_4d,
                out_dtype=q.dtype,
            )
        out_bt = o.transpose(1, 2).reshape(bs, T, Hq * D_v).to(q.dtype)
        out_bt = torch.where(row_active.view(bs, 1, 1), out_bt, torch.zeros_like(out_bt))
        return out_bt.reshape(total_toks, Hq * D_v)

    def _forward_swa_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: Any,
        forward_batch: Any,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Exact sliding-window extend/verify delegated to `SWAKVPool.swa_kv_pool` (never touches OasisKV)."""
        assert self._swa_kv_pool is not None, "SWA layer reached OasisKVAttnBackend without swa_kv_pool"
        swa_l = self._swa_layer_id(layer)
        k_buf_shape = self._swa_kv_pool.get_key_buffer(swa_l).shape
        v_buf_shape = self._swa_kv_pool.get_value_buffer(swa_l).shape
        H_swa = int(getattr(layer, "tp_k_head_num", k_buf_shape[1]))
        D_k = int(getattr(layer, "head_dim", k_buf_shape[-1]))
        D_v = int(getattr(layer, "v_head_dim", v_buf_shape[-1]))
        total_toks = q.shape[0]
        Hq = int(getattr(layer, "tp_q_head_num", q.numel() // max(1, total_toks * D_k)))
        if total_toks == 0:
            return q.new_empty((0, Hq * D_v))

        k3 = k.reshape(total_toks, H_swa, D_k) if k is not None else None
        v3 = v.reshape(total_toks, H_swa, D_v) if v is not None else None
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if save_kv_cache and out_cache_loc is not None and k3 is not None and v3 is not None:
            self._swa_write_kv(swa_l, out_cache_loc, k3, v3)

        if bool(forward_batch.forward_mode.is_target_verify()):
            return self._forward_swa_target_verify(
                q, k3, v3, layer, forward_batch,
                swa_l=swa_l, Hq=Hq, H_swa=H_swa, D_k=D_k, D_v=D_v, kwargs=kwargs,
            )

        rows_src = getattr(forward_batch, "req_pool_indices_cpu", None)
        rows_src = forward_batch.req_pool_indices if rows_src is None else rows_src
        rows_list = rows_src.tolist()
        prefix_list = [int(x) for x in forward_batch.extend_prefix_lens_cpu]
        extend_list = [int(x) for x in forward_batch.extend_seq_lens_cpu]

        window_left = int(getattr(layer, "sliding_window_size", -1))
        sm_scale = float(layer.scaling)
        logit_cap = _layer_logit_cap(layer)
        sinks = _slice_sinks_for_range(_layer_sinks(layer, kwargs), 0, total_toks)
        rel_logits = _extract_rel_logits(kwargs)
        q3 = q.reshape(total_toks, Hq, D_k)
        outs: list[torch.Tensor] = []
        start = 0
        # Bounded query tiling prevents quadratic [Hq, e, kv_len] score allocations on fallback prefill.
        swa_q_tile = 256
        for row, p, e in zip(rows_list, prefix_list, extend_list):
            if e <= 0:
                outs.append(q.new_empty((0, Hq * D_v)))
                continue
            row_i = int(row)
            k_start = max(0, p - window_left) if window_left >= 0 else 0
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            if p > k_start:
                full_pre = self.req_to_token[row_i, k_start:p].to(device=q.device, dtype=torch.int64)
                swa_pre = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_pre)
                kp, vp = self._swa_read_kv(swa_l, swa_pre)
                k_parts.append(kp)
                v_parts.append(vp)
            if k3 is not None and v3 is not None:
                k_parts.append(k3[start : start + e].to(self._swa_kv_pool.dtype))
                v_parts.append(v3[start : start + e].to(self._swa_kv_pool.dtype))
            else:
                full_cur = self.req_to_token[row_i, p : p + e].to(device=q.device, dtype=torch.int64)
                swa_cur = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_cur)
                kc, vc = self._swa_read_kv(swa_l, swa_cur)
                k_parts.append(kc)
                v_parts.append(vc)
            ks = torch.cat(k_parts, dim=0) if len(k_parts) > 1 else k_parts[0]
            vs = torch.cat(v_parts, dim=0) if len(v_parts) > 1 else v_parts[0]
            kv_len = ks.shape[0]
            q_req = q3[start : start + e]
            sinks_req = _slice_sinks_for_range(sinks, start, start + e)
            rel_req = rel_logits[start : start + e] if rel_logits is not None else None

            fi_done = False
            if (
                q.is_cuda
                and _flashinfer_single_prefill is not None
                and sinks_req is None
                and rel_req is None
                and D_k == D_v
                and ks.dtype in (torch.float16, torch.bfloat16)
                and _flashinfer_supports_head_dim(D_k, ks.dtype, q.device)
            ):
                fi_kw: dict[str, Any] = dict(
                    causal=True,
                    kv_layout="NHD",
                    sm_scale=sm_scale,
                )
                if window_left >= 0:
                    fi_kw["window_left"] = window_left
                if logit_cap > 0.0:
                    fi_kw["logits_soft_cap"] = logit_cap
                try:
                    o_nhd = _flashinfer_single_prefill(
                        q_req.to(ks.dtype).contiguous(),
                        ks.contiguous(),
                        vs.contiguous(),
                        **fi_kw,
                    )
                    outs.append(o_nhd.reshape(e, Hq * D_v).to(q.dtype))
                    fi_done = True
                except (TypeError, RuntimeError):
                    fi_done = False

            if not fi_done:
                tile_outs: list[torch.Tensor] = []
                for q0 in range(0, e, swa_q_tile):
                    q1 = min(e, q0 + swa_q_tile)
                    q_abs0 = p + q0
                    q_abs1 = p + q1
                    k_abs0 = max(k_start, q_abs0 - window_left) if window_left >= 0 else k_start
                    k_abs1 = min(k_start + kv_len, q_abs1)
                    k_off0 = k_abs0 - k_start
                    k_off1 = k_abs1 - k_start
                    ks_t = ks[k_off0:k_off1]
                    vs_t = vs[k_off0:k_off1]
                    t_kv_len = ks_t.shape[0]
                    t_e = q1 - q0

                    q_pos = q_abs0 + torch.arange(t_e, dtype=torch.int64, device=q.device)[:, None]
                    k_pos = k_abs0 + torch.arange(t_kv_len, dtype=torch.int64, device=q.device)[None, :]
                    mask = k_pos <= q_pos
                    if window_left >= 0:
                        mask = mask & ((q_pos - k_pos) <= window_left)

                    rel_4d = (
                        _rel_bias_for_extend(rel_req[q0:q1], q_abs0, k_abs0, t_kv_len)
                        if rel_req is not None
                        else None
                    )
                    sinks_t = _slice_sinks_for_range(sinks_req, q0, q1)
                    qi = q_req[q0:q1].transpose(0, 1).unsqueeze(0)  # (1, Hq, t_e, D_k)
                    ki = ks_t.transpose(0, 1).unsqueeze(0)          # (1, H_swa, t_kv_len, D_k)
                    vi = vs_t.transpose(0, 1).unsqueeze(0)          # (1, H_swa, t_kv_len, D_v)
                    if logit_cap == 0.0 and sinks_t is None and rel_4d is None and D_k == D_v:
                        o_t = F.scaled_dot_product_attention(
                            qi.to(ki.dtype),
                            ki,
                            vi,
                            attn_mask=mask.view(1, 1, t_e, t_kv_len),
                            scale=sm_scale,
                            enable_gqa=(Hq != H_swa),
                        )
                    else:
                        o_t = _exact_sdpa_with_mods(
                            qi,
                            ki,
                            vi,
                            sm_scale,
                            attn_mask=mask.view(1, 1, t_e, t_kv_len),
                            logit_cap=logit_cap,
                            sinks=sinks_t,
                            rel_bias_4d=rel_4d,
                            out_dtype=q.dtype,
                        )
                    tile_outs.append(o_t.squeeze(0).transpose(0, 1).reshape(t_e, Hq * D_v).to(q.dtype))
                outs.append(torch.cat(tile_outs, dim=0) if len(tile_outs) > 1 else tile_outs[0])
            start += e
        return torch.cat(outs, dim=0)

    def _resident_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        md = self.forward_metadata
        bs, W = md.page_ids.shape
        H, B, D = self.pool.head_num, self.pool.page_size, self.pool.head_dim
        k = self.pool.k_buffer[layer][md.page_ids].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        v = self.pool.v_buffer[layer][md.page_ids].permute(0, 2, 1, 3, 4).reshape(bs, H, W * B, D)
        return k, v

    def _resident_k_positions(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-(row, kv_head, slot*B + off) logical token positions and slot validity `(bs, H, W*B)`."""
        coord, pool = self.coordinator, self.pool
        bs = coord.bs
        H, W, B = pool.head_num, self.cfg.resident_blocks, pool.page_size
        g2c = pool.gpu_to_cpu[layer].view(pool.num_rows, H, W)[coord.rows]  # (bs, H, W)
        off = torch.arange(B, dtype=torch.int64, device=g2c.device).view(1, 1, 1, B)
        k_pos = (g2c.unsqueeze(-1) * B + off).reshape(bs, H, W * B)
        k_valid = (g2c >= 0).unsqueeze(-1).expand(bs, H, W, B).reshape(bs, H, W * B)
        return k_pos, k_valid

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
        if self._is_swa_layer(layer):
            return self._forward_swa_decode(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
        coord, pool = self.coordinator, self.pool
        l = self._local_layer_id(layer)
        bs = coord.bs
        Hq, D = self.cfg.num_q_heads, pool.head_dim
        sm_scale = float(layer.scaling)
        logit_cap = _layer_logit_cap(layer)
        sinks = _slice_sinks_for_range(_layer_sinks(layer, kwargs), 0, bs)
        rel_logits = _extract_rel_logits(kwargs)
        coord.wait_layer_ready(l)
        if save_kv_cache and k is not None and v is not None and not pool.is_shared_layer[l]:
            pool.append_decode_tokens(l, coord.rows, coord.positions, k.view(bs, pool.head_num, D), v.view(bs, pool.head_num, D))

        # Sync FlashInfer sm_scale / logit_cap dynamically (e.g. Gemma 4 scaling=1.0, Gemma 2 softcap).
        can_use_fi = self._use_flashinfer and sinks is None and rel_logits is None
        if can_use_fi and self._active_fi_wrapper is not None:
            if abs(sm_scale - self._fi_sm_scale) > 1e-6 or abs(logit_cap - self._fi_logit_cap) > 1e-6:
                capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
                if (
                    not capturing
                    and self._active_fi_wrapper is self._fi_eager_wrapper
                    and self._last_fi_decode_plan_args is not None
                ):
                    self._fi_sm_scale = sm_scale
                    self._fi_logit_cap = logit_cap
                    self._plan_flashinfer_decode(*self._last_fi_decode_plan_args)
            if (
                self._active_fi_wrapper is not None
                and abs(sm_scale - self._fi_sm_scale) <= 1e-6
                and abs(logit_cap - self._fi_logit_cap) <= 1e-6
            ):
                try:
                    q3 = q.reshape(bs, Hq, D).to(pool.dtype)
                    out = self._active_fi_wrapper.run(q3, (pool.k_buffer[l], pool.v_buffer[l]))
                    coord.submit_lookahead(l, q.reshape(bs, Hq, D))
                    return out.reshape(bs, Hq * D).to(q.dtype)
                except RuntimeError:
                    pass

        if self.forward_metadata is None:
            kv_lens = torch.where(coord.active, coord.positions + 1, torch.zeros_like(coord.positions))
            page_ids, slot_valid, last_len = pool.page_table_for(coord.rows, kv_lens)
            slot_valid = slot_valid & coord.active.unsqueeze(1)
            mask_2d = pool.token_mask(slot_valid, last_len)
            self.forward_metadata = OasisDecodeMetadata(page_ids, slot_valid, last_len, mask_2d)
        kr, vr = self._resident_kv(l)
        q4 = q.reshape(bs, Hq, 1, D).to(kr.dtype)
        mask = self.forward_metadata.token_mask.view(bs, 1, 1, -1)
        if logit_cap == 0.0 and sinks is None and rel_logits is None:
            out = F.scaled_dot_product_attention(
                q4, kr, vr, attn_mask=mask, scale=sm_scale, enable_gqa=(Hq != pool.head_num)
            )
        else:
            rel_4d = None
            if rel_logits is not None:
                k_pos, k_valid = self._resident_k_positions(l)
                rel_4d = _rel_bias_for_decode_positions(
                    rel_logits[:bs], coord.positions, k_pos, k_valid=k_valid
                )
            out = _exact_sdpa_with_mods(
                q4, kr, vr, sm_scale,
                attn_mask=mask, logit_cap=logit_cap, sinks=sinks, rel_bias_4d=rel_4d, out_dtype=q.dtype,
            )
        coord.submit_lookahead(l, q.reshape(bs, Hq, D))
        return out.reshape(bs, Hq * D).to(q.dtype)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
        if self._is_swa_layer(layer):
            return self._forward_swa_extend(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_verify(q, k, v, layer, forward_batch, **kwargs)
        if self.cfg.streaming_prefill:
            return self._forward_extend_streaming(q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
        pool = self.pool
        l = self._local_layer_id(layer)
        is_shared = pool.is_shared_layer[l]
        owner_l = pool.layer_kv_source[l]
        Hq, H, D = self.cfg.num_q_heads, pool.head_num, pool.head_dim
        sm_scale = float(layer.scaling)
        logit_cap = _layer_logit_cap(layer)
        sinks = _layer_sinks(layer, kwargs)
        rel_logits = _extract_rel_logits(kwargs)
        do_save = save_kv_cache and (not is_shared) and (k is not None) and (v is not None)
        if do_save:
            pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v, layer_id_override=l)
        q3 = q.reshape(-1, Hq, D)
        k3 = k.reshape(-1, H, D) if (k is not None and do_save) else None
        v3 = v.reshape(-1, H, D) if (v is not None and do_save) else None
        outs = []
        start = 0
        for i, row in enumerate(forward_batch.req_pool_indices.tolist()):
            p = int(forward_batch.extend_prefix_lens_cpu[i])
            e = int(forward_batch.extend_seq_lens_cpu[i])
            restored_r = int(self.coordinator._restored_prefix_len.get(int(row), 0))
            if p == 0 and k3 is not None and v3 is not None:
                # Fresh prefill / first chunk: attend directly to contiguous k/v instead of
                # gathering right back from staging pages, keeping O(S) FlashAttention2 active.
                ks = k3[start : start + e].to(pool.dtype)
                vs = v3[start : start + e].to(pool.dtype)
                if pool.shared_dependents[l]:
                    self._shared_extend_kv[(l, int(row))] = (ks, vs)
            elif p == 0 and is_shared and (owner_l, int(row)) in self._shared_extend_kv:
                ks, vs = self._shared_extend_kv[(owner_l, int(row))]
            elif p > 0 and restored_r > 0 and p >= restored_r and pool.is_row_bound(row) and pool.seq_lens[row] >= restored_r:
                # `[0, restored_r)` lives in host slabs (restored from OasisPrefixCache);
                # any prior suffix chunks `[restored_r, p)` live in staging pages; `[p, p+e)` is current chunk.
                k_pre = torch.empty((restored_r, H, D), dtype=pool.dtype, device=q.device)
                v_pre = torch.empty((restored_r, H, D), dtype=pool.dtype, device=q.device)
                pool.read_host_tile(owner_l, int(row), 0, restored_r, k_pre, v_pre)
                k_parts = [k_pre]
                v_parts = [v_pre]
                if p > restored_r:
                    locs_mid = self.req_to_token[row, restored_r:p].to(torch.int64)
                    k_mid, v_mid = pool.read_staged_tokens(owner_l, locs_mid)
                    k_parts.append(k_mid)
                    v_parts.append(v_mid)
                if k3 is not None and v3 is not None:
                    k_parts.append(k3[start : start + e].to(pool.dtype))
                    v_parts.append(v3[start : start + e].to(pool.dtype))
                else:
                    locs_suf = self.req_to_token[row, p : p + e].to(torch.int64)
                    k_suf, v_suf = pool.read_staged_tokens(owner_l, locs_suf)
                    k_parts.append(k_suf)
                    v_parts.append(v_suf)
                ks = torch.cat(k_parts, dim=0)
                vs = torch.cat(v_parts, dim=0)
            elif p > 0 and pool.seq_lens[row] >= p and pool.is_row_bound(row):
                # Direct pool-restored prefix `[0, p)` (without coordinator restored-len tracking).
                k_pre = torch.empty((p, H, D), dtype=pool.dtype, device=q.device)
                v_pre = torch.empty((p, H, D), dtype=pool.dtype, device=q.device)
                pool.read_host_tile(owner_l, int(row), 0, p, k_pre, v_pre)
                if k3 is not None and v3 is not None:
                    k_suf = k3[start : start + e].to(pool.dtype)
                    v_suf = v3[start : start + e].to(pool.dtype)
                else:
                    locs_suf = self.req_to_token[row, p : p + e].to(torch.int64)
                    k_suf, v_suf = pool.read_staged_tokens(owner_l, locs_suf)
                ks = torch.cat([k_pre, k_suf], dim=0)
                vs = torch.cat([v_pre, v_suf], dim=0)
            else:
                locs = self.req_to_token[row, : p + e].to(torch.int64)
                ks, vs = pool.read_staged_tokens(owner_l, locs)  # (p+e, H, D) from staging pages
            fi_done = False
            if (
                self._use_flashinfer
                and _flashinfer_single_prefill is not None
                and e > 0
                and sinks is None
                and rel_logits is None
            ):
                # Zero-mask Tensor-Core FlashInfer prefill (bottom-right causal handles p==0 and p>0 chunked prefill).
                fi_kw: dict[str, Any] = dict(
                    causal=True,
                    kv_layout="NHD",
                    sm_scale=sm_scale,
                )
                if logit_cap > 0.0:
                    fi_kw["logits_soft_cap"] = logit_cap
                try:
                    o_nhd = _flashinfer_single_prefill(
                        q3[start : start + e].to(ks.dtype).contiguous(),
                        ks.contiguous(),
                        vs.contiguous(),
                        **fi_kw,
                    )
                    outs.append(o_nhd.reshape(e, Hq * D).to(q.dtype))
                    fi_done = True
                except (TypeError, RuntimeError):
                    fi_done = False
            if not fi_done:
                qi = q3[start : start + e].transpose(0, 1).unsqueeze(0).to(ks.dtype)
                ki = ks.transpose(0, 1).unsqueeze(0)
                vi = vs.transpose(0, 1).unsqueeze(0)
                if logit_cap == 0.0 and sinks is None and rel_logits is None:
                    if p == 0:
                        # O(S) FlashAttention2 causal fast path (avoids O(S^2) boolean mask OOM at 32K-128K!)
                        o = F.scaled_dot_product_attention(
                            qi, ki, vi, attn_mask=None, is_causal=True, scale=sm_scale, enable_gqa=(Hq != H)
                        )
                    elif e == 1:
                        o = F.scaled_dot_product_attention(
                            qi, ki, vi, attn_mask=None, is_causal=False, scale=sm_scale, enable_gqa=(Hq != H)
                        )
                    else:
                        causal = torch.arange(p + e, device=q.device)[None, :] <= (p + torch.arange(e, device=q.device))[:, None]
                        o = F.scaled_dot_product_attention(
                            qi, ki, vi,
                            attn_mask=causal.view(1, 1, e, p + e), scale=sm_scale, enable_gqa=(Hq != H),
                        )
                else:
                    causal = torch.arange(p + e, device=q.device)[None, :] <= (p + torch.arange(e, device=q.device))[:, None]
                    rel_4d = (
                        _rel_bias_for_extend(rel_logits[start : start + e], p, 0, p + e)
                        if rel_logits is not None
                        else None
                    )
                    sinks_req = _slice_sinks_for_range(sinks, start, start + e)
                    o = _exact_sdpa_with_mods(
                        qi, ki, vi, sm_scale,
                        attn_mask=causal.view(1, 1, e, p + e),
                        logit_cap=logit_cap, sinks=sinks_req, rel_bias_4d=rel_4d, out_dtype=q.dtype,
                    )
                outs.append(o.squeeze(0).transpose(0, 1).reshape(e, Hq * D).to(q.dtype))
            if e > 0:
                self.coordinator.record_prefill_q(l, int(row), q3[start + e - 1])
            start += e
        return torch.cat(outs, dim=0)

    def _forward_extend_streaming(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
        """Architecture 2A: Direct-to-host streaming tile-pipelined chunked prefill (O(1) GPU VRAM).

        For each request in the extend batch:
          1. On chunk 0 (`p == 0`, layer 0): bind its W reserved physical GPU pages immediately.
          2. On `staging_stream`: write current chunk `[p, p + e)` directly to host slabs (raw or INT8)
             and incrementally update Quest `k_min`/`k_max` (and FP32 open-tail extrema when `index_quant="int8"`).
          3. On `h2d_stream` + `compute_stream`: when `p > 0`, double-buffer prior tokens `[0, p)` through
             the shared 2-slot ping-pong tile buffer `(2, T_tile, H_kv, D)` and online-softmax merge with
             causal self-attention over `[p, p + e)`.
        """
        pool, coord = self.pool, self.coordinator
        l = self._local_layer_id(layer)
        is_shared = pool.is_shared_layer[l]
        owner_l = pool.layer_kv_source[l]
        do_save = save_kv_cache and (not is_shared) and (k is not None) and (v is not None)
        Hq, H, D, B = self.cfg.num_q_heads, pool.head_num, pool.head_dim, pool.page_size
        q3 = q.reshape(-1, Hq, D)
        k3 = k.reshape(-1, H, D) if k is not None else None
        v3 = v.reshape(-1, H, D) if v is not None else None
        use_cuda = self.device.type == "cuda"
        compute_stream = torch.cuda.current_stream(self.device) if use_cuda else None
        staging_stream = coord.staging_stream if use_cuda else None
        h2d_stream = self._h2d_stream if use_cuda else None
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        sm_scale = float(layer.scaling)
        logit_cap = _layer_logit_cap(layer)
        sinks = _layer_sinks(layer, kwargs)
        rel_logits = _extract_rel_logits(kwargs)
        has_mods = (logit_cap > 0.0) or (sinks is not None) or (rel_logits is not None)
        use_fi = self._use_flashinfer and _flashinfer_single_prefill is not None and rel_logits is None
        T_tile = self._prefill_tile_tokens
        assert self._stream_tile_k is not None and self._stream_tile_v is not None

        outs = []
        start = 0
        for i, row in enumerate(forward_batch.req_pool_indices.tolist()):
            row = int(row)
            p = int(forward_batch.extend_prefix_lens_cpu[i])
            e = int(forward_batch.extend_seq_lens_cpu[i])
            if e <= 0:
                outs.append(q.new_empty((0, Hq * D)))
                continue

            # 1. Layer-0 per-chunk setup on compute_stream (before staging_stream touches host_chunk_ptrs).
            if do_save and l == 0:
                if p == 0:
                    if out_cache_loc is not None:
                        lp0 = int(out_cache_loc[start].item()) // B
                    else:
                        lp0 = int(self.req_to_token[row, 0].item()) // B
                    pages = coord.allocator.claim_streaming_pages(lp0)
                    if pages is not None:
                        coord.clear_stream_events_for_row(row)
                        pool.bind_request(row, pages)
                    elif not pool.is_row_bound(row):
                        raise RuntimeError(
                            f"streaming_prefill: row {row} (lp0={lp0}) has no reserved W physical pages"
                        )
                if pool.lazy_host_slabs:
                    if out_cache_loc is not None:
                        coord.allocator.promote_extend_slab_reservations(
                            out_cache_loc[start : start + e], p, e
                        )
                    blk_start = p // B
                    blk_end = (p + e + B - 1) // B
                    pool.ensure_host_chunks_for_range(row, blk_start, blk_end)

            q_cur = q3[start : start + e].to(pool.dtype)
            if k3 is not None and v3 is not None and not is_shared:
                k_cur = k3[start : start + e].to(pool.dtype).contiguous()
                v_cur = v3[start : start + e].to(pool.dtype).contiguous()
                if pool.shared_dependents[l]:
                    self._shared_extend_kv[(l, row)] = (k_cur, v_cur)
            elif (owner_l, row) in self._shared_extend_kv:
                k_cur, v_cur = self._shared_extend_kv[(owner_l, row)]
            else:
                owner_ev = coord.peek_stream_d2h_event(owner_l, row)
                if use_cuda and compute_stream is not None:
                    if owner_ev is not None:
                        compute_stream.wait_event(owner_ev)
                    elif staging_stream is not None:
                        compute_stream.wait_stream(staging_stream)
                k_cur = torch.empty((e, H, D), dtype=pool.dtype, device=q.device)
                v_cur = torch.empty((e, H, D), dtype=pool.dtype, device=q.device)
                pool.read_host_tile(owner_l, row, p, e, k_cur, v_cur)
            rel_req = rel_logits[start : start + e] if rel_logits is not None else None
            sinks_req = _slice_sinks_for_range(sinks, start, start + e)

            # 2. Pop chunk k-1's D2H event BEFORE recording chunk k's D2H event (peek owner's event for shared layers).
            if is_shared:
                prev_d2h_ev = coord.peek_stream_d2h_event(owner_l, row) if p > 0 else None
            else:
                prev_d2h_ev = coord.pop_stream_d2h_event(l, row) if p > 0 else None

            # 2b. Optional SphereIndex block-sparse selection over sealed prior blocks [0, p // B), done before
            # this chunk's staging write so it never waits on (or reads) the current chunk's index update.
            sp_sel: Optional[SparsePrefillSelection] = None
            if (
                p > 0
                and not has_mods
                and self.sparse_prefill_cfg is not None
                and self.sparse_prefill_cfg.enabled
            ):
                sp_sel = self._select_sparse_prefill(
                    l, row, p, q_cur, prev_d2h_ev, compute_stream, staging_stream
                )

            # 3. Async D2H offload of [p, p + e) + incremental Quest index update on staging_stream.
            if do_save:
                if use_cuda and staging_stream is not None:
                    assert compute_stream is not None
                    ev_kv_ready = torch.cuda.Event()
                    ev_kv_ready.record(compute_stream)
                    k_cur.record_stream(staging_stream)
                    v_cur.record_stream(staging_stream)
                    with torch.cuda.stream(staging_stream):
                        staging_stream.wait_event(ev_kv_ready)
                        pool.store_prefill_chunk(l, row, p, k_cur, v_cur)
                        ev_d2h = torch.cuda.Event()
                        ev_d2h.record(staging_stream)
                    coord.record_stream_d2h_event(l, row, ev_d2h)
                else:
                    pool.store_prefill_chunk(l, row, p, k_cur, v_cur)

            # 4. Exact causal attention over [0, p) (double-buffered tiles) + [p, p + e) (local GPU).
            if p == 0:
                if use_fi and sinks is None:
                    fi_kw: dict[str, Any] = dict(causal=True, kv_layout="NHD", sm_scale=sm_scale)
                    if logit_cap > 0.0:
                        fi_kw["logits_soft_cap"] = logit_cap
                    try:
                        o_nhd = _flashinfer_single_prefill(
                            q_cur.contiguous(),
                            k_cur,
                            v_cur,
                            **fi_kw,
                        )
                        outs.append(o_nhd.reshape(e, Hq * D).to(q.dtype))
                        coord.record_prefill_q(l, row, q3[start + e - 1])
                        start += e
                        continue
                    except (TypeError, RuntimeError):
                        pass
                qi = q_cur.transpose(0, 1).unsqueeze(0)
                ki = k_cur.transpose(0, 1).unsqueeze(0)
                vi = v_cur.transpose(0, 1).unsqueeze(0)
                if not has_mods:
                    o = F.scaled_dot_product_attention(
                        qi, ki, vi, attn_mask=None, is_causal=True, scale=sm_scale, enable_gqa=(Hq != H)
                    )
                else:
                    causal = torch.arange(e, device=q.device)[None, :] <= torch.arange(e, device=q.device)[:, None]
                    rel_4d = _rel_bias_for_extend(rel_req, 0, 0, e) if rel_req is not None else None
                    o = _exact_sdpa_with_mods(
                        qi, ki, vi, sm_scale,
                        attn_mask=causal.view(1, 1, e, e),
                        logit_cap=logit_cap, sinks=sinks_req, rel_bias_4d=rel_4d, out_dtype=q.dtype,
                    )
                outs.append(o.squeeze(0).transpose(0, 1).reshape(e, Hq * D).to(q.dtype))
            elif sp_sel is not None:
                o_final = self._sparse_prior_attention(
                    l, row, q_cur, k_cur, v_cur, sp_sel, sm_scale, use_fi,
                    prev_d2h_ev, compute_stream, staging_stream, h2d_stream,
                )
                outs.append(o_final.reshape(e, Hq * D).to(q.dtype))
            else:
                n_tiles = (p + T_tile - 1) // T_tile
                if use_cuda and h2d_stream is not None:
                    assert compute_stream is not None
                    if prev_d2h_ev is not None:
                        h2d_stream.wait_event(prev_d2h_ev)
                    else:
                        if staging_stream is not None:
                            h2d_stream.wait_stream(staging_stream)
                        ev_sync = torch.cuda.Event()
                        ev_sync.record(compute_stream)
                        h2d_stream.wait_event(ev_sync)

                    def _launch_tile_h2d(tile_idx: int) -> tuple[int, int, int]:
                        t_start = tile_idx * T_tile
                        t_len = min(T_tile, p - t_start)
                        buf = tile_idx & 1
                        with torch.cuda.stream(h2d_stream):
                            if self._tile_done_recorded[buf]:
                                h2d_stream.wait_event(self._tile_done[buf])
                            pool.read_host_tile(
                                l,
                                row,
                                t_start,
                                t_len,
                                self._stream_tile_k[buf, :t_len],
                                self._stream_tile_v[buf, :t_len],
                            )
                            self._tile_ready[buf].record(h2d_stream)
                        return buf, t_start, t_len

                    cur_buf, cur_start, cur_len = _launch_tile_h2d(0)
                    # Keep online-softmax accumulation strictly in FP32 across all tiles so 8+ tiles
                    # never compound BF16/FP16 rounding error; cast back to q.dtype once at the end.
                    o_acc: torch.Tensor | None = None
                    lse_acc: torch.Tensor | None = None
                    for j in range(n_tiles):
                        if j + 1 < n_tiles:
                            next_buf, next_start, next_len = _launch_tile_h2d(j + 1)
                        else:
                            next_buf, next_start, next_len = -1, 0, 0
                        compute_stream.wait_event(self._tile_ready[cur_buf])
                        tk = self._stream_tile_k[cur_buf, :cur_len]
                        tv = self._stream_tile_v[cur_buf, :cur_len]
                        rel_t = (
                            _rel_bias_for_extend(rel_req, p, cur_start, cur_len)
                            if rel_req is not None
                            else None
                        )
                        o_t, lse_t = _tile_attn_with_lse(
                            q_cur,
                            tk,
                            tv,
                            sm_scale,
                            causal=False,
                            lse_base="log2",
                            use_flashinfer=use_fi,
                            out_dtype=torch.float32,
                            logit_cap=logit_cap,
                            rel_bias_4d=rel_t,
                        )
                        self._tile_done[cur_buf].record(compute_stream)
                        self._tile_done_recorded[cur_buf] = True
                        if o_acc is None:
                            o_acc, lse_acc = o_t, lse_t
                        else:
                            assert lse_acc is not None
                            o_acc, lse_acc = _merge_attn_states_with_lse(
                                o_acc, lse_acc, o_t, lse_t, lse_base="log2", use_flashinfer=False
                            )
                        cur_buf, cur_start, cur_len = next_buf, next_start, next_len

                    ev_h2d = torch.cuda.Event()
                    ev_h2d.record(h2d_stream)
                    coord.record_stream_h2d_event(row, ev_h2d)

                    rel_c = _rel_bias_for_extend(rel_req, p, p, e) if rel_req is not None else None
                    o_c, lse_c = _tile_attn_with_lse(
                        q_cur,
                        k_cur,
                        v_cur,
                        sm_scale,
                        causal=True,
                        lse_base="log2",
                        use_flashinfer=use_fi,
                        out_dtype=torch.float32,
                        logit_cap=logit_cap,
                        rel_bias_4d=rel_c,
                    )
                    assert o_acc is not None and lse_acc is not None
                    o_final, lse_final = _merge_attn_states_with_lse(
                        o_acc, lse_acc, o_c, lse_c, lse_base="log2", use_flashinfer=False
                    )
                    if sinks_req is not None:
                        o_final = _apply_sinks_to_merged(o_final, lse_final, sinks_req, lse_base="log2")
                    outs.append(o_final.reshape(e, Hq * D).to(q.dtype))
                else:
                    o_acc = None
                    lse_acc = None
                    for j in range(n_tiles):
                        t_start = j * T_tile
                        t_len = min(T_tile, p - t_start)
                        buf = j & 1
                        tk = self._stream_tile_k[buf, :t_len]
                        tv = self._stream_tile_v[buf, :t_len]
                        pool.read_host_tile(l, row, t_start, t_len, tk, tv)
                        rel_t = (
                            _rel_bias_for_extend(rel_req, p, t_start, t_len)
                            if rel_req is not None
                            else None
                        )
                        o_t, lse_t = _tile_attn_with_lse(
                            q_cur,
                            tk,
                            tv,
                            sm_scale,
                            causal=False,
                            lse_base="log2",
                            use_flashinfer=False,
                            out_dtype=torch.float32,
                            logit_cap=logit_cap,
                            rel_bias_4d=rel_t,
                        )
                        if o_acc is None:
                            o_acc, lse_acc = o_t, lse_t
                        else:
                            assert lse_acc is not None
                            o_acc, lse_acc = _merge_attn_states_with_lse(
                                o_acc, lse_acc, o_t, lse_t, lse_base="log2", use_flashinfer=False
                            )
                    rel_c = _rel_bias_for_extend(rel_req, p, p, e) if rel_req is not None else None
                    o_c, lse_c = _tile_attn_with_lse(
                        q_cur,
                        k_cur,
                        v_cur,
                        sm_scale,
                        causal=True,
                        lse_base="log2",
                        use_flashinfer=False,
                        out_dtype=torch.float32,
                        logit_cap=logit_cap,
                        rel_bias_4d=rel_c,
                    )
                    assert o_acc is not None and lse_acc is not None
                    o_final, lse_final = _merge_attn_states_with_lse(
                        o_acc, lse_acc, o_c, lse_c, lse_base="log2", use_flashinfer=False
                    )
                    if sinks_req is not None:
                        o_final = _apply_sinks_to_merged(o_final, lse_final, sinks_req, lse_base="log2")
                    outs.append(o_final.reshape(e, Hq * D).to(q.dtype))

            coord.record_prefill_q(l, row, q3[start + e - 1])
            start += e
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, Hq * D))

    def _select_sparse_prefill(
        self,
        l: int,
        row: int,
        p: int,
        q_cur: torch.Tensor,
        prev_d2h_ev: Any,
        compute_stream: Any,
        staging_stream: Any,
    ) -> Optional[SparsePrefillSelection]:
        """Run SphereIndex block selection for chunk `[p, p + e)`; `None` keeps the exact dense stream."""
        sp_cfg = self.sparse_prefill_cfg
        assert sp_cfg is not None
        pool = self.pool
        stats = self.sparse_prefill_stats
        if sp_cfg.dense_reason(l, p) is not None:
            stats["dense_calls"] += 1
            stats["prior_tokens_total"] += p
            stats["prior_tokens_fetched"] += p
            return None
        if compute_stream is not None:
            # Prior chunks' SphereIndex seals were written on staging_stream.
            if prev_d2h_ev is not None:
                compute_stream.wait_event(prev_d2h_ev)
            elif staging_stream is not None:
                compute_stream.wait_stream(staging_stream)
        assert pool.sphere_packed is not None and pool.sphere_scale is not None
        assert pool.sphere_radii is not None and pool.sphere_signs is not None
        c_l = pool.kv_source_idx(l)
        sel = select_sparse_prefill_blocks(
            q_cur,
            pool.sphere_packed[c_l, row],
            pool.sphere_scale[c_l, row],
            pool.sphere_radii[c_l, row],
            p,
            pool.page_size,
            sp_cfg,
            signs=pool.sphere_signs,
            rope_dim=self.cfg.resolved_sphere_rope_dim,
            beta=self.cfg.sphere_beta,
            layer_id=l,
        )
        stats["prior_tokens_total"] += p
        if sel.dense:
            stats["dense_calls"] += 1
            stats["prior_tokens_fetched"] += p
            return None
        stats["sparse_calls"] += 1
        stats["prior_tokens_fetched"] += sel.union_tokens
        return sel

    def _sparse_prior_attention(
        self,
        l: int,
        row: int,
        q_cur: torch.Tensor,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
        sel: SparsePrefillSelection,
        sm_scale: float,
        use_fi: bool,
        prev_d2h_ev: Any,
        compute_stream: Any,
        staging_stream: Any,
        h2d_stream: Any,
    ) -> torch.Tensor:
        """Stream only the selected prior union blocks through the 2-slot tile buffer, attend with the
        per-query-block mask (fused Triton block-sparse FlashAttention on CUDA), and online-softmax
        merge with causal self-attention over the current chunk.

        Returns FP32 `(e, H_q, D)`.
        """
        pool = self.pool
        B = pool.page_size
        T_tile = self._prefill_tile_tokens
        assert self._stream_tile_k is not None and self._stream_tile_v is not None
        assert sel.qblock_mask is not None
        tok_union = sel.token_union_index()

        # When T_tile >= B, pack block-aligned slices of `sel.union_blocks` so WHT-INT4 CUDA gathers
        # an entire tile in 1 fused UVA launch instead of O(runs) per-segment host reads.
        use_block_tiles = T_tile >= B
        block_tiles: list[tuple[torch.Tensor, list[int], int, int]] = []
        seg_tiles: list[tuple[list[tuple[int, int, int]], int, int]] = []
        if use_block_tiles:
            blocks_per_tile = T_tile // B
            u_total = int(sel.union_blocks.numel())
            blocks_list = sel.union_blocks.tolist()
            lens_list = sel.union_block_lens.tolist()
            gathered = 0
            for u0 in range(0, u_total, blocks_per_tile):
                u1 = min(u_total, u0 + blocks_per_tile)
                t_len = sum(lens_list[u0:u1])
                if t_len > 0:
                    block_tiles.append((sel.union_blocks[u0:u1], blocks_list[u0:u1], gathered, t_len))
                    gathered += t_len
        else:
            segs: list[tuple[int, int, int]] = []
            fill = 0
            gathered = 0
            for tok_start, n_tok in sel.token_runs():
                while n_tok > 0:
                    take = min(n_tok, T_tile - fill)
                    segs.append((tok_start, take, fill))
                    fill += take
                    tok_start += take
                    n_tok -= take
                    if fill == T_tile:
                        seg_tiles.append((segs, gathered, fill))
                        gathered += fill
                        segs, fill = [], 0
            if fill > 0:
                seg_tiles.append((segs, gathered, fill))

        n_tiles = len(block_tiles) if use_block_tiles else len(seg_tiles)

        def _load_tile(j: int, buf: int) -> None:
            if use_block_tiles:
                blk_ids, blk_ids_cpu, _, t_len = block_tiles[j]
                pool.read_host_blocks(
                    l,
                    row,
                    blk_ids,
                    t_len,
                    self._stream_tile_k[buf, :t_len],
                    self._stream_tile_v[buf, :t_len],
                    prior_len=sel.prior_len,
                    block_ids_cpu=blk_ids_cpu,
                )
            else:
                for tok_start, n_tok, off in seg_tiles[j][0]:
                    pool.read_host_tile(
                        l,
                        row,
                        tok_start,
                        n_tok,
                        self._stream_tile_k[buf, off : off + n_tok],
                        self._stream_tile_v[buf, off : off + n_tok],
                    )

        def _tile_bounds(j: int) -> tuple[int, int]:
            if use_block_tiles:
                return block_tiles[j][2], block_tiles[j][3]
            return seg_tiles[j][1], seg_tiles[j][2]

        def _tile_attn(buf: int, g0: int, t_len: int) -> tuple[torch.Tensor, torch.Tensor]:
            key_mask = sel.qblock_mask[:, :, tok_union[g0 : g0 + t_len]]
            return masked_prefill_attn_with_lse(
                q_cur,
                self._stream_tile_k[buf, :t_len],
                self._stream_tile_v[buf, :t_len],
                sm_scale,
                key_mask=key_mask,
                q_block_size=sel.q_block_size,
                lse_base="log2",
            )

        o_acc: torch.Tensor | None = None
        lse_acc: torch.Tensor | None = None

        def _accumulate(o_t: torch.Tensor, lse_t: torch.Tensor) -> None:
            nonlocal o_acc, lse_acc
            if o_acc is None:
                o_acc, lse_acc = o_t, lse_t
            else:
                assert lse_acc is not None
                o_acc, lse_acc = _merge_attn_states_with_lse(
                    o_acc, lse_acc, o_t, lse_t, lse_base="log2", use_flashinfer=False
                )

        if compute_stream is not None and h2d_stream is not None:
            if prev_d2h_ev is not None:
                h2d_stream.wait_event(prev_d2h_ev)
            else:
                if staging_stream is not None:
                    h2d_stream.wait_stream(staging_stream)
                ev_sync = torch.cuda.Event()
                ev_sync.record(compute_stream)
                h2d_stream.wait_event(ev_sync)

            def _launch(j: int) -> int:
                buf = j & 1
                with torch.cuda.stream(h2d_stream):
                    if self._tile_done_recorded[buf]:
                        h2d_stream.wait_event(self._tile_done[buf])
                    _load_tile(j, buf)
                    self._tile_ready[buf].record(h2d_stream)
                return buf

            if n_tiles > 0:
                cur_buf = _launch(0)
                for j in range(n_tiles):
                    next_buf = _launch(j + 1) if j + 1 < n_tiles else -1
                    compute_stream.wait_event(self._tile_ready[cur_buf])
                    g0, t_len = _tile_bounds(j)
                    o_t, lse_t = _tile_attn(cur_buf, g0, t_len)
                    self._tile_done[cur_buf].record(compute_stream)
                    self._tile_done_recorded[cur_buf] = True
                    _accumulate(o_t, lse_t)
                    cur_buf = next_buf
            ev_h2d = torch.cuda.Event()
            ev_h2d.record(h2d_stream)
            self.coordinator.record_stream_h2d_event(row, ev_h2d)
        else:
            for j in range(n_tiles):
                buf = j & 1
                _load_tile(j, buf)
                g0, t_len = _tile_bounds(j)
                o_t, lse_t = _tile_attn(buf, g0, t_len)
                _accumulate(o_t, lse_t)

        o_c, lse_c = _tile_attn_with_lse(
            q_cur,
            k_cur,
            v_cur,
            sm_scale,
            causal=True,
            lse_base="log2",
            use_flashinfer=use_fi,
            out_dtype=torch.float32,
        )
        if o_acc is None:
            return o_c
        assert lse_acc is not None
        o_final, _ = _merge_attn_states_with_lse(o_acc, lse_acc, o_c, lse_c, lse_base="log2", use_flashinfer=False)
        return o_final

    def _forward_verify(self, q, k, v, layer, forward_batch, **kwargs):
        """Target verify: attend over [resident pages, draft KV] without mutating the pool.

        Token t of a row sees the row's committed working set plus drafts 0..t (inclusive).
        100% zero-sync and CUDA-graph capturable.

        CUDA fast path: zero-copy FlashInfer paged prefill (`causal=False`, `return_lse=True`)
        directly over HND `k_buffer[l]`/`v_buffer[l]`, merged via exact online softmax with
        FP32 causal self-attention over the tiny `T x T` draft KV segment.
        """
        coord, pool = self.coordinator, self.pool
        l = self._local_layer_id(layer)
        bs = coord.bs
        Hq, H, D = self.cfg.num_q_heads, pool.head_num, pool.head_dim
        if bs == 0:
            return q.new_empty(0, Hq * D)
        sm_scale = float(layer.scaling)
        logit_cap = _layer_logit_cap(layer)
        rel_logits = _extract_rel_logits(kwargs)
        coord.wait_layer_ready(l)
        qd = q.reshape(-1, Hq, D)
        T = qd.shape[0] // bs
        sinks = _slice_sinks_for_range(_layer_sinks(layer, kwargs), 0, bs * T)
        qd = qd.reshape(bs, T, Hq, D)
        if pool.is_shared_layer[l] or k is None or v is None:
            owner_l = pool.layer_kv_source[l]
            kd = coord.spec_k[owner_l, coord.rows, :T]
            vd = coord.spec_v[owner_l, coord.rows, :T]
        else:
            kd = k.reshape(bs, T, H, D)
            vd = v.reshape(bs, T, H, D)
        coord.stash_draft_kv(l, coord.rows, kd, vd, q=qd)

        can_use_fi = (
            self._use_flashinfer_verify
            and self._active_fi_verify_wrapper is not None
            and self._active_fi_verify_T == T
            and logit_cap == 0.0
            and sinks is None
            and rel_logits is None
        )
        if can_use_fi:
            if abs(sm_scale - self._fi_sm_scale) > 1e-6 or abs(logit_cap - self._fi_logit_cap) > 1e-6:
                capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
                if (
                    not capturing
                    and self._active_fi_verify_wrapper is self._fi_verify_eager_wrapper
                    and self._last_fi_verify_plan_args is not None
                ):
                    self._fi_sm_scale = sm_scale
                    self._fi_logit_cap = logit_cap
                    self._plan_flashinfer_verify(*self._last_fi_verify_plan_args)
            if (
                self._active_fi_verify_wrapper is not None
                and self._active_fi_verify_T == T
                and abs(sm_scale - self._fi_sm_scale) <= 1e-6
                and abs(logit_cap - self._fi_logit_cap) <= 1e-6
            ):
                try:
                    qd_kv = qd.to(pool.dtype)
                    kd_kv = kd.to(pool.dtype)
                    vd_kv = vd.to(pool.dtype)
                    q_flat = qd_kv.reshape(bs * T, Hq, D).contiguous()
                    out_res, lse_res = self._active_fi_verify_wrapper.run(
                        q_flat, (pool.k_buffer[l], pool.v_buffer[l]), return_lse=True
                    )
                    # Mask out inactive (padding/capture) or empty-resident (seq_len == 0) rows.
                    has_res = (
                        (coord.active & (coord.positions >= 0))
                        .view(bs, 1, 1)
                        .expand(bs, T, Hq)
                        .reshape(bs * T, Hq)
                    )
                    lse_res = torch.where(has_res, lse_res.to(torch.float32), float("-inf"))
                    out_draft, lse_draft = _causal_draft_attn_with_lse(
                        qd_kv,
                        kd_kv,
                        vd_kv,
                        sm_scale,
                        causal_upper=self._verify_causal_masks.get(T),
                        lse_base="log2",
                    )
                    out = _merge_attn_states(out_res, lse_res, out_draft, lse_draft, lse_base="log2")
                    return out.reshape(bs * T, Hq * D).to(q.dtype)
                except RuntimeError:
                    pass

        if self.forward_metadata is None:
            kv_lens = torch.where(coord.active, coord.positions + 1, torch.zeros_like(coord.positions))
            page_ids, slot_valid, last_len = pool.page_table_for(coord.rows, kv_lens)
            slot_valid = slot_valid & coord.active.unsqueeze(1)
            mask_2d = pool.token_mask(slot_valid, last_len)
            self.forward_metadata = OasisDecodeMetadata(page_ids, slot_valid, last_len, mask_2d)
        kr, vr = self._resident_kv(l)
        k_all = torch.cat([kr, kd.transpose(1, 2).to(kr.dtype)], dim=2)
        v_all = torch.cat([vr, vd.transpose(1, 2).to(vr.dtype)], dim=2)
        res_mask = self.forward_metadata.token_mask.view(bs, 1, 1, -1).expand(bs, 1, T, -1)
        draft_mask = torch.ones((T, T), dtype=torch.bool, device=q.device).tril().view(1, 1, T, T).expand(bs, 1, T, T)
        mask = torch.cat([res_mask, draft_mask], dim=-1)
        q4 = qd.transpose(1, 2).to(kr.dtype)
        if logit_cap == 0.0 and sinks is None and rel_logits is None:
            out = F.scaled_dot_product_attention(q4, k_all, v_all, attn_mask=mask, scale=sm_scale, enable_gqa=(Hq != H))
        else:
            rel_4d = None
            if rel_logits is not None:
                res_k_pos, res_k_valid = self._resident_k_positions(l)  # (bs, H, W*B)
                draft_off = torch.arange(1, T + 1, dtype=torch.int64, device=q.device)
                draft_k_pos = (coord.positions.view(bs, 1, 1) + draft_off.view(1, 1, T)).expand(bs, H, T)
                draft_k_valid = torch.ones((bs, H, T), dtype=torch.bool, device=q.device)
                all_k_pos = torch.cat([res_k_pos, draft_k_pos], dim=-1)  # (bs, H, Tk)
                all_k_valid = torch.cat([res_k_valid, draft_k_valid], dim=-1)
                rel_bt = rel_logits.reshape(bs, T, Hq, -1)
                rel_steps = [
                    _rel_bias_for_decode_positions(
                        rel_bt[:, t], coord.positions + (t + 1), all_k_pos, k_valid=all_k_valid
                    )
                    for t in range(T)
                ]
                rel_4d = torch.cat(rel_steps, dim=2)  # (bs, Hq, T, Tk)
            out = _exact_sdpa_with_mods(
                q4, k_all, v_all, sm_scale,
                attn_mask=mask, logit_cap=logit_cap, sinks=sinks, rel_bias_4d=rel_4d, out_dtype=q.dtype,
            )
        return out.transpose(1, 2).reshape(bs * T, Hq * D).to(q.dtype)


def create_oasiskv_backend(runner: Any) -> OasisKVAttnBackend:
    return OasisKVAttnBackend(runner)


if SGLANG_AVAILABLE:  # pragma: no cover
    from sglang.srt.layers.attention.attention_registry import register_attention_backend

    register_attention_backend("oasiskv")(create_oasiskv_backend)
else:
    LOCAL_ATTENTION_BACKENDS["oasiskv"] = create_oasiskv_backend
