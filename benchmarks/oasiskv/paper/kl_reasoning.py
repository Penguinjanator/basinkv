"""Per-position KL divergence curve across long `<think>` + answer traces.

Implements Guardrail G9 and the mechanistic companion figure from the blueprint:
  - Always teacher-forces on the *dense* trajectory over ALL positions (never
    stopping at the first divergent token, eliminating selection bias).
  - Computes exact numerically stable `KL(P_dense || P_oasis)` in float64,
    plus `top1_agreement`, `dense_nll`, `oasis_nll`, and `delta_nll`.
  - Guards non-finite / all-`-inf` rows explicitly and handles shared `-inf`
    masked vocabulary slots without NumPy RuntimeWarnings or silent NaNs (#16).
  - Explicit shift-aligned `teacher_force_trace` contract (`initial_logits` from
    the last prompt token + standard causal `forward_chunk_fn`) so callers cannot
    accidentally off-by-one shift NLL or KL (#8).
  - Aggregates across the blueprint's position buckets:
      0..128, 128..512, 512..1024, 1024..2048, 2048..4096 (and optional 4096+).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from benchmarks.oasiskv.paper import bootstrap_ci


# Required position buckets (half-open intervals [start, end))
DEFAULT_POSITION_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0..128", 0, 128),
    ("128..512", 128, 512),
    ("512..1024", 512, 1024),
    ("1024..2048", 1024, 2048),
    ("2048..4096", 2048, 4096),
)

OVERFLOW_BUCKET: tuple[str, int, int | None] = ("4096+", 4096, None)


def _to_float64_array(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype=torch.float64, device="cpu").numpy()
    return np.asarray(x, dtype=np.float64)


def _validate_and_log_softmax(logits: np.ndarray, label: str) -> np.ndarray:
    """Validate logits for NaN/+inf/all--inf rows (#16) and compute exact float64 log-softmax."""
    if np.any(np.isnan(logits)) or np.any(np.isposinf(logits)):
        raise ValueError(f"{label} logits contain NaN or +inf")
    row_max = np.max(logits, axis=-1, keepdims=True)
    if np.any(np.isneginf(row_max)):
        raise ValueError(f"{label} logits contain a row that is entirely -inf (undefined distribution)")
    with np.errstate(invalid="ignore", divide="ignore"):
        shifted = logits - row_max
        # Elements that were -inf stay -inf -> exp(-inf) == 0.0 cleanly
        exp_shifted = np.exp(shifted)
        lse = np.log(np.sum(exp_shifted, axis=-1, keepdims=True))
        log_probs = shifted - lse
    return log_probs


def compute_step_kl_metrics(
    dense_logits: torch.Tensor | np.ndarray,
    oasis_logits: torch.Tensor | np.ndarray,
    *,
    target_ids: torch.Tensor | np.ndarray | Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute exact per-position `KL(P_dense || P_oasis)` and companion metrics.

    Args:
        dense_logits: shape `[T, V]` (or `[V]` for a single position).
        oasis_logits: shape `[T, V]` matching `dense_logits`.
        target_ids: optional shape `[T]` ground-truth (dense trajectory) token IDs
            for computing teacher-forced NLL (`-log P(y_t)`).

    Returns:
        Dictionary of 1D float64 numpy arrays of length `T`:
        - `kl`: `KL(P_dense || P_oasis) >= 0` (`+inf` if `P(v) > 0` where `Q(v) == 0`)
        - `top1_agree`: 1.0 where `argmax(dense) == argmax(oasis)` else 0.0
        - `dense_nll`, `oasis_nll`, `delta_nll`: included when `target_ids` is given.
    """
    d = _to_float64_array(dense_logits)
    o = _to_float64_array(oasis_logits)
    if d.ndim == 1:
        d = d[None, :]
    if o.ndim == 1:
        o = o[None, :]
    if d.shape != o.shape or d.ndim != 2:
        raise ValueError(f"Expected matching 2D [T, V] logits, got dense={d.shape}, oasis={o.shape}")
    if d.shape[0] == 0 or d.shape[1] == 0:
        raise ValueError(f"Logits must be non-empty, got shape {d.shape}")

    log_p = _validate_and_log_softmax(d, "dense")
    log_q = _validate_and_log_softmax(o, "oasis")
    p = np.exp(log_p)

    # Zero-warning, NaN-free KL handling for shared -inf masked slots (#16):
    # - where p == 0: contribution is 0.0 (even if log_p == log_q == -inf)
    # - where p > 0 and log_q == -inf: contribution is +inf (support mismatch)
    # - where p > 0 and log_q is finite: p * (log_p - log_q)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = log_p - log_q
        terms = np.where(
            p == 0.0,
            0.0,
            np.where(np.isneginf(log_q), np.inf, p * diff),
        )
    kl = np.sum(terms, axis=-1)
    kl = np.where(np.isinf(kl), np.inf, np.maximum(0.0, kl))

    top1_agree = (np.argmax(d, axis=-1) == np.argmax(o, axis=-1)).astype(np.float64)

    out: dict[str, np.ndarray] = {
        "kl": kl,
        "top1_agree": top1_agree,
    }

    if target_ids is not None:
        t_arr = (
            target_ids.detach().to(device="cpu").numpy().astype(np.int64)
            if isinstance(target_ids, torch.Tensor)
            else np.asarray(target_ids, dtype=np.int64)
        )
        if t_arr.ndim == 0:
            t_arr = t_arr[None]
        if t_arr.shape != (d.shape[0],):
            raise ValueError(f"target_ids shape {t_arr.shape} does not match T={d.shape[0]}")
        if np.any((t_arr < 0) | (t_arr >= d.shape[1])):
            raise ValueError("target_ids contains out-of-range vocabulary indices")
        row_idx = np.arange(d.shape[0])
        dense_nll = -log_p[row_idx, t_arr]
        oasis_nll = -log_q[row_idx, t_arr]
        out["dense_nll"] = dense_nll
        out["oasis_nll"] = oasis_nll
        with np.errstate(invalid="ignore"):
            out["delta_nll"] = np.where(
                np.isinf(oasis_nll) & np.isinf(dense_nll),
                0.0,
                oasis_nll - dense_nll,
            )

    return out


@dataclass
class BucketStats:
    name: str
    start: int
    end: int | None
    count: int
    mean_kl: float | None
    median_kl: float | None
    p95_kl: float | None
    p99_kl: float | None
    max_kl: float | None
    top1_agreement: float | None
    mean_dense_nll: float | None = None
    mean_oasis_nll: float | None = None
    mean_delta_nll: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KLTraceReport:
    direction: str  # Always "KL(dense || oasis)" (G9)
    n_positions: int
    overall: BucketStats
    buckets: dict[str, BucketStats]
    segments: dict[str, BucketStats] = field(default_factory=dict)
    think_end_pos: int | None = None
    per_position_kl: list[float] = field(default_factory=list)
    per_position_dense_nll: list[float] = field(default_factory=list)
    per_position_oasis_nll: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_per_position: bool = False) -> dict[str, Any]:
        d = {
            "direction": self.direction,
            "n_positions": self.n_positions,
            "think_end_pos": self.think_end_pos,
            "overall": self.overall.to_dict(),
            "buckets": {k: v.to_dict() for k, v in self.buckets.items()},
            "segments": {k: v.to_dict() for k, v in self.segments.items()},
            "metadata": self.metadata,
        }
        if include_per_position:
            d["per_position_kl"] = self.per_position_kl
            if self.per_position_dense_nll:
                d["per_position_dense_nll"] = self.per_position_dense_nll
                d["per_position_oasis_nll"] = self.per_position_oasis_nll
        return d


def _summarize_slice(
    name: str,
    start: int,
    end: int | None,
    kl: np.ndarray,
    top1: np.ndarray,
    dense_nll: np.ndarray | None,
    oasis_nll: np.ndarray | None,
    delta_nll: np.ndarray | None,
) -> BucketStats:
    n = int(kl.size)
    if n == 0:
        return BucketStats(
            name=name,
            start=start,
            end=end,
            count=0,
            mean_kl=None,
            median_kl=None,
            p95_kl=None,
            p99_kl=None,
            max_kl=None,
            top1_agreement=None,
        )
    return BucketStats(
        name=name,
        start=start,
        end=end,
        count=n,
        mean_kl=float(np.mean(kl)),
        median_kl=float(np.median(kl)),
        p95_kl=float(np.quantile(kl, 0.95)),
        p99_kl=float(np.quantile(kl, 0.99)),
        max_kl=float(np.max(kl)),
        top1_agreement=float(np.mean(top1)),
        mean_dense_nll=float(np.mean(dense_nll)) if dense_nll is not None else None,
        mean_oasis_nll=float(np.mean(oasis_nll)) if oasis_nll is not None else None,
        mean_delta_nll=float(np.mean(delta_nll)) if delta_nll is not None else None,
    )


def summarize_kl_arrays(
    kl: np.ndarray,
    top1_agree: np.ndarray,
    *,
    dense_nll: np.ndarray | None = None,
    oasis_nll: np.ndarray | None = None,
    delta_nll: np.ndarray | None = None,
    think_end_pos: int | None = None,
    buckets: Sequence[tuple[str, int, int | None]] = DEFAULT_POSITION_BUCKETS,
    include_overflow: bool = True,
    keep_per_position: bool = False,
    metadata: dict[str, Any] | None = None,
) -> KLTraceReport:
    """Bucket per-position KL metrics into position intervals and think/answer segments."""
    kl_arr = np.asarray(kl, dtype=np.float64)
    t1_arr = np.asarray(top1_agree, dtype=np.float64)
    if kl_arr.ndim != 1 or t1_arr.shape != kl_arr.shape:
        raise ValueError("kl and top1_agree must be equal-length 1D arrays")
    n = int(kl_arr.size)

    bucket_specs = list(buckets)
    if include_overflow and n > 0:
        max_end = max((b[2] for b in bucket_specs if b[2] is not None), default=0)
        if n > max_end and all(b[2] is not None for b in bucket_specs):
            bucket_specs.append((f"{max_end}+", max_end, None))

    bucket_map: dict[str, BucketStats] = {}
    for b_name, start, end in bucket_specs:
        hi = n if end is None else min(n, end)
        lo = min(n, max(0, start))
        sl = slice(lo, hi)
        bucket_map[b_name] = _summarize_slice(
            b_name,
            start,
            end,
            kl_arr[sl],
            t1_arr[sl],
            dense_nll[sl] if dense_nll is not None else None,
            oasis_nll[sl] if oasis_nll is not None else None,
            delta_nll[sl] if delta_nll is not None else None,
        )

    segments: dict[str, BucketStats] = {}
    if think_end_pos is not None:
        cut = max(0, min(n, int(think_end_pos)))
        segments["think"] = _summarize_slice(
            "think",
            0,
            cut,
            kl_arr[:cut],
            t1_arr[:cut],
            dense_nll[:cut] if dense_nll is not None else None,
            oasis_nll[:cut] if oasis_nll is not None else None,
            delta_nll[:cut] if delta_nll is not None else None,
        )
        segments["answer"] = _summarize_slice(
            "answer",
            cut,
            n,
            kl_arr[cut:],
            t1_arr[cut:],
            dense_nll[cut:] if dense_nll is not None else None,
            oasis_nll[cut:] if oasis_nll is not None else None,
            delta_nll[cut:] if delta_nll is not None else None,
        )

    overall = _summarize_slice("all", 0, n, kl_arr, t1_arr, dense_nll, oasis_nll, delta_nll)
    return KLTraceReport(
        direction="KL(dense || oasis)",
        n_positions=n,
        overall=overall,
        buckets=bucket_map,
        segments=segments,
        think_end_pos=think_end_pos,
        per_position_kl=kl_arr.tolist() if keep_per_position else [],
        per_position_dense_nll=dense_nll.tolist() if (keep_per_position and dense_nll is not None) else [],
        per_position_oasis_nll=oasis_nll.tolist() if (keep_per_position and oasis_nll is not None) else [],
        metadata=metadata or {},
    )


def compute_kl_curve(
    dense_logits: torch.Tensor | np.ndarray,
    oasis_logits: torch.Tensor | np.ndarray,
    *,
    target_ids: torch.Tensor | np.ndarray | Sequence[int] | None = None,
    think_end_pos: int | None = None,
    buckets: Sequence[tuple[str, int, int | None]] = DEFAULT_POSITION_BUCKETS,
    include_overflow: bool = True,
    keep_per_position: bool = False,
    metadata: dict[str, Any] | None = None,
) -> KLTraceReport:
    """Compute full per-position KL curve and position-bucket summary."""
    step = compute_step_kl_metrics(dense_logits, oasis_logits, target_ids=target_ids)
    return summarize_kl_arrays(
        step["kl"],
        step["top1_agree"],
        dense_nll=step.get("dense_nll"),
        oasis_nll=step.get("oasis_nll"),
        delta_nll=step.get("delta_nll"),
        think_end_pos=think_end_pos,
        buckets=buckets,
        include_overflow=include_overflow,
        keep_per_position=keep_per_position,
        metadata=metadata,
    )


def compute_kl_curve_streamed(
    chunk_iter: Iterable[tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, Any | None]],
    *,
    think_end_pos: int | None = None,
    buckets: Sequence[tuple[str, int, int | None]] = DEFAULT_POSITION_BUCKETS,
    include_overflow: bool = True,
    keep_per_position: bool = False,
    metadata: dict[str, Any] | None = None,
) -> KLTraceReport:
    """Streamed/chunked KL computation so `[T, V]` full-vocab tensors never need to sit in RAM.

    Each element of `chunk_iter` yields `(dense_logits_chunk, oasis_logits_chunk, target_ids_chunk_or_None)`.
    Produces bit-for-bit identical results to `compute_kl_curve`.
    """
    kl_parts: list[np.ndarray] = []
    t1_parts: list[np.ndarray] = []
    dnll_parts: list[np.ndarray] = []
    onll_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    saw_targets: bool | None = None

    for d_chunk, o_chunk, t_chunk in chunk_iter:
        has_t = t_chunk is not None
        if saw_targets is None:
            saw_targets = has_t
        elif saw_targets != has_t:
            raise ValueError("All chunks must consistently provide or omit target_ids")
        step = compute_step_kl_metrics(d_chunk, o_chunk, target_ids=t_chunk)
        kl_parts.append(step["kl"])
        t1_parts.append(step["top1_agree"])
        if has_t:
            dnll_parts.append(step["dense_nll"])
            onll_parts.append(step["oasis_nll"])
            delta_parts.append(step["delta_nll"])

    if not kl_parts:
        raise ValueError("chunk_iter yielded zero chunks")

    return summarize_kl_arrays(
        np.concatenate(kl_parts, axis=0),
        np.concatenate(t1_parts, axis=0),
        dense_nll=np.concatenate(dnll_parts, axis=0) if dnll_parts else None,
        oasis_nll=np.concatenate(onll_parts, axis=0) if onll_parts else None,
        delta_nll=np.concatenate(delta_parts, axis=0) if delta_parts else None,
        think_end_pos=think_end_pos,
        buckets=buckets,
        include_overflow=include_overflow,
        keep_per_position=keep_per_position,
        metadata=metadata,
    )


def _as_1row_logits(x: torch.Tensor | np.ndarray, name: str) -> np.ndarray:
    arr = _to_float64_array(x)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr
    raise ValueError(f"{name} must have shape [V] or [1, V], got {arr.shape}")


def teacher_force_trace(
    dense_initial_logits: torch.Tensor | np.ndarray,
    oasis_initial_logits: torch.Tensor | np.ndarray,
    dense_forward_fn: Callable[[Sequence[int]], torch.Tensor | np.ndarray],
    oasis_forward_fn: Callable[[Sequence[int]], torch.Tensor | np.ndarray],
    generated_ids: Sequence[int],
    *,
    chunk_size: int = 64,
    think_end_pos: int | None = None,
    buckets: Sequence[tuple[str, int, int | None]] = DEFAULT_POSITION_BUCKETS,
    keep_per_position: bool = False,
    metadata: dict[str, Any] | None = None,
) -> KLTraceReport:
    """Explicitly shift-aligned causal teacher-forcing over `generated_ids` (#8).

    Contract (matches standard causal LM `model(input_ids).logits` with zero off-by-one ambiguity):
      - `dense_initial_logits` / `oasis_initial_logits`: shape `[V]` (or `[1, V]`) logits produced
        at the **last prompt position** after prefill; these predict `generated_ids[0]`.
      - `dense_forward_fn(token_chunk)` / `oasis_forward_fn(token_chunk)`: consumes `token_chunk`
        (length `K`) and returns causal next-token logits of shape `[K, V]` where row `j` predicts
        the token immediately AFTER `token_chunk[j]`.
      - Internally, for each chunk `token_chunk[0..K-1]`, the aligned prediction logits are:
            `pred_logits = concat([carry_logits, chunk_logits[:-1]], axis=0)`  (shape `[K, V]`)
        and `carry_logits = chunk_logits[-1:]` carries forward to predict the next chunk's first token!
      - If `len(generated_ids) == 1`, `forward_fn` does not even need to be called (only
        `initial_logits` is needed to score `generated_ids[0]`).
    """
    gen_list = [int(t) for t in generated_ids]
    if not gen_list:
        raise ValueError("generated_ids must be non-empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    d_carry = _as_1row_logits(dense_initial_logits, "dense_initial_logits")
    o_carry = _as_1row_logits(oasis_initial_logits, "oasis_initial_logits")
    if d_carry.shape != o_carry.shape:
        raise ValueError(f"Initial logit shapes differ: dense={d_carry.shape}, oasis={o_carry.shape}")

    def _chunks():
        nonlocal d_carry, o_carry
        n = len(gen_list)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            targets = gen_list[start:end]
            k = len(targets)
            # We only need next-token logits for tokens that precede another generated token.
            # On the final chunk, feeding targets[:-1] suffices (or feeding full targets and slicing [:-1]).
            is_last = end == n
            if is_last and k == 1:
                yield d_carry, o_carry, targets
                break

            feed = targets[:-1] if is_last else targets
            d_raw = _to_float64_array(dense_forward_fn(feed))
            o_raw = _to_float64_array(oasis_forward_fn(feed))
            if d_raw.ndim == 1:
                d_raw = d_raw[None, :]
            if o_raw.ndim == 1:
                o_raw = o_raw[None, :]
            if d_raw.shape[0] != len(feed) or o_raw.shape[0] != len(feed):
                raise ValueError(
                    f"forward_fn returned wrong length: expected {len(feed)}, "
                    f"got dense={d_raw.shape}, oasis={o_raw.shape}"
                )

            if is_last:
                # feed has length k-1; concat([carry (1), d_raw (k-1)]) -> [k, V]
                d_pred = np.concatenate([d_carry, d_raw], axis=0)
                o_pred = np.concatenate([o_carry, o_raw], axis=0)
            else:
                # feed has length k; concat([carry (1), d_raw[:-1] (k-1)]) -> [k, V], carry = d_raw[-1:]
                d_pred = np.concatenate([d_carry, d_raw[:-1]], axis=0) if k > 1 else d_carry
                o_pred = np.concatenate([o_carry, o_raw[:-1]], axis=0) if k > 1 else o_carry
                d_carry = d_raw[-1:]
                o_carry = o_raw[-1:]

            yield d_pred, o_pred, targets

    return compute_kl_curve_streamed(
        _chunks(),
        think_end_pos=think_end_pos,
        buckets=buckets,
        keep_per_position=keep_per_position,
        metadata=metadata,
    )


def aggregate_kl_curves(
    reports: Sequence[KLTraceReport],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate multiple trace KL reports with per-bucket mean + 95% bootstrap CI."""
    if not reports:
        raise ValueError("aggregate_kl_curves requires at least one report")

    bucket_names: list[str] = []
    for r in reports:
        for bname in r.buckets:
            if bname not in bucket_names:
                bucket_names.append(bname)

    agg_buckets: dict[str, Any] = {}
    for bname in bucket_names:
        means = [
            r.buckets[bname].mean_kl
            for r in reports
            if bname in r.buckets and r.buckets[bname].count > 0 and r.buckets[bname].mean_kl is not None
        ]
        p99s = [
            r.buckets[bname].p99_kl
            for r in reports
            if bname in r.buckets and r.buckets[bname].count > 0 and r.buckets[bname].p99_kl is not None
        ]
        t1s = [
            r.buckets[bname].top1_agreement
            for r in reports
            if bname in r.buckets and r.buckets[bname].count > 0 and r.buckets[bname].top1_agreement is not None
        ]
        total_pos = sum(r.buckets[bname].count for r in reports if bname in r.buckets)
        if not means:
            agg_buckets[bname] = {"n_traces": 0, "total_positions": 0, "mean_kl": None}
            continue
        ci = bootstrap_ci(means, stat="mean", n_resamples=n_resamples, seed=seed)
        agg_buckets[bname] = {
            "n_traces": len(means),
            "total_positions": total_pos,
            "mean_kl": ci["point"],
            "mean_kl_ci_low": ci["ci_low"],
            "mean_kl_ci_high": ci["ci_high"],
            "mean_p99_kl": float(np.mean(p99s)),
            "mean_top1_agreement": float(np.mean(t1s)),
        }

    overall_means = [r.overall.mean_kl for r in reports if r.overall.mean_kl is not None]
    overall_ci = bootstrap_ci(overall_means, stat="mean", n_resamples=n_resamples, seed=seed)
    return {
        "direction": "KL(dense || oasis)",
        "n_traces": len(reports),
        "total_positions": sum(r.n_positions for r in reports),
        "overall_mean_kl": overall_ci["point"],
        "overall_ci_low": overall_ci["ci_low"],
        "overall_ci_high": overall_ci["ci_high"],
        "buckets": agg_buckets,
    }


def format_kl_curve_markdown(report_or_agg: KLTraceReport | dict[str, Any]) -> str:
    """Render a single trace or aggregated KL-by-position table in Markdown."""
    if isinstance(report_or_agg, KLTraceReport):
        lines = [
            f"| Position Bucket | Count | Mean {report_or_agg.direction} | p95 | p99 | Top-1 Agree |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for bname, bs in report_or_agg.buckets.items():
            if bs.count == 0:
                lines.append(f"| {bname} | 0 | — | — | — | — |")
            else:
                lines.append(
                    f"| {bname} | {bs.count} | {bs.mean_kl:.6f} | {bs.p95_kl:.6f} | "
                    f"{bs.p99_kl:.6f} | {bs.top1_agreement * 100:.2f}% |"
                )
        return "\n".join(lines)

    lines = [
        f"| Position Bucket | Traces | Positions | Mean {report_or_agg['direction']} (95% CI) | Mean p99 | Top-1 Agree |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, info in report_or_agg["buckets"].items():
        if info["n_traces"] == 0:
            lines.append(f"| {bname} | 0 | 0 | — | — | — |")
        else:
            lines.append(
                f"| {bname} | {info['n_traces']} | {info['total_positions']} | "
                f"{info['mean_kl']:.6f} [{info['mean_kl_ci_low']:.6f}, {info['mean_kl_ci_high']:.6f}] | "
                f"{info['mean_p99_kl']:.6f} | {info['mean_top1_agreement'] * 100:.2f}% |"
            )
    return "\n".join(lines)


def save_kl_report(path: str | Path, report: KLTraceReport, include_per_position: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(include_per_position=include_per_position), indent=2), encoding="utf-8")
    return p


__all__ = [
    "BucketStats",
    "DEFAULT_POSITION_BUCKETS",
    "KLTraceReport",
    "OVERFLOW_BUCKET",
    "aggregate_kl_curves",
    "compute_kl_curve",
    "compute_kl_curve_streamed",
    "compute_step_kl_metrics",
    "format_kl_curve_markdown",
    "save_kl_report",
    "summarize_kl_arrays",
    "teacher_force_trace",
]
