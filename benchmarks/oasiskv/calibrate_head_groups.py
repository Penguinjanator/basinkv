#!/usr/bin/env python3
"""Offline KV-head retrieval vs local calibration script for OasisKV 2-group W_h.

Profiles per-(layer, kv_head) long-range retrieval attention mass on synthetic needle
prompts (or in fast zero-download `--synthetic-smoke` mode using PyTorch attention
tensors) and writes a compact JSON `HeadGroupPlan` with uint64 per-layer bitmasks
ready for OasisKV / llama.cpp.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

# Ensure `src/` is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from oasiskv.head_allocation import (  # noqa: E402
    HeadGroupPlan,
    auto_window_size,
    plan_two_group_allocation,
)


def compute_retrieval_mass_from_attn(
    attn_probs: torch.Tensor,
    n_kv_heads: int,
    sink_tokens: int,
    local_window: int,
    gqa_reduce: str = "max",
) -> np.ndarray:
    """Compute per-KV-head non-sink, non-local attention mass for one layer.

    Args:
        attn_probs: Attention probabilities of shape `(H_q, Q_obs, S)` (or `(B, H_q, Q_obs, S)`).
        n_kv_heads: Number of KV heads `H_kv` dividing `H_q`.
        sink_tokens: Leading sink prefix excluded from retrieval mass.
        local_window: Trailing local window excluded from retrieval mass.
        gqa_reduce: How to aggregate across the `G = H_q // H_kv` query heads per KV head
            (`"max"` or `"mean"`).

    Returns:
        1D float64 numpy array of shape `(n_kv_heads,)` with mean retrieval attention mass
        over `[sink_tokens, S - local_window)`.
    """
    if attn_probs.ndim == 4:
        probs = attn_probs.mean(dim=0)
    elif attn_probs.ndim == 3:
        probs = attn_probs
    else:
        raise ValueError(f"Expected 3D or 4D attn_probs, got shape {tuple(attn_probs.shape)}")

    h_q, _q_obs, seq_len = probs.shape
    if h_q % n_kv_heads != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by n_kv_heads ({n_kv_heads})")
    group_size = h_q // n_kv_heads

    mid_start = max(0, min(sink_tokens, seq_len))
    mid_end = max(mid_start, seq_len - max(0, local_window))
    if mid_end <= mid_start:
        return np.zeros((n_kv_heads,), dtype=np.float64)

    # Sum probability mass placed on non-sink, non-local tokens, averaged across observation queries
    per_q_head = probs[:, :, mid_start:mid_end].sum(dim=-1).mean(dim=-1)  # (H_q,)
    grouped = per_q_head.view(n_kv_heads, group_size)
    if gqa_reduce == "max":
        kv_mass = grouped.max(dim=-1).values
    elif gqa_reduce == "mean":
        kv_mass = grouped.mean(dim=-1)
    else:
        raise ValueError(f"Unsupported gqa_reduce={gqa_reduce!r}; expected 'max' or 'mean'")
    return kv_mass.detach().cpu().to(torch.float64).numpy()


def profile_synthetic_attention_scores(
    n_layers: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int = 64,
    seq_len: int = 1024,
    obs_tokens: int = 16,
    sink_tokens: int = 64,
    local_window: int = 256,
    planted_retrieval_fraction: float = 0.30,
    per_layer_uniform_truth: bool = True,
    seed: int = 2026,
) -> tuple[np.ndarray, list[list[int]]]:
    """Synthesize realistic needle-in-a-haystack Q/K attention tensors and profile KV heads.

    Returns `(scores, ground_truth_mask)` where `scores` has shape `(n_layers, n_kv_heads)`
    and `ground_truth_mask` indicates which `(layer, kv_head)` pairs were planted as retrieval heads.
    """
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    if seq_len <= sink_tokens + local_window + obs_tokens:
        raise ValueError(
            f"seq_len ({seq_len}) must exceed sink_tokens + local_window + obs_tokens "
            f"({sink_tokens + local_window + obs_tokens})"
        )

    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    group_size = n_q_heads // n_kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    ground_truth = [[0 for _ in range(n_kv_heads)] for _ in range(n_layers)]
    if per_layer_uniform_truth:
        k_ret = min(
            n_kv_heads,
            max(1, int(math.floor(n_kv_heads * planted_retrieval_fraction + 0.5))),
        )
        for l_idx in range(n_layers):
            chosen = rng.choice(n_kv_heads, size=k_ret, replace=False)
            for h in chosen:
                ground_truth[l_idx][int(h)] = 1
    else:
        total = n_layers * n_kv_heads
        k_ret = min(total, max(1, int(math.floor(total * planted_retrieval_fraction + 0.5))))
        chosen_flat = rng.choice(total, size=k_ret, replace=False)
        for idx in chosen_flat:
            ground_truth[int(idx) // n_kv_heads][int(idx) % n_kv_heads] = 1

    needle_pos = sink_tokens + (seq_len - sink_tokens - local_window) // 2
    scores = np.zeros((n_layers, n_kv_heads), dtype=np.float64)

    with torch.no_grad():
        for l_idx in range(n_layers):
            k = torch.randn((n_kv_heads, seq_len, head_dim), generator=gen) * 0.35
            q = torch.randn((n_q_heads, obs_tokens, head_dim), generator=gen) * 0.35

            for h in range(n_kv_heads):
                anchor = torch.randn((head_dim,), generator=gen)
                anchor = anchor / anchor.norm().clamp_min(1e-6)
                q_slice = slice(h * group_size, (h + 1) * group_size)

                if ground_truth[l_idx][h] == 1:
                    # Retrieval head: query aligns strongly with planted mid-context needle block
                    needle_dir = torch.randn((head_dim,), generator=gen)
                    needle_dir = needle_dir / needle_dir.norm().clamp_min(1e-6)
                    k[h, needle_pos : needle_pos + 8, :] += 3.8 * needle_dir
                    k[h, :4, :] += 1.0 * anchor
                    q[q_slice, :, :] += 3.6 * needle_dir
                else:
                    # Local/sink head: query aligns with initial sinks and trailing local tokens
                    local_dir = torch.randn((head_dim,), generator=gen)
                    local_dir = local_dir / local_dir.norm().clamp_min(1e-6)
                    k[h, : min(8, sink_tokens), :] += 3.2 * anchor
                    k[h, seq_len - min(32, local_window) :, :] += 3.4 * local_dir
                    q[q_slice, :, :] += 2.6 * anchor + 3.0 * local_dir

            # Expand KV heads to GQA query heads and compute exact softmax attention
            k_exp = k.repeat_interleave(group_size, dim=0)  # (H_q, S, D)
            logits = torch.matmul(q, k_exp.transpose(-1, -2)) * scale  # (H_q, Q_obs, S)
            probs = torch.softmax(logits, dim=-1)
            scores[l_idx] = compute_retrieval_mass_from_attn(
                probs,
                n_kv_heads=n_kv_heads,
                sink_tokens=sink_tokens,
                local_window=local_window,
                gqa_reduce="max",
            )

    return scores, ground_truth


def _build_needle_prompt(haystack_words: int, needle_depth: float, passkey: str) -> str:
    filler = "The archival ledger records routine municipal maintenance and seasonal inventory notes. "
    units = max(16, haystack_words // 11)
    needle_idx = max(1, min(units - 1, int(round(units * needle_depth))))
    needle = f"IMPORTANT RECORD: The verification passkey is {passkey}. Remember {passkey}. "
    parts = [filler] * needle_idx + [needle] + [filler] * (units - needle_idx)
    return (
        "".join(parts)
        + "\nQuestion: What is the exact verification passkey recorded above?\nAnswer:"
    )


def profile_hf_model_attention_scores(
    model_name: str,
    n_prompts: int = 3,
    haystack_words: int = 1200,
    obs_tokens: int = 16,
    sink_tokens: int = 64,
    local_window: int = 256,
    device: str = "cpu",
) -> tuple[np.ndarray, int, int]:
    """Profile real HuggingFace model KV heads via eager attention mass on needle prompts."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation="eager",
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
    ).to(device)
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    depths = np.linspace(0.20, 0.80, num=max(1, n_prompts))
    accum = np.zeros((n_layers, n_kv_heads), dtype=np.float64)

    with torch.no_grad():
        for idx, depth in enumerate(depths):
            prompt = _build_needle_prompt(
                haystack_words=haystack_words,
                needle_depth=float(depth),
                passkey=f"OASIS-{104729 + idx * 97}",
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            out = model(**inputs, output_attentions=True, use_cache=False)
            attns = out.attentions
            for l_idx, layer_attn in enumerate(attns):
                # layer_attn: (1, H_q, S, S) -> inspect final `obs_tokens` query rows
                obs_slice = layer_attn[:, :, -obs_tokens:, :]
                accum[l_idx] += compute_retrieval_mass_from_attn(
                    obs_slice,
                    n_kv_heads=n_kv_heads,
                    sink_tokens=sink_tokens,
                    local_window=local_window,
                    gqa_reduce="max",
                )

    accum /= float(len(depths))
    return accum, n_layers, n_kv_heads


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate 2-group retrieval vs local-only KV head masks for OasisKV."
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run zero-download synthetic PyTorch needle attention profiling.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HuggingFace model ID or local path (ignored when --synthetic-smoke is set).",
    )
    parser.add_argument("--n-layers", type=int, default=36, help="Full-attention layer count (synthetic mode).")
    parser.add_argument("--n-total-layers", type=int, default=None, help="Total layer count for auto window sizing.")
    parser.add_argument("--n-q-heads", type=int, default=32, help="Query head count (synthetic mode).")
    parser.add_argument("--n-kv-heads", type=int, default=8, help="KV head count (synthetic mode).")
    parser.add_argument("--seq-len", type=int, default=1024, help="Synthetic prompt length.")
    parser.add_argument("--sink-tokens", type=int, default=64, help="Sink prefix excluded from retrieval score.")
    parser.add_argument(
        "--baseline-window",
        type=int,
        default=2048,
        help="Baseline uniform hot-slab window in tokens (0 = principled auto_window_size).",
    )
    parser.add_argument("--local-window", type=int, default=256, help="Local-only KV head window in tokens.")
    parser.add_argument(
        "--retrieval-fraction",
        type=float,
        default=0.30,
        help="Target fraction of KV heads assigned to the retrieval group.",
    )
    parser.add_argument("--block-size", type=int, default=16, help="Block alignment in tokens.")
    parser.add_argument(
        "--per-layer-uniform",
        action="store_true",
        help="Select an equal number of retrieval heads per layer (rectangular FA friendly).",
    )
    parser.add_argument("--include-scores", action="store_true", help="Include raw per-head scores in JSON output.")
    parser.add_argument("--seed", type=int, default=2026, help="RNG seed for synthetic profiling.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for HF model profiling.")
    parser.add_argument("--n-prompts", type=int, default=3, help="Number of needle prompts (HF mode).")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (stdout if omitted).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.synthetic_smoke:
        scores, _truth = profile_synthetic_attention_scores(
            n_layers=args.n_layers,
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            seq_len=args.seq_len,
            sink_tokens=args.sink_tokens,
            local_window=args.local_window,
            planted_retrieval_fraction=args.retrieval_fraction,
            per_layer_uniform_truth=args.per_layer_uniform,
            seed=args.seed,
        )
        n_layers = args.n_layers
        n_kv_heads = args.n_kv_heads
    else:
        if not args.model:
            raise SystemExit("error: pass --synthetic-smoke or --model <hf_model_or_path>")
        scores, n_layers, n_kv_heads = profile_hf_model_attention_scores(
            model_name=args.model,
            n_prompts=args.n_prompts,
            sink_tokens=args.sink_tokens,
            local_window=args.local_window,
            device=args.device,
        )

    n_total = args.n_total_layers if args.n_total_layers is not None else n_layers
    baseline_window = (
        auto_window_size(n_layers, n_total)
        if args.baseline_window == 0
        else args.baseline_window
    )

    plan: HeadGroupPlan = plan_two_group_allocation(
        retrieval_scores=scores,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        baseline_window=baseline_window,
        local_window=args.local_window,
        retrieval_fraction=args.retrieval_fraction,
        block_size=args.block_size,
        per_layer_uniform=args.per_layer_uniform,
    )

    json_str = plan.to_json(include_scores=args.include_scores)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_str + "\n", encoding="utf-8")
        print(
            f"[OasisKV] Wrote HeadGroupPlan -> {args.output} "
            f"(layers={plan.n_layers}, H_kv={plan.n_kv_heads}, "
            f"ret={plan.n_retrieval_heads}/{plan.total_heads}, "
            f"W_ret={plan.w_ret}, W_loc={plan.local_window}, "
            f"projected_compact_vram_ratio={plan.vram_ratio:.4f}, "
            f"projected_idx_red={plan.index_reduction_ratio:.2%}, "
            f"projected_pcie_red={plan.pcie_reduction_ratio:.2%})"
        )
    else:
        print(json_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
