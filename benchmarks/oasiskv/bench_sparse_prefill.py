"""SphereIndex block-sparse prefill + `__dp4a` scoring benchmark.

Part A - SphereIndex scoring: `__dp4a` INT8-query kernel vs FP32 kernel at `B=16 x 64K` tokens/request
  (Qwen3.8-27B full-attention geometry: H_q=24, H_kv=4, D=256, rope 64, block 16), for `q_toks` 1 (decode) and
  4 (MTP verify). Reports us/layer, effective index GB/s, speedup, and dp4a-vs-FP32 cosine / Top-K overlap.

Part B - block-sparse vs dense streaming prefill at 64K..1M (chunk 8192, default `SparsePrefillConfig`):
  - measured: last-chunk selection latency (query-block scoring + union/Top-K), union size, PCIe and attention
    reduction ratios from `select_sparse_prefill_blocks` telemetry;
  - modeled whole-prefill H2D traffic per layer (dense streams every prior token for every chunk; sparse fetches
    at most sink + local + union budget per chunk) and H2D time at `--pcie-gbps`;
  - optional `--measure-attn` (GPU): prior+chunk attention time with dense prior keys vs the gathered union
    (union-level SDPA, an upper bound on what a per-query-block BSR kernel would cost).

Synthetic random SphereIndex data is the worst case for union overlap (real attention concentrates more).

Run (GPU box):   .venv/bin/python benchmarks/oasiskv/bench_sparse_prefill.py --out results.json
Run (laptop):    .venv/bin/python benchmarks/oasiskv/bench_sparse_prefill.py --cpu-smoke
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from oasiskv.sparse_prefill import SparsePrefillConfig, select_sparse_prefill_blocks  # noqa: E402
from oasiskv.sphere_index_cuda import (  # noqa: E402
    make_randomized_wht_signs,
    sphere_index_bytes_per_block,
    sphere_score_blocks_batched,
    sphere_score_blocks_dp4a,
)


def _timeit(fn, dev: torch.device, warmup: int, iters: int) -> float:
    """Mean microseconds per call (CUDA events on GPU, perf_counter on CPU)."""
    for _ in range(warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize(dev)
        return e0.elapsed_time(e1) * 1000.0 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e6 / iters


def _random_index(r: int, h_kv: int, m: int, d: int, dev: torch.device, gen: torch.Generator):
    lo = torch.randint(1, 16, (r, h_kv, m, d // 2), generator=gen, dtype=torch.uint8)
    hi = torch.randint(1, 16, (r, h_kv, m, d // 2), generator=gen, dtype=torch.uint8)
    packed = (lo | (hi << 4)).to(dev)
    scale = (torch.rand((r, h_kv, m), generator=gen) * 0.1 + 0.01).to(dev)
    radii = (torch.rand((r, h_kv, m, 2), generator=gen) * 2.0).half().to(dev)
    return packed, scale, radii


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-30))


def _topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    ia = torch.topk(a, k, dim=-1).indices.reshape(-1, k)
    ib = torch.topk(b, k, dim=-1).indices.reshape(-1, k)
    hit = (ia.unsqueeze(-1) == ib.unsqueeze(-2)).any(dim=-1).sum().item()
    return hit / ia.numel()


def bench_scoring(args: argparse.Namespace, dev: torch.device) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(0)
    m = args.score_tokens // args.block
    packed, scale, radii = _random_index(args.batch, args.h_kv, m, args.head_dim, dev, gen)
    signs = make_randomized_wht_signs(args.head_dim, device=dev)
    rows = torch.arange(args.batch, dtype=torch.int32, device=dev)
    nv = torch.full((args.batch,), m, dtype=torch.int32, device=dev)
    out32 = torch.empty((args.batch, args.h_kv, m), dtype=torch.float32, device=dev)
    out8 = torch.empty_like(out32)
    bpb = sphere_index_bytes_per_block(args.head_dim)
    results = []
    for q_toks in (1, 4):
        q = torch.randn((args.batch, q_toks, args.h_q, args.head_dim), generator=gen).to(dev, args.dtype)

        def run32() -> None:
            sphere_score_blocks_batched(q, packed, scale, radii, signs, rows, nv, args.rope_dim, out_scores=out32)

        def run8() -> None:
            sphere_score_blocks_dp4a(q, packed, scale, radii, signs, nv, args.rope_dim, out_scores=out8,
                                     row_ids=rows)

        us32 = _timeit(run32, dev, args.warmup, args.iters)
        us8 = _timeit(run8, dev, args.warmup, args.iters)
        run32()
        run8()
        idx_bytes = args.batch * args.h_kv * m * (bpb + 4)
        row = {
            "batch": args.batch,
            "tokens_per_req": args.score_tokens,
            "q_toks": q_toks,
            "fp32_us_per_layer": us32,
            "dp4a_us_per_layer": us8,
            "speedup": us32 / max(us8, 1e-9),
            "fp32_gbps": idx_bytes / 1e9 / max(us32 * 1e-6, 1e-12),
            "dp4a_gbps": idx_bytes / 1e9 / max(us8 * 1e-6, 1e-12),
            "cosine": _cosine(out8, out32),
            "topk_overlap_m_div_8": _topk_overlap(out8, out32, max(1, m // 8)),
        }
        results.append(row)
        print(
            f"[score] B={args.batch} x {args.score_tokens // 1024}K q_toks={q_toks}: "
            f"FP32 {us32:9.1f} us  dp4a {us8:9.1f} us  ({row['speedup']:.2f}x)  "
            f"cos={row['cosine']:.6f} overlap={row['topk_overlap_m_div_8']:.4f}"
        )
    return results


def _attn_time_us(q: torch.Tensor, k_prior: torch.Tensor, v_prior: torch.Tensor, k_c: torch.Tensor,
                  v_c: torch.Tensor, dev: torch.device, iters: int) -> float:
    """Prior (non-causal) + chunk (causal) SDPA time; LSE merge cost is identical for dense and sparse."""
    qh = q.transpose(0, 1).unsqueeze(0)
    kp, vp = k_prior.transpose(0, 1).unsqueeze(0), v_prior.transpose(0, 1).unsqueeze(0)
    kc, vc = k_c.transpose(0, 1).unsqueeze(0), v_c.transpose(0, 1).unsqueeze(0)

    def run() -> None:
        F.scaled_dot_product_attention(qh, kp, vp, enable_gqa=True)
        F.scaled_dot_product_attention(qh, kc, vc, is_causal=True, enable_gqa=True)

    return _timeit(run, dev, 1, iters)


def bench_prefill(args: argparse.Namespace, dev: torch.device) -> list[dict[str, Any]]:
    gen = torch.Generator().manual_seed(1)
    cfg = SparsePrefillConfig(
        enabled=True,
        q_block_size=args.q_block,
        sink_tokens=args.sink,
        local_window=args.local,
        topk_tokens=args.topk,
        dense_first_n_layers=0,
        min_context_for_sparse=args.min_context,
        use_dp4a=not args.no_dp4a,
    )
    signs = make_randomized_wht_signs(args.head_dim, device=dev)
    slab_bytes_per_tok = 2 * args.h_kv * (args.head_dim + 4)  # INT8 K + V with one FP32 scale per token-head
    budget = args.sink + args.local + cfg.resolved_union_topk_tokens
    results = []
    for S in args.contexts:
        chunk = args.chunk
        prior = S - chunk
        m = (prior + args.block - 1) // args.block
        packed, scale, radii = _random_index(1, args.h_kv, m, args.head_dim, dev, gen)
        q = torch.randn((chunk, args.h_q, args.head_dim), generator=gen).to(dev, args.dtype)

        def select():
            return select_sparse_prefill_blocks(
                q, packed[0], scale[0], radii[0], prior, args.block, cfg, signs=signs, rope_dim=args.rope_dim,
            )

        sel_us = _timeit(select, dev, 1, max(1, args.iters // 10))
        sel = select()
        tel = sel.telemetry

        chunk_priors = list(range(0, S, chunk))[: math.ceil(S / chunk)]
        dense_tok = sum(chunk_priors)
        sparse_tok = sum(p if cfg.dense_reason(None, p) is not None else min(p, budget) for p in chunk_priors)
        row: dict[str, Any] = {
            "context": S,
            "last_chunk_prior": prior,
            "select_ms_per_layer_chunk": sel_us / 1000.0,
            "union_tokens_last_chunk": tel["union_tokens"],
            "pcie_reduction_last_chunk": tel["pcie_reduction_ratio"],
            "attn_flop_reduction_last_chunk": tel["attn_flop_reduction_ratio"],
            "dense_h2d_gb_per_layer": dense_tok * slab_bytes_per_tok / 1e9,
            "sparse_h2d_gb_per_layer_upper": sparse_tok * slab_bytes_per_tok / 1e9,
            "h2d_reduction_whole_prefill": 1.0 - sparse_tok / max(dense_tok, 1),
            "dense_h2d_s_per_layer": dense_tok * slab_bytes_per_tok / (args.pcie_gbps * 1e9),
            "sparse_h2d_s_per_layer_upper": sparse_tok * slab_bytes_per_tok / (args.pcie_gbps * 1e9),
        }
        if args.measure_attn and dev.type == "cuda":
            k = torch.randn((prior + chunk, args.h_kv, args.head_dim), device=dev, dtype=args.dtype)
            v = torch.randn_like(k)
            runs = sel.token_runs()
            k_u = torch.cat([k[s : s + n] for s, n in runs]) if runs else k[:0]
            v_u = torch.cat([v[s : s + n] for s, n in runs]) if runs else v[:0]
            dense_us = _attn_time_us(q, k[:prior], v[:prior], k[prior:], v[prior:], dev, args.attn_iters)
            sparse_us = _attn_time_us(q, k_u, v_u, k[prior:], v[prior:], dev, args.attn_iters)
            row.update({
                "attn_dense_ms_last_chunk": dense_us / 1000.0,
                "attn_union_ms_last_chunk": sparse_us / 1000.0,
                "attn_speedup_last_chunk": dense_us / max(sparse_us, 1e-9),
            })
            del k, v, k_u, v_u
        results.append(row)
        extra = (
            f"  attn {row['attn_dense_ms_last_chunk']:.2f} -> {row['attn_union_ms_last_chunk']:.2f} ms"
            if "attn_dense_ms_last_chunk" in row else ""
        )
        print(
            f"[prefill] S={S // 1024:5d}K: select {row['select_ms_per_layer_chunk']:8.2f} ms  "
            f"union {tel['union_tokens']:7d}/{prior} tok  PCIe(last) -{100 * tel['pcie_reduction_ratio']:.1f}%  "
            f"H2D/layer {row['dense_h2d_gb_per_layer']:.2f} -> <= {row['sparse_h2d_gb_per_layer_upper']:.2f} GB "
            f"(-{100 * row['h2d_reduction_whole_prefill']:.1f}%)  attn pairs(last) "
            f"-{100 * tel['attn_flop_reduction_ratio']:.1f}%{extra}"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu-smoke", action="store_true", help="tiny sizes on CPU (PyTorch reference paths)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--score-tokens", type=int, default=65536)
    ap.add_argument("--h-q", type=int, default=24)
    ap.add_argument("--h-kv", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--rope-dim", type=int, default=64)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--contexts", type=int, nargs="+", default=[65536, 131072, 262144, 524288, 1048576])
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--q-block", type=int, default=128)
    ap.add_argument("--sink", type=int, default=64)
    ap.add_argument("--local", type=int, default=8192)
    ap.add_argument("--topk", type=int, default=8192)
    ap.add_argument("--min-context", type=int, default=16384)
    ap.add_argument("--no-dp4a", action="store_true", help="use the FP32 scorer for prefill block selection")
    ap.add_argument("--pcie-gbps", type=float, default=25.0)
    ap.add_argument("--measure-attn", action="store_true", help="GPU: time dense vs union SDPA per chunk")
    ap.add_argument("--attn-iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--skip-scoring", action="store_true")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--out", type=str, default=None, help="write JSON results here")
    args = ap.parse_args()

    if args.cpu_smoke:
        dev = torch.device("cpu")
        args.batch, args.score_tokens = 2, 4096
        args.h_q, args.h_kv, args.head_dim, args.rope_dim = 8, 2, 128, 32
        args.contexts = [16384, 32768]
        args.chunk, args.q_block = 2048, 128
        args.local, args.topk, args.min_context = 2048, 2048, 4096
        args.warmup, args.iters = 1, 3
        args.measure_attn = False
        args.dtype = torch.float32
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available; pass --cpu-smoke to run the reference paths on CPU")
        dev = torch.device("cuda")
        args.dtype = torch.bfloat16

    report: dict[str, Any] = {"device": str(dev), "config": {k: v for k, v in vars(args).items() if k != "dtype"}}
    if dev.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(dev)
    if not args.skip_scoring:
        report["scoring"] = bench_scoring(args, dev)
    if not args.skip_prefill:
        report["prefill"] = bench_prefill(args, dev)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
