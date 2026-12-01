"""Quest page-index compression ablation (CPU-only, ~1 minute).

Part 1 - exact Quest index footprint (k_min/k_max + INT8 scales) at 128K / 256K for
  Qwen3-8B   (36 layers, H_q=32, H_kv=8, D=128, BF16)
  Qwen3.8-27B (16 full-attn layers, H_q=24, H_kv=4, D=256, BF16)
  across block_size {16, 32} x index {BF16, INT8}. Bytes come from a real 1-layer `TieredKVPool`
  (lazy host alloc, so nothing big is allocated on the host) multiplied by the layer count.

Part 2 - Top-K selection quality of the same four index variants on synthetic keys, plus the
  Theory T2 ablation: randomized Walsh-Hadamard rotation (WHT) of keys/queries before building the
  INT8 index. Selection budget is fixed in TOKENS (1024), so B=16 picks 64 blocks and B=32 picks 32.
  Metrics, all over the evictable middle region (sink 64 tokens and local 512 tokens excluded):
    needle  - fraction of queries whose planted needle block is selected
    mass    - softmax attention mass (exact fp32 keys) covered by the selected blocks
    oracle  - mass covered by the best possible block choice with the same budget
    overlap - Top-K overlap with the BF16 index at the same block size and basis (INT8 fidelity;
              WHT rows compare against BF16 + WHT, since rotation changes the Quest box itself)
  Two key distributions: "gaussian" (control) and "outlier" (4 massive-activation channels with
  large offsets/variance plus a huge-norm sink token, mimicking real LLM key outliers).

Run: .venv/bin/python benchmarks/oasiskv/bench_index_compression.py
"""

from __future__ import annotations

import math
import time

import torch

from oasiskv import OasisConfig, TieredKVPool, quest_score_blocks
from oasiskv.pool import _quantize_index_int8

GEOMS = {
    "Qwen3-8B": dict(L=36, H_q=32, H_kv=8, D=128),
    "Qwen3.8-27B": dict(L=16, H_q=24, H_kv=4, D=256),
}
RESIDENT_TOKENS = 2048
SINK_TOKENS = 64
LOCAL_TOKENS = 512
BUDGET_TOKENS = 1024


# ----------------------------------------------------------------------------------------- Part 1


def index_footprint(geom: dict, seq_len: int, block_size: int, index_quant: str) -> int:
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=geom["H_q"],
        num_kv_heads=geom["H_kv"],
        head_dim=geom["D"],
        block_size=block_size,
        max_seq_len=seq_len,
        resident_tokens=RESIDENT_TOKENS,
        sink_blocks=SINK_TOKENS // block_size,
        local_blocks=LOCAL_TOKENS // block_size,
        kv_dtype=torch.bfloat16,
        index_quant=index_quant,
        lazy_cpu_alloc=True,
    )
    pool = TieredKVPool(cfg)
    n = pool.index_bytes * geom["L"]
    analytic = geom["L"] * geom["H_kv"] * cfg.max_blocks * (
        4 * geom["D"] if index_quant == "none" else 2 * (geom["D"] + 4)
    )
    assert n == analytic, (n, analytic)
    return n


def part1() -> None:
    print("\n=== Part 1: Quest page-index VRAM per request (exact, from TieredKVPool.index_bytes) ===")
    print(f"{'model':<12} {'ctx':>5} {'active KV W=2048':>17} | {'B16 BF16':>9} {'B16 INT8':>9} "
          f"{'B32 BF16':>9} {'B32 INT8':>9} | {'B32 INT8 / B16 BF16':>19}")
    for name, g in GEOMS.items():
        active = g["L"] * g["H_kv"] * RESIDENT_TOKENS * g["D"] * 2 * 2
        for ctx in (131072, 262144):
            vals = [index_footprint(g, ctx, b, q) for b in (16, 32) for q in ("none", "int8")]
            mb = [v / 2**20 for v in vals]
            print(f"{name:<12} {ctx // 1024:>4}K {active / 2**20:>14.0f} MB | "
                  + " ".join(f"{m:>6.0f} MB" for m in mb)
                  + f" | {vals[0] / vals[3]:>18.2f}x")


# ----------------------------------------------------------------------------------------- Part 2


def _hadamard(d: int, seed: int) -> torch.Tensor:
    """Randomized orthonormal Walsh-Hadamard matrix diag(signs) @ H / sqrt(d) (d power of two)."""
    h = torch.ones(1, 1)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (d,), generator=g).float() * 2 - 1
    return (signs.unsqueeze(1) * h) / math.sqrt(d)


def make_workload(h_kv: int, g: int, d: int, n_tok: int, n_q: int, dist: str, seed: int):
    """Keys (H_kv, N, D), one planted needle per query, and queries (n_q, H_q, D).

    Keys: N(0, 1) channels + a per-256-token "topic" offset. Needles live in a sparse 16-channel
    subspace (real q/k energy concentrates in a few low-frequency RoPE dims). Each query points at
    its needle (needle logit ~12, random-key logit std ~2, so attention is peaky as in real models)
    and partly at one topic segment, giving secondary block-structured mass.
    "outlier": 4 massive-activation channels (offsets 12-30, std 2) on every key, a huge-norm sink
    token at position 0, and a small query component on those channels.
    """
    gen = torch.Generator().manual_seed(seed)
    seg = 256
    n_seg = n_tok // seg
    seg_mu = torch.randn(h_kv, n_seg, d, generator=gen) * 0.6
    k = seg_mu.repeat_interleave(seg, dim=1) + torch.randn(h_kv, n_tok, d, generator=gen)
    out_ch = torch.arange(4)
    normal = torch.ones(d, dtype=torch.bool)
    if dist == "outlier":
        normal[out_ch] = False
        offs = torch.tensor([30.0, -24.0, 18.0, -12.0])
        k[:, :, out_ch] = offs + torch.randn(h_kv, n_tok, 4, generator=gen) * 2.0
        k[:, 0] *= 8.0  # huge-norm attention sink token
    normal_idx = normal.nonzero().flatten()

    lo, hi = SINK_TOKENS + seg, n_tok - LOCAL_TOKENS - seg
    pos = torch.randperm(hi - lo, generator=gen)[:n_q] + lo
    u = torch.zeros(n_q, h_kv, d)
    for i in range(n_q):
        for h in range(h_kv):
            ch = normal_idx[torch.randperm(len(normal_idx), generator=gen)[:16]]
            u[i, h, ch] = torch.randn(16, generator=gen)
    u = u / u.norm(dim=-1, keepdim=True)
    needle_s = 10.0
    for i in range(n_q):
        k[:, pos[i]] += needle_s * u[i]

    alpha = 12.0 * math.sqrt(d) / needle_s
    topic = torch.randint(0, n_seg, (n_q,), generator=gen)
    t_dir = seg_mu[:, topic].permute(1, 0, 2)  # (n_q, H_kv, D)
    t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True)
    q_kv = u + 0.5 * t_dir
    q = alpha * (q_kv.repeat_interleave(g, dim=1) + 0.1 * torch.randn(n_q, h_kv * g, d, generator=gen))
    if dist == "outlier":
        q[:, :, out_ch] += alpha * torch.tensor([0.02, -0.015, 0.01, -0.005])
    return k, q, pos


def eval_variant(k, q, pos, block_size, index, wht, ref_topk=None):
    h_kv, n_tok, d = k.shape
    n_q, h_q, _ = q.shape
    g = h_q // h_kv
    nb = n_tok // block_size
    kk, qq = k, q
    if wht is not None:
        kk, qq = k @ wht, q @ wht
    kb = kk.view(h_kv, nb, block_size, d)
    kmin, kmax = kb.amin(2), kb.amax(2)
    if index == "bf16":
        kmin, kmax = kmin.bfloat16(), kmax.bfloat16()
        idx = dict(k_min=kmin, k_max=kmax)
    else:
        qmn, smn, qmx, smx = _quantize_index_int8(kmin.bfloat16().float(), kmax.bfloat16().float())
        idx = dict(k_min=qmn, k_max=qmx, k_min_scale=smn, k_max_scale=smx)

    s_blk, l_blk = SINK_TOKENS // block_size, LOCAL_TOKENS // block_size
    mid = slice(s_blk, nb - l_blk)
    kk_top = BUDGET_TOKENS // block_size
    hits, mass, oracle, overlaps, topks = 0, 0.0, 0.0, [], []
    for i in range(n_q):
        qi = qq[i].bfloat16() if index == "bf16" else qq[i]
        scores = quest_score_blocks(qi, idx["k_min"], idx["k_max"], nb,
                                    k_min_scale=idx.get("k_min_scale"), k_max_scale=idx.get("k_max_scale"))
        top = scores[:, mid].topk(kk_top, dim=1).indices + s_blk  # (H_kv, K)
        topks.append(top)
        # Exact attention mass over the evictable middle region, fp32 original keys
        logits = torch.einsum("hgd,hnd->hgn", q[i].view(h_kv, g, d), k[:, s_blk * block_size : (nb - l_blk) * block_size])
        p = torch.softmax(logits / math.sqrt(d), dim=-1)  # (H_kv, g, N_mid)
        blk_mass = p.view(h_kv, g, -1, block_size).sum(-1)  # (H_kv, g, nb_mid)
        sel = top - s_blk
        mass += blk_mass.gather(2, sel.unsqueeze(1).expand(h_kv, g, kk_top)).sum(-1).mean().item()
        best = blk_mass.sum(1).topk(kk_top, dim=1).indices
        oracle += blk_mass.gather(2, best.unsqueeze(1).expand(h_kv, g, kk_top)).sum(-1).mean().item()
        nblk = int(pos[i]) // block_size
        hits += (top == nblk).any(dim=1).float().mean().item()
        if ref_topk is not None:
            r = ref_topk[i]
            overlaps.append(sum(len(set(r[h].tolist()) & set(top[h].tolist())) for h in range(h_kv)) / (h_kv * kk_top))
    res = dict(needle=hits / n_q, mass=mass / n_q, oracle=oracle / n_q,
               overlap=(sum(overlaps) / len(overlaps)) if overlaps else 1.0)
    return res, topks


def part2(n_tok: int = 32768, n_q: int = 48) -> None:
    print(f"\n=== Part 2: Top-K selection quality ({n_tok // 1024}K synthetic context, budget {BUDGET_TOKENS} tokens, "
          f"{n_q} needle queries) ===")
    for name, gm in GEOMS.items():
        h_kv, g, d = gm["H_kv"], gm["H_q"] // gm["H_kv"], gm["D"]
        wht = _hadamard(d, seed=7)
        for dist in ("gaussian", "outlier"):
            k, q, pos = make_workload(h_kv, g, d, n_tok, n_q, dist, seed=1234)
            print(f"\n[{name}  H_kv={h_kv} g={g} D={d}  keys={dist}]")
            print(f"  {'variant':<22} {'needle':>7} {'mass':>7} {'oracle':>7} {'overlap vs same-basis BF16':>27}")
            for bs in (16, 32):
                base, base_top = eval_variant(k, q, pos, bs, "bf16", None)
                rows = [(f"B={bs} BF16", base)]
                rows.append((f"B={bs} INT8", eval_variant(k, q, pos, bs, "int8", None, base_top)[0]))
                if bs == 16:
                    wb, wb_top = eval_variant(k, q, pos, bs, "bf16", wht)
                    rows.append((f"B={bs} BF16 + WHT", wb))
                    rows.append((f"B={bs} INT8 + WHT", eval_variant(k, q, pos, bs, "int8", wht, wb_top)[0]))
                for label, r in rows:
                    print(f"  {label:<22} {r['needle']:>7.3f} {r['mass']:>7.3f} {r['oracle']:>7.3f} {r['overlap']:>27.3f}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    part1()
    part2()
    print(f"\nTotal {time.perf_counter() - t0:.1f}s")
