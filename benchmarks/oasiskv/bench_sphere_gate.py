"""Gate 1 Empirical Falsification: SphereIndex (INT4 / 2-bit WHT + r_2) vs Shrunk-Box Quest on real Qwen3.8-27B BF16 128K.

Measures BOTH:
  Part A: Offline exact attention-mass recall@116 and needle-event recall@8 across all 16 full layers x 4 KV heads
          on real 128K Qwen/Qwen3.8-27B BF16 keys/queries (5-needle+VT RULER prompt AND hard near-duplicate multikey).
  Part B: Full end-to-end 128K Qwen/Qwen3.8-27B BF16 generation (RULER 5/5, 48-token exact parity, mean KL vs Dense BF16)
          with the actual OasisKV working-set eviction/prefetch loop driven by each candidate index!
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from benchmarks.oasiskv.bench_qwen38_27b import (
    HybridQwen35Runner,
    build_nonrepetitive_ruler_prompt,
    load_qwen35_text_model,
    score_ruler_output,
)
from oasiskv.pool import _quantize_index_int8
from oasiskv.selector import quest_score_blocks


# ---------------------------------------------------------------------------
# Fast orthonormal Walsh-Hadamard Transform (WHT) along last dim (D must be power of 2)
# ---------------------------------------------------------------------------

def wht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along last dimension (D=2^k), self-inverse."""
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, f"D={d} must be power of 2"
    y = x.float()
    h = 1
    while h < d:
        y = y.view(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return y * (1.0 / math.sqrt(d))


def make_randomized_wht_signs(d: int, seed: int = 2026, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.where(torch.randint(0, 2, (d,), generator=g) == 1, 1.0, -1.0)
    return signs.to(device=device, dtype=torch.float32)


def rwht(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Randomized Hadamard Transform: H * diag(signs) * x (orthogonal, preserves dot products and L2 norms!)."""
    return wht_last_dim(x.float() * signs)


# ---------------------------------------------------------------------------
# Candidate Index Builders + Scorers (all on GPU, operating on K_blks: (H_kv, M, B, D))
# ---------------------------------------------------------------------------

def _quant_sym_int4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector INT4 quantization in [-7, 7] (dequantized back to FP32 for exact simulation)."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-30)
    q = torch.round(xf / scale).clamp(-7, 7)
    return q * scale, scale


def _quant_lloyd_2bit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal 2-bit Gaussian Lloyd-Max scalar quantizer per vector (TurboQuant-style after RHT!).

    For N(0, 1), optimal 4-level Lloyd-Max centroids are +/-0.4528 and +/-1.5104 (threshold at 0.9816).
    Normalize each vector by its RMS sigma = sqrt(mean(x^2)) so rotated Gaussian coordinates match N(0, 1).
    """
    xf = x.float()
    sigma = torch.sqrt((xf * xf).mean(dim=-1, keepdim=True)).clamp(min=1e-30)
    u = xf / sigma
    a = u.abs()
    q_abs = torch.where(a < 0.9816, torch.full_like(a, 0.4528), torch.full_like(a, 1.5104))
    q = torch.where(u >= 0, q_abs, -q_abs)
    return q * sigma, sigma


def _quant_lloyd_3bit(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal 3-bit (8-level) Gaussian Lloyd-Max quantizer per vector after RHT."""
    xf = x.float()
    sigma = torch.sqrt((xf * xf).mean(dim=-1, keepdim=True)).clamp(min=1e-30)
    u = xf / sigma
    a = u.abs()
    # Standard N(0,1) 8-level Lloyd-Max thresholds & centroids:
    # thresholds: 0.5006, 1.0500, 1.7480; centroids: 0.2451, 0.7560, 1.3440, 2.1520
    q_abs = torch.where(
        a < 0.5006,
        torch.full_like(a, 0.2451),
        torch.where(
            a < 1.0500,
            torch.full_like(a, 0.7560),
            torch.where(a < 1.7480, torch.full_like(a, 1.3440), torch.full_like(a, 2.1520)),
        ),
    )
    q = torch.where(u >= 0, q_abs, -q_abs)
    return q * sigma, sigma


def _quant_int8_vec(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    q = torch.round(xf / scale).clamp(-127, 127)
    return q * scale, scale


class IndexVariant:
    """Unified scorer interface for apples-to-apples comparison on (H_kv, M, B, D) keys."""

    def __init__(self, name: str, bytes_per_block: int, mode: str, param: float = 0.0, rope_dim: int = 64) -> None:
        self.name = name
        self.bytes_per_block = bytes_per_block
        self.mode = mode
        self.param = param
        self.rope_dim = rope_dim
        self.signs_full: torch.Tensor | None = None
        self.signs_rope: torch.Tensor | None = None
        self.signs_nope: torch.Tensor | None = None

    @torch.no_grad()
    def build(self, k_blks: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build per-layer index tensors from `k_blks`: `(H_kv, M, B, D)`."""
        dev = k_blks.device
        H, M, B, D = k_blks.shape
        if self.signs_full is None or self.signs_full.device != dev:
            self.signs_full = make_randomized_wht_signs(D, seed=2026, device=dev)
            if self.rope_dim > 0 and (self.rope_dim & (self.rope_dim - 1)) == 0:
                self.signs_rope = make_randomized_wht_signs(self.rope_dim, seed=2027, device=dev)

        if self.mode == "quest_bf16":
            return {"k_min": k_blks.amin(dim=2), "k_max": k_blks.amax(dim=2)}
        if self.mode == "quest_int8":
            kmn = k_blks.amin(dim=2)
            kmx = k_blks.amax(dim=2)
            qmn, smn, qmx, smx = _quantize_index_int8(kmn, kmx)
            return {"k_min": qmn, "k_max": qmx, "s_min": smn, "s_max": smx}

        # Centroid + optional Euclidean radii (computed in FP32)
        kf = k_blks.float()
        mu = kf.mean(dim=2)  # (H, M, D)
        diff = kf - mu.unsqueeze(2)  # (H, M, B, D)
        r_full = torch.linalg.vector_norm(diff, dim=-1).amax(dim=2)  # (H, M)
        r_rope = torch.linalg.vector_norm(diff[..., : self.rope_dim], dim=-1).amax(dim=2)
        r_nope = torch.linalg.vector_norm(diff[..., self.rope_dim :], dim=-1).amax(dim=2)

        if self.mode == "centroid_bf16":
            return {"mu": mu.to(torch.bfloat16).float(), "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        if self.mode == "centroid_int8":
            mu_q, _ = _quant_int8_vec(mu)
            return {"mu": mu_q, "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        if self.mode == "sphere_int4_plain":
            mu_q, _ = _quant_sym_int4(mu)
            return {"mu": mu_q, "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        if self.mode == "sphere_int4_wht":
            mu_rot = rwht(mu, self.signs_full)
            mu_rot_q, _ = _quant_sym_int4(mu_rot)
            return {"mu_rot": mu_rot_q, "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        if self.mode == "sphere_3bit_wht":
            mu_rot = rwht(mu, self.signs_full)
            mu_rot_q, _ = _quant_lloyd_3bit(mu_rot)
            return {"mu_rot": mu_rot_q, "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        if self.mode == "sphere_2bit_wht":
            mu_rot = rwht(mu, self.signs_full)
            mu_rot_q, _ = _quant_lloyd_2bit(mu_rot)
            return {"mu_rot": mu_rot_q, "r_rope": r_rope, "r_nope": r_nope, "r_full": r_full}
        raise ValueError(self.mode)

    @torch.no_grad()
    def score(self, q: torch.Tensor, idx: dict[str, torch.Tensor], num_valid: int) -> torch.Tensor:
        """Score `q`: `(H_q, D)` or `(q_toks, H_q, D)` -> `(H_kv, num_valid)` float32 (GQA max-reduced)."""
        if self.mode == "quest_bf16":
            return quest_score_blocks(q, idx["k_min"], idx["k_max"], num_valid, gqa_reduce="max", quest_alpha=self.param)
        if self.mode == "quest_int8":
            return quest_score_blocks(
                q, idx["k_min"], idx["k_max"], num_valid, gqa_reduce="max",
                k_min_scale=idx["s_min"], k_max_scale=idx["s_max"], quest_alpha=self.param,
            )

        q3 = q.unsqueeze(0) if q.ndim == 2 else q  # (q_toks, H_q, D)
        q_toks, H_q, D = q3.shape
        H_kv = idx["r_full"].shape[0]
        G = H_q // H_kv
        qf = q3.float().view(q_toks, H_kv, G, D).permute(1, 0, 2, 3).reshape(H_kv, q_toks * G, D)

        if "mu_rot" in idx:
            assert self.signs_full is not None
            q_rot = rwht(qf, self.signs_full)
            dot = torch.bmm(q_rot, idx["mu_rot"][:, :num_valid, :].transpose(1, 2))  # (H_kv, q_toks*G, M)
        else:
            dot = torch.bmm(qf, idx["mu"][:, :num_valid, :].transpose(1, 2))  # (H_kv, q_toks*G, M)

        beta = self.param
        if beta > 0.0:
            qn_rope = torch.linalg.vector_norm(qf[..., : self.rope_dim], dim=-1, keepdim=True)  # (H_kv, q_toks*G, 1)
            qn_nope = torch.linalg.vector_norm(qf[..., self.rope_dim :], dim=-1, keepdim=True)
            rad = (
                qn_rope * idx["r_rope"][:, :num_valid].unsqueeze(1)
                + qn_nope * idx["r_nope"][:, :num_valid].unsqueeze(1)
            )
            dot = dot + beta * rad
        return dot.max(dim=1).values  # (H_kv, num_valid)


@torch.no_grad()
def run_gate(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"Loading {args.model} (text-only BF16)...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text_model, lm_head, tcfg = load_qwen35_text_model(args.model, dtype=dtype)
    print(f"Loaded in {time.time() - t0:.1f}s | layers={tcfg.num_hidden_layers}, full={sum(lt == 'full_attention' for lt in tcfg.layer_types)}", flush=True)

    ctx = args.context
    input_ids, answers = build_nonrepetitive_ruler_prompt(tokenizer, ctx, seed=42, use_chat_nothink=True)
    S = input_ids.shape[1]
    B = 16
    nb = S // B  # full blocks from prefill
    W = args.resident_tokens // B
    sink_b, local_b = 4, 8
    s_cnt = W - sink_b - local_b  # 116 sparse slots
    print(f"Prompt length={S} tokens ({nb} full blocks, W={W}, sparse_slots={s_cnt})", flush=True)

    # 1. Run Dense Hybrid prefill + 48 decode steps, capturing exact dense logits, generated tokens,
    #    and ALL 16 full-attention layers' keys + 12 sampled decode queries!
    dense = HybridQwen35Runner(text_model, lm_head, tcfg, mode="dense", max_seq_len=S + args.gen_tokens + 16)
    t_pre = time.time()
    logits0 = dense.prefill(input_ids, chunk_size=1024)
    torch.cuda.synchronize()
    print(f"Dense 128K prefill done in {time.time() - t_pre:.1f}s", flush=True)

    # Capture queries during 48 dense decode steps by temporarily wrapping full_attention
    dense_tokens: list[int] = []
    dense_logits_list: list[torch.Tensor] = [logits0.float().cpu()]
    next_tok = int(logits0.argmax(dim=-1).item())
    dense_tokens.append(next_tok)

    # Collect decode queries for offline oracle recall across 16 steps (including needle-recall steps!)
    sampled_qs: list[list[torch.Tensor]] = [[] for _ in range(dense.num_full)]
    from benchmarks.oasiskv.bench_qwen38_27b import _qwen35_full_qkv_gate
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    for step_i in range(args.gen_tokens - 1):
        # Run 1 dense decode step manually so we record the exact post-RoPE query at every full layer!
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        hidden = text_model.embed_tokens(tok_t)
        pos = dense.seq_len
        pos_3d = torch.tensor([[[pos]]], dtype=torch.long, device=device).expand(3, 1, 1)
        cos, sin = text_model.rotary_emb(hidden, pos_3d)
        for l_idx, layer in enumerate(text_model.layers[: dense.num_layers]):
            res = hidden
            h_norm = layer.input_layernorm(hidden)
            if layer.block_type == "linear_attention":
                out = layer.linear_attn(hidden_states=h_norm, cache_params=dense.linear_cache, attention_mask=None)
            else:
                f_idx = dense.full_map[l_idx]
                attn = layer.self_attn
                q, k, v, gate = _qwen35_full_qkv_gate(attn, h_norm, dense.num_q_heads, dense.num_kv_heads, dense.head_dim)
                q, k = q35.apply_rotary_pos_emb(q, k, cos, sin)
                if step_i < 24:
                    sampled_qs[f_idx].append(q[0, :, 0, :].detach().clone())  # (H_q, D)
                dense.dense_k[f_idx, :, :, pos : pos + 1, :] = k
                dense.dense_v[f_idx, :, :, pos : pos + 1, :] = v
                k_all = dense.dense_k[f_idx, :, :, : pos + 1, :]
                v_all = dense.dense_v[f_idx, :, :, : pos + 1, :]
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, is_causal=False, scale=attn.scaling,
                    enable_gqa=(dense.num_q_heads != dense.num_kv_heads),
                )
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(1, 1, -1)
                attn_out = attn_out * torch.sigmoid(gate)
                out = attn.o_proj(attn_out)
            hidden = res + out
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        dense.seq_len += 1
        logits = lm_head(text_model.norm(hidden)[:, -1, :])
        dense_logits_list.append(logits.float().cpu())
        next_tok = int(logits.argmax(dim=-1).item())
        dense_tokens.append(next_tok)

    dense_text = tokenizer.decode(dense_tokens, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(dense_text, answers)
    print(f"[DENSE BF16 128K] RULER={n_ok}/{n_tot} ({det}) | Out={dense_text[:72]!r}", flush=True)

    # -----------------------------------------------------------------------
    # Part A: Exact Offline Attention-Mass Recall & Needle-Event Recall on ALL 16 layers x 24 steps
    # -----------------------------------------------------------------------
    variants = [
        IndexVariant("Quest BF16 a=1.00", 1024, "quest_bf16", 1.00),
        IndexVariant("Quest BF16 a=0.25", 1024, "quest_bf16", 0.25),
        IndexVariant("Quest INT8 a=0.25", 520, "quest_int8", 0.25),
        IndexVariant("Centroid BF16 b=0.00", 512, "centroid_bf16", 0.00),
        IndexVariant("Centroid INT8 b=0.00", 260, "centroid_int8", 0.00),
        IndexVariant("Sphere INT4 Plain b=0.00", 136, "sphere_int4_plain", 0.00),
        IndexVariant("Sphere INT4 Plain b=0.05", 136, "sphere_int4_plain", 0.05),
        IndexVariant("Sphere INT4 WHT b=0.00", 136, "sphere_int4_wht", 0.00),
        IndexVariant("Sphere INT4 WHT b=0.05", 136, "sphere_int4_wht", 0.05),
        IndexVariant("Sphere INT4 WHT b=0.10", 136, "sphere_int4_wht", 0.10),
        IndexVariant("Sphere 3-bit WHT b=0.00", 104, "sphere_3bit_wht", 0.00),
        IndexVariant("Sphere 3-bit WHT b=0.05", 104, "sphere_3bit_wht", 0.05),
        IndexVariant("Sphere 2-bit WHT b=0.00", 72, "sphere_2bit_wht", 0.00),
        IndexVariant("Sphere 2-bit WHT b=0.05", 72, "sphere_2bit_wht", 0.05),
        IndexVariant("Sphere 2-bit WHT b=0.10", 72, "sphere_2bit_wht", 0.10),
    ]

    elig_start = sink_b
    elig_end = nb - local_b
    scale_attn = 1.0 / math.sqrt(dense.head_dim)
    H_kv, H_q, D = dense.num_kv_heads, dense.num_q_heads, dense.head_dim
    G = H_q // H_kv

    mass_rec_116 = {v.name: [] for v in variants}
    mass_rec_16 = {v.name: [] for v in variants}
    needle_hits_116 = {v.name: 0 for v in variants}
    needle_hits_16 = {v.name: 0 for v in variants}
    needle_hits_8 = {v.name: 0 for v in variants}
    needle_events = 0
    oracle_mass_116: list[float] = []

    print("\nRunning Part A (Exact Oracle Attention-Mass & Salient-Event Recall across 16L x 24 steps)...", flush=True)
    for f_idx in range(dense.num_full):
        # k_layer: (H_kv, nb, B, D)
        k_layer = dense.dense_k[f_idx, 0, :, : nb * B, :].view(H_kv, nb, B, D)
        built = {v.name: v.build(k_layer) for v in variants}
        k_flat = k_layer.reshape(H_kv, nb * B, D)  # (H_kv, S_full, D)

        for q_step in sampled_qs[f_idx]:
            # Exact GQA attention logits -> softmax probability mass per block
            qg = q_step.view(H_kv, G, D).to(k_flat.dtype)
            attn_logits = torch.bmm(qg, k_flat.transpose(1, 2)).float() * scale_attn  # (H_kv, G, nb*B)
            probs = torch.softmax(attn_logits, dim=-1).view(H_kv, G, nb, B).sum(dim=-1)  # (H_kv, G, nb)
            # Eligible middle block mass per KV head (mean across G query heads, and max across G for salient events)
            blk_mass_mean = probs[:, :, elig_start:elig_end].mean(dim=1)  # (H_kv, n_elig)
            blk_mass_max = probs[:, :, elig_start:elig_end].max(dim=1).values  # (H_kv, n_elig)
            tot_elig_mass = blk_mass_mean.sum(dim=-1)  # (H_kv,)

            # Oracle top-116 recovered fraction of eligible mass
            ora_116 = blk_mass_mean.topk(k=s_cnt, dim=-1).values.sum(dim=-1)
            for h in range(H_kv):
                if tot_elig_mass[h].item() > 0.05:
                    oracle_mass_116.append(float((ora_116[h] / tot_elig_mass[h]).item()))

            # Salient needle/fact events: (h, blk) where some query head assigns >= 5% total attention mass to a middle block
            salient_h, salient_b = (blk_mass_max >= 0.05).nonzero(as_tuple=True)
            n_sal = salient_h.numel()
            needle_events += n_sal

            for v in variants:
                sc = v.score(q_step, built[v.name], nb)[:, elig_start:elig_end]  # (H_kv, n_elig)
                top116 = sc.topk(k=s_cnt, dim=-1).indices  # (H_kv, 116)
                top16 = top116[:, :16]
                top8 = top116[:, :8]
                rec116 = blk_mass_mean.gather(1, top116).sum(dim=-1)
                rec16 = blk_mass_mean.gather(1, top16).sum(dim=-1)
                for h in range(H_kv):
                    if tot_elig_mass[h].item() > 0.05:
                        mass_rec_116[v.name].append(float((rec116[h] / tot_elig_mass[h]).item()))
                        mass_rec_16[v.name].append(float((rec16[h] / tot_elig_mass[h]).item()))
                if n_sal > 0:
                    sb = salient_b.unsqueeze(1)
                    needle_hits_116[v.name] += int((top116[salient_h] == sb).any(dim=1).sum().item())
                    needle_hits_16[v.name] += int((top16[salient_h] == sb).any(dim=1).sum().item())
                    needle_hits_8[v.name] += int((top8[salient_h] == sb).any(dim=1).sum().item())
        del built
    print(f"\n=== PART A: Real Qwen3.8-27B BF16 128K Offline Retrieval ({needle_events} salient events >=5% mass; Oracle top-116 mass={100*sum(oracle_mass_116)/max(1,len(oracle_mass_116)):.2f}%) ===")
    print(f"{'Index Variant':28s} | {'B/blk':>5s} | {'Ratio':>5s} | {'Mass@116':>8s} | {'Mass@16':>7s} | {'Salient@116':>11s} | {'Salient@16':>10s} | {'Salient@8':>9s}")
    print("-" * 106)
    for v in variants:
        m116 = 100.0 * sum(mass_rec_116[v.name]) / max(1, len(mass_rec_116[v.name]))
        m16 = 100.0 * sum(mass_rec_16[v.name]) / max(1, len(mass_rec_16[v.name]))
        s116 = 100.0 * needle_hits_116[v.name] / max(1, needle_events)
        s16 = 100.0 * needle_hits_16[v.name] / max(1, needle_events)
        s8 = 100.0 * needle_hits_8[v.name] / max(1, needle_events)
        print(f"{v.name:28s} | {v.bytes_per_block:5d} | {1024/v.bytes_per_block:4.1f}x | {m116:7.2f}% | {m16:6.2f}% | {s116:10.2f}% | {s16:9.2f}% | {s8:8.2f}%")

    # Free dense KV before end-to-end Part B
    del dense.dense_k, dense.dense_v, dense
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Part B: Full End-to-End 128K Qwen/Qwen3.8-27B BF16 Generation (RULER + 48-tok parity + KL vs Dense)
    # -----------------------------------------------------------------------
    e2e_variants = [
        IndexVariant("Quest BF16 a=0.25", 1024, "quest_bf16", 0.25),
        IndexVariant("Quest INT8 a=0.25", 520, "quest_int8", 0.25),
        IndexVariant("Centroid INT8 b=0.00", 260, "centroid_int8", 0.00),
        IndexVariant("Sphere INT4 Plain b=0.05", 136, "sphere_int4_plain", 0.05),
        IndexVariant("Sphere INT4 WHT b=0.00", 136, "sphere_int4_wht", 0.00),
        IndexVariant("Sphere INT4 WHT b=0.05", 136, "sphere_int4_wht", 0.05),
        IndexVariant("Sphere INT4 WHT b=0.10", 136, "sphere_int4_wht", 0.10),
        IndexVariant("Sphere INT4 WHT b=0.15", 136, "sphere_int4_wht", 0.15),
        IndexVariant("Sphere 3-bit WHT b=0.05", 104, "sphere_3bit_wht", 0.05),
        IndexVariant("Sphere 3-bit WHT b=0.10", 104, "sphere_3bit_wht", 0.10),
        IndexVariant("Sphere 2-bit WHT b=0.00", 72, "sphere_2bit_wht", 0.00),
        IndexVariant("Sphere 2-bit WHT b=0.05", 72, "sphere_2bit_wht", 0.05),
        IndexVariant("Sphere 2-bit WHT b=0.10", 72, "sphere_2bit_wht", 0.10),
        IndexVariant("Sphere 2-bit WHT b=0.15", 72, "sphere_2bit_wht", 0.15),
    ]

    print("\n=== PART B: Full End-to-End 128K Generation vs Dense BF16 (W=2048, C=8, INT8 PCIe) ===", flush=True)
    # Build OasisKV runner ONCE (prefill once!), then swap custom scorer index for each variant?
    # Even cleaner: prefill ONE OasisKV runner, snapshot its initial pool + linear_cache state on CPU, and replay
    # decode for each variant cleanly from the exact same prefill!
    oasis = HybridQwen35Runner(
        text_model, lm_head, tcfg, mode="oasis", max_seq_len=S + args.gen_tokens + 16,
        resident_tokens=args.resident_tokens, transfer_cap_c=8, pcie_quant="int8", quest_alpha=0.25,
    )
    # Record each layer's prefill priming queries (q_prime) without running Quest BF16 priming yet,
    # so every candidate variant primes step 0 cleanly with its OWN index!
    recorded_q_prime: dict[int, torch.Tensor] = {}
    orig_submit = oasis.coord.submit_lookahead

    def _record_only_submit(layer, q_lookahead, step=0, **kw):
        recorded_q_prime[layer] = q_lookahead.detach().clone()

    oasis.coord.submit_lookahead = _record_only_submit
    t_op = time.time()
    o_logits0 = oasis.prefill(input_ids, chunk_size=1024)
    torch.cuda.synchronize()
    oasis.coord.submit_lookahead = orig_submit
    print(f"OasisKV 128K unprimed prefill done in {time.time() - t_op:.1f}s (reused across all {len(e2e_variants)} E2E variants)", flush=True)

    # Snapshot clean unprimed post-prefill state so every E2E variant starts identically!
    snap_gpu_k = oasis.pool.gpu_k.cpu().clone()
    snap_gpu_v = oasis.pool.gpu_v.cpu().clone()
    snap_g2c = oasis.pool.gpu_to_cpu.cpu().clone()
    snap_c2g = oasis.pool.cpu_to_gpu.cpu().clone()
    snap_lrs = oasis.pool.last_selected_step.cpu().clone()
    snap_lin_cache = copy.deepcopy(oasis.linear_cache)
    snap_seq = oasis.seq_len

    # Reconstruct full prefill K per layer from host INT8 to build each variant's index
    from oasiskv.pool import _dequantize_int8_per_token
    prefill_k_layers = []
    for l in range(oasis.num_full):
        qk = oasis.pool.cpu_k[l, :, :nb].to(device)
        sk = oasis.pool.cpu_k_scale[l, :, :nb].to(device)
        prefill_k_layers.append(_dequantize_int8_per_token(qk, sk, torch.bfloat16))

    for v in e2e_variants:
        # Restore clean unprimed post-prefill state
        oasis.pool.gpu_k.copy_(snap_gpu_k)
        oasis.pool.gpu_v.copy_(snap_gpu_v)
        oasis.pool.gpu_to_cpu.copy_(snap_g2c)
        oasis.pool.cpu_to_gpu.copy_(snap_c2g)
        oasis.pool.last_selected_step.copy_(snap_lrs)
        oasis.linear_cache = copy.deepcopy(snap_lin_cache)
        oasis.seq_len = snap_seq
        oasis.step = 0
        oasis.pool.decode_step = 0
        oasis.coord.reset_stats()
        for l in range(oasis.num_full):
            oasis.pool.req_layer_seq_len[0][l] = snap_seq

        # Build variant index for all 16 full layers and monkey-patch oasis.pool.quest_scores
        v_indices = [v.build(prefill_k_layers[l]) for l in range(oasis.num_full)]

        def _make_scorer(variant_obj, idx_list):
            def _patched_quest_scores(q, layer, num_valid_blocks, hs=None):
                n_use = min(num_valid_blocks, nb)
                sc = variant_obj.score(q, idx_list[layer], n_use)
                if num_valid_blocks > n_use:
                    pad = torch.full((sc.shape[0], num_valid_blocks - n_use), float("-inf"), device=sc.device, dtype=sc.dtype)
                    sc = torch.cat([sc, pad], dim=1)
                return sc
            return _patched_quest_scores

        oasis.pool.quest_scores = _make_scorer(v, v_indices)

        # Prime step 0 using THIS variant's own scorer!
        orig_cap = oasis.ocfg.transfer_cap_c
        object.__setattr__(oasis.ocfg, "transfer_cap_c", min(64, oasis.ocfg.sparse_slots))
        for l in range(oasis.num_full):
            oasis.coord.submit_lookahead(l, recorded_q_prime[l], step=0)
            oasis.coord.wait_layer_ready(l)
        object.__setattr__(oasis.ocfg, "transfer_cap_c", orig_cap)

        gen_toks = [int(o_logits0.argmax(dim=-1).item())]
        kls: list[float] = []
        p0 = torch.softmax(dense_logits_list[0], dim=-1)
        q0 = torch.log_softmax(o_logits0.float().cpu(), dim=-1)
        kls.append(float(F.kl_div(q0, p0, reduction="batchmean").item()))

        cur_tok = gen_toks[0]
        for step_i in range(args.gen_tokens - 1):
            next_t, logits = oasis.decode_step(cur_tok)
            for l in range(oasis.num_full):
                oasis.coord.wait_layer_ready(l)
            l_cpu = logits.float().cpu()
            p_ref = torch.softmax(dense_logits_list[step_i + 1], dim=-1)
            q_log = torch.log_softmax(l_cpu, dim=-1)
            kls.append(float(F.kl_div(q_log, p_ref, reduction="batchmean").item()))
            cur_tok = next_t
            gen_toks.append(cur_tok)
        torch.cuda.synchronize()

        txt = tokenizer.decode(gen_toks, skip_special_tokens=True)
        ok, tot, det = score_ruler_output(txt, answers)
        parity = sum(1 for a, b in zip(gen_toks, dense_tokens) if a == b)
        mean_kl = sum(kls) / len(kls)
        print(
            f"{v.name:28s} | {v.bytes_per_block:4d} B/blk ({1024/v.bytes_per_block:4.1f}x) | "
            f"RULER={ok}/{tot} ({det}) | Parity={parity:2d}/{len(dense_tokens)} | MeanKL={mean_kl:.4f}",
            flush=True,
        )
        del v_indices


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--context", type=int, default=131072)
    ap.add_argument("--resident-tokens", type=int, default=2048)
    ap.add_argument("--gen-tokens", type=int, default=48)
    run_gate(ap.parse_args())
