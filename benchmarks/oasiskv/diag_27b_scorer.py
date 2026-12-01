"""Live empirical diagnostic for Qwen3.8-27B (D=256, partial RoPE) block scorers and 1-step lookahead.

Captures real Dense Hybrid (K_full, Q_decode) tensors at 32K RULER on all 16 full-attention layers,
identifies retrieval heads (where exact softmax attention actually attends to needle blocks), and
evaluates 15 candidate block scorers + 1-step lookahead lag (`q[t-1]` vs `q[t]`) in seconds.
"""

from __future__ import annotations

import argparse
import math
import re
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

from bench_qwen38_27b import (
    _qwen35_full_qkv_gate,
    build_nonrepetitive_ruler_prompt,
    load_qwen35_text_model,
    score_ruler_output,
)


def find_needle_blocks(tokenizer, prompt_ids: torch.Tensor, answers: dict[str, str], block_size: int = 16) -> dict[str, list[int]]:
    ids = prompt_ids[0].tolist()
    # Decode incrementally or search exact token subsequences for each answer string
    found: dict[str, list[int]] = {}
    for name, val in answers.items():
        # Find where the numeric string (and label) appear in the prompt tokens
        blks: set[int] = set()
        for pat in (val, f" {val}", f"{name} is {val}", f"VAR_A = {val}"):
            sub = tokenizer.encode(pat, add_special_tokens=False)
            if not sub:
                continue
            L = len(sub)
            for i in range(len(ids) - L + 1):
                if ids[i : i + L] == sub:
                    for p in range(max(0, i - 4), min(len(ids), i + L + 2)):
                        blks.add(p // block_size)
        found[name] = sorted(blks)
    return found


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="greghavens/Qwen3.8-27B-bnb-4bit")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gen-tokens", type=int, default=44)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text_model, lm_head, tcfg = load_qwen35_text_model(args.model, dtype=dtype)

    full_indices = [i for i, lt in enumerate(tcfg.layer_types) if lt == "full_attention"]
    full_map = {orig: idx for idx, orig in enumerate(full_indices)}
    num_full = len(full_indices)
    H_q = tcfg.num_attention_heads
    H_kv = tcfg.num_key_value_heads
    G = H_q // H_kv
    D = tcfg.head_dim
    B = args.block_size
    rp = getattr(tcfg, "rope_parameters", None) or {}
    prf = rp.get("partial_rotary_factor", getattr(tcfg, "partial_rotary_factor", 1.0))
    rope_dim = int(round(D * float(prf)))
    print(f"Model config: num_full={num_full}, H_q={H_q}, H_kv={H_kv}, D={D}, partial_rotary_factor={prf}, rope_dim={rope_dim}, nope_dim={D-rope_dim}")

    prompt_ids, answers = build_nonrepetitive_ruler_prompt(tokenizer, target_tokens=args.ctx, seed=42, use_chat_nothink=True)
    S = prompt_ids.shape[1]
    M = S // B  # full blocks from prompt
    needle_blks = find_needle_blocks(tokenizer, prompt_ids, answers, block_size=B)
    print(f"Prompt len={S}, M={M} blocks. Exact needle blocks: {needle_blks}")

    # Dense prefill: store K on CPU (16 * 4 * 32768 * 256 * 2 = 1.0 GB RAM) and V on GPU for exact decode
    dense_k = torch.zeros((num_full, 1, H_kv, S + args.gen_tokens + 4, D), dtype=dtype, device=device)
    dense_v = torch.zeros_like(dense_k)
    linear_cache = DynamicCache(config=tcfg)

    def _get_cos_sin(start: int, end: int, ref_h: torch.Tensor):
        pos_3d = torch.arange(start, end, device=device).view(1, 1, -1).expand(3, 1, end - start)
        return text_model.rotary_emb(ref_h, pos_3d)

    hidden = text_model.embed_tokens(prompt_ids.to(device))
    chunk_size = 1024
    last_prefill_q = torch.zeros((num_full, H_q, D), dtype=torch.float32)

    for l_idx, layer in enumerate(text_model.layers[: tcfg.num_hidden_layers]):
        if layer.block_type == "linear_attention":
            for start in range(0, S, chunk_size):
                end = min(S, start + chunk_size)
                res = hidden[:, start:end, :]
                out = layer.linear_attn(hidden_states=layer.input_layernorm(res), cache_params=linear_cache, attention_mask=None)
                h = res + out
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h
        else:
            f_idx = full_map[l_idx]
            attn = layer.self_attn
            for start in range(0, S, chunk_size):
                end = min(S, start + chunk_size)
                res = hidden[:, start:end, :]
                cos_c, sin_c = _get_cos_sin(start, end, res)
                _, k, v, _ = _qwen35_full_qkv_gate(attn, layer.input_layernorm(res), H_q, H_kv, D)
                _, k = q35.apply_rotary_pos_emb(k, k, cos_c, sin_c)
                dense_k[f_idx, 0, :, start:end, :] = k[0]
                dense_v[f_idx, 0, :, start:end, :] = v[0]
            for start in range(0, S, chunk_size):
                end = min(S, start + chunk_size)
                res = hidden[:, start:end, :]
                cos_c, sin_c = _get_cos_sin(start, end, res)
                q, _, _, gate = _qwen35_full_qkv_gate(attn, layer.input_layernorm(res), H_q, H_kv, D)
                q, _ = q35.apply_rotary_pos_emb(q, q, cos_c, sin_c)
                if end == S:
                    last_prefill_q[f_idx] = q[0, :, -1, :].float().cpu()
                q_pos = torch.arange(start, end, device=device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=device).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q, dense_k[f_idx, :, :, :end, :], dense_v[f_idx, :, :, :end, :],
                    attn_mask=(k_pos <= q_pos), enable_gqa=(H_q != H_kv),
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, end - start, -1) * torch.sigmoid(gate)
                h = res + attn.o_proj(attn_out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h

    logits0 = lm_head(text_model.norm(hidden[:, -1:, :])).squeeze(1)
    del hidden
    torch.cuda.empty_cache()

    # Decode and capture every step's Q across all 16 full layers + generated token text
    tok = int(logits0.argmax(dim=-1).item())
    gen_ids = [tok]
    step_qs = [last_prefill_q]  # step_qs[t] is the Q that predicted gen_ids[t]!
    pos_t = S

    for step in range(args.gen_tokens - 1):
        tok_t = torch.tensor([[tok]], dtype=torch.long, device=device)
        h = text_model.embed_tokens(tok_t)
        pos_3d = torch.full((3, 1, 1), pos_t, dtype=torch.long, device=device)
        cos, sin = text_model.rotary_emb(h, pos_3d)
        q_cur = torch.zeros((num_full, H_q, D), dtype=torch.float32)
        for l_idx, layer in enumerate(text_model.layers[: tcfg.num_hidden_layers]):
            res = h
            h_norm = layer.input_layernorm(res)
            if layer.block_type == "linear_attention":
                out = layer.linear_attn(hidden_states=h_norm, cache_params=linear_cache, attention_mask=None)
                h = res + out
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            else:
                f_idx = full_map[l_idx]
                attn = layer.self_attn
                q, k, v, gate = _qwen35_full_qkv_gate(attn, h_norm, H_q, H_kv, D)
                q, k = q35.apply_rotary_pos_emb(q, k, cos, sin)
                q_cur[f_idx] = q[0, :, 0, :].float().cpu()
                dense_k[f_idx, 0, :, pos_t, :] = k[0, :, 0, :]
                dense_v[f_idx, 0, :, pos_t, :] = v[0, :, 0, :]
                attn_out = F.scaled_dot_product_attention(
                    q, dense_k[f_idx, :, :, : pos_t + 1, :], dense_v[f_idx, :, :, : pos_t + 1, :],
                    enable_gqa=(H_q != H_kv),
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1) * torch.sigmoid(gate)
                h = res + attn.o_proj(attn_out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
        pos_t += 1
        logits = lm_head(text_model.norm(h)).squeeze(1)
        tok = int(logits.argmax(dim=-1).item())
        gen_ids.append(tok)
        step_qs.append(q_cur)

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(gen_text, answers)
    print(f"\nDense RULER: {n_ok}/{n_tot} ({det}) | Out: {gen_text!r}")

    # Map each answer's digit positions in gen_ids
    tok_strs = [tokenizer.decode([tid]) for tid in gen_ids]
    print("Decoded tokens:", [(i, s) for i, s in enumerate(tok_strs)])

    # Identify exact decode step `t` when each answer's FIRST digit is predicted
    target_steps: list[tuple[str, int, list[int]]] = []
    acc = "ALPHA="
    seen = set()
    for t, s in enumerate(tok_strs):
        acc += s
        for name, val in answers.items():
            if name not in seen and f"{name}={val[0]}" in acc:
                seen.add(name)
                # Step t is the step whose Q produced tok_strs[t] (containing the first digit)
                target_steps.append((name, t, needle_blks[name]))
    print("Target first-digit steps:", target_steps)

    # Move prompt K blocks to GPU for blazing fast scorer sweep, freeing the 16.4 GB model first!
    K_prompt = dense_k[:, 0, :, : M * B, :].view(num_full, H_kv, M, B, D).contiguous()
    del dense_k, dense_v, text_model, lm_head, linear_cache
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # Save (K_prompt, step_qs, target_steps) to /tmp so follow-up ablations run in <1s!
    torch.save({"K_prompt": K_prompt.cpu(), "step_qs": torch.stack(step_qs), "target_steps": target_steps, "rope_dim": rope_dim, "M": M, "B": B}, "/tmp/qwen27b_32k_qk.pt")
    print("Saved /tmp/qwen27b_32k_qk.pt for instant follow-up ablations.", flush=True)

    # Inspect RoPE vs NoPE key statistics
    k_min_all = K_prompt.amin(dim=3).float()
    k_max_all = K_prompt.amax(dim=3).float()
    k_rad_all = 0.5 * (k_max_all - k_min_all)
    k_mid_all = 0.5 * (k_max_all + k_min_all)
    k_mean_all = K_prompt.float().mean(dim=3)
    k_std_all = K_prompt.float().std(dim=3)
    k_half_all = K_prompt.float().view(num_full, H_kv, M, 2, B // 2, D).mean(dim=4)
    k_qtr_all = K_prompt.float().view(num_full, H_kv, M, 4, B // 4, D).mean(dim=4)
    # Also compute per-layer-head global channel mean to check DC bias
    k_global_mean = K_prompt.float().mean(dim=(2, 3), keepdim=False)  # (num_full, H_kv, D)

    print(
        f"\nKey Geometry (D={D}, rope=[0:{rope_dim}], nope=[{rope_dim}:{D}]):\n"
        f"  RoPE mean(|k_mid|)={k_mid_all[...,:rope_dim].abs().mean():.3f}, mean(k_rad)={k_rad_all[...,:rope_dim].mean():.3f}, mean(|global_dc|)={k_global_mean[...,:rope_dim].abs().mean():.3f}\n"
        f"  NoPE mean(|k_mid|)={k_mid_all[...,rope_dim:].abs().mean():.3f}, mean(k_rad)={k_rad_all[...,rope_dim:].mean():.3f}, mean(|global_dc|)={k_global_mean[...,rope_dim:].abs().mean():.3f}"
    )

    # Evaluate scorers on RETRIEVAL HEADS (heads where oracle attention mass on needle blocks >= 0.05)
    # Also evaluate BOTH current Q (q[t]) and 1-step lookahead Q (q[t-1])!
    scale = 1.0 / math.sqrt(D)
    eligible_lo, eligible_hi = 4, M - 8

    def score_all_methods(f_idx: int, q_cpu: torch.Tensor) -> dict[str, torch.Tensor]:
        # q_cpu: (H_q, D) -> (H_kv, G, D)
        qg = q_cpu.to(device=device, dtype=torch.float32).view(H_kv, G, D)
        q_abs = qg.abs()

        k_mid = k_mid_all[f_idx]   # (H_kv, M, D)
        k_rad = k_rad_all[f_idx]
        k_mn = k_mean_all[f_idx]
        k_st = k_std_all[f_idx]
        k_hf = k_half_all[f_idx]   # (H_kv, M, 2, D)
        k_qt = k_qtr_all[f_idx]    # (H_kv, M, 4, D)

        def red_max(x): return x.amax(dim=1)  # (H_kv, G, M) -> (H_kv, M)
        def red_mean(x): return x.mean(dim=1)

        s_mid = torch.bmm(qg, k_mid.transpose(1, 2))
        s_rad = torch.bmm(q_abs, k_rad.transpose(1, 2))
        s_mn = torch.bmm(qg, k_mn.transpose(1, 2))
        s_st = torch.bmm(q_abs, k_st.transpose(1, 2))

        # Sub-block means
        s_hf = torch.einsum("hgd,hmcd->hgmc", qg, k_hf).amax(dim=-1)
        s_qt = torch.einsum("hgd,hmcd->hgmc", qg, k_qt).amax(dim=-1)

        # RoPE / NoPE splits (guard when rope_dim == D)
        if 0 < rope_dim < D:
            s_mid_r = torch.bmm(qg[..., :rope_dim], k_mid[..., :rope_dim].transpose(1, 2))
            s_rad_r = torch.bmm(q_abs[..., :rope_dim], k_rad[..., :rope_dim].transpose(1, 2))
            s_mid_n = torch.bmm(qg[..., rope_dim:], k_mid[..., rope_dim:].transpose(1, 2))
            s_rad_n = torch.bmm(q_abs[..., rope_dim:], k_rad[..., rope_dim:].transpose(1, 2))
            s_mn_n = torch.bmm(qg[..., rope_dim:], k_mn[..., rope_dim:].transpose(1, 2))
        else:
            s_mid_r, s_rad_r = s_mid, s_rad
            s_mid_n = s_rad_n = s_mn_n = torch.zeros_like(s_mid)

        # Per-Q-head softmax-normalized (subtract per-Q max/mean across blocks before GQA max!)
        # Wait: if one Q head has a huge constant shift across blocks, GQA max can be dominated by that single Q head!
        def norm_red_max(x):
            x_c = x - x[:, :, eligible_lo:eligible_hi].mean(dim=-1, keepdim=True)
            return x_c.amax(dim=1)

        def zscore_red_max(x):
            el = x[:, :, eligible_lo:eligible_hi]
            x_z = (x - el.mean(dim=-1, keepdim=True)) / (el.std(dim=-1, keepdim=True) + 1e-6)
            return x_z.amax(dim=1)

        # Exact oracle per (H_kv, G, M): max token dot product in block
        k_blk_f = K_prompt[f_idx].float()  # (H_kv, M, B, D)
        dot_tok = torch.einsum("hgd,hmbd->hgmb", qg, k_blk_f) * scale  # (H_kv, G, M, B)
        # Softmax over all M*B tokens per (H_kv, G)
        probs = F.softmax(dot_tok.reshape(H_kv, G, M * B), dim=-1).view(H_kv, G, M, B)
        blk_mass = probs.sum(dim=-1)  # (H_kv, G, M)
        oracle_max_logit = dot_tok.amax(dim=-1)

        out = {
            "_blk_mass_per_q": blk_mass,  # (H_kv, G, M) for per-Q-head needle mass sum
            "oracle_mass": blk_mass.amax(dim=1),
            "oracle_logit_max": red_max(oracle_max_logit),
            "oracle_logit_zmax": zscore_red_max(oracle_max_logit),
            "quest(a=1.0)_max": red_max(s_mid + 1.0 * s_rad),
            "quest(a=1.0)_mean": red_mean(s_mid + 1.0 * s_rad),
            "quest(a=1.0)_cmax": norm_red_max(s_mid + 1.0 * s_rad),
            "quest(a=1.0)_zmax": zscore_red_max(s_mid + 1.0 * s_rad),
            "box(a=0.5)_max": red_max(s_mid + 0.5 * s_rad),
            "box(a=0.25)_max": red_max(s_mid + 0.25 * s_rad),
            "box(a=0.25)_zmax": zscore_red_max(s_mid + 0.25 * s_rad),
            "mid(a=0.0)_max": red_max(s_mid),
            "mid(a=0.0)_zmax": zscore_red_max(s_mid),
            "k_mean_max": red_max(s_mn),
            "k_mean_zmax": zscore_red_max(s_mn),
            "mean+0.5std_max": red_max(s_mn + 0.5 * s_st),
            "mean+1.0std_max": red_max(s_mn + 1.0 * s_st),
            "mean+1.0std_zmax": zscore_red_max(s_mn + 1.0 * s_st),
            "half_mean(2x)_max": red_max(s_hf),
            "half_mean(2x)_zmax": zscore_red_max(s_hf),
            "qtr_mean(4x)_max": red_max(s_qt),
            "qtr_mean(4x)_zmax": zscore_red_max(s_qt),
            "nope_quest_max": red_max(s_mid_n + 1.0 * s_rad_n),
            "nope_quest_zmax": zscore_red_max(s_mid_n + 1.0 * s_rad_n),
            "nope_box025_zmax": zscore_red_max(s_mid_n + 0.25 * s_rad_n),
            "nope_mean_zmax": zscore_red_max(s_mn_n),
            "rope0_nopeQ_zmax": zscore_red_max(s_mid_r + s_mid_n + s_rad_n),
            "ropeQ_only_zmax": zscore_red_max(s_mid_r + s_rad_r),
        }
        return out

    for lag_name, lag in [("CURRENT q[t]", 0), ("1-STEP LOOKAHEAD q[t-1]", 1)]:
        print(f"\n================ SCORER RECALL ON RETRIEVAL HEADS ({lag_name}) ================")
        method_names = None
        stats_116: dict[str, list[int]] = {}
        stats_244: dict[str, list[int]] = {}
        stats_8: dict[str, list[int]] = {}
        n_ret_heads = 0

        for name, t, nblks in target_steps:
            t_use = max(0, t - lag)
            if not nblks:
                continue
            # Always determine retrieval heads from CURRENT q[t] oracle mass!
            for f_idx in range(num_full):
                # Compute oracle mass at t
                sc_now = score_all_methods(f_idx, step_qs[t][f_idx])
                bm_q = sc_now.pop("_blk_mass_per_q")  # (H_kv, G, M)
                om = sc_now["oracle_mass"]  # (H_kv, M)
                if lag == 0:
                    sc_eval = sc_now
                else:
                    sc_eval = score_all_methods(f_idx, step_qs[t_use][f_idx])
                    sc_eval.pop("_blk_mass_per_q", None)
                if method_names is None:
                    method_names = list(sc_eval.keys())
                    for m in method_names:
                        stats_116[m] = [0, 0]
                        stats_244[m] = [0, 0]
                        stats_8[m] = [0, 0]

                elig_nblks = [b for b in nblks if eligible_lo <= b < eligible_hi]
                if not elig_nblks:
                    continue
                for h in range(H_kv):
                    # Sum needle mass per individual query head BEFORE taking group max
                    nb_mass = float(bm_q[h, :, elig_nblks].sum(dim=-1).amax().item())
                    if nb_mass < 0.05:
                        continue
                    n_ret_heads += 1
                    best_nb = max(elig_nblks, key=lambda b: float(om[h, b].item()))
                    for m, sc in sc_eval.items():
                        row = sc[h].clone()
                        row[:eligible_lo] = float("-inf")
                        row[eligible_hi:] = float("-inf")
                        # Rank of best_nb (0 = highest)
                        val = row[best_nb]
                        rank = int((row > val).sum().item())
                        stats_8[m][0] += int(rank < 8)
                        stats_8[m][1] += 1
                        stats_116[m][0] += int(rank < 116)
                        stats_116[m][1] += 1
                        stats_244[m][0] += int(rank < 244)
                        stats_244[m][1] += 1

        print(f"Found {n_ret_heads} active retrieval (needle, layer, kv_head) events with oracle mass >= 5%:")
        assert method_names is not None
        print(f"  {'Method':22s} | {'Top-8 (C=8)':>12s} | {'Top-116 (W=2K)':>15s} | {'Top-244 (W=4K)':>15s}")
        print("  " + "-" * 72)
        for m in method_names:
            c8, tot = stats_8[m]
            c116, _ = stats_116[m]
            c244, _ = stats_244[m]
            if tot == 0:
                continue
            print(f"  {m:22s} | {c8/tot:5.1%} ({c8:3d}) | {c116/tot:6.1%} ({c116:3d}/{tot}) | {c244/tot:6.1%} ({c244:3d}/{tot})")


if __name__ == "__main__":
    main()
