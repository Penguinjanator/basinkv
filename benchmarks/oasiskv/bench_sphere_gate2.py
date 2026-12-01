"""Gate 2 Hard Stress Test: SphereIndex (INT4 / 3-bit / 2-bit WHT + r_2) vs Shrunk-Box Quest on ALL 7 Hard RULER Tasks.

Tests real unquantized BF16 Qwen3-8B (or Qwen2.5-7B) at 32K context across the exact
adversarial failure modes of sparse KV routing:
  - niah_multikey_3 : near-duplicate 12-hex-prefix UUID distractors (index precision!)
  - niah_multivalue : multiple values for one key (per-step fetch cap C!)
  - niah_multiquery : multiple distinct keys (resident budget W!)
  - vt              : multi-hop variable tracking chains
  - cwe             : common word extraction (global aggregation — worst case for top-k!)
  - fwe             : frequent word extraction (global aggregation!)
  - qa_2            : multi-doc semantic retrieval with distractors

Reuses ONE exact Dense BF16 prefill per sample to replay Dense BF16 + 6 OasisKV index variants
apples-to-apples, reporting strict RULER score, exact token parity, and mean KL vs Dense BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.oasiskv.bench_sphere_gate import IndexVariant
from benchmarks.oasiskv.paper.ruler_suite import (
    RULER_MAX_NEW_TOKENS,
    generate_ruler_sample,
    score_ruler_response,
)
from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool


DEFAULT_HARD_TASKS = (
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_2",
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (1, H, S, D); cos, sin: (1, S, D) -> unsqueeze(1) to (1, 1, S, D)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _qkv_proj(attn: Any, hidden_states: torch.Tensor, num_q: int, num_kv: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = hidden_states.shape
    q = attn.q_proj(hidden_states).view(bsz, seq_len, num_q, head_dim)
    k = attn.k_proj(hidden_states).view(bsz, seq_len, num_kv, head_dim)
    v = attn.v_proj(hidden_states).view(bsz, seq_len, num_kv, head_dim)
    # Qwen3 applies per-head RMSNorm to Q and K before transpose/RoPE
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


class QwenStandardRunner:
    """Clean chunked-prefill + Dense/OasisKV decode runner for Qwen2.5 & Qwen3 models."""

    def __init__(self, model: AutoModelForCausalLM, device: torch.device) -> None:
        self.model = model
        self.base = model.model
        self.lm_head = model.lm_head
        self.cfg = model.config
        self.device = device
        self.dtype = next(model.parameters()).dtype
        self.num_layers = self.cfg.num_hidden_layers
        self.num_q = self.cfg.num_attention_heads
        self.num_kv = self.cfg.num_key_value_heads
        self.head_dim = getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_q)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.eos_ids: set[int] = set()
        eos = getattr(self.cfg, "eos_token_id", None)
        if isinstance(eos, int):
            self.eos_ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            self.eos_ids.update(int(x) for x in eos)

    @torch.no_grad()
    def prefill_capture_cpu_kv(
        self, input_ids: torch.Tensor, chunk_size: int = 1024
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Run ONE exact chunked BF16 prefill, returning:
        - logits0: (1, V) on GPU
        - k_cpu_layers: list[L] of (H_kv, S, D) BF16 on CPU
        - v_cpu_layers: list[L] of (H_kv, S, D) BF16 on CPU
        - q_prime_layers: list[L] of (min(4, S), H_q, D) BF16 on GPU
        """
        S = input_ids.shape[1]
        hidden = self.base.embed_tokens(input_ids.to(self.device))  # (1, S, hidden)
        pos_all = torch.arange(S, device=self.device).unsqueeze(0)
        cos_all, sin_all = self.base.rotary_emb(hidden, pos_all)

        k_cpu_layers: list[torch.Tensor] = []
        v_cpu_layers: list[torch.Tensor] = []
        q_prime_layers: list[torch.Tensor] = []

        for layer in self.base.layers:
            attn = layer.self_attn
            k_full = torch.empty((self.num_kv, S, self.head_dim), dtype=self.dtype, device=self.device)
            v_full = torch.empty((self.num_kv, S, self.head_dim), dtype=self.dtype, device=self.device)
            for start in range(0, S, chunk_size):
                end = min(S, start + chunk_size)
                h_norm = layer.input_layernorm(hidden[:, start:end, :])
                _, k, v = _qkv_proj(attn, h_norm, self.num_q, self.num_kv, self.head_dim)
                _, k = _apply_rope(k, k, cos_all[:, start:end, :], sin_all[:, start:end, :])
                k_full[:, start:end, :] = k.squeeze(0)
                v_full[:, start:end, :] = v.squeeze(0)

            k_cpu_layers.append(k_full.cpu())
            v_cpu_layers.append(v_full.cpu())

            k_4d, v_4d = k_full.unsqueeze(0), v_full.unsqueeze(0)
            q_prime = None
            for start in range(0, S, chunk_size):
                end = min(S, start + chunk_size)
                c_len = end - start
                res = hidden[:, start:end, :]
                h_norm = layer.input_layernorm(res)
                q, _, _ = _qkv_proj(attn, h_norm, self.num_q, self.num_kv, self.head_dim)
                q, _ = _apply_rope(q, q, cos_all[:, start:end, :], sin_all[:, start:end, :])
                if end == S:
                    q_prime = q[0, :, -min(4, c_len) :, :].transpose(0, 1).contiguous()
                q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q, k_4d[:, :, :end, :], v_4d[:, :, :end, :],
                    attn_mask=(k_pos <= q_pos), scale=self.scale,
                    enable_gqa=(self.num_q != self.num_kv),
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, c_len, -1)
                h = res + attn.o_proj(attn_out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h
            assert q_prime is not None
            q_prime_layers.append(q_prime)
            del k_full, v_full, k_4d, v_4d

        logits0 = self.lm_head(self.base.norm(hidden[:, -1:, :])).squeeze(1)
        del hidden, cos_all, sin_all
        return logits0, k_cpu_layers, v_cpu_layers, q_prime_layers

    @torch.no_grad()
    def decode_dense(
        self,
        logits0: torch.Tensor,
        k_cpu_layers: list[torch.Tensor],
        v_cpu_layers: list[torch.Tensor],
        max_new_tokens: int,
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Exact Dense BF16 greedy decode (streams KV from GPU if fits, else per-layer GPU load)."""
        S = k_cpu_layers[0].shape[1]
        max_len = S + max_new_tokens + 4
        # On 24 GB L4, 36L x 8 x 32K x 128 x 2 x 2 = 4.7 GB; keep on GPU if enough headroom, else stream layer-by-layer!
        kv_bytes = self.num_layers * 2 * self.num_kv * max_len * self.head_dim * 2
        free_mem, _ = torch.cuda.mem_get_info(self.device)
        keep_on_gpu = (kv_bytes + 1_200_000_000) < free_mem

        if keep_on_gpu:
            dk = [torch.empty((1, self.num_kv, max_len, self.head_dim), dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
            dv = [torch.empty((1, self.num_kv, max_len, self.head_dim), dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
            for l in range(self.num_layers):
                dk[l][0, :, :S, :].copy_(k_cpu_layers[l], non_blocking=True)
                dv[l][0, :, :S, :].copy_(v_cpu_layers[l], non_blocking=True)
        else:
            dk = [torch.empty((1, self.num_kv, max_len, self.head_dim), dtype=self.dtype) for _ in range(self.num_layers)]
            dv = [torch.empty((1, self.num_kv, max_len, self.head_dim), dtype=self.dtype) for _ in range(self.num_layers)]
            for l in range(self.num_layers):
                dk[l][0, :, :S, :].copy_(k_cpu_layers[l])
                dv[l][0, :, :S, :].copy_(v_cpu_layers[l])

        tok = int(logits0.argmax(dim=-1).item())
        tokens = [tok]
        logits_cpu = [logits0.float().cpu()]
        seq_len = S

        for _ in range(max_new_tokens - 1):
            if tok in self.eos_ids:
                break
            tok_t = torch.tensor([[tok]], dtype=torch.long, device=self.device)
            hidden = self.base.embed_tokens(tok_t)
            pos_t = torch.tensor([[seq_len]], dtype=torch.long, device=self.device)
            cos, sin = self.base.rotary_emb(hidden, pos_t)
            for l, layer in enumerate(self.base.layers):
                res = hidden
                h_norm = layer.input_layernorm(res)
                attn = layer.self_attn
                q, k, v = _qkv_proj(attn, h_norm, self.num_q, self.num_kv, self.head_dim)
                q, k = _apply_rope(q, k, cos, sin)
                if keep_on_gpu:
                    dk[l][0, :, seq_len : seq_len + 1, :] = k[0]
                    dv[l][0, :, seq_len : seq_len + 1, :] = v[0]
                    k_use = dk[l][:, :, : seq_len + 1, :]
                    v_use = dv[l][:, :, : seq_len + 1, :]
                else:
                    dk[l][0, :, seq_len : seq_len + 1, :] = k[0].cpu()
                    dv[l][0, :, seq_len : seq_len + 1, :] = v[0].cpu()
                    k_use = dk[l][:, :, : seq_len + 1, :].to(self.device, non_blocking=True)
                    v_use = dv[l][:, :, : seq_len + 1, :].to(self.device, non_blocking=True)
                attn_out = F.scaled_dot_product_attention(
                    q, k_use, v_use, attn_mask=None, scale=self.scale,
                    enable_gqa=(self.num_q != self.num_kv),
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
                hidden = res + attn.o_proj(attn_out)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            seq_len += 1
            lg = self.lm_head(self.base.norm(hidden)).squeeze(1)
            logits_cpu.append(lg.float().cpu())
            tok = int(lg.argmax(dim=-1).item())
            tokens.append(tok)

        del dk, dv
        torch.cuda.empty_cache()
        return tokens, logits_cpu

    @torch.no_grad()
    def decode_oasis_variant(
        self,
        pool: TieredKVPool,
        coord: AsyncPrefetchCoordinator,
        logits0: torch.Tensor,
        q_prime_layers: list[torch.Tensor],
        variant: IndexVariant,
        v_indices: list[dict[str, torch.Tensor]],
        nb: int,
        seq_len_init: int,
        max_new_tokens: int,
        dense_logits_cpu: list[torch.Tensor],
    ) -> tuple[list[int], float]:
        """Run full OasisKV decode driven by `variant`, returning `(tokens, mean_kl)`."""
        cfg = pool.cfg
        W, B = cfg.resident_blocks, cfg.block_size

        def _patched_quest_scores(q, layer, num_valid_blocks, hs=None):
            n_use = min(num_valid_blocks, nb)
            sc = variant.score(q, v_indices[layer], n_use)
            if num_valid_blocks > n_use:
                pad = torch.full(
                    (sc.shape[0], num_valid_blocks - n_use),
                    float("-inf"),
                    device=sc.device,
                    dtype=sc.dtype,
                )
                sc = torch.cat([sc, pad], dim=1)
            return sc

        pool.quest_scores = _patched_quest_scores
        coord.reset_stats()

        # Prime step 0 using this variant's own index
        orig_cap = cfg.transfer_cap_c
        object.__setattr__(cfg, "transfer_cap_c", min(64, cfg.sparse_slots))
        for l in range(self.num_layers):
            coord.submit_lookahead(l, q_prime_layers[l], step=0)
            coord.wait_layer_ready(l)
        object.__setattr__(cfg, "transfer_cap_c", orig_cap)

        tok = int(logits0.argmax(dim=-1).item())
        tokens = [tok]
        kls: list[float] = []
        p0 = torch.softmax(dense_logits_cpu[0], dim=-1)
        q0 = torch.log_softmax(logits0.float().cpu(), dim=-1)
        kls.append(float(F.kl_div(q0, p0, reduction="batchmean").item()))

        pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        seq_len = seq_len_init
        step = 0

        for step_i in range(max_new_tokens - 1):
            if tok in self.eos_ids:
                break
            step += 1
            pos_t = seq_len
            pos_buf.fill_(pos_t)
            tok_t = torch.tensor([[tok]], dtype=torch.long, device=self.device)
            hidden = self.base.embed_tokens(tok_t)
            cos, sin = self.base.rotary_emb(hidden, pos_buf.view(1, 1))
            blk, off = pos_t // B, pos_t % B

            for l, layer in enumerate(self.base.layers):
                coord.wait_layer_ready(l)
                res = hidden
                h_norm = layer.input_layernorm(res)
                attn = layer.self_attn
                q, k, v = _qkv_proj(attn, h_norm, self.num_q, self.num_kv, self.head_dim)
                q, k = _apply_rope(q, k, cos, sin)

                pool.append_token_layer(l, k[0, :, 0, :], v[0, :, 0, :])

                rem = pool.layer_seq_len[l] % B
                last_valid = B if rem == 0 else rem
                valid_len = (W - 1) * B + last_valid
                k_res = pool.gpu_k[l].view(1, self.num_kv, W * B, self.head_dim)[:, :, :valid_len, :]
                v_res = pool.gpu_v[l].view(1, self.num_kv, W * B, self.head_dim)[:, :, :valid_len, :]
                attn_out = F.scaled_dot_product_attention(
                    q, k_res, v_res, attn_mask=None, scale=self.scale,
                    enable_gqa=(self.num_q != self.num_kv),
                )
                coord.submit_lookahead(l, q[0, :, 0, :].contiguous(), step=step)
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
                hidden = res + attn.o_proj(attn_out)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

            for l in range(self.num_layers):
                coord.wait_layer_ready(l)
            seq_len += 1
            lg = self.lm_head(self.base.norm(hidden)).squeeze(1)
            if step_i + 1 < len(dense_logits_cpu):
                p_ref = torch.softmax(dense_logits_cpu[step_i + 1], dim=-1)
                q_log = torch.log_softmax(lg.float().cpu(), dim=-1)
                kls.append(float(F.kl_div(q_log, p_ref, reduction="batchmean").item()))
            tok = int(lg.argmax(dim=-1).item())
            tokens.append(tok)

        torch.cuda.synchronize()
        return tokens, (sum(kls) / max(1, len(kls)))


@torch.no_grad()
def run_gate2(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    print(f"Loading {args.model} (BF16) on {torch.cuda.get_device_name(0)}...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    runner = QwenStandardRunner(model, device)
    print(
        f"Loaded in {time.time() - t0:.1f}s | L={runner.num_layers}, Hq={runner.num_q}, Hkv={runner.num_kv}, D={runner.head_dim}",
        flush=True,
    )

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    D = runner.head_dim
    # Byte budget for D=128 (or scaled linearly with D):
    # Quest BF16 = 4*D, Quest INT8 = 2*D+8, Centroid INT8 = D+4, Sphere INT4 = D/2+12, 3-bit = 3*D/8+12, 2-bit = D/4+12
    rope_dim = D // 2  # standard full-RoPE models: split low/high frequency halves
    variants = [
        IndexVariant("Quest BF16 a=0.25", 4 * D, "quest_bf16", 0.25, rope_dim=rope_dim),
        IndexVariant("Quest INT8 a=0.25", 2 * D + 8, "quest_int8", 0.25, rope_dim=rope_dim),
        IndexVariant("Centroid INT8 b=0.00", D + 4, "centroid_int8", 0.00, rope_dim=rope_dim),
        IndexVariant("Sphere INT4 WHT b=0.10", D // 2 + 12, "sphere_int4_wht", 0.10, rope_dim=rope_dim),
        IndexVariant("Sphere 3-bit WHT b=0.10", (3 * D) // 8 + 12, "sphere_3bit_wht", 0.10, rope_dim=rope_dim),
        IndexVariant("Sphere 2-bit WHT b=0.10", D // 4 + 12, "sphere_2bit_wht", 0.10, rope_dim=rope_dim),
    ]

    # Allocate ONE reusable TieredKVPool sized for max prompt + gen
    max_gen = max(RULER_MAX_NEW_TOKENS[t] for t in tasks)
    max_seq = args.context + max_gen + 128
    ocfg = OasisConfig(
        num_layers=runner.num_layers,
        num_q_heads=runner.num_q,
        num_kv_heads=runner.num_kv,
        head_dim=runner.head_dim,
        block_size=16,
        max_seq_len=max_seq,
        resident_tokens=args.resident_tokens,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=args.transfer_cap_c,
        kv_dtype=torch.bfloat16,
        pcie_quant="int8",
        quest_alpha=0.25,
    )
    pool = TieredKVPool(ocfg, device=device)
    if args.disable_uva:
        pool._uva_ext = None
    coord = AsyncPrefetchCoordinator(pool)
    B = ocfg.block_size

    # Stats: arm -> task -> list[dict]
    arm_names = ["Dense BF16"] + [v.name for v in variants]
    results_by_arm_task: dict[str, dict[str, list[dict[str, Any]]]] = {
        a: defaultdict(list) for a in arm_names
    }

    for task in tasks:
        max_new = RULER_MAX_NEW_TOKENS[task]
        for s_idx in range(args.n_per_task):
            sample = generate_ruler_sample(
                task,
                args.context,
                sample_idx=s_idx,
                seed=args.seed,
                tokenizer=tokenizer,
                enable_thinking=False,
                context_window=args.context + max_new + 64,
            )
            prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long)
            S = input_ids.shape[1]
            nb = S // B
            t_s = time.time()
            logits0, k_cpu_layers, v_cpu_layers, q_prime_layers = runner.prefill_capture_cpu_kv(
                input_ids, chunk_size=1024
            )
            dense_toks, dense_logits = runner.decode_dense(logits0, k_cpu_layers, v_cpu_layers, max_new)
            dense_text = tokenizer.decode(dense_toks, skip_special_tokens=True)
            d_res = score_ruler_response(task, dense_text, sample.expected, enable_thinking=False)
            results_by_arm_task["Dense BF16"][task].append(
                {"score": d_res.score, "em": float(d_res.exact_match), "parity": 1.0, "kl": 0.0}
            )

            # Load exact prefill KV into OasisKV pool ONCE and snapshot clean unprimed state
            pool.free_request(0)
            for l in range(runner.num_layers):
                pool.prefill_layer(l, k_cpu_layers[l].to(device), v_cpu_layers[l].to(device))
            snap_gpu_k = pool.gpu_k.cpu().clone()
            snap_gpu_v = pool.gpu_v.cpu().clone()
            snap_g2c = pool.gpu_to_cpu.cpu().clone()
            snap_c2g = pool.cpu_to_gpu.cpu().clone()
            snap_lrs = pool.last_selected_step.cpu().clone()

            # Build per-layer block views (H_kv, nb, B, D) on CPU, move layer-by-layer to GPU for index build
            line_parts = [f"[{task} #{s_idx} S={S}] Dense={d_res.score:.2f}"]
            for v in variants:
                pool.gpu_k.copy_(snap_gpu_k)
                pool.gpu_v.copy_(snap_gpu_v)
                pool.gpu_to_cpu.copy_(snap_g2c)
                pool.cpu_to_gpu.copy_(snap_c2g)
                pool.last_selected_step.copy_(snap_lrs)
                pool.decode_step = 0
                for l in range(runner.num_layers):
                    pool.req_layer_seq_len[0][l] = S

                v_indices = []
                for l in range(runner.num_layers):
                    k_blk = k_cpu_layers[l][:, : nb * B, :].view(runner.num_kv, nb, B, D).to(device)
                    v_indices.append(v.build(k_blk))
                    del k_blk

                o_toks, mean_kl = runner.decode_oasis_variant(
                    pool, coord, logits0, q_prime_layers, v, v_indices, nb, S, max_new, dense_logits
                )
                o_text = tokenizer.decode(o_toks, skip_special_tokens=True)
                o_res = score_ruler_response(task, o_text, sample.expected, enable_thinking=False)
                n_cmp = max(len(dense_toks), len(o_toks), 1)
                parity = sum(1 for a, b in zip(o_toks, dense_toks) if a == b) / n_cmp
                results_by_arm_task[v.name][task].append(
                    {"score": o_res.score, "em": float(o_res.exact_match), "parity": parity, "kl": mean_kl}
                )
                short_tag = v.name.split()[0][:3] + v.name.split()[1]
                line_parts.append(f"{short_tag}={o_res.score:.2f}(KL={mean_kl:.3f})")
                del v_indices

            print(" | ".join(line_parts) + f" [{time.time() - t_s:.1f}s]", flush=True)
            del k_cpu_layers, v_cpu_layers, q_prime_layers, dense_logits, logits0
            gc.collect()
            torch.cuda.empty_cache()

    # Print final Gate 2 summary table
    print(f"\n=== GATE 2 HARD RULER STRESS TEST ({args.model}, ctx={args.context}, n={args.n_per_task}/task, W={args.resident_tokens}, C={args.transfer_cap_c}) ===")
    header = f"{'Arm':26s} | {'B/blk':>5s} | " + " | ".join(f"{t[:8]:>8s}" for t in tasks) + " |   Mean | Parity | MeanKL"
    print(header)
    print("-" * len(header))
    b_map = {"Dense BF16": 0} | {v.name: v.bytes_per_block for v in variants}
    summary_json: dict[str, Any] = {"model": args.model, "context": args.context, "n_per_task": args.n_per_task, "arms": {}}
    for arm in arm_names:
        cols = []
        all_scores, all_par, all_kl = [], [], []
        arm_tasks: dict[str, float] = {}
        for t in tasks:
            recs = results_by_arm_task[arm][t]
            ms = sum(r["score"] for r in recs) / max(1, len(recs))
            cols.append(f"{100.0 * ms:7.1f}%")
            arm_tasks[t] = round(100.0 * ms, 2)
            all_scores.extend(r["score"] for r in recs)
            all_par.extend(r["parity"] for r in recs)
            all_kl.extend(r["kl"] for r in recs)
        mean_sc = 100.0 * sum(all_scores) / max(1, len(all_scores))
        mean_pa = 100.0 * sum(all_par) / max(1, len(all_par))
        mean_kl = sum(all_kl) / max(1, len(all_kl))
        b_str = "  N/A" if arm == "Dense BF16" else f"{b_map[arm]:5d}"
        print(f"{arm:26s} | {b_str} | " + " | ".join(cols) + f" | {mean_sc:5.1f}% | {mean_pa:5.1f}% | {mean_kl:.4f}")
        summary_json["arms"][arm] = {
            "bytes_per_block": b_map[arm],
            "tasks": arm_tasks,
            "mean_score": round(mean_sc, 2),
            "mean_parity": round(mean_pa, 2),
            "mean_kl": round(mean_kl, 5),
        }
    print("GATE2_JSON:" + json.dumps(summary_json), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--n-per-task", type=int, default=2)
    ap.add_argument("--resident-tokens", type=int, default=2048)
    ap.add_argument("--transfer-cap-c", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", default=",".join(DEFAULT_HARD_TASKS))
    ap.add_argument("--disable-uva", action="store_true", help="Use pinned cudaMemcpyAsync fallback (required on vGPU/haishare 256MB DEVICEMAP cap)")
    run_gate2(ap.parse_args())
