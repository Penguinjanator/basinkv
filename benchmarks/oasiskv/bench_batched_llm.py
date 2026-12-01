"""Stage 3 Multi-Request Batched Long-Context Serving Benchmark on Colab L4.

Benchmarks `Qwen/Qwen2.5-3B-Instruct` serving `B_req = 1, 4, 8` CONCURRENT 64K-context requests
(up to 512K total active context on ONE 22 GB NVIDIA L4 GPU, where standard Dense HBM OOMs at B=1!)
using native batched OasisKV+ INT8-over-PCIe (`W_res = 2,048` per request) + a single 36-layer
multi-stream batched CUDA Graph.

Crucial isolation proof:
  - Every request in the batch has a DIFFERENT unique 7-digit vault passkey planted at a DIFFERENT
    prompt depth (15% .. 85%) AND a slightly staggered ragged prompt length (65536 + 3*r) so block
    boundaries fire asynchronously across requests.
  - Verifies ALL `B_req / B_req` concurrent requests simultaneously recover their OWN unique passkey.
"""

from __future__ import annotations

import copy
import gc
import time
from typing import Literal

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool


def build_niah_prompt(tokenizer, target_tokens: int, needle_depth: float, passkey: str) -> torch.Tensor:
    filler_sentence = (
        "The quarterly logistics audit confirmed that regional warehouse inventory levels "
        "remained within seasonal tolerance bands across all distribution hubs. "
    )
    needle = f"\nIMPORTANT ARCHIVE RECORD: The secret vault authorization passkey is {passkey}. Remember this exact passkey.\n"
    question = (
        "\nBased strictly on the archive record above, first state the exact secret vault "
        "authorization passkey digits, and then write a concise two-sentence compliance summary "
        "confirming the quarterly logistics audit findings:\nPasskey: "
    )

    filler_ids = tokenizer.encode(filler_sentence, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    question_ids = tokenizer.encode(question, add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    body_budget = max(512, target_tokens - len(needle_ids) - len(question_ids) - len(bos))
    before_budget = int(body_budget * needle_depth)
    after_budget = body_budget - before_budget

    def _repeat_to(ids: list[int], n: int) -> list[int]:
        reps = (n // len(ids)) + 1
        return (ids * reps)[:n]

    full_ids = bos + _repeat_to(filler_ids, before_budget) + needle_ids + _repeat_to(filler_ids, after_budget) + question_ids
    return torch.tensor([full_ids], dtype=torch.long)


def configure_yarn_rope(model: AutoModelForCausalLM, ctx_len: int) -> None:
    if ctx_len <= 32768:
        return
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    cfg = copy.deepcopy(model.config)
    factor = 4.0 if ctx_len > 65536 else 2.0
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        rope_theta = cfg.rope_parameters.get("rope_theta", rope_theta)
    cfg.rope_parameters = {
        "rope_type": "yarn",
        "factor": factor,
        "original_max_position_embeddings": 32768,
        "rope_theta": rope_theta,
    }
    cfg.max_position_embeddings = max(ctx_len + 512, 131072)
    device = next(model.parameters()).device
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(device)
    print(f"  [RoPE] Enabled YaRN scaling (factor={factor}) for {ctx_len} context.")


class BatchedOasisQwen2Runner:
    """Serves `B_req` concurrent ragged-length long-context requests in ONE multi-stream CUDA Graph."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        batch_size: int,
        max_seq_len: int,
        resident_tokens: int = 2048,
        block_size: int = 16,
        sink_blocks: int = 4,
        local_blocks: int = 8,
        transfer_cap_c: int = 4,
        pcie_quant: Literal["none", "int8"] = "int8",
        max_decode_tokens: int = 128,
    ) -> None:
        self.model = model
        mcfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.batch_size = batch_size
        self.num_layers = mcfg.num_hidden_layers
        self.num_q_heads = mcfg.num_attention_heads
        self.num_kv_heads = mcfg.num_key_value_heads
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
        self.max_decode_tokens = max_decode_tokens

        self.ocfg = OasisConfig(
            num_layers=self.num_layers,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            block_size=block_size,
            max_seq_len=max_seq_len,
            resident_tokens=resident_tokens,
            sink_blocks=sink_blocks,
            local_blocks=local_blocks,
            transfer_cap_c=transfer_cap_c,
            kv_dtype=self.dtype,
            pcie_quant=pcie_quant,
            batch_size=batch_size,
        )
        self.pool = TieredKVPool(self.ocfg, device=self.device)
        self.coord = AsyncPrefetchCoordinator(self.pool)
        self.step = 0
        self._prompt_lens = [0] * batch_size

        W, B, M = self.ocfg.resident_blocks, self.ocfg.block_size, self.ocfg.max_blocks
        self._ids_buf = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((batch_size,), dtype=torch.long, device=self.device)
        self._rel_pos_buf = torch.zeros((batch_size,), dtype=torch.long, device=self.device)
        self._step_buf = torch.ones((1,), dtype=torch.long, device=self.device)
        self._req_arange = torch.arange(batch_size, dtype=torch.long, device=self.device)

        # Per-request precomputed decode RoPE tables: (B_req, max_decode_tokens, D)
        self._decode_cos = torch.ones((batch_size, max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._decode_sin = torch.zeros((batch_size, max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        # Per-request static attention mask & eligible block mask
        self._static_attn_mask = torch.zeros((batch_size, 1, 1, W * B), dtype=torch.bool, device=self.device)
        self._eligible_mask = torch.zeros((batch_size, M), dtype=torch.bool, device=self.device)
        # Persistent per-layer lookahead query buffers (safe across fg_stream / bg_stream)
        self._q_look_buf = torch.empty(
            (self.num_layers, batch_size, self.num_q_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._preds_out = torch.empty((batch_size,), dtype=torch.long, device=self.device)
        self._decode_graph: torch.cuda.CUDAGraph | None = None
        self._capture_decode_graph()

    @torch.no_grad()
    def _graph_step_body(self) -> None:
        base = self.model.model
        B_req = self.batch_size
        W, B = self.ocfg.resident_blocks, self.ocfg.block_size

        hidden = base.embed_tokens(self._ids_buf)  # (B_req, 1, H)
        cos = self._decode_cos[self._req_arange, self._rel_pos_buf].unsqueeze(1)  # (B_req, 1, D)
        sin = self._decode_sin[self._req_arange, self._rel_pos_buf].unsqueeze(1)

        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)

            q = attn.q_proj(h_norm).view(B_req, 1, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(B_req, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(B_req, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # 1-kernel batched ragged append across ALL B_req requests simultaneously!
            k_flat = k.squeeze(2).reshape(B_req * self.num_kv_heads, self.head_dim)
            v_flat = v.squeeze(2).reshape(B_req * self.num_kv_heads, self.head_dim)
            self.pool.append_token_graph_safe(l_idx, k_flat, v_flat, self._pos_buf)

            # Zero-copy batched GQA SDPA across all B_req requests in ONE launch!
            k_res = self.pool.gpu_k[l_idx].view(B_req, self.num_kv_heads, W * B, self.head_dim)
            v_res = self.pool.gpu_v[l_idx].view(B_req, self.num_kv_heads, W * B, self.head_dim)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_res,
                v_res,
                attn_mask=self._static_attn_mask,
                enable_gqa=(self.num_q_heads != self.num_kv_heads),
            )

            # Fork batched Quest + TopK + Fused Delta Evict + CUDA UVA PCIe Gather for ALL B_req requests!
            self._q_look_buf[l_idx].copy_(q.squeeze(2))
            self.coord.submit_lookahead_graph_safe(
                l_idx, self._q_look_buf[l_idx], self._step_buf, self._eligible_mask
            )

            attn_out = attn_out.transpose(1, 2).reshape(B_req, 1, -1)
            hidden = res + attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(1)  # (B_req, V)
        self._preds_out.copy_(logits.argmax(dim=-1))
        self.coord.join_bg_stream_graph_safe()

    def _capture_decode_graph(self) -> None:
        cfg = self.ocfg
        dummy_end = min(cfg.max_blocks, cfg.sink_blocks + cfg.sparse_slots)
        try:
            self.pool.cpu_k[:, :, cfg.sink_blocks : dummy_end].zero_()
            self.pool.cpu_v[:, :, cfg.sink_blocks : dummy_end].zero_()
            if self.pool.cpu_k_scale is not None and self.pool.cpu_v_scale is not None:
                self.pool.cpu_k_scale[:, :, cfg.sink_blocks : dummy_end].fill_(1.0)
                self.pool.cpu_v_scale[:, :, cfg.sink_blocks : dummy_end].fill_(1.0)

            self._static_attn_mask.fill_(True)
            self._eligible_mask.zero_()
            self._eligible_mask[:, cfg.sink_blocks : dummy_end] = True
            self._pos_buf.fill_(cfg.sink_blocks * cfg.block_size)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._graph_step_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._graph_step_body()
            self._decode_graph = g
            torch.cuda.synchronize(self.device)
        finally:
            self.pool.gpu_k.zero_()
            self.pool.gpu_v.zero_()
            self.pool.k_min.zero_()
            self.pool.k_max.zero_()
            self.pool.gpu_to_cpu.fill_(-1)
            self.pool.cpu_to_gpu.fill_(-1)
            self.pool.last_selected_step.zero_()
            self._static_attn_mask.zero_()
            self._eligible_mask.zero_()
            self.coord.reset_stats()

    @torch.no_grad()
    def prefill_request(self, req_idx: int, input_ids: torch.Tensor, chunk_size: int = 2048) -> int:
        """Chunked prefill for one request slot `req_idx`, returning its first predicted token ID."""
        input_ids = input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        if seq_len <= self.ocfg.resident_tokens:
            raise ValueError(
                f"BatchedOasisQwen2Runner requires long-context prompts (> resident_tokens={self.ocfg.resident_tokens}), "
                f"got seq_len={seq_len}"
            )
        self._prompt_lens[req_idx] = seq_len
        base = self.model.model
        hidden = base.embed_tokens(input_ids)

        pos_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden, pos_ids)

        # Precompute this request's decode RoPE tables
        dec_pos = torch.arange(seq_len, seq_len + self.max_decode_tokens, device=self.device).unsqueeze(0)
        dummy_dec = torch.empty((1, self.max_decode_tokens, self.model.config.hidden_size), dtype=self.dtype, device=self.device)
        d_cos, d_sin = base.rotary_emb(dummy_dec, dec_pos)
        self._decode_cos[req_idx].copy_(d_cos.squeeze(0))
        self._decode_sin[req_idx].copy_(d_sin.squeeze(0))
        del dummy_dec, d_cos, d_sin

        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            k_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            v_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)

            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                h_norm = layer.input_layernorm(hidden[:, start:end, :])
                k = attn.k_proj(h_norm).view(1, end - start, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = attn.v_proj(h_norm).view(1, end - start, self.num_kv_heads, self.head_dim).transpose(1, 2)
                c_s, s_s = cos[:, start:end, :], sin[:, start:end, :]
                _, k = apply_rotary_pos_emb(k, k, c_s, s_s)
                k_full[:, start:end, :] = k.squeeze(0)
                v_full[:, start:end, :] = v.squeeze(0)

            self.pool.prefill_layer(l_idx, k_full, v_full, req_idx=req_idx)

            k_4d = k_full.unsqueeze(0)
            v_4d = v_full.unsqueeze(0)
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                c_len = end - start
                res = hidden[:, start:end, :]
                h_norm = layer.input_layernorm(res)
                q = attn.q_proj(h_norm).view(1, c_len, self.num_q_heads, self.head_dim).transpose(1, 2)
                c_s, s_s = cos[:, start:end, :], sin[:, start:end, :]
                q, _ = apply_rotary_pos_emb(q, q, c_s, s_s)

                k_slice = k_4d[:, :, :end, :]
                v_slice = v_4d[:, :, :end, :]
                q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                cmask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(
                    q, k_slice, v_slice, attn_mask=cmask, enable_gqa=(self.num_q_heads != self.num_kv_heads)
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, c_len, -1)
                h = res + attn.o_proj(attn_out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h

                if end == seq_len:
                    q_last = q[0, :, -1, :].contiguous()
                    orig_cap = self.ocfg.transfer_cap_c
                    object.__setattr__(self.ocfg, "transfer_cap_c", min(64, self.ocfg.sparse_slots))
                    self.coord.submit_lookahead(l_idx, q_last, step=0, req_idx=req_idx)
                    self.coord.wait_layer_ready(l_idx, req_idx=req_idx)
                    object.__setattr__(self.ocfg, "transfer_cap_c", orig_cap)

            del k_full, v_full, k_4d, v_4d

        # Set this request's static attention & eligible masks
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        rem = seq_len % B
        last_valid = B if (seq_len > 0 and rem == 0) else rem
        self._static_attn_mask[req_idx].zero_()
        self._static_attn_mask[req_idx, :, :, : (W - 1) * B] = True
        if last_valid > 0:
            self._static_attn_mask[req_idx, :, :, (W - 1) * B : (W - 1) * B + last_valid] = True

        local_start_blk = self.pool.local_window_start_block(0, req_idx=req_idx)
        self._eligible_mask[req_idx].zero_()
        if local_start_blk > cfg.sink_blocks:
            self._eligible_mask[req_idx, cfg.sink_blocks : local_start_blk] = True

        first_logits = self.model.lm_head(base.norm(hidden[:, -1:, :])).squeeze(1)
        first_tok = int(first_logits.argmax(dim=-1).item())
        del hidden, cos, sin, first_logits
        torch.cuda.empty_cache()
        return first_tok

    @torch.no_grad()
    def decode_step_batched(self, token_ids: list[int]) -> list[int]:
        """Advance ALL `batch_size` concurrent ragged-length requests by 1 token in ONE CUDA Graph replay."""
        assert self._decode_graph is not None
        if len(token_ids) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} token_ids, got {len(token_ids)}")
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size

        # Validate all requests BEFORE mutating step counter or rotating any tail blocks
        pos_list: list[int] = []
        rel_list: list[int] = []
        for r in range(self.batch_size):
            pos_r = self.pool.req_layer_seq_len[r][0]
            if pos_r >= cfg.max_seq_len:
                raise RuntimeError(f"Request {r} exceeded max_seq_len ({cfg.max_seq_len})")
            rel_r = pos_r - self._prompt_lens[r]
            if rel_r < 0 or rel_r >= self.max_decode_tokens:
                raise RuntimeError(f"Request {r} exceeded max_decode_tokens ({self.max_decode_tokens})")
            pos_list.append(pos_r)
            rel_list.append(rel_r)

        self.step += 1
        flush_reqs: list[tuple[int, int, int]] = []
        for r in range(self.batch_size):
            pos_r = pos_list[r]
            blk = pos_r // B
            off = pos_r % B
            if off == 0:
                for l_idx in range(self.num_layers):
                    self.pool.prepare_new_tail_block(l_idx, blk, req_idx=r)
                self._static_attn_mask[r, :, :, (W - 1) * B : W * B] = False
                newly_elig = blk - cfg.local_blocks
                if newly_elig >= cfg.sink_blocks:
                    self._eligible_mask[r, newly_elig] = True
            self._static_attn_mask[r, :, :, (W - 1) * B + off] = True
            if off == B - 1:
                slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
                flush_reqs.append((r, slot, blk))

        self._ids_buf.copy_(torch.tensor(token_ids, dtype=torch.long).view(self.batch_size, 1))
        self._pos_buf.copy_(torch.tensor(pos_list, dtype=torch.long))
        self._rel_pos_buf.copy_(torch.tensor(rel_list, dtype=torch.long))
        self._step_buf.fill_(self.step)

        self._decode_graph.replay()

        for r in range(self.batch_size):
            for l_idx in range(self.num_layers):
                self.pool.req_layer_seq_len[r][l_idx] += 1
        for r, slot, blk in flush_reqs:
            for l_idx in range(self.num_layers):
                self.pool._flush_block_to_cpu(l_idx, slot, blk, req_idx=r)

        return self._preds_out.tolist()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"=== BATCHED MULTI-REQUEST OASISKV BENCHMARK on {props.name} ({props.total_memory / 1024**3:.1f} GB) ===")

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_name} (FP16)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cuda:0"
    ).eval()

    ctx_len = 65536
    configure_yarn_rope(model, ctx_len)
    gen_tokens = 64

    # 8 distinct 7-digit passkeys planted at 8 distinct depths (15% .. 85%) with ragged lengths!
    passkeys = ["8492715", "3104829", "7751903", "6284051", "9031476", "4829160", "5517284", "2690438"]
    depths = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]

    for batch_size in (1, 4, 8):
        total_ctx = batch_size * ctx_len
        print(f"\n==================== BATCH = {batch_size} x 64K ({total_ctx // 1024}K TOTAL ACTIVE CONTEXT) ====================")
        torch.cuda.reset_peak_memory_stats(device)

        runner = BatchedOasisQwen2Runner(
            model,
            batch_size=batch_size,
            max_seq_len=ctx_len + 128,
            resident_tokens=2048,
            block_size=16,
            sink_blocks=4,
            local_blocks=8,
            transfer_cap_c=4,
            pcie_quant="int8",
            max_decode_tokens=gen_tokens + 32,
        )

        # Prefill each request with its own unique passkey, depth, and staggered ragged length!
        next_toks: list[int] = []
        t_pre0 = time.perf_counter()
        for r in range(batch_size):
            # Stagger prompt length by +3*r so requests cross block boundaries on different decode steps
            p_ids = build_niah_prompt(tokenizer, target_tokens=ctx_len + 3 * r, needle_depth=depths[r], passkey=passkeys[r])
            first_t = runner.prefill_request(r, p_ids, chunk_size=2048)
            next_toks.append(first_t)
        runner.coord.reset_stats()
        t_pre = time.perf_counter() - t_pre0
        print(f"  Prefilled {batch_size} ragged 64K requests in {t_pre:.1f}s (lengths: {[runner._prompt_lens[r] for r in range(batch_size)]})")

        gen_outs = [[t] for t in next_toks]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            next_toks = runner.decode_step_batched(next_toks)
            for r in range(batch_size):
                gen_outs[r].append(next_toks[r])
        runner.coord.sync_stats()
        t1 = time.perf_counter()

        step_ms = (t1 - t0) * 1000.0 / (gen_tokens - 1)
        per_req_tps = 1000.0 / step_ms
        agg_tps = batch_size * per_req_tps
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        pcie_mb = runner.coord.stats.total_pcie_bytes / (1024**2) / (gen_tokens - 1)

        hits = 0
        for r in range(batch_size):
            txt = tokenizer.decode(gen_outs[r], skip_special_tokens=True)
            ok = passkeys[r] in txt
            hits += int(ok)
            print(f"    Req {r} (depth={int(depths[r]*100):2d}%, key={passkeys[r]}): {'PASS' if ok else 'FAIL'} | Out: {txt[:64]!r}")

        print(
            f"  [SUMMARY B={batch_size}x64K | INT8-PCIe C=4 | Graph] "
            f"Step: {step_ms:5.2f} ms | Per-Req: {per_req_tps:5.1f} tok/s | "
            f"AGGREGATE: {agg_tps:6.1f} tok/s | Peak VRAM: {peak_gb:5.2f} GB / 22.0 GB | "
            f"Needles: {hits}/{batch_size} PASS | PCIe: {pcie_mb:.2f} MB/step"
        )
        del runner
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
