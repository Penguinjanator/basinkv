"""Stage 4: Qwen2.5-7B-Instruct (15.2 GB FP16) at 32K, 64K, and 128K Context on a Single 22 GB L4.

At 128K context, Qwen2.5-7B's FP16 KV cache alone (7.50 GB) + model weights (15.2 GB) = 22.7 GB,
physically exceeding an NVIDIA L4's 22.0 GB VRAM even with zero activations.
OasisKV+ INT8-over-PCIe + multi-stream CUDA Graph + CUDA-graphed 0.5B drafter runs 7B at 128K
inside ~17.5-18.5 GB VRAM with exact Needle-in-a-Haystack retrieval and faster decode than Dense 32K.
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

    def _rep(ids: list[int], n: int) -> list[int]:
        return (ids * ((n // len(ids)) + 1))[:n]

    full_ids = bos + _rep(filler_ids, before_budget) + needle_ids + _rep(filler_ids, after_budget) + question_ids
    return torch.tensor([full_ids], dtype=torch.long)


def configure_rope_for_context(model: AutoModelForCausalLM, orig_rotary, ctx_len: int) -> None:
    if ctx_len <= 32768:
        model.model.rotary_emb = orig_rotary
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


class StaticDraftRunner:
    def __init__(self, model: AutoModelForCausalLM, max_len: int = 1024) -> None:
        self.model = model
        mcfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.num_layers = mcfg.num_hidden_layers
        self.num_q_heads = mcfg.num_attention_heads
        self.num_kv_heads = mcfg.num_key_value_heads
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
        self.max_len = max_len

        self.k_cache = torch.zeros(
            (self.num_layers, 1, self.num_kv_heads, max_len, self.head_dim), dtype=self.dtype, device=self.device
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.attn_mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool, device=self.device)
        self.seq_len = 0

        dummy_h = torch.empty((1, max_len, mcfg.hidden_size), dtype=self.dtype, device=self.device)
        cos_all, sin_all = model.model.rotary_emb(dummy_h, torch.arange(max_len, device=self.device).unsqueeze(0))
        self.cos_table = cos_all.squeeze(0).contiguous()
        self.sin_table = sin_all.squeeze(0).contiguous()

        self._tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._out_tok = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture_graph()

    @torch.no_grad()
    def _single_step_body(self) -> None:
        base = self.model.model
        hidden = base.embed_tokens(self._tok_buf)
        cos = self.cos_table.index_select(0, self._pos_buf).unsqueeze(0)
        sin = self.sin_table.index_select(0, self._pos_buf).unsqueeze(0)
        self.attn_mask.index_fill_(3, self._pos_buf, True)

        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)
            q = attn.q_proj(h_norm).view(1, 1, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k_cache[l_idx].index_copy_(2, self._pos_buf, k)
            self.v_cache[l_idx].index_copy_(2, self._pos_buf, v)
            attn_out = F.scaled_dot_product_attention(
                q, self.k_cache[l_idx], self.v_cache[l_idx],
                attn_mask=self.attn_mask, enable_gqa=(self.num_q_heads != self.num_kv_heads),
            )
            hidden = res + attn.o_proj(attn_out.transpose(1, 2).reshape(1, 1, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden))
        self._out_tok.copy_(logits[0, 0].argmax(dim=-1, keepdim=True))

    def _capture_graph(self) -> None:
        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._single_step_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._single_step_body()
            self._graph = g
        finally:
            self.attn_mask.zero_()
            self.seq_len = 0

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> None:
        self.attn_mask.zero_()
        ids = input_ids[:, -(self.max_len - 128) :].to(self.device)
        s_len = ids.shape[1]
        base = self.model.model
        hidden = base.embed_tokens(ids)
        pos = torch.arange(s_len, device=self.device)
        cos = self.cos_table.index_select(0, pos).unsqueeze(0)
        sin = self.sin_table.index_select(0, pos).unsqueeze(0)
        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)
            q = attn.q_proj(h_norm).view(1, s_len, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, s_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, s_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k_cache[l_idx, :, :, :s_len, :].copy_(k)
            self.v_cache[l_idx, :, :, :s_len, :].copy_(v)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=(self.num_q_heads != self.num_kv_heads)
            )
            hidden = res + attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, s_len, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        self.attn_mask[:, :, :, :s_len] = True
        self.seq_len = s_len

    @torch.no_grad()
    def step(self, token_id: int) -> int:
        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(self.seq_len)
        assert self._graph is not None
        self._graph.replay()
        self.seq_len += 1
        return int(self._out_tok.item())

    @torch.no_grad()
    def rewind(self, new_len: int) -> None:
        if new_len < self.seq_len:
            self.attn_mask[:, :, :, new_len : self.seq_len] = False
            self.seq_len = new_len


class Oasis7BRunner:
    """Memory-tight multi-stream CUDA-graphed OasisKV runner for Qwen2.5-7B-Instruct up to 128K on 22 GB L4."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        max_seq_len: int,
        resident_tokens: int = 2048,
        block_size: int = 16,
        sink_blocks: int = 4,
        local_blocks: int = 8,
        transfer_cap_c: int = 4,
        pcie_quant: Literal["none", "int8"] = "int8",
        draft_gamma: int = 0,
        max_decode_tokens: int = 96,
    ) -> None:
        self.model = model
        mcfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.num_layers = mcfg.num_hidden_layers
        self.num_q_heads = mcfg.num_attention_heads
        self.num_kv_heads = mcfg.num_key_value_heads
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
        self.draft_gamma = draft_gamma
        self.q_toks = 1 + draft_gamma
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
        )
        self.pool = TieredKVPool(self.ocfg, device=self.device)
        self.coord = AsyncPrefetchCoordinator(self.pool)
        self.step = 0
        self._prompt_len = 0

        W, B, M = self.ocfg.resident_blocks, self.ocfg.block_size, self.ocfg.max_blocks
        self._ids_buf = torch.zeros((1, self.q_toks), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._aux_pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._rel_pos_buf = torch.arange(self.q_toks, dtype=torch.long, device=self.device)
        self._step_buf = torch.ones((1,), dtype=torch.long, device=self.device)
        self._decode_cos = torch.ones((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._decode_sin = torch.zeros((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._static_attn_mask = torch.zeros(
            (1, 1, self.q_toks, W * B + self.draft_gamma), dtype=torch.bool, device=self.device
        )
        self._eligible_mask = torch.zeros((1, M), dtype=torch.bool, device=self.device)
        self._spec_k = torch.empty(
            (self.num_layers, max(1, self.draft_gamma), self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._spec_v = torch.empty_like(self._spec_k)
        self._q_look_buf = torch.empty(
            (self.num_layers, self.num_q_heads, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._preds_out = torch.empty((self.q_toks,), dtype=torch.long, device=self.device)
        self._pending_spec_count = 0
        self._decode_graph: torch.cuda.CUDAGraph | None = None
        self._capture_decode_graph()

    @torch.no_grad()
    def _graph_step_body(self) -> None:
        base = self.model.model
        W, B = self.ocfg.resident_blocks, self.ocfg.block_size
        q_toks = self.q_toks
        gamma = self.draft_gamma
        hidden = base.embed_tokens(self._ids_buf)
        cos = self._decode_cos.index_select(0, self._rel_pos_buf).unsqueeze(0)
        sin = self._decode_sin.index_select(0, self._rel_pos_buf).unsqueeze(0)

        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)
            q = attn.q_proj(h_norm).view(1, q_toks, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            self.pool.append_token_graph_safe(l_idx, k[0, :, 0, :], v[0, :, 0, :], self._pos_buf)
            k_res = self.pool.gpu_k[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            v_res = self.pool.gpu_v[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            if gamma > 0:
                extra_k = k[:, :, 1:, :]
                extra_v = v[:, :, 1:, :]
                self._spec_k[l_idx].copy_(extra_k[0].transpose(0, 1))
                self._spec_v[l_idx].copy_(extra_v[0].transpose(0, 1))
                k_sdpa = torch.cat([k_res, extra_k], dim=2)
                v_sdpa = torch.cat([v_res, extra_v], dim=2)
            else:
                k_sdpa, v_sdpa = k_res, v_res

            attn_out = F.scaled_dot_product_attention(
                q, k_sdpa, v_sdpa, attn_mask=self._static_attn_mask, enable_gqa=(self.num_q_heads != self.num_kv_heads)
            )
            self._q_look_buf[l_idx].copy_(q[0, :, -1, :])
            self.coord.submit_lookahead_graph_safe(l_idx, self._q_look_buf[l_idx], self._step_buf, self._eligible_mask)

            hidden = res + attn.o_proj(attn_out.transpose(1, 2).reshape(1, q_toks, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(0)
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
            self._eligible_mask[0, cfg.sink_blocks : dummy_end] = True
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
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 1024) -> int:
        input_ids = input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        self._prompt_len = seq_len
        base = self.model.model
        hidden = base.embed_tokens(input_ids)
        pos_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden, pos_ids)

        dec_pos = torch.arange(seq_len, seq_len + self.max_decode_tokens, device=self.device).unsqueeze(0)
        dummy_dec = torch.empty((1, self.max_decode_tokens, self.model.config.hidden_size), dtype=self.dtype, device=self.device)
        d_cos, d_sin = base.rotary_emb(dummy_dec, dec_pos)
        self._decode_cos.copy_(d_cos.squeeze(0))
        self._decode_sin.copy_(d_sin.squeeze(0))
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
                _, k = apply_rotary_pos_emb(k, k, cos[:, start:end, :], sin[:, start:end, :])
                k_full[:, start:end, :] = k.squeeze(0)
                v_full[:, start:end, :] = v.squeeze(0)

            self.pool.prefill_layer(l_idx, k_full, v_full)

            k_4d, v_4d = k_full.unsqueeze(0), v_full.unsqueeze(0)
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                c_len = end - start
                res = hidden[:, start:end, :]
                h_norm = layer.input_layernorm(res)
                q = attn.q_proj(h_norm).view(1, c_len, self.num_q_heads, self.head_dim).transpose(1, 2)
                q, _ = apply_rotary_pos_emb(q, q, cos[:, start:end, :], sin[:, start:end, :])
                q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q, k_4d[:, :, :end, :], v_4d[:, :, :end, :],
                    attn_mask=(k_pos <= q_pos), enable_gqa=(self.num_q_heads != self.num_kv_heads),
                )
                h = res + attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, c_len, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h
                if end == seq_len:
                    q_last = q[0, :, -1, :].contiguous()
                    orig_cap = self.ocfg.transfer_cap_c
                    object.__setattr__(self.ocfg, "transfer_cap_c", min(64, self.ocfg.sparse_slots))
                    self.coord.submit_lookahead(l_idx, q_last, step=0)
                    self.coord.wait_layer_ready(l_idx)
                    object.__setattr__(self.ocfg, "transfer_cap_c", orig_cap)
            del k_full, v_full, k_4d, v_4d

        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        rem = seq_len % B
        last_valid = B if (seq_len > 0 and rem == 0) else rem
        self._static_attn_mask.zero_()
        self._static_attn_mask[:, :, :, : (W - 1) * B] = True
        if last_valid > 0:
            self._static_attn_mask[:, :, :, (W - 1) * B : (W - 1) * B + last_valid] = True
        if self.draft_gamma > 0:
            for r in range(self.q_toks):
                for c in range(self.draft_gamma):
                    self._static_attn_mask[0, 0, r, W * B + c] = c < r
        local_start = self.pool.local_window_start_block(0)
        self._eligible_mask.zero_()
        if local_start > cfg.sink_blocks:
            self._eligible_mask[0, cfg.sink_blocks : local_start] = True

        self.coord.reset_stats()
        first_tok = int(self.model.lm_head(base.norm(hidden[:, -1:, :])).argmax(dim=-1).item())
        del hidden, cos, sin
        torch.cuda.empty_cache()
        return first_tok

    @torch.no_grad()
    def _on_new_block_start(self, blk: int) -> None:
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        for l_idx in range(self.num_layers):
            self.pool.prepare_new_tail_block(l_idx, blk)
        self._static_attn_mask[:, :, :, (W - 1) * B : W * B] = False
        newly = blk - cfg.local_blocks
        if newly >= cfg.sink_blocks:
            self._eligible_mask[0, newly] = True

    @torch.no_grad()
    def _commit_pending(self) -> None:
        if self._pending_spec_count == 0:
            return
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        for i in range(self._pending_spec_count):
            pos = self.pool.layer_seq_len[0]
            blk, off = pos // B, pos % B
            if off == 0:
                self._on_new_block_start(blk)
            self._aux_pos_buf.fill_(pos)
            for l_idx in range(self.num_layers):
                self.pool.append_token_graph_safe(l_idx, self._spec_k[l_idx, i], self._spec_v[l_idx, i], self._aux_pos_buf)
            self._static_attn_mask[:, :, :, (W - 1) * B + off] = True
            if off == B - 1:
                slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
                for l_idx in range(self.num_layers):
                    self.pool._flush_block_to_cpu(l_idx, slot, blk)
            for l_idx in range(self.num_layers):
                self.pool.layer_seq_len[l_idx] += 1
        self._pending_spec_count = 0

    @torch.no_grad()
    def decode_step(self, token_id: int, draft_tokens: list[int] | None = None) -> tuple[list[int], int]:
        assert self._decode_graph is not None
        self.step += 1
        self._commit_pending()
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        pos_t = self.pool.layer_seq_len[0]
        blk, off = pos_t // B, pos_t % B
        if off == 0:
            self._on_new_block_start(blk)
        self._static_attn_mask[:, :, :, (W - 1) * B + off] = True

        gamma = self.draft_gamma
        ids = [token_id, *(draft_tokens or [])]
        self._ids_buf.copy_(torch.tensor([ids], dtype=torch.long))
        rel_start = pos_t - self._prompt_len
        self._pos_buf.fill_(pos_t)
        self._rel_pos_buf.copy_(torch.arange(rel_start, rel_start + self.q_toks, dtype=torch.long))
        self._step_buf.fill_(self.step)

        self._decode_graph.replay()

        for l_idx in range(self.num_layers):
            self.pool.layer_seq_len[l_idx] += 1
        if off == B - 1:
            slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
            for l_idx in range(self.num_layers):
                self.pool._flush_block_to_cpu(l_idx, slot, blk)

        preds = self._preds_out.tolist()
        if gamma == 0:
            return [preds[0]], 0
        assert draft_tokens is not None
        emitted: list[int] = []
        accepted = 0
        for i in range(gamma):
            emitted.append(preds[i])
            if preds[i] == draft_tokens[i]:
                accepted += 1
            else:
                break
        if accepted == gamma:
            emitted.append(preds[gamma])
        self._pending_spec_count = accepted
        return emitted, accepted


@torch.no_grad()
def run_dense_reference(model: AutoModelForCausalLM, input_ids: torch.Tensor, gen_tokens: int) -> tuple[str, float, float]:
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    out = model(input_ids=input_ids.to(device), use_cache=True)
    past = out.past_key_values
    next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    gen = [next_tok]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        out = model(input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device), past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen.append(next_tok)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / (gen_tokens - 1)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    del past
    torch.cuda.empty_cache()
    return gen, dt_ms, peak_gb


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"=== QWEN2.5-7B-INSTRUCT 128K OASISKV BENCHMARK on {props.name} ({props.total_memory / 1024**3:.1f} GB) ===")

    target_name = "Qwen/Qwen2.5-7B-Instruct"
    draft_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading {target_name} (15.2 GB FP16)...")
    tokenizer = AutoTokenizer.from_pretrained(target_name)
    target_model = AutoModelForCausalLM.from_pretrained(target_name, dtype=torch.float16, device_map="cuda:0").eval()
    orig_rotary = target_model.model.rotary_emb
    passkey = "8492715"
    gen_tokens = 64

    # Try Dense Full HBM at 32K BEFORE loading drafter so Dense gets all 22 GB VRAM fairly
    print("\n--- Dense Full HBM Baseline Check (no drafter loaded) ---")
    for ctx_len in (32768, 65536):
        configure_rope_for_context(target_model, orig_rotary, ctx_len)
        p_ids = build_niah_prompt(tokenizer, target_tokens=ctx_len, needle_depth=0.35, passkey=passkey)
        try:
            gen, ms, gb = run_dense_reference(target_model, p_ids, gen_tokens)
            txt = tokenizer.decode(gen, skip_special_tokens=True)
            print(
                f"[Dense 7B @ {ctx_len//1024:3d}K          ] {ms:6.2f} ms/tok ({1000/ms:5.1f} tok/s) | "
                f"VRAM: {gb:5.2f} GB | Needle: {'PASS' if passkey in txt else 'FAIL'} | Out: {txt[:64]!r}"
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[Dense 7B @ {ctx_len//1024:3d}K          ] OOM on {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)!")

    # Load 0.5B drafter (1.0 GB) for Spec+Lookahead
    print(f"\nLoading {draft_name} (1.0 GB FP16) for Spec+Lookahead...")
    draft_model = AutoModelForCausalLM.from_pretrained(draft_name, dtype=torch.float16, device_map="cuda:0").eval()
    draft_runner = StaticDraftRunner(draft_model, max_len=1024)

    for ctx_len in (32768, 65536, 131072):
        print(f"\n==================== QWEN2.5-7B CONTEXT = {ctx_len} TOKENS (Needle @ 35%) ====================")
        configure_rope_for_context(target_model, orig_rotary, ctx_len)
        prompt_ids = build_niah_prompt(tokenizer, target_tokens=ctx_len, needle_depth=0.35, passkey=passkey)
        actual_len = prompt_ids.shape[1]

        modes = [
            ("OasisKV 7B Zero-Draft  (INT8, C=4)", 0, "int8", 4),
            ("OasisKV+ 7B Spec+Look  (INT8, C=8)", 3, "int8", 8),
        ]
        chunk_sz = 1024
        for label, gamma, quant, cap_c in modes:
            torch.cuda.reset_peak_memory_stats(device)
            runner = Oasis7BRunner(
                target_model,
                max_seq_len=actual_len + gen_tokens + 32,
                resident_tokens=2048,
                block_size=16,
                sink_blocks=4,
                local_blocks=8,
                transfer_cap_c=cap_c,
                pcie_quant=quant,
                draft_gamma=gamma,
                max_decode_tokens=gen_tokens + 32,
            )
            next_tok = runner.prefill(prompt_ids, chunk_size=chunk_sz)
            gen_out = [next_tok]
            if gamma > 0:
                draft_runner.prefill(prompt_ids)
                draft_extra: int | None = None

            proposed = accepted_tot = steps = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            while len(gen_out) < gen_tokens:
                if gamma > 0:
                    if draft_extra is not None:
                        draft_runner.step(draft_extra)
                        draft_extra = None
                    saved_dlen = draft_runner.seq_len
                    d_toks: list[int] = []
                    d_in = next_tok
                    for _ in range(gamma):
                        dp = draft_runner.step(d_in)
                        d_toks.append(dp)
                        d_in = dp
                    emitted, acc = runner.decode_step(next_tok, d_toks)
                    proposed += gamma
                    accepted_tot += acc
                    if acc < gamma:
                        draft_runner.rewind(saved_dlen + 1 + acc)
                    else:
                        draft_extra = d_toks[-1]
                else:
                    emitted, acc = runner.decode_step(next_tok, None)

                steps += 1
                rem = gen_tokens - len(gen_out)
                take = min(len(emitted), rem)
                if take < len(emitted):
                    runner._pending_spec_count = min(runner._pending_spec_count, max(0, take - 1))
                gen_out.extend(emitted[:take])
                next_tok = emitted[-1]

            runner._commit_pending()
            runner.coord.sync_stats()
            t1 = time.perf_counter()

            n_gen = len(gen_out) - 1
            ms = (t1 - t0) * 1000.0 / max(1, n_gen)
            gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            txt = tokenizer.decode(gen_out, skip_special_tokens=True)
            pcie_mb = runner.coord.stats.total_pcie_bytes / (1024**2) / max(1, steps)
            alpha_s = f"{accepted_tot/proposed*100:4.1f}% ({n_gen/max(1,steps):.2f}t/st)" if proposed else "   N/A       "
            print(
                f"[{label}] {ms:6.2f} ms/tok ({1000/ms:5.1f} tok/s) | "
                f"VRAM: {gb:5.2f} GB | Needle: {'PASS' if passkey in txt else 'FAIL'} | "
                f"Alpha: {alpha_s} | PCIe: {pcie_mb:.2f} MB/st | Out: {txt[:64]!r}"
            )
            del runner
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
