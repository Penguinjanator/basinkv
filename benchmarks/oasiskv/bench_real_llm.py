"""Stage 2 Real-LLM Long-Context Benchmark on Colab GPU (Qwen2.5-3B-Instruct + CUDA-graphed 0.5B Drafter).

Evaluates OasisKV on a REAL pretrained GQA Transformer (`Qwen/Qwen2.5-3B-Instruct`, 36 layers,
16 Q heads, 2 KV heads, head_dim=128) up to 128K context across:
  1. Full Dense HBM Attention (ground truth reference; OOMs at 64K/128K on 22 GB L4)
  2. OasisKV Zero-Draft (full 36-layer multi-stream CUDA Graph, FP16-over-PCIe, W_res=2048)
  3. OasisKV Spec+Lookahead (full 36-layer multi-stream CUDA Graph + CUDA-graphed 0.5B drafter,
     greedy gamma=3 speculative verification against the active sparse working set, FP16-over-PCIe, W_res=2048)
  4. OasisKV+ Spec+Lookahead INT8-over-PCIe (2x PCIe block cap C=8, W_res=2048)

Metrics measured at 16K, 32K, 64K, and 128K context (with YaRN RoPE scaling for >32K):
  - Needle-in-a-Haystack exact passkey retrieval (at 35% depth) + 2-sentence audit continuation
  - Real end-to-end throughput (accepted tok/s, including drafter time), speculative acceptance rate
  - Exact prefix match & matched-prefix KL divergence vs. Full Dense (computed outside timed loop)
  - Peak VRAM (GB) and sustained PCIe MB/step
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

from oasiskv import (
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    sparse_working_set_attention,
)


def build_niah_prompt(tokenizer, target_tokens: int, needle_depth: float, passkey: str) -> torch.Tensor:
    """Build a deterministic Needle-in-a-Haystack + continuation prompt of ~target_tokens tokens."""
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


def configure_rope_for_context(model: AutoModelForCausalLM, orig_rotary, ctx_len: int) -> None:
    """Enable Qwen2.5 YaRN RoPE scaling for >32K contexts, restoring original RoPE for <=32K."""
    if ctx_len <= 32768:
        model.model.rotary_emb = orig_rotary
        return
    try:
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
    except Exception as exc:
        model.model.rotary_emb = orig_rotary
        print(f"  [RoPE] Using native Qwen2.5 RoPE (YaRN init skipped: {exc})")


class StaticDraftRunner:
    """CUDA-graphed static-KV drafter for Qwen2.5-0.5B-Instruct (~6.9 ms/tok vs 35 ms eager HF)."""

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
            (self.num_layers, 1, self.num_kv_heads, max_len, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.attn_mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool, device=self.device)
        self.seq_len = 0

        dummy_h = torch.empty((1, max_len, mcfg.hidden_size), dtype=self.dtype, device=self.device)
        pos_all = torch.arange(max_len, device=self.device).unsqueeze(0)
        cos_all, sin_all = model.model.rotary_emb(dummy_h, pos_all)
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
                q,
                self.k_cache[l_idx],
                self.v_cache[l_idx],
                attn_mask=self.attn_mask,
                enable_gqa=(self.num_q_heads != self.num_kv_heads),
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, 1, -1)
            hidden = res + attn.o_proj(attn_out)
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
        except Exception as exc:
            print(f"  [Draft] CUDA Graph capture unavailable ({exc}); using static eager mode.")
            self._graph = None
        finally:
            self.reset()

    @torch.no_grad()
    def reset(self) -> None:
        self.attn_mask.zero_()
        self.seq_len = 0

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> int:
        self.reset()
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
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, s_len, -1)
            hidden = res + attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        self.attn_mask[:, :, :, :s_len] = True
        self.seq_len = s_len
        logits = self.model.lm_head(base.norm(hidden[:, -1:, :]))
        return int(logits[0, 0].argmax(dim=-1).item())

    @torch.no_grad()
    def step(self, token_id: int) -> int:
        if self.seq_len >= self.max_len:
            raise RuntimeError("StaticDraftRunner exceeded max_len")
        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(self.seq_len)
        if self._graph is not None:
            self._graph.replay()
        else:
            self._single_step_body()
        self.seq_len += 1
        return int(self._out_tok.item())

    @torch.no_grad()
    def rewind(self, new_len: int) -> None:
        if new_len < self.seq_len:
            self.attn_mask[:, :, :, new_len : self.seq_len] = False
            self.seq_len = new_len


class OasisQwen2Runner:
    """Runs Qwen2ForCausalLM with OasisKV + full 36-layer multi-stream CUDA Graph decode."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        max_seq_len: int,
        resident_tokens: int = 2048,
        block_size: int = 16,
        sink_blocks: int = 4,
        local_blocks: int = 8,
        transfer_cap_c: int = 4,
        pcie_quant: Literal["none", "int8"] = "none",
        draft_gamma: int = 0,
        max_decode_tokens: int = 128,
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        mcfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.num_layers = mcfg.num_hidden_layers
        self.num_q_heads = mcfg.num_attention_heads
        self.num_kv_heads = mcfg.num_key_value_heads
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
        self.vocab_size = mcfg.vocab_size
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

        # Static graph buffers (allocated once before graph capture; prefill fills them in-place!)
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
        # Persistent per-layer lookahead query buffers so fg_stream allocator never recycles q_look while bg_stream reads it
        self._q_look_buf = torch.empty(
            (self.num_layers, self.num_q_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self._pending_spec_count = 0
        self._graph_masks_synced = False

        self._logits_out = torch.empty((self.q_toks, self.vocab_size), dtype=self.dtype, device=self.device)
        self._preds_out = torch.empty((self.q_toks,), dtype=torch.long, device=self.device)

        self._decode_graph: torch.cuda.CUDAGraph | None = None
        if use_cuda_graph and self.device.type == "cuda":
            self._capture_decode_graph()

    @torch.no_grad()
    def _graph_step_body(self) -> None:
        base = self.model.model
        W, B = self.ocfg.resident_blocks, self.ocfg.block_size
        q_toks = self.q_toks
        gamma = self.draft_gamma

        hidden = base.embed_tokens(self._ids_buf)  # (1, q_toks, H)
        cos = self._decode_cos.index_select(0, self._rel_pos_buf).unsqueeze(0)  # (1, q_toks, D)
        sin = self._decode_sin.index_select(0, self._rel_pos_buf).unsqueeze(0)

        for l_idx, layer in enumerate(base.layers):
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)

            q = attn.q_proj(h_norm).view(1, q_toks, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # 1-kernel CUDA-graph-safe token append + Quest k_min/k_max update
            self.pool.append_token_graph_safe(l_idx, k[0, :, 0, :], v[0, :, 0, :], self._pos_buf)

            k_res = self.pool.gpu_k[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            v_res = self.pool.gpu_v[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            if gamma > 0:
                extra_k = k[:, :, 1:, :]  # (1, H_kv, gamma, D)
                extra_v = v[:, :, 1:, :]
                self._spec_k[l_idx].copy_(extra_k[0].transpose(0, 1))
                self._spec_v[l_idx].copy_(extra_v[0].transpose(0, 1))
                k_sdpa = torch.cat([k_res, extra_k], dim=2)
                v_sdpa = torch.cat([v_res, extra_v], dim=2)
            else:
                k_sdpa = k_res
                v_sdpa = v_res

            attn_out = F.scaled_dot_product_attention(
                q,
                k_sdpa,
                v_sdpa,
                attn_mask=self._static_attn_mask,
                enable_gqa=(self.num_q_heads != self.num_kv_heads),
            )

            # Copy lookahead query into persistent per-layer buffer before forking to bg_stream
            self._q_look_buf[l_idx].copy_(q[0, :, -1, :])
            self.coord.submit_lookahead_graph_safe(l_idx, self._q_look_buf[l_idx], self._step_buf, self._eligible_mask)

            attn_out = attn_out.transpose(1, 2).reshape(1, q_toks, -1)
            hidden = res + attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(0)  # (q_toks, V)
        self._logits_out.copy_(logits)
        self._preds_out.copy_(logits.argmax(dim=-1))
        # Join bg_stream inside the graph so all 36 layers' prefetches complete before next step
        self.coord.join_bg_stream_graph_safe()

    def _capture_decode_graph(self) -> None:
        """Capture full 36-layer multi-stream OasisKV decode graph BEFORE prefill, then reset pool state."""
        cfg = self.ocfg
        if cfg.max_blocks <= cfg.resident_blocks:
            return
        try:
            # Zero dummy CPU blocks touched during warmup/capture so no uninitialized host memory is read
            dummy_end = min(cfg.max_blocks, cfg.sink_blocks + cfg.sparse_slots)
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
        except Exception as exc:
            print(f"  [OasisKV] Target CUDA Graph capture failed ({exc}); falling back to eager.")
            self._decode_graph = None
        finally:
            # Reset all pool tensors touched by warmup/capture so prefill starts from a pristine state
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
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        """Chunked prefill populating the pre-allocated pool & graph buffers in-place."""
        input_ids = input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        self._prompt_len = seq_len
        base = self.model.model
        hidden = base.embed_tokens(input_ids)

        pos_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden, pos_ids)

        # Precompute decode RoPE tables (with active YaRN if >32K) into static graph buffers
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
                c_s, s_s = cos[:, start:end, :], sin[:, start:end, :]
                _, k = apply_rotary_pos_emb(k, k, c_s, s_s)
                k_full[:, start:end, :] = k.squeeze(0)
                v_full[:, start:end, :] = v.squeeze(0)

            self.pool.prefill_layer(l_idx, k_full, v_full)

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
                    self.coord.submit_lookahead(l_idx, q_last, step=0)
                    self.coord.wait_layer_ready(l_idx)
                    object.__setattr__(self.ocfg, "transfer_cap_c", orig_cap)

            del k_full, v_full, k_4d, v_4d

        # Initialize static attention mask & eligible block mask to exact post-prefill state
        self._init_static_masks_after_prefill()
        self._graph_masks_synced = self.pool.is_sparse_active_for_layer(0)
        self.coord.reset_stats()
        last_hidden = base.norm(hidden[:, -1:, :])
        return self.model.lm_head(last_hidden).squeeze(1)

    @torch.no_grad()
    def _init_static_masks_after_prefill(self) -> None:
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        s_len = self.pool.layer_seq_len[0]
        rem = s_len % B
        last_valid = B if (s_len > 0 and rem == 0) else rem

        self._static_attn_mask.zero_()
        self._static_attn_mask[:, :, :, : (W - 1) * B] = True
        if last_valid > 0:
            self._static_attn_mask[:, :, :, (W - 1) * B : (W - 1) * B + last_valid] = True
        # Strictly causal suffix mask for speculative tokens: row r sees extra cols c < r
        if self.draft_gamma > 0:
            for r in range(self.q_toks):
                for c in range(self.draft_gamma):
                    self._static_attn_mask[0, 0, r, W * B + c] = c < r

        local_start_blk = self.pool.local_window_start_block(0)
        self._eligible_mask.zero_()
        if local_start_blk > cfg.sink_blocks:
            self._eligible_mask[0, cfg.sink_blocks : local_start_blk] = True

    @torch.no_grad()
    def _on_new_block_start(self, blk: int) -> None:
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        for l_idx in range(self.num_layers):
            self.pool.prepare_new_tail_block(l_idx, blk)
        self._static_attn_mask[:, :, :, (W - 1) * B : W * B] = False
        newly_eligible = blk - cfg.local_blocks
        if newly_eligible >= cfg.sink_blocks:
            self._eligible_mask[0, newly_eligible] = True

    @torch.no_grad()
    def _commit_pending_tokens(self) -> None:
        if self._pending_spec_count == 0:
            return
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        if self.pool.layer_seq_len[0] + self._pending_spec_count > cfg.max_seq_len:
            raise RuntimeError(f"Pending speculative commit exceeds max_seq_len ({cfg.max_seq_len})")
        for i in range(self._pending_spec_count):
            pos = self.pool.layer_seq_len[0]
            blk = pos // B
            off = pos % B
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
    def flush_pending_kv(self) -> None:
        if self._decode_graph is not None and self._graph_masks_synced:
            self._commit_pending_tokens()
            return
        if self._pending_spec_count == 0:
            return
        self.coord.flush_all()
        for l_idx in range(self.num_layers):
            for i in range(self._pending_spec_count):
                self.pool.append_token_layer(l_idx, self._spec_k[l_idx, i], self._spec_v[l_idx, i])
        self._pending_spec_count = 0

    @torch.no_grad()
    def decode_step(
        self,
        token_id: int,
        draft_tokens: list[int] | None = None,
    ) -> tuple[list[int], int, torch.Tensor]:
        """Execute one OasisKV decode step (CUDA-graphed fast path in sparse mode)."""
        self.step += 1
        gamma = len(draft_tokens) if draft_tokens else 0
        if gamma != self.draft_gamma:
            raise ValueError(f"Expected {self.draft_gamma} draft tokens, got {gamma}")

        if self._decode_graph is not None and self.pool.is_sparse_active_for_layer(0):
            # If we just transitioned from dense eager mode into sparse mode, drain eager events,
            # commit any pending eager tokens once, and rebuild static masks from live pool state.
            if not self._graph_masks_synced:
                self.coord.flush_all()
                self.flush_pending_kv()
                self._init_static_masks_after_prefill()
                self._graph_masks_synced = True
            else:
                # 1. Commit any accepted speculative tokens from previous step (bg_stream already joined!)
                self._commit_pending_tokens()

            cfg = self.ocfg
            W, B = cfg.resident_blocks, cfg.block_size
            pos_t = self.pool.layer_seq_len[0]
            if pos_t >= cfg.max_seq_len:
                raise RuntimeError(f"Exceeded max_seq_len ({cfg.max_seq_len})")
            rel_start = pos_t - self._prompt_len
            if rel_start < 0 or rel_start + self.q_toks > self.max_decode_tokens:
                raise RuntimeError(f"Decode position {rel_start}+{self.q_toks} exceeds max_decode_tokens ({self.max_decode_tokens})")
            blk = pos_t // B
            off = pos_t % B
            if off == 0:
                self._on_new_block_start(blk)
            self._static_attn_mask[:, :, :, (W - 1) * B + off] = True

            # 2. Update static graph input buffers & replay entire 36-layer multi-stream graph!
            if gamma > 0:
                assert draft_tokens is not None
                self._ids_buf[0, 0] = token_id
                for i, dt in enumerate(draft_tokens):
                    self._ids_buf[0, 1 + i] = dt
            else:
                self._ids_buf[0, 0] = token_id
            self._pos_buf.fill_(pos_t)
            for i in range(self.q_toks):
                self._rel_pos_buf[i] = rel_start + i
            self._step_buf.fill_(self.step)

            self._decode_graph.replay()

            # 3. Bookkeeping + zero-sync UVA block flush once every B=16 tokens
            for l_idx in range(self.num_layers):
                self.pool.layer_seq_len[l_idx] += 1
            if off == B - 1:
                slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
                for l_idx in range(self.num_layers):
                    self.pool._flush_block_to_cpu(l_idx, slot, blk)

            preds = self._preds_out.tolist()
            if gamma == 0:
                self._pending_spec_count = 0
                return [preds[0]], 0, self._logits_out[0:1].clone()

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
            return emitted, accepted, self._logits_out[: len(emitted)].clone()

        # Eager fallback (used only if seq_len <= resident_tokens or graph capture disabled)
        base = self.model.model
        pending = self._pending_spec_count
        pos_t = self.pool.layer_seq_len[0] + pending
        q_toks = 1 + gamma
        ids = torch.tensor([[token_id, *(draft_tokens or [])]], dtype=torch.long, device=self.device)
        pos_ids = torch.arange(pos_t, pos_t + q_toks, dtype=torch.long, device=self.device).unsqueeze(0)
        hidden = base.embed_tokens(ids)
        cos, sin = base.rotary_emb(hidden, pos_ids)

        for l_idx, layer in enumerate(base.layers):
            self.coord.wait_layer_ready(l_idx)
            for i in range(pending):
                self.pool.append_token_layer(l_idx, self._spec_k[l_idx, i], self._spec_v[l_idx, i])
            attn = layer.self_attn
            res = hidden
            h_norm = layer.input_layernorm(res)
            q = attn.q_proj(h_norm).view(1, q_toks, self.num_q_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, q_toks, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.pool.append_token_layer(l_idx, k[0, :, 0, :], v[0, :, 0, :])
            q_in = q.squeeze(0).transpose(0, 1).contiguous()
            if gamma > 0:
                extra_k = k[0, :, 1:, :]
                extra_v = v[0, :, 1:, :]
                self._spec_k[l_idx, :gamma].copy_(extra_k.transpose(0, 1))
                self._spec_v[l_idx, :gamma].copy_(extra_v.transpose(0, 1))
                attn_out = sparse_working_set_attention(
                    q_in, self.pool, l_idx, extra_k=extra_k, extra_v=extra_v, extra_causal=True
                )
            else:
                attn_out = sparse_working_set_attention(q_in, self.pool, l_idx)
            self.coord.submit_lookahead(l_idx, q_in[-1], step=self.step)
            hidden = res + attn.o_proj(attn_out.reshape(1, q_toks, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(0)
        preds = logits.argmax(dim=-1).tolist()
        if gamma == 0:
            self._pending_spec_count = 0
            return [preds[0]], 0, logits[0:1]
        assert draft_tokens is not None
        emitted = []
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
        return emitted, accepted, logits[: len(emitted)]


@torch.no_grad()
def run_dense_reference(
    model: AutoModelForCausalLM, input_ids: torch.Tensor, gen_tokens: int
) -> tuple[list[int], list[torch.Tensor], float, float]:
    """Run exact HuggingFace full dense generation with zero CPU work inside the timed loop."""
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    input_ids = input_ids.to(device)
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    logits_gpu = [out.logits[:, -1, :].detach()]
    next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    generated = [next_tok]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(input_ids=inp, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits_gpu.append(out.logits[:, -1, :].detach())
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        generated.append(next_tok)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, gen_tokens - 1)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    logits_cpu = [x.float().cpu() for x in logits_gpu]
    del past, logits_gpu
    torch.cuda.empty_cache()
    return generated, logits_cpu, dt_ms, peak_gb


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"=== REAL LLM OASISKV v3 (FULL CUDA GRAPH + 128K YARN) on {props.name} ({props.total_memory / 1024**3:.1f} GB) ===")

    target_name = "Qwen/Qwen2.5-3B-Instruct"
    draft_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading target: {target_name} & drafter: {draft_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(target_name)
    target_model = AutoModelForCausalLM.from_pretrained(
        target_name, dtype=torch.float16, device_map="cuda:0"
    ).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_name, dtype=torch.float16, device_map="cuda:0"
    ).eval()
    orig_rotary = target_model.model.rotary_emb

    draft_runner = StaticDraftRunner(draft_model, max_len=1024)
    draft_runner.prefill(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    for _ in range(20):
        draft_runner.step(10)
    torch.cuda.synchronize()
    draft_ms = (time.perf_counter() - td0) * 1000.0 / 20.0
    print(f"CUDA-graphed 0.5B Drafter latency: {draft_ms:.2f} ms/tok ({1000/draft_ms:.1f} tok/s)")

    passkey = "8492715"
    gen_tokens = 64

    for ctx_len in (16384, 32768, 65536, 131072):
        print(f"\n==================== CONTEXT = {ctx_len} TOKENS (Needle @ 35% depth) ====================")
        configure_rope_for_context(target_model, orig_rotary, ctx_len)
        prompt_ids = build_niah_prompt(tokenizer, target_tokens=ctx_len, needle_depth=0.35, passkey=passkey)
        actual_len = prompt_ids.shape[1]
        print(f"Prompt tokens: {actual_len} | Gen tokens: {gen_tokens} | Passkey: {passkey}")

        dense_toks = None
        dense_logits = None
        try:
            dense_toks, dense_logits, dense_ms, dense_vram = run_dense_reference(target_model, prompt_ids, gen_tokens)
            dense_text = tokenizer.decode(dense_toks, skip_special_tokens=True)
            dense_hit = passkey in dense_text
            print(
                f"[Dense Full HBM             ] {dense_ms:6.2f} ms/tok ({1000/dense_ms:5.1f} tok/s) | "
                f"VRAM: {dense_vram:5.2f} GB | Needle: {'PASS' if dense_hit else 'FAIL'} | "
                f"Out: {dense_text[:72]!r}"
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[Dense Full HBM             ] OOM on {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM) at {actual_len} tokens!")

        modes = [
            ("OasisKV Zero-Draft    (FP16)", 0, "none", 4),
            ("OasisKV Spec+Lookahead(FP16)", 3, "none", 4),
            ("OasisKV+ Spec+Lookahead(INT8)", 3, "int8", 8),
        ]
        prefill_chunk = 1024 if ctx_len >= 131072 else 2048

        for label, gamma, pcie_quant, cap_c in modes:
            torch.cuda.reset_peak_memory_stats(device)
            runner = OasisQwen2Runner(
                target_model,
                max_seq_len=actual_len + gen_tokens + 32,
                resident_tokens=2048,
                block_size=16,
                sink_blocks=4,
                local_blocks=8,
                transfer_cap_c=cap_c,
                pcie_quant=pcie_quant,
                draft_gamma=gamma,
                max_decode_tokens=gen_tokens + 32,
                use_cuda_graph=True,
            )
            graph_tag = "G" if runner._decode_graph is not None else "E"
            first_logits = runner.prefill(prompt_ids, chunk_size=prefill_chunk)
            next_tok = int(first_logits.argmax(dim=-1).item())
            gen_out = [next_tok]
            oasis_logits_gpu = [first_logits.detach()]

            if gamma > 0:
                draft_runner.prefill(prompt_ids)
                draft_needs_extra: int | None = None

            total_proposed = 0
            total_accepted = 0
            target_steps = 0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            while len(gen_out) < gen_tokens:
                if gamma > 0:
                    if draft_needs_extra is not None:
                        draft_runner.step(draft_needs_extra)
                        draft_needs_extra = None
                    saved_dlen = draft_runner.seq_len
                    d_toks: list[int] = []
                    d_in = next_tok
                    for _ in range(gamma):
                        d_pred = draft_runner.step(d_in)
                        d_toks.append(d_pred)
                        d_in = d_pred
                    emitted, accepted, step_logits = runner.decode_step(next_tok, draft_tokens=d_toks)
                    total_proposed += gamma
                    total_accepted += accepted
                    if accepted < gamma:
                        draft_runner.rewind(saved_dlen + 1 + accepted)
                    else:
                        draft_needs_extra = d_toks[-1]
                else:
                    emitted, accepted, step_logits = runner.decode_step(next_tok, draft_tokens=None)

                target_steps += 1
                remaining = gen_tokens - len(gen_out)
                take = min(len(emitted), remaining)
                if take < len(emitted):
                    # Trim deferred pending drafts to only those actually kept in gen_out
                    runner._pending_spec_count = min(runner._pending_spec_count, max(0, take - 1))
                gen_out.extend(emitted[:take])
                for j in range(take):
                    oasis_logits_gpu.append(step_logits[j : j + 1].detach())
                next_tok = emitted[-1]

            runner.flush_pending_kv()
            runner.coord.sync_stats()
            t1 = time.perf_counter()

            n_gen = len(gen_out) - 1
            dt_ms = (t1 - t0) * 1000.0 / max(1, n_gen)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            out_text = tokenizer.decode(gen_out, skip_special_tokens=True)
            hit = passkey in out_text

            # Compute exact prefix match length & matched-prefix KL strictly OUTSIDE timed loop
            prefix_kl = []
            prefix_len = 0
            if dense_toks is not None and dense_logits is not None:
                for a, b in zip(gen_out, dense_toks):
                    if a == b:
                        prefix_len += 1
                    else:
                        break
                for idx in range(1, min(prefix_len + 1, len(oasis_logits_gpu), len(dense_logits))):
                    p_ref = F.softmax(dense_logits[idx], dim=-1)
                    log_q = F.log_softmax(oasis_logits_gpu[idx].float().cpu(), dim=-1)
                    prefix_kl.append(F.kl_div(log_q, p_ref, reduction="batchmean").item())

            prefix_str = f"{prefix_len:2d}/{len(dense_toks)}" if dense_toks is not None else "  N/A"
            kl_str = f"{sum(prefix_kl) / len(prefix_kl):.4f}" if prefix_kl else "  N/A "
            alpha_str = (
                f"{(total_accepted / total_proposed * 100):4.1f}% ({n_gen / max(1, target_steps):.2f}t/st)"
                if total_proposed > 0
                else "   N/A       "
            )
            pcie_mb = runner.coord.stats.total_pcie_bytes / (1024**2) / max(1, target_steps)
            print(
                f"[{label}|{graph_tag}] {dt_ms:6.2f} ms/tok ({1000/dt_ms:5.1f} tok/s) | "
                f"VRAM: {peak_gb:5.2f} GB | Needle: {'PASS' if hit else 'FAIL'} | "
                f"Alpha: {alpha_str} | Prefix: {prefix_str} | KL: {kl_str} | "
                f"PCIe: {pcie_mb:.2f} MB/st | Out: {out_text[:72]!r}"
            )
            del runner, oasis_logits_gpu
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
