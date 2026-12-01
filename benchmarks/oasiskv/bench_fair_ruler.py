"""Fair Apples-to-Apples CUDA-Graphed Dense HBM vs. OasisKV Benchmark + Non-Repetitive RULER Eval.

Closes every objection an inference engineer would raise:
  1. BOTH Full Dense HBM AND OasisKV run inside identical full-model CUDA Graphs (zero eager-HF bias).
  2. Haystack is 100% NON-REPETITIVE high-entropy technical/engineering prose + code snippets (no
     repeated filler sentences), testing:
       - NIAH-MK4: 4 distinct passkeys at 12%, 37%, 63%, and 88% depth
       - RULER-VT: 3-hop variable assignment chain (VAR_A -> VAR_B -> VAR_C) across 18%, 49%, 79% depth
  3. Works seamlessly across BOTH older Qwen2.5 AND modern Qwen3 (`q_norm`/`k_norm`, native BF16/FP16)
     and across T4 (15 GB), L4 (22 GB), and A100-80GB GPUs.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import random
import re
import time
from typing import Literal

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool


# ---------------------------------------------------------------------------
# Non-repetitive high-entropy haystack + RULER Multi-Needle & Variable Tracking
# ---------------------------------------------------------------------------

_SYSTEMS = [
    "telemetry-ingestor", "shard-coordinator", "raft-quorum", "parquet-compactor",
    "gpu-scheduler", "rdma-transport", "kv-rebalancer", "snapshot-verifier",
    "billing-ledger", "auth-gateway", "edge-resolver", "mesh-proxy",
    "checkpoint-reaper", "feature-router", "trace-collector", "index-builder",
    "tensor-packer", "stream-muxer", "blob-replicator", "policy-evaluator",
    "cache-invalidator", "quota-enforcer", "schema-registry", "audit-archiver",
]
_REGIONS = [
    "us-east-va", "us-west-or", "eu-central-fra", "eu-west-dub", "ap-northeast-tyo",
    "ap-southeast-sin", "ca-central-mtl", "sa-east-gru", "me-central-dxb", "uk-south-lon",
]
_TOPICS = [
    "memory bandwidth saturation during ring all-reduce",
    "tail-latency spikes under bursty RPC fan-out",
    "NVMe write amplification on tiered WAL segments",
    "NUMA cross-socket page migration under heavy DMA",
    "PCIe Gen4 root-complex credit exhaustion during checkpoint sync",
    "ECC correctable scrub errors on HBM stack 3",
    "TCP BBR pacing oscillation across trans-Atlantic links",
    "kernel slab fragmentation after container churn",
    "clock-skew drift exceeding NTP stratum-2 threshold",
    "lock contention inside the epoll worker dispatch queue",
    "CUDA stream priority inversion on background prefetch",
    "CRC32C checksum mismatch during cold S3 tier restoration",
]
_ACTIONS = [
    "throttled background compaction threads by 35%",
    "migrated hot partition leaders to standby NVMe nodes",
    "pinned interrupt affinity to isolated physical cores",
    "raised ring-buffer watermark from 64 MB to 192 MB",
    "switched serialization from JSON to zero-copy FlatBuffers",
    "enabled adaptive batch coalescing with a 2 ms deadline",
    "rebalanced consistent-hash virtual nodes across rack B",
    "rolled back kernel driver patch after regression telemetry",
]


def _unique_paragraph(rng: random.Random, idx: int) -> str:
    sys_a = rng.choice(_SYSTEMS)
    sys_b = rng.choice(_SYSTEMS)
    reg = rng.choice(_REGIONS)
    topic = rng.choice(_TOPICS)
    action = rng.choice(_ACTIONS)
    yr = rng.randint(2021, 2026)
    mo = rng.randint(1, 12)
    dy = rng.randint(1, 28)
    p99 = round(rng.uniform(4.2, 480.9), 1)
    qps = rng.randint(1200, 98500)
    err = round(rng.uniform(0.01, 3.85), 2)
    ticket = f"INC-{idx:05d}-{rng.randint(100, 999)}"
    if idx % 3 == 0:
        return (
            f"[{ticket} | {yr}-{mo:02d}-{dy:02d} | {reg}] Postmortem note for {sys_a} -> {sys_b}: "
            f"engineers observed {topic} at {qps} req/s (p99={p99} ms, err={err}%). "
            f"Mitigation {action}, stabilizing throughput within {rng.randint(3, 47)} minutes.\n"
        )
    if idx % 3 == 1:
        fn_name = f"reconcile_{sys_a.replace('-', '_')}_{idx}"
        return (
            f"def {fn_name}(shard_id: int = {rng.randint(1, 512)}, limit_mb: int = {rng.randint(16, 4096)}):\n"
            f"    # Audit ref {ticket} ({reg}): address {topic}\n"
            f"    return {{'node': '{sys_b}', 'p99_ms': {p99}, 'ok': {err < 1.5}}}\n"
        )
    return (
        f"Quarterly Capacity Memo #{idx} ({reg}, {yr}-Q{(mo-1)//3+1}): Cluster {sys_a} handled "
        f"{qps * 12} daily ops with peak memory {round(rng.uniform(12.5, 78.4), 1)} GB; "
        f"follow-up on {sys_b} noted {topic} and {action} (ref {ticket}).\n"
    )


def build_nonrepetitive_ruler_prompt(
    tokenizer,
    target_tokens: int,
    seed: int = 42,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Build a 100% non-repetitive haystack containing 4 multi-depth needles + 3-hop variable tracking."""
    rng = random.Random(seed)
    answers = {
        "ALPHA": "73914",
        "BRAVO": "28406",
        "CHARLIE": "95172",
        "DELTA": "46083",
        "VAR_C": "61842",
    }
    inserts: list[tuple[float, str]] = [
        (0.12, f"\n[CLASSIFIED KEY RECORD] Vault code ALPHA is {answers['ALPHA']}.\n"),
        (0.18, f"\n[TRACKING LOG] Set initial variable VAR_A = {answers['VAR_C']}.\n"),
        (0.37, f"\n[CLASSIFIED KEY RECORD] Vault code BRAVO is {answers['BRAVO']}.\n"),
        (0.49, "\n[TRACKING LOG] Assign variable VAR_B = VAR_A.\n"),
        (0.63, f"\n[CLASSIFIED KEY RECORD] Vault code CHARLIE is {answers['CHARLIE']}.\n"),
        (0.79, "\n[TRACKING LOG] Assign variable VAR_C = VAR_B.\n"),
        (0.88, f"\n[CLASSIFIED KEY RECORD] Vault code DELTA is {answers['DELTA']}.\n"),
    ]
    question = (
        "\nBased strictly on the records above, list all four classified vault codes "
        "(ALPHA, BRAVO, CHARLIE, DELTA) and the final numeric value of VAR_C in this exact format:\n"
        "ALPHA=<digits>, BRAVO=<digits>, CHARLIE=<digits>, DELTA=<digits>, VAR_C=<digits>\nAnswer: ALPHA="
    )

    q_ids = tokenizer.encode(question, add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    insert_ids = [(depth, tokenizer.encode(txt, add_special_tokens=False)) for depth, txt in inserts]
    total_insert_len = sum(len(x) for _, x in insert_ids)
    body_budget = max(1024, target_tokens - len(q_ids) - len(bos) - total_insert_len)

    # Generate unique non-repetitive paragraphs until we reach body_budget tokens
    chunks: list[list[int]] = []
    cur = 0
    idx = 0
    while cur < body_budget:
        p_ids = tokenizer.encode(_unique_paragraph(rng, idx), add_special_tokens=False)
        chunks.append(p_ids)
        cur += len(p_ids)
        idx += 1
    body_flat = [t for c in chunks for t in c][:body_budget]

    # Splice all 7 records at their exact depth fractions
    out_ids = list(bos)
    prev_pos = 0
    for depth, ins in insert_ids:
        cut = int(body_budget * depth)
        out_ids.extend(body_flat[prev_pos:cut])
        out_ids.extend(ins)
        prev_pos = cut
    out_ids.extend(body_flat[prev_pos:])
    out_ids.extend(q_ids)
    return torch.tensor([out_ids], dtype=torch.long), answers


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (_rot(q) * s), (k * c) + (_rot(k) * s)


def _project_qkv(layer, h_norm: torch.Tensor, num_q: int, num_kv: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn = layer.self_attn
    bsz, slen, _ = h_norm.shape
    q = attn.q_proj(h_norm).view(bsz, slen, num_q, head_dim)
    k = attn.k_proj(h_norm).view(bsz, slen, num_kv, head_dim)
    v = attn.v_proj(h_norm).view(bsz, slen, num_kv, head_dim)
    # Qwen3 applies per-head RMSNorm (`q_norm`, `k_norm`) before RoPE; Qwen2.5 does not
    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def configure_rope_for_context(model: AutoModelForCausalLM, orig_rotary, ctx_len: int) -> None:
    mcfg = model.config
    native_max = getattr(mcfg, "max_position_embeddings", 32768)
    # Qwen3 checkpoints list max_position_embeddings=40960, while Qwen3's published YaRN base is 32768
    yarn_orig = 32768 if getattr(mcfg, "model_type", "") == "qwen3" else native_max
    if ctx_len <= native_max:
        model.model.rotary_emb = orig_rotary
        return
    cfg = copy.deepcopy(mcfg)
    factor = 4.0 if ctx_len > 65536 else 2.0
    rope_theta = getattr(cfg, "rope_theta", 1000000.0)
    if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        rope_theta = cfg.rope_parameters.get("rope_theta", rope_theta)
    yarn_cfg = {
        "rope_type": "yarn",
        "factor": factor,
        "original_max_position_embeddings": yarn_orig,
        "rope_theta": rope_theta,
    }
    cfg.rope_parameters = dict(yarn_cfg)
    cfg.rope_scaling = dict(yarn_cfg)
    cfg.max_position_embeddings = max(ctx_len + 512, 131072)
    rot_cls = type(orig_rotary)
    new_rot = rot_cls(config=cfg).to(next(model.parameters()).device)
    model.model.rotary_emb = new_rot
    active_type = getattr(new_rot, "rope_type", "unknown")
    print(f"  [RoPE] Enabled {active_type} (factor={factor}, orig={yarn_orig}) for {ctx_len} context.")


# ---------------------------------------------------------------------------
# 100% Fair CUDA-Graphed Full Dense HBM Runner (Zero Eager-HF Bias!)
# ---------------------------------------------------------------------------

class DenseGraphedRunner:
    """Full Dense HBM decode inside ONE full-model CUDA Graph for fair apples-to-apples speed comparison."""

    def __init__(self, model: AutoModelForCausalLM, max_seq_len: int, max_decode_tokens: int = 96) -> None:
        self.model = model
        mcfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.num_layers = mcfg.num_hidden_layers
        self.num_q_heads = mcfg.num_attention_heads
        self.num_kv_heads = mcfg.num_key_value_heads
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
        self.max_seq_len = max_seq_len
        self.max_decode_tokens = max_decode_tokens

        # Full Dense HBM KV cache (L, 1, H_kv, max_seq_len, D)
        self.k_cache = torch.zeros(
            (self.num_layers, 1, self.num_kv_heads, max_seq_len, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.attn_mask = torch.zeros((1, 1, 1, max_seq_len), dtype=torch.bool, device=self.device)

        self._tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._rel_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._decode_cos = torch.ones((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._decode_sin = torch.zeros((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._logits_out = torch.empty((1, mcfg.vocab_size), dtype=self.dtype, device=self.device)
        self._pred_out = torch.empty((1,), dtype=torch.long, device=self.device)
        self.seq_len = 0
        self._prompt_len = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture_graph()

    @torch.no_grad()
    def _graph_body(self) -> None:
        base = self.model.model
        hidden = base.embed_tokens(self._tok_buf)
        cos = self._decode_cos.index_select(0, self._rel_buf).unsqueeze(0)
        sin = self._decode_sin.index_select(0, self._rel_buf).unsqueeze(0)
        self.attn_mask.index_fill_(3, self._pos_buf, True)

        for l_idx, layer in enumerate(base.layers):
            res = hidden
            h_norm = layer.input_layernorm(res)
            q, k, v = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
            q, k = _apply_rope(q, k, cos, sin)
            self.k_cache[l_idx].index_copy_(2, self._pos_buf, k)
            self.v_cache[l_idx].index_copy_(2, self._pos_buf, v)
            attn_out = F.scaled_dot_product_attention(
                q,
                self.k_cache[l_idx],
                self.v_cache[l_idx],
                attn_mask=self.attn_mask,
                enable_gqa=(self.num_q_heads != self.num_kv_heads),
            )
            hidden = res + layer.self_attn.o_proj(attn_out.transpose(1, 2).reshape(1, 1, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(1)
        self._logits_out.copy_(logits)
        self._pred_out.copy_(logits.argmax(dim=-1))

    def _capture_graph(self) -> None:
        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._graph_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._graph_body()
            self._graph = g
            torch.cuda.synchronize(self.device)
        finally:
            self.attn_mask.zero_()
            self.k_cache[:, :, :, :2, :].zero_()
            self.v_cache[:, :, :, :2, :].zero_()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        self._prompt_len = seq_len
        self.seq_len = seq_len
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
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                h_norm = layer.input_layernorm(hidden[:, start:end, :])
                _, k, v = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                _, k = _apply_rope(k, k, cos[:, start:end, :], sin[:, start:end, :])
                self.k_cache[l_idx, :, :, start:end, :].copy_(k)
                self.v_cache[l_idx, :, :, start:end, :].copy_(v)

            k_4d = self.k_cache[l_idx, :, :, :seq_len, :]
            v_4d = self.v_cache[l_idx, :, :, :seq_len, :]
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                c_len = end - start
                res = hidden[:, start:end, :]
                h_norm = layer.input_layernorm(res)
                q, _, _ = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                q, _ = _apply_rope(q, q, cos[:, start:end, :], sin[:, start:end, :])
                q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q, k_4d[:, :, :end, :], v_4d[:, :, :end, :],
                    attn_mask=(k_pos <= q_pos), enable_gqa=(self.num_q_heads != self.num_kv_heads),
                )
                h = res + layer.self_attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, c_len, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h

        self.attn_mask.zero_()
        self.attn_mask[:, :, :, :seq_len] = True
        logits = self.model.lm_head(base.norm(hidden[:, -1:, :])).squeeze(1)
        del hidden, cos, sin
        torch.cuda.empty_cache()
        return logits

    @torch.no_grad()
    def decode_step(self, token_id: int) -> tuple[int, torch.Tensor]:
        assert self._graph is not None
        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(self.seq_len)
        self._rel_buf.fill_(self.seq_len - self._prompt_len)
        self._graph.replay()
        self.seq_len += 1
        return int(self._pred_out.item()), self._logits_out.clone()


# ---------------------------------------------------------------------------
# Fair CUDA-Graphed OasisKV Runner (Exact Same Layer Loop & Graph Structure!)
# ---------------------------------------------------------------------------

class OasisGraphedRunner:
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
        self._tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._rel_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._step_buf = torch.ones((1,), dtype=torch.long, device=self.device)
        self._decode_cos = torch.ones((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._decode_sin = torch.zeros((max_decode_tokens, self.head_dim), dtype=self.dtype, device=self.device)
        self._static_attn_mask = torch.zeros((1, 1, 1, W * B), dtype=torch.bool, device=self.device)
        self._eligible_mask = torch.zeros((1, M), dtype=torch.bool, device=self.device)
        self._q_look_buf = torch.empty((self.num_layers, self.num_q_heads, self.head_dim), dtype=self.dtype, device=self.device)
        self._logits_out = torch.empty((1, mcfg.vocab_size), dtype=self.dtype, device=self.device)
        self._pred_out = torch.empty((1,), dtype=torch.long, device=self.device)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture_graph()

    @torch.no_grad()
    def _graph_body(self) -> None:
        base = self.model.model
        W, B = self.ocfg.resident_blocks, self.ocfg.block_size
        hidden = base.embed_tokens(self._tok_buf)
        cos = self._decode_cos.index_select(0, self._rel_buf).unsqueeze(0)
        sin = self._decode_sin.index_select(0, self._rel_buf).unsqueeze(0)

        for l_idx, layer in enumerate(base.layers):
            res = hidden
            h_norm = layer.input_layernorm(res)
            q, k, v = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
            q, k = _apply_rope(q, k, cos, sin)

            self.pool.append_token_graph_safe(l_idx, k[0, :, 0, :], v[0, :, 0, :], self._pos_buf)
            k_res = self.pool.gpu_k[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            v_res = self.pool.gpu_v[l_idx].view(1, self.num_kv_heads, W * B, self.head_dim)
            attn_out = F.scaled_dot_product_attention(
                q, k_res, v_res, attn_mask=self._static_attn_mask, enable_gqa=(self.num_q_heads != self.num_kv_heads)
            )
            self._q_look_buf[l_idx].copy_(q[0, :, 0, :])
            self.coord.submit_lookahead_graph_safe(l_idx, self._q_look_buf[l_idx], self._step_buf, self._eligible_mask)

            hidden = res + layer.self_attn.o_proj(attn_out.transpose(1, 2).reshape(1, 1, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.model.lm_head(base.norm(hidden)).squeeze(1)
        self._logits_out.copy_(logits)
        self._pred_out.copy_(logits.argmax(dim=-1))
        self.coord.join_bg_stream_graph_safe()

    def _capture_graph(self) -> None:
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
                    self._graph_body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._graph_body()
            self._graph = g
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
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        seq_len = input_ids.shape[1]
        if seq_len < self.ocfg.resident_tokens:
            raise ValueError(f"Prompt length {seq_len} must be >= resident_tokens ({self.ocfg.resident_tokens})")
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
            k_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            v_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                h_norm = layer.input_layernorm(hidden[:, start:end, :])
                _, k, v = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                _, k = _apply_rope(k, k, cos[:, start:end, :], sin[:, start:end, :])
                k_full[:, start:end, :] = k.squeeze(0)
                v_full[:, start:end, :] = v.squeeze(0)

            self.pool.prefill_layer(l_idx, k_full, v_full)

            k_4d, v_4d = k_full.unsqueeze(0), v_full.unsqueeze(0)
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                c_len = end - start
                res = hidden[:, start:end, :]
                h_norm = layer.input_layernorm(res)
                q, _, _ = _project_qkv(layer, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                q, _ = _apply_rope(q, q, cos[:, start:end, :], sin[:, start:end, :])
                q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q, k_4d[:, :, :end, :], v_4d[:, :, :end, :],
                    attn_mask=(k_pos <= q_pos), enable_gqa=(self.num_q_heads != self.num_kv_heads),
                )
                h = res + layer.self_attn.o_proj(attn_out.transpose(1, 2).contiguous().view(1, c_len, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                hidden[:, start:end, :] = h
                if end == seq_len:
                    # Prime sparse working set with the final 4 prompt tokens (multi-needle question)
                    q_prime = q[0, :, -min(4, c_len) :, :].transpose(0, 1).contiguous()  # (4, H_q, D)
                    orig_cap = self.ocfg.transfer_cap_c
                    object.__setattr__(self.ocfg, "transfer_cap_c", min(64, self.ocfg.sparse_slots))
                    self.coord.submit_lookahead(l_idx, q_prime, step=0)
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
        local_start = self.pool.local_window_start_block(0)
        self._eligible_mask.zero_()
        if local_start > cfg.sink_blocks:
            self._eligible_mask[0, cfg.sink_blocks : local_start] = True

        self.coord.reset_stats()
        logits = self.model.lm_head(base.norm(hidden[:, -1:, :])).squeeze(1)
        del hidden, cos, sin
        torch.cuda.empty_cache()
        return logits

    @torch.no_grad()
    def decode_step(self, token_id: int) -> tuple[int, torch.Tensor]:
        assert self._graph is not None
        self.step += 1
        cfg = self.ocfg
        W, B = cfg.resident_blocks, cfg.block_size
        pos_t = self.pool.layer_seq_len[0]
        blk, off = pos_t // B, pos_t % B
        if off == 0:
            for l_idx in range(self.num_layers):
                self.pool.prepare_new_tail_block(l_idx, blk)
            self._static_attn_mask[:, :, :, (W - 1) * B : W * B] = False
            newly = blk - cfg.local_blocks
            if newly >= cfg.sink_blocks:
                self._eligible_mask[0, newly] = True
        self._static_attn_mask[:, :, :, (W - 1) * B + off] = True

        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(pos_t)
        self._rel_buf.fill_(pos_t - self._prompt_len)
        self._step_buf.fill_(self.step)
        self._graph.replay()

        for l_idx in range(self.num_layers):
            self.pool.layer_seq_len[l_idx] += 1
        if off == B - 1:
            slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
            for l_idx in range(self.num_layers):
                self.pool._flush_block_to_cpu(l_idx, slot, blk)

        return int(self._pred_out.item()), self._logits_out.clone()


def score_ruler_output(text: str, answers: dict[str, str]) -> tuple[int, int, str]:
    full_text = "ALPHA=" + text.lstrip()
    parsed = {m.group(1): m.group(2) for m in re.finditer(r"\b(ALPHA|BRAVO|CHARLIE|DELTA|VAR_C)\s*=\s*(\d+)\b", full_text)}
    hits = {k: (parsed.get(k) == v) for k, v in answers.items()}
    n_ok = sum(hits.values())
    detail = " ".join(f"{k}:{'OK' if ok else 'X'}" for k, ok in hits.items())
    return n_ok, len(answers), detail


def _run_dense_fair(model, tokenizer, prompt_ids, answers, gen_tokens: int, device):
    """Run DenseGraphedRunner in its own stack frame so OOM tracebacks release GPU KV cleanly."""
    actual_len = prompt_ids.shape[1]
    torch.cuda.reset_peak_memory_stats(device)
    d_runner = DenseGraphedRunner(model, max_seq_len=actual_len + gen_tokens + 16, max_decode_tokens=gen_tokens + 16)
    l0 = d_runner.prefill(prompt_ids, chunk_size=1024)
    tok = int(l0.argmax(dim=-1).item())
    dense_toks = [tok]
    d_lgpu = [l0.detach()]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok, lg = d_runner.decode_step(tok)
        dense_toks.append(tok)
        d_lgpu.append(lg.detach())
    torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000.0 / (gen_tokens - 1)
    d_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    d_txt = tokenizer.decode(dense_toks, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(d_txt, answers)
    print(
        f"[Dense HBM (Graphed)          ] {dense_ms:6.2f} ms/tok ({1000/dense_ms:5.1f} tok/s) | "
        f"VRAM: {d_vram:5.2f} GB | RULER: {n_ok}/{n_tot} ({det}) | Out: {d_txt[:70]!r}"
    )
    dense_logits_cpu = [x.float().cpu() for x in d_lgpu]
    del d_runner, d_lgpu
    return dense_ms, dense_toks, dense_logits_cpu


def _run_oasis_fair(
    model, tokenizer, prompt_ids, answers, gen_tokens: int,
    w_res: int, quant: Literal["none", "int8"], cap_c: int, device,
    dense_ms, dense_toks, dense_logits_cpu,
):
    actual_len = prompt_ids.shape[1]
    label = f"OasisKV {quant.upper():4s} W={w_res:<4d} C={cap_c} (G)"
    torch.cuda.reset_peak_memory_stats(device)
    o_runner = OasisGraphedRunner(
        model,
        max_seq_len=actual_len + gen_tokens + 16,
        resident_tokens=w_res,
        block_size=16,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=cap_c,
        pcie_quant=quant,
        max_decode_tokens=gen_tokens + 16,
    )
    l0 = o_runner.prefill(prompt_ids, chunk_size=1024)
    tok = int(l0.argmax(dim=-1).item())
    o_toks = [tok]
    o_lgpu = [l0.detach()]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok, lg = o_runner.decode_step(tok)
        o_toks.append(tok)
        o_lgpu.append(lg.detach())
    o_runner.coord.sync_stats()
    t1 = time.perf_counter()
    o_ms = (t1 - t0) * 1000.0 / (gen_tokens - 1)
    o_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    o_txt = tokenizer.decode(o_toks, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(o_txt, answers)
    pcie_mb = o_runner.coord.stats.total_pcie_bytes / (1024**2) / (gen_tokens - 1)

    spd_s = f"{dense_ms/o_ms:4.2f}x" if dense_ms is not None else "  N/A"
    kl_s = "  N/A "
    if dense_logits_cpu is not None and dense_toks is not None:
        plen = 0
        for a, b in zip(o_toks, dense_toks):
            if a == b:
                plen += 1
            else:
                break
        if plen >= 1:
            end_i = min(plen + 1, len(o_lgpu), len(dense_logits_cpu))
            kls = [
                F.kl_div(F.log_softmax(o_lgpu[i].float().cpu(), dim=-1), F.softmax(dense_logits_cpu[i], dim=-1), reduction="batchmean").item()
                for i in range(1, max(2, end_i))
            ]
            kl_s = f"{sum(kls)/len(kls):.4f} (p:{plen}/{len(dense_toks)})"
        else:
            kl_s = f"div@0 (p:0/{len(dense_toks)})"

    print(
        f"[{label}] {o_ms:6.2f} ms/tok ({1000/o_ms:5.1f} tok/s, {spd_s}) | "
        f"VRAM: {o_vram:5.2f} GB | RULER: {n_ok}/{n_tot} ({det}) | KL: {kl_s} | "
        f"PCIe: {pcie_mb:.2f} MB/st | Out: {o_txt[:60]!r}"
    )
    del o_runner, o_lgpu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--contexts", default="32768,65536,131072")
    ap.add_argument("--w-res", default="2048,4096")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    ap.add_argument("--gen-tokens", type=int, default=48)
    args = ap.parse_args()

    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    if args.dtype == "auto":
        dtype = torch.bfloat16 if props.major >= 8 else torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16

    print(f"=== FAIR GRAPHED DENSE vs. OASISKV + NON-REPETITIVE RULER on {props.name} ({props.total_memory/1024**3:.1f} GB) ===")
    print(f"Model: {args.model} | Dtype: {dtype} | Contexts: {args.contexts} | W_res: {args.w_res}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda:0").eval()
    orig_rotary = model.model.rotary_emb
    mcfg = model.config
    L = mcfg.num_hidden_layers
    H_kv = mcfg.num_key_value_heads
    D = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)
    w_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    print(f"Loaded: L={L}, H_q={mcfg.num_attention_heads}, H_kv={H_kv}, D={D} | Weights={w_gb:.2f} GB")

    ctxs = [int(x) for x in args.contexts.split(",")]
    w_list = [int(x) for x in args.w_res.split(",")]

    for ctx_len in ctxs:
        kv_gb = L * H_kv * 2 * ctx_len * D * 2 / 1024**3
        print(f"\n==================== {args.model} @ {ctx_len} TOKENS (Dense KV alone = {kv_gb:.2f} GB) ====================")
        configure_rope_for_context(model, orig_rotary, ctx_len)
        prompt_ids, answers = build_nonrepetitive_ruler_prompt(tokenizer, target_tokens=ctx_len, seed=42)
        actual_len = prompt_ids.shape[1]
        print(f"Non-repetitive RULER prompt: {actual_len} tokens (4 needles + 3-hop VAR_C)")

        # 1. FAIR CUDA-GRAPHED FULL DENSE HBM
        dense_logits_cpu: list[torch.Tensor] | None = None
        dense_toks: list[int] | None = None
        dense_ms: float | None = None
        try:
            dense_ms, dense_toks, dense_logits_cpu = _run_dense_fair(
                model, tokenizer, prompt_ids, answers, args.gen_tokens, device,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"[Dense HBM (Graphed)          ] OOM on {props.name} ({props.total_memory/1024**3:.1f} GB VRAM)!")
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        # 2. FAIR CUDA-GRAPHED OASISKV (INT8-over-PCIe across W_res budgets)
        for w_res in w_list:
            for quant, cap_c in (("int8", 8), ("none", 4)):
                if w_res != w_list[0] and quant == "none":
                    continue
                _run_oasis_fair(
                    model, tokenizer, prompt_ids, answers, args.gen_tokens,
                    w_res, quant, cap_c, device, dense_ms, dense_toks, dense_logits_cpu,
                )
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
