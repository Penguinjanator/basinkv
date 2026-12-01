"""Frontier Hybrid Model Benchmark: Qwen/Qwen3.8-27B (48 Gated DeltaNet + 16 Full Attn) on A100-80GB.

Tests OasisKV on a modern late-2026 hybrid architecture (`Qwen/Qwen3.8-27B`, 64 layers, native BF16,
54 GB weights, 262K native context):
  - 48 Gated DeltaNet layers keep their native O(1) recurrent/conv state untouched.
  - ONLY the 16 Full GQA Attention layers (H_q=24, H_kv=4, head_dim=256, output-gated) are backed
    by OasisKV (INT8-over-PCIe, W_res=2048/4096), keeping the GPU-resident KV working set bounded
    (128 MB at W=2048) plus an O(S/B) Quest min/max page index (~536 MB at 128K, ~1.07 GB at 256K),
    with 4x fewer layers to prefetch than a pure-attention 64-layer model!

Evaluates Dense Hybrid vs. OasisKV Hybrid apples-to-apples on 100% NON-REPETITIVE RULER
(4 multi-depth needles + 3-hop variable tracking) at 32K, 64K, 128K, and 256K context.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import re
import time
from typing import Literal

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool


# ---------------------------------------------------------------------------
# Non-repetitive high-entropy RULER prompt (4 needles + 3-hop variable track)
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
    sys_a, sys_b = rng.choice(_SYSTEMS), rng.choice(_SYSTEMS)
    reg, topic, action = rng.choice(_REGIONS), rng.choice(_TOPICS), rng.choice(_ACTIONS)
    yr, mo, dy = rng.randint(2021, 2026), rng.randint(1, 12), rng.randint(1, 28)
    p99, qps, err = round(rng.uniform(4.2, 480.9), 1), rng.randint(1200, 98500), round(rng.uniform(0.01, 3.85), 2)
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
    tokenizer, target_tokens: int, seed: int = 42, use_chat_nothink: bool = True
) -> tuple[torch.Tensor, dict[str, str]]:
    rng = random.Random(seed)
    answers = {
        "ALPHA": "73914",
        "BRAVO": "28406",
        "CHARLIE": "95172",
        "DELTA": "46083",
        "VAR_C": "61842",
    }
    inserts = [
        (0.12, f"\n[CLASSIFIED KEY RECORD] Vault code ALPHA is {answers['ALPHA']}.\n"),
        (0.18, f"\n[TRACKING LOG] Set initial variable VAR_A = {answers['VAR_C']}.\n"),
        (0.37, f"\n[CLASSIFIED KEY RECORD] Vault code BRAVO is {answers['BRAVO']}.\n"),
        (0.49, "\n[TRACKING LOG] Assign variable VAR_B = VAR_A.\n"),
        (0.63, f"\n[CLASSIFIED KEY RECORD] Vault code CHARLIE is {answers['CHARLIE']}.\n"),
        (0.79, "\n[TRACKING LOG] Assign variable VAR_C = VAR_B.\n"),
        (0.88, f"\n[CLASSIFIED KEY RECORD] Vault code DELTA is {answers['DELTA']}.\n"),
    ]
    if use_chat_nothink:
        prefix = "<|im_start|>user\n"
        question = (
            "\nBased strictly on the records above, list all four classified vault codes "
            "(ALPHA, BRAVO, CHARLIE, DELTA) and the final numeric value of VAR_C in this exact format:\n"
            "ALPHA=<digits>, BRAVO=<digits>, CHARLIE=<digits>, DELTA=<digits>, VAR_C=<digits>"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nALPHA="
        )
        bos = tokenizer.encode(prefix, add_special_tokens=False)
    else:
        question = (
            "\nBased strictly on the records above, list all four classified vault codes "
            "(ALPHA, BRAVO, CHARLIE, DELTA) and the final numeric value of VAR_C in this exact format:\n"
            "ALPHA=<digits>, BRAVO=<digits>, CHARLIE=<digits>, DELTA=<digits>, VAR_C=<digits>\nAnswer: ALPHA="
        )
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    insert_ids = [(d, tokenizer.encode(t, add_special_tokens=False)) for d, t in inserts]
    body_budget = max(1024, target_tokens - len(q_ids) - len(bos) - sum(len(x) for _, x in insert_ids))

    chunks: list[list[int]] = []
    cur = idx = 0
    while cur < body_budget:
        p_ids = tokenizer.encode(_unique_paragraph(rng, idx), add_special_tokens=False)
        chunks.append(p_ids)
        cur += len(p_ids)
        idx += 1
    body_flat = [t for c in chunks for t in c][:body_budget]

    out_ids = list(bos)
    prev = 0
    for d, ins in insert_ids:
        cut = int(body_budget * d)
        out_ids.extend(body_flat[prev:cut])
        out_ids.extend(ins)
        prev = cut
    out_ids.extend(body_flat[prev:])
    out_ids.extend(q_ids)
    return torch.tensor([out_ids], dtype=torch.long), answers


def score_ruler_output(text: str, answers: dict[str, str]) -> tuple[int, int, str]:
    full_text = "ALPHA=" + text.lstrip()
    parsed = {m.group(1): m.group(2) for m in re.finditer(r"\b(ALPHA|BRAVO|CHARLIE|DELTA|VAR_C)\s*=\s*(\d+)\b", full_text)}
    hits = {k: (parsed.get(k) == v) for k, v in answers.items()}
    return sum(hits.values()), len(answers), " ".join(f"{k}:{'OK' if ok else 'X'}" for k, ok in hits.items())


def load_qwen35_text_model(model_name: str, dtype: torch.dtype):
    """Load Qwen3.5 / Qwen3.8 text backbone cleanly (dropping vision weights if multimodal checkpoint)."""
    if "bnb" in model_name.lower() or "4bit" in model_name.lower():
        import importlib.util, subprocess, sys

        if importlib.util.find_spec("bitsandbytes") is None:
            print("  [Loader] Installing bitsandbytes for 4-bit NF4 checkpoint...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
    from transformers import AutoConfig, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(model_name)
    archs = getattr(cfg, "architectures", None) or []
    is_multimodal = any("ConditionalGeneration" in a for a in archs)
    if is_multimodal:
        fm = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype, device_map="cuda:0").eval()
        for parent in (fm, getattr(fm, "model", None)):
            if parent is not None and hasattr(parent, "visual"):
                delattr(parent, "visual")
        gc.collect()
        torch.cuda.empty_cache()
        text_m = fm.model.language_model if hasattr(fm.model, "language_model") else fm.model
        return text_m, fm.lm_head, text_m.config

    m = q35.Qwen3_5ForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="cuda:0").eval()
    return m.model, m.lm_head, m.config


def _qwen35_full_qkv_gate(attn, h_norm: torch.Tensor, num_q: int, num_kv: int, head_dim: int):
    input_shape = h_norm.shape[:-1]
    hidden_shape = (*input_shape, -1, head_dim)
    q_raw, gate = torch.chunk(attn.q_proj(h_norm).view(*input_shape, -1, head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    q = attn.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(h_norm).view(hidden_shape)).transpose(1, 2)
    v = attn.v_proj(h_norm).view(hidden_shape).transpose(1, 2)
    return q, k, v, gate


class HybridQwen35Runner:
    """Runs Qwen3.5 / Qwen3.8-27B in either Dense Hybrid or OasisKV Hybrid mode (identical decode path)."""

    def __init__(
        self,
        text_model,
        lm_head,
        tcfg,
        mode: Literal["dense", "oasis"],
        max_seq_len: int,
        resident_tokens: int = 2048,
        transfer_cap_c: int = 8,
        pcie_quant: Literal["none", "int8"] = "int8",
        quest_alpha: float = 0.25,
    ) -> None:
        self.text_model = text_model
        self.lm_head = lm_head
        self.tcfg = tcfg
        self.mode = mode
        self.device = text_model.embed_tokens.weight.device
        self.dtype = text_model.embed_tokens.weight.dtype
        self.num_layers = tcfg.num_hidden_layers
        self.num_q_heads = tcfg.num_attention_heads
        self.num_kv_heads = tcfg.num_key_value_heads
        self.head_dim = tcfg.head_dim
        self.max_seq_len = max_seq_len

        self.full_indices = [i for i, lt in enumerate(tcfg.layer_types) if lt == "full_attention"]
        self.full_map = {orig_i: k for k, orig_i in enumerate(self.full_indices)}
        self.num_full = len(self.full_indices)

        # Native O(1) recurrent + conv state cache for the 48 linear_attention layers
        self.linear_cache = DynamicCache(config=tcfg)
        self.seq_len = 0
        self.step = 0

        if mode == "dense":
            self.dense_k = torch.zeros(
                (self.num_full, 1, self.num_kv_heads, max_seq_len, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self.dense_v = torch.zeros_like(self.dense_k)
            self.pool = None
            self.coord = None
        else:
            self.dense_k = None
            self.dense_v = None
            self.ocfg = OasisConfig(
                num_layers=self.num_full,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                block_size=16,
                max_seq_len=max_seq_len,
                resident_tokens=resident_tokens,
                sink_blocks=4,
                local_blocks=8,
                transfer_cap_c=transfer_cap_c,
                kv_dtype=self.dtype,
                pcie_quant=pcie_quant,
                quest_alpha=quest_alpha,
            )
            self.pool = TieredKVPool(self.ocfg, device=self.device)
            self.coord = AsyncPrefetchCoordinator(self.pool)
            self._pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if self.mode == "oasis" and seq_len < self.ocfg.resident_tokens:
            raise ValueError(f"Prompt length {seq_len} must be >= resident_tokens ({self.ocfg.resident_tokens})")
        self.seq_len = seq_len
        hidden_bytes = seq_len * self.tcfg.hidden_size * 2
        offload_hidden = hidden_bytes > 512 * 1024 * 1024

        if offload_hidden:
            hidden = torch.empty((1, seq_len, self.tcfg.hidden_size), dtype=self.dtype, pin_memory=True)
            for start in range(0, seq_len, chunk_size):
                end = min(seq_len, start + chunk_size)
                ids_c = input_ids[:, start:end].to(self.device)
                hidden[:, start:end, :].copy_(self.text_model.embed_tokens(ids_c).cpu())
        else:
            hidden = self.text_model.embed_tokens(input_ids.to(self.device))  # (1, S, H)

        def _get_cos_sin(start: int, end: int, ref_h: torch.Tensor):
            pos_3d = torch.arange(start, end, device=self.device).view(1, 1, -1).expand(3, 1, end - start)
            return self.text_model.rotary_emb(ref_h, pos_3d)

        for l_idx, layer in enumerate(self.text_model.layers[: self.num_layers]):
            if layer.block_type == "linear_attention":
                # Sequential chunked prefill updates Gated DeltaNet conv + recurrent state in O(1) memory!
                for start in range(0, seq_len, chunk_size):
                    end = min(seq_len, start + chunk_size)
                    res = hidden[:, start:end, :].to(self.device, non_blocking=True) if offload_hidden else hidden[:, start:end, :]
                    h_norm = layer.input_layernorm(res)
                    out = layer.linear_attn(hidden_states=h_norm, cache_params=self.linear_cache, attention_mask=None)
                    h = res + out
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                    if offload_hidden:
                        hidden[:, start:end, :].copy_(h.cpu())
                    else:
                        hidden[:, start:end, :] = h
            else:
                f_idx = self.full_map[l_idx]
                attn = layer.self_attn
                k_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)
                v_full = torch.empty((self.num_kv_heads, seq_len, self.head_dim), dtype=self.dtype, device=self.device)
                for start in range(0, seq_len, chunk_size):
                    end = min(seq_len, start + chunk_size)
                    res = hidden[:, start:end, :].to(self.device, non_blocking=True) if offload_hidden else hidden[:, start:end, :]
                    cos_c, sin_c = _get_cos_sin(start, end, res)
                    h_norm = layer.input_layernorm(res)
                    _, k, v, _ = _qwen35_full_qkv_gate(attn, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                    _, k = q35.apply_rotary_pos_emb(k, k, cos_c, sin_c)
                    k_full[:, start:end, :] = k.squeeze(0)
                    v_full[:, start:end, :] = v.squeeze(0)

                if self.mode == "dense":
                    assert self.dense_k is not None and self.dense_v is not None
                    self.dense_k[f_idx, 0, :, :seq_len, :].copy_(k_full)
                    self.dense_v[f_idx, 0, :, :seq_len, :].copy_(v_full)
                else:
                    assert self.pool is not None
                    self.pool.prefill_layer(f_idx, k_full, v_full)

                k_4d, v_4d = k_full.unsqueeze(0), v_full.unsqueeze(0)
                for start in range(0, seq_len, chunk_size):
                    end = min(seq_len, start + chunk_size)
                    c_len = end - start
                    res = hidden[:, start:end, :].to(self.device, non_blocking=True) if offload_hidden else hidden[:, start:end, :]
                    cos_c, sin_c = _get_cos_sin(start, end, res)
                    h_norm = layer.input_layernorm(res)
                    q, _, _, gate = _qwen35_full_qkv_gate(attn, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                    q, _ = q35.apply_rotary_pos_emb(q, q, cos_c, sin_c)
                    q_pos = torch.arange(start, end, device=self.device).unsqueeze(1)
                    k_pos = torch.arange(0, end, device=self.device).unsqueeze(0)
                    attn_out = F.scaled_dot_product_attention(
                        q, k_4d[:, :, :end, :], v_4d[:, :, :end, :],
                        attn_mask=(k_pos <= q_pos), enable_gqa=(self.num_q_heads != self.num_kv_heads),
                    )
                    attn_out = attn_out.transpose(1, 2).contiguous().view(1, c_len, -1)
                    attn_out = attn_out * torch.sigmoid(gate)
                    h = res + attn.o_proj(attn_out)
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                    if offload_hidden:
                        hidden[:, start:end, :].copy_(h.cpu())
                    else:
                        hidden[:, start:end, :] = h
                    if self.mode == "oasis" and end == seq_len:
                        assert self.coord is not None
                        q_prime = q[0, :, -min(4, c_len) :, :].transpose(0, 1).contiguous()
                        orig_cap = self.ocfg.transfer_cap_c
                        object.__setattr__(self.ocfg, "transfer_cap_c", min(64, self.ocfg.sparse_slots))
                        self.coord.submit_lookahead(f_idx, q_prime, step=0)
                        self.coord.wait_layer_ready(f_idx)
                        object.__setattr__(self.ocfg, "transfer_cap_c", orig_cap)
                del k_full, v_full, k_4d, v_4d

        if self.coord is not None:
            self.coord.reset_stats()
        last_h = hidden[:, -1:, :].to(self.device) if offload_hidden else hidden[:, -1:, :]
        logits = self.lm_head(self.text_model.norm(last_h)).squeeze(1)
        del hidden
        torch.cuda.empty_cache()
        return logits

    @torch.no_grad()
    def decode_step(self, token_id: int) -> tuple[int, torch.Tensor]:
        self.step += 1
        pos_t = self.seq_len
        tok = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        hidden = self.text_model.embed_tokens(tok)
        pos_3d = torch.full((3, 1, 1), pos_t, dtype=torch.long, device=self.device)
        cos, sin = self.text_model.rotary_emb(hidden, pos_3d)

        if self.mode == "oasis":
            self._pos_buf.fill_(pos_t)

        for l_idx, layer in enumerate(self.text_model.layers[: self.num_layers]):
            res = hidden
            h_norm = layer.input_layernorm(res)
            if layer.block_type == "linear_attention":
                out = layer.linear_attn(hidden_states=h_norm, cache_params=self.linear_cache, attention_mask=None)
                hidden = res + out
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            else:
                f_idx = self.full_map[l_idx]
                attn = layer.self_attn
                if self.mode == "oasis":
                    assert self.coord is not None
                    self.coord.wait_layer_ready(f_idx)

                q, k, v, gate = _qwen35_full_qkv_gate(attn, h_norm, self.num_q_heads, self.num_kv_heads, self.head_dim)
                q, k = q35.apply_rotary_pos_emb(q, k, cos, sin)

                if self.mode == "dense":
                    assert self.dense_k is not None and self.dense_v is not None
                    self.dense_k[f_idx, 0, :, pos_t, :].copy_(k[0, :, 0, :])
                    self.dense_v[f_idx, 0, :, pos_t, :].copy_(v[0, :, 0, :])
                    attn_out = F.scaled_dot_product_attention(
                        q,
                        self.dense_k[f_idx, :, :, : pos_t + 1, :],
                        self.dense_v[f_idx, :, :, : pos_t + 1, :],
                        enable_gqa=(self.num_q_heads != self.num_kv_heads),
                    )
                else:
                    assert self.pool is not None and self.coord is not None
                    cfg = self.ocfg
                    W, B = cfg.resident_blocks, cfg.block_size
                    blk, off = pos_t // B, pos_t % B
                    if off == 0:
                        self.pool.prepare_new_tail_block(f_idx, blk)
                    self.pool.append_token_graph_safe(f_idx, k[0, :, 0, :], v[0, :, 0, :], self._pos_buf)
                    self.pool.layer_seq_len[f_idx] += 1
                    if off == B - 1:
                        slot = blk if blk < cfg.sink_blocks else self.pool.tail_slot
                        self.pool._flush_block_to_cpu(f_idx, slot, blk)

                    # Contiguous FlashAttention fast path (attn_mask=None!) over resident working set
                    rem = self.pool.layer_seq_len[f_idx] % B
                    last_valid = B if rem == 0 else rem
                    valid_len = (W - 1) * B + last_valid
                    k_res = self.pool.gpu_k[f_idx].view(1, self.num_kv_heads, W * B, self.head_dim)[:, :, :valid_len, :]
                    v_res = self.pool.gpu_v[f_idx].view(1, self.num_kv_heads, W * B, self.head_dim)[:, :, :valid_len, :]
                    attn_out = F.scaled_dot_product_attention(
                        q, k_res, v_res, attn_mask=None, enable_gqa=(self.num_q_heads != self.num_kv_heads)
                    )
                    self.coord.submit_lookahead(f_idx, q[0, :, 0, :].contiguous(), step=self.step)

                attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
                attn_out = attn_out * torch.sigmoid(gate)
                hidden = res + attn.o_proj(attn_out)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        self.seq_len += 1
        logits = self.lm_head(self.text_model.norm(hidden)).squeeze(1)
        return int(logits.argmax(dim=-1).item()), logits


def _run_dense_hybrid(text_model, lm_head, tcfg, tokenizer, prompt_ids, answers, gen_tokens: int, device, arch_tag: str):
    """Run Dense Hybrid inside its own frame so OOM tracebacks never pin dense_k/dense_v."""
    actual_len = prompt_ids.shape[1]
    c_sz = 1024 if actual_len <= 65536 else (512 if actual_len <= 131072 else 256)
    torch.cuda.reset_peak_memory_stats(device)
    d_run = HybridQwen35Runner(text_model, lm_head, tcfg, mode="dense", max_seq_len=actual_len + gen_tokens + 16)
    l0 = d_run.prefill(prompt_ids, chunk_size=c_sz)
    tok = int(l0.argmax(dim=-1).item())
    dense_toks = [tok]
    d_lgpu = [l0.detach()]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok, lg = d_run.decode_step(tok)
        dense_toks.append(tok)
        d_lgpu.append(lg.detach())
    torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000.0 / (gen_tokens - 1)
    d_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    d_txt = tokenizer.decode(dense_toks, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(d_txt, answers)
    print(
        f"[Dense Hybrid ({arch_tag:<12s}) ] {dense_ms:6.2f} ms/tok ({1000/dense_ms:5.1f} tok/s) | "
        f"VRAM: {d_vram:5.2f} GB | RULER: {n_ok}/{n_tot} ({det}) | Out: {d_txt[:64]!r}"
    )
    dense_logits_cpu = [x.float().cpu() for x in d_lgpu]
    del d_run, d_lgpu
    return dense_ms, dense_toks, dense_logits_cpu


def _run_oasis_hybrid(
    text_model, lm_head, tcfg, tokenizer, prompt_ids, answers, gen_tokens: int,
    w_res: int, quant: Literal["none", "int8"], quest_alpha: float, device, dense_ms, dense_toks, dense_logits_cpu,
):
    actual_len = prompt_ids.shape[1]
    c_sz = 1024 if actual_len <= 65536 else (512 if actual_len <= 131072 else 256)
    torch.cuda.reset_peak_memory_stats(device)
    o_run = HybridQwen35Runner(
        text_model, lm_head, tcfg, mode="oasis",
        max_seq_len=actual_len + gen_tokens + 16,
        resident_tokens=w_res, transfer_cap_c=8, pcie_quant=quant, quest_alpha=quest_alpha,
    )
    l0 = o_run.prefill(prompt_ids, chunk_size=c_sz)
    # Check needle-block hit rate across all full-attention layers & KV heads right after prefill priming
    assert o_run.pool is not None
    B = o_run.ocfg.block_size
    needle_blks = [int(actual_len * d) // B for d in (0.12, 0.37, 0.63, 0.88)]
    hits_pre = sum(
        1 for f in range(o_run.num_full) for h in range(o_run.num_kv_heads)
        for nb in needle_blks if any(int(o_run.pool.cpu_to_gpu[f, h, max(0, nb + off)].item()) >= 0 for off in (-1, 0, 1))
    )
    tot_checks = o_run.num_full * o_run.num_kv_heads * len(needle_blks)
    tok = int(l0.argmax(dim=-1).item())
    o_toks = [tok]
    o_lgpu = [l0.detach()]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        tok, lg = o_run.decode_step(tok)
        o_toks.append(tok)
        o_lgpu.append(lg.detach())
    assert o_run.coord is not None
    o_run.coord.sync_stats()
    t1 = time.perf_counter()
    hits_post = sum(
        1 for f in range(o_run.num_full) for h in range(o_run.num_kv_heads)
        for nb in needle_blks if any(int(o_run.pool.cpu_to_gpu[f, h, max(0, nb + off)].item()) >= 0 for off in (-1, 0, 1))
    )
    o_ms = (t1 - t0) * 1000.0 / (gen_tokens - 1)
    o_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    o_txt = tokenizer.decode(o_toks, skip_special_tokens=True)
    n_ok, n_tot, det = score_ruler_output(o_txt, answers)
    pcie_mb = o_run.coord.stats.total_pcie_bytes / (1024**2) / (gen_tokens - 1)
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
        f"[OasisKV Hybrid W={w_res:<4d} {quant.upper():4s} a={quest_alpha:4.2f} C=8] {o_ms:6.2f} ms/tok ({1000/o_ms:5.1f} tok/s, {spd_s}) | "
        f"VRAM: {o_vram:5.2f} GB | RULER: {n_ok}/{n_tot} ({det}) | KL: {kl_s} | "
        f"Hit: {hits_pre}/{tot_checks}->{hits_post}/{tot_checks} | PCIe: {pcie_mb:.2f} MB/st | Out: {o_txt[:64]!r}"
    )
    del o_run, o_lgpu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--contexts", default="32768,65536,131072,262144")
    ap.add_argument("--w-res", default="2048")
    ap.add_argument("--quants", default="int8")
    ap.add_argument("--quest-alphas", default="0.25", help="Comma-separated Shrunk-Box Quest alpha values in [0, 1]")
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--raw-prompt", action="store_true", help="Disable chat-template <think></think> non-thinking wrapper")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    tv = tuple(int(p) for p in transformers.__version__.split(".")[:2])
    if tv < (5, 8):
        raise RuntimeError(f"Chunked Gated DeltaNet prefill requires transformers >= 5.8 (found {transformers.__version__})")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    dtype = torch.bfloat16 if props.major >= 8 else torch.float16

    print(f"=== FRONTIER HYBRID BENCHMARK: {args.model} on {props.name} ({props.total_memory/1024**3:.1f} GB) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text_model, lm_head, tcfg = load_qwen35_text_model(args.model, dtype=dtype)
    n_full = tcfg.layer_types.count("full_attention")
    n_lin = tcfg.layer_types.count("linear_attention")
    arch_tag = f"{n_lin}Lin+{n_full}Full"
    w_gb = torch.cuda.memory_allocated(device) / 1024**3
    print(f"Loaded {args.model}: {tcfg.num_hidden_layers}L ({n_lin} Gated DeltaNet + {n_full} Full GQA Attn, "
          f"H_q={tcfg.num_attention_heads}, H_kv={tcfg.num_key_value_heads}, D={tcfg.head_dim}) | Weights={w_gb:.2f} GB")

    for ctx_len in [int(x) for x in args.contexts.split(",")]:
        full_kv_gb = n_full * tcfg.num_key_value_heads * 2 * ctx_len * tcfg.head_dim * 2 / 1024**3
        print(f"\n==================== {args.model} @ {ctx_len} TOKENS ({n_full} Full-Attn Dense KV = {full_kv_gb:.2f} GB) ====================")
        prompt_ids, answers = build_nonrepetitive_ruler_prompt(
            tokenizer, target_tokens=ctx_len, seed=42, use_chat_nothink=not args.raw_prompt
        )
        actual_len = prompt_ids.shape[1]
        print(f"Non-repetitive RULER prompt: {actual_len} tokens (4 needles + 3-hop VAR_C)")

        # 1. Dense Hybrid Baseline
        dense_logits_cpu = None
        dense_toks = None
        dense_ms = None
        if not args.skip_dense:
            try:
                dense_ms, dense_toks, dense_logits_cpu = _run_dense_hybrid(
                    text_model, lm_head, tcfg, tokenizer, prompt_ids, answers, args.gen_tokens, device, arch_tag,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"[Dense Hybrid ({arch_tag:<12s}) ] OOM on {props.name} ({props.total_memory/1024**3:.1f} GB VRAM)!")
            finally:
                gc.collect()
                torch.cuda.empty_cache()

        # 2. OasisKV Hybrid (ONLY Full-Attn layers offloaded!)
        for w_res in [int(x) for x in args.w_res.split(",")]:
            for quant in [q.strip() for q in args.quants.split(",")]:
                for q_alpha in [float(a.strip()) for a in args.quest_alphas.split(",")]:
                    _run_oasis_hybrid(
                        text_model, lm_head, tcfg, tokenizer, prompt_ids, answers, args.gen_tokens,
                        w_res, quant, q_alpha, device, dense_ms, dense_toks, dense_logits_cpu,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
