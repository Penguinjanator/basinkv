"""Live GPU SGLang Serving Benchmark: Dense SGLang vs. OasisKV SGLang (FlashInfer HND + CUDA Graphs).

Measures real end-to-end serving throughput (single-request tok/s & concurrent batched aggregate tok/s),
TTFT, wall-clock latency, and non-repetitive 5-item RULER / multi-request unique-passkey accuracy inside
live `sglang.Engine` processes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
from typing import Any

from transformers import AutoTokenizer


_SYSTEMS = [
    "telemetry-ingestor", "shard-coordinator", "raft-quorum", "parquet-compactor",
    "gpu-scheduler", "rdma-transport", "kv-rebalancer", "snapshot-verifier",
    "billing-ledger", "auth-gateway", "edge-resolver", "mesh-proxy",
    "checkpoint-reaper", "feature-router", "trace-collector", "index-builder",
]
_REGIONS = ["us-east-va", "us-west-or", "eu-central-fra", "ap-northeast-tyo", "uk-south-lon"]
_TOPICS = [
    "memory bandwidth saturation during ring all-reduce",
    "tail-latency spikes under bursty RPC fan-out",
    "NVMe write amplification on tiered WAL segments",
    "PCIe Gen4 root-complex credit exhaustion during checkpoint sync",
    "ECC correctable scrub errors on HBM stack 3",
    "CUDA stream priority inversion on background prefetch",
]
_ACTIONS = [
    "throttled background compaction threads by 35%",
    "migrated hot partition leaders to standby NVMe nodes",
    "raised ring-buffer watermark from 64 MB to 192 MB",
    "switched serialization from JSON to zero-copy FlatBuffers",
]


def _unique_para(rng: random.Random, idx: int) -> str:
    return (
        f"[INC-{idx:05d}-{rng.randint(100,999)} | {rng.choice(_REGIONS)}] "
        f"{rng.choice(_SYSTEMS)} -> {rng.choice(_SYSTEMS)}: observed {rng.choice(_TOPICS)} "
        f"at {rng.randint(1200,98500)} rps (p99={round(rng.uniform(4.2,480.9),1)} ms); "
        f"mitigation {rng.choice(_ACTIONS)}.\n"
    )


def build_ruler_prompt(tokenizer, target_tokens: int, seed: int = 42, nothink: bool = False) -> tuple[str, dict[str, str], int]:
    rng = random.Random(seed)
    answers = {
        "ALPHA": f"{rng.randint(10000, 99999)}",
        "BRAVO": f"{rng.randint(10000, 99999)}",
        "CHARLIE": f"{rng.randint(10000, 99999)}",
        "DELTA": f"{rng.randint(10000, 99999)}",
        "VAR_C": f"{rng.randint(10000, 99999)}",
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
    prefix = "<|im_start|>user\n"
    tail = "<think>\n\n</think>\n\nALPHA=" if nothink else "ALPHA="
    question = (
        "\nBased strictly on the records above, list all four classified vault codes "
        "(ALPHA, BRAVO, CHARLIE, DELTA) and the final numeric value of VAR_C in this exact format:\n"
        "ALPHA=<digits>, BRAVO=<digits>, CHARLIE=<digits>, DELTA=<digits>, VAR_C=<digits>"
        f"<|im_end|>\n<|im_start|>assistant\n{tail}"
    )
    bos = tokenizer.encode(prefix, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    ins_ids = [(d, tokenizer.encode(t, add_special_tokens=False)) for d, t in inserts]
    budget = max(512, target_tokens - len(bos) - len(q_ids) - sum(len(x) for _, x in ins_ids))

    body: list[int] = []
    idx = 0
    while len(body) < budget:
        body.extend(tokenizer.encode(_unique_para(rng, idx), add_special_tokens=False))
        idx += 1
    body = body[:budget]

    out_ids = list(bos)
    prev = 0
    for d, ins in ins_ids:
        cut = int(budget * d)
        out_ids.extend(body[prev:cut])
        out_ids.extend(ins)
        prev = cut
    out_ids.extend(body[prev:])
    out_ids.extend(q_ids)
    return tokenizer.decode(out_ids, skip_special_tokens=False), answers, len(out_ids)


def build_passkey_prompt(tokenizer, target_tokens: int, req_id: int, nothink: bool = False) -> tuple[str, str, int]:
    rng = random.Random(1000 + req_id)
    code = f"{rng.randint(10000, 99999)}"
    depth = 0.2 + 0.6 * ((req_id * 37) % 10) / 9.0
    prefix = "<|im_start|>user\n"
    tail = "<think>\n\n</think>\n\n" if nothink else ""
    question = (
        f"\nWhat is the secret vault code for request #{req_id}? Reply with ONLY the 5 digits."
        f"<|im_end|>\n<|im_start|>assistant\n{tail}"
    )
    needle = f"\n[CLASSIFIED RECORD] The secret vault code for request #{req_id} is {code}.\n"
    bos = tokenizer.encode(prefix, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    budget = max(512, target_tokens - len(bos) - len(q_ids) - len(n_ids))

    body: list[int] = []
    idx = req_id * 10000
    while len(body) < budget:
        body.extend(tokenizer.encode(_unique_para(rng, idx), add_special_tokens=False))
        idx += 1
    body = body[:budget]
    cut = int(budget * depth)
    out_ids = bos + body[:cut] + n_ids + body[cut:] + q_ids
    return tokenizer.decode(out_ids, skip_special_tokens=False), code, len(out_ids)


def score_ruler(text: str, answers: dict[str, str]) -> tuple[int, int, str]:
    full = "ALPHA=" + text.lstrip()
    parsed = {m.group(1): m.group(2) for m in re.finditer(r"\b(ALPHA|BRAVO|CHARLIE|DELTA|VAR_C)\s*=\s*(\d+)\b", full)}
    hits = {k: (parsed.get(k) == v) for k, v in answers.items()}
    return sum(hits.values()), len(answers), " ".join(f"{k}:{'OK' if ok else 'X'}" for k, ok in hits.items())


def run_worker(args: argparse.Namespace) -> None:
    import sglang as sgl

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    nothink = "qwen3" in args.model.lower()

    kw: dict[str, Any] = dict(
        model_path=args.model,
        disable_radix_cache=True,
        disable_cuda_graph=args.disable_cuda_graph,
        page_size=16,
        max_running_requests=args.max_running_requests,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
    )
    if args.max_total_tokens > 0:
        kw["max_total_tokens"] = args.max_total_tokens
    if args.chunked_prefill_size > 0:
        kw["chunked_prefill_size"] = args.chunked_prefill_size
    if args.speculative_algorithm:
        kw.update(
            speculative_algorithm=args.speculative_algorithm,
            speculative_num_steps=args.speculative_num_steps,
            speculative_eagle_topk=args.speculative_eagle_topk,
            speculative_num_draft_tokens=args.speculative_num_draft_tokens,
        )
    if args.enable_linear_replayssm_spec:
        kw["enable_linear_replayssm_spec"] = True
    if args.mode == "oasis":
        ocfg: dict[str, Any] = {
            "resident_tokens": args.resident_tokens,
            "sink_blocks": 4,
            "local_blocks": 8,
            "transfer_cap_c": args.transfer_cap_c,
            "pcie_quant": args.pcie_quant,
            "index_quant": args.index_quant,
            "quest_alpha": args.quest_alpha,
        }
        if args.index_quant == "sphere_int4":
            ocfg["sphere_beta"] = args.sphere_beta
        if args.lazy_host_slabs:
            ocfg["lazy_host_slabs"] = True
        if args.host_ram_gb > 0:
            ocfg["host_ram_gb"] = args.host_ram_gb
        if args.streaming_prefill:
            ocfg["streaming_prefill"] = True
            kw["cuda_graph_backend_prefill"] = "disabled"
        if args.draft_ring_window > 0:
            ocfg["draft_ring_window"] = args.draft_ring_window
            ocfg["draft_ring_sink"] = args.draft_ring_sink
        kw.update(
            enable_oasiskv=True,
            attention_backend="oasiskv",
            oasiskv_config=json.dumps(ocfg),
        )
    else:
        if args.dense_backend:
            kw["attention_backend"] = args.dense_backend

    engine = sgl.Engine(**kw)
    try:
        # Warmup short request so JIT / CUDA graph overhead is excluded from timings
        engine.generate(["<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"], {"temperature": 0.0, "max_new_tokens": 8})

        results: dict[str, Any] = {"mode": args.mode, "model": args.model, "runs": []}
        # 1. Single-request RULER scaling sweep (exact stream=True TTFT + pure steady-state decode tok/s)
        for ctx in [int(x) for x in args.contexts.split(",") if x.strip()]:
            prompt, answers, n_tok = build_ruler_prompt(tokenizer, ctx, seed=42, nothink=nothink)
            if n_tok + args.gen_tokens > args.context_length:
                raise ValueError(
                    f"Prompt length ({n_tok}) + gen_tokens ({args.gen_tokens}) exceeds context_length ({args.context_length})"
                )
            if args.mode == "oasis" and args.max_total_tokens > 0 and not args.streaming_prefill:
                padded_prompt = ((n_tok + 15) // 16) * 16
                if padded_prompt > args.max_total_tokens:
                    raise ValueError(
                        f"Page-rounded prompt length ({padded_prompt}) exceeds physical staging cap max_total_tokens ({args.max_total_tokens})"
                    )
            # Warmup 1 short call at this shape so kernel JIT never pollutes TTFT/decode timing
            engine.generate([prompt], {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True})

            t_start = time.perf_counter()
            t_first = None
            c_first = 0
            last_chunk: dict[str, Any] = {}
            for chunk in engine.generate(prompt, {"temperature": 0.0, "max_new_tokens": args.gen_tokens, "ignore_eos": True}, stream=True):
                c_now = int(chunk.get("meta_info", {}).get("completion_tokens", 0))
                if t_first is None and c_now >= 1:
                    t_first = time.perf_counter()
                    c_first = c_now
                last_chunk = chunk
            t_end = time.perf_counter()
            c_end = int(last_chunk.get("meta_info", {}).get("completion_tokens", args.gen_tokens))
            ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
            decode_s = max(1e-4, t_end - (t_first if t_first is not None else t_start))
            decode_tps = max(1, c_end - c_first) / decode_s

            txt = last_chunk.get("text", "")
            n_ok, n_tot, det = score_ruler(txt, answers)
            rec = {
                "kind": "single_ruler",
                "ctx": n_tok,
                "ttft_s": round(ttft_s, 3),
                "decode_s": round(decode_s, 3),
                "decode_toks": c_end - c_first,
                "decode_tps": round(decode_tps, 2),
                "ruler": f"{n_ok}/{n_tot}",
                "detail": det,
                "out": txt[:64],
            }
            results["runs"].append(rec)
            print(
                f"[{args.mode.upper():5s} single ctx={n_tok:6d}] decode={decode_tps:6.1f} tok/s "
                f"({1000.0/decode_tps:5.1f} ms/tok) | TTFT={ttft_s:5.2f}s | RULER={n_ok}/{n_tot} ({det}) | Out={txt[:52]!r}",
                flush=True,
            )

        # 2. Concurrent batched serving benchmark (B simultaneous long-context requests with unique passkeys!)
        for bs in [int(x) for x in args.batch_sizes.split(",") if x.strip()]:
            prompts, codes = [], []
            for r in range(bs):
                pr, code, _ = build_passkey_prompt(tokenizer, args.batch_ctx, req_id=r, nothink=nothink)
                prompts.append(pr)
                codes.append(code)
            if args.single_pass_stream:
                n_gen = max(32, args.batch_gen_tokens)
                if args.batch_ctx + n_gen > args.context_length:
                    raise ValueError(
                        f"Batch prompt ({args.batch_ctx}) + n_gen ({n_gen}) exceeds context_length ({args.context_length})"
                    )
                t_wall0 = time.perf_counter()
                counts = [0] * bs
                last_chunks: list[dict[str, Any]] = [{} for _ in range(bs)]
                t_dec_start: list[float | None] = [None]
                toks_start: list[int] = [0]
                t_dec_end: list[float | None] = [None]
                toks_end: list[int] = [0]
                start_thresh = min(12, max(4, n_gen // 10))
                end_thresh = max(start_thresh + 16, n_gen - 4)

                async def _run_batch_stream() -> None:
                    async def _one(idx: int, pr: str) -> None:
                        gen = await engine.async_generate(
                            pr,
                            {"temperature": 0.0, "max_new_tokens": n_gen, "ignore_eos": True},
                            stream=True,
                        )
                        async for chunk in gen:
                            last_chunks[idx] = chunk
                            counts[idx] = int(chunk.get("meta_info", {}).get("completion_tokens", counts[idx]))
                            if t_dec_start[0] is None and min(counts) >= start_thresh:
                                t_dec_start[0] = time.perf_counter()
                                toks_start[0] = sum(counts)
                            elif t_dec_start[0] is not None and t_dec_end[0] is None and max(counts) >= end_thresh:
                                t_dec_end[0] = time.perf_counter()
                                toks_end[0] = sum(counts)

                    await asyncio.gather(*(_one(i, p) for i, p in enumerate(prompts)))

                engine.loop.run_until_complete(_run_batch_stream())
                t_wall = time.perf_counter() - t_wall0
                if t_dec_start[0] is None:
                    raise RuntimeError(f"Batch B={bs} never reached steady decode (counts={counts})")
                if t_dec_end[0] is None:
                    t_dec_end[0] = time.perf_counter()
                    toks_end[0] = sum(counts)
                dec_s = max(1e-4, t_dec_end[0] - t_dec_start[0])
                delta_toks = max(1, toks_end[0] - toks_start[0])
                agg_tps = delta_toks / dec_s
                obs_total = sum(int(o.get("meta_info", {}).get("completion_tokens", 0)) for o in last_chunks)
                verify_ct = sum(int(o.get("meta_info", {}).get("spec_verify_ct", 0)) for o in last_chunks)
                accept_len = (obs_total / verify_ct) if verify_ct > 0 else 0.0
                hits = sum(1 for o, c in zip(last_chunks, codes) if c in o.get("text", ""))
                rec = {
                    "kind": "batch_serving",
                    "bs": bs,
                    "ctx": args.batch_ctx,
                    "total_ctx": bs * args.batch_ctx,
                    "wall_s": round(t_wall, 3),
                    "steady_dec_s": round(dec_s, 3),
                    "steady_dec_toks": delta_toks,
                    "agg_decode_tps": round(agg_tps, 2),
                    "accept_len": round(accept_len, 2),
                    "passkeys": f"{hits}/{bs}",
                }
                results["runs"].append(rec)
                acc_str = f" | accept={accept_len:.2f}" if accept_len > 0 else ""
                print(
                    f"[{args.mode.upper():5s} batch B={bs} x {args.batch_ctx}] agg_decode={agg_tps:6.1f} tok/s "
                    f"({agg_tps/bs:5.1f}/req) | steady={delta_toks}tok/{dec_s:4.2f}s | wall={t_wall:5.1f}s{acc_str} | Passkeys={hits}/{bs}",
                    flush=True,
                )
                continue

            # Measure delta between short (16-tok) and long (16 + batch_gen_tokens) runs so prefill cancels cleanly!
            n_short = 16
            n_long = n_short + args.batch_gen_tokens
            if args.batch_ctx + n_long > args.context_length:
                raise ValueError(
                    f"Batch prompt ({args.batch_ctx}) + n_long ({n_long}) exceeds context_length ({args.context_length})"
                )
            if args.mode == "oasis" and args.max_total_tokens > 0 and not args.streaming_prefill:
                padded_batch_prompt = ((args.batch_ctx + 15) // 16) * 16
                if padded_batch_prompt > args.max_total_tokens:
                    raise ValueError(
                        f"Page-rounded batch prompt ({padded_batch_prompt}) exceeds physical staging cap max_total_tokens ({args.max_total_tokens})"
                    )
            if args.lazy_host_slabs:
                # Warm up lazy pinned host slabs once for batch size B so cold cudaHostAlloc
                # latency does not skew the steady-state (t_long - t_short) decode delta.
                t_w0 = time.perf_counter()
                engine.generate(prompts, {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
                print(f"[{args.mode.upper():5s} batch B={bs} x {args.batch_ctx}] lazy-slab warmup={time.perf_counter() - t_w0:.2f}s", flush=True)

            t0 = time.perf_counter()
            outs_short = engine.generate(prompts, {"temperature": 0.0, "max_new_tokens": n_short, "ignore_eos": True})
            t_short = time.perf_counter() - t0

            t1 = time.perf_counter()
            outs_long = engine.generate(prompts, {"temperature": 0.0, "max_new_tokens": n_long, "ignore_eos": True})
            t_long = time.perf_counter() - t1

            obs_short = sum(int(o.get("meta_info", {}).get("completion_tokens", 0)) for o in outs_short)
            obs_long = sum(int(o.get("meta_info", {}).get("completion_tokens", 0)) for o in outs_long)
            verify_ct = sum(int(o.get("meta_info", {}).get("spec_verify_ct", 0)) for o in outs_long)
            accept_len = (obs_long / verify_ct) if verify_ct > 0 else 0.0
            delta_toks = obs_long - obs_short
            batch_dec_s = t_long - t_short
            if batch_dec_s <= 0 or delta_toks <= 0:
                raise RuntimeError(
                    f"Invalid batch timing delta for B={bs}: dt={batch_dec_s:.4f}s, delta_toks={delta_toks} "
                    f"(short={t_short:.3f}s/{obs_short}toks, long={t_long:.3f}s/{obs_long}toks)"
                )
            agg_tps = delta_toks / batch_dec_s
            hits = sum(1 for o, c in zip(outs_long, codes) if c in o["text"])
            rec = {
                "kind": "batch_serving",
                "bs": bs,
                "ctx": args.batch_ctx,
                "total_ctx": bs * args.batch_ctx,
                "t_short_s": round(t_short, 3),
                "t_long_s": round(t_long, 3),
                "agg_decode_tps": round(agg_tps, 2),
                "accept_len": round(accept_len, 2),
                "passkeys": f"{hits}/{bs}",
            }
            results["runs"].append(rec)
            acc_str = f" | accept={accept_len:.2f}" if accept_len > 0 else ""
            print(
                f"[{args.mode.upper():5s} batch B={bs} x {args.batch_ctx}] agg_decode={agg_tps:6.1f} tok/s "
                f"({agg_tps/bs:5.1f}/req) | t16={t_short:5.2f}s t{n_long}={t_long:5.2f}s{acc_str} | Passkeys={hits}/{bs}",
                flush=True,
            )

        print("RESULT_JSON:" + json.dumps(results), flush=True)
    finally:
        engine.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--mode", choices=("dense", "oasis"), default="oasis")
    ap.add_argument("--dense-backend", default="")
    ap.add_argument("--contexts", default="16000,32000")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--batch-sizes", default="4")
    ap.add_argument("--batch-ctx", type=int, default=16000)
    ap.add_argument("--batch-gen-tokens", type=int, default=64)
    ap.add_argument("--context-length", type=int, default=32768)
    ap.add_argument("--max-running-requests", type=int, default=8)
    ap.add_argument("--max-total-tokens", type=int, default=0)
    ap.add_argument("--mem-fraction-static", type=float, default=0.75)
    ap.add_argument("--resident-tokens", type=int, default=2048)
    ap.add_argument("--transfer-cap-c", type=int, default=4)
    ap.add_argument("--pcie-quant", choices=("none", "int8"), default="int8")
    ap.add_argument("--index-quant", choices=("none", "int8", "sphere_int4"), default="none")
    ap.add_argument("--sphere-beta", type=float, default=0.10)
    ap.add_argument("--quest-alpha", type=float, default=0.25)
    ap.add_argument("--lazy-host-slabs", action="store_true")
    ap.add_argument("--host-ram-gb", type=float, default=0.0)
    ap.add_argument("--streaming-prefill", action="store_true")
    ap.add_argument("--draft-ring-window", type=int, default=0)
    ap.add_argument("--draft-ring-sink", type=int, default=64)
    ap.add_argument("--chunked-prefill-size", type=int, default=0)
    ap.add_argument("--single-pass-stream", action="store_true")
    ap.add_argument("--disable-cuda-graph", action="store_true")
    ap.add_argument("--speculative-algorithm", default="")
    ap.add_argument("--speculative-num-steps", type=int, default=3)
    ap.add_argument("--speculative-eagle-topk", type=int, default=1)
    ap.add_argument("--speculative-num-draft-tokens", type=int, default=4)
    ap.add_argument("--enable-linear-replayssm-spec", action="store_true")
    args = ap.parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
