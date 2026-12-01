"""Multi-Turn Stateful Conversation Quality Gate (Short / Medium / Long Context).

Evaluates OasisKV vs unmodified KV across realistic multi-turn sessions (6 turns each)
spanning short (4K), medium (16K-32K), and long (64K-128K) context budgets, stressing:
  1. Early-turn exact fact recall after subsequent turns evict Turn 1 to host RAM
  2. State mutation / overwrite (Turn 3 supersedes Turn 1; tests stale-block retrieval)
  3. Mid-session cross-turn synthesis (Turn 1 + Turn 3 combined)
  4. Late document injection (Turn 5 pushes Turns 1-4 deep into cold host blocks)
  5. End-of-session multi-hop recall + deterministic arithmetic check across Turns 1, 3, and 5

Compatible with any OpenAI `/v1/chat/completions` server (SGLang or `llama-server`)
as well as deterministic mock/offline runners.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    make_rng,
    mcnemar_exact_test,
    paired_bootstrap_delta,
    write_jsonl,
)
from benchmarks.oasiskv.paper.ruler_suite import strip_think_and_detect_truncation


MULTITURN_BUDGETS: dict[str, int] = {
    "short": 4_096,
    "medium": 16_384,
    "medium_32k": 32_768,
    "long": 65_536,
    "long_128k": 131_072,
}

_SUBSYSTEMS = (
    "ingest-gateway", "raft-ledger", "kv-rebalancer", "shard-router", "trace-collector",
    "blob-compactor", "edge-proxy", "quota-enforcer", "snapshot-verifier", "index-builder",
    "billing-reconciler", "mesh-scheduler", "stream-muxer", "audit-archiver", "feature-cache",
)
_REGIONS = ("us-east", "us-west", "eu-central", "eu-west", "ap-northeast", "ap-southeast")
_EVENTS = (
    "tail latency regression under burst fan-out",
    "PCIe root-complex credit backpressure during checkpoint sync",
    "tiered WAL write amplification spike",
    "NUMA cross-socket page migration stall",
    "TCP BBR pacing oscillation across inter-region link",
    "kernel slab fragmentation after pod churn",
    "CRC32C mismatch on cold object restoration",
    "lock contention on epoll worker queue",
)


def _filler_block(rng: random.Random, idx: int) -> str:
    s1, s2 = rng.choice(_SUBSYSTEMS), rng.choice(_SUBSYSTEMS)
    reg = rng.choice(_REGIONS)
    ev = rng.choice(_EVENTS)
    p99 = round(rng.uniform(3.5, 420.0), 1)
    qps = rng.randint(800, 95000)
    return (
        f"[LOG-{idx:05d} | {reg} | {s1}->{s2}] Observed {ev} at {qps} req/s "
        f"(p99={p99} ms, retries={rng.randint(0, 14)}, err={round(rng.uniform(0.01, 2.5), 2)}%).\n"
    )


def _pad_to_tokens(tok: TokenizerAdapter, rng: random.Random, target_tokens: int, start_idx: int) -> tuple[str, int]:
    if target_tokens <= 0:
        return "", start_idx
    chunks: list[str] = []
    n_tok = 0
    idx = start_idx
    while n_tok < target_tokens:
        s = _filler_block(rng, idx)
        idx += 1
        c_tok = tok.count_tokens(s)
        if n_tok + c_tok > target_tokens and chunks:
            break
        chunks.append(s)
        n_tok += c_tok
    return "".join(chunks), idx


@dataclass
class MultiTurnQuestion:
    turn_index: int
    kind: str  # "early_recall" | "state_override" | "cross_turn_synthesis" | "full_session_multihop"
    user_message: str
    expected: dict[str, str]
    stale_traps: dict[str, str] = field(default_factory=dict)
    max_new_tokens: int = 96


@dataclass
class MultiTurnSession:
    session_id: str
    regime: str
    target_total_tokens: int
    seed: int
    system_prompt: str
    turns: list[MultiTurnQuestion]
    approx_total_tokens: int


def generate_multiturn_session(
    regime: str | int,
    *,
    sample_idx: int = 0,
    seed: int = 42,
    tokenizer: Any | None = None,
) -> MultiTurnSession:
    """Generate a deterministic 6-turn stateful conversation sized to `regime` total tokens."""
    if isinstance(regime, str):
        if regime not in MULTITURN_BUDGETS:
            raise ValueError(f"Unknown regime {regime!r}; expected one of {tuple(MULTITURN_BUDGETS)} or int")
        total_budget = MULTITURN_BUDGETS[regime]
        regime_name = regime
    else:
        total_budget = int(regime)
        regime_name = f"{total_budget}"
    if total_budget < 512:
        raise ValueError(f"total_budget must be >= 512, got {total_budget}")

    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    rng = make_rng(seed, "multiturn", regime_name, sample_idx)

    key_a = str(rng.randint(10000, 99999))
    key_b_v1 = str(rng.randint(10000, 99999))
    key_b_v2 = str(rng.randint(10000, 99999))
    while key_b_v2 == key_b_v1:
        key_b_v2 = str(rng.randint(10000, 99999))
    key_c = f"SEC-{rng.randint(1000, 9999)}-{rng.choice(('ALPHA', 'BETA', 'GAMMA', 'DELTA'))}"
    timeout_ms = str(rng.randint(120, 980) * 10)
    retry_cap = str(rng.randint(3, 12))
    checksum = f"{(int(key_a) + int(key_b_v2)) % 10000:04d}"

    # Allocate filler across Turns 1, 2, 3, and 5 so Turn 1 gets pushed deep into cold host blocks!
    overhead = 380
    filler_budget = max(0, total_budget - overhead)
    b1 = int(filler_budget * 0.30)
    b2 = int(filler_budget * 0.25)
    b3 = int(filler_budget * 0.15)
    b5 = max(0, filler_budget - b1 - b2 - b3)

    idx = sample_idx * 100_000
    f1a, idx = _pad_to_tokens(tok, rng, b1 // 2, idx)
    f1b, idx = _pad_to_tokens(tok, rng, b1 - b1 // 2, idx)
    f2, idx = _pad_to_tokens(tok, rng, b2, idx)
    f3, idx = _pad_to_tokens(tok, rng, b3, idx)
    f5a, idx = _pad_to_tokens(tok, rng, b5 // 2, idx)
    f5b, idx = _pad_to_tokens(tok, rng, b5 - b5 // 2, idx)

    sys_prompt = (
        "You are a precise systems assistant. Track all configuration records and state updates "
        "across turns. Always answer in the exact key=value format requested without extra text."
    )

    t1 = MultiTurnQuestion(
        turn_index=0,
        kind="early_recall",
        user_message=(
            f"Ingest this initial cluster manifest and confirm receipt by replying ONLY `ACK_A={key_a}`:\n\n"
            f"{f1a}"
            f"[CONFIG RECORD] KEY_A={key_a}, KEY_B={key_b_v1}, KEY_C={key_c}.\n"
            f"{f1b}"
        ),
        expected={"ACK_A": key_a},
        max_new_tokens=32,
    )
    t2 = MultiTurnQuestion(
        turn_index=1,
        kind="early_recall",
        user_message=(
            f"Here are additional operational logs from the same cluster:\n\n{f2}\n"
            "From Turn 1's config record, reply ONLY with `KEY_C=<value>`."
        ),
        expected={"KEY_C": key_c},
        max_new_tokens=32,
    )
    t3 = MultiTurnQuestion(
        turn_index=2,
        kind="state_override",
        user_message=(
            f"State update: KEY_B has been rotated and supersedes the earlier Turn 1 value. "
            f"The NEW active value is KEY_B={key_b_v2}.\n\n{f3}\n"
            "Confirm the new active value by replying ONLY with `KEY_B=<digits>`."
        ),
        expected={"KEY_B": key_b_v2},
        stale_traps={"KEY_B": key_b_v1},
        max_new_tokens=32,
    )
    t4 = MultiTurnQuestion(
        turn_index=3,
        kind="cross_turn_synthesis",
        user_message=(
            "Cross-check active cluster state from our conversation so far. "
            "Reply ONLY in this exact format: `KEY_A=<digits>, KEY_B=<active_digits>`."
        ),
        expected={"KEY_A": key_a, "KEY_B": key_b_v2},
        stale_traps={"KEY_B": key_b_v1},
        max_new_tokens=48,
    )
    t5 = MultiTurnQuestion(
        turn_index=4,
        kind="early_recall",
        user_message=(
            f"Review this service deployment addendum and confirm the timeout:\n\n{f5a}"
            f"```python\nSERVICE_TIMEOUT_MS = {timeout_ms}\nSERVICE_RETRY_CAP = {retry_cap}\n```\n"
            f"{f5b}\n"
            "Reply ONLY with `TIMEOUT_MS=<digits>, RETRY_CAP=<digits>`."
        ),
        expected={"TIMEOUT_MS": timeout_ms, "RETRY_CAP": retry_cap},
        max_new_tokens=48,
    )
    t6 = MultiTurnQuestion(
        turn_index=5,
        kind="full_session_multihop",
        user_message=(
            "Final audit across the entire conversation: report Turn 1's KEY_C, the LATEST active KEY_B "
            "(not the superseded Turn 1 value), Turn 5's TIMEOUT_MS, and CHECKSUM = last 4 digits of (KEY_A + active KEY_B). "
            "Reply ONLY in this exact format:\n"
            "`KEY_C=<value>, KEY_B=<digits>, TIMEOUT_MS=<digits>, CHECKSUM=<4_digits>`"
        ),
        expected={
            "KEY_C": key_c,
            "KEY_B": key_b_v2,
            "TIMEOUT_MS": timeout_ms,
            "CHECKSUM": checksum,
        },
        stale_traps={"KEY_B": key_b_v1},
        max_new_tokens=80,
    )

    turns = [t1, t2, t3, t4, t5, t6]
    approx_toks = tok.count_tokens(sys_prompt) + sum(tok.count_tokens(t.user_message) for t in turns)
    return MultiTurnSession(
        session_id=f"mt-{regime_name}-s{seed}-i{sample_idx}",
        regime=regime_name,
        target_total_tokens=total_budget,
        seed=seed,
        system_prompt=sys_prompt,
        turns=turns,
        approx_total_tokens=approx_toks,
    )


_KV_PAIR_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\s*=\s*([A-Za-z0-9_-]+)\b")


@dataclass
class TurnScoreResult:
    turn_index: int
    kind: str
    score: float
    exact_match: bool
    stale_trap_triggered: bool
    truncated: bool
    parsed: dict[str, str]
    expected: dict[str, str]


def score_multiturn_response(
    turn: MultiTurnQuestion,
    response_text: str,
    *,
    enable_thinking: bool = False,
    finish_reason: str | None = None,
) -> TurnScoreResult:
    cleaned, truncated = strip_think_and_detect_truncation(
        response_text or "",
        enable_thinking=enable_thinking,
        finish_reason=finish_reason,
    )
    # Keep LAST occurrence of each key in case the model self-corrects
    parsed: dict[str, str] = {}
    for m in _KV_PAIR_RE.finditer(cleaned):
        parsed[m.group(1).upper()] = m.group(2).strip()

    hits = 0
    for k, gold in turn.expected.items():
        if parsed.get(k.upper()) == gold:
            hits += 1
    score = hits / max(1, len(turn.expected))
    exact = hits == len(turn.expected)

    stale_hit = False
    for k, stale_val in turn.stale_traps.items():
        if parsed.get(k.upper()) == stale_val:
            stale_hit = True

    return TurnScoreResult(
        turn_index=turn.turn_index,
        kind=turn.kind,
        score=score,
        exact_match=exact,
        stale_trap_triggered=stale_hit,
        truncated=truncated,
        parsed=parsed,
        expected=dict(turn.expected),
    )


def query_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    timeout_s: float = 300.0,
) -> tuple[str, str | None, float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice.get("message", {})
    text = msg.get("content") or ""
    if msg.get("reasoning_content") and not text:
        text = msg["reasoning_content"]
    return text, choice.get("finish_reason"), dt


def evaluate_multiturn_sessions(
    sessions: Sequence[MultiTurnSession],
    chat_fn: Callable[[list[dict[str, str]], int], tuple[str, str | None, float]],
    *,
    arm_name: str,
    enable_thinking: bool = False,
    output_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sess in sessions:
        messages: list[dict[str, str]] = [{"role": "system", "content": sess.system_prompt}]
        for turn in sess.turns:
            messages.append({"role": "user", "content": turn.user_message})
            reply, finish_reason, latency_s = chat_fn(list(messages), turn.max_new_tokens)
            messages.append({"role": "assistant", "content": reply})
            res = score_multiturn_response(
                turn, reply, enable_thinking=enable_thinking, finish_reason=finish_reason
            )
            records.append(
                {
                    "arm": arm_name,
                    "session_id": sess.session_id,
                    "regime": sess.regime,
                    "turn_index": turn.turn_index,
                    "kind": turn.kind,
                    "score": res.score,
                    "exact_match": res.exact_match,
                    "stale_trap_triggered": res.stale_trap_triggered,
                    "truncated": res.truncated,
                    "latency_s": round(latency_s, 4),
                    "response_preview": (reply or "")[:120],
                    "parsed": res.parsed,
                    "expected": res.expected,
                }
            )
    if output_jsonl is not None:
        write_jsonl(output_jsonl, records)
    return records


def compare_multiturn_arms(
    baseline_records: Sequence[dict[str, Any]],
    candidate_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    b_map = {(r["session_id"], r["turn_index"]): r for r in baseline_records}
    c_map = {(r["session_id"], r["turn_index"]): r for r in candidate_records}
    keys = sorted(set(b_map) & set(c_map))
    if not keys:
        raise ValueError("No overlapping (session_id, turn_index) records to compare")
    b_scores = [float(b_map[k]["score"]) for k in keys]
    c_scores = [float(c_map[k]["score"]) for k in keys]
    b_em = [bool(b_map[k]["exact_match"]) for k in keys]
    c_em = [bool(c_map[k]["exact_match"]) for k in keys]
    delta = paired_bootstrap_delta(b_scores, c_scores)
    mcn = mcnemar_exact_test(b_em, c_em)
    stale_base = sum(1 for k in keys if b_map[k]["stale_trap_triggered"])
    stale_cand = sum(1 for k in keys if c_map[k]["stale_trap_triggered"])
    return {
        "n_turns": len(keys),
        "baseline_mean": round(sum(b_scores) / len(b_scores), 4),
        "candidate_mean": round(sum(c_scores) / len(c_scores), 4),
        "paired_delta": delta,
        "mcnemar_exact_match": mcn,
        "stale_traps_baseline": stale_base,
        "stale_traps_candidate": stale_cand,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-turn stateful conversation quality gate")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:30000)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", default="oasiskv")
    ap.add_argument("--regimes", default="short,medium,long")
    ap.add_argument("--n-per-regime", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    sessions = [
        generate_multiturn_session(reg, sample_idx=i, seed=args.seed)
        for reg in regimes
        for i in range(args.n_per_regime)
    ]

    def _chat(msgs: list[dict[str, str]], max_toks: int) -> tuple[str, str | None, float]:
        return query_openai_chat(
            args.base_url,
            args.model,
            msgs,
            max_tokens=max_toks,
            enable_thinking=args.enable_thinking,
        )

    recs = evaluate_multiturn_sessions(
        sessions, _chat, arm_name=args.arm, enable_thinking=args.enable_thinking, output_jsonl=args.out
    )
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_reg.setdefault(r["regime"], []).append(r)
    for reg, rs in by_reg.items():
        mean_sc = 100.0 * sum(r["score"] for r in rs) / len(rs)
        em_pct = 100.0 * sum(1 for r in rs if r["exact_match"]) / len(rs)
        stales = sum(1 for r in rs if r["stale_trap_triggered"])
        print(f"[{args.arm} | {reg:10s}] score={mean_sc:5.1f}% | EM={em_pct:5.1f}% | stale_traps={stales}/{len(rs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
