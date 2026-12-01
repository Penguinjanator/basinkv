"""LongBench v2 evaluation runner for OpenAI-compatible servers (OasisKV v2 paper, Cell C).

Runs the 503-item `THUDM/LongBench-v2` multiple-choice benchmark (or a deterministic
synthetic stand-in for offline CI) against any `/v1/chat/completions` server
(llama-server, SGLang, vLLM) and writes a structured JSON result plus a Markdown table.

Design choices:
  - Prompt: the official LongBench v2 zero-shot template (question and choices after the
    document, fixed final-answer sentence). With `--max-context-tokens`, the *document*
    is truncated from the middle (first half + last half kept, as in the official
    harness), so the question and choices are never cut.
  - Sampling: proportional stratified sampling with largest-remainder allocation, first
    over `(length, difficulty)` cells, then over domains inside each cell, so a
    `--max-samples` subset keeps the full-set mix and its accuracy stays comparable to
    full-set numbers. Fully determined by `--seed`.
  - Answer extraction: final answer is read only from text after the LAST `</think>`.
    An unterminated `<think>` block (reasoning truncated by the token cap) yields `None`,
    never a letter fished out of the scratchpad. Bare letters are accepted only when the
    whole visible answer is a single (optionally parenthesised) letter.
  - Paired statistics (`--compare-json`): exact two-sided McNemar test, discordant pair
    counts, Wilson 95% CIs per arm, paired percentile-bootstrap CI on the accuracy
    delta, and per-length / per-difficulty breakdowns. Pairing requires identical item
    sets, identical prompt hashes and identical decoding protocol, else it fails loudly.

Example:
    python -m benchmarks.oasiskv.paper.longbench_v2 \
        --base-url http://127.0.0.1:8080 --model qwen3.6-35b-a3b --arm stock \
        --tokenizer Qwen/Qwen3.6-35B-A3B --max-context-tokens 128000 \
        --out-json results/lbv2/stock.json
    python -m benchmarks.oasiskv.paper.longbench_v2 ... --arm oasiskv_wht_int4 \
        --out-json results/lbv2/wht_int4.json --compare-json results/lbv2/stock.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    bootstrap_ci,
    get_git_sha,
    make_rng,
    mcnemar_exact_test,
    paired_bootstrap_delta,
    sha256_text,
)
from benchmarks.oasiskv.paper.coding_multiturn_gate import (
    load_tokenizer_adapter,
    query_openai_chat,
)

SCHEMA = "oasiskv.longbench_v2.v1"
HF_DATASET = "THUDM/LongBench-v2"

LENGTHS: tuple[str, ...] = ("short", "medium", "long")
DIFFICULTIES: tuple[str, ...] = ("easy", "hard")
DOMAINS: tuple[str, ...] = (
    "Single-Document QA",
    "Multi-Document QA",
    "Long In-context Learning",
    "Long-dialogue History Understanding",
    "Code Repository Understanding",
    "Long Structured Data Understanding",
)
CHOICE_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")

DEFAULT_MAX_TOKENS_DIRECT = 1024
DEFAULT_MAX_TOKENS_THINKING = 8192
WILSON_Z_95 = 1.959963984540054

# Official LongBench v2 zero-shot prompt (prompts/0shot.txt in THUDM/LongBench).
PROMPT_TEMPLATE = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n$DOC$\n</text>\n\n"
    "What is the correct answer to this question: $Q$\n"
    "Choices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)

ChatFn = Callable[[list[dict[str, str]], int], tuple[str, "str | None", float]]


# ---------------------------------------------------------------------------
# Data model and loading
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LBv2Item:
    id: str
    domain: str
    sub_domain: str
    difficulty: str
    length: str
    question: str
    choice_A: str
    choice_B: str
    choice_C: str
    choice_D: str
    answer: str
    context: str

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "LBv2Item":
        required = (
            "_id", "domain", "difficulty", "length", "question",
            "choice_A", "choice_B", "choice_C", "choice_D", "answer", "context",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"LongBench v2 record missing keys {missing} (id={raw.get('_id')!r})")
        answer = str(raw["answer"]).strip().upper()
        if answer not in CHOICE_LETTERS:
            raise ValueError(f"LongBench v2 record {raw['_id']!r} has invalid answer {raw['answer']!r}")
        length = str(raw["length"]).strip().lower()
        difficulty = str(raw["difficulty"]).strip().lower()
        if length not in LENGTHS:
            raise ValueError(f"LongBench v2 record {raw['_id']!r} has unknown length {raw['length']!r}")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"LongBench v2 record {raw['_id']!r} has unknown difficulty {raw['difficulty']!r}")
        return cls(
            id=str(raw["_id"]),
            domain=str(raw["domain"]),
            sub_domain=str(raw.get("sub_domain", "")),
            difficulty=difficulty,
            length=length,
            question=str(raw["question"]),
            choice_A=str(raw["choice_A"]),
            choice_B=str(raw["choice_B"]),
            choice_C=str(raw["choice_C"]),
            choice_D=str(raw["choice_D"]),
            answer=answer,
            context=str(raw["context"]),
        )

    def choice(self, letter: str) -> str:
        return {"A": self.choice_A, "B": self.choice_B, "C": self.choice_C, "D": self.choice_D}[letter]


def load_jsonl_items(path: str | Path) -> list[LBv2Item]:
    """Load LongBench v2 records from a JSONL file, or a JSON array (official `data.json`)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        raws = json.loads(stripped)
    else:
        raws = [json.loads(line) for line in text.splitlines() if line.strip()]
    items = [LBv2Item.from_raw(r) for r in raws]
    _check_unique_ids(items)
    return items


def load_hf_items(name: str = HF_DATASET, split: str = "train") -> list[LBv2Item]:
    try:
        import datasets  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is not installed. Install it or pass --dataset-jsonl "
            "(download data.json from https://huggingface.co/datasets/THUDM/LongBench-v2)."
        ) from exc
    ds = datasets.load_dataset(name, split=split)
    items = [LBv2Item.from_raw(dict(r)) for r in ds]
    _check_unique_ids(items)
    return items


def _check_unique_ids(items: Sequence[LBv2Item]) -> None:
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"Duplicate LongBench v2 item id {it.id!r}")
        seen.add(it.id)


# ---------------------------------------------------------------------------
# Deterministic synthetic dataset (offline CI)
# ---------------------------------------------------------------------------

_SYN_SUBJECTS = (
    "tidal gauge", "kiln log", "rail interlock", "loom ledger", "barometer series",
    "harbor manifest", "foundry batch", "aqueduct survey", "lighthouse lens", "canal sluice",
)
_SYN_VERBS = (
    "was recalibrated after", "drifted slightly during", "was audited following",
    "was cross-checked against", "remained stable through", "was annotated before",
)
_SYN_EVENTS = (
    "the spring inspection", "a winter storm", "the quarterly review", "a supplier change",
    "the night shift handover", "a maintenance outage", "the annual census",
)
SYNTHETIC_SENTENCES_PER_LENGTH: dict[str, int] = {"short": 30, "medium": 90, "long": 240}


def synthetic_items(n: int = 48, *, seed: int = 42, scale: float = 1.0) -> list[LBv2Item]:
    """Deterministic LongBench-v2-shaped items. Each asks for the *current* code of one
    vault; `hard` items also contain superseded codes for the same vault as distractors."""
    if n <= 0:
        raise ValueError("synthetic item count must be positive")
    items: list[LBv2Item] = []
    for i in range(n):
        rng = make_rng("lbv2-synthetic", seed, i)
        length = LENGTHS[i % len(LENGTHS)]
        difficulty = DIFFICULTIES[(i // len(LENGTHS)) % len(DIFFICULTIES)]
        domain = DOMAINS[(i // (len(LENGTHS) * len(DIFFICULTIES))) % len(DOMAINS)]
        vault = f"V{rng.randint(100, 999)}-{i:03d}"
        codes: list[str] = []
        while len(codes) < 4:
            c = f"{rng.randint(100000, 999999)}"
            if c not in codes:
                codes.append(c)
        answer_idx = rng.randrange(4)
        n_sent = max(4, int(SYNTHETIC_SENTENCES_PER_LENGTH[length] * scale))
        sentences = [
            f"The {rng.choice(_SYN_SUBJECTS)} at station {rng.randint(1, 400)} "
            f"{rng.choice(_SYN_VERBS)} {rng.choice(_SYN_EVENTS)}."
            for _ in range(n_sent)
        ]
        correct = codes[answer_idx]
        needle = f"The current access code for vault {vault} is {correct}."
        sentences.insert(rng.randrange(len(sentences) + 1), needle)
        if difficulty == "hard":
            for j, c in enumerate(codes):
                if j == answer_idx:
                    continue
                sentences.insert(
                    rng.randrange(len(sentences) + 1),
                    f"A superseded access code for vault {vault} was {c}.",
                )
        items.append(
            LBv2Item(
                id=f"synth-{seed}-{i:04d}",
                domain=domain,
                sub_domain="synthetic",
                difficulty=difficulty,
                length=length,
                question=f"What is the current access code for vault {vault}?",
                choice_A=codes[0],
                choice_B=codes[1],
                choice_C=codes[2],
                choice_D=codes[3],
                answer=CHOICE_LETTERS[answer_idx],
                context=" ".join(sentences),
            )
        )
    return items


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def _parse_csv(value: str | None, allowed: Iterable[str] | None = None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    out = [v.strip() for v in value.split(",") if v.strip()]
    if allowed is not None:
        allowed_l = {a.lower(): a for a in allowed}
        bad = [v for v in out if v.lower() not in allowed_l]
        if bad:
            raise ValueError(f"unknown values {bad}; allowed: {sorted(allowed_l.values())}")
        out = [allowed_l[v.lower()] for v in out]
    return out


def stratified_sample(
    items: Sequence[LBv2Item],
    *,
    max_samples: int = 0,
    seed: int = 42,
    lengths: Sequence[str] | None = None,
    difficulties: Sequence[str] | None = None,
    domains: Sequence[str] | None = None,
) -> list[LBv2Item]:
    """Filter, then draw a proportional stratified sample over (length, difficulty, domain).

    `max_samples <= 0` or `>= len(filtered)` returns every filtered item. Allocation uses the
    largest-remainder method (seeded tie-breaks) and per-stratum seeded shuffles, so the
    result depends only on the item set and `seed`. Output is sorted by item id.
    """
    lset = set(lengths) if lengths else None
    dset = set(difficulties) if difficulties else None
    mset = set(domains) if domains else None
    pool = [
        it for it in items
        if (lset is None or it.length in lset)
        and (dset is None or it.difficulty in dset)
        and (mset is None or it.domain in mset)
    ]
    if not pool:
        raise ValueError("No LongBench v2 items match the requested length/difficulty/domain filters")
    if max_samples <= 0 or max_samples >= len(pool):
        return sorted(pool, key=lambda it: it.id)

    # Two-level allocation: the reported breakdowns are per length and per difficulty, so
    # (length, difficulty) cells get exact proportional quotas first; domains are then
    # balanced inside each cell. A flat 3-way allocation cannot keep those marginals when
    # strata are small (36 strata, ~14 items each on the 503-item set).
    cells: dict[tuple[str, str], list[LBv2Item]] = {}
    for it in pool:
        cells.setdefault((it.length, it.difficulty), []).append(it)
    cell_alloc = _largest_remainder(
        {k: len(v) for k, v in cells.items()}, max_samples, make_rng("lbv2-cells", seed)
    )

    chosen: list[LBv2Item] = []
    for ck in sorted(cells):
        domains_in_cell: dict[str, list[LBv2Item]] = {}
        for it in cells[ck]:
            domains_in_cell.setdefault(it.domain, []).append(it)
        dom_alloc = _largest_remainder(
            {d: len(v) for d, v in domains_in_cell.items()}, cell_alloc[ck], make_rng("lbv2-domains", seed, *ck)
        )
        for dom in sorted(domains_in_cell):
            members = sorted(domains_in_cell[dom], key=lambda it: it.id)
            make_rng("lbv2-stratum", seed, *ck, dom).shuffle(members)
            chosen.extend(members[: dom_alloc[dom]])
    return sorted(chosen, key=lambda it: it.id)


def _largest_remainder(sizes: dict[Any, int], budget: int, rng: Any) -> dict[Any, int]:
    """Proportional integer allocation of `budget` over groups; ties broken by a seeded shuffle."""
    total = sum(sizes.values())
    keys = sorted(sizes)
    quotas = {k: budget * sizes[k] / total for k in keys}
    alloc = {k: min(sizes[k], int(math.floor(quotas[k]))) for k in keys}
    tiebreak = {k: i for i, k in enumerate(rng.sample(keys, len(keys)))}
    order = sorted(keys, key=lambda k: (-(quotas[k] - alloc[k]), tiebreak[k]))
    remaining = budget - sum(alloc.values())
    while remaining > 0:
        progressed = False
        for k in order:
            if remaining == 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise ValueError("allocation budget exceeds population")
    return alloc


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _render(item: LBv2Item, doc: str) -> str:
    # Substitute $DOC$ last so document text containing "$Q$" etc. is never re-expanded.
    out = (
        PROMPT_TEMPLATE.replace("$Q$", item.question.strip())
        .replace("$C_A$", item.choice_A.strip())
        .replace("$C_B$", item.choice_B.strip())
        .replace("$C_C$", item.choice_C.strip())
        .replace("$C_D$", item.choice_D.strip())
    )
    return out.replace("$DOC$", doc.strip())


def truncate_middle(text: str, tokenizer: TokenizerAdapter, max_tokens: int) -> tuple[str, int, bool]:
    """Keep the first and last `max_tokens // 2` tokens (official LongBench v2 policy).

    Returns `(text, n_tokens_after, was_truncated)`.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        return text, len(ids), False
    half = max_tokens // 2
    head = tokenizer.decode(ids[:half], skip_special_tokens=True)
    tail = tokenizer.decode(ids[-(max_tokens - half):], skip_special_tokens=True)
    return head + tail, max_tokens, True


def build_prompt(
    item: LBv2Item,
    *,
    tokenizer: TokenizerAdapter | None = None,
    max_context_tokens: int = 0,
) -> dict[str, Any]:
    """Render the official zero-shot prompt. With `max_context_tokens > 0`, the whole prompt
    is held to that budget by middle-truncating only the document."""
    tok = tokenizer or TokenizerAdapter()
    doc = item.context
    truncated = False
    if max_context_tokens > 0:
        overhead = tok.count_tokens(_render(item, ""))
        doc_budget = max_context_tokens - overhead
        if doc_budget <= 0:
            raise ValueError(
                f"max_context_tokens={max_context_tokens} leaves no room for the document "
                f"(template+question+choices = {overhead} tokens) on item {item.id}"
            )
        doc, _, truncated = truncate_middle(doc, tok, doc_budget)
    prompt = _render(item, doc)
    return {
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "n_prompt_tok": tok.count_tokens(prompt),
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
# A choice letter: parenthesised/bracketed (either case) or a bare capital, not glued to a word.
_LETTER = r"(?:\(\s*([A-Da-d])\s*\)|\[\s*([A-Da-d])\s*\]|\b([A-D]))(?![A-Za-z0-9])"
_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i:<answer>)\s*" + _LETTER + r"\s*(?i:</answer>)"),
    re.compile(r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?" + _LETTER),
    re.compile(
        r"(?i:\banswer\s+is)\s*[:：]?\s*(?i:(?:option|choice)\s+)?" + _LETTER
    ),
    re.compile(
        r"(?i:\b(?:final\s+answer|correct\s+(?:answer|option|choice)|answer))\s*[:：]\s*"
        r"(?i:(?:option|choice)\s+)?" + _LETTER
    ),
)
_BARE_RE = re.compile(r"^\s*(?:\(\s*([A-Da-d])\s*\)|([A-D]))\s*[.)]?\s*$")
_LEADING_PAREN_RE = re.compile(r"^\s*\(\s*([A-D])\s*\)")


def strip_thinking(text: str) -> tuple[str, bool]:
    """Return `(visible_answer_text, reasoning_truncated)`.

    Visible text is everything after the LAST `</think>` (handles templates that pre-fill
    `<think>` in the prompt, so only `</think>` appears in the output). An opening
    `<think>` with no closing tag means reasoning was cut off: no visible answer.
    """
    closes = list(_THINK_CLOSE_RE.finditer(text))
    if closes:
        visible = text[closes[-1].end():]
        reopened = _THINK_OPEN_RE.search(visible)
        if reopened:
            visible = visible[: reopened.start()]
        return visible, False
    if _THINK_OPEN_RE.search(text):
        return "", True
    return text, False


def _normalize(text: str) -> str:
    out = text.replace("**", "").replace("__", "").replace("`", "")
    out = re.sub(r"(?<![A-Za-z0-9])\*([^*\n]+)\*(?![A-Za-z0-9])", r"\1", out)
    return out


def extract_answer(text: str | None) -> str | None:
    """Extract the final multiple-choice letter (`A`-`D`) or `None` if no unambiguous answer."""
    if not text:
        return None
    visible, truncated = strip_thinking(text)
    if truncated or not visible.strip():
        return None
    norm = _normalize(visible)
    for pat in _ANSWER_PATTERNS:
        matches = list(pat.finditer(norm))
        if matches:
            m = matches[-1]
            letter = next(g for g in m.groups() if g)
            return letter.upper()
    bare = _BARE_RE.match(norm)
    if bare:
        return next(g for g in bare.groups() if g).upper()
    lead = _LEADING_PAREN_RE.match(norm)
    if lead:
        return lead.group(1)
    return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def make_server_chat_fn(
    base_url: str,
    model: str,
    *,
    enable_thinking: bool,
    timeout_s: float,
    retries: int,
    retry_backoff_s: float = 5.0,
) -> ChatFn:
    """OpenAI-compatible chat function with bounded retries on transport errors."""

    def _chat(messages: list[dict[str, str]], max_tokens: int) -> tuple[str, str | None, float]:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return query_openai_chat(
                    base_url,
                    model,
                    messages,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    enable_thinking=enable_thinking,
                    timeout_s=timeout_s,
                )
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(retry_backoff_s * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    return _chat


@dataclass
class ItemResult:
    id: str
    domain: str
    sub_domain: str
    difficulty: str
    length: str
    answer: str
    pred: str | None
    correct: bool
    finish_reason: str | None
    latency_s: float | None
    prompt_sha256: str
    n_prompt_tok: int
    truncated: bool
    response: str
    error: str | None = None


def evaluate_items(
    items: Sequence[LBv2Item],
    chat_fn: ChatFn,
    *,
    max_tokens: int,
    tokenizer: TokenizerAdapter | None = None,
    max_context_tokens: int = 0,
    concurrency: int = 1,
    progress: bool = True,
) -> list[ItemResult]:
    """Query the model on every item. Transport failures are recorded per item (`error`),
    scored incorrect, and surfaced in the summary; they never raise mid-run."""
    tok = tokenizer or TokenizerAdapter()
    done = 0
    t_start = time.perf_counter()

    def _one(idx: int) -> ItemResult:
        # Built per item so at most `concurrency` long prompts are held in memory at once.
        it = items[idx]
        p = build_prompt(it, tokenizer=tok, max_context_tokens=max_context_tokens)
        text, finish, latency, err = "", None, None, None
        try:
            text, finish, latency = chat_fn([{"role": "user", "content": p["prompt"]}], max_tokens)
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
            err = f"{type(exc).__name__}: {exc}"
        pred = extract_answer(text) if err is None else None
        return ItemResult(
            id=it.id,
            domain=it.domain,
            sub_domain=it.sub_domain,
            difficulty=it.difficulty,
            length=it.length,
            answer=it.answer,
            pred=pred,
            correct=pred == it.answer,
            finish_reason=finish,
            latency_s=latency,
            prompt_sha256=p["prompt_sha256"],
            n_prompt_tok=p["n_prompt_tok"],
            truncated=p["truncated"],
            response=text,
            error=err,
        )

    results: list[ItemResult | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(_one, i): i for i in range(len(items))}
        for fut in futures:
            i = futures[fut]
            results[i] = fut.result()
            done += 1
            if progress:
                r = results[i]
                assert r is not None
                elapsed = time.perf_counter() - t_start
                status = "ERR" if r.error else ("ok " if r.correct else "x  ")
                print(
                    f"[longbench_v2] {done}/{len(items)} {status} {r.id} "
                    f"({r.length}/{r.difficulty}) pred={r.pred} gold={r.answer} "
                    f"elapsed={elapsed:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("wilson_ci requires n > 0")
    if not 0 <= k <= n:
        raise ValueError(f"wilson_ci requires 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def _group_stats(recs: Sequence[dict[str, Any]], *, n_boot: int, seed: int) -> dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if r["correct"])
    lo, hi = wilson_ci(k, n)
    boot = bootstrap_ci([1.0 if r["correct"] else 0.0 for r in recs], n_resamples=n_boot, seed=seed)
    return {
        "n": n,
        "correct": k,
        "accuracy": k / n,
        "wilson_low": lo,
        "wilson_high": hi,
        "bootstrap_low": boot["ci_low"],
        "bootstrap_high": boot["ci_high"],
        "n_unparsed": sum(1 for r in recs if r["pred"] is None and not r.get("error")),
        "n_errors": sum(1 for r in recs if r.get("error")),
        "n_truncated_reasoning": sum(1 for r in recs if r.get("finish_reason") == "length"),
    }


def _breakdown(
    recs: Sequence[dict[str, Any]], field_name: str, order: Sequence[str], *, n_boot: int, seed: int
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    values = list(order) + sorted({r[field_name] for r in recs} - set(order))
    for v in values:
        sub = [r for r in recs if r[field_name] == v]
        if sub:
            out[v] = _group_stats(sub, n_boot=n_boot, seed=seed)
    return out


def summarize(records: Sequence[dict[str, Any]], *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    if not records:
        raise ValueError("summarize requires at least one record")
    return {
        "overall": _group_stats(records, n_boot=n_boot, seed=seed),
        "by_length": _breakdown(records, "length", LENGTHS, n_boot=n_boot, seed=seed),
        "by_difficulty": _breakdown(records, "difficulty", DIFFICULTIES, n_boot=n_boot, seed=seed),
        "by_domain": _breakdown(records, "domain", DOMAINS, n_boot=n_boot, seed=seed),
    }


# Protocol fields that must match for a paired comparison to be valid.
PAIRING_CONFIG_KEYS: tuple[str, ...] = ("enable_thinking", "max_tokens", "max_context_tokens", "dataset_source")


def _paired_block(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    ni_margin: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    b_pass = [bool(b["correct"]) for b, _ in pairs]
    c_pass = [bool(c["correct"]) for _, c in pairs]
    n = len(pairs)
    kb, kc = sum(b_pass), sum(c_pass)
    mc = mcnemar_exact_test(b_pass, c_pass)
    delta = paired_bootstrap_delta(
        [float(x) for x in b_pass],
        [float(x) for x in c_pass],
        n_resamples=n_boot,
        non_inferiority_margin=-abs(ni_margin),
        seed=seed,
    )
    b_lo, b_hi = wilson_ci(kb, n)
    c_lo, c_hi = wilson_ci(kc, n)
    return {
        "n": n,
        "baseline_accuracy": kb / n,
        "candidate_accuracy": kc / n,
        "baseline_wilson": [b_lo, b_hi],
        "candidate_wilson": [c_lo, c_hi],
        "delta": delta["delta_mean"],
        "delta_ci_low": delta["ci_low"],
        "delta_ci_high": delta["ci_high"],
        "non_inferiority_margin": -abs(ni_margin),
        "non_inferior": delta["non_inferior"],
        "mcnemar": mc,
    }


def compare_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    ni_margin: float = 0.02,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison of two LongBench v2 result documents (candidate vs baseline)."""
    for doc, label in ((baseline, "baseline"), (candidate, "candidate")):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"{label} is not a {SCHEMA} document (schema={doc.get('schema')!r})")
    bcfg, ccfg = baseline["config"], candidate["config"]
    mismatched = [k for k in PAIRING_CONFIG_KEYS if bcfg.get(k) != ccfg.get(k)]
    if mismatched:
        raise ValueError(
            "Paired comparison requires identical protocol; mismatched config keys: "
            + ", ".join(f"{k} ({bcfg.get(k)!r} vs {ccfg.get(k)!r})" for k in mismatched)
        )
    bmap = {r["id"]: r for r in baseline["items"]}
    cmap = {r["id"]: r for r in candidate["items"]}
    if set(bmap) != set(cmap):
        only_b = sorted(set(bmap) - set(cmap))[:5]
        only_c = sorted(set(cmap) - set(bmap))[:5]
        raise ValueError(f"Item sets differ: only_in_baseline={only_b}, only_in_candidate={only_c}")
    for iid in sorted(bmap):
        if bmap[iid]["prompt_sha256"] != cmap[iid]["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch on item {iid}: arms did not see identical prompts")

    excluded = sorted(i for i in bmap if bmap[i].get("error") or cmap[i].get("error"))
    pairs = [(bmap[i], cmap[i]) for i in sorted(bmap) if i not in set(excluded)]
    if not pairs:
        raise ValueError("No valid pairs left after excluding transport errors")

    out: dict[str, Any] = {
        "baseline_arm": bcfg.get("arm"),
        "candidate_arm": ccfg.get("arm"),
        "n_excluded_errors": len(excluded),
        "excluded_ids": excluded,
        "overall": _paired_block(pairs, ni_margin=ni_margin, n_boot=n_boot, seed=seed),
        "by_length": {},
        "by_difficulty": {},
    }
    for field_name, order, key in (("length", LENGTHS, "by_length"), ("difficulty", DIFFICULTIES, "by_difficulty")):
        for v in order:
            sub = [(b, c) for b, c in pairs if b[field_name] == v]
            if sub:
                out[key][v] = _paired_block(sub, ni_margin=ni_margin, n_boot=n_boot, seed=seed)
    return out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def summary_markdown(doc: dict[str, Any]) -> str:
    cfg, summ = doc["config"], doc["summary"]
    lines = [
        f"### LongBench v2: `{cfg.get('arm')}` on `{cfg.get('model')}`",
        "",
        f"Source: {cfg.get('dataset_source')}; thinking={'on' if cfg.get('enable_thinking') else 'off'}; "
        f"max_tokens={cfg.get('max_tokens')}; max_context_tokens={cfg.get('max_context_tokens') or 'none'}; "
        f"seed={cfg.get('seed')}.",
        "",
        "| Subset | n | Correct | Accuracy | 95% Wilson CI | 95% Bootstrap CI | Unparsed | Errors |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]

    def _row(label: str, s: dict[str, Any]) -> str:
        return (
            f"| {label} | {s['n']} | {s['correct']} | {_pct(s['accuracy'])} | "
            f"[{_pct(s['wilson_low'])}, {_pct(s['wilson_high'])}] | "
            f"[{_pct(s['bootstrap_low'])}, {_pct(s['bootstrap_high'])}] | "
            f"{s['n_unparsed']} | {s['n_errors']} |"
        )

    lines.append(_row("**Overall**", summ["overall"]))
    for k, s in summ["by_length"].items():
        lines.append(_row(f"Length: {k}", s))
    for k, s in summ["by_difficulty"].items():
        lines.append(_row(f"Difficulty: {k}", s))
    return "\n".join(lines) + "\n"


def comparison_markdown(cmp: dict[str, Any]) -> str:
    b, c = cmp["baseline_arm"], cmp["candidate_arm"]
    lines = [
        f"### Paired comparison: `{c}` vs `{b}`",
        "",
        f"| Subset | n | `{b}` | `{c}` | Delta (pp) | 95% Paired Bootstrap CI (pp) | "
        f"Discordant ({b}-only / {c}-only) | McNemar p |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]

    def _row(label: str, s: dict[str, Any]) -> str:
        mc = s["mcnemar"]
        return (
            f"| {label} | {s['n']} | {_pct(s['baseline_accuracy'])} | {_pct(s['candidate_accuracy'])} | "
            f"{100.0 * s['delta']:+.1f} | [{100.0 * s['delta_ci_low']:+.1f}, {100.0 * s['delta_ci_high']:+.1f}] | "
            f"{mc['baseline_only']} / {mc['candidate_only']} | {mc['p_value']:.3f} |"
        )

    lines.append(_row("**Overall**", cmp["overall"]))
    for k, s in cmp["by_length"].items():
        lines.append(_row(f"Length: {k}", s))
    for k, s in cmp["by_difficulty"].items():
        lines.append(_row(f"Difficulty: {k}", s))
    ov = cmp["overall"]
    lines += [
        "",
        f"Non-inferiority (margin {100.0 * ov['non_inferiority_margin']:+.1f} pp, lower CI bound): "
        f"**{'PASS' if ov['non_inferior'] else 'NOT SHOWN'}**. "
        f"Pairs excluded for transport errors: {cmp['n_excluded_errors']}.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LongBench v2 runner for OpenAI-compatible servers")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true", help="Deterministic offline synthetic items (CI)")
    src.add_argument("--dataset-jsonl", type=Path, default=None, help="Local LongBench v2 JSONL or data.json")
    src.add_argument("--hf-dataset", default=HF_DATASET, help="HF dataset id used when no local source is given")
    ap.add_argument("--synthetic-n", type=int, default=48)
    ap.add_argument("--synthetic-scale", type=float, default=1.0)
    ap.add_argument("--base-url", default="", help="Server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--model", default="", help="Model name sent in the request")
    ap.add_argument("--arm", default="oasiskv", help="Arm label recorded in results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all filtered items")
    ap.add_argument("--lengths", default="", help="Comma-separated subset of short,medium,long")
    ap.add_argument("--difficulties", default="", help="Comma-separated subset of easy,hard")
    ap.add_argument("--domains", default="", help="Comma-separated domain names (exact)")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--enable-thinking", dest="enable_thinking", action="store_true")
    think.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    ap.set_defaults(enable_thinking=False)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help=f"0 = {DEFAULT_MAX_TOKENS_DIRECT} (direct) or {DEFAULT_MAX_TOKENS_THINKING} (thinking)")
    ap.add_argument("--max-context-tokens", type=int, default=0, help="Prompt budget; 0 = no truncation")
    ap.add_argument("--tokenizer", default="", help="HF tokenizer for exact truncation (else whitespace fallback)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--request-timeout-s", type=float, default=1800.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--allow-errors", action="store_true", help="Exit 0 even if some requests failed")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None, help="Default: --out-json with .md suffix")
    ap.add_argument("--compare-json", type=Path, default=None, help="Baseline result JSON for paired stats")
    ap.add_argument("--ni-margin", type=float, default=0.02, help="Non-inferiority margin (fraction)")
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true", help="Sample and render prompts only; no requests")
    ap.add_argument("--quiet", action="store_true")
    return ap


def load_items_from_args(args: argparse.Namespace) -> tuple[list[LBv2Item], str]:
    if args.synthetic:
        return (
            synthetic_items(args.synthetic_n, seed=args.seed, scale=args.synthetic_scale),
            f"synthetic(n={args.synthetic_n},scale={args.synthetic_scale},seed={args.seed})",
        )
    if args.dataset_jsonl is not None:
        return load_jsonl_items(args.dataset_jsonl), f"jsonl:{args.dataset_jsonl.name}"
    return load_hf_items(args.hf_dataset), f"hf:{args.hf_dataset}"


def main(argv: Sequence[str] | None = None, *, chat_fn: ChatFn | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        lengths = _parse_csv(args.lengths, LENGTHS)
        difficulties = _parse_csv(args.difficulties, DIFFICULTIES)
    except ValueError as exc:
        ap.error(str(exc))
    domains = _parse_csv(args.domains)
    max_tokens = args.max_tokens or (
        DEFAULT_MAX_TOKENS_THINKING if args.enable_thinking else DEFAULT_MAX_TOKENS_DIRECT
    )

    all_items, source = load_items_from_args(args)
    items = stratified_sample(
        all_items,
        max_samples=args.max_samples,
        seed=args.seed,
        lengths=lengths,
        difficulties=difficulties,
        domains=domains,
    )
    tok = load_tokenizer_adapter(args.tokenizer or None)
    if args.max_context_tokens > 0 and tok.is_fallback and not args.synthetic:
        print(
            "[longbench_v2] WARNING: truncating with the whitespace fallback tokenizer; token counts "
            "will not match the server. Pass --tokenizer for exact budgeting.",
            file=sys.stderr,
        )

    if args.dry_run:
        prompts = [build_prompt(it, tokenizer=tok, max_context_tokens=args.max_context_tokens) for it in items]
        strata: dict[str, int] = {}
        for it in items:
            key = f"{it.length}/{it.difficulty}"
            strata[key] = strata.get(key, 0) + 1
        print(json.dumps({
            "source": source,
            "n_items": len(items),
            "strata": dict(sorted(strata.items())),
            "n_truncated": sum(1 for p in prompts if p["truncated"]),
            "max_prompt_tokens": max(p["n_prompt_tok"] for p in prompts),
            "ids": [it.id for it in items],
        }, indent=2))
        return 0

    if chat_fn is None:
        if not args.base_url or not args.model:
            ap.error("--base-url and --model are required unless --dry-run is set")
        chat_fn = make_server_chat_fn(
            args.base_url,
            args.model,
            enable_thinking=args.enable_thinking,
            timeout_s=args.request_timeout_s,
            retries=args.retries,
        )

    t0 = time.perf_counter()
    results = evaluate_items(
        items,
        chat_fn,
        max_tokens=max_tokens,
        tokenizer=tok,
        max_context_tokens=args.max_context_tokens,
        concurrency=args.concurrency,
        progress=not args.quiet,
    )
    wall_s = time.perf_counter() - t0
    records = [asdict(r) for r in results]
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "config": {
            "arm": args.arm,
            "model": args.model,
            "base_url": args.base_url,
            "dataset_source": source,
            "seed": args.seed,
            "max_samples": args.max_samples,
            "lengths": lengths,
            "difficulties": difficulties,
            "domains": domains,
            "enable_thinking": bool(args.enable_thinking),
            "max_tokens": max_tokens,
            "max_context_tokens": args.max_context_tokens,
            "tokenizer": tok.name,
            "git_sha": get_git_sha(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "wall_s": wall_s,
        },
        "summary": summarize(records, n_boot=args.bootstrap_resamples, seed=args.seed),
        "items": records,
    }
    md = summary_markdown(doc)
    if args.compare_json is not None:
        baseline = json.loads(args.compare_json.read_text(encoding="utf-8"))
        doc["comparison"] = compare_runs(
            baseline, doc, ni_margin=args.ni_margin, n_boot=args.bootstrap_resamples, seed=args.seed
        )
        md += "\n" + comparison_markdown(doc["comparison"])

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        md_path = args.out_md or args.out_json.with_suffix(".md")
        md_path.write_text(md, encoding="utf-8")
    elif args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)

    n_err = doc["summary"]["overall"]["n_errors"]
    if n_err:
        print(f"[longbench_v2] {n_err}/{len(records)} requests failed (scored incorrect).", file=sys.stderr)
        if not args.allow_errors:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
