"""OasisKV v2 Paper Evaluation Harness.

Shared primitives for deterministic tokenization, prompt hashing (G12),
paired JSONL result logging, and statistical evaluation (G7/G10).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


_FALLBACK_TOKEN_RE = re.compile(r"\s*[A-Za-z0-9_]+|\s*[^\sA-Za-z0-9_]+|\s+")


class WhitespaceFallbackTokenizer:
    """Fast deterministic invertible tokenizer for CPU tests without HF transformers.

    Token IDs are derived from BLAKE2b digests so they are 100% deterministic
    across processes and independent of PYTHONHASHSEED.
    """

    name_or_path: str = "whitespace-fallback"

    def __init__(self) -> None:
        self._tok_to_id: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}

    def _intern(self, tok: str) -> int:
        tid = self._tok_to_id.get(tok)
        if tid is not None:
            return tid
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        tid = int.from_bytes(digest, "big") & ((1 << 53) - 1)
        while tid in self._id_to_tok and self._id_to_tok[tid] != tok:
            tid = (tid + 1) & ((1 << 53) - 1)
        self._tok_to_id[tok] = tid
        self._id_to_tok[tid] = tok
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [self._intern(m.group(0)) for m in _FALLBACK_TOKEN_RE.finditer(text)]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id_to_tok.get(int(tid), "") for tid in token_ids)


class TokenizerAdapter:
    """Uniform wrapper over any HuggingFace tokenizer or WhitespaceFallbackTokenizer.

    Enforces G13 (chat template application via `apply_chat_template` when
    available, never hand-rolled Qwen-specific `<think>` strings) and G12
    (exact token-ID SHA-256 hashing).
    """

    def __init__(self, tokenizer: Any | None = None) -> None:
        self._tok = tokenizer if tokenizer is not None else WhitespaceFallbackTokenizer()
        self.is_fallback = isinstance(self._tok, WhitespaceFallbackTokenizer)

    @property
    def name(self) -> str:
        return str(getattr(self._tok, "name_or_path", type(self._tok).__name__))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        try:
            ids = self._tok.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = self._tok.encode(text)
        return [int(x) for x in ids]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        try:
            return str(self._tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens))
        except TypeError:
            return str(self._tok.decode(list(token_ids)))

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text, add_special_tokens=False))

    def apply_chat_template(
        self,
        user_content: str,
        *,
        system_content: str | None = None,
        enable_thinking: bool = False,
        assistant_prefix: str = "",
    ) -> tuple[str, str]:
        """Render a chat prompt and return `(rendered_text, template_sha256)`.

        Uses `tokenizer.apply_chat_template(..., enable_thinking=...)` whenever
        the underlying tokenizer exposes a chat template (G13).
        """
        messages: list[dict[str, str]] = []
        if system_content:
            messages.append({"role": "system", "content": system_content})
        messages.append({"role": "user", "content": user_content})

        apply_fn = getattr(self._tok, "apply_chat_template", None)
        has_template = bool(getattr(self._tok, "chat_template", None))
        if callable(apply_fn) and has_template:
            try:
                rendered = apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                rendered = apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            template_src = f"hf:{self.name}:thinking={int(enable_thinking)}:{getattr(self._tok, 'chat_template', '')}"
        else:
            parts: list[str] = []
            if system_content:
                parts.append(f"System:\n{system_content}\n")
            parts.append(f"User:\n{user_content}\nAssistant:\n")
            rendered = "".join(parts)
            template_src = f"plain:thinking={int(enable_thinking)}"

        if assistant_prefix:
            rendered = rendered + assistant_prefix
        template_sha = hashlib.sha256(template_src.encode("utf-8")).hexdigest()
        return str(rendered), template_sha


def sha256_token_ids(token_ids: Sequence[int]) -> str:
    """Canonical SHA-256 over exact token ID sequence (Guardrail G12)."""
    h = hashlib.sha256()
    # Encode as comma-separated canonical ASCII ints to remain portable across bit widths.
    h.update(",".join(str(int(t)) for t in token_ids).encode("ascii"))
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_git_sha(cwd: str | Path | None = None) -> str:
    """Return current git HEAD SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


@dataclass
class ResultRecord:
    """Canonical per-request JSONL log schema (Blueprint Implementation Map)."""

    run_id: str
    task: str
    sample_id: str
    arm: str
    model: str
    prompt_sha256: str
    n_prompt_tok: int
    seed: int
    score: float
    text: str = ""
    n_out: int = 0
    git_sha: str = "unknown"
    sglang_sha: str = "unknown"
    wiring_sha: str = "unknown"
    model_rev: str = "unknown"
    w_dtype: str = "bf16"
    arm_cfg: dict[str, Any] = field(default_factory=dict)
    gpu_env_id: str = "unknown"
    sampling: dict[str, Any] = field(default_factory=dict)
    template_sha256: str = ""
    t_arrive: float | None = None
    t_first: float | None = None
    t_tokens: list[float] = field(default_factory=list)
    t_finish: float | None = None
    kl_stats: dict[str, Any] | None = None
    pcie_bytes: int | None = None
    gpu_mem_snapshot: dict[str, Any] | None = None
    host_pinned_bytes: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResultRecord":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


def write_jsonl(path: str | Path, records: Sequence[ResultRecord | dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            obj = rec.to_dict() if isinstance(rec, ResultRecord) else dict(rec)
            fh.write(json.dumps(obj, sort_keys=True) + "\n")
    return p


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat: str = "mean",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for mean or median."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one value")
    fn: Callable[[np.ndarray], float] = (
        (lambda x: float(np.median(x))) if stat == "median" else (lambda x: float(np.mean(x)))
    )
    point = fn(arr)
    if arr.size == 1:
        return {"point": point, "ci_low": point, "ci_high": point, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samples = arr[idx]
    stats = np.median(samples, axis=1) if stat == "median" else np.mean(samples, axis=1)
    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return {"point": point, "ci_low": lo, "ci_high": hi, "n": int(arr.size)}


def paired_bootstrap_delta(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    non_inferiority_margin: float = -0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap CI for `candidate - baseline` with non-inferiority check (G10)."""
    base = np.asarray(baseline_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    if base.shape != cand.shape or base.ndim != 1 or base.size == 0:
        raise ValueError("baseline_scores and candidate_scores must be equal-length non-empty 1D sequences")
    deltas = cand - base
    ci = bootstrap_ci(deltas, stat="mean", n_resamples=n_resamples, alpha=alpha, seed=seed)
    return {
        "baseline_mean": float(np.mean(base)),
        "candidate_mean": float(np.mean(cand)),
        "delta_mean": ci["point"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n": int(base.size),
        "non_inferiority_margin": float(non_inferiority_margin),
        "non_inferior": bool(ci["ci_low"] >= non_inferiority_margin),
    }


def mcnemar_exact_test(
    baseline_pass: Sequence[bool],
    candidate_pass: Sequence[bool],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (no scipy dependency)."""
    if len(baseline_pass) != len(candidate_pass) or len(baseline_pass) == 0:
        raise ValueError("baseline_pass and candidate_pass must be equal-length non-empty sequences")
    b = 0  # baseline pass, candidate fail
    c = 0  # baseline fail, candidate pass
    both_pass = 0
    both_fail = 0
    for bp, cp in zip(baseline_pass, candidate_pass):
        bp_b, cp_b = bool(bp), bool(cp)
        if bp_b and cp_b:
            both_pass += 1
        elif bp_b and not cp_b:
            b += 1
        elif not bp_b and cp_b:
            c += 1
        else:
            both_fail += 1
    n_disc = b + c
    if n_disc == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0 ** n_disc)
        p_value = min(1.0, 2.0 * tail)
    return {
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_only": b,
        "candidate_only": c,
        "discordant": n_disc,
        "p_value": float(p_value),
    }


def validate_paired_records(
    baseline_records: Sequence[ResultRecord | dict[str, Any]],
    candidate_records: Sequence[ResultRecord | dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Validate G12/G21 invariants across two arms and return aligned record pairs.

    Raises ValueError if sample sets, prompt SHA-256 hashes, sampling configs,
    template hashes, or weight dtypes differ between arms.
    """
    base_map: dict[tuple[str, str], dict[str, Any]] = {}
    cand_map: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in baseline_records:
        d = raw.to_dict() if isinstance(raw, ResultRecord) else dict(raw)
        key = (str(d["task"]), str(d["sample_id"]))
        if key in base_map:
            raise ValueError(f"Duplicate baseline record for {key}")
        base_map[key] = d
    for raw in candidate_records:
        d = raw.to_dict() if isinstance(raw, ResultRecord) else dict(raw)
        key = (str(d["task"]), str(d["sample_id"]))
        if key in cand_map:
            raise ValueError(f"Duplicate candidate record for {key}")
        cand_map[key] = d

    if set(base_map.keys()) != set(cand_map.keys()):
        missing_cand = sorted(set(base_map) - set(cand_map))
        missing_base = sorted(set(cand_map) - set(base_map))
        raise ValueError(
            f"Paired arm sample mismatch (G12): missing_in_candidate={missing_cand[:5]}, "
            f"missing_in_baseline={missing_base[:5]}"
        )

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key in sorted(base_map.keys()):
        b = base_map[key]
        c = cand_map[key]
        if b.get("prompt_sha256") != c.get("prompt_sha256"):
            raise ValueError(
                f"Prompt token hash mismatch (G12) for {key}: "
                f"baseline={b.get('prompt_sha256')} != candidate={c.get('prompt_sha256')}"
            )
        if b.get("template_sha256", "") != c.get("template_sha256", ""):
            raise ValueError(f"Chat template hash mismatch (G13) for {key}")
        if b.get("sampling", {}) != c.get("sampling", {}):
            raise ValueError(f"Sampling config mismatch (G12) for {key}")
        if b.get("w_dtype", "") != c.get("w_dtype", ""):
            raise ValueError(
                f"Weight dtype mismatch (G21) for {key}: {b.get('w_dtype')} vs {c.get('w_dtype')}"
            )
        pairs.append((b, c))
    return pairs


def derived_seed(*parts: Any) -> int:
    """Domain-separated deterministic 64-bit seed from arbitrary parts."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def make_rng(*parts: Any) -> random.Random:
    return random.Random(derived_seed(*parts))


__all__ = [
    "ResultRecord",
    "TokenizerAdapter",
    "WhitespaceFallbackTokenizer",
    "bootstrap_ci",
    "derived_seed",
    "get_git_sha",
    "make_rng",
    "mcnemar_exact_test",
    "paired_bootstrap_delta",
    "read_jsonl",
    "sha256_text",
    "sha256_token_ids",
    "validate_paired_records",
    "write_jsonl",
]
