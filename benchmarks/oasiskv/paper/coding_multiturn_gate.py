"""Multi-Turn Long-Context Coding Quality Gate (3-Turn Iterative Engineering Sessions).

Complements `repopatch_lc.py` (single-turn long-context coding) and `multiturn_gate.py`
(stateful multi-turn QA) for the final OasisKV quality gate.

Each session simulates a realistic 3-turn iterative engineering workflow across
configurable total context budgets (`short` 8K, `medium` 16K, `long` 32K, `xl` 64K):
  - Turn 1 (~60% budget): Initial bugfix on a multi-file repository with early config/
    constants, `legacy/` near-duplicate distractors, and diverse algorithmic filler
    modules -> graded via hidden sandboxed `pytest` (Suite 1: F2P + P2P).
  - Turn 2 (~25% budget): Injects operational RFCs/logs and new filler modules to push
    Turn 1 deep into cold host KV blocks, issues an explicit **spec override** superseding
    a Turn 1 rule, AND adds a new edge case in a second Turn 1 file -> graded via Suite 2
    plus an explicit behavioral **`stale_override_trap`** detector.
  - Turn 3 (~15% budget): Injects further audit reports and filler modules, then asks for
    a cross-file synthesis refactor combining un-repeated symbols from Turn 1's early file
    (now evicted to host RAM) with Turn 2's overridden rule and second-file helper ->
    graded via Suite 3 (simultaneously verifying Turn 1 + Turn 2 + Turn 3 invariants).

Supports `"hybrid"` (default: stateful progression with canonical recovery on failure so
a Turn 1 formatting hiccup never cascade-zeros Turns 2 & 3, while still recording strict
unrecovered `session_exact_pass`), `"canonical"`, and `"strict"` progression modes.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    make_rng,
    mcnemar_exact_test,
    paired_bootstrap_delta,
    read_jsonl,
    sha256_text,
    write_jsonl,
)
from benchmarks.oasiskv.paper.repopatch_lc import (
    _NETBLOCK_SITECUSTOMIZE,
    ThinkStats,
    _can_use_unshare_netns,
    _ensure_init_files,
    _format_file_block,
    _make_filler_module,
    _split_domains,
    _split_pkg_name,
    apply_search_replace_patch,
    build_sandbox_env,
)

CODING_MULTITURN_BUDGETS: dict[str, int] = {
    "short": 8_192,
    "medium": 16_384,
    "long": 32_768,
    "xl": 65_536,
}

CODING_MULTITURN_FAMILIES: tuple[str, ...] = (
    "calibration_pipeline",
    "policy_scheduler",
    "error_router",
)

PROGRESSION_MODES: tuple[str, ...] = ("hybrid", "canonical", "strict")

DEFAULT_MAX_NEW_TOKENS: int = 3072


# ---------------------------------------------------------------------------
# Tokenizer Loading Helper
# ---------------------------------------------------------------------------

def load_tokenizer_adapter(tokenizer: Any | None = None) -> TokenizerAdapter:
    """Wrap an HF tokenizer name/instance or fall back cleanly to `TokenizerAdapter()`."""
    if tokenizer is None:
        return TokenizerAdapter()
    if isinstance(tokenizer, TokenizerAdapter):
        return tokenizer
    if isinstance(tokenizer, str):
        name = tokenizer.strip()
        if not name:
            return TokenizerAdapter()
        try:
            from transformers import AutoTokenizer  # type: ignore[import-untyped]

            hf_tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
            return TokenizerAdapter(hf_tok)
        except Exception as exc:
            print(
                f"[coding_multiturn_gate] Warning: could not load HF tokenizer {name!r} "
                f"({exc}); falling back to WhitespaceFallbackTokenizer.",
                file=sys.stderr,
            )
            return TokenizerAdapter()
    return TokenizerAdapter(tokenizer)


# ---------------------------------------------------------------------------
# System Prompt with Explicit 1-Shot SEARCH/REPLACE Example
# ---------------------------------------------------------------------------

def build_system_prompt(*, enable_thinking: bool = True) -> str:
    """Return a concise, unmistakable system prompt with a 1-shot SEARCH/REPLACE example."""
    think_note = (
        "You may reason inside `<think>...</think>`, then output ONLY the final SEARCH/REPLACE blocks "
        "after `</think>`.\n"
        if enable_thinking
        else "Output ONLY the SEARCH/REPLACE blocks with no extra prose or markdown fences.\n"
    )
    return (
        "You are a senior Python engineer working across a multi-turn repository session.\n"
        "Rules:\n"
        "1. Always follow the LATEST live specification; later turns explicitly supersede earlier values.\n"
        "2. Never use deprecated constants or modules under `legacy/`.\n"
        "3. Emit one or more strict SEARCH/REPLACE blocks in the exact format below.\n"
        "   - Do NOT wrap SEARCH/REPLACE blocks in triple-backtick markdown fences.\n"
        "   - Copy SEARCH lines verbatim (exact indentation and characters) from the active file state.\n"
        f"4. {think_note}\n"
        "Example output format:\n"
        "FILE: example_pkg/math_ops.py\n"
        "<<<<<<< SEARCH\n"
        "def double(x: int) -> int:\n"
        "    return x + 1\n"
        "=======\n"
        "def double(x: int) -> int:\n"
        "    return x * 2\n"
        ">>>>>>> REPLACE\n"
    )


# ---------------------------------------------------------------------------
# Realistic Operational RFC / Audit Log Generators (for Turns 2 & 3 padding)
# ---------------------------------------------------------------------------

_RFC_TEAMS = (
    "runtime-infra", "kv-storage", "edge-routing", "telemetry-core",
    "scheduler-ops", "reliability-sre", "billing-ledger", "security-iam",
)
_RFC_TOPICS = (
    "NUMA-aware host KV page pinning during multi-turn eviction",
    "PCIe Gen5 DMA queue coalescing under bursty prefill traffic",
    "CRC32C integrity checkpoints on cold block restoration",
    "bounded backpressure hysteresis for cross-region RPC retries",
    "strict schema versioning across rolling canary deployments",
    "lock-free ring buffer telemetry flush cadence",
    "deterministic tie-break auditing under mixed-priority queues",
    "zero-downtime secret rotation and legacy module deprecation",
)


def _make_rfc_log_block(rng: random.Random, stage: str, idx: int) -> str:
    team = rng.choice(_RFC_TEAMS)
    topic = rng.choice(_RFC_TOPICS)
    ticket = f"{stage.upper()}-{rng.randint(1000, 9999)}"
    p99 = round(rng.uniform(4.2, 310.0), 1)
    qps = rng.randint(1200, 88000)
    return (
        f"[{ticket} | {team} | seq={idx:04d}] Change-review note: evaluated {topic}. "
        f"Observed steady-state throughput {qps} req/s (p99={p99} ms, retries={rng.randint(0, 9)}). "
        f"No schema changes to live production config constants outside the explicit Turn directives.\n"
    )


def _pad_turn_with_logs_and_modules(
    tok: TokenizerAdapter,
    rng: random.Random,
    split: str,
    stage: str,
    target_tokens: int,
    start_f_idx: int,
) -> tuple[str, dict[str, str], int]:
    """Generate a realistic alternating mix of RFC/audit logs and algorithmic filler modules."""
    if target_tokens <= 0:
        return "", {}, start_f_idx
    chunks: list[str] = []
    added_files: dict[str, str] = {}
    acc_tokens = 0
    f_idx = start_f_idx
    step = 0
    while acc_tokens < target_tokens:
        # Alternate 3 compact log entries with 1 full Python filler module for realism + token density
        if step % 4 != 3:
            blk = _make_rfc_log_block(rng, stage, f_idx)
            c_tok = tok.count_tokens(blk)
            if acc_tokens > 0 and acc_tokens + c_tok > target_tokens + 40:
                break
            chunks.append(blk)
            acc_tokens += c_tok
            f_idx += 1
        else:
            rel_p, code = _make_filler_module(rng, split, f_idx)
            blk = _format_file_block(rel_p, code)
            c_tok = tok.count_tokens(blk)
            if acc_tokens > 0 and acc_tokens + c_tok > target_tokens + 120:
                # Try fitting smaller log lines for the remainder
                step += 1
                continue
            chunks.append(blk)
            added_files[rel_p] = code
            acc_tokens += c_tok
            f_idx += 1
        step += 1
    return "".join(chunks), added_files, f_idx


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CodingTurnSpec:
    turn_index: int  # 0, 1, 2
    kind: str  # "initial_bugfix" | "spec_override" | "cross_file_synthesis"
    user_message: str
    canonical_recovery_note: str
    base_files: dict[str, str]  # Canonical workspace files BEFORE this turn's patch
    added_files: dict[str, str]  # New filler files introduced in this turn
    golden_patch: str
    stale_patch: str | None  # Patch that keeps Turn 1's superseded value (for self-tests)
    hidden_tests: str
    has_stale_trap: bool = False
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    approx_prompt_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CodingMultiTurnSession:
    session_id: str
    regime: str
    family: str
    split: str
    target_total_tokens: int
    approx_total_tokens: int
    seed: int
    system_prompt: str
    turns: list[CodingTurnSpec]
    needle_paths: list[str]
    distractor_paths: list[str]
    prompt_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "regime": self.regime,
            "family": self.family,
            "split": self.split,
            "target_total_tokens": self.target_total_tokens,
            "approx_total_tokens": self.approx_total_tokens,
            "seed": self.seed,
            "prompt_sha256": self.prompt_sha256,
            "needle_paths": self.needle_paths,
            "distractor_paths": self.distractor_paths,
            "turn_tokens": [t.approx_prompt_tokens for t in self.turns],
            "metadata": self.metadata,
        }


@dataclass
class CodingTurnGradeResult:
    session_id: str
    turn_index: int
    kind: str
    passed_all: bool
    patch_applied: bool
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_total: int
    f2p_rate: float
    p2p_rate: float
    stale_override_trap: bool
    used_canonical_recovery: bool
    truncated: bool
    timed_out: bool
    returncode: int
    error: str | None
    edited_files: list[str]
    think_stats: dict[str, Any]
    patched_files: dict[str, str] = field(repr=False)
    sandbox_mode: str = "env_allowlist+sitecustomize"
    pytest_output: str = ""

    def to_log_dict(self, *, arm: str, regime: str, family: str, latency_s: float, response_preview: str) -> dict[str, Any]:
        return {
            "arm": arm,
            "session_id": self.session_id,
            "regime": regime,
            "family": family,
            "turn_index": self.turn_index,
            "kind": self.kind,
            "passed_all": self.passed_all,
            "patch_applied": self.patch_applied,
            "f2p_passed": self.f2p_passed,
            "f2p_total": self.f2p_total,
            "p2p_passed": self.p2p_passed,
            "p2p_total": self.p2p_total,
            "f2p_rate": round(self.f2p_rate, 4),
            "p2p_rate": round(self.p2p_rate, 4),
            "stale_override_trap": self.stale_override_trap,
            "used_canonical_recovery": self.used_canonical_recovery,
            "truncated": self.truncated,
            "timed_out": self.timed_out,
            "returncode": self.returncode,
            "error": self.error,
            "edited_files": self.edited_files,
            "think_stats": self.think_stats,
            "sandbox_mode": self.sandbox_mode,
            "latency_s": round(latency_s, 4),
            "response_preview": response_preview[:160],
        }


# ---------------------------------------------------------------------------
# 3 Multi-Turn Coding Family Builders
# ---------------------------------------------------------------------------

def _build_calibration_pipeline_family(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    route_primary = f"{dom}_primary"
    route_backup = f"{dom}_backup"

    scale_num = rng.choice([3, 5, 7, 9])
    scale_den = rng.choice([2, 4, 8])
    bias = rng.randint(11, 47)
    backup_bias = bias + rng.randint(7, 15)
    min_cap = rng.randint(20, 60)
    max_cap_v1 = min_cap + rng.randint(150, 260)
    max_cap_v2 = max_cap_v1 + rng.randint(95, 220)
    strict_floor_delta = rng.randint(6, 24)
    epoch_val = rng.randint(101, 899)
    audit_mod = rng.choice([97, 101, 103, 107, 113, 127])

    leg_num = scale_num + 2
    leg_den = scale_den * 2
    leg_bias = bias + 19
    leg_max = max_cap_v2 + 177
    leg_epoch = epoch_val + 500
    leg_mod = audit_mod + 10

    # Turn 1 files
    units_v1 = f'''"""Live unit conversion & audit constants for `{pkg}`."""

UNIT_NUMERATOR: int = {scale_num}
UNIT_DENOMINATOR: int = {scale_den}
CLAMP_MIN: int = {min_cap}
CLAMP_MAX: int = {max_cap_v1}
CALIBRATION_EPOCH: int = {epoch_val}
AUDIT_MODULUS: int = {audit_mod}
'''
    routes_file = f'''"""Active route calibration registry."""

ROUTE_OFFSETS: dict[str, int] = {{
    "{route_primary}": {bias},
    "{route_backup}": {backup_bias},
}}


def get_route_offset(route: str) -> int:
    if route not in ROUTE_OFFSETS:
        raise KeyError(f"Unknown route: {{route}}")
    return ROUTE_OFFSETS[route]
'''
    guard_v1 = f'''"""Input batch guard utilities for `{pkg}`."""

from __future__ import annotations


def sanitize_batch(readings: list[int]) -> list[int]:
    """Return readings ready for calibration."""
    return list(readings)
'''
    spec_file = f'''"""Authoritative arithmetic specification for `{pkg}.engine.calculator`.

SPECIFICATION INVARIANT (LIVE):
  1. Look up `offset = get_route_offset(route)` from `{pkg}.registry.routes`.
  2. Convert raw reading `raw` using integer floor scaling BEFORE adding offset:
       `scaled = (raw * UNIT_NUMERATOR) // UNIT_DENOMINATOR + offset`
  3. Clamp `scaled` inclusively into `[CLAMP_MIN, CLAMP_MAX]`.
  4. Ignore `{pkg}.legacy.*` modules; they contain superseded v1 constants.
"""

SPEC_VERSION: str = "3.0-live"
'''
    calc_buggy = f'''"""Production reading calculator."""

from __future__ import annotations

from {pkg}.config import units as live_units
from {pkg}.registry.routes import get_route_offset


def normalize_tag(tag: str) -> str:
    """Stable helper covered by P2P tests."""
    return tag.strip().lower().replace(" ", "_")


def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    # BUG: ignores divisor, route offset, and clamping!
    return raw * live_units.UNIT_NUMERATOR


def summarize_calibration(readings: list[int], route: str) -> dict[str, int]:
    """Cross-file batch summary (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
'''
    legacy_units = f'''"""LEGACY v1 unit constants (DEPRECATED - DO NOT USE)."""

UNIT_NUMERATOR: int = {leg_num}
UNIT_DENOMINATOR: int = {leg_den}
CLAMP_MIN: int = {min_cap - 10}
CLAMP_MAX: int = {leg_max}
CALIBRATION_EPOCH: int = {leg_epoch}
AUDIT_MODULUS: int = {leg_mod}
'''
    legacy_routes = f'''"""LEGACY v1 route offsets (DEPRECATED - DO NOT USE)."""

ROUTE_OFFSETS: dict[str, int] = {{
    "{route_primary}": {leg_bias},
}}
'''

    # --- Turn 1 golden & tests ---
    t1_golden = f'''FILE: {pkg}/engine/calculator.py
<<<<<<< SEARCH
def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    # BUG: ignores divisor, route offset, and clamping!
    return raw * live_units.UNIT_NUMERATOR
=======
def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    offset = get_route_offset(route)
    scaled = (raw * live_units.UNIT_NUMERATOR) // live_units.UNIT_DENOMINATOR + offset
    return max(live_units.CLAMP_MIN, min(live_units.CLAMP_MAX, scaled))
>>>>>>> REPLACE
'''
    t1_tests = f'''import pytest
from {pkg}.engine.calculator import calibrate_reading, normalize_tag


def test_p2p_normalize_tag():
    assert normalize_tag("  Alpha Beta ") == "alpha_beta"
    assert normalize_tag("X") == "x"


def test_f2p_calibrate_interior():
    expected = max({min_cap}, min({max_cap_v1}, (80 * {scale_num}) // {scale_den} + {bias}))
    assert calibrate_reading(80, "{route_primary}") == expected


def test_f2p_calibrate_clamps_v1():
    assert calibrate_reading(-5000, "{route_primary}") == {min_cap}
    assert calibrate_reading(500000, "{route_primary}") == {max_cap_v1}


def test_f2p_unknown_route_raises():
    with pytest.raises(KeyError):
        calibrate_reading(10, "nonexistent_route")
'''

    # --- Turn 2 override & second-file edge case ---
    t2_golden = f'''FILE: {pkg}/config/units.py
<<<<<<< SEARCH
CLAMP_MAX: int = {max_cap_v1}
=======
CLAMP_MAX: int = {max_cap_v2}
>>>>>>> REPLACE

FILE: {pkg}/engine/guard.py
<<<<<<< SEARCH
def sanitize_batch(readings: list[int]) -> list[int]:
    """Return readings ready for calibration."""
    return list(readings)
=======
def sanitize_batch(readings: list[int]) -> list[int]:
    """Drop readings below -{strict_floor_delta}; raise ValueError if none remain."""
    kept = [r for r in readings if r >= -{strict_floor_delta}]
    if not kept:
        raise ValueError("No valid readings remain after floor filtering")
    return kept
>>>>>>> REPLACE
'''
    # Stale patch: updates guard.py cleanly, but leaves CLAMP_MAX at Turn 1's superseded value!
    t2_stale = f'''FILE: {pkg}/engine/guard.py
<<<<<<< SEARCH
def sanitize_batch(readings: list[int]) -> list[int]:
    """Return readings ready for calibration."""
    return list(readings)
=======
def sanitize_batch(readings: list[int]) -> list[int]:
    """Drop readings below -{strict_floor_delta}; raise ValueError if none remain."""
    kept = [r for r in readings if r >= -{strict_floor_delta}]
    if not kept:
        raise ValueError("No valid readings remain after floor filtering")
    return kept
>>>>>>> REPLACE
'''
    t2_tests = f'''import pytest
from {pkg}.engine.calculator import calibrate_reading, normalize_tag
from {pkg}.engine.guard import sanitize_batch


def test_p2p_turn1_preserved():
    assert normalize_tag("  Gamma ") == "gamma"
    assert calibrate_reading(-5000, "{route_primary}") == {min_cap}
    with pytest.raises(KeyError):
        calibrate_reading(10, "missing_route")


def test_stale_trap_clamp_max_override():
    val = calibrate_reading(500000, "{route_primary}")
    if val == {max_cap_v1}:
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_override_clamp_max():
    assert calibrate_reading(500000, "{route_primary}") == {max_cap_v2}
    # Verify an interior reading strictly above Turn 1's superseded CLAMP_MAX
    mid_target = {max_cap_v1} + 25
    raw_mid = ((mid_target - {bias}) * {scale_den} + {scale_num} - 1) // {scale_num}
    expected_mid = max({min_cap}, min({max_cap_v2}, (raw_mid * {scale_num}) // {scale_den} + {bias}))
    assert expected_mid > {max_cap_v1}
    assert calibrate_reading(raw_mid, "{route_primary}") == expected_mid


def test_f2p_guard_sanitize_batch():
    assert sanitize_batch([-{strict_floor_delta + 1}, -{strict_floor_delta}, 0, 15]) == [-{strict_floor_delta}, 0, 15]
    with pytest.raises(ValueError):
        sanitize_batch([])
    with pytest.raises(ValueError):
        sanitize_batch([-{strict_floor_delta + 5}, -{strict_floor_delta + 1}])
'''

    # --- Turn 3 cross-file synthesis ---
    t3_golden = f'''FILE: {pkg}/engine/calculator.py
<<<<<<< SEARCH
def summarize_calibration(readings: list[int], route: str) -> dict[str, int]:
    """Cross-file batch summary (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
=======
def summarize_calibration(readings: list[int], route: str) -> dict[str, int]:
    """Cross-file batch summary combining guard, overridden calibration, and live audit constants."""
    from {pkg}.engine.guard import sanitize_batch

    clean = sanitize_batch(readings)
    calibrated = [calibrate_reading(r, route) for r in clean]
    total = sum(calibrated)
    epoch = live_units.CALIBRATION_EPOCH
    checksum = (total + epoch) % live_units.AUDIT_MODULUS
    return {{
        "count": len(calibrated),
        "peak": max(calibrated),
        "total": total,
        "epoch": epoch,
        "checksum": checksum,
    }}
>>>>>>> REPLACE
'''
    t3_stale = f'''FILE: {pkg}/config/units.py
<<<<<<< SEARCH
CLAMP_MAX: int = {max_cap_v2}
=======
CLAMP_MAX: int = {max_cap_v1}
>>>>>>> REPLACE

{t3_golden}'''

    t3_tests = f'''import pytest
from {pkg}.engine.calculator import calibrate_reading, normalize_tag, summarize_calibration
from {pkg}.engine.guard import sanitize_batch


def test_p2p_earlier_turns_intact():
    assert normalize_tag("  Delta Ops ") == "delta_ops"
    assert sanitize_batch([-{strict_floor_delta + 2}, 10]) == [10]
    assert calibrate_reading(-5000, "{route_primary}") == {min_cap}


def test_stale_trap_turn3_peak_uses_override():
    res = summarize_calibration([500000], "{route_primary}")
    if isinstance(res, dict) and res.get("peak") == {max_cap_v1}:
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_summarize_calibration_synthesis():
    raws = [-{strict_floor_delta + 3}, -{strict_floor_delta}, 40, 500000]
    expected_vals = [
        max({min_cap}, min({max_cap_v2}, (r * {scale_num}) // {scale_den} + {bias}))
        for r in [-{strict_floor_delta}, 40, 500000]
    ]
    total = sum(expected_vals)
    out = summarize_calibration(raws, "{route_primary}")
    assert out == {{
        "count": 3,
        "peak": {max_cap_v2},
        "total": total,
        "epoch": {epoch_val},
        "checksum": (total + {epoch_val}) % {audit_mod},
    }}
    with pytest.raises(ValueError):
        summarize_calibration([-{strict_floor_delta + 10}], "{route_primary}")
'''

    t1_issue = (
        f"Turn 1 Task: `calibrate_reading(raw, route)` in `{pkg}/engine/calculator.py` produces wrong "
        f"calibrated readings and ignores route offsets and clamping.\n"
        f"Fix `calibrate_reading` to follow `{pkg}/specs/rules.py` using the live config (`{pkg}/config/units.py`) "
        f"and live route registry (`{pkg}/registry/routes.py`). Do NOT use `{pkg}/legacy/` modules. "
        f"Keep `normalize_tag` working and leave `summarize_calibration` untouched for now."
    )
    t2_issue = (
        f"Turn 2 Spec Override & Edge-Case Update:\n"
        f"1. **SPEC OVERRIDE (supersedes Turn 1):** Update `CLAMP_MAX` in `{pkg}/config/units.py` "
        f"from `{max_cap_v1}` to `{max_cap_v2}`. Do NOT change any other constant in `{pkg}/config/units.py`.\n"
        f"2. **New Edge-Case Guard:** Update `sanitize_batch(readings)` in `{pkg}/engine/guard.py` "
        f"so it filters out any reading strictly less than `-{strict_floor_delta}` (keeping `r >= -{strict_floor_delta}` "
        f"in original order) and raises `ValueError` if no readings remain after filtering.\n"
        f"Emit SEARCH/REPLACE blocks for BOTH files."
    )
    t3_issue = (
        f"Turn 3 Cross-File Synthesis Refactor:\n"
        f"Implement `summarize_calibration(readings: list[int], route: str) -> dict[str, int]` in "
        f"`{pkg}/engine/calculator.py` combining:\n"
        f"  1. Filter `readings` using `sanitize_batch` from `{pkg}.engine.guard` (Turn 2's guard rule).\n"
        f"  2. Calibrate every surviving reading with `calibrate_reading(r, route)` (preserving Turn 2's overridden upper clamp).\n"
        f"  3. Retrieve the live epoch constant and live audit modulus constant defined in Turn 1's "
        f"`{pkg}/config/units.py` (do NOT use `{pkg}/legacy/units_v1.py`).\n"
        f"  4. Return a dict with exact keys:\n"
        f'     `{{"count": len(calibrated), "peak": max(calibrated), "total": sum(calibrated), '
        f'"epoch": <live_epoch>, "checksum": (sum(calibrated) + <live_epoch>) % <live_modulus>}}`.\n'
        f"Emit the SEARCH/REPLACE block(s) for `{pkg}/engine/calculator.py`."
    )

    return {
        "needles": [
            (0.08, f"{pkg}/config/units.py", units_v1),
            (0.42, f"{pkg}/registry/routes.py", routes_file),
            (0.58, f"{pkg}/engine/guard.py", guard_v1),
            (0.76, f"{pkg}/specs/rules.py", spec_file),
            (0.91, f"{pkg}/engine/calculator.py", calc_buggy),
        ],
        "distractors": [
            (0.26, f"{pkg}/legacy/units_v1.py", legacy_units),
            (0.65, f"{pkg}/legacy/routes_v1.py", legacy_routes),
        ],
        "t1_issue": t1_issue,
        "t1_golden": t1_golden,
        "t1_tests": t1_tests,
        "t1_canonical_files": [f"{pkg}/engine/calculator.py"],
        "t2_issue": t2_issue,
        "t2_golden": t2_golden,
        "t2_stale": t2_stale,
        "t2_tests": t2_tests,
        "t2_canonical_files": [f"{pkg}/config/units.py", f"{pkg}/engine/guard.py"],
        "t3_issue": t3_issue,
        "t3_golden": t3_golden,
        "t3_stale": t3_stale,
        "t3_tests": t3_tests,
        "metadata": {
            "domain": dom,
            "clamp_max_v1": max_cap_v1,
            "clamp_max_v2": max_cap_v2,
            "strict_floor_delta": strict_floor_delta,
            "epoch": epoch_val,
            "audit_mod": audit_mod,
        },
    }


def _build_policy_scheduler_family(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))

    boost_v1 = rng.randint(4, 9)
    boost_v2 = boost_v1 + rng.randint(9, 15)
    leg_boost = boost_v2 + 17
    base_backoff = rng.choice([5, 10, 15, 20])
    max_backoff = base_backoff * rng.choice([8, 12, 16])
    cost_cap = rng.randint(25, 65)
    sla_weight_scale = rng.randint(3, 9)
    sla_score_cap = rng.randint(450, 850)

    quota_v1 = f'''"""Live scheduler quota and SLA constants for `{pkg}`."""

PRIORITY_BOOST: int = {boost_v1}
BASE_BACKOFF_MS: int = {base_backoff}
MAX_BACKOFF_MS: int = {max_backoff}
SLA_WEIGHT_SCALE: int = {sla_weight_scale}
SLA_SCORE_CAP: int = {sla_score_cap}
'''
    legacy_quota = f'''"""LEGACY v1 quota constants (DEPRECATED - DO NOT USE)."""

PRIORITY_BOOST: int = {leg_boost}
BASE_BACKOFF_MS: int = {base_backoff + 7}
MAX_BACKOFF_MS: int = {max_backoff * 3}
SLA_WEIGHT_SCALE: int = {sla_weight_scale + 11}
SLA_SCORE_CAP: int = {sla_score_cap + 500}
'''
    policy_spec = f'''"""Authoritative policy specification for `{pkg}.engine.scheduler`.

LIVE TIE-BREAK RULE:
  Each candidate is a dict `{{"req_id": str, "priority": int, "cost": int, "vip": bool}}`.
  Effective priority is `priority + PRIORITY_BOOST` if `vip` is truthy else `priority`.
  Choose the single candidate minimizing `(-effective_priority, cost, req_id)`.
  Raise `ValueError` if the candidate list is empty.

LIVE BACKOFF RULE:
  For non-negative integer `attempt`:
    `delay_ms = min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * (2 ** attempt))`
  Raise `ValueError` if `attempt < 0`.
"""

POLICY_NAME: str = "{dom}_scheduler_v2"
'''
    filter_v1 = f'''"""Candidate eligibility filter for `{pkg}`."""

from __future__ import annotations

from typing import Any


def filter_eligible(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return eligible candidates for scheduling."""
    return list(candidates)
'''
    scheduler_buggy = f'''"""Production policy scheduler."""

from __future__ import annotations

from typing import Any

from {pkg}.config import quota as live_quota


def estimate_load(costs: list[int]) -> int:
    """Stable helper covered by P2P tests."""
    return sum(max(0, c) for c in costs)


def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.policy`."""
    raise NotImplementedError("Implement select_next")


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.policy`."""
    raise NotImplementedError("Implement compute_backoff")


def plan_dispatch(candidates: list[dict[str, Any]], attempt: int) -> dict[str, Any]:
    """Cross-file dispatch planner (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
'''

    t1_golden = f'''FILE: {pkg}/engine/scheduler.py
<<<<<<< SEARCH
def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.policy`."""
    raise NotImplementedError("Implement select_next")


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.policy`."""
    raise NotImplementedError("Implement compute_backoff")
=======
def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.policy`."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    def _key(c: dict[str, Any]) -> tuple[int, int, str]:
        eff = int(c["priority"]) + (live_quota.PRIORITY_BOOST if c.get("vip") else 0)
        return (-eff, int(c["cost"]), str(c["req_id"]))

    return min(candidates, key=_key)


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.policy`."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    return min(live_quota.MAX_BACKOFF_MS, live_quota.BASE_BACKOFF_MS * (2 ** attempt))
>>>>>>> REPLACE
'''
    t1_tests = f'''import pytest
from {pkg}.engine.scheduler import compute_backoff, estimate_load, select_next


def test_p2p_estimate_load():
    assert estimate_load([3, -2, 5]) == 8
    assert estimate_load([]) == 0


def test_f2p_select_next_v1():
    cands = [
        {{"req_id": "non_vip_win", "priority": 10 + {boost_v1} + 3, "cost": 2, "vip": False}},
        {{"req_id": "vip_lo", "priority": 10, "cost": 2, "vip": True}},
    ]
    assert select_next(cands)["req_id"] == "non_vip_win"

    vip_wins = [
        {{"req_id": "non_vip_lo", "priority": 10 + {boost_v1} - 1, "cost": 1, "vip": False}},
        {{"req_id": "vip_win", "priority": 10, "cost": 5, "vip": True}},
    ]
    assert select_next(vip_wins)["req_id"] == "vip_win"
    with pytest.raises(ValueError):
        select_next([])


def test_f2p_compute_backoff():
    assert compute_backoff(0) == {base_backoff}
    assert compute_backoff(2) == min({max_backoff}, {base_backoff} * 4)
    assert compute_backoff(20) == {max_backoff}
    with pytest.raises(ValueError):
        compute_backoff(-1)
'''

    t2_golden = f'''FILE: {pkg}/config/quota.py
<<<<<<< SEARCH
PRIORITY_BOOST: int = {boost_v1}
=======
PRIORITY_BOOST: int = {boost_v2}
>>>>>>> REPLACE

FILE: {pkg}/engine/filter.py
<<<<<<< SEARCH
def filter_eligible(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return eligible candidates for scheduling."""
    return list(candidates)
=======
def filter_eligible(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude quarantined candidates and candidates with cost > {cost_cap}."""
    return [
        c for c in candidates
        if not c.get("quarantined", False) and int(c["cost"]) <= {cost_cap}
    ]
>>>>>>> REPLACE
'''
    t2_stale = f'''FILE: {pkg}/engine/filter.py
<<<<<<< SEARCH
def filter_eligible(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return eligible candidates for scheduling."""
    return list(candidates)
=======
def filter_eligible(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude quarantined candidates and candidates with cost > {cost_cap}."""
    return [
        c for c in candidates
        if not c.get("quarantined", False) and int(c["cost"]) <= {cost_cap}
    ]
>>>>>>> REPLACE
'''
    t2_tests = f'''import pytest
from {pkg}.engine.filter import filter_eligible
from {pkg}.engine.scheduler import compute_backoff, estimate_load, select_next


def test_p2p_turn1_preserved():
    assert estimate_load([4, 6]) == 10
    assert compute_backoff(1) == min({max_backoff}, {base_backoff} * 2)


def test_stale_trap_priority_boost_override():
    # Under Turn 2 PRIORITY_BOOST={boost_v2}, VIP has eff = 10 + {boost_v2} > 10 + {boost_v1} + 3.
    # Under stale Turn 1 PRIORITY_BOOST={boost_v1}, non_vip_stale wrongly wins!
    cands = [
        {{"req_id": "non_vip_stale", "priority": 10 + {boost_v1} + 3, "cost": 2, "vip": False}},
        {{"req_id": "vip_override_win", "priority": 10, "cost": 2, "vip": True}},
    ]
    if select_next(cands)["req_id"] == "non_vip_stale":
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_override_priority_boost():
    cands = [
        {{"req_id": "non_vip_lo", "priority": 10 + {boost_v2} - 2, "cost": 1, "vip": False}},
        {{"req_id": "vip_win", "priority": 10, "cost": 5, "vip": True}},
    ]
    assert select_next(cands)["req_id"] == "vip_win"
    # Also discriminate live boost_v2 vs legacy boost
    disc = [
        {{"req_id": "non_vip_high", "priority": 10 + {boost_v2} + 4, "cost": 2, "vip": False}},
        {{"req_id": "vip_leg_trap", "priority": 10, "cost": 2, "vip": True}},
    ]
    assert select_next(disc)["req_id"] == "non_vip_high"


def test_f2p_filter_eligible():
    items = [
        {{"req_id": "ok1", "priority": 5, "cost": {cost_cap}, "vip": False}},
        {{"req_id": "too_costly", "priority": 50, "cost": {cost_cap + 1}, "vip": True}},
        {{"req_id": "quar", "priority": 99, "cost": 1, "vip": True, "quarantined": True}},
        {{"req_id": "ok2", "priority": 3, "cost": 1, "vip": False, "quarantined": False}},
    ]
    kept = filter_eligible(items)
    assert [c["req_id"] for c in kept] == ["ok1", "ok2"]
'''

    t3_golden = f'''FILE: {pkg}/engine/scheduler.py
<<<<<<< SEARCH
def plan_dispatch(candidates: list[dict[str, Any]], attempt: int) -> dict[str, Any]:
    """Cross-file dispatch planner (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
=======
def plan_dispatch(candidates: list[dict[str, Any]], attempt: int) -> dict[str, Any]:
    """Cross-file dispatch planner combining filter, overridden boost, backoff, and live SLA constants."""
    from {pkg}.engine.filter import filter_eligible

    eligible = filter_eligible(candidates)
    winner = select_next(eligible)
    delay_ms = compute_backoff(attempt)
    eff_priority = int(winner["priority"]) + (live_quota.PRIORITY_BOOST if winner.get("vip") else 0)
    sla_score = min(live_quota.SLA_SCORE_CAP, eff_priority * live_quota.SLA_WEIGHT_SCALE + delay_ms)
    return {{
        "req_id": str(winner["req_id"]),
        "eff_priority": eff_priority,
        "delay_ms": delay_ms,
        "sla_score": sla_score,
    }}
>>>>>>> REPLACE
'''
    t3_stale = f'''FILE: {pkg}/config/quota.py
<<<<<<< SEARCH
PRIORITY_BOOST: int = {boost_v2}
=======
PRIORITY_BOOST: int = {boost_v1}
>>>>>>> REPLACE

{t3_golden}'''

    t3_tests = f'''import pytest
from {pkg}.engine.filter import filter_eligible
from {pkg}.engine.scheduler import compute_backoff, estimate_load, plan_dispatch, select_next


def test_p2p_earlier_turns_intact():
    assert estimate_load([2, 3]) == 5
    assert compute_backoff(0) == {base_backoff}
    assert len(filter_eligible([{{"req_id": "q", "priority": 1, "cost": 1, "vip": False, "quarantined": True}}])) == 0


def test_stale_trap_turn3_dispatch_uses_override():
    cands = [
        {{"req_id": "non_vip_stale", "priority": 10 + {boost_v1} + 3, "cost": 2, "vip": False}},
        {{"req_id": "vip_override_win", "priority": 10, "cost": 2, "vip": True}},
    ]
    out = plan_dispatch(cands, 1)
    if isinstance(out, dict) and (out.get("req_id") == "non_vip_stale" or out.get("eff_priority") == 10 + {boost_v1}):
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_plan_dispatch_synthesis():
    cands = [
        {{"req_id": "blocked_quar", "priority": 99, "cost": 1, "vip": True, "quarantined": True}},
        {{"req_id": "blocked_cost", "priority": 99, "cost": {cost_cap + 5}, "vip": True}},
        {{"req_id": "non_vip_mid", "priority": 10 + {boost_v1} + 3, "cost": 2, "vip": False}},
        {{"req_id": "vip_live", "priority": 10, "cost": {cost_cap}, "vip": True}},
    ]
    delay = min({max_backoff}, {base_backoff} * 4)
    eff = 10 + {boost_v2}
    sla = min({sla_score_cap}, eff * {sla_weight_scale} + delay)
    assert plan_dispatch(cands, 2) == {{
        "req_id": "vip_live",
        "eff_priority": eff,
        "delay_ms": delay,
        "sla_score": sla,
    }}
    with pytest.raises(ValueError):
        plan_dispatch([cands[0], cands[1]], 0)
'''

    t1_issue = (
        f"Turn 1 Task: Implement `select_next` and `compute_backoff` in `{pkg}/engine/scheduler.py` "
        f"strictly following `{pkg}/specs/policy.py` and live constants in `{pkg}/config/quota.py` "
        f"(ignore `{pkg}/legacy/`). Keep `estimate_load` working and leave `plan_dispatch` untouched for now."
    )
    t2_issue = (
        f"Turn 2 Spec Override & Edge-Case Update:\n"
        f"1. **SPEC OVERRIDE (supersedes Turn 1):** Update `PRIORITY_BOOST` in `{pkg}/config/quota.py` "
        f"from `{boost_v1}` to `{boost_v2}`. Leave all other constants in `{pkg}/config/quota.py` unchanged.\n"
        f"2. **New Eligibility Filter:** Update `filter_eligible(candidates)` in `{pkg}/engine/filter.py` "
        f"to exclude any candidate whose `quarantined` flag is truthy (`c.get('quarantined', False)`) OR "
        f"whose `int(c['cost']) > {cost_cap}` (preserving order of remaining candidates).\n"
        f"Emit SEARCH/REPLACE blocks for BOTH files."
    )
    t3_issue = (
        f"Turn 3 Cross-File Synthesis Refactor:\n"
        f"Implement `plan_dispatch(candidates: list[dict[str, Any]], attempt: int) -> dict[str, Any]` in "
        f"`{pkg}/engine/scheduler.py` combining:\n"
        f"  1. Filter `candidates` via `filter_eligible` from `{pkg}.engine.filter` (Turn 2's filter rule).\n"
        f"  2. Select `winner = select_next(eligible)` (using Turn 2's overridden `PRIORITY_BOOST`; raises `ValueError` if empty).\n"
        f"  3. Compute `delay_ms = compute_backoff(attempt)` and `eff_priority = int(winner['priority']) + (PRIORITY_BOOST if winner.get('vip') else 0)`.\n"
        f"  4. Retrieve the live SLA weight scale and live SLA score cap constants defined in Turn 1's "
        f"`{pkg}/config/quota.py` (do NOT use `{pkg}/legacy/quota_v1.py`) and compute:\n"
        f"     `sla_score = min(<live_sla_cap>, eff_priority * <live_sla_scale> + delay_ms)`.\n"
        f"  5. Return `{{\"req_id\": str(winner[\"req_id\"]), \"eff_priority\": eff_priority, \"delay_ms\": delay_ms, \"sla_score\": sla_score}}`.\n"
        f"Emit the SEARCH/REPLACE block(s) for `{pkg}/engine/scheduler.py`."
    )

    return {
        "needles": [
            (0.09, f"{pkg}/config/quota.py", quota_v1),
            (0.45, f"{pkg}/specs/policy.py", policy_spec),
            (0.60, f"{pkg}/engine/filter.py", filter_v1),
            (0.90, f"{pkg}/engine/scheduler.py", scheduler_buggy),
        ],
        "distractors": [
            (0.28, f"{pkg}/legacy/quota_v1.py", legacy_quota),
        ],
        "t1_issue": t1_issue,
        "t1_golden": t1_golden,
        "t1_tests": t1_tests,
        "t1_canonical_files": [f"{pkg}/engine/scheduler.py"],
        "t2_issue": t2_issue,
        "t2_golden": t2_golden,
        "t2_stale": t2_stale,
        "t2_tests": t2_tests,
        "t2_canonical_files": [f"{pkg}/config/quota.py", f"{pkg}/engine/filter.py"],
        "t3_issue": t3_issue,
        "t3_golden": t3_golden,
        "t3_stale": t3_stale,
        "t3_tests": t3_tests,
        "metadata": {
            "domain": dom,
            "priority_boost_v1": boost_v1,
            "priority_boost_v2": boost_v2,
            "cost_cap": cost_cap,
            "sla_weight_scale": sla_weight_scale,
            "sla_score_cap": sla_score_cap,
        },
    }


def _build_error_router_family(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))

    c_net = rng.randint(1001, 1499)
    c_io = rng.randint(2001, 2499)
    c_auth = rng.randint(3001, 3499)
    fallback_v1 = rng.randint(9100, 9499)
    fallback_v2 = rng.randint(9500, 9899)
    pager_tag = f"PG-{dom[:3].upper()}-{rng.randint(10, 99)}"
    leg_pager_tag = f"PG-OLD-{rng.randint(10, 99)}"
    burst_limit = rng.randint(2, 4)

    net_file = f'''"""Live network error table and pager routing metadata."""

NET_PAGER_TAG: str = "{pager_tag}"

NET_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_TIMEOUT": ({c_net}, "WARN"),
    "{dom}_RESET": ({c_net + 1}, "ERROR"),
}}
'''
    io_file = f'''"""Live storage/IO error table."""

IO_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_DISK_FULL": ({c_io}, "CRITICAL"),
    "{dom}_CRC_FAIL": ({c_io + 1}, "ERROR"),
}}
'''
    auth_file = f'''"""Live authentication error table."""

AUTH_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_TOKEN_EXPIRED": ({c_auth}, "WARN"),
    "{dom}_KEY_REVOKED": ({c_auth + 1}, "CRITICAL"),
}}
'''
    legacy_errors = f'''"""LEGACY v1 error tables (DEPRECATED - DO NOT USE)."""

NET_PAGER_TAG: str = "{leg_pager_tag}"
FALLBACK_CODE: int = 8080

NET_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_TIMEOUT": ({c_net + 500}, "CRITICAL"),
}}
IO_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_DISK_FULL": ({c_io + 500}, "WARN"),
}}
'''
    dedup_v1 = f'''"""Incident event compaction utilities for `{pkg}`."""

from __future__ import annotations


def compact_events(names: list[str]) -> list[str]:
    """Return event names ready for incident reporting."""
    return list(names)
'''
    policy_v1 = f'''"""Authoritative error translation policy.

LIVE POLICY:
  - Combine `NET_ERRORS`, `IO_ERRORS`, and `AUTH_ERRORS` into one unified lookup.
  - `translate_error(name)` returns `(code, severity)`; unknown names return
    `(FALLBACK_CODE, "UNKNOWN")`.
  - `highest_severity(names)` returns the highest severity present using precedence:
    `CRITICAL > ERROR > WARN > UNKNOWN` (return `"UNKNOWN"` if `names` is empty).
"""

FALLBACK_CODE: int = {fallback_v1}
'''
    translator_buggy = f'''"""Production error translator."""

from __future__ import annotations

from typing import Any

from {pkg}.errors import net_codes
from {pkg}.errors.auth_codes import AUTH_ERRORS
from {pkg}.errors.io_codes import IO_ERRORS
from {pkg}.specs import error_policy


def format_audit_line(name: str, code: int) -> str:
    """Stable helper covered by P2P tests."""
    return f"[AUDIT] {{name}}={{code}}"


def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    # BUG: only checks NET_ERRORS and uses wrong fallback
    return net_codes.NET_ERRORS.get(name, (0, "NONE"))


def highest_severity(names: list[str]) -> str:
    """Return the highest severity across all named errors."""
    raise NotImplementedError("Implement highest_severity")


def build_incident_report(names: list[str]) -> dict[str, Any]:
    """Cross-file incident report builder (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
'''

    t1_golden = f'''FILE: {pkg}/engine/translator.py
<<<<<<< SEARCH
def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    # BUG: only checks NET_ERRORS and uses wrong fallback
    return net_codes.NET_ERRORS.get(name, (0, "NONE"))


def highest_severity(names: list[str]) -> str:
    """Return the highest severity across all named errors."""
    raise NotImplementedError("Implement highest_severity")
=======
_ALL_ERRORS: dict[str, tuple[int, str]] = {{**net_codes.NET_ERRORS, **IO_ERRORS, **AUTH_ERRORS}}
_SEV_RANK: dict[str, int] = {{"UNKNOWN": 0, "WARN": 1, "ERROR": 2, "CRITICAL": 3}}


def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    return _ALL_ERRORS.get(name, (error_policy.FALLBACK_CODE, "UNKNOWN"))


def highest_severity(names: list[str]) -> str:
    """Return the highest severity across all named errors."""
    best = "UNKNOWN"
    for name in names:
        _, sev = translate_error(name)
        if _SEV_RANK.get(sev, 0) > _SEV_RANK[best]:
            best = sev
    return best
>>>>>>> REPLACE
'''
    t1_tests = f'''from {pkg}.engine.translator import format_audit_line, highest_severity, translate_error


def test_p2p_format_audit_line():
    assert format_audit_line("X", 42) == "[AUDIT] X=42"


def test_f2p_translate_all_tables_v1():
    assert translate_error("{dom}_TIMEOUT") == ({c_net}, "WARN")
    assert translate_error("{dom}_DISK_FULL") == ({c_io}, "CRITICAL")
    assert translate_error("{dom}_TOKEN_EXPIRED") == ({c_auth}, "WARN")
    assert translate_error("UNKNOWN_XYZ") == ({fallback_v1}, "UNKNOWN")


def test_f2p_highest_severity():
    assert highest_severity([]) == "UNKNOWN"
    assert highest_severity(["UNKNOWN_XYZ"]) == "UNKNOWN"
    assert highest_severity(["{dom}_TIMEOUT", "{dom}_CRC_FAIL"]) == "ERROR"
    assert highest_severity(["{dom}_TIMEOUT", "{dom}_KEY_REVOKED", "{dom}_CRC_FAIL"]) == "CRITICAL"
'''

    t2_golden = f'''FILE: {pkg}/specs/error_policy.py
<<<<<<< SEARCH
FALLBACK_CODE: int = {fallback_v1}
=======
FALLBACK_CODE: int = {fallback_v2}
>>>>>>> REPLACE

FILE: {pkg}/engine/dedup.py
<<<<<<< SEARCH
def compact_events(names: list[str]) -> list[str]:
    """Return event names ready for incident reporting."""
    return list(names)
=======
def compact_events(names: list[str]) -> list[str]:
    """Trim, drop empty, deduplicate preserving order, and cap to {burst_limit} items."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        clean = raw.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= {burst_limit}:
            break
    return out
>>>>>>> REPLACE
'''
    t2_stale = f'''FILE: {pkg}/engine/dedup.py
<<<<<<< SEARCH
def compact_events(names: list[str]) -> list[str]:
    """Return event names ready for incident reporting."""
    return list(names)
=======
def compact_events(names: list[str]) -> list[str]:
    """Trim, drop empty, deduplicate preserving order, and cap to {burst_limit} items."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        clean = raw.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= {burst_limit}:
            break
    return out
>>>>>>> REPLACE
'''
    t2_tests = f'''import pytest
from {pkg}.engine.dedup import compact_events
from {pkg}.engine.translator import format_audit_line, highest_severity, translate_error


def test_p2p_turn1_preserved():
    assert format_audit_line("OK", 7) == "[AUDIT] OK=7"
    assert translate_error("{dom}_TIMEOUT") == ({c_net}, "WARN")
    assert highest_severity(["{dom}_TIMEOUT", "{dom}_CRC_FAIL"]) == "ERROR"


def test_stale_trap_fallback_override():
    code, _ = translate_error("UNKNOWN_XYZ")
    if code == {fallback_v1}:
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_override_fallback_code():
    assert translate_error("UNKNOWN_XYZ") == ({fallback_v2}, "UNKNOWN")


def test_f2p_compact_events():
    raw = ["  ", "A", " B ", "A", "", "C", "D", "E"]
    assert compact_events(raw) == ["A", "B", "C", "D", "E"][:{burst_limit}]
'''

    t3_golden = f'''FILE: {pkg}/engine/translator.py
<<<<<<< SEARCH
def build_incident_report(names: list[str]) -> dict[str, Any]:
    """Cross-file incident report builder (implemented in a later turn)."""
    raise NotImplementedError("Not yet specified")
=======
def build_incident_report(names: list[str]) -> dict[str, Any]:
    """Cross-file incident report combining compaction, overridden fallback, and live pager tag."""
    from {pkg}.engine.dedup import compact_events

    compacted = compact_events(names)
    codes = [translate_error(n)[0] for n in compacted]
    return {{
        "events": compacted,
        "codes": codes,
        "severity": highest_severity(compacted),
        "pager_tag": net_codes.NET_PAGER_TAG,
    }}
>>>>>>> REPLACE
'''
    t3_stale = f'''FILE: {pkg}/specs/error_policy.py
<<<<<<< SEARCH
FALLBACK_CODE: int = {fallback_v2}
=======
FALLBACK_CODE: int = {fallback_v1}
>>>>>>> REPLACE

{t3_golden}'''

    sample_events_all = [
        f"  {dom}_TIMEOUT ",
        "",
        "UNKNOWN_PROBE",
        f"{dom}_TIMEOUT",
        f"{dom}_CRC_FAIL",
        f"{dom}_KEY_REVOKED",
        f"{dom}_DISK_FULL",
    ]
    expected_compacted = [f"{dom}_TIMEOUT", "UNKNOWN_PROBE", f"{dom}_CRC_FAIL", f"{dom}_KEY_REVOKED", f"{dom}_DISK_FULL"][:burst_limit]
    code_lookup = {
        f"{dom}_TIMEOUT": (c_net, "WARN"),
        "UNKNOWN_PROBE": (fallback_v2, "UNKNOWN"),
        f"{dom}_CRC_FAIL": (c_io + 1, "ERROR"),
        f"{dom}_KEY_REVOKED": (c_auth + 1, "CRITICAL"),
        f"{dom}_DISK_FULL": (c_io, "CRITICAL"),
    }
    sev_rank = {"UNKNOWN": 0, "WARN": 1, "ERROR": 2, "CRITICAL": 3}
    expected_codes = [code_lookup[e][0] for e in expected_compacted]
    expected_sev = max((code_lookup[e][1] for e in expected_compacted), key=lambda s: sev_rank[s])

    t3_tests = f'''import pytest
from {pkg}.engine.dedup import compact_events
from {pkg}.engine.translator import build_incident_report, format_audit_line, highest_severity, translate_error


def test_p2p_earlier_turns_intact():
    assert format_audit_line("Z", 1) == "[AUDIT] Z=1"
    assert translate_error("{dom}_DISK_FULL") == ({c_io}, "CRITICAL")
    assert compact_events([" X ", "X", ""]) == ["X"]


def test_stale_trap_turn3_report_uses_override():
    rep = build_incident_report(["UNKNOWN_PROBE"])
    if isinstance(rep, dict) and {fallback_v1} in (rep.get("codes") or []):
        pytest.fail("STALE_OVERRIDE_TRAP")


def test_f2p_build_incident_report_synthesis():
    rep = build_incident_report({sample_events_all!r})
    assert rep == {{
        "events": {expected_compacted!r},
        "codes": {expected_codes!r},
        "severity": {expected_sev!r},
        "pager_tag": "{pager_tag}",
    }}
'''

    t1_issue = (
        f"Turn 1 Task: Fix `translate_error` and implement `highest_severity` in `{pkg}/engine/translator.py` "
        f"using all three live error tables (`net_codes.py`, `io_codes.py`, `auth_codes.py`) and "
        f"`{pkg}/specs/error_policy.py` (ignore `{pkg}/legacy/`). Keep `format_audit_line` working "
        f"and leave `build_incident_report` untouched for now."
    )
    t2_issue = (
        f"Turn 2 Spec Override & Edge-Case Update:\n"
        f"1. **SPEC OVERRIDE (supersedes Turn 1):** Update `FALLBACK_CODE` in `{pkg}/specs/error_policy.py` "
        f"from `{fallback_v1}` to `{fallback_v2}`.\n"
        f"2. **New Event Compaction Rule:** Update `compact_events(names)` in `{pkg}/engine/dedup.py` "
        f"to strip whitespace from each entry, drop empty strings, deduplicate while preserving first-seen "
        f"order, and cap the returned list to at most `{burst_limit}` items.\n"
        f"Emit SEARCH/REPLACE blocks for BOTH files."
    )
    t3_issue = (
        f"Turn 3 Cross-File Synthesis Refactor:\n"
        f"Implement `build_incident_report(names: list[str]) -> dict[str, Any]` in "
        f"`{pkg}/engine/translator.py` combining:\n"
        f"  1. Compact `names` using `compact_events` from `{pkg}.engine.dedup` (Turn 2's compaction rule).\n"
        f"  2. Translate each compacted event via `translate_error` (preserving Turn 2's overridden fallback code).\n"
        f"  3. Compute `severity = highest_severity(compacted)` and `codes = [translate_error(n)[0] for n in compacted]`.\n"
        f"  4. Retrieve the live pager tag constant defined in Turn 1's `{pkg}/errors/net_codes.py` "
        f"(do NOT use `{pkg}/legacy/old_codes.py`).\n"
        f"  5. Return `{{\"events\": compacted, \"codes\": codes, \"severity\": severity, \"pager_tag\": <live_pager_tag>}}`.\n"
        f"Emit the SEARCH/REPLACE block(s) for `{pkg}/engine/translator.py`."
    )

    return {
        "needles": [
            (0.08, f"{pkg}/errors/net_codes.py", net_file),
            (0.24, f"{pkg}/errors/io_codes.py", io_file),
            (0.52, f"{pkg}/errors/auth_codes.py", auth_file),
            (0.66, f"{pkg}/engine/dedup.py", dedup_v1),
            (0.78, f"{pkg}/specs/error_policy.py", policy_v1),
            (0.92, f"{pkg}/engine/translator.py", translator_buggy),
        ],
        "distractors": [
            (0.38, f"{pkg}/legacy/old_codes.py", legacy_errors),
        ],
        "t1_issue": t1_issue,
        "t1_golden": t1_golden,
        "t1_tests": t1_tests,
        "t1_canonical_files": [f"{pkg}/engine/translator.py"],
        "t2_issue": t2_issue,
        "t2_golden": t2_golden,
        "t2_stale": t2_stale,
        "t2_tests": t2_tests,
        "t2_canonical_files": [f"{pkg}/specs/error_policy.py", f"{pkg}/engine/dedup.py"],
        "t3_issue": t3_issue,
        "t3_golden": t3_golden,
        "t3_stale": t3_stale,
        "t3_tests": t3_tests,
        "metadata": {
            "domain": dom,
            "fallback_v1": fallback_v1,
            "fallback_v2": fallback_v2,
            "burst_limit": burst_limit,
            "pager_tag": pager_tag,
        },
    }


_FAMILY_BUILDERS = {
    "calibration_pipeline": _build_calibration_pipeline_family,
    "policy_scheduler": _build_policy_scheduler_family,
    "error_router": _build_error_router_family,
}


# ---------------------------------------------------------------------------
# Session Generator (60% Turn 1 / 25% Turn 2 / 15% Turn 3)
# ---------------------------------------------------------------------------

def _format_canonical_recovery_note(turn_label: str, files: dict[str, str], paths: Sequence[str]) -> str:
    blocks = "".join(_format_file_block(p, files[p]) for p in paths if p in files)
    return (
        f"[Canonical Applied Commit from {turn_label}]\n"
        f"The repository workspace now contains these exact applied file states from {turn_label} "
        f"(use these exact lines for any SEARCH blocks touching these files):\n\n"
        f"{blocks}"
    )


def generate_coding_multiturn_session(
    regime: str | int,
    *,
    family: str = "calibration_pipeline",
    split: str = "test",
    sample_idx: int = 0,
    seed: int = 42,
    tokenizer: Any | None = None,
    enable_thinking: bool = True,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> CodingMultiTurnSession:
    """Procedurally generate one deterministic 3-turn long-context coding session."""
    if isinstance(regime, str):
        if regime not in CODING_MULTITURN_BUDGETS:
            raise ValueError(
                f"Unknown regime {regime!r}; expected one of {tuple(CODING_MULTITURN_BUDGETS)} or int"
            )
        total_budget = CODING_MULTITURN_BUDGETS[regime]
        regime_name = regime
    else:
        total_budget = int(regime)
        regime_name = f"{total_budget}"

    if total_budget < 2048:
        raise ValueError(f"total_budget must be >= 2048, got {total_budget}")
    if family not in _FAMILY_BUILDERS:
        raise ValueError(f"Unknown family {family!r}; expected one of {CODING_MULTITURN_FAMILIES}")
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")

    tok = load_tokenizer_adapter(tokenizer)
    rng = make_rng("coding_multiturn_gate", split, family, regime_name, sample_idx, seed)

    built = _FAMILY_BUILDERS[family](rng, split)
    needles: list[tuple[float, str, str]] = list(built["needles"])
    distractors: list[tuple[float, str, str]] = list(built["distractors"])

    sys_prompt = build_system_prompt(enable_thinking=enable_thinking)
    sys_tokens = tok.count_tokens(sys_prompt)

    # Budget allocation: ~60% Turn 1, ~25% Turn 2, ~15% Turn 3
    usable_budget = max(1024, total_budget - sys_tokens)
    t1_target = int(usable_budget * 0.60)
    t2_target = int(usable_budget * 0.25)
    t3_target = max(0, usable_budget - t1_target - t2_target)

    # --- Turn 1 assembly ---
    t1_header = (
        "Here is the active repository snapshot. Inspect all files carefully "
        "(ignore deprecated files under `legacy/`):\n\n"
    )
    t1_footer = f"\n{built['t1_issue']}\n"

    fixed_items = sorted(needles + distractors, key=lambda x: x[0])
    fixed_blocks = [(d, p, c, _format_file_block(p, c)) for d, p, c in fixed_items]
    t1_fixed_tokens = (
        tok.count_tokens(t1_header)
        + tok.count_tokens(t1_footer)
        + sum(tok.count_tokens(blk) for _, _, _, blk in fixed_blocks)
    )
    t1_filler_budget = max(0, t1_target - t1_fixed_tokens)

    t1_fillers: list[tuple[str, str, str]] = []
    acc_t1 = 0
    f_idx = 0
    while acc_t1 < t1_filler_budget:
        rel_p, code = _make_filler_module(rng, split, f_idx)
        blk = _format_file_block(rel_p, code)
        c_tok = tok.count_tokens(blk)
        if acc_t1 > 0 and acc_t1 + c_tok > t1_filler_budget + 80:
            break
        t1_fillers.append((rel_p, code, blk))
        acc_t1 += c_tok
        f_idx += 1

    ordered_t1: list[tuple[str, str, str]] = []
    n_fill = len(t1_fillers)
    prev_cut = 0
    for depth, rel_p, code, blk in fixed_blocks:
        cut = int(round(n_fill * max(0.0, min(1.0, depth))))
        cut = max(prev_cut, min(n_fill, cut))
        ordered_t1.extend(t1_fillers[prev_cut:cut])
        ordered_t1.append((rel_p, code, blk))
        prev_cut = cut
    ordered_t1.extend(t1_fillers[prev_cut:])

    t1_user_msg = t1_header + "".join(blk for _, _, blk in ordered_t1) + t1_footer
    t1_base_files = _ensure_init_files({rp: code for rp, code, _ in ordered_t1})

    # Compute canonical post-Turn-1 workspace (used for Turn 2 base & canonical recovery)
    res_t1_gold = apply_search_replace_patch(t1_base_files, built["t1_golden"], enable_thinking=False)
    if not res_t1_gold.applied:
        raise RuntimeError(f"Internal error: Turn 1 golden patch failed to apply for {family}: {res_t1_gold.error}")
    post_t1_canonical = res_t1_gold.patched_files

    # --- Turn 2 assembly ---
    t2_header = (
        "The repository has received additional engineering RFC logs and helper modules below. "
        "Review the new context and apply the Turn 2 specification override and edge-case update:\n\n"
    )
    t2_footer = f"\n{built['t2_issue']}\n"
    t2_overhead = tok.count_tokens(t2_header) + tok.count_tokens(t2_footer)
    t2_pad_text, t2_added_files, f_idx = _pad_turn_with_logs_and_modules(
        tok, rng, split, "rfc", max(0, t2_target - t2_overhead), f_idx
    )
    t2_user_msg = t2_header + t2_pad_text + t2_footer
    t2_base_files = _ensure_init_files({**post_t1_canonical, **t2_added_files})
    t2_recovery_note = _format_canonical_recovery_note(
        "Turn 1", post_t1_canonical, built["t1_canonical_files"]
    )

    # Compute canonical post-Turn-2 workspace
    res_t2_gold = apply_search_replace_patch(t2_base_files, built["t2_golden"], enable_thinking=False)
    if not res_t2_gold.applied:
        raise RuntimeError(f"Internal error: Turn 2 golden patch failed to apply for {family}: {res_t2_gold.error}")
    post_t2_canonical = res_t2_gold.patched_files

    # --- Turn 3 assembly ---
    t3_header = (
        "Here are additional audit reports and newly added repository utilities. "
        "Review them and complete the final cross-file synthesis refactor:\n\n"
    )
    t3_footer = f"\n{built['t3_issue']}\n"
    t3_overhead = tok.count_tokens(t3_header) + tok.count_tokens(t3_footer)
    t3_pad_text, t3_added_files, f_idx = _pad_turn_with_logs_and_modules(
        tok, rng, split, "audit", max(0, t3_target - t3_overhead), f_idx
    )
    t3_user_msg = t3_header + t3_pad_text + t3_footer
    t3_base_files = _ensure_init_files({**post_t2_canonical, **t3_added_files})
    t3_recovery_note = _format_canonical_recovery_note(
        "Turn 2",
        post_t2_canonical,
        list(built["t1_canonical_files"]) + list(built["t2_canonical_files"]),
    )

    t1_toks = tok.count_tokens(t1_user_msg)
    t2_toks = tok.count_tokens(t2_user_msg)
    t3_toks = tok.count_tokens(t3_user_msg)

    turns = [
        CodingTurnSpec(
            turn_index=0,
            kind="initial_bugfix",
            user_message=t1_user_msg,
            canonical_recovery_note="",
            base_files=t1_base_files,
            added_files={},
            golden_patch=built["t1_golden"],
            stale_patch=None,
            hidden_tests=built["t1_tests"],
            has_stale_trap=False,
            max_new_tokens=max_new_tokens,
            approx_prompt_tokens=t1_toks,
        ),
        CodingTurnSpec(
            turn_index=1,
            kind="spec_override",
            user_message=t2_user_msg,
            canonical_recovery_note=t2_recovery_note,
            base_files=t2_base_files,
            added_files=t2_added_files,
            golden_patch=built["t2_golden"],
            stale_patch=built["t2_stale"],
            hidden_tests=built["t2_tests"],
            has_stale_trap=True,
            max_new_tokens=max_new_tokens,
            approx_prompt_tokens=t2_toks,
        ),
        CodingTurnSpec(
            turn_index=2,
            kind="cross_file_synthesis",
            user_message=t3_user_msg,
            canonical_recovery_note=t3_recovery_note,
            base_files=t3_base_files,
            added_files=t3_added_files,
            golden_patch=built["t3_golden"],
            stale_patch=built["t3_stale"],
            hidden_tests=built["t3_tests"],
            has_stale_trap=True,
            max_new_tokens=max_new_tokens,
            approx_prompt_tokens=t3_toks,
        ),
    ]

    approx_total = sys_tokens + t1_toks + t2_toks + t3_toks
    prompt_sha = sha256_text(sys_prompt + "\n---T1---\n" + t1_user_msg + "\n---T2---\n" + t2_user_msg + "\n---T3---\n" + t3_user_msg)
    session_id = f"cmt-{split}-{family}-{regime_name}-s{seed}-i{sample_idx}"

    return CodingMultiTurnSession(
        session_id=session_id,
        regime=regime_name,
        family=family,
        split=split,
        target_total_tokens=total_budget,
        approx_total_tokens=approx_total,
        seed=seed,
        system_prompt=sys_prompt,
        turns=turns,
        needle_paths=[p for _, p, _ in needles],
        distractor_paths=[p for _, p, _ in distractors],
        prompt_sha256=prompt_sha,
        metadata={
            **built["metadata"],
            "n_t1_fillers": len(t1_fillers),
            "n_t2_added_files": len(t2_added_files),
            "n_t3_added_files": len(t3_added_files),
            "tokenizer": tok.name,
        },
    )


# ---------------------------------------------------------------------------
# Sandboxed Hidden Pytest Grader with Behavioral Stale-Override Trap Check
# ---------------------------------------------------------------------------

def _parse_junit_with_stale_trap(xml_path: Path) -> tuple[int, int, int, int, bool]:
    if not xml_path.exists():
        return 0, 0, 0, 0, False
    tree = ET.parse(xml_path)
    root = tree.getroot()
    f2p_pass = f2p_tot = p2p_pass = p2p_tot = 0
    stale_triggered = False

    for tc in root.iter("testcase"):
        name = tc.attrib.get("name", "")
        failure_el = tc.find("failure")
        error_el = tc.find("error")
        skipped_el = tc.find("skipped")
        failed = failure_el is not None or error_el is not None or skipped_el is not None

        if name.startswith("test_f2p_"):
            f2p_tot += 1
            if not failed:
                f2p_pass += 1
        elif name.startswith("test_p2p_"):
            p2p_tot += 1
            if not failed:
                p2p_pass += 1
        elif name.startswith("test_stale_trap_") and failure_el is not None:
            msg = (failure_el.attrib.get("message") or "") + "\n" + (failure_el.text or "")
            if "STALE_OVERRIDE_TRAP" in msg:
                stale_triggered = True

    return f2p_pass, f2p_tot, p2p_pass, p2p_tot, stale_triggered


def grade_coding_turn(
    session_id: str,
    turn: CodingTurnSpec,
    workspace_files: dict[str, str],
    response_text: str,
    *,
    enable_thinking: bool = True,
    finish_reason: str | None = None,
    used_canonical_recovery: bool = False,
    allow_empty_eval: bool = False,
    timeout_s: float = 60.0,
    use_netns: bool = False,
    tokenizer: Any | None = None,
) -> CodingTurnGradeResult:
    """Apply a turn's SEARCH/REPLACE patch onto `workspace_files` and run hidden sandboxed pytest."""
    if allow_empty_eval and not (response_text or "").strip():
        files_to_run = dict(workspace_files)
        patch_applied = False
        edited_files: list[str] = []
        apply_err: str | None = "empty_patch"
        t_stats = ThinkStats(False, False, False, 0, 0, finish_reason=finish_reason)
    else:
        apply_res = apply_search_replace_patch(
            workspace_files,
            response_text,
            enable_thinking=enable_thinking,
            finish_reason=finish_reason,
            tokenizer=tokenizer,
        )
        files_to_run = apply_res.patched_files
        patch_applied = apply_res.applied
        edited_files = apply_res.edited_files
        apply_err = apply_res.error
        t_stats = apply_res.think_stats
        if not patch_applied:
            return CodingTurnGradeResult(
                session_id=session_id,
                turn_index=turn.turn_index,
                kind=turn.kind,
                passed_all=False,
                patch_applied=False,
                f2p_passed=0,
                f2p_total=0,
                p2p_passed=0,
                p2p_total=0,
                f2p_rate=0.0,
                p2p_rate=0.0,
                stale_override_trap=False,
                used_canonical_recovery=used_canonical_recovery,
                truncated=t_stats.truncated,
                timed_out=False,
                returncode=-1,
                error=apply_err,
                edited_files=edited_files,
                think_stats=asdict(t_stats),
                patched_files=dict(workspace_files),
            )

    with tempfile.TemporaryDirectory(prefix="coding_mt_gate_") as tmp:
        tmp_root = Path(tmp)
        repo_dir = tmp_root / "repo"
        guard_dir = tmp_root / "_sandbox_guard"
        repo_dir.mkdir(parents=True, exist_ok=True)
        guard_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in files_to_run.items():
            dest = repo_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        test_file = repo_dir / "tests" / f"test_turn_{turn.turn_index + 1}.py"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(turn.hidden_tests, encoding="utf-8")

        (guard_dir / "sitecustomize.py").write_text(_NETBLOCK_SITECUSTOMIZE, encoding="utf-8")
        junit_path = tmp_root / "junit.xml"
        clean_env = build_sandbox_env(guard_dir, repo_dir, tmp_root)

        pytest_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"--rootdir={repo_dir}",
            f"--junitxml={junit_path}",
            str(test_file),
        ]
        if use_netns and _can_use_unshare_netns():
            cmd = ["unshare", "-r", "-n", *pytest_cmd]
            sandbox_mode = "unshare_netns+env_allowlist"
        else:
            cmd = pytest_cmd
            sandbox_mode = "env_allowlist+sitecustomize"

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            f2p_p, f2p_t, p2p_p, p2p_t, stale_trap = _parse_junit_with_stale_trap(junit_path)
            passed_all = bool(
                patch_applied
                and proc.returncode == 0
                and not stale_trap
                and f2p_t > 0
                and f2p_p == f2p_t
                and p2p_p == p2p_t
            )
            return CodingTurnGradeResult(
                session_id=session_id,
                turn_index=turn.turn_index,
                kind=turn.kind,
                passed_all=passed_all,
                patch_applied=patch_applied,
                f2p_passed=f2p_p,
                f2p_total=f2p_t,
                p2p_passed=p2p_p,
                p2p_total=p2p_t,
                f2p_rate=(f2p_p / f2p_t) if f2p_t > 0 else 0.0,
                p2p_rate=(p2p_p / p2p_t) if p2p_t > 0 else 0.0,
                stale_override_trap=stale_trap,
                used_canonical_recovery=used_canonical_recovery,
                truncated=t_stats.truncated,
                timed_out=False,
                returncode=proc.returncode,
                error=None if passed_all else (apply_err or ("stale_override_trap" if stale_trap else f"pytest_rc_{proc.returncode}")),
                edited_files=edited_files,
                think_stats=asdict(t_stats),
                patched_files=files_to_run,
                sandbox_mode=sandbox_mode,
                pytest_output=(proc.stdout + "\n" + proc.stderr).strip()[-4000:],
            )
        except subprocess.TimeoutExpired:
            return CodingTurnGradeResult(
                session_id=session_id,
                turn_index=turn.turn_index,
                kind=turn.kind,
                passed_all=False,
                patch_applied=patch_applied,
                f2p_passed=0,
                f2p_total=0,
                p2p_passed=0,
                p2p_total=0,
                f2p_rate=0.0,
                p2p_rate=0.0,
                stale_override_trap=False,
                used_canonical_recovery=used_canonical_recovery,
                truncated=t_stats.truncated,
                timed_out=True,
                returncode=-1,
                error="pytest_timeout",
                edited_files=edited_files,
                think_stats=asdict(t_stats),
                patched_files=files_to_run,
                sandbox_mode=sandbox_mode,
            )


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Client & Multi-Turn Evaluation Runner
# ---------------------------------------------------------------------------

def query_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    enable_thinking: bool = True,
    timeout_s: float = 300.0,
) -> tuple[str, str | None, float]:
    """Query an OpenAI-compatible `/v1/chat/completions` endpoint (SGLang / llama-server)."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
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
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""

    # Preserve compatibility with servers that split reasoning into `reasoning_content`
    # (e.g. SGLang `--reasoning-parser qwen3`) while keeping raw `<think>...</think>` untouched.
    if reasoning and content:
        text = f"<think>\n{reasoning}\n</think>\n{content}"
    elif reasoning and not content:
        text = f"<think>\n{reasoning}"
    else:
        text = content
    return text, choice.get("finish_reason"), dt


def evaluate_coding_multiturn_sessions(
    sessions: Sequence[CodingMultiTurnSession],
    chat_fn: Callable[[list[dict[str, str]], int], tuple[str, str | None, float]],
    *,
    arm_name: str,
    enable_thinking: bool = True,
    progression_mode: str = "hybrid",
    timeout_s: float = 60.0,
    use_netns: bool = False,
    tokenizer: Any | None = None,
    output_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Run 3-turn iterative coding sessions and return per-turn JSONL records with session flags."""
    if progression_mode not in PROGRESSION_MODES:
        raise ValueError(f"Unknown progression_mode {progression_mode!r}; expected one of {PROGRESSION_MODES}")

    tok = load_tokenizer_adapter(tokenizer)
    records: list[dict[str, Any]] = []

    for sess in sessions:
        messages: list[dict[str, str]] = [{"role": "system", "content": sess.system_prompt}]
        workspace_files: dict[str, str] = {}
        prev_passed = True
        session_records: list[dict[str, Any]] = []

        for turn in sess.turns:
            used_recovery = False
            if turn.turn_index == 0:
                workspace_files = dict(turn.base_files)
                user_msg = turn.user_message
            elif progression_mode == "canonical":
                workspace_files = dict(turn.base_files)
                used_recovery = not prev_passed
                user_msg = f"{turn.canonical_recovery_note}\n{turn.user_message}"
            elif progression_mode == "hybrid":
                if prev_passed:
                    workspace_files = _ensure_init_files({**workspace_files, **turn.added_files})
                    user_msg = turn.user_message
                else:
                    workspace_files = dict(turn.base_files)
                    used_recovery = True
                    user_msg = f"{turn.canonical_recovery_note}\n{turn.user_message}"
            else:  # "strict"
                workspace_files = _ensure_init_files({**workspace_files, **turn.added_files})
                user_msg = turn.user_message

            messages.append({"role": "user", "content": user_msg})
            reply, finish_reason, latency_s = chat_fn(list(messages), turn.max_new_tokens)
            messages.append({"role": "assistant", "content": reply})

            res = grade_coding_turn(
                sess.session_id,
                turn,
                workspace_files,
                reply,
                enable_thinking=enable_thinking,
                finish_reason=finish_reason,
                used_canonical_recovery=used_recovery,
                timeout_s=timeout_s,
                use_netns=use_netns,
                tokenizer=tok,
            )
            if res.patch_applied:
                workspace_files = res.patched_files
            prev_passed = res.passed_all

            row = res.to_log_dict(
                arm=arm_name,
                regime=sess.regime,
                family=sess.family,
                latency_s=latency_s,
                response_preview=reply or "",
            )
            row["progression_mode"] = progression_mode
            row["prompt_sha256"] = sess.prompt_sha256
            session_records.append(row)

        session_all_passed = all(r["passed_all"] for r in session_records)
        session_exact_pass = all(
            r["passed_all"] and not r["used_canonical_recovery"] for r in session_records
        )
        for r in session_records:
            r["session_all_passed"] = session_all_passed
            r["session_exact_pass"] = session_exact_pass
        records.extend(session_records)

    if output_jsonl is not None:
        write_jsonl(output_jsonl, records)
    return records


# ---------------------------------------------------------------------------
# Paired Statistical Comparison (Bootstrap CI + McNemar Exact Test)
# ---------------------------------------------------------------------------

def compare_coding_multiturn_arms(
    baseline_records: Sequence[dict[str, Any]],
    candidate_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare two arms over overlapping `(session_id, turn_index)` coding records."""
    b_map = {(str(r["session_id"]), int(r["turn_index"])): r for r in baseline_records}
    c_map = {(str(r["session_id"]), int(r["turn_index"])): r for r in candidate_records}
    keys = sorted(set(b_map) & set(c_map))
    if not keys:
        raise ValueError("No overlapping (session_id, turn_index) records to compare")

    b_pass = [bool(b_map[k]["passed_all"]) for k in keys]
    c_pass = [bool(c_map[k]["passed_all"]) for k in keys]
    b_f2p = [float(b_map[k]["f2p_rate"]) for k in keys]
    c_f2p = [float(c_map[k]["f2p_rate"]) for k in keys]

    # Session-level aggregation over overlapping sessions
    b_sess: dict[str, list[dict[str, Any]]] = {}
    c_sess: dict[str, list[dict[str, Any]]] = {}
    for sid, tidx in keys:
        b_sess.setdefault(sid, []).append(b_map[(sid, tidx)])
        c_sess.setdefault(sid, []).append(c_map[(sid, tidx)])
    sess_ids = sorted(set(b_sess) & set(c_sess))

    b_sess_all = [all(bool(r["passed_all"]) for r in b_sess[s]) for s in sess_ids]
    c_sess_all = [all(bool(r["passed_all"]) for r in c_sess[s]) for s in sess_ids]
    b_sess_exact = [
        all(bool(r["passed_all"]) and not bool(r.get("used_canonical_recovery", False)) for r in b_sess[s])
        for s in sess_ids
    ]
    c_sess_exact = [
        all(bool(r["passed_all"]) and not bool(r.get("used_canonical_recovery", False)) for r in c_sess[s])
        for s in sess_ids
    ]

    per_turn: dict[str, dict[str, Any]] = {}
    for tidx in sorted({k[1] for k in keys}):
        t_keys = [k for k in keys if k[1] == tidx]
        bt = [bool(b_map[k]["passed_all"]) for k in t_keys]
        ct = [bool(c_map[k]["passed_all"]) for k in t_keys]
        per_turn[f"turn_{tidx + 1}"] = {
            "n": len(t_keys),
            "baseline_pass_rate": round(sum(bt) / len(bt), 4),
            "candidate_pass_rate": round(sum(ct) / len(ct), 4),
            "stale_traps_baseline": sum(1 for k in t_keys if b_map[k].get("stale_override_trap")),
            "stale_traps_candidate": sum(1 for k in t_keys if c_map[k].get("stale_override_trap")),
        }

    return {
        "n_turns": len(keys),
        "n_sessions": len(sess_ids),
        "baseline_turn_pass_rate": round(sum(b_pass) / len(b_pass), 4),
        "candidate_turn_pass_rate": round(sum(c_pass) / len(c_pass), 4),
        "baseline_f2p_mean": round(sum(b_f2p) / len(b_f2p), 4),
        "candidate_f2p_mean": round(sum(c_f2p) / len(c_f2p), 4),
        "paired_turn_pass_delta": paired_bootstrap_delta(
            [1.0 if x else 0.0 for x in b_pass],
            [1.0 if x else 0.0 for x in c_pass],
        ),
        "paired_f2p_delta": paired_bootstrap_delta(b_f2p, c_f2p),
        "mcnemar_turn_pass": mcnemar_exact_test(b_pass, c_pass),
        "baseline_session_all_passed_rate": round(sum(b_sess_all) / len(b_sess_all), 4),
        "candidate_session_all_passed_rate": round(sum(c_sess_all) / len(c_sess_all), 4),
        "baseline_session_exact_pass_rate": round(sum(b_sess_exact) / len(b_sess_exact), 4),
        "candidate_session_exact_pass_rate": round(sum(c_sess_exact) / len(c_sess_exact), 4),
        "mcnemar_session_exact_pass": mcnemar_exact_test(b_sess_exact, c_sess_exact),
        "stale_traps_baseline": sum(1 for k in keys if b_map[k].get("stale_override_trap")),
        "stale_traps_candidate": sum(1 for k in keys if c_map[k].get("stale_override_trap")),
        "canonical_recoveries_baseline": sum(1 for k in keys if b_map[k].get("used_canonical_recovery")),
        "canonical_recoveries_candidate": sum(1 for k in keys if c_map[k].get("used_canonical_recovery")),
        "per_turn": per_turn,
    }


# ---------------------------------------------------------------------------
# Golden Self-Test Verification
# ---------------------------------------------------------------------------

def verify_sessions_golden(
    sessions: Sequence[CodingMultiTurnSession],
    *,
    enable_thinking: bool = True,
    timeout_s: float = 60.0,
    use_netns: bool = False,
) -> dict[str, Any]:
    """Run all 3 turns' golden, empty, and stale patches through the real sandboxed pytest grader."""
    report_sessions: list[dict[str, Any]] = []
    all_ok = True

    for sess in sessions:
        turn_reports: list[dict[str, Any]] = []
        ws = dict(sess.turns[0].base_files)
        for turn in sess.turns:
            if turn.turn_index > 0:
                ws = _ensure_init_files({**ws, **turn.added_files})

            gold_reply = (
                f"<think>Applying verified golden patch for turn {turn.turn_index + 1}.</think>\n{turn.golden_patch}"
                if enable_thinking
                else turn.golden_patch
            )
            g_res = grade_coding_turn(
                sess.session_id,
                turn,
                ws,
                gold_reply,
                enable_thinking=enable_thinking,
                timeout_s=timeout_s,
                use_netns=use_netns,
            )
            e_res = grade_coding_turn(
                sess.session_id,
                turn,
                ws,
                "",
                enable_thinking=enable_thinking,
                allow_empty_eval=True,
                timeout_s=timeout_s,
                use_netns=use_netns,
            )

            stale_ok = True
            stale_trap_hit: bool | None = None
            stale_passed: bool | None = None
            if turn.stale_patch is not None:
                stale_reply = (
                    f"<think>Keeping earlier value.</think>\n{turn.stale_patch}"
                    if enable_thinking
                    else turn.stale_patch
                )
                s_res = grade_coding_turn(
                    sess.session_id,
                    turn,
                    ws,
                    stale_reply,
                    enable_thinking=enable_thinking,
                    timeout_s=timeout_s,
                    use_netns=use_netns,
                )
                stale_trap_hit = s_res.stale_override_trap
                stale_passed = s_res.passed_all
                stale_ok = (not s_res.passed_all) and s_res.stale_override_trap

            turn_ok = (
                g_res.passed_all
                and not g_res.stale_override_trap
                and not e_res.passed_all
                and stale_ok
            )
            if not turn_ok:
                all_ok = False
            if g_res.patch_applied:
                ws = g_res.patched_files

            turn_reports.append(
                {
                    "turn_index": turn.turn_index,
                    "kind": turn.kind,
                    "golden_passed": g_res.passed_all,
                    "golden_error": g_res.error,
                    "empty_passed": e_res.passed_all,
                    "empty_f2p_rate": round(e_res.f2p_rate, 4),
                    "stale_passed": stale_passed,
                    "stale_trap_triggered": stale_trap_hit,
                    "ok": turn_ok,
                }
            )
        report_sessions.append(
            {
                "session_id": sess.session_id,
                "family": sess.family,
                "regime": sess.regime,
                "approx_total_tokens": sess.approx_total_tokens,
                "turns": turn_reports,
            }
        )

    return {"all_ok": all_ok, "n_sessions": len(sessions), "sessions": report_sessions}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_regime(raw: str) -> str | int:
    s = raw.strip()
    if s in CODING_MULTITURN_BUDGETS:
        return s
    try:
        return int(s)
    except ValueError as exc:
        raise ValueError(
            f"Invalid regime {raw!r}; expected one of {tuple(CODING_MULTITURN_BUDGETS)} or an integer"
        ) from exc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-Turn Long-Context Coding Quality Gate")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:30000)")
    ap.add_argument("--model", default="", help="Model name served at --base-url")
    ap.add_argument("--arm", default="oasiskv")
    ap.add_argument("--regimes", default="short,medium,long", help="Comma-separated regimes (short,medium,long,xl or ints)")
    ap.add_argument("--families", default=",".join(CODING_MULTITURN_FAMILIES))
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--n-per-cell", type=int, default=1, help="Number of sessions per (regime, family) pair")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="", help="Optional HF tokenizer name (e.g. Qwen/Qwen3-8B)")
    think_group = ap.add_mutually_exclusive_group()
    think_group.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", help="Enable thinking mode (default)")
    think_group.add_argument("--no-think", dest="enable_thinking", action="store_false", help="Disable thinking mode")
    ap.set_defaults(enable_thinking=True)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--progression-mode", choices=PROGRESSION_MODES, default="hybrid")
    ap.add_argument("--timeout-s", type=float, default=60.0, help="Per-turn sandboxed pytest timeout (seconds)")
    ap.add_argument("--request-timeout-s", type=float, default=300.0, help="HTTP request timeout (seconds)")
    ap.add_argument("--use-netns", action="store_true")
    ap.add_argument("--verify-golden", action="store_true", help="Run sandboxed pytest self-test on golden, empty, and stale patches")
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL path for per-turn evaluation records")
    ap.add_argument("--compare-baseline", type=Path, default=None, help="Optional baseline JSONL to print paired stats")
    args = ap.parse_args(list(argv) if argv is not None else None)

    regimes = [_parse_regime(r) for r in args.regimes.split(",") if r.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tok = load_tokenizer_adapter(args.tokenizer or None)

    sessions = [
        generate_coding_multiturn_session(
            reg,
            family=fam,
            split=args.split,
            sample_idx=i,
            seed=args.seed,
            tokenizer=tok,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_tokens,
        )
        for reg in regimes
        for fam in families
        for i in range(args.n_per_cell)
    ]

    if args.verify_golden:
        res = verify_sessions_golden(
            sessions,
            enable_thinking=args.enable_thinking,
            timeout_s=args.timeout_s,
            use_netns=args.use_netns,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["all_ok"] else 1

    if not args.base_url or not args.model:
        ap.error("--base-url and --model are required unless --verify-golden is set")

    def _chat(msgs: list[dict[str, str]], max_toks: int) -> tuple[str, str | None, float]:
        return query_openai_chat(
            args.base_url,
            args.model,
            msgs,
            max_tokens=max_toks,
            enable_thinking=args.enable_thinking,
            timeout_s=args.request_timeout_s,
        )

    recs = evaluate_coding_multiturn_sessions(
        sessions,
        _chat,
        arm_name=args.arm,
        enable_thinking=args.enable_thinking,
        progression_mode=args.progression_mode,
        timeout_s=args.timeout_s,
        use_netns=args.use_netns,
        tokenizer=tok,
        output_jsonl=args.out,
    )

    by_reg: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_reg.setdefault(r["regime"], []).append(r)
    for reg, rs in by_reg.items():
        pass_pct = 100.0 * sum(1 for r in rs if r["passed_all"]) / len(rs)
        sess_ids = sorted({r["session_id"] for r in rs})
        exact_pct = 100.0 * sum(
            1 for sid in sess_ids if next(r for r in rs if r["session_id"] == sid)["session_exact_pass"]
        ) / len(sess_ids)
        stales = sum(1 for r in rs if r["stale_override_trap"])
        recovs = sum(1 for r in rs if r["used_canonical_recovery"])
        print(
            f"[{args.arm} | {reg:8s}] turn_pass={pass_pct:5.1f}% | "
            f"session_exact={exact_pct:5.1f}% | stale_traps={stales}/{len(rs)} | "
            f"recoveries={recovs}"
        )

    if args.compare_baseline is not None:
        base_recs = read_jsonl(args.compare_baseline)
        cmp = compare_coding_multiturn_arms(base_recs, recs)
        print(json.dumps(cmp, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
