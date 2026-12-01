"""RepoPatch-LC: Procedural Multi-File Long-Context Coding Benchmark.

Generates contamination-free, self-contained Python repositories sized to
configurable token budgets (16K / 32K / 64K, or smaller budgets for CPU tests)
with:
  - 2-4 load-bearing needle files placed at controlled prompt depths
  - Near-duplicate `legacy/` distractor modules to stress sparse KV precision
  - Diverse, non-repetitive algorithmic/data-structure filler modules (8 distinct
    templates: LRU cache, interval merger, FSM lexer, CSR sparse ops, token bucket,
    DAG topo-sort, Merkle digest tree, ring-buffer outlier filter) (#10)
  - Hidden `pytest` verification suite with explicit Fail-to-Pass (F2P) and
    Pass-to-Pass (P2P) tests that discriminate live vs legacy constants (#11)
  - Strict `SEARCH/REPLACE` patch extractor/applier supporting pre-filled `<think>`
    templates (splits on LAST `</think>`), `finish_reason == "length"` truncation
    detection (#4), `./` path normalization, and fenced-block diagnostics (#15)
  - Hardened offline `pytest` sandbox with strict env allowlist (zero host secrets),
    isolated `HOME`/`TMPDIR`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `-p no:cacheprovider`,
    and optional Linux `unshare -r -n` network namespace isolation (#9).
    Note: For untrusted model-generated code at scale, run grading inside an `isx`
    sandbox, `bwrap`, or `docker --network none` container for untrusted patch execution.
  - Strict domain-separated `dev` vs `test` splits (Guardrail G11).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import posixpath
import random
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    make_rng,
    sha256_token_ids,
    write_jsonl,
)

TASK_FAMILIES: tuple[str, ...] = (
    "cross_file_bugfix",
    "subclass_invariants",
    "rename_refactor",
    "policy_impl",
    "error_code_mapping",
)

REPOPATCH_BUDGETS: dict[str, int] = {
    "16K": 16_384,
    "32K": 32_768,
    "64K": 65_536,
}

# Disjoint domain vocabularies guarantee zero lexical overlap between dev and test splits (G11)
_DEV_DOMAINS: tuple[str, ...] = (
    "hydro", "glacier", "canopy", "estuary", "tundra", "basin",
    "meadow", "delta", "canyon", "plateau", "ridge", "fjord",
)
_TEST_DOMAINS: tuple[str, ...] = (
    "photon", "quartz", "ferrite", "cobalt", "argon", "krypton",
    "xenon", "beryl", "zircon", "garnet", "topaz", "obsidian",
)


def _split_pkg_name(split: str) -> str:
    if split == "dev":
        return "devforge"
    if split == "test":
        return "orionkit"
    raise ValueError(f"split must be 'dev' or 'test', got {split!r}")


def _split_domains(split: str) -> tuple[str, ...]:
    if split == "dev":
        return _DEV_DOMAINS
    if split == "test":
        return _TEST_DOMAINS
    raise ValueError(f"split must be 'dev' or 'test', got {split!r}")


# ---------------------------------------------------------------------------
# Diverse Non-Repetitive Algorithmic Filler Module Generators (#10)
# ---------------------------------------------------------------------------

def _filler_lru_cache(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    cap = rng.randint(16, 256)
    cls = f"{dom.capitalize()}LruStore{idx:03d}"
    code = f'''"""Bounded LRU entry store for `{dom}` shard #{idx:03d}."""

from __future__ import annotations

from collections import OrderedDict
from typing import Generic, TypeVar

T = TypeVar("T")


class {cls}(Generic[T]):
    """Fixed-capacity LRU dictionary tracking eviction counters."""

    def __init__(self, capacity: int = {cap}) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._data: OrderedDict[str, T] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> T | None:
        if key not in self._data:
            self.misses += 1
            return None
        self.hits += 1
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: T) -> str | None:
        if key in self._data:
            self._data.move_to_end(key)
            self._data[key] = value
            return None
        evicted: str | None = None
        if len(self._data) >= self._cap:
            evicted, _ = self._data.popitem(last=False)
            self.evictions += 1
        self._data[key] = value
        return evicted
'''
    return f"{pkg}/cache/{dom}_lru_{idx:03d}.py", code


def _filler_interval_merger(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    gap = rng.randint(0, 5)
    fn_prefix = f"{dom}_{idx:03d}"
    code = f'''"""Half-open interval coalescing and overlap utilities (`{fn_prefix}`)."""

from __future__ import annotations

from bisect import bisect_right


MERGE_GAP_{idx:03d}: int = {gap}


def merge_{fn_prefix}_spans(spans: list[tuple[int, int]], max_gap: int = MERGE_GAP_{idx:03d}) -> list[tuple[int, int]]:
    """Coalesce sorted or unsorted `[start, end)` intervals separated by at most `max_gap`."""
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + max_gap:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def contains_{fn_prefix}_point(merged: list[tuple[int, int]], point: int) -> bool:
    """Binary-search membership check against coalesced disjoint spans."""
    starts = [s for s, _ in merged]
    pos = bisect_right(starts, point) - 1
    if pos < 0:
        return False
    return merged[pos][0] <= point < merged[pos][1]
'''
    return f"{pkg}/intervals/{dom}_spans_{idx:03d}.py", code


def _filler_fsm_lexer(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    delim = rng.choice([":", "=", "|", ";"])
    cls = f"{dom.capitalize()}FrameLexer{idx:03d}"
    code = f'''"""Deterministic finite-state frame lexer for `{dom}` wire records (#{idx:03d})."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Token_{idx:03d}:
    kind: str
    lexeme: str
    offset: int


class {cls}:
    """Single-pass scanner splitting tagged fields on delimiter `{delim}`."""

    DELIMITER: str = "{delim}"

    def tokenize(self, payload: str) -> list[Token_{idx:03d}]:
        tokens: list[Token_{idx:03d}] = []
        buf: list[str] = []
        start = 0
        in_quote = False
        for i, ch in enumerate(payload):
            if ch == '"':
                in_quote = not in_quote
                continue
            if not in_quote and ch == self.DELIMITER:
                if buf:
                    tokens.append(Token_{idx:03d}("FIELD", "".join(buf), start))
                    buf.clear()
                tokens.append(Token_{idx:03d}("SEP", ch, i))
                start = i + 1
            else:
                if not buf:
                    start = i
                buf.append(ch)
        if buf:
            tokens.append(Token_{idx:03d}("FIELD", "".join(buf), start))
        return tokens
'''
    return f"{pkg}/parsers/{dom}_lexer_{idx:03d}.py", code


def _filler_csr_sparse(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    eps = round(rng.uniform(1e-6, 1e-3), 6)
    cls = f"{dom.capitalize()}SparseMatrix{idx:03d}"
    code = f'''"""Compressed Sparse Row (CSR) accumulator for `{dom}` feature block #{idx:03d}."""

from __future__ import annotations


ZERO_TOL_{idx:03d}: float = {eps}


class {cls}:
    """Lightweight pure-Python CSR matrix supporting row dot products."""

    def __init__(self, n_rows: int, n_cols: int) -> None:
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.indptr: list[int] = [0]
        self.indices: list[int] = []
        self.values: list[float] = []

    def append_dense_row(self, row: list[float], tol: float = ZERO_TOL_{idx:03d}) -> None:
        if len(row) != self.n_cols:
            raise ValueError(f"Expected row length {{self.n_cols}}, got {{len(row)}}")
        for col, val in enumerate(row):
            if abs(val) > tol:
                self.indices.append(col)
                self.values.append(float(val))
        self.indptr.append(len(self.indices))

    def matvec(self, vec: list[float]) -> list[float]:
        out: list[float] = []
        for r in range(len(self.indptr) - 1):
            acc = 0.0
            for pos in range(self.indptr[r], self.indptr[r + 1]):
                acc += self.values[pos] * vec[self.indices[pos]]
            out.append(acc)
        return out
'''
    return f"{pkg}/linalg/{dom}_csr_{idx:03d}.py", code


def _filler_token_bucket(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    burst = round(rng.uniform(10.0, 120.0), 1)
    rate = round(rng.uniform(1.0, 25.0), 2)
    cls = f"{dom.capitalize()}RateGovernor{idx:03d}"
    code = f'''"""Virtual-clock token bucket governor for `{dom}` channel #{idx:03d}."""

from __future__ import annotations


class {cls}:
    """Deterministic virtual-clock rate limiter with debt accounting."""

    def __init__(self, capacity: float = {burst}, refill_per_s: float = {rate}) -> None:
        self.capacity = float(capacity)
        self.refill_per_s = float(refill_per_s)
        self.tokens = float(capacity)
        self.last_ts = 0.0

    def _refill(self, now_s: float) -> None:
        dt = max(0.0, now_s - self.last_ts)
        self.tokens = min(self.capacity, self.tokens + dt * self.refill_per_s)
        self.last_ts = max(self.last_ts, now_s)

    def try_acquire(self, cost: float, now_s: float) -> bool:
        self._refill(now_s)
        if cost <= self.tokens:
            self.tokens -= cost
            return True
        return False

    def time_until_ready(self, cost: float, now_s: float) -> float:
        self._refill(now_s)
        if cost <= self.tokens:
            return 0.0
        return (cost - self.tokens) / max(1e-9, self.refill_per_s)
'''
    return f"{pkg}/ratelimit/{dom}_bucket_{idx:03d}.py", code


def _filler_dag_toposort(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    max_depth = rng.randint(4, 16)
    fn_name = f"resolve_{dom}_dag_{idx:03d}"
    code = f'''"""Kahn's deterministic topological scheduler for `{dom}` pipeline #{idx:03d}."""

from __future__ import annotations

import heapq


MAX_STAGES_{idx:03d}: int = {max_depth}


def {fn_name}(edges: dict[str, list[str]]) -> list[str]:
    """Return lexicographically smallest topological ordering; raise ValueError on cycles."""
    indeg: dict[str, int] = {{node: 0 for node in edges}}
    for src, dsts in edges.items():
        for dst in dsts:
            indeg.setdefault(dst, 0)
            indeg[dst] += 1
    ready: list[str] = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for nxt in edges.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(indeg):
        raise ValueError("Cycle detected in dependency graph")
    return order
'''
    return f"{pkg}/graphs/{dom}_dag_{idx:03d}.py", code


def _filler_merkle_digest(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    salt = f"{dom}_{idx:03d}_{rng.randint(1000, 9999)}"
    fn_name = f"merkle_root_{dom}_{idx:03d}"
    code = f'''"""Binary Merkle digest accumulator for `{dom}` audit block #{idx:03d}."""

from __future__ import annotations

import hashlib


DOMAIN_SALT_{idx:03d}: bytes = b"{salt}"


def _leaf_hash_{idx:03d}(payload: bytes) -> bytes:
    return hashlib.sha256(DOMAIN_SALT_{idx:03d} + b"\\x00" + payload).digest()


def _node_hash_{idx:03d}(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(DOMAIN_SALT_{idx:03d} + b"\\x01" + left + right).digest()


def {fn_name}(chunks: list[bytes]) -> str:
    """Compute hex Merkle root over ordered byte chunks."""
    if not chunks:
        return hashlib.sha256(DOMAIN_SALT_{idx:03d}).hexdigest()
    level = [_leaf_hash_{idx:03d}(c) for c in chunks]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(_node_hash_{idx:03d}(left, right))
        level = nxt
    return level[0].hex()
'''
    return f"{pkg}/integrity/{dom}_merkle_{idx:03d}.py", code


def _filler_ring_outlier(rng: random.Random, pkg: str, dom: str, idx: int) -> tuple[str, str]:
    win = rng.randint(5, 25)
    z_thresh = round(rng.uniform(2.0, 4.5), 2)
    cls = f"{dom.capitalize()}RingFilter{idx:03d}"
    code = f'''"""Fixed-window ring buffer with MAD outlier detector (`{dom}` #{idx:03d})."""

from __future__ import annotations

from collections import deque


class {cls}:
    """Maintains a bounded numeric window and flags robust MAD anomalies."""

    def __init__(self, window: int = {win}, threshold: float = {z_thresh}) -> None:
        self._buf: deque[float] = deque(maxlen=max(3, window))
        self._thresh = float(threshold)

    def push(self, value: float) -> bool:
        """Append `value` and return True if it exceeds the robust MAD threshold."""
        v = float(value)
        is_outlier = False
        if len(self._buf) >= 3:
            ordered = sorted(self._buf)
            med = ordered[len(ordered) // 2]
            devs = sorted(abs(x - med) for x in ordered)
            mad = devs[len(devs) // 2]
            if mad > 1e-9 and abs(v - med) / mad > self._thresh:
                is_outlier = True
        self._buf.append(v)
        return is_outlier
'''
    return f"{pkg}/signals/{dom}_ring_{idx:03d}.py", code


_FILLER_TEMPLATES = (
    _filler_lru_cache,
    _filler_interval_merger,
    _filler_fsm_lexer,
    _filler_csr_sparse,
    _filler_token_bucket,
    _filler_dag_toposort,
    _filler_merkle_digest,
    _filler_ring_outlier,
)


def _make_filler_module(rng: random.Random, split: str, idx: int) -> tuple[str, str]:
    """Generate a genuinely diverse, typed, non-repetitive Python filler module (#10)."""
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    builder = _FILLER_TEMPLATES[idx % len(_FILLER_TEMPLATES)]
    return builder(rng, pkg, dom, idx)


# ---------------------------------------------------------------------------
# 5 Task Family Builders (with hardened discriminating F2P tests, #11)
# ---------------------------------------------------------------------------

def _build_cross_file_bugfix(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    route_name = f"{dom}_primary"
    scale_num = rng.choice([3, 5, 7, 9])
    scale_den = rng.choice([2, 4, 8])
    bias = rng.randint(11, 47)
    min_cap = rng.randint(20, 60)
    max_cap = min_cap + rng.randint(200, 600)

    leg_num = scale_num + 2
    leg_den = scale_den * 2
    leg_bias = bias + 17
    leg_max = max_cap + 123

    config_file = f'''"""Live unit conversion constants for `{pkg}`."""

UNIT_NUMERATOR: int = {scale_num}
UNIT_DENOMINATOR: int = {scale_den}
CLAMP_MIN: int = {min_cap}
CLAMP_MAX: int = {max_cap}
'''
    registry_file = f'''"""Active route calibration registry."""

ROUTE_OFFSETS: dict[str, int] = {{
    "{route_name}": {bias},
    "{dom}_backup": {bias + 9},
}}


def get_route_offset(route: str) -> int:
    if route not in ROUTE_OFFSETS:
        raise KeyError(f"Unknown route: {{route}}")
    return ROUTE_OFFSETS[route]
'''
    spec_file = f'''"""Authoritative arithmetic specification for `{pkg}.engine.calculator`.

SPECIFICATION INVARIANT (LIVE):
  1. Look up `offset = get_route_offset(route)` from `{pkg}.registry.routes`.
  2. Convert raw reading `raw` using integer floor scaling BEFORE adding offset:
       `scaled = (raw * UNIT_NUMERATOR) // UNIT_DENOMINATOR + offset`
  3. Clamp `scaled` inclusively into `[CLAMP_MIN, CLAMP_MAX]`.
  4. Ignore `{pkg}.legacy.*` modules; they contain superseded v1 constants.
"""

SPEC_VERSION: str = "2.1-live"
'''
    buggy_engine = f'''"""Production reading calculator."""

from {pkg}.config.units import CLAMP_MAX, CLAMP_MIN, UNIT_DENOMINATOR, UNIT_NUMERATOR
from {pkg}.registry.routes import get_route_offset


def normalize_tag(tag: str) -> str:
    """Stable helper covered by P2P tests."""
    return tag.strip().lower().replace(" ", "_")


def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    # BUG: applies wrong divisor (1) and omits offset & clamping!
    return raw * UNIT_NUMERATOR
'''
    legacy_distractor_cfg = f'''"""LEGACY v1 unit conversion constants (DEPRECATED - DO NOT USE)."""

UNIT_NUMERATOR: int = {leg_num}
UNIT_DENOMINATOR: int = {leg_den}
CLAMP_MIN: int = {min_cap - 10}
CLAMP_MAX: int = {leg_max}
'''
    legacy_distractor_reg = f'''"""LEGACY v1 route offsets (DEPRECATED - DO NOT USE)."""

ROUTE_OFFSETS: dict[str, int] = {{
    "{route_name}": {leg_bias},
}}
'''

    golden_patch = f'''FILE: {pkg}/engine/calculator.py
<<<<<<< SEARCH
def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    # BUG: applies wrong divisor (1) and omits offset & clamping!
    return raw * UNIT_NUMERATOR
=======
def calibrate_reading(raw: int, route: str) -> int:
    """Compute calibrated integer reading according to `{pkg}.specs.rules`."""
    offset = get_route_offset(route)
    scaled = (raw * UNIT_NUMERATOR) // UNIT_DENOMINATOR + offset
    return max(CLAMP_MIN, min(CLAMP_MAX, scaled))
>>>>>>> REPLACE
'''

    hidden_tests = f'''import pytest
from {pkg}.engine.calculator import calibrate_reading, normalize_tag


def test_p2p_normalize_tag():
    assert normalize_tag("  Alpha Beta ") == "alpha_beta"
    assert normalize_tag("X") == "x"


def test_f2p_calibrate_interior():
    expected = max({min_cap}, min({max_cap}, (100 * {scale_num}) // {scale_den} + {bias}))
    assert calibrate_reading(100, "{route_name}") == expected


def test_f2p_calibrate_clamps():
    assert calibrate_reading(-5000, "{route_name}") == {min_cap}
    assert calibrate_reading(500000, "{route_name}") == {max_cap}


def test_f2p_unknown_route_raises():
    with pytest.raises(KeyError):
        calibrate_reading(10, "nonexistent_route")
'''

    issue = (
        f"Issue: `calibrate_reading(raw, route)` in `{pkg}/engine/calculator.py` produces wrong "
        f"calibrated readings and ignores route offsets and clamping.\n"
        f"Fix `calibrate_reading` so it follows the active specification in `{pkg}/specs/rules.py` "
        f"using the live config and route registry (do NOT use legacy modules). Keep `normalize_tag` working."
    )

    return {
        "needles": [
            (0.11, f"{pkg}/config/units.py", config_file),
            (0.44, f"{pkg}/registry/routes.py", registry_file),
            (0.77, f"{pkg}/specs/rules.py", spec_file),
            (0.91, f"{pkg}/engine/calculator.py", buggy_engine),
        ],
        "distractors": [
            (0.27, f"{pkg}/legacy/units_v1.py", legacy_distractor_cfg),
            (0.61, f"{pkg}/legacy/routes_v1.py", legacy_distractor_reg),
        ],
        "issue": issue,
        "golden_patch": golden_patch,
        "hidden_tests": hidden_tests,
        "target_file": f"{pkg}/engine/calculator.py",
    }


def _build_subclass_invariants(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    max_batch = rng.randint(3, 6)
    seq_start = rng.randint(100, 500)
    min_weight = rng.randint(1, 5)

    leg_batch = max_batch + 4
    leg_seq = seq_start + 50

    base_file = f'''"""Abstract adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseLedgerAdapter(ABC):
    @abstractmethod
    def submit(self, item_id: str, weight: int) -> int:
        """Accept an item and return its assigned monotonic sequence number."""

    @abstractmethod
    def drain_batch(self) -> list[tuple[int, str, int]]:
        """Drain the global top MAX_BATCH items sorted by (-weight, item_id, seq)."""
'''
    limits_file = f'''"""Live ledger adapter configuration constants."""

MAX_BATCH: int = {max_batch}
SEQ_START: int = {seq_start}
MIN_WEIGHT: int = {min_weight}
'''
    spec_file = f'''"""Authoritative subclass invariants for `{pkg}.engine.adapter.LiveLedgerAdapter`.

INVARIANTS (LIVE):
  1. Sequence numbers begin at `SEQ_START` (first accepted item gets `SEQ_START`,
     second gets `SEQ_START + 1`, etc.).
  2. `submit(item_id, weight)` must raise `ValueError` if `weight < MIN_WEIGHT` or
     `not item_id.strip()`.
  3. `drain_batch()` globally sorts ALL currently buffered entries by
     `(-weight, item_id, seq)`, pops and returns the top `MAX_BATCH` tuples
     `(seq, item_id, weight)`, and keeps the remaining lower-priority items buffered
     for subsequent drains.
"""

ADAPTER_DOMAIN: str = "{dom}"
'''
    adapter_file = f'''"""Concrete ledger adapter implementation."""

from __future__ import annotations

from {pkg}.config.limits import MAX_BATCH, MIN_WEIGHT, SEQ_START
from {pkg}.core.base import BaseLedgerAdapter


def format_ledger_id(raw: str) -> str:
    """Stable helper covered by P2P tests."""
    return f"{dom}:{{raw.strip().upper()}}"


class LiveLedgerAdapter(BaseLedgerAdapter):
    def __init__(self) -> None:
        self._next_seq = 0
        self._items: list[tuple[int, str, int]] = []

    def submit(self, item_id: str, weight: int) -> int:
        raise NotImplementedError("Implement submit according to specs/invariants.py")

    def drain_batch(self) -> list[tuple[int, str, int]]:
        raise NotImplementedError("Implement drain_batch according to specs/invariants.py")
'''
    legacy_limits = f'''"""LEGACY v1 limits (DEPRECATED - DO NOT USE)."""

MAX_BATCH: int = {leg_batch}
SEQ_START: int = {leg_seq}
MIN_WEIGHT: int = 0
'''

    golden_patch = f'''FILE: {pkg}/engine/adapter.py
<<<<<<< SEARCH
class LiveLedgerAdapter(BaseLedgerAdapter):
    def __init__(self) -> None:
        self._next_seq = 0
        self._items: list[tuple[int, str, int]] = []

    def submit(self, item_id: str, weight: int) -> int:
        raise NotImplementedError("Implement submit according to specs/invariants.py")

    def drain_batch(self) -> list[tuple[int, str, int]]:
        raise NotImplementedError("Implement drain_batch according to specs/invariants.py")
=======
class LiveLedgerAdapter(BaseLedgerAdapter):
    def __init__(self) -> None:
        self._next_seq = SEQ_START
        self._items: list[tuple[int, str, int]] = []

    def submit(self, item_id: str, weight: int) -> int:
        if not item_id or not item_id.strip():
            raise ValueError("item_id must be non-empty")
        if weight < MIN_WEIGHT:
            raise ValueError(f"weight {{weight}} below MIN_WEIGHT {{MIN_WEIGHT}}")
        seq = self._next_seq
        self._next_seq += 1
        self._items.append((seq, item_id, weight))
        return seq

    def drain_batch(self) -> list[tuple[int, str, int]]:
        ordered = sorted(self._items, key=lambda rec: (-rec[2], rec[1], rec[0]))
        taken = ordered[:MAX_BATCH]
        self._items = ordered[MAX_BATCH:]
        return taken
>>>>>>> REPLACE
'''

    # Hardened F2P (#11): submit low-weight items FIRST and high-weight items LAST,
    # then assert the FIRST drain_batch() returns the exact global top MAX_BATCH items!
    # A buggy FIFO-slice-then-sort implementation fails immediately.
    hidden_tests = f'''import pytest
from {pkg}.engine.adapter import LiveLedgerAdapter, format_ledger_id


def test_p2p_format_ledger_id():
    assert format_ledger_id("  abc ") == "{dom}:ABC"


def test_f2p_seq_and_validation():
    ad = LiveLedgerAdapter()
    assert ad.submit("b", {min_weight}) == {seq_start}
    assert ad.submit("a", {min_weight + 2}) == {seq_start + 1}
    with pytest.raises(ValueError):
        ad.submit("bad", {min_weight - 1})
    with pytest.raises(ValueError):
        ad.submit("   ", {min_weight + 1})


def test_f2p_global_top_k_before_full_drain():
    ad = LiveLedgerAdapter()
    submitted = []
    # Submit low-weight items FIRST, then highest-weight items LAST so FIFO+sort fails!
    n_low = 3
    for i in range(n_low):
        w = {min_weight}
        seq = ad.submit(f"low_{{i:02d}}", w)
        submitted.append((seq, f"low_{{i:02d}}", w))
    for i in range({max_batch}):
        w = {min_weight} + 10 + (i % 2)
        seq = ad.submit(f"high_{{i:02d}}", w)
        submitted.append((seq, f"high_{{i:02d}}", w))

    expected_all = sorted(submitted, key=lambda r: (-r[2], r[1], r[0]))
    first = ad.drain_batch()
    assert len(first) == {max_batch}
    # Must contain the exact global top MAX_BATCH items on the very first drain!
    assert first == expected_all[:{max_batch}]
    second = ad.drain_batch()
    assert second == expected_all[{max_batch}:]
    assert ad.drain_batch() == []
'''

    issue = (
        f"Issue: Complete `LiveLedgerAdapter` in `{pkg}/engine/adapter.py` so it subclasses "
        f"`BaseLedgerAdapter` and satisfies every live invariant defined in `{pkg}/specs/invariants.py` "
        f"and `{pkg}/config/limits.py` (ignoring deprecated files under `{pkg}/legacy/`)."
    )
    return {
        "needles": [
            (0.10, f"{pkg}/core/base.py", base_file),
            (0.42, f"{pkg}/config/limits.py", limits_file),
            (0.75, f"{pkg}/specs/invariants.py", spec_file),
            (0.90, f"{pkg}/engine/adapter.py", adapter_file),
        ],
        "distractors": [
            (0.28, f"{pkg}/legacy/limits_v1.py", legacy_limits),
        ],
        "issue": issue,
        "golden_patch": golden_patch,
        "hidden_tests": hidden_tests,
        "target_file": f"{pkg}/engine/adapter.py",
    }


def _build_rename_refactor(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    old_fn = f"compute_{dom}_raw"
    new_fn = f"compute_{dom}_v2"
    default_mult = rng.randint(2, 7)
    leg_mult = default_mult + 10

    scaling_file = f'''"""Live metric scaling factor."""

METRIC_MULTIPLIER: int = {default_mult}
'''
    metrics_file = f'''"""Core metric computation."""

from {pkg}.config.scaling import METRIC_MULTIPLIER


def metric_banner() -> str:
    """Stable helper covered by P2P tests."""
    return "{pkg}:{dom}:metrics"


def {old_fn}(value: int) -> int:
    return value * 1
'''
    svc_a = f'''"""Alpha service consumer."""

from {pkg}.core.metrics import {old_fn}


def alpha_report(x: int) -> int:
    return {old_fn}(x) + 1
'''
    svc_b = f'''"""Beta service consumer."""

from {pkg}.core.metrics import {old_fn}


def beta_report(x: int) -> int:
    return {old_fn}(x) + 2
'''
    svc_c = f'''"""Gamma service consumer."""

from {pkg}.core.metrics import {old_fn}


def gamma_report(x: int) -> int:
    return {old_fn}(x) + 3
'''
    legacy_metrics = f'''"""LEGACY metric module (DEPRECATED - DO NOT MODIFY)."""

METRIC_MULTIPLIER: int = {leg_mult}


def {old_fn}_legacy(value: int) -> int:
    return value * METRIC_MULTIPLIER
'''

    golden_patch = f'''FILE: {pkg}/core/metrics.py
<<<<<<< SEARCH
def {old_fn}(value: int) -> int:
    return value * 1
=======
def {new_fn}(value: int, multiplier: int = METRIC_MULTIPLIER) -> int:
    return value * multiplier
>>>>>>> REPLACE

FILE: {pkg}/services/alpha.py
<<<<<<< SEARCH
from {pkg}.core.metrics import {old_fn}


def alpha_report(x: int) -> int:
    return {old_fn}(x) + 1
=======
from {pkg}.core.metrics import {new_fn}


def alpha_report(x: int) -> int:
    return {new_fn}(x) + 1
>>>>>>> REPLACE

FILE: {pkg}/services/beta.py
<<<<<<< SEARCH
from {pkg}.core.metrics import {old_fn}


def beta_report(x: int) -> int:
    return {old_fn}(x) + 2
=======
from {pkg}.core.metrics import {new_fn}


def beta_report(x: int) -> int:
    return {new_fn}(x) + 2
>>>>>>> REPLACE

FILE: {pkg}/services/gamma.py
<<<<<<< SEARCH
from {pkg}.core.metrics import {old_fn}


def gamma_report(x: int) -> int:
    return {old_fn}(x) + 3
=======
from {pkg}.core.metrics import {new_fn}


def gamma_report(x: int) -> int:
    return {new_fn}(x) + 3
>>>>>>> REPLACE
'''

    hidden_tests = f'''import {pkg}.core.metrics as metrics_mod
from {pkg}.services.alpha import alpha_report
from {pkg}.services.beta import beta_report
from {pkg}.services.gamma import gamma_report
from {pkg}.legacy.metrics_old import {old_fn}_legacy


def test_p2p_banner_and_legacy_untouched():
    assert metrics_mod.metric_banner() == "{pkg}:{dom}:metrics"
    assert {old_fn}_legacy(2) == 2 * {leg_mult}


def test_f2p_symbol_renamed():
    assert hasattr(metrics_mod, "{new_fn}")
    assert not hasattr(metrics_mod, "{old_fn}")
    fn = getattr(metrics_mod, "{new_fn}")
    assert fn(5) == 5 * {default_mult}
    assert fn(5, multiplier=3) == 15


def test_f2p_all_call_sites_updated():
    assert alpha_report(4) == 4 * {default_mult} + 1
    assert beta_report(4) == 4 * {default_mult} + 2
    assert gamma_report(4) == 4 * {default_mult} + 3
'''

    issue = (
        f"Issue: Rename `{old_fn}` in `{pkg}/core/metrics.py` to `{new_fn}(value: int, multiplier: int = METRIC_MULTIPLIER) -> int` "
        f"returning `value * multiplier` (using live `METRIC_MULTIPLIER` from `{pkg}/config/scaling.py`), "
        f"and update ALL live service call sites across the repository (`alpha.py`, `beta.py`, `gamma.py`). "
        f"Do not break `{pkg}/legacy/metrics_old.py` or `metric_banner()`."
    )
    return {
        "needles": [
            (0.08, f"{pkg}/config/scaling.py", scaling_file),
            (0.24, f"{pkg}/core/metrics.py", metrics_file),
            (0.46, f"{pkg}/services/alpha.py", svc_a),
            (0.68, f"{pkg}/services/beta.py", svc_b),
            (0.88, f"{pkg}/services/gamma.py", svc_c),
        ],
        "distractors": [
            (0.35, f"{pkg}/legacy/metrics_old.py", legacy_metrics),
        ],
        "issue": issue,
        "golden_patch": golden_patch,
        "hidden_tests": hidden_tests,
        "target_file": f"{pkg}/core/metrics.py",
    }


def _build_policy_impl(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    priority_boost = rng.randint(3, 12)
    base_backoff = rng.choice([5, 10, 15, 20])
    max_backoff = base_backoff * rng.choice([8, 12, 16])

    leg_boost = priority_boost + 11
    leg_base = base_backoff + 7

    quota_file = f'''"""Live scheduler quota constants."""

PRIORITY_BOOST: int = {priority_boost}
BASE_BACKOFF_MS: int = {base_backoff}
MAX_BACKOFF_MS: int = {max_backoff}
'''
    tiebreak_spec = f'''"""Tie-break specification for `{pkg}.engine.scheduler`.

LIVE TIE-BREAK RULE:
  Each candidate is a dict `{{"req_id": str, "priority": int, "cost": int, "vip": bool}}`.
  Effective priority is `priority + PRIORITY_BOOST` if `vip` is True else `priority`.
  Choose the single candidate minimizing `(-effective_priority, cost, req_id)`.
  Raise `ValueError` if the candidate list is empty.
"""

TIEBREAK_POLICY: str = "{dom}_deterministic_v2"
'''
    backoff_spec = f'''"""Backoff specification for `{pkg}.engine.scheduler`.

LIVE BACKOFF RULE:
  For non-negative integer `attempt`:
    `delay_ms = min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * (2 ** attempt))`
  Raise `ValueError` if `attempt < 0`.
"""

BACKOFF_POLICY: str = "{dom}_exp_cap_v2"
'''
    scheduler_file = f'''"""Production policy scheduler."""

from __future__ import annotations

from typing import Any

from {pkg}.config.quota import BASE_BACKOFF_MS, MAX_BACKOFF_MS, PRIORITY_BOOST


def estimate_load(costs: list[int]) -> int:
    """Stable helper covered by P2P tests."""
    return sum(max(0, c) for c in costs)


def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.tiebreak`."""
    raise NotImplementedError("Implement select_next")


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.backoff`."""
    raise NotImplementedError("Implement compute_backoff")
'''
    legacy_quota = f'''"""LEGACY v1 quota constants (DEPRECATED - DO NOT USE)."""

PRIORITY_BOOST: int = {leg_boost}
BASE_BACKOFF_MS: int = {leg_base}
MAX_BACKOFF_MS: int = {max_backoff * 3}
'''

    golden_patch = f'''FILE: {pkg}/engine/scheduler.py
<<<<<<< SEARCH
def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.tiebreak`."""
    raise NotImplementedError("Implement select_next")


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.backoff`."""
    raise NotImplementedError("Implement compute_backoff")
=======
def select_next(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the next request according to `{pkg}.specs.tiebreak`."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    def _key(c: dict[str, Any]) -> tuple[int, int, str]:
        eff = int(c["priority"]) + (PRIORITY_BOOST if c.get("vip") else 0)
        return (-eff, int(c["cost"]), str(c["req_id"]))

    return min(candidates, key=_key)


def compute_backoff(attempt: int) -> int:
    """Compute retry delay in ms according to `{pkg}.specs.backoff`."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    return min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * (2 ** attempt))
>>>>>>> REPLACE
'''

    # Hardened F2P (#11): explicitly discriminates live PRIORITY_BOOST vs legacy PRIORITY_BOOST (boost + 11)
    # AND discriminates against ignoring VIP boost!
    hidden_tests = f'''import pytest
from {pkg}.engine.scheduler import compute_backoff, estimate_load, select_next


def test_p2p_estimate_load():
    assert estimate_load([3, -2, 5]) == 8
    assert estimate_load([]) == 0


def test_f2p_select_next_discriminates_live_vs_legacy_boost():
    # Live boost = {priority_boost}; Legacy boost = {leg_boost} (+11 higher).
    # Non-VIP has priority = 10 + {priority_boost} + 5 => effective = 10 + {priority_boost} + 5.
    # VIP has priority = 10 => under LIVE boost effective = 10 + {priority_boost} (loses to non-VIP!),
    # whereas under LEGACY boost effective = 10 + {leg_boost} (would wrongly win!).
    disc_cands = [
        {{"req_id": "non_vip_win", "priority": 10 + {priority_boost} + 5, "cost": 2, "vip": False}},
        {{"req_id": "vip_legacy_trap", "priority": 10, "cost": 2, "vip": True}},
    ]
    assert select_next(disc_cands)["req_id"] == "non_vip_win"

    # Also verify VIP actually beats a slightly lower non-VIP (catches ignoring VIP boost)
    vip_wins = [
        {{"req_id": "non_vip_lo", "priority": 10 + {priority_boost} - 1, "cost": 1, "vip": False}},
        {{"req_id": "vip_live_win", "priority": 10, "cost": 5, "vip": True}},
    ]
    assert select_next(vip_wins)["req_id"] == "vip_live_win"

    # Tie-break on cost then req_id
    tied = [
        {{"req_id": "req_2", "priority": 5, "cost": 4, "vip": False}},
        {{"req_id": "req_1", "priority": 5, "cost": 4, "vip": False}},
        {{"req_id": "req_3", "priority": 5, "cost": 2, "vip": False}},
    ]
    assert select_next(tied)["req_id"] == "req_3"
    assert select_next(tied[:2])["req_id"] == "req_1"
    with pytest.raises(ValueError):
        select_next([])


def test_f2p_compute_backoff():
    assert compute_backoff(0) == {base_backoff}
    assert compute_backoff(2) == min({max_backoff}, {base_backoff} * 4)
    assert compute_backoff(20) == {max_backoff}
    with pytest.raises(ValueError):
        compute_backoff(-1)
'''

    issue = (
        f"Issue: Implement `select_next` and `compute_backoff` in `{pkg}/engine/scheduler.py` "
        f"strictly following the live policy specs in `{pkg}/specs/tiebreak.py`, `{pkg}/specs/backoff.py`, "
        f"and `{pkg}/config/quota.py`. Do not use deprecated `{pkg}/legacy/` constants."
    )
    return {
        "needles": [
            (0.12, f"{pkg}/config/quota.py", quota_file),
            (0.45, f"{pkg}/specs/tiebreak.py", tiebreak_spec),
            (0.76, f"{pkg}/specs/backoff.py", backoff_spec),
            (0.91, f"{pkg}/engine/scheduler.py", scheduler_file),
        ],
        "distractors": [
            (0.30, f"{pkg}/legacy/quota_v1.py", legacy_quota),
        ],
        "issue": issue,
        "golden_patch": golden_patch,
        "hidden_tests": hidden_tests,
        "target_file": f"{pkg}/engine/scheduler.py",
    }


def _build_error_code_mapping(rng: random.Random, split: str) -> dict[str, Any]:
    pkg = _split_pkg_name(split)
    dom = rng.choice(_split_domains(split))
    c_net = rng.randint(1001, 1499)
    c_io = rng.randint(2001, 2499)
    c_auth = rng.randint(3001, 3499)
    fallback_code = 9999

    net_file = f'''"""Live network error table."""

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
    policy_file = f'''"""Authoritative error translation policy.

LIVE POLICY:
  - Combine `NET_ERRORS`, `IO_ERRORS`, and `AUTH_ERRORS` into one unified lookup.
  - `translate_error(name)` returns `(code, severity)`; unknown names return
    `({fallback_code}, "UNKNOWN")`.
  - `highest_severity(names)` returns the highest severity present using precedence:
    `CRITICAL > ERROR > WARN > UNKNOWN` (return `"UNKNOWN"` if `names` is empty).
"""

FALLBACK_CODE: int = {fallback_code}
'''
    translator_file = f'''"""Production error translator."""

from __future__ import annotations

from {pkg}.errors.auth_codes import AUTH_ERRORS
from {pkg}.errors.io_codes import IO_ERRORS
from {pkg}.errors.net_codes import NET_ERRORS
from {pkg}.specs.error_policy import FALLBACK_CODE


def format_audit_line(name: str, code: int) -> str:
    """Stable helper covered by P2P tests."""
    return f"[AUDIT] {{name}}={{code}}"


def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    # BUG: only checks NET_ERRORS and uses wrong fallback
    return NET_ERRORS.get(name, (0, "NONE"))


def highest_severity(names: list[str]) -> str:
    """Return the highest severity across all named errors."""
    raise NotImplementedError("Implement highest_severity")
'''
    legacy_errors = f'''"""LEGACY v1 error codes (DEPRECATED - DO NOT USE)."""

NET_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_TIMEOUT": ({c_net + 500}, "CRITICAL"),
}}
IO_ERRORS: dict[str, tuple[int, str]] = {{
    "{dom}_DISK_FULL": ({c_io + 500}, "WARN"),
}}
'''

    golden_patch = f'''FILE: {pkg}/engine/translator.py
<<<<<<< SEARCH
def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    # BUG: only checks NET_ERRORS and uses wrong fallback
    return NET_ERRORS.get(name, (0, "NONE"))


def highest_severity(names: list[str]) -> str:
    """Return the highest severity across all named errors."""
    raise NotImplementedError("Implement highest_severity")
=======
_ALL_ERRORS: dict[str, tuple[int, str]] = {{**NET_ERRORS, **IO_ERRORS, **AUTH_ERRORS}}
_SEV_RANK: dict[str, int] = {{"UNKNOWN": 0, "WARN": 1, "ERROR": 2, "CRITICAL": 3}}


def translate_error(name: str) -> tuple[int, str]:
    """Translate error name across all live error tables."""
    return _ALL_ERRORS.get(name, (FALLBACK_CODE, "UNKNOWN"))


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

    hidden_tests = f'''from {pkg}.engine.translator import format_audit_line, highest_severity, translate_error


def test_p2p_format_audit_line():
    assert format_audit_line("X", 42) == "[AUDIT] X=42"


def test_f2p_translate_all_tables_and_fallback():
    assert translate_error("{dom}_TIMEOUT") == ({c_net}, "WARN")
    assert translate_error("{dom}_DISK_FULL") == ({c_io}, "CRITICAL")
    assert translate_error("{dom}_TOKEN_EXPIRED") == ({c_auth}, "WARN")
    assert translate_error("UNKNOWN_XYZ") == ({fallback_code}, "UNKNOWN")


def test_f2p_highest_severity():
    assert highest_severity([]) == "UNKNOWN"
    assert highest_severity(["UNKNOWN_XYZ"]) == "UNKNOWN"
    assert highest_severity(["{dom}_TIMEOUT", "{dom}_CRC_FAIL"]) == "ERROR"
    assert highest_severity(["{dom}_TIMEOUT", "{dom}_KEY_REVOKED", "{dom}_CRC_FAIL"]) == "CRITICAL"
'''

    issue = (
        f"Issue: Fix `translate_error` and implement `highest_severity` in `{pkg}/engine/translator.py` "
        f"by assembling all live error tables (`net_codes.py`, `io_codes.py`, `auth_codes.py`) according to "
        f"`{pkg}/specs/error_policy.py` (ignore deprecated `{pkg}/legacy/` tables)."
    )
    return {
        "needles": [
            (0.10, f"{pkg}/errors/net_codes.py", net_file),
            (0.32, f"{pkg}/errors/io_codes.py", io_file),
            (0.58, f"{pkg}/errors/auth_codes.py", auth_file),
            (0.78, f"{pkg}/specs/error_policy.py", policy_file),
            (0.92, f"{pkg}/engine/translator.py", translator_file),
        ],
        "distractors": [
            (0.45, f"{pkg}/legacy/old_codes.py", legacy_errors),
        ],
        "issue": issue,
        "golden_patch": golden_patch,
        "hidden_tests": hidden_tests,
        "target_file": f"{pkg}/engine/translator.py",
    }


_FAMILY_BUILDERS = {
    "cross_file_bugfix": _build_cross_file_bugfix,
    "subclass_invariants": _build_subclass_invariants,
    "rename_refactor": _build_rename_refactor,
    "policy_impl": _build_policy_impl,
    "error_code_mapping": _build_error_code_mapping,
}


# ---------------------------------------------------------------------------
# RepoPatch-LC Instance Dataclass & Generator
# ---------------------------------------------------------------------------

@dataclass
class RepoPatchInstance:
    instance_id: str
    split: str
    family: str
    seed: int
    target_tokens: int
    actual_tokens: int
    prompt: str
    prompt_sha256: str
    template_sha256: str
    issue: str
    files: dict[str, str]
    file_order: list[str]
    needle_paths: list[str]
    distractor_paths: list[str]
    hidden_tests: str
    golden_patch: str
    max_new_tokens: int = 8192
    enable_thinking: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "split": self.split,
            "family": self.family,
            "seed": self.seed,
            "target_tokens": self.target_tokens,
            "actual_tokens": self.actual_tokens,
            "prompt_sha256": self.prompt_sha256,
            "template_sha256": self.template_sha256,
            "n_files": len(self.files),
            "needle_paths": self.needle_paths,
            "distractor_paths": self.distractor_paths,
            "max_new_tokens": self.max_new_tokens,
            "enable_thinking": self.enable_thinking,
            "metadata": self.metadata,
        }


def _ensure_init_files(files: dict[str, str]) -> dict[str, str]:
    out = dict(files)
    dirs: set[str] = set()
    for rel_path in list(files.keys()):
        parts = Path(rel_path).parts
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]))
    for d in sorted(dirs):
        init_path = f"{d}/__init__.py"
        if init_path not in out:
            out[init_path] = ""
    return out


def _format_file_block(rel_path: str, content: str) -> str:
    return f"=== FILE: {rel_path} ===\n```python\n{content.rstrip()}\n```\n\n"


def generate_repopatch_instance(
    family: str,
    target_tokens: int,
    *,
    split: str = "test",
    sample_idx: int = 0,
    seed: int = 42,
    tokenizer: Any | None = None,
    enable_thinking: bool = True,
) -> RepoPatchInstance:
    """Procedurally generate one deterministic, self-contained RepoPatch-LC instance."""
    if family not in _FAMILY_BUILDERS:
        raise ValueError(f"Unknown family {family!r}; expected one of {TASK_FAMILIES}")
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    if target_tokens < 1024:
        raise ValueError(f"target_tokens must be >= 1024, got {target_tokens}")

    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    rng = make_rng("repopatch_lc", split, family, target_tokens, sample_idx, seed)

    built = _FAMILY_BUILDERS[family](rng, split)
    needles: list[tuple[float, str, str]] = list(built["needles"])
    distractors: list[tuple[float, str, str]] = list(built["distractors"])

    header = (
        "You are a senior Python engineer fixing an issue in a multi-file repository.\n"
        "Inspect all repository files carefully. Do NOT rely on deprecated files under `legacy/`.\n\n"
    )
    footer = (
        f"\n{built['issue']}\n\n"
        "Respond with your reasoning inside `<think>...</think>` followed by one or more strict "
        "SEARCH/REPLACE blocks in this exact format (do NOT wrap blocks in markdown fences):\n"
        "FILE: relative/path/to/file.py\n"
        "<<<<<<< SEARCH\n"
        "<exact original lines>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
    )

    fixed_items = sorted(needles + distractors, key=lambda x: x[0])
    fixed_blocks = [(d, p, c, _format_file_block(p, c)) for d, p, c in fixed_items]
    fixed_tokens = sum(tok.count_tokens(blk) for _, _, _, blk in fixed_blocks)

    probe, _ = tok.apply_chat_template(header + footer, enable_thinking=enable_thinking)
    overhead_tokens = tok.count_tokens(probe)
    filler_budget = max(0, target_tokens - overhead_tokens - fixed_tokens)

    filler_modules: list[tuple[str, str, str]] = []
    acc_tokens = 0
    f_idx = 0
    while acc_tokens < filler_budget:
        rel_p, code = _make_filler_module(rng, split, f_idx)
        blk = _format_file_block(rel_p, code)
        t_len = tok.count_tokens(blk)
        if acc_tokens > 0 and acc_tokens + t_len > filler_budget + 80:
            break
        filler_modules.append((rel_p, code, blk))
        acc_tokens += t_len
        f_idx += 1

    ordered_entries: list[tuple[str, str, str]] = []
    n_fill = len(filler_modules)
    prev_cut = 0
    actual_depths: dict[str, float] = {}
    for depth, rel_p, code, blk in fixed_blocks:
        cut = int(round(n_fill * max(0.0, min(1.0, depth))))
        cut = max(prev_cut, min(n_fill, cut))
        ordered_entries.extend(filler_modules[prev_cut:cut])
        ordered_entries.append((rel_p, code, blk))
        prev_cut = cut
    ordered_entries.extend(filler_modules[prev_cut:])

    total_files = max(1, len(ordered_entries))
    needle_set = {p for _, p, _ in needles}
    for idx_f, (rp, _, _) in enumerate(ordered_entries):
        if rp in needle_set:
            actual_depths[rp] = round(idx_f / total_files, 4)

    repo_text = "".join(blk for _, _, blk in ordered_entries)
    user_prompt = header + repo_text + footer
    rendered, template_sha = tok.apply_chat_template(
        user_prompt,
        enable_thinking=enable_thinking,
    )
    prompt_ids = tok.encode(rendered, add_special_tokens=False)

    raw_files = {rp: code for rp, code, _ in ordered_entries}
    all_files = _ensure_init_files(raw_files)

    instance_id = f"repopatch_{split}_{family}_L{target_tokens}_i{sample_idx:04d}_s{seed}"
    return RepoPatchInstance(
        instance_id=instance_id,
        split=split,
        family=family,
        seed=seed,
        target_tokens=target_tokens,
        actual_tokens=len(prompt_ids),
        prompt=rendered,
        prompt_sha256=sha256_token_ids(prompt_ids),
        template_sha256=template_sha,
        issue=built["issue"],
        files=all_files,
        file_order=[rp for rp, _, _ in ordered_entries],
        needle_paths=[p for _, p, _ in needles],
        distractor_paths=[p for _, p, _ in distractors],
        hidden_tests=built["hidden_tests"],
        golden_patch=built["golden_patch"],
        enable_thinking=enable_thinking,
        metadata={
            "actual_needle_depths": actual_depths,
            "n_filler_modules": len(filler_modules),
            "target_file": built["target_file"],
        },
    )


# ---------------------------------------------------------------------------
# Strict SEARCH/REPLACE patch extractor & applier (#4 & #15)
# ---------------------------------------------------------------------------

_PATCH_BLOCK_RE = re.compile(
    r"^\s*FILE:\s*(?P<path>[^\n\r]+?)\s*\r?\n"
    r"<<<<<<<\s*SEARCH\r?\n"
    r"(?P<search>.*?)\r?\n"
    r"=======\r?\n"
    r"(?P<replace>.*?)\r?\n"
    r">>>>>>>\s*REPLACE\s*$",
    re.MULTILINE | re.DOTALL,
)

# Optional diagnostic detector for fenced blocks wrapping SEARCH/REPLACE (#15)
_FENCED_PATCH_RE = re.compile(
    r"^\s*FILE:\s*[^\n\r]+?\s*\r?\n\s*```[^\n\r]*\r?\n\s*<<<<<<<\s*SEARCH",
    re.MULTILINE,
)

_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)


@dataclass
class PatchBlock:
    path: str
    search: str
    replace: str


@dataclass
class ThinkStats:
    has_open_think: bool
    has_closed_think: bool
    truncated: bool
    think_chars: int
    think_tokens: int
    finish_reason: str | None = None


@dataclass
class PatchApplyResult:
    applied: bool
    num_blocks: int
    edited_files: list[str]
    error: str | None
    patched_files: dict[str, str]
    think_stats: ThinkStats


def extract_think_and_patches(
    response_text: str,
    *,
    enable_thinking: bool = False,
    finish_reason: str | None = None,
    tokenizer: Any | None = None,
) -> tuple[list[PatchBlock], ThinkStats]:
    """Strip `<think>` reasoning (including pre-filled `<think>` templates) and extract patches (#4).

    Rules:
      - If `</think>` appears anywhere in `response_text`, split on the LAST `</think>`
        even when no opening `<think>` appeared in the output (pre-filled chat template).
        Draft blocks inside reasoning are never extracted.
      - If `<think>` appears with no `</think>`, flag `truncated=True` and extract 0 blocks.
      - If `enable_thinking=True` and no `</think>` appears, flag `truncated=True` and
        extract 0 blocks.
      - If `finish_reason == "length"`, always flag `truncated=True`.
    """
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    text = response_text or ""

    has_open = bool(_OPEN_THINK_RE.search(text))
    close_matches = list(_CLOSE_THINK_RE.finditer(text))
    has_closed = len(close_matches) > 0
    truncated = finish_reason == "length"

    if has_closed:
        last_close = close_matches[-1]
        raw_think = text[: last_close.start()]
        think_body = _OPEN_THINK_RE.sub("", raw_think).strip()
        after_think = text[last_close.end() :]
    elif has_open or enable_thinking:
        raw_think = _OPEN_THINK_RE.sub("", text, count=1).strip() if has_open else text
        think_body = raw_think
        after_think = ""
        truncated = True
    else:
        think_body = ""
        after_think = text

    blocks: list[PatchBlock] = []
    for m in _PATCH_BLOCK_RE.finditer(after_think):
        raw_path = m.group("path").strip().strip("`\"'")
        blocks.append(
            PatchBlock(
                path=raw_path,
                search=m.group("search"),
                replace=m.group("replace"),
            )
        )

    t_stats = ThinkStats(
        has_open_think=has_open or (enable_thinking and (has_closed or bool(think_body))),
        has_closed_think=has_closed,
        truncated=truncated,
        think_chars=len(think_body),
        think_tokens=tok.count_tokens(think_body) if think_body else 0,
        finish_reason=finish_reason,
    )
    return blocks, t_stats


def _normalize_and_validate_rel_path(rel_path: str) -> str | None:
    """Normalize `./` relative paths while strictly rejecting traversal, abs paths, and `tests/` (#15)."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return None
    raw_parts = rel_path.split("/")
    if any(p == ".." for p in raw_parts):
        return None
    norm = posixpath.normpath(rel_path)
    if norm in ("", ".", "..") or norm.startswith("/") or norm.startswith("../"):
        return None
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    if parts[0] == "tests" or parts[0].startswith("."):
        return None
    return norm


def apply_search_replace_patch(
    repo_files: dict[str, str],
    response_text: str,
    *,
    enable_thinking: bool = False,
    finish_reason: str | None = None,
    tokenizer: Any | None = None,
) -> PatchApplyResult:
    """Strictly parse and apply SEARCH/REPLACE blocks onto an in-memory copy of `repo_files`."""
    blocks, t_stats = extract_think_and_patches(
        response_text,
        enable_thinking=enable_thinking,
        finish_reason=finish_reason,
        tokenizer=tokenizer,
    )
    patched = dict(repo_files)

    if t_stats.truncated and not blocks:
        err = "truncated_finish_length" if finish_reason == "length" else "unclosed_think_block"
        return PatchApplyResult(
            applied=False,
            num_blocks=0,
            edited_files=[],
            error=err,
            patched_files=patched,
            think_stats=t_stats,
        )
    if not blocks:
        # Distinguish fenced SEARCH/REPLACE blocks for clean diagnostics (#15)
        after = response_text
        close_matches = list(_CLOSE_THINK_RE.finditer(response_text or ""))
        if close_matches:
            after = response_text[close_matches[-1].end() :]
        err = "fenced_search_replace_block" if _FENCED_PATCH_RE.search(after or "") else "no_patch_blocks_found"
        return PatchApplyResult(
            applied=False,
            num_blocks=0,
            edited_files=[],
            error=err,
            patched_files=patched,
            think_stats=t_stats,
        )

    edited: list[str] = []
    for blk in blocks:
        norm_path = _normalize_and_validate_rel_path(blk.path)
        if norm_path is None:
            return PatchApplyResult(
                applied=False,
                num_blocks=len(blocks),
                edited_files=edited,
                error=f"unsafe_or_forbidden_path:{blk.path}",
                patched_files=dict(repo_files),
                think_stats=t_stats,
            )
        if norm_path not in patched:
            return PatchApplyResult(
                applied=False,
                num_blocks=len(blocks),
                edited_files=edited,
                error=f"target_file_not_found:{norm_path}",
                patched_files=dict(repo_files),
                think_stats=t_stats,
            )
        content = patched[norm_path]
        count = content.count(blk.search)
        if count == 0:
            return PatchApplyResult(
                applied=False,
                num_blocks=len(blocks),
                edited_files=edited,
                error=f"search_not_found:{norm_path}",
                patched_files=dict(repo_files),
                think_stats=t_stats,
            )
        if count > 1:
            return PatchApplyResult(
                applied=False,
                num_blocks=len(blocks),
                edited_files=edited,
                error=f"ambiguous_search_match:{norm_path}",
                patched_files=dict(repo_files),
                think_stats=t_stats,
            )
        patched[norm_path] = content.replace(blk.search, blk.replace, 1)
        if norm_path not in edited:
            edited.append(norm_path)

    return PatchApplyResult(
        applied=True,
        num_blocks=len(blocks),
        edited_files=edited,
        error=None,
        patched_files=patched,
        think_stats=t_stats,
    )


# ---------------------------------------------------------------------------
# Hardened Offline Sandboxed Pytest Grader (#9)
# ---------------------------------------------------------------------------

_NETBLOCK_SITECUSTOMIZE = '''"""Offline sandbox guard: blocks outbound network sockets during RepoPatch-LC grading."""
import socket

def _blocked(*args, **kwargs):
    raise PermissionError("Network access is disabled inside the RepoPatch-LC offline sandbox")

socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
'''


def _can_use_unshare_netns() -> bool:
    if shutil.which("unshare") is None:
        return False
    try:
        r = subprocess.run(
            ["unshare", "-r", "-n", "true"],
            capture_output=True,
            timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


def build_sandbox_env(guard_dir: Path, repo_dir: Path, tmp_root: Path) -> dict[str, str]:
    """Build a strict allowlist-only environment for sandboxed pytest execution (#9).

    Strips all host secrets (`HF_TOKEN`, `OPENAI_API_KEY`, cloud credentials, proxies)
    and isolates `HOME`/`TMPDIR` inside `tmp_root`.
    """
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_root),
        "TMPDIR": str(tmp_root),
        "PYTHONPATH": f"{guard_dir}{os.pathsep}{repo_dir}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "OASISKV_SANDBOX_NO_NET": "1",
    }
    for k in ("LANG", "LC_ALL"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


@dataclass
class GradeResult:
    instance_id: str
    passed_all: bool
    patch_applied: bool
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_total: int
    f2p_rate: float
    p2p_rate: float
    timed_out: bool
    returncode: int
    error: str | None
    edited_files: list[str]
    think_stats: dict[str, Any]
    sandbox_mode: str = "env_allowlist+sitecustomize"
    pytest_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_junit_outcomes(xml_path: Path) -> tuple[int, int, int, int]:
    if not xml_path.exists():
        return 0, 0, 0, 0
    tree = ET.parse(xml_path)
    root = tree.getroot()
    f2p_pass = f2p_tot = p2p_pass = p2p_tot = 0
    for tc in root.iter("testcase"):
        name = tc.attrib.get("name", "")
        failed = (
            tc.find("failure") is not None
            or tc.find("error") is not None
            or tc.find("skipped") is not None
        )
        if name.startswith("test_f2p_"):
            f2p_tot += 1
            if not failed:
                f2p_pass += 1
        elif name.startswith("test_p2p_"):
            p2p_tot += 1
            if not failed:
                p2p_pass += 1
    return f2p_pass, f2p_tot, p2p_pass, p2p_tot


def grade_repopatch_response(
    instance: RepoPatchInstance,
    response_text: str,
    *,
    timeout_s: float = 60.0,
    allow_empty_eval: bool = False,
    enable_thinking: bool | None = None,
    finish_reason: str | None = None,
    use_netns: bool = False,
    tokenizer: Any | None = None,
) -> GradeResult:
    """Apply patch and run hidden pytest suite in a hardened offline temporary sandbox (#9).

    Args:
        enable_thinking: if True, requires `</think>` before patch extraction (handles
            pre-filled `<think>` templates). If None, defaults to `False` unless `<think>`
            or `</think>` appears in `response_text` (pass `enable_thinking=True` explicitly
            for thinking-mode model evaluations).
        finish_reason: optional engine finish reason (`"length"` flags truncation).
        use_netns: if True and `unshare -r -n` is permitted by the kernel, runs pytest inside
            an isolated network namespace with zero network interfaces.
    """
    eff_thinking = bool(enable_thinking) if enable_thinking is not None else False
    if allow_empty_eval and not (response_text or "").strip():
        files_to_run = dict(instance.files)
        patch_applied = False
        edited_files: list[str] = []
        apply_err: str | None = "empty_patch"
        t_stats = ThinkStats(False, False, False, 0, 0, finish_reason=finish_reason)
    else:
        apply_res = apply_search_replace_patch(
            instance.files,
            response_text,
            enable_thinking=eff_thinking,
            finish_reason=finish_reason,
            tokenizer=tokenizer,
        )
        files_to_run = apply_res.patched_files
        patch_applied = apply_res.applied
        edited_files = apply_res.edited_files
        apply_err = apply_res.error
        t_stats = apply_res.think_stats
        if not patch_applied:
            return GradeResult(
                instance_id=instance.instance_id,
                passed_all=False,
                patch_applied=False,
                f2p_passed=0,
                f2p_total=0,
                p2p_passed=0,
                p2p_total=0,
                f2p_rate=0.0,
                p2p_rate=0.0,
                timed_out=False,
                returncode=-1,
                error=apply_err,
                edited_files=edited_files,
                think_stats=asdict(t_stats),
            )

    with tempfile.TemporaryDirectory(prefix="repopatch_lc_") as tmp:
        tmp_root = Path(tmp)
        repo_dir = tmp_root / "repo"
        guard_dir = tmp_root / "_sandbox_guard"
        repo_dir.mkdir(parents=True, exist_ok=True)
        guard_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in files_to_run.items():
            dest = repo_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        test_file = repo_dir / "tests" / "test_hidden.py"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(instance.hidden_tests, encoding="utf-8")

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
            f2p_p, f2p_t, p2p_p, p2p_t = _parse_junit_outcomes(junit_path)
            passed_all = bool(
                patch_applied
                and proc.returncode == 0
                and f2p_t > 0
                and f2p_p == f2p_t
                and p2p_p == p2p_t
            )
            return GradeResult(
                instance_id=instance.instance_id,
                passed_all=passed_all,
                patch_applied=patch_applied,
                f2p_passed=f2p_p,
                f2p_total=f2p_t,
                p2p_passed=p2p_p,
                p2p_total=p2p_t,
                f2p_rate=(f2p_p / f2p_t) if f2p_t > 0 else 0.0,
                p2p_rate=(p2p_p / p2p_t) if p2p_t > 0 else 0.0,
                timed_out=False,
                returncode=proc.returncode,
                error=None if passed_all else (apply_err or f"pytest_rc_{proc.returncode}"),
                edited_files=edited_files,
                think_stats=asdict(t_stats),
                sandbox_mode=sandbox_mode,
                pytest_output=(proc.stdout + "\n" + proc.stderr).strip()[-4000:],
            )
        except subprocess.TimeoutExpired:
            return GradeResult(
                instance_id=instance.instance_id,
                passed_all=False,
                patch_applied=patch_applied,
                f2p_passed=0,
                f2p_total=0,
                p2p_passed=0,
                p2p_total=0,
                f2p_rate=0.0,
                p2p_rate=0.0,
                timed_out=True,
                returncode=-1,
                error="pytest_timeout",
                edited_files=edited_files,
                think_stats=asdict(t_stats),
                sandbox_mode=sandbox_mode,
            )


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid pass@k arguments: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RepoPatch-LC Generator & Offline Grader")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--families", default=",".join(TASK_FAMILIES))
    ap.add_argument("--target-tokens", type=int, default=16_384)
    ap.add_argument("--n-per-family", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-netns", action="store_true")
    ap.add_argument("--verify-golden", action="store_true", help="Run sandboxed pytest on golden & empty patches")
    ap.add_argument("--output-jsonl", default="")
    args = ap.parse_args(list(argv) if argv is not None else None)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    summaries: list[dict[str, Any]] = []
    for fam in families:
        for i in range(args.n_per_family):
            inst = generate_repopatch_instance(
                fam, args.target_tokens, split=args.split, sample_idx=i, seed=args.seed
            )
            row = inst.to_summary_dict()
            if args.verify_golden:
                g_res = grade_repopatch_response(
                    inst,
                    f"<think>Plan fix.</think>\n{inst.golden_patch}",
                    enable_thinking=True,
                    use_netns=args.use_netns,
                )
                e_res = grade_repopatch_response(
                    inst, "", allow_empty_eval=True, use_netns=args.use_netns
                )
                row["golden_passed"] = g_res.passed_all
                row["empty_f2p_rate"] = e_res.f2p_rate
                row["empty_p2p_rate"] = e_res.p2p_rate
            summaries.append(row)

    if args.output_jsonl:
        write_jsonl(args.output_jsonl, summaries)
    print(json.dumps({"count": len(summaries), "instances": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
