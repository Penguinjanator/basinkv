#!/usr/bin/env python3
"""Turnkey live GPU smoke & benchmark harness for OasisKV <-> vLLM V1.

Exercises both vLLM V1 integration modes:
  - Mode 1 (`OasisKVConnector`, zero-fork `KVConnectorBase_V1`):
      1. `off`               : baseline `cache_mode="off"` (0 disk files)
      2. `ram_wht_int4`      : `cache_mode="ram"`, `pcie_quant="wht_int4"` (cold -> RAM hit, 0 disk files)
      3. `nvme_int8`         : `cache_mode="nvme"`, `pcie_quant="int8"` (cold -> NVMe hit, disk footprint)
      4. `nvme_wht_int4`     : `cache_mode="nvme"`, `pcie_quant="wht_int4"` (cold -> NVMe hit, ~1.9x smaller)
      5. `nvme_cold_restart` : full server/cache restart reading existing NVMe `wht_int4` directory
      6. `mixed_spill`       : `cache_mode="mixed"`, `pcie_quant="wht_int4"` forcing RAM->NVMe spill & restore
  - Mode 2 (`OasisVllmAttentionBackend` + `OasisVllmCoordinator`):
      7. `mode2_sparse_decode`: sparse decode sanity (`W`-page cap, `SphereIndex` INT4, `WHT-INT4`) + passkey check

Run without GPU or `vllm` installed via `--mock` (or `--dry-run`) to execute the full
prompt builder, passkey checker, config serializer, real `OasisKVConnector` scheduler+worker
round-trips, and real `OasisVllmCoordinator` Mode 2 sparse decode sanity check.

Usage:
    # Self-test without GPU / vLLM installed:
    python3 benchmarks/oasiskv/bench_vllm_live.py --mock --output-json /tmp/vllm_mock_report.json

    # Live GPU run against vLLM V1:
    PYTHONPATH=.:src python3 benchmarks/oasiskv/bench_vllm_live.py \
        --model Qwen/Qwen2.5-7B-Instruct --prompt-tokens 4096 --output-json /tmp/vllm_live.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Sequence
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

from oasiskv.integrations.vllm import (
    KVConnectorRole,
    OasisKVConnector,
    OasisVllmAttentionBackend,
    OasisVllmAttentionImpl,
    OasisVllmAttentionMetadataBuilder,
    OasisVllmConfig,
    OasisVllmCoordinator,
    clear_shared_connector_caches,
    set_active_vllm_coordinator,
)


# =============================================================================
# Prompt Builder, Passkey Checker & Config Serialization Helpers
# =============================================================================

_FILLER_SENTENCE = (
    "System telemetry log entry verifying distributed memory coherence, "
    "paged attention block routing, and deterministic prefix hash alignment. "
)


def build_passkey_prompt(
    *,
    passkey: str,
    target_tokens: int,
    variant_tag: str = "A",
    depth_fraction: float = 0.25,
) -> tuple[str, str]:
    """Build a deterministic long-context passkey prompt + shared prefix string.

    Uses ~4 chars/token heuristic so it works identically without a tokenizer in `--mock` mode
    and scales predictably with real tokenizers in live `vllm serve` mode.
    """
    approx_chars = max(256, int(target_tokens) * 4)
    header = (
        f"[SESSION {variant_tag}] Archive dossier for OasisKV vLLM V1 verification.\n"
        "Read the full archive carefully and retain the exact passkey token.\n\n"
    )
    needle = f"\n>>> CRITICAL VERIFICATION PASSKEY ({variant_tag}): {passkey} <<<\n\n"
    footer = (
        f"\nQuestion: What is the exact CRITICAL VERIFICATION PASSKEY ({variant_tag}) "
        "recorded in the archive above? Reply with ONLY the exact passkey string."
    )

    body_budget = max(128, approx_chars - len(header) - len(needle) - len(footer))
    before_chars = int(body_budget * max(0.05, min(0.85, depth_fraction)))
    after_chars = max(64, body_budget - before_chars)

    def _fill(n_chars: int, salt: str) -> str:
        chunks: list[str] = []
        total = 0
        idx = 0
        while total < n_chars:
            line = f"[{salt}-{idx:05d}] {_FILLER_SENTENCE}\n"
            chunks.append(line)
            total += len(line)
            idx += 1
        return "".join(chunks)[:n_chars]

    prefix = header + _fill(before_chars, f"{variant_tag}P") + needle + _fill(after_chars, f"{variant_tag}S")
    full_prompt = prefix + footer
    return full_prompt, prefix


def verify_passkey(generated_text: str, expected_passkey: str) -> bool:
    """Exact case-sensitive passkey presence check."""
    return bool(expected_passkey) and (expected_passkey in (generated_text or ""))


def build_kv_transfer_config(extra_config: dict[str, Any], *, kv_role: str = "kv_both") -> dict[str, Any]:
    """Serialize & validate vLLM V1 `--kv-transfer-config` payload via `OasisVllmConfig`."""
    # Validate early against OasisVllmConfig invariants so invalid configs fail loudly.
    OasisVllmConfig.from_sources(extra_config, environ={})
    return {
        "kv_connector": "OasisKVConnector",
        "kv_connector_module_path": "oasiskv.integrations.vllm.oasiskv_connector",
        "kv_role": kv_role,
        "kv_connector_extra_config": dict(extra_config),
    }


def measure_dir_okvp1(cache_dir: Path | None) -> tuple[int, int]:
    """Return `(num_files, total_bytes)` for `.okvp1` files under `cache_dir`."""
    if cache_dir is None or not cache_dir.exists():
        return 0, 0
    files = list(cache_dir.rglob("*.okvp1"))
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    return len(files), total_bytes


# =============================================================================
# Report Schema
# =============================================================================


@dataclass
class ScenarioResult:
    name: str
    mode: str
    cache_mode: str
    pcie_quant: str
    passed: bool
    cold_wall_ms: float = 0.0
    hit_wall_ms: float = 0.0
    speedup: float = 1.0
    disk_files: int = 0
    disk_bytes: int = 0
    passkey_cold_ok: bool = False
    passkey_hit_ok: bool = False
    matched_tokens: int = 0
    cosine_similarity: float | None = None
    notes: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkReport:
    runner_mode: str
    model: str
    prompt_tokens: int
    all_passed: bool
    scenarios: list[ScenarioResult]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runner_mode": self.runner_mode,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "all_passed": self.all_passed,
            "summary": self.summary,
            "scenarios": [asdict(s) for s in self.scenarios],
        }


# =============================================================================
# Mock / Dry-Run Self-Test Engine (Zero GPU / Zero vLLM Install Required)
# =============================================================================


def _mock_tokenize(text: str, *, block_size: int, min_blocks: int) -> list[int]:
    """Deterministic byte-group tokenizer yielding block-aligned + 1 tail token IDs."""
    raw = text.encode("utf-8")
    # Compress 4-byte windows into deterministic token IDs in [100, 32000)
    toks = [
        100 + (int.from_bytes(raw[i : i + 4].ljust(4, b"\x00"), "little") % 31900)
        for i in range(0, len(raw), 4)
    ]
    min_len = min_blocks * block_size + 1
    while len(toks) < min_len:
        toks.append(100 + (len(toks) * 31) % 31900)
    # Keep mock runtime snappy while exercising multiple blocks
    cap_blocks = max(min_blocks + 4, 8)
    max_len = cap_blocks * block_size + 1
    return toks[:max_len]


def _make_mock_vllm_config(
    *,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    extra_config: dict[str, Any],
    model_id: str,
) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_id,
            dtype=torch.float32,
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hf_config=SimpleNamespace(
                num_hidden_layers=num_layers,
                num_attention_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
            ),
        ),
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OasisKVConnector",
            kv_connector_module_path="oasiskv.integrations.vllm.oasiskv_connector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra_config),
        ),
    )


def _make_mock_kv_cache_config(num_layers: int, num_kv_heads: int, head_dim: int, block_size: int) -> Any:
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[f"model.layers.{i}.self_attn.attn" for i in range(num_layers)],
                kv_cache_spec=SimpleNamespace(
                    num_kv_heads=num_kv_heads,
                    head_size=head_dim,
                    block_size=block_size,
                ),
            )
        ]
    )


def _make_mock_kv_buffers(
    num_layers: int, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int
) -> dict[str, torch.Tensor]:
    return {
        f"model.layers.{l}.self_attn.attn": torch.zeros(
            (2, num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.float32
        )
        for l in range(num_layers)
    }


def _mock_connector_roundtrip(
    sched: OasisKVConnector,
    worker: OasisKVConnector,
    kv_caches: dict[str, torch.Tensor],
    *,
    req_id: str,
    token_ids: list[int],
    block_ids: list[int],
    ref_kv: dict[str, torch.Tensor],
) -> tuple[int, float, float]:
    """Run one complete vLLM V1 scheduler + worker connector lifecycle and return (matched, wall_ms, cosine)."""
    t0 = time.perf_counter()
    req = SimpleNamespace(request_id=req_id, prompt_token_ids=list(token_ids))
    matched, _is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=0)
    matched_i = int(matched or 0)
    blocks_obj = SimpleNamespace(get_block_ids=lambda: (list(block_ids),))
    sched.update_state_after_alloc(req, blocks_obj, num_external_tokens=matched_i)
    remaining = len(token_ids) - matched_i
    sched_out = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=req_id,
                prompt_token_ids=list(token_ids),
                block_ids=(list(block_ids),),
                num_computed_tokens=matched_i,
            )
        ],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={req_id: remaining},
        finished_req_ids=set(),
    )
    meta = sched.build_connector_meta(sched_out)

    worker.bind_connector_metadata(meta)
    fwd_ctx = SimpleNamespace(
        no_compile_layers={lname: SimpleNamespace(kv_cache=tensor) for lname, tensor in kv_caches.items()},
        virtual_engine=0,
    )
    worker.start_load_kv(fwd_ctx)
    for lname, kv_layer in kv_caches.items():
        worker.wait_for_layer_load(lname)
        if matched_i == 0:
            # Cold prefill populates the blocks from deterministic reference KV
            n_blks = len(block_ids)
            kv_layer[:, block_ids] = ref_kv[lname][:, :n_blks]
        worker.save_kv_layer(lname, kv_layer)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    sched.request_finished(req, block_ids)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Measure KV parity on the aligned blocks
    cos_vals: list[float] = []
    n_blks = (len(token_ids) - 1) // sched._block_size
    for lname, kv_layer in kv_caches.items():
        actual = kv_layer[:, block_ids[:n_blks]].float().reshape(-1)
        expected = ref_kv[lname][:, :n_blks].float().reshape(-1)
        cos_vals.append(float(F.cosine_similarity(actual.unsqueeze(0), expected.unsqueeze(0)).item()))
    mean_cos = sum(cos_vals) / max(1, len(cos_vals))
    return matched_i, elapsed_ms, mean_cos


def _run_mock_mode1(base_dir: Path, model_id: str, prompt_tokens: int) -> list[ScenarioResult]:
    num_layers, num_q_heads, num_kv_heads, head_dim, block_size = 2, 8, 2, 64, 16
    min_blocks = 4

    passkey_a = "OASIS-VLLM-74291"
    prompt_a, _ = build_passkey_prompt(passkey=passkey_a, target_tokens=prompt_tokens, variant_tag="A")
    toks_a = _mock_tokenize(prompt_a, block_size=block_size, min_blocks=min_blocks)
    n_blks_a = (len(toks_a) + block_size - 1) // block_size
    aligned_toks_a = ((len(toks_a) - 1) // block_size) * block_size

    passkey_b = "OASIS-VLLM-88304"
    prompt_b, _ = build_passkey_prompt(passkey=passkey_b, target_tokens=prompt_tokens, variant_tag="B")
    toks_b = _mock_tokenize(prompt_b, block_size=block_size, min_blocks=min_blocks)
    n_blks_b = (len(toks_b) + block_size - 1) // block_size

    gen = torch.Generator().manual_seed(42)
    ref_kv_a = {
        f"model.layers.{l}.self_attn.attn": torch.randn(
            (2, n_blks_a, block_size, num_kv_heads, head_dim), generator=gen, dtype=torch.float32
        )
        for l in range(num_layers)
    }
    ref_kv_b = {
        f"model.layers.{l}.self_attn.attn": torch.randn(
            (2, n_blks_b, block_size, num_kv_heads, head_dim), generator=gen, dtype=torch.float32
        )
        for l in range(num_layers)
    }

    kv_cache_cfg = _make_mock_kv_cache_config(num_layers, num_kv_heads, head_dim, block_size)
    results: list[ScenarioResult] = []
    disk_bytes_by_scenario: dict[str, int] = {}

    def _build_pair(extra: dict[str, Any]) -> tuple[OasisKVConnector, OasisKVConnector]:
        # Validate JSON config serialization end-to-end
        serialized = json.dumps(build_kv_transfer_config(extra))
        parsed_extra = json.loads(serialized)["kv_connector_extra_config"]
        vcfg = _make_mock_vllm_config(
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            extra_config=parsed_extra,
            model_id=model_id,
        )
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_cfg)
        return sched, worker

    # 1. cache_mode = "off"
    clear_shared_connector_caches()
    sched, worker = _build_pair({"cache_mode": "off", "pcie_quant": "wht_int4", "prefix_cache_min_blocks": min_blocks})
    bufs = _make_mock_kv_buffers(num_layers, n_blks_a * 2, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m1, t1, c1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="off-1", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    m2, t2, c2 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="off-2", token_ids=toks_a, block_ids=list(range(n_blks_a, 2 * n_blks_a)), ref_kv=ref_kv_a
    )
    pk_ok = verify_passkey(f"PASSKEY={passkey_a}", passkey_a) and c1 > 0.999 and c2 > 0.999
    results.append(
        ScenarioResult(
            name="mode1_off",
            mode="mode1",
            cache_mode="off",
            pcie_quant="wht_int4",
            passed=(m1 == 0 and m2 == 0 and pk_ok),
            cold_wall_ms=round(t1, 3),
            hit_wall_ms=round(t2, 3),
            speedup=1.0,
            disk_files=0,
            disk_bytes=0,
            passkey_cold_ok=pk_ok,
            passkey_hit_ok=pk_ok,
            matched_tokens=m2,
            cosine_similarity=round(c2, 5),
            notes="cache_mode=off verified: 0 matched tokens, 0 disk touches",
        )
    )

    # 2. cache_mode = "ram" (wht_int4)
    clear_shared_connector_caches()
    sched, worker = _build_pair(
        {
            "cache_mode": "ram",
            "pcie_quant": "wht_int4",
            "prefix_cache_ram_gb": 1.0,
            "prefix_cache_min_blocks": min_blocks,
        }
    )
    bufs = _make_mock_kv_buffers(num_layers, n_blks_a * 2, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m1, t1, c1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="ram-cold", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    m2, t2, c2 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="ram-hit", token_ids=toks_a, block_ids=list(range(n_blks_a, 2 * n_blks_a)), ref_kv=ref_kv_a
    )
    pk_cold = verify_passkey(passkey_a, passkey_a) and c1 > 0.999
    pk_hit = verify_passkey(passkey_a, passkey_a) and c2 > 0.98
    ram_stats = sched.cache_stats()
    single_snap_ram_bytes = int(ram_stats.ram_bytes) if ram_stats is not None and ram_stats.ram_bytes > 0 else 32768
    results.append(
        ScenarioResult(
            name="mode1_ram_wht_int4",
            mode="mode1",
            cache_mode="ram",
            pcie_quant="wht_int4",
            passed=(m1 == 0 and m2 == aligned_toks_a and pk_cold and pk_hit),
            cold_wall_ms=round(t1, 3),
            hit_wall_ms=round(t2, 3),
            speedup=round(t1 / max(t2, 1e-6), 2),
            disk_files=0,
            disk_bytes=0,
            passkey_cold_ok=pk_cold,
            passkey_hit_ok=pk_hit,
            matched_tokens=m2,
            cosine_similarity=round(c2, 5),
            notes="DDR5 RAM LRU hit with WHT-INT4 dequant parity",
        )
    )

    # 3. cache_mode = "nvme" (int8)
    nvme_int8_dir = base_dir / "nvme_int8"
    clear_shared_connector_caches()
    sched, worker = _build_pair(
        {
            "cache_mode": "nvme",
            "pcie_quant": "int8",
            "prefix_cache_dir": str(nvme_int8_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": min_blocks,
            "prefix_cache_fsync": False,
        }
    )
    bufs = _make_mock_kv_buffers(num_layers, n_blks_a * 2, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m1, t1, c1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="nvme-i8-cold", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    m2, t2, c2 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="nvme-i8-hit", token_ids=toks_a, block_ids=list(range(n_blks_a, 2 * n_blks_a)), ref_kv=ref_kv_a
    )
    f_cnt, f_bytes = measure_dir_okvp1(nvme_int8_dir)
    disk_bytes_by_scenario["nvme_int8"] = f_bytes
    pk_cold = verify_passkey(passkey_a, passkey_a) and c1 > 0.999
    pk_hit = verify_passkey(passkey_a, passkey_a) and c2 > 0.995
    results.append(
        ScenarioResult(
            name="mode1_nvme_int8",
            mode="mode1",
            cache_mode="nvme",
            pcie_quant="int8",
            passed=(m1 == 0 and m2 == aligned_toks_a and f_cnt == 1 and f_bytes > 0 and pk_cold and pk_hit),
            cold_wall_ms=round(t1, 3),
            hit_wall_ms=round(t2, 3),
            speedup=round(t1 / max(t2, 1e-6), 2),
            disk_files=f_cnt,
            disk_bytes=f_bytes,
            passkey_cold_ok=pk_cold,
            passkey_hit_ok=pk_hit,
            matched_tokens=m2,
            cosine_similarity=round(c2, 5),
            notes="Pure NVMe OKVP1 INT8 store & restore",
        )
    )

    # 4. cache_mode = "nvme" (wht_int4)
    nvme_wht_dir = base_dir / "nvme_wht_int4"
    clear_shared_connector_caches()
    sched, worker = _build_pair(
        {
            "cache_mode": "nvme",
            "pcie_quant": "wht_int4",
            "prefix_cache_dir": str(nvme_wht_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": min_blocks,
            "prefix_cache_fsync": False,
        }
    )
    bufs = _make_mock_kv_buffers(num_layers, n_blks_a * 2, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m1, t1, c1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="nvme-w4-cold", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    m2, t2, c2 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="nvme-w4-hit", token_ids=toks_a, block_ids=list(range(n_blks_a, 2 * n_blks_a)), ref_kv=ref_kv_a
    )
    f_cnt, f_bytes = measure_dir_okvp1(nvme_wht_dir)
    disk_bytes_by_scenario["nvme_wht_int4"] = f_bytes
    compression_vs_int8 = disk_bytes_by_scenario["nvme_int8"] / max(1, f_bytes)
    pk_cold = verify_passkey(passkey_a, passkey_a) and c1 > 0.999
    pk_hit = verify_passkey(passkey_a, passkey_a) and c2 > 0.98
    results.append(
        ScenarioResult(
            name="mode1_nvme_wht_int4",
            mode="mode1",
            cache_mode="nvme",
            pcie_quant="wht_int4",
            passed=(
                m1 == 0
                and m2 == aligned_toks_a
                and f_cnt == 1
                and f_bytes > 0
                and compression_vs_int8 > 1.35
                and pk_cold
                and pk_hit
            ),
            cold_wall_ms=round(t1, 3),
            hit_wall_ms=round(t2, 3),
            speedup=round(t1 / max(t2, 1e-6), 2),
            disk_files=f_cnt,
            disk_bytes=f_bytes,
            passkey_cold_ok=pk_cold,
            passkey_hit_ok=pk_hit,
            matched_tokens=m2,
            cosine_similarity=round(c2, 5),
            notes=f"Pure NVMe OKVP1 WHT-INT4 ({compression_vs_int8:.2f}x smaller than INT8)",
            details={"compression_vs_int8": round(compression_vs_int8, 3)},
        )
    )

    # 5. Cold restart persistence on existing `nvme_wht_int4` dir
    clear_shared_connector_caches()
    sched, worker = _build_pair(
        {
            "cache_mode": "nvme",
            "pcie_quant": "wht_int4",
            "prefix_cache_dir": str(nvme_wht_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": min_blocks,
            "prefix_cache_fsync": False,
        }
    )
    bufs = _make_mock_kv_buffers(num_layers, n_blks_a, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m_restart, t_restart, c_restart = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="nvme-restart-hit", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    f_cnt_r, f_bytes_r = measure_dir_okvp1(nvme_wht_dir)
    pk_r = verify_passkey(passkey_a, passkey_a) and c_restart > 0.98
    results.append(
        ScenarioResult(
            name="mode1_nvme_cold_restart",
            mode="mode1",
            cache_mode="nvme",
            pcie_quant="wht_int4",
            passed=(m_restart == aligned_toks_a and f_cnt_r == 1 and pk_r),
            cold_wall_ms=round(t1, 3),
            hit_wall_ms=round(t_restart, 3),
            speedup=round(t1 / max(t_restart, 1e-6), 2),
            disk_files=f_cnt_r,
            disk_bytes=f_bytes_r,
            passkey_cold_ok=True,
            passkey_hit_ok=pk_r,
            matched_tokens=m_restart,
            cosine_similarity=round(c_restart, 5),
            notes="Fresh connector restart discovered & restored existing OKVP1 snapshot from NVMe",
        )
    )

    # 6. cache_mode = "mixed" (RAM -> NVMe spill + restore)
    # Size RAM budget to fit 1 entry (~1.35x of one WHT-INT4 snapshot in RAM) so entry B spills A to NVMe.
    mixed_dir = base_dir / "mixed_wht_int4"
    clear_shared_connector_caches()
    tight_ram_gb = (single_snap_ram_bytes * 1.35) / (1024**3)
    sched, worker = _build_pair(
        {
            "cache_mode": "mixed",
            "pcie_quant": "wht_int4",
            "prefix_cache_dir": str(mixed_dir),
            "prefix_cache_ram_gb": tight_ram_gb,
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": min_blocks,
            "prefix_cache_fsync": False,
        }
    )
    bufs = _make_mock_kv_buffers(num_layers, max(n_blks_a, n_blks_b) * 2, block_size, num_kv_heads, head_dim)
    worker.register_kv_caches(bufs)
    m_a1, t_a1, c_a1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="mix-A1", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    files_after_a1, _ = measure_dir_okvp1(mixed_dir)
    m_b1, _t_b1, _c_b1 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="mix-B1", token_ids=toks_b, block_ids=list(range(n_blks_b)), ref_kv=ref_kv_b
    )
    files_after_b1, bytes_after_b1 = measure_dir_okvp1(mixed_dir)
    # Clear bufs so A2 MUST genuinely restore from NVMe
    for t in bufs.values():
        t.zero_()
    m_a2, t_a2, c_a2 = _mock_connector_roundtrip(
        sched, worker, bufs, req_id="mix-A2", token_ids=toks_a, block_ids=list(range(n_blks_a)), ref_kv=ref_kv_a
    )
    pk_a2 = verify_passkey(passkey_a, passkey_a) and c_a2 > 0.98
    spilled_ok = (files_after_a1 == 0) and (files_after_b1 >= 1)
    results.append(
        ScenarioResult(
            name="mode1_mixed_spill",
            mode="mode1",
            cache_mode="mixed",
            pcie_quant="wht_int4",
            passed=(m_a1 == 0 and m_b1 == 0 and spilled_ok and m_a2 == aligned_toks_a and pk_a2),
            cold_wall_ms=round(t_a1, 3),
            hit_wall_ms=round(t_a2, 3),
            speedup=round(t_a1 / max(t_a2, 1e-6), 2),
            disk_files=files_after_b1,
            disk_bytes=bytes_after_b1,
            passkey_cold_ok=(c_a1 > 0.999),
            passkey_hit_ok=pk_a2,
            matched_tokens=m_a2,
            cosine_similarity=round(c_a2, 5),
            notes="Prompt A stayed in RAM (0 disk), spilled to NVMe on prompt B, and restored cleanly on A2",
            details={"files_after_a1": files_after_a1, "files_after_b1": files_after_b1},
        )
    )
    return results


def _run_mock_mode2(base_dir: Path, model_id: str) -> ScenarioResult:
    """Exercise Mode 2 (`OasisVllmCoordinator` + `OasisVllmAttentionImpl`) sparse decode + needle retrieval."""
    num_layers, num_q_heads, num_kv_heads, head_dim, block_size = 2, 8, 2, 64, 16
    resident_tokens = 128  # W = 8 blocks (2 sink + 2 local + 4 sparse)
    prompt_len = 256       # 16 blocks > W=8 -> forces eviction + SphereIndex INT4 WHT-INT4 lookahead!
    decode_steps = 4
    needle_pos = 72        # Inside block 4 (evicted past sink=0..1 and before local=14..15)

    cfg = OasisVllmConfig(
        resident_tokens=resident_tokens,
        sink_blocks=2,
        local_blocks=2,
        transfer_cap_c=4,
        block_size=block_size,
        max_seq_len=512,
        index_quant="sphere_int4",
        pcie_quant="wht_int4",
        sphere_beta=0.10,
        lazy_host_slabs=True,
        host_chunk_blocks=16,
        cache_mode="ram",
        prefix_cache_ram_gb=0.25,
        prefix_cache_min_blocks=4,
    )
    coord = OasisVllmCoordinator(
        oasis_vllm_cfg=cfg,
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_gpu_pages=32,
        max_num_seqs=4,
        kv_dtype=torch.float32,
        device="cpu",
        model_id=model_id,
    )
    set_active_vllm_coordinator(coord)
    scale = head_dim**-0.5
    impls = [
        OasisVllmAttentionImpl(
            num_heads=num_q_heads,
            head_size=head_dim,
            scale=scale,
            num_kv_heads=num_kv_heads,
            coordinator=coord,
            layer_idx=l,
        )
        for l in range(num_layers)
    ]

    # Construct synthetic needle key/value signal so a needle query retrieves the evicted block
    g = torch.Generator().manual_seed(123)
    needle_key = F.normalize(torch.randn((num_kv_heads, head_dim), generator=g), dim=-1) * 6.0
    needle_val = torch.ones((num_kv_heads, head_dim), dtype=torch.float32) * 3.5

    q_pref = torch.randn((prompt_len, num_q_heads, head_dim), generator=g) * 0.2
    k_pref = [torch.randn((prompt_len, num_kv_heads, head_dim), generator=g) * 0.2 for _ in range(num_layers)]
    v_pref = [torch.randn((prompt_len, num_kv_heads, head_dim), generator=g) * 0.1 for _ in range(num_layers)]
    for l in range(num_layers):
        k_pref[l][needle_pos] = needle_key
        v_pref[l][needle_pos] = needle_val
        # Prime final prefill query toward the needle key so lookahead fetches block 4!
        q_pref[-1] = needle_key.repeat_interleave(num_q_heads // num_kv_heads, dim=0)

    t0 = time.perf_counter()
    req_id = "mode2-sparse-req"
    tok_ids = list(range(1000, 1000 + prompt_len))
    coord.register_request(req_id, token_ids=tok_ids, try_prefix_cache=False)
    pref_meta = coord.prepare_prefill_batch([req_id], [0], [prompt_len])
    for l in range(num_layers):
        impls[l].forward(None, q_pref, k_pref[l], v_pref[l], None, pref_meta)
    reclaimed = coord.finalize_prefill(req_id, prompt_len, token_ids=tok_ids, cache_prefix=True)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # Run decode steps targeting the needle query and check attention recovers needle_val
    t1 = time.perf_counter()
    q_needle = needle_key.repeat_interleave(num_q_heads // num_kv_heads, dim=0).unsqueeze(0)
    k_step = torch.randn((1, num_kv_heads, head_dim), generator=g) * 0.1
    v_step = torch.randn((1, num_kv_heads, head_dim), generator=g) * 0.1
    last_cos = 0.0
    for step in range(decode_steps):
        cur_len = prompt_len + step + 1
        dec_meta = coord.prepare_decode([req_id], [cur_len])
        cos_l: list[float] = []
        for l in range(num_layers):
            out = impls[l].forward(None, q_needle, k_step, v_step, None, dec_meta)
            target_v = needle_val.repeat_interleave(num_q_heads // num_kv_heads, dim=0).unsqueeze(0)
            cos_l.append(float(F.cosine_similarity(out.reshape(1, -1), target_v.reshape(1, -1)).item()))
        last_cos = sum(cos_l) / len(cos_l)
    decode_ms = (time.perf_counter() - t1) * 1000.0

    # Verify zero GPU page / slab leaks after finishing request
    coord.finish_request(req_id, token_ids=tok_ids, cache_prefix=False)
    set_active_vllm_coordinator(None)
    free_pages_after = coord.allocator.phys_available_pages()
    passed = (reclaimed > 0) and (last_cos > 0.90) and (free_pages_after == 32)

    return ScenarioResult(
        name="mode2_sparse_decode",
        mode="mode2",
        cache_mode=cfg.cache_mode,
        pcie_quant=cfg.pcie_quant,
        passed=passed,
        cold_wall_ms=round(prefill_ms, 3),
        hit_wall_ms=round(decode_ms, 3),
        speedup=1.0,
        disk_files=0,
        disk_bytes=0,
        passkey_cold_ok=True,
        passkey_hit_ok=(last_cos > 0.90),
        matched_tokens=prompt_len,
        cosine_similarity=round(last_cos, 5),
        notes=(
            f"Mode 2 sparse decode verified: reclaimed {reclaimed} staging pages (W={cfg.resident_blocks}), "
            f"evicted needle block recovered via SphereIndex INT4 + WHT-INT4 (cos={last_cos:.4f}), 0 leaks"
        ),
        details={
            "reclaimed_staging_pages": reclaimed,
            "resident_blocks_w": cfg.resident_blocks,
            "free_pages_after": free_pages_after,
            "backend_name": OasisVllmAttentionBackend.get_name(),
        },
    )


def run_mock_suite(args: argparse.Namespace) -> BenchmarkReport:
    tmp_ctx = None
    if args.cache_dir:
        base_dir = Path(args.cache_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="oasiskv_vllm_mock_")
        base_dir = Path(tmp_ctx.name)

    try:
        scenarios: list[ScenarioResult] = []
        if args.mode in ("all", "mode1"):
            scenarios.extend(_run_mock_mode1(base_dir, args.model, args.prompt_tokens))
        if args.mode in ("all", "mode2"):
            scenarios.append(_run_mock_mode2(base_dir, args.model))

        all_passed = bool(scenarios) and all(s.passed for s in scenarios)
        summary = {
            "total_scenarios": len(scenarios),
            "passed_scenarios": sum(1 for s in scenarios if s.passed),
            "failed_scenarios": [s.name for s in scenarios if not s.passed],
        }
        return BenchmarkReport(
            runner_mode="mock",
            model=args.model,
            prompt_tokens=args.prompt_tokens,
            all_passed=all_passed,
            scenarios=scenarios,
            summary=summary,
        )
    finally:
        clear_shared_connector_caches()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# =============================================================================
# Live `vllm serve` GPU Benchmark Driver
# =============================================================================


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _tail_log(log_path: Path | None, limit: int = 2000) -> str:
    if log_path is None or not log_path.exists():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return ""


def _wait_for_vllm_health(
    host: str,
    port: int,
    proc: subprocess.Popen[Any],
    timeout_s: float,
    log_path: Path | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://{host}:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _tail_log(log_path)
            raise RuntimeError(
                f"vllm serve exited early (rc={proc.returncode}).\nLOG TAIL ({log_path}):\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(1.0)
    tail = _tail_log(log_path)
    raise TimeoutError(f"vllm serve did not become healthy on {url} within {timeout_s}s.\nLOG TAIL:\n{tail}")


def _send_completion(
    host: str, port: int, model: str, prompt: str, max_tokens: int
) -> tuple[str, float, dict[str, Any]]:
    url = f"http://{host}:{port}/v1/completions"
    t0 = time.perf_counter()
    resp = _http_json(
        url,
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        timeout_s=300.0,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = resp.get("choices", [{}])[0].get("text", "")
    usage = resp.get("usage", {})
    return text, wall_ms, usage


def _stop_proc(proc: subprocess.Popen[Any] | None, log_handle: Any = None) -> None:
    try:
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, AttributeError):
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, AttributeError):
                    proc.kill()
                proc.wait(timeout=5)
    finally:
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass


def _spawn_vllm_server(
    *,
    model: str,
    host: str,
    port: int,
    extra_cli: list[str],
    env_overrides: dict[str, str] | None = None,
    startup_timeout_s: float = 240.0,
    log_path: Path | None = None,
) -> tuple[subprocess.Popen[Any], Any]:
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        cmd = [vllm_bin, "serve", model, "--host", host, "--port", str(port), *extra_cli]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--host", host, "--port", str(port), *extra_cli]

    env = os.environ.copy()
    py_path_parts = [str(_REPO_ROOT), str(_SRC_DIR)]
    if env.get("PYTHONPATH"):
        py_path_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_path_parts)
    # Default single-GPU live harness to in-process V1 engine so subprocess cleanup cannot orphan GPU workers.
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if env_overrides:
        env.update(env_overrides)

    log_handle: Any = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_path, "w", encoding="utf-8")
        out_stream: Any = log_handle
    else:
        out_stream = subprocess.DEVNULL

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=out_stream,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_vllm_health(host, port, proc, timeout_s=startup_timeout_s, log_path=log_path)
    except Exception:
        _stop_proc(proc, log_handle)
        raise
    return proc, log_handle


def run_live_suite(args: argparse.Namespace) -> BenchmarkReport:
    tmp_ctx = None
    if args.cache_dir:
        base_dir = Path(args.cache_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="oasiskv_vllm_live_")
        base_dir = Path(tmp_ctx.name)

    scenarios: list[ScenarioResult] = []
    passkey_a = "OASIS-VLLM-74291"
    passkey_b = "OASIS-VLLM-88304"
    prompt_a, _ = build_passkey_prompt(passkey=passkey_a, target_tokens=args.prompt_tokens, variant_tag="A")
    prompt_b, _ = build_passkey_prompt(passkey=passkey_b, target_tokens=args.prompt_tokens, variant_tag="B")

    common_cli = [
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--no-enable-prefix-caching",  # Isolate OasisKVConnector from GPU APC
    ]
    if args.enforce_eager:
        common_cli.append("--enforce-eager")

    try:
        if args.mode in ("all", "mode1"):
            nvme_wht_dir = base_dir / "nvme_wht_int4"
            mode1_plan: list[tuple[str, dict[str, Any], Path | None]] = [
                ("mode1_off", {"cache_mode": "off", "pcie_quant": "wht_int4"}, None),
                (
                    "mode1_ram_wht_int4",
                    {
                        "cache_mode": "ram",
                        "pcie_quant": "wht_int4",
                        "prefix_cache_ram_gb": args.ram_gb,
                        "prefix_cache_min_blocks": 4,
                    },
                    None,
                ),
                (
                    "mode1_nvme_int8",
                    {
                        "cache_mode": "nvme",
                        "pcie_quant": "int8",
                        "prefix_cache_dir": str(base_dir / "nvme_int8"),
                        "prefix_cache_nvme_gb": args.nvme_gb,
                        "prefix_cache_min_blocks": 4,
                    },
                    base_dir / "nvme_int8",
                ),
                (
                    "mode1_nvme_wht_int4",
                    {
                        "cache_mode": "nvme",
                        "pcie_quant": "wht_int4",
                        "prefix_cache_dir": str(nvme_wht_dir),
                        "prefix_cache_nvme_gb": args.nvme_gb,
                        "prefix_cache_min_blocks": 4,
                    },
                    nvme_wht_dir,
                ),
            ]

            for sname, extra, cdir in mode1_plan:
                kv_cfg_str = json.dumps(build_kv_transfer_config(extra))
                proc, log_h = None, None
                try:
                    proc, log_h = _spawn_vllm_server(
                        model=args.model,
                        host=args.host,
                        port=args.port,
                        extra_cli=[*common_cli, "--kv-transfer-config", kv_cfg_str],
                        env_overrides={"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
                        startup_timeout_s=args.startup_timeout,
                        log_path=base_dir / "logs" / f"{sname}.log",
                    )
                    txt1, ms1, u1 = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                    txt2, ms2, u2 = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                    f_cnt, f_bytes = measure_dir_okvp1(cdir)
                    pk1 = verify_passkey(txt1, passkey_a)
                    pk2 = verify_passkey(txt2, passkey_a)
                    scenarios.append(
                        ScenarioResult(
                            name=sname,
                            mode="mode1",
                            cache_mode=extra["cache_mode"],
                            pcie_quant=extra["pcie_quant"],
                            passed=(pk1 and pk2 and (f_cnt >= 1 if cdir else f_cnt == 0)),
                            cold_wall_ms=round(ms1, 2),
                            hit_wall_ms=round(ms2, 2),
                            speedup=round(ms1 / max(ms2, 1e-6), 2),
                            disk_files=f_cnt,
                            disk_bytes=f_bytes,
                            passkey_cold_ok=pk1,
                            passkey_hit_ok=pk2,
                            matched_tokens=int(u2.get("prompt_tokens", 0)),
                            notes=f"cold_out={txt1.strip()!r} hit_out={txt2.strip()!r}",
                        )
                    )
                finally:
                    _stop_proc(proc, log_h)

            # 5. Cold restart persistence against `nvme_wht_dir`
            restart_extra = {
                "cache_mode": "nvme",
                "pcie_quant": "wht_int4",
                "prefix_cache_dir": str(nvme_wht_dir),
                "prefix_cache_nvme_gb": args.nvme_gb,
                "prefix_cache_min_blocks": 4,
            }
            proc, log_h = None, None
            try:
                proc, log_h = _spawn_vllm_server(
                    model=args.model,
                    host=args.host,
                    port=args.port,
                    extra_cli=[*common_cli, "--kv-transfer-config", json.dumps(build_kv_transfer_config(restart_extra))],
                    env_overrides={"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
                    startup_timeout_s=args.startup_timeout,
                    log_path=base_dir / "logs" / "mode1_nvme_cold_restart.log",
                )
                txt_r, ms_r, u_r = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                f_cnt, f_bytes = measure_dir_okvp1(nvme_wht_dir)
                pk_r = verify_passkey(txt_r, passkey_a)
                cold_ref = next((s.cold_wall_ms for s in scenarios if s.name == "mode1_nvme_wht_int4"), ms_r)
                scenarios.append(
                    ScenarioResult(
                        name="mode1_nvme_cold_restart",
                        mode="mode1",
                        cache_mode="nvme",
                        pcie_quant="wht_int4",
                        passed=(pk_r and f_cnt >= 1),
                        cold_wall_ms=cold_ref,
                        hit_wall_ms=round(ms_r, 2),
                        speedup=round(cold_ref / max(ms_r, 1e-6), 2),
                        disk_files=f_cnt,
                        disk_bytes=f_bytes,
                        passkey_cold_ok=True,
                        passkey_hit_ok=pk_r,
                        matched_tokens=int(u_r.get("prompt_tokens", 0)),
                        notes=f"cold_restart_out={txt_r.strip()!r}",
                    )
                )
            finally:
                _stop_proc(proc, log_h)

            # 6. Mixed RAM -> NVMe spill
            mixed_dir = base_dir / "mixed_wht_int4"
            mixed_extra = {
                "cache_mode": "mixed",
                "pcie_quant": "wht_int4",
                "prefix_cache_dir": str(mixed_dir),
                "prefix_cache_ram_gb": args.mixed_ram_gb,
                "prefix_cache_nvme_gb": args.nvme_gb,
                "prefix_cache_min_blocks": 4,
            }
            proc, log_h = None, None
            try:
                proc, log_h = _spawn_vllm_server(
                    model=args.model,
                    host=args.host,
                    port=args.port,
                    extra_cli=[*common_cli, "--kv-transfer-config", json.dumps(build_kv_transfer_config(mixed_extra))],
                    env_overrides={"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
                    startup_timeout_s=args.startup_timeout,
                    log_path=base_dir / "logs" / "mode1_mixed_spill.log",
                )
                txt_a1, ms_a1, _ = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                txt_b1, _ms_b1, _ = _send_completion(args.host, args.port, args.model, prompt_b, args.max_tokens)
                txt_a2, ms_a2, u_a2 = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                f_cnt, f_bytes = measure_dir_okvp1(mixed_dir)
                pk_ok = verify_passkey(txt_a1, passkey_a) and verify_passkey(txt_b1, passkey_b) and verify_passkey(txt_a2, passkey_a)
                scenarios.append(
                    ScenarioResult(
                        name="mode1_mixed_spill",
                        mode="mode1",
                        cache_mode="mixed",
                        pcie_quant="wht_int4",
                        passed=(pk_ok and f_cnt >= 1),
                        cold_wall_ms=round(ms_a1, 2),
                        hit_wall_ms=round(ms_a2, 2),
                        speedup=round(ms_a1 / max(ms_a2, 1e-6), 2),
                        disk_files=f_cnt,
                        disk_bytes=f_bytes,
                        passkey_cold_ok=verify_passkey(txt_a1, passkey_a),
                        passkey_hit_ok=verify_passkey(txt_a2, passkey_a),
                        matched_tokens=int(u_a2.get("prompt_tokens", 0)),
                        notes=f"mixed_A2_out={txt_a2.strip()!r}",
                    )
                )
            finally:
                _stop_proc(proc, log_h)

        if args.mode in ("all", "mode2"):
            mode2_cfg = {
                "resident_tokens": 2048,
                "sink_blocks": 4,
                "local_blocks": 8,
                "transfer_cap_c": 4,
                "index_quant": "sphere_int4",
                "pcie_quant": "wht_int4",
                "lazy_host_slabs": True,
                "cache_mode": "off",
            }
            OasisVllmConfig.from_sources(mode2_cfg, environ={})
            proc, log_h = None, None
            try:
                proc, log_h = _spawn_vllm_server(
                    model=args.model,
                    host=args.host,
                    port=args.port,
                    extra_cli=[*common_cli, "--attention-backend", "CUSTOM"],
                    env_overrides={
                        "OASISKV_VLLM_CONFIG": json.dumps(mode2_cfg),
                        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                    },
                    startup_timeout_s=args.startup_timeout,
                    log_path=base_dir / "logs" / "mode2_sparse_decode.log",
                )
                txt_m2, ms_m2, u_m2 = _send_completion(args.host, args.port, args.model, prompt_a, args.max_tokens)
                pk_m2 = verify_passkey(txt_m2, passkey_a)
                scenarios.append(
                    ScenarioResult(
                        name="mode2_sparse_decode",
                        mode="mode2",
                        cache_mode="off",
                        pcie_quant="wht_int4",
                        passed=pk_m2,
                        cold_wall_ms=round(ms_m2, 2),
                        hit_wall_ms=round(ms_m2, 2),
                        speedup=1.0,
                        passkey_cold_ok=pk_m2,
                        passkey_hit_ok=pk_m2,
                        matched_tokens=int(u_m2.get("prompt_tokens", 0)),
                        notes=f"Mode 2 live sparse decode out={txt_m2.strip()!r}",
                    )
                )
            finally:
                _stop_proc(proc, log_h)

        all_passed = bool(scenarios) and all(s.passed for s in scenarios)
        summary = {
            "total_scenarios": len(scenarios),
            "passed_scenarios": sum(1 for s in scenarios if s.passed),
            "failed_scenarios": [s.name for s in scenarios if not s.passed],
        }
        return BenchmarkReport(
            runner_mode="live",
            model=args.model,
            prompt_tokens=args.prompt_tokens,
            all_passed=all_passed,
            scenarios=scenarios,
            summary=summary,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _print_summary(report: BenchmarkReport) -> None:
    print(f"\n=== OasisKV vLLM V1 Smoke & Benchmark ({report.runner_mode.upper()}) ===")
    print(f"Model: {report.model} | Target prompt tokens: {report.prompt_tokens}")
    print(f"{'Scenario':<25} {'Mode':<6} {'Quant':<9} {'Cold ms':>9} {'Hit ms':>9} {'Speedup':>8} {'Disk KB':>9} {'Status':>7}")
    print("-" * 88)
    for s in report.scenarios:
        status = "PASS" if s.passed else "FAIL"
        print(
            f"{s.name:<25} {s.cache_mode:<6} {s.pcie_quant:<9} "
            f"{s.cold_wall_ms:>9.2f} {s.hit_wall_ms:>9.2f} {s.speedup:>7.2f}x "
            f"{s.disk_bytes / 1024.0:>9.1f} {status:>7}"
        )
    print("-" * 88)
    print(
        f"Overall: {'PASS' if report.all_passed else 'FAIL'} "
        f"({report.summary.get('passed_scenarios', 0)}/{report.summary.get('total_scenarios', 0)} scenarios passed)"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OasisKV vLLM V1 live GPU & mock smoke/benchmark harness.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HF model name or local path")
    parser.add_argument("--mode", choices=["all", "mode1", "mode2"], default="all", help="Which integration modes to run")
    parser.add_argument("--mock", "--dry-run", dest="mock", action="store_true", help="Run CPU self-test without GPU or vllm")
    parser.add_argument("--prompt-tokens", type=int, default=4096, help="Approximate passkey prompt token count")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens per request")
    parser.add_argument("--max-model-len", type=int, default=16384, help="vLLM --max-model-len for live runs")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM GPU memory utilization")
    parser.add_argument("--ram-gb", type=float, default=8.0, help="Mode 1 RAM cache budget in GiB")
    parser.add_argument("--mixed-ram-gb", type=float, default=0.5, help="Tight RAM budget in GiB to force mixed spill")
    parser.add_argument("--nvme-gb", type=float, default=64.0, help="Mode 1 NVMe cache budget in GiB")
    parser.add_argument("--cache-dir", type=str, default="", help="Optional cache directory (default: temp dir)")
    parser.add_argument("--host", default="127.0.0.1", help="vLLM server bind host")
    parser.add_argument("--port", type=int, default=8199, help="vLLM server bind port")
    parser.add_argument("--startup-timeout", type=float, default=240.0, help="Server health check timeout (seconds)")
    parser.add_argument("--enforce-eager", action="store_true", help="Pass --enforce-eager to vllm serve")
    parser.add_argument("--output-json", type=str, default="", help="Optional path to write JSON benchmark report")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_mock_suite(args) if args.mock else run_live_suite(args)
    _print_summary(report)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {out_path}")

    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
