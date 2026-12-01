"""Orchestrator for the remaining OasisKV v2 paper GPU matrix (roadmap-oasiskv-v2.md, Phase 2).

Cells:
  A  FP8 vs BF16 weights on Qwen3.8-27B and Qwen3.6-35B-A3B (SGLang): Unmodified Baseline
     (BF16 KV), Unmodified Baseline (FP8 KV), OasisKV INT8, OasisKV WHT-INT4, OasisKV + MTP.
     Clients: systems_bench S2 concurrency sweep + 3-turn coding gate.
  B  Cross-family hybrid / short-conv MoE generality check (configurable model id, SGLang).
  C  LongBench v2 paired sweep on llama-server: Stock vs OasisKV INT8 vs OasisKV WHT-INT4.
  D  Live `vllm serve` Mode 1 + Mode 2 smoke (benchmarks/oasiskv/bench_vllm_live.py).
  E  Cold block-sparse prefill + __dp4a scorer (benchmarks/oasiskv/bench_sparse_prefill.py).

Modes:
  --dry-run            Print the plan with exact commands and planning GPU-time estimates,
                       write `<results-dir>/manifest.json`, and exit. Starts no process.
  (default)            Execute planned runs sequentially: start the server, wait for
                       readiness, run each client, stop the server, write a status record.
  --aggregate DIR      Build paper-ready Markdown tables from completed result files.

GPU-time estimates are planning numbers, not measurements. They use the measured A100
Qwen3.8-27B BF16 TTFTs from benchmark-track-a §8.5B where available and the roofline
prefill model from analysis-next-breakthroughs-and-walls §2.1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_SCHEMA = "oasiskv.paper_matrix.manifest.v1"
STATUS_SCHEMA = "oasiskv.paper_matrix.run_status.v1"
LONGBENCH_SCHEMA = "oasiskv.longbench_v2.v1"
ALL_CELLS: tuple[str, ...] = ("A", "B", "C", "D", "E")

CELL_TITLES: dict[str, str] = {
    "A": "FP8 vs BF16 weights x KV arms on flagship hybrids (SGLang)",
    "B": "Cross-family hybrid / short-conv MoE generality (SGLang)",
    "C": "LongBench v2 paired sweep (llama-server)",
    "D": "Live vllm serve Mode 1 + Mode 2 smoke",
    "E": "Cold block-sparse prefill + __dp4a scorer",
}

# Arm labels follow the roadmap terminology convention for hybrid models.
ARM_LABELS: dict[str, str] = {
    "unmodified_bf16_kv": "Unmodified Baseline (BF16 KV)",
    "unmodified_fp8_kv": "Unmodified Baseline (FP8 KV)",
    "oasiskv_int8": "OasisKV INT8",
    "oasiskv_wht_int4": "OasisKV WHT-INT4",
    "oasiskv_mtp": "OasisKV + MTP",
    "stock": "Stock (llama.cpp, FA on)",
}
CELL_A_ARMS: tuple[str, ...] = (
    "unmodified_bf16_kv", "unmodified_fp8_kv", "oasiskv_int8", "oasiskv_wht_int4", "oasiskv_mtp",
)
CELL_B_ARMS: tuple[str, ...] = ("unmodified_bf16_kv", "oasiskv_int8", "oasiskv_wht_int4")
CELL_C_ARMS: tuple[str, ...] = ("stock", "oasiskv_int8", "oasiskv_wht_int4")

# --- Planning constants (minutes / seconds); every one is an assumption, not a measurement. ---
# Measured A100 TTFT, Qwen3.8-27B BF16 (benchmark-track-a §8.5B): 18.70 s @ 64K, 47.30 s @ 128K.
# Qwen3.6-35B-A3B BF16 values are roofline estimates (analysis-next-breakthroughs §2.1).
TTFT_S: dict[str, dict[int, float]] = {
    "27b": {65_536: 18.7, 131_072: 47.3},
    "35b-a3b": {65_536: 3.5, 131_072: 10.5},
}
SERVER_STARTUP_MIN = 10.0          # weight load + CUDA graph capture
CODING_GATE_MIN = 35.0             # 6 sessions x 3 turns with thinking, 3072-token cap
LONGBENCH_FULL_ITEMS = 503
LONGBENCH_SEC_PER_ITEM = 25.0      # avg prompt ~90K tokens after 128K truncation, 35B-A3B Q4
VLLM_SMOKE_MIN = 30.0
SPARSE_PREFILL_MIN = 60.0


def _model_class(model: str) -> str:
    m = model.lower()
    if "35b" in m or "a3b" in m:
        return "35b-a3b"
    return "27b"  # conservative default for unknown models


def ttft_estimate_s(model: str, ctx: int) -> float:
    table = TTFT_S[_model_class(model)]
    if ctx in table:
        return table[ctx]
    # Scale quadratically from the nearest anchor; conservative for ctx above 128K.
    anchor = min(table, key=lambda c: abs(c - ctx))
    return table[anchor] * (ctx / anchor) ** 2 if ctx > anchor else table[anchor] * ctx / anchor


@dataclass
class PlannedRun:
    cell: str
    run_id: str
    title: str
    model: str
    engine: str
    arm: str
    weights: str
    server_cmd: list[str] | None
    client_cmds: list[list[str]]
    outputs: list[str]
    est_gpu_min: float
    ready_url: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    status: str = "planned"            # planned | blocked
    blocked_reason: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def arm_label(self) -> str:
        return ARM_LABELS.get(self.arm, self.arm)


@dataclass
class MatrixConfig:
    results_dir: Path
    repo_root: Path = REPO_ROOT
    python: str = sys.executable
    cells: tuple[str, ...] = ALL_CELLS
    port: int = 30000
    # Cell A
    cell_a_models: tuple[str, ...] = ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B")
    cell_a_weights: tuple[str, ...] = ("bf16", "fp8")
    cell_a_arms: tuple[str, ...] = CELL_A_ARMS
    s2_batch_sizes: str = "1,4,8,16"
    s2_context: int = 65_536
    s2_output_tokens: int = 128
    s2_repeats: int = 2
    context_length: int = 131_072
    mem_fraction_static: float = 0.85
    max_running_requests: int = 16
    # Cell B
    cross_family_model: str = "ibm-granite/granite-4.0-h-small"
    # Cell C
    longbench_model: str = "Qwen3.6-35B-A3B-UD-Q4_K_M"
    longbench_gguf: str = ""
    longbench_tokenizer: str = "Qwen/Qwen3.6-35B-A3B"
    longbench_max_samples: int = 0
    longbench_max_context_tokens: int = 128_000
    longbench_ctx: int = 131_072
    llama_server_bin: str = "llama-server"
    # Cell D / E
    vllm_model: str = "Qwen/Qwen3-8B"
    sparse_prefill_model: str = "Qwen/Qwen3.6-35B-A3B"
    sparse_prefill_contexts: str = "131072,262144"
    # OasisKV knobs shared across engines (production settings from §8.14 / §8.17)
    resident_tokens: int = 2048
    transfer_cap_c: int = 8
    sphere_beta: float = 0.10
    quest_alpha: float = 0.25


# ---------------------------------------------------------------------------
# Command builders
# ---------------------------------------------------------------------------

def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in s.split("/")[-1].lower()).strip("-")


def oasiskv_sglang_config(cfg: MatrixConfig, *, pcie_quant: str, mtp: bool) -> dict[str, Any]:
    """Mirror the key set bench_sglang_gpu.py sends for the §8.14 production configuration."""
    ocfg: dict[str, Any] = {
        "resident_tokens": cfg.resident_tokens,
        "sink_blocks": 4,
        "local_blocks": 8,
        "transfer_cap_c": cfg.transfer_cap_c,
        "pcie_quant": pcie_quant,
        "index_quant": "sphere_int4",
        "sphere_beta": cfg.sphere_beta,
        "quest_alpha": cfg.quest_alpha,
        "lazy_host_slabs": True,
    }
    if mtp:
        ocfg["draft_ring_window"] = 4096
        ocfg["draft_ring_sink"] = 64
        ocfg["streaming_prefill"] = True
    return ocfg


def sglang_server_cmd(cfg: MatrixConfig, model: str, *, weights: str, arm: str) -> list[str]:
    cmd = [
        cfg.python, "-m", "sglang.launch_server",
        "--model-path", model,
        "--host", "127.0.0.1", "--port", str(cfg.port),
        "--context-length", str(cfg.context_length),
        "--mem-fraction-static", str(cfg.mem_fraction_static),
        "--max-running-requests", str(cfg.max_running_requests),
        "--page-size", "16",
    ]
    if weights == "fp8":
        cmd += ["--quantization", "fp8"]
    elif weights != "bf16":
        raise ValueError(f"SGLang weight variant must be bf16 or fp8, got {weights!r}")
    if arm == "unmodified_fp8_kv":
        cmd += ["--kv-cache-dtype", "fp8_e5m2"]
    if arm.startswith("oasiskv"):
        pcie = "wht_int4" if arm == "oasiskv_wht_int4" else "int8"
        ocfg = oasiskv_sglang_config(cfg, pcie_quant=pcie, mtp=arm == "oasiskv_mtp")
        cmd += [
            "--enable-oasiskv", "--attention-backend", "oasiskv", "--disable-radix-cache",
            "--oasiskv-config", json.dumps(ocfg, sort_keys=True, separators=(",", ":")),
        ]
    if arm == "oasiskv_mtp":
        cmd += [
            "--chunked-prefill-size", "8192",
            "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
            "--enable-linear-replayssm-spec",
        ]
    return cmd


def llama_server_cmd(cfg: MatrixConfig, *, arm: str, gguf: str) -> list[str]:
    cmd = [
        cfg.llama_server_bin, "-m", gguf,
        "--host", "127.0.0.1", "--port", str(cfg.port),
        "-c", str(cfg.longbench_ctx), "-b", "8192", "-ub", "8192", "-fa", "on", "-np", "1",
    ]
    if arm.startswith("oasiskv"):
        cmd += [
            "--oasiskv",
            "--oasiskv-resident", str(cfg.resident_tokens),
            "--oasiskv-cap", str(cfg.transfer_cap_c),
            "--oasiskv-index", "sphere",
            "--oasiskv-beta", f"{cfg.sphere_beta:.2f}",
            "--oasiskv-kv-quant", "wht_int4" if arm == "oasiskv_wht_int4" else "int8",
        ]
    return cmd


def _base_url(cfg: MatrixConfig) -> str:
    return f"http://127.0.0.1:{cfg.port}"


def _sglang_clients(cfg: MatrixConfig, model: str, arm: str, out_dir: Path) -> tuple[list[list[str]], list[str]]:
    s2_out = out_dir / "systems_s2.jsonl"
    coding_out = out_dir / "coding_multiturn.jsonl"
    clients = [
        [
            cfg.python, "-m", "benchmarks.oasiskv.paper.systems_bench",
            "--mode", "s2", "--base-url", _base_url(cfg), "--endpoint", "/v1/completions",
            "--model", model, "--arm", arm,
            "--batch-sizes", cfg.s2_batch_sizes, "--context-length", str(cfg.s2_context),
            "--output-tokens", str(cfg.s2_output_tokens), "--repeats", str(cfg.s2_repeats),
            "--output-jsonl", str(s2_out),
        ],
        [
            cfg.python, "-m", "benchmarks.oasiskv.paper.coding_multiturn_gate",
            "--base-url", _base_url(cfg), "--model", model, "--arm", arm,
            "--regimes", "medium,long", "--enable-thinking", "--max-tokens", "3072",
            "--progression-mode", "hybrid", "--out", str(coding_out),
        ],
    ]
    return clients, [str(s2_out), str(coding_out)]


def _sglang_estimate_min(cfg: MatrixConfig, model: str) -> float:
    batches = [int(b) for b in cfg.s2_batch_sizes.split(",") if b.strip()]
    # systems_bench runs one discarded warmup repeat per batch size.
    n_prefills = sum(batches) * (cfg.s2_repeats + 1)
    return SERVER_STARTUP_MIN + n_prefills * ttft_estimate_s(model, cfg.s2_context) / 60.0 + CODING_GATE_MIN


def _sglang_notes(model: str, weights: str, arm: str) -> list[str]:
    notes = ["Requires SGLang a3f0bff5 with integrations/sglang wiring applied (apply_wiring.py)."]
    if _model_class(model) == "35b-a3b" and weights == "bf16":
        notes.append("35B BF16 weights are ~70 GB: expect a low concurrency cap on an 80 GB GPU.")
    if arm == "oasiskv_mtp":
        notes.append("Needs a native MTP head in the checkpoint; SGLang refuses NEXTN otherwise.")
    if weights == "fp8":
        notes.append("Online FP8 weight quantization (--quantization fp8); weights differ from BF16 arms.")
    return notes


def plan_cell_a(cfg: MatrixConfig) -> list[PlannedRun]:
    runs: list[PlannedRun] = []
    for model in cfg.cell_a_models:
        for weights in cfg.cell_a_weights:
            for arm in cfg.cell_a_arms:
                run_id = f"A-{_slug(model)}-{weights}-{arm}"
                out_dir = cfg.results_dir / "A" / run_id
                clients, outputs = _sglang_clients(cfg, model, arm, out_dir)
                runs.append(PlannedRun(
                    cell="A", run_id=run_id,
                    title=f"{model} {weights.upper()} weights, {ARM_LABELS[arm]}",
                    model=model, engine="sglang", arm=arm, weights=weights,
                    server_cmd=sglang_server_cmd(cfg, model, weights=weights, arm=arm),
                    client_cmds=clients, outputs=outputs,
                    est_gpu_min=_sglang_estimate_min(cfg, model),
                    ready_url=_base_url(cfg) + "/v1/models",
                    env={"PYTHONPATH": ".:src"},
                    notes=_sglang_notes(model, weights, arm),
                ))
    return runs


def plan_cell_b(cfg: MatrixConfig) -> list[PlannedRun]:
    model = cfg.cross_family_model
    runs: list[PlannedRun] = []
    for arm in CELL_B_ARMS:
        run_id = f"B-{_slug(model)}-bf16-{arm}"
        out_dir = cfg.results_dir / "B" / run_id
        clients, outputs = _sglang_clients(cfg, model, arm, out_dir)
        notes = _sglang_notes(model, "bf16", arm) + [
            "OasisKV hybrid support is verified on GDN (HybridLinearKVPool); confirm SGLang routes "
            "short-conv / Mamba layers natively and --enable-oasiskv validation passes.",
        ]
        run = PlannedRun(
            cell="B", run_id=run_id, title=f"{model} cross-family check, {ARM_LABELS[arm]}",
            model=model, engine="sglang", arm=arm, weights="bf16",
            server_cmd=sglang_server_cmd(cfg, model, weights="bf16", arm=arm),
            client_cmds=clients, outputs=outputs,
            est_gpu_min=_sglang_estimate_min(cfg, model),
            ready_url=_base_url(cfg) + "/v1/models", env={"PYTHONPATH": ".:src"}, notes=notes,
        )
        if "/" not in model and not Path(model).exists():
            run.status = "blocked"
            run.blocked_reason = (
                f"--cross-family-model {model!r} is not a HF repo id or local path; "
                "set the exact checkpoint (e.g. org/name)."
            )
        runs.append(run)
    return runs


def plan_cell_c(cfg: MatrixConfig) -> list[PlannedRun]:
    runs: list[PlannedRun] = []
    gguf = cfg.longbench_gguf or "<path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf>"
    out_dir = cfg.results_dir / "C"
    stock_json = out_dir / f"longbench_v2-{_slug(cfg.longbench_model)}-stock.json"
    n_items = cfg.longbench_max_samples or LONGBENCH_FULL_ITEMS
    for arm in CELL_C_ARMS:
        run_id = f"C-{_slug(cfg.longbench_model)}-{arm}"
        out_json = out_dir / f"longbench_v2-{_slug(cfg.longbench_model)}-{arm}.json"
        client = [
            cfg.python, "-m", "benchmarks.oasiskv.paper.longbench_v2",
            "--base-url", _base_url(cfg), "--model", cfg.longbench_model, "--arm", arm,
            "--seed", "42", "--max-samples", str(cfg.longbench_max_samples),
            "--max-context-tokens", str(cfg.longbench_max_context_tokens),
            "--disable-thinking", "--out-json", str(out_json),
        ]
        if cfg.longbench_tokenizer:
            client += ["--tokenizer", cfg.longbench_tokenizer]
        if arm != "stock":
            client += ["--compare-json", str(stock_json)]
        run = PlannedRun(
            cell="C", run_id=run_id, title=f"LongBench v2, {ARM_LABELS[arm]}",
            model=cfg.longbench_model, engine="llama.cpp", arm=arm, weights="q4_k_m",
            server_cmd=llama_server_cmd(cfg, arm=arm, gguf=gguf),
            client_cmds=[client], outputs=[str(out_json), str(out_json.with_suffix(".md"))],
            est_gpu_min=SERVER_STARTUP_MIN / 2 + n_items * LONGBENCH_SEC_PER_ITEM / 60.0,
            ready_url=_base_url(cfg) + "/health",
            notes=["Stock must run first: OasisKV arms pair against its JSON (McNemar + bootstrap)."],
        )
        if not cfg.longbench_gguf:
            run.status = "blocked"
            run.blocked_reason = "--longbench-gguf is not set."
        runs.append(run)
    return runs


def _script_flag_notes(script: Path, cmd: Sequence[str]) -> list[str]:
    """Warn when a flag we pass does not appear in the target script's source."""
    try:
        src = script.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"Could not read {script}: {exc}"]
    missing = [a for a in cmd if a.startswith("--") and a not in src]
    return [f"Flag(s) {missing} not found in {script.name}; confirm against its --help."] if missing else []


def plan_cell_d(cfg: MatrixConfig) -> list[PlannedRun]:
    script = cfg.repo_root / "benchmarks" / "oasiskv" / "bench_vllm_live.py"
    runs: list[PlannedRun] = []
    for mode in ("1", "2"):
        run_id = f"D-{_slug(cfg.vllm_model)}-vllm-mode{mode}"
        out_json = cfg.results_dir / "D" / f"{run_id}.json"
        cmd = [
            cfg.python, str(script), "--model", cfg.vllm_model,
            "--mode", f"mode{mode}", "--output-json", str(out_json),
        ]
        run = PlannedRun(
            cell="D", run_id=run_id,
            title=f"vllm serve Mode {mode} ({'OasisKVConnector prefix cache' if mode == '1' else 'O(1)-VRAM sparse decode'})",
            model=cfg.vllm_model, engine="vllm", arm=f"oasiskv_vllm_mode{mode}", weights="bf16",
            server_cmd=None, client_cmds=[cmd], outputs=[str(out_json)], est_gpu_min=VLLM_SMOKE_MIN,
            env={"PYTHONPATH": ".:src"},
            notes=(
                ["Mode 2 requires `pip install --no-build-isolation --no-deps -e .` in the vLLM env so the vllm.general_plugins entry point registers CUSTOM."]
                if mode == "2" else
                ["Requires a single-KV-group model (e.g. Qwen3-8B or Qwen2.5-7B-Instruct); hybrid HMA models require SupportsHMA."]
            ),
        )
        if script.exists():
            run.notes += _script_flag_notes(script, cmd)
        else:
            run.status = "blocked"
            run.blocked_reason = f"{script.relative_to(cfg.repo_root)} not present."
        runs.append(run)
    return runs


def plan_cell_e(cfg: MatrixConfig) -> list[PlannedRun]:
    script = cfg.repo_root / "benchmarks" / "oasiskv" / "bench_sparse_prefill.py"
    run_id = f"E-{_slug(cfg.sparse_prefill_model)}-sparse-prefill-microbench"
    out_json = cfg.results_dir / "E" / f"{run_id}.json"
    ctx_list = [tok for tok in cfg.sparse_prefill_contexts.replace(",", " ").split() if tok]
    cmd = [
        cfg.python, str(script), "--contexts", *ctx_list,
        "--measure-attn", "--out", str(out_json),
    ]
    run = PlannedRun(
        cell="E", run_id=run_id,
        title="Synthetic-shape kernel microbenchmark (block-sparse prefill + __dp4a SphereIndex scorer)",
        model="synthetic-qwen-geometry", engine="script", arm="oasiskv_sparse_prefill", weights="bf16",
        server_cmd=None, client_cmds=[cmd], outputs=[str(out_json)], est_gpu_min=SPARSE_PREFILL_MIN,
        env={"PYTHONPATH": ".:src"},
        notes=[
            "Synthetic-shape kernel microbenchmark (scorer latency, union H2D traffic, last-chunk SDPA); full-model prefill quality/TTFT gate runs separately."
        ],
    )
    if script.exists():
        run.notes += _script_flag_notes(script, cmd)
    else:
        run.status = "blocked"
        run.blocked_reason = f"{script.relative_to(cfg.repo_root)} not present."
    return [run]


PLANNERS = {"A": plan_cell_a, "B": plan_cell_b, "C": plan_cell_c, "D": plan_cell_d, "E": plan_cell_e}


def build_plan(cfg: MatrixConfig) -> list[PlannedRun]:
    runs: list[PlannedRun] = []
    for cell in cfg.cells:
        runs.extend(PLANNERS[cell](cfg))
    ids = [r.run_id for r in runs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"Duplicate run ids in plan: {dupes}")
    return runs


# ---------------------------------------------------------------------------
# Manifest and plan printing
# ---------------------------------------------------------------------------

def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_manifest(cfg: MatrixConfig, runs: Sequence[PlannedRun], *, dry_run: bool) -> dict[str, Any]:
    planned = [r for r in runs if r.status == "planned"]
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "git_sha": _git_sha(cfg.repo_root),
        "results_dir": str(cfg.results_dir),
        "cells": {c: CELL_TITLES[c] for c in cfg.cells},
        "estimate_basis": "planning constants in run_paper_matrix.py; not measurements",
        "total_est_gpu_hours": round(sum(r.est_gpu_min for r in runs) / 60.0, 2),
        "runnable_est_gpu_hours": round(sum(r.est_gpu_min for r in planned) / 60.0, 2),
        "n_runs": len(runs),
        "n_blocked": len(runs) - len(planned),
        "runs": [
            {**asdict(r), "arm_label": r.arm_label,
             "server_cmd_str": shlex.join(r.server_cmd) if r.server_cmd else None,
             "client_cmd_strs": [shlex.join(c) for c in r.client_cmds]}
            for r in runs
        ],
    }


def write_manifest(cfg: MatrixConfig, manifest: dict[str, Any]) -> Path:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.results_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def format_plan(runs: Sequence[PlannedRun], manifest: dict[str, Any]) -> str:
    lines = [
        "# OasisKV v2 paper matrix: execution plan",
        "",
        f"Runs: {manifest['n_runs']} ({manifest['n_blocked']} blocked). "
        f"Estimated GPU time: {manifest['runnable_est_gpu_hours']:.1f} h runnable, "
        f"{manifest['total_est_gpu_hours']:.1f} h if every blocked run is unblocked "
        "(planning estimate, not a measurement).",
        "",
    ]
    for cell in manifest["cells"]:
        cell_runs = [r for r in runs if r.cell == cell]
        hours = sum(r.est_gpu_min for r in cell_runs) / 60.0
        lines += [f"## Cell {cell}: {CELL_TITLES[cell]} (~{hours:.1f} GPU-h)", ""]
        for r in cell_runs:
            tag = "PLANNED" if r.status == "planned" else f"BLOCKED: {r.blocked_reason}"
            lines.append(f"### {r.run_id} [{tag}] ~{r.est_gpu_min:.0f} min")
            lines.append(f"{r.title}")
            env = " ".join(f"{k}={v}" for k, v in r.env.items())
            if r.server_cmd:
                lines.append(f"  server: {env + ' ' if env else ''}{shlex.join(r.server_cmd)}")
            for c in r.client_cmds:
                lines.append(f"  client: {env + ' ' if env else ''}{shlex.join(c)}")
            for n in r.notes:
                lines.append(f"  note:   {n}")
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def wait_for_ready(url: str, proc: subprocess.Popen[bytes], timeout_s: float, poll_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming ready")
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(poll_s)
    raise TimeoutError(f"server at {url} not ready after {timeout_s:.0f}s")


def stop_server(proc: subprocess.Popen[bytes], grace_s: float = 60.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)


def execute_run(cfg: MatrixConfig, run: PlannedRun, *, ready_timeout_s: float, skip_existing: bool) -> dict[str, Any]:
    status: dict[str, Any] = {
        "schema": STATUS_SCHEMA, "run_id": run.run_id, "cell": run.cell, "model": run.model,
        "arm": run.arm, "weights": run.weights, "engine": run.engine, "outputs": run.outputs,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if run.status == "blocked":
        return {**status, "status": "blocked", "reason": run.blocked_reason}
    if skip_existing and run.outputs and all(Path(o).exists() for o in run.outputs):
        return {**status, "status": "skipped_existing"}

    log_dir = cfg.results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **run.env}
    t0 = time.monotonic()
    server: subprocess.Popen[bytes] | None = None
    server_log = log_dir / f"{run.run_id}.server.log"
    try:
        if run.server_cmd:
            with server_log.open("wb") as fh:
                server = subprocess.Popen(
                    run.server_cmd, cwd=cfg.repo_root, env=env, stdout=fh, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            assert run.ready_url is not None
            wait_for_ready(run.ready_url, server, ready_timeout_s)
        for i, cmd in enumerate(run.client_cmds):
            client_log = log_dir / f"{run.run_id}.client{i}.log"
            with client_log.open("wb") as fh:
                rc = subprocess.run(cmd, cwd=cfg.repo_root, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                return {**status, "status": "failed", "failed_cmd": shlex.join(cmd), "returncode": rc,
                        "log": str(client_log), "wall_s": time.monotonic() - t0}
        return {**status, "status": "completed", "wall_s": time.monotonic() - t0}
    except (RuntimeError, TimeoutError, OSError) as exc:
        return {**status, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "log": str(server_log), "wall_s": time.monotonic() - t0}
    finally:
        if server is not None:
            stop_server(server)


def execute_plan(cfg: MatrixConfig, runs: Sequence[PlannedRun], *, ready_timeout_s: float, skip_existing: bool) -> int:
    status_dir = cfg.results_dir / "run_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    n_failed = 0
    for run in runs:
        print(f"[paper_matrix] {run.run_id}: {run.status}", file=sys.stderr, flush=True)
        st = execute_run(cfg, run, ready_timeout_s=ready_timeout_s, skip_existing=skip_existing)
        (status_dir / f"{run.run_id}.json").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        print(f"[paper_matrix] {run.run_id}: {st['status']}", file=sys.stderr, flush=True)
        if st["status"] == "failed":
            n_failed += 1
    return 1 if n_failed else 0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def _load_manifest_index(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Map each declared output path (resolved) to its manifest run entry."""
    mpath = results_dir / "manifest.json"
    if not mpath.exists():
        return {}
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    index: dict[str, dict[str, Any]] = {}
    for r in manifest.get("runs", []):
        for o in r.get("outputs", []):
            index[str(Path(o).resolve())] = r
    return index


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i + 1}: invalid JSON ({exc})") from exc
    return out


def collect_results(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    index = _load_manifest_index(results_dir)
    found: dict[str, list[dict[str, Any]]] = {
        "longbench": [], "s2": [], "coding": [], "status": [], "errors": [], "missing": [],
    }
    seen_paths: set[str] = set()
    for path in sorted(results_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        resolved = str(path.resolve())
        seen_paths.add(resolved)
        meta = index.get(resolved, {})
        if path.suffix == ".json":
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                found["errors"].append({"path": str(path), "error": str(exc)})
                continue
            if not isinstance(doc, dict):
                continue
            if doc.get("schema") == LONGBENCH_SCHEMA:
                found["longbench"].append({"path": path, "meta": meta, "doc": doc})
            elif doc.get("schema") == STATUS_SCHEMA:
                found["status"].append(doc)
        elif path.suffix == ".jsonl":
            try:
                rows = _read_jsonl_safe(path)
            except (ValueError, OSError) as exc:
                found["errors"].append({"path": str(path), "error": str(exc)})
                continue
            if rows and isinstance(rows[0], dict) and "table_s2" in rows[0]:
                found["s2"].append({"path": path, "meta": meta, "rows": rows})
            elif rows and all("passed_all" in r and "session_id" in r for r in rows):
                found["coding"].append({"path": path, "meta": meta, "rows": rows})
    for expected_path, meta in sorted(index.items()):
        if expected_path not in seen_paths and not Path(expected_path).exists():
            found["missing"].append({
                "run_id": meta.get("run_id", "?"),
                "cell": meta.get("cell", "?"),
                "output": expected_path,
            })
    return found


def _label(meta: dict[str, Any], fallback_model: str, fallback_arm: str) -> tuple[str, str, str, str]:
    return (
        str(meta.get("cell", "?")),
        str(meta.get("model", fallback_model)),
        str(meta.get("weights", "?")),
        ARM_LABELS.get(str(meta.get("arm", fallback_arm)), str(meta.get("arm", fallback_arm))),
    )


def aggregate_markdown(results_dir: Path) -> str:
    res = collect_results(results_dir)
    out = [f"# OasisKV v2 paper matrix: aggregated results", "", f"Source: `{results_dir}`", ""]

    if res["status"]:
        out += ["## Run status", "", "| Run | Cell | Status | Wall (min) | Detail |", "|---|---|---|---:|---|"]
        for st in sorted(res["status"], key=lambda s: s["run_id"]):
            wall = f"{st['wall_s'] / 60.0:.1f}" if "wall_s" in st else "-"
            detail = st.get("reason") or st.get("error") or st.get("failed_cmd") or ""
            out.append(f"| {st['run_id']} | {st['cell']} | {st['status']} | {wall} | {detail} |")
        out.append("")

    if res["longbench"]:
        out += [
            "## LongBench v2",
            "",
            "| Model | Arm | n | Overall [95% Wilson] | Short | Medium | Long | Easy | Hard | Unparsed | Errors |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        cmp_rows: list[str] = []
        for entry in sorted(res["longbench"], key=lambda e: (e["doc"]["config"]["model"], e["doc"]["config"]["arm"])):
            doc = entry["doc"]
            cfgd, s = doc["config"], doc["summary"]
            ov = s["overall"]

            def _sub(group: str, key: str) -> str:
                g = s[group].get(key)
                return _pct(g["accuracy"]) if g else "-"

            arm = ARM_LABELS.get(cfgd["arm"], cfgd["arm"])
            out.append(
                f"| {cfgd['model']} | {arm} | {ov['n']} | {_pct(ov['accuracy'])} "
                f"[{_pct(ov['wilson_low'])}, {_pct(ov['wilson_high'])}] | "
                f"{_sub('by_length', 'short')} | {_sub('by_length', 'medium')} | {_sub('by_length', 'long')} | "
                f"{_sub('by_difficulty', 'easy')} | {_sub('by_difficulty', 'hard')} | "
                f"{ov['n_unparsed']} | {ov['n_errors']} |"
            )
            cmp = doc.get("comparison")
            if cmp:
                o = cmp["overall"]
                mc = o["mcnemar"]
                cmp_rows.append(
                    f"| {cfgd['model']} | {ARM_LABELS.get(cmp['candidate_arm'], cmp['candidate_arm'])} vs "
                    f"{ARM_LABELS.get(cmp['baseline_arm'], cmp['baseline_arm'])} | {o['n']} | "
                    f"{100.0 * o['delta']:+.1f} | [{100.0 * o['delta_ci_low']:+.1f}, {100.0 * o['delta_ci_high']:+.1f}] | "
                    f"{mc['both_pass']}/{mc['baseline_only']}/{mc['candidate_only']}/{mc['both_fail']} | "
                    f"{mc['p_value']:.3f} | {'yes' if o['non_inferior'] else 'no'} |"
                )
        out.append("")
        if cmp_rows:
            out += [
                "### LongBench v2 paired comparisons",
                "",
                "| Model | Comparison | n | Delta (pp) | 95% Paired Bootstrap CI (pp) | "
                "Both pass / base-only / cand-only / both fail | McNemar p | Non-inferior |",
                "|---|---|---:|---:|---|---|---:|---|",
                *cmp_rows,
                "",
            ]

    if res["s2"]:
        out += [
            "## Decode throughput (systems_bench S2)",
            "",
            "| Cell | Model | Weights | Arm | Batch | Context | Agg decode tok/s [95% CI] | TTFT p50 (s) |",
            "|---|---|---|---|---:|---:|---|---:|",
        ]
        for entry in res["s2"]:
            for row in entry["rows"]:
                s2 = row.get("table_s2") or {}
                for agg in s2.get("aggregated", []):
                    cell, model, weights, arm = _label(entry["meta"], "?", str(agg.get("arm", "?")))
                    tps = agg.get("agg_decode_tps") or {}
                    ttft = agg.get("ttft_p50_s") or {}
                    tps_s = (
                        f"{tps['point']:.1f} [{tps['ci_low']:.1f}, {tps['ci_high']:.1f}]" if tps else "n/a"
                    )
                    ttft_s = f"{ttft['point']:.2f}" if ttft else "n/a"
                    out.append(
                        f"| {cell} | {model} | {weights} | {arm} | {agg.get('batch_size')} | "
                        f"{agg.get('context_length')} | {tps_s} | {ttft_s} |"
                    )
        out.append("")

    if res["coding"]:
        out += [
            "## 3-turn iterative coding gate",
            "",
            "| Cell | Model | Weights | Arm | Turns | Turn pass | Strict session exact | Stale traps |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        for entry in res["coding"]:
            rows = entry["rows"]
            cell, model, weights, arm = _label(entry["meta"], str(rows[0].get("model", "?")), str(rows[0].get("arm", "?")))
            n = len(rows)
            passed = sum(1 for r in rows if r["passed_all"])
            sessions = sorted({r["session_id"] for r in rows})
            exact = sum(1 for sid in sessions if next(r for r in rows if r["session_id"] == sid).get("session_exact_pass"))
            stale = sum(1 for r in rows if r.get("stale_override_trap"))
            out.append(
                f"| {cell} | {model} | {weights} | {arm} | {n} | {passed}/{n} ({_pct(passed / n)}) | "
                f"{exact}/{len(sessions)} | {stale}/{n} |"
            )
        out.append("")

    if res["missing"]:
        out += [
            "## Missing / not yet run (from manifest)",
            "",
            "| Run | Cell | Expected output |",
            "|---|---|---|",
        ]
        for m in res["missing"]:
            out.append(f"| {m['run_id']} | {m['cell']} | `{m['output']}` |")
        out.append("")

    if res["errors"]:
        out += [
            "## Skipped / malformed result files",
            "",
            "| Path | Error |",
            "|---|---|",
        ]
        for e in res["errors"]:
            out.append(f"| `{e['path']}` | {e['error']} |")
        out.append("")

    if len(out) <= 4:
        out.append("No recognised result files found.")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _csv(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OasisKV v2 paper GPU matrix orchestrator")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print plan + write manifest; start nothing")
    mode.add_argument("--aggregate", type=Path, default=None, metavar="RESULTS_DIR")
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "paper_matrix")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--cells", default=",".join(ALL_CELLS))
    ap.add_argument("--only", action="append", default=[], help="Restrict to run id(s); repeatable")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--cell-a-models", default="Qwen/Qwen3.8-27B,Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--cell-a-weights", default="bf16,fp8")
    ap.add_argument("--cell-a-arms", default=",".join(CELL_A_ARMS))
    ap.add_argument("--s2-batch-sizes", default="1,4,8,16")
    ap.add_argument("--s2-context", type=int, default=65_536)
    ap.add_argument("--cross-family-model", default="ibm-granite/granite-4.0-h-small",
                    help="Exact HF id or local path of the cross-family hybrid (Granite-4.0-H / Jamba / Nemotron-H)")
    ap.add_argument("--longbench-model", default="Qwen3.6-35B-A3B-UD-Q4_K_M")
    ap.add_argument("--longbench-gguf", default="")
    ap.add_argument("--longbench-tokenizer", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--longbench-max-samples", type=int, default=0)
    ap.add_argument("--llama-server-bin", default="llama-server")
    ap.add_argument("--vllm-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--sparse-prefill-model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--server-ready-timeout-s", type=float, default=1800.0)
    ap.add_argument("--skip-existing", action="store_true")
    return ap


def config_from_args(args: argparse.Namespace) -> MatrixConfig:
    cells = tuple(c.upper() for c in _csv(args.cells))
    bad = [c for c in cells if c not in ALL_CELLS]
    if bad:
        raise ValueError(f"unknown cells {bad}; choose from {ALL_CELLS}")
    arms = _csv(args.cell_a_arms)
    bad_arms = [a for a in arms if a not in CELL_A_ARMS]
    if bad_arms:
        raise ValueError(f"unknown Cell A arms {bad_arms}; choose from {CELL_A_ARMS}")
    weights = _csv(args.cell_a_weights)
    bad_w = [w for w in weights if w not in ("bf16", "fp8")]
    if bad_w:
        raise ValueError(f"unknown Cell A weight variants {bad_w}; choose from ('bf16', 'fp8')")
    return MatrixConfig(
        results_dir=args.results_dir.resolve(),
        repo_root=args.repo_root.resolve(),
        python=args.python,
        cells=cells,
        port=args.port,
        cell_a_models=_csv(args.cell_a_models),
        cell_a_weights=weights,
        cell_a_arms=arms,
        s2_batch_sizes=args.s2_batch_sizes,
        s2_context=args.s2_context,
        cross_family_model=args.cross_family_model,
        longbench_model=args.longbench_model,
        longbench_gguf=args.longbench_gguf,
        longbench_tokenizer=args.longbench_tokenizer,
        longbench_max_samples=args.longbench_max_samples,
        llama_server_bin=args.llama_server_bin,
        vllm_model=args.vllm_model,
        sparse_prefill_model=args.sparse_prefill_model,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.aggregate is not None:
        rdir = args.aggregate.resolve()
        if not rdir.is_dir():
            ap.error(f"--aggregate directory does not exist: {rdir}")
        md = aggregate_markdown(rdir)
        (rdir / "paper_tables.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))
    runs = build_plan(cfg)
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {r.run_id for r in runs}
        if unknown:
            ap.error(f"--only run id(s) not in plan: {sorted(unknown)}")
        runs = [r for r in runs if r.run_id in wanted]

    manifest = build_manifest(cfg, runs, dry_run=args.dry_run)
    mpath = write_manifest(cfg, manifest)
    print(format_plan(runs, manifest))
    print(f"Manifest: {mpath}")
    if args.dry_run:
        return 0
    return execute_plan(cfg, runs, ready_timeout_s=args.server_ready_timeout_s, skip_existing=args.skip_existing)


if __name__ == "__main__":
    raise SystemExit(main())
