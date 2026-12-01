"""Guardrail-compliant SGLang / OpenAI-compatible serving systems benchmark.

Implements the systems schemas and guardrails from the OasisKV v2 evaluation blueprint:
  - Table E  : Environment collector (GPU/SKU/driver/CUDA/clocks, PCIe gen/width
               current & max, measured pinned H2D/D2H bandwidth in GB/s, CPU/cores/
               NUMA, host RAM total & pinned limit, NVMe model/firmware, versions,
               git + sglang wiring SHA).
  - Table S1 : Static memory accounting in GiB (G18), including GDN/short-conv
               recurrent state, dense `max_total_num_tokens` pool capacity, host
               pinned GiB/req, binding limit, and analytic-vs-measured <=5% check.
  - Table S2 : Steady-state streaming concurrency sweep (TTFT, per-token/chunk ITL
               p50/p95/p99, TPOT, E2E, queue wait, makespan, aggregate decode tok/s)
               STRICTLY WITHOUT long-minus-short delta subtraction (G6) and WITH
               explicit per-(arm, B, L) batch-shape warmups (G5), unique non-cacheable
               full-length prompts, and true median-by-metric repeats (G7).
  - Table S3 : Open-loop Poisson arrival goodput runner under pre-registered SLOs,
               with dedicated high-concurrency executor and scheduled arrival stamping.
  - Clients  : Zero-dependency stdlib OpenAI-compatible (`/v1/*` with
               `stream_options`) & SGLang native (`/generate`) streaming client +
               time-consistent `MockStreamingClient` for `--dry-run` / CPU testing.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import torch

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    bootstrap_ci,
    derived_seed,
    get_git_sha,
    write_jsonl,
)

GIB = float(1024 ** 3)
MIB = float(1024 ** 2)


# ---------------------------------------------------------------------------
# Table E: Environment & PCIe Bandwidth Collector
# ---------------------------------------------------------------------------

@dataclass
class EnvironmentInfo:
    hostname: str
    os_release: str
    python_version: str
    torch_version: str
    cuda_version: str | None
    gpu_name: str | None
    gpu_count: int
    gpu_vram_gib: float | None
    driver_version: str | None
    sm_clock_mhz: int | None
    sm_clock_max_mhz: int | None
    mem_clock_mhz: int | None
    pcie_gen_current: int | None
    pcie_gen_max: int | None
    pcie_width_current: int | None
    pcie_width_max: int | None
    pcie_h2d_pinned_gb_s: float | None
    pcie_d2h_pinned_gb_s: float | None
    cpu_model: str
    cpu_logical_cores: int
    numa_nodes: int
    host_ram_total_gib: float | None
    host_memlock_limit_gib: float | str
    nvme_devices: list[dict[str, str]]
    sglang_version: str | None
    flashinfer_version: str | None
    transformers_version: str | None
    git_sha: str
    wiring_diff_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _parse_optional_int(val: str) -> int | None:
    s = val.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "[NOT SUPPORTED]"):
        return None
    m = "".join(ch for ch in s if ch.isdigit())
    return int(m) if m else None


def _query_nvidia_smi() -> dict[str, Any]:
    fields = [
        "name",
        "memory.total",
        "driver_version",
        "clocks.current.sm",
        "clocks.max.sm",
        "clocks.current.memory",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
    ]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8")
    except Exception:
        return {}
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return {}
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < len(fields):
        return {}
    vram_mib = _parse_optional_int(parts[1])
    return {
        "gpu_count": len(lines),
        "gpu_name": parts[0],
        "gpu_vram_gib": round(vram_mib / 1024.0, 2) if vram_mib is not None else None,
        "driver_version": parts[2],
        "sm_clock_mhz": _parse_optional_int(parts[3]),
        "sm_clock_max_mhz": _parse_optional_int(parts[4]),
        "mem_clock_mhz": _parse_optional_int(parts[5]),
        "pcie_gen_current": _parse_optional_int(parts[6]),
        "pcie_gen_max": _parse_optional_int(parts[7]),
        "pcie_width_current": _parse_optional_int(parts[8]),
        "pcie_width_max": _parse_optional_int(parts[9]),
    }


def measure_pinned_pcie_bandwidth_gb_s(
    size_mb: int = 64,
    *,
    warmup: int = 3,
    repeats: int = 10,
) -> tuple[float | None, float | None]:
    """Measure pinned H2D and D2H PCIe bandwidth in GB/s (1e9 bytes/s) when CUDA is available."""
    if not torch.cuda.is_available():
        return None, None
    n_bytes = int(size_mb) * 1024 * 1024
    host = torch.empty(n_bytes, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")

    def _bench(copy_fn) -> float:
        for _ in range(warmup):
            copy_fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times_ms: list[float] = []
        for _ in range(repeats):
            start.record()
            copy_fn()
            end.record()
            torch.cuda.synchronize()
            times_ms.append(float(start.elapsed_time(end)))
        med_s = float(np.median(times_ms)) / 1000.0
        return round((n_bytes / 1e9) / max(1e-9, med_s), 2)

    h2d = _bench(lambda: dev.copy_(host, non_blocking=True))
    d2h = _bench(lambda: host.copy_(dev, non_blocking=True))
    return h2d, d2h


def _read_cpu_info() -> tuple[str, int, int]:
    model = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.lower().startswith("model name"):
                    model = ln.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    cores = os.cpu_count() or 1
    numa = 1
    try:
        p = Path("/sys/devices/system/node/online")
        if p.exists():
            txt = p.read_text(encoding="utf-8").strip()
            if "-" in txt:
                lo, hi = txt.split("-", 1)
                numa = int(hi) - int(lo) + 1
            elif "," in txt:
                numa = len(txt.split(","))
    except Exception:
        pass
    return model, cores, numa


def _read_host_ram_gib() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    kib = int(ln.split()[1])
                    return round(kib / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def _read_memlock_limit() -> float | str:
    try:
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft == resource.RLIM_INFINITY:
            return "unlimited"
        return round(soft / GIB, 3)
    except Exception:
        return "unknown"


def _read_nvme_devices() -> list[dict[str, str]]:
    devices: list[dict[str, str]] = []
    block_root = Path("/sys/block")
    if not block_root.exists():
        return devices
    for entry in sorted(block_root.glob("nvme*n*")):
        dev_dir = entry / "device"
        model = (dev_dir / "model").read_text(encoding="utf-8").strip() if (dev_dir / "model").exists() else "unknown"
        fw = (
            (dev_dir / "firmware_rev").read_text(encoding="utf-8").strip()
            if (dev_dir / "firmware_rev").exists()
            else "unknown"
        )
        devices.append({"device": entry.name, "model": model, "firmware": fw})
    return devices


def collect_environment(
    *,
    measure_pcie_mb: int = 64,
    wiring_diff_path: str | Path | None = None,
) -> EnvironmentInfo:
    """Collect Table E environment metadata cleanly on GPU or CPU-only hosts."""
    smi = _query_nvidia_smi()
    h2d, d2h = measure_pinned_pcie_bandwidth_gb_s(size_mb=measure_pcie_mb)
    cpu_model, cores, numa = _read_cpu_info()

    wiring_sha: str | None = None
    candidate_paths: list[Path] = []
    if wiring_diff_path is not None:
        candidate_paths.append(Path(wiring_diff_path))
    else:
        candidate_paths.extend([Path("integrations/sglang/sglang_wiring.diff"), Path("sglang_wiring.diff")])
    for cp in candidate_paths:
        if cp.exists():
            wiring_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
            break

    return EnvironmentInfo(
        hostname=platform.node(),
        os_release=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        gpu_name=smi.get("gpu_name"),
        gpu_count=int(smi.get("gpu_count", torch.cuda.device_count() if torch.cuda.is_available() else 0)),
        gpu_vram_gib=smi.get("gpu_vram_gib"),
        driver_version=smi.get("driver_version"),
        sm_clock_mhz=smi.get("sm_clock_mhz"),
        sm_clock_max_mhz=smi.get("sm_clock_max_mhz"),
        mem_clock_mhz=smi.get("mem_clock_mhz"),
        pcie_gen_current=smi.get("pcie_gen_current"),
        pcie_gen_max=smi.get("pcie_gen_max"),
        pcie_width_current=smi.get("pcie_width_current"),
        pcie_width_max=smi.get("pcie_width_max"),
        pcie_h2d_pinned_gb_s=h2d,
        pcie_d2h_pinned_gb_s=d2h,
        cpu_model=cpu_model,
        cpu_logical_cores=cores,
        numa_nodes=numa,
        host_ram_total_gib=_read_host_ram_gib(),
        host_memlock_limit_gib=_read_memlock_limit(),
        nvme_devices=_read_nvme_devices(),
        sglang_version=_pkg_version("sglang"),
        flashinfer_version=_pkg_version("flashinfer"),
        transformers_version=_pkg_version("transformers"),
        git_sha=get_git_sha(),
        wiring_diff_sha256=wiring_sha,
    )


def format_table_e_markdown(env: EnvironmentInfo) -> str:
    pcie_str = (
        f"Gen{env.pcie_gen_current} x{env.pcie_width_current} "
        f"(max Gen{env.pcie_gen_max} x{env.pcie_width_max})"
        if env.pcie_gen_current is not None
        else "N/A (CPU-only)"
    )
    bw_str = (
        f"H2D {env.pcie_h2d_pinned_gb_s:.2f} GB/s | D2H {env.pcie_d2h_pinned_gb_s:.2f} GB/s"
        if env.pcie_h2d_pinned_gb_s is not None and env.pcie_d2h_pinned_gb_s is not None
        else "N/A (CPU-only)"
    )
    nvme_str = (
        "; ".join(f"{d['device']}: {d['model']} (fw {d['firmware']})" for d in env.nvme_devices)
        if env.nvme_devices
        else "None detected"
    )
    rows = [
        ("GPU", f"{env.gpu_name or 'None'} x{env.gpu_count} ({env.gpu_vram_gib or 0} GiB)"),
        ("Driver / CUDA", f"{env.driver_version or 'N/A'} / {env.cuda_version or 'N/A'}"),
        ("Clocks (SM / Mem)", f"{env.sm_clock_mhz or 'N/A'} (max {env.sm_clock_max_mhz or 'N/A'}) MHz / {env.mem_clock_mhz or 'N/A'} MHz"),
        ("PCIe Link", pcie_str),
        ("Measured Pinned BW", bw_str),
        ("Host CPU / Cores / NUMA", f"{env.cpu_model} / {env.cpu_logical_cores} / {env.numa_nodes}"),
        ("Host RAM / Pinned Limit", f"{env.host_ram_total_gib or 'N/A'} GiB / {env.host_memlock_limit_gib}"),
        ("NVMe", nvme_str),
        ("Software", f"Python {env.python_version}, PyTorch {env.torch_version}, SGLang {env.sglang_version or 'N/A'}, FlashInfer {env.flashinfer_version or 'N/A'}"),
        ("Repo / Wiring SHA", f"{env.git_sha[:12]} / {(env.wiring_diff_sha256 or 'N/A')[:12]}"),
    ]
    lines = ["| Field | Value |", "|---|---|"]
    for k, v in rows:
        lines.append(f"| {k} | {v} |")
    return "\n".join(lines)


def format_table_e_latex(env: EnvironmentInfo) -> str:
    md = format_table_e_markdown(env).splitlines()[2:]
    body_lines: list[str] = []
    for ln in md:
        parts = [p.strip().replace("_", "\\_").replace("%", "\\%") for p in ln.strip("|").split("|")]
        body_lines.append(f"  {parts[0]} & {parts[1]} \\\\")
    return (
        "\\begin{tabular}{ll}\n\\hline\n"
        "  Field & Value \\\\\n\\hline\n"
        + "\n".join(body_lines)
        + "\n\\hline\n\\end{tabular}"
    )


# ---------------------------------------------------------------------------
# Table S1: Static Memory Accounting (GiB everywhere, Guardrail G18)
# ---------------------------------------------------------------------------

@dataclass
class S1ModelSpec:
    model: str
    w_dtype: str
    weights_gib: float
    runtime_overhead_gib: float
    total_vram_gib: float
    n_attn_layers: int
    n_kv_heads: int
    head_dim: int
    linear_state_mib_per_req: float = 0.0
    host_pinned_cap_gib: float = 64.0


@dataclass
class S1Row:
    model: str
    w_dtype: str
    arm: str
    context_length: int
    weights_gib: float
    runtime_overhead_gib: float
    linear_state_mib_per_req: float
    kv_logical_gib_per_req: float
    gpu_kv_window_gib_per_req: float
    gpu_index_gib_per_req: float
    host_pinned_gib_per_req: float
    nvme_gib_per_req: float
    free_vram_for_kv_gib: float
    dense_pool_max_tokens: int | None
    max_concurrent_analytic: int
    max_concurrent_measured: int | None
    binding_limit: str
    analytic_measured_rel_err: float | None = None
    agreement_within_5pct: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_s1_accounting(
    spec: S1ModelSpec,
    *,
    arm: str,
    context_length: int,
    kv_dtype_bytes: float = 2.0,
    resident_tokens: int | None = None,
    block_size: int = 16,
    index_dtype_bytes: float = 2.0,
    host_kv_bytes: float = 0.0,
    nvme_offload_ratio: float = 0.0,
    max_concurrent_measured: int | None = None,
    dense_pool_max_tokens: int | None = None,
) -> S1Row:
    """Compute exact analytic Table S1 memory accounting in GiB (G17/G18)."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    kv_bytes_per_tok = 2.0 * spec.n_attn_layers * spec.n_kv_heads * spec.head_dim * kv_dtype_bytes
    logical_kv_gib = (context_length * kv_bytes_per_tok) / GIB

    if resident_tokens is None:
        gpu_window_gib = logical_kv_gib
        gpu_index_gib = 0.0
        host_pinned_gib = 0.0
        nvme_gib = 0.0
    else:
        eff_res = min(context_length, resident_tokens)
        gpu_window_gib = (eff_res * kv_bytes_per_tok) / GIB
        n_blocks = math.ceil(context_length / max(1, block_size))
        index_bytes = n_blocks * 2.0 * spec.n_attn_layers * spec.n_kv_heads * spec.head_dim * index_dtype_bytes
        gpu_index_gib = index_bytes / GIB
        host_bytes_per_tok = 2.0 * spec.n_attn_layers * spec.n_kv_heads * spec.head_dim * (
            host_kv_bytes if host_kv_bytes > 0 else kv_dtype_bytes
        )
        full_offload_gib = (context_length * host_bytes_per_tok) / GIB
        nvme_gib = full_offload_gib * max(0.0, min(1.0, nvme_offload_ratio))
        host_pinned_gib = full_offload_gib - nvme_gib

    free_vram = max(0.0, spec.total_vram_gib - spec.weights_gib - spec.runtime_overhead_gib)
    linear_gib = spec.linear_state_mib_per_req / 1024.0
    vram_per_req = gpu_window_gib + gpu_index_gib + linear_gib

    vram_max = int(free_vram // vram_per_req) if vram_per_req > 0 else 0
    if host_pinned_gib > 0:
        host_max = int(spec.host_pinned_cap_gib // host_pinned_gib)
    else:
        host_max = sys.maxsize

    if host_max < vram_max:
        max_conc = host_max
        binding = "host_pinned_ram"
    else:
        max_conc = vram_max
        binding = "VRAM"

    pool_toks = dense_pool_max_tokens
    if pool_toks is None and resident_tokens is None and kv_bytes_per_tok > 0:
        pool_toks = int((free_vram * GIB) // kv_bytes_per_tok)

    rel_err: float | None = None
    within_5pct: bool | None = None
    if max_concurrent_measured is not None:
        denom = max(1, max_conc)
        rel_err = abs(max_concurrent_measured - max_conc) / denom
        within_5pct = bool(rel_err <= 0.05)

    return S1Row(
        model=spec.model,
        w_dtype=spec.w_dtype,
        arm=arm,
        context_length=context_length,
        weights_gib=round(spec.weights_gib, 3),
        runtime_overhead_gib=round(spec.runtime_overhead_gib, 3),
        linear_state_mib_per_req=round(spec.linear_state_mib_per_req, 2),
        kv_logical_gib_per_req=round(logical_kv_gib, 4),
        gpu_kv_window_gib_per_req=round(gpu_window_gib, 4),
        gpu_index_gib_per_req=round(gpu_index_gib, 4),
        host_pinned_gib_per_req=round(host_pinned_gib, 4),
        nvme_gib_per_req=round(nvme_gib, 4),
        free_vram_for_kv_gib=round(free_vram, 3),
        dense_pool_max_tokens=pool_toks,
        max_concurrent_analytic=max_conc,
        max_concurrent_measured=max_concurrent_measured,
        binding_limit=binding,
        analytic_measured_rel_err=round(rel_err, 4) if rel_err is not None else None,
        agreement_within_5pct=within_5pct,
    )


def format_table_s1_markdown(rows: Sequence[S1Row]) -> str:
    header = (
        "| Model | W dtype | Arm | L | Weights GiB | Overhead GiB | Linear MiB/req | "
        "Logical KV GiB/req | GPU KV+Idx GiB/req (win \\| idx) | Host Pinned GiB/req | "
        "NVMe GiB/req | Free VRAM GiB | Max Conc meas (analytic) | Binding Limit |"
    )
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    out = [header, sep]
    for r in rows:
        meas = str(r.max_concurrent_measured) if r.max_concurrent_measured is not None else "—"
        gpu_tot = r.gpu_kv_window_gib_per_req + r.gpu_index_gib_per_req
        out.append(
            f"| {r.model} | {r.w_dtype} | {r.arm} | {r.context_length} | {r.weights_gib:.2f} | "
            f"{r.runtime_overhead_gib:.2f} | {r.linear_state_mib_per_req:.1f} | "
            f"{r.kv_logical_gib_per_req:.3f} | {gpu_tot:.3f} ({r.gpu_kv_window_gib_per_req:.3f} \\| "
            f"{r.gpu_index_gib_per_req:.3f}) | {r.host_pinned_gib_per_req:.3f} | "
            f"{r.nvme_gib_per_req:.3f} | {r.free_vram_for_kv_gib:.2f} | "
            f"{meas} ({r.max_concurrent_analytic}) | {r.binding_limit} |"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Streaming Request Trace & Exact Per-Request / Aggregate Metric Math (G6)
# ---------------------------------------------------------------------------

@dataclass
class StreamRequestTrace:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    t_arrive: float
    t_first: float | None
    t_tokens: list[float]  # Raw measured chunk/token arrival timestamps (never fabricated)
    t_finish: float        # True stream completion timestamp (including tail)
    queue_wait_s: float | None = None
    status: str = "ok"
    error: str | None = None
    mtp_accept_len: float | None = None
    pcie_bytes: int | None = None
    text: str = ""
    correct: bool | None = None
    chunk_token_counts: list[int] = field(default_factory=list)
    has_multi_token_chunks: bool = False
    server_prompt_tokens: int | None = None
    finish_reason: str | None = None
    ignore_eos: bool = True
    expected_output_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RequestMetrics:
    request_id: str
    status: str
    ttft_s: float | None
    tpot_ms: float | None
    itl_ms: list[float]
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None
    itl_granularity: str  # "token" | "chunk" | "none"
    e2e_s: float
    queue_wait_s: float | None
    per_req_decode_tps: float | None
    output_tokens: int


def compute_request_metrics(trace: StreamRequestTrace) -> RequestMetrics:
    """Compute exact streaming metrics for one request (NO long-minus-short subtraction)."""
    e2e_s = max(0.0, trace.t_finish - trace.t_arrive)
    if trace.status != "ok" or trace.t_first is None or trace.output_tokens <= 0:
        return RequestMetrics(
            request_id=trace.request_id,
            status=trace.status,
            ttft_s=None,
            tpot_ms=None,
            itl_ms=[],
            itl_p50_ms=None,
            itl_p95_ms=None,
            itl_p99_ms=None,
            itl_granularity="none",
            e2e_s=e2e_s,
            queue_wait_s=trace.queue_wait_s,
            per_req_decode_tps=None,
            output_tokens=trace.output_tokens,
        )

    if trace.t_first < trace.t_arrive - 1e-9:
        raise ValueError(f"Non-monotonic timestamps: t_first ({trace.t_first}) < t_arrive ({trace.t_arrive})")
    if trace.t_finish < trace.t_first - 1e-9:
        raise ValueError(f"Non-monotonic timestamps: t_finish ({trace.t_finish}) < t_first ({trace.t_first})")

    ttft_s = max(0.0, trace.t_first - trace.t_arrive)

    # Exact inter-arrival latencies from raw measured timestamps (never fabricated)
    itl_ms: list[float] = []
    if len(trace.t_tokens) >= 2:
        for i in range(1, len(trace.t_tokens)):
            dt = trace.t_tokens[i] - trace.t_tokens[i - 1]
            if dt < -1e-9:
                raise ValueError(
                    f"Non-monotonic token timestamps at index {i}: {trace.t_tokens[i - 1]} -> {trace.t_tokens[i]}"
                )
            itl_ms.append(max(0.0, dt * 1000.0))

    granularity = (
        "none"
        if not itl_ms
        else ("chunk" if trace.has_multi_token_chunks or any(c > 1 for c in trace.chunk_token_counts) else "token")
    )

    if trace.output_tokens > 1:
        # Use last measured token/chunk time if available for decode span, falling back to t_finish
        t_last_tok = trace.t_tokens[-1] if trace.t_tokens else trace.t_finish
        decode_s = max(1e-9, t_last_tok - trace.t_first)
        tpot_ms: float | None = (decode_s / (trace.output_tokens - 1)) * 1000.0
        per_req_tps: float | None = (trace.output_tokens - 1) / decode_s
    else:
        tpot_ms = None
        per_req_tps = None

    if itl_ms:
        arr = np.asarray(itl_ms, dtype=np.float64)
        itl_p50 = float(np.quantile(arr, 0.50))
        itl_p95 = float(np.quantile(arr, 0.95))
        itl_p99 = float(np.quantile(arr, 0.99))
    else:
        itl_p50 = itl_p95 = itl_p99 = None

    return RequestMetrics(
        request_id=trace.request_id,
        status=trace.status,
        ttft_s=ttft_s,
        tpot_ms=tpot_ms,
        itl_ms=itl_ms,
        itl_p50_ms=itl_p50,
        itl_p95_ms=itl_p95,
        itl_p99_ms=itl_p99,
        itl_granularity=granularity,
        e2e_s=e2e_s,
        queue_wait_s=trace.queue_wait_s,
        per_req_decode_tps=per_req_tps,
        output_tokens=trace.output_tokens,
    )


def _quantiles(vals: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not vals:
        return None, None, None
    arr = np.asarray(vals, dtype=np.float64)
    return (
        float(np.quantile(arr, 0.50)),
        float(np.quantile(arr, 0.95)),
        float(np.quantile(arr, 0.99)),
    )


@dataclass
class S2BatchSummary:
    arm: str
    batch_size: int
    context_length: int
    target_output_tokens: int
    admitted_ok: int
    oom_count: int
    short_stream_count: int
    error_count: int
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    ttft_p99_s: float | None
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None
    itl_granularity: str
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    tpot_p99_ms: float | None
    queue_wait_p50_s: float | None
    queue_wait_p99_s: float | None
    e2e_p50_s: float | None
    e2e_p99_s: float | None
    makespan_s: float
    per_req_decode_tps_median: float | None
    agg_decode_tps: float
    agg_e2e_tps: float
    mtp_accept_len_mean: float | None
    pcie_mb_per_step: float | None
    accuracy_hits: int | None
    accuracy_total: int | None
    mean_prompt_tokens: float
    mean_server_prompt_tokens: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_s2_batch(
    traces: Sequence[StreamRequestTrace],
    *,
    arm: str,
    batch_size: int,
    context_length: int,
    target_output_tokens: int,
) -> S2BatchSummary:
    """Summarize one steady-state concurrent batch from per-request streaming traces (G6)."""
    if not traces:
        raise ValueError("summarize_s2_batch requires at least one trace")

    reqs = [compute_request_metrics(t) for t in traces]
    ok_pairs = [(t, m) for t, m in zip(traces, reqs) if m.status == "ok" and t.t_first is not None]
    oom_count = sum(1 for t in traces if t.status == "oom")
    short_count = sum(1 for t in traces if t.status == "short_stream")
    err_count = sum(1 for t in traces if t.status not in ("ok", "oom", "short_stream"))

    ttfts = [m.ttft_s for _, m in ok_pairs if m.ttft_s is not None]
    tpots = [m.tpot_ms for _, m in ok_pairs if m.tpot_ms is not None]
    all_itls = [v for _, m in ok_pairs for v in m.itl_ms]
    q_waits = [m.queue_wait_s for _, m in ok_pairs if m.queue_wait_s is not None]
    e2es = [m.e2e_s for _, m in ok_pairs]
    per_req_tps = [m.per_req_decode_tps for _, m in ok_pairs if m.per_req_decode_tps is not None]

    granularities = {m.itl_granularity for _, m in ok_pairs if m.itl_granularity != "none"}
    if not granularities:
        itl_gran = "none"
    elif "chunk" in granularities:
        itl_gran = "chunk"
    else:
        itl_gran = "token"

    t_start_all = min(t.t_arrive for t in traces)
    t_end_all = max(t.t_finish for t in traces)
    makespan_s = max(1e-9, t_end_all - t_start_all)

    if ok_pairs:
        total_out = sum(t.output_tokens for t, _ in ok_pairs)
        decode_tokens = sum(max(0, t.output_tokens - 1) for t, _ in ok_pairs)
        first_decode_t = min(t.t_first for t, _ in ok_pairs if t.t_first is not None)
        last_decode_t = max((t.t_tokens[-1] if t.t_tokens else t.t_finish) for t, _ in ok_pairs)
        decode_window_s = max(1e-9, last_decode_t - first_decode_t)
        agg_decode_tps = decode_tokens / decode_window_s if decode_tokens > 0 else 0.0
        agg_e2e_tps = total_out / makespan_s
    else:
        agg_decode_tps = 0.0
        agg_e2e_tps = 0.0

    ttft_p50, ttft_p95, ttft_p99 = _quantiles(ttfts)
    itl_p50, itl_p95, itl_p99 = _quantiles(all_itls)
    tpot_p50, tpot_p95, tpot_p99 = _quantiles(tpots)
    q_p50, _, q_p99 = _quantiles(q_waits)
    e2e_p50, _, e2e_p99 = _quantiles(e2es)

    mtp_vals = [t.mtp_accept_len for t, _ in ok_pairs if t.mtp_accept_len is not None]
    mtp_mean = float(np.mean(mtp_vals)) if mtp_vals else None

    pcie_vals = [t.pcie_bytes for t, _ in ok_pairs if t.pcie_bytes is not None]
    total_steps = sum(max(1, t.output_tokens) for t, _ in ok_pairs)
    pcie_mb_step = (sum(pcie_vals) / (1e6 * total_steps)) if pcie_vals and total_steps > 0 else None

    acc_items = [t.correct for t, _ in ok_pairs if t.correct is not None]
    acc_hits = sum(1 for x in acc_items if x) if acc_items else None
    acc_tot = len(acc_items) if acc_items else None

    srv_prompt_toks = [t.server_prompt_tokens for t in traces if t.server_prompt_tokens is not None]
    mean_srv_prompt = float(np.mean(srv_prompt_toks)) if srv_prompt_toks else None

    return S2BatchSummary(
        arm=arm,
        batch_size=batch_size,
        context_length=context_length,
        target_output_tokens=target_output_tokens,
        admitted_ok=len(ok_pairs),
        oom_count=oom_count,
        short_stream_count=short_count,
        error_count=err_count,
        ttft_p50_s=ttft_p50,
        ttft_p95_s=ttft_p95,
        ttft_p99_s=ttft_p99,
        itl_p50_ms=itl_p50,
        itl_p95_ms=itl_p95,
        itl_p99_ms=itl_p99,
        itl_granularity=itl_gran,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=tpot_p95,
        tpot_p99_ms=tpot_p99,
        queue_wait_p50_s=q_p50,
        queue_wait_p99_s=q_p99,
        e2e_p50_s=e2e_p50,
        e2e_p99_s=e2e_p99,
        makespan_s=makespan_s,
        per_req_decode_tps_median=float(np.median(per_req_tps)) if per_req_tps else None,
        agg_decode_tps=agg_decode_tps,
        agg_e2e_tps=agg_e2e_tps,
        mtp_accept_len_mean=mtp_mean,
        pcie_mb_per_step=pcie_mb_step,
        accuracy_hits=acc_hits,
        accuracy_total=acc_tot,
        mean_prompt_tokens=float(np.mean([t.prompt_tokens for t in traces])),
        mean_server_prompt_tokens=mean_srv_prompt,
    )


def format_table_s2_markdown(rows: Sequence[S2BatchSummary]) -> str:
    header = (
        "| Arm | B | OK/B | TTFT p50/p99 s | ITL p50/p95/p99 ms | TPOT p50/p99 ms | "
        "Per-req tok/s | Agg decode tok/s | E2E p50/p99 s | Makespan s |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    out = [header, sep]

    def _f(x: float | None, dec: int = 2) -> str:
        return f"{x:.{dec}f}" if x is not None else "—"

    for r in rows:
        out.append(
            f"| {r.arm} | {r.batch_size} | {r.admitted_ok}/{r.batch_size} | "
            f"{_f(r.ttft_p50_s, 3)} / {_f(r.ttft_p99_s, 3)} | "
            f"{_f(r.itl_p50_ms, 2)} / {_f(r.itl_p95_ms, 2)} / {_f(r.itl_p99_ms, 2)} | "
            f"{_f(r.tpot_p50_ms, 2)} / {_f(r.tpot_p99_ms, 2)} | "
            f"{_f(r.per_req_decode_tps_median, 1)} | {r.agg_decode_tps:.1f} | "
            f"{_f(r.e2e_p50_s, 2)} / {_f(r.e2e_p99_s, 2)} | {r.makespan_s:.2f} |"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Table S3: Open-Loop Poisson Arrival & Goodput Under SLO
# ---------------------------------------------------------------------------

@dataclass
class SLOConfig:
    max_ttft_s: float
    max_tpot_ms: float
    max_itl_p99_ms: float | None = None
    max_e2e_s: float | None = None


@dataclass
class S3GoodputSummary:
    arm: str
    rate_rps: float
    context_length: int
    target_output_tokens: int
    total_requests: int
    completed_ok: int
    slo_met_count: int
    slo_attainment: float
    duration_s: float
    goodput_rps: float
    goodput_output_tps: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    ttft_p99_s: float | None
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    tpot_p99_ms: float | None
    itl_p50_ms: float | None
    itl_p95_ms: float | None
    itl_p99_ms: float | None
    e2e_p50_s: float | None
    e2e_p99_s: float | None
    slo: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_poisson_arrivals(
    rate_rps: float,
    num_requests: int,
    *,
    seed: int = 42,
) -> list[float]:
    """Deterministic Poisson process arrival offsets (seconds from t=0)."""
    if rate_rps <= 0:
        raise ValueError(f"rate_rps must be > 0, got {rate_rps}")
    if num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {num_requests}")
    rng = random.Random(seed)
    t = 0.0
    offsets = [0.0]
    for _ in range(num_requests - 1):
        t += rng.expovariate(rate_rps)
        offsets.append(t)
    return offsets


def request_meets_slo(metrics: RequestMetrics, slo: SLOConfig) -> bool:
    if metrics.status != "ok" or metrics.ttft_s is None:
        return False
    if metrics.ttft_s > slo.max_ttft_s:
        return False
    if metrics.tpot_ms is not None and metrics.tpot_ms > slo.max_tpot_ms:
        return False
    if slo.max_itl_p99_ms is not None and metrics.itl_p99_ms is not None:
        if metrics.itl_p99_ms > slo.max_itl_p99_ms:
            return False
    if slo.max_e2e_s is not None and metrics.e2e_s > slo.max_e2e_s:
        return False
    return True


def summarize_s3_goodput(
    traces: Sequence[StreamRequestTrace],
    *,
    arm: str,
    rate_rps: float,
    context_length: int,
    target_output_tokens: int,
    slo: SLOConfig,
    window_s: float | None = None,
) -> S3GoodputSummary:
    """Compute Table S3 open-loop goodput under pre-registered SLOs."""
    if not traces:
        raise ValueError("summarize_s3_goodput requires at least one trace")

    metrics_list = [compute_request_metrics(t) for t in traces]
    ok_pairs = [(t, m) for t, m in zip(traces, metrics_list) if m.status == "ok" and t.t_first is not None]
    slo_pairs = [(t, m) for t, m in ok_pairs if request_meets_slo(m, slo)]

    t_min = min(t.t_arrive for t in traces)
    t_max = max(t.t_finish for t in traces)
    duration_s = float(window_s) if window_s is not None else max(1e-9, t_max - t_min)

    slo_met = len(slo_pairs)
    slo_out_toks = sum(t.output_tokens for t, _ in slo_pairs)

    ttfts = [m.ttft_s for _, m in ok_pairs if m.ttft_s is not None]
    tpots = [m.tpot_ms for _, m in ok_pairs if m.tpot_ms is not None]
    all_itls = [v for _, m in ok_pairs for v in m.itl_ms]
    e2es = [m.e2e_s for _, m in ok_pairs]

    ttft_p50, ttft_p95, ttft_p99 = _quantiles(ttfts)
    tpot_p50, tpot_p95, tpot_p99 = _quantiles(tpots)
    itl_p50, itl_p95, itl_p99 = _quantiles(all_itls)
    e2e_p50, _, e2e_p99 = _quantiles(e2es)

    return S3GoodputSummary(
        arm=arm,
        rate_rps=rate_rps,
        context_length=context_length,
        target_output_tokens=target_output_tokens,
        total_requests=len(traces),
        completed_ok=len(ok_pairs),
        slo_met_count=slo_met,
        slo_attainment=slo_met / len(traces),
        duration_s=duration_s,
        goodput_rps=slo_met / duration_s,
        goodput_output_tps=slo_out_toks / duration_s,
        ttft_p50_s=ttft_p50,
        ttft_p95_s=ttft_p95,
        ttft_p99_s=ttft_p99,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=tpot_p95,
        tpot_p99_ms=tpot_p99,
        itl_p50_ms=itl_p50,
        itl_p95_ms=itl_p95,
        itl_p99_ms=itl_p99,
        e2e_p50_s=e2e_p50,
        e2e_p99_s=e2e_p99,
        slo=asdict(slo),
    )


# ---------------------------------------------------------------------------
# Full-Length Non-Cacheable Synthetic Prompt Builder (#1 & #2)
# ---------------------------------------------------------------------------

_PROMPT_VOCAB: tuple[str, ...] = (
    "archive", "beacon", "caliper", "datum", "epoch", "foundry", "granite", "harbor",
    "impulse", "junction", "kiln", "lattice", "meridian", "nexus", "orbital", "prism",
    "quartz", "reactor", "stratum", "turbine", "uplink", "vector", "warden", "zenith",
    "cobalt", "drift", "estuary", "flange", "gasket", "helix", "ingot", "journal",
    "kestrel", "ledger", "matrix", "nozzle", "optics", "piston", "quorum", "relay",
    "sensor", "tensor", "valve", "wafer", "yield", "zircon", "amber", "basalt",
    "cipher", "dynamo", "ember", "ferrite", "glacier", "hopper", "isomer", "kernel",
    "lumen", "module", "node", "offset", "packet", "queue", "router", "shard",
)


def build_synthetic_prompt(
    context_length: int,
    *,
    seed_key: tuple[Any, ...],
    tokenizer: Any | None = None,
) -> tuple[str, int]:
    """Build a unique, non-repetitive prompt hitting `context_length` tokens cleanly (#1 & #2).

    Uses the real HF tokenizer when provided (or `WhitespaceFallbackTokenizer` on CPU),
    mixes `seed_key` into the very first tokens to defeat prefix/radix caching across
    batch sizes, arrival rates, repeats, and runs, and targets `context_length` within
    `[0.98 * context_length, context_length]`.
    """
    if context_length < 16:
        raise ValueError(f"context_length must be >= 16, got {context_length}")
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    seed_int = derived_seed("sysbench_prompt", *seed_key)
    rng = random.Random(seed_int)

    # Unique uncacheable header right at token 0 so radix cache cannot reuse prefixes
    nonce_hex = f"{seed_int:016x}"
    header = f"[SESSION-{nonce_hex}] Synthesize the following telemetry records.\n"
    footer = "\nContinue generating deterministic status lines:"
    header_ids = tok.encode(header, add_special_tokens=False)
    footer_ids = tok.encode(footer, add_special_tokens=False)
    body_budget = max(1, context_length - len(header_ids) - len(footer_ids))

    # Build chunks of 64 varied words and tokenize in O(N) batches
    body_ids: list[int] = []
    v_len = len(_PROMPT_VOCAB)
    line_idx = 0
    while len(body_ids) < body_budget:
        words = [_PROMPT_VOCAB[rng.randrange(v_len)] for _ in range(48)]
        chunk = f"L{line_idx:05d} " + " ".join(words) + "\n"
        body_ids.extend(tok.encode(chunk, add_special_tokens=False))
        line_idx += 1

    # Slice and verify exact re-encoded length (re-trim if BPE merges shift length slightly)
    body_ids = body_ids[:body_budget]
    prompt_text = tok.decode(header_ids + body_ids + footer_ids, skip_special_tokens=False)
    actual_ids = tok.encode(prompt_text, add_special_tokens=False)

    # Trim or pad body_ids in at most 4 steps to guarantee actual <= context_length and >= 0.98 * context_length
    for _ in range(4):
        if len(actual_ids) <= context_length and len(actual_ids) >= int(context_length * 0.98):
            break
        if len(actual_ids) > context_length:
            excess = len(actual_ids) - context_length
            body_ids = body_ids[: max(1, len(body_ids) - excess)]
        else:
            deficit = context_length - len(actual_ids)
            pad_words = [_PROMPT_VOCAB[rng.randrange(v_len)] for _ in range(max(4, deficit))]
            body_ids.extend(tok.encode(" " + " ".join(pad_words), add_special_tokens=False)[:deficit])
        prompt_text = tok.decode(header_ids + body_ids + footer_ids, skip_special_tokens=False)
        actual_ids = tok.encode(prompt_text, add_special_tokens=False)

    return prompt_text, len(actual_ids)


# ---------------------------------------------------------------------------
# Streaming Clients (OpenAI-compatible `/v1/*` + SGLang `/generate` + Mock)
# ---------------------------------------------------------------------------

class StreamingClientProtocol(Protocol):
    async def stream_request(
        self,
        *,
        request_id: str,
        prompt: str,
        prompt_tokens: int,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        is_warmup: bool = False,
        t_arrive_override: float | None = None,
    ) -> StreamRequestTrace: ...


class MockStreamingClient:
    """Deterministic time-consistent streaming client for --dry-run & CPU tests (#13).

    All reported timestamps (`t_arrive`, `t_first`, `t_tokens`, `t_finish`,
    `queue_wait_s`) live in one consistent unscaled virtual clock: real asyncio
    sleeps and semaphore waits are scaled by `1 / time_scale` into virtual time.
    """

    def __init__(
        self,
        *,
        base_ttft_s: float = 0.05,
        base_itl_ms: float = 10.0,
        per_concurrent_itl_penalty_ms: float = 1.5,
        max_concurrent_slots: int = 8,
        seed: int = 0,
        time_scale: float = 0.01,
        short_stream_tokens: int | None = None,
    ) -> None:
        self.base_ttft_s = base_ttft_s
        self.base_itl_ms = base_itl_ms
        self.per_concurrent_itl_penalty_ms = per_concurrent_itl_penalty_ms
        self.max_concurrent_slots = max_concurrent_slots
        self.time_scale = max(1e-6, time_scale) if time_scale > 0 else 0.0
        self.short_stream_tokens = short_stream_tokens
        self._rng = random.Random(seed)
        self._t0_real = time.perf_counter()
        self._sem: asyncio.Semaphore | None = None
        self._in_flight = 0
        self.warmup_calls: list[dict[str, Any]] = []
        self.measured_calls: list[dict[str, Any]] = []

    def _get_sem(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_concurrent_slots)
        return self._sem

    def _virtual_now(self, real_t: float | None = None) -> float:
        now = time.perf_counter() if real_t is None else real_t
        if self.time_scale > 0:
            return self._t0_real + (now - self._t0_real) / self.time_scale
        return now

    async def stream_request(
        self,
        *,
        request_id: str,
        prompt: str,
        prompt_tokens: int,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        is_warmup: bool = False,
        t_arrive_override: float | None = None,
    ) -> StreamRequestTrace:
        rec = {
            "request_id": request_id,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        }
        if is_warmup:
            self.warmup_calls.append(rec)
        else:
            self.measured_calls.append(rec)

        sem = self._get_sem()
        t_arrive = self._virtual_now(t_arrive_override)
        async with sem:
            t_admit = max(t_arrive, self._virtual_now())
            queue_wait_s = max(0.0, t_admit - t_arrive)
            self._in_flight += 1
            try:
                conc = self._in_flight
                sim_ttft = self.base_ttft_s * (1.0 + 0.05 * max(0, conc - 1))
                if self.time_scale > 0:
                    await asyncio.sleep(sim_ttft * self.time_scale)
                t_first = t_admit + sim_ttft

                n_emit = (
                    min(max_new_tokens, self.short_stream_tokens)
                    if self.short_stream_tokens is not None
                    else max_new_tokens
                )
                t_tokens: list[float] = [t_first]
                cur_t = t_first
                for _ in range(max(0, n_emit - 1)):
                    jitter = self._rng.uniform(-0.05, 0.05) * self.base_itl_ms
                    step_ms = max(
                        0.1,
                        self.base_itl_ms
                        + self.per_concurrent_itl_penalty_ms * max(0, conc - 1)
                        + jitter,
                    )
                    if self.time_scale > 0:
                        await asyncio.sleep((step_ms / 1000.0) * self.time_scale)
                    cur_t += step_ms / 1000.0
                    t_tokens.append(cur_t)

                # Include small stream tail in t_finish
                t_finish = cur_t + 0.0005
                is_short = bool(ignore_eos and n_emit < max_new_tokens)
                status = "short_stream" if is_short else "ok"
                err = f"short_stream:{n_emit}<{max_new_tokens}" if is_short else None
                return StreamRequestTrace(
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    output_tokens=n_emit,
                    t_arrive=t_arrive,
                    t_first=t_first,
                    t_tokens=t_tokens,
                    t_finish=t_finish,
                    queue_wait_s=queue_wait_s,
                    status=status,
                    error=err,
                    text="ok " * min(n_emit, 8),
                    chunk_token_counts=[1] * n_emit,
                    has_multi_token_chunks=False,
                    server_prompt_tokens=prompt_tokens,
                    finish_reason="length" if n_emit == max_new_tokens else "stop",
                    ignore_eos=ignore_eos,
                    expected_output_tokens=max_new_tokens,
                )
            finally:
                self._in_flight -= 1


class OpenAIStreamingClient:
    """Zero-dependency streaming client for OpenAI `/v1/*` and SGLang native `/generate`.

    Addresses review #3, #6, #7:
      - Uses a dedicated `ThreadPoolExecutor(max_workers=max(64, max_concurrency * 2))`
        so high concurrency is never silently serialized by `asyncio.to_thread`'s default pool.
      - Accepts `t_arrive_override` so client-side scheduling/queueing shows up in TTFT.
      - Sends `stream_options={"include_usage": True, "continuous_usage_stats": True}` on `/v1/*`
        and supports SGLang's native `/generate` endpoint for `meta_info` (`queue_time`,
        `spec_accept_length`, `completion_tokens`, `prompt_tokens`).
      - Records ONLY real measured chunk arrival timestamps (never fabricated sub-chunk
        interpolation) and stamps `t_finish` after full stream completion.
      - Flags short streams (`ignore_eos=True` and `n_out < max_new_tokens`) as `short_stream`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        endpoint: str = "/v1/completions",
        timeout_s: float = 600.0,
        max_concurrency: int = 64,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.max_workers = max(64, int(max_concurrency) * 2)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="oasiskv_stream",
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False)

    def __enter__(self) -> "OpenAIStreamingClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _build_payload(
        self,
        *,
        prompt: str,
        max_new_tokens: int,
        ignore_eos: bool,
        temperature: float,
    ) -> dict[str, Any]:
        if self.endpoint.rstrip("/") == "/generate":
            # SGLang native streaming endpoint exposing full `meta_info`
            return {
                "text": prompt,
                "stream": True,
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "ignore_eos": ignore_eos,
                },
            }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": True,
            "ignore_eos": ignore_eos,
            "stream_options": {
                "include_usage": True,
                "continuous_usage_stats": True,
            },
        }
        if self.endpoint.endswith("/chat/completions"):
            payload["messages"] = [{"role": "user", "content": prompt}]
        else:
            payload["prompt"] = prompt
        return payload

    def _stream_sync(
        self,
        *,
        request_id: str,
        prompt: str,
        prompt_tokens: int,
        max_new_tokens: int,
        ignore_eos: bool,
        temperature: float,
        t_arrive: float,
    ) -> StreamRequestTrace:
        parsed = urllib.parse.urlparse(self.base_url + self.endpoint)
        is_https = parsed.scheme == "https"
        conn_cls = http.client.HTTPSConnection if is_https else http.client.HTTPConnection
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if is_https else 80)

        payload = self._build_payload(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            temperature=temperature,
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
        }

        t_first: float | None = None
        t_chunks: list[float] = []
        chunk_tok_counts: list[int] = []
        text_parts: list[str] = []
        n_out = 0
        server_prompt_toks: int | None = None
        queue_wait: float | None = None
        mtp_accept: float | None = None
        finish_reason: str | None = None
        is_native = self.endpoint.rstrip("/") == "/generate"

        conn = conn_cls(host, port, timeout=self.timeout_s)
        try:
            conn.request(
                "POST",
                parsed.path + (f"?{parsed.query}" if parsed.query else ""),
                body=body,
                headers=headers,
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")[:500]
                status = "oom" if "out of memory" in err_txt.lower() or resp.status == 507 else "error"
                return StreamRequestTrace(
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    output_tokens=0,
                    t_arrive=t_arrive,
                    t_first=None,
                    t_tokens=[],
                    t_finish=time.perf_counter(),
                    status=status,
                    error=f"HTTP {resp.status}: {err_txt}",
                    ignore_eos=ignore_eos,
                    expected_output_tokens=max_new_tokens,
                )

            prev_native_text_len = 0
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                now = time.perf_counter()
                piece = ""
                if is_native:
                    full_txt = str(ev.get("text") or "")
                    if len(full_txt) > prev_native_text_len:
                        piece = full_txt[prev_native_text_len:]
                        prev_native_text_len = len(full_txt)
                else:
                    choices = ev.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("finish_reason") is not None:
                            finish_reason = str(c0["finish_reason"])
                        if "text" in c0 and c0["text"]:
                            piece = str(c0["text"])
                        elif "delta" in c0 and isinstance(c0["delta"], dict):
                            piece = (
                                str(c0["delta"].get("content") or "")
                                + str(c0["delta"].get("reasoning_content") or "")
                            )

                usage = ev.get("usage") or {}
                meta = ev.get("meta_info") or {}
                if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
                    server_prompt_toks = int(usage["prompt_tokens"])
                elif "prompt_tokens" in meta and meta["prompt_tokens"] is not None:
                    server_prompt_toks = int(meta["prompt_tokens"])

                if "queue_time" in meta and meta["queue_time"] is not None:
                    queue_wait = float(meta["queue_time"])
                if "spec_accept_length" in meta and meta["spec_accept_length"] is not None:
                    mtp_accept = float(meta["spec_accept_length"])
                if "finish_reason" in meta and meta["finish_reason"] is not None:
                    fr = meta["finish_reason"]
                    finish_reason = str(fr.get("type", fr) if isinstance(fr, dict) else fr)

                reported_out = int(
                    usage.get("completion_tokens")
                    or meta.get("completion_tokens")
                    or 0
                )

                if piece or reported_out > n_out:
                    if t_first is None:
                        t_first = now
                    delta_toks = (reported_out - n_out) if reported_out > n_out else 1
                    # Record ONLY the real chunk arrival timestamp — never interpolate fake sub-chunk ITLs
                    t_chunks.append(now)
                    chunk_tok_counts.append(delta_toks)
                    n_out = max(n_out + delta_toks, reported_out)
                    if piece:
                        text_parts.append(piece)

            # Stamp true stream-end time including tail (never drop tail by taking t_chunks[-1])
            t_finish = time.perf_counter()
            if t_first is not None and t_finish < t_first:
                t_finish = t_first

            has_multi = any(c > 1 for c in chunk_tok_counts)
            if n_out <= 0:
                status = "error"
                err_msg: str | None = "zero_tokens_streamed"
            elif ignore_eos and n_out < max_new_tokens:
                status = "short_stream"
                err_msg = f"short_stream:{n_out}<{max_new_tokens}"
            else:
                status = "ok"
                err_msg = None

            return StreamRequestTrace(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                output_tokens=n_out,
                t_arrive=t_arrive,
                t_first=t_first,
                t_tokens=t_chunks,
                t_finish=t_finish,
                queue_wait_s=queue_wait,
                status=status,
                error=err_msg,
                mtp_accept_len=mtp_accept,
                text="".join(text_parts),
                chunk_token_counts=chunk_tok_counts,
                has_multi_token_chunks=has_multi,
                server_prompt_tokens=server_prompt_toks,
                finish_reason=finish_reason,
                ignore_eos=ignore_eos,
                expected_output_tokens=max_new_tokens,
            )
        except Exception as exc:
            return StreamRequestTrace(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                output_tokens=n_out,
                t_arrive=t_arrive,
                t_first=t_first,
                t_tokens=t_chunks,
                t_finish=time.perf_counter(),
                status="error",
                error=str(exc),
                text="".join(text_parts),
                chunk_token_counts=chunk_tok_counts,
                has_multi_token_chunks=any(c > 1 for c in chunk_tok_counts),
                server_prompt_tokens=server_prompt_toks,
                finish_reason=finish_reason,
                ignore_eos=ignore_eos,
                expected_output_tokens=max_new_tokens,
            )
        finally:
            conn.close()

    async def stream_request(
        self,
        *,
        request_id: str,
        prompt: str,
        prompt_tokens: int,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        is_warmup: bool = False,
        t_arrive_override: float | None = None,
    ) -> StreamRequestTrace:
        t_arrive = time.perf_counter() if t_arrive_override is None else float(t_arrive_override)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self._stream_sync(
                request_id=request_id,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                temperature=temperature,
                t_arrive=t_arrive,
            ),
        )


# ---------------------------------------------------------------------------
# High-Level S2 & S3 Runners (with G5 warmups, unique full-length prompts, G7 median)
# ---------------------------------------------------------------------------

async def run_s2_concurrency_sweep(
    client: StreamingClientProtocol,
    *,
    arm: str,
    batch_sizes: Sequence[int] = (1, 2, 4, 8),
    context_length: int = 32_768,
    output_tokens: int = 256,
    warmup_output_tokens: int = 16,
    n_repeats: int = 3,
    discard_first_measured: bool = False,
    tokenizer: Any | None = None,
    run_nonce: str | None = None,
) -> dict[str, Any]:
    """Run Guardrail-compliant S2 concurrency sweep with per-(B, L) warmups (G5/G6/G7)."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    nonce = run_nonce if run_nonce is not None else uuid.uuid4().hex[:12]
    all_runs: list[dict[str, Any]] = []
    aggregated: list[dict[str, Any]] = []

    for bs in batch_sizes:
        # G5: Explicit warmup at exact (arm, B, L) batch shape with unique non-cacheable prompts!
        warmup_prompts = [
            build_synthetic_prompt(
                context_length,
                seed_key=(nonce, arm, "s2_warmup", bs, context_length, i),
                tokenizer=tok,
            )
            for i in range(bs)
        ]
        t_warm_start = time.perf_counter()
        await asyncio.gather(
            *[
                client.stream_request(
                    request_id=f"warmup_{arm}_B{bs}_L{context_length}_{i}",
                    prompt=pr,
                    prompt_tokens=n_tok,
                    max_new_tokens=warmup_output_tokens,
                    ignore_eos=True,
                    is_warmup=True,
                    t_arrive_override=t_warm_start,
                )
                for i, (pr, n_tok) in enumerate(warmup_prompts)
            ]
        )

        total_iters = n_repeats + (1 if discard_first_measured else 0)
        repeat_summaries: list[S2BatchSummary] = []
        for rep in range(total_iters):
            batch_prompts = [
                build_synthetic_prompt(
                    context_length,
                    seed_key=(nonce, arm, "s2", bs, context_length, rep, i),
                    tokenizer=tok,
                )
                for i in range(bs)
            ]
            t_batch_start = time.perf_counter()
            coros = [
                client.stream_request(
                    request_id=f"s2_{arm}_B{bs}_L{context_length}_r{rep}_{i}",
                    prompt=pr,
                    prompt_tokens=n_tok,
                    max_new_tokens=output_tokens,
                    ignore_eos=True,
                    is_warmup=False,
                    t_arrive_override=t_batch_start,
                )
                for i, (pr, n_tok) in enumerate(batch_prompts)
            ]
            traces = list(await asyncio.gather(*coros))
            if discard_first_measured and rep == 0:
                continue
            summary = summarize_s2_batch(
                traces,
                arm=arm,
                batch_size=bs,
                context_length=context_length,
                target_output_tokens=output_tokens,
            )
            repeat_summaries.append(summary)
            all_runs.append({"repeat": rep, "summary": summary.to_dict()})

        agg_tps_vals = [s.agg_decode_tps for s in repeat_summaries]
        ttft_p50_vals = [s.ttft_p50_s for s in repeat_summaries if s.ttft_p50_s is not None]
        itl_p99_vals = [s.itl_p99_ms for s in repeat_summaries if s.itl_p99_ms is not None]
        # True median repeat sorted by agg_decode_tps (#14), not by run index!
        sorted_by_tps = sorted(repeat_summaries, key=lambda s: s.agg_decode_tps)
        median_rep = sorted_by_tps[len(sorted_by_tps) // 2]
        aggregated.append(
            {
                "arm": arm,
                "batch_size": bs,
                "context_length": context_length,
                "output_tokens": output_tokens,
                "n_repeats": len(repeat_summaries),
                "run_nonce": nonce,
                "agg_decode_tps": bootstrap_ci(agg_tps_vals, stat="median", seed=bs),
                "ttft_p50_s": bootstrap_ci(ttft_p50_vals, stat="median", seed=bs) if ttft_p50_vals else None,
                "itl_p99_ms": bootstrap_ci(itl_p99_vals, stat="median", seed=bs) if itl_p99_vals else None,
                "median_summary": median_rep.to_dict(),
            }
        )

    return {"arm": arm, "run_nonce": nonce, "runs": all_runs, "aggregated": aggregated}


async def run_s3_open_loop(
    client: StreamingClientProtocol,
    *,
    arm: str,
    rate_rps: float,
    num_requests: int,
    context_length: int,
    output_tokens: int,
    slo: SLOConfig,
    seed: int = 42,
    warmup_requests: int = 2,
    time_scale: float = 1.0,
    tokenizer: Any | None = None,
    run_nonce: str | None = None,
) -> tuple[S3GoodputSummary, list[StreamRequestTrace]]:
    """Open-loop Poisson serving runner measuring goodput under pre-registered SLOs."""
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    nonce = run_nonce if run_nonce is not None else uuid.uuid4().hex[:12]

    # G5 warmup with unique non-cacheable full-length prompts
    if warmup_requests > 0:
        warm_prompts = [
            build_synthetic_prompt(
                context_length,
                seed_key=(nonce, arm, "s3_warmup", rate_rps, context_length, i),
                tokenizer=tok,
            )
            for i in range(warmup_requests)
        ]
        t_w = time.perf_counter()
        await asyncio.gather(
            *[
                client.stream_request(
                    request_id=f"s3_warmup_{i}",
                    prompt=pr,
                    prompt_tokens=n_tok,
                    max_new_tokens=min(16, output_tokens),
                    ignore_eos=True,
                    is_warmup=True,
                    t_arrive_override=t_w,
                )
                for i, (pr, n_tok) in enumerate(warm_prompts)
            ]
        )

    # Pre-generate all prompts BEFORE starting the Poisson clock so prompt creation never skews arrivals
    req_prompts = [
        build_synthetic_prompt(
            context_length,
            seed_key=(nonce, arm, "s3", rate_rps, context_length, seed, idx),
            tokenizer=tok,
        )
        for idx in range(num_requests)
    ]

    offsets = generate_poisson_arrivals(rate_rps, num_requests, seed=seed)
    t0 = time.perf_counter()

    async def _dispatch(idx: int, offset_s: float) -> StreamRequestTrace:
        target_t = t0 + offset_s * time_scale
        sleep_s = target_t - time.perf_counter()
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)
        pr, n_tok = req_prompts[idx]
        # Stamp t_arrive at scheduled target_t (#3) so any client/server queuing shows in TTFT!
        return await client.stream_request(
            request_id=f"s3_{arm}_r{rate_rps}_{idx:04d}",
            prompt=pr,
            prompt_tokens=n_tok,
            max_new_tokens=output_tokens,
            ignore_eos=True,
            is_warmup=False,
            t_arrive_override=target_t,
        )

    tasks = [asyncio.create_task(_dispatch(i, off)) for i, off in enumerate(offsets)]
    traces = list(await asyncio.gather(*tasks))
    summary = summarize_s3_goodput(
        traces,
        arm=arm,
        rate_rps=rate_rps,
        context_length=context_length,
        target_output_tokens=output_tokens,
        slo=slo,
    )
    return summary, traces


def abab_arm_schedule(arm_a: str, arm_b: str, n_blocks: int = 3) -> list[str]:
    """Generate ABAB-interleaved arm execution order (Guardrail G7)."""
    order: list[str] = []
    for i in range(n_blocks):
        if i % 2 == 0:
            order.extend([arm_a, arm_b])
        else:
            order.extend([arm_b, arm_a])
    return order


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OasisKV Paper Systems Benchmark (Table E / S1 / S2 / S3)")
    ap.add_argument("--mode", choices=("env", "s1", "s2", "s3", "all"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="Use deterministic MockStreamingClient (CPU-safe)")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--endpoint", default="/v1/completions", help="/v1/completions, /v1/chat/completions, or /generate")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--arm", default="oasiskv")
    ap.add_argument("--batch-sizes", default="1,2,4")
    ap.add_argument("--context-length", type=int, default=32_768)
    ap.add_argument("--output-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--poisson-rate", type=float, default=2.0)
    ap.add_argument("--poisson-requests", type=int, default=8)
    ap.add_argument("--slo-ttft-s", type=float, default=5.0)
    ap.add_argument("--slo-tpot-ms", type=float, default=50.0)
    ap.add_argument("--output-jsonl", default="")
    args = ap.parse_args(list(argv) if argv is not None else None)

    out: dict[str, Any] = {}
    if args.mode in ("env", "all"):
        env = collect_environment()
        out["table_e"] = env.to_dict()
        out["table_e_markdown"] = format_table_e_markdown(env)

    if args.mode in ("s1", "all"):
        spec = S1ModelSpec(
            model=args.model,
            w_dtype="bf16",
            weights_gib=16.0,
            runtime_overhead_gib=4.0,
            total_vram_gib=80.0,
            n_attn_layers=36,
            n_kv_heads=8,
            head_dim=128,
        )
        s1_rows = [
            compute_s1_accounting(spec, arm="unmodified_bf16", context_length=args.context_length),
            compute_s1_accounting(
                spec,
                arm="oasiskv_int8",
                context_length=args.context_length,
                resident_tokens=2048,
                host_kv_bytes=1.0,
            ),
        ]
        out["table_s1"] = [r.to_dict() for r in s1_rows]

    client: StreamingClientProtocol = (
        MockStreamingClient(time_scale=0.001)
        if args.dry_run
        else OpenAIStreamingClient(args.base_url, args.model, endpoint=args.endpoint)
    )
    try:
        if args.mode in ("s2", "all"):
            bs_list = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
            out["table_s2"] = asyncio.run(
                run_s2_concurrency_sweep(
                    client,
                    arm=args.arm,
                    batch_sizes=bs_list,
                    context_length=args.context_length,
                    output_tokens=args.output_tokens,
                    n_repeats=args.repeats,
                )
            )

        if args.mode in ("s3", "all"):
            slo = SLOConfig(max_ttft_s=args.slo_ttft_s, max_tpot_ms=args.slo_tpot_ms)
            s3_sum, _ = asyncio.run(
                run_s3_open_loop(
                    client,
                    arm=args.arm,
                    rate_rps=args.poisson_rate,
                    num_requests=args.poisson_requests,
                    context_length=args.context_length,
                    output_tokens=args.output_tokens,
                    slo=slo,
                    time_scale=0.001 if args.dry_run else 1.0,
                )
            )
            out["table_s3"] = s3_sum.to_dict()
    finally:
        if isinstance(client, OpenAIStreamingClient):
            client.close()

    if args.output_jsonl:
        write_jsonl(args.output_jsonl, [out])
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
