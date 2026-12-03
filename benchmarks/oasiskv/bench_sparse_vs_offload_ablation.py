"""4-Way Factor Ablation: Isolating Sparse Attention Speedup vs. RAM Offload Cost.

Directly addresses zellige-ai/basinkv#2 by measuring four controlled arms on the
same GPU, KV geometry, query stream, and compute load:

  1. Dense KV in VRAM (stock):
       Full S-token FP16/BF16 KV resident in HBM; Flash/SDPA over all S tokens.
  2. Dense KV offloaded to RAM (naive sync host streaming, akin to llama.cpp -nkvo):
       Full S-token FP16/BF16 KV in pinned host RAM streamed synchronously H2D
       per layer before dense SDPA. (Best-case PCIe-bound full-KV offload.)
  3. Sparse KV in VRAM (0 PCIe traffic):
       Identical BasinKV W-token hot slab + SphereIndex/Quest scoring + Top-K +
       successor co-fetch + GPU delta select/evict/rebind + fused gather kernel +
       hot-slab SDPA, EXCEPT the cold KV pool resides in GPU HBM VRAM
       (HBM->HBM gather, 0 PCIe traffic).
  4. Full BasinKV (sparse + RAM offload over PCIe UVA):
       Exact same code path, CUDA kernels, multi-stream CUDA Graph, and admitted
       blocks as Arm 3, with the cold KV pool in pinned host RAM accessed via
       pre-mapped CUDA UVA device pointers on the async background stream.

Both measurement regimes are reported for every context length:
  - Attention + KV Management Only (0 ms FFN compute): exposes raw HBM-gather vs.
    PCIe-UVA-gather cost unmasked by model compute, plus the W-token SDPA floor.
  - Overlapped Full-Step Decode (calibrated HBM-streaming FFN/MoE compute proxy
    between layers): shows realistic end-to-end tok/s and how much PCIe UVA
    prefetch latency hides behind FFN/MoE compute on the background stream.

By default, Arms 1, 3, 4, the W-slab SDPA floor, and the FFN compute proxy all
execute inside identical CUDA Graphs (matching production SGLang / llama.cpp
zero-Python-overhead execution; pass `--no-cuda-graph` for eager comparison).
All four arms decode 1 token per step (d=0 zero-speculation lookahead) with
identical FFN compute work and identical `F.scaled_dot_product_attention` calls.
Production pool invariants in `src/oasiskv/` are untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F

from oasiskv import (
    AsyncPrefetchCoordinator,
    OasisConfig,
    TieredKVPool,
    sparse_working_set_attention,
)
from oasiskv.selector import propagate_successor_scores


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelPreset:
    name: str
    description: str
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int = 16
    quest_alpha: float = 1.0
    default_compute_ms: float = 6.0


PRESETS: dict[str, ModelPreset] = {
    "qwen35_35b_a3b": ModelPreset(
        name="qwen35_35b_a3b",
        description="Qwen3.5/3.6-35B-A3B hybrid MoE (10 full-attn layers, H_q=16, H_kv=2, D=256)",
        num_layers=10,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        block_size=16,
        quest_alpha=0.25,
        # ~6.0 ms non-attention MoE + 30 GDN layers per step on A100-80GB (~150 tok/s stock ceiling)
        default_compute_ms=6.0,
    ),
    "llama3_8b": ModelPreset(
        name="llama3_8b",
        description="Llama-3-8B / Qwen-8B dense (32 full-attn layers, H_q=32, H_kv=8, D=128)",
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        block_size=16,
        quest_alpha=1.0,
        # ~9.0 ms non-attention dense FP16 weight-read compute (~16 GB @ ~1.8 TB/s on A100-80GB)
        default_compute_ms=9.0,
    ),
}

INDEX_MODE_TO_QUANT: dict[str, Literal["none", "int8", "sphere_int4"]] = {
    "sphere_int4": "sphere_int4",
    "quest_fp16": "none",
    "quest_int8": "int8",
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


# ---------------------------------------------------------------------------
# Hardware & Bandwidth Probes
# ---------------------------------------------------------------------------

def _query_nvidia_smi_pcie() -> dict[str, Any]:
    fields = [
        "name",
        "driver_version",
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
        line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= len(fields):
            return {
                "driver_version": parts[1],
                "pcie_gen_current": parts[2],
                "pcie_gen_max": parts[3],
                "pcie_width_current": parts[4],
                "pcie_width_max": parts[5],
            }
    except Exception:
        pass
    return {}


def measure_pcie_h2d_gbps(device: torch.device, size_mb: int = 256) -> float:
    n_elems = (size_mb * 1024 * 1024) // 2
    host = torch.ones(n_elems, dtype=torch.float16, pin_memory=True)
    dev = torch.empty(n_elems, dtype=torch.float16, device=device)
    dev.copy_(host, non_blocking=False)
    torch.cuda.synchronize(device)
    iters = 8
    t0 = time.perf_counter()
    for _ in range(iters):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    del host, dev
    torch.cuda.empty_cache()
    return (size_mb * iters / 1024.0) / dt


def measure_hbm_copy_gbps(device: torch.device, size_mb: int = 256) -> float:
    """Effective D2D read+write HBM bandwidth (2 * size_mb / dt)."""
    n_elems = (size_mb * 1024 * 1024) // 2
    src = torch.ones(n_elems, dtype=torch.float16, device=device)
    dst = torch.empty(n_elems, dtype=torch.float16, device=device)
    dst.copy_(src)
    torch.cuda.synchronize(device)
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    del src, dst
    torch.cuda.empty_cache()
    return (2.0 * size_mb * iters / 1024.0) / dt


def collect_hardware_profile(device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024**3)
    host_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    pcie_gbps = measure_pcie_h2d_gbps(device)
    hbm_gbps = measure_hbm_copy_gbps(device)
    smi = _query_nvidia_smi_pcie()
    return {
        "gpu_name": props.name,
        "vram_gib": round(total_vram_gb, 2),
        "host_ram_gib": round(host_ram_gb, 2),
        "pcie_h2d_pinned_gbps": round(pcie_gbps, 2),
        "hbm_copy_gbps": round(hbm_gbps, 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        **smi,
    }


# ---------------------------------------------------------------------------
# CUDA Graph Capture Helper
# ---------------------------------------------------------------------------

def capture_cuda_graph(device: torch.device, body_fn: Callable[[], None], warmup_runs: int = 2) -> torch.cuda.CUDAGraph:
    """Warm up `body_fn` on a side stream and capture it cleanly into a CUDA Graph."""
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(warmup_runs):
            body_fn()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body_fn()
    torch.cuda.synchronize(device)
    return g


# ---------------------------------------------------------------------------
# Calibrated HBM-Streaming FFN/MoE Compute Proxy
# ---------------------------------------------------------------------------

class FFNComputeProxy:
    """Calibrated rotating-bank HBM weight-read GEMV proxy for non-attention compute.

    Uses 8 rotating (4096, 8192) weight banks (~512 MiB total in FP16/BF16, well
    above A100's 40 MiB L2 cache) so every projection streams real weights from
    HBM and competes realistically for HBM bandwidth and SM issue slots.
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        num_layers: int,
        target_step_ms: float,
        use_cuda_graph: bool = True,
        hidden: int = 4096,
        bank_cols: int = 8192,
        num_banks: int = 8,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.num_layers = num_layers
        self.target_step_ms = target_step_ms
        self.use_cuda_graph = use_cuda_graph
        self.bank_cols = bank_cols
        self.banks = [
            torch.randn(hidden, bank_cols, dtype=dtype, device=device) * 0.02
            for _ in range(num_banks)
        ]
        self.x = torch.randn(1, hidden, dtype=dtype, device=device)
        self.full_calls = 0
        self.rem_cols = 0
        self.measured_step_ms = 0.0
        self._calibrate()

    def _run_one_layer(self, layer: int, full_calls: int, rem_cols: int) -> None:
        n_banks = len(self.banks)
        base = layer * max(1, full_calls + (1 if rem_cols > 0 else 0))
        for k in range(full_calls):
            _ = self.x @ self.banks[(base + k) % n_banks]
        if rem_cols > 0:
            _ = self.x @ self.banks[(base + full_calls) % n_banks][:, :rem_cols]

    def _time_config(self, full_calls: int, rem_cols: int, steps: int = 12) -> float:
        def _step() -> None:
            for l in range(self.num_layers):
                self._run_one_layer(l, full_calls, rem_cols)

        if self.use_cuda_graph:
            g = capture_cuda_graph(self.device, _step, warmup_runs=2)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            for _ in range(steps):
                g.replay()
            torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
            del g
            return dt_ms

        for _ in range(2):
            _step()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(steps):
            _step()
        torch.cuda.synchronize(self.device)
        return (time.perf_counter() - t0) * 1000.0 / steps

    def _calibrate(self) -> None:
        if self.target_step_ms <= 0.0:
            self.full_calls = 0
            self.rem_cols = 0
            self.measured_step_ms = 0.0
            return
        ms_1 = self._time_config(1, 0, steps=10)
        ms_2 = self._time_config(2, 0, steps=10)
        ms_per_bank = max(1e-4, ms_2 - ms_1)
        launch_base = max(0.0, ms_1 - ms_per_bank)
        est_banks = max(0.05, (self.target_step_ms - launch_base) / ms_per_bank)
        full = int(est_banks)
        frac = est_banks - full
        rem = int(round(frac * self.bank_cols / 256.0)) * 256
        if rem >= self.bank_cols:
            full += 1
            rem = 0
        if full == 0 and rem == 0:
            rem = 256

        # Refine once against actual graphed timing
        cur_ms = self._time_config(full, rem, steps=12)
        if cur_ms > 0:
            total_cols = full * self.bank_cols + rem
            scaled_cols = max(256, int(round(total_cols * (self.target_step_ms / cur_ms) / 256.0)) * 256)
            full = scaled_cols // self.bank_cols
            rem = scaled_cols % self.bank_cols

        self.full_calls = full
        self.rem_cols = rem
        trials = [self._time_config(full, rem, steps=15) for _ in range(3)]
        self.measured_step_ms = statistics.median(trials)

    def run_layer(self, layer: int) -> None:
        self._run_one_layer(layer, self.full_calls, self.rem_cols)

    def cleanup(self) -> None:
        self.banks.clear()
        del self.x


# ---------------------------------------------------------------------------
# Symmetric Sparse Runner (Arm 3: VRAM Cold Pool vs Arm 4: Host Pinned UVA)
# ---------------------------------------------------------------------------

class AblationSparseRunner:
    """Runs identical BasinKV scoring, selection, eviction, gather, and attention.

    The ONLY difference between `cold_location="vram"` (Arm 3) and
    `cold_location="host_uva"` (Arm 4) is whether the device pointers passed to
    `fused_select_and_gather_*_dev` point to GPU HBM or UVA-mapped pinned host RAM.
    """

    def __init__(
        self,
        cfg: OasisConfig,
        device: torch.device,
        cold_location: Literal["vram", "host_uva"],
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("AblationSparseRunner requires a CUDA device")
        self.cfg = cfg
        self.device = device
        self.cold_location = cold_location

        if cold_location == "vram":
            pool_cfg = OasisConfig(
                num_layers=cfg.num_layers,
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                block_size=cfg.block_size,
                max_seq_len=cfg.max_seq_len,
                resident_tokens=cfg.resident_tokens,
                sink_blocks=cfg.sink_blocks,
                local_blocks=cfg.local_blocks,
                transfer_cap_c=cfg.transfer_cap_c,
                kv_dtype=cfg.kv_dtype,
                pcie_quant=cfg.pcie_quant,
                gqa_reduce=cfg.gqa_reduce,
                batch_size=cfg.batch_size,
                index_quant=cfg.index_quant,
                sphere_beta=cfg.sphere_beta,
                sphere_rope_dim=cfg.sphere_rope_dim,
                lazy_cpu_alloc=True,
                quest_alpha=cfg.quest_alpha,
                successor_cofetch=cfg.successor_cofetch,
            )
            self.pool = TieredKVPool(pool_cfg, device=device)
            L = cfg.num_layers
            H = cfg.total_kv_heads
            M = cfg.max_blocks
            B = cfg.block_size
            D = cfg.head_dim
            if cfg.pcie_quant == "int8":
                self.vram_cold_k = torch.empty((L, H, M, B, D), dtype=torch.int8, device=device)
                self.vram_cold_v = torch.empty((L, H, M, B, D), dtype=torch.int8, device=device)
                self.vram_cold_ks = torch.empty((L, H, M, B, 1), dtype=torch.float32, device=device)
                self.vram_cold_vs = torch.empty((L, H, M, B, 1), dtype=torch.float32, device=device)
                self._dev_ck = [self.vram_cold_k[l].data_ptr() for l in range(L)]
                self._dev_cv = [self.vram_cold_v[l].data_ptr() for l in range(L)]
                self._dev_ks: list[int] | None = [self.vram_cold_ks[l].data_ptr() for l in range(L)]
                self._dev_vs: list[int] | None = [self.vram_cold_vs[l].data_ptr() for l in range(L)]
            else:
                self.vram_cold_k = torch.empty((L, H, M, B, D), dtype=cfg.kv_dtype, device=device)
                self.vram_cold_v = torch.empty((L, H, M, B, D), dtype=cfg.kv_dtype, device=device)
                self.vram_cold_ks = None
                self.vram_cold_vs = None
                self._dev_ck = [self.vram_cold_k[l].data_ptr() for l in range(L)]
                self._dev_cv = [self.vram_cold_v[l].data_ptr() for l in range(L)]
                self._dev_ks = None
                self._dev_vs = None
        else:
            if cfg.lazy_cpu_alloc:
                raise ValueError("host_uva arm requires lazy_cpu_alloc=False for pre-mapped UVA pointers")
            self.pool = TieredKVPool(cfg, device=device)
            self.vram_cold_k = None
            self.vram_cold_v = None
            self.vram_cold_ks = None
            self.vram_cold_vs = None
            self._dev_ck = self.pool._dev_cpu_k
            self._dev_cv = self.pool._dev_cpu_v
            self._dev_ks = self.pool._dev_cpu_ks
            self._dev_vs = self.pool._dev_cpu_vs

        assert self.pool._uva_ext is not None, "CUDA UVA extension failed to initialize"
        self._uva_ext = self.pool._uva_ext

        # Identical async background stream, events, and plan buffers
        c_buf = max(1, min(64, cfg.transfer_cap_c))
        h_tot = cfg.total_kv_heads
        self._gpu_admitted_acc = torch.zeros(1, dtype=torch.int64, device=device)
        self._plan_src = torch.empty((cfg.num_layers, h_tot, c_buf), dtype=torch.int64, device=device)
        self._plan_dst = torch.empty((cfg.num_layers, h_tot, c_buf), dtype=torch.int64, device=device)
        self._plan_valid = torch.empty((cfg.num_layers, h_tot, c_buf), dtype=torch.bool, device=device)
        self._neg_inf_scalar = torch.full((), float("-inf"), dtype=torch.float32, device=device)

        self.bg_stream = torch.cuda.Stream(device=device)
        self._graph_fg_attn_done = [torch.cuda.Event() for _ in range(cfg.num_layers)]
        self._bg_all_done = torch.cuda.Event()

    @property
    def cold_bytes_per_block(self) -> int:
        cfg = self.cfg
        if cfg.pcie_quant == "int8":
            return 2 * cfg.block_size * (cfg.head_dim * 1 + 4)
        elem = torch.empty((), dtype=cfg.kv_dtype).element_size()
        return 2 * cfg.block_size * cfg.head_dim * elem

    @torch.no_grad()
    def init_cold_storage(self, seq_len: int) -> None:
        """Populate non-zero cold storage once so OS/HBM pages are physically backed."""
        cfg = self.cfg
        pool = self.pool
        num_blocks = (seq_len + cfg.block_size - 1) // cfg.block_size
        if self.cold_location == "vram":
            assert self.vram_cold_k is not None and self.vram_cold_v is not None
            if cfg.pcie_quant == "int8":
                assert self.vram_cold_ks is not None and self.vram_cold_vs is not None
                self.vram_cold_k[:, :, :num_blocks].fill_(17)
                self.vram_cold_v[:, :, :num_blocks].fill_(-13)
                self.vram_cold_ks[:, :, :num_blocks].fill_(0.01)
                self.vram_cold_vs[:, :, :num_blocks].fill_(0.01)
            else:
                self.vram_cold_k[:, :, :num_blocks].fill_(0.17)
                self.vram_cold_v[:, :, :num_blocks].fill_(-0.13)
        else:
            assert pool.cpu_k is not None and pool.cpu_v is not None
            if cfg.pcie_quant == "int8":
                assert pool.cpu_k_scale is not None and pool.cpu_v_scale is not None
                pool.cpu_k[:, :, :num_blocks].fill_(17)
                pool.cpu_v[:, :, :num_blocks].fill_(-13)
                pool.cpu_k_scale[:, :, :num_blocks].fill_(0.01)
                pool.cpu_v_scale[:, :, :num_blocks].fill_(0.01)
            else:
                pool.cpu_k[:, :, :num_blocks].fill_(0.17)
                pool.cpu_v[:, :, :num_blocks].fill_(-0.13)
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def reset_state_synthetic(self, seq_len: int, seed: int) -> None:
        """Reset page index, hot slab, and page tables identically across Arm 3 and Arm 4."""
        cfg = self.cfg
        pool = self.pool
        torch.cuda.synchronize(self.device)
        num_blocks = (seq_len + cfg.block_size - 1) // cfg.block_size
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed + 1000)

        if cfg.index_quant == "sphere_int4":
            assert pool.sphere_packed is not None and pool.sphere_scale is not None and pool.sphere_radii is not None
            pool.sphere_packed[:, :, :num_blocks].copy_(
                torch.randint(
                    0, 256,
                    (cfg.num_layers, cfg.total_kv_heads, num_blocks, cfg.head_dim // 2),
                    dtype=torch.uint8,
                    device=self.device,
                    generator=gen,
                )
            )
            pool.sphere_scale[:, :, :num_blocks].uniform_(0.05, 0.25, generator=gen)
            pool.sphere_radii[:, :, :num_blocks].uniform_(0.1, 0.5, generator=gen)
        elif cfg.index_quant == "int8":
            assert (
                pool.k_min is not None
                and pool.k_max is not None
                and pool.k_min_scale is not None
                and pool.k_max_scale is not None
            )
            pool.k_min[:, :, :num_blocks].copy_(
                torch.randint(
                    -127, 0,
                    (cfg.num_layers, cfg.total_kv_heads, num_blocks, cfg.head_dim),
                    dtype=torch.int8,
                    device=self.device,
                    generator=gen,
                )
            )
            pool.k_max[:, :, :num_blocks].copy_(
                torch.randint(
                    1, 127,
                    (cfg.num_layers, cfg.total_kv_heads, num_blocks, cfg.head_dim),
                    dtype=torch.int8,
                    device=self.device,
                    generator=gen,
                )
            )
            pool.k_min_scale[:, :, :num_blocks].uniform_(0.005, 0.02, generator=gen)
            pool.k_max_scale[:, :, :num_blocks].uniform_(0.005, 0.02, generator=gen)
        else:
            assert pool.k_min is not None and pool.k_max is not None
            pool.k_min[:, :, :num_blocks].uniform_(-1.0, 0.0, generator=gen)
            pool.k_max[:, :, :num_blocks].uniform_(0.0, 1.0, generator=gen)

        pool.gpu_k.normal_(0.0, 0.2, generator=gen)
        pool.gpu_v.normal_(0.0, 0.2, generator=gen)

        pool.gpu_to_cpu.fill_(-1)
        pool.cpu_to_gpu.fill_(-1)
        pool.last_selected_step.zero_()

        local_start_blk = num_blocks - cfg.local_blocks
        last_blk = num_blocks - 1
        seed_start = local_start_blk - cfg.sparse_slots
        for l in range(cfg.num_layers):
            pool.req_layer_seq_len[0][l] = seq_len
            for b in range(cfg.sink_blocks):
                pool._bind_slot_all_heads(l, b, b)
            for b in range(local_start_blk, num_blocks):
                slot = pool.tail_slot if b == last_blk else pool._local_slot_for(b)
                pool._bind_slot_all_heads(l, slot, b)
            for idx, b in enumerate(range(seed_start, local_start_blk)):
                pool._bind_slot_all_heads(l, cfg.sparse_slot_start + idx, b)
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def build_eligible_masks(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(elig_scores_1_num_blks, elig_kernel_1_M)` matching sink/local exclusions."""
        cfg = self.cfg
        num_blocks = (seq_len + cfg.block_size - 1) // cfg.block_size
        local_start_blk = max(cfg.sink_blocks, num_blocks - cfg.local_blocks)
        elig_scores = torch.zeros((1, num_blocks), dtype=torch.bool, device=self.device)
        if local_start_blk > cfg.sink_blocks:
            elig_scores[0, cfg.sink_blocks : local_start_blk] = True
        elig_kernel = torch.zeros((1, cfg.max_blocks), dtype=torch.bool, device=self.device)
        if local_start_blk > cfg.sink_blocks:
            elig_kernel[0, cfg.sink_blocks : local_start_blk] = True
        return elig_scores, elig_kernel

    @torch.no_grad()
    def attend(self, q_tok: torch.Tensor, layer: int) -> torch.Tensor:
        return sparse_working_set_attention(q_tok, self.pool, layer)

    @torch.no_grad()
    def submit_lookahead_graph_safe(
        self,
        layer: int,
        q_lookahead: torch.Tensor,
        step_buf: torch.Tensor,
        num_blocks: int,
        elig_scores: torch.Tensor,
        elig_kernel: torch.Tensor,
    ) -> None:
        """100% CUDA-Graph-safe async lookahead prefetch matching production `pipeline.py`."""
        pool = self.pool
        cfg = self.cfg
        if cfg.transfer_cap_c <= 0 or cfg.sparse_slots <= 0:
            return
        fg_stream = torch.cuda.current_stream(self.device)
        self._graph_fg_attn_done[layer].record(fg_stream)
        self.bg_stream.wait_event(self._graph_fg_attn_done[layer])

        with torch.cuda.stream(self.bg_stream):
            scores = pool.quest_scores(q_lookahead, layer, num_valid_blocks=num_blocks)
            scores = torch.where(elig_scores, scores, self._neg_inf_scalar)
            if cfg.successor_cofetch:
                propagate_successor_scores(scores, in_place=True, neg_inf=self._neg_inf_scalar)
            topk_cpu = scores.topk(k=cfg.sparse_slots, dim=1, largest=True, sorted=True).indices.contiguous()

            src_b = self._plan_src[layer]
            dst_s = self._plan_dst[layer]
            adm_v = self._plan_valid[layer]
            if cfg.pcie_quant == "int8":
                assert self._dev_ks is not None and self._dev_vs is not None
                self._uva_ext.fused_select_and_gather_int8_fp16_dev(
                    topk_cpu,
                    pool.gpu_to_cpu[layer],
                    pool.cpu_to_gpu[layer],
                    pool.last_selected_step[layer],
                    src_b, dst_s, adm_v, self._gpu_admitted_acc,
                    self._dev_ck[layer], self._dev_cv[layer],
                    self._dev_ks[layer], self._dev_vs[layer],
                    pool.gpu_k[layer], pool.gpu_v[layer],
                    cfg.sink_blocks, cfg.local_slot_start, step_buf,
                    eligible_mask=elig_kernel,
                    h_per_req=cfg.num_kv_heads,
                )
            else:
                self._uva_ext.fused_select_and_gather_raw_dev(
                    topk_cpu,
                    pool.gpu_to_cpu[layer],
                    pool.cpu_to_gpu[layer],
                    pool.last_selected_step[layer],
                    src_b, dst_s, adm_v, self._gpu_admitted_acc,
                    self._dev_ck[layer], self._dev_cv[layer],
                    pool.gpu_k[layer], pool.gpu_v[layer],
                    cfg.sink_blocks, cfg.local_slot_start, step_buf,
                    eligible_mask=elig_kernel,
                    h_per_req=cfg.num_kv_heads,
                )

    @torch.no_grad()
    def join_bg_stream_graph_safe(self) -> None:
        """Join `bg_stream` back into the foreground stream at end of decode step."""
        self._bg_all_done.record(self.bg_stream)
        torch.cuda.current_stream(self.device).wait_event(self._bg_all_done)

    def reset_stats(self) -> None:
        torch.cuda.synchronize(self.device)
        self._gpu_admitted_acc.zero_()

    def sync_admitted_blocks(self) -> int:
        torch.cuda.synchronize(self.device)
        return int(self._gpu_admitted_acc.item())

    def cleanup(self) -> None:
        torch.cuda.synchronize(self.device)
        self.vram_cold_k = None
        self.vram_cold_v = None
        self.vram_cold_ks = None
        self.vram_cold_vs = None
        del self.pool


# ---------------------------------------------------------------------------
# Numerical & Behavioral Parity Verification (Arm 3 vs Arm 4 vs Production)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_arm3_vs_arm4_parity(
    device: torch.device,
    preset: ModelPreset,
    index_mode: str,
    host_quant: Literal["none", "int8"],
    kv_dtype: torch.dtype,
    quest_alpha: float,
    seed: int,
    use_cuda_graph: bool = True,
) -> dict[str, Any]:
    """Assert bit-exact parity across Arm 3 (Sparse VRAM), Arm 4 (BasinKV UVA), and production coordinator."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 77)

    L = min(4, preset.num_layers)
    S = 4096
    W = 512
    B = preset.block_size
    D = preset.head_dim
    num_blocks = S // B
    cfg = OasisConfig(
        num_layers=L,
        num_q_heads=preset.num_q_heads,
        num_kv_heads=preset.num_kv_heads,
        head_dim=D,
        block_size=B,
        max_seq_len=S + 64,
        resident_tokens=W,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=4,
        kv_dtype=kv_dtype,
        pcie_quant=host_quant,
        index_quant=INDEX_MODE_TO_QUANT[index_mode],
        quest_alpha=quest_alpha,
    )

    arm4 = AblationSparseRunner(cfg, device=device, cold_location="host_uva")
    arm3 = AblationSparseRunner(cfg, device=device, cold_location="vram")
    prod_pool = TieredKVPool(cfg, device=device)
    prod_coord = AsyncPrefetchCoordinator(prod_pool)

    needle_blk = 20
    needle_k = torch.ones(D, dtype=kv_dtype, device=device) * 1.5
    needle_v = torch.linspace(-1.5, 1.5, D, dtype=kv_dtype, device=device)
    full_k: list[torch.Tensor] = []
    full_v: list[torch.Tensor] = []
    for l in range(L):
        k = torch.randn((cfg.num_kv_heads, S, D), dtype=kv_dtype, device=device, generator=gen) * 0.15
        v = torch.randn((cfg.num_kv_heads, S, D), dtype=kv_dtype, device=device, generator=gen) * 0.15
        k[:, needle_blk * B + 5] = needle_k
        v[:, needle_blk * B + 5] = needle_v
        full_k.append(k)
        full_v.append(v)
        arm4.pool.prefill_layer(l, k, v)
        prod_pool.prefill_layer(l, k, v)

    # Clone Arm 4's exact initial state into Arm 3 (VRAM cold pool)
    assert arm4.pool.cpu_k is not None and arm4.pool.cpu_v is not None
    assert arm3.vram_cold_k is not None and arm3.vram_cold_v is not None
    arm3.vram_cold_k.copy_(arm4.pool.cpu_k, non_blocking=False)
    arm3.vram_cold_v.copy_(arm4.pool.cpu_v, non_blocking=False)
    if host_quant == "int8":
        assert (
            arm4.pool.cpu_k_scale is not None
            and arm4.pool.cpu_v_scale is not None
            and arm3.vram_cold_ks is not None
            and arm3.vram_cold_vs is not None
        )
        arm3.vram_cold_ks.copy_(arm4.pool.cpu_k_scale, non_blocking=False)
        arm3.vram_cold_vs.copy_(arm4.pool.cpu_v_scale, non_blocking=False)

    arm3.pool.gpu_k.copy_(arm4.pool.gpu_k)
    arm3.pool.gpu_v.copy_(arm4.pool.gpu_v)
    arm3.pool.gpu_to_cpu.copy_(arm4.pool.gpu_to_cpu)
    arm3.pool.cpu_to_gpu.copy_(arm4.pool.cpu_to_gpu)
    arm3.pool.last_selected_step.copy_(arm4.pool.last_selected_step)
    for l in range(L):
        arm3.pool.req_layer_seq_len[0][l] = S
    if cfg.index_quant == "sphere_int4":
        assert arm3.pool.sphere_packed is not None and arm4.pool.sphere_packed is not None
        assert arm3.pool.sphere_scale is not None and arm4.pool.sphere_scale is not None
        assert arm3.pool.sphere_radii is not None and arm4.pool.sphere_radii is not None
        assert arm3.pool.sphere_signs is not None and arm4.pool.sphere_signs is not None
        arm3.pool.sphere_packed.copy_(arm4.pool.sphere_packed)
        arm3.pool.sphere_scale.copy_(arm4.pool.sphere_scale)
        arm3.pool.sphere_radii.copy_(arm4.pool.sphere_radii)
        arm3.pool.sphere_signs.copy_(arm4.pool.sphere_signs)
    else:
        assert arm3.pool.k_min is not None and arm4.pool.k_min is not None
        assert arm3.pool.k_max is not None and arm4.pool.k_max is not None
        arm3.pool.k_min.copy_(arm4.pool.k_min)
        arm3.pool.k_max.copy_(arm4.pool.k_max)
        if arm3.pool.k_min_scale is not None and arm4.pool.k_min_scale is not None:
            assert arm3.pool.k_max_scale is not None and arm4.pool.k_max_scale is not None
            arm3.pool.k_min_scale.copy_(arm4.pool.k_min_scale)
            arm3.pool.k_max_scale.copy_(arm4.pool.k_max_scale)

    elig_scores, elig_kernel = arm3.build_eligible_masks(S)
    q_buf = torch.empty((cfg.num_q_heads, D), dtype=kv_dtype, device=device)
    step_buf = torch.zeros(1, dtype=torch.int64, device=device)
    out3_buf = [torch.empty((cfg.num_q_heads, D), dtype=kv_dtype, device=device) for _ in range(L)]
    out4_buf = [torch.empty((cfg.num_q_heads, D), dtype=kv_dtype, device=device) for _ in range(L)]
    outp_buf = [torch.empty((cfg.num_q_heads, D), dtype=kv_dtype, device=device) for _ in range(L)]

    def _run_step_arm3() -> None:
        for l in range(L):
            out3_buf[l].copy_(arm3.attend(q_buf, l))
            arm3.submit_lookahead_graph_safe(l, q_buf, step_buf, num_blocks, elig_scores, elig_kernel)
        arm3.join_bg_stream_graph_safe()

    def _run_step_arm4() -> None:
        for l in range(L):
            out4_buf[l].copy_(arm4.attend(q_buf, l))
            arm4.submit_lookahead_graph_safe(l, q_buf, step_buf, num_blocks, elig_scores, elig_kernel)
        arm4.join_bg_stream_graph_safe()

    def _run_step_prod() -> None:
        for l in range(L):
            outp_buf[l].copy_(sparse_working_set_attention(q_buf, prod_pool, l))
            prod_coord.submit_lookahead_graph_safe(l, q_buf, step_buf, elig_kernel)
        prod_coord.join_bg_stream_graph_safe()

    # Optional CUDA Graph capture for parity check (capture on step 0 with dummy q, then reset)
    q_init = torch.randn((cfg.num_q_heads, D), dtype=kv_dtype, device=device, generator=gen)
    q_buf.copy_(q_init)
    if use_cuda_graph:
        g3 = capture_cuda_graph(device, _run_step_arm3, warmup_runs=1)
        g4 = capture_cuda_graph(device, _run_step_arm4, warmup_runs=1)
        gp = capture_cuda_graph(device, _run_step_prod, warmup_runs=1)
        # Re-align all three state tables after warmup+capture by starting from identical post-capture state
        arm3.reset_stats()
        arm4.reset_stats()
        prod_coord.reset_stats()
    else:
        g3 = g4 = gp = None

    queries = [
        torch.randn((cfg.num_q_heads, D), dtype=kv_dtype, device=device, generator=gen)
        for _ in range(5)
    ]
    q_needle = needle_k.view(1, D).expand(cfg.num_q_heads, D).contiguous()
    queries.append(q_needle)

    max_diff_34 = 0.0
    max_diff_4p = 0.0

    for step, q in enumerate(queries, start=10):
        q_buf.copy_(q)
        step_buf.fill_(step)
        if use_cuda_graph:
            assert g3 is not None and g4 is not None and gp is not None
            g3.replay()
            g4.replay()
            gp.replay()
        else:
            _run_step_arm3()
            _run_step_arm4()
            _run_step_prod()
        torch.cuda.synchronize(device)
        for l in range(L):
            max_diff_34 = max(max_diff_34, float((out3_buf[l] - out4_buf[l]).abs().max().item()))
            max_diff_4p = max(max_diff_4p, float((out4_buf[l] - outp_buf[l]).abs().max().item()))

    # Final step reads the prefetched needle block!
    q_buf.copy_(q_needle)
    step_buf.fill_(99)
    if use_cuda_graph:
        assert g3 is not None and g4 is not None and gp is not None
        g3.replay()
        g4.replay()
        gp.replay()
    else:
        _run_step_arm3()
        _run_step_arm4()
        _run_step_prod()
    torch.cuda.synchronize(device)

    min_needle_cos = 1.0
    for l in range(L):
        max_diff_34 = max(max_diff_34, float((out3_buf[l] - out4_buf[l]).abs().max().item()))
        max_diff_4p = max(max_diff_4p, float((out4_buf[l] - outp_buf[l]).abs().max().item()))
        ref = F.scaled_dot_product_attention(
            q_needle.unsqueeze(0).unsqueeze(2),
            full_k[l].unsqueeze(0),
            full_v[l].unsqueeze(0),
            enable_gqa=(cfg.num_q_heads != cfg.num_kv_heads),
        ).squeeze(0).squeeze(1)
        cos = float(F.cosine_similarity(out4_buf[l].float().flatten(), ref.float().flatten(), dim=0).item())
        min_needle_cos = min(min_needle_cos, cos)

    adm3 = arm3.sync_admitted_blocks()
    adm4 = arm4.sync_admitted_blocks()
    admp = prod_coord.sync_stats()

    assert adm3 == adm4 == admp, f"Admitted count mismatch: arm3={adm3}, arm4={adm4}, prod={admp}"
    assert torch.equal(arm3.pool.gpu_to_cpu, arm4.pool.gpu_to_cpu), "gpu_to_cpu mismatch between Arm 3 and Arm 4"
    assert torch.equal(arm4.pool.gpu_to_cpu, prod_pool.gpu_to_cpu), "gpu_to_cpu mismatch vs production coordinator"
    assert max_diff_34 == 0.0, f"Arm 3 vs Arm 4 output mismatch: max_abs_diff={max_diff_34}"
    assert max_diff_4p == 0.0, f"Arm 4 vs Production output mismatch: max_abs_diff={max_diff_4p}"
    assert min_needle_cos > 0.99, f"Needle recovery cosine too low: {min_needle_cos:.5f}"

    arm3.pool.verify_invariants()
    arm4.pool.verify_invariants()
    prod_pool.verify_invariants()

    del g3, g4, gp
    arm3.cleanup()
    arm4.cleanup()
    del prod_coord, prod_pool, full_k, full_v
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "passed": True,
        "cuda_graph": use_cuda_graph,
        "admitted_blocks": adm4,
        "arm3_vs_arm4_max_abs_diff": max_diff_34,
        "arm4_vs_prod_max_abs_diff": max_diff_4p,
        "min_needle_cosine_vs_dense": round(min_needle_cos, 6),
    }


# ---------------------------------------------------------------------------
# Timing Helpers
# ---------------------------------------------------------------------------

def _run_median_bursts(
    device: torch.device,
    fn: Callable[[int], None],
    steps: int,
    repeats: int,
) -> tuple[float, list[float]]:
    """Run `repeats` bursts of `steps` iterations with zero CPU sync inside each burst."""
    samples: list[float] = []
    for r in range(repeats):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn(r)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
        samples.append(dt_ms)
    return statistics.median(samples), samples


# ---------------------------------------------------------------------------
# 4-Way Factor Ablation for One (Preset, SeqLen)
# ---------------------------------------------------------------------------

@torch.no_grad()
def bench_ablation_point(
    device: torch.device,
    preset: ModelPreset,
    seq_len: int,
    resident_tokens: int,
    transfer_cap_c: int,
    index_mode: str,
    host_quant: Literal["none", "int8"],
    kv_dtype: torch.dtype,
    quest_alpha: float,
    compute_proxy: FFNComputeProxy | None,
    use_cuda_graph: bool,
    steps: int,
    warmup: int,
    sync_steps: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    L = preset.num_layers
    H_q = preset.num_q_heads
    H_kv = preset.num_kv_heads
    D = preset.head_dim
    B = preset.block_size
    num_blocks = (seq_len + B - 1) // B
    elem_bytes = torch.empty((), dtype=kv_dtype).element_size()
    enable_gqa = H_q != H_kv

    full_kv_bytes = L * 2 * H_kv * seq_len * D * elem_bytes
    full_kv_gib = full_kv_bytes / (1024**3)
    hot_kv_mib = (L * 2 * H_kv * resident_tokens * D * elem_bytes) / (1024**2)

    cfg = OasisConfig(
        num_layers=L,
        num_q_heads=H_q,
        num_kv_heads=H_kv,
        head_dim=D,
        block_size=B,
        max_seq_len=seq_len + 64,
        resident_tokens=resident_tokens,
        sink_blocks=4,
        local_blocks=8,
        transfer_cap_c=transfer_cap_c,
        kv_dtype=kv_dtype,
        pcie_quant=host_quant,
        index_quant=INDEX_MODE_TO_QUANT[index_mode],
        quest_alpha=quest_alpha,
    )

    # Pre-generate deterministic single-token query stream shared across all arms
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + seq_len)
    total_q = warmup + repeats * steps + 8
    queries_2d = [
        torch.randn((H_q, D), dtype=kv_dtype, device=device, generator=gen)
        for _ in range(total_q)
    ]
    queries_sdpa = [q.unsqueeze(0).unsqueeze(2).contiguous() for q in queries_2d]  # (1, H_q, 1, D)

    regimes: list[tuple[str, FFNComputeProxy | None]] = [("attn_only", None)]
    if compute_proxy is not None and compute_proxy.target_step_ms > 0.0:
        regimes.append(("overlapped", compute_proxy))

    results: dict[str, Any] = {
        "preset": preset.name,
        "seq_len": seq_len,
        "num_layers": L,
        "num_q_heads": H_q,
        "num_kv_heads": H_kv,
        "head_dim": D,
        "resident_tokens": resident_tokens,
        "block_size": B,
        "transfer_cap_c": transfer_cap_c,
        "index_mode": index_mode,
        "host_quant": host_quant,
        "kv_dtype": str(kv_dtype).replace("torch.", ""),
        "cuda_graph": use_cuda_graph,
        "full_kv_gib": round(full_kv_gib, 3),
        "hot_kv_mib": round(hot_kv_mib, 2),
        "compute_only_ms": round(compute_proxy.measured_step_ms, 3) if compute_proxy else 0.0,
        "regimes": {name: {} for name, _ in regimes},
    }

    # Static GPU input buffers for CUDA Graph replay
    q_sdpa_buf = torch.empty((1, H_q, 1, D), dtype=kv_dtype, device=device)
    q_2d_buf = torch.empty((H_q, D), dtype=kv_dtype, device=device)
    step_buf = torch.zeros(1, dtype=torch.int64, device=device)

    # ------------------------------------------------------------------
    # Arm 1: Dense KV in VRAM (stock)
    # ------------------------------------------------------------------
    free_gib = torch.cuda.mem_get_info(device)[0] / (1024**3)
    if full_kv_gib + 1.5 < free_gib:
        dense_k = torch.empty((L, H_kv, seq_len, D), dtype=kv_dtype, device=device).fill_(0.17)
        dense_v = torch.empty((L, H_kv, seq_len, D), dtype=kv_dtype, device=device).fill_(-0.13)
        for reg_name, proxy in regimes:
            def _step_arm1(_proxy=proxy) -> None:
                for l in range(L):
                    _ = F.scaled_dot_product_attention(
                        q_sdpa_buf, dense_k[l].unsqueeze(0), dense_v[l].unsqueeze(0), enable_gqa=enable_gqa
                    )
                    if _proxy is not None:
                        _proxy.run_layer(l)

            q_sdpa_buf.copy_(queries_sdpa[0])
            g1 = capture_cuda_graph(device, _step_arm1, warmup_runs=2) if use_cuda_graph else None

            for s in range(warmup):
                q_sdpa_buf.copy_(queries_sdpa[s])
                if g1 is not None:
                    g1.replay()
                else:
                    _step_arm1()

            def _burst_arm1(rep: int, _g=g1, _fn=_step_arm1) -> None:
                base = warmup + rep * steps
                for s in range(steps):
                    q_sdpa_buf.copy_(queries_sdpa[base + s])
                    if _g is not None:
                        _g.replay()
                    else:
                        _fn()

            med_ms, samples = _run_median_bursts(device, _burst_arm1, steps=steps, repeats=repeats)
            results["regimes"][reg_name]["dense_vram"] = {
                "ms_per_step": round(med_ms, 4),
                "tok_per_s": round(1000.0 / med_ms, 2),
                "samples_ms": [round(x, 4) for x in samples],
                "oom": False,
            }
            del g1
        del dense_k, dense_v
        gc.collect()
        torch.cuda.empty_cache()
    else:
        for reg_name, _ in regimes:
            results["regimes"][reg_name]["dense_vram"] = {
                "ms_per_step": None,
                "tok_per_s": None,
                "oom": True,
                "reason": f"needs {full_kv_gib:.2f} GiB, free {free_gib:.2f} GiB",
            }

    # ------------------------------------------------------------------
    # Arm 2: Dense KV offloaded to RAM (naive sync host streaming / -nkvo)
    # ------------------------------------------------------------------
    layer_kv_elems = 2 * H_kv * seq_len * D
    host_ram_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    if full_kv_gib < host_ram_gib * 0.55:
        n_host_banks = L
    else:
        layer_gib = (layer_kv_elems * elem_bytes) / (1024**3)
        n_host_banks = max(1, min(L, int((host_ram_gib * 0.45) / max(layer_gib, 1e-6))))

    cpu_banks = [
        torch.empty(layer_kv_elems, dtype=kv_dtype, pin_memory=True).fill_(0.17)
        for _ in range(n_host_banks)
    ]
    gpu_stage = torch.empty(layer_kv_elems, dtype=kv_dtype, device=device)
    half_elems = layer_kv_elems // 2
    for reg_name, proxy in regimes:
        q0 = queries_sdpa[0]
        for l in range(L):
            gpu_stage.copy_(cpu_banks[l % n_host_banks], non_blocking=False)
            k_full = gpu_stage[:half_elems].view(1, H_kv, seq_len, D)
            v_full = gpu_stage[half_elems:].view(1, H_kv, seq_len, D)
            _ = F.scaled_dot_product_attention(q0, k_full, v_full, enable_gqa=enable_gqa)
            if proxy is not None:
                proxy.run_layer(l)
        torch.cuda.synchronize(device)

        def _burst_arm2(rep: int, _proxy=proxy) -> None:
            for s in range(sync_steps):
                q = queries_sdpa[(rep * sync_steps + s) % len(queries_sdpa)]
                for l in range(L):
                    gpu_stage.copy_(cpu_banks[l % n_host_banks], non_blocking=False)
                    k_full = gpu_stage[:half_elems].view(1, H_kv, seq_len, D)
                    v_full = gpu_stage[half_elems:].view(1, H_kv, seq_len, D)
                    _ = F.scaled_dot_product_attention(q, k_full, v_full, enable_gqa=enable_gqa)
                    if _proxy is not None:
                        _proxy.run_layer(l)

        sync_repeats = min(repeats, 2) if full_kv_gib >= 8.0 else repeats
        med_ms, samples = _run_median_bursts(device, _burst_arm2, steps=sync_steps, repeats=sync_repeats)
        results["regimes"][reg_name]["dense_ram_sync"] = {
            "ms_per_step": round(med_ms, 4),
            "tok_per_s": round(1000.0 / med_ms, 2),
            "samples_ms": [round(x, 4) for x in samples],
            "host_banks": n_host_banks,
            "pcie_mb_per_step": round(full_kv_bytes / (1024**2), 2),
        }
    del cpu_banks, gpu_stage
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 3 (Sparse in VRAM, 0 PCIe) & Arm 4 (Full BasinKV, PCIe UVA)
    # ------------------------------------------------------------------
    admitted_check: dict[tuple[str, str], float] = {}
    for arm_key, cold_loc in (("sparse_vram", "vram"), ("basinkv_pcie_uva", "host_uva")):
        runner = AblationSparseRunner(cfg, device=device, cold_location=cold_loc)
        runner.init_cold_storage(seq_len=seq_len)
        runner.reset_state_synthetic(seq_len=seq_len, seed=seed)
        elig_scores, elig_kernel = runner.build_eligible_masks(seq_len)

        if "index_mib" not in results:
            results["index_mib"] = round(runner.pool.index_bytes / (1024**2), 2)
            res_total_mib = hot_kv_mib + results["index_mib"]
            results["basinkv_hbm_mib"] = round(res_total_mib, 2)
            results["vram_reduction_x"] = round((full_kv_gib * 1024.0) / max(res_total_mib, 1e-6), 2)

        # Measure pure W-token SDPA floor once on Arm 3 (in identical CUDA Graph, no scoring/gather)
        if arm_key == "sparse_vram":
            def _step_w_sdpa() -> None:
                for l in range(L):
                    _ = runner.attend(q_2d_buf, l)

            q_2d_buf.copy_(queries_2d[0])
            gw = capture_cuda_graph(device, _step_w_sdpa, warmup_runs=2) if use_cuda_graph else None
            for s in range(warmup):
                q_2d_buf.copy_(queries_2d[s])
                if gw is not None:
                    gw.replay()
                else:
                    _step_w_sdpa()

            def _burst_w_sdpa(rep: int, _g=gw) -> None:
                base = warmup + rep * steps
                for s in range(steps):
                    q_2d_buf.copy_(queries_2d[base + s])
                    if _g is not None:
                        _g.replay()
                    else:
                        _step_w_sdpa()

            w_sdpa_ms, _ = _run_median_bursts(device, _burst_w_sdpa, steps=steps, repeats=repeats)
            results["w_slab_sdpa_only_ms"] = round(w_sdpa_ms, 4)
            del gw

        for reg_name, proxy in regimes:
            def _step_sparse(_proxy=proxy) -> None:
                for l in range(L):
                    _ = runner.attend(q_2d_buf, l)
                    runner.submit_lookahead_graph_safe(l, q_2d_buf, step_buf, num_blocks, elig_scores, elig_kernel)
                    if _proxy is not None:
                        _proxy.run_layer(l)
                runner.join_bg_stream_graph_safe()

            # Capture multi-stream CUDA Graph once on dummy state, then cleanly reset page tables
            q_2d_buf.copy_(queries_2d[0])
            step_buf.fill_(1)
            gs = capture_cuda_graph(device, _step_sparse, warmup_runs=2) if use_cuda_graph else None

            runner.reset_state_synthetic(seq_len=seq_len, seed=seed)
            step_buf.zero_()

            # Warmup on clean initial state
            for s in range(warmup):
                q_2d_buf.copy_(queries_2d[s])
                step_buf.add_(1)
                if gs is not None:
                    gs.replay()
                else:
                    _step_sparse()
            runner.reset_stats()

            def _burst_sparse(rep: int, _g=gs, _fn=_step_sparse) -> None:
                base = warmup + rep * steps
                for s in range(steps):
                    q_2d_buf.copy_(queries_2d[base + s])
                    step_buf.add_(1)
                    if _g is not None:
                        _g.replay()
                    else:
                        _fn()

            med_ms, samples = _run_median_bursts(device, _burst_sparse, steps=steps, repeats=repeats)
            total_admitted = runner.sync_admitted_blocks()
            total_measured_steps = repeats * steps
            admitted_per_step = total_admitted / total_measured_steps
            admitted_per_head_layer_step = admitted_per_step / (L * H_kv)
            cold_mb_per_step = (admitted_per_step * runner.cold_bytes_per_block) / (1024**2)

            admitted_check[(reg_name, arm_key)] = admitted_per_step
            results["regimes"][reg_name][arm_key] = {
                "ms_per_step": round(med_ms, 4),
                "tok_per_s": round(1000.0 / med_ms, 2),
                "samples_ms": [round(x, 4) for x in samples],
                "admitted_blocks_per_step": round(admitted_per_step, 3),
                "admitted_per_head_layer": round(admitted_per_head_layer_step, 3),
                "cold_mb_moved_per_step": round(cold_mb_per_step, 3),
                "pcie_mb_per_step": 0.0 if cold_loc == "vram" else round(cold_mb_per_step, 3),
            }
            del gs

        runner.cleanup()
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    # Verify Arm 3 and Arm 4 moved the EXACT same number of blocks!
    for reg_name, _ in regimes:
        a3 = admitted_check[(reg_name, "sparse_vram")]
        a4 = admitted_check[(reg_name, "basinkv_pcie_uva")]
        assert abs(a3 - a4) < 1e-6, (
            f"Block admission parity failed in {reg_name} at S={seq_len}: "
            f"sparse_vram={a3}, basinkv_pcie_uva={a4}"
        )

    # Compute explicit factor decomposition deltas for each regime
    for reg_name, _ in regimes:
        reg = results["regimes"][reg_name]
        d_vram = reg["dense_vram"]["ms_per_step"]
        d_ram = reg["dense_ram_sync"]["ms_per_step"]
        s_vram = reg["sparse_vram"]["ms_per_step"]
        b_uva = reg["basinkv_pcie_uva"]["ms_per_step"]

        pcie_delta_ms = b_uva - s_vram
        pcie_delta_pct = (pcie_delta_ms / s_vram) * 100.0
        tok_s_retention_pct = (s_vram / b_uva) * 100.0

        summary: dict[str, Any] = {
            "pcie_offload_delta_ms": round(pcie_delta_ms, 4),
            "pcie_offload_latency_overhead_pct": round(pcie_delta_pct, 2),
            "basinkv_vs_sparse_vram_tok_s_pct": round(tok_s_retention_pct, 2),
            "basinkv_vs_dense_ram_sync_x": round(d_ram / b_uva, 2),
        }
        if d_vram is not None:
            summary["sparse_vram_vs_dense_vram_x"] = round(d_vram / s_vram, 3)
            summary["basinkv_vs_dense_vram_x"] = round(d_vram / b_uva, 3)
        if reg_name == "attn_only":
            w_ms = results["w_slab_sdpa_only_ms"]
            summary["w_slab_sdpa_only_ms"] = w_ms
            summary["routing_and_hbm_gather_ms"] = round(max(0.0, s_vram - w_ms), 4)
        reg["breakdown"] = summary

    return results


# ---------------------------------------------------------------------------
# Pretty Markdown Table Formatting
# ---------------------------------------------------------------------------

def _fmt_ctx(s: int) -> str:
    return f"{s // 1024}K" if s % 1024 == 0 else str(s)


def format_markdown_report(
    hw: dict[str, Any],
    all_results: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("## Hardware Profile")
    lines.append(
        f"- **GPU:** {hw['gpu_name']} ({hw['vram_gib']} GiB VRAM, HBM copy {hw['hbm_copy_gbps']} GB/s)"
    )
    pcie_info = ""
    if "pcie_gen_current" in hw:
        pcie_info = f" (PCIe Gen{hw['pcie_gen_current']} x{hw['pcie_width_current']})"
    lines.append(
        f"- **Host RAM / PCIe:** {hw['host_ram_gib']} GiB RAM, "
        f"{hw['pcie_h2d_pinned_gbps']} GB/s measured pinned H2D{pcie_info}"
    )
    lines.append(f"- **Stack:** PyTorch {hw['torch_version']} / CUDA {hw['cuda_version']}")

    by_preset: dict[str, list[dict[str, Any]]] = {}
    for row in all_results:
        by_preset.setdefault(row["preset"], []).append(row)

    for preset_name, rows in by_preset.items():
        r0 = rows[0]
        exec_mode = "CUDA Graph" if r0.get("cuda_graph", True) else "Eager"
        lines.append("")
        lines.append(
            f"## Preset: `{preset_name}` "
            f"(L={r0['num_layers']}, H_q={r0['num_q_heads']}, H_kv={r0['num_kv_heads']}, D={r0['head_dim']}, "
            f"W={r0['resident_tokens']}, C={r0['transfer_cap_c']}, index={r0['index_mode']}, "
            f"cold={r0['host_quant']}, dtype={r0['kv_dtype']}, {exec_mode})"
        )

        if "overlapped" in r0["regimes"]:
            lines.append("")
            lines.append(
                f"### Overlapped Full-Step Decode "
                f"(calibrated FFN/MoE compute = `{r0['compute_only_ms']:.2f} ms/step`)"
            )
            lines.append(
                "| Context | Full KV | BasinKV HBM | Dense VRAM (stock) | Dense RAM (sync) | "
                "Sparse VRAM (0 PCIe) | BasinKV (PCIe UVA) | Sparse vs Dense | "
                "BasinKV vs Dense | Offload Delta (UVA - SparseVRAM) | Admitted / step |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                reg = r["regimes"]["overlapped"]
                dv = reg["dense_vram"]
                dr = reg["dense_ram_sync"]
                sv = reg["sparse_vram"]
                bu = reg["basinkv_pcie_uva"]
                bd = reg["breakdown"]
                dv_str = "OOM" if dv["oom"] else f"{dv['tok_per_s']:.1f} t/s ({dv['ms_per_step']:.2f} ms)"
                dr_str = f"{dr['tok_per_s']:.1f} t/s ({dr['ms_per_step']:.1f} ms)"
                sv_str = f"{sv['tok_per_s']:.1f} t/s ({sv['ms_per_step']:.2f} ms)"
                bu_str = f"{bu['tok_per_s']:.1f} t/s ({bu['ms_per_step']:.2f} ms)"
                sp_vs_d = "-" if dv["oom"] else f"{bd['sparse_vram_vs_dense_vram_x']:.2f}x"
                bk_vs_d = "-" if dv["oom"] else f"{bd['basinkv_vs_dense_vram_x']:.2f}x"
                delta_str = f"{bd['pcie_offload_delta_ms']:+.2f} ms ({bd['pcie_offload_latency_overhead_pct']:+.1f}%)"
                adm_str = f"{bu['admitted_per_head_layer']:.2f}/{r['transfer_cap_c']} ({bu['pcie_mb_per_step']:.2f} MB)"
                lines.append(
                    f"| {_fmt_ctx(r['seq_len'])} | {r['full_kv_gib']:.2f} GiB | {r['basinkv_hbm_mib']:.0f} MiB ({r['vram_reduction_x']:.1f}x) | "
                    f"{dv_str} | {dr_str} | {sv_str} | {bu_str} | {sp_vs_d} | {bk_vs_d} | {delta_str} | {adm_str} |"
                )

        lines.append("")
        lines.append("### Attention + KV Management Only (0 ms FFN compute, raw unmasked overhead)")
        lines.append(
            "| Context | Dense VRAM | Dense RAM (sync) | W-slab SDPA Floor | "
            "Sparse VRAM (0 PCIe) | BasinKV (PCIe UVA) | Routing + HBM Gather | "
            "Raw PCIe UVA Delta | BasinKV vs Dense RAM |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            reg = r["regimes"]["attn_only"]
            dv = reg["dense_vram"]
            dr = reg["dense_ram_sync"]
            sv = reg["sparse_vram"]
            bu = reg["basinkv_pcie_uva"]
            bd = reg["breakdown"]
            dv_str = "OOM" if dv["oom"] else f"{dv['ms_per_step']:.2f} ms"
            dr_str = f"{dr['ms_per_step']:.2f} ms"
            wf_str = f"{bd['w_slab_sdpa_only_ms']:.2f} ms"
            sv_str = f"{sv['ms_per_step']:.2f} ms"
            bu_str = f"{bu['ms_per_step']:.2f} ms"
            rh_str = f"+{bd['routing_and_hbm_gather_ms']:.2f} ms"
            pd_str = f"{bd['pcie_offload_delta_ms']:+.2f} ms ({bd['pcie_offload_latency_overhead_pct']:+.1f}%)"
            vs_ram = f"{bd['basinkv_vs_dense_ram_sync_x']:.1f}x"
            lines.append(
                f"| {_fmt_ctx(r['seq_len'])} | {dv_str} | {dr_str} | {wf_str} | "
                f"{sv_str} | {bu_str} | {rh_str} | {pd_str} | {vs_ram} |"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="4-way factor ablation isolating BasinKV sparse attention speedup vs. RAM offload cost."
    )
    p.add_argument(
        "--preset",
        type=str,
        default="qwen35_35b_a3b",
        help="Preset name or comma-separated list: qwen35_35b_a3b, llama3_8b, custom (default: qwen35_35b_a3b)",
    )
    p.add_argument("--seq-lens", type=str, default="16384,32768,65536,131072", help="Comma-separated context lengths")
    p.add_argument("--W", type=int, default=2048, help="Resident hot-slab working set tokens (default: 2048)")
    p.add_argument("--B", type=int, default=16, help="Block size in tokens (default: 16)")
    p.add_argument("--cap", type=int, default=4, help="Transfer cap C blocks/head/layer/step (default: 4)")
    p.add_argument(
        "--index-mode",
        type=str,
        choices=tuple(INDEX_MODE_TO_QUANT.keys()),
        default="sphere_int4",
        help="Page-index scorer mode (default: sphere_int4)",
    )
    p.add_argument(
        "--host-quant",
        type=str,
        choices=("int8", "none"),
        default="int8",
        help="Cold KV storage quantization for both Arm 3 and Arm 4 (default: int8)",
    )
    p.add_argument(
        "--kv-dtype",
        type=str,
        choices=("fp16", "bf16"),
        default="fp16",
        help="Active GPU KV / attention dtype (default: fp16)",
    )
    p.add_argument(
        "--quest-alpha",
        type=float,
        default=None,
        help="Override Quest alpha (default: preset-aware, 0.25 for D>=256 else 1.0)",
    )
    p.add_argument(
        "--compute-ms",
        type=float,
        default=None,
        help="Override target non-attention FFN/MoE compute ms/step (0 disables overlapped regime)",
    )
    p.add_argument("--steps", type=int, default=20, help="Measured decode steps per burst (default: 20)")
    p.add_argument("--warmup", type=int, default=4, help="Warmup steps before timing (default: 4)")
    p.add_argument("--sync-steps", type=int, default=3, help="Steps per burst for slow Arm 2 sync offload (default: 3)")
    p.add_argument("--repeats", type=int, default=3, help="Number of bursts for median timing (default: 3)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--json-out", type=str, default=None, help="Optional path to write full JSON results")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graphs (run eager Python dispatch)")
    p.add_argument("--skip-parity", action="store_true", help="Skip Arm 3 vs Arm 4 numerical parity check")
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (S=4096,8192; W=512; steps=4; repeats=2)")

    # Custom preset overrides
    p.add_argument("--num-layers", type=int, default=16)
    p.add_argument("--num-q-heads", type=int, default=16)
    p.add_argument("--num-kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    return p.parse_args(argv)


def resolve_presets(args: argparse.Namespace) -> list[ModelPreset]:
    out: list[ModelPreset] = []
    for raw in args.preset.split(","):
        name = raw.strip()
        if not name:
            continue
        if name == "custom":
            out.append(
                ModelPreset(
                    name="custom",
                    description=f"Custom (L={args.num_layers}, H_q={args.num_q_heads}, H_kv={args.num_kv_heads}, D={args.head_dim})",
                    num_layers=args.num_layers,
                    num_q_heads=args.num_q_heads,
                    num_kv_heads=args.num_kv_heads,
                    head_dim=args.head_dim,
                    block_size=args.B,
                    quest_alpha=0.25 if args.head_dim >= 256 else 1.0,
                    default_compute_ms=6.0,
                )
            )
        elif name in PRESETS:
            base = PRESETS[name]
            out.append(
                ModelPreset(
                    name=base.name,
                    description=base.description,
                    num_layers=base.num_layers,
                    num_q_heads=base.num_q_heads,
                    num_kv_heads=base.num_kv_heads,
                    head_dim=base.head_dim,
                    block_size=args.B,
                    quest_alpha=base.quest_alpha,
                    default_compute_ms=base.default_compute_ms,
                )
            )
        else:
            raise ValueError(f"Unknown preset {name!r}; choose from {list(PRESETS) + ['custom']}")
    if not out:
        raise ValueError("At least one preset is required")
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke:
        seq_lens = [4096, 8192]
        W = min(args.W, 512)
        steps = min(args.steps, 4)
        warmup = min(args.warmup, 2)
        sync_steps = min(args.sync_steps, 2)
        repeats = min(args.repeats, 2)
    else:
        seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
        W = args.W
        steps = args.steps
        warmup = args.warmup
        sync_steps = args.sync_steps
        repeats = args.repeats

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 4-way VRAM vs. PCIe UVA ablation.")
    device = torch.device("cuda:0")
    kv_dtype = DTYPE_MAP[args.kv_dtype]
    use_cuda_graph = not args.no_cuda_graph
    presets = resolve_presets(args)

    hw = collect_hardware_profile(device)
    print("=== HARDWARE PROFILE ===")
    for k, v in hw.items():
        print(f"  {k:24s}: {v}")
    print(f"  {'execution_mode':24s}: {'CUDA Graph' if use_cuda_graph else 'Eager Python'}")

    parity_reports: dict[str, Any] = {}
    all_results: list[dict[str, Any]] = []

    for preset in presets:
        quest_alpha = preset.quest_alpha if args.quest_alpha is None else args.quest_alpha
        print(f"\n================ PRESET: {preset.name} ================")
        print(f"  {preset.description}")

        if not args.skip_parity:
            p_rep = verify_arm3_vs_arm4_parity(
                device=device,
                preset=preset,
                index_mode=args.index_mode,
                host_quant=args.host_quant,
                kv_dtype=kv_dtype,
                quest_alpha=quest_alpha,
                seed=args.seed,
                use_cuda_graph=use_cuda_graph,
            )
            parity_reports[preset.name] = p_rep
            print(
                f"  [PASS] Arm 3 (Sparse VRAM) == Arm 4 (BasinKV UVA) == Production "
                f"({'CUDA Graph' if use_cuda_graph else 'Eager'}): "
                f"max_abs_diff={p_rep['arm3_vs_arm4_max_abs_diff']:.1e}, "
                f"admitted={p_rep['admitted_blocks']}, "
                f"needle_cos={p_rep['min_needle_cosine_vs_dense']:.5f}"
            )

        target_compute_ms = preset.default_compute_ms if args.compute_ms is None else args.compute_ms
        proxy: FFNComputeProxy | None = None
        if target_compute_ms > 0.0:
            proxy = FFNComputeProxy(
                device=device,
                dtype=kv_dtype,
                num_layers=preset.num_layers,
                target_step_ms=target_compute_ms,
                use_cuda_graph=use_cuda_graph,
            )
            print(
                f"  Calibrated FFN/MoE compute proxy: target={target_compute_ms:.2f} ms/step, "
                f"measured={proxy.measured_step_ms:.2f} ms/step "
                f"(full_calls={proxy.full_calls}, rem_cols={proxy.rem_cols}/layer)"
            )

        for S in seq_lens:
            if S <= W:
                print(f"  [SKIP] S={S} <= W={W} (sparse mode inactive)")
                continue
            print(f"\n  --- Context S={S} (W={W}, C={args.cap}, index={args.index_mode}, cold={args.host_quant}) ---")
            res = bench_ablation_point(
                device=device,
                preset=preset,
                seq_len=S,
                resident_tokens=W,
                transfer_cap_c=args.cap,
                index_mode=args.index_mode,
                host_quant=args.host_quant,
                kv_dtype=kv_dtype,
                quest_alpha=quest_alpha,
                compute_proxy=proxy,
                use_cuda_graph=use_cuda_graph,
                steps=steps,
                warmup=warmup,
                sync_steps=sync_steps,
                repeats=repeats,
                seed=args.seed,
            )
            all_results.append(res)

            ao = res["regimes"]["attn_only"]
            ao_bd = ao["breakdown"]
            print(
                f"    [attn_only ] DenseVRAM={ao['dense_vram']['ms_per_step']} ms | "
                f"DenseRAM={ao['dense_ram_sync']['ms_per_step']:.2f} ms | "
                f"W-SDPA={ao_bd['w_slab_sdpa_only_ms']:.2f} ms | "
                f"SparseVRAM={ao['sparse_vram']['ms_per_step']:.2f} ms | "
                f"BasinKV={ao['basinkv_pcie_uva']['ms_per_step']:.2f} ms | "
                f"PCIe delta={ao_bd['pcie_offload_delta_ms']:+.3f} ms ({ao_bd['pcie_offload_latency_overhead_pct']:+.1f}%)"
            )
            if "overlapped" in res["regimes"]:
                ov = res["regimes"]["overlapped"]
                ov_bd = ov["breakdown"]
                print(
                    f"    [overlapped] DenseVRAM={ov['dense_vram']['tok_per_s']} t/s | "
                    f"DenseRAM={ov['dense_ram_sync']['tok_per_s']:.1f} t/s | "
                    f"SparseVRAM={ov['sparse_vram']['tok_per_s']:.1f} t/s | "
                    f"BasinKV={ov['basinkv_pcie_uva']['tok_per_s']:.1f} t/s | "
                    f"PCIe delta={ov_bd['pcie_offload_delta_ms']:+.3f} ms ({ov_bd['pcie_offload_latency_overhead_pct']:+.1f}%)"
                )

        if proxy is not None:
            proxy.cleanup()
            del proxy
            gc.collect()
            torch.cuda.empty_cache()

    md = format_markdown_report(hw, all_results)
    print("\n" + md)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware": hw,
            "config": {
                "presets": [asdict(p) for p in presets],
                "seq_lens": seq_lens,
                "W": W,
                "B": args.B,
                "cap": args.cap,
                "index_mode": args.index_mode,
                "host_quant": args.host_quant,
                "kv_dtype": args.kv_dtype,
                "cuda_graph": use_cuda_graph,
                "compute_ms_override": args.compute_ms,
                "steps": steps,
                "warmup": warmup,
                "sync_steps": sync_steps,
                "repeats": repeats,
                "seed": args.seed,
            },
            "parity": parity_reports,
            "results": all_results,
            "markdown": md,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}")


if __name__ == "__main__":
    main()
