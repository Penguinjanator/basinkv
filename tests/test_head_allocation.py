"""Unit tests for OasisKV window auto-sizing, 2-group head-aware W_h, and calibration."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from oasiskv.head_allocation import (
    HeadGroupPlan,
    auto_window_size,
    pack_layer_bitmasks,
    plan_two_group_allocation,
    unpack_layer_bitmasks,
)


class TestAutoWindowSize:
    @pytest.mark.parametrize(
        ("model", "n_full", "n_total", "expected"),
        [
            ("Qwen3.5-9B", 8, 32, 2048),
            ("Qwen3.6-35B-A3B", 10, 40, 2048),
            ("Qwen3.8-27B", 16, 64, 2304),
            ("Qwen3-8B", 36, 36, 4096),
            ("Llama-3-70B", 80, 80, 4096),
        ],
    )
    def test_reference_models(self, model: str, n_full: int, n_total: int, expected: int) -> None:
        got = auto_window_size(n_full, n_total)
        assert got == expected, f"{model}: expected {expected}, got {got}"
        assert got % 256 == 0

    def test_clamping_and_validation(self) -> None:
        assert auto_window_size(36, 36, min_w=2048, max_w=8192) == 4608
        assert auto_window_size(8, 32, min_w=1024, max_w=4096) == 1792

        with pytest.raises(ValueError, match="n_full_layers"):
            auto_window_size(0, 32)
        with pytest.raises(ValueError, match="n_total_layers"):
            auto_window_size(8, 0)
        with pytest.raises(ValueError, match="cannot exceed"):
            auto_window_size(40, 32)
        with pytest.raises(ValueError, match="min_w"):
            auto_window_size(10, 40, min_w=4096, max_w=2048)


class TestBitmasks:
    def test_pack_unpack_roundtrip_and_uint64_edge(self) -> None:
        flags = [
            [1, 0, 1, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        masks = pack_layer_bitmasks(flags)
        assert masks == [0b00100101, 0, 0xFF]
        assert unpack_layer_bitmasks(masks, 8) == flags

        # Exact 64-head uint64 boundary (bit 63 set)
        row64 = [1 if h in (0, 31, 63) else 0 for h in range(64)]
        m64 = pack_layer_bitmasks([row64])
        assert m64 == [(1 << 0) | (1 << 31) | (1 << 63)]
        assert unpack_layer_bitmasks(m64, 64) == [row64]

        with pytest.raises(ValueError, match="64"):
            pack_layer_bitmasks([[0] * 65])
        with pytest.raises(ValueError, match="n_kv_heads"):
            unpack_layer_bitmasks([0], 65)


class TestHeadGroupPlan:
    @pytest.mark.parametrize("per_layer_uniform", [False, True])
    @pytest.mark.parametrize("retrieval_fraction", [0.0, 0.25, 0.30, 0.375, 0.50, 1.0])
    @pytest.mark.parametrize("block_size", [16, 256])
    def test_iso_vram_guarantee(
        self,
        per_layer_uniform: bool,
        retrieval_fraction: float,
        block_size: int,
    ) -> None:
        rng = np.random.default_rng(1234)
        scores = rng.random((36, 8))
        plan = plan_two_group_allocation(
            retrieval_scores=scores,
            n_layers=36,
            n_kv_heads=8,
            baseline_window=2048,
            local_window=256,
            retrieval_fraction=retrieval_fraction,
            block_size=block_size,
            per_layer_uniform=per_layer_uniform,
        )

        assert plan.planned_hot_tokens <= plan.baseline_hot_tokens
        assert 0.0 < plan.vram_ratio <= 1.0 + 1e-12
        assert plan.w_ret % block_size == 0
        assert plan.w_ret >= plan.local_window
        assert plan.n_retrieval_heads + plan.n_local_heads == plan.total_heads
        expected_red = 1.0 - plan.n_retrieval_heads / plan.total_heads
        assert plan.index_reduction_ratio == pytest.approx(expected_red)
        assert plan.pcie_reduction_ratio == pytest.approx(expected_red)
        assert unpack_layer_bitmasks(plan.layer_bitmasks, 8) == plan.head_is_retrieval

        if per_layer_uniform:
            counts = plan.layer_retrieval_counts
            assert len(set(counts)) == 1

    def test_qwen3_8b_analytic_allocations(self) -> None:
        # Matches analysis-honest-limits-and-fixes.md §2.2 Mechanism 1 table (256-token tile aligned)
        scores = np.arange(36 * 8, dtype=np.float64).reshape(36, 8)

        p25 = plan_two_group_allocation(
            scores, 36, 8, baseline_window=2048, local_window=256,
            retrieval_fraction=0.25, block_size=256, per_layer_uniform=True,
        )
        assert p25.n_retrieval_heads == 72
        assert p25.n_local_heads == 216
        assert p25.w_ret == 7424  # Exact iso-VRAM: (288*2048 - 216*256) / 72 = 7424 (29 * 256)
        assert p25.vram_ratio == pytest.approx(1.0)
        assert p25.index_reduction_ratio == pytest.approx(0.75)
        assert p25.pcie_reduction_ratio == pytest.approx(0.75)

        p30 = plan_two_group_allocation(
            scores, 36, 8, baseline_window=2048, local_window=256,
            retrieval_fraction=0.30, block_size=256, per_layer_uniform=False,
        )
        assert p30.n_retrieval_heads == 86
        assert p30.n_local_heads == 202
        assert p30.w_ret == 6144
        assert p30.planned_hot_tokens <= p30.baseline_hot_tokens

        p375 = plan_two_group_allocation(
            scores, 36, 8, baseline_window=2048, local_window=256,
            retrieval_fraction=0.375, block_size=256, per_layer_uniform=True,
        )
        assert p375.n_retrieval_heads == 108
        assert p375.n_local_heads == 180
        assert p375.w_ret == 4864
        assert p375.vram_ratio == pytest.approx(279.0 / 288.0)

    def test_per_layer_uniform_vs_global_split_on_skewed_layers(self) -> None:
        # Layer 0 has all high-scoring retrieval heads; layers 1..3 are low-scoring local layers
        scores = torch.tensor(
            [
                [0.95, 0.90, 0.85, 0.80],
                [0.10, 0.09, 0.08, 0.07],
                [0.06, 0.05, 0.04, 0.03],
                [0.02, 0.01, 0.01, 0.00],
            ],
            dtype=torch.float32,
        )

        global_plan = plan_two_group_allocation(
            scores, 4, 4, baseline_window=2048, local_window=256,
            retrieval_fraction=0.25, block_size=16, per_layer_uniform=False,
        )
        uniform_plan = plan_two_group_allocation(
            scores, 4, 4, baseline_window=2048, local_window=256,
            retrieval_fraction=0.25, block_size=16, per_layer_uniform=True,
        )

        # Global allocates all 4 retrieval heads to layer 0; uniform allocates 1 per layer
        assert global_plan.layer_retrieval_counts == [4, 0, 0, 0]
        assert global_plan.layer_bitmasks == [0b1111, 0, 0, 0]
        assert uniform_plan.layer_retrieval_counts == [1, 1, 1, 1]
        assert uniform_plan.layer_bitmasks == [0b0001, 0b0001, 0b0001, 0b0001]

    def test_json_roundtrip(self) -> None:
        rng = np.random.default_rng(77)
        scores = rng.random((12, 8))
        plan = plan_two_group_allocation(
            scores, 12, 8, baseline_window=2048, local_window=256,
            retrieval_fraction=0.30, block_size=16, per_layer_uniform=False,
        )

        compact_raw = plan.to_json(include_scores=False)
        assert "\n" not in compact_raw
        parsed_compact = HeadGroupPlan.from_json(compact_raw)
        assert parsed_compact.retrieval_scores is None
        assert parsed_compact.layer_bitmasks == plan.layer_bitmasks
        assert parsed_compact.head_is_retrieval == plan.head_is_retrieval
        assert parsed_compact.w_ret == plan.w_ret
        assert parsed_compact.vram_ratio == pytest.approx(plan.vram_ratio)
        assert parsed_compact.index_reduction_ratio == pytest.approx(plan.index_reduction_ratio)
        assert parsed_compact.pcie_reduction_ratio == pytest.approx(plan.pcie_reduction_ratio)

        full_raw = plan.to_json(include_scores=True, indent=2)
        parsed_full = HeadGroupPlan.from_json(full_raw)
        assert parsed_full == plan


class TestCalibrateHeadGroupsCLI:
    def test_synthetic_smoke_recovers_planted_heads_and_writes_valid_json(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "benchmarks" / "oasiskv" / "calibrate_head_groups.py"
        out_json = tmp_path / "head_plan.json"

        # 1) Direct Python verification that synthetic PyTorch needle profiling recovers planted heads
        sys.path.insert(0, str(script.parent))
        import calibrate_head_groups as cal  # type: ignore[import-not-found]

        scores, truth = cal.profile_synthetic_attention_scores(
            n_layers=6,
            n_q_heads=16,
            n_kv_heads=4,
            seq_len=768,
            sink_tokens=64,
            local_window=256,
            planted_retrieval_fraction=0.25,
            per_layer_uniform_truth=True,
            seed=2026,
        )
        plan = plan_two_group_allocation(
            scores, 6, 4, baseline_window=2048, local_window=256,
            retrieval_fraction=0.25, block_size=16, per_layer_uniform=True,
        )
        assert plan.head_is_retrieval == truth

        # 2) End-to-end CLI invocation with --synthetic-smoke
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--synthetic-smoke",
                "--n-layers",
                "8",
                "--n-q-heads",
                "32",
                "--n-kv-heads",
                "8",
                "--seq-len",
                "768",
                "--baseline-window",
                "2048",
                "--local-window",
                "256",
                "--retrieval-fraction",
                "0.25",
                "--per-layer-uniform",
                "--output",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Wrote HeadGroupPlan" in proc.stdout
        assert out_json.is_file()

        loaded = HeadGroupPlan.from_json(out_json.read_text(encoding="utf-8"))
        assert loaded.n_layers == 8
        assert loaded.n_kv_heads == 8
        assert loaded.n_retrieval_heads == 16
        assert loaded.n_local_heads == 48
        assert loaded.planned_hot_tokens <= loaded.baseline_hot_tokens
        assert loaded.vram_ratio <= 1.0
        assert loaded.index_reduction_ratio == pytest.approx(0.75)
        assert loaded.pcie_reduction_ratio == pytest.approx(0.75)
        assert json.loads(out_json.read_text(encoding="utf-8"))["layer_bitmasks"] == loaded.layer_bitmasks
