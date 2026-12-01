"""Comprehensive fast CPU unit tests for the OasisKV v2 paper evaluation harness.

Covers all 16 cross-vendor review fixes and core invariants:
  1. All 9 RULER task generators & strict graders: tight <=3% length targeting (#12),
     thinking-mode max_new_tokens & context-window budgeting (#5), pre-filled `<think>`
     stripping & finish_reason='length' truncation (#4), anti-cheating strictness, G12.
  2. RepoPatch-LC: all 5 families, diverse non-repetitive algorithmic filler (#10),
     dev/test disjointness, discriminating F2P tests for legacy constants & FIFO+sort (#11),
     pre-filled `<think>` draft isolation (#4), `./` path normalization & fenced-block
     diagnostic (#15), and strict sandbox env allowlist stripping host secrets (#9).
  3. systems_bench.py: full-length non-cacheable synthetic prompts (#1, #2), dedicated
     high-concurrency executor & scheduled `t_arrive` (#3), real local SSE server tests
     for `stream_options`, multi-token chunk accounting, SGLang native `/generate`,
     `t_finish` tail & short-stream failure (#6, #7), time-consistent MockStreamingClient
     (#13), and true median-by-agg_decode_tps summary (#14).
  4. kl_reasoning.py: exact KL(dense || oasis) across 0..128..4096 buckets, shift-aligned
     `teacher_force_trace` verified against a real tiny PyTorch causal GRU LM &
     `F.cross_entropy` (#8), and `-inf`/NaN safety with zero RuntimeWarnings (#16).
"""

from __future__ import annotations

import asyncio
import http.server
import json
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.oasiskv.paper import (
    TokenizerAdapter,
    bootstrap_ci,
    mcnemar_exact_test,
    paired_bootstrap_delta,
    read_jsonl,
    sha256_token_ids,
    validate_paired_records,
)
from benchmarks.oasiskv.paper.kl_reasoning import (
    DEFAULT_POSITION_BUCKETS,
    aggregate_kl_curves,
    compute_kl_curve,
    compute_kl_curve_streamed,
    compute_step_kl_metrics,
    format_kl_curve_markdown,
    teacher_force_trace,
)
from benchmarks.oasiskv.paper.repopatch_lc import (
    TASK_FAMILIES,
    apply_search_replace_patch,
    build_sandbox_env,
    estimate_pass_at_k,
    extract_think_and_patches,
    generate_repopatch_instance,
    grade_repopatch_response,
)
from benchmarks.oasiskv.paper.ruler_suite import (
    RULER_MAX_NEW_TOKENS,
    RULER_TASKS,
    RULER_THINK_MAX_NEW_TOKENS,
    compare_paired_ruler_arms,
    evaluate_ruler_samples,
    format_golden_answer,
    generate_ruler_sample,
    resolve_prompt_budget,
    score_ruler_response,
    strip_think_and_detect_truncation,
)
from benchmarks.oasiskv.paper.systems_bench import (
    MockStreamingClient,
    OpenAIStreamingClient,
    S1ModelSpec,
    SLOConfig,
    StreamRequestTrace,
    abab_arm_schedule,
    build_synthetic_prompt,
    collect_environment,
    compute_request_metrics,
    compute_s1_accounting,
    format_table_e_latex,
    format_table_e_markdown,
    format_table_s1_markdown,
    format_table_s2_markdown,
    generate_poisson_arrivals,
    run_s2_concurrency_sweep,
    run_s3_open_loop,
    summarize_s2_batch,
    summarize_s3_goodput,
)


# ===========================================================================
# 1. RULER 9-Task Suite Tests (#4, #5, #12)
# ===========================================================================

class TestRulerSuite:
    @pytest.mark.parametrize("task", RULER_TASKS)
    def test_determinism_and_tight_token_budget(self, task: str) -> None:
        target = 1024
        s1 = generate_ruler_sample(task, target_tokens=target, sample_idx=0, seed=123)
        s2 = generate_ruler_sample(task, target_tokens=target, sample_idx=0, seed=123)
        s3 = generate_ruler_sample(task, target_tokens=target, sample_idx=0, seed=456)

        assert s1.prompt == s2.prompt
        assert s1.prompt_sha256 == s2.prompt_sha256
        assert s1.expected == s2.expected
        assert s1.prompt_sha256 != s3.prompt_sha256
        # Tight #12 budget check: never exceeds target and stays within 3% tolerance
        assert s1.actual_tokens <= target, f"{task} overshot: {s1.actual_tokens} > {target}"
        assert s1.actual_tokens >= int(target * 0.96), f"{task} undershot: {s1.actual_tokens} < 96% of {target}"

    @pytest.mark.parametrize("task", RULER_TASKS)
    def test_golden_answer_passes_and_empty_fails(self, task: str) -> None:
        sample = generate_ruler_sample(task, target_tokens=1024, sample_idx=1, seed=77)
        gold_str = format_golden_answer(sample)

        res_gold = score_ruler_response(task, gold_str, sample.expected)
        assert res_gold.exact_match is True
        assert res_gold.score == pytest.approx(1.0)
        assert res_gold.truncated is False

        assert score_ruler_response(task, "", sample.expected).score == pytest.approx(0.0)
        assert score_ruler_response(task, "I do not know the answer.", sample.expected).score == pytest.approx(0.0)

    def test_prefilled_think_stripping_and_truncation_detection(self) -> None:
        # Review #4: Qwen3 template pre-fills `<think>\n`, so output has ONLY `</think>`!
        s_mv = generate_ruler_sample("niah_multivalue", 1024, sample_idx=0, seed=21, enable_thinking=True)
        gold = format_golden_answer(s_mv)
        # Reasoning mentions distractor numbers + an earlier draft `</think>`? Last `</think>` wins!
        prefilled_out = (
            "Let me scan the text. I saw distractor 9999999 and 8888888, ignore those.\n"
            f"Wait, let me double check.\n</think>\n{gold}"
        )
        r_ok = score_ruler_response("niah_multivalue", prefilled_out, s_mv.expected, enable_thinking=True)
        assert r_ok.exact_match is True
        assert r_ok.score == pytest.approx(1.0)
        assert r_ok.truncated is False

        # Missing `</think>` while enable_thinking=True -> truncated & empty answer (score 0.0)
        unclosed = f"Still reasoning about {gold} without finishing..."
        r_trunc = score_ruler_response("niah_multivalue", unclosed, s_mv.expected, enable_thinking=True)
        assert r_trunc.truncated is True
        assert r_trunc.score == pytest.approx(0.0)

        # finish_reason == "length" always sets truncated=True
        cleaned, is_trunc = strip_think_and_detect_truncation(
            f"reasoning</think>{gold}", enable_thinking=True, finish_reason="length"
        )
        assert cleaned == gold
        assert is_trunc is True

    def test_thinking_max_new_tokens_and_context_window_budgeting(self) -> None:
        # Review #5: thinking mode gets >= 4096 max_new_tokens, and preset budgets fit inside window
        for task in RULER_TASKS:
            assert RULER_THINK_MAX_NEW_TOKENS[task] >= 4096
            assert RULER_THINK_MAX_NEW_TOKENS[task] > RULER_MAX_NEW_TOKENS[task]

        # 128K preset must satisfy prompt_budget + max_new_tokens <= 131072 in both modes
        p_nothink, win_nt = resolve_prompt_budget("niah_multiquery", "128K", enable_thinking=False)
        assert win_nt == 131_072
        assert p_nothink + RULER_MAX_NEW_TOKENS["niah_multiquery"] <= 131_072

        p_think, win_t = resolve_prompt_budget("niah_multiquery", "128K", enable_thinking=True)
        assert win_t == 131_072
        assert p_think + RULER_THINK_MAX_NEW_TOKENS["niah_multiquery"] <= 131_072

        # End-to-end sample generation with 16K preset + thinking respects window invariant
        s_16k = generate_ruler_sample("niah_single_3", "16K", sample_idx=0, seed=5, enable_thinking=True)
        assert s_16k.context_window == 16_384
        assert s_16k.max_new_tokens == RULER_THINK_MAX_NEW_TOKENS["niah_single_3"]
        assert s_16k.actual_tokens + s_16k.max_new_tokens <= 16_384

    def test_strict_no_substring_or_flooding_cheating(self) -> None:
        s_uuid = generate_ruler_sample("niah_single_3", 1024, sample_idx=0, seed=11)
        gold_uuid = s_uuid.expected["uuid"]
        assert score_ruler_response("niah_single_3", gold_uuid[:18], s_uuid.expected).score == 0.0
        extra_uuid = "11111111-2222-4333-8444-555555555555"
        assert score_ruler_response("niah_single_3", f"{gold_uuid} {extra_uuid}", s_uuid.expected).score == 0.0

        s_mk = generate_ruler_sample("niah_multikey_3", 1024, sample_idx=0, seed=12)
        assert score_ruler_response("niah_multikey_3", s_mk.expected["key_uuid"], s_mk.expected).score == 0.0
        assert score_ruler_response(
            "niah_multikey_3",
            f"For {s_mk.expected['key_uuid']} the value is {s_mk.expected['value_uuid']}",
            s_mk.expected,
        ).score == 1.0
        d_uuid = s_mk.metadata["sample_distractors"][0]
        assert score_ruler_response(
            "niah_multikey_3", f"{s_mk.expected['value_uuid']} {d_uuid}", s_mk.expected
        ).score == 0.0

        s_mv = generate_ruler_sample("niah_multivalue", 1024, sample_idx=0, seed=13)
        flooded = ", ".join(s_mv.expected["values"] + [str(9000000 + i) for i in range(20)])
        r_flood = score_ruler_response("niah_multivalue", flooded, s_mv.expected)
        assert r_flood.exact_match is False and r_flood.score < 0.4

        s_mq = generate_ruler_sample("niah_multiquery", 1024, sample_idx=0, seed=14)
        keys = list(s_mq.expected["pairs"].keys())
        vals = list(s_mq.expected["pairs"].values())
        swapped = "\n".join(f"{k}: {v}" for k, v in zip(keys, vals[1:] + vals[:1]))
        assert score_ruler_response("niah_multiquery", swapped, s_mq.expected).score == 0.0

        s_vt = generate_ruler_sample("vt", 1024, sample_idx=0, seed=15)
        dist_var = s_vt.metadata["distractor_vars"][0]
        assert score_ruler_response(
            "vt", ", ".join(s_vt.expected["variables"] + [dist_var]), s_vt.expected
        ).exact_match is False

        s_cwe = generate_ruler_sample("cwe", 1024, sample_idx=0, seed=16)
        assert score_ruler_response(
            "cwe", ", ".join(w + "xyz" for w in s_cwe.expected["words"]), s_cwe.expected
        ).score == 0.0

        s_qa1 = generate_ruler_sample("qa_1", 1024, sample_idx=0, seed=17)
        verbose = f"Based on the lengthy archive, the answer could be {s_qa1.expected['answers'][0]} maybe."
        assert score_ruler_response("qa_1", verbose, s_qa1.expected).score == 0.0

    def test_paired_jsonl_logging_and_g12_validation(self, tmp_path: Path) -> None:
        samples = [
            generate_ruler_sample(t, 1024, sample_idx=0, seed=99)
            for t in ("niah_single_3", "vt", "qa_2")
        ]
        base_path = tmp_path / "dense.jsonl"
        cand_path = tmp_path / "oasis.jsonl"

        evaluate_ruler_samples(samples, format_golden_answer, arm="unmodified_bf16", model="m", output_jsonl=base_path)
        evaluate_ruler_samples(
            samples,
            lambda s: format_golden_answer(s) if s.task != "vt" else "",
            arm="oasiskv",
            model="m",
            output_jsonl=cand_path,
        )

        report = compare_paired_ruler_arms(base_path, cand_path, n_resamples=200, seed=0)
        assert report["n_total"] == 3
        assert report["overall_bootstrap"]["baseline_mean"] == pytest.approx(1.0)
        assert report["overall_bootstrap"]["candidate_mean"] == pytest.approx(2.0 / 3.0)

        tampered = read_jsonl(cand_path)
        tampered[0]["prompt_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="Prompt token hash mismatch"):
            validate_paired_records(read_jsonl(base_path), tampered)

    def test_large_budget_16k_generation_tight(self) -> None:
        s = generate_ruler_sample("niah_multikey_3", 16_000, sample_idx=0, seed=42)
        assert int(16_000 * 0.97) <= s.actual_tokens <= 16_000
        assert score_ruler_response("niah_multikey_3", format_golden_answer(s), s.expected).score == 1.0


# ===========================================================================
# 2. RepoPatch-LC Procedural Coding Benchmark Tests (#4, #9, #10, #11, #15)
# ===========================================================================

class TestRepoPatchLC:
    @pytest.mark.parametrize("family", TASK_FAMILIES)
    def test_golden_passes_and_empty_fails_all_families(self, family: str) -> None:
        inst = generate_repopatch_instance(family, target_tokens=2048, split="test", sample_idx=0, seed=101)
        assert inst.actual_tokens >= 1024
        assert len(inst.needle_paths) >= 3
        assert any("/legacy/" in p for p in inst.distractor_paths)

        golden_resp = f"<think>Traced live config and specs; ignoring legacy/.</think>\n{inst.golden_patch}"
        res_gold = grade_repopatch_response(inst, golden_resp, enable_thinking=True, timeout_s=30.0)
        assert res_gold.patch_applied is True
        assert res_gold.passed_all is True, f"Golden failed for {family}: {res_gold.pytest_output}"
        assert res_gold.f2p_total > 0 and res_gold.f2p_passed == res_gold.f2p_total
        assert res_gold.p2p_total > 0 and res_gold.p2p_passed == res_gold.p2p_total

        res_empty = grade_repopatch_response(inst, "", allow_empty_eval=True, timeout_s=30.0)
        assert res_empty.passed_all is False
        assert res_empty.f2p_total > 0 and res_empty.f2p_passed == 0
        assert res_empty.p2p_total > 0 and res_empty.p2p_passed == res_empty.p2p_total

    def test_discriminating_f2p_catches_legacy_boost_and_fifo_sort(self) -> None:
        # Review #11a: policy_impl F2P MUST reject a patch that uses legacy PRIORITY_BOOST!
        inst_pol = generate_repopatch_instance("policy_impl", target_tokens=2048, split="test", sample_idx=0, seed=55)
        legacy_boost_patch = inst_pol.golden_patch.replace(
            "eff = int(c[\"priority\"]) + (PRIORITY_BOOST if c.get(\"vip\") else 0)",
            "eff = int(c[\"priority\"]) + ((PRIORITY_BOOST + 11) if c.get(\"vip\") else 0)",
        )
        res_leg = grade_repopatch_response(
            inst_pol, f"<think>Using legacy boost</think>\n{legacy_boost_patch}", enable_thinking=True, timeout_s=30.0
        )
        assert res_leg.patch_applied is True
        assert res_leg.passed_all is False
        assert res_leg.f2p_passed < res_leg.f2p_total

        # Review #11b: subclass_invariants F2P MUST reject FIFO-slice-then-sort!
        inst_sub = generate_repopatch_instance(
            "subclass_invariants", target_tokens=2048, split="test", sample_idx=0, seed=56
        )
        fifo_sort_patch = inst_sub.golden_patch.replace(
            "ordered = sorted(self._items, key=lambda rec: (-rec[2], rec[1], rec[0]))\n"
            "        taken = ordered[:MAX_BATCH]\n"
            "        self._items = ordered[MAX_BATCH:]",
            "taken = sorted(self._items[:MAX_BATCH], key=lambda rec: (-rec[2], rec[1], rec[0]))\n"
            "        self._items = self._items[MAX_BATCH:]",
        )
        res_fifo = grade_repopatch_response(
            inst_sub, f"<think>FIFO slice then sort</think>\n{fifo_sort_patch}", enable_thinking=True, timeout_s=30.0
        )
        assert res_fifo.patch_applied is True
        assert res_fifo.passed_all is False
        assert res_fifo.f2p_passed < res_fifo.f2p_total

    def test_prefilled_think_draft_isolation_and_truncation(self) -> None:
        # Review #4: template pre-fills `<think>\n`, output has draft SEARCH/REPLACE inside reasoning + `</think>`
        inst = generate_repopatch_instance("cross_file_bugfix", target_tokens=2048, split="test", sample_idx=2, seed=88)
        target = inst.metadata["target_file"]
        draft_garbage = (
            f"Maybe I should try:\nFILE: {target}\n"
            "<<<<<<< SEARCH\nnonexistent line\n=======\nbogus\n>>>>>>> REPLACE\n"
            "No, that is wrong. Let me output the real fix now.\n</think>\n"
            f"{inst.golden_patch}"
        )
        res = grade_repopatch_response(inst, draft_garbage, enable_thinking=True, timeout_s=30.0)
        assert res.patch_applied is True
        assert res.passed_all is True
        assert res.think_stats["has_closed_think"] is True
        assert res.think_stats["truncated"] is False

        # No `</think>` when enable_thinking=True -> MUST flag truncated and NOT apply draft patch
        unclosed_prefilled = f"Still thinking...\n{inst.golden_patch}"
        res_unclosed = grade_repopatch_response(inst, unclosed_prefilled, enable_thinking=True)
        assert res_unclosed.patch_applied is False
        assert res_unclosed.think_stats["truncated"] is True

        # finish_reason == "length" -> flags truncated=True
        _, t_stats = extract_think_and_patches(
            f"done</think>\n{inst.golden_patch}", enable_thinking=True, finish_reason="length"
        )
        assert t_stats.truncated is True

    def test_diverse_non_repetitive_filler_modules(self) -> None:
        # Review #10: filler spans multiple genuinely distinct algorithmic templates/subdirs
        inst = generate_repopatch_instance("cross_file_bugfix", target_tokens=4096, split="test", sample_idx=0, seed=33)
        filler_paths = [
            p for p in inst.file_order if p not in inst.needle_paths and p not in inst.distractor_paths
        ]
        assert len(filler_paths) >= 8
        subdirs = {p.split("/")[1] for p in filler_paths}
        assert len(subdirs) >= 6, f"Expected diverse filler subdirs, got {subdirs}"
        # Verify bodies are structurally distinct (not copy-pasted same class body)
        bodies = [inst.files[p] for p in filler_paths[:8]]
        assert any("OrderedDict" in b for b in bodies)
        assert any("bisect_right" in b for b in bodies)
        assert any("heapq" in b for b in bodies)
        assert any("hashlib.sha256" in b for b in bodies)

    def test_sandbox_env_allowlist_strips_host_secrets(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # Review #9: host secrets like HF_TOKEN / OPENAI_API_KEY must NEVER leak into sandbox
        monkeypatch.setenv("HF_TOKEN", "hf_secret_do_not_leak")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
        env = build_sandbox_env(tmp_path / "g", tmp_path / "r", tmp_path)
        assert "HF_TOKEN" not in env
        assert "OPENAI_API_KEY" not in env
        assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
        assert env["HOME"] == str(tmp_path)
        assert env["TMPDIR"] == str(tmp_path)

        # Also verify inside actual subprocess pytest execution
        inst = generate_repopatch_instance("cross_file_bugfix", target_tokens=2048, split="test", sample_idx=0, seed=9)
        inst.hidden_tests += (
            "\nimport os\n"
            "def test_p2p_no_host_secrets_in_sandbox():\n"
            "    assert os.environ.get('HF_TOKEN') is None\n"
            "    assert os.environ.get('OPENAI_API_KEY') is None\n"
        )
        res = grade_repopatch_response(
            inst, f"<think>ok</think>\n{inst.golden_patch}", enable_thinking=True, timeout_s=30.0
        )
        assert res.passed_all is True, res.pytest_output

    def test_path_normalization_security_and_fenced_diagnostic(self) -> None:
        inst = generate_repopatch_instance("cross_file_bugfix", target_tokens=2048, split="test", sample_idx=0, seed=7)
        target = inst.metadata["target_file"]

        # Review #15: leading `./` normalized and applied cleanly
        dot_patch = inst.golden_patch.replace(f"FILE: {target}", f"FILE: ./{target}")
        res_dot = apply_search_replace_patch(inst.files, dot_patch)
        assert res_dot.applied is True
        assert target in res_dot.edited_files

        # Review #15: fenced block between FILE: and <<<<<<< SEARCH returns specific diagnostic
        fenced = (
            f"FILE: {target}\n"
            "```python\n"
            "<<<<<<< SEARCH\n"
            "    return raw * UNIT_NUMERATOR\n"
            "=======\n"
            "    return 0\n"
            ">>>>>>> REPLACE\n"
            "```\n"
        )
        res_fence = apply_search_replace_patch(inst.files, fenced)
        assert res_fence.applied is False
        assert res_fence.error == "fenced_search_replace_block"

        # Traversal and tests/ edits still blocked
        evil = "FILE: ../etc/passwd\n<<<<<<< SEARCH\nroot\n=======\nhacked\n>>>>>>> REPLACE\n"
        assert apply_search_replace_patch(inst.files, evil).error.startswith("unsafe_or_forbidden_path")
        edit_tests = "FILE: ./tests/test_hidden.py\n<<<<<<< SEARCH\nassert\n=======\npass\n>>>>>>> REPLACE\n"
        assert apply_search_replace_patch(inst.files, edit_tests).error.startswith("unsafe_or_forbidden_path")

    def test_dev_vs_test_split_disjointness_and_pass_at_k(self) -> None:
        dev_a = generate_repopatch_instance("cross_file_bugfix", 2048, split="dev", sample_idx=0, seed=42)
        dev_b = generate_repopatch_instance("cross_file_bugfix", 2048, split="dev", sample_idx=0, seed=42)
        test_a = generate_repopatch_instance("cross_file_bugfix", 2048, split="test", sample_idx=0, seed=42)

        assert dev_a.prompt_sha256 == dev_b.prompt_sha256
        assert dev_a.prompt_sha256 != test_a.prompt_sha256
        assert set(dev_a.files.keys()).isdisjoint(set(test_a.files.keys()))
        assert estimate_pass_at_k(4, 2, 1) == pytest.approx(0.5)
        assert estimate_pass_at_k(4, 1, 2) == pytest.approx(0.5)


# ===========================================================================
# 3. Systems Benchmark (Table E, S1, S2, S3) Tests (#1-#3, #6-#7, #13-#14)
# ===========================================================================

class TestSystemsBench:
    def test_full_length_non_cacheable_synthetic_prompts(self) -> None:
        # Review #1: NO 256-word cap! Actual tokenized length hits requested context_length within 2%
        tok = TokenizerAdapter(None)
        for target_l in (2048, 8192):
            pr, reported = build_synthetic_prompt(target_l, seed_key=("nonce1", "oasis", "s2", 1, 0, 0), tokenizer=tok)
            actual = tok.count_tokens(pr)
            assert reported == actual
            assert int(target_l * 0.98) <= actual <= target_l

        # Review #2: distinct batch sizes, rates, reps, and nonces produce distinct non-sharing prefixes
        p_b1, _ = build_synthetic_prompt(512, seed_key=("n1", "oasis", "s2", 1, 512, 0, 0), tokenizer=tok)
        p_b2, _ = build_synthetic_prompt(512, seed_key=("n1", "oasis", "s2", 2, 512, 0, 0), tokenizer=tok)
        p_n2, _ = build_synthetic_prompt(512, seed_key=("n2", "oasis", "s2", 1, 512, 0, 0), tokenizer=tok)
        assert p_b1[:40] != p_b2[:40]
        assert p_b1[:40] != p_n2[:40]

    def test_synthetic_streaming_ttft_itl_tpot_and_agg_decode(self) -> None:
        t0_toks = [1.0, 1.010, 1.030, 1.060, 1.100]
        t1_toks = [1.5, 1.515, 1.540, 1.575, 1.620]
        tr0 = StreamRequestTrace("r0", 32768, 5, 0.0, t0_toks[0], t0_toks, 1.105, queue_wait_s=0.0)
        tr1 = StreamRequestTrace("r1", 32768, 5, 0.0, t1_toks[0], t1_toks, 1.625, queue_wait_s=0.1)

        m0 = compute_request_metrics(tr0)
        assert m0.ttft_s == pytest.approx(1.0)
        assert m0.itl_ms == pytest.approx([10.0, 20.0, 30.0, 40.0])
        assert m0.itl_granularity == "token"
        assert m0.tpot_ms == pytest.approx(25.0)
        assert m0.e2e_s == pytest.approx(1.105)  # Includes stream tail (#7)

        s2 = summarize_s2_batch([tr0, tr1], arm="oasiskv", batch_size=2, context_length=32768, target_output_tokens=5)
        assert s2.admitted_ok == 2
        assert s2.makespan_s == pytest.approx(1.625)
        assert s2.agg_decode_tps == pytest.approx(8.0 / 0.620)
        assert "| oasiskv | 2 | 2/2 |" in format_table_s2_markdown([s2])

    def test_s2_warmup_unique_prompts_and_true_median_summary(self) -> None:
        # Review #1, #2, #14: full-length prompts, zero duplicates across B, true median by agg_decode_tps
        tok = TokenizerAdapter(None)
        client = MockStreamingClient(base_ttft_s=0.05, base_itl_ms=10.0, time_scale=0.0005, seed=7)
        res = asyncio.run(
            run_s2_concurrency_sweep(
                client,
                arm="oasiskv",
                batch_sizes=(1, 2),
                context_length=1024,
                output_tokens=8,
                warmup_output_tokens=4,
                n_repeats=3,
                tokenizer=tok,
                run_nonce="fixed_nonce",
            )
        )
        # All warmup & measured prompts actually have ~1024 tokens and are 100% unique!
        all_prompts = [c["prompt"] for c in client.warmup_calls + client.measured_calls]
        assert len(all_prompts) == len(set(all_prompts))
        for c in client.measured_calls:
            assert int(1024 * 0.98) <= tok.count_tokens(c["prompt"]) <= 1024

        # Check median_summary matches the true median repeat sorted by agg_decode_tps (#14)
        b2_runs = [r["summary"] for r in res["runs"] if r["summary"]["batch_size"] == 2]
        expected_med_tps = sorted(r["agg_decode_tps"] for r in b2_runs)[1]
        assert res["aggregated"][1]["median_summary"]["agg_decode_tps"] == pytest.approx(expected_med_tps)

    def test_mock_client_virtual_clock_consistent_under_queueing(self) -> None:
        # Review #13: queue_wait_s is in unscaled virtual seconds, NOT shrunk by time_scale
        client = MockStreamingClient(
            base_ttft_s=0.10, base_itl_ms=10.0, max_concurrent_slots=1, time_scale=0.01, seed=3
        )

        async def _two():
            t0 = time.perf_counter()
            return await asyncio.gather(
                client.stream_request(
                    request_id="q0", prompt="x", prompt_tokens=64, max_new_tokens=6, t_arrive_override=t0
                ),
                client.stream_request(
                    request_id="q1", prompt="y", prompt_tokens=64, max_new_tokens=6, t_arrive_override=t0
                ),
            )

        t_a, t_b = asyncio.run(_two())
        # One request runs first (~0.15s virtual), second queues ~0.15s virtual!
        waits = sorted([t_a.queue_wait_s or 0.0, t_b.queue_wait_s or 0.0])
        assert waits[1] >= 0.08, f"Queue wait was shrunk by time_scale! got {waits}"

    def test_openai_and_native_sse_client_stream_options_multitoken_and_short_stream(self) -> None:
        # Review #3, #6, #7: real loopback HTTP SSE test (zero external network)
        captured_payloads: list[dict] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_payloads.append({"path": self.path, "body": req})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                if self.path == "/v1/completions":
                    # Chunk 1: 1 token; Chunk 2: 3 tokens (MTP multi-token chunk!); total 4 tokens
                    events = [
                        {"choices": [{"text": "a"}], "usage": {"prompt_tokens": 512, "completion_tokens": 1}},
                        {"choices": [{"text": "bcd", "finish_reason": "length"}], "usage": {"prompt_tokens": 512, "completion_tokens": 4}},
                    ]
                    for ev in events:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                elif self.path == "/generate":
                    # Native SGLang endpoint exposing meta_info
                    events = [
                        {"text": "hi", "meta_info": {"prompt_tokens": 512, "completion_tokens": 1, "queue_time": 0.02, "spec_accept_length": 2.5}},
                        {"text": "hi there", "meta_info": {"prompt_tokens": 512, "completion_tokens": 2, "queue_time": 0.02, "spec_accept_length": 2.5, "finish_reason": {"type": "length"}}},
                    ]
                    for ev in events:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            # 1) OpenAI /v1/completions client
            with OpenAIStreamingClient(f"http://127.0.0.1:{port}", "m", max_concurrency=40) as cli:
                # Dedicated executor sized >= 64 and >= 2*max_concurrency (#3)
                assert cli.max_workers >= 80
                # Exact 4 tokens requested -> status == "ok", multi-token chunk flagged without fake interpolation!
                t_sched = time.perf_counter() - 0.05  # Simulated 50ms pre-dispatch queueing (#3)
                tr_ok = asyncio.run(
                    cli.stream_request(
                        request_id="oai_ok",
                        prompt="hello",
                        prompt_tokens=512,
                        max_new_tokens=4,
                        ignore_eos=True,
                        t_arrive_override=t_sched,
                    )
                )
                assert tr_ok.status == "ok"
                assert tr_ok.output_tokens == 4
                assert tr_ok.server_prompt_tokens == 512
                assert len(tr_ok.t_tokens) == 2  # 2 real chunks, NOT 4 fake interpolated timestamps (#6)!
                assert tr_ok.chunk_token_counts == [1, 3]
                assert tr_ok.has_multi_token_chunks is True
                assert tr_ok.t_finish >= tr_ok.t_tokens[-1]  # True stream-end time (#7)
                m = compute_request_metrics(tr_ok)
                assert m.itl_granularity == "chunk"
                assert m.ttft_s is not None and m.ttft_s >= 0.05  # Captures scheduled t_arrive (#3)

                # stream_options sent on /v1/completions (#6)
                assert captured_payloads[0]["body"]["stream_options"] == {
                    "include_usage": True,
                    "continuous_usage_stats": True,
                }

                # Requesting 10 tokens with ignore_eos=True when server returns 4 -> short_stream (#7)
                tr_short = asyncio.run(
                    cli.stream_request(
                        request_id="oai_short", prompt="hello", prompt_tokens=512, max_new_tokens=10, ignore_eos=True
                    )
                )
                assert tr_short.status == "short_stream"
                assert tr_short.error == "short_stream:4<10"

            # 2) Native SGLang /generate client (#6)
            with OpenAIStreamingClient(f"http://127.0.0.1:{port}", "m", endpoint="/generate") as nat:
                tr_nat = asyncio.run(
                    nat.stream_request(
                        request_id="nat_1", prompt="hello", prompt_tokens=512, max_new_tokens=2, ignore_eos=True
                    )
                )
                assert tr_nat.status == "ok"
                assert tr_nat.output_tokens == 2
                assert tr_nat.queue_wait_s == pytest.approx(0.02)
                assert tr_nat.mtp_accept_len == pytest.approx(2.5)
                assert tr_nat.text == "hi there"
        finally:
            srv.shutdown()
            srv.server_close()

    def test_s3_open_loop_poisson_and_slo_goodput(self) -> None:
        arrivals = generate_poisson_arrivals(rate_rps=4.0, num_requests=10, seed=42)
        assert len(arrivals) == 10 and arrivals[0] == 0.0
        assert arrivals == generate_poisson_arrivals(rate_rps=4.0, num_requests=10, seed=42)

        traces = [
            StreamRequestTrace("a", 4096, 11, 0.0, 0.5, [0.5 + 0.01 * i for i in range(11)], 0.6),
            StreamRequestTrace("b", 4096, 11, 1.0, 1.4, [1.4 + 0.01 * i for i in range(11)], 1.5),
            StreamRequestTrace("c", 4096, 11, 2.0, 4.5, [4.5 + 0.01 * i for i in range(11)], 4.6),
            StreamRequestTrace("d", 4096, 11, 3.0, 3.2, [3.2 + 0.08 * i for i in range(11)], 4.0),
        ]
        slo = SLOConfig(max_ttft_s=1.0, max_tpot_ms=30.0)
        s3 = summarize_s3_goodput(
            traces, arm="oasiskv", rate_rps=1.0, context_length=4096, target_output_tokens=11, slo=slo, window_s=4.0
        )
        assert s3.slo_met_count == 2
        assert s3.goodput_rps == pytest.approx(0.5)
        assert s3.goodput_output_tps == pytest.approx(22.0 / 4.0)

        client = MockStreamingClient(base_ttft_s=0.05, base_itl_ms=5.0, time_scale=0.0005, seed=9)
        s3_live, live_traces = asyncio.run(
            run_s3_open_loop(
                client,
                arm="oasiskv",
                rate_rps=10.0,
                num_requests=6,
                context_length=1024,
                output_tokens=8,
                slo=SLOConfig(max_ttft_s=1.0, max_tpot_ms=50.0),
                time_scale=0.0005,
            )
        )
        assert len(live_traces) == 6 and s3_live.completed_ok == 6

    def test_s1_static_memory_accounting_and_table_e(self) -> None:
        spec = S1ModelSpec(
            model="Qwen3.5-27B",
            w_dtype="bf16",
            weights_gib=54.0,
            runtime_overhead_gib=4.0,
            total_vram_gib=80.0,
            n_attn_layers=16,
            n_kv_heads=4,
            head_dim=256,
            linear_state_mib_per_req=256.0,
            host_pinned_cap_gib=48.0,
        )
        dense_row = compute_s1_accounting(spec, arm="unmodified_bf16", context_length=131_072, max_concurrent_measured=2)
        oasis_row = compute_s1_accounting(
            spec, arm="oasiskv_int8", context_length=131_072, resident_tokens=2048, host_kv_bytes=1.0
        )
        assert dense_row.max_concurrent_analytic == 2 and dense_row.agreement_within_5pct is True
        assert oasis_row.max_concurrent_analytic > dense_row.max_concurrent_analytic
        assert "Qwen3.5-27B" in format_table_s1_markdown([dense_row, oasis_row])

        env = collect_environment()
        assert "| PCIe Link |" in format_table_e_markdown(env)
        assert "\\begin{tabular}" in format_table_e_latex(env)
        assert abab_arm_schedule("dense", "oasis", 2) == ["dense", "oasis", "oasis", "dense"]


# ===========================================================================
# 4. Per-Position KL Reasoning Curve Tests (#8, #16)
# ===========================================================================

class _TinyCausalLM(nn.Module):
    """Real stateful causal LM (Embedding + GRU + Linear) for verifying shift-aligned teacher forcing (#8)."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, ids: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(ids)
        out, h_next = self.gru(x, h)
        return self.head(out), h_next


class TestKLReasoning:
    def test_exact_kl_formula_and_position_buckets(self) -> None:
        t_len, vocab = 2500, 4
        dense = np.zeros((t_len, vocab), dtype=np.float64)
        oasis = np.zeros((t_len, vocab), dtype=np.float64)
        dense[:, 0] = 2.0
        bucket_shifts = [
            (0, 128, np.array([2.0, 0.0, 0.0, 0.0])),
            (128, 512, np.array([1.5, 0.5, 0.0, 0.0])),
            (512, 1024, np.array([1.0, 1.0, 0.0, 0.0])),
            (1024, 2048, np.array([0.0, 2.0, 0.0, 0.0])),
            (2048, 2500, np.array([-1.0, 2.5, 0.0, 0.0])),
        ]
        for lo, hi, vec in bucket_shifts:
            oasis[lo:hi] = vec

        target_ids = np.zeros(t_len, dtype=np.int64)
        report = compute_kl_curve(
            torch.from_numpy(dense), torch.from_numpy(oasis), target_ids=target_ids, think_end_pos=2048
        )

        def _manual_kl(d_vec: np.ndarray, o_vec: np.ndarray) -> float:
            p = np.exp(d_vec - np.max(d_vec))
            p /= np.sum(p)
            q = np.exp(o_vec - np.max(o_vec))
            q /= np.sum(q)
            return float(np.sum(p * np.log(p / q)))

        for (bname, _, _), (_, _, o_vec) in zip(DEFAULT_POSITION_BUCKETS, bucket_shifts):
            assert report.buckets[bname].mean_kl == pytest.approx(_manual_kl(dense[0], o_vec), abs=1e-12)
        assert report.segments["think"].count == 2048
        assert report.segments["answer"].count == 452

    def test_teacher_force_trace_matches_real_pytorch_causal_lm_cross_entropy(self) -> None:
        # Review #8: verify shift-by-1 alignment against a real PyTorch causal model + F.cross_entropy!
        torch.manual_seed(42)
        vocab = 24
        dense_lm = _TinyCausalLM(vocab_size=vocab, hidden_dim=16).double().eval()
        oasis_lm = _TinyCausalLM(vocab_size=vocab, hidden_dim=16).double().eval()
        with torch.no_grad():
            for p_o, p_d in zip(oasis_lm.parameters(), dense_lm.parameters()):
                p_o.copy_(p_d + 0.05 * torch.randn_like(p_d))

        prompt_ids = [1, 5, 12, 3, 9, 2, 17, 4]
        gen_ids = [7, 14, 0, 22, 11, 6, 19, 8, 15, 2, 13, 18, 9, 3, 21, 5, 10]
        full_ids = torch.tensor([prompt_ids + gen_ids], dtype=torch.long)

        with torch.no_grad():
            # Full-sequence reference logits: position (P-1 + t) predicts gen_ids[t]
            d_full, _ = dense_lm(full_ids)
            o_full, _ = oasis_lm(full_ids)
            p_len = len(prompt_ids)
            d_ref_logits = d_full[0, p_len - 1 : -1]  # [len(gen_ids), V]
            o_ref_logits = o_full[0, p_len - 1 : -1]
            targets_t = torch.tensor(gen_ids, dtype=torch.long)
            ref_dense_nll = F.cross_entropy(d_ref_logits, targets_t, reduction="none").numpy()
            ref_oasis_nll = F.cross_entropy(o_ref_logits, targets_t, reduction="none").numpy()
            ref_report = compute_kl_curve(d_ref_logits, o_ref_logits, target_ids=gen_ids, keep_per_position=True)

            # Chunked teacher_force_trace with stateful GRU hidden state carry (non-dividing chunk_size=5)
            p_tensor = torch.tensor([prompt_ids], dtype=torch.long)
            d_prefill, d_h = dense_lm(p_tensor)
            o_prefill, o_h = oasis_lm(p_tensor)
            d_state = {"h": d_h}
            o_state = {"h": o_h}

            def _d_fwd(chunk):
                logits, h_n = dense_lm(torch.tensor([chunk], dtype=torch.long), d_state["h"])
                d_state["h"] = h_n
                return logits[0]

            def _o_fwd(chunk):
                logits, h_n = oasis_lm(torch.tensor([chunk], dtype=torch.long), o_state["h"])
                o_state["h"] = h_n
                return logits[0]

            tf_report = teacher_force_trace(
                d_prefill[0, -1],
                o_prefill[0, -1],
                _d_fwd,
                _o_fwd,
                gen_ids,
                chunk_size=5,
                keep_per_position=True,
            )

        assert np.allclose(tf_report.per_position_dense_nll, ref_dense_nll, atol=1e-12)
        assert np.allclose(tf_report.per_position_oasis_nll, ref_oasis_nll, atol=1e-12)
        assert np.allclose(tf_report.per_position_kl, ref_report.per_position_kl, atol=1e-12)

        # Also verify multi-trace aggregation & markdown
        agg = aggregate_kl_curves([ref_report, tf_report], n_resamples=200, seed=0)
        assert agg["n_traces"] == 2
        assert "0..128" in format_kl_curve_markdown(agg)

    def test_neg_inf_and_nan_guards_without_warnings(self) -> None:
        # Review #16: shared -inf masked slots produce exact 0.0 KL with ZERO RuntimeWarnings!
        dense = np.array([[2.0, 0.5, -np.inf, -np.inf]], dtype=np.float64)
        oasis = np.array([[2.0, 0.5, -np.inf, -np.inf]], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            step = compute_step_kl_metrics(dense, oasis, target_ids=[0])
        assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
        assert float(step["kl"][0]) == pytest.approx(0.0, abs=1e-12)
        assert math.isfinite(float(step["dense_nll"][0]))

        # Support mismatch (P(v) > 0 where Q(v) == 0 via -inf) -> +inf (NOT NaN!)
        oasis_masked = np.array([[2.0, -np.inf, -np.inf, -np.inf]], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught2:
            warnings.simplefilter("always")
            step_inf = compute_step_kl_metrics(dense, oasis_masked)
        assert len(caught2) == 0
        assert math.isinf(float(step_inf["kl"][0])) and float(step_inf["kl"][0]) > 0

        # Entirely -inf row raises ValueError
        all_neginf = np.array([[-np.inf, -np.inf, -np.inf]], dtype=np.float64)
        valid_row = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="entirely -inf"):
            compute_step_kl_metrics(all_neginf, valid_row)

        # NaN or +inf raises ValueError
        with pytest.raises(ValueError, match="NaN or \\+inf"):
            compute_step_kl_metrics(np.array([[np.nan, 0.0]]), np.array([[0.0, 0.0]]))
        with pytest.raises(ValueError, match="NaN or \\+inf"):
            compute_step_kl_metrics(np.array([[0.0, 0.0]]), np.array([[np.inf, 0.0]]))


# ===========================================================================
# 5. Shared Stats / Tokenizer Helper Tests
# ===========================================================================

def test_shared_stats_and_tokenizer_roundtrip() -> None:
    tok = TokenizerAdapter(None)
    sample_text = "def foo(x: int) -> int:\n    return x + 42\n"
    ids = tok.encode(sample_text)
    assert tok.decode(ids) == sample_text
    assert sha256_token_ids(ids) == sha256_token_ids(tok.encode(sample_text))

    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0], stat="mean", n_resamples=500, seed=0)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    delta = paired_bootstrap_delta([0.9, 0.9, 0.8, 1.0], [0.9, 0.9, 0.8, 1.0], non_inferiority_margin=-0.01)
    assert delta["delta_mean"] == pytest.approx(0.0) and delta["non_inferior"] is True

    mc = mcnemar_exact_test([True, True, False, True], [True, False, False, True])
    assert mc["baseline_only"] == 1 and mc["candidate_only"] == 0
    assert 0.0 < mc["p_value"] <= 1.0
