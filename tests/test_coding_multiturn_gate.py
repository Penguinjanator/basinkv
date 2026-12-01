"""Unit tests for the multi-turn long-context coding quality gate."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from benchmarks.oasiskv.paper.coding_multiturn_gate import (
    CODING_MULTITURN_BUDGETS,
    CODING_MULTITURN_FAMILIES,
    compare_coding_multiturn_arms,
    evaluate_coding_multiturn_sessions,
    generate_coding_multiturn_session,
    grade_coding_turn,
    load_tokenizer_adapter,
    main,
    query_openai_chat,
    verify_sessions_golden,
)
from benchmarks.oasiskv.paper.repopatch_lc import _ensure_init_files


def test_generate_session_determinism_split_and_budgets():
    s1 = generate_coding_multiturn_session("short", family="calibration_pipeline", split="test", sample_idx=0, seed=7)
    s2 = generate_coding_multiturn_session("short", family="calibration_pipeline", split="test", sample_idx=0, seed=7)
    assert s1.session_id == s2.session_id
    assert s1.prompt_sha256 == s2.prompt_sha256
    assert len(s1.turns) == 3
    assert [t.golden_patch for t in s1.turns] == [t.golden_patch for t in s2.turns]

    # Budget target checks: short (~8K) and medium (~16K) scale monotonically with ~60/25/15 split
    assert 6_500 <= s1.approx_total_tokens <= 9_200
    t1_tok, t2_tok, t3_tok = [t.approx_prompt_tokens for t in s1.turns]
    assert t1_tok > t2_tok > t3_tok > 500

    sm = generate_coding_multiturn_session("medium", family="calibration_pipeline", split="test", sample_idx=0, seed=7)
    assert 13_500 <= sm.approx_total_tokens <= 18_000
    assert sm.approx_total_tokens > s1.approx_total_tokens * 1.7

    # Dev vs test splits use disjoint top-level packages
    s_dev = generate_coding_multiturn_session(2048, family="policy_scheduler", split="dev", seed=7)
    s_test = generate_coding_multiturn_session(2048, family="policy_scheduler", split="test", seed=7)
    assert any(p.startswith("devforge/") for p in s_dev.needle_paths)
    assert any(p.startswith("orionkit/") for p in s_test.needle_paths)
    assert CODING_MULTITURN_BUDGETS == {"short": 8192, "medium": 16384, "long": 32768, "xl": 65536}


@pytest.mark.parametrize("family", CODING_MULTITURN_FAMILIES)
@pytest.mark.parametrize("seed", [7, 19])
def test_golden_passes_and_empty_fails_all_3_turns(family: str, seed: int):
    sess = generate_coding_multiturn_session(2048, family=family, split="test", sample_idx=0, seed=seed)
    ws = dict(sess.turns[0].base_files)

    for turn in sess.turns:
        if turn.turn_index > 0:
            ws = _ensure_init_files({**ws, **turn.added_files})

        # Empty patch MUST fail both with strict parser and allow_empty_eval=True
        res_empty_strict = grade_coding_turn(sess.session_id, turn, ws, "", enable_thinking=True)
        assert res_empty_strict.passed_all is False
        assert res_empty_strict.patch_applied is False

        res_empty_eval = grade_coding_turn(
            sess.session_id, turn, ws, "", enable_thinking=False, allow_empty_eval=True
        )
        assert res_empty_eval.passed_all is False
        assert res_empty_eval.f2p_rate < 1.0

        # Golden patch with pre-filled </think> MUST pass 100% with zero stale traps
        gold_reply = f"reasoning about {family} turn {turn.turn_index + 1}\n</think>\n{turn.golden_patch}"
        res_gold = grade_coding_turn(sess.session_id, turn, ws, gold_reply, enable_thinking=True)
        assert res_gold.patch_applied is True, res_gold.error
        assert res_gold.passed_all is True, res_gold.pytest_output
        assert res_gold.f2p_rate == pytest.approx(1.0)
        assert res_gold.p2p_rate == pytest.approx(1.0)
        assert res_gold.stale_override_trap is False
        ws = res_gold.patched_files


@pytest.mark.parametrize("family", CODING_MULTITURN_FAMILIES)
def test_stale_override_trap_triggers_on_turn2_and_turn3(family: str):
    sess = generate_coding_multiturn_session(2048, family=family, split="dev", sample_idx=1, seed=11)

    # Turn 2 stale patch (keeps Turn 1's superseded constant) MUST trigger stale_override_trap
    t2 = sess.turns[1]
    assert t2.stale_patch is not None
    res_t2_stale = grade_coding_turn(
        sess.session_id, t2, t2.base_files, t2.stale_patch, enable_thinking=False
    )
    assert res_t2_stale.patch_applied is True
    assert res_t2_stale.passed_all is False
    assert res_t2_stale.stale_override_trap is True

    # Turn 3 stale patch (reverts override back to Turn 1 value) MUST also trigger stale_override_trap
    t3 = sess.turns[2]
    assert t3.stale_patch is not None
    res_t3_stale = grade_coding_turn(
        sess.session_id, t3, t3.base_files, t3.stale_patch, enable_thinking=False
    )
    assert res_t3_stale.patch_applied is True
    assert res_t3_stale.passed_all is False
    assert res_t3_stale.stale_override_trap is True


def test_thinking_truncation_and_no_think_mode():
    sess = generate_coding_multiturn_session(2048, family="calibration_pipeline", seed=5, enable_thinking=False)
    t1 = sess.turns[0]

    # Unclosed <think> with enable_thinking=True fails with truncated=True
    unclosed = f"<think>still planning...\n{t1.golden_patch}"
    res_trunc = grade_coding_turn(
        sess.session_id, t1, t1.base_files, unclosed, enable_thinking=True, finish_reason="length"
    )
    assert res_trunc.passed_all is False
    assert res_trunc.patch_applied is False
    assert res_trunc.truncated is True

    # --no-think mode accepts plain SEARCH/REPLACE directly
    res_nothink = grade_coding_turn(
        sess.session_id, t1, t1.base_files, t1.golden_patch, enable_thinking=False
    )
    assert res_nothink.passed_all is True
    assert res_nothink.truncated is False


def test_hybrid_canonical_recovery_vs_strict_progression():
    sess = generate_coding_multiturn_session(2048, family="error_router", seed=13)
    turn_idx_counter = {"n": 0}

    def fail_t1_then_golden(msgs: list[dict[str, str]], max_toks: int) -> tuple[str, str | None, float]:
        idx = turn_idx_counter["n"]
        turn_idx_counter["n"] += 1
        if idx == 0:
            return "<think>oops</think>\nnot a valid patch", "stop", 0.01
        return f"<think>fixing</think>\n{sess.turns[idx].golden_patch}", "stop", 0.01

    # Hybrid mode: recovers canonical Turn 1 state before Turn 2 so Turns 2 & 3 still pass!
    recs_hybrid = evaluate_coding_multiturn_sessions(
        [sess], fail_t1_then_golden, arm_name="hybrid_test", enable_thinking=True, progression_mode="hybrid"
    )
    assert [r["passed_all"] for r in recs_hybrid] == [False, True, True]
    assert [r["used_canonical_recovery"] for r in recs_hybrid] == [False, True, False]
    assert recs_hybrid[0]["session_all_passed"] is False
    assert recs_hybrid[0]["session_exact_pass"] is False

    # Strict mode: does NOT recover Turn 1, so Turn 2 and Turn 3 cascade-fail because Turn 1 stayed buggy
    turn_idx_counter["n"] = 0
    recs_strict = evaluate_coding_multiturn_sessions(
        [sess], fail_t1_then_golden, arm_name="strict_test", enable_thinking=True, progression_mode="strict"
    )
    assert recs_strict[0]["passed_all"] is False
    assert recs_strict[1]["passed_all"] is False
    assert all(r["used_canonical_recovery"] is False for r in recs_strict)


def test_mock_openai_server_and_compare_arms_end_to_end(tmp_path: Path):
    sessions = [
        generate_coding_multiturn_session(2048, family=fam, split="test", sample_idx=0, seed=21)
        for fam in ("calibration_pipeline", "policy_scheduler")
    ]
    # Map (t1_user_msg_prefix, current_turn_user_msg_tail) -> (golden_patch, stale_patch)
    turn_lookup: dict[tuple[str, str], tuple[str, str | None]] = {}
    for s in sessions:
        t1_head = s.turns[0].user_message[:120]
        for t in s.turns:
            turn_lookup[(t1_head, t.user_message[-120:])] = (t.golden_patch, t.stale_patch)

    mode_holder = {"mode": "oracle"}
    captured_payloads: list[dict[str, Any]] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(body)
            msgs = body["messages"]
            t1_head = msgs[1]["content"][:120]
            cur_tail = msgs[-1]["content"][-120:]
            gold, stale = turn_lookup[(t1_head, cur_tail)]
            patch = stale if (mode_holder["mode"] == "stale" and stale is not None) else gold

            # Test SGLang-style split reasoning_content + content on oracle arm!
            resp_obj = {
                "id": "chatcmpl-mock",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Inspecting live config and applying patch.",
                            "content": patch,
                        },
                    }
                ],
            }
            encoded = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        def _client(msgs: list[dict[str, str]], max_toks: int) -> tuple[str, str | None, float]:
            return query_openai_chat(
                base_url, "mock-qwen3", msgs, max_tokens=max_toks, enable_thinking=True
            )

        mode_holder["mode"] = "oracle"
        base_jsonl = tmp_path / "dense.jsonl"
        base_recs = evaluate_coding_multiturn_sessions(
            sessions, _client, arm_name="dense", enable_thinking=True, output_jsonl=base_jsonl
        )
        assert base_jsonl.exists()
        assert len(base_recs) == 6
        assert all(r["passed_all"] for r in base_recs)
        assert all(r["session_exact_pass"] for r in base_recs)
        assert all(not r["stale_override_trap"] for r in base_recs)

        mode_holder["mode"] = "stale"
        cand_recs = evaluate_coding_multiturn_sessions(
            sessions, _client, arm_name="stale_sparse", enable_thinking=True, output_jsonl=tmp_path / "stale.jsonl"
        )
        assert len(cand_recs) == 6

        cmp = compare_coding_multiturn_arms(base_recs, cand_recs)
        assert cmp["n_turns"] == 6
        assert cmp["n_sessions"] == 2
        assert cmp["baseline_turn_pass_rate"] == pytest.approx(1.0)
        assert cmp["candidate_turn_pass_rate"] < 1.0
        assert cmp["baseline_session_exact_pass_rate"] == pytest.approx(1.0)
        assert cmp["candidate_session_exact_pass_rate"] == pytest.approx(0.0)
        assert cmp["stale_traps_baseline"] == 0
        assert cmp["stale_traps_candidate"] == 4  # Turn 2 & Turn 3 across 2 sessions
        assert cmp["paired_turn_pass_delta"]["delta_mean"] < 0.0
        assert "p_value" in cmp["mcnemar_turn_pass"]
        assert set(cmp["per_turn"].keys()) == {"turn_1", "turn_2", "turn_3"}
    finally:
        server.shutdown()
        server.server_close()


def test_verify_golden_cli_and_tokenizer_fallback():
    # Fallback when given an nonexistent/offline tokenizer name
    tok = load_tokenizer_adapter("")
    assert tok.is_fallback is True

    sess = generate_coding_multiturn_session(2048, family="calibration_pipeline", seed=3)
    rep = verify_sessions_golden([sess], enable_thinking=True)
    assert rep["all_ok"] is True

    # CLI --verify-golden with --no-think returns exit code 0
    rc = main(["--verify-golden", "--no-think", "--regimes", "2048", "--families", "policy_scheduler,error_router", "--seed", "9"])
    assert rc == 0
