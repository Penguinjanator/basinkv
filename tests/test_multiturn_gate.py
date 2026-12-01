"""Unit tests for the multi-turn stateful conversation quality gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from benchmarks.oasiskv.paper.multiturn_gate import (
    compare_multiturn_arms,
    evaluate_multiturn_sessions,
    generate_multiturn_session,
    score_multiturn_response,
)


def test_generate_multiturn_session_deterministic_and_budgets():
    s1 = generate_multiturn_session("short", sample_idx=0, seed=7)
    s2 = generate_multiturn_session("short", sample_idx=0, seed=7)
    assert s1.session_id == s2.session_id
    assert len(s1.turns) == 6
    assert [t.expected for t in s1.turns] == [t.expected for t in s2.turns]
    # Short session stays close to 4K target; medium scales up cleanly
    assert 2000 <= s1.approx_total_tokens <= 4600
    sm = generate_multiturn_session("medium", sample_idx=0, seed=7)
    assert sm.approx_total_tokens > s1.approx_total_tokens * 3

    # Verify Turn 3 overrides Turn 1's KEY_B and Turn 6 checksum matches (KEY_A + active KEY_B) % 10000
    key_a = s1.turns[0].expected["ACK_A"]
    key_b_new = s1.turns[2].expected["KEY_B"]
    key_b_old = s1.turns[2].stale_traps["KEY_B"]
    assert key_b_new != key_b_old
    assert s1.turns[5].expected["CHECKSUM"] == f"{(int(key_a) + int(key_b_new)) % 10000:04d}"


def test_score_multiturn_response_detects_stale_trap_and_prefilled_think():
    sess = generate_multiturn_session(1024, sample_idx=1, seed=11)
    t6 = sess.turns[5]
    # Exact answer after pre-filled </think> passes cleanly
    good = (
        "checking earlier turns...\n</think>\n"
        f"KEY_C={t6.expected['KEY_C']}, KEY_B={t6.expected['KEY_B']}, "
        f"TIMEOUT_MS={t6.expected['TIMEOUT_MS']}, CHECKSUM={t6.expected['CHECKSUM']}"
    )
    r_good = score_multiturn_response(t6, good, enable_thinking=True)
    assert r_good.exact_match is True
    assert r_good.score == pytest.approx(1.0)
    assert r_good.stale_trap_triggered is False

    # Answering with the superseded Turn 1 KEY_B triggers stale_trap_triggered and lowers score
    stale = (
        f"KEY_C={t6.expected['KEY_C']}, KEY_B={t6.stale_traps['KEY_B']}, "
        f"TIMEOUT_MS={t6.expected['TIMEOUT_MS']}, CHECKSUM={t6.expected['CHECKSUM']}"
    )
    r_stale = score_multiturn_response(t6, stale, enable_thinking=False)
    assert r_stale.exact_match is False
    assert r_stale.score == pytest.approx(0.75)
    assert r_stale.stale_trap_triggered is True


def test_evaluate_and_compare_multiturn_arms(tmp_path: Path):
    sessions = [generate_multiturn_session(1024, sample_idx=i, seed=3) for i in range(2)]
    sess_by_key = {(s.turns[0].user_message, t.user_message): t for s in sessions for t in s.turns}

    def oracle_chat(msgs, max_toks):
        turn = sess_by_key[(msgs[1]["content"], msgs[-1]["content"])]
        txt = ", ".join(f"{k}={v}" for k, v in turn.expected.items())
        return txt, "stop", 0.01

    def stale_chat(msgs, max_toks):
        turn = sess_by_key[(msgs[1]["content"], msgs[-1]["content"])]
        vals = dict(turn.expected)
        vals.update(turn.stale_traps)
        txt = ", ".join(f"{k}={v}" for k, v in vals.items())
        return txt, "stop", 0.01

    base_recs = evaluate_multiturn_sessions(sessions, oracle_chat, arm_name="dense", output_jsonl=tmp_path / "base.jsonl")
    cand_recs = evaluate_multiturn_sessions(sessions, stale_chat, arm_name="stale_sparse")
    cmp = compare_multiturn_arms(base_recs, cand_recs)
    assert cmp["n_turns"] == 12
    assert cmp["baseline_mean"] == pytest.approx(1.0)
    assert cmp["candidate_mean"] < 1.0
    assert cmp["stale_traps_baseline"] == 0
    assert cmp["stale_traps_candidate"] == 6  # Turns 3, 4, 6 across 2 sessions
