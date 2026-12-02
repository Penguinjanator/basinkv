"""Offline tests for the LongBench v2 runner and the paper matrix orchestrator."""

from __future__ import annotations

import http.server
import json
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest

from benchmarks.oasiskv.paper import TokenizerAdapter, write_jsonl
from benchmarks.oasiskv.paper import longbench_v2 as lb
from benchmarks.oasiskv.paper import run_paper_matrix as pm


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible server that answers synthetic items by reading the prompt
# ---------------------------------------------------------------------------

_NEEDLE_RE = re.compile(r"The current access code for vault (\S+) is (\d{6})\.")
_QUESTION_RE = re.compile(r"What is the current access code for vault (\S+)\?")
_CHOICE_RE = re.compile(r"^\(([ABCD])\) (\d{6})$", re.MULTILINE)


def _oracle_letter(prompt: str) -> str:
    vault = _QUESTION_RE.search(prompt).group(1)  # type: ignore[union-attr]
    code = next(c for v, c in _NEEDLE_RE.findall(prompt) if v == vault)
    return next(letter for letter, c in _CHOICE_RE.findall(prompt) if c == code)


def _make_handler(policy: Callable[[str], str], log: list[dict[str, Any]]) -> type:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # silence test output
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            log.append(body)
            prompt = body["messages"][-1]["content"]
            payload = {
                "choices": [{"message": {"role": "assistant", "content": policy(prompt)}, "finish_reason": "stop"}]
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


@pytest.fixture
def mock_server():
    servers: list[http.server.ThreadingHTTPServer] = []

    def _start(policy: Callable[[str], str]) -> tuple[str, list[dict[str, Any]]]:
        log: list[dict[str, Any]] = []
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(policy, log))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}", log

    yield _start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def oracle_policy(prompt: str) -> str:
    """Correct answer, with a distractor letter planted inside the scratchpad."""
    letter = _oracle_letter(prompt)
    decoy = "A" if letter != "A" else "B"
    return f"<think>Maybe the correct answer is ({decoy})? Re-reading.</think>\nThe correct answer is ({letter})"


def wrong_on_hard_policy(prompt: str) -> str:
    """Correct on easy items; picks a superseded code (wrong letter) on hard items."""
    letter = _oracle_letter(prompt)
    if "A superseded access code" in prompt:
        letter = "ABCD"[("ABCD".index(letter) + 1) % 4]
    return f"The correct answer is ({letter})"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _item(**kw: Any) -> lb.LBv2Item:
    base = dict(
        id="x1", domain="Single-Document QA", sub_domain="s", difficulty="easy", length="short",
        question="Which color?", choice_A="red", choice_B="green", choice_C="blue", choice_D="cyan",
        answer="C", context="The sky is blue. " * 50,
    )
    base.update(kw)
    return lb.LBv2Item(**base)


def test_prompt_matches_official_template():
    p = lb.build_prompt(_item())
    text = p["prompt"]
    assert text.startswith("Please read the following text and answer the question below.\n\n<text>\n")
    assert "</text>\n\nWhat is the correct answer to this question: Which color?\n" in text
    assert "Choices:\n(A) red\n(B) green\n(C) blue\n(D) cyan\n" in text
    assert text.endswith('Format your response as follows: "The correct answer is (insert answer here)".')
    assert p["truncated"] is False
    assert len(p["prompt_sha256"]) == 64


def test_prompt_document_with_placeholders_is_not_reexpanded():
    p = lb.build_prompt(_item(context="literal $Q$ and $C_A$ tokens"))
    assert "literal $Q$ and $C_A$ tokens" in p["prompt"]


def test_middle_truncation_keeps_question_and_respects_budget():
    tok = TokenizerAdapter()
    ctx = "HEADMARK " + " ".join(f"w{i}" for i in range(3000)) + " TAILMARK"
    p = lb.build_prompt(_item(context=ctx), tokenizer=tok, max_context_tokens=400)
    assert p["truncated"] is True
    assert p["n_prompt_tok"] <= 400
    assert "HEADMARK" in p["prompt"] and "TAILMARK" in p["prompt"]
    assert "w1500" not in p["prompt"]
    assert "Which color?" in p["prompt"] and "(D) cyan" in p["prompt"]


def test_truncation_budget_too_small_raises():
    with pytest.raises(ValueError, match="no room"):
        lb.build_prompt(_item(), tokenizer=TokenizerAdapter(), max_context_tokens=5)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("The correct answer is (B)", "B"),
        ("The correct answer is B.", "B"),
        ("the correct answer is (c)", "C"),
        ("**The correct answer is (D)**", "D"),
        ("The correct answer is **(A)**", "A"),
        ("Final answer: C", "C"),
        ("Answer: (B)", "B"),
        ("<answer>D</answer>", "D"),
        ("So we get $\\boxed{B}$.", "B"),
        ("\\boxed{\\text{(C)}}", "C"),
        ("A", "A"),
        ("(c)", "C"),
        ("B.", "B"),
        ("(D) cyan is right", "D"),
        # Last explicit answer wins when the model revises itself.
        ("The correct answer is (A). Wait, re-checking: the correct answer is (C).", "C"),
        # Distractor letters inside a closed scratchpad are ignored.
        ("<think>Option A? The correct answer is (A).</think>The correct answer is (C)", "C"),
        # Templates that pre-fill <think> emit only the closing tag.
        ("reasoning about (B) and (D)...\n</think>\n\nThe correct answer is (D)", "D"),
    ],
)
def test_extract_answer_positive(text, expected):
    assert lb.extract_answer(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        # Unterminated scratchpad (reasoning hit the token cap): never fish inside it.
        "<think>The correct answer is (A). Hmm, but maybe B",
        # Closed scratchpad with an answer inside, nothing after it.
        "<think>The correct answer is (B)</think>",
        # Template echo.
        'The correct answer is (insert answer here)',
        # Prose with letters / articles but no explicit answer.
        "A careful reading suggests options B and D are both plausible.",
        "The answer is a matter of interpretation.",
        "The answer is Both of them.",
        "I cannot determine this from the text.",
        "The correct answer is (E)",
    ],
)
def test_extract_answer_none(text):
    assert lb.extract_answer(text) is None


def test_strip_thinking_flags_truncation():
    assert lb.strip_thinking("<think>still going") == ("", True)
    assert lb.strip_thinking("<think>x</think>ans") == ("ans", False)
    assert lb.strip_thinking("plain") == ("plain", False)


# ---------------------------------------------------------------------------
# Data loading and stratified sampling
# ---------------------------------------------------------------------------

def test_synthetic_items_deterministic_and_balanced():
    a = lb.synthetic_items(48, seed=7)
    b = lb.synthetic_items(48, seed=7)
    c = lb.synthetic_items(48, seed=8)
    assert a == b
    assert a != c
    assert {it.length for it in a} == set(lb.LENGTHS)
    assert {it.difficulty for it in a} == set(lb.DIFFICULTIES)
    assert len({it.domain for it in a}) == 6
    for it in a:
        assert _oracle_letter(lb.build_prompt(it)["prompt"]) == it.answer


def test_stratified_sample_deterministic_and_proportional():
    items = lb.synthetic_items(120, seed=1)
    s1 = lb.stratified_sample(items, max_samples=30, seed=3)
    s2 = lb.stratified_sample(list(reversed(items)), max_samples=30, seed=3)
    s3 = lb.stratified_sample(items, max_samples=30, seed=4)
    assert [it.id for it in s1] == [it.id for it in s2]  # input order does not matter
    assert [it.id for it in s1] != [it.id for it in s3]
    assert len(s1) == 30 and len({it.id for it in s1}) == 30
    # Each (length, difficulty) cell holds 1/6 of the population, so 5 of 30 each.
    for length in lb.LENGTHS:
        for diff in lb.DIFFICULTIES:
            assert sum(1 for it in s1 if it.length == length and it.difficulty == diff) == 5


def test_stratified_sample_filters_and_full_set():
    items = lb.synthetic_items(48, seed=1)
    only_long_hard = lb.stratified_sample(items, lengths=["long"], difficulties=["hard"])
    assert only_long_hard and all(it.length == "long" and it.difficulty == "hard" for it in only_long_hard)
    assert len(lb.stratified_sample(items, max_samples=0)) == 48
    assert len(lb.stratified_sample(items, max_samples=1000)) == 48
    with pytest.raises(ValueError, match="No LongBench v2 items"):
        lb.stratified_sample(items, domains=["Nonexistent Domain"])


def test_load_jsonl_and_json_array(tmp_path):
    raw = {
        "_id": "a1", "domain": "Multi-Document QA", "sub_domain": "x", "difficulty": "Hard",
        "length": "Long", "question": "q", "choice_A": "1", "choice_B": "2", "choice_C": "3",
        "choice_D": "4", "answer": "b", "context": "ctx",
    }
    jl = tmp_path / "d.jsonl"
    jl.write_text(json.dumps(raw) + "\n")
    arr = tmp_path / "d.json"
    arr.write_text(json.dumps([raw]))
    for path in (jl, arr):
        (it,) = lb.load_jsonl_items(path)
        assert (it.id, it.answer, it.length, it.difficulty) == ("a1", "B", "long", "hard")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**raw, "answer": "E"}) + "\n")
    with pytest.raises(ValueError, match="invalid answer"):
        lb.load_jsonl_items(bad)
    dup = tmp_path / "dup.jsonl"
    dup.write_text((json.dumps(raw) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        lb.load_jsonl_items(dup)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_wilson_ci_known_values():
    lo, hi = lb.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    lo0, hi0 = lb.wilson_ci(0, 20)
    assert lo0 == 0.0 and hi0 == pytest.approx(0.1611, abs=1e-4)
    with pytest.raises(ValueError):
        lb.wilson_ci(0, 0)


def _doc(arm: str, correct: dict[str, bool], **cfg: Any) -> dict[str, Any]:
    items = []
    for i, (iid, ok) in enumerate(sorted(correct.items())):
        items.append({
            "id": iid, "length": lb.LENGTHS[i % 3], "difficulty": lb.DIFFICULTIES[i % 2],
            "domain": "Single-Document QA", "correct": ok, "pred": "A" if ok else "B",
            "prompt_sha256": f"h{iid}", "error": None, "finish_reason": "stop",
        })
    config = {"arm": arm, "model": "m", "enable_thinking": False, "max_tokens": 128,
              "max_context_tokens": 0, "dataset_source": "synthetic", **cfg}
    return {"schema": lb.SCHEMA, "config": config, "items": items, "summary": lb.summarize(items, n_boot=200)}


def test_compare_runs_exact_mcnemar_and_discordant_counts():
    ids = [f"i{k:02d}" for k in range(20)]
    base = {i: k < 14 for k, i in enumerate(ids)}            # 14/20
    cand = dict(base)
    for i in ids[:6]:                                        # 6 baseline-only wins
        cand[i] = False
    for i in ids[14:15]:                                     # 1 candidate-only win
        cand[i] = True
    cmp = lb.compare_runs(_doc("stock", base), _doc("oasis", cand), n_boot=500)
    mc = cmp["overall"]["mcnemar"]
    assert (mc["both_pass"], mc["baseline_only"], mc["candidate_only"], mc["both_fail"]) == (8, 6, 1, 5)
    expected_p = 2.0 * sum(math.comb(7, k) for k in range(2)) / 2**7   # = 0.125
    assert mc["p_value"] == pytest.approx(expected_p)
    assert cmp["overall"]["delta"] == pytest.approx((9 - 14) / 20)
    assert cmp["overall"]["non_inferior"] is False
    assert set(cmp["by_length"]) == set(lb.LENGTHS) and set(cmp["by_difficulty"]) == set(lb.DIFFICULTIES)
    assert sum(b["n"] for b in cmp["by_length"].values()) == 20


def test_compare_runs_rejects_mismatched_pairs():
    base = _doc("stock", {"a": True, "b": False})
    with pytest.raises(ValueError, match="Item sets differ"):
        lb.compare_runs(base, _doc("oasis", {"a": True, "c": False}))
    other = _doc("oasis", {"a": True, "b": True})
    other["items"][0]["prompt_sha256"] = "different"
    with pytest.raises(ValueError, match="Prompt hash mismatch"):
        lb.compare_runs(base, other)
    with pytest.raises(ValueError, match="enable_thinking"):
        lb.compare_runs(base, _doc("oasis", {"a": True, "b": True}, enable_thinking=True))


def test_compare_runs_excludes_transport_errors():
    base = _doc("stock", {"a": True, "b": True, "c": False})
    cand = _doc("oasis", {"a": True, "b": False, "c": False})
    cand["items"][1]["error"] = "URLError: refused"
    cmp = lb.compare_runs(base, cand, n_boot=100)
    assert cmp["n_excluded_errors"] == 1 and cmp["excluded_ids"] == ["b"]
    assert cmp["overall"]["n"] == 2


# ---------------------------------------------------------------------------
# End-to-end against a mock HTTP server
# ---------------------------------------------------------------------------

def test_end_to_end_synthetic_with_compare(mock_server, tmp_path):
    good_url, good_log = mock_server(oracle_policy)
    bad_url, _ = mock_server(wrong_on_hard_policy)
    base_json = tmp_path / "stock.json"
    cand_json = tmp_path / "cand.json"
    common = ["--synthetic", "--synthetic-n", "24", "--seed", "5", "--model", "mock", "--quiet",
              "--disable-thinking", "--bootstrap-resamples", "300"]

    assert lb.main([*common, "--base-url", good_url, "--arm", "stock", "--out-json", str(base_json)]) == 0
    base = json.loads(base_json.read_text())
    assert base["schema"] == lb.SCHEMA
    assert base["summary"]["overall"]["accuracy"] == 1.0
    assert base["summary"]["overall"]["n"] == 24
    assert set(base["summary"]["by_length"]) == set(lb.LENGTHS)
    assert (tmp_path / "stock.md").read_text().startswith("### LongBench v2: `stock` on `mock`")
    # --disable-thinking is forwarded to the server.
    assert good_log[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert good_log[0]["temperature"] == 0.0 and good_log[0]["max_tokens"] == lb.DEFAULT_MAX_TOKENS_DIRECT

    rc = lb.main([*common, "--base-url", bad_url, "--arm", "oasis", "--concurrency", "4",
                  "--out-json", str(cand_json), "--compare-json", str(base_json)])
    assert rc == 0
    cand = json.loads(cand_json.read_text())
    n_hard = sum(1 for it in cand["items"] if it["difficulty"] == "hard")
    assert n_hard == 12
    mc = cand["comparison"]["overall"]["mcnemar"]
    assert (mc["baseline_only"], mc["candidate_only"], mc["both_pass"]) == (n_hard, 0, 24 - n_hard)
    assert cand["comparison"]["by_difficulty"]["easy"]["delta"] == 0.0
    assert cand["comparison"]["by_difficulty"]["hard"]["candidate_accuracy"] == 0.0
    md = (tmp_path / "cand.md").read_text()
    assert "### Paired comparison: `oasis` vs `stock`" in md and "12 / 0" in md


def test_end_to_end_server_down_records_errors(tmp_path):
    out = tmp_path / "down.json"
    argv = ["--synthetic", "--synthetic-n", "3", "--base-url", "http://127.0.0.1:9", "--model", "m",
            "--retries", "0", "--request-timeout-s", "2", "--quiet", "--out-json", str(out)]
    assert lb.main(argv) == 2
    doc = json.loads(out.read_text())
    assert doc["summary"]["overall"]["n_errors"] == 3
    assert all(r["error"] and r["pred"] is None for r in doc["items"])
    assert lb.main([*argv, "--allow-errors"]) == 0


def test_cli_subprocess_entrypoint(mock_server, tmp_path):
    url, _ = mock_server(oracle_policy)
    out = tmp_path / "cli.json"
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.oasiskv.paper.longbench_v2", "--synthetic", "--synthetic-n", "6",
         "--base-url", url, "--model", "mock", "--quiet", "--max-samples", "6", "--out-json", str(out)],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "| **Overall** | 6 | 6 | 100.0% |" in proc.stdout
    assert json.loads(out.read_text())["summary"]["overall"]["correct"] == 6


def test_dry_run_makes_no_requests(capsys):
    assert lb.main(["--synthetic", "--dry-run", "--max-samples", "12"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["n_items"] == 12 and len(info["strata"]) == 6


# ---------------------------------------------------------------------------
# Paper matrix orchestrator
# ---------------------------------------------------------------------------

def test_matrix_dry_run_plan_and_manifest(tmp_path, capsys):
    fake_repo = tmp_path / "repo"
    (fake_repo / "benchmarks" / "oasiskv").mkdir(parents=True)
    rdir = tmp_path / "results"
    rc = pm.main(["--dry-run", "--results-dir", str(rdir), "--repo-root", str(fake_repo),
                  "--python", "python3"])
    assert rc == 0
    out = capsys.readouterr().out
    manifest = json.loads((rdir / "manifest.json").read_text())
    assert manifest["schema"] == pm.MANIFEST_SCHEMA and manifest["dry_run"] is True
    runs = {r["run_id"]: r for r in manifest["runs"]}
    cells = {r["cell"] for r in runs.values()}
    assert cells == set(pm.ALL_CELLS)
    # Cell A: 2 models x 2 weight variants x 5 arms.
    a_runs = [r for r in runs.values() if r["cell"] == "A"]
    assert len(a_runs) == 20 and all(r["status"] == "planned" for r in a_runs)
    fp8_kv = runs["A-qwen3-8-27b-bf16-unmodified_fp8_kv"]["server_cmd"]
    assert fp8_kv[fp8_kv.index("--kv-cache-dtype") + 1] == "fp8_e5m2"
    fp8_w = runs["A-qwen3-6-35b-a3b-fp8-oasiskv_wht_int4"]["server_cmd"]
    assert fp8_w[fp8_w.index("--quantization") + 1] == "fp8"
    ocfg = json.loads(fp8_w[fp8_w.index("--oasiskv-config") + 1])
    assert ocfg["pcie_quant"] == "wht_int4" and ocfg["index_quant"] == "sphere_int4"
    mtp = runs["A-qwen3-8-27b-bf16-oasiskv_mtp"]["server_cmd"]
    assert "NEXTN" in mtp and "--enable-oasiskv" in mtp
    assert "--enable-oasiskv" not in runs["A-qwen3-8-27b-bf16-unmodified_bf16_kv"]["server_cmd"]
    # Cell B defaults to ibm-granite/granite-4.0-h-small (planned); missing C/D/E inputs are blocked.
    b_runs = [r for r in runs.values() if r["cell"] == "B"]
    assert len(b_runs) == 3 and all(r["status"] == "planned" for r in b_runs)
    assert all(r["status"] == "blocked" for r in runs.values() if r["cell"] in "CDE")
    assert "not present" in runs["E-qwen3-6-35b-a3b-sparse-prefill-microbench"]["blocked_reason"]
    assert manifest["total_est_gpu_hours"] > manifest["runnable_est_gpu_hours"] > 0
    assert "Estimated GPU time" in out and "sglang.launch_server" in out


def test_matrix_dry_run_unblocked_cells(tmp_path, capsys):
    fake_repo = tmp_path / "repo"
    scripts = fake_repo / "benchmarks" / "oasiskv"
    scripts.mkdir(parents=True)
    (scripts / "bench_vllm_live.py").write_text("# accepts --model --mode --output-json\n")
    (scripts / "bench_sparse_prefill.py").write_text("# accepts --measure-attn only\n")
    rdir = tmp_path / "results"
    gguf = tmp_path / "m.gguf"
    rc = pm.main(["--dry-run", "--results-dir", str(rdir), "--repo-root", str(fake_repo),
                  "--cells", "B,C,D,E", "--cross-family-model", "org/Hybrid-MoE",
                  "--longbench-gguf", str(gguf), "--longbench-max-samples", "40"])
    assert rc == 0
    capsys.readouterr()
    runs = {r["run_id"]: r for r in json.loads((rdir / "manifest.json").read_text())["runs"]}
    assert all(r["status"] == "planned" for r in runs.values())
    c_runs = [r for r in runs.values() if r["cell"] == "C"]
    stock = next(r for r in c_runs if r["arm"] == "stock")
    wht = next(r for r in c_runs if r["arm"] == "oasiskv_wht_int4")
    assert "--oasiskv" not in stock["server_cmd"] and "-np" in stock["server_cmd"]
    assert wht["server_cmd"][wht["server_cmd"].index("--oasiskv-kv-quant") + 1] == "wht_int4"
    client = wht["client_cmds"][0]
    assert client[client.index("--compare-json") + 1] == stock["outputs"][0]
    assert "--compare-json" not in stock["client_cmds"][0]
    # Flags absent from a target script's source are flagged for the operator.
    e_run = next(r for r in runs.values() if r["cell"] == "E")
    assert any("--contexts" in n and "--out" in n for n in e_run["notes"])
    d_run = next(r for r in runs.values() if r["cell"] == "D")
    assert not any("not found" in n for n in d_run["notes"])


def test_matrix_rejects_bad_cells(tmp_path):
    with pytest.raises(SystemExit):
        pm.main(["--dry-run", "--results-dir", str(tmp_path), "--cells", "A,Z"])


def test_matrix_execute_blocked_runs_write_status(tmp_path, capsys):
    fake_repo = tmp_path / "repo"
    (fake_repo / "benchmarks" / "oasiskv").mkdir(parents=True)
    rdir = tmp_path / "results"
    rc = pm.main(["--results-dir", str(rdir), "--repo-root", str(fake_repo), "--cells", "D,E"])
    capsys.readouterr()
    assert rc == 0  # blocked runs are not failures
    statuses = [json.loads(p.read_text()) for p in (rdir / "run_status").glob("*.json")]
    assert len(statuses) == 3 and all(s["status"] == "blocked" for s in statuses)


def test_matrix_execute_runs_client_command(tmp_path, capsys):
    """A planned run with no server executes its client and records completion."""
    cfg = pm.MatrixConfig(results_dir=tmp_path / "r", repo_root=_REPO_ROOT)
    marker = tmp_path / "ran.txt"
    run = pm.PlannedRun(
        cell="E", run_id="E-test", title="t", model="m", engine="script", arm="a", weights="bf16",
        server_cmd=None, client_cmds=[[sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ok')"]],
        outputs=[str(marker)], est_gpu_min=1.0,
    )
    failing = pm.PlannedRun(
        cell="E", run_id="E-fail", title="t", model="m", engine="script", arm="a", weights="bf16",
        server_cmd=None, client_cmds=[[sys.executable, "-c", "raise SystemExit(3)"]],
        outputs=[], est_gpu_min=1.0,
    )
    assert pm.execute_plan(cfg, [run, failing], ready_timeout_s=5, skip_existing=False) == 1
    capsys.readouterr()
    assert marker.read_text() == "ok"
    ok = json.loads((cfg.results_dir / "run_status" / "E-test.json").read_text())
    bad = json.loads((cfg.results_dir / "run_status" / "E-fail.json").read_text())
    assert ok["status"] == "completed" and bad["status"] == "failed" and bad["returncode"] == 3
    st = pm.execute_run(cfg, run, ready_timeout_s=5, skip_existing=True)
    assert st["status"] == "skipped_existing"


def test_matrix_aggregate_tables(mock_server, tmp_path, capsys):
    rdir = tmp_path / "results"
    cdir = rdir / "C"
    good_url, _ = mock_server(oracle_policy)
    bad_url, _ = mock_server(wrong_on_hard_policy)
    stock = cdir / "longbench_v2-m-stock.json"
    common = ["--synthetic", "--synthetic-n", "12", "--model", "Qwen3.6-35B-A3B", "--quiet",
              "--bootstrap-resamples", "200"]
    assert lb.main([*common, "--base-url", good_url, "--arm", "stock", "--out-json", str(stock)]) == 0
    assert lb.main([*common, "--base-url", bad_url, "--arm", "oasiskv_wht_int4",
                    "--out-json", str(cdir / "longbench_v2-m-wht.json"), "--compare-json", str(stock)]) == 0

    s2_path = rdir / "A" / "run1" / "systems_s2.jsonl"
    write_jsonl(s2_path, [{"table_s2": {"arm": "oasiskv_int8", "aggregated": [{
        "arm": "oasiskv_int8", "batch_size": 16, "context_length": 65536,
        "agg_decode_tps": {"point": 299.2, "ci_low": 290.0, "ci_high": 305.0, "n": 2},
        "ttft_p50_s": {"point": 19.2, "ci_low": 19.0, "ci_high": 19.5, "n": 2},
    }]}}])
    coding_path = rdir / "A" / "run1" / "coding_multiturn.jsonl"
    write_jsonl(coding_path, [
        {"arm": "oasiskv_int8", "model": "m", "session_id": f"s{k // 3}", "passed_all": k != 4,
         "session_exact_pass": k // 3 == 0, "stale_override_trap": False, "regime": "medium"}
        for k in range(6)
    ])
    (rdir / "manifest.json").write_text(json.dumps({"schema": pm.MANIFEST_SCHEMA, "runs": [{
        "run_id": "run1", "cell": "A", "model": "Qwen/Qwen3.8-27B", "weights": "fp8",
        "arm": "oasiskv_int8", "outputs": [str(s2_path), str(coding_path)],
    }]}))
    (rdir / "run_status").mkdir()
    (rdir / "run_status" / "run1.json").write_text(json.dumps({
        "schema": pm.STATUS_SCHEMA, "run_id": "run1", "cell": "A", "status": "completed", "wall_s": 600.0,
    }))

    capsys.readouterr()  # drop the longbench_v2 runs' own stdout
    assert pm.main(["--aggregate", str(rdir)]) == 0
    md = capsys.readouterr().out
    assert md == (rdir / "paper_tables.md").read_text() + "\n"
    assert "| run1 | A | completed | 10.0 |" in md
    assert "| Qwen3.6-35B-A3B | Stock (llama.cpp, FA on) | 12 | 100.0%" in md
    assert "| Qwen3.6-35B-A3B | OasisKV WHT-INT4 | 12 | 50.0%" in md
    assert "OasisKV WHT-INT4 vs Stock (llama.cpp, FA on) | 12 | -50.0 |" in md
    assert "| 6/6/0/0 |" in md  # both pass / base-only / cand-only / both fail
    assert "| A | Qwen/Qwen3.8-27B | fp8 | OasisKV INT8 | 16 | 65536 | 299.2 [290.0, 305.0] | 19.20 |" in md
    assert "| A | Qwen/Qwen3.8-27B | fp8 | OasisKV INT8 | 6 | 5/6 (83.3%) | 1/2 | 0/6 |" in md


def test_matrix_aggregate_empty_dir(tmp_path, capsys):
    assert pm.main(["--aggregate", str(tmp_path)]) == 0
    assert "No recognised result files found." in capsys.readouterr().out


def test_ttft_estimates_use_measured_anchors():
    assert pm.ttft_estimate_s("Qwen/Qwen3.8-27B", 65_536) == 18.7
    assert pm.ttft_estimate_s("Qwen/Qwen3.6-35B-A3B", 131_072) == 10.5
    assert pm.ttft_estimate_s("Qwen/Qwen3.8-27B", 262_144) == pytest.approx(47.3 * 4)
