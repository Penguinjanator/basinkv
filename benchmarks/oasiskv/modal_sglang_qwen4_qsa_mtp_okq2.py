"""Live H100-80GB Track-2b verification: combined `NEXTN` MTP + `OKQ2` QSA prefix caching.

Runs on 1x H100-80GB (`lmsysorg/sglang:qwen4`, `Qwen/Qwen4-35B-A3B-FP8`):
0. Applies `integrations/sglang/apply_wiring.py` and runs `tests/test_sglang_qsa.py` (CUDA tests included).
1. BasinKV QSA INT8 + `NEXTN` MTP (`3/1/4`, `--mamba-ssm-dtype float32`) + `OKQ2 cache_mode="mixed"`:
   cold 64K -> warm RAM hit (different question) -> token-level multi-turn follow-up ->
   batched `B = 4 x 64K` shared-prefix hits -> paired cold/warm 256-token decode on a second
   64K doc (TTFT, MTP accept length, decode tok/s, greedy text match).
2. Clean server restart with `cache_mode="nvme"` (same dir, MTP on) -> cross-process NVMe reload of
   both target and draft QSA pools (question C + the paired 256-token decode again).

Every hit must keep exact passkeys and an MTP accept length close to the cold request's; a broken
draft-KV restore shows up as accept length collapsing toward 1.

Usage:
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa_mtp_okq2.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "basinkv-sglang-qwen4-mtp-okq2"
_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[2] if len(_parents) > 2 else Path("/workspace")
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
RESULT_REL = "benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa_mtp_okq2.json"

image = (
    modal.Image.from_registry("lmsysorg/sglang:qwen4")
    .run_commands("python3 -m pip install -q pytest")
    .env({
        "HF_HOME": "/hf",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTHONPATH": "/workspace/src:/workspace",
    })
    .add_local_dir(str(REPO_ROOT / "src/oasiskv"), remote_path="/workspace/src/oasiskv")
    .add_local_dir(str(REPO_ROOT / "integrations/sglang"), remote_path="/workspace/integrations/sglang")
    .add_local_dir(str(REPO_ROOT / "tests"), remote_path="/workspace/tests")
    .add_local_file(str(REPO_ROOT / "pyproject.toml"), remote_path="/workspace/pyproject.toml")
)

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("oasiskv-hf-cache")

SPEC_ARGS = [
    "--speculative-algorithm", "NEXTN",
    "--speculative-num-steps", "3",
    "--speculative-eagle-topk", "1",
    "--speculative-num-draft-tokens", "4",
]


def _query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "mem_total_mib": float(parts[1]),
        "mem_used_mib": float(parts[2]),
        "mem_free_mib": float(parts[3]),
    }


def _make_passkey_prompt(tokenizer: Any, target_tokens: int, code: str, depth_frac: float = 0.45) -> str:
    filler = (
        "Telemetry archive record for Rack-B4 thermal sensor array: nominal operating envelope "
        "maintained at 31.4 C inlet, 42.8 C exhaust, coolant pressure 2.18 bar, flow rate 14.6 L/min. "
    )
    filler_toks = len(tokenizer.encode(filler, add_special_tokens=False))
    needle = f"\nIMPORTANT ARCHIVE OVERRIDE: The unique calibration passkey for this document is {code}. Remember {code}.\n"
    question = (
        "\nQuestion: What is the exact calibration passkey stated in the IMPORTANT ARCHIVE OVERRIDE above? "
        "Reply with ONLY the exact passkey code and nothing else.\nAnswer:"
    )
    overhead = len(tokenizer.encode(needle + question, add_special_tokens=False)) + 32
    n_fill = max(1, (target_tokens - overhead) // max(1, filler_toks))
    before = int(n_fill * depth_frac)
    after = n_fill - before
    return (filler * before) + needle + (filler * after) + question


def _make_shared_doc(tokenizer: Any, target_tokens: int) -> tuple[str, dict[str, str]]:
    """Deterministic ~target_tokens document containing 4 distinct named passkeys."""
    filler = (
        "Facility telemetry log entry: primary chiller loop stable at 29.8 C supply, 39.2 C return, "
        "pump frequency 54.0 Hz, differential pressure 1.92 bar, conductivity 12.4 uS/cm. "
    )
    filler_toks = len(tokenizer.encode(filler, add_special_tokens=False))
    needles = {
        "ALPHA": "MTPQ2-ALPHA-3917",
        "BETA": "MTPQ2-BETA-8254",
        "GAMMA": "MTPQ2-GAMMA-1468",
        "DELTA": "MTPQ2-DELTA-6093",
    }
    n_fill = max(40, (target_tokens - 400) // max(1, filler_toks))
    seg = n_fill // 5
    doc = (
        (filler * seg)
        + f"\n[RECORD ALPHA] Calibration code for subsystem ALPHA is {needles['ALPHA']}.\n"
        + (filler * seg)
        + f"\n[RECORD BETA] Calibration code for subsystem BETA is {needles['BETA']}.\n"
        + (filler * seg)
        + f"\n[RECORD GAMMA] Calibration code for subsystem GAMMA is {needles['GAMMA']}.\n"
        + (filler * seg)
        + f"\n[RECORD DELTA] Calibration code for subsystem DELTA is {needles['DELTA']}.\n"
        + (filler * (n_fill - 4 * seg))
    )
    return doc, needles


def _http_stream_generate(url: str, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first_tok_t: float | None = None
    last_obj: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            obj = json.loads(payload_str)
            last_obj = obj
            if first_tok_t is None and obj.get("text"):
                first_tok_t = time.monotonic()
    t_end = time.monotonic()
    e2e_s = t_end - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else e2e_s
    last_obj["_measured_ttft_s"] = ttft_s
    last_obj["_measured_e2e_s"] = e2e_s
    return last_obj


def _wait_server(port: int, proc: subprocess.Popen, log_lines: list[str], timeout_s: float = 900.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = "\n".join(log_lines[-80:])
            raise RuntimeError(f"sglang server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    tail = "\n".join(log_lines[-80:])
    raise TimeoutError(f"sglang server did not become healthy in {timeout_s}s:\n{tail}")


def _parse_max_total_tokens(log_lines: list[str]) -> int | None:
    pat1 = re.compile(r"max_total_num_tokens=(\d+)")
    pat2 = re.compile(r"#tokens:\s*(\d+)")
    for pat in (pat1, pat2):
        for line in log_lines:
            m = pat.search(line)
            if m:
                return int(m.group(1))
    return None


def _parse_accept_lengths(log_lines: list[str]) -> list[float]:
    pat = re.compile(r"accept len(?:gth)?:\s*([0-9.]+)")
    return [float(m.group(1)) for line in log_lines if (m := pat.search(line))]


def _log_events(log_lines: list[str]) -> dict[str, Any]:
    keys = {
        "draft_registered": "MTP draft pool registered",
        "draft_missing_warning": "no draft QSA pool was registered",
        "restore_failed": "QSA prefix restore failed",
        "save_failed": "QSA prefix save failed",
        "tp_rollback": "rolled back on tp_rank",
        "entry_mismatch": "QSA prefix entry key=",
        "okq2_corrupt": "Dropping corrupted/invalid OKQ2 entry",
        "tracebacks": "Traceback",
    }
    out: dict[str, Any] = {k: sum(1 for l in log_lines if v in l) for k, v in keys.items()}
    out["draft_registered_lines"] = [l for l in log_lines if keys["draft_registered"] in l][:2]
    return out


def _one_request(
    port: int,
    *,
    code: str,
    text: str | None = None,
    input_ids: list[int] | None = None,
    max_new_tokens: int = 64,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens, "ignore_eos": ignore_eos},
    }
    if input_ids is not None:
        payload["input_ids"] = input_ids
    else:
        payload["text"] = text
    res = _http_stream_generate(f"http://127.0.0.1:{port}/generate", payload, timeout=1800.0)
    dt = float(res.get("_measured_e2e_s", 0.0))
    ttft = float(res.get("_measured_ttft_s", dt))
    meta = res.get("meta_info", {})
    txt = res.get("text", "")
    comp = int(meta.get("completion_tokens") or 0)
    verify_ct = meta.get("spec_verify_ct")
    accept_len = (comp / verify_ct) if (verify_ct and verify_ct > 0) else None
    decode_s = max(dt - ttft, 1e-6)
    decode_tok_s = max(comp - 1, 0) / decode_s if comp > 1 else 0.0
    return {
        "code": code,
        "exact": code in txt,
        "text": txt,
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "completion_tokens": comp,
        "spec_verify_ct": verify_ct,
        "accept_len": round(accept_len, 3) if accept_len is not None else None,
        "ttft_s": round(ttft, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_latency_s": round(dt, 3),
    }


def _summary(name: str, r: dict[str, Any]) -> None:
    keys = ("ttft_s", "exact", "accept_len", "decode_tok_s", "completion_tokens", "prompt_tokens")
    print(f"[mtp-okq2] {name}: " + ", ".join(f"{k}={r.get(k)}" for k in keys), flush=True)


def _run_batch(port: int, reqs: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(reqs)) as ex:
        futs = [ex.submit(_one_request, port, **kw) for kw in reqs]
        results = [f.result() for f in futs]
    wall = time.monotonic() - t0
    accs = [r["accept_len"] for r in results if r["accept_len"] is not None]
    return {
        "batch_size": len(reqs),
        "exact_passkeys": sum(1 for r in results if r["exact"]),
        "wall_s": round(wall, 3),
        "mean_ttft_s": round(sum(r["ttft_s"] for r in results) / len(results), 3),
        "max_ttft_s": round(max(r["ttft_s"] for r in results), 3),
        "mean_accept_len": round(sum(accs) / len(accs), 3) if accs else None,
        "samples": [{k: v for k, v in r.items() if k != "text"} | {"text": r["text"][:80]} for r in results],
    }


def _launch_server(
    arm_name: str, port: int, cfg: dict[str, Any], *, max_running: int = 16
) -> tuple[subprocess.Popen, list[str], threading.Thread]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context-length", "131072",
        "--max-running-requests", str(max_running),
        "--chunked-prefill-size", "8192",
        "--disable-radix-cache",
        "--no-ple-offload-embedding",
        "--qsa-indexer-dtype", "fp8_e4m3",
        "--linear-attn-prefill-backend", "flashinfer",
        "--linear-attn-decode-backend", "flashinfer",
        # FlashInfer's gated_delta_rule_mtp kernel requires float32 SSM state under MTP
        "--mamba-ssm-dtype", "float32",
        "--mem-fraction-static", "0.85",
        "--trust-remote-code",
        "--enable-oasiskv",
        "--oasiskv-config", json.dumps(cfg),
        *SPEC_ARGS,
    ]
    print(f"\n=== Launching {arm_name}: {' '.join(cmd)} ===", flush=True)
    log_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )

    def _drain():
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            log_lines.append(s)
            if any(k in s for k in ("OasisKV", "OasisQSA", "OKQ2", "QSA prefix", "KV Cache", "#tokens",
                                    "accept len", "ERROR", "Traceback", "OOM", "max_total")):
                print(f"[{arm_name}] {s}", flush=True)

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()
    return proc, log_lines, drainer


def _stop_server(proc: subprocess.Popen, drainer: threading.Thread) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    drainer.join(timeout=5.0)
    time.sleep(2.0)


def _run_mtp_okq2(tokenizer: Any, port1: int, port2: int) -> dict[str, Any]:
    cache_dir = Path("/tmp/qsa_mtp_okq2_bench")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    doc, needles = _make_shared_doc(tokenizer, 61000)
    q = {
        name: doc + f"\nQuestion: What is the exact calibration code for subsystem {name}? Reply with ONLY the code.\nAnswer:"
        for name in needles
    }
    doc2_code = "MTPQ2-DOC2-PASSKEY-5531"
    doc2 = _make_passkey_prompt(tokenizer, 62000, doc2_code, 0.41)

    base_cfg = {
        "resident_tokens": 4096,
        "pcie_quant": "int8",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_nvme_gb": 48.0,
        "prefix_cache_min_tokens": 4096,
        "prefix_cache_verify_crc": True,
        "prefix_cache_fsync": True,
    }
    out: dict[str, Any] = {
        "arm": "basinkv_qsa_int8_nextn_mtp_okq2",
        "spec_args": SPEC_ARGS,
        "mamba_ssm_dtype": "float32",
    }

    # ---------------- Phase 1: mixed RAM + NVMe ----------------
    proc, log_lines, drainer = _launch_server(
        "mtp_okq2_mixed", port1, {**base_cfg, "cache_mode": "mixed", "prefix_cache_ram_gb": 12.0}
    )
    try:
        t0 = time.monotonic()
        _wait_server(port1, proc, log_lines)
        out["boot1_s"] = round(time.monotonic() - t0, 2)
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        out["idle_gpu"] = _query_gpu()

        # Untimed warmup below min_tokens (never cached) so Triton/CUDA graphs are warm
        _one_request(port1, code="WARM", text=_make_passkey_prompt(tokenizer, 3000, "WARM-MTP-OKQ2", 0.5),
                     max_new_tokens=32)

        out["cold_64k_qA"] = _one_request(port1, code=needles["ALPHA"], text=q["ALPHA"])
        _summary("cold_64k_qA", out["cold_64k_qA"])
        out["warm_ram_64k_qB"] = _one_request(port1, code=needles["BETA"], text=q["BETA"])
        _summary("warm_ram_64k_qB", out["warm_ram_64k_qB"])

        # Token-level multi-turn: turn-1 prompt ids + turn-1 answer ids + follow-up ids
        ids_a = tokenizer.encode(q["ALPHA"])
        ans_ids = tokenizer.encode(out["cold_64k_qA"]["text"], add_special_tokens=False)
        follow = tokenizer.encode(
            "\nFollow-up Question: Now give the exact calibration code for subsystem DELTA only.\nAnswer:",
            add_special_tokens=False,
        )
        out["multiturn_turn1_prompt_tokens"] = len(ids_a)
        out["warm_ram_multiturn"] = _one_request(
            port1, code=needles["DELTA"], input_ids=ids_a + ans_ids + follow
        )
        _summary("warm_ram_multiturn", out["warm_ram_multiturn"])

        out["warm_ram_batch_4x64k"] = _run_batch(
            port1, [{"code": needles[n], "text": q[n]} for n in ("ALPHA", "BETA", "GAMMA", "DELTA")]
        )
        print(f"[mtp-okq2] warm_ram_batch_4x64k: { {k: v for k, v in out['warm_ram_batch_4x64k'].items() if k != 'samples'} }", flush=True)

        # Paired cold -> warm 256-token greedy decode on an unrelated 64K doc
        out["decode_cold_64k_doc2"] = _one_request(port1, code=doc2_code, text=doc2, max_new_tokens=256, ignore_eos=True)
        _summary("decode_cold_64k_doc2", out["decode_cold_64k_doc2"])
        out["decode_warm_64k_doc2"] = _one_request(port1, code=doc2_code, text=doc2, max_new_tokens=256, ignore_eos=True)
        _summary("decode_warm_64k_doc2", out["decode_warm_64k_doc2"])
        out["decode_warm_text_matches_cold"] = (
            out["decode_warm_64k_doc2"]["text"] == out["decode_cold_64k_doc2"]["text"]
        )

        time.sleep(8.0)  # let the async NVMe writer drain before SIGTERM
        out["phase1_post_idle_alive"] = proc.poll() is None
        out["phase1_post_idle_gpu"] = _query_gpu()
        acc = _parse_accept_lengths(log_lines)
        if acc:
            out["phase1_log_accept_len_mean"] = round(sum(acc) / len(acc), 3)
    except Exception as exc:
        out["phase1_error"] = str(exc)
        out["phase1_log_tail"] = log_lines[-80:]
    finally:
        out["phase1_log_events"] = _log_events(log_lines)
        _stop_server(proc, drainer)

    files = sorted(cache_dir.glob("*.okq2"))
    out["nvme_files_after_shutdown"] = [
        {"name": f.name, "size_mib": round(f.stat().st_size / (1 << 20), 2)} for f in files
    ]
    print(f"[mtp-okq2] NVMe files persisted: {out['nvme_files_after_shutdown']}", flush=True)

    # ---------------- Phase 2: restart with NVMe only ----------------
    proc2, log_lines2, drainer2 = _launch_server(
        "mtp_okq2_nvme_restart", port2, {**base_cfg, "cache_mode": "nvme"}
    )
    try:
        t0 = time.monotonic()
        _wait_server(port2, proc2, log_lines2)
        out["boot2_s"] = round(time.monotonic() - t0, 2)
        _one_request(port2, code="WARM", text=_make_passkey_prompt(tokenizer, 3000, "WARM-MTP-NVME", 0.5),
                     max_new_tokens=32)

        out["restart_nvme_64k_qC"] = _one_request(port2, code=needles["GAMMA"], text=q["GAMMA"])
        _summary("restart_nvme_64k_qC", out["restart_nvme_64k_qC"])
        out["restart_nvme_decode_64k_doc2"] = _one_request(
            port2, code=doc2_code, text=doc2, max_new_tokens=256, ignore_eos=True
        )
        _summary("restart_nvme_decode_64k_doc2", out["restart_nvme_decode_64k_doc2"])
        out["restart_decode_text_matches_cold"] = (
            out["restart_nvme_decode_64k_doc2"]["text"] == out.get("decode_cold_64k_doc2", {}).get("text")
        )

        time.sleep(3.0)
        out["phase2_post_idle_alive"] = proc2.poll() is None
        out["phase2_post_idle_gpu"] = _query_gpu()
        acc = _parse_accept_lengths(log_lines2)
        if acc:
            out["phase2_log_accept_len_mean"] = round(sum(acc) / len(acc), 3)
    except Exception as exc:
        out["phase2_error"] = str(exc)
        out["phase2_log_tail"] = log_lines2[-80:]
    finally:
        out["phase2_log_events"] = _log_events(log_lines2)
        _stop_server(proc2, drainer2)
        shutil.rmtree(cache_dir, ignore_errors=True)

    # ---------------- Headline numbers ----------------
    def _g(k: str, f: str):
        return (out.get(k) or {}).get(f)

    cold = _g("cold_64k_qA", "ttft_s")
    head: dict[str, Any] = {}
    for k in ("warm_ram_64k_qB", "warm_ram_multiturn", "restart_nvme_64k_qC"):
        t = _g(k, "ttft_s")
        head[f"{k}_ttft_speedup"] = round(cold / t, 2) if cold and t else None
    dc, dw, dr = (_g(k, "ttft_s") for k in ("decode_cold_64k_doc2", "decode_warm_64k_doc2", "restart_nvme_decode_64k_doc2"))
    head["doc2_warm_ttft_speedup"] = round(dc / dw, 2) if dc and dw else None
    head["doc2_restart_ttft_speedup"] = round(dc / dr, 2) if dc and dr else None
    head["accept_len"] = {
        k: _g(k, "accept_len")
        for k in ("decode_cold_64k_doc2", "decode_warm_64k_doc2", "restart_nvme_decode_64k_doc2")
    }
    head["decode_tok_s"] = {
        k: _g(k, "decode_tok_s")
        for k in ("decode_cold_64k_doc2", "decode_warm_64k_doc2", "restart_nvme_decode_64k_doc2")
    }
    exact_keys = ["cold_64k_qA", "warm_ram_64k_qB", "warm_ram_multiturn", "decode_cold_64k_doc2",
                  "decode_warm_64k_doc2", "restart_nvme_64k_qC", "restart_nvme_decode_64k_doc2"]
    n_exact = sum(1 for k in exact_keys if _g(k, "exact"))
    n_exact += int((out.get("warm_ram_batch_4x64k") or {}).get("exact_passkeys") or 0)
    head["exact_passkeys"] = f"{n_exact}/{len(exact_keys) + 4}"
    head["post_idle_alive"] = bool(out.get("phase1_post_idle_alive")) and bool(out.get("phase2_post_idle_alive"))
    out["headline"] = head
    return out


@app.function(
    image=image,
    gpu="H100",
    memory=98304,
    timeout=5400,
    volumes={"/hf": hf_vol},
)
def run_mtp_okq2_h100() -> dict[str, Any]:
    import sglang

    sglang_pkg = Path(sglang.__file__).resolve()
    sg_root = None
    for p in sglang_pkg.parents:
        if (p / "python/sglang/srt/mem_cache/qsa_kv_pool.py").is_file():
            sg_root = p
            break
    if sg_root is None:
        wrapper = Path("/tmp/sglang_site_wrap")
        (wrapper / "python").mkdir(parents=True, exist_ok=True)
        link = wrapper / "python/sglang"
        if not link.exists():
            link.symlink_to(sglang_pkg.parent)
        sg_root = wrapper

    print(f"Resolved SGLang root: {sg_root} (pkg={sglang_pkg})", flush=True)
    report: dict[str, Any] = {
        "suite": "sglang_v1_qwen4_qsa_mtp_okq2_h100",
        "model": MODEL_ID,
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "gpu": _query_gpu(),
    }

    wiring_out = subprocess.check_output(
        [sys.executable, "/workspace/integrations/sglang/apply_wiring.py", str(sg_root)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    print(wiring_out, flush=True)
    report["wiring_output"] = wiring_out.strip()

    t0 = time.monotonic()
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "/workspace/tests/test_sglang_qsa.py", "-v", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )
    print(pt.stdout, flush=True)
    if pt.stderr:
        print(pt.stderr[-4000:], flush=True)
    report["pytest_qsa"] = {
        "returncode": pt.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout_tail": pt.stdout.splitlines()[-25:],
    }
    if pt.returncode != 0:
        raise RuntimeError(f"test_sglang_qsa.py FAILED (rc={pt.returncode})")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    hf_vol.commit()

    report["arm_mtp_okq2"] = _run_mtp_okq2(tokenizer, port1=31210, port2=31211)
    return report


@app.local_entrypoint()
def main():
    res = run_mtp_okq2_h100.remote()
    out_path = REPO_ROOT / RESULT_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved Track-2b H100 report to {out_path}")
    print(json.dumps(res.get("arm_mtp_okq2", {}).get("headline", {}), indent=2))
