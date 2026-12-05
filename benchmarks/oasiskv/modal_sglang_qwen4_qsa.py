"""Live H100-80GB verification for Native QSA-Guided BasinKV in SGLang v1.0.0 on Qwen4-35B-A3B-FP8.

Runs on official `lmsysorg/sglang:v1.0.0` (1x H100-80GB):
1. Applies `integrations/sglang/apply_wiring.py` onto SGLang v1.0.0 and runs the full
   CUDA unit/parity/CUDAGraph/req_owner suite (`tests/test_sglang_qsa.py`).
2. Boots live `sglang.launch_server` on `Qwen/Qwen4-35B-A3B-FP8` for both Stock SGLang v1.0.0
   and BasinKV QSA INT8 (`--enable-oasiskv --disable-radix-cache --oasiskv-config '{"resident_tokens":4096,"pcie_quant":"int8"}'`),
   measuring:
   - Startup `max_total_num_tokens` & idle/peak GPU VRAM
   - Short greedy parity (Stock vs BasinKV INT8)
   - Single-user 64K & 128K passkey recall + throughput
   - Multi-user concurrent batch (`B=16 x 64K` = 1.024M tok, plus `B=12 x 128K` = 1.54M tok where stock hits KV capacity wall)
   - Post-batch idle leak check (verifies server cleanly frees all slots)

Usage:
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "basinkv-sglang-v1-qwen4-qsa"
_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[2] if len(_parents) > 2 else Path("/workspace")
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"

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


def _http_stream_generate(url: str, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    """Stream SSE from SGLang /generate to capture exact TTFT, decode tok/s, and final text."""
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


def _wait_server(port: int, proc: subprocess.Popen, log_lines: list[str], timeout_s: float = 600.0) -> None:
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
    pat = re.compile(r"#tokens:\s*(\d+)")
    for line in log_lines:
        m = pat.search(line)
        if m:
            return int(m.group(1))
    return None


def _run_concurrent_batch(
    port: int,
    prompts: list[tuple[str, str]],
    max_new_tokens: int = 128,
    ignore_eos: bool = True,
) -> dict[str, Any]:
    """Send all `(prompt, expected_code)` concurrently and measure wall time, agg tok/s, and recall."""
    peak_mem = {"mib": 0.0}
    stop_ev = threading.Event()

    def _poll_mem():
        while not stop_ev.is_set():
            try:
                g = _query_gpu()
                if g["mem_used_mib"] > peak_mem["mib"]:
                    peak_mem["mib"] = g["mem_used_mib"]
            except Exception:
                pass
            time.sleep(0.5)

    poller = threading.Thread(target=_poll_mem, daemon=True)
    poller.start()

    def _one(idx: int, prompt: str, code: str) -> dict[str, Any]:
        res = _http_stream_generate(
            f"http://127.0.0.1:{port}/generate",
            {
                "text": prompt,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": ignore_eos,
                },
            },
            timeout=1800.0,
        )
        dt = float(res.get("_measured_e2e_s", 0.0))
        ttft = float(res.get("_measured_ttft_s", dt))
        meta = res.get("meta_info", {})
        txt = res.get("text", "")
        comp = int(meta.get("completion_tokens") or 0)
        decode_s = max(dt - ttft, 1e-6)
        decode_tok_s = max(comp - 1, 0) / decode_s if comp > 1 else 0.0
        return {
            "idx": idx,
            "code": code,
            "exact": code in txt,
            "text": txt[:120],
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": comp,
            "ttft_s": round(ttft, 3),
            "decode_s": round(decode_s, 3),
            "decode_tok_s": round(decode_tok_s, 2),
            "e2e_latency_s": round(dt, 3),
            "meta_e2e_s": meta.get("e2e_latency"),
        }

    t_start = time.monotonic()
    results = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(_one, i, p, c) for i, (p, c) in enumerate(prompts)]
        for f in futs:
            try:
                results.append(f.result())
            except Exception as exc:
                errors.append(str(exc))
    wall_s = time.monotonic() - t_start
    stop_ev.set()
    poller.join(timeout=2.0)

    results.sort(key=lambda x: x["idx"])
    total_prompt = sum((r["prompt_tokens"] or 0) for r in results)
    total_comp = sum((r["completion_tokens"] or 0) for r in results)
    n_exact = sum(1 for r in results if r["exact"])
    ttfts = [r["ttft_s"] for r in results]
    dec_rates = [r["decode_tok_s"] for r in results]
    return {
        "batch_size": len(prompts),
        "completed": len(results),
        "errors": errors,
        "exact_passkeys": n_exact,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "wall_s": round(wall_s, 3),
        "mean_ttft_s": round(sum(ttfts) / max(len(ttfts), 1), 3),
        "max_ttft_s": round(max(ttfts, default=0.0), 3),
        "mean_req_decode_tok_s": round(sum(dec_rates) / max(len(dec_rates), 1), 2),
        "agg_gen_tok_s": round(total_comp / max(wall_s, 1e-6), 2),
        "peak_vram_mib": peak_mem["mib"],
        "samples": results[:4],
    }


def _run_server_arm(
    *,
    arm_name: str,
    port: int,
    extra_args: list[str],
    tokenizer: Any,
    short_prompt: str,
    p64: tuple[str, str],
    p128: tuple[str, str],
    batch_16x64: list[tuple[str, str]],
    batch_12x128: list[tuple[str, str]],
) -> dict[str, Any]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context-length", "131072",
        "--max-running-requests", "16",
        "--chunked-prefill-size", "8192",
        "--disable-radix-cache",
        "--no-ple-offload-embedding",
        "--qsa-indexer-dtype", "fp8_e4m3",
        "--linear-attn-prefill-backend", "flashinfer",
        "--linear-attn-decode-backend", "flashinfer",
        "--mamba-ssm-dtype", "bfloat16",
        "--mem-fraction-static", "0.85",
        "--trust-remote-code",
        *extra_args,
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
            if any(k in s for k in ("OasisKV", "OasisQSA", "KV Cache", "#tokens", "ERROR", "Traceback", "OOM", "max_total")):
                print(f"[{arm_name}] {s}", flush=True)

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()

    out: dict[str, Any] = {"arm": arm_name, "cmd_extra": extra_args}
    try:
        t0 = time.monotonic()
        _wait_server(port, proc, log_lines, timeout_s=600.0)
        out["boot_s"] = round(time.monotonic() - t0, 2)
        out["idle_gpu"] = _query_gpu()
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/get_server_info", timeout=5.0) as r:
                sinfo = json.loads(r.read().decode("utf-8"))
                out["server_info_summary"] = {
                    k: sinfo.get(k)
                    for k in ("max_total_num_tokens", "context_length", "page_size", "attention_backend", "kv_cache_dtype")
                    if k in sinfo
                }
                if out["max_total_num_tokens"] is None and isinstance(sinfo.get("max_total_num_tokens"), int):
                    out["max_total_num_tokens"] = sinfo["max_total_num_tokens"]
        except Exception:
            pass
        print(f"[{arm_name}] Ready in {out['boot_s']}s, max_total_num_tokens={out['max_total_num_tokens']}, idle_gpu={out['idle_gpu']}", flush=True)

        # 0. Untimed warmup (18K chunked prefill + 16 decode tokens) to eliminate cold Triton JIT skew
        warm_prompt = _make_passkey_prompt(tokenizer, 18000, "WARMUP-0001", 0.5)
        _ = _http_stream_generate(
            f"http://127.0.0.1:{port}/generate",
            {"text": warm_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True}},
        )

        # 1. Short greedy parity probe
        short_res = _http_stream_generate(
            f"http://127.0.0.1:{port}/generate",
            {"text": short_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 64}},
        )
        out["short_greedy"] = {
            "text": short_res.get("text", ""),
            "ttft_s": round(float(short_res.get("_measured_ttft_s", 0.0)), 4),
            "e2e_s": round(float(short_res.get("_measured_e2e_s", 0.0)), 4),
            "meta": short_res.get("meta_info", {}),
        }

        # 2. Single-user 64K passkey (warm)
        out["single_64k"] = _run_concurrent_batch(port, [p64], max_new_tokens=128, ignore_eos=True)
        print(f"[{arm_name}] single_64k: {out['single_64k']}", flush=True)

        # 3. Single-user 128K passkey (warm chunked prefill + decode)
        out["single_128k"] = _run_concurrent_batch(port, [p128], max_new_tokens=128, ignore_eos=True)
        print(f"[{arm_name}] single_128k: {out['single_128k']}", flush=True)

        # 4. Concurrent B=16 x 64K (~972K active prompt tokens, 512 decode tokens/req = 8,192 gen tokens!)
        out["batch_16x64k"] = _run_concurrent_batch(port, batch_16x64, max_new_tokens=512, ignore_eos=True)
        print(f"[{arm_name}] batch_16x64k: { {k: v for k, v in out['batch_16x64k'].items() if k != 'samples'} }", flush=True)

        # 5. Concurrent B=12 x 128K (~1.46M active prompt tokens, 512 decode tokens/req = 6,144 gen tokens!)
        out["batch_12x128k"] = _run_concurrent_batch(port, batch_12x128, max_new_tokens=512, ignore_eos=True)
        print(f"[{arm_name}] batch_12x128k: { {k: v for k, v in out['batch_12x128k'].items() if k != 'samples'} }", flush=True)

        # Wait briefly for idle invariant check to run cleanly
        time.sleep(2.0)
        out["post_idle_alive"] = proc.poll() is None
        out["post_idle_gpu"] = _query_gpu()
    except Exception as exc:
        out["error"] = str(exc)
        out["log_tail"] = log_lines[-60:]
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        drainer.join(timeout=5.0)
    return out


@app.function(
    image=image,
    gpu="H100",
    memory=98304,
    timeout=3600,
    volumes={"/hf": hf_vol},
)
def run_h100_verification() -> dict[str, Any]:
    import sglang

    sglang_pkg = Path(sglang.__file__).resolve()
    # Find repo root containing python/sglang/srt OR install directly into site-packages
    sg_root = None
    for p in sglang_pkg.parents:
        if (p / "python/sglang/srt/mem_cache/qsa_kv_pool.py").is_file():
            sg_root = p
            break
    if sg_root is None:
        # Symlink wrapper so apply_wiring.py (which expects <root>/python/sglang/srt) patches site-packages cleanly
        site_sglang = sglang_pkg.parent
        wrapper = Path("/tmp/sglang_site_wrap")
        (wrapper / "python").mkdir(parents=True, exist_ok=True)
        link = wrapper / "python/sglang"
        if not link.exists():
            link.symlink_to(site_sglang)
        sg_root = wrapper

    print(f"Resolved SGLang root: {sg_root} (pkg={sglang_pkg})", flush=True)
    report: dict[str, Any] = {
        "suite": "sglang_v1_qwen4_qsa_h100",
        "model": MODEL_ID,
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "gpu": _query_gpu(),
    }

    # 1. Apply BasinKV wiring to installed SGLang v1.0.0
    wiring_out = subprocess.check_output(
        [sys.executable, "/workspace/integrations/sglang/apply_wiring.py", str(sg_root)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    print(wiring_out, flush=True)
    report["wiring_output"] = wiring_out.strip()

    # 2. Run full CUDA unit, parity, CUDAGraph & req_owner concurrency suite on H100!
    t0 = time.monotonic()
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "/workspace/tests/test_sglang_qsa.py", "-v"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )
    print(pt.stdout, flush=True)
    if pt.stderr:
        print(pt.stderr, flush=True)
    report["pytest_qsa"] = {
        "returncode": pt.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout_tail": pt.stdout.splitlines()[-20:],
    }
    if pt.returncode != 0:
        raise RuntimeError(f"test_sglang_qsa.py FAILED (rc={pt.returncode})")

    # 3. Load tokenizer & pre-build deterministic prompts shared identically across both arms
    from transformers import AutoTokenizer

    print(f"Loading tokenizer for {MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    hf_vol.commit()

    short_prompt = (
        "Explain in three concise sentences how a CLOCK page-replacement algorithm approximates LRU "
        "using a single reference bit per slot.\nAnswer:"
    )
    p64 = (_make_passkey_prompt(tokenizer, 62000, "BASIN-64K-ALPHA-7391", 0.42), "BASIN-64K-ALPHA-7391")
    p128 = (_make_passkey_prompt(tokenizer, 124000, "BASIN-128K-OMEGA-5824", 0.37), "BASIN-128K-OMEGA-5824")
    batch_16x64 = [
        (_make_passkey_prompt(tokenizer, 62000, f"B16-64K-REQ{i:02d}-{1000 + i * 73}", 0.2 + 0.04 * i), f"B16-64K-REQ{i:02d}-{1000 + i * 73}")
        for i in range(16)
    ]
    batch_12x128 = [
        (_make_passkey_prompt(tokenizer, 124000, f"B12-128K-REQ{i:02d}-{2000 + i * 89}", 0.2 + 0.05 * i), f"B12-128K-REQ{i:02d}-{2000 + i * 89}")
        for i in range(12)
    ]

    # 4. Run BasinKV QSA INT8 arm FIRST (to fail fast if anything in live SGLang v1.0.0 QSA trips)
    report["basinkv_qsa_int8"] = _run_server_arm(
        arm_name="basinkv_qsa_int8",
        port=30101,
        extra_args=[
            "--enable-oasiskv",
            "--oasiskv-config",
            '{"resident_tokens":4096,"pcie_quant":"int8"}',
        ],
        tokenizer=tokenizer,
        short_prompt=short_prompt,
        p64=p64,
        p128=p128,
        batch_16x64=batch_16x64,
        batch_12x128=batch_12x128,
    )

    # 5. Run Stock SGLang v1.0.0 arm on the exact same prompts & flags (without --enable-oasiskv)
    report["stock_sglang_v1"] = _run_server_arm(
        arm_name="stock_sglang_v1",
        port=30102,
        extra_args=[],
        tokenizer=tokenizer,
        short_prompt=short_prompt,
        p64=p64,
        p128=p128,
        batch_16x64=batch_16x64,
        batch_12x128=batch_12x128,
    )

    # Short greedy parity summary
    s_txt = report["stock_sglang_v1"].get("short_greedy", {}).get("text", "")
    b_txt = report["basinkv_qsa_int8"].get("short_greedy", {}).get("text", "")
    report["short_greedy_exact_match"] = bool(s_txt) and (s_txt == b_txt)
    hf_vol.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    res = run_h100_verification.remote()
    out_path = REPO_ROOT / "benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved H100 verification report to {out_path}")
    print(json.dumps({
        "pytest_qsa": res.get("pytest_qsa", {}).get("returncode"),
        "short_greedy_exact_match": res.get("short_greedy_exact_match"),
        "basinkv_max_tokens": res.get("basinkv_qsa_int8", {}).get("max_total_num_tokens"),
        "stock_max_tokens": res.get("stock_sglang_v1", {}).get("max_total_num_tokens"),
        "basinkv_16x64k": {k: v for k, v in res.get("basinkv_qsa_int8", {}).get("batch_16x64k", {}).items() if k != "samples"},
        "stock_16x64k": {k: v for k, v in res.get("stock_sglang_v1", {}).get("batch_16x64k", {}).items() if k != "samples"},
        "basinkv_12x128k": {k: v for k, v in res.get("basinkv_qsa_int8", {}).get("batch_12x128k", {}).items() if k != "samples"},
        "stock_12x128k": {k: v for k, v in res.get("stock_sglang_v1", {}).get("batch_12x128k", {}).items() if k != "samples"},
    }, indent=2))
