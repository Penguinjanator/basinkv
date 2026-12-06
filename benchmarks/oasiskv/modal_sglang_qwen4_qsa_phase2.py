"""Live H100-80GB Phase-2 verification for Native QSA BasinKV in SGLang (Qwen4-35B-A3B-FP8).

Covers all three Phase-2 milestones on 1x H100-80GB (`lmsysorg/sglang:qwen4`):
0. Full H100 CUDA / CUDAGraph / MTP lockstep / OKQ2 pytest suite (`tests/test_sglang_qsa.py`, 13/13).
1. Arm 1 (MTP NEXTN 3/1/4): Paired Stock vs BasinKV QSA INT8 with
   `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`
   across short parity, single 64K & 128K, and concurrent `B = 16 x 64K` (512 gen tok/req).
2. Arm 2 (Tiered RAM / NVMe Prefix Cache `OKQ2`):
   - Cold 64K multi-needle doc + Question A -> Warm RAM hit on same doc + Question B
   - Multi-turn follow-up hit -> Batched `B = 4 x 64K` shared-prefix hits (tests scratch sub-batching)
   - Clean server restart (`cache_mode="nvme"` on same dir) -> cross-process NVMe reload + Question C
3. Arm 3 (High Concurrency `--max-running-requests 32`):
   - Single-wave `B = 32 x 64K` (~1.94M active prompt tokens, 256 gen tok/req) on 1x H100-80GB!

Usage:
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa_phase2.py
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

APP_NAME = "basinkv-sglang-qwen4-qsa-phase2"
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


def _make_shared_doc(tokenizer: Any, target_tokens: int) -> tuple[str, dict[str, str]]:
    """Build a deterministic ~target_tokens document containing 4 distinct named passkeys."""
    filler = (
        "Facility telemetry log entry: primary chiller loop stable at 29.8 C supply, 39.2 C return, "
        "pump frequency 54.0 Hz, differential pressure 1.92 bar, conductivity 12.4 uS/cm. "
    )
    filler_toks = len(tokenizer.encode(filler, add_special_tokens=False))
    needles = {
        "ALPHA": "OKQ2-ALPHA-9184",
        "BETA": "OKQ2-BETA-4729",
        "GAMMA": "OKQ2-GAMMA-6351",
        "DELTA": "OKQ2-DELTA-2847",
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
    pat1 = re.compile(r"max_total_num_tokens=(\d+)")
    pat2 = re.compile(r"#tokens:\s*(\d+)")
    for line in log_lines:
        m = pat1.search(line)
        if m:
            return int(m.group(1))
    for line in log_lines:
        m = pat2.search(line)
        if m:
            return int(m.group(1))
    return None


def _parse_accept_lengths(log_lines: list[str]) -> list[float]:
    pat = re.compile(r"accept length:\s*([0-9.]+)")
    vals: list[float] = []
    for line in log_lines:
        m = pat.search(line)
        if m:
            vals.append(float(m.group(1)))
    return vals


def _run_concurrent_batch(
    port: int,
    prompts: list[tuple[str, str]],
    max_new_tokens: int = 256,
    ignore_eos: bool = True,
) -> dict[str, Any]:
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
        verify_ct = meta.get("spec_verify_ct")
        accept_len = (comp / verify_ct) if (verify_ct and verify_ct > 0) else None
        decode_s = max(dt - ttft, 1e-6)
        decode_tok_s = max(comp - 1, 0) / decode_s if comp > 1 else 0.0
        return {
            "idx": idx,
            "code": code,
            "exact": code in txt,
            "text": txt[:120],
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": comp,
            "spec_verify_ct": verify_ct,
            "accept_len": round(accept_len, 3) if accept_len is not None else None,
            "ttft_s": round(ttft, 3),
            "decode_s": round(decode_s, 3),
            "decode_tok_s": round(decode_tok_s, 2),
            "e2e_latency_s": round(dt, 3),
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
    acc_lens = [r["accept_len"] for r in results if r["accept_len"] is not None]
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
        "pure_concurrent_decode_tok_s": round(sum(dec_rates), 2),
        "post_prefill_decode_tok_s": round(
            total_comp / max(wall_s - max(ttfts, default=0.0), 1e-6), 2
        ),
        "agg_gen_tok_s": round(total_comp / max(wall_s, 1e-6), 2),
        "mean_accept_len": round(sum(acc_lens) / len(acc_lens), 3) if acc_lens else None,
        "peak_vram_mib": peak_mem["mib"],
        "samples": results[:4],
    }


def _launch_server(
    arm_name: str,
    port: int,
    extra_args: list[str],
    *,
    max_running: int = 16,
    mamba_ssm_dtype: str = "bfloat16",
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
        "--mamba-ssm-dtype", mamba_ssm_dtype,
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
            if any(k in s for k in ("OasisKV", "OasisQSA", "OKQ2", "KV Cache", "#tokens", "accept length", "ERROR", "Traceback", "OOM", "max_total")):
                print(f"[{arm_name}] {s}", flush=True)

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()
    return proc, log_lines, drainer


def _stop_server(proc: subprocess.Popen, drainer: threading.Thread) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    drainer.join(timeout=5.0)
    time.sleep(2.0)


def _run_mtp_arm(
    *,
    arm_name: str,
    port: int,
    extra_args: list[str],
    tokenizer: Any,
    short_prompt: str,
    p64: tuple[str, str],
    p128: tuple[str, str],
    batch_16x64: list[tuple[str, str]],
) -> dict[str, Any]:
    spec_args = [
        "--speculative-algorithm", "NEXTN",
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
        *extra_args,
    ]
    # FlashInfer's gated_delta_rule_mtp kernel requires float32 SSM state on both Stock & BasinKV
    proc, log_lines, drainer = _launch_server(
        arm_name, port, spec_args, max_running=16, mamba_ssm_dtype="float32"
    )
    out: dict[str, Any] = {"arm": arm_name, "extra_args": spec_args}
    try:
        t0 = time.monotonic()
        _wait_server(port, proc, log_lines, timeout_s=600.0)
        out["boot_s"] = round(time.monotonic() - t0, 2)
        out["idle_gpu"] = _query_gpu()
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        print(f"[{arm_name}] Ready in {out['boot_s']}s, max_total_num_tokens={out['max_total_num_tokens']}, idle_gpu={out['idle_gpu']}", flush=True)

        # Warmup
        warm_prompt = _make_passkey_prompt(tokenizer, 18000, "WARMUP-MTP-01", 0.5)
        _ = _http_stream_generate(
            f"http://127.0.0.1:{port}/generate",
            {"text": warm_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True}},
        )

        # Short greedy parity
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

        out["single_64k"] = _run_concurrent_batch(port, [p64], max_new_tokens=256, ignore_eos=True)
        print(f"[{arm_name}] single_64k: { {k: v for k, v in out['single_64k'].items() if k != 'samples'} }", flush=True)

        out["single_128k"] = _run_concurrent_batch(port, [p128], max_new_tokens=256, ignore_eos=True)
        print(f"[{arm_name}] single_128k: { {k: v for k, v in out['single_128k'].items() if k != 'samples'} }", flush=True)

        out["batch_16x64k"] = _run_concurrent_batch(port, batch_16x64, max_new_tokens=512, ignore_eos=True)
        print(f"[{arm_name}] batch_16x64k: { {k: v for k, v in out['batch_16x64k'].items() if k != 'samples'} }", flush=True)

        time.sleep(2.0)
        out["post_idle_alive"] = proc.poll() is None
        out["post_idle_gpu"] = _query_gpu()
        acc = _parse_accept_lengths(log_lines)
        if acc:
            out["log_accept_lengths_mean"] = round(sum(acc) / len(acc), 3)
            out["log_accept_lengths_tail"] = acc[-8:]
    except Exception as exc:
        out["error"] = str(exc)
        out["log_tail"] = log_lines[-80:]
    finally:
        _stop_server(proc, drainer)
    return out


def _run_prefix_cache_arm(tokenizer: Any, port1: int, port2: int) -> dict[str, Any]:
    cache_dir = Path("/tmp/qsa_okq2_bench")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    doc, needles = _make_shared_doc(tokenizer, 61000)
    q_a = doc + "\nQuestion: What is the exact calibration code for subsystem ALPHA? Reply with ONLY the code.\nAnswer:"
    q_b = doc + "\nQuestion: What is the exact calibration code for subsystem BETA? Reply with ONLY the code.\nAnswer:"
    q_c = doc + "\nQuestion: What is the exact calibration code for subsystem GAMMA? Reply with ONLY the code.\nAnswer:"
    q_d = doc + "\nQuestion: What is the exact calibration code for subsystem DELTA? Reply with ONLY the code.\nAnswer:"
    q_turn2 = q_a + f" {needles['ALPHA']}\nFollow-up Question: Now give the exact calibration code for subsystem DELTA only.\nAnswer:"

    cfg_mixed = json.dumps({
        "resident_tokens": 4096,
        "pcie_quant": "int8",
        "cache_mode": "mixed",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_ram_gb": 8.0,
        "prefix_cache_nvme_gb": 32.0,
        "prefix_cache_min_tokens": 4096,
        "prefix_cache_verify_crc": True,
        "prefix_cache_fsync": True,
    })
    proc, log_lines, drainer = _launch_server(
        "basinkv_qsa_okq2_mixed",
        port1,
        ["--enable-oasiskv", "--oasiskv-config", cfg_mixed],
        max_running=16,
    )
    out: dict[str, Any] = {"arm": "basinkv_qsa_okq2"}
    try:
        t0 = time.monotonic()
        _wait_server(port1, proc, log_lines, timeout_s=600.0)
        out["boot1_s"] = round(time.monotonic() - t0, 2)
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)

        # Warmup on unrelated short prompt (< min_tokens) so Triton JIT is warm
        _ = _http_stream_generate(
            f"http://127.0.0.1:{port1}/generate",
            {"text": _make_passkey_prompt(tokenizer, 2048, "WARM-PC", 0.5), "sampling_params": {"temperature": 0.0, "max_new_tokens": 16}},
        )

        # 1. Cold 64K prefill (saves ~57K middle chunk + 61K full prompt into RAM + async NVMe)
        out["cold_64k_qA"] = _run_concurrent_batch(port1, [(q_a, needles["ALPHA"])], max_new_tokens=64, ignore_eos=False)
        print(f"[okq2] cold_64k_qA: ttft={out['cold_64k_qA']['mean_ttft_s']}s exact={out['cold_64k_qA']['exact_passkeys']}/1", flush=True)

        # 2. Warm RAM hit: SAME 64K doc + DIFFERENT question B
        out["warm_ram_64k_qB"] = _run_concurrent_batch(port1, [(q_b, needles["BETA"])], max_new_tokens=64, ignore_eos=False)
        print(f"[okq2] warm_ram_64k_qB: ttft={out['warm_ram_64k_qB']['mean_ttft_s']}s exact={out['warm_ram_64k_qB']['exact_passkeys']}/1", flush=True)

        # 3. Multi-turn follow-up: hits full Turn-1 checkpoint (including non-4-aligned tail if any!)
        out["warm_ram_multiturn"] = _run_concurrent_batch(port1, [(q_turn2, needles["DELTA"])], max_new_tokens=64, ignore_eos=False)
        print(f"[okq2] warm_ram_multiturn: ttft={out['warm_ram_multiturn']['mean_ttft_s']}s exact={out['warm_ram_multiturn']['exact_passkeys']}/1", flush=True)

        # 4. Concurrent batched prefix hits (B = 4 x 64K = 244K total seqs in 1 extend batch!)
        batch4 = [(q_a, needles["ALPHA"]), (q_b, needles["BETA"]), (q_c, needles["GAMMA"]), (q_d, needles["DELTA"])]
        out["warm_ram_batch_4x64k"] = _run_concurrent_batch(port1, batch4, max_new_tokens=64, ignore_eos=False)
        print(f"[okq2] warm_ram_batch_4x64k: ttft={out['warm_ram_batch_4x64k']['mean_ttft_s']}s exact={out['warm_ram_batch_4x64k']['exact_passkeys']}/4", flush=True)

        # Allow async NVMe writer to flush before SIGTERM
        time.sleep(5.0)
        out["phase1_post_idle_alive"] = proc.poll() is None
    except Exception as exc:
        out["phase1_error"] = str(exc)
        out["phase1_log_tail"] = log_lines[-60:]
    finally:
        _stop_server(proc, drainer)

    okq2_files = sorted(cache_dir.glob("*.okq2"))
    out["nvme_files_after_shutdown"] = [
        {"name": f.name, "size_mib": round(f.stat().st_size / (1 << 20), 2)}
        for f in okq2_files
    ]
    print(f"[okq2] NVMe files persisted on disk: {out['nvme_files_after_shutdown']}", flush=True)

    # 5. Fresh server process with cache_mode="nvme" ONLY (zero RAM warmup) -> cross-restart NVMe reload!
    cfg_nvme = json.dumps({
        "resident_tokens": 4096,
        "pcie_quant": "int8",
        "cache_mode": "nvme",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_nvme_gb": 32.0,
        "prefix_cache_min_tokens": 4096,
        "prefix_cache_verify_crc": True,
        "prefix_cache_fsync": True,
    })
    proc2, log_lines2, drainer2 = _launch_server(
        "basinkv_qsa_okq2_nvme_restart",
        port2,
        ["--enable-oasiskv", "--oasiskv-config", cfg_nvme],
        max_running=16,
    )
    try:
        t0 = time.monotonic()
        _wait_server(port2, proc2, log_lines2, timeout_s=600.0)
        out["boot2_s"] = round(time.monotonic() - t0, 2)

        # Warm Triton kernels on unrelated short prompt
        _ = _http_stream_generate(
            f"http://127.0.0.1:{port2}/generate",
            {"text": _make_passkey_prompt(tokenizer, 2048, "WARM-NVME", 0.5), "sampling_params": {"temperature": 0.0, "max_new_tokens": 16}},
        )

        out["restart_nvme_64k_qC"] = _run_concurrent_batch(port2, [(q_c, needles["GAMMA"])], max_new_tokens=64, ignore_eos=False)
        print(f"[okq2] restart_nvme_64k_qC: ttft={out['restart_nvme_64k_qC']['mean_ttft_s']}s exact={out['restart_nvme_64k_qC']['exact_passkeys']}/1", flush=True)

        time.sleep(2.0)
        out["phase2_post_idle_alive"] = proc2.poll() is None
        out["phase2_post_idle_gpu"] = _query_gpu()
    except Exception as exc:
        out["phase2_error"] = str(exc)
        out["phase2_log_tail"] = log_lines2[-60:]
    finally:
        _stop_server(proc2, drainer2)
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
    return out


def _run_high_concurrency_arm(tokenizer: Any, port: int) -> dict[str, Any]:
    batch_32x64 = [
        (
            _make_passkey_prompt(tokenizer, 62000, f"B32-64K-REQ{i:02d}-{2000 + i * 59}", 0.15 + 0.022 * i),
            f"B32-64K-REQ{i:02d}-{2000 + i * 59}",
        )
        for i in range(32)
    ]
    cfg = json.dumps({"resident_tokens": 4096, "pcie_quant": "int8"})
    proc, log_lines, drainer = _launch_server(
        "basinkv_qsa_b32",
        port,
        ["--enable-oasiskv", "--oasiskv-config", cfg],
        max_running=32,
    )
    out: dict[str, Any] = {"arm": "basinkv_qsa_b32", "max_running_requests": 32}
    try:
        t0 = time.monotonic()
        _wait_server(port, proc, log_lines, timeout_s=600.0)
        out["boot_s"] = round(time.monotonic() - t0, 2)
        out["idle_gpu"] = _query_gpu()
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        print(f"[b32] Ready in {out['boot_s']}s, max_total_num_tokens={out['max_total_num_tokens']}, idle_gpu={out['idle_gpu']}", flush=True)

        # Untimed warmup
        _ = _http_stream_generate(
            f"http://127.0.0.1:{port}/generate",
            {"text": _make_passkey_prompt(tokenizer, 18000, "WARM-B32", 0.5), "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True}},
        )

        # Single-wave B = 32 x 64K (~1.94M active prompt tokens, 256 gen tok/req = 8,192 gen tokens)
        out["batch_32x64k"] = _run_concurrent_batch(port, batch_32x64, max_new_tokens=256, ignore_eos=True)
        print(f"[b32] batch_32x64k: { {k: v for k, v in out['batch_32x64k'].items() if k != 'samples'} }", flush=True)

        time.sleep(2.0)
        out["post_idle_alive"] = proc.poll() is None
        out["post_idle_gpu"] = _query_gpu()
    except Exception as exc:
        out["error"] = str(exc)
        out["log_tail"] = log_lines[-80:]
    finally:
        _stop_server(proc, drainer)
    return out


@app.function(
    image=image,
    gpu="H100",
    memory=98304,
    timeout=3600,
    volumes={"/hf": hf_vol},
)
def run_phase2_h100() -> dict[str, Any]:
    import sglang

    sglang_pkg = Path(sglang.__file__).resolve()
    sg_root = None
    for p in sglang_pkg.parents:
        if (p / "python/sglang/srt/mem_cache/qsa_kv_pool.py").is_file():
            sg_root = p
            break
    if sg_root is None:
        site_sglang = sglang_pkg.parent
        wrapper = Path("/tmp/sglang_site_wrap")
        (wrapper / "python").mkdir(parents=True, exist_ok=True)
        link = wrapper / "python/sglang"
        if not link.exists():
            link.symlink_to(site_sglang)
        sg_root = wrapper

    print(f"Resolved SGLang root: {sg_root} (pkg={sglang_pkg})", flush=True)
    report: dict[str, Any] = {
        "suite": "sglang_v1_qwen4_qsa_phase2_h100",
        "model": MODEL_ID,
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "gpu": _query_gpu(),
    }

    # 0. Apply wiring + run full 13-test H100 pytest suite
    wiring_out = subprocess.check_output(
        [sys.executable, "/workspace/integrations/sglang/apply_wiring.py", str(sg_root)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    print(wiring_out, flush=True)
    report["wiring_output"] = wiring_out.strip()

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

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    hf_vol.commit()

    short_prompt = (
        "Explain in three concise sentences how speculative decoding preserves exact target distribution "
        "using draft proposals and rejection sampling.\nAnswer:"
    )
    p64 = (_make_passkey_prompt(tokenizer, 62000, "MTP-64K-ALPHA-7391", 0.42), "MTP-64K-ALPHA-7391")
    p128 = (_make_passkey_prompt(tokenizer, 124000, "MTP-128K-OMEGA-5824", 0.37), "MTP-128K-OMEGA-5824")
    batch_16x64 = [
        (
            _make_passkey_prompt(tokenizer, 62000, f"MTP16-REQ{i:02d}-{1000 + i * 73}", 0.2 + 0.04 * i),
            f"MTP16-REQ{i:02d}-{1000 + i * 73}",
        )
        for i in range(16)
    ]

    # Arm 1A: BasinKV QSA INT8 + NEXTN MTP (3/1/4)
    report["arm_mtp_basinkv"] = _run_mtp_arm(
        arm_name="basinkv_qsa_int8_mtp",
        port=31100,
        extra_args=["--enable-oasiskv", "--oasiskv-config", '{"resident_tokens":4096,"pcie_quant":"int8"}'],
        tokenizer=tokenizer,
        short_prompt=short_prompt,
        p64=p64,
        p128=p128,
        batch_16x64=batch_16x64,
    )

    # Arm 1B: Stock SGLang qwen4 + NEXTN MTP (3/1/4)
    report["arm_mtp_stock"] = _run_mtp_arm(
        arm_name="stock_qwen4_mtp",
        port=31101,
        extra_args=[],
        tokenizer=tokenizer,
        short_prompt=short_prompt,
        p64=p64,
        p128=p128,
        batch_16x64=batch_16x64,
    )

    # Arm 2: Tiered RAM/NVMe Prefix Cache (OKQ2) + cross-restart reload
    report["arm_prefix_cache_okq2"] = _run_prefix_cache_arm(tokenizer, port1=31102, port2=31103)

    # Arm 3: High-concurrency B = 32 x 64K (~1.94M active tokens in 1 wave!)
    report["arm_high_concurrency_b32"] = _run_high_concurrency_arm(tokenizer, port=31104)

    return report


@app.local_entrypoint()
def main():
    res = run_phase2_h100.remote()
    out_path = REPO_ROOT / "benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa_phase2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved Phase-2 H100 report to {out_path}")
    for key in ("arm_mtp_basinkv", "arm_mtp_stock", "arm_prefix_cache_okq2", "arm_high_concurrency_b32"):
        print(f"\n--- {key} ---")
        print(json.dumps(res.get(key, {}), indent=2)[:1500])
