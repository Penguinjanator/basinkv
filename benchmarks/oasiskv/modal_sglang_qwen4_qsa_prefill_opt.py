"""H100 Profiling & Paired Verification for SGLang QSA Prefill & MTP Draft-Extend Optimization.

Usage:
    # Step 1: Inspect upstream SGLang QSA/MTP code & run fine-grained H100 profiler
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa_prefill_opt.py --mode profile

    # Step 2: Run full pytest + paired Stock vs BasinKV benchmark (non-MTP + MTP + B=16x64K)
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa_prefill_opt.py --mode bench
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
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "basinkv-sglang-qwen4-prefill-opt"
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
    extra_env: dict[str, str] | None = None,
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
    env = {**os.environ, "PYTHONPATH": "/workspace/src:/workspace"}
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    def _drain():
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            log_lines.append(s)
            if any(k in s for k in ("PROF_QSA", "OasisKV", "OasisQSA", "KV Cache", "#tokens", "accept length", "ERROR", "Traceback", "OOM", "max_total")):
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


def _find_sglang_root() -> str:
    import sglang

    sglang_pkg = Path(sglang.__file__).resolve()
    for p in sglang_pkg.parents:
        if (p / "python/sglang/srt/mem_cache/qsa_kv_pool.py").is_file():
            return str(p)
    site_sglang = sglang_pkg.parent
    wrapper = Path("/tmp/sglang_site_wrap")
    (wrapper / "python").mkdir(parents=True, exist_ok=True)
    link = wrapper / "python/sglang"
    if not link.exists():
        link.symlink_to(site_sglang)
    return str(wrapper)


def _apply_wiring() -> tuple[str, str]:
    sglang_root = _find_sglang_root()
    wire_out = subprocess.check_output(
        [sys.executable, "/workspace/integrations/sglang/apply_wiring.py", sglang_root],
        text=True,
    )
    print(wire_out, flush=True)
    return sglang_root, wire_out.strip()


# Lightweight runtime profiler injected ONLY during --mode profile (never touches repo source)
_PROFILE_SNIPPET = r'''
import os as _os, time as _time, collections as _col, torch as _torch

if _os.environ.get("QSA_PROFILE_LOG"):
    _PROF_LOG_PATH = _os.environ["QSA_PROFILE_LOG"]
    _PROF_STATS = _col.defaultdict(lambda: [0, 0.0, 0.0])  # [count, sum_ms, max_ms]
    _PROF_EVENTS = []

    def _prof_record(name, ms):
        st = _PROF_STATS[name]
        st[0] += 1
        st[1] += ms
        if ms > st[2]:
            st[2] = ms

    def _prof_flush(tag=""):
        try:
            with open(_PROF_LOG_PATH, "a") as _f:
                _f.write(f"=== FLUSH {tag} pid={_os.getpid()} ===\n")
                for k, (cnt, tot, mx) in sorted(_PROF_STATS.items(), key=lambda kv: -kv[1][1]):
                    _f.write(f"  {k}: count={cnt} total_ms={tot:.2f} avg_ms={tot/max(cnt,1):.3f} max_ms={mx:.2f}\n")
                if _PROF_EVENTS:
                    _f.write("  RECENT_EVENTS:\n")
                    for ev in _PROF_EVENTS[-80:]:
                        _f.write(f"    {ev}\n")
                    _PROF_EVENTS.clear()
            _PROF_STATS.clear()
        except Exception as _e:
            print(f"PROF_QSA flush err: {_e}", flush=True)

    _orig_grow = OasisQSAFullKVPool.grow_host_pages
    def _prof_grow(self, min_new_pages, chunk_pages=None):
        t0 = _time.perf_counter()
        res = _orig_grow(self, min_new_pages, chunk_pages=chunk_pages)
        dt = (_time.perf_counter() - t0) * 1000.0
        _prof_record(f"grow_host_pages(L={self.layer_num})", dt)
        _PROF_EVENTS.append(f"grow L={self.layer_num} min={min_new_pages} added={res} backed={self.backed_pages} ms={dt:.1f}")
        return res
    OasisQSAFullKVPool.grow_host_pages = _prof_grow

    _orig_store = OasisQSAFullKVPool.store_tokens_uva
    def _prof_store(self, layer_id, out_cache_loc, k, v, *, req_pool_indices=None, positions=None):
        if _torch.cuda.is_current_stream_capturing():
            return _orig_store(self, layer_id, out_cache_loc, k, v, req_pool_indices=req_pool_indices, positions=positions)
        _torch.cuda.synchronize()
        t0 = _time.perf_counter()
        res = _orig_store(self, layer_id, out_cache_loc, k, v, req_pool_indices=req_pool_indices, positions=positions)
        _torch.cuda.synchronize()
        dt = (_time.perf_counter() - t0) * 1000.0
        _prof_record(f"store_tokens_uva(L={self.layer_num},hot={req_pool_indices is not None})", dt)
        return res
    OasisQSAFullKVPool.store_tokens_uva = _prof_store

    _orig_recon = OasisQSAFullKVPool.reconstruct_prefill_layer
    def _prof_recon(self, **kw):
        if _torch.cuda.is_current_stream_capturing():
            return _orig_recon(self, **kw)
        _torch.cuda.synchronize()
        t0 = _time.perf_counter()
        res = _orig_recon(self, **kw)
        _torch.cuda.synchronize()
        dt = (_time.perf_counter() - t0) * 1000.0
        _prof_record(f"reconstruct_prefill_layer(L={self.layer_num})", dt)
        return res
    OasisQSAFullKVPool.reconstruct_prefill_layer = _prof_recon

    _orig_clock = OasisQSAFullKVPool.clock_admit_fill_and_pack
    def _prof_clock(self, **kw):
        is_cap = _torch.cuda.is_current_stream_capturing()
        if is_cap:
            return _orig_clock(self, **kw)
        _torch.cuda.synchronize()
        t0 = _time.perf_counter()
        res = _orig_clock(self, **kw)
        _torch.cuda.synchronize()
        dt = (_time.perf_counter() - t0) * 1000.0
        _prof_record(f"clock_admit_fill_and_pack(L={self.layer_num})", dt)
        return res
    OasisQSAFullKVPool.clock_admit_fill_and_pack = _prof_clock

    _orig_ext = OasisQSAAttnBackend._forward_extend_oasis
    def _prof_ext(self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kw):
        is_cap = _torch.cuda.is_current_stream_capturing()
        if is_cap:
            return _orig_ext(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, **kw)
        fm = str(getattr(forward_batch, "forward_mode", "?"))
        L = self._qsa_full_pool.layer_num
        is_spec = self._is_speculative_paged_mode(forward_batch.forward_mode)
        _torch.cuda.synchronize()
        t0 = _time.perf_counter()
        res = _orig_ext(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, **kw)
        _torch.cuda.synchronize()
        dt = (_time.perf_counter() - t0) * 1000.0
        _prof_record(f"_forward_extend_oasis(L={L},fm={fm},spec_paged={is_spec})", dt)
        if dt > 20.0:
            seq_l = list(getattr(forward_batch, "seq_lens_cpu", []))[:4]
            ext_l = list(getattr(forward_batch, "extend_seq_lens_cpu", []))[:4]
            _PROF_EVENTS.append(f"SLOW_EXT L={L} lid={layer.layer_id} fm={fm} spec={is_spec} q={tuple(q.shape)} seq={seq_l} ext={ext_l} ms={dt:.1f}")
        return res
    OasisQSAAttnBackend._forward_extend_oasis = _prof_ext

    _orig_release = OasisQSAFullKVPool.release_prefill_scratch
    def _prof_release(self):
        if _PROF_STATS:
            _prof_flush(f"on_release_prefill_scratch(L={self.layer_num})")
        return _orig_release(self)
    OasisQSAFullKVPool.release_prefill_scratch = _prof_release

    _orig_dec = OasisQSAAttnBackend.forward_decode
    def _prof_dec(self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, output_gate=None, **kw):
        if _torch.cuda.is_current_stream_capturing():
            return _orig_dec(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, output_gate=output_gate, **kw)
        if layer.layer_id == self._first_qsa_layer_id and _PROF_STATS:
            _prof_flush(f"on_decode_start(L={self._qsa_full_pool.layer_num})")
        return _orig_dec(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, output_gate=output_gate, **kw)
    OasisQSAAttnBackend.forward_decode = _prof_dec

    # Also flush whenever a verify/draft_extend runs after non-paged prefill!
    _SAW_PREFILL = [False]
    _orig_ext2 = OasisQSAAttnBackend._forward_extend_oasis
    def _prof_ext_wrap(self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kw):
        if not _torch.cuda.is_current_stream_capturing():
            is_spec = self._is_speculative_paged_mode(forward_batch.forward_mode)
            if not is_spec:
                _SAW_PREFILL[0] = True
            elif _SAW_PREFILL[0] and _PROF_STATS:
                _SAW_PREFILL[0] = False
                _prof_flush(f"on_spec_paged_start(L={self._qsa_full_pool.layer_num},fm={forward_batch.forward_mode})")
        return _orig_ext2(self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, topk_indices=topk_indices, **kw)
    OasisQSAAttnBackend._forward_extend_oasis = _prof_ext_wrap

    # Also instrument sparse_gqa_fwd_interface_triton_ck directly!
    if sparse_gqa_fwd_interface_triton_ck is not None:
        _orig_triton_ck = sparse_gqa_fwd_interface_triton_ck
        def _prof_triton_ck(*args, **kw):
            if _torch.cuda.is_current_stream_capturing():
                return _orig_triton_ck(*args, **kw)
            _torch.cuda.synchronize()
            t0 = _time.perf_counter()
            r = _orig_triton_ck(*args, **kw)
            _torch.cuda.synchronize()
            dt = (_time.perf_counter() - t0) * 1000.0
            _prof_record("sparse_gqa_fwd_interface_triton_ck", dt)
            return r
        sparse_gqa_fwd_interface_triton_ck = _prof_triton_ck

    import atexit as _atexit
    _atexit.register(lambda: _prof_flush("atexit"))
'''


@app.function(
    image=image,
    gpu="H100",
    memory=98304,
    timeout=2400,
    volumes={"/hf": hf_vol},
)
def run_profile() -> dict[str, Any]:
    sglang_root, wire_out = _apply_wiring()

    # 1. Dump relevant upstream SGLang QSA & MTP code snippets for inspection
    sg_srt = Path(sglang_root) / "python/sglang/srt"
    inspected: dict[str, str] = {}
    for rel in [
        "layers/attention/qwen_sparse_attn_backend.py",
        "layers/attention/qsa/sparse_attn.py",
        "speculative/eagle_worker.py",
    ]:
        p = sg_srt / rel
        if p.is_file():
            txt = p.read_text()
            inspected[rel] = txt
            print(f"[INSPECT] {rel}: {len(txt.splitlines())} lines", flush=True)

    # Search for draft_extend / DRAFT_EXTEND / sparse_gqa_fwd_interface_triton_ck
    qsa_be = inspected.get("layers/attention/qwen_sparse_attn_backend.py", "")
    sparse_py = inspected.get("layers/attention/qsa/sparse_attn.py", "")
    print("\n--- UPSTREAM qwen_sparse_attn_backend.py (forward_extend & paged & metadata) ---", flush=True)
    for i, line in enumerate(qsa_be.splitlines(), 1):
        if any(k in line for k in ("def forward_extend", "def _forward_", "def init_forward_metadata", "sparse_gqa_fwd", "is_speculative", "DRAFT_EXTEND", "triton_ck", "flash_attn")):
            print(f"  L{i}: {line}", flush=True)
    # Print full _forward_extend (lines 1700-1865) from upstream qwen_sparse_attn_backend.py
    be_lines = qsa_be.splitlines()
    print("\n>>> qwen_sparse_attn_backend.py _forward_extend (L1700-1865):", flush=True)
    print("\n".join(f"{j+1}: {be_lines[j]}" for j in range(1699, min(len(be_lines), 1865))), flush=True)

    # Also find eagle/speculative draft extend files
    spec_dir = sg_srt / "speculative"
    if spec_dir.is_dir():
        print("\n>>> speculative/ files:", sorted(p.name for p in spec_dir.rglob("*.py")), flush=True)
        for sp in sorted(spec_dir.rglob("*.py")):
            stxt = sp.read_text()
            if "def forward_draft_extend" in stxt or "draft_extend_for_prefill" in stxt:
                slines = stxt.splitlines()
                for idx, line in enumerate(slines):
                    if "def forward_draft_extend" in line or "def draft_extend" in line:
                        print(f"\n>>> {sp.relative_to(sg_srt)} L{idx+1}:", flush=True)
                        print("\n".join(f"{j+1}: {slines[j]}" for j in range(idx, min(len(slines), idx + 65))), flush=True)

    print("\n--- UPSTREAM sparse_attn.py (all defs & autotune/compile) ---", flush=True)
    sp_lines = sparse_py.splitlines()
    for i, line in enumerate(sp_lines, 1):
        if any(k in line for k in ("def ", "@triton", "BLOCK_", "autotune", "triton_ck")):
            print(f"  L{i}: {line}", flush=True)
    for idx, line in enumerate(sp_lines):
        if "def sparse_gqa_fwd_interface_triton_ck" in line:
            print("\n>>> sparse_gqa_fwd_interface_triton_ck:", flush=True)
            print("\n".join(f"{j+1}: {sp_lines[j]}" for j in range(max(0, idx - 2), min(len(sp_lines), idx + 85))), flush=True)
            break

    # Also print draft_extend_for_prefill / draft_extend in eagle_worker.py
    ew_lines = inspected.get("speculative/eagle_worker.py", "").splitlines()
    for idx, line in enumerate(ew_lines):
        if "def forward_draft_extend" in line or "def draft_extend" in line or "DRAFT_EXTEND" in line:
            print(f"\n>>> eagle_worker.py L{idx+1}: {line}", flush=True)
            print("\n".join(f"{j+1}: {ew_lines[j]}" for j in range(idx, min(len(ew_lines), idx + 45))), flush=True)
            if "def forward_draft_extend_after_decode" in line:
                break

    # Inject profiler snippet into the in-container wired oasiskv_qsa.py
    wired_qsa = sg_srt / "mem_cache/oasiskv_qsa.py"
    wired_qsa.write_text(wired_qsa.read_text() + "\n" + _PROFILE_SNIPPET + "\n")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    p64_a = _make_passkey_prompt(tokenizer, 64000, "PROF-64K-A-1111", 0.45)
    p64_b = _make_passkey_prompt(tokenizer, 64000, "PROF-64K-B-2222", 0.55)
    p128_a = _make_passkey_prompt(tokenizer, 128000, "PROF-128K-A-3333", 0.45)
    p128_b = _make_passkey_prompt(tokenizer, 128000, "PROF-128K-B-4444", 0.55)

    out: dict[str, Any] = {"gpu": _query_gpu()}

    # Arm A: Non-MTP BasinKV QSA INT8 (repeated 64K x2, 128K x2)
    for arm_name, port, extra_args, ssm_dt in [
        (
            "prof_non_mtp_basinkv",
            31001,
            ["--enable-oasiskv", "--oasiskv-config", '{"resident_tokens":4096,"pcie_quant":"int8"}'],
            "bfloat16",
        ),
        (
            "prof_mtp_basinkv",
            31002,
            [
                "--speculative-algorithm", "NEXTN",
                "--speculative-num-steps", "3",
                "--speculative-eagle-topk", "1",
                "--speculative-num-draft-tokens", "4",
                "--enable-oasiskv", "--oasiskv-config", '{"resident_tokens":4096,"pcie_quant":"int8"}',
            ],
            "float32",
        ),
    ]:
        prof_log = f"/tmp/{arm_name}.prof.log"
        if os.path.exists(prof_log):
            os.remove(prof_log)
        proc, log_lines, drainer = _launch_server(
            arm_name, port, extra_args, max_running=16, mamba_ssm_dtype=ssm_dt,
            extra_env={"QSA_PROFILE_LOG": prof_log},
        )
        arm_res: dict[str, Any] = {}
        try:
            _wait_server(port, proc, log_lines, timeout_s=600.0)
            # Warmup 18K
            warm = _make_passkey_prompt(tokenizer, 18000, "PROF-WARM-00", 0.5)
            r_w = _http_stream_generate(
                f"http://127.0.0.1:{port}/generate",
                {"text": warm, "sampling_params": {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True}},
            )
            arm_res["warm_18k_ttft_s"] = round(r_w["_measured_ttft_s"], 3)
            print(f"[{arm_name}] warm_18k ttft={arm_res['warm_18k_ttft_s']}s", flush=True)

            for tag, prompt in [("64k_run1", p64_a), ("64k_run2", p64_b), ("128k_run1", p128_a), ("128k_run2", p128_b)]:
                r = _http_stream_generate(
                    f"http://127.0.0.1:{port}/generate",
                    {"text": prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True}},
                )
                ttft = round(r["_measured_ttft_s"], 3)
                e2e = round(r["_measured_e2e_s"], 3)
                arm_res[tag] = {"ttft_s": ttft, "e2e_s": e2e, "prompt_tokens": r.get("meta_info", {}).get("prompt_tokens")}
                print(f"[{arm_name}] {tag}: ttft={ttft}s e2e={e2e}s", flush=True)
                # Read & print profile chunk so far
                if os.path.exists(prof_log):
                    txt = Path(prof_log).read_text()
                    print(f"--- PROFILE [{arm_name} after {tag}] ---\n{txt[-3500:]}\n--- END ---", flush=True)
                    Path(prof_log).write_text("")
        finally:
            _stop_server(proc, drainer)
        if os.path.exists(prof_log):
            tail_txt = Path(prof_log).read_text()
            if tail_txt.strip():
                print(f"--- PROFILE [{arm_name} atexit] ---\n{tail_txt[-3000:]}\n--- END ---", flush=True)
        out[arm_name] = arm_res

    return out


@app.function(
    image=image,
    gpu="H100",
    memory=98304,
    timeout=3600,
    volumes={"/hf": hf_vol},
)
def run_bench() -> dict[str, Any]:
    sglang_root, wire_out = _apply_wiring()
    out: dict[str, Any] = {
        "suite": "sglang_v1_qwen4_qsa_prefill_opt_h100",
        "model": MODEL_ID,
        "gpu": _query_gpu(),
        "wiring_output": wire_out,
    }

    # 0. Full H100 pytest suite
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
    out["pytest_qsa"] = {
        "returncode": pt.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout_tail": pt.stdout.splitlines()[-30:],
    }
    if pt.returncode != 0:
        raise RuntimeError(f"pytest failed with rc={pt.returncode}")

    # 0b. Direct H100 kernel microbenchmark in an isolated subprocess so the parent process
    # never initializes a CUDA context (preserves 100% of H100 VRAM for the SGLang servers).
    _micro_code = r'''
import json, torch
from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAConfig, OasisQSAFullKVPool
cfg = OasisQSAConfig(resident_tokens=4096, pcie_quant="int8", initial_host_pages=2048, grow_chunk_pages=512)
mpool = OasisQSAFullKVPool(
    size=131072, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=256,
    layer_num=2, device="cuda", num_rows=2, max_context_len=131072, qsa_cfg=cfg,
)
mpool.ensure_backed_pages(2049)
N_store, N_pref = 8192, 122880
k_in = torch.randn((N_store, 2, 256), dtype=torch.bfloat16, device="cuda")
v_in = torch.randn((N_store, 2, 256), dtype=torch.bfloat16, device="cuda")
locs = torch.arange(64, 64 + N_store, dtype=torch.int64, device="cuda")
rtt = torch.zeros((2, 131072), dtype=torch.int32, device="cuda")
rtt[1, :N_pref] = torch.arange(64, 64 + N_pref, dtype=torch.int32, device="cuda")
req_i = torch.tensor([1], dtype=torch.int32, device="cuda")
cu_k = torch.tensor([0, N_pref], dtype=torch.int32, device="cuda")
pref_t = torch.tensor([N_pref], dtype=torch.int32, device="cuda")
out_k = torch.empty((N_pref, 2, 256), dtype=torch.bfloat16, device="cuda")
out_v = torch.empty((N_pref, 2, 256), dtype=torch.bfloat16, device="cuda")
for _ in range(3):
    mpool.store_tokens_uva(0, locs, k_in, v_in)
    mpool._cuda_lib.reconstruct_prefill_dense_uva(
        host_page_ptrs=mpool.host_page_ptrs, layer_idx=0, req_to_token=rtt,
        req_indices=req_i, cu_seqlens_k=cu_k, prefix_lens=pref_t, max_prefix=N_pref,
        out_k=out_k, out_v=out_v, page_size=64, quant_tag=1,
        off_v=mpool.off_v, off_ks=mpool.off_ks, off_vs=mpool.off_vs, max_blocks=mpool._prefetch_blocks,
    )
torch.cuda.synchronize()
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
ev0.record()
for _ in range(20):
    mpool.store_tokens_uva(0, locs, k_in, v_in)
ev1.record()
torch.cuda.synchronize()
store_ms = ev0.elapsed_time(ev1) / 20.0
ev0.record()
for _ in range(10):
    mpool._cuda_lib.reconstruct_prefill_dense_uva(
        host_page_ptrs=mpool.host_page_ptrs, layer_idx=0, req_to_token=rtt,
        req_indices=req_i, cu_seqlens_k=cu_k, prefix_lens=pref_t, max_prefix=N_pref,
        out_k=out_k, out_v=out_v, page_size=64, quant_tag=1,
        off_v=mpool.off_v, off_ks=mpool.off_ks, off_vs=mpool.off_vs, max_blocks=mpool._prefetch_blocks,
    )
ev1.record()
torch.cuda.synchronize()
dense_ms = ev0.elapsed_time(ev1) / 10.0
print(json.dumps({
    "store_8192_ms": round(store_ms, 3),
    "store_pcie_gbps": round((N_store * 1040.0) / (store_ms * 1e6), 2),
    "reconstruct_dense_120k_ms": round(dense_ms, 3),
    "reconstruct_dense_pcie_gbps": round((N_pref * 1040.0) / (dense_ms * 1e6), 2),
    "prefetch_blocks": mpool._prefetch_blocks,
}))
'''
    try:
        mb_out = subprocess.check_output(
            [sys.executable, "-c", _micro_code],
            text=True,
            env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
        ).strip().splitlines()[-1]
        out["kernel_microbench"] = json.loads(mb_out)
        print(f"[MICROBENCH] {out['kernel_microbench']}", flush=True)
    except Exception as exc:
        print(f"[MICROBENCH] skipped due to error: {exc}", flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    short_prompt = "Explain how speculative decoding with a draft model preserves exact target distribution in 3 sentences."
    # Match phase2.json exact token counts (~60.8K for 64K, ~121.6K for 128K so Stock MTP fits too)
    p64_cold = (_make_passkey_prompt(tokenizer, 62000, "OPT-64K-RUN1-7391", 0.45), "OPT-64K-RUN1-7391")
    p64_warm = (_make_passkey_prompt(tokenizer, 62000, "OPT-64K-RUN2-8425", 0.50), "OPT-64K-RUN2-8425")
    p128_cold = (_make_passkey_prompt(tokenizer, 124000, "OPT-128K-RUN1-5824", 0.45), "OPT-128K-RUN1-5824")
    p128_warm = (_make_passkey_prompt(tokenizer, 124000, "OPT-128K-RUN2-6193", 0.50), "OPT-128K-RUN2-6193")
    batch_16x64 = [
        (_make_passkey_prompt(tokenizer, 62000, f"MTP16-REQ{i:02d}-{1000 + i * 73}", 0.2 + 0.04 * (i % 15)), f"MTP16-REQ{i:02d}-{1000 + i * 73}")
        for i in range(16)
    ]

    def _run_arm(
        *,
        arm_name: str,
        port: int,
        extra_args: list[str],
        mamba_ssm_dtype: str,
        run_b16: bool,
        decode_tokens_single: int,
    ) -> dict[str, Any]:
        proc, log_lines, drainer = _launch_server(
            arm_name, port, extra_args, max_running=16, mamba_ssm_dtype=mamba_ssm_dtype,
        )
        res: dict[str, Any] = {"arm": arm_name, "extra_args": extra_args}
        try:
            tb = time.monotonic()
            _wait_server(port, proc, log_lines, timeout_s=600.0)
            res["boot_s"] = round(time.monotonic() - tb, 2)
            res["idle_gpu"] = _query_gpu()
            res["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)

            # Warmup 18K
            warm = _make_passkey_prompt(tokenizer, 18000, "WARMUP-OPT-01", 0.5)
            _ = _http_stream_generate(
                f"http://127.0.0.1:{port}/generate",
                {"text": warm, "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "ignore_eos": True}},
            )

            # Short parity
            sr = _http_stream_generate(
                f"http://127.0.0.1:{port}/generate",
                {"text": short_prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": 64}},
            )
            res["short_greedy"] = {
                "text": sr.get("text", ""),
                "ttft_s": round(float(sr.get("_measured_ttft_s", 0.0)), 4),
                "e2e_s": round(float(sr.get("_measured_e2e_s", 0.0)), 4),
            }

            res["single_64k_run1"] = _run_concurrent_batch(port, [p64_cold], max_new_tokens=decode_tokens_single, ignore_eos=True)
            res["single_64k_run2"] = _run_concurrent_batch(port, [p64_warm], max_new_tokens=decode_tokens_single, ignore_eos=True)
            res["single_128k_run1"] = _run_concurrent_batch(port, [p128_cold], max_new_tokens=decode_tokens_single, ignore_eos=True)
            res["single_128k_run2"] = _run_concurrent_batch(port, [p128_warm], max_new_tokens=decode_tokens_single, ignore_eos=True)
            print(
                f"[{arm_name}] 64K(r1/r2)={res['single_64k_run1']['mean_ttft_s']}/{res['single_64k_run2']['mean_ttft_s']}s "
                f"128K(r1/r2)={res['single_128k_run1']['mean_ttft_s']}/{res['single_128k_run2']['mean_ttft_s']}s",
                flush=True,
            )

            if run_b16:
                res["batch_16x64k"] = _run_concurrent_batch(port, batch_16x64, max_new_tokens=512, ignore_eos=True)
                print(
                    f"[{arm_name}] batch_16x64k: wall={res['batch_16x64k']['wall_s']}s "
                    f"max_ttft={res['batch_16x64k']['max_ttft_s']}s "
                    f"exact={res['batch_16x64k']['exact_passkeys']}/16 "
                    f"acc={res['batch_16x64k']['mean_accept_len']} "
                    f"peak_vram={res['batch_16x64k']['peak_vram_mib']} MiB",
                    flush=True,
                )

            time.sleep(3.0)
            res["post_idle_alive"] = proc.poll() is None
            res["post_idle_gpu"] = _query_gpu()
        finally:
            _stop_server(proc, drainer)
        return res

    mtp_flags = [
        "--speculative-algorithm", "NEXTN",
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
    ]
    basin_flags = [
        "--enable-oasiskv",
        "--oasiskv-config", '{"resident_tokens":4096,"pcie_quant":"int8"}',
    ]

    # 1. Non-MTP: BasinKV QSA INT8 vs Stock
    out["non_mtp_basinkv"] = _run_arm(
        arm_name="non_mtp_basinkv",
        port=32001,
        extra_args=basin_flags,
        mamba_ssm_dtype="bfloat16",
        run_b16=False,
        decode_tokens_single=128,
    )
    out["non_mtp_stock"] = _run_arm(
        arm_name="non_mtp_stock",
        port=32002,
        extra_args=[],
        mamba_ssm_dtype="bfloat16",
        run_b16=False,
        decode_tokens_single=128,
    )

    # 2. MTP NEXTN 3/1/4: BasinKV QSA INT8 vs Stock (incl. B=16x64K)
    out["mtp_basinkv"] = _run_arm(
        arm_name="mtp_basinkv",
        port=32003,
        extra_args=[*mtp_flags, *basin_flags],
        mamba_ssm_dtype="float32",
        run_b16=True,
        decode_tokens_single=256,
    )
    out["mtp_stock"] = _run_arm(
        arm_name="mtp_stock",
        port=32004,
        extra_args=mtp_flags,
        mamba_ssm_dtype="float32",
        run_b16=True,
        decode_tokens_single=256,
    )

    return out


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    timeout=600,
)
def run_pytest() -> dict[str, Any]:
    sglang_root, wire_out = _apply_wiring()
    t0 = time.monotonic()
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "/workspace/tests/test_sglang_qsa.py", "-v", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )
    print(pt.stdout, flush=True)
    if pt.stderr:
        print(pt.stderr, flush=True)
    if pt.returncode != 0:
        raise RuntimeError(f"H100 pytest failed with rc={pt.returncode}")
    return {
        "gpu": _query_gpu(),
        "wiring_output": wire_out,
        "returncode": pt.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout_tail": pt.stdout.splitlines()[-35:],
    }


@app.local_entrypoint()
def main(mode: str = "profile") -> None:
    if mode == "profile":
        res = run_profile.remote()
        print("\n=== PROFILE SUMMARY ===", flush=True)
        print(json.dumps(res, indent=2), flush=True)
    elif mode == "pytest":
        res = run_pytest.remote()
        print("\n=== H100 PYTEST SUMMARY ===", flush=True)
        print(json.dumps(res, indent=2), flush=True)
    elif mode == "bench":
        res = run_bench.remote()
        out_path = REPO_ROOT / "benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa_prefill_opt.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved benchmark results to {out_path}", flush=True)
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'profile', 'pytest', or 'bench'")
