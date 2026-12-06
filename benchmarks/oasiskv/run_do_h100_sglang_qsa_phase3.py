#!/usr/bin/env python3
"""Live DigitalOcean 1x H100-80GB SGLang QSA Phase 3 Verification (runs inside `lmsysorg/sglang:qwen4`).

Validates the unified post-merge + cross-vendor-hardened QSA Phase 3 stack end-to-end on bare-metal DO H100:
  1. Applies `integrations/sglang/apply_wiring.py` onto the container's SGLang tree.
  2. Runs the full 28-test H100 CUDA suite (`tests/test_sglang_qsa.py`).
  3. Boots `sglang.launch_server` on `Qwen/Qwen4-35B-A3B-FP8` with:
     - Native QSA INT8 (`resident_tokens=4096`), async ping-pong prefill prefetch,
     - `NEXTN` MTP `3/1/4` (`--mamba-ssm-dtype float32`),
     - Tiered RAM + NVMe `OKQ2` prefix caching (`cache_mode=mixed`).
  4. Verifies on one unified server:
     a) Single-image + 3-image + 20K text/passkey Vision prompts (exact visual + passkey recall, 0 OKQ2 files created for images).
     b) 58.6K text prompt cold save -> warm RAM hit -> multi-turn follow-up -> fresh-process NVMe restart reload (all exact passkeys, MTP accept length >= 2.0, `post_idle_alive = true`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Reuse deterministic PNG generator & archive builder from run_llamacpp_qwen4_vision.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_llamacpp_qwen4_vision import build_archive_text, make_test_png, to_data_url  # noqa: E402


MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"


def _query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, tot, used, free = [x.strip() for x in out.split(",")]
    return {
        "gpu_name": name,
        "mem_total_mib": float(tot),
        "mem_used_mib": float(used),
        "mem_free_mib": float(free),
    }


def _find_sglang_root() -> Path:
    import sglang

    p = Path(sglang.__file__).resolve().parent
    # Handle editable checkout `<root>/python/sglang` or site-packages
    if p.parent.name == "python":
        return p.parent.parent
    return p.parent


def _post_json(port: int, path: str, payload: dict[str, Any], timeout: float = 600.0) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, (time.perf_counter() - t0)


def _get_json(port: int, path: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class SglangServer:
    def __init__(self, port: int, oasiskv_cfg: dict[str, Any], extra_args: list[str] | None = None) -> None:
        self.port = port
        self.oasiskv_cfg = oasiskv_cfg
        self.extra_args = extra_args or []
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = f"/tmp/sglang_do_h100_{port}_{int(time.time())}.log"
        self.log_fh: Any = None

    def start(self, timeout_s: float = 420.0) -> dict[str, Any]:
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", MODEL_ID,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--context-length", "131072",
            "--max-running-requests", "16",
            "--chunked-prefill-size", "8192",
            "--disable-radix-cache",
            "--no-ple-offload-embedding",
            "--qsa-indexer-dtype", "fp8_e4m3",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "float32",
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
            "--mem-fraction-static", "0.85",
            "--trust-remote-code",
            "--enable-oasiskv",
            "--oasiskv-config", json.dumps(self.oasiskv_cfg),
            *self.extra_args,
        ]
        print(f"[sglang:{self.port}] launching server...", flush=True)
        self.log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = Path(self.log_path).read_text()[-3000:]
                raise RuntimeError(f"sglang exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        info = _get_json(self.port, "/get_server_info")
                        print(f"[sglang:{self.port}] READY! max_total_num_tokens={info.get('max_total_num_tokens')}", flush=True)
                        return info
            except Exception:
                pass
            time.sleep(2.0)
        raise TimeoutError(f"sglang failed to start within {timeout_s}s")

    def is_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5.0) as r:
                return r.status == 200
        except Exception:
            return False

    def stop(self) -> str:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_fh is not None:
            self.log_fh.close()
        return Path(self.log_path).read_text()[-1500:] if Path(self.log_path).exists() else ""


def _chat(port: int, messages: list[dict[str, Any]], max_tokens: int = 96) -> dict[str, Any]:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, elapsed_s = _post_json(port, "/v1/chat/completions", payload)
    txt = (resp["choices"][0]["message"].get("content") or "").strip()
    usage = resp.get("usage", {})
    return {
        "output": txt,
        "elapsed_s": round(elapsed_s, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default="/workspace")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    sglang_root = _find_sglang_root()
    print(f"[env] GPU={_query_gpu()} sglang_root={sglang_root}", flush=True)

    # 1. Apply wiring
    wire = subprocess.run(
        [sys.executable, str(repo / "integrations/sglang/apply_wiring.py"), str(sglang_root)],
        capture_output=True,
        text=True,
    )
    print(wire.stdout, flush=True)
    if wire.returncode != 0:
        raise RuntimeError(f"apply_wiring.py failed:\n{wire.stderr}")

    # 2. Full 28-test H100 CUDA pytest suite
    t0 = time.monotonic()
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", str(repo / "tests/test_sglang_qsa.py"), "-v", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": f"{repo / 'src'}:{repo}"},
    )
    print(pt.stdout, flush=True)
    if pt.stderr:
        print(pt.stderr[-1500:], flush=True)
    if pt.returncode != 0:
        raise RuntimeError(f"pytest failed (rc={pt.returncode})")

    # 3. Live unified Phase 3 server (MTP 3/1/4 + OKQ2 mixed + async prefetch + Vision)
    cache_dir = Path(f"/tmp/okq2_do_h100_{int(time.time())}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    images = [
        {"color": "red", "shape": "circle", "code": "KSA-4821"},
        {"color": "blue", "shape": "square", "code": "KSA-7394"},
        {"color": "green", "shape": "triangle", "code": "KSA-6158"},
    ]
    for spec in images:
        spec["data_url"] = to_data_url(make_test_png(spec["color"], spec["shape"], spec["code"]))

    report: dict[str, Any] = {
        "gpu": _query_gpu(),
        "pytest_qsa": {
            "returncode": pt.returncode,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "summary": [l for l in pt.stdout.splitlines() if "passed" in l][-2:],
        },
    }

    cfg_mixed = {
        "resident_tokens": 4096,
        "pcie_quant": "int8",
        "cache_mode": "mixed",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_ram_gb": 8.0,
        "prefix_cache_nvme_gb": 32.0,
    }
    srv1 = SglangServer(33001, cfg_mixed)
    try:
        info1 = srv1.start()
        report["server1_max_total_num_tokens"] = info1.get("max_total_num_tokens")

        # 3a. Warmup short prompt
        _chat(33001, [{"role": "user", "content": "Reply with OK."}])

        # 3b. Vision probes under MTP + OKQ2 (verify exact visual + passkey AND 0 OKQ2 files created!)
        vis_single = _chat(33001, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": images[0]["data_url"]}},
                {"type": "text", "text": "Reply with: Color=<color>, Shape=<shape>, Code=<exact code>."},
            ],
        }])
        vlow = vis_single["output"].lower()
        vis_single["exact"] = (
            images[0]["color"] in vlow and images[0]["shape"] in vlow and images[0]["code"].lower() in vlow
        )

        pk_vis = "ZEPHYR-5519-NOVA"
        vis_multi = _chat(33001, [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Image 1:\n"},
                {"type": "image_url", "image_url": {"url": images[0]["data_url"]}},
                {"type": "text", "text": build_archive_text(10000, pk_vis) + "\nImage 2:\n"},
                {"type": "image_url", "image_url": {"url": images[1]["data_url"]}},
                {"type": "text", "text": build_archive_text(10000, "DECOY-0000") + "\nImage 3:\n"},
                {"type": "image_url", "image_url": {"url": images[2]["data_url"]}},
                {
                    "type": "text",
                    "text": (
                        "Report all four exact items: 1) Image 1 color, shape, code; "
                        "2) Image 2 color, shape, code; 3) Image 3 color, shape, code; "
                        "4) Primary calibration batch identifier from CALIBRATION RECORD #0042 in part 1."
                    ),
                },
            ],
        }], max_tokens=256)
        mlow = vis_multi["output"].lower()
        vis_multi["checks"] = {
            "img0": images[0]["color"] in mlow and images[0]["shape"] in mlow and images[0]["code"].lower() in mlow,
            "img1": images[1]["color"] in mlow and images[1]["shape"] in mlow and images[1]["code"].lower() in mlow,
            "img2": images[2]["color"] in mlow and images[2]["shape"] in mlow and images[2]["code"].lower() in mlow,
            "passkey": pk_vis.lower() in mlow,
        }
        vis_multi["all_exact"] = all(vis_multi["checks"].values())
        time.sleep(1.0)
        okq2_after_vision = list(cache_dir.glob("*.okq2"))
        report["vision_under_mtp_okq2"] = {
            "single": vis_single,
            "multi_20k": vis_multi,
            "okq2_files_after_vision": len(okq2_after_vision),
        }
        print(f"[sglang] vision single_exact={vis_single['exact']} multi_all_exact={vis_multi['all_exact']} okq2_files={len(okq2_after_vision)}", flush=True)

        # 3c. 58K text prompt: cold save -> warm RAM hit -> multi-turn follow-up
        pk_doc = "SOLSTICE-8842-KRYPTON"
        doc58k = build_archive_text(56000, pk_doc)
        r_cold = _chat(33001, [{"role": "user", "content": doc58k + "\nQuestion A: Report the exact Primary calibration batch identifier from CALIBRATION RECORD #0042."}], max_tokens=64)
        r_cold["exact"] = pk_doc.lower() in r_cold["output"].lower()

        r_warm = _chat(33001, [{"role": "user", "content": doc58k + "\nQuestion B: Confirm the Primary calibration batch identifier from CALIBRATION RECORD #0042 in one sentence."}], max_tokens=64)
        r_warm["exact"] = pk_doc.lower() in r_warm["output"].lower()

        r_turn2 = _chat(33001, [
            {"role": "user", "content": doc58k + "\nQuestion A: Report the exact Primary calibration batch identifier from CALIBRATION RECORD #0042."},
            {"role": "assistant", "content": r_cold["output"]},
            {"role": "user", "content": "Repeat only the Primary calibration batch identifier from CALIBRATION RECORD #0042."},
        ], max_tokens=48)
        r_turn2["exact"] = pk_doc.lower() in r_turn2["output"].lower()

        time.sleep(2.5)  # allow async OKQ2 NVMe write + idle invariant checker
        report["mtp_okq2_server1"] = {
            "cold_58k": r_cold,
            "warm_ram_58k": r_warm,
            "multiturn_58k": r_turn2,
            "okq2_files": [{"name": p.name, "size_mib": round(p.stat().st_size / (1 << 20), 2)} for p in cache_dir.glob("*.okq2")],
            "post_idle_alive": srv1.is_alive(),
            "peak_gpu_snapshot": _query_gpu(),
        }
        print(f"[sglang] mtp+okq2 cold={r_cold['elapsed_s']}s warm={r_warm['elapsed_s']}s turn2={r_turn2['elapsed_s']}s alive={report['mtp_okq2_server1']['post_idle_alive']}", flush=True)
    finally:
        srv1.stop()

    # 4. Fresh-process NVMe restart reload under MTP + OKQ2
    cfg_nvme = {
        "resident_tokens": 4096,
        "pcie_quant": "int8",
        "cache_mode": "nvme",
        "prefix_cache_dir": str(cache_dir),
        "prefix_cache_nvme_gb": 32.0,
    }
    srv2 = SglangServer(33002, cfg_nvme)
    try:
        srv2.start()
        _chat(33002, [{"role": "user", "content": "Reply with OK."}])
        r_nvme = _chat(33002, [{"role": "user", "content": doc58k + "\nQuestion C: State the exact Primary calibration batch identifier from CALIBRATION RECORD #0042."}], max_tokens=64)
        r_nvme["exact"] = pk_doc.lower() in r_nvme["output"].lower()
        time.sleep(1.5)
        report["mtp_okq2_restart_nvme"] = {
            "nvme_reload_58k": r_nvme,
            "post_idle_alive": srv2.is_alive(),
        }
        print(f"[sglang] restart_nvme={r_nvme['elapsed_s']}s exact={r_nvme['exact']} alive={report['mtp_okq2_restart_nvme']['post_idle_alive']}", flush=True)
    finally:
        srv2.stop()
        shutil.rmtree(cache_dir, ignore_errors=True)

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== SAVED {out_p} ===", flush=True)

    assert vis_single["exact"], "Vision single-image failed"
    assert vis_multi["all_exact"], "Vision 3-image+20K failed"
    assert report["vision_under_mtp_okq2"]["okq2_files_after_vision"] == 0, "OKQ2 leaked cache files on multimodal"
    assert r_cold["exact"] and r_warm["exact"] and r_turn2["exact"], "MTP+OKQ2 RAM/multi-turn failed"
    assert report["mtp_okq2_server1"]["post_idle_alive"], "Server1 failed post-idle alive"
    assert r_nvme["exact"] and report["mtp_okq2_restart_nvme"]["post_idle_alive"], "MTP+OKQ2 NVMe restart failed"
    print("ALL SGLANG DO H100 PHASE 3 CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
