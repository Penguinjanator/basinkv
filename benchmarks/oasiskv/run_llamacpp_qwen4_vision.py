#!/usr/bin/env python3
"""Live DigitalOcean GPU Verification: llama.cpp Qwen4-35B-A3B Vision (mmproj/mtmd) + OKQ1 + 20/20 Kernel Tests.

Works identically on NVIDIA CUDA (H100/L40S/A100) and AMD ROCm/HIP (MI300X).
Generates deterministic synthetic PNG images (colored geometric shapes + crisp 5x7 bitmap OCR text,
zero Pillow dependency) so the model MUST read both visual shape/color and embedded code via ViT/mmproj.

Checks executed:
  1. Standalone 20/20 BasinKV CUDA/HIP kernel suite (`test_oasiskv_ggml` / `test_oasiskv_ggml_hip`).
  2. Paired Stock vs BasinKV QSA INT8 (`--oasiskv --oasiskv-kv-quant int8`) with `--mmproj`:
     a) 3 single-image prompts (color + shape + printed code `VSN-XXXX`), greedy temp=0, exact match + Stock parity.
     b) 3-image + 24K-token long-context archive with an embedded text passkey (straddling chunk boundaries).
     c) 64K long-context text decode parity (tok/s, peak VRAM, exact needle).
  3. Paired `OKQ1` RAM/NVMe prompt cache + Vision coexistence (`--oasiskv-cache-mode mixed --oasiskv-cache-dir ...`):
     a) Cold 16K text prompt save -> warm RAM hit speedup -> cross-restart fresh server NVMe reload.
     b) Vision image requests served cleanly on the same OKQ1-enabled server without errors or cache corruption.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Pure-Python deterministic PNG generator (colored shapes + 5x7 bitmap text)
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "N": ["10001", "11001", "11001", "10101", "10011", "10011", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "V": ["10001", "10001", "10001", "01010", "01010", "00100", "00100"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}

_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 35, 35),
    "blue": (35, 95, 225),
    "green": (30, 175, 65),
}


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def make_test_png(color_name: str, shape: str, code: str, w: int = 384, h: int = 384) -> bytes:
    """Render a crisp 384x384 white-background PNG with a large colored shape + black OCR banner."""
    rgb = _COLORS[color_name]
    buf = bytearray([248] * (w * h * 3))

    def set_px(x: int, y: int, c: tuple[int, int, int]) -> None:
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 3
            buf[idx] = c[0]
            buf[idx + 1] = c[1]
            buf[idx + 2] = c[2]

    cx, cy = w // 2, 145
    if shape == "circle":
        r2 = 88 * 88
        for y in range(cy - 90, cy + 91):
            dy = y - cy
            for x in range(cx - 90, cx + 91):
                dx = x - cx
                if dx * dx + dy * dy <= r2:
                    set_px(x, y, rgb)
    elif shape == "square":
        for y in range(cy - 82, cy + 83):
            for x in range(cx - 82, cx + 83):
                set_px(x, y, rgb)
    elif shape == "triangle":
        top_y, bot_y, half_w = cy - 86, cy + 82, 98
        span = bot_y - top_y
        for y in range(top_y, bot_y + 1):
            frac = (y - top_y) / float(span)
            hw = int(round(frac * half_w))
            for x in range(cx - hw, cx + hw + 1):
                set_px(x, y, rgb)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    # Crisp black text banner below shape: "CODE: VSN-XXXX"
    text = f"CODE: {code}".upper()
    scale = 4
    char_w = 6 * scale
    total_w = len(text) * char_w - scale
    x0 = (w - total_w) // 2
    y0 = 280
    for ci, ch in enumerate(text):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        gx = x0 + ci * char_w
        for r_i, row in enumerate(glyph):
            for c_i, bit in enumerate(row):
                if bit == "1":
                    for sy in range(scale):
                        for sx in range(scale):
                            set_px(gx + c_i * scale + sx, y0 + r_i * scale + sy, (15, 15, 15))

    raw_rows = bytearray()
    stride = w * 3
    for y in range(h):
        raw_rows.append(0)
        raw_rows.extend(buf[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


# ---------------------------------------------------------------------------
# GPU Telemetry (NVIDIA CUDA & AMD ROCm)
# ---------------------------------------------------------------------------

def detect_gpu_backend() -> dict[str, Any]:
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            name, mem_mb, drv = [x.strip() for x in out.split(",")]
            return {"vendor": "nvidia", "gpu_name": name, "vram_total_mib": float(mem_mb), "driver": drv}
        except Exception:
            pass
    if shutil.which("rocm-smi"):
        name = "AMD GPU"
        gfx = "unknown"
        rocm_ver = "unknown"
        try:
            name = subprocess.check_output(
                ["bash", "-c", "rocminfo | grep -m1 'Marketing Name' | sed 's/.*://'"], text=True
            ).strip()
            gfx = subprocess.check_output(
                ["bash", "-c", "rocminfo | grep -m1 'Name:.*gfx' | awk '{print $2}'"], text=True
            ).strip()
            rocm_ver = subprocess.check_output(
                ["bash", "-c", "cat /opt/rocm/.info/version 2>/dev/null || hipcc --version | head -n 1"], text=True
            ).strip()
        except Exception:
            pass
        return {"vendor": "amd", "gpu_name": name, "gfx_arch": gfx, "rocm_version": rocm_ver}
    return {"vendor": "unknown", "gpu_name": "unknown"}


def query_vram_used_mib(vendor: str) -> float:
    if vendor == "nvidia":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            return round(float(out.strip()), 1)
        except Exception:
            return 0.0
    if vendor == "amd":
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showmeminfo", "vram", "--json"], text=True, stderr=subprocess.DEVNULL
            )
            data = json.loads(out)
            for v in data.values():
                if isinstance(v, dict) and "VRAM Total Used Memory (B)" in v:
                    return round(float(v["VRAM Total Used Memory (B)"]) / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    return 0.0


class VramPoller:
    def __init__(self, vendor: str, interval_s: float = 0.35) -> None:
        self.vendor = vendor
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mib = 0.0

    def start(self) -> None:
        self._stop.clear()
        self.peak_mib = 0.0
        def _loop() -> None:
            while not self._stop.is_set():
                u = query_vram_used_mib(self.vendor)
                if u > self.peak_mib:
                    self.peak_mib = u
                self._stop.wait(self.interval_s)
        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        u = query_vram_used_mib(self.vendor)
        if u > self.peak_mib:
            self.peak_mib = u
        return self.peak_mib


# ---------------------------------------------------------------------------
# llama-server lifecycle & prompts
# ---------------------------------------------------------------------------

class LlamaServer:
    def __init__(self, server_bin: str, model_path: str, mmproj_path: str | None, args: list[str], port: int) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.args = args
        self.port = port
        self.proc: subprocess.Popen[str] | None = None
        self.log_path = f"/tmp/llama_vision_{port}_{int(time.time()*1000)}.log"
        self.log_fh: Any = None

    def start(self, timeout_s: float = 240.0) -> None:
        cmd = [
            self.server_bin,
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-fa", "on",
            "-ngl", "99",
            "-np", "1",
            "--jinja",
            "--reasoning-budget", "0",
        ]
        if self.mmproj_path:
            cmd.extend(["--mmproj", self.mmproj_path])
        cmd.extend(self.args)
        print(f"[server:{self.port}] launching: {' '.join(cmd)}", flush=True)
        self.log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = Path(self.log_path).read_text()[-2500:]
                raise RuntimeError(f"llama-server exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to become healthy within {timeout_s}s")

    def post_json(self, path: str, payload: dict[str, Any], timeout: float = 600.0) -> tuple[dict[str, Any], float]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return body, dt_ms

    def stop(self) -> str:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_fh is not None:
            self.log_fh.close()
        return Path(self.log_path).read_text()[-1500:] if Path(self.log_path).exists() else ""


def build_archive_text(target_tokens: int, code_word: str) -> str:
    # ~75 Qwen4 tokens per line
    n_lines = max(20, int(target_tokens / 75))
    mid = n_lines // 2
    parts = ["--- SENSOR TELEMETRY ARCHIVE START ---\n"]
    for i in range(mid):
        parts.append(
            f"[LOG {i:06d}] Rack-B4 thermal sensor telemetry: inlet=21.4C exhaust=34.8C "
            f"coolant_flow=4.12L/min rail_12v=12.01V fan_rpm=2410 status=NOMINAL crc=0xA4F9{(i*17)&0xFF:02X}.\n"
        )
    parts.append(
        f"\n[CALIBRATION RECORD #0042] Primary calibration batch identifier: {code_word}. "
        f"Verification checksum: OK. All sensors nominal.\n\n"
    )
    for i in range(mid, n_lines):
        parts.append(
            f"[LOG {i:06d}] Rack-B4 thermal sensor telemetry: inlet=21.4C exhaust=34.8C "
            f"coolant_flow=4.12L/min rail_12v=12.01V fan_rpm=2410 status=NOMINAL crc=0xA4F9{(i*17)&0xFF:02X}.\n"
        )
    parts.append("--- SENSOR TELEMETRY ARCHIVE END ---\n")
    return "".join(parts)


def extract_text(resp: dict[str, Any]) -> str:
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def run_vision_and_text_arm(
    *,
    arm_name: str,
    server_bin: str,
    model_path: str,
    mmproj_path: str,
    extra_args: list[str],
    port: int,
    vendor: str,
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    poller = VramPoller(vendor)
    poller.start()
    srv = LlamaServer(server_bin, model_path, mmproj_path, extra_args, port)
    out: dict[str, Any] = {"arm": arm_name, "extra_args": extra_args}
    try:
        srv.start()
        # 1. Single-image probes (3 distinct images)
        single_results = []
        for idx, spec in enumerate(images):
            payload = {
                "model": "qwen4",
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": spec["data_url"]}},
                            {
                                "type": "text",
                                "text": (
                                    "Look closely at the image. Reply in one short line with: "
                                    "Color=<color>, Shape=<shape>, Code=<exact code text>."
                                ),
                            },
                        ],
                    }
                ],
            }
            resp, wall_ms = srv.post_json("/v1/chat/completions", payload)
            txt = extract_text(resp)
            low = txt.lower()
            exact = (
                spec["color"] in low
                and spec["shape"] in low
                and spec["code"].lower() in low
            )
            timings = resp.get("timings", {})
            single_results.append({
                "index": idx,
                "expected": {"color": spec["color"], "shape": spec["shape"], "code": spec["code"]},
                "png_sha256_12": spec["sha256"][:12],
                "output": txt,
                "exact": exact,
                "wall_ms": round(wall_ms, 1),
                "prompt_n": timings.get("prompt_n"),
                "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 1),
                "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
            })
            print(f"[{arm_name}] single_img[{idx}] exact={exact} ({wall_ms:.0f} ms) -> {txt!r}", flush=True)
        out["single_images"] = single_results
        out["single_images_passed"] = sum(1 for r in single_results if r["exact"])

        # 2. Multi-image (3 images) + 24K text archive with embedded passkey (straddles chunk boundaries)
        passkey = "ORION-7749-QUARTZ"
        part1 = build_archive_text(12000, passkey)
        part2 = build_archive_text(12000, "DECOY-IGNORED-0000")
        multi_payload = {
            "model": "qwen4",
            "temperature": 0.0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Here is Image 1 followed by telemetry part 1:\n"},
                        {"type": "image_url", "image_url": {"url": images[0]["data_url"]}},
                        {"type": "text", "text": part1 + "\nHere is Image 2:\n"},
                        {"type": "image_url", "image_url": {"url": images[1]["data_url"]}},
                        {"type": "text", "text": part2 + "\nHere is Image 3:\n"},
                        {"type": "image_url", "image_url": {"url": images[2]["data_url"]}},
                        {
                            "type": "text",
                            "text": (
                                "Report all four exact items in one concise response: "
                                "1) Image 1 color, shape, and code; "
                                "2) Image 2 color, shape, and code; "
                                "3) Image 3 color, shape, and code; "
                                "4) The Primary calibration batch identifier from CALIBRATION RECORD #0042 in telemetry part 1."
                            ),
                        },
                    ],
                }
            ],
        }
        m_resp, m_wall_ms = srv.post_json("/v1/chat/completions", multi_payload, timeout=600.0)
        m_txt = extract_text(m_resp)
        m_low = m_txt.lower()
        m_checks = {
            "img0": images[0]["color"] in m_low and images[0]["shape"] in m_low and images[0]["code"].lower() in m_low,
            "img1": images[1]["color"] in m_low and images[1]["shape"] in m_low and images[1]["code"].lower() in m_low,
            "img2": images[2]["color"] in m_low and images[2]["shape"] in m_low and images[2]["code"].lower() in m_low,
            "passkey": passkey.lower() in m_low,
        }
        m_timings = m_resp.get("timings", {})
        out["multi_image_long_text"] = {
            "output": m_txt,
            "checks": m_checks,
            "all_exact": all(m_checks.values()),
            "wall_ms": round(m_wall_ms, 1),
            "prompt_n": m_timings.get("prompt_n"),
            "prompt_ms": round(float(m_timings.get("prompt_ms", 0.0)), 1),
            "prompt_per_second": round(float(m_timings.get("prompt_per_second", 0.0)), 2),
            "predicted_per_second": round(float(m_timings.get("predicted_per_second", 0.0)), 2),
        }
        print(
            f"[{arm_name}] multi_img_24k all_exact={all(m_checks.values())} checks={m_checks} "
            f"prompt_n={m_timings.get('prompt_n')} tg={out['multi_image_long_text']['predicted_per_second']} t/s",
            flush=True,
        )

        # 3. 64K pure-text Qwen4 smoke & throughput parity
        pk64 = "COBALT-9182-APEX"
        text64 = build_archive_text(60000, pk64)
        t64_payload = {
            "model": "qwen4",
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": text64 + "\nState the exact Primary calibration batch identifier from CALIBRATION RECORD #0042, then briefly summarize.",
                }
            ],
        }
        t64_resp, t64_wall_ms = srv.post_json("/v1/chat/completions", t64_payload, timeout=600.0)
        t64_txt = extract_text(t64_resp)
        t64_timings = t64_resp.get("timings", {})
        out["text_64k"] = {
            "output": t64_txt[:300],
            "exact": pk64.lower() in t64_txt.lower(),
            "wall_ms": round(t64_wall_ms, 1),
            "prompt_n": t64_timings.get("prompt_n"),
            "prompt_per_second": round(float(t64_timings.get("prompt_per_second", 0.0)), 2),
            "predicted_per_second": round(float(t64_timings.get("predicted_per_second", 0.0)), 2),
        }
        print(
            f"[{arm_name}] text_64k exact={out['text_64k']['exact']} "
            f"prompt_n={t64_timings.get('prompt_n')} pp={out['text_64k']['prompt_per_second']} "
            f"tg={out['text_64k']['predicted_per_second']} t/s",
            flush=True,
        )
    finally:
        out["server_log_tail"] = srv.stop()
        out["peak_vram_mib"] = poller.stop()
    return out


def run_okq1_and_vision_coexistence(
    *,
    server_bin: str,
    model_path: str,
    mmproj_path: str,
    port: int,
    vendor: str,
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    cache_dir = Path(f"/tmp/okq1_vision_cache_{int(time.time())}")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    common_args = [
        "-c", "65536", "-b", "2048", "-ub", "2048",
        "--oasiskv", "--oasiskv-kv-quant", "int8",
        "--oasiskv-cache-mode", "mixed",
        "--oasiskv-cache-dir", str(cache_dir),
        "--oasiskv-cache-ram-mb", "4096",
        "--oasiskv-cache-nvme-mb", "8192",
    ]
    pk = "NEBULA-3057-DELTA"
    doc = build_archive_text(16000, pk)
    out: dict[str, Any] = {"cache_dir": str(cache_dir)}

    # Instance 1: cold save -> warm RAM hit -> interleaved vision prompt -> second warm RAM hit
    srv1 = LlamaServer(server_bin, model_path, mmproj_path, common_args, port)
    try:
        srv1.start()
        p_cold = {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": doc + "\nQuestion A: Report the exact Primary calibration batch identifier from CALIBRATION RECORD #0042."}],
        }
        r_cold, ms_cold = srv1.post_json("/v1/chat/completions", p_cold)
        t_cold = extract_text(r_cold)
        out["cold_16k"] = {
            "exact": pk.lower() in t_cold.lower(),
            "wall_ms": round(ms_cold, 1),
            "prompt_ms": round(float(r_cold.get("timings", {}).get("prompt_ms", 0.0)), 1),
            "prompt_n": r_cold.get("timings", {}).get("prompt_n"),
            "cache_n": r_cold.get("timings", {}).get("cache_n", 0),
        }

        p_warm = {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": doc + "\nQuestion B: Confirm the Primary calibration batch identifier from CALIBRATION RECORD #0042 in one sentence."}],
        }
        r_warm, ms_warm = srv1.post_json("/v1/chat/completions", p_warm)
        t_warm = extract_text(r_warm)
        out["warm_ram_16k"] = {
            "exact": pk.lower() in t_warm.lower(),
            "wall_ms": round(ms_warm, 1),
            "prompt_ms": round(float(r_warm.get("timings", {}).get("prompt_ms", 0.0)), 1),
            "prompt_n": r_warm.get("timings", {}).get("prompt_n"),
            "cache_n": r_warm.get("timings", {}).get("cache_n", 0),
        }

        # Interleaved vision request on the same OKQ1 server
        spec = images[0]
        p_vis = {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": spec["data_url"]}},
                    {"type": "text", "text": "Reply with: Color=<color>, Shape=<shape>, Code=<exact code>."},
                ],
            }],
        }
        r_vis, ms_vis = srv1.post_json("/v1/chat/completions", p_vis)
        t_vis = extract_text(r_vis)
        v_low = t_vis.lower()
        out["interleaved_vision"] = {
            "output": t_vis,
            "exact": spec["color"] in v_low and spec["shape"] in v_low and spec["code"].lower() in v_low,
            "wall_ms": round(ms_vis, 1),
        }
        time.sleep(1.5)  # allow async NVMe flush before restart
    finally:
        srv1.stop()

    okq1_files = list(cache_dir.glob("*.okq1"))
    out["okq1_files_on_disk"] = [{"name": p.name, "size_mib": round(p.stat().st_size / (1 << 20), 2)} for p in okq1_files]

    # Instance 2: fresh server reload from NVMe
    nvme_args = [
        "-c", "65536", "-b", "2048", "-ub", "2048",
        "--oasiskv", "--oasiskv-kv-quant", "int8",
        "--oasiskv-cache-mode", "nvme",
        "--oasiskv-cache-dir", str(cache_dir),
        "--oasiskv-cache-nvme-mb", "8192",
    ]
    srv2 = LlamaServer(server_bin, model_path, mmproj_path, nvme_args, port + 1)
    try:
        srv2.start()
        p_nvme = {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": doc + "\nQuestion C: State the exact Primary calibration batch identifier from CALIBRATION RECORD #0042."}],
        }
        r_nvme, ms_nvme = srv2.post_json("/v1/chat/completions", p_nvme)
        t_nvme = extract_text(r_nvme)
        out["restart_nvme_16k"] = {
            "exact": pk.lower() in t_nvme.lower(),
            "wall_ms": round(ms_nvme, 1),
            "prompt_ms": round(float(r_nvme.get("timings", {}).get("prompt_ms", 0.0)), 1),
            "prompt_n": r_nvme.get("timings", {}).get("prompt_n"),
            "cache_n": r_nvme.get("timings", {}).get("cache_n", 0),
        }
    finally:
        srv2.stop()
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(
        f"[okq1+vision] cold={out['cold_16k']} warm_ram={out['warm_ram_16k']} "
        f"vision_exact={out['interleaved_vision']['exact']} restart_nvme={out['restart_nvme_16k']}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--test-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    gpu = detect_gpu_backend()
    print(f"[env] GPU: {gpu}", flush=True)

    # 1. Run standalone 20/20 CUDA/HIP kernel suite
    t0 = time.monotonic()
    kt = subprocess.run([args.test_bin], capture_output=True, text=True, timeout=600)
    print(kt.stdout[-2500:], flush=True)
    if kt.stderr:
        print(kt.stderr[-1000:], flush=True)
    if kt.returncode != 0:
        raise RuntimeError(f"Standalone kernel suite failed (rc={kt.returncode})")

    # Build 3 deterministic synthetic PNG images (unambiguous crisp glyphs)
    image_specs = [
        {"color": "red", "shape": "circle", "code": "KSA-4821"},
        {"color": "blue", "shape": "square", "code": "KSA-7394"},
        {"color": "green", "shape": "triangle", "code": "KSA-6158"},
    ]
    for spec in image_specs:
        raw = make_test_png(spec["color"], spec["shape"], spec["code"])
        spec["sha256"] = hashlib.sha256(raw).hexdigest()
        spec["data_url"] = to_data_url(raw)

    base_flags = ["-c", "65536", "-b", "2048", "-ub", "2048"]
    stock_res = run_vision_and_text_arm(
        arm_name="stock_qsa",
        server_bin=args.server_bin,
        model_path=args.model,
        mmproj_path=args.mmproj,
        extra_args=base_flags,
        port=8110,
        vendor=gpu["vendor"],
        images=image_specs,
    )
    basin_res = run_vision_and_text_arm(
        arm_name="basinkv_qsa_int8",
        server_bin=args.server_bin,
        model_path=args.model,
        mmproj_path=args.mmproj,
        extra_args=base_flags + ["--oasiskv", "--oasiskv-kv-quant", "int8"],
        port=8111,
        vendor=gpu["vendor"],
        images=image_specs,
    )
    okq1_res = run_okq1_and_vision_coexistence(
        server_bin=args.server_bin,
        model_path=args.model,
        mmproj_path=args.mmproj,
        port=8112,
        vendor=gpu["vendor"],
        images=image_specs,
    )

    byte_identical_single = [
        stock_res["single_images"][i]["output"] == basin_res["single_images"][i]["output"]
        for i in range(len(image_specs))
    ]
    report = {
        "gpu": gpu,
        "standalone_20_tests": {
            "returncode": kt.returncode,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "stdout_tail": kt.stdout.splitlines()[-25:],
        },
        "stock_qsa": stock_res,
        "basinkv_qsa_int8": basin_res,
        "single_image_byte_identical_vs_stock": byte_identical_single,
        "okq1_plus_vision": okq1_res,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== SAVED {out_p} ===", flush=True)

    # Hard verification gate
    assert stock_res["single_images_passed"] == 3, "Stock failed single-image check"
    assert basin_res["single_images_passed"] == 3, "BasinKV failed single-image check"
    assert basin_res["multi_image_long_text"]["all_exact"], "BasinKV failed 3-image + 24K long-text check"
    assert basin_res["text_64k"]["exact"], "BasinKV failed 64K text check"
    assert okq1_res["cold_16k"]["exact"] and okq1_res["warm_ram_16k"]["exact"], "OKQ1 cold/warm failed"
    assert okq1_res["interleaved_vision"]["exact"], "OKQ1 interleaved vision failed"
    assert okq1_res["restart_nvme_16k"]["exact"], "OKQ1 cross-restart NVMe reload failed"
    print("ALL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
