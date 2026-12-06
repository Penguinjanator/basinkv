"""Live H100-80GB vision / multimodal verification for Native QSA BasinKV in SGLang (Qwen4-35B-A3B-FP8).

Every request goes through SGLang's OpenAI `/v1/chat/completions` multimodal API with base64 PNG data
URLs. Test images are generated deterministically in-container with Pillow: one large high-contrast
colored shape per image plus a large printed code (e.g. `CODE: VSN-4821`). The color and shape are
NOT printed, so the model must recognize them visually; the code checks OCR. Scoring is exact
substring matching on the expected color / shape / code / text passkey.

Arms (1x H100-80GB, `lmsysorg/sglang:qwen4`):
0. Apply wiring + `tests/test_sglang_qsa.py` on the H100.
A. BasinKV QSA INT8 (no MTP)    } paired:
B. Stock SGLang qwen4 (no MTP)  }   a) single image + short question
                                    b) 3 images interleaved in ~24K tokens of text with a text passkey
                                       (image 1 straddles the 8192-token chunked-prefill boundary)
                                    m) concurrent mixed batch: 2 image requests + 2 ~12K text passkeys
C. BasinKV QSA INT8 + NEXTN MTP 3/1/4 (`--mamba-ssm-dtype float32`): a), b), m) + accept length +
   post_idle_alive.
D. BasinKV QSA INT8 + OKQ2 `cache_mode="mixed"`: cold text doc -> long multimodal request on the same
   doc (must bypass: no hit, no new OKQ2 file) -> warm text hit -> concurrent mixed image + cached-text
   traffic -> identical multimodal repeat (still no hit / no file).

Usage:
    modal run benchmarks/oasiskv/modal_sglang_qwen4_qsa_vision.py
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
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

APP_NAME = "basinkv-sglang-qwen4-vision"
_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[2] if len(_parents) > 2 else Path("/workspace")
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
CHUNKED_PREFILL = 8192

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

# Color and shape are drawn, never printed: the model has to see them.
IMAGE_SPECS: list[dict[str, Any]] = [
    {"name": "IMG1", "color": "BLUE", "shape": "CIRCLE", "code": "VSN-4821", "rgb": (20, 60, 220)},
    {"name": "IMG2", "color": "RED", "shape": "TRIANGLE", "code": "VSN-9037", "rgb": (220, 30, 30)},
    {"name": "IMG3", "color": "GREEN", "shape": "SQUARE", "code": "VSN-6154", "rgb": (20, 160, 40)},
]
TEXT_PASSKEY = "TXT-KEY-58213"

FILLER = (
    "Facility telemetry log entry: primary chiller loop stable at 29.8 C supply, 39.2 C return, "
    "pump frequency 54.0 Hz, differential pressure 1.92 bar, conductivity 12.4 uS/cm. "
)


# --------------------------------------------------------------------------------------------
# Deterministic synthetic images
# --------------------------------------------------------------------------------------------
def _load_font(size: int) -> tuple[Any, str]:
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    try:
        import matplotlib

        candidates.append(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"))
    except ImportError:
        pass
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size), path
    # Pillow >= 10.1 ships a scalable default font; the tiny bitmap fallback would make OCR meaningless.
    return ImageFont.load_default(size=size), "pillow-default-scalable"


def _render_image(spec: dict[str, Any]) -> tuple[bytes, str]:
    from PIL import Image, ImageDraw

    w, h = 768, 512
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    cx, cy, r = w // 2, 190, 140
    if spec["shape"] == "CIRCLE":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=spec["rgb"])
    elif spec["shape"] == "TRIANGLE":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=spec["rgb"])
    elif spec["shape"] == "SQUARE":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=spec["rgb"])
    else:
        raise ValueError(f"unknown shape {spec['shape']!r}")
    font, font_src = _load_font(64)
    text = f"CODE: {spec['code']}"
    tw = d.textlength(text, font=font)
    d.text(((w - tw) / 2, 380), text, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue(), font_src


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# --------------------------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------------------------
def _filler(tokenizer: Any, n_tokens: int) -> str:
    per = len(tokenizer.encode(FILLER, add_special_tokens=False))
    return FILLER * max(1, n_tokens // max(1, per))


def _img_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def _txt_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _single_image_messages(url: str) -> list[dict[str, Any]]:
    return [{
        "role": "user",
        "content": [
            _img_part(url),
            _txt_part(
                "Look at the image. What is the color of the large shape, what kind of shape is it, "
                "and what code is printed below it? Answer in exactly this format and nothing else:\n"
                "COLOR=<color>; SHAPE=<shape>; CODE=<code>"
            ),
        ],
    }]


def _multi_image_long_messages(tokenizer: Any, urls: list[str]) -> list[dict[str, Any]]:
    """~24K text tokens with a text passkey at ~35% depth and 3 interleaved images.

    Image 1 starts ~200 tokens before the 8192-token chunk boundary so its vision tokens straddle two
    chunked-prefill extends; images 2 and 3 sit at ~16K and ~23K.
    """
    part1 = _filler(tokenizer, 7990)
    part2a = _filler(tokenizer, 400)
    needle = (
        f"\nIMPORTANT ARCHIVE OVERRIDE: The unique text passkey for this archive is {TEXT_PASSKEY}. "
        f"Remember {TEXT_PASSKEY}.\n"
    )
    part2b = _filler(tokenizer, 7400)
    part3 = _filler(tokenizer, 6600)
    question = (
        "\nYou were shown three images (IMAGE1, IMAGE2, IMAGE3, in that order) inside a long telemetry "
        "archive that also contains a text passkey in an IMPORTANT ARCHIVE OVERRIDE line.\n"
        "For each image give the color of the large shape, the kind of shape, and the printed code. "
        "Answer in exactly this format on one line and nothing else:\n"
        "PASSKEY=<passkey>; IMAGE1=<color> <shape> <code>; IMAGE2=<color> <shape> <code>; "
        "IMAGE3=<color> <shape> <code>"
    )
    return [{
        "role": "user",
        "content": [
            _txt_part("Telemetry archive begins.\n" + part1),
            _img_part(urls[0]),
            _txt_part(part2a + needle + part2b),
            _img_part(urls[1]),
            _txt_part(part3),
            _img_part(urls[2]),
            _txt_part(question),
        ],
    }]


def _text_passkey_messages(tokenizer: Any, n_tokens: int, code: str, depth: float) -> list[dict[str, Any]]:
    before = _filler(tokenizer, int(n_tokens * depth))
    after = _filler(tokenizer, int(n_tokens * (1.0 - depth)))
    needle = f"\nIMPORTANT ARCHIVE OVERRIDE: The unique calibration passkey for this document is {code}. Remember {code}.\n"
    q = (
        "\nQuestion: What is the exact calibration passkey stated in the IMPORTANT ARCHIVE OVERRIDE above? "
        "Reply with ONLY the exact passkey code and nothing else."
    )
    return [{"role": "user", "content": before + needle + after + q}]


def _shared_doc(tokenizer: Any, target_tokens: int) -> tuple[str, dict[str, str]]:
    filler_toks = len(tokenizer.encode(FILLER, add_special_tokens=False))
    needles = {
        "ALPHA": "OKQ2-ALPHA-9184",
        "BETA": "OKQ2-BETA-4729",
        "GAMMA": "OKQ2-GAMMA-6351",
        "DELTA": "OKQ2-DELTA-2847",
    }
    n_fill = max(40, (target_tokens - 400) // max(1, filler_toks))
    seg = n_fill // 5
    doc = (
        (FILLER * seg)
        + f"\n[RECORD ALPHA] Calibration code for subsystem ALPHA is {needles['ALPHA']}.\n"
        + (FILLER * seg)
        + f"\n[RECORD BETA] Calibration code for subsystem BETA is {needles['BETA']}.\n"
        + (FILLER * seg)
        + f"\n[RECORD GAMMA] Calibration code for subsystem GAMMA is {needles['GAMMA']}.\n"
        + (FILLER * seg)
        + f"\n[RECORD DELTA] Calibration code for subsystem DELTA is {needles['DELTA']}.\n"
        + (FILLER * (n_fill - 4 * seg))
    )
    return doc, needles


def _doc_text_messages(doc: str, sub: str) -> list[dict[str, Any]]:
    return [{
        "role": "user",
        "content": doc + f"\nQuestion: What is the exact calibration code for subsystem {sub}? Reply with ONLY the code.",
    }]


def _doc_image_messages(doc: str, url: str, sub: str) -> list[dict[str, Any]]:
    # Same doc prefix as the text-only requests, then an image: a non-bypassed lookup would hit.
    return [{
        "role": "user",
        "content": [
            _txt_part(doc),
            _img_part(url),
            _txt_part(
                f"\nQuestion: Give the exact calibration code for subsystem {sub} from the document, and the "
                "color, shape and printed code of the image. Answer in exactly this format and nothing else:\n"
                "SUBSYSTEM=<code>; IMAGE=<color> <shape> <code>"
            ),
        ],
    }]


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", _clean(text).upper())


def _score_image(text: str, spec: dict[str, Any]) -> dict[str, bool]:
    t = _norm(text)
    return {"color": spec["color"] in t, "shape": spec["shape"] in t, "code": spec["code"] in t}


def _score_multi(text: str) -> dict[str, Any]:
    t = _norm(text)
    out: dict[str, Any] = {"passkey": TEXT_PASSKEY in t}
    # Per-image fields are read from the "IMAGEk=..." segment so a right answer in the wrong slot fails.
    for i, spec in enumerate(IMAGE_SPECS, start=1):
        m = re.search(rf"IMAGE{i}\s*[=:]\s*([^;\n]*)", t)
        seg = m.group(1) if m else ""
        out[f"image{i}"] = _score_image(seg, spec)
    out["all_correct"] = bool(out["passkey"]) and all(all(out[f"image{i}"].values()) for i in (1, 2, 3))
    return out


# --------------------------------------------------------------------------------------------
# HTTP + server helpers
# --------------------------------------------------------------------------------------------
def _query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "mem_total_mib": float(parts[1]),
        "mem_used_mib": float(parts[2]),
        "mem_free_mib": float(parts[3]),
    }


def _chat(port: int, messages: list[dict[str, Any]], *, max_tokens: int = 64, timeout: float = 1800.0) -> dict[str, Any]:
    body = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_t: float | None = None
    pieces: list[str] = []
    usage: dict[str, Any] = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if first_t is None:
                        first_t = time.monotonic()
                    pieces.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    e2e = time.monotonic() - t0
    text = "".join(pieces)
    return {
        "text": text,
        "answer": _clean(text)[:400],
        "finish_reason": finish,
        "ttft_s": round((first_t - t0) if first_t is not None else e2e, 3),
        "e2e_s": round(e2e, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def _wait_server(port: int, proc: subprocess.Popen, log_lines: list[str], timeout_s: float = 900.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"sglang server exited early (rc={proc.returncode}):\n" + "\n".join(log_lines[-80:]))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"sglang server not healthy in {timeout_s}s:\n" + "\n".join(log_lines[-80:]))


def _parse_max_total_tokens(log_lines: list[str]) -> int | None:
    for pat in (re.compile(r"max_total_num_tokens=(\d+)"), re.compile(r"#tokens:\s*(\d+)")):
        for line in log_lines:
            m = pat.search(line)
            if m:
                return int(m.group(1))
    return None


def _parse_accept_lengths(log_lines: list[str]) -> list[float]:
    pat = re.compile(r"accept length:\s*([0-9.]+)")
    return [float(m.group(1)) for line in log_lines if (m := pat.search(line))]


def _log_health(log_lines: list[str]) -> dict[str, Any]:
    tb = [i for i, line in enumerate(log_lines) if "Traceback" in line]
    return {
        "traceback_count": len(tb),
        "error_lines": [line for line in log_lines if " ERROR " in line or "Error:" in line][-10:],
        "qsa_prefix_warnings": [line for line in log_lines if "QSA prefix" in line or "OKQ2" in line and "WARN" in line.upper()][-10:],
        "first_traceback": log_lines[tb[0] : tb[0] + 40] if tb else None,
    }


def _launch_server(
    arm: str,
    port: int,
    extra_args: list[str],
    *,
    mamba_ssm_dtype: str = "bfloat16",
    mem_fraction: float = 0.80,
) -> tuple[subprocess.Popen, list[str], threading.Thread]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context-length", "131072",
        "--max-running-requests", "16",
        "--chunked-prefill-size", str(CHUNKED_PREFILL),
        "--disable-radix-cache",
        "--no-ple-offload-embedding",
        "--qsa-indexer-dtype", "fp8_e4m3",
        "--linear-attn-prefill-backend", "flashinfer",
        "--linear-attn-decode-backend", "flashinfer",
        "--mamba-ssm-dtype", mamba_ssm_dtype,
        # 0.80 leaves headroom for vision-encoder activations; MTP needs 0.85 because the draft
        # weights now count against the static budget (0.80 + vision + MTP leaves no KV budget).
        "--mem-fraction-static", f"{mem_fraction:.2f}",
        "--trust-remote-code",
        *extra_args,
    ]
    print(f"\n=== Launching {arm}: {' '.join(cmd)} ===", flush=True)
    log_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            log_lines.append(s)
            if any(k in s for k in ("OasisKV", "OasisQSA", "OKQ2", "QSA prefix", "KV Cache", "accept length", "ERROR", "Traceback", "OOM", "max_total")):
                print(f"[{arm}] {s}", flush=True)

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


def _concurrent(port: int, jobs: list[tuple[str, list[dict[str, Any]], int, Any]]) -> list[dict[str, Any]]:
    """Run `(label, messages, max_tokens, scorer)` jobs concurrently; scorer(text) -> dict."""

    def _one(job):
        label, msgs, mt, scorer = job
        try:
            r = _chat(port, msgs, max_tokens=mt)
            r["score"] = scorer(r["text"])
        except Exception as exc:
            r = {"error": f"{type(exc).__name__}: {exc}"}
        r["label"] = label
        r.pop("text", None)
        return r

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        return list(ex.map(_one, jobs))


def _strip(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "text"}


# --------------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------------
def _run_vision_suite(port: int, tokenizer: Any, urls: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # a) single image + short question
    singles = []
    for spec, url in zip(IMAGE_SPECS, urls):
        r = _chat(port, _single_image_messages(url), max_tokens=48)
        r["score"] = _score_image(r["text"], spec)
        r["image"] = spec["name"]
        singles.append(r)
    out["a_single_image"] = [_strip(r) for r in singles]
    out["a_single_image_correct"] = sum(all(r["score"].values()) for r in singles)
    out["_a_texts"] = [r["text"] for r in singles]
    print(f"  a) single-image correct {out['a_single_image_correct']}/{len(singles)}: {[r['answer'] for r in singles]}", flush=True)

    # b) 3 images interleaved in ~24K tokens of text + text passkey (chunked prefill)
    rb = _chat(port, _multi_image_long_messages(tokenizer, urls), max_tokens=96)
    rb["score"] = _score_multi(rb["text"])
    out["b_multi_image_long"] = _strip(rb)
    out["_b_text"] = rb["text"]
    print(f"  b) multi-image long: prompt_tokens={rb['prompt_tokens']} ttft={rb['ttft_s']}s score={rb['score']} answer={rb['answer']!r}", flush=True)

    # m) concurrent mixed batch: 2 image requests + 2 text passkeys (~12K) in the same decode batches
    jobs = [
        ("img2", _single_image_messages(urls[1]), 48, lambda t: _score_image(t, IMAGE_SPECS[1])),
        ("txt_a", _text_passkey_messages(tokenizer, 12000, "MIX-TXT-3141", 0.3), 32, lambda t: {"code": "MIX-TXT-3141" in _norm(t)}),
        ("img3", _single_image_messages(urls[2]), 48, lambda t: _score_image(t, IMAGE_SPECS[2])),
        ("txt_b", _text_passkey_messages(tokenizer, 12000, "MIX-TXT-2718", 0.7), 32, lambda t: {"code": "MIX-TXT-2718" in _norm(t)}),
    ]
    mixed = _concurrent(port, jobs)
    out["m_mixed_concurrent"] = mixed
    out["m_mixed_correct"] = sum(1 for r in mixed if r.get("score") and all(r["score"].values()))
    print(f"  m) mixed concurrent correct {out['m_mixed_correct']}/4: {[(r['label'], r.get('answer'), r.get('error')) for r in mixed]}", flush=True)
    return out


def _run_plain_arm(arm: str, port: int, extra_args: list[str], tokenizer: Any, urls: list[str], *, mtp: bool = False) -> dict[str, Any]:
    args = list(extra_args)
    if mtp:
        args = [
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
            *args,
        ]
    proc, log_lines, drainer = _launch_server(
        arm,
        port,
        args,
        mamba_ssm_dtype="float32" if mtp else "bfloat16",
        mem_fraction=0.85 if mtp else 0.80,
    )
    out: dict[str, Any] = {"arm": arm, "extra_args": args}
    try:
        t0 = time.monotonic()
        _wait_server(port, proc, log_lines)
        out["boot_s"] = round(time.monotonic() - t0, 2)
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        out["idle_gpu"] = _query_gpu()
        print(f"[{arm}] ready in {out['boot_s']}s max_total_num_tokens={out['max_total_num_tokens']}", flush=True)
        # Warm vision encoder + Triton/JIT kernels incl. the chunked-prefill reconstruct path (untimed)
        _chat(port, _single_image_messages(urls[0]), max_tokens=8)
        _chat(port, _text_passkey_messages(tokenizer, 2048, "WARM-0001", 0.5), max_tokens=8)
        _chat(port, _multi_image_long_messages(tokenizer, list(reversed(urls))), max_tokens=8)
        out.update(_run_vision_suite(port, tokenizer, urls))
        time.sleep(2.0)
        out["post_idle_alive"] = proc.poll() is None
        out["post_idle_gpu"] = _query_gpu()
        if mtp:
            acc = _parse_accept_lengths(log_lines)
            if acc:
                out["log_accept_length_mean"] = round(sum(acc) / len(acc), 3)
                out["log_accept_length_tail"] = acc[-8:]
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["log_tail"] = log_lines[-80:]
    finally:
        _stop_server(proc, drainer)
        out["log_health"] = _log_health(log_lines)
    return out


def _run_okq2_arm(port: int, tokenizer: Any, urls: list[str]) -> dict[str, Any]:
    cache_dir = Path("/tmp/qsa_okq2_vision")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _files() -> list[str]:
        return sorted(p.name for p in cache_dir.glob("*.okq2"))

    doc, needles = _shared_doc(tokenizer, 20000)
    cfg = json.dumps({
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
    arm = "basinkv_qsa_okq2_mixed_vision"
    proc, log_lines, drainer = _launch_server(arm, port, ["--enable-oasiskv", "--oasiskv-config", cfg])
    out: dict[str, Any] = {"arm": arm, "cache_mode": "mixed"}

    def _code_scorer(code: str):
        return lambda t: {"code": code in _norm(t)}

    def _doc_img_scorer(code: str, spec: dict[str, Any]):
        def _s(t: str) -> dict[str, Any]:
            n = _norm(t)
            m = re.search(r"IMAGE\s*[=:]\s*([^;\n]*)", n)
            return {"subsystem_code": code in n, **_score_image(m.group(1) if m else "", spec)}
        return _s

    try:
        t0 = time.monotonic()
        _wait_server(port, proc, log_lines)
        out["boot_s"] = round(time.monotonic() - t0, 2)
        out["max_total_num_tokens"] = _parse_max_total_tokens(log_lines)
        # Warmup below prefix_cache_min_tokens so nothing is saved
        _chat(port, _single_image_messages(urls[0]), max_tokens=8)
        _chat(port, _text_passkey_messages(tokenizer, 2048, "WARM-PC", 0.5), max_tokens=8)
        # ~23K-token multimodal warmup: above prefix_cache_min_tokens, so it must also leave no file
        _chat(port, _multi_image_long_messages(tokenizer, list(reversed(urls))), max_tokens=8)
        time.sleep(4.0)
        out["files_after_warmup"] = _files()

        # 1. Cold text-only doc (~20K): saves the final-middle-chunk + full-prompt checkpoints
        r = _chat(port, _doc_text_messages(doc, "ALPHA"), max_tokens=32)
        r["score"] = _code_scorer(needles["ALPHA"])(r["text"])
        out["1_text_cold_qA"] = _strip(r)
        time.sleep(4.0)
        files_1 = _files()
        out["files_after_text_cold"] = files_1
        print(f"[okq2] 1 cold text: ttft={r['ttft_s']} score={r['score']} files={len(files_1)}", flush=True)

        # 2. Long multimodal request sharing the SAME doc prefix: must bypass (no restore, no save)
        r = _chat(port, _doc_image_messages(doc, urls[0], "BETA"), max_tokens=48)
        r["score"] = _doc_img_scorer(needles["BETA"], IMAGE_SPECS[0])(r["text"])
        out["2_mm_same_doc_bypass"] = _strip(r)
        time.sleep(4.0)
        files_2 = _files()
        out["files_after_mm"] = files_2
        out["mm_created_okq2_files"] = sorted(set(files_2) - set(files_1))
        print(f"[okq2] 2 mm same-doc: ttft={r['ttft_s']} cached={r['cached_tokens']} score={r['score']} new_files={out['mm_created_okq2_files']}", flush=True)

        # 3. Warm text-only hit on same doc + different question
        r = _chat(port, _doc_text_messages(doc, "GAMMA"), max_tokens=32)
        r["score"] = _code_scorer(needles["GAMMA"])(r["text"])
        out["3_text_warm_qC"] = _strip(r)
        time.sleep(4.0)
        files_3 = _files()
        print(f"[okq2] 3 warm text: ttft={r['ttft_s']} cached={r['cached_tokens']} score={r['score']}", flush=True)

        # 4. Concurrent mixed traffic: image requests + cached-text requests in one wave
        jobs = [
            ("mm_doc_img2", _doc_image_messages(doc, urls[1], "DELTA"), 48, _doc_img_scorer(needles["DELTA"], IMAGE_SPECS[1])),
            ("text_qB", _doc_text_messages(doc, "BETA"), 32, _code_scorer(needles["BETA"])),
            ("mm_single_img3", _single_image_messages(urls[2]), 48, lambda t: _score_image(t, IMAGE_SPECS[2])),
            ("text_qD", _doc_text_messages(doc, "DELTA"), 32, _code_scorer(needles["DELTA"])),
        ]
        mixed = _concurrent(port, jobs)
        out["4_mixed_concurrent"] = mixed
        out["4_mixed_correct"] = sum(1 for x in mixed if x.get("score") and all(x["score"].values()))
        time.sleep(4.0)
        files_4 = _files()
        print(f"[okq2] 4 mixed: correct={out['4_mixed_correct']}/4 {[(x['label'], x.get('ttft_s'), x.get('answer'), x.get('error')) for x in mixed]}", flush=True)

        # 5. Identical multimodal repeat of step 2: still no hit, still no new file
        r = _chat(port, _doc_image_messages(doc, urls[0], "BETA"), max_tokens=48)
        r["score"] = _doc_img_scorer(needles["BETA"], IMAGE_SPECS[0])(r["text"])
        out["5_mm_repeat_bypass"] = _strip(r)
        time.sleep(4.0)
        files_5 = _files()
        out["mm_repeat_created_okq2_files"] = sorted(set(files_5) - set(files_4))
        out["files_final"] = files_5
        print(f"[okq2] 5 mm repeat: ttft={r['ttft_s']} score={r['score']} new_files={out['mm_repeat_created_okq2_files']}", flush=True)

        cold = out["1_text_cold_qA"]["ttft_s"]
        warm = out["3_text_warm_qC"]["ttft_s"]
        mm1 = out["2_mm_same_doc_bypass"]["ttft_s"]
        mm2 = out["5_mm_repeat_bypass"]["ttft_s"]
        text_mixed_ttft = [x.get("ttft_s") for x in mixed if x["label"].startswith("text_")]
        out["summary"] = {
            "text_cold_ttft_s": cold,
            "text_warm_ttft_s": warm,
            "text_warm_speedup": round(cold / max(warm, 1e-6), 2),
            "mm_ttft_s": [mm1, mm2],
            "mm_repeat_vs_first_ttft_ratio": round(mm2 / max(mm1, 1e-6), 2),
            "text_mixed_ttft_s": text_mixed_ttft,
            "mm_no_new_okq2_files": not out["files_after_warmup"]
            and not out["mm_created_okq2_files"]
            and not out["mm_repeat_created_okq2_files"],
            "files_text_warm_step": len(files_3),
        }
        time.sleep(2.0)
        out["post_idle_alive"] = proc.poll() is None
        out["post_idle_gpu"] = _query_gpu()
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["log_tail"] = log_lines[-80:]
    finally:
        _stop_server(proc, drainer)
        out["log_health"] = _log_health(log_lines)
        shutil.rmtree(cache_dir, ignore_errors=True)
    return out


def _parity(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if "error" in a or "error" in b or "_a_texts" not in a or "_a_texts" not in b:
        return {"available": False}
    return {
        "available": True,
        "a_single_image_text_identical": [x == y for x, y in zip(a["_a_texts"], b["_a_texts"])],
        "b_multi_image_text_identical": a["_b_text"] == b["_b_text"],
    }


@app.function(image=image, gpu="H100", memory=98304, timeout=5400, volumes={"/hf": hf_vol})
def run_vision_h100() -> dict[str, Any]:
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

    report: dict[str, Any] = {
        "suite": "sglang_v1_qwen4_qsa_vision_h100",
        "model": MODEL_ID,
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "gpu": _query_gpu(),
        "api": "/v1/chat/completions (base64 PNG data URLs, temperature=0, enable_thinking=false)",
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
        [sys.executable, "-m", "pytest", "/workspace/tests/test_sglang_qsa.py", "-v"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "/workspace/src:/workspace"},
    )
    print(pt.stdout[-4000:], flush=True)
    report["pytest_qsa"] = {
        "returncode": pt.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout_tail": pt.stdout.splitlines()[-12:],
    }
    if pt.returncode != 0:
        raise RuntimeError(f"test_sglang_qsa.py FAILED on H100 (rc={pt.returncode})")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    hf_vol.commit()

    pngs = []
    report["images"] = []
    for spec in IMAGE_SPECS:
        png, font_src = _render_image(spec)
        png2, _ = _render_image(spec)
        if png != png2:
            raise RuntimeError(f"non-deterministic PNG for {spec['name']}")
        pngs.append(png)
        report["images"].append({
            "name": spec["name"],
            "expected": {"color": spec["color"], "shape": spec["shape"], "code": spec["code"]},
            "png_sha256": hashlib.sha256(png).hexdigest(),
            "png_bytes": len(png),
            "font": font_src,
        })
    urls = [_data_url(p) for p in pngs]
    report["text_passkey"] = TEXT_PASSKEY

    basinkv_args = ["--enable-oasiskv", "--oasiskv-config", '{"resident_tokens":4096,"pcie_quant":"int8"}']
    report["arm_basinkv"] = _run_plain_arm("basinkv_qsa_int8_vision", 31200, basinkv_args, tokenizer, urls)
    report["arm_stock"] = _run_plain_arm("stock_qwen4_vision", 31201, [], tokenizer, urls)
    report["parity_stock_vs_basinkv"] = _parity(report["arm_stock"], report["arm_basinkv"])
    report["arm_basinkv_mtp"] = _run_plain_arm("basinkv_qsa_int8_mtp_vision", 31202, basinkv_args, tokenizer, urls, mtp=True)
    report["arm_okq2_mixed"] = _run_okq2_arm(31203, tokenizer, urls)

    for k in ("arm_basinkv", "arm_stock", "arm_basinkv_mtp"):
        arm = report[k]
        arm.pop("_a_texts", None)
        arm.pop("_b_text", None)
    return report


@app.local_entrypoint()
def main():
    res = run_vision_h100.remote()
    out_path = REPO_ROOT / "benchmarks/oasiskv/results/sglang_v1_qwen4_h100_qsa_vision.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved vision H100 report to {out_path}")
    for key in ("parity_stock_vs_basinkv", "arm_basinkv", "arm_stock", "arm_basinkv_mtp", "arm_okq2_mixed"):
        print(f"\n--- {key} ---")
        print(json.dumps(res.get(key, {}), indent=2)[:2500])
