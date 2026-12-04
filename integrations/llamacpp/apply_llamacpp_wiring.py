#!/usr/bin/env python3
"""Apply OasisKV CUDA / ROCm-HIP / Apple Metal wiring to an upstream llama.cpp checkout.

Pinned upstream commit: 15dd330d5529f7fbb158f2b0a9e93cec5fbcf548

Usage:
    python3 apply_llamacpp_wiring.py /path/to/llama.cpp [--force] [--check-only]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PINNED_COMMIT = "15dd330d5529f7fbb158f2b0a9e93cec5fbcf548"


def run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=check)


def copy_cores(repo: Path, copies: list[tuple[Path, list[Path]]], verb: str) -> None:
    for rel_dir, files in copies:
        dst_dir = repo / rel_dir
        if not dst_dir.is_dir():
            raise FileNotFoundError(f"missing backend directory in llama.cpp checkout: {dst_dir}")
        for src in files:
            shutil.copy2(src, dst_dir / src.name)
        print(f"{verb} {', '.join(f.name for f in files)} -> {dst_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply OasisKV wiring patch and copy the CUDA/HIP and Metal cores into a llama.cpp checkout."
    )
    parser.add_argument("llama_cpp_dir", type=Path, help="Path to the upstream llama.cpp git checkout")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Apply even if HEAD does not match the pinned upstream commit SHA",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check whether the patch applies cleanly without modifying files",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    patch_file = here / "llamacpp_wiring.patch"
    # Copied into ggml/src/ggml-cuda/ (the ggml-hip backend globs ../ggml-cuda/*.cu, so the
    # same files build for ROCm). oasiskv_gpu_compat.cuh is required by both .cu files.
    cuda_files = [
        here / "oasiskv_gpu_compat.cuh",
        here / "oasiskv_ggml.h",
        here / "oasiskv_ggml_cuda.cu",
    ]
    # Copied into ggml/src/ggml-metal/ (Apple Silicon standalone core; the bridge
    # ggml-metal/oasiskv.{h,mm} and the CMake hooks come from the patch).
    metal_files = [
        here / "metal" / "oasiskv_metal.metal",
        here / "metal" / "oasiskv_ggml_metal.h",
        here / "metal" / "oasiskv_ggml_metal.mm",
    ]
    copies = [
        (Path("ggml") / "src" / "ggml-cuda", cuda_files),
        (Path("ggml") / "src" / "ggml-metal", metal_files),
    ]

    for p in [patch_file, *cuda_files, *metal_files]:
        if not p.is_file():
            print(f"error: missing required file: {p}", file=sys.stderr)
            return 1

    repo = args.llama_cpp_dir.resolve()
    if not (repo / ".git").exists():
        print(f"error: {repo} does not look like a git checkout of llama.cpp", file=sys.stderr)
        return 1

    head = run(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    if head != PINNED_COMMIT:
        msg = (
            f"llama.cpp HEAD is {head}, expected pinned commit {PINNED_COMMIT}. "
            "Pass --force to attempt applying anyway."
        )
        if not args.force:
            print(f"error: {msg}", file=sys.stderr)
            return 1
        print(f"warning: {msg}", file=sys.stderr)

    # Check whether the patch is already applied
    rev_check = run(["git", "apply", "--reverse", "--check", str(patch_file)], cwd=repo, check=False)
    if rev_check.returncode == 0:
        print("Patch is already applied to this checkout.")
        if not args.check_only:
            copy_cores(repo, copies, verb="Synced")
        return 0

    fwd_check = run(["git", "apply", "--check", str(patch_file)], cwd=repo, check=False)
    if fwd_check.returncode != 0:
        print("error: llamacpp_wiring.patch does not apply cleanly:", file=sys.stderr)
        print(fwd_check.stderr, file=sys.stderr)
        return 1

    if args.check_only:
        print("OK: llamacpp_wiring.patch applies cleanly.")
        return 0

    run(["git", "apply", str(patch_file)], cwd=repo)
    copy_cores(repo, copies, verb="Copied")

    print(f"Applied {patch_file.name} and copied the OasisKV CUDA/HIP and Metal cores into {repo}.")
    print()
    print("Next steps (CUDA build):")
    print(f"  cmake -S {repo} -B {repo}/build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89")
    print(f"  cmake --build {repo}/build-cuda --target llama-server llama-cli llama-bench -j")
    print()
    print("Next steps (AMD ROCm/HIP build, ROCm >= 6.3; gfx942 = MI300X, gfx1100 = RX 7900 XTX):")
    print(f"  cmake -S {repo} -B {repo}/build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx942")
    print(f"  cmake --build {repo}/build-hip --target llama-server llama-cli llama-bench -j")
    print()
    print("Next steps (Apple Silicon Metal build; F16 KV only, unified memory):")
    print(f"  cmake -S {repo} -B {repo}/build-metal -DGGML_METAL=ON")
    print(f"  cmake --build {repo}/build-metal --target llama-server llama-cli llama-bench -j")
    print()
    print("Run example:")
    print(
        f"  {repo}/build-cuda/bin/llama-server -m model.gguf -ngl 99 -c 131072 -np 4 "
        "--oasiskv --oasiskv-resident 2048 --oasiskv-index sphere --oasiskv-kv-quant int8 --oasiskv-cap 4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
