#!/usr/bin/env python3
"""Static threadgroup-memory audit for oasiskv_metal.metal.

Sums every `OASIS_TG <type> name[expr];` declaration per kernel (all threadgroup arrays
are declared at kernel scope), resolves OASIS_* macros, and fails (exit 1) if any kernel
exceeds the 32 KiB Apple5 / Mac2 limit. The Metal runtime check
(`staticThreadgroupMemoryLength <= maxThreadgroupMemoryLength`) runs again at pipeline
creation in oasiskv_ggml_metal.mm.
"""
import re
import sys

LIMIT = 32768
SIZES = {"float": 4, "int": 4, "uint": 4, "atomic_uint": 4, "atomic_int": 4, "half": 2, "short": 2,
         "ushort": 2, "char": 1, "uchar": 1, "bool": 1}


def main(path: str) -> int:
    src = open(path, encoding="utf-8").read()
    macros = {m.group(1): m.group(2) for m in re.finditer(r"^#define\s+(OASIS_\w+)\s+([0-9]+)\b", src, re.M)}

    def ev(expr: str) -> int:
        for k, v in macros.items():
            expr = re.sub(rf"\b{k}\b", v, expr)
        if not re.fullmatch(r"[0-9+\-*/ ()]+", expr):
            raise ValueError(f"cannot evaluate threadgroup array size: {expr!r}")
        return int(eval(expr, {"__builtins__": {}}))  # deliberate: arithmetic on digits only (checked above)

    kernels = list(re.finditer(r"^kernel\s+void\s+(\w+)\s*\(", src, re.M))
    worst = 0
    bad = False
    for i, k in enumerate(kernels):
        body = src[k.end(): kernels[i + 1].start() if i + 1 < len(kernels) else len(src)]
        total = 0
        for d in re.finditer(r"^\s*OASIS_TG\s+(\w+)\s+\w+\s*\[([^\]]+)\]\s*;", body, re.M):
            ty, n = d.group(1), d.group(2)
            if ty not in SIZES:
                raise ValueError(f"{k.group(1)}: unknown threadgroup type {ty}")
            total += SIZES[ty] * ev(n)
        worst = max(worst, total)
        flag = "OK" if total <= LIMIT else "OVER"
        bad |= total > LIMIT
        print(f"  {k.group(1):28s} {total:6d} B  {flag}")
    print(f"max threadgroup memory: {worst} B (limit {LIMIT} B)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "oasiskv_metal.metal"))
