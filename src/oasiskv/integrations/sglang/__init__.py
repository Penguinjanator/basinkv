"""OasisKV <-> SGLang integration (out-of-tree copy of the files WIRING_PATCH.md drops into SGLang).

Targets upstream SGLang commit a3f0bff5babfe18d3862e134449cd8fd11fcb84a.
"""

from .oasiskv_backend import SGLANG_AVAILABLE, OasisKVAttnBackend, create_oasiskv_backend
from .oasiskv_coordinator import OasisKVCoordinator, batched_delta_select
from .oasiskv_memory_pool import (
    OasisMHATokenToKVPool,
    OasisSWATokenToKVPoolAllocator,
    OasisTokenToKVPoolAllocator,
)

SGLANG_TARGET_SHA = "a3f0bff5babfe18d3862e134449cd8fd11fcb84a"

__all__ = [
    "SGLANG_AVAILABLE",
    "SGLANG_TARGET_SHA",
    "OasisKVAttnBackend",
    "OasisKVCoordinator",
    "OasisMHATokenToKVPool",
    "OasisSWATokenToKVPoolAllocator",
    "OasisTokenToKVPoolAllocator",
    "batched_delta_select",
    "create_oasiskv_backend",
]
