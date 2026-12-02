"""OasisKV <-> vLLM V1 integration package.

Provides two complementary integration modes:
  1. **Zero-fork plugin (`OasisKVConnector`)**: vLLM V1 `KVConnectorBase_V1` backed by
     `OasisPrefixCache` (`OKVP1` 4 KB-aligned checkpoints) + `WHT-INT4` / `INT8` compression.
  2. **Full O(1)-VRAM sparse decode (`OasisVllmAttentionBackend` + `OasisVllmCoordinator`)**:
     vLLM V1 `AttentionBackend` / `AttentionMetadataBuilder` / `AttentionImpl` with
     `SphereIndex` INT4 + async lookahead prefetch + lazy pinned host slabs.

Backend symbols are imported lazily via PEP 562 `__getattr__` so importing
`integrations.vllm.oasiskv_connector` for Mode 1 never imports SGLang or FlashInfer modules.

For automatic plugin discovery, register `register` under `vllm.general_plugins`:

    [project.entry-points."vllm.general_plugins"]
    oasiskv = "integrations.vllm:register"
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from .oasiskv_config import DEFAULT_ENV_VAR, OasisVllmConfig
from .oasiskv_connector import (
    VLLM_KV_CONNECTOR_AVAILABLE,
    KVConnectorRole,
    KVConnectorTransferResults,
    OasisKVConnector,
    OasisKVConnectorMetadata,
    OasisLoadReqMeta,
    OasisSaveReqMeta,
    SupportsHMA,
    clear_shared_connector_caches,
)

logger = logging.getLogger(__name__)

VLLM_AVAILABLE: bool = VLLM_KV_CONNECTOR_AVAILABLE
LOCAL_VLLM_REGISTRY: dict[str, str] = {}

_BACKEND_CLASS_PATH = "integrations.vllm.oasiskv_backend.OasisVllmAttentionBackend"
_CONNECTOR_MODULE_PATH = "integrations.vllm.oasiskv_connector"

_LAZY_BACKEND_EXPORTS = frozenset(
    {
        "AttentionCGSupport",
        "AttentionType",
        "CommonAttentionMetadata",
        "KVBlockTableRemap",
        "OasisVllmAttentionBackend",
        "OasisVllmAttentionImpl",
        "OasisVllmAttentionMetadata",
        "OasisVllmAttentionMetadataBuilder",
        "OasisVllmCoordinator",
        "RequestRegistration",
        "VLLM_ATTN_AVAILABLE",
        "get_active_vllm_coordinator",
        "set_active_vllm_coordinator",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load Mode 2 backend exports so Mode 1 (`oasiskv_connector`) stays decoupled (L4)."""
    if name in _LAZY_BACKEND_EXPORTS:
        mod = importlib.import_module(".oasiskv_backend", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register() -> dict[str, Any]:
    """Re-entrant vLLM plugin registration hook for `vllm.general_plugins` (M9).

    Registers `OasisVllmAttentionBackend` via `AttentionBackendEnum.CUSTOM` and registers
    `OasisKVConnector` in `KVConnectorFactory`. Never raises on upstream vLLM API drift so
    Mode 1 startup always succeeds cleanly.
    """
    status: dict[str, Any] = {
        "vllm_available": VLLM_AVAILABLE,
        "attention_backend_registered": False,
        "kv_connector_registered": False,
    }

    # 1. Register `OasisVllmAttentionBackend` under `AttentionBackendEnum.CUSTOM` (v0.8 - v0.11+).
    try:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

        register_backend(AttentionBackendEnum.CUSTOM, _BACKEND_CLASS_PATH)
        status["attention_backend_registered"] = True
        logger.info("Registered OasisKV vLLM V1 attention backend: CUSTOM -> %s", _BACKEND_CLASS_PATH)
    except ImportError:
        LOCAL_VLLM_REGISTRY["CUSTOM"] = _BACKEND_CLASS_PATH
        status["attention_backend_registered"] = True
    except Exception as exc:
        logger.warning("Skipping OasisKV vLLM attention backend registration due to vLLM API mismatch: %s", exc)

    # 2. Register `OasisKVConnector` with vLLM V1's KVConnectorFactory when present.
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        registry = getattr(KVConnectorFactory, "_registry", {})
        if "OasisKVConnector" not in registry:
            KVConnectorFactory.register_connector(
                "OasisKVConnector",
                _CONNECTOR_MODULE_PATH,
                "OasisKVConnector",
            )
        status["kv_connector_registered"] = True
        logger.info("Registered OasisKV vLLM V1 KVConnector: OasisKVConnector")
    except ImportError:
        LOCAL_VLLM_REGISTRY["OasisKVConnector"] = f"{_CONNECTOR_MODULE_PATH}.OasisKVConnector"
        status["kv_connector_registered"] = True
    except Exception as exc:
        logger.warning("Skipping OasisKV vLLM KVConnector registration due to vLLM API mismatch: %s", exc)

    return status


__all__ = [
    "AttentionCGSupport",
    "AttentionType",
    "CommonAttentionMetadata",
    "DEFAULT_ENV_VAR",
    "KVBlockTableRemap",
    "KVConnectorRole",
    "KVConnectorTransferResults",
    "LOCAL_VLLM_REGISTRY",
    "OasisKVConnector",
    "OasisKVConnectorMetadata",
    "OasisLoadReqMeta",
    "OasisSaveReqMeta",
    "OasisVllmAttentionBackend",
    "OasisVllmAttentionImpl",
    "OasisVllmAttentionMetadata",
    "OasisVllmAttentionMetadataBuilder",
    "OasisVllmConfig",
    "OasisVllmCoordinator",
    "RequestRegistration",
    "SupportsHMA",
    "VLLM_ATTN_AVAILABLE",
    "VLLM_AVAILABLE",
    "VLLM_KV_CONNECTOR_AVAILABLE",
    "clear_shared_connector_caches",
    "get_active_vllm_coordinator",
    "register",
    "set_active_vllm_coordinator",
]
