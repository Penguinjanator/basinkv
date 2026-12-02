"""OasisKV <-> vLLM V1 integration package.

Provides two complementary integration modes:
  1. **Zero-fork plugin (`OasisKVConnector`)**: vLLM V1 `KVConnectorBase_V1` backed by
     `OasisPrefixCache` (`OKVP1` 4 KB-aligned checkpoints) + `WHT-INT4` / `INT8` compression.
  2. **Full O(1)-VRAM sparse decode (`OasisVllmAttentionBackend` + `OasisVllmCoordinator`)**:
     vLLM V1 `AttentionBackend` / `AttentionMetadataBuilder` / `AttentionImpl` with
     `SphereIndex` INT4 + async lookahead prefetch + lazy pinned host slabs.

Backend symbols are imported lazily via PEP 562 `__getattr__` so importing
`oasiskv.integrations.vllm.oasiskv_connector` for Mode 1 never imports SGLang or FlashInfer modules.

`pip install basinkv` exposes `register` under the `vllm.general_plugins` entry point, which vLLM
calls in the API server, EngineCore and worker processes:

    [project.entry-points."vllm.general_plugins"]
    oasiskv = "oasiskv.integrations.vllm:register"

`register()` always registers `OasisKVConnector` (Mode 1). It claims vLLM's single
`AttentionBackendEnum.CUSTOM` slot for the Mode 2 backend only when asked to, via
`OASISKV_REGISTER_CUSTOM_BACKEND=1` or `register(register_custom_backend=True)`.
"""

from __future__ import annotations

import importlib
import logging
import os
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

_BACKEND_CLASS_PATH = "oasiskv.integrations.vllm.oasiskv_backend.OasisVllmAttentionBackend"
_CONNECTOR_MODULE_PATH = "oasiskv.integrations.vllm.oasiskv_connector"
_CONNECTOR_NAME = "OasisKVConnector"

CUSTOM_BACKEND_ENV_VAR = "OASISKV_REGISTER_CUSTOM_BACKEND"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Set once this process's KVConnectorFactory.register_connector call has succeeded, so re-entrant
# calls (vLLM loads plugins in several code paths) report the same status.
_connector_registered_here = False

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


def _custom_backend_requested(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(CUSTOM_BACKEND_ENV_VAR, "").strip().lower() in _TRUTHY


def register(register_custom_backend: bool | None = None) -> dict[str, Any]:
    """Re-entrant vLLM plugin hook for the `vllm.general_plugins` entry point (M9).

    Always registers `OasisKVConnector` with vLLM V1's `KVConnectorFactory` (Mode 1). Registers
    `OasisVllmAttentionBackend` under `AttentionBackendEnum.CUSTOM` (Mode 2) only when
    `register_custom_backend=True` or `OASISKV_REGISTER_CUSTOM_BACKEND=1`, so Mode 1 users never
    take vLLM's single CUSTOM slot from another plugin.

    Never raises on upstream vLLM API drift, so server startup is never blocked. Returned keys:
      registered: True only when `KVConnectorFactory.register_connector` succeeded in this process.
      reason: why `registered` is False (e.g. vLLM is not installed), else None.
      attention_backend_registered: True only when `register_backend(CUSTOM, ...)` succeeded.
    """
    global _connector_registered_here

    want_custom = _custom_backend_requested(register_custom_backend)
    status: dict[str, Any] = {
        "registered": False,
        "reason": None,
        "vllm_available": VLLM_AVAILABLE,
        "kv_connector_registered": False,
        "attention_backend_requested": want_custom,
        "attention_backend_registered": False,
        "attention_backend_reason": None if want_custom else f"opt-in: set {CUSTOM_BACKEND_ENV_VAR}=1",
    }

    # 1. Mode 1: `OasisKVConnector` in vLLM V1's KVConnectorFactory (always).
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    except ImportError as exc:
        LOCAL_VLLM_REGISTRY[_CONNECTOR_NAME] = f"{_CONNECTOR_MODULE_PATH}.{_CONNECTOR_NAME}"
        status["reason"] = f"vllm is not installed (or lacks KVConnectorFactory): {exc}"
    else:
        try:
            registry = getattr(KVConnectorFactory, "_registry", {})
            if _CONNECTOR_NAME not in registry:
                # vLLM raises on duplicate names, hence the membership check.
                KVConnectorFactory.register_connector(_CONNECTOR_NAME, _CONNECTOR_MODULE_PATH, _CONNECTOR_NAME)
                _connector_registered_here = True
                logger.info("Registered OasisKV vLLM V1 KVConnector: %s -> %s", _CONNECTOR_NAME, _CONNECTOR_MODULE_PATH)
            if _connector_registered_here:
                status["kv_connector_registered"] = True
            else:
                status["reason"] = (
                    f"{_CONNECTOR_NAME!r} was already registered in KVConnectorFactory by another package"
                )
                logger.warning("Not registering OasisKV connector: %s", status["reason"])
        except Exception as exc:
            status["reason"] = f"KVConnectorFactory.register_connector failed (vLLM API mismatch?): {exc}"
            logger.warning("Skipping OasisKV vLLM KVConnector registration: %s", status["reason"])
    status["registered"] = status["kv_connector_registered"]

    # 2. Mode 2: `OasisVllmAttentionBackend` under `AttentionBackendEnum.CUSTOM` (opt-in only).
    if want_custom:
        try:
            from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
        except ImportError as exc:
            LOCAL_VLLM_REGISTRY["CUSTOM"] = _BACKEND_CLASS_PATH
            status["attention_backend_reason"] = f"vllm attention backend registry unavailable: {exc}"
        else:
            try:
                register_backend(AttentionBackendEnum.CUSTOM, _BACKEND_CLASS_PATH)
                status["attention_backend_registered"] = True
                status["attention_backend_reason"] = None
                logger.info("Registered OasisKV vLLM V1 attention backend: CUSTOM -> %s", _BACKEND_CLASS_PATH)
            except Exception as exc:
                status["attention_backend_reason"] = f"register_backend(CUSTOM) failed (vLLM API mismatch?): {exc}"
                logger.warning("Skipping OasisKV vLLM attention backend registration: %s", exc)

    return status


__all__ = [
    "AttentionCGSupport",
    "AttentionType",
    "CUSTOM_BACKEND_ENV_VAR",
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
