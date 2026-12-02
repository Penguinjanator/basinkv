"""OASISKV_REPO_SHIM: repo-only back-compat package for `oasiskv.integrations.vllm`.

The implementation lives in `src/oasiskv/integrations/vllm/` and ships in the wheel as `oasiskv.integrations.vllm`. This package
is not packaged; it keeps source-checkout imports such as `from integrations.vllm import ...` working.
Each submodule here aliases itself to the matching `oasiskv.integrations.vllm.*` module, and attribute lookups
on this package are delegated to `oasiskv.integrations.vllm`.
"""

import importlib as _importlib
import importlib.util as _importlib_util
import sys as _sys
from pathlib import Path as _Path

if _importlib_util.find_spec("oasiskv") is None:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

_real = _importlib.import_module("oasiskv.integrations.vllm")
__all__ = list(getattr(_real, "__all__", ()))


def __getattr__(name):
    return getattr(_real, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_real)))
