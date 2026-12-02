"""OASISKV_REPO_SHIM: repo-only back-compat alias for `oasiskv.integrations.vllm.oasiskv_connector`.

The implementation lives in `src/oasiskv/integrations/vllm/oasiskv_connector.py` and ships in the wheel as `oasiskv.integrations.vllm.oasiskv_connector`. This file is
not packaged; it keeps source-checkout imports such as `integrations.vllm.oasiskv_connector` working. It replaces itself
in `sys.modules` with the real module, so classes, private names and monkeypatches stay shared.
"""

import importlib as _importlib
import importlib.util as _importlib_util
import sys as _sys
from pathlib import Path as _Path

if _importlib_util.find_spec("oasiskv") is None:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

_sys.modules[__name__] = _importlib.import_module("oasiskv.integrations.vllm.oasiskv_connector")
