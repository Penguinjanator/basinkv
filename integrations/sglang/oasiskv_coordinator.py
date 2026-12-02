"""OASISKV_REPO_SHIM: repo-only back-compat alias for `oasiskv.integrations.sglang.oasiskv_coordinator`.

The implementation lives in `src/oasiskv/integrations/sglang/oasiskv_coordinator.py` and ships in the wheel as `oasiskv.integrations.sglang.oasiskv_coordinator`. This file is
not packaged; it keeps source-checkout imports such as `integrations.sglang.oasiskv_coordinator` working. It replaces itself
in `sys.modules` with the real module, so classes, private names and monkeypatches stay shared.
"""

import importlib as _importlib
import importlib.util as _importlib_util
import sys as _sys
from pathlib import Path as _Path

if _importlib_util.find_spec("oasiskv") is None:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

_sys.modules[__name__] = _importlib.import_module("oasiskv.integrations.sglang.oasiskv_coordinator")
