"""Packaging gates for `pip install basinkv` (vLLM V1 plugin) plus ROCm and SGLang-installer guards.

The wheel tests build a real wheel from `pyproject.toml` with the environment's setuptools
(offline, no build isolation), install it into a throwaway target dir without dependencies,
and drive it from `python -I` outside the repo, so nothing from the source tree can leak in.
They skip only when this checkout's `pyproject.toml` is not the `basinkv` distribution
(the `customchip-v1` research mirror).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(SRC), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ENTRY_POINT_VALUE = "oasiskv.integrations.vllm:register"
CONNECTOR_MODULE = "oasiskv.integrations.vllm.oasiskv_connector"


def _project_name() -> str | None:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        pytest.skip("tomllib unavailable (Python < 3.11)")
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f).get("project", {}).get("name")


def _require_basinkv() -> None:
    name = _project_name()
    if name != "basinkv":
        pytest.skip(f"pyproject.toml is {name!r}, not the basinkv distribution")


# --------------------------------------------------------------------------- wheel build fixtures


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    _require_basinkv()
    pytest.importorskip("setuptools", minversion="77")  # PEP 639 `license = "Apache-2.0"`
    stage = tmp_path_factory.mktemp("basinkv_sdist_stage")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, stage / name)
    # Copy the whole repo layout that could plausibly be picked up (integrations/, tests/, ...)
    # so the exclusion assertions below test `packages.find`, not the staging step.
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build", "dist")
    for name in ("src", "integrations", "tests", "benchmarks", "scripts"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, stage / name, ignore=ignore)
    out = tmp_path_factory.mktemp("basinkv_wheel")
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, setuptools.build_meta as b; print(b.build_wheel(sys.argv[1]))",
            str(out),
        ],
        cwd=stage,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    wheel = out / res.stdout.strip().splitlines()[-1]
    assert wheel.is_file() and wheel.name.startswith("basinkv-") and wheel.name.endswith("-py3-none-any.whl")
    return wheel


@pytest.fixture(scope="module")
def installed_target(wheel_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Equivalent of `pip install --no-deps --target <dir> <wheel>` for a pure-Python wheel."""
    target = tmp_path_factory.mktemp("basinkv_site")
    with zipfile.ZipFile(wheel_path) as zf:
        zf.extractall(target)
    return target


def _run_isolated(target: Path, body: str, extra_env: dict[str, str] | None = None) -> dict:
    """Run `body` under `python -I` from the temp dir with only `target` prepended to sys.path."""
    prelude = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(target)!r})\n"
        "import oasiskv\n"
        f"assert oasiskv.__file__.startswith({str(target)!r}), oasiskv.__file__\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OASISKV_", "PYTHON", "VLLM_"))}
    env.update(extra_env or {})
    res = subprocess.run(
        [sys.executable, "-I", "-c", prelude + body],
        cwd=tempfile.gettempdir(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    return json.loads(res.stdout.strip().splitlines()[-1])


# Installs fake `vllm` modules exposing just the registries `register()` touches.
_FAKE_VLLM = r'''
import enum, types
def _mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
class KVConnectorFactory:
    _registry = {}
    calls = []
    @classmethod
    def register_connector(cls, name, module_path, class_name):
        if name in cls._registry:
            raise ValueError(f"Connector '{name}' is already registered.")
        cls.calls.append((name, module_path, class_name))
        cls._registry[name] = (module_path, class_name)
class AttentionBackendEnum(enum.Enum):
    FLASH_ATTN = "FLASH_ATTN"
    CUSTOM = "CUSTOM"
BACKEND_CALLS = []
def register_backend(backend, class_path):
    BACKEND_CALLS.append((backend.name, class_path))
for _n in ("vllm", "vllm.distributed", "vllm.distributed.kv_transfer",
           "vllm.distributed.kv_transfer.kv_connector", "vllm.v1", "vllm.v1.attention",
           "vllm.v1.attention.backends"):
    _mod(_n)
_mod("vllm.distributed.kv_transfer.kv_connector.factory", KVConnectorFactory=KVConnectorFactory)
_mod("vllm.v1.attention.backends.registry", AttentionBackendEnum=AttentionBackendEnum,
     register_backend=register_backend)
'''

_LOAD_PLUGIN = r'''
from importlib.metadata import entry_points
eps = [e for e in entry_points(group="vllm.general_plugins") if e.dist is not None and e.dist.name == "basinkv"]
assert len(eps) == 1, [(e.name, e.value) for e in eps]
ep = eps[0]
register = ep.load()
'''


# --------------------------------------------------------------------------- wheel tests


def test_wheel_contents_ship_only_oasiskv_namespace(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as zf:
        names = zf.namelist()
        dist_info = next(n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info"))
        top_level = {n.split("/")[0] for n in names if not n.split("/")[0].endswith(".dist-info")}
        metadata = zf.read(f"{dist_info}/METADATA").decode()
        entry_points_txt = zf.read(f"{dist_info}/entry_points.txt").decode()
        py_sources = {n: zf.read(n).decode() for n in names if n.endswith(".py")}

    for required in (
        "oasiskv/__init__.py",
        "oasiskv/integrations/__init__.py",
        "oasiskv/integrations/vllm/__init__.py",
        "oasiskv/integrations/vllm/oasiskv_config.py",
        "oasiskv/integrations/vllm/oasiskv_connector.py",
        "oasiskv/integrations/vllm/oasiskv_backend.py",
        "oasiskv/integrations/sglang/__init__.py",
        "oasiskv/integrations/sglang/oasiskv_memory_pool.py",
        "oasiskv/integrations/sglang/oasiskv_coordinator.py",
        "oasiskv/integrations/sglang/oasiskv_backend.py",
        "oasiskv/integrations/sglang/oasiskv_draft_ring.py",
    ):
        assert required in names, required

    assert top_level == {"oasiskv"}, top_level
    basenames = {Path(n).name for n in names}
    assert "apply_wiring.py" not in basenames
    assert "apply_llamacpp_wiring.py" not in basenames
    for forbidden_prefix in ("integrations/", "tests/", "benchmarks/", "scripts/"):
        assert not [n for n in names if n.startswith(forbidden_prefix)], forbidden_prefix
    assert not [n for n in names if "llamacpp" in n]
    assert not [n for n, text in py_sources.items() if "OASISKV_REPO_SHIM" in text], "repo shim leaked"
    # No leftover legacy top-level imports inside the shipped package.
    legacy = [n for n, text in py_sources.items() if "from integrations." in text or "import integrations." in text]
    assert not legacy, legacy

    assert "License-Expression: Apache-2.0" in metadata
    assert "Requires-Python: >=3.10" in metadata
    assert "Provides-Extra: vllm" in metadata
    requires = [ln for ln in metadata.splitlines() if ln.startswith("Requires-Dist:")]
    assert any(ln.startswith("Requires-Dist: torch>=2.4") for ln in requires), requires
    hard_vllm = [ln for ln in requires if ln.startswith("Requires-Dist: vllm") and "extra ==" not in ln]
    assert not hard_vllm, hard_vllm
    assert "[vllm.general_plugins]" in entry_points_txt
    assert f"oasiskv = {ENTRY_POINT_VALUE}" in entry_points_txt


def test_installed_wheel_entry_point_resolves_outside_repo(installed_target: Path) -> None:
    out = _run_isolated(
        installed_target,
        _LOAD_PLUGIN
        + r'''
import oasiskv.integrations.vllm as plugin
assert register is plugin.register
status = register()
print(json.dumps({"name": ep.name, "value": ep.value, "status": status,
                  "local": dict(plugin.LOCAL_VLLM_REGISTRY),
                  "has_sglang": any(m.startswith("oasiskv.integrations.sglang") for m in sys.modules),
                  "has_backend": "oasiskv.integrations.vllm.oasiskv_backend" in sys.modules,
                  "connector_file": sys.modules["oasiskv.integrations.vllm.oasiskv_connector"].__file__}))
''',
    )
    assert out["name"] == "oasiskv"
    assert out["value"] == ENTRY_POINT_VALUE
    assert out["connector_file"].startswith(str(installed_target))
    status = out["status"]
    # No vLLM in this environment: registration must be reported honestly.
    assert status["vllm_available"] is False
    assert status["registered"] is False
    assert status["kv_connector_registered"] is False
    assert "vllm is not installed" in status["reason"]
    assert status["attention_backend_registered"] is False
    assert out["local"] == {"OasisKVConnector": f"{CONNECTOR_MODULE}.OasisKVConnector"}
    # Mode 1 plugin load stays decoupled from Mode 2 SGLang/FlashInfer code (L4).
    assert out["has_sglang"] is False and out["has_backend"] is False


_MOCKED_REGISTER = (
    _LOAD_PLUGIN
    + _FAKE_VLLM
    + r'''
s1 = register()
s2 = register()
print(json.dumps({"s1": s1, "s2": s2, "connector_calls": KVConnectorFactory.calls,
                  "backend_calls": BACKEND_CALLS}))
'''
)


def test_installed_wheel_registers_only_connector_by_default(installed_target: Path) -> None:
    out = _run_isolated(installed_target, _MOCKED_REGISTER)
    assert out["connector_calls"] == [["OasisKVConnector", CONNECTOR_MODULE, "OasisKVConnector"]]
    assert out["backend_calls"] == [], "CUSTOM backend slot must be opt-in"
    for s in (out["s1"], out["s2"]):  # re-entrant: second call reports the same success
        assert s["registered"] is True and s["kv_connector_registered"] is True and s["reason"] is None
        assert s["attention_backend_requested"] is False
        assert s["attention_backend_registered"] is False


def test_installed_wheel_custom_backend_opt_in_env(installed_target: Path) -> None:
    out = _run_isolated(installed_target, _MOCKED_REGISTER, {"OASISKV_REGISTER_CUSTOM_BACKEND": "1"})
    assert out["connector_calls"] == [["OasisKVConnector", CONNECTOR_MODULE, "OasisKVConnector"]]
    expected = ["CUSTOM", "oasiskv.integrations.vllm.oasiskv_backend.OasisVllmAttentionBackend"]
    assert out["backend_calls"] == [expected, expected]
    assert out["s1"]["registered"] is True
    assert out["s1"]["attention_backend_registered"] is True


def test_installed_wheel_reports_connector_failure(installed_target: Path) -> None:
    body = (
        _LOAD_PLUGIN
        + _FAKE_VLLM
        + r'''
def _boom(*a, **k):
    raise TypeError("register_connector() signature changed")
KVConnectorFactory.register_connector = classmethod(_boom)
print(json.dumps(register()))
'''
    )
    status = _run_isolated(installed_target, body)
    assert status["registered"] is False
    assert "register_connector failed" in status["reason"]


def test_installed_wheel_wht_cuda_lib_is_none_on_hip(installed_target: Path) -> None:
    out = _run_isolated(
        installed_target,
        r'''
import torch
torch.version.hip = "6.4.0"
torch.cuda.is_available = lambda: True  # pretend a GPU is visible; the HIP guard must win first
from oasiskv.wht_int4_kv import get_wht_kv_cuda_lib
print(json.dumps({"lib": repr(get_wht_kv_cuda_lib(torch.device("cuda", 0)))}))
''',
    )
    assert out["lib"] == "None"


# --------------------------------------------------------------------------- ROCm guards (source tree)


def test_wht_cuda_lib_returns_none_on_hip(monkeypatch: pytest.MonkeyPatch) -> None:
    from oasiskv import wht_int4_kv

    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _no_capability(*_a, **_k):
        raise AssertionError("HIP guard must return before querying device capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _no_capability)
    assert wht_int4_kv.get_wht_kv_cuda_lib(torch.device("cuda", 0)) is None


def test_cuda_only_jit_loaders_fail_clearly_on_hip(monkeypatch: pytest.MonkeyPatch) -> None:
    from oasiskv import sphere_index_cuda, uva_gather

    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (9, 0))  # gfx90a lookalike
    monkeypatch.setattr(sphere_index_cuda, "_SPHERE_LIBS", {})
    monkeypatch.setattr(uva_gather, "_UVA_LIB", None)

    def _no_build(*_a, **_k):
        raise AssertionError("must not JIT-build NVIDIA kernels on ROCm")

    import oasiskv._cuda_ext_cache as cache

    monkeypatch.setattr(cache, "build_or_load_cuda_so", _no_build)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        sphere_index_cuda.get_sphere_extension(0)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        uva_gather.get_uva_extension()


# --------------------------------------------------------------------------- SGLang installer sources


@pytest.mark.parametrize("src_arg", [None, "integrations/sglang", "src/oasiskv/integrations/sglang"])
def test_apply_wiring_copies_real_sources_not_shims(tmp_path: Path, src_arg: str | None) -> None:
    """Run apply_wiring.py's file-copy phase (everything before the anchor edits) on a fake checkout."""
    wiring = ROOT / "integrations/sglang/apply_wiring.py"
    text = wiring.read_text()
    copy_phase = text[: text.index("# ---- 1. server args")]
    sg = tmp_path / "sglang" / "python/sglang/srt"
    for sub in ("mem_cache", "managers", "layers/attention"):
        (sg / sub).mkdir(parents=True)
    argv = [str(wiring), str(tmp_path / "sglang")] + ([str(ROOT / src_arg)] if src_arg else [])
    runner = (
        "import sys\n"
        f"sys.argv = {argv!r}\n"
        f"__file__ = {str(wiring)!r}\n"
        f"exec(compile({copy_phase!r}, __file__, 'exec'))\n"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", runner], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr

    real = ROOT / "src/oasiskv/integrations/sglang"
    copied = {
        "oasiskv_memory_pool.py": sg / "mem_cache/oasiskv_memory_pool.py",
        "oasiskv_draft_ring.py": sg / "mem_cache/oasiskv_draft_ring.py",
        "oasiskv_coordinator.py": sg / "managers/oasiskv_coordinator.py",
        "oasiskv_backend.py": sg / "layers/attention/oasiskv_backend.py",
    }
    for name, dst in copied.items():
        out = dst.read_text()
        assert "OASISKV_REPO_SHIM" not in out, name
        assert len(out.splitlines()) > 100, f"{name} looks like a shim, not the runtime module"
        compile(out, str(dst), "exec")
    assert copied["oasiskv_memory_pool.py"].read_text() == (real / "oasiskv_memory_pool.py").read_text()
    assert copied["oasiskv_draft_ring.py"].read_text() == (real / "oasiskv_draft_ring.py").read_text()
    coord = copied["oasiskv_coordinator.py"].read_text()
    assert "from sglang.srt.mem_cache.oasiskv_memory_pool import" in coord
    assert "from .oasiskv_memory_pool import" not in coord
    backend = copied["oasiskv_backend.py"].read_text()
    assert "from sglang.srt.managers.oasiskv_coordinator import" in backend
    assert "from .oasiskv_" not in backend


def test_apply_wiring_refuses_shim_only_source_dir(tmp_path: Path) -> None:
    """A source dir holding only shims (and no real fallback) must fail loudly, never copy shims."""
    fake_repo = tmp_path / "repo"
    shim_dir = fake_repo / "integrations/sglang"
    shim_dir.mkdir(parents=True)
    wiring = shim_dir / "apply_wiring.py"
    shutil.copy2(ROOT / "integrations/sglang/apply_wiring.py", wiring)
    for name in ("oasiskv_memory_pool.py", "oasiskv_draft_ring.py", "oasiskv_coordinator.py", "oasiskv_backend.py"):
        shutil.copy2(ROOT / "integrations/sglang" / name, shim_dir / name)
    (tmp_path / "sglang/python/sglang/srt").mkdir(parents=True)
    res = subprocess.run(
        [sys.executable, "-I", str(wiring), str(tmp_path / "sglang"), str(shim_dir)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "missing OasisKV SGLang source" in res.stderr
    assert not list((tmp_path / "sglang").rglob("oasiskv_*.py"))


def test_source_tree_has_no_installers_under_oasiskv() -> None:
    pkg = ROOT / "src/oasiskv"
    assert not list(pkg.rglob("apply_wiring.py"))
    assert not list(pkg.rglob("apply_llamacpp_wiring.py"))
    for sub in ("vllm", "sglang"):
        assert (pkg / "integrations" / sub / "__init__.py").is_file()
        assert "OASISKV_REPO_SHIM" in (ROOT / "integrations" / sub / "__init__.py").read_text()
