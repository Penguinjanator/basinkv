"""Comprehensive test suite for OasisKV <-> vLLM V1 integration.

Covers:
  1. `OasisVllmConfig` parsing, env+extra overlay, validation, and all `(cache_mode, pcie_quant)` combos.
  2. `OasisKVConnector` (`KVConnectorBase_V1`) full scheduler + worker lifecycle:
     - `off`, `ram`, `nvme` (restart persistence + WHT-INT4 ~2x smaller on disk than INT8), `mixed` (RAM -> NVMe spill)
     - Multi-layer paged KV numerical parity (`none` bit-exact, `int8` & `wht_int4` high cosine) across NHD & HND
     - Sub-prefix matching (divergent suffix hits shared block-aligned prefix)
     - Chunked prefill & cross-process NVMe discovery
  3. `OasisVllmAttentionBackend` + `OasisVllmAttentionMetadataBuilder` + `OasisVllmAttentionImpl` + `OasisVllmCoordinator`:
     - Fresh prefill, chunked prefill (staged & streaming), and prefix-restored 2-chunk suffix prefill parity vs PyTorch SDPA
     - Multi-step decode past `W` resident blocks with `SphereIndex` INT4 + `WHT-INT4` & `INT8` lookahead gather
     - `KVBlockTable` remapping, mixed prefill+decode batches, capture warmup reset, and 0 GPU page / host slab leaks
     - Session spill & restore freeing 100% of GPU pages & host slabs.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parents[1])
_SRC = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from integrations.vllm import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    LOCAL_VLLM_REGISTRY,
    OasisKVConnector,
    OasisKVConnectorMetadata,
    OasisLoadReqMeta,
    OasisSaveReqMeta,
    OasisVllmAttentionBackend,
    OasisVllmAttentionImpl,
    OasisVllmAttentionMetadataBuilder,
    OasisVllmConfig,
    OasisVllmCoordinator,
    SupportsHMA,
    clear_shared_connector_caches,
    register,
    set_active_vllm_coordinator,
)


# ===================================================================== helpers / vLLM V1 fixtures


def _make_fake_vllm_config(
    *,
    num_layers: int = 2,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 16,
    kv_dtype: torch.dtype = torch.float32,
    kv_role: str = "kv_both",
    extra_config: dict[str, Any] | None = None,
    model_id: str = "test-model-v1",
) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_id,
            dtype=kv_dtype,
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hf_config=SimpleNamespace(
                num_hidden_layers=num_layers,
                num_attention_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
            ),
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype="auto",
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OasisKVConnector",
            kv_connector_module_path="integrations.vllm.oasiskv_connector",
            kv_role=kv_role,
            kv_connector_extra_config=dict(extra_config or {}),
        ),
    )


def _make_kv_cache_config(num_layers: int, num_kv_heads: int, head_dim: int, block_size: int) -> Any:
    layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=layer_names,
                kv_cache_spec=SimpleNamespace(
                    num_kv_heads=num_kv_heads,
                    head_size=head_dim,
                    block_size=block_size,
                ),
            )
        ]
    )


def _make_paged_kv_caches(
    *,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    layout: str = "NHD",
) -> dict[str, torch.Tensor]:
    caches: dict[str, torch.Tensor] = {}
    for l in range(num_layers):
        lname = f"model.layers.{l}.self_attn.attn"
        if layout == "NHD":
            caches[lname] = torch.zeros((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype)
        elif layout == "HND":
            caches[lname] = torch.zeros((2, num_blocks, num_kv_heads, block_size, head_dim), dtype=dtype)
        else:
            raise ValueError(layout)
    return caches


def _make_forward_context(kv_caches: dict[str, torch.Tensor]) -> Any:
    return SimpleNamespace(
        no_compile_layers={lname: SimpleNamespace(kv_cache=tensor) for lname, tensor in kv_caches.items()},
        virtual_engine=0,
    )


def _make_cam(
    *,
    req_ids: list[str] | None = None,
    req_idx: Any = None,
    is_prefilling: torch.Tensor | None = None,
    num_reqs_padded: int | None = None,
    **kwargs: Any,
) -> Any:
    """Construct `CommonAttentionMetadata` compatible with both standalone shims and real vLLM 0.34+."""
    import inspect

    sig = inspect.signature(CommonAttentionMetadata.__init__)
    accepted = set(sig.parameters.keys()) - {"self"}
    init_kw = {k: v for k, v in kwargs.items() if k in accepted}
    if "seq_lens_cpu" in accepted and "seq_lens_cpu" not in init_kw and "seq_lens" in kwargs:
        init_kw["seq_lens_cpu"] = kwargs["seq_lens"].cpu()
    if "num_computed_tokens_cpu" in accepted and "num_computed_tokens_cpu" not in init_kw and "seq_lens" in kwargs:
        q_starts = kwargs["query_start_loc_cpu"].tolist()
        s_lens = kwargs["seq_lens"].cpu().tolist()
        n = int(kwargs["num_reqs"])
        init_kw["num_computed_tokens_cpu"] = torch.tensor(
            [int(s_lens[i]) - (int(q_starts[i + 1]) - int(q_starts[i])) for i in range(n)],
            dtype=torch.int32,
        )
    extras = {
        "req_ids": req_ids,
        "req_idx": req_idx,
        "is_prefilling": is_prefilling,
        "num_reqs_padded": num_reqs_padded,
    }
    for k, v in list(extras.items()):
        if k in accepted:
            init_kw[k] = v
            extras.pop(k)
    cam = CommonAttentionMetadata(**init_kw)
    for k, v in extras.items():
        if v is not None:
            setattr(cam, k, v)
    return cam


def _make_request(req_id: str, token_ids: list[int]) -> Any:
    return SimpleNamespace(request_id=req_id, prompt_token_ids=list(token_ids))


def _make_blocks(block_ids: list[int]) -> Any:
    return SimpleNamespace(get_block_ids=lambda: (list(block_ids),))


def _make_sched_output(
    new_reqs: list[tuple[str, list[int], list[int], int, int]] | None = None,
    cached_reqs: list[tuple[str, list[int], int, int]] | None = None,
    finished_req_ids: list[str] | None = None,
) -> Any:
    """Build a vLLM V1-shaped `SchedulerOutput`.

    `new_reqs` items: `(req_id, prompt_token_ids, block_ids, num_computed_tokens, num_scheduled_tokens)`
    `cached_reqs` items: `(req_id, new_block_ids, num_computed_tokens, num_scheduled_tokens)`
    """
    sched_new = []
    num_sched: dict[str, int] = {}
    for req_id, toks, blks, n_comp, n_sched in (new_reqs or []):
        sched_new.append(
            SimpleNamespace(
                req_id=req_id,
                prompt_token_ids=list(toks),
                block_ids=(list(blks),),
                num_computed_tokens=n_comp,
            )
        )
        num_sched[req_id] = n_sched

    cached_obj = None
    if cached_reqs:
        req_ids_c, new_blks_c, n_comp_c = [], [], []
        for req_id, n_blks, n_comp, n_sched in cached_reqs:
            req_ids_c.append(req_id)
            new_blks_c.append((list(n_blks),))
            n_comp_c.append(n_comp)
            num_sched[req_id] = n_sched
        cached_obj = SimpleNamespace(
            req_ids=req_ids_c,
            new_block_ids=new_blks_c,
            num_computed_tokens=n_comp_c,
        )

    return SimpleNamespace(
        scheduled_new_reqs=sched_new,
        scheduled_cached_reqs=cached_obj,
        num_scheduled_tokens=num_sched,
        finished_req_ids=set(finished_req_ids or ()),
    )


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _exact_sdpa_prefill(
    q: torch.Tensor,  # (S, Hq, D)
    k: torch.Tensor,  # (S, H, D)
    v: torch.Tensor,  # (S, H, D)
    scale: float,
) -> torch.Tensor:
    Hq, H = q.shape[1], k.shape[1]
    out = F.scaled_dot_product_attention(
        q.float().transpose(0, 1).unsqueeze(0),
        k.float().transpose(0, 1).unsqueeze(0),
        v.float().transpose(0, 1).unsqueeze(0),
        attn_mask=None,
        is_causal=True,
        scale=scale,
        enable_gqa=(Hq != H),
    )
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


def _run_connector_step(
    sched: OasisKVConnector,
    worker: OasisKVConnector,
    kv_caches: dict[str, torch.Tensor],
    *,
    req_id: str,
    token_ids: list[int],
    block_ids: list[int],
    populate_fn=None,
    num_computed: int = 0,
) -> tuple[int, OasisKVConnectorMetadata]:
    """Execute one complete vLLM V1 scheduler+worker connector lifecycle for a new request."""
    req = _make_request(req_id, token_ids)
    matched, _is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=num_computed)
    matched_i = int(matched or 0)
    sched.update_state_after_alloc(req, _make_blocks(block_ids), num_external_tokens=matched_i)
    effective_computed = num_computed + matched_i
    remaining = len(token_ids) - effective_computed
    sched_out = _make_sched_output(
        new_reqs=[(req_id, token_ids, block_ids, effective_computed, remaining)]
    )
    meta = sched.build_connector_meta(sched_out)

    worker.bind_connector_metadata(meta)
    fwd_ctx = _make_forward_context(kv_caches)
    worker.start_load_kv(fwd_ctx)
    for lname, kv_layer in kv_caches.items():
        worker.wait_for_layer_load(lname)
        if populate_fn is not None:
            populate_fn(lname, kv_layer, matched_i)
        worker.save_kv_layer(lname, kv_layer, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    sched.request_finished(req, block_ids)
    return matched_i, meta


# ===================================================================== 1. Config & Plugin Tests


class TestOasisVllmConfig:
    @pytest.mark.parametrize("cache_mode", ["off", "ram", "nvme", "mixed"])
    @pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
    def test_all_cache_mode_and_pcie_quant_combinations(self, tmp_path, cache_mode, pcie_quant):
        extra: dict[str, Any] = {
            "cache_mode": cache_mode,
            "pcie_quant": pcie_quant,
            "index_quant": "sphere_int4",
            "resident_tokens": 128,
            "sink_blocks": 2,
            "local_blocks": 2,
            "block_size": 16,
            "prefix_cache_min_blocks": 2,
        }
        if cache_mode in ("nvme", "mixed"):
            extra["prefix_cache_dir"] = str(tmp_path / f"cache_{cache_mode}_{pcie_quant}")
            extra["prefix_cache_nvme_gb"] = 1.0
        if cache_mode in ("ram", "mixed"):
            extra["prefix_cache_ram_gb"] = 0.5

        cfg = OasisVllmConfig.from_sources(extra, environ={})
        assert cfg.cache_mode == cache_mode
        assert cfg.pcie_quant == pcie_quant
        assert cfg.resident_blocks == 8
        assert cfg.sparse_slots == 4

        core_cfg = cfg.to_oasis_config(
            num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=64, kv_dtype=torch.bfloat16, batch_size=2
        )
        assert core_cfg.pcie_quant == pcie_quant
        assert core_cfg.index_quant == "sphere_int4"

        pc_cfg = cfg.to_prefix_cache_config()
        if cache_mode == "off":
            assert pc_cfg is None
        else:
            assert pc_cfg is not None
            assert pc_cfg.cache_mode == cache_mode
            if cache_mode == "ram":
                assert pc_cfg.nvme_budget_bytes == 0
                assert pc_cfg.ram_budget_bytes > 0
            elif cache_mode == "nvme":
                assert pc_cfg.ram_budget_bytes == 0
                assert pc_cfg.nvme_budget_bytes > 0
            else:
                assert pc_cfg.ram_budget_bytes > 0
                assert pc_cfg.nvme_budget_bytes > 0

    def test_env_json_and_kv_overlay_precedence(self, tmp_path):
        env_json = json.dumps(
            {
                "resident_tokens": 1024,
                "pcie_quant": "int8",
                "cache_mode": "ram",
                "prefix_cache_ram_gb": 2.0,
                "lazy_host_slabs": False,
            }
        )
        cfg = OasisVllmConfig.from_sources(
            {"pcie_quant": "wht_int4", "prefix_cache_ram_gb": 8.0},
            environ={"OASISKV_VLLM_CONFIG": env_json},
        )
        assert cfg.resident_tokens == 1024
        assert cfg.pcie_quant == "wht_int4"  # extra_config overrides env
        assert cfg.prefix_cache_ram_gb == 8.0
        assert cfg.lazy_host_slabs is False

        # Compact key=value env format + automatic mixed mode when prefix_cache_dir is provided
        nvme_dir = str(tmp_path / "kv_env")
        cfg2 = OasisVllmConfig.from_sources(
            None,
            environ={"OASISKV_VLLM_CONFIG": f"resident_tokens=512,prefix_cache_dir={nvme_dir},lazy_host_slabs=true"},
        )
        assert cfg2.resident_tokens == 512
        assert cfg2.cache_mode == "mixed"
        assert cfg2.prefix_cache_dir == nvme_dir
        assert cfg2.lazy_host_slabs is True

    def test_validation_rejects_bad_configs(self):
        with pytest.raises(ValueError, match="Unknown OasisVllmConfig keys"):
            OasisVllmConfig.from_sources({"bogus_flag": 123}, environ={})
        with pytest.raises(ValueError, match="requires prefix_cache_dir"):
            OasisVllmConfig.from_sources({"cache_mode": "nvme"}, environ={})
        with pytest.raises(ValueError, match="requires prefix_cache_dir"):
            OasisVllmConfig.from_sources({"cache_mode": "mixed"}, environ={})
        with pytest.raises(ValueError, match="prefix_cache_ram_gb > 0"):
            OasisVllmConfig.from_sources({"cache_mode": "ram", "prefix_cache_ram_gb": 0}, environ={})
        with pytest.raises(ValueError, match="multiple of block_size"):
            OasisVllmConfig.from_sources({"resident_tokens": 100, "block_size": 16}, environ={})
        with pytest.raises(ValueError, match="must exceed"):
            OasisVllmConfig.from_sources(
                {"resident_tokens": 128, "block_size": 16, "sink_blocks": 4, "local_blocks": 4},
                environ={},
            )
        with pytest.raises(ValueError, match="power of 2"):
            OasisVllmConfig.from_sources({"lazy_host_slabs": True, "host_chunk_blocks": 12}, environ={})
        with pytest.raises(ValueError, match="Unsupported pcie_quant"):
            OasisVllmConfig.from_sources({"pcie_quant": "fp4"}, environ={})
        with pytest.raises(ValueError, match="head_dim"):
            OasisVllmConfig(pcie_quant="wht_int4").to_oasis_config(
                num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=96
            )

    def test_plugin_register_is_reentrant(self, monkeypatch):
        monkeypatch.delenv("OASISKV_REGISTER_CUSTOM_BACKEND", raising=False)
        LOCAL_VLLM_REGISTRY.pop("CUSTOM", None)
        res1 = register()
        res2 = register()
        assert res2 == res1
        # CUSTOM attention backend is opt-in, so Mode 1 users never take vLLM's single CUSTOM slot.
        assert res1["attention_backend_requested"] is False
        assert res1["attention_backend_registered"] is False
        assert "CUSTOM" not in LOCAL_VLLM_REGISTRY
        if res1["vllm_available"]:
            assert res1["registered"] is True and res1["kv_connector_registered"] is True
        else:
            # Honest status without vLLM: nothing was registered with a real KVConnectorFactory.
            assert res1["registered"] is False and res1["kv_connector_registered"] is False
            assert "vllm is not installed" in res1["reason"]
            assert LOCAL_VLLM_REGISTRY["OasisKVConnector"] == (
                "oasiskv.integrations.vllm.oasiskv_connector.OasisKVConnector"
            )

    def test_legacy_integrations_shim_aliases_real_modules(self):
        """Repo-only `integrations.*` shims must resolve to the very same `oasiskv.integrations.*` objects."""
        import importlib

        import integrations.vllm as legacy_pkg
        import oasiskv.integrations.vllm as real_pkg

        for name in ("oasiskv_config", "oasiskv_connector"):
            legacy = importlib.import_module(f"integrations.vllm.{name}")
            assert legacy is importlib.import_module(f"oasiskv.integrations.vllm.{name}")
        assert legacy_pkg.OasisKVConnector is real_pkg.OasisKVConnector
        assert legacy_pkg.register is real_pkg.register
        assert legacy_pkg.LOCAL_VLLM_REGISTRY is real_pkg.LOCAL_VLLM_REGISTRY

    @pytest.mark.parametrize("prefix", ["integrations", "oasiskv.integrations"])
    def test_connector_import_does_not_pull_sglang_or_backend(self, prefix):
        """L4: importing Mode 1 connector must remain decoupled from Mode 2 SGLang/FlashInfer modules."""
        import subprocess

        code = (
            "import sys; "
            f"import {prefix}.vllm.oasiskv_connector; "
            "bad = [m for m in sys.modules if m.endswith('vllm.oasiskv_backend') "
            "or m.startswith(('integrations.sglang', 'oasiskv.integrations.sglang'))]; "
            "assert not bad, bad"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            env={"PYTHONPATH": f"{_SRC}:{_ROOT}"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


# ===================================================================== 2. KVConnectorBase_V1 Tests


class TestOasisKVConnector:
    def setup_method(self):
        clear_shared_connector_caches()

    def teardown_method(self):
        clear_shared_connector_caches()

    def test_off_mode_is_noop(self, tmp_path):
        extra = {"cache_mode": "off", "prefix_cache_dir": str(tmp_path / "unused"), "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=2, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)

        caches = _make_paged_kv_caches(num_layers=2, num_blocks=16, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)
        toks = list(range(10, 10 + 65))
        matched1, meta1 = _run_connector_step(sched, worker, caches, req_id="r1", token_ids=toks, block_ids=[1, 2, 3, 4, 5])
        assert matched1 == 0
        assert not meta1.loads and not meta1.saves
        matched2, _ = _run_connector_step(sched, worker, caches, req_id="r2", token_ids=toks, block_ids=[6, 7, 8, 9, 10])
        assert matched2 == 0
        assert not (tmp_path / "unused").exists()

    def test_pure_ram_mode_zero_nvme_files(self, tmp_path):
        nvme_dir = tmp_path / "should_stay_empty"
        extra = {
            "cache_mode": "ram",
            "pcie_quant": "wht_int4",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
        }
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.bfloat16, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)

        gen = torch.Generator().manual_seed(42)
        src_kv = {
            lname: torch.randn((2, 4, 16, 2, 64), generator=gen, dtype=torch.bfloat16)
            for lname in caches
        }
        toks = list(range(100, 165))  # 4 full blocks + 1 tail token
        src_blocks = [1, 3, 5, 7, 9]

        def _populate(lname, kv_layer, matched_toks):
            if matched_toks == 0:
                kv_layer[:, src_blocks[:4]] = src_kv[lname]

        matched1, meta1 = _run_connector_step(
            sched, worker, caches, req_id="req-1", token_ids=toks, block_ids=src_blocks, populate_fn=_populate
        )
        assert matched1 == 0
        assert len(meta1.saves) == 1
        assert not nvme_dir.exists()
        st = sched.cache_stats()
        assert st is not None and st.ram_entries == 1 and st.nvme_entries == 0

        # Request 2 hits warm RAM cache and restores into completely different physical blocks.
        dst_blocks = [10, 11, 12, 13, 14]
        matched2, meta2 = _run_connector_step(
            sched, worker, caches, req_id="req-2", token_ids=toks, block_ids=dst_blocks
        )
        assert matched2 == 64
        assert len(meta2.loads) == 1 and meta2.loads[0].tier == "ram"
        for lname, kv_layer in caches.items():
            restored = kv_layer[:, dst_blocks[:4]]
            assert _cosine_sim(restored, src_kv[lname]) > 0.985
        st2 = sched.cache_stats()
        assert st2 is not None and st2.ram_hits >= 1 and st2.nvme_entries == 0
        assert not nvme_dir.exists()

    def test_pure_nvme_mode_persists_across_restart_and_wht_int4_2x_smaller_than_int8(self, tmp_path):
        dir_int8 = tmp_path / "nvme_int8"
        dir_wht4 = tmp_path / "nvme_wht4"
        toks = list(range(500, 500 + 257))  # 16 full blocks + 1 tail token
        block_ids = list(range(1, 18))

        gen = torch.Generator().manual_seed(7)
        # Use D=128, L=4, H=4 so OKVP1 payload dwarfs the 4 KB header and shows true ~2x ratio.
        src_kv = {
            f"model.layers.{l}.self_attn.attn": torch.randn((2, 16, 16, 4, 128), generator=gen, dtype=torch.bfloat16)
            for l in range(4)
        }

        disk_bytes: dict[str, int] = {}
        for quant, nvme_dir in (("int8", dir_int8), ("wht_int4", dir_wht4)):
            clear_shared_connector_caches()
            extra = {
                "cache_mode": "nvme",
                "pcie_quant": quant,
                "prefix_cache_dir": str(nvme_dir),
                "prefix_cache_nvme_gb": 1.0,
                "prefix_cache_ram_gb": 0.0,
                "prefix_cache_min_blocks": 2,
                "prefix_cache_fsync": False,
            }
            vcfg = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=4, head_dim=128, block_size=16,
                kv_dtype=torch.bfloat16, extra_config=extra,
            )
            kv_cfg = _make_kv_cache_config(4, 4, 128, 16)
            sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
            worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
            caches = _make_paged_kv_caches(
                num_layers=4, num_blocks=40, block_size=16, num_kv_heads=4, head_dim=128, dtype=torch.bfloat16
            )

            def _pop(lname, kv_layer, matched_toks):
                if matched_toks == 0:
                    kv_layer[:, block_ids[:16]] = src_kv[lname]

            m1, _ = _run_connector_step(
                sched, worker, caches, req_id=f"save-{quant}", token_ids=toks, block_ids=block_ids, populate_fn=_pop
            )
            assert m1 == 0
            st = sched.cache_stats()
            assert st is not None and st.ram_entries == 0 and st.nvme_entries == 1
            files = list(nvme_dir.glob("*.okvp1"))
            assert len(files) == 1
            disk_bytes[quant] = files[0].stat().st_size

            # Simulate full server restart: wipe process registry & create brand-new connector instances.
            clear_shared_connector_caches()
            sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
            worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
            caches2 = _make_paged_kv_caches(
                num_layers=4, num_blocks=40, block_size=16, num_kv_heads=4, head_dim=128, dtype=torch.bfloat16
            )
            dst_blocks = list(range(20, 37))
            m2, meta2 = _run_connector_step(
                sched2, worker2, caches2, req_id=f"reload-{quant}", token_ids=toks, block_ids=dst_blocks
            )
            assert m2 == 256
            assert len(meta2.loads) == 1 and meta2.loads[0].tier == "nvme"
            st2 = sched2.cache_stats()
            assert st2 is not None and st2.ram_entries == 0 and st2.nvme_hits == 1
            for lname, kv_layer in caches2.items():
                cos = _cosine_sim(kv_layer[:, dst_blocks[:16]], src_kv[lname])
                assert cos > (0.999 if quant == "int8" else 0.985)

        ratio = disk_bytes["int8"] / disk_bytes["wht_int4"]
        assert 1.80 <= ratio <= 2.15, f"Expected WHT-INT4 ~2x smaller than INT8, got {disk_bytes} (ratio={ratio:.2f})"

    def test_mixed_mode_ram_spill_to_nvme_and_restore(self, tmp_path):
        nvme_dir = tmp_path / "mixed_spill"
        # Single 8-block snapshot (L=2, H=2, B=16, D=64, wht_int4) is ~2 * 2 * 2 * 8 * 16 * (32 + 4) = ~36,864 B.
        # Set RAM budget to ~50 KiB so 1 entry fits in RAM, and inserting a 2nd entry spills the 1st to NVMe!
        ram_gb = (50 * 1024) / (1024**3)
        extra = {
            "cache_mode": "mixed",
            "pcie_quant": "wht_int4",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_ram_gb": ram_gb,
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.bfloat16, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=32, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)

        gen = torch.Generator().manual_seed(99)
        src_a = {l: torch.randn((2, 8, 16, 2, 64), generator=gen, dtype=torch.bfloat16) for l in caches}
        src_b = {l: torch.randn((2, 8, 16, 2, 64), generator=gen, dtype=torch.bfloat16) for l in caches}
        toks_a = list(range(1000, 1000 + 129))
        toks_b = list(range(2000, 2000 + 129))

        _run_connector_step(
            sched, worker, caches, req_id="req-a", token_ids=toks_a, block_ids=list(range(1, 10)),
            populate_fn=lambda ln, kv, m: kv[:, 1:9].copy_(src_a[ln]) if m == 0 else None,
        )
        st1 = sched.cache_stats()
        assert st1 is not None and st1.ram_entries == 1 and st1.nvme_entries == 0

        # Inserting prompt B exceeds tight RAM budget -> prompt A spills to NVMe!
        _run_connector_step(
            sched, worker, caches, req_id="req-b", token_ids=toks_b, block_ids=list(range(10, 19)),
            populate_fn=lambda ln, kv, m: kv[:, 10:18].copy_(src_b[ln]) if m == 0 else None,
        )
        st2 = sched.cache_stats()
        assert st2 is not None and st2.ram_entries == 1 and st2.nvme_entries == 1 and st2.spills_to_nvme == 1

        # Request A again -> hits NVMe tier and restores accurately!
        dst_a = list(range(20, 29))
        matched_a, meta_a = _run_connector_step(
            sched, worker, caches, req_id="req-a2", token_ids=toks_a, block_ids=dst_a
        )
        assert matched_a == 128
        assert len(meta_a.loads) == 1 and meta_a.loads[0].tier == "nvme"
        st3 = sched.cache_stats()
        assert st3 is not None and st3.nvme_hits >= 1
        for lname, kv_layer in caches.items():
            assert _cosine_sim(kv_layer[:, dst_a[:8]], src_a[lname]) > 0.985

    @pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
    @pytest.mark.parametrize("layout", ["NHD", "HND"])
    def test_multilayer_paged_kv_numerical_parity(self, pcie_quant, layout):
        extra = {
            "cache_mode": "ram",
            "pcie_quant": pcie_quant,
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
            "kv_layout": layout,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=3, num_q_heads=8, num_kv_heads=2, head_dim=64, block_size=16,
            kv_dtype=torch.float16, extra_config=extra,
        )
        kv_cfg = _make_kv_cache_config(3, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(
            num_layers=3, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float16, layout=layout
        )

        gen = torch.Generator().manual_seed(321)
        shape = (2, 4, 16, 2, 64) if layout == "NHD" else (2, 4, 2, 16, 64)
        src_kv = {ln: torch.randn(shape, generator=gen, dtype=torch.float16) for ln in caches}
        toks = list(range(1, 66))

        def _pop_parity(ln, kv, m):
            if m == 0:
                kv[:, [2, 4, 6, 8]] = src_kv[ln]

        _run_connector_step(
            sched, worker, caches, req_id="r1", token_ids=toks, block_ids=[2, 4, 6, 8, 10],
            populate_fn=_pop_parity,
        )
        dst_blks = [11, 13, 15, 17, 19]
        matched, _ = _run_connector_step(
            sched, worker, caches, req_id="r2", token_ids=toks, block_ids=dst_blks
        )
        assert matched == 64
        for lname, kv_layer in caches.items():
            restored = kv_layer[:, dst_blks[:4]]
            if pcie_quant == "none":
                assert torch.equal(restored, src_kv[lname])
            elif pcie_quant == "int8":
                assert _cosine_sim(restored, src_kv[lname]) > 0.9999
            else:
                assert _cosine_sim(restored, src_kv[lname]) > 0.985

    def test_subprefix_matching_and_cross_process_nvme_discovery(self, tmp_path):
        nvme_dir = tmp_path / "subprefix_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)

        # share_process_cache=False simulates separate vLLM Scheduler & Worker processes sharing only NVMe!
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=24, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)

        gen = torch.Generator().manual_seed(555)
        src_kv = {ln: torch.randn((2, 6, 16, 2, 64), generator=gen, dtype=torch.float32) for ln in caches}
        shared_prefix = list(range(1, 65))  # 4 full blocks = 64 tokens
        prompt_a = shared_prefix + list(range(1000, 1033))  # 6 full blocks + 1 tail = 97 tokens
        prompt_b = shared_prefix + list(range(2000, 2033))  # shares first 4 blocks (64 tokens), diverges after!

        def _pop_a(ln, kv, m):
            if m == 0:
                kv[:, [1, 2, 3, 4, 5, 6]] = src_kv[ln]

        _run_connector_step(
            sched, worker, caches, req_id="a", token_ids=prompt_a, block_ids=[1, 2, 3, 4, 5, 6, 7],
            populate_fn=_pop_a,
        )

        # Scheduler (separate cache instance, NEVER told manually) automatically discovers
        # prompt_a's NVMe file via directory mtime_ns and matches the 64-token shared sub-prefix!
        dst_b = [10, 11, 12, 13, 14, 15, 16]
        matched_b, meta_b = _run_connector_step(
            sched, worker, caches, req_id="b", token_ids=prompt_b, block_ids=dst_b
        )
        assert matched_b == 64
        assert len(meta_b.loads) == 1 and meta_b.loads[0].matched_blocks == 4
        # Also enqueues saving prompt_b's full 6 blocks!
        assert len(meta_b.saves) == 1 and meta_b.saves[0].num_blocks_to_save == 6
        for lname, kv_layer in caches.items():
            assert torch.equal(kv_layer[:, dst_b[:4]], src_kv[lname][:, :4])

        # Also verify partial local-GPU hit (num_computed=32) + external OasisKV hit (32..64):
        # blocks [0, 1] are untouched local GPU blocks; blocks [2, 3] are loaded from OasisKV!
        dst_partial = [17, 18, 19, 20, 21]
        for kv_layer in caches.values():
            kv_layer[:, [17, 18]] = -7.0  # sentinel local GPU prefix blocks
        matched_p, meta_p = _run_connector_step(
            sched, worker, caches, req_id="partial", token_ids=prompt_b, block_ids=dst_partial, num_computed=32
        )
        assert matched_p == 32  # 64 total - 32 already local
        assert len(meta_p.loads) == 1 and meta_p.loads[0].start_block_idx == 2 and meta_p.loads[0].block_ids == [19, 20]
        for lname, kv_layer in caches.items():
            assert torch.all(kv_layer[:, [17, 18]] == -7.0)  # local GPU prefix preserved!
            assert torch.equal(kv_layer[:, [19, 20]], src_kv[lname][:, 2:4])

    def test_chunked_prefill_saves_once_blocks_computed(self):
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)

        toks = list(range(1, 66))  # 65 tokens = 4 full blocks + 1
        req = _make_request("chunked", toks)
        assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
        sched.update_state_after_alloc(req, _make_blocks([1, 2]), 0)

        # Chunk 1: first 32 tokens (2 blocks) — prompt incomplete, so no intermediate save (Opus MEDIUM-2).
        meta1 = sched.build_connector_meta(
            _make_sched_output(new_reqs=[("chunked", toks, [1, 2], 0, 32)])
        )
        assert len(meta1.saves) == 0
        for kv in caches.values():
            kv[:, [1, 2]] = 1.25

        # Chunk 2: remaining 33 tokens (blocks 3, 4, 5 -> prompt complete, saves all 4 full blocks once).
        meta2 = sched.build_connector_meta(
            _make_sched_output(cached_reqs=[("chunked", [3, 4, 5], 32, 33)])
        )
        assert len(meta2.saves) == 1 and meta2.saves[0].num_blocks_to_save == 4
        worker.bind_connector_metadata(meta2)
        for ln, kv in caches.items():
            kv[:, [3, 4]] = 2.5
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        # Verify full 64-token prefix hits AND restores exact 1.25 / 2.5 blocks!
        dst_blks = [10, 11, 12, 13, 14]
        m_hit, _ = _run_connector_step(
            sched, worker, caches, req_id="next", token_ids=toks, block_ids=dst_blks
        )
        assert m_hit == 64
        for kv in caches.values():
            assert torch.all(kv[:, [10, 11]] == 1.25)
            assert torch.all(kv[:, [12, 13]] == 2.5)

    @pytest.mark.parametrize("resume_style", ["flag_list", "resumed_req_ids"])
    def test_preemption_resume_replaces_block_ids_no_kv_poisoning(self, resume_style):
        """H2: resuming a preempted request must REPLACE tracked.block_ids, never extend stale freed blocks."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=24, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)

        toks = list(range(1, 66))  # 65 tokens = 4 full blocks + 1 tail
        # Step 1: start chunked prefill of first 16 tokens on block 1 (below min_blocks=2 -> not saved yet).
        sched.build_connector_meta(_make_sched_output(new_reqs=[("p-req", toks, [1], 0, 16)]))

        # Request is preempted! Block 1 is freed and overwritten with poison (-999.0) by another request.
        for kv in caches.values():
            kv[:, 1] = -999.0

        # Step 2: request resumes from preemption with fresh blocks [5, 6, 7, 8, 9] and computes all 65 tokens.
        cached_kwargs: dict[str, Any] = {
            "req_ids": ["p-req"],
            "new_block_ids": [([5, 6, 7, 8, 9],)],
            "num_computed_tokens": [0],
        }
        if resume_style == "flag_list":
            cached_kwargs["resumed_from_preemption"] = [True]
        else:
            cached_kwargs["resumed_req_ids"] = {"p-req"}
        sched_out2 = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(**cached_kwargs),
            num_scheduled_tokens={"p-req": 65},
            finished_req_ids=set(),
        )
        meta2 = sched.build_connector_meta(sched_out2)
        assert len(meta2.saves) == 1
        assert meta2.saves[0].block_ids == [5, 6, 7, 8], f"Stale block 1 leaked into save: {meta2.saves[0].block_ids}"

        worker.bind_connector_metadata(meta2)
        for ln, kv in caches.items():
            kv[:, [5, 6, 7, 8]] = 7.25
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        # Verify restored prefix has clean 7.25 values and zero -999.0 poison!
        dst_blks = [12, 13, 14, 15, 16]
        m_hit, _ = _run_connector_step(sched, worker, caches, req_id="verify", token_ids=toks, block_ids=dst_blks)
        assert m_hit == 64
        for kv in caches.values():
            assert torch.all(kv[:, [12, 13, 14, 15]] == 7.25)

    def test_get_finished_never_returns_sending_and_gates_async_on_event(self):
        """H1 + M2 + H3: finished_sending is always None; sync loads return None; async loads gate on ev.query()."""
        # Part A: synchronous mode (async_load=False)
        extra_sync = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2, "async_load": False}
        vcfg_s = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra_sync)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched_s = OasisKVConnector(vcfg_s, KVConnectorRole.SCHEDULER, kv_cfg)
        worker_s = OasisKVConnector(vcfg_s, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)

        toks = list(range(1, 66))
        _run_connector_step(
            sched_s, worker_s, caches, req_id="save-sync", token_ids=toks, block_ids=[1, 2, 3, 4, 5],
            populate_fn=lambda ln, kv, m: kv[:, 1:5].fill_(2.0) if m == 0 else None,
        )
        # H1: finished_sending MUST always be None even when finished_req_ids contains the saved req_id!
        assert worker_s.get_finished({"save-sync"}) == (None, None)

        # M2: synchronous load MUST NOT emit finished_recving!
        m_sync, _ = _run_connector_step(sched_s, worker_s, caches, req_id="load-sync", token_ids=toks, block_ids=[6, 7, 8, 9, 10])
        assert m_sync == 64
        assert worker_s.get_finished({"load-sync"}) == (None, None)

        # Part B: asynchronous mode (async_load=True) with fake CUDA completion event gating.
        clear_shared_connector_caches()
        extra_async = dict(extra_sync, async_load=True)
        vcfg_a = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra_async)
        sched_a = OasisKVConnector(vcfg_a, KVConnectorRole.SCHEDULER, kv_cfg)
        worker_a = OasisKVConnector(vcfg_a, KVConnectorRole.WORKER, kv_cfg)
        _run_connector_step(
            sched_a, worker_a, caches, req_id="save-async", token_ids=toks, block_ids=[1, 2, 3, 4, 5],
            populate_fn=lambda ln, kv, m: kv[:, 1:5].fill_(4.0) if m == 0 else None,
        )
        assert worker_a.get_finished({"save-async"}) == (None, None)

        req_a = _make_request("load-async", toks)
        m_a, is_async = sched_a.get_num_new_matched_tokens(req_a, 0)
        assert m_a == 64 and is_async is True
        sched_a.update_state_after_alloc(req_a, _make_blocks([6, 7, 8, 9]), 64)
        # No-forward async load step: req not in scheduled_new_reqs, drained by build_connector_meta!
        meta_a = sched_a.build_connector_meta(_make_sched_output())
        assert len(meta_a.loads) == 1 and meta_a.loads[0].is_async is True

        worker_a.bind_connector_metadata(meta_a)
        worker_a.start_load_kv(_make_forward_context(caches))
        # Simulate an in-flight CUDA event that has NOT completed yet.
        class _FakeEvent:
            def __init__(self) -> None:
                self.done = False
            def query(self) -> bool:
                return self.done

        fake_ev = _FakeEvent()
        worker_a._inflight_async_recvs["load-async"] = (fake_ev, torch.device("cpu"))
        worker_a.wait_for_save()
        worker_a.clear_connector_metadata()

        # Not finished while event.query() is False.
        assert worker_a.get_finished(set()) == (None, None)
        # Once event completes, get_finished reports (None, {"load-async"}) exactly once.
        fake_ev.done = True
        assert worker_a.get_finished(set()) == (None, {"load-async"})
        assert worker_a.get_finished(set()) == (None, None)

    def test_no_forward_async_load_and_failed_load_error_reporting(self):
        """H3: no-forward async load step completes cleanly, and short block allocation reports load errors."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2, "async_load": True}
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)

        toks = list(range(1, 66))
        _run_connector_step(
            sched, worker, caches, req_id="seed", token_ids=toks, block_ids=[1, 2, 3, 4, 5],
            populate_fn=lambda ln, kv, m: kv[:, 1:5].fill_(5.5) if m == 0 else None,
        )

        # 1. No-forward async load step (start_load_kv -> wait_for_save -> get_finished, zero wait_for_layer_load).
        r_ok = _make_request("nf-ok", toks)
        assert sched.get_num_new_matched_tokens(r_ok, 0) == (64, True)
        sched.update_state_after_alloc(r_ok, _make_blocks([6, 7, 8, 9]), 64)
        meta_ok = sched.build_connector_meta(_make_sched_output())
        worker.bind_connector_metadata(meta_ok)
        worker.start_load_kv(_make_forward_context(caches))
        worker.wait_for_save()
        worker.clear_connector_metadata()
        assert worker.get_finished(set()) == (None, {"nf-ok"})
        assert worker.get_block_ids_with_load_errors() == set()
        for kv in caches.values():
            assert torch.all(kv[:, 6:10] == 5.5)

        # 2. Incomplete block allocation (only 2 blocks allocated for 4-block match): must NOT silently drop!
        r_short = _make_request("nf-short", toks)
        assert sched.get_num_new_matched_tokens(r_short, 0) == (64, True)
        sched.update_state_after_alloc(r_short, _make_blocks([11, 12]), 64)
        meta_short = sched.build_connector_meta(_make_sched_output())
        assert len(meta_short.loads) == 1 and meta_short.loads[0].failed is True
        worker.bind_connector_metadata(meta_short)
        worker.start_load_kv(_make_forward_context(caches))
        worker.wait_for_save()
        worker.clear_connector_metadata()
        assert worker.get_block_ids_with_load_errors() == {11, 12}
        assert worker.get_finished(set()) == (None, {"nf-short"})

    def test_tp_rank_namespace_separation_and_ram_rejection(self, tmp_path):
        """H4: TP>1 ranks have distinct config_sigs & NVMe shards (never overwrite); RAM mode rejected for TP>1."""
        # RAM mode with TP=2 must raise ValueError.
        vcfg_ram_tp2 = _make_fake_vllm_config(
            num_layers=2, num_q_heads=8, num_kv_heads=4, head_dim=64, block_size=16,
            extra_config={"cache_mode": "ram", "prefix_cache_ram_gb": 0.25},
        )
        vcfg_ram_tp2.parallel_config.tensor_parallel_size = 2
        with pytest.raises(ValueError, match="cache_mode='ram'"):
            OasisKVConnector(vcfg_ram_tp2, KVConnectorRole.SCHEDULER)

        # NVMe mode with TP=2: scheduler (rank 0) + worker rank 0 + worker rank 1!
        nvme_root = tmp_path / "tp2_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_root),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_tp_cfg(tp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=2, num_q_heads=8, num_kv_heads=4, head_dim=64, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.tensor_parallel_size = 2
            c.parallel_config.tp_rank = tp_rank
            return c

        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(_make_tp_cfg(0), KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w0 = OasisKVConnector(_make_tp_cfg(0), KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w1 = OasisKVConnector(_make_tp_cfg(1), KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)

        assert w0.config_sig["tp_rank"] == 0 and w0.config_sig["tp_size"] == 2
        assert w1.config_sig["tp_rank"] == 1 and w1.config_sig["tp_size"] == 2
        assert w0._namespace != w1._namespace
        assert w0.prefix_cache.cfg.nvme_dir != w1.prefix_cache.cfg.nvme_dir

        caches0 = _make_paged_kv_caches(num_layers=2, num_blocks=16, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)
        caches1 = _make_paged_kv_caches(num_layers=2, num_blocks=16, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)
        toks = list(range(1, 66))

        # Save prompt across both TP ranks with distinct per-shard tensors (rank0 = 1.5, rank1 = -3.5).
        req1 = _make_request("tp-save", toks)
        assert sched.get_num_new_matched_tokens(req1, 0) == (0, False)
        sched.update_state_after_alloc(req1, _make_blocks([1, 2, 3, 4, 5]), 0)
        meta1 = sched.build_connector_meta(_make_sched_output(new_reqs=[("tp-save", toks, [1, 2, 3, 4, 5], 0, 65)]))

        for worker, caches, fill_val in ((w0, caches0, 1.5), (w1, caches1, -3.5)):
            worker.bind_connector_metadata(meta1)
            for ln, kv in caches.items():
                kv[:, 1:5] = fill_val
                worker.save_kv_layer(ln, kv)
            worker.wait_for_save()
            worker.clear_connector_metadata()

        # Both per-rank NVMe directories have their own distinct .okvp1 file.
        files0 = list((nvme_root / "tp0_pp0").glob("*.okvp1"))
        files1 = list((nvme_root / "tp1_pp0").glob("*.okvp1"))
        assert len(files0) == 1 and len(files1) == 1
        assert files0[0].name != files1[0].name

        # Reload on a new request: scheduler matches rank-0, BOTH rank 0 and rank 1 load their own exact shards!
        req2 = _make_request("tp-load", toks)
        matched, _ = sched.get_num_new_matched_tokens(req2, 0)
        assert matched == 64
        sched.update_state_after_alloc(req2, _make_blocks([8, 9, 10, 11, 12]), 64)
        meta2 = sched.build_connector_meta(_make_sched_output(new_reqs=[("tp-load", toks, [8, 9, 10, 11, 12], 64, 1)]))

        for worker, caches, expected_val in ((w0, caches0, 1.5), (w1, caches1, -3.5)):
            worker.bind_connector_metadata(meta2)
            worker.start_load_kv(_make_forward_context(caches))
            for ln in caches:
                worker.wait_for_layer_load(ln)
            worker.clear_connector_metadata()
            for kv in caches.values():
                assert torch.all(kv[:, 8:12] == expected_val)

    def test_reordered_layers_multigroup_rejection_and_best_effort_save_errors(self):
        """M1 + L1 + M3: layer-name index lookup, multi-group ValueError, and non-crashing wait_for_save."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=2, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.float32, extra_config=extra)
        kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)

        # L1: multi-group KVCacheBlocks / block_ids must raise ValueError instead of silently dropping groups 1..N.
        with pytest.raises(ValueError, match="single-group"):
            sched.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[
                        SimpleNamespace(
                            req_id="mg",
                            prompt_token_ids=list(range(1, 66)),
                            block_ids=([1, 2, 3, 4], [5, 6, 7, 8]),
                            num_computed_tokens=0,
                        )
                    ],
                    scheduled_cached_reqs=None,
                    num_scheduled_tokens={"mg": 65},
                    finished_req_ids=set(),
                )
            )

        # M1: save layers 0 and 1 with distinct values, then load with reversed no_compile_layers order!
        caches = _make_paged_kv_caches(num_layers=2, num_blocks=16, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.float32)
        toks = list(range(1, 66))
        def _pop_distinct(ln, kv, m):
            if m == 0:
                kv[:, 1:5] = 11.0 if ln.endswith(".0.self_attn.attn") else 22.0
        _run_connector_step(sched, worker, caches, req_id="order-save", token_ids=toks, block_ids=[1, 2, 3, 4, 5], populate_fn=_pop_distinct)

        req_r = _make_request("order-load", toks)
        assert sched.get_num_new_matched_tokens(req_r, 0) == (64, False)
        sched.update_state_after_alloc(req_r, _make_blocks([8, 9, 10, 11, 12]), 64)
        meta_r = sched.build_connector_meta(_make_sched_output(new_reqs=[("order-load", toks, [8, 9, 10, 11, 12], 64, 1)]))
        reversed_caches = dict(reversed(list(caches.items())))
        worker.bind_connector_metadata(meta_r)
        worker.start_load_kv(_make_forward_context(reversed_caches))
        worker.clear_connector_metadata()
        assert torch.all(caches["model.layers.0.self_attn.attn"][:, 8:12] == 11.0)
        assert torch.all(caches["model.layers.1.self_attn.attn"][:, 8:12] == 22.0)

        # M3: injecting an OSError in prefix_cache.put_prefix must NOT crash wait_for_save().
        orig_put = worker.prefix_cache.put_prefix
        def _boom(*args, **kwargs):
            raise OSError("simulated disk full")
        worker.prefix_cache.put_prefix = _boom
        try:
            toks2 = list(range(9000, 9065))
            _run_connector_step(sched, worker, caches, req_id="io-err", token_ids=toks2, block_ids=[1, 2, 3, 4, 5])
        finally:
            worker.prefix_cache.put_prefix = orig_put


# ===================================================================== 3. AttentionBackend & Coordinator Tests


def _make_coord_and_impls(
    *,
    num_layers: int = 2,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 16,
    resident_tokens: int = 128,
    sink_blocks: int = 2,
    local_blocks: int = 2,
    transfer_cap_c: int = 2,
    num_gpu_pages: int = 48,
    max_num_seqs: int = 4,
    kv_dtype: torch.dtype = torch.float32,
    pcie_quant: str = "none",
    index_quant: str = "sphere_int4",
    lazy_host_slabs: bool = True,
    streaming_prefill: bool = False,
    cache_mode: str = "ram",
    prefix_cache_dir: str | None = None,
    prefix_cache_min_blocks: int = 2,
) -> tuple[OasisVllmCoordinator, list[OasisVllmAttentionImpl]]:
    ocfg = OasisVllmConfig(
        resident_tokens=resident_tokens,
        sink_blocks=sink_blocks,
        local_blocks=local_blocks,
        transfer_cap_c=transfer_cap_c,
        block_size=block_size,
        max_seq_len=512,
        streaming_prefill=streaming_prefill,
        prefill_tile_tokens=32,
        index_quant=index_quant,
        pcie_quant=pcie_quant,
        lazy_host_slabs=lazy_host_slabs,
        host_chunk_blocks=4,
        cache_mode=cache_mode,
        prefix_cache_dir=prefix_cache_dir,
        prefix_cache_ram_gb=0.25 if cache_mode in ("ram", "mixed") else 0.0,
        prefix_cache_nvme_gb=1.0 if cache_mode in ("nvme", "mixed") else 0.0,
        prefix_cache_min_blocks=prefix_cache_min_blocks,
        prefix_cache_fsync=False,
    )
    coord = OasisVllmCoordinator(
        oasis_vllm_cfg=ocfg,
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_gpu_pages=num_gpu_pages,
        max_num_seqs=max_num_seqs,
        kv_dtype=kv_dtype,
        device="cpu",
    )
    scale = head_dim**-0.5
    impls = [
        OasisVllmAttentionImpl(
            num_heads=num_q_heads,
            head_size=head_dim,
            scale=scale,
            num_kv_heads=num_kv_heads,
            coordinator=coord,
            layer_idx=l,
        )
        for l in range(num_layers)
    ]
    return coord, impls


class TestOasisVllmAttentionBackend:
    def test_backend_metadata_surface(self):
        assert OasisVllmAttentionBackend.get_name() == "CUSTOM"
        assert OasisVllmAttentionBackend.supports_sliding_window() is True
        assert OasisVllmAttentionBackend.get_impl_cls() is OasisVllmAttentionImpl
        assert OasisVllmAttentionBackend.get_builder_cls() is OasisVllmAttentionMetadataBuilder
        assert OasisVllmAttentionBackend.get_kv_cache_shape(64, 16, 4, 128) == (2, 64, 4, 16, 128)
        assert OasisVllmAttentionBackend.is_sparse() is False
        assert OasisVllmAttentionBackend.supports_kv_connector() is False
        assert 64 in OasisVllmAttentionBackend.get_supported_head_sizes()
        assert 256 in OasisVllmAttentionBackend.get_supported_head_sizes()
        assert (
            OasisVllmAttentionMetadataBuilder.get_cudagraph_support(None, None)
            == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        )

    def test_resolve_layer_idx_missing_req_ids_and_uninitialized_row_guards(self):
        """H5 + M6 + M7 + M8: layer_name parsing & strict errors, missing req_ids ValueError,
        uninitialized row guard, and num_reqs_padded + persistent decode buffers."""
        coord, _ = _make_coord_and_impls(num_layers=8, kv_dtype=torch.float32, pcie_quant="none", cache_mode="off")
        impl = OasisVllmAttentionImpl(
            num_heads=8, head_size=64, scale=64**-0.5, num_kv_heads=2, coordinator=coord, layer_idx=None
        )
        # H5: parse layer_name -> 7, prefix -> 3, layer_idx -> 5, and raise on unparseable / None!
        assert impl._resolve_layer_idx(SimpleNamespace(layer_name="model.layers.7.self_attn.attn")) == 7
        assert impl._resolve_layer_idx(SimpleNamespace(prefix="transformer.h.3.attn")) == 3
        assert impl._resolve_layer_idx(SimpleNamespace(layer_idx=5)) == 5
        with pytest.raises(ValueError, match="cannot resolve layer index"):
            impl._resolve_layer_idx(None)
        with pytest.raises(ValueError, match="Cannot parse layer index"):
            impl._resolve_layer_idx(SimpleNamespace(layer_name="unnumbered_attn"))

        # M6: missing req_ids (and unregistered req_idx) MUST raise ValueError, never fabricate req-{i}.
        builder = OasisVllmAttentionMetadataBuilder(
            kv_cache_spec=None, layer_names=["l0"], vllm_config=None, device=torch.device("cpu"), coordinator=coord
        )
        cam_no_ids = _make_cam(
            query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
            seq_lens=torch.tensor([16], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=16,
            max_query_len=16,
            max_seq_len=16,
            block_table_tensor=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.arange(16, dtype=torch.int64),
        )
        with pytest.raises(ValueError, match="requires real request IDs"):
            builder.build(0, cam_no_ids)

        cam_bad_idx = _make_cam(
            query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
            seq_lens=torch.tensor([16], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=16,
            max_query_len=16,
            max_seq_len=16,
            block_table_tensor=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.arange(16, dtype=torch.int64),
            req_idx=[3],
        )
        with pytest.raises(ValueError, match="unregistered row"):
            builder.build(0, cam_bad_idx)

        # M7: uninitialized row with prefix_len > 0 must raise RuntimeError, not silently read zeros.
        reg = coord.register_request("uninit", try_prefix_cache=False)
        bad_meta = coord.prepare_prefill_batch(["uninit"], [32], [16])
        impl0 = OasisVllmAttentionImpl(
            num_heads=8, head_size=64, scale=64**-0.5, num_kv_heads=2, coordinator=coord, layer_idx=0
        )
        with pytest.raises(RuntimeError, match="refusing to silently attend over zeros"):
            impl0.forward(
                None,
                torch.randn((16, 8, 64)),
                torch.randn((16, 2, 64)),
                torch.randn((16, 2, 64)),
                None,
                bad_meta,
                torch.empty((16, 8 * 64)),
            )
        coord.finish_request("uninit", cache_prefix=False)

        # M8: graph-padded num_reqs_padded + persistent decode buffer address stability.
        coord.register_request("pad-req", try_prefix_cache=False)
        meta_p = coord.prepare_prefill_batch(["pad-req"], [0], [32])
        for l in range(8):
            OasisVllmAttentionImpl(
                num_heads=8, head_size=64, scale=64**-0.5, num_kv_heads=2, coordinator=coord, layer_idx=l
            ).forward(
                None, torch.randn((32, 8, 64)), torch.randn((32, 2, 64)), torch.randn((32, 2, 64)),
                None, meta_p, torch.empty((32, 8 * 64)),
            )
        coord.finalize_prefill("pad-req", 32, cache_prefix=False)
        cam_d1 = _make_cam(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([33], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=33,
            block_table_tensor=torch.zeros((1, 8), dtype=torch.int32),
            slot_mapping=torch.tensor([32], dtype=torch.int64),
            is_prefilling=torch.tensor([False], dtype=torch.bool),
            req_ids=["pad-req"],
            num_reqs_padded=4,
        )
        md1 = builder.build(0, cam_d1)
        assert md1.decode_num_reqs == 4
        assert md1.resident_block_table.shape == (4, coord.cfg.resident_blocks)
        ptr1 = md1.resident_block_table.data_ptr()

        cam_d2 = _make_cam(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([34], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=34,
            block_table_tensor=torch.zeros((1, 8), dtype=torch.int32),
            slot_mapping=torch.tensor([33], dtype=torch.int64),
            is_prefilling=torch.tensor([False], dtype=torch.bool),
            req_ids=["pad-req"],
            num_reqs_padded=4,
        )
        md2 = builder.build(0, cam_d2)
        assert md2.resident_block_table.data_ptr() == ptr1
        coord.finish_request("pad-req", cache_prefix=False)

    @pytest.mark.parametrize("streaming_prefill", [False, True])
    def test_fresh_and_chunked_prefill_parity_vs_sdpa(self, streaming_prefill):
        coord, impls = _make_coord_and_impls(
            num_layers=2, kv_dtype=torch.float32, pcie_quant="none",
            index_quant="sphere_int4", streaming_prefill=streaming_prefill, cache_mode="off",
        )
        L, S, Hq, H, D = 2, 96, 8, 2, 64
        scale = D**-0.5
        gen = torch.Generator().manual_seed(101)
        q_all = torch.randn((L, S, Hq, D), generator=gen)
        k_all = torch.randn((L, S, H, D), generator=gen)
        v_all = torch.randn((L, S, H, D), generator=gen)
        ref = [_exact_sdpa_prefill(q_all[l], k_all[l], v_all[l], scale) for l in range(L)]

        # 1. Fresh single-shot prefill
        coord.register_request("fresh", try_prefix_cache=False)
        meta = coord.prepare_prefill_batch(["fresh"], [0], [S])
        for l in range(L):
            out = torch.empty((S, Hq * D))
            impls[l].forward(None, q_all[l], k_all[l], v_all[l], None, meta, out)
            assert torch.allclose(out.view(S, Hq, D), ref[l], atol=1e-5, rtol=1e-5)
        coord.finalize_prefill("fresh", S, cache_prefix=False)
        coord.finish_request("fresh", cache_prefix=False)

        # 2. Chunked prefill (3 chunks: 32 + 32 + 32)
        coord.register_request("chunked", try_prefix_cache=False)
        chunks = [(0, 32), (32, 32), (64, 32)]
        layer_outs = [[] for _ in range(L)]
        for p, e in chunks:
            meta_c = coord.prepare_prefill_batch(["chunked"], [p], [e])
            for l in range(L):
                out_c = torch.empty((e, Hq * D))
                impls[l].forward(
                    None,
                    q_all[l, p : p + e],
                    k_all[l, p : p + e],
                    v_all[l, p : p + e],
                    None,
                    meta_c,
                    out_c,
                )
                layer_outs[l].append(out_c.view(e, Hq, D))
        for l in range(L):
            full_out = torch.cat(layer_outs[l], dim=0)
            assert torch.allclose(full_out, ref[l], atol=1e-5, rtol=1e-5)
        coord.finalize_prefill("chunked", S, cache_prefix=False)
        coord.finish_request("chunked", cache_prefix=False)

        # Zero leaks check
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0

    def test_prefix_restored_two_chunk_suffix_prefill_parity_vs_sdpa(self):
        coord, impls = _make_coord_and_impls(
            num_layers=2, kv_dtype=torch.float32, pcie_quant="none",
            index_quant="sphere_int4", streaming_prefill=False, cache_mode="ram",
            prefix_cache_min_blocks=2,
        )
        L, Hq, H, D = 2, 8, 2, 64
        scale = D**-0.5
        S_prefix = 64
        S_total = 128
        toks_full = list(range(1, S_total + 1))

        gen = torch.Generator().manual_seed(2026)
        q_all = torch.randn((L, S_total, Hq, D), generator=gen)
        k_all = torch.randn((L, S_total, H, D), generator=gen)
        v_all = torch.randn((L, S_total, H, D), generator=gen)
        ref = [_exact_sdpa_prefill(q_all[l], k_all[l], v_all[l], scale) for l in range(L)]

        # Request 1 prefills the 64-token prefix and caches it in OasisPrefixCache.
        coord.register_request("seed", token_ids=toks_full[:S_prefix], try_prefix_cache=False)
        meta1 = coord.prepare_prefill_batch(["seed"], [0], [S_prefix])
        for l in range(L):
            out = torch.empty((S_prefix, Hq * D))
            impls[l].forward(None, q_all[l, :S_prefix], k_all[l, :S_prefix], v_all[l, :S_prefix], None, meta1, out)
        coord.finalize_prefill("seed", S_prefix, token_ids=toks_full[:S_prefix], cache_prefix=True)
        coord.finish_request("seed", cache_prefix=False)

        # Request 2 restores [0, 64) from prefix cache, then prefills suffix [64, 128) in 2 chunks: [64, 96) + [96, 128).
        reg = coord.register_request("suffix-2chunk", token_ids=toks_full, try_prefix_cache=True)
        assert reg.matched_prefix_tokens == S_prefix

        suffix_outs = [[] for _ in range(L)]
        for p, e in ((64, 32), (96, 32)):
            meta_s = coord.prepare_prefill_batch(["suffix-2chunk"], [p], [e])
            for l in range(L):
                out_s = torch.empty((e, Hq * D))
                impls[l].forward(
                    None,
                    q_all[l, p : p + e],
                    k_all[l, p : p + e],
                    v_all[l, p : p + e],
                    None,
                    meta_s,
                    out_s,
                )
                suffix_outs[l].append(out_s.view(e, Hq, D))

        for l in range(L):
            got = torch.cat(suffix_outs[l], dim=0)
            assert torch.allclose(got, ref[l][S_prefix:], atol=1e-5, rtol=1e-5)

        coord.finalize_prefill("suffix-2chunk", S_total, token_ids=toks_full, cache_prefix=False)
        assert coord.pool.seq_lens[reg.row] == S_total
        coord.pool.verify_invariants([reg.row])
        coord.finish_request("suffix-2chunk", cache_prefix=False)
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0

    @pytest.mark.parametrize("pcie_quant", ["int8", "wht_int4"])
    def test_multistep_decode_past_W_with_sphere_index_and_zero_leaks(self, pcie_quant):
        # W = 128 / 16 = 8 resident blocks; prompt = 192 tokens (12 blocks > W) + 24 decode steps -> 216 tokens (14 blocks).
        coord, impls = _make_coord_and_impls(
            num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=64,
            block_size=16, resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
            num_gpu_pages=48, max_num_seqs=4, kv_dtype=torch.bfloat16,
            pcie_quant=pcie_quant, index_quant="sphere_int4", lazy_host_slabs=True, cache_mode="off",
        )
        L, Hq, H, D, W = 2, 8, 2, 64, coord.cfg.resident_blocks
        S_prompt = 192
        n_decode = 24
        gen = torch.Generator().manual_seed(777)

        # Two concurrent requests to exercise batched decode & block-table remapping.
        reqs = ["req-alpha", "req-beta"]
        for rid in reqs:
            coord.register_request(rid, try_prefix_cache=False)

        qp = torch.randn((L, 2 * S_prompt, Hq, D), generator=gen, dtype=torch.bfloat16)
        kp = torch.randn((L, 2 * S_prompt, H, D), generator=gen, dtype=torch.bfloat16)
        vp = torch.randn((L, 2 * S_prompt, H, D), generator=gen, dtype=torch.bfloat16)
        meta_p = coord.prepare_prefill_batch(reqs, [0, 0], [S_prompt, S_prompt])
        for l in range(L):
            out_p = torch.empty((2 * S_prompt, Hq * D), dtype=torch.bfloat16)
            impls[l].forward(None, qp[l], kp[l], vp[l], None, meta_p, out_p)
            assert torch.isfinite(out_p).all()

        for rid in reqs:
            reclaimed = coord.finalize_prefill(rid, S_prompt, cache_prefix=False)
            assert reclaimed == (S_prompt // 16) - W  # 12 staging pages -> keep W=8, reclaim 4!

        # Both requests now hold ONLY W=8 GPU pages each (16 total) despite 192 tokens each.
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages - 2 * W
        assert coord.pool.allocated_host_slabs > 0

        # Drive 24 decode steps (crossing multiple 16-token block boundaries & 64-token host chunk boundaries).
        cur_lens = [S_prompt, S_prompt]
        for step in range(n_decode):
            cur_lens = [x + 1 for x in cur_lens]
            logical_bt = torch.arange(2 * 16, dtype=torch.int32).view(2, 16)
            remap = coord.remap_block_table(reqs, cur_lens, logical_block_table=logical_bt)
            assert remap.resident_block_table.shape == (2, W)
            assert remap.logical_block_table is logical_bt

            meta_d = coord.prepare_decode(reqs, cur_lens, logical_block_table=logical_bt)
            assert meta_d.is_decode is True
            assert meta_d.resident_block_table is not None
            assert meta_d.resident_block_table.shape == (2, W)

            qd = torch.randn((L, 2, Hq, D), generator=gen, dtype=torch.bfloat16)
            kd = torch.randn((L, 2, H, D), generator=gen, dtype=torch.bfloat16)
            vd = torch.randn((L, 2, H, D), generator=gen, dtype=torch.bfloat16)
            for l in range(L):
                out_d = torch.empty((2, Hq * D), dtype=torch.bfloat16)
                impls[l].forward(None, qd[l], kd[l], vd[l], None, meta_d, out_d)
                assert torch.isfinite(out_d).all()

            # Physical GPU pages stayed strictly capped at 2 * W across every decode step!
            assert coord.allocator.phys_available_pages() == coord.pool.num_pages - 2 * W

        rows = [coord.get_row(r) for r in reqs]
        coord.pool.verify_invariants(rows)
        for rid, r in zip(reqs, rows):
            assert coord.pool.seq_lens[r] == S_prompt + n_decode
            assert coord.pool.is_sparse(r)

        # Finish both requests and confirm ZERO GPU page leaks, ZERO logical page leaks, ZERO host slab leaks.
        for rid in reqs:
            coord.finish_request(rid, cache_prefix=False)
        assert coord.active_requests() == []
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert len(coord.allocator.free_logical_pages) == coord.allocator.num_logical_pages
        assert coord.pool.allocated_host_slabs == 0

    def test_builder_mixed_batch_and_cudagraph_capture_warmup_isolation(self):
        coord, impls = _make_coord_and_impls(
            num_layers=2, kv_dtype=torch.float32, pcie_quant="none",
            index_quant="sphere_int4", cache_mode="off",
        )
        set_active_vllm_coordinator(coord)
        try:
            builder = OasisVllmAttentionMetadataBuilder(
                kv_cache_spec=None, layer_names=["l0", "l1"], vllm_config=None, device=torch.device("cpu")
            )
            L, Hq, H, D = 2, 8, 2, 64
            gen = torch.Generator().manual_seed(88)

            # Prefill req-0 via CommonAttentionMetadata + builder.build()
            S0 = 48
            cam_p = _make_cam(
                query_start_loc=torch.tensor([0, S0], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, S0], dtype=torch.int32),
                seq_lens=torch.tensor([S0], dtype=torch.int32),
                num_reqs=1,
                num_actual_tokens=S0,
                max_query_len=S0,
                max_seq_len=S0,
                block_table_tensor=torch.zeros((1, 8), dtype=torch.int32),
                slot_mapping=torch.arange(S0, dtype=torch.int64),
                req_ids=["req-0"],
            )
            meta_p = builder.build(0, cam_p)
            assert not meta_p.is_decode and not meta_p.is_mixed
            for l in range(L):
                q = torch.randn((S0, Hq, D), generator=gen)
                k = torch.randn((S0, H, D), generator=gen)
                v = torch.randn((S0, H, D), generator=gen)
                out = torch.empty((S0, Hq * D))
                impls[l].forward(None, q, k, v, None, meta_p, out)
            coord.finalize_prefill("req-0", S0, cache_prefix=False)

            # Mixed batch: req-0 decodes 1 token (pos 48), req-1 prefills 32 tokens (pos 0..31).
            S1 = 32
            cam_mix = _make_cam(
                query_start_loc=torch.tensor([0, 1, 1 + S1], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 1, 1 + S1], dtype=torch.int32),
                seq_lens=torch.tensor([S0 + 1, S1], dtype=torch.int32),
                num_reqs=2,
                num_actual_tokens=1 + S1,
                max_query_len=S1,
                max_seq_len=S0 + 1,
                block_table_tensor=torch.zeros((2, 8), dtype=torch.int32),
                slot_mapping=torch.arange(1 + S1, dtype=torch.int64),
                is_prefilling=torch.tensor([False, True], dtype=torch.bool),
                req_ids=["req-0", "req-1"],
            )
            meta_mix = builder.build(0, cam_mix)
            assert meta_mix.is_mixed is True
            assert meta_mix.decode_num_reqs == 1
            assert meta_mix.prefill_token_offset == 1
            for l in range(L):
                q = torch.randn((1 + S1, Hq, D), generator=gen)
                k = torch.randn((1 + S1, H, D), generator=gen)
                v = torch.randn((1 + S1, H, D), generator=gen)
                out = torch.empty((1 + S1, Hq * D))
                impls[l].forward(None, q, k, v, None, meta_mix, out)
                assert torch.isfinite(out).all()

            # Capture warmup simulation must NOT mutate live row req-0 or sink page 0.
            row0 = coord.get_row("req-0")
            seq_before = coord.pool.seq_lens[row0]
            k_page0_before = coord.pool.k_buffer[0][0].clone()
            cam_cap = _make_cam(
                query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
                seq_lens=torch.tensor([1, 1], dtype=torch.int32),
                num_reqs=2,
                num_actual_tokens=2,
                max_query_len=1,
                max_seq_len=1,
                block_table_tensor=torch.zeros((2, 8), dtype=torch.int32),
                slot_mapping=torch.zeros((2,), dtype=torch.int64),
            )
            meta_cap = builder.build_for_cudagraph_capture(cam_cap)
            assert meta_cap.in_capture is True
            for l in range(L):
                impls[l].forward(
                    None,
                    torch.randn((2, Hq, D), generator=gen),
                    torch.randn((2, H, D), generator=gen),
                    torch.randn((2, H, D), generator=gen),
                    None,
                    meta_cap,
                    torch.empty((2, Hq * D)),
                )
            coord.on_after_cuda_graph_warmup()
            assert coord.pool.seq_lens[row0] == seq_before
            assert torch.equal(coord.pool.k_buffer[0][0], k_page0_before)

            coord.finish_request("req-0", cache_prefix=False)
            coord.finish_request("req-1", cache_prefix=False)
            assert coord.allocator.phys_available_pages() == coord.pool.num_pages
            assert coord.pool.allocated_host_slabs == 0
        finally:
            set_active_vllm_coordinator(None)

    def test_session_spill_and_restore_frees_100pct_gpu_and_host(self, tmp_path):
        nvme_dir = tmp_path / "session_spill_nvme"
        coord, impls = _make_coord_and_impls(
            num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=64,
            block_size=16, resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
            num_gpu_pages=32, max_num_seqs=4, kv_dtype=torch.bfloat16,
            pcie_quant="wht_int4", index_quant="sphere_int4", lazy_host_slabs=True,
            cache_mode="nvme", prefix_cache_dir=str(nvme_dir),
        )
        L, Hq, H, D, W = 2, 8, 2, 64, coord.cfg.resident_blocks
        S = 165  # non-block-aligned (10 full blocks + 5 tail tokens) > W=8
        gen = torch.Generator().manual_seed(2027)

        reg = coord.register_request("sess-turn1", try_prefix_cache=False)
        meta_p = coord.prepare_prefill_batch(["sess-turn1"], [0], [S])
        for l in range(L):
            impls[l].forward(
                None,
                torch.randn((S, Hq, D), generator=gen, dtype=torch.bfloat16),
                torch.randn((S, H, D), generator=gen, dtype=torch.bfloat16),
                torch.randn((S, H, D), generator=gen, dtype=torch.bfloat16),
                None,
                meta_p,
                torch.empty((S, Hq * D), dtype=torch.bfloat16),
            )
        coord.finalize_prefill("sess-turn1", S, cache_prefix=False)

        # Run 3 decode steps before pausing the session.
        cur_len = S
        for _ in range(3):
            cur_len += 1
            meta_d = coord.prepare_decode(["sess-turn1"], [cur_len])
            for l in range(L):
                impls[l].forward(
                    None,
                    torch.randn((1, Hq, D), generator=gen, dtype=torch.bfloat16),
                    torch.randn((1, H, D), generator=gen, dtype=torch.bfloat16),
                    torch.randn((1, H, D), generator=gen, dtype=torch.bfloat16),
                    None,
                    meta_d,
                    torch.empty((1, Hq * D), dtype=torch.bfloat16),
                )

        # Capture reference decode output for next token BEFORE spill (on a copy of the next Q/K/V).
        q_next = torch.randn((L, 1, Hq, D), generator=gen, dtype=torch.bfloat16)
        k_next = torch.randn((L, 1, H, D), generator=gen, dtype=torch.bfloat16)
        v_next = torch.randn((L, 1, H, D), generator=gen, dtype=torch.bfloat16)

        row_before = coord.get_row("sess-turn1")
        hs_before = coord.pool._hs(row_before)
        g2c_before = coord.pool.gpu_to_cpu[:, hs_before].clone()
        p_before = coord.pool.block_table[row_before, :W].clone()
        k_hot_before = [coord.pool.k_buffer[l][p_before].clone() for l in range(L)]

        assert coord.allocator.phys_available_pages() == coord.pool.num_pages - W
        assert coord.pool.allocated_host_slabs > 0

        # Spill session to NVMe -> 100% of GPU pages, logical pages, and host slabs MUST be freed!
        rec_blob = b"vllm-gdn-state-v1:1234567890"
        okvp_path = coord.spill_session("conv-42", "sess-turn1", recurrent_state=rec_blob)
        assert okvp_path is not None and okvp_path.is_file()
        assert coord.active_requests() == []
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert len(coord.allocator.free_logical_pages) == coord.allocator.num_logical_pages
        assert coord.pool.allocated_host_slabs == 0

        # Restore session on turn 2 -> exact resident GPU pages, page tables, and recurrent state!
        restored = coord.restore_session("conv-42", "sess-turn2", delete_after_restore=True)
        assert restored is not None
        restored_len, restored_blob = restored
        assert restored_len == cur_len
        assert restored_blob == rec_blob
        assert not okvp_path.exists()  # deleted after restore

        row_after = coord.get_row("sess-turn2")
        hs_after = coord.pool._hs(row_after)
        assert torch.equal(coord.pool.gpu_to_cpu[:, hs_after], g2c_before)
        p_after = coord.pool.block_table[row_after, :W]
        for l in range(L):
            assert torch.equal(coord.pool.k_buffer[l][p_after], k_hot_before[l])

        # Continue decoding seamlessly on turn 2!
        meta_d2 = coord.prepare_decode(["sess-turn2"], [cur_len + 1])
        for l in range(L):
            out2 = torch.empty((1, Hq * D), dtype=torch.bfloat16)
            impls[l].forward(None, q_next[l], k_next[l], v_next[l], None, meta_d2, out2)
            assert torch.isfinite(out2).all()

        coord.pool.verify_invariants([row_after])
        coord.finish_request("sess-turn2", cache_prefix=False)
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0


def test_mixed_mode_separate_scheduler_worker_writethrough_and_tmp_preservation(tmp_path):
    """Opus re-check HIGH-1 + MEDIUM-1 regression:
    - In mixed mode with separate scheduler & worker caches (`share_process_cache=False`), worker
      saves write-through to NVMe so the scheduler immediately sees hits on the next request.
    - Runtime `refresh_nvme_index()` never deletes peer processes' in-flight `.*.tmp.*` files.
    """
    clear_shared_connector_caches()
    nvme_dir = tmp_path / "mp_mixed_nvme"
    nvme_dir.mkdir(parents=True, exist_ok=True)
    vcfg = _make_fake_vllm_config(
        num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=64, block_size=16, kv_dtype=torch.bfloat16
    )
    kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
    ocfg = OasisVllmConfig(
        cache_mode="mixed",
        pcie_quant="wht_int4",
        prefix_cache_dir=str(nvme_dir),
        prefix_cache_ram_gb=1.0,
        prefix_cache_nvme_gb=2.0,
        prefix_cache_min_blocks=2,
        prefix_cache_fsync=False,
        persist_nvme=False,  # default False must auto-upgrade to write-through when share_process_cache=False
    )
    sched = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cfg,
        oasis_vllm_config=ocfg,
        share_process_cache=False,
        nvme_rescan_cooldown_s=0.0,
    )
    worker = OasisKVConnector(
        vcfg,
        KVConnectorRole.WORKER,
        kv_cfg,
        oasis_vllm_config=ocfg,
        share_process_cache=False,
        nvme_rescan_cooldown_s=0.0,
    )
    kv_caches = _make_paged_kv_caches(
        num_layers=2, num_blocks=16, block_size=16, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16
    )

    # Plant a peer-process in-flight .tmp file to verify refresh_nvme_index() never unlinks it.
    peer_tmp = nvme_dir / ".peer_inflight.okvp1.tmp.99999.1"
    peer_tmp.write_bytes(b"partial-write")

    toks = [4200 + i for i in range(64)]
    blks = [0, 1, 2, 3]
    req1 = _make_request("mp-req-1", toks)
    m0, _ = sched.get_num_new_matched_tokens(req1, 0)
    assert m0 == 0
    assert peer_tmp.exists(), "runtime NVMe refresh must NOT delete concurrent peer .tmp staging files!"

    sched.update_state_after_alloc(req1, _make_blocks(blks), 0)
    meta = sched.build_connector_meta(
        _make_sched_output(new_reqs=[("mp-req-1", toks, blks, 0, len(toks))])
    )
    assert len(meta.saves) == 1 and meta.saves[0].persist_nvme is True

    worker.bind_connector_metadata(meta)
    for lname, kv in kv_caches.items():
        worker.save_kv_layer(lname, kv, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Separate scheduler process MUST discover the write-through NVMe entry on req2!
    req2 = _make_request("mp-req-2", toks + [9999])
    m1, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert m1 == 64
    assert peer_tmp.exists(), "incremental refresh must still preserve concurrent peer .tmp files!"
    clear_shared_connector_caches()



# ===================================================================== 4. Mode 1 SupportsHMA Tests


class _FakeFullAttentionSpec:
    def __init__(self, num_kv_heads: int, head_size: int, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = block_size
        self.sliding_window = None


class _FakeSlidingWindowSpec:
    def __init__(self, num_kv_heads: int, head_size: int, sliding_window: int, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.sliding_window = sliding_window
        self.block_size = block_size


class _FakeMambaSpec:
    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self.state_shape = (128, 16)


class _FakeMLAAttentionSpec:
    def __init__(self, num_kv_heads: int = 1, head_size: int = 576, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = block_size
        self.use_mla = True


class _FakeChunkedLocalAttentionSpec:
    def __init__(self, num_kv_heads: int = 4, head_size: int = 128, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = block_size
        self.attention_chunk_size = 8192


# Give fake spec classes canonical vLLM-like names for class-name classification checks.
_FakeFullAttentionSpec.__name__ = "FullAttentionSpec"
_FakeSlidingWindowSpec.__name__ = "SlidingWindowSpec"
_FakeMambaSpec.__name__ = "MambaSpec"
_FakeMLAAttentionSpec.__name__ = "MLAAttentionSpec"
_FakeChunkedLocalAttentionSpec.__name__ = "ChunkedLocalAttentionSpec"


def _make_hma_gemma4_kv_cache_config(
    *,
    full_layers: list[str] | None = None,
    swa_layers: list[str] | None = None,
    full_hkv: int = 2,
    full_hd: int = 512,
    swa_hkv: int = 8,
    swa_hd: int = 256,
    swa_window: int = 64,
    full_block_size: int = 16,
    swa_block_size: int = 16,
) -> Any:
    g0_layers = full_layers or ["model.layers.1.self_attn.attn", "model.layers.3.self_attn.attn"]
    g1_layers = swa_layers or ["model.layers.0.self_attn.attn", "model.layers.2.self_attn.attn"]
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=list(g0_layers),
                kv_cache_spec=_FakeFullAttentionSpec(full_hkv, full_hd, full_block_size),
            ),
            SimpleNamespace(
                layer_names=list(g1_layers),
                kv_cache_spec=_FakeSlidingWindowSpec(swa_hkv, swa_hd, swa_window, swa_block_size),
            ),
        ]
    )


def _make_hma_paged_kv_caches(
    kv_cache_config: Any,
    *,
    num_blocks: int,
    dtype: torch.dtype,
    layout: str = "NHD",
) -> dict[str, torch.Tensor]:
    caches: dict[str, torch.Tensor] = {}
    for grp in kv_cache_config.kv_cache_groups:
        spec = grp.kv_cache_spec
        hkv, hd, bs = int(spec.num_kv_heads), int(spec.head_size), int(spec.block_size)
        for lname in grp.layer_names:
            if layout == "NHD":
                caches[lname] = torch.zeros((2, num_blocks, bs, hkv, hd), dtype=dtype)
            else:
                caches[lname] = torch.zeros((2, num_blocks, hkv, bs, hd), dtype=dtype)
    return caches


def _make_hma_blocks(block_ids_by_group: Sequence[Sequence[int]]) -> Any:
    nested = tuple(list(g) for g in block_ids_by_group)
    return SimpleNamespace(get_block_ids=lambda: nested)


def _make_hma_sched_output(
    new_reqs: list[tuple[str, list[int], Sequence[Sequence[int]], int, int]] | None = None,
    finished_req_ids: list[str] | None = None,
) -> Any:
    sched_new = []
    num_sched: dict[str, int] = {}
    for req_id, toks, blks_by_grp, n_comp, n_sched in (new_reqs or []):
        sched_new.append(
            SimpleNamespace(
                req_id=req_id,
                prompt_token_ids=list(toks),
                block_ids=tuple(list(g) for g in blks_by_grp),
                num_computed_tokens=n_comp,
            )
        )
        num_sched[req_id] = n_sched
    return SimpleNamespace(
        scheduled_new_reqs=sched_new,
        scheduled_cached_reqs=None,
        num_scheduled_tokens=num_sched,
        finished_req_ids=set(finished_req_ids or ()),
    )


def _run_hma_connector_step(
    sched: OasisKVConnector,
    worker: OasisKVConnector,
    kv_caches: dict[str, torch.Tensor],
    *,
    req_id: str,
    token_ids: list[int],
    block_ids_by_group: Sequence[Sequence[int]],
    populate_fn=None,
    num_computed: int = 0,
) -> tuple[int, OasisKVConnectorMetadata]:
    req = _make_request(req_id, token_ids)
    matched, _is_async = sched.get_num_new_matched_tokens(req, num_computed_tokens=num_computed)
    matched_i = int(matched or 0)
    sched.update_state_after_alloc(req, _make_hma_blocks(block_ids_by_group), num_external_tokens=matched_i)
    effective_computed = num_computed + matched_i
    remaining = len(token_ids) - effective_computed
    sched_out = _make_hma_sched_output(
        new_reqs=[(req_id, token_ids, block_ids_by_group, effective_computed, remaining)]
    )
    meta = sched.build_connector_meta(sched_out)

    worker.bind_connector_metadata(meta)
    fwd_ctx = _make_forward_context(kv_caches)
    worker.start_load_kv(fwd_ctx)
    for lname, kv_layer in kv_caches.items():
        worker.wait_for_layer_load(lname)
        if populate_fn is not None:
            populate_fn(lname, kv_layer, matched_i)
        worker.save_kv_layer(lname, kv_layer, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    sched.request_finished(req, list(block_ids_by_group[0]))
    return matched_i, meta


class TestOasisKVConnectorHMA:
    def setup_method(self):
        clear_shared_connector_caches()

    def teardown_method(self):
        clear_shared_connector_caches()

    def test_hma_isinstance_and_single_group_backward_compat(self):
        extra = {"cache_mode": "ram", "pcie_quant": "int8", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=2, num_q_heads=8, num_kv_heads=2, head_dim=64, extra_config=extra)
        single_kv_cfg = _make_kv_cache_config(2, 2, 64, 16)
        single_conn = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, single_kv_cfg)
        assert isinstance(single_conn, SupportsHMA)
        assert single_conn.is_hma is False
        assert single_conn.num_groups == 1
        assert single_conn.config_sig["vllm_connector"] == "okvp1_kv_v2"
        assert "hma_group_idx" not in single_conn.config_sig

        hma_kv_cfg = _make_hma_gemma4_kv_cache_config()
        hma_conn = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, hma_kv_cfg)
        assert isinstance(hma_conn, SupportsHMA)
        assert hma_conn.is_hma is True
        assert hma_conn.num_groups == 2
        sigs = hma_conn.group_config_sigs
        assert len(sigs) == 2
        assert sigs[0]["vllm_connector"] == "okvp1_hma_v1"
        assert sigs[0]["hma_group_idx"] == 0 and sigs[0]["hma_group_kind"] == "full" and sigs[0]["head_dim"] == 512
        assert sigs[1]["hma_group_idx"] == 1 and sigs[1]["hma_group_kind"] == "swa" and sigs[1]["head_dim"] == 256
        assert sigs[1]["sliding_window"] == 64
        assert sigs[0]["hma_group_topology"] == sigs[1]["hma_group_topology"]

    @pytest.mark.parametrize("pcie_quant", ["int8", "wht_int4"])
    @pytest.mark.parametrize("cache_mode", ["ram", "nvme", "mixed"])
    def test_hma_dual_geometry_full_plus_swa_roundtrip(self, tmp_path, pcie_quant, cache_mode):
        """Gemma 4-like dual geometry: Group 0 Full (D=512, H_kv=2) + Group 1 SWA (D=256, H_kv=8, W=64)."""
        nvme_dir = tmp_path / f"hma_{cache_mode}_{pcie_quant}"
        extra: dict[str, Any] = {
            "cache_mode": cache_mode,
            "pcie_quant": pcie_quant,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }
        if cache_mode in ("nvme", "mixed"):
            extra["prefix_cache_dir"] = str(nvme_dir)
            extra["prefix_cache_nvme_gb"] = 1.0
        if cache_mode in ("ram", "mixed"):
            extra["prefix_cache_ram_gb"] = 0.5
        if cache_mode == "mixed":
            extra["persist_nvme"] = True

        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.bfloat16, extra_config=extra, model_id="gemma4-hybrid-test",
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, nvme_rescan_cooldown_s=0.0)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, nvme_rescan_cooldown_s=0.0)

        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=40, dtype=torch.bfloat16, layout="NHD")
        # Include an unregistered KV-sharing alias layer to confirm register_kv_caches skips it safely.
        caches_with_alias = dict(caches)
        caches_with_alias["model.layers.99.self_attn.attn"] = caches["model.layers.1.self_attn.attn"]
        worker.register_kv_caches(caches_with_alias)

        gen = torch.Generator().manual_seed(4040)
        src_kv: dict[str, torch.Tensor] = {}
        for grp in kv_cfg.kv_cache_groups:
            hkv, hd = grp.kv_cache_spec.num_kv_heads, grp.kv_cache_spec.head_size
            for ln in grp.layer_names:
                src_kv[ln] = torch.randn((2, 8, 16, hkv, hd), generator=gen, dtype=torch.bfloat16)

        toks = list(range(100, 100 + 129))  # 8 full blocks + 1 tail token
        src_blks_g0 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        src_blks_g1 = [11, 12, 13, 14, 15, 16, 17, 18, 19]
        g0_names = set(kv_cfg.kv_cache_groups[0].layer_names)

        def _pop(lname, kv_layer, m):
            if m == 0 and lname in src_kv:
                blks = src_blks_g0[:8] if lname in g0_names else src_blks_g1[:8]
                kv_layer[:, blks] = src_kv[lname]

        m1, meta1 = _run_hma_connector_step(
            sched, worker, caches_with_alias, req_id="hma-save", token_ids=toks,
            block_ids_by_group=[src_blks_g0, src_blks_g1], populate_fn=_pop,
        )
        assert m1 == 0
        assert len(meta1.saves) == 1
        assert meta1.saves[0].num_blocks_to_save_by_group == [8, 8]

        # Reload into brand-new physical blocks (and across simulated process restart for nvme/mixed!).
        dst_blks_g0 = [21, 22, 23, 24, 25, 26, 27, 28, 29]
        dst_blks_g1 = [31, 32, 33, 34, 35, 36, 37, 38, 39]
        if cache_mode in ("nvme", "mixed"):
            assert len(list((nvme_dir / "g0").glob("*.okvp1"))) == 1
            assert len(list((nvme_dir / "g1").glob("*.okvp1"))) == 1
            clear_shared_connector_caches()
            sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
            worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
            caches2 = _make_hma_paged_kv_caches(kv_cfg, num_blocks=42, dtype=torch.bfloat16, layout="NHD")
            worker2.register_kv_caches(caches2)
        else:
            sched2, worker2, caches2 = sched, worker, caches

        m2, meta2 = _run_hma_connector_step(
            sched2, worker2, caches2, req_id="hma-load", token_ids=toks,
            block_ids_by_group=[dst_blks_g0, dst_blks_g1],
        )
        assert m2 == 128
        assert len(meta2.loads) == 1 and not meta2.loads[0].failed
        expected_cos = 0.999 if pcie_quant == "int8" else 0.985
        for lname, orig in src_kv.items():
            dst_blks = dst_blks_g0[:8] if lname in g0_names else dst_blks_g1[:8]
            cos = _cosine_sim(caches2[lname][:, dst_blks], orig)
            assert cos > expected_cos, f"Layer {lname} cosine {cos:.5f} <= {expected_cos}"

    def test_hma_swa_null_block_safety_and_no_invalid_subprefix_match(self, tmp_path):
        """Null block (block_id == 0) is NEVER clobbered on load and evicted SWA prefixes NEVER falsely sub-prefix match."""
        nvme_dir = tmp_path / "hma_null_blk_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=40, dtype=torch.float32, layout="NHD")

        # Plant sentinel poison in null_block (block_id == 0) across EVERY layer!
        for kv in caches.values():
            kv[:, 0] = -777.0

        gen = torch.Generator().manual_seed(909)
        g0_names = set(kv_cfg.kv_cache_groups[0].layer_names)
        src_full = {ln: torch.randn((2, 8, 16, 2, 512), generator=gen) for ln in g0_names}
        src_swa_live = {
            ln: torch.randn((2, 4, 16, 8, 256), generator=gen)
            for ln in kv_cfg.kv_cache_groups[1].layer_names
        }

        toks_128 = list(range(1000, 1000 + 129))  # 8 blocks + 1 tail
        # Group 0 (Full): all 8 blocks live [1..8].
        # Group 1 (SWA, W=64): blocks 0..3 evicted to null_block (0); blocks 4..7 live [14..17]!
        save_blks_g0 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        save_blks_g1 = [0, 0, 0, 0, 14, 15, 16, 17, 18]

        def _pop_evicted(lname, kv_layer, m):
            if m == 0:
                if lname in src_full:
                    kv_layer[:, save_blks_g0[:8]] = src_full[lname]
                else:
                    kv_layer[:, [14, 15, 16, 17]] = src_swa_live[lname]

        m1, meta1 = _run_hma_connector_step(
            sched, worker, caches, req_id="evicted-save", token_ids=toks_128,
            block_ids_by_group=[save_blks_g0, save_blks_g1], populate_fn=_pop_evicted,
        )
        assert m1 == 0 and len(meta1.saves) == 1

        # 1. Shorter sub-prefix (97 tokens -> needs SWA blocks [2, 6), but blocks 2 & 3 were evicted!): MUST NOT MATCH!
        short_97 = toks_128[:96] + [99999]
        assert sched.get_num_new_matched_tokens(_make_request("sub-97", short_97), 0) == (0, False)
        short_65 = toks_128[:64] + [88888]
        assert sched.get_num_new_matched_tokens(_make_request("sub-65", short_65), 0) == (0, False)

        # 2. Simulate full server restart (cross-process NVMe reload): verify header resident_meta still blocks
        #    invalid shorter sub-prefix AND serves exact 128-token match without clobbering block_id == 0!
        clear_shared_connector_caches()
        sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches2 = _make_hma_paged_kv_caches(kv_cfg, num_blocks=40, dtype=torch.float32, layout="NHD")
        for kv in caches2.values():
            kv[:, 0] = -777.0  # sentinel null block

        assert sched2.get_num_new_matched_tokens(_make_request("sub-97-restart", short_97), 0) == (0, False)

        dst_g0 = [21, 22, 23, 24, 25, 26, 27, 28, 29]
        dst_g1 = [0, 0, 0, 0, 34, 35, 36, 37, 38]
        m2, meta2 = _run_hma_connector_step(
            sched2, worker2, caches2, req_id="exact-reload", token_ids=toks_128,
            block_ids_by_group=[dst_g0, dst_g1],
        )
        assert m2 == 128
        assert len(meta2.loads) == 1 and not meta2.loads[0].failed
        assert worker2.get_block_ids_with_load_errors() == set()

        # Verify null block 0 was NEVER touched on ANY layer!
        for lname, kv in caches2.items():
            assert torch.all(kv[:, 0] == -777.0), f"null_block (block 0) clobbered on layer {lname}!"
        for lname, orig in src_full.items():
            assert torch.equal(caches2[lname][:, dst_g0[:8]], orig)
        for lname, orig in src_swa_live.items():
            assert torch.equal(caches2[lname][:, [34, 35, 36, 37]], orig)

        # 3. Non-null destination block at an evicted SWA index (dst_g1[0] = 30 instead of 0) MUST abort atomically
        #    pre-forward via RuntimeError (sync HMA never emits flat invalid_block_ids in vLLM 0.34.0+).
        bad_req = _make_request("bad-dst", toks_128)
        assert sched2.get_num_new_matched_tokens(bad_req, 0) == (128, False)
        bad_dst_g0 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        bad_dst_g1 = [30, 0, 0, 0, 14, 15, 16, 17, 18]  # block 30 at index 0 was evicted in snapshot!
        for kv in caches2.values():
            kv[:, [1, 2, 3, 4, 5, 6, 7, 8]] = 55.0
            kv[:, [14, 15, 16, 17, 30]] = 55.0
        sched2.update_state_after_alloc(bad_req, _make_hma_blocks([bad_dst_g0, bad_dst_g1]), 128)
        meta_bad = sched2.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("bad-dst", toks_128, [bad_dst_g0, bad_dst_g1], 128, 1)])
        )
        worker2.bind_connector_metadata(meta_bad)
        with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
            worker2.start_load_kv(_make_forward_context(caches2))
        worker2.clear_connector_metadata()
        assert worker2.get_block_ids_with_load_errors() == set()
        assert "bad-dst" in worker2._failed_load_reqs
        # Atomic rollback: Group 0 (Full) blocks MUST remain untouched at sentinel 55.0!
        for lname in g0_names:
            assert torch.all(caches2[lname][:, [1, 2, 3, 4, 5, 6, 7, 8]] == 55.0)

    def test_hma_atomic_rollback_when_one_group_evicted_before_load(self):
        """If Group 1's snapshot disappears before worker load, Group 0 MUST NOT be partially written."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=32, dtype=torch.float32)

        toks = list(range(1, 66))
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed", token_ids=toks,
            block_ids_by_group=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            populate_fn=lambda ln, kv, m: kv[:, 1:10].fill_(3.25) if m == 0 else None,
        )

        # Scheduler matches 64 tokens across both groups.
        req2 = _make_request("evict-race", toks)
        assert sched.get_num_new_matched_tokens(req2, 0) == (64, False)
        dst_g0, dst_g1 = [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]
        sched.update_state_after_alloc(req2, _make_hma_blocks([dst_g0, dst_g1]), 64)
        meta2 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("evict-race", toks, [dst_g0, dst_g1], 64, 1)])
        )

        # Evict Group 1's entry right before worker loads!
        g1_cache = worker._groups[1].prefix_cache
        assert g1_cache is not None
        g1_cache.delete(meta2.loads[0].cache_keys_by_group[1])

        for kv in caches.values():
            kv[:, 11:20] = -42.0
        worker.bind_connector_metadata(meta2)
        with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
            worker.start_load_kv(_make_forward_context(caches))
        worker.clear_connector_metadata()

        assert worker.get_block_ids_with_load_errors() == set()
        assert "evict-race" in worker._failed_load_reqs
        for kv in caches.values():
            assert torch.all(kv[:, 11:20] == -42.0)

    @pytest.mark.parametrize(
        "bad_spec",
        [
            _FakeMambaSpec(),
            _FakeMLAAttentionSpec(),
            _FakeChunkedLocalAttentionSpec(),
            SimpleNamespace(is_recurrent=True, block_size=16),
            SimpleNamespace(num_kv_heads=4, block_size=16),  # missing head_size
        ],
    )
    def test_hma_rejects_mamba_mla_and_recurrent_groups(self, bad_spec):
        """Multi-group models with Mamba/MLA/recurrent/chunked-local specs MUST raise ValueError."""
        extra = {"cache_mode": "ram", "pcie_quant": "int8", "prefix_cache_ram_gb": 0.25}
        vcfg = _make_fake_vllm_config(num_layers=4, num_q_heads=8, num_kv_heads=4, head_dim=128, extra_config=extra)
        bad_kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["model.layers.0.self_attn.attn"],
                    kv_cache_spec=_FakeFullAttentionSpec(4, 128, 16),
                ),
                SimpleNamespace(
                    layer_names=["model.layers.1.mixer"],
                    kv_cache_spec=bad_spec,
                ),
            ]
        )
        with pytest.raises(ValueError, match="not supported yet"):
            OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, bad_kv_cfg)


# ===================================================================== 5. Mode 2 Broad-Model Tests


def _exact_ref_attn(
    q: torch.Tensor,  # (Tq, Hq, D)
    k: torch.Tensor,  # (Tk, H, D)
    v: torch.Tensor,  # (Tk, H, D)
    *,
    scale: float,
    prefix_len: int = 0,
    sliding_window: int | None = None,
    logits_soft_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 dense reference attention supporting GQA, causal, SWA, softcap, and learned sinks."""
    tq, hq, d = q.shape
    tk, hkv, _ = k.shape
    g = hq // hkv
    q_f = q.float().transpose(0, 1)  # (Hq, Tq, D)
    k_f = k.float().transpose(0, 1).repeat_interleave(g, dim=0)  # (Hq, Tk, D)
    v_f = v.float().transpose(0, 1).repeat_interleave(g, dim=0)
    scores = torch.bmm(q_f, k_f.transpose(1, 2)) * float(scale)
    if logits_soft_cap > 0.0:
        scores = logits_soft_cap * torch.tanh(scores / logits_soft_cap)
    q_pos = prefix_len + torch.arange(tq, device=q.device)[:, None]
    k_pos = torch.arange(tk, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & ((q_pos - k_pos) < sliding_window)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        s_col = sinks.float().to(q.device).view(hq, 1, 1).expand(hq, tq, 1)
        m = torch.maximum(scores.amax(dim=-1, keepdim=True), s_col)
        exp_s = torch.exp(scores - m)
        denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(s_col - m)
        probs = exp_s / denom
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.bmm(probs, v_f).transpose(0, 1).to(q.dtype)


class TestOasisVllmBroadModels:
    def test_mode2_d512_gemma4_scale1_prefill_decode_and_fi_scale_sync(self):
        """D=512 + scale=1.0 (Gemma 4 full attention) parity + lazy _fi_sm_scale sync."""
        L, Hq, H, D = 2, 4, 2, 512
        coord, _ = _make_coord_and_impls(
            num_layers=L, num_q_heads=Hq, num_kv_heads=H, head_dim=D,
            block_size=16, resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
            num_gpu_pages=32, max_num_seqs=2, kv_dtype=torch.float32,
            pcie_quant="none", index_quant="sphere_int4", cache_mode="off",
        )
        # Default _fi_sm_scale starts at D**-0.5; Gemma 4 layer uses scale=1.0!
        assert abs(coord._fi_sm_scale - (D**-0.5)) < 1e-6
        impls = [
            OasisVllmAttentionImpl(
                num_heads=Hq, head_size=D, scale=1.0, num_kv_heads=H, coordinator=coord, layer_idx=l
            )
            for l in range(L)
        ]

        S_pre, n_dec = 48, 4
        gen = torch.Generator().manual_seed(4001)
        q_all = torch.randn((L, S_pre + n_dec, Hq, D), generator=gen) * 0.05
        k_all = torch.randn((L, S_pre + n_dec, H, D), generator=gen) * 0.05
        v_all = torch.randn((L, S_pre + n_dec, H, D), generator=gen) * 0.1

        coord.register_request("gemma4", try_prefix_cache=False)
        meta_p = coord.prepare_prefill_batch(["gemma4"], [0], [S_pre])
        for l in range(L):
            out_p = torch.empty((S_pre, Hq * D))
            impls[l].forward(None, q_all[l, :S_pre], k_all[l, :S_pre], v_all[l, :S_pre], None, meta_p, out_p)
            ref_p = _exact_ref_attn(q_all[l, :S_pre], k_all[l, :S_pre], v_all[l, :S_pre], scale=1.0)
            assert torch.allclose(out_p.view(S_pre, Hq, D), ref_p, atol=1e-4, rtol=1e-4)
        coord.finalize_prefill("gemma4", S_pre, cache_prefix=False)

        for step in range(n_dec):
            pos = S_pre + step
            meta_d = coord.prepare_decode(["gemma4"], [pos + 1])
            for l in range(L):
                out_d = torch.empty((1, Hq * D))
                impls[l].forward(
                    None, q_all[l, pos : pos + 1], k_all[l, pos : pos + 1], v_all[l, pos : pos + 1],
                    None, meta_d, out_d,
                )
                ref_d = _exact_ref_attn(
                    q_all[l, pos : pos + 1], k_all[l, : pos + 1], v_all[l, : pos + 1],
                    scale=1.0, prefix_len=pos,
                )
                assert torch.allclose(out_d.view(1, Hq, D), ref_d, atol=1e-4, rtol=1e-4)

        # Verify lazy _fi_sm_scale synced to Gemma 4's scale=1.0!
        assert abs(coord._fi_sm_scale - 1.0) < 1e-6

        coord.finish_request("gemma4", cache_prefix=False)
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0

    @pytest.mark.parametrize("streaming_prefill", [False, True])
    def test_mode2_logits_soft_cap_and_learned_sinks_parity(self, streaming_prefill):
        """Gemma 2 logits_soft_cap + gpt-oss learned sinks exact parity across prefill, chunked prefill, and decode."""
        L, Hq, H, D = 2, 8, 2, 64
        scale = D**-0.5
        cap = 30.0
        coord, _ = _make_coord_and_impls(
            num_layers=L, num_q_heads=Hq, num_kv_heads=H, head_dim=D,
            block_size=16, resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
            num_gpu_pages=32, max_num_seqs=2, kv_dtype=torch.float32,
            pcie_quant="none", index_quant="sphere_int4", streaming_prefill=streaming_prefill, cache_mode="off",
        )
        gen = torch.Generator().manual_seed(2028)
        sinks_l0 = torch.randn((Hq,), generator=gen) * 1.5
        sinks_l1 = torch.randn((Hq,), generator=gen) * 1.5

        # Layer 0 receives sinks at __init__; Layer 1 receives sinks via layer.sinks attribute.
        impl0 = OasisVllmAttentionImpl(
            num_heads=Hq, head_size=D, scale=scale, num_kv_heads=H,
            logits_soft_cap=cap, sinks=sinks_l0, coordinator=coord, layer_idx=0,
        )
        impl1 = OasisVllmAttentionImpl(
            num_heads=Hq, head_size=D, scale=scale, num_kv_heads=H,
            logits_soft_cap=cap, coordinator=coord, layer_idx=1,
        )
        layer0 = SimpleNamespace(layer_idx=0)
        layer1 = SimpleNamespace(layer_idx=1, sinks=sinks_l1)

        # Verify unsupported features still raise NotImplementedError.
        with pytest.raises(NotImplementedError, match="ALiBi"):
            OasisVllmAttentionImpl(num_heads=Hq, head_size=D, scale=scale, alibi_slopes=[0.1] * Hq)
        with pytest.raises(NotImplementedError, match="DECODER"):
            OasisVllmAttentionImpl(num_heads=Hq, head_size=D, scale=scale, attn_type=AttentionType.ENCODER)

        S_pre, n_dec = 64, 4
        q_all = torch.randn((L, S_pre + n_dec, Hq, D), generator=gen) * 2.0  # large logits to exercise softcap!
        k_all = torch.randn((L, S_pre + n_dec, H, D), generator=gen) * 2.0
        v_all = torch.randn((L, S_pre + n_dec, H, D), generator=gen)

        # Chunked prefill (2 chunks: 32 + 32)
        coord.register_request("mods-req", try_prefix_cache=False)
        for p, e in ((0, 32), (32, 32)):
            meta_c = coord.prepare_prefill_batch(["mods-req"], [p], [e])
            for l, (impl, lyr, snk) in enumerate(((impl0, layer0, sinks_l0), (impl1, layer1, sinks_l1))):
                out_c = torch.empty((e, Hq * D))
                impl.forward(lyr, q_all[l, p : p + e], k_all[l, p : p + e], v_all[l, p : p + e], None, meta_c, out_c)
                ref_c = _exact_ref_attn(
                    q_all[l, p : p + e], k_all[l, : p + e], v_all[l, : p + e],
                    scale=scale, prefix_len=p, logits_soft_cap=cap, sinks=snk,
                )
                assert torch.allclose(out_c.view(e, Hq, D), ref_c, atol=1e-4, rtol=1e-4)

        if not streaming_prefill:
            coord.finalize_prefill("mods-req", S_pre, cache_prefix=False)
        else:
            coord._req_admitted["mods-req"] = True

        # Decode steps with both logits_soft_cap and learned sinks
        for step in range(n_dec):
            pos = S_pre + step
            meta_d = coord.prepare_decode(["mods-req"], [pos + 1])
            for l, (impl, lyr, snk) in enumerate(((impl0, layer0, sinks_l0), (impl1, layer1, sinks_l1))):
                out_d = torch.empty((1, Hq * D))
                impl.forward(
                    lyr, q_all[l, pos : pos + 1], k_all[l, pos : pos + 1], v_all[l, pos : pos + 1],
                    None, meta_d, out_d,
                )
                ref_d = _exact_ref_attn(
                    q_all[l, pos : pos + 1], k_all[l, : pos + 1], v_all[l, : pos + 1],
                    scale=scale, prefix_len=pos, logits_soft_cap=cap, sinks=snk,
                )
                assert torch.allclose(out_d.view(1, Hq, D), ref_d, atol=1e-4, rtol=1e-4)
        assert abs(coord._fi_logit_cap - cap) < 1e-6

        coord.finish_request("mods-req", cache_prefix=False)
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0

    @pytest.mark.parametrize("swa_layout", ["HND", "NHD"])
    def test_mode2_sparse_layer_id_map_and_swa_layer_exact_parity(self, swa_layout):
        """Sparse global layer_id_map + exact SWA layer on vLLM kv_cache (never touching OasisMHATokenToKVPool)."""
        # Hybrid 6-layer model: global layers {0, 1, 3, 4} are SWA (W_swa=32); global layers {2, 5} are Full!
        Hq, H_full, D_full = 8, 2, 64
        H_swa, D_swa, W_swa, B = 4, 64, 32, 16
        ocfg = OasisVllmConfig(
            resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
            block_size=B, max_seq_len=512, index_quant="sphere_int4", pcie_quant="none",
            lazy_host_slabs=True, host_chunk_blocks=4, cache_mode="off",
        )
        coord = OasisVllmCoordinator(
            oasis_vllm_cfg=ocfg,
            num_layers=2,  # ONLY 2 dense full-attention layers in OasisMHATokenToKVPool!
            num_q_heads=Hq,
            num_kv_heads=H_full,
            head_dim=D_full,
            num_gpu_pages=32,
            max_num_seqs=4,
            kv_dtype=torch.float32,
            device="cpu",
            layer_id_map={2: 0, 5: 1},
        )
        # Validate sparse layer_id_map resolution & out-of-map rejection.
        full_impl = OasisVllmAttentionImpl(
            num_heads=Hq, head_size=D_full, scale=D_full**-0.5, num_kv_heads=H_full, coordinator=coord
        )
        assert full_impl._resolve_layer_idx(SimpleNamespace(layer_name="model.layers.2.self_attn.attn")) == 0
        assert full_impl._resolve_layer_idx(SimpleNamespace(layer_name="model.layers.5.self_attn.attn")) == 1
        with pytest.raises(KeyError, match="layer_id_map"):
            full_impl._resolve_layer_idx(SimpleNamespace(layer_name="model.layers.0.self_attn.attn"))

        gen = torch.Generator().manual_seed(5151)
        swa_sinks = torch.randn((Hq,), generator=gen) * 1.2
        swa_cap = 25.0
        # SWA impl constructed with coordinator=None to prove it NEVER touches OasisMHATokenToKVPool!
        swa_impl = OasisVllmAttentionImpl(
            num_heads=Hq, head_size=D_swa, scale=D_swa**-0.5, num_kv_heads=H_swa,
            sliding_window=W_swa, logits_soft_cap=swa_cap, sinks=swa_sinks, coordinator=None,
        )
        if swa_layout == "HND":
            swa_kv_cache = torch.zeros((2, 32, H_swa, B, D_swa), dtype=torch.float32)
        else:
            swa_kv_cache = torch.zeros((2, 32, B, H_swa, D_swa), dtype=torch.float32)

        builder = OasisVllmAttentionMetadataBuilder(
            kv_cache_spec=None, layer_names=["model.layers.2.self_attn.attn", "model.layers.5.self_attn.attn"],
            vllm_config=None, device=torch.device("cpu"), coordinator=coord,
        )

        # Request A: chunked prefill 48 + 32 = 80 tokens (> W_swa=32), then 16 decode steps -> 96 tokens!
        S_total = 96
        q_swa = torch.randn((S_total, Hq, D_swa), generator=gen)
        k_swa = torch.randn((S_total, H_swa, D_swa), generator=gen)
        v_swa = torch.randn((S_total, H_swa, D_swa), generator=gen)
        q_full = torch.randn((2, S_total, Hq, D_full), generator=gen)
        k_full = torch.randn((2, S_total, H_full, D_full), generator=gen)
        v_full = torch.randn((2, S_total, H_full, D_full), generator=gen)

        # Physical blocks [1..8] for Request A in vLLM's SWA kv_cache
        bt_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32)
        full_layers = [
            SimpleNamespace(layer_name="model.layers.2.self_attn.attn"),
            SimpleNamespace(layer_name="model.layers.5.self_attn.attn"),
        ]

        for p, e in ((0, 48), (48, 32)):
            slots = torch.tensor([int(bt_a[0, pos // B]) * B + (pos % B) for pos in range(p, p + e)], dtype=torch.int64)
            cam = _make_cam(
                query_start_loc=torch.tensor([0, e], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, e], dtype=torch.int32),
                seq_lens=torch.tensor([p + e], dtype=torch.int32),
                num_reqs=1,
                num_actual_tokens=e,
                max_query_len=e,
                max_seq_len=p + e,
                block_table_tensor=bt_a,
                slot_mapping=slots,
                is_prefilling=torch.tensor([True], dtype=torch.bool),
                req_ids=["hybrid-a"],
            )
            meta = builder.build(0, cam)

            # Run SWA layer BEFORE full layers and verify OasisMHATokenToKVPool stays completely untouched!
            pool_k_snap = [kb.clone() for kb in coord.pool.k_buffer]
            out_swa = torch.empty((e, Hq * D_swa))
            swa_impl.forward(None, q_swa[p : p + e], k_swa[p : p + e], v_swa[p : p + e], swa_kv_cache, meta, out_swa)
            for l_i, kb_before in enumerate(pool_k_snap):
                assert torch.equal(coord.pool.k_buffer[l_i], kb_before)

            ref_swa = _exact_ref_attn(
                q_swa[p : p + e], k_swa[: p + e], v_swa[: p + e],
                scale=D_swa**-0.5, prefix_len=p, sliding_window=W_swa,
                logits_soft_cap=swa_cap, sinks=swa_sinks,
            )
            assert torch.allclose(out_swa.view(e, Hq, D_swa), ref_swa, atol=1e-4, rtol=1e-4)

            # Run sparse-mapped Full layers {2 -> 0, 5 -> 1}
            for dense_l, lyr in enumerate(full_layers):
                out_f = torch.empty((e, Hq * D_full))
                full_impl.forward(
                    lyr, q_full[dense_l, p : p + e], k_full[dense_l, p : p + e], v_full[dense_l, p : p + e],
                    None, meta, out_f,
                )
                ref_f = _exact_ref_attn(
                    q_full[dense_l, p : p + e], k_full[dense_l, : p + e], v_full[dense_l, : p + e],
                    scale=D_full**-0.5, prefix_len=p,
                )
                assert torch.allclose(out_f.view(e, Hq, D_full), ref_f, atol=1e-4, rtol=1e-4)

        coord.finalize_prefill("hybrid-a", 80, cache_prefix=False)

        # Decode 16 tokens (80..95) on BOTH SWA (window=32) and sparse-mapped Full layers!
        for pos in range(80, S_total):
            slot = int(bt_a[0, pos // B]) * B + (pos % B)
            cam_d = _make_cam(
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
                seq_lens=torch.tensor([pos + 1], dtype=torch.int32),
                num_reqs=1,
                num_actual_tokens=1,
                max_query_len=1,
                max_seq_len=pos + 1,
                block_table_tensor=bt_a,
                slot_mapping=torch.tensor([slot], dtype=torch.int64),
                is_prefilling=torch.tensor([False], dtype=torch.bool),
                req_ids=["hybrid-a"],
            )
            meta_d = builder.build(0, cam_d)
            out_swa_d = torch.empty((1, Hq * D_swa))
            swa_impl.forward(
                None, q_swa[pos : pos + 1], k_swa[pos : pos + 1], v_swa[pos : pos + 1],
                swa_kv_cache, meta_d, out_swa_d,
            )
            ref_swa_d = _exact_ref_attn(
                q_swa[pos : pos + 1], k_swa[: pos + 1], v_swa[: pos + 1],
                scale=D_swa**-0.5, prefix_len=pos, sliding_window=W_swa,
                logits_soft_cap=swa_cap, sinks=swa_sinks,
            )
            assert torch.allclose(out_swa_d.view(1, Hq, D_swa), ref_swa_d, atol=1e-4, rtol=1e-4)

            for dense_l, lyr in enumerate(full_layers):
                out_f_d = torch.empty((1, Hq * D_full))
                full_impl.forward(
                    lyr, q_full[dense_l, pos : pos + 1], k_full[dense_l, pos : pos + 1], v_full[dense_l, pos : pos + 1],
                    None, meta_d, out_f_d,
                )
                ref_f_d = _exact_ref_attn(
                    q_full[dense_l, pos : pos + 1], k_full[dense_l, : pos + 1], v_full[dense_l, : pos + 1],
                    scale=D_full**-0.5, prefix_len=pos,
                )
                assert torch.allclose(out_f_d.view(1, Hq, D_full), ref_f_d, atol=1e-4, rtol=1e-4)

        # Mixed batch test on SWA + Full: hybrid-a decodes pos=96 while hybrid-b prefills 40 tokens (> W_swa=32)!
        q_a96 = torch.randn((1, Hq, D_swa), generator=gen)
        k_a96 = torch.randn((1, H_swa, D_swa), generator=gen)
        v_a96 = torch.randn((1, H_swa, D_swa), generator=gen)
        S_b = 40
        q_b = torch.randn((S_b, Hq, D_swa), generator=gen)
        k_b = torch.randn((S_b, H_swa, D_swa), generator=gen)
        v_b = torch.randn((S_b, H_swa, D_swa), generator=gen)
        bt_mix = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 0, 0, 0, 0]], dtype=torch.int32)
        slots_mix = torch.tensor(
            [int(bt_mix[0, 96 // B]) * B + (96 % B)]
            + [int(bt_mix[1, pos // B]) * B + (pos % B) for pos in range(S_b)],
            dtype=torch.int64,
        )
        cam_mix = _make_cam(
            query_start_loc=torch.tensor([0, 1, 1 + S_b], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 1 + S_b], dtype=torch.int32),
            seq_lens=torch.tensor([97, S_b], dtype=torch.int32),
            num_reqs=2,
            num_actual_tokens=1 + S_b,
            max_query_len=S_b,
            max_seq_len=97,
            block_table_tensor=bt_mix,
            slot_mapping=slots_mix,
            is_prefilling=torch.tensor([False, True], dtype=torch.bool),
            req_ids=["hybrid-a", "hybrid-b"],
        )
        meta_mix = builder.build(0, cam_mix)
        assert meta_mix.is_mixed is True
        out_swa_mix = torch.empty((1 + S_b, Hq * D_swa))
        swa_impl.forward(
            None,
            torch.cat([q_a96, q_b], dim=0),
            torch.cat([k_a96, k_b], dim=0),
            torch.cat([v_a96, v_b], dim=0),
            swa_kv_cache,
            meta_mix,
            out_swa_mix,
        )
        ref_a96 = _exact_ref_attn(
            q_a96, torch.cat([k_swa, k_a96], dim=0), torch.cat([v_swa, v_a96], dim=0),
            scale=D_swa**-0.5, prefix_len=96, sliding_window=W_swa,
            logits_soft_cap=swa_cap, sinks=swa_sinks,
        )
        ref_b = _exact_ref_attn(
            q_b, k_b, v_b, scale=D_swa**-0.5, prefix_len=0, sliding_window=W_swa,
            logits_soft_cap=swa_cap, sinks=swa_sinks,
        )
        assert torch.allclose(out_swa_mix[:1].view(1, Hq, D_swa), ref_a96, atol=1e-4, rtol=1e-4)
        assert torch.allclose(out_swa_mix[1:].view(S_b, Hq, D_swa), ref_b, atol=1e-4, rtol=1e-4)

        coord.finish_request("hybrid-a", cache_prefix=False)
        coord.finish_request("hybrid-b", cache_prefix=False)
        assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        assert coord.pool.allocated_host_slabs == 0


def test_hma_heterogeneous_block_size_lcm_alignment_and_mode2_d512_wht4_probe():
    """Verify HMA aligns multi-group matches to lcm(block_sizes) and Mode 2 D=512 wht_int4 + FI fallback."""
    clear_shared_connector_caches()
    # 1. Mode 1 HMA: Group 0 Full (B=16, D=512) + Group 1 SWA (B=32, D=256, W=64) -> alignment = lcm(16, 32) = 32!
    extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
    vcfg = _make_fake_vllm_config(
        num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
        kv_dtype=torch.float32, extra_config=extra,
    )
    kv_cfg = _make_hma_gemma4_kv_cache_config(
        full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64,
        full_block_size=16, swa_block_size=32,
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
    assert sched._block_alignment == 32
    caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=24, dtype=torch.float32, layout="NHD")

    # 81 tokens -> aligned to lcm(16, 32)=32 gives 64 tokens (4 blocks of 16 in G0, 2 blocks of 32 in G1)!
    toks = list(range(500, 581))
    m1, meta1 = _run_hma_connector_step(
        sched, worker, caches, req_id="lcm-save", token_ids=toks,
        block_ids_by_group=[[1, 2, 3, 4, 5, 6], [1, 2, 3]],
        populate_fn=lambda ln, kv, m: kv[:, 1:5].fill_(2.25) if m == 0 else None,
    )
    assert m1 == 0 and len(meta1.saves) == 1
    assert meta1.saves[0].num_blocks_to_save_by_group == [4, 2]

    m2, meta2 = _run_hma_connector_step(
        sched, worker, caches, req_id="lcm-load", token_ids=toks,
        block_ids_by_group=[[10, 11, 12, 13, 14, 15], [10, 11, 12]],
    )
    assert m2 == 64
    assert meta2.loads[0].matched_blocks_by_group == [4, 2]
    for ln in kv_cfg.kv_cache_groups[0].layer_names:
        assert torch.all(caches[ln][:, [10, 11, 12, 13]] == 2.25)
    for ln in kv_cfg.kv_cache_groups[1].layer_names:
        assert torch.all(caches[ln][:, [10, 11]] == 2.25)
    clear_shared_connector_caches()

    # 2. Mode 2: D=512 + scale=1.0 + wht_int4 + bfloat16 decode past W resident blocks + FI probe safety on CPU.
    from integrations.vllm.oasiskv_backend import _probe_flashinfer_decode_head_dim

    assert _probe_flashinfer_decode_head_dim(
        512, torch.bfloat16, torch.device("cpu"), num_q_heads=4, num_kv_heads=2, page_size=16
    ) is False

    coord, _ = _make_coord_and_impls(
        num_layers=1, num_q_heads=4, num_kv_heads=2, head_dim=512,
        block_size=16, resident_tokens=128, sink_blocks=2, local_blocks=2, transfer_cap_c=2,
        num_gpu_pages=24, max_num_seqs=2, kv_dtype=torch.bfloat16,
        pcie_quant="wht_int4", index_quant="sphere_int4", cache_mode="off",
    )
    impl = OasisVllmAttentionImpl(
        num_heads=4, head_size=512, scale=1.0, num_kv_heads=2, coordinator=coord, layer_idx=0
    )
    gen = torch.Generator().manual_seed(5120)
    S_p = 160  # 10 blocks > W=8 -> exercises WHT-INT4 host spill + sparse decode at D=512!
    coord.register_request("g4-wht4", try_prefix_cache=False)
    mp = coord.prepare_prefill_batch(["g4-wht4"], [0], [S_p])
    out_p = torch.empty((S_p, 4 * 512), dtype=torch.bfloat16)
    impl.forward(
        None,
        torch.randn((S_p, 4, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
        torch.randn((S_p, 2, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
        torch.randn((S_p, 2, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
        None, mp, out_p,
    )
    assert torch.isfinite(out_p).all()
    coord.finalize_prefill("g4-wht4", S_p, cache_prefix=False)
    for step in range(4):
        md = coord.prepare_decode(["g4-wht4"], [S_p + step + 1])
        out_d = torch.empty((1, 4 * 512), dtype=torch.bfloat16)
        impl.forward(
            None,
            torch.randn((1, 4, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
            torch.randn((1, 2, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
            torch.randn((1, 2, 512), generator=gen, dtype=torch.bfloat16) * 0.05,
            None, md, out_d,
        )
        assert torch.isfinite(out_d).all()
    assert abs(coord._fi_sm_scale - 1.0) < 1e-6
    coord.finish_request("g4-wht4", cache_prefix=False)
    assert coord.allocator.phys_available_pages() == coord.pool.num_pages
    assert coord.pool.allocated_host_slabs == 0


# ===================================================================== 6. Codex Sol Review Regression Tests


class TestCodexSolReviewRegressions:
    def setup_method(self):
        clear_shared_connector_caches()

    def teardown_method(self):
        clear_shared_connector_caches()

    def test_p0_supports_hma_abc_and_request_finished_all_groups(self):
        """P0: SupportsHMA enforces abstract request_finished_all_groups and OasisKVConnector implements it."""
        class _IncompleteHMA(SupportsHMA):
            pass

        with pytest.raises(TypeError, match="request_finished_all_groups"):
            _IncompleteHMA()

        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, extra_config=extra)
        kv_cfg = _make_hma_gemma4_kv_cache_config()
        conn = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        assert isinstance(conn, SupportsHMA)

        req = _make_request("hma-fin", list(range(1, 66)))
        conn._tracked_reqs["hma-fin"] = SimpleNamespace()  # type: ignore[assignment]
        conn._failed_load_reqs.add("hma-fin")
        conn._latest_alloc_blocks["hma-fin"] = [[1, 2], [3, 4]]
        delay_free, params = conn.request_finished_all_groups(req, ([1, 2], [3, 4]))
        assert delay_free is False and params is None
        assert "hma-fin" not in conn._tracked_reqs
        assert "hma-fin" not in conn._failed_load_reqs
        assert "hma-fin" not in conn._latest_alloc_blocks

    @pytest.mark.parametrize("refresh_mode", ["update_state_after_alloc", "kv_cache_manager", "delta_only"])
    def test_p1_hma_chunked_prefill_never_saves_recycled_swa_pages(self, refresh_mode):
        """P1: 64+32 chunked prefill with W_swa=32 must NEVER persist recycled SWA blocks (sentinel 999.0)."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=32)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=32, dtype=torch.float32, layout="NHD")
        worker.register_kv_caches(caches)

        toks = list(range(200, 200 + 97))  # 64 + 33 chunked prefill (6 full blocks + 1 tail)
        req1 = _make_request("chunk-swa", toks)
        assert sched.get_num_new_matched_tokens(req1, 0) == (0, False)

        # Chunk 1: tokens [0..64), Full=[1, 2, 3, 4], SWA=[11, 12, 13, 14]
        sched.update_state_after_alloc(req1, _make_hma_blocks([[1, 2, 3, 4], [11, 12, 13, 14]]), 0)
        meta1 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("chunk-swa", toks, [[1, 2, 3, 4], [11, 12, 13, 14]], 0, 64)])
        )
        assert len(meta1.saves) == 0  # prompt incomplete

        # Write clean KV for Chunk 1 on Full [1..4] and SWA [11..14]
        g0_names = set(kv_cfg.kv_cache_groups[0].layer_names)
        for ln, kv in caches.items():
            if ln in g0_names:
                kv[:, [1, 2, 3, 4]] = 5.0
            else:
                kv[:, [11, 12, 13, 14]] = 7.0

        # Between Chunk 1 and Chunk 2, SlidingWindowManager evicts SWA blocks 0..1 ([11, 12]) to null_block 0,
        # and ANOTHER request recycles physical pages 11 & 12 and fills them with poison 999.0!
        for ln, kv in caches.items():
            if ln not in g0_names:
                kv[:, [11, 12]] = 999.0
                kv[:, [15, 16]] = 8.0
            else:
                kv[:, [5, 6]] = 6.0

        full_table_chunk2 = [[1, 2, 3, 4, 5, 6, 7], [0, 0, 13, 14, 15, 16, 17]]
        if refresh_mode == "update_state_after_alloc":
            sched.update_state_after_alloc(req1, _make_hma_blocks(full_table_chunk2), 0)
        elif refresh_mode == "kv_cache_manager":
            sched._kv_cache_manager = SimpleNamespace(
                get_blocks=lambda rid: _make_hma_blocks(full_table_chunk2) if rid == "chunk-swa" else None
            )

        cached_out2 = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["chunk-swa"],
                new_block_ids=[([5, 6, 7], [15, 16, 17])],
                num_computed_tokens=[64],
            ),
            num_scheduled_tokens={"chunk-swa": 33},
            finished_req_ids=set(),
        )
        meta2 = sched.build_connector_meta(cached_out2)
        assert len(meta2.saves) == 1
        saved_swa_blks = meta2.saves[0].block_ids_by_group[1]
        assert 11 not in saved_swa_blks and 12 not in saved_swa_blks, f"Recycled SWA blocks leaked: {saved_swa_blks}"
        assert saved_swa_blks[0] == 0 and saved_swa_blks[1] == 0

        worker.bind_connector_metadata(meta2)
        for ln, kv in caches.items():
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        # Verify saved SWA snapshot contains ZERO 999.0 poison!
        g1_pc = worker._groups[1].prefix_cache
        assert g1_pc is not None
        snap_g1 = next(iter(g1_pc._ram.values()))[0]
        assert not bool((snap_g1.host_k == 999.0).any().item())
        assert not bool((snap_g1.host_v == 999.0).any().item())

        # Shorter 49-token sub-prefix (matched=48, W_swa=32 -> needs SWA blocks [1, 3), block 1 evicted) MUST NOT match!
        assert sched.get_num_new_matched_tokens(_make_request("sub-49", toks[:48] + [9999]), 0) == (0, False)
        # 65-token sub-prefix (matched=64, W_swa=32 -> needs SWA blocks [2, 4)):
        # - Authoritative full-table modes kept live [13, 14] at indices [2, 3], so 64-token match is valid!
        # - Delta-only fallback conservatively nullified [0..3], so 64-token match is rejected!
        if refresh_mode == "delta_only":
            assert sched.get_num_new_matched_tokens(_make_request("sub-65", toks[:64] + [9999]), 0) == (0, False)
        else:
            assert sched.get_num_new_matched_tokens(_make_request("sub-65", toks[:64] + [9999]), 0) == (64, False)

        # Full 97-token match succeeds and restores live SWA tail [15, 16] cleanly with value 8.0!
        dst_g0 = [20, 21, 22, 23, 24, 25, 26]
        dst_g1 = [0, 0, 0, 0, 27, 28, 29]
        m_hit, _ = _run_hma_connector_step(
            sched, worker, caches, req_id="verify-96", token_ids=toks,
            block_ids_by_group=[dst_g0, dst_g1],
        )
        assert m_hit == 96
        for ln, kv in caches.items():
            if ln in g0_names:
                assert torch.all(kv[:, [20, 21, 22, 23]] == 5.0)
                assert torch.all(kv[:, [24, 25]] == 6.0)
            else:
                assert torch.all(kv[:, [27, 28]] == 8.0)

    def test_p1_hma_partial_forward_context_backfill_and_missing_layer_abort(self):
        """P1: Partial forward_context backfills from register_kv_caches; truly missing layers abort atomically."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=24, dtype=torch.float32)

        toks = list(range(1, 66))
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed", token_ids=toks,
            block_ids_by_group=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            populate_fn=lambda ln, kv, m: kv[:, 1:10].fill_(4.5) if m == 0 else None,
        )

        # Case A: partial forward_context (Group 0 layers ONLY) WITH register_kv_caches -> merges and restores BOTH groups!
        worker.register_kv_caches(caches)
        req_a = _make_request("partial-backfill", toks)
        assert sched.get_num_new_matched_tokens(req_a, 0) == (64, False)
        sched.update_state_after_alloc(req_a, _make_hma_blocks([[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]), 64)
        meta_a = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("partial-backfill", toks, [[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]], 64, 1)])
        )
        g0_only_caches = {ln: caches[ln] for ln in kv_cfg.kv_cache_groups[0].layer_names}
        worker.bind_connector_metadata(meta_a)
        worker.start_load_kv(_make_forward_context(g0_only_caches))
        worker.clear_connector_metadata()
        assert worker.get_block_ids_with_load_errors() == set()
        for ln in kv_cfg.kv_cache_groups[1].layer_names:
            assert torch.all(caches[ln][:, [16, 17, 18, 19]] == 4.5)

        # Case B: partial forward_context WITHOUT register_kv_caches -> MUST abort atomically pre-forward!
        worker._registered_kv_caches.clear()
        for kv in caches.values():
            kv[:, 11:20] = -11.0
        req_b = _make_request("missing-group-abort", toks)
        assert sched.get_num_new_matched_tokens(req_b, 0) == (64, False)
        sched.update_state_after_alloc(req_b, _make_hma_blocks([[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]), 64)
        meta_b = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("missing-group-abort", toks, [[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]], 64, 1)])
        )
        worker.bind_connector_metadata(meta_b)
        with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
            worker.start_load_kv(_make_forward_context(g0_only_caches))
        worker.clear_connector_metadata()
        assert worker.get_block_ids_with_load_errors() == set()
        assert "missing-group-abort" in worker._failed_load_reqs
        # Zero blocks overwritten in Group 0!
        for ln in kv_cfg.kv_cache_groups[0].layer_names:
            assert torch.all(caches[ln][:, [11, 12, 13, 14]] == -11.0)

        # Case C: mid-copy exception after first layer raises pre-forward, emits empty flat invalid_block_ids & suppresses saves!
        worker.register_kv_caches(caches)
        req_c = _make_request("mid-copy-err", toks)
        assert sched.get_num_new_matched_tokens(req_c, 0) == (64, False)
        sched.update_state_after_alloc(req_c, _make_hma_blocks([[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]), 64)
        meta_c = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("mid-copy-err", toks, [[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]], 64, 1)])
        )
        orig_deq = worker._dequantize_layer_blocks
        call_n = [0]

        def _boom_on_second(*args, **kwargs):
            call_n[0] += 1
            if call_n[0] == 2:
                raise RuntimeError("simulated mid-copy failure")
            return orig_deq(*args, **kwargs)

        worker._dequantize_layer_blocks = _boom_on_second
        try:
            worker.bind_connector_metadata(meta_c)
            with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
                worker.start_load_kv(_make_forward_context(caches))
            worker.clear_connector_metadata()
        finally:
            worker._dequantize_layer_blocks = orig_deq
        assert worker.get_block_ids_with_load_errors() == set()
        assert "mid-copy-err" in worker._failed_load_reqs

    def test_p1_load_failure_suppresses_dependent_same_step_save(self):
        """P1: If a 64-token prefix load fails in a 64+32 step, save_kv_layer/wait_for_save MUST NOT publish 96 tokens."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=32, dtype=torch.float32)

        prefix_64 = list(range(1, 65))
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed-64", token_ids=prefix_64 + [999],
            block_ids_by_group=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            populate_fn=lambda ln, kv, m: kv[:, 1:10].fill_(2.0) if m == 0 else None,
        )

        # Request 2 shares 64-token prefix + 33-token suffix (so meta carries BOTH load(64) AND save(96)!)
        toks_97 = prefix_64 + list(range(500, 533))
        req2 = _make_request("load-then-save", toks_97)
        assert sched.get_num_new_matched_tokens(req2, 0) == (64, False)
        blks_g0 = [11, 12, 13, 14, 15, 16, 17]
        blks_g1 = [21, 22, 23, 24, 25, 26, 27]
        sched.update_state_after_alloc(req2, _make_hma_blocks([blks_g0, blks_g1]), 64)
        meta2 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("load-then-save", toks_97, [blks_g0, blks_g1], 64, 33)])
        )
        assert len(meta2.loads) == 1 and len(meta2.saves) == 1
        assert meta2.saves[0].num_blocks_to_save_by_group == [6, 6]

        # Evict SWA snapshot right before load so load fails while prefix blocks [11..14]/[21..24] contain garbage (-666)!
        worker._groups[1].prefix_cache.delete(meta2.loads[0].cache_keys_by_group[1])
        for kv in caches.values():
            kv[:, [11, 12, 13, 14, 21, 22, 23, 24]] = -666.0

        worker.bind_connector_metadata(meta2)
        with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
            worker.start_load_kv(_make_forward_context(caches))
        # Even if caller runs save hooks on the same step, _failed_load_reqs suppresses publishing!
        for ln, kv in caches.items():
            worker.wait_for_layer_load(ln)
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        assert worker.get_block_ids_with_load_errors() == set()
        assert "load-then-save" in worker._failed_load_reqs
        # Corrupt 96-token prefix MUST NOT have been published into either group's cache!
        assert sched.get_num_new_matched_tokens(_make_request("probe-97", toks_97), 0) == (0, False)
        assert worker._groups[0].prefix_cache.match_prefix(toks_97[:96], worker._groups[0].config_sig, min_blocks=6) is None

    def test_p1_hma_pipeline_parallel_empty_group_projection(self, tmp_path):
        """P1: PP worker stages with projected empty layer_names=[] preserve global group indices cleanly."""
        nvme_dir = tmp_path / "pp_hma_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        # Global scheduler config has both groups non-empty; PP stage 0 owns only Group 0; PP stage 1 owns only Group 1!
        kv_cfg_global = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=list(kv_cfg_global.kv_cache_groups[0].layer_names),
                    kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16),
                ),
                SimpleNamespace(
                    layer_names=[],
                    kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16),
                ),
            ]
        )
        kv_cfg_stage1 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=[],
                    kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16),
                ),
                SimpleNamespace(
                    layer_names=list(kv_cfg_global.kv_cache_groups[1].layer_names),
                    kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16),
                ),
            ]
        )

        w_pp0 = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w_pp1 = OasisKVConnector(_make_pp_vcfg(1), KVConnectorRole.WORKER, kv_cfg_stage1, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        assert w_pp0.num_groups == 2 and w_pp0._groups[0].num_layers == 2 and w_pp0._groups[1].num_layers == 0
        assert w_pp1.num_groups == 2 and w_pp1._groups[0].num_layers == 0 and w_pp1._groups[1].num_layers == 2
        assert w_pp0._groups[1].prefix_cache is None
        assert w_pp1._groups[0].prefix_cache is None

        caches_pp0 = _make_hma_paged_kv_caches(kv_cfg_stage0, num_blocks=20, dtype=torch.float32)
        caches_pp1 = _make_hma_paged_kv_caches(kv_cfg_stage1, num_blocks=20, dtype=torch.float32)
        w_pp0.register_kv_caches(caches_pp0)
        w_pp1.register_kv_caches(caches_pp1)

        toks = list(range(1, 66))
        save_meta = OasisKVConnectorMetadata(
            saves=[
                OasisSaveReqMeta(
                    req_id="pp-req",
                    token_ids=toks[:64],
                    block_ids=[1, 2, 3, 4],
                    num_blocks_to_save=4,
                    persist_nvme=True,
                    block_ids_by_group=[[1, 2, 3, 4], [6, 7, 8, 9]],
                    num_blocks_to_save_by_group=[4, 4],
                )
            ]
        )
        for kv in caches_pp0.values():
            kv[:, [1, 2, 3, 4]] = 12.5
        for kv in caches_pp1.values():
            kv[:, [6, 7, 8, 9]] = -6.25

        for w, cs in ((w_pp0, caches_pp0), (w_pp1, caches_pp1)):
            w.bind_connector_metadata(save_meta)
            for ln, kv in cs.items():
                w.save_kv_layer(ln, kv)
            w.wait_for_save()
            w.clear_connector_metadata()

        # Reload on BOTH PP stages independently using token_ids!
        load_meta = OasisKVConnectorMetadata(
            loads=[
                OasisLoadReqMeta(
                    req_id="pp-reload",
                    cache_key="",
                    matched_tokens=64,
                    matched_blocks=4,
                    block_ids=[11, 12, 13, 14],
                    token_ids=toks[:64],
                    cache_keys_by_group=[
                        w_pp0._groups[0].prefix_cache.match_prefix(toks[:64], w_pp0._groups[0].config_sig)[1],
                        "",
                    ],
                    matched_blocks_by_group=[4, 4],
                    start_block_idx_by_group=[0, 0],
                    block_ids_by_group=[[11, 12, 13, 14], [15, 16, 17, 18]],
                    tiers_by_group=["nvme", "nvme"],
                )
            ]
        )
        for w, cs in ((w_pp0, caches_pp0), (w_pp1, caches_pp1)):
            w.bind_connector_metadata(load_meta)
            w.start_load_kv(_make_forward_context(cs))
            w.clear_connector_metadata()
            assert w.get_block_ids_with_load_errors() == set()

        for kv in caches_pp0.values():
            assert torch.all(kv[:, [11, 12, 13, 14]] == 12.5)
        for kv in caches_pp1.values():
            assert torch.all(kv[:, [15, 16, 17, 18]] == -6.25)

    def test_p1_mode2_hybrid_two_builders_full_plus_swa_single_decode_step(self):
        """P1: Full + SWA MetadataBuilders stepping together never advance pool.seq_lens twice."""
        Hq, H_full, D_full, H_swa, D_swa, W_swa, B = 8, 2, 64, 4, 64, 32, 16
        coord, _ = _make_coord_and_impls(
            num_layers=1, num_q_heads=Hq, num_kv_heads=H_full, head_dim=D_full,
            kv_dtype=torch.float32, pcie_quant="none", cache_mode="off",
        )
        set_active_vllm_coordinator(coord)
        try:
            full_spec = _FakeFullAttentionSpec(H_full, D_full, B)
            swa_spec = _FakeSlidingWindowSpec(H_swa, D_swa, W_swa, B)
            full_builder = OasisVllmAttentionMetadataBuilder(
                kv_cache_spec=full_spec, layer_names=["model.layers.1.self_attn.attn"],
                vllm_config=None, device=torch.device("cpu"),
            )
            swa_builder = OasisVllmAttentionMetadataBuilder(
                kv_cache_spec=swa_spec, layer_names=["model.layers.0.self_attn.attn"],
                vllm_config=None, device=torch.device("cpu"),
            )
            assert full_builder.is_swa_group is False
            assert swa_builder.is_swa_group is True

            full_impl = OasisVllmAttentionImpl(
                num_heads=Hq, head_size=D_full, scale=D_full**-0.5, num_kv_heads=H_full, layer_idx=0
            )
            swa_impl = OasisVllmAttentionImpl(
                num_heads=Hq, head_size=D_swa, scale=D_swa**-0.5, num_kv_heads=H_swa, sliding_window=W_swa
            )
            swa_kv = torch.zeros((2, 16, H_swa, B, D_swa), dtype=torch.float32)

            # Prefill S=48 with BOTH builders called in the same step (mimicking vLLM V1 GPUModelRunner)!
            S = 48
            bt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32)
            slots = torch.tensor([int(bt[0, p // B]) * B + (p % B) for p in range(S)], dtype=torch.int64)
            cam_p = _make_cam(
                query_start_loc=torch.tensor([0, S], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, S], dtype=torch.int32),
                seq_lens=torch.tensor([S], dtype=torch.int32),
                num_reqs=1, num_actual_tokens=S, max_query_len=S, max_seq_len=S,
                block_table_tensor=bt, slot_mapping=slots,
                is_prefilling=torch.tensor([True], dtype=torch.bool),
                req_ids=["two-builders"],
            )
            meta_full_p = full_builder.build(0, cam_p)
            meta_swa_p = swa_builder.build(0, cam_p)
            assert meta_swa_p.prefill_prefix_lens == [0] and meta_swa_p.prefill_query_lens == [S]

            gen = torch.Generator().manual_seed(606)
            swa_impl.forward(None, torch.randn((S, Hq, D_swa), generator=gen), torch.randn((S, H_swa, D_swa), generator=gen), torch.randn((S, H_swa, D_swa), generator=gen), swa_kv, meta_swa_p)
            full_impl.forward(None, torch.randn((S, Hq, D_full), generator=gen), torch.randn((S, H_full, D_full), generator=gen), torch.randn((S, H_full, D_full), generator=gen), None, meta_full_p)
            coord.finalize_prefill("two-builders", S, cache_prefix=False)

            # Decode steps 48..52: BOTH builders build every step (and duplicate Full builder call is also idempotent)!
            row = coord.get_row("two-builders")
            for pos in range(S, S + 4):
                slot = int(bt[0, pos // B]) * B + (pos % B)
                cam_d = _make_cam(
                    query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                    query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
                    seq_lens=torch.tensor([pos + 1], dtype=torch.int32),
                    num_reqs=1, num_actual_tokens=1, max_query_len=1, max_seq_len=pos + 1,
                    block_table_tensor=bt, slot_mapping=torch.tensor([slot], dtype=torch.int64),
                    is_prefilling=torch.tensor([False], dtype=torch.bool),
                    req_ids=["two-builders"],
                )
                meta_full_d = full_builder.build(0, cam_d)
                meta_swa_d = swa_builder.build(0, cam_d)
                # Duplicate Full builder call on the same step must also be idempotent!
                meta_full_d2 = full_builder.build(0, cam_d)
                assert coord.pool.seq_lens[row] == pos + 1
                assert meta_swa_d.is_decode and meta_swa_d.decode_seq_lens == [pos + 1]
                assert meta_full_d2.decode_num_reqs == meta_full_d.decode_num_reqs

                out_s = swa_impl.forward(None, torch.randn((1, Hq, D_swa), generator=gen), torch.randn((1, H_swa, D_swa), generator=gen), torch.randn((1, H_swa, D_swa), generator=gen), swa_kv, meta_swa_d)
                out_f = full_impl.forward(None, torch.randn((1, Hq, D_full), generator=gen), torch.randn((1, H_full, D_full), generator=gen), torch.randn((1, H_full, D_full), generator=gen), None, meta_full_d)
                assert torch.isfinite(out_s).all() and torch.isfinite(out_f).all()

            coord.finish_request("two-builders", cache_prefix=False)
            assert coord.allocator.phys_available_pages() == coord.pool.num_pages
        finally:
            set_active_vllm_coordinator(None)

    def test_p1_mode2_cudagraph_disabled_for_swa_and_stale_fi_plan_guarded(self):
        """P1: SWA disables CUDA graph capture; stale FlashInfer plans are never executed during capture/graph replay."""
        full_spec = _FakeFullAttentionSpec(2, 64, 16)
        swa_spec = _FakeSlidingWindowSpec(4, 64, 32, 16)
        assert OasisVllmAttentionMetadataBuilder.get_cudagraph_support(None, full_spec) == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        assert OasisVllmAttentionMetadataBuilder.get_cudagraph_support(None, swa_spec) == AttentionCGSupport.NEVER

        swa_builder = OasisVllmAttentionMetadataBuilder(
            kv_cache_spec=swa_spec, layer_names=["l0"], vllm_config=None, device=torch.device("cpu")
        )
        cam_cap = _make_cam(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([1], dtype=torch.int32),
            num_reqs=1, num_actual_tokens=1, max_query_len=1, max_seq_len=1,
            block_table_tensor=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.zeros((1,), dtype=torch.int64),
        )
        with pytest.raises(RuntimeError, match="does not support CUDA graph capture"):
            swa_builder.build_for_cudagraph_capture(cam_cap)

        swa_impl = OasisVllmAttentionImpl(num_heads=8, head_size=64, scale=64**-0.5, num_kv_heads=4, sliding_window=32)
        swa_kv = torch.zeros((2, 4, 4, 16, 64), dtype=torch.float32)
        from integrations.vllm.oasiskv_backend import OasisVllmAttentionMetadata
        with pytest.raises(RuntimeError, match="does not support CUDA graph capture"):
            swa_impl.forward(
                None, torch.randn((1, 8, 64)), torch.randn((1, 4, 64)), torch.randn((1, 4, 64)),
                swa_kv, OasisVllmAttentionMetadata(num_actual_tokens=1, num_reqs=1, is_decode=True, in_capture=True, decode_num_reqs=1),
            )

        # FlashInfer stale-plan guard: when active wrapper was planned with (0.125, 0.0) and capture/graph prevents
        # replanning for Gemma 4 (1.0, 0.0), _active_fi_planned_params MUST remain (0.125, 0.0)!
        coord, _ = _make_coord_and_impls(num_layers=1, head_dim=64, cache_mode="off")
        fake_graph_wrapper = object()
        coord._active_fi_wrapper = fake_graph_wrapper
        coord._active_fi_planned_params = (0.125, 0.0)
        coord.sync_flashinfer_decode_params(1.0, 30.0, in_capture=True)
        assert coord._active_fi_planned_params == (0.125, 0.0)
        assert abs(coord._fi_sm_scale - 0.125) < 1e-6  # not mutated during capture
        # Even outside capture, non-eager graph wrapper is not replanned, so planned params stay (0.125, 0.0)!
        coord.sync_flashinfer_decode_params(1.0, 30.0, in_capture=False)
        assert coord._active_fi_planned_params == (0.125, 0.0)

    def test_p1_mode2_backend_advertises_supports_sink_and_softcap(self):
        """P1: OasisVllmAttentionBackend advertises supports_sink(), supports_logits_soft_cap(), and supports_attn_type()."""
        assert OasisVllmAttentionBackend.supports_sink() is True
        assert OasisVllmAttentionBackend.supports_logits_soft_cap() is True
        assert OasisVllmAttentionBackend.supports_attn_type(AttentionType.DECODER) is True
        assert OasisVllmAttentionBackend.supports_attn_type(AttentionType.ENCODER) is False

    def test_p2_flashinfer_d512_probe_cache_key_includes_heads_page_and_device(self, monkeypatch):
        """P2: D=512 FlashInfer probe cache key differentiates (num_qo_heads, num_kv_heads, page_size, resolved_device)."""
        import integrations.vllm.oasiskv_backend as vb

        monkeypatch.setattr(vb, "FLASHINFER_AVAILABLE", True)
        monkeypatch.setattr(vb, "_flashinfer_supports_head_dim", lambda d, dt, dev: True)
        monkeypatch.setattr(vb, "_FI_DECODE_HEAD_DIM_CACHE", {})
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: torch.zeros((1,), dtype=torch.uint8))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

        calls: list[tuple[int, int, int]] = []

        class _FakeProbeWrapper:
            def __init__(self, *args, **kwargs):
                pass

            def plan(self, *args, **kwargs):
                cfg_t = (int(kwargs["num_qo_heads"]), int(kwargs["num_kv_heads"]), int(kwargs["page_size"]))
                calls.append(cfg_t)
                if cfg_t == (8, 2, 32):
                    raise RuntimeError("unsupported page_size=32 at D=512")

        monkeypatch.setattr(vb, "_FlashInferDecodeWrapper", _FakeProbeWrapper)

        dev_default = torch.device("cuda")
        dev_0 = torch.device("cuda:0")
        dev_1 = torch.device("cuda:1")

        # cuda (resolves to cuda:0) and cuda:0 share cache entry for identical (Hq, Hkv, B)
        assert vb._probe_flashinfer_decode_head_dim(512, torch.bfloat16, dev_default, num_q_heads=8, num_kv_heads=2, page_size=16) is True
        assert vb._probe_flashinfer_decode_head_dim(512, torch.bfloat16, dev_0, num_q_heads=8, num_kv_heads=2, page_size=16) is True
        assert len(calls) == 1

        # Different page_size re-probes and fails cleanly without returning stale True!
        assert vb._probe_flashinfer_decode_head_dim(512, torch.bfloat16, dev_0, num_q_heads=8, num_kv_heads=2, page_size=32) is False
        assert len(calls) == 2

        # Different num_qo_heads / num_kv_heads / device index each get their own probe key!
        assert vb._probe_flashinfer_decode_head_dim(512, torch.bfloat16, dev_0, num_q_heads=16, num_kv_heads=2, page_size=16) is True
        assert vb._probe_flashinfer_decode_head_dim(512, torch.bfloat16, dev_1, num_q_heads=8, num_kv_heads=2, page_size=16) is True
        assert len(calls) == 4


class TestRound3ReviewRegressions:
    """Regression suite covering Codex Sol Round 2, Step 5 P1, and real vLLM 0.34.0 findings."""

    @pytest.fixture(autouse=True)
    def _clear_shared(self):
        clear_shared_connector_caches()
        yield
        clear_shared_connector_caches()

    def test_p0_p1_mode2_get_name_custom_and_supports_sliding_window(self):
        """P0/P1: get_name() == 'CUSTOM' matching AttentionBackendEnum.CUSTOM, and supports_sliding_window() is True."""
        assert OasisVllmAttentionBackend.get_name() == "CUSTOM"
        assert OasisVllmAttentionBackend.supports_sliding_window() is True

        try:
            from vllm.v1.attention.backends.registry import AttentionBackendEnum

            assert AttentionBackendEnum[OasisVllmAttentionBackend.get_name()] == AttentionBackendEnum.CUSTOM
        except ImportError:
            pass

        validate_fn = getattr(OasisVllmAttentionBackend, "validate_configuration", None)
        if callable(validate_fn):
            import inspect

            try:
                from vllm.platforms.interface import DeviceCapability

                dev_cap: Any = DeviceCapability(8, 0)
            except ImportError:
                dev_cap = (8, 0)

            candidate_kwargs: dict[str, Any] = {
                "head_size": 128,
                "dtype": torch.bfloat16,
                "kv_cache_dtype": "auto",
                "block_size": 16,
                "use_mla": False,
                "has_sink": True,
                "use_sparse": False,
                "use_mm_prefix": False,
                "use_per_head_quant_scales": False,
                "device_capability": dev_cap,
                "attn_type": AttentionType.DECODER,
                "has_sliding_window": True,
            }
            sig = inspect.signature(validate_fn)
            filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
            reasons = validate_fn(**filtered)
            assert reasons == [], f"validate_configuration rejected OasisVllmAttentionBackend: {reasons}"

    def test_p1_hma_async_load_failure_reports_failed_recving_and_empty_invalid_blocks(self):
        """P1: Async HMA load failures never raise, emit empty invalid_block_ids, and surface in failed_recving."""
        extra = {
            "cache_mode": "ram",
            "pcie_quant": "none",
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
            "async_load": True,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=32, dtype=torch.float32)
        worker.register_kv_caches(caches)

        toks = list(range(1, 66))
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed-async", token_ids=toks,
            block_ids_by_group=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            populate_fn=lambda ln, kv, m: kv[:, 1:10].fill_(2.5) if m == 0 else None,
        )

        # Schedule async HMA load for a 97-token request (load 64 + save 96)
        toks_97 = toks[:64] + list(range(900, 933))
        req = _make_request("async-fail-req", toks_97)
        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert matched == 64 and is_async is True
        g0_blks, g1_blks = [11, 12, 13, 14, 15, 16, 17], [21, 22, 23, 24, 25, 26, 27]
        sched.update_state_after_alloc(req, _make_hma_blocks([g0_blks, g1_blks]), 64)
        meta = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("async-fail-req", toks_97, [g0_blks, g1_blks], 64, 33)])
        )
        assert len(meta.loads) == 1 and meta.loads[0].is_async is True

        # Evict SWA snapshot before worker load so async load fails cleanly
        worker._groups[1].prefix_cache.delete(meta.loads[0].cache_keys_by_group[1])
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(_make_forward_context(caches))  # MUST NOT raise for async HMA!
        for ln, kv in caches.items():
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        # vLLM 0.34.0 HMA contract: flat invalid_block_ids is ALWAYS empty
        assert worker.get_block_ids_with_load_errors() == set()
        assert "async-fail-req" in worker._failed_load_reqs
        # Dependent save was suppressed
        assert worker._groups[0].prefix_cache.match_prefix(toks_97[:96], worker._groups[0].config_sig, min_blocks=6) is None

        # get_transfer_results surfaces failed async load in BOTH finished_recving and failed_recving
        res = worker.get_transfer_results(set())
        assert isinstance(res, KVConnectorTransferResults)
        assert res.finished_sending == set()
        assert "async-fail-req" in res.finished_recving
        assert "async-fail-req" in res.failed_recving

        # Drained on subsequent poll
        res2 = worker.get_transfer_results(set())
        assert res2.finished_recving == set() and res2.failed_recving == set()

    @pytest.mark.parametrize("empty_delta", [None, ([], [])])
    def test_p1_swa_fallback_nullification_when_new_block_ids_none_or_empty(self, empty_delta):
        """P1: 63+1 chunked prefill with new_block_ids=None/empty still nullifies evicted SWA blocks."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=32)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=24, dtype=torch.float32, layout="NHD")
        worker.register_kv_caches(caches)

        toks = list(range(300, 300 + 64))  # 63 + 1 chunked prefill -> 4 full blocks (64 tokens)
        req = _make_request("chunk-63-1", toks)
        assert sched.get_num_new_matched_tokens(req, 0) == (0, False)

        # Chunk 1: 63 tokens allocated Full=[1,2,3,4], SWA=[11,12,13,14]
        meta1 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("chunk-63-1", toks, [[1, 2, 3, 4], [11, 12, 13, 14]], 0, 63)])
        )
        assert len(meta1.saves) == 0

        g0_names = set(kv_cfg.kv_cache_groups[0].layer_names)
        for ln, kv in caches.items():
            if ln in g0_names:
                kv[:, [1, 2, 3, 4]] = 3.0
            else:
                # Pages 11 & 12 evicted & recycled by another request with poison 999.0!
                kv[:, [11, 12]] = 999.0
                kv[:, [13, 14]] = 6.0

        # Chunk 2: final 1 token allocates NO new blocks (`new_block_ids=None` or `([], [])`)
        # and no `update_state_after_alloc` / `kv_cache_manager` refresh is provided!
        cached_out2 = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["chunk-63-1"],
                new_block_ids=[empty_delta],
                num_computed_tokens=[63],
            ),
            num_scheduled_tokens={"chunk-63-1": 1},
            finished_req_ids=set(),
        )
        meta2 = sched.build_connector_meta(cached_out2)
        assert len(meta2.saves) == 1
        saved_swa_blks = meta2.saves[0].block_ids_by_group[1]
        # At 64 tokens with W_swa=32, B=16: req_start = (64-32)//16 = 2 -> blocks 0 & 1 MUST be nullified to 0!
        assert saved_swa_blks == [0, 0, 13, 14], f"Recycled SWA blocks leaked when new_block_ids={empty_delta!r}: {saved_swa_blks}"

        worker.bind_connector_metadata(meta2)
        for ln, kv in caches.items():
            worker.save_kv_layer(ln, kv)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        g1_pc = worker._groups[1].prefix_cache
        assert g1_pc is not None
        snap_g1 = next(iter(g1_pc._ram.values()))[0]
        assert not bool((snap_g1.host_k == 999.0).any().item())
        assert not bool((snap_g1.host_v == 999.0).any().item())

    def test_p1_hma_pp_scheduler_atomic_matching_across_all_owning_stages(self, tmp_path):
        """P1: PP scheduler matches ONLY when ALL owning PP stages hold the prefix and fails closed if manifests are missing."""
        nvme_dir = tmp_path / "pp_atomic_match_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int, override_extra: dict[str, Any] | None = None):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=override_extra or extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        kv_cfg_global = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=list(kv_cfg_global.kv_cache_groups[0].layer_names), kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16)),
            ]
        )
        kv_cfg_stage1 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=list(kv_cfg_global.kv_cache_groups[1].layer_names), kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16)),
            ]
        )

        # Scheduler created BEFORE stage workers publish stage_groups.json -> fails closed (0, False)
        sched = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cfg_global, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        toks = list(range(1, 66))
        assert sched.get_num_new_matched_tokens(_make_request("pre-manifest", toks), 0) == (0, False)

        # RAM-only PP > 1 (no shared NVMe) is explicitly rejected at init time
        with pytest.raises(ValueError, match="cannot share worker-local RAM"):
            OasisKVConnector(
                _make_pp_vcfg(0, {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25}),
                KVConnectorRole.SCHEDULER, kv_cfg_global,
            )

        # Start Stage 0 worker ONLY (Stage 1 manifest still absent)
        w_pp0 = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches_pp0 = _make_hma_paged_kv_caches(kv_cfg_stage0, num_blocks=20, dtype=torch.float32)
        w_pp0.register_kv_caches(caches_pp0)
        for kv in caches_pp0.values():
            kv[:, [1, 2, 3, 4]] = 9.5

        save_meta = OasisKVConnectorMetadata(
            saves=[
                OasisSaveReqMeta(
                    req_id="pp-seed",
                    token_ids=toks[:64],
                    block_ids=[1, 2, 3, 4],
                    num_blocks_to_save=4,
                    persist_nvme=True,
                    block_ids_by_group=[[1, 2, 3, 4], [6, 7, 8, 9]],
                    num_blocks_to_save_by_group=[4, 4],
                )
            ]
        )
        w_pp0.bind_connector_metadata(save_meta)
        for ln, kv in caches_pp0.items():
            w_pp0.save_kv_layer(ln, kv)
        w_pp0.wait_for_save()
        w_pp0.clear_connector_metadata()

        # Stage 0 saved Group 0, Stage 1 manifest missing -> MUST return (0, False)
        assert sched.get_num_new_matched_tokens(_make_request("only-pp0-no-manifest", toks), 0) == (0, False)

        # Now start Stage 1 worker (publishes stage_groups.json, but has NOT saved Group 1 yet!)
        w_pp1 = OasisKVConnector(_make_pp_vcfg(1), KVConnectorRole.WORKER, kv_cfg_stage1, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches_pp1 = _make_hma_paged_kv_caches(kv_cfg_stage1, num_blocks=20, dtype=torch.float32)
        w_pp1.register_kv_caches(caches_pp1)

        # Stage 0 has Group 0 on disk, Stage 1 does NOT have Group 1 yet -> MUST return (0, False)!
        assert sched.get_num_new_matched_tokens(_make_request("only-pp0-saved", toks), 0) == (0, False)

        # Scheduler build_connector_meta MUST still enqueue a save because Stage 1 lacks Group 1!
        meta_save_check = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("save-for-pp1", toks, [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], 0, 65)])
        )
        assert len(meta_save_check.saves) == 1

        # Now Stage 1 saves Group 1 on disk!
        for kv in caches_pp1.values():
            kv[:, [6, 7, 8, 9]] = -4.25
        w_pp1.bind_connector_metadata(meta_save_check)
        for ln, kv in caches_pp1.items():
            w_pp1.save_kv_layer(ln, kv)
        w_pp1.wait_for_save()
        w_pp1.clear_connector_metadata()

        # Now BOTH owning PP stages have the prefix -> scheduler matches 64 tokens atomically!
        req_hit = _make_request("both-pp-hit", toks)
        assert sched.get_num_new_matched_tokens(req_hit, 0) == (64, False)
        sched.update_state_after_alloc(req_hit, _make_hma_blocks([[11, 12, 13, 14, 15], [15, 16, 17, 18, 19]]), 64)
        load_meta = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("both-pp-hit", toks, [[11, 12, 13, 14, 15], [15, 16, 17, 18, 19]], 64, 1)])
        )
        assert len(load_meta.loads) == 1 and not load_meta.loads[0].failed

        for w, cs in ((w_pp0, caches_pp0), (w_pp1, caches_pp1)):
            w.bind_connector_metadata(load_meta)
            w.start_load_kv(_make_forward_context(cs))
            w.clear_connector_metadata()
            assert w.get_block_ids_with_load_errors() == set()

        for kv in caches_pp0.values():
            assert torch.all(kv[:, [11, 12, 13, 14]] == 9.5)
        for kv in caches_pp1.values():
            assert torch.all(kv[:, [15, 16, 17, 18]] == -4.25)

    def test_p1_worker_get_finished_clears_failed_load_reqs_and_pending_saves(self):
        """P1: Worker get_finished(finished_req_ids) reclaims _failed_load_reqs and stale pending saves."""
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)

        worker._failed_load_reqs.update({"req-dead", "req-alive"})
        worker._pending_save_layers["req-dead"] = {}
        worker._pending_save_meta["req-dead"] = SimpleNamespace()  # type: ignore[assignment]

        sending, recving = worker.get_finished({"req-dead"})
        assert sending is None and recving is None
        assert "req-dead" not in worker._failed_load_reqs
        assert "req-dead" not in worker._pending_save_layers
        assert "req-dead" not in worker._pending_save_meta
        assert "req-alive" in worker._failed_load_reqs

    def test_uniform_type_kv_cache_specs_supported_and_mixed_rejected(self):
        """Real vLLM 0.34.0 UniformTypeKVCacheSpecs: homogeneous Full/SWA accepted; empty or mixed rejected."""
        from integrations.vllm.oasiskv_backend import _spec_is_swa

        class _FakeUniformTypeKVCacheSpecs:
            def __init__(self, kv_cache_specs: dict[str, Any]):
                self.kv_cache_specs = kv_cache_specs

        full_uniform = _FakeUniformTypeKVCacheSpecs(
            {
                "model.layers.1.self_attn.attn": _FakeFullAttentionSpec(2, 512, 16),
                "model.layers.3.self_attn.attn": _FakeFullAttentionSpec(2, 512, 16),
            }
        )
        swa_uniform = _FakeUniformTypeKVCacheSpecs(
            {
                "model.layers.0.self_attn.attn": _FakeSlidingWindowSpec(8, 256, 64, 16),
                "model.layers.2.self_attn.attn": _FakeSlidingWindowSpec(8, 256, 64, 16),
            }
        )

        # Mode 2 _spec_is_swa unwrapping
        assert _spec_is_swa(full_uniform) is False
        assert _spec_is_swa(swa_uniform) is True

        # Mode 1 HMA connector with UniformTypeKVCacheSpecs
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg_uniform = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["model.layers.1.self_attn.attn", "model.layers.3.self_attn.attn"], kv_cache_spec=full_uniform),
                SimpleNamespace(layer_names=["model.layers.0.self_attn.attn", "model.layers.2.self_attn.attn"], kv_cache_spec=swa_uniform),
            ]
        )
        conn = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg_uniform)
        assert conn.is_hma and conn.num_groups == 2
        assert conn._groups[0].kind == "full" and conn._groups[0].head_dim == 512 and conn._groups[0].num_kv_heads == 2
        assert conn._groups[1].kind == "swa" and conn._groups[1].head_dim == 256 and conn._groups[1].sliding_window == 64

        # Empty inner specs MUST raise ValueError
        kv_cfg_empty = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0"], kv_cache_spec=_FakeUniformTypeKVCacheSpecs({})),
                SimpleNamespace(layer_names=["l1"], kv_cache_spec=swa_uniform),
            ]
        )
        with pytest.raises(ValueError, match="empty"):
            OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg_empty)

        # Mixed inner specs (Full + SWA inside one UniformTypeKVCacheSpecs) MUST raise ValueError
        mixed_uniform = _FakeUniformTypeKVCacheSpecs(
            {
                "l0": _FakeFullAttentionSpec(2, 512, 16),
                "l1": _FakeSlidingWindowSpec(8, 256, 64, 16),
            }
        )
        kv_cfg_mixed = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"], kv_cache_spec=mixed_uniform),
                SimpleNamespace(layer_names=["l2"], kv_cache_spec=swa_uniform),
            ]
        )
        with pytest.raises(ValueError, match="mixed inner kv_cache_specs"):
            OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg_mixed)

    @pytest.mark.parametrize("async_load", [False, True])
    def test_p1_step5_swa_null_dst_block_for_required_live_block_rejected(self, async_load):
        """P1 (Step 5): Passing dst_blk == 0 at a required live SWA block (logical_blk >= req_start) MUST fail."""
        extra = {
            "cache_mode": "ram",
            "pcie_quant": "none",
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
            "async_load": async_load,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=40, dtype=torch.float32, layout="NHD")
        worker.register_kv_caches(caches)

        toks_128 = list(range(700, 700 + 129))  # 8 blocks, W_swa=64 -> req_start = (128-64)//16 = 4
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed-swa-live", token_ids=toks_128,
            block_ids_by_group=[[1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 0, 0, 0, 14, 15, 16, 17, 18]],
            populate_fn=lambda ln, kv, m: kv[:, 1:18].fill_(5.5) if m == 0 else None,
        )

        req_bad = _make_request("null-live-swa", toks_128)
        matched, is_async = sched.get_num_new_matched_tokens(req_bad, 0)
        assert matched == 128 and is_async is async_load

        # logical_blk 4..7 are REQUIRED LIVE (req_start=4), but dst_g1[5] is 0 (null_block)!
        dst_g0 = [21, 22, 23, 24, 25, 26, 27, 28, 29]
        dst_g1_bad = [0, 0, 0, 0, 34, 0, 36, 37, 38]
        for kv in caches.values():
            kv[:, [21, 22, 23, 24, 25, 26, 27, 28, 34, 36, 37]] = -88.0

        sched.update_state_after_alloc(req_bad, _make_hma_blocks([dst_g0, dst_g1_bad]), 128)
        meta_bad = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("null-live-swa", toks_128, [dst_g0, dst_g1_bad], 128, 1)])
        )

        worker.bind_connector_metadata(meta_bad)
        if async_load:
            worker.start_load_kv(_make_forward_context(caches))
            res = worker.get_transfer_results(set())
            assert "null-live-swa" in res.failed_recving
            assert "null-live-swa" in res.finished_recving
        else:
            with pytest.raises(RuntimeError, match="received null block 0 for required live logical block 5"):
                worker.start_load_kv(_make_forward_context(caches))
        worker.clear_connector_metadata()

        assert worker.get_block_ids_with_load_errors() == set()
        assert "null-live-swa" in worker._failed_load_reqs
        # Atomic abort: neither Group 0 nor Group 1 touched!
        for kv in caches.values():
            assert torch.all(kv[:, [21, 22, 23, 24, 25, 26, 27, 28, 34, 36, 37]] == -88.0)

    @pytest.mark.parametrize("view_kind", ["4d_packed_c_hnd", "4d_packed_h_hnd", "4d_packed_c_nhd"])
    def test_vllm_034_4d_kv_cache_views_save_load_roundtrip(self, view_kind):
        """vLLM 0.34.0 4D create_kv_cache_views: save + load mutates original 4D tensor in-place."""
        P, H, B, D = 20, 4, 16, 64
        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=2, num_q_heads=8, num_kv_heads=H, head_dim=D, block_size=B,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"],
                    kv_cache_spec=_FakeFullAttentionSpec(H, D, B),
                )
            ]
        )
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)

        gen = torch.Generator().manual_seed(1234)

        def _make_4d_layer() -> torch.Tensor:
            if view_kind == "4d_packed_c_hnd":
                return torch.zeros((P, H, B, 2 * D), dtype=torch.float32)
            if view_kind == "4d_packed_h_hnd":
                return torch.zeros((P, 2 * H, B, D), dtype=torch.float32)
            return torch.zeros((P, B, H, 2 * D), dtype=torch.float32)

        caches = {
            "model.layers.0.self_attn.attn": _make_4d_layer(),
            "model.layers.1.self_attn.attn": _make_4d_layer(),
        }
        worker.register_kv_caches(caches)

        src_blks = [1, 2, 3, 4]
        dst_blks = [11, 12, 13, 14]
        orig_slices: dict[str, torch.Tensor] = {}
        for ln, kv4d in caches.items():
            rand_blk = torch.randn((len(src_blks),) + tuple(kv4d.shape[1:]), generator=gen, dtype=torch.float32)
            kv4d[src_blks] = rand_blk
            orig_slices[ln] = rand_blk.clone()
            # Plant distinct sentinel on destination blocks before load
            kv4d[dst_blks] = -123.0

        toks = list(range(10, 10 + 65))
        req1 = _make_request("4d-save", toks)
        assert sched.get_num_new_matched_tokens(req1, 0) == (0, False)
        meta1 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("4d-save", toks, [src_blks + [5]], 0, 65)])
        )
        assert len(meta1.saves) == 1
        worker.bind_connector_metadata(meta1)
        for ln, kv4d in caches.items():
            worker.save_kv_layer(ln, kv4d)
        worker.wait_for_save()
        worker.clear_connector_metadata()

        req2 = _make_request("4d-load", toks)
        assert sched.get_num_new_matched_tokens(req2, 0) == (64, False)
        sched.update_state_after_alloc(req2, _make_hma_blocks([dst_blks + [15]]), 64)
        meta2 = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("4d-load", toks, [dst_blks + [15]], 64, 1)])
        )
        assert len(meta2.loads) == 1 and not meta2.loads[0].failed
        worker.bind_connector_metadata(meta2)
        worker.start_load_kv(_make_forward_context(caches))
        worker.clear_connector_metadata()
        assert worker.get_block_ids_with_load_errors() == set()

        # Verify in-place mutation of the original 4D tensor matches saved K & V bit-for-bit!
        for ln, kv4d in caches.items():
            assert torch.equal(kv4d[dst_blks], orig_slices[ln]), f"4D view ({view_kind}) mismatch on {ln}"

    def test_p1_deleted_remote_pp_nvme_shard_and_read_only_observer_preserves_tmp_files(self, tmp_path):
        """P1: Deleting a remote PP shard invalidates warm scheduler index immediately; read-only observer preserves .tmp staging files."""
        nvme_dir = tmp_path / "pp_ro_delete_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        kv_cfg_global = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=list(kv_cfg_global.kv_cache_groups[0].layer_names), kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16)),
            ]
        )
        kv_cfg_stage1 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=list(kv_cfg_global.kv_cache_groups[1].layer_names), kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16)),
            ]
        )

        w_pp0 = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w_pp1 = OasisKVConnector(_make_pp_vcfg(1), KVConnectorRole.WORKER, kv_cfg_stage1, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches_pp0 = _make_hma_paged_kv_caches(kv_cfg_stage0, num_blocks=20, dtype=torch.float32)
        caches_pp1 = _make_hma_paged_kv_caches(kv_cfg_stage1, num_blocks=20, dtype=torch.float32)
        w_pp0.register_kv_caches(caches_pp0)
        w_pp1.register_kv_caches(caches_pp1)

        toks = list(range(1, 66))
        save_meta = OasisKVConnectorMetadata(
            saves=[
                OasisSaveReqMeta(
                    req_id="pp-del-seed",
                    token_ids=toks[:64],
                    block_ids=[1, 2, 3, 4],
                    num_blocks_to_save=4,
                    persist_nvme=True,
                    block_ids_by_group=[[1, 2, 3, 4], [6, 7, 8, 9]],
                    num_blocks_to_save_by_group=[4, 4],
                )
            ]
        )
        for w, cs in ((w_pp0, caches_pp0), (w_pp1, caches_pp1)):
            w.bind_connector_metadata(save_meta)
            for ln, kv in cs.items():
                w.save_kv_layer(ln, kv)
            w.wait_for_save()
            w.clear_connector_metadata()

        # Plant a peer worker's in-progress staging file (with leading dot matching `.*.tmp.*`) inside tp0_pp1/g1/!
        pp1_g1_dir = nvme_dir / "tp0_pp1" / "g1"
        tmp_staging = pp1_g1_dir / ".peer_write.tmp.inprogress"
        tmp_staging.write_bytes(b"in-progress-peer-write")

        # Warm the scheduler index across BOTH stages -> hits 64 tokens AND preserves peer's .tmp.inprogress!
        sched = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cfg_global, share_process_cache=False, nvme_rescan_cooldown_s=60.0)
        assert sched.get_num_new_matched_tokens(_make_request("warm-hit", toks), 0) == (64, False)
        assert tmp_staging.is_file(), "Read-only remote PP observer MUST NOT delete peer's .tmp.inprogress file!"
        assert tmp_staging.read_bytes() == b"in-progress-peer-write"

        # Now delete Stage 1's (SWA) .okvp1 shard on disk WITHOUT clearing scheduler index or waiting for cooldown!
        deleted = list(pp1_g1_dir.glob("*.okvp1"))
        assert len(deleted) == 1
        deleted[0].unlink()

        # Scheduler MUST immediately detect the deleted shard and return (0, False)!
        assert sched.get_num_new_matched_tokens(_make_request("after-delete", toks), 0) == (0, False)

    def test_p1_update_connector_output_failed_recving_suppresses_retry_lookup(self):
        """P1: update_connector_output(failed_recving={'r1'}) suppresses future external hits for 'r1' until cleanup."""
        extra = {
            "cache_mode": "ram",
            "pcie_quant": "none",
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_min_blocks": 2,
            "async_load": True,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=24, dtype=torch.float32)

        toks = list(range(1, 66))
        _run_hma_connector_step(
            sched, worker, caches, req_id="seed-retry", token_ids=toks,
            block_ids_by_group=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
        )

        r1 = _make_request("r1", toks)
        r2 = _make_request("r2", toks)
        assert sched.get_num_new_matched_tokens(r1, 0) == (64, True)

        # Worker reports failed async receive for r1; scheduler must suppress recompute retry external lookup!
        sched.update_connector_output(SimpleNamespace(failed_recving={"r1"}))
        assert "r1" not in sched._matched_hints
        assert sched.get_num_new_matched_tokens(r1, 0) == (0, False)
        # Unrelated request r2 still matches normally!
        assert sched.get_num_new_matched_tokens(r2, 0) == (64, True)

        # Request cleanup removes suppression cleanly; a late failure arriving after abort/cleanup must NOT reinsert!
        sched.request_finished_all_groups(r1, ([1, 2, 3, 4], [6, 7, 8, 9]))
        assert "r1" not in sched._scheduler_failed_recv_reqs
        sched.update_connector_output(SimpleNamespace(failed_recving={"r1"}, finished_recving={"r1"}))
        assert "r1" not in sched._scheduler_failed_recv_reqs
        assert sched.get_num_new_matched_tokens(r1, 0) == (64, True)

    def test_p1_swa_exact_vllm_034_window_boundary_64_w33_b16(self):
        """P1: Exact vLLM 0.34.0 SWA boundary: matched=64, W=33, B=16 -> req_start=2; [0,0,b2,b3] succeeds, [0,0,0,b3] fails."""
        from integrations.vllm.oasiskv_connector import _swa_required_start_block

        assert _swa_required_start_block(64, 33, 16) == 2

        extra = {"cache_mode": "ram", "pcie_quant": "none", "prefix_cache_ram_gb": 0.25, "prefix_cache_min_blocks": 2}
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=33)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        caches = _make_hma_paged_kv_caches(kv_cfg, num_blocks=32, dtype=torch.float32, layout="NHD")
        worker.register_kv_caches(caches)

        for kv in caches.values():
            kv[:, 0] = -999.0  # sentinel null_block

        toks = list(range(500, 500 + 65))  # 64 prefix tokens + 1 tail token
        # Blocks 0 & 1 are skipped by SlidingWindowManager at matched=64, W=33, B=16 -> null_block=0!
        def _pop_w33(ln, kv, m):
            if m == 0:
                kv[:, [1, 2, 3, 4, 13, 14]] = 7.25

        m1, meta1 = _run_hma_connector_step(
            sched, worker, caches, req_id="w33-save", token_ids=toks,
            block_ids_by_group=[[1, 2, 3, 4, 5], [0, 0, 13, 14, 15]],
            populate_fn=_pop_w33,
        )
        assert m1 == 0 and len(meta1.saves) == 1

        # Reload with [0, 0, 23, 24] MUST succeed cleanly without clobbering block 0!
        m2, meta2 = _run_hma_connector_step(
            sched, worker, caches, req_id="w33-load-ok", token_ids=toks,
            block_ids_by_group=[[16, 17, 18, 19, 20], [0, 0, 23, 24, 25]],
        )
        assert m2 == 64 and len(meta2.loads) == 1 and not meta2.loads[0].failed
        assert worker.get_block_ids_with_load_errors() == set()
        for ln, kv in caches.items():
            assert torch.all(kv[:, 0] == -999.0)
        for ln in kv_cfg.kv_cache_groups[1].layer_names:
            assert torch.all(caches[ln][:, [23, 24]] == 7.25)

        # Reload with [0, 0, 0, 24] (null block at logical_blk=2 >= req_start=2) MUST be rejected!
        req_bad = _make_request("w33-load-bad", toks)
        assert sched.get_num_new_matched_tokens(req_bad, 0) == (64, False)
        sched.update_state_after_alloc(req_bad, _make_hma_blocks([[16, 17, 18, 19, 20], [0, 0, 0, 24, 25]]), 64)
        meta_bad = sched.build_connector_meta(
            _make_hma_sched_output(new_reqs=[("w33-load-bad", toks, [[16, 17, 18, 19, 20], [0, 0, 0, 24, 25]], 64, 1)])
        )
        worker.bind_connector_metadata(meta_bad)
        with pytest.raises(RuntimeError, match="received null block 0 for required live logical block 2"):
            worker.start_load_kv(_make_forward_context(caches))
        worker.clear_connector_metadata()

    @pytest.mark.parametrize(
        "bad_manifest",
        [
            {"pp_rank": None, "pp_size": 2, "tp_rank": 0, "tp_size": 1, "owned_groups": {}},
            {"pp_rank": True, "pp_size": 2, "tp_rank": 0, "tp_size": 1, "owned_groups": {}},
            {"pp_rank": 1, "pp_size": 2, "tp_rank": 0, "tp_size": 1, "owned_groups": {"1": {"block_size": None, "head_dim": 256, "num_kv_heads": 8, "num_layers": 2}}},
            {"pp_rank": 1, "pp_size": 2, "tp_rank": 0, "tp_size": 1, "owned_groups": {"1": {"block_size": 16, "head_dim": 256, "num_kv_heads": 8, "num_layers": 2, "sliding_window": "bad"}}},
            "not-a-dict",
        ],
    )
    def test_p2_malformed_pp_stage_groups_manifest_fails_closed(self, tmp_path, bad_manifest):
        """P2: Malformed stage_groups.json (null/bool/corrupt fields) cleanly returns (0, False) without raising."""
        nvme_dir = tmp_path / "pp_malformed_nvme"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        kv_cfg_global = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=list(kv_cfg_global.kv_cache_groups[0].layer_names), kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeSlidingWindowSpec(8, 256, 64, 16)),
            ]
        )
        # Stage 0 publishes valid manifest; Stage 1 has a malformed manifest!
        OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        pp1_dir = nvme_dir / "tp0_pp1"
        (pp1_dir / "g1").mkdir(parents=True, exist_ok=True)
        (pp1_dir / "stage_groups.json").write_text(json.dumps(bad_manifest), encoding="utf-8")

        sched = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cfg_global, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        toks = list(range(1, 66))
        assert sched.get_num_new_matched_tokens(_make_request("malformed-pp", toks), 0) == (0, False)

    def test_p1_read_only_observer_never_unlinks_over_budget_files(self, tmp_path):
        """P1: Over-budget read_only=True observer must NEVER unlink peer .okvp1 or .*.tmp.* files on init/refresh."""
        from oasiskv.config import OasisConfig
        from oasiskv.prefix_cache import OasisKVSnapshot, OasisPrefixCache, PrefixCacheConfig, build_config_sig

        nvme_dir = tmp_path / "ro_over_budget"
        owner_pc = OasisPrefixCache(
            PrefixCacheConfig(
                ram_budget_bytes=0,
                nvme_dir=nvme_dir,
                nvme_budget_bytes=64 * 1024 * 1024,
                cache_mode="nvme",
                fsync_nvme=False,
            )
        )
        cfg = OasisConfig(
            num_layers=1, num_q_heads=2, num_kv_heads=2, head_dim=16, block_size=8,
            max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=1, kv_dtype=torch.float32,
        )
        sig = build_config_sig(cfg, model_id="ro-test")
        snap = OasisKVSnapshot(
            key="",
            seq_len=16,
            n_blocks=2,
            config_sig=sig,
            host_k=torch.randn((1, 1, 2, 2, 8, 16)),
            host_v=torch.randn((1, 1, 2, 2, 8, 16)),
            host_k_scale=None,
            host_v_scale=None,
            index_tensors={},
            kind="prefix",
        )
        owner_pc.put_prefix(list(range(1, 17)), snap, persist_nvme=True)
        okvp_files = list(nvme_dir.glob("*.okvp1"))
        assert len(okvp_files) == 1
        tmp_dot = nvme_dir / ".peer_in_progress.tmp.123"
        tmp_dot.write_bytes(b"staging")

        # Tiny 1-byte budget read_only observer: strictly over budget, yet MUST NOT unlink any file!
        ro_pc = OasisPrefixCache(
            PrefixCacheConfig(
                ram_budget_bytes=0,
                nvme_dir=nvme_dir,
                nvme_budget_bytes=1,
                cache_mode="nvme",
                fsync_nvme=False,
                read_only=True,
            )
        )
        ro_pc.refresh_nvme_index()
        assert okvp_files[0].is_file(), "Read-only observer unlinked peer .okvp1 file during over-budget refresh!"
        assert tmp_dot.is_file(), "Read-only observer unlinked peer .*.tmp.* staging file!"
        hit = ro_pc.match_prefix(list(range(1, 17)), sig, min_blocks=1)
        assert hit is not None and hit[0] == 16
        with pytest.raises(RuntimeError, match="read-only"):
            ro_pc.delete(hit[1])

    @pytest.mark.parametrize("layout_4d", ["packed_c_hnd", "packed_h_hnd"])
    def test_p1_mode2_swa_forward_4d_vllm_034_kv_cache(self, layout_4d):
        """P1: Mode 2 SWA OasisVllmAttentionImpl must unpack & execute cleanly on vLLM 0.34.0 4D KV caches."""
        hq, hkv, d, bs, num_blocks = 4, 2, 32, 8, 8
        impl = OasisVllmAttentionImpl(
            num_heads=hq,
            head_size=d,
            scale=d ** -0.5,
            num_kv_heads=hkv,
            sliding_window=16,
        )
        if layout_4d == "packed_c_hnd":
            kv_cache = torch.zeros((num_blocks, hkv, bs, 2 * d), dtype=torch.float32)
        else:
            kv_cache = torch.zeros((num_blocks, 2 * hkv, bs, d), dtype=torch.float32)

        from integrations.vllm.oasiskv_backend import OasisVllmAttentionMetadata

        layer = SimpleNamespace(layer_name="model.layers.0.self_attn.attn", layer_idx=0)
        q = torch.randn((4, hq, d), dtype=torch.float32)
        k = torch.randn((4, hkv, d), dtype=torch.float32)
        v = torch.randn((4, hkv, d), dtype=torch.float32)
        # Slot mapping: block 1, slots 8..11
        slot_mapping = torch.tensor([8, 9, 10, 11], dtype=torch.int64)
        block_table = torch.tensor([[1, 0]], dtype=torch.int32)
        meta = OasisVllmAttentionMetadata(
            num_actual_tokens=4,
            num_reqs=1,
            is_decode=False,
            prefill_token_offset=0,
            prefill_rows=[0],
            prefill_prefix_lens=[0],
            prefill_query_lens=[4],
            logical_block_table=block_table,
            slot_mapping=slot_mapping,
        )
        out = torch.empty_like(q)
        res = impl.forward(layer, q, k, v, kv_cache, meta, output=out)
        assert res.shape == (4, hq, d)
        assert torch.isfinite(res).all()
        # Verify KV was written into block 1 of the original 4D tensor!
        assert kv_cache[1].abs().sum().item() > 0.0

    def test_p1_swa_extra_retained_tokens_boundary(self):
        """SWA boundary honors vLLM SlidingWindowSpec.extra_retained_tokens."""
        from integrations.vllm.oasiskv_connector import _swa_required_start_block

        assert _swa_required_start_block(64, 33, 16, extra_retained_tokens=0) == 2
        assert _swa_required_start_block(64, 33, 16, extra_retained_tokens=16) == 1

        spec_ret = _FakeSlidingWindowSpec(8, 256, 33, 16)
        spec_ret.extra_retained_tokens = 16
        kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=["l2", "l3"], kv_cache_spec=spec_ret),
            ]
        )
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1},
        )
        c = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        assert c._groups[1].extra_retained_tokens == 16
        assert c._groups[1].config_sig.get("extra_retained_tokens") == 16

    def test_p2_stage_groups_permission_error_fails_closed(self, tmp_path, monkeypatch):
        """P2: OSError/PermissionError during stage_groups.json is_file() check returns (0, False) cleanly."""
        nvme_dir = tmp_path / "pp_perm_err"
        extra = {
            "cache_mode": "nvme",
            "pcie_quant": "none",
            "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_ram_gb": 0.0,
            "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }
        vcfg = _make_fake_vllm_config(
            num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
            kv_dtype=torch.float32, extra_config=extra,
        )
        vcfg.parallel_config.pipeline_parallel_size = 2
        vcfg.parallel_config.pp_rank = 0
        kv_cfg = _make_hma_gemma4_kv_cache_config(full_hkv=2, full_hd=512, swa_hkv=8, swa_hd=256, swa_window=64)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)

        orig_is_file = Path.is_file

        def _boom_is_file(self_p: Path):
            if self_p.name == "stage_groups.json":
                raise PermissionError("simulated EACCES")
            return orig_is_file(self_p)

        monkeypatch.setattr(Path, "is_file", _boom_is_file)
        assert sched.get_num_new_matched_tokens(_make_request("perm-req", list(range(1, 66))), 0) == (0, False)

    def test_p1_read_only_peek_session_corrupt_crc_does_not_unlink(self, tmp_path):
        """P1: Read-only observer peek_session() on a CRC-corrupted peer file raises without unlinking."""
        from oasiskv.config import OasisConfig
        from oasiskv.prefix_cache import OasisKVSnapshot, OasisPrefixCache, PrefixCacheConfig, build_config_sig

        nvme_dir = tmp_path / "ro_corrupt_sess"
        owner_pc = OasisPrefixCache(
            PrefixCacheConfig(
                ram_budget_bytes=0, nvme_dir=nvme_dir, nvme_budget_bytes=64 * 1024 * 1024,
                cache_mode="nvme", fsync_nvme=False,
            )
        )
        cfg = OasisConfig(
            num_layers=1, num_q_heads=2, num_kv_heads=2, head_dim=16, block_size=8,
            max_seq_len=64, resident_tokens=32, sink_blocks=1, local_blocks=1, kv_dtype=torch.float32,
        )
        snap = OasisKVSnapshot(
            key="sess-1", seq_len=16, n_blocks=2, config_sig=build_config_sig(cfg, model_id="ro-sess"),
            host_k=torch.randn((1, 1, 2, 2, 8, 16)), host_v=torch.randn((1, 1, 2, 2, 8, 16)),
            host_k_scale=None, host_v_scale=None, index_tensors={}, kind="session",
        )
        dst = owner_pc.spill_session("sess-1", snap)
        assert dst is not None and dst.is_file()

        # Open read-only observer first, then corrupt payload bytes at end of file so CRC fails
        ro_pc = OasisPrefixCache(
            PrefixCacheConfig(
                ram_budget_bytes=0, nvme_dir=nvme_dir, nvme_budget_bytes=64 * 1024 * 1024,
                cache_mode="nvme", fsync_nvme=False, verify_crc=True, read_only=True,
            )
        )
        raw = bytearray(dst.read_bytes())
        raw[-1] ^= 0xFF
        dst.write_bytes(bytes(raw))

        with pytest.raises(ValueError):
            ro_pc.peek_session("sess-1")
        assert dst.is_file(), "Read-only observer peek_session() unlinked peer's .okvp1 file on CRC mismatch!"

    def test_p1_mode2_swa_4d_ambiguous_shape_requires_explicit_layout_and_writes_nhd(self):
        """P1: Registered backend defaults to vLLM 0.34.0 logical [P, H, B, C] (HND) so (P, 16, 16, 2*D) works
        out of the box, while explicit kv_layout='NHD' unpacks and writes into NHD slots accurately."""
        from integrations.vllm.oasiskv_backend import OasisVllmAttentionMetadata

        # 1. Valid vLLM 0.34.0 packed-channel view with H=16, B=16 -> (P, 16, 16, 2*D) through default registered backend!
        hq16, hkv16, d16, bs16 = 16, 16, 16, 16
        kv_vllm_034 = torch.zeros((4, hkv16, bs16, 2 * d16), dtype=torch.float32)
        impl_default = OasisVllmAttentionImpl(
            num_heads=hq16, head_size=d16, scale=d16 ** -0.5, num_kv_heads=hkv16, sliding_window=16
        )
        q16 = torch.randn((3, hq16, d16))
        k16 = torch.ones((3, hkv16, d16)) * 1.25
        v16 = torch.ones((3, hkv16, d16)) * -3.5
        meta16 = OasisVllmAttentionMetadata(
            num_actual_tokens=3, num_reqs=1, is_decode=False, prefill_token_offset=0,
            prefill_rows=[0], prefill_prefix_lens=[0], prefill_query_lens=[3],
            logical_block_table=torch.tensor([[1, 0]], dtype=torch.int32),
            slot_mapping=torch.tensor([16, 17, 18], dtype=torch.int64),
        )
        layer = SimpleNamespace(layer_name="l0", layer_idx=0)
        out16 = torch.empty_like(q16)
        impl_default.forward(layer, q16, k16, v16, kv_vllm_034, meta16, output=out16)
        assert torch.allclose(kv_vllm_034[1, :, 0:3, :d16], torch.full((hkv16, 3, d16), 1.25))
        assert torch.allclose(kv_vllm_034[1, :, 0:3, d16:], torch.full((hkv16, 3, d16), -3.5))

        # 2. Explicit NHD with H=8, B=16 -> (P, 16, 16, D) writes into dim 1 (block slots) and dim 2 (K=0..H-1, V=H..2H-1)
        hq, hkv, d, bs, num_blocks = 8, 8, 16, 16, 4
        kv_ambig = torch.zeros((num_blocks, bs, 2 * hkv, d), dtype=torch.float32)
        impl_nhd = OasisVllmAttentionImpl(
            num_heads=hq, head_size=d, scale=d ** -0.5, num_kv_heads=hkv, sliding_window=16, kv_layout="NHD"
        )
        q = torch.randn((3, hq, d))
        k = torch.ones((3, hkv, d)) * 2.5
        v = torch.ones((3, hkv, d)) * -4.0
        out = torch.empty_like(q)
        impl_nhd.forward(layer, q, k, v, kv_ambig, meta16, output=out)
        assert torch.allclose(kv_ambig[1, 0:3, :hkv, :], torch.full((3, hkv, d), 2.5))
        assert torch.allclose(kv_ambig[1, 0:3, hkv:, :], torch.full((3, hkv, d), -4.0))
        assert (kv_ambig[1, 3:, :, :] == 0.0).all()

    def test_p1_pp_remote_extra_retained_tokens_mismatch_fails_closed(self, tmp_path):
        """P1: Scheduler must fail closed when peer PP manifest advertises different extra_retained_tokens."""
        nvme_dir = tmp_path / "pp_ret_mismatch"
        extra = {
            "cache_mode": "nvme", "pcie_quant": "none", "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0, "prefix_cache_ram_gb": 0.0, "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        # Peer stage 1 advertises extra_retained_tokens=16, while scheduler has extra_retained_tokens=0
        swa_spec_peer = _FakeSlidingWindowSpec(8, 256, 33, 16)
        swa_spec_peer.extra_retained_tokens = 16
        swa_spec_sched = _FakeSlidingWindowSpec(8, 256, 33, 16)
        swa_spec_sched.extra_retained_tokens = 0

        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=[], kv_cache_spec=swa_spec_sched),
            ]
        )
        kv_cfg_stage1 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=["l2", "l3"], kv_cache_spec=swa_spec_peer),
            ]
        )
        kv_cfg_sched = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=["l2", "l3"], kv_cache_spec=swa_spec_sched),
            ]
        )

        w0 = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w1 = OasisKVConnector(_make_pp_vcfg(1), KVConnectorRole.WORKER, kv_cfg_stage1, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches0 = _make_hma_paged_kv_caches(kv_cfg_stage0, num_blocks=12, dtype=torch.float32)
        caches1 = _make_hma_paged_kv_caches(kv_cfg_stage1, num_blocks=12, dtype=torch.float32)
        w0.register_kv_caches(caches0)
        w1.register_kv_caches(caches1)

        toks = list(range(1, 66))
        save_meta = OasisKVConnectorMetadata(
            saves=[
                OasisSaveReqMeta(
                    req_id="seed-ret", token_ids=toks[:64], block_ids=[1, 2, 3, 4], num_blocks_to_save=4,
                    persist_nvme=True, block_ids_by_group=[[1, 2, 3, 4], [0, 6, 7, 8]],
                    num_blocks_to_save_by_group=[4, 4],
                )
            ]
        )
        for w, cs in ((w0, caches0), (w1, caches1)):
            w.bind_connector_metadata(save_meta)
            for ln, kv in cs.items():
                w.save_kv_layer(ln, kv)
            w.wait_for_save()
            w.clear_connector_metadata()

        sched = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cfg_sched, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        assert sched.get_num_new_matched_tokens(_make_request("ret-mismatch", toks), 0) == (0, False)

    @pytest.mark.parametrize("bad_ret_val", [True, 1.0])
    def test_p1_pp_same_rank_manifest_rejects_bool_and_float_retention(self, tmp_path, bad_ret_val):
        """P1: Same-rank manifest fast path must validate exact int types before dict equality (1 == True == 1.0)."""
        nvme_dir = tmp_path / "pp_same_rank_type"
        extra = {
            "cache_mode": "nvme", "pcie_quant": "none", "prefix_cache_dir": str(nvme_dir),
            "prefix_cache_nvme_gb": 1.0, "prefix_cache_ram_gb": 0.0, "prefix_cache_min_blocks": 2,
            "prefix_cache_fsync": False,
        }

        def _make_pp_vcfg(pp_rank: int):
            c = _make_fake_vllm_config(
                num_layers=4, num_q_heads=16, num_kv_heads=8, head_dim=256, block_size=16,
                kv_dtype=torch.float32, extra_config=extra,
            )
            c.parallel_config.pipeline_parallel_size = 2
            c.parallel_config.pp_rank = pp_rank
            return c

        swa_spec = _FakeSlidingWindowSpec(8, 256, 33, 16)
        swa_spec.extra_retained_tokens = 1
        kv_cfg_stage0 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=["l2"], kv_cache_spec=swa_spec),
            ]
        )
        kv_cfg_stage1 = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[], kv_cache_spec=_FakeFullAttentionSpec(2, 512, 16)),
                SimpleNamespace(layer_names=["l3"], kv_cache_spec=swa_spec),
            ]
        )
        w0 = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.WORKER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        w1 = OasisKVConnector(_make_pp_vcfg(1), KVConnectorRole.WORKER, kv_cfg_stage1, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches0 = _make_hma_paged_kv_caches(kv_cfg_stage0, num_blocks=12, dtype=torch.float32)
        caches1 = _make_hma_paged_kv_caches(kv_cfg_stage1, num_blocks=12, dtype=torch.float32)
        w0.register_kv_caches(caches0)
        w1.register_kv_caches(caches1)

        toks = list(range(1, 66))
        save_meta = OasisKVConnectorMetadata(
            saves=[
                OasisSaveReqMeta(
                    req_id="seed-bool", token_ids=toks[:64], block_ids=[1, 2, 3, 4], num_blocks_to_save=4,
                    persist_nvme=True, block_ids_by_group=[[1, 2, 3, 4], [0, 6, 7, 8]],
                    num_blocks_to_save_by_group=[4, 4],
                )
            ]
        )
        for w, cs in ((w0, caches0), (w1, caches1)):
            w.bind_connector_metadata(save_meta)
            for ln, kv in cs.items():
                w.save_kv_layer(ln, kv)
            w.wait_for_save()
            w.clear_connector_metadata()

        # Tamper stage 0's own manifest (same rank as scheduler!) with bool True or float 1.0
        m0_path = nvme_dir / "tp0_pp0" / "stage_groups.json"
        m0 = json.loads(m0_path.read_text(encoding="utf-8"))
        m0["owned_groups"]["1"]["extra_retained_tokens"] = bad_ret_val
        m0_path.write_text(json.dumps(m0), encoding="utf-8")

        sched = OasisKVConnector(_make_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cfg_stage0, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        assert sched.get_num_new_matched_tokens(_make_request("bool-ret", toks), 0) == (0, False)
