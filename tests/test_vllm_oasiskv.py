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
from typing import Any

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
    CommonAttentionMetadata,
    KVConnectorRole,
    LOCAL_VLLM_REGISTRY,
    OasisKVConnector,
    OasisKVConnectorMetadata,
    OasisVllmAttentionBackend,
    OasisVllmAttentionImpl,
    OasisVllmAttentionMetadataBuilder,
    OasisVllmConfig,
    OasisVllmCoordinator,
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

    def test_plugin_register_is_reentrant(self):
        res1 = register()
        res2 = register()
        assert res1["attention_backend_registered"] is True
        assert res1["kv_connector_registered"] is True
        assert res2 == res1
        assert "CUSTOM" in LOCAL_VLLM_REGISTRY or res1["vllm_available"]

    def test_connector_import_does_not_pull_sglang_or_backend(self):
        """L4: importing Mode 1 connector must remain decoupled from Mode 2 SGLang/FlashInfer modules."""
        import subprocess

        code = (
            "import sys; "
            "import integrations.vllm.oasiskv_connector; "
            "assert 'integrations.vllm.oasiskv_backend' not in sys.modules; "
            "assert 'integrations.sglang' not in sys.modules; "
            "assert 'integrations.sglang.oasiskv_memory_pool' not in sys.modules"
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
        assert OasisVllmAttentionBackend.get_name() == "OASISKV"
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
        cam_no_ids = CommonAttentionMetadata(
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

        cam_bad_idx = CommonAttentionMetadata(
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
        cam_d1 = CommonAttentionMetadata(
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

        cam_d2 = CommonAttentionMetadata(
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
            cam_p = CommonAttentionMetadata(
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
            cam_mix = CommonAttentionMetadata(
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
            cam_cap = CommonAttentionMetadata(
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

