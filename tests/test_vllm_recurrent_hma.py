"""Track D: vLLM V1 Mode 1 recurrent HMA support (`MambaSpec` groups) for `OasisKVConnector`.

Covers hybrid Gated DeltaNet + Full attention (Qwen3.5/3.6/3.8 geometry) and Mamba2 + Full attention
(Granite-4.0-H geometry) with:
  - tuple-of-state-tensors AND vLLM 0.34.0 packed raw page (`uint8 [num_blocks, page_size_bytes]`) layouts
  - `cache_mode` ram / nvme / mixed and cold restart (fresh connectors reloading `.okvp1` from disk)
  - the exact-boundary invariant (`mamba_cache_mode="none"` never reuses a longer state for a shorter
    prefix; `"align"` shrinks to the deepest exact checkpoint)
  - lossless recurrent round trips (`torch.equal`) even when attention KV uses WHT-INT4 / INT8
  - signature isolation (TP rank, mamba_type, shapes, dtypes) and fail-loudly rejection of MLA/unknown specs.
"""

from __future__ import annotations

import enum
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import pytest
import torch
import torch.nn.functional as F

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from oasiskv.integrations.vllm.oasiskv_connector import (  # noqa: E402
    KVConnectorRole,
    OasisKVConnector,
    OasisKVConnectorMetadata,
    SupportsHMA,
    _detect_recurrent_layer_layout,
    _extract_recurrent_geom,
    _read_recurrent_block,
    _write_recurrent_block,
    clear_shared_connector_caches,
)
from oasiskv.prefix_cache import chain_block_hashes, config_sig_namespace  # noqa: E402


# ===================================================================== vLLM 0.34.0 spec stand-ins


class MambaAttentionBackendEnum(enum.Enum):
    MAMBA1 = "mamba1"
    MAMBA2 = "mamba2"
    GDN_ATTN = "gdn_attn"


class MambaSpec:
    """Faithful stand-in for `vllm.v1.kv_cache_interface.MambaSpec` (vLLM 0.34.0 fields + page packing)."""

    def __init__(
        self,
        *,
        block_size: int,
        shapes: Any,
        dtypes: Any,
        state_alignment: int = 1,
        page_size_padded: int | None = None,
        mamba_type: Any = MambaAttentionBackendEnum.MAMBA2,
        mamba_cache_mode: str = "none",
        num_speculative_blocks: int = 0,
        tp_replicated: bool = False,
    ) -> None:
        self.block_size = block_size
        self.shapes = shapes
        self.dtypes = dtypes
        self.state_alignment = state_alignment
        self.page_size_padded = page_size_padded
        self.mamba_type = mamba_type
        self.mamba_cache_mode = mamba_cache_mode
        self.num_speculative_blocks = num_speculative_blocks
        self.tp_replicated = tp_replicated

    @property
    def state_content_size_bytes(self) -> int:
        return sum(_round_up(math.prod(sh) * _esize(dt), self.state_alignment) for sh, dt in zip(self.shapes, self.dtypes))

    @property
    def page_size_bytes(self) -> int:
        return self.page_size_padded if self.page_size_padded is not None else self.state_content_size_bytes


class FullAttentionSpec:
    def __init__(self, num_kv_heads: int, head_size: int, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = block_size
        self.sliding_window = None


class SlidingWindowSpec:
    def __init__(self, num_kv_heads: int, head_size: int, sliding_window: int, block_size: int = 16) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.sliding_window = sliding_window
        self.block_size = block_size


class MLAAttentionSpec:
    def __init__(self, block_size: int = 16) -> None:
        self.num_kv_heads = 1
        self.head_size = 576
        self.block_size = block_size
        self.use_mla = True


class HiddenStateCacheSpec:
    """Unknown non-attention, non-Mamba spec (no KV geometry)."""

    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size


class CustomRecurrentStateSpec:
    """Recurrent-looking custom spec that is NOT a MambaSpec: must be rejected, never guessed at."""

    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size
        self.shapes = ((8, 3),)
        self.dtypes = (torch.float32,)


def _round_up(n: int, a: int) -> int:
    return -(-n // a) * a


def _esize(dt: torch.dtype) -> int:
    return torch.empty((), dtype=dt).element_size()


# ===================================================================== model geometries


def _gdn_spec(
    *,
    mamba_cache_mode: str = "none",
    block_size: int = 4096,
    packed: bool = False,
    shapes: Any = ((96, 3), (4, 16, 16)),
    dtypes: Any = (torch.bfloat16, torch.float32),
    mamba_type: Any = MambaAttentionBackendEnum.GDN_ATTN,
    tp_replicated: bool = False,
) -> MambaSpec:
    """Qwen3.5/3.6/3.8 Gated DeltaNet (scaled down): conv (dim, state_len) BF16 + delta-rule state FP32."""
    spec = MambaSpec(
        block_size=block_size,
        shapes=shapes,
        dtypes=dtypes,
        state_alignment=64 if packed else 1,
        mamba_type=mamba_type,
        mamba_cache_mode=mamba_cache_mode,
        tp_replicated=tp_replicated,
    )
    if packed:
        spec.page_size_padded = _round_up(spec.state_content_size_bytes, 1024)
    return spec


def _granite_spec(*, tp_replicated: bool, mamba_cache_mode: str = "none", block_size: int = 4096) -> MambaSpec:
    """Granite-4.0-H Mamba2 (scaled down): conv (dim, state_len) + SSM (heads, head_dim, d_state), both BF16."""
    return MambaSpec(
        block_size=block_size,
        shapes=((160, 3), (8, 16, 32)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
        mamba_cache_mode=mamba_cache_mode,
        tp_replicated=tp_replicated,
    )


def _qwen35_kv_cfg(mamba_spec: MambaSpec, *, attn_block_size: int = 16) -> Any:
    """Group 0: GDN linear-attention layers; group 1: full attention every 4th layer (Qwen3-Next style)."""
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[f"model.layers.{i}.linear_attn" for i in (0, 1, 2, 4, 5, 6)],
                kv_cache_spec=mamba_spec,
            ),
            SimpleNamespace(
                layer_names=["model.layers.3.self_attn.attn", "model.layers.7.self_attn.attn"],
                kv_cache_spec=FullAttentionSpec(2, 64, attn_block_size),
            ),
        ]
    )


def _granite_kv_cfg(mamba_spec: MambaSpec) -> Any:
    """Group 0: full attention; group 1: Mamba2 mixers (Granite-4.0-H interleave)."""
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["model.layers.2.self_attn.attn"],
                kv_cache_spec=FullAttentionSpec(4, 64, 16),
            ),
            SimpleNamespace(
                layer_names=[f"model.layers.{i}.mamba.mixer" for i in (0, 1, 3)],
                kv_cache_spec=mamba_spec,
            ),
        ]
    )


def _vcfg(extra: dict[str, Any], *, kv_dtype: torch.dtype = torch.bfloat16, parallel: Any = None,
          model_id: str = "qwen3.5-gdn-hybrid-test") -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_id,
            dtype=kv_dtype,
            hf_config=SimpleNamespace(num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2, head_dim=64),
        ),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        parallel_config=parallel or SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OasisKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra),
        ),
    )


def _extra(cache_mode: str, pcie_quant: str, nvme_dir: Path | None) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "cache_mode": cache_mode,
        "pcie_quant": pcie_quant,
        "prefix_cache_min_blocks": 2,
        "prefix_cache_fsync": False,
    }
    if cache_mode in ("nvme", "mixed"):
        assert nvme_dir is not None
        extra["prefix_cache_dir"] = str(nvme_dir)
        extra["prefix_cache_nvme_gb"] = 1.0
    if cache_mode in ("ram", "mixed"):
        extra["prefix_cache_ram_gb"] = 0.5
    else:
        extra["prefix_cache_ram_gb"] = 0.0
    if cache_mode == "mixed":
        extra["persist_nvme"] = True
    return extra


# ===================================================================== independent cache layout helpers


def _make_caches(kv_cfg: Any, *, num_blocks: int, attn_dtype: torch.dtype, packed: bool) -> dict[str, Any]:
    caches: dict[str, Any] = {}
    for grp in kv_cfg.kv_cache_groups:
        spec = grp.kv_cache_spec
        for ln in grp.layer_names:
            if isinstance(spec, MambaSpec):
                if packed:
                    caches[ln] = torch.zeros((num_blocks, spec.page_size_bytes), dtype=torch.uint8)
                else:
                    caches[ln] = tuple(torch.zeros((num_blocks, *sh), dtype=dt) for sh, dt in zip(spec.shapes, spec.dtypes))
            else:
                caches[ln] = torch.zeros(
                    (2, num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size), dtype=attn_dtype
                )
    return caches


def _state_offsets(spec: MambaSpec) -> list[tuple[int, int]]:
    out, cur = [], 0
    for sh, dt in zip(spec.shapes, spec.dtypes):
        nb = math.prod(sh) * _esize(dt)
        out.append((cur, nb))
        cur += _round_up(nb, spec.state_alignment)
    return out


def _poke_state(kv: Any, spec: MambaSpec, blk: int, states: Sequence[torch.Tensor]) -> None:
    """Simulate a Mamba/GDN kernel writing `states` into physical block `blk`."""
    if isinstance(kv, tuple):
        for t, s in zip(kv, states):
            t[blk] = s
        return
    for (off, nb), s in zip(_state_offsets(spec), states):
        kv[blk, off : off + nb] = s.contiguous().view(torch.uint8).reshape(-1)


def _peek_state(kv: Any, spec: MambaSpec, blk: int) -> list[torch.Tensor]:
    if isinstance(kv, tuple):
        return [t[blk].clone() for t in kv]
    return [
        kv[blk, off : off + nb].clone().view(dt).reshape(sh)
        for (off, nb), sh, dt in zip(_state_offsets(spec), spec.shapes, spec.dtypes)
    ]


def _rand_states(spec: MambaSpec, gen: torch.Generator) -> list[torch.Tensor]:
    return [torch.randn(sh, generator=gen).to(dt) for sh, dt in zip(spec.shapes, spec.dtypes)]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


# ===================================================================== scheduler + worker lifecycle


def _req(req_id: str, toks: Sequence[int]) -> Any:
    return SimpleNamespace(request_id=req_id, prompt_token_ids=list(toks))


def _blocks(by_group: Sequence[Sequence[int]]) -> Any:
    nested = tuple(list(g) for g in by_group)
    return SimpleNamespace(get_block_ids=lambda: nested)


def _new_req_output(req_id: str, toks: Sequence[int], by_group: Sequence[Sequence[int]], n_comp: int, n_sched: int) -> Any:
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=req_id,
                prompt_token_ids=list(toks),
                block_ids=tuple(list(g) for g in by_group),
                num_computed_tokens=n_comp,
            )
        ],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={req_id: n_sched},
        finished_req_ids=set(),
    )


def _fwd_ctx(caches: dict[str, Any]) -> Any:
    return SimpleNamespace(
        no_compile_layers={ln: SimpleNamespace(kv_cache=kv) for ln, kv in caches.items()},
        virtual_engine=0,
    )


def _run_step(
    sched: OasisKVConnector,
    worker: OasisKVConnector,
    caches: dict[str, Any],
    *,
    req_id: str,
    toks: Sequence[int],
    by_group: Sequence[Sequence[int]],
    populate: Callable[[int], None] | None = None,
    after_load: Callable[[], None] | None = None,
) -> tuple[int, OasisKVConnectorMetadata]:
    """One full vLLM V1 lifecycle: lookup -> alloc -> meta -> load -> (forward) -> save -> finish."""
    req = _req(req_id, toks)
    matched, _ = sched.get_num_new_matched_tokens(req, 0)
    m = int(matched or 0)
    sched.update_state_after_alloc(req, _blocks(by_group), m)
    meta = sched.build_connector_meta(_new_req_output(req_id, toks, by_group, m, len(toks) - m))
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(_fwd_ctx(caches))
    if after_load is not None:
        after_load()
    if populate is not None:
        populate(m)
    for ln, kv in caches.items():
        worker.wait_for_layer_load(ln)
        worker.save_kv_layer(ln, kv, attn_metadata=None)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    finished, params = sched.request_finished_all_groups(req, tuple(list(g) for g in by_group))
    assert (finished, params) == (False, None)
    return m, meta


def _group_idx(conn: OasisKVConnector, kind: str) -> int:
    return next(g.group_idx for g in conn._groups if g.kind == kind)


class _FakeBlock:
    """vLLM 0.34 `KVCacheBlock` stand-in: `block_hash_num_tokens` is the exact token count a hashed block covers."""

    def __init__(self, block_id: int, hash_tokens: int | None = None) -> None:
        self.block_id = block_id
        self.block_hash_num_tokens = hash_tokens
        self.is_null = block_id == 0


class _FakeKVCacheManager:
    """Scheduler `KVCacheManager` stand-in exposing `get_blocks(req_id) -> KVCacheBlocks(blocks=...)`."""

    def __init__(self) -> None:
        self.tables: dict[str, list[list[_FakeBlock]]] = {}

    def set(self, req_id: str, by_group: Sequence[Sequence[int]], hashes: dict[int, dict[int, int]] | None = None) -> None:
        hashes = hashes or {}
        self.tables[req_id] = [
            [_FakeBlock(int(b), hashes.get(gi, {}).get(i)) for i, b in enumerate(blks)] for gi, blks in enumerate(by_group)
        ]

    def get_blocks(self, req_id: str) -> Any:
        tbl = self.tables.get(req_id)
        if tbl is None:
            return None
        ids = tuple([b.block_id for b in g] for g in tbl)
        return SimpleNamespace(blocks=tuple(tbl), get_block_ids=lambda: ids)


# ===================================================================== tests


@pytest.fixture(autouse=True)
def _isolate_shared_caches():
    clear_shared_connector_caches()
    yield
    clear_shared_connector_caches()


class TestQwen35GatedDeltaNetHybrid:
    @pytest.mark.parametrize("packed", [False, True], ids=["tuple", "packed"])
    @pytest.mark.parametrize("cache_mode", ["ram", "nvme", "mixed"])
    def test_gdn_full_roundtrip_exact_boundary_and_cold_restart(self, tmp_path, cache_mode, packed):
        nvme_dir = tmp_path / f"gdn_{cache_mode}_{int(packed)}"
        vcfg = _vcfg(_extra(cache_mode, "wht_int4", nvme_dir))
        spec = _gdn_spec(packed=packed)
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, nvme_rescan_cooldown_s=0.0)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, nvme_rescan_cooldown_s=0.0)
        assert isinstance(sched, SupportsHMA) and sched.has_recurrent_groups
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=24, attn_dtype=torch.bfloat16, packed=packed)
        worker.register_kv_caches(caches)

        sigs = sched.group_config_sigs
        assert sigs[gdn]["vllm_connector"] == "okvp1_hma_v2" and sigs[attn]["vllm_connector"] == "okvp1_hma_v2"
        assert sigs[gdn]["pcie_quant"] == "none" and sigs[gdn]["lossless"] is True
        assert sigs[attn]["pcie_quant"] == "wht_int4"
        assert sigs[gdn]["mamba_type"] == "GDN_ATTN" and sigs[gdn]["state_dtypes"] == ["bfloat16", "float32"]

        gen = torch.Generator().manual_seed(35)
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names
        src_state = {ln: _rand_states(spec, gen) for ln in gdn_layers}
        src_kv = {ln: torch.randn((2, 4, 16, 2, 64), generator=gen, dtype=torch.bfloat16) for ln in attn_layers}

        toks = list(range(500, 564))  # 64-token prompt == exactly 4 attention blocks
        save_by_group = [[], []]
        save_by_group[gdn] = [7]
        save_by_group[attn] = [1, 2, 3, 4, 5]

        def _forward(m: int) -> None:
            assert m == 0
            for ln in attn_layers:
                caches[ln][:, [1, 2, 3, 4]] = src_kv[ln]
            for ln in gdn_layers:
                _poke_state(caches[ln], spec, 7, src_state[ln])

        m1, meta1 = _run_step(sched, worker, caches, req_id="save", toks=toks, by_group=save_by_group, populate=_forward)
        assert m1 == 0 and len(meta1.saves) == 1
        assert meta1.saves[0].recurrent_boundaries == [64]
        assert meta1.saves[0].recurrent_block_ids_by_group[gdn] == [7]
        assert meta1.saves[0].num_blocks_to_save_by_group[gdn] == 0
        if cache_mode in ("nvme", "mixed"):
            assert len(list((nvme_dir / f"g{gdn}").glob("*.okvp1"))) == 1
            assert len(list((nvme_dir / f"g{attn}").glob("*.okvp1"))) == 1

        # Exact-boundary invariant: a 48-token prefix (attention covers it!) MUST NOT reuse the 64-token state.
        assert sched.get_num_new_matched_tokens(_req("p48", toks[:48] + [9]), 0) == (0, False)
        # The identical 64-token prompt leaves its last token uncached -> only 48 searchable -> no exact state.
        assert sched.get_num_new_matched_tokens(_req("p64", toks), 0) == (0, False)

        if cache_mode in ("nvme", "mixed"):
            clear_shared_connector_caches()
            sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
            worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
            caches = _make_caches(kv_cfg, num_blocks=24, attn_dtype=torch.bfloat16, packed=packed)
            worker.register_kv_caches(caches)
            assert sched.get_num_new_matched_tokens(_req("p48-cold", toks[:48] + [9]), 0) == (0, False)

        # Poison the destination state block, the shared null block, and the attention targets.
        for ln in gdn_layers:
            _poke_state(caches[ln], spec, 17, _rand_states(spec, gen))
            _poke_state(caches[ln], spec, 0, [torch.full(sh, -7.0).to(dt) for sh, dt in zip(spec.shapes, spec.dtypes)])
        null_before = {ln: _peek_state(caches[ln], spec, 0) for ln in gdn_layers}

        load_by_group = [[], []]
        load_by_group[gdn] = [17]
        load_by_group[attn] = [11, 12, 13, 14, 15, 16]
        cont = toks + list(range(7000, 7016))  # 64-token continuation + 16 new tokens

        def _check_loaded() -> None:
            for ln in gdn_layers:
                got = _peek_state(caches[ln], spec, 17)
                for i, (g_t, s_t) in enumerate(zip(got, src_state[ln])):
                    assert g_t.dtype == s_t.dtype and torch.equal(g_t, s_t), f"{ln} state{i} not bit-exact"
                for g_t, n_t in zip(_peek_state(caches[ln], spec, 0), null_before[ln]):
                    assert torch.equal(g_t, n_t), "null block 0 clobbered"
            for ln in attn_layers:
                assert _cos(caches[ln][:, [11, 12, 13, 14]], src_kv[ln]) > 0.98

        m2, meta2 = _run_step(sched, worker, caches, req_id="load", toks=cont, by_group=load_by_group, after_load=_check_loaded)
        assert m2 == 64
        assert len(meta2.loads) == 1 and not meta2.loads[0].failed
        assert meta2.loads[0].block_ids_by_group[gdn] == [17]
        assert worker.get_block_ids_with_load_errors() == set()

        # Already-computed tokens >= the exact boundary -> nothing to load.
        assert sched.get_num_new_matched_tokens(_req("local", cont), 64) == (0, False)

    def test_lossless_recurrent_snapshot_with_wht_int4_attention(self):
        vcfg = _vcfg(_extra("ram", "wht_int4", None))
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=12, attn_dtype=torch.bfloat16, packed=False)
        worker.register_kv_caches(caches)
        gen = torch.Generator().manual_seed(7)
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        src_state = {ln: _rand_states(spec, gen) for ln in gdn_layers}
        toks = list(range(32))
        by_group = [[], []]
        by_group[gdn] = [5]
        by_group[attn] = [1, 2, 3]

        def _forward(m: int) -> None:
            for ln in kv_cfg.kv_cache_groups[attn].layer_names:
                caches[ln][:, [1, 2]] = torch.randn((2, 2, 16, 2, 64), generator=gen).to(torch.bfloat16)
            for ln in gdn_layers:
                _poke_state(caches[ln], spec, 5, src_state[ln])

        _run_step(sched, worker, caches, req_id="s", toks=toks, by_group=by_group, populate=_forward)

        g_rec = worker._groups[gdn]
        key = chain_block_hashes(toks, g_rec.block_size, g_rec.namespace)[-1]
        snap = g_rec.prefix_cache.get(key)
        assert snap is not None and snap.kind == "recurrent" and snap.seq_len == 32
        assert snap.prefix_hashes is None  # never sub-prefix indexed
        for i, dt in enumerate(spec.dtypes):
            stacked = torch.stack([src_state[ln][i] for ln in gdn_layers])
            assert snap.recurrent_tensors[f"state{i}"].dtype == dt
            assert torch.equal(snap.recurrent_tensors[f"state{i}"], stacked)
        with pytest.raises(ValueError, match="exact saved boundary"):
            snap.slice_blocks(1)

        g_att = worker._groups[attn]
        att_hit = g_att.prefix_cache.match_prefix(toks, g_att.config_sig)
        att_snap = g_att.prefix_cache.get(att_hit[1])
        assert att_snap.host_k.dtype == torch.uint8  # WHT-INT4 packed nibbles: attention IS compressed

    def test_unaligned_none_mode_prompt_saves_nothing(self):
        vcfg = _vcfg(_extra("ram", "int8", None))
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=12, attn_dtype=torch.bfloat16, packed=False)
        worker.register_kv_caches(caches)
        toks = list(range(70))  # 70 % 16 != 0: the only recurrent state (at 70) has no block-aligned boundary
        by_group = [[], []]
        by_group[gdn] = [6]
        by_group[attn] = [1, 2, 3, 4, 5]
        _, meta = _run_step(sched, worker, caches, req_id="u", toks=toks, by_group=by_group)
        assert meta.saves == []
        assert sched.get_num_new_matched_tokens(_req("q", toks + [1, 2]), 0) == (0, False)

    def test_chunked_prefill_saves_only_at_prompt_completion_never_during_decode(self):
        vcfg = _vcfg(_extra("ram", "none", None))
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        toks = list(range(64))
        by_group = [[], []]
        by_group[gdn] = [9]
        by_group[attn] = [1, 2, 3, 4]
        r = _req("chunk", toks)
        assert sched.get_num_new_matched_tokens(r, 0) == (0, False)
        sched.update_state_after_alloc(r, _blocks(by_group), 0)
        meta_a = sched.build_connector_meta(_new_req_output("chunk", toks, by_group, 0, 32))
        assert meta_a.saves == []

        def _cached(n_comp: int, n_sched: int) -> Any:
            return SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["chunk"], new_block_ids=[None], num_computed_tokens=[n_comp]),
                num_scheduled_tokens={"chunk": n_sched},
                finished_req_ids=set(),
            )

        meta_b = sched.build_connector_meta(_cached(32, 32))
        assert len(meta_b.saves) == 1 and meta_b.saves[0].recurrent_boundaries == [64]
        meta_c = sched.build_connector_meta(_cached(64, 1))  # decode: none-mode slot now holds 65 tokens
        assert meta_c.saves == []


class TestGraniteMamba2Hybrid:
    @pytest.mark.parametrize("tp_replicated", [False, True])
    def test_mamba2_full_nvme_cold_restart_bf16_bit_exact(self, tmp_path, tp_replicated):
        nvme_dir = tmp_path / f"granite_{int(tp_replicated)}"
        vcfg = _vcfg(_extra("nvme", "int8", nvme_dir), kv_dtype=torch.float32, model_id="granite-4.0-h-test")
        spec = _granite_spec(tp_replicated=tp_replicated)
        kv_cfg = _granite_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        mam, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        assert sched.group_config_sigs[mam]["tp_replicated"] is tp_replicated
        assert sched.group_config_sigs[mam]["mamba_type"] == "MAMBA2"
        caches = _make_caches(kv_cfg, num_blocks=16, attn_dtype=torch.float32, packed=False)
        worker.register_kv_caches(caches)
        gen = torch.Generator().manual_seed(4)
        mam_layers = kv_cfg.kv_cache_groups[mam].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names
        src_state = {ln: _rand_states(spec, gen) for ln in mam_layers}
        src_kv = {ln: torch.randn((2, 2, 16, 4, 64), generator=gen) for ln in attn_layers}
        toks = list(range(900, 932))
        by_group = [[], []]
        by_group[attn] = [1, 2, 3]
        by_group[mam] = [4]

        def _forward(m: int) -> None:
            for ln in attn_layers:
                caches[ln][:, [1, 2]] = src_kv[ln]
            for ln in mam_layers:
                _poke_state(caches[ln], spec, 4, src_state[ln])

        _run_step(sched, worker, caches, req_id="g-save", toks=toks, by_group=by_group, populate=_forward)

        clear_shared_connector_caches()
        sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        caches2 = _make_caches(kv_cfg, num_blocks=16, attn_dtype=torch.float32, packed=False)
        worker2.register_kv_caches(caches2)
        by_group2 = [[], []]
        by_group2[attn] = [8, 9, 10]
        by_group2[mam] = [11]

        def _check() -> None:
            for ln in mam_layers:
                for g_t, s_t in zip(_peek_state(caches2[ln], spec, 11), src_state[ln]):
                    assert g_t.dtype == torch.bfloat16 and torch.equal(g_t, s_t)
            for ln in attn_layers:
                assert _cos(caches2[ln][:, [8, 9]], src_kv[ln]) > 0.999

        m, meta = _run_step(sched2, worker2, caches2, req_id="g-load", toks=toks + [1, 2, 3], by_group=by_group2, after_load=_check)
        assert m == 32 and not meta.loads[0].failed


class TestAlignModeCheckpoints:
    @pytest.mark.parametrize("mamba_block_size", [16, 32])
    def test_align_mode_shrinks_to_deepest_exact_checkpoint(self, mamba_block_size):
        vcfg = _vcfg(_extra("ram", "none", None), kv_dtype=torch.float32)
        spec = _gdn_spec(mamba_cache_mode="align", block_size=mamba_block_size)
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=64, attn_dtype=torch.float32, packed=False)
        worker.register_kv_caches(caches)
        gen = torch.Generator().manual_seed(11)
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names
        state_at = {b: {ln: _rand_states(spec, gen) for ln in gdn_layers} for b in (32, 64)}
        src_kv = {ln: torch.randn((2, 4, 16, 2, 64), generator=gen) for ln in attn_layers}

        def _table(entries: dict[int, int], running: int, n: int) -> list[int]:
            """Position-indexed align table: block i holds the state at (i + 1) * mamba_block_size."""
            tbl = [0] * n
            for bnd, blk in entries.items():
                tbl[bnd // mamba_block_size - 1] = blk
            tbl[n - 1] = running
            return tbl

        n_rows = 80 // mamba_block_size + (1 if 80 % mamba_block_size else 0)
        if mamba_block_size == 16:
            gdn_tbl = _table({32: 22, 64: 24}, 25, n_rows)  # boundaries 16 and 48 nulled by remove_skipped_blocks
        else:
            gdn_tbl = _table({32: 22, 64: 24}, 25, n_rows + 1)
        toks = list(range(2000, 2065))  # 65-token prompt: running state at 65 is NOT a checkpoint
        by_group = [[], []]
        by_group[gdn] = gdn_tbl
        by_group[attn] = [1, 2, 3, 4, 5]
        # 65 is not a boundary_step multiple, so the intermediate 32/64 checkpoints are only trusted through
        # vLLM's authoritative per-block `block_hash_num_tokens`.
        kcm = _FakeKVCacheManager()
        kcm.set("a-save", by_group, {gdn: {32 // mamba_block_size - 1: 32, 64 // mamba_block_size - 1: 64}})
        sched._kv_cache_manager = kcm

        def _forward(m: int) -> None:
            for ln in attn_layers:
                caches[ln][:, [1, 2, 3, 4]] = src_kv[ln]
            for ln in gdn_layers:
                _poke_state(caches[ln], spec, 22, state_at[32][ln])
                _poke_state(caches[ln], spec, 24, state_at[64][ln])
                _poke_state(caches[ln], spec, 25, _rand_states(spec, gen))  # running (65-token) state

        _, meta = _run_step(sched, worker, caches, req_id="a-save", toks=toks, by_group=by_group, populate=_forward)
        assert meta.saves[0].recurrent_boundaries == [32, 64]
        assert meta.saves[0].recurrent_block_ids_by_group[gdn] == [22, 24]

        # 48-token query: attention covers 48 but the deepest exact recurrent checkpoint is 32.
        def _load_and_check(q_toks: list[int], boundary: int, req_id: str) -> None:
            n_q = len(q_toks) // mamba_block_size + 2
            tgt_idx = boundary // mamba_block_size - 1
            q_tbl = [40 + i for i in range(n_q)]
            att_tbl = [50 + i for i in range(len(q_toks) // 16 + 1)]
            q_by_group = [[], []]
            q_by_group[gdn] = q_tbl
            q_by_group[attn] = att_tbl
            for ln in gdn_layers:
                for blk in q_tbl:
                    _poke_state(caches[ln], spec, blk, [torch.full(sh, 3.0).to(dt) for sh, dt in zip(spec.shapes, spec.dtypes)])

            run_idx = (len(q_toks) - 1) // mamba_block_size
            expect_indices = {tgt_idx} | ({run_idx} if 0 <= run_idx < len(q_tbl) else set())
            expect_blks = [q_tbl[tgt_idx]] + ([q_tbl[run_idx]] if run_idx != tgt_idx and 0 <= run_idx < len(q_tbl) else [])

            def _check() -> None:
                for ln in gdn_layers:
                    for idx_w in expect_indices:
                        for g_t, s_t in zip(_peek_state(caches[ln], spec, q_tbl[idx_w]), state_at[boundary][ln]):
                            assert torch.equal(g_t, s_t)
                    for i, blk in enumerate(q_tbl):
                        if i not in expect_indices:
                            assert all(torch.all(t == 3.0) for t in _peek_state(caches[ln], spec, blk))
                n_att = boundary // 16
                for ln in attn_layers:
                    assert torch.equal(caches[ln][:, att_tbl[:n_att]], src_kv[ln][:, :n_att])

            m, meta_q = _run_step(sched, worker, caches, req_id=req_id, toks=q_toks, by_group=q_by_group, after_load=_check)
            assert m == boundary and not meta_q.loads[0].failed
            assert meta_q.loads[0].block_ids_by_group[gdn] == expect_blks

        _load_and_check(toks[:48] + [77777], 32, "q48")
        _load_and_check(toks + [88888], 64, "q65")

    def test_reduced_external_grant_revalidates_exact_boundary(self):
        vcfg = _vcfg(_extra("ram", "none", None), kv_dtype=torch.float32)
        spec = _gdn_spec(mamba_cache_mode="align", block_size=16)
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=40, attn_dtype=torch.float32, packed=False)
        worker.register_kv_caches(caches)
        toks = list(range(65))
        by_group = [[], []]
        by_group[gdn] = [0, 22, 0, 24, 25]
        by_group[attn] = [1, 2, 3, 4, 5]
        kcm = _FakeKVCacheManager()
        kcm.set("seed", by_group, {gdn: {1: 32, 3: 64}})
        sched._kv_cache_manager = kcm
        _, seed_meta = _run_step(sched, worker, caches, req_id="seed", toks=toks, by_group=by_group)
        assert seed_meta.saves[0].recurrent_boundaries == [32, 64]

        q = toks + [1]
        q_by_group = [[], []]
        q_by_group[gdn] = [30, 31, 32, 33, 34]
        q_by_group[attn] = [10, 11, 12, 13, 14]
        for granted, expect_failed, expect_blk in ((48, True, None), (32, False, 31)):
            r = _req(f"grant{granted}", q)
            assert sched.get_num_new_matched_tokens(r, 0) == (64, False)
            # Simulate a stale aggregate tier from the 64-token match: revalidation must recompute it.
            sched._matched_hints[r.request_id].tier = "nvme"
            sched.update_state_after_alloc(r, _blocks(q_by_group), granted)
            meta = sched.build_connector_meta(_new_req_output(r.request_id, q, q_by_group, granted, len(q) - granted))
            assert meta.loads[0].failed is expect_failed
            if expect_blk is not None:
                assert meta.loads[0].matched_tokens == 32
                assert meta.loads[0].block_ids_by_group[gdn] == [expect_blk, 34]
                assert meta.loads[0].tier == "ram" and meta.loads[0].tiers_by_group == ["ram", "ram"]
                assert sched.get_external_cache_hit_sources(r, granted) == {"ram": granted}
            sched.request_finished_all_groups(r, tuple(q_by_group))


class TestSignatureIsolationAndHooks:
    def test_signature_fields_isolate_tp_rank_type_shapes_dtypes(self, tmp_path):
        nvme_dir = tmp_path / "iso"
        extra = _extra("nvme", "int8", nvme_dir)
        base_spec = _gdn_spec()
        kv_base = _qwen35_kv_cfg(base_spec)
        sched = OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, kv_base, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        worker = OasisKVConnector(_vcfg(extra), KVConnectorRole.WORKER, kv_base, share_process_cache=False, nvme_rescan_cooldown_s=0.0)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_base, num_blocks=12, attn_dtype=torch.bfloat16, packed=False)
        worker.register_kv_caches(caches)
        toks = list(range(300, 332))
        by_group = [[], []]
        by_group[gdn] = [5]
        by_group[attn] = [1, 2, 3]
        _run_step(sched, worker, caches, req_id="base", toks=toks, by_group=by_group)
        probe = toks + [1, 2]
        assert sched.get_num_new_matched_tokens(_req("self", probe), 0) == (32, False)
        base_ns = sched._groups[gdn].namespace

        variants = {
            "mamba_type": _gdn_spec(mamba_type=MambaAttentionBackendEnum.MAMBA2),
            "shapes": _gdn_spec(shapes=((96, 4), (4, 16, 16))),
            "dtypes": _gdn_spec(dtypes=(torch.float32, torch.float32)),
            "tp_replicated": _gdn_spec(tp_replicated=True),
        }
        for name, v_spec in variants.items():
            v_sched = OasisKVConnector(
                _vcfg(extra), KVConnectorRole.SCHEDULER, _qwen35_kv_cfg(v_spec), share_process_cache=False, nvme_rescan_cooldown_s=0.0
            )
            assert v_sched._groups[gdn].namespace != base_ns, name
            assert v_sched.get_num_new_matched_tokens(_req(f"v-{name}", probe), 0) == (0, False), name
            # Even a direct exact-key probe in the variant's namespace finds nothing.
            assert v_sched._recurrent_exact_boundaries(v_sched._groups[gdn], probe) == {}

        # TP rank: rank 0 and rank 1 workers never share a recurrent namespace or NVMe shard.
        def _worker(rank: int) -> OasisKVConnector:
            par = SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1, tp_rank=rank, pp_rank=0)
            return OasisKVConnector(_vcfg(extra, parallel=par), KVConnectorRole.WORKER, kv_base, share_process_cache=False)

        w0, w1 = _worker(0), _worker(1)
        s0, s1 = w0.group_config_sigs[gdn], w1.group_config_sigs[gdn]
        assert (s0["tp_rank"], s1["tp_rank"]) == (0, 1)
        assert config_sig_namespace(s0) != config_sig_namespace(s1)
        assert w0._groups[gdn].prefix_cache.cfg.nvme_dir != w1._groups[gdn].prefix_cache.cfg.nvme_dir

    def test_hooks_divergent_hits_loaded_groups_and_backcompat_sigs(self):
        extra = _extra("ram", "int8", None)
        gdn_conn = OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, _qwen35_kv_cfg(_gdn_spec()))
        # Never advertised (matches vLLM's OffloadingConnector), but positive hits still restore EVERY group,
        # including `"none"`-mode Mamba groups that vLLM does not treat as prefix-cacheable.
        assert gdn_conn.supports_divergent_local_hybrid_hits is False
        assert gdn_conn.get_loaded_kv_cache_group_ids(_req("x", [1, 2])) == (0, 1)
        granite_conn = OasisKVConnector(
            _vcfg(extra), KVConnectorRole.SCHEDULER, _granite_kv_cfg(_granite_spec(tp_replicated=False))
        )
        assert granite_conn.supports_divergent_local_hybrid_hits is False
        assert granite_conn.get_loaded_kv_cache_group_ids(_req("y", [1, 2])) == (0, 1)

        swa_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l.0"], kv_cache_spec=FullAttentionSpec(2, 64)),
                SimpleNamespace(layer_names=["l.1"], kv_cache_spec=SlidingWindowSpec(2, 64, 64)),
            ]
        )
        swa_conn = OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, swa_cfg)
        assert swa_conn.supports_divergent_local_hybrid_hits is False
        assert all(sig["vllm_connector"] == "okvp1_hma_v1" for sig in swa_conn.group_config_sigs)
        assert all(len(entry) == 6 for entry in swa_conn.group_config_sigs[0]["hma_group_topology"])

        single_cfg = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["l.0"], kv_cache_spec=FullAttentionSpec(2, 64))]
        )
        single = OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, single_cfg)
        assert single.supports_divergent_local_hybrid_hits is False
        assert single.config_sig["vllm_connector"] == "okvp1_kv_v2"


class TestFailLoudly:
    @pytest.mark.parametrize(
        "bad_spec",
        [
            MLAAttentionSpec(),
            HiddenStateCacheSpec(),
            CustomRecurrentStateSpec(),
            MambaSpec(block_size=16, shapes=None, dtypes=None),
            MambaSpec(block_size=16, shapes=((8, 3),), dtypes=(torch.float32,), mamba_cache_mode="all"),
            MambaSpec(block_size=16, shapes=((8, 3),), dtypes=(torch.float64,)),
            MambaSpec(block_size=16, shapes=((8, 3), (4, 4)), dtypes=(torch.float32,)),
        ],
        ids=["mla", "unknown", "custom-recurrent", "mamba-no-shapes", "mamba-mode-all", "mamba-f64", "mamba-dtype-count"],
    )
    def test_unsupported_specs_rejected_at_init(self, bad_spec):
        kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["model.layers.0.self_attn.attn"], kv_cache_spec=FullAttentionSpec(2, 64)),
                SimpleNamespace(layer_names=["model.layers.1.mixer"], kv_cache_spec=bad_spec),
            ]
        )
        with pytest.raises(ValueError, match="not supported yet"):
            OasisKVConnector(_vcfg(_extra("ram", "int8", None)), KVConnectorRole.SCHEDULER, kv_cfg)

    def test_mla_alongside_valid_mamba_still_rejected(self):
        kv_cfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["a"], kv_cache_spec=MLAAttentionSpec()),
                SimpleNamespace(layer_names=["m"], kv_cache_spec=_gdn_spec()),
            ]
        )
        with pytest.raises(ValueError, match="not supported yet"):
            OasisKVConnector(_vcfg(_extra("ram", "int8", None)), KVConnectorRole.SCHEDULER, kv_cfg)

    def test_unsupported_recurrent_topologies_rejected(self, tmp_path):
        extra = _extra("ram", "int8", None)
        single = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["m"], kv_cache_spec=_gdn_spec())])
        with pytest.raises(ValueError, match="not supported yet"):
            OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, single)
        rec_only = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["m0"], kv_cache_spec=_gdn_spec()),
                SimpleNamespace(layer_names=["m1"], kv_cache_spec=_granite_spec(tp_replicated=False)),
            ]
        )
        with pytest.raises(ValueError, match="recurrent-only"):
            OasisKVConnector(_vcfg(extra), KVConnectorRole.SCHEDULER, rec_only)
        pp = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=2)
        with pytest.raises(ValueError, match="pipeline_parallel_size"):
            OasisKVConnector(
                _vcfg(_extra("nvme", "int8", tmp_path / "pp"), parallel=pp), KVConnectorRole.SCHEDULER, _qwen35_kv_cfg(_gdn_spec())
            )

    def test_register_rejects_mismatched_recurrent_layouts(self):
        spec = _gdn_spec(packed=True)
        kv_cfg = _qwen35_kv_cfg(spec)
        worker = OasisKVConnector(_vcfg(_extra("ram", "int8", None)), KVConnectorRole.WORKER, kv_cfg)
        caches = _make_caches(kv_cfg, num_blocks=8, attn_dtype=torch.bfloat16, packed=True)
        bad_page = dict(caches)
        bad_page["model.layers.0.linear_attn"] = torch.zeros((8, spec.page_size_bytes - 64), dtype=torch.uint8)
        with pytest.raises(ValueError, match="page_size_bytes"):
            worker.register_kv_caches(bad_page)
        bad_dtype = dict(caches)
        bad_dtype["model.layers.0.linear_attn"] = (
            torch.zeros((8, 96, 3), dtype=torch.float32),  # spec says bfloat16
            torch.zeros((8, 4, 16, 16), dtype=torch.float32),
        )
        with pytest.raises(ValueError, match="state 0"):
            worker.register_kv_caches(bad_dtype)

    def test_recurrent_snapshot_evicted_before_load_aborts_atomically(self):
        vcfg = _vcfg(_extra("ram", "none", None), kv_dtype=torch.float32)
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=24, attn_dtype=torch.float32, packed=False)
        worker.register_kv_caches(caches)
        toks = list(range(32))
        by_group = [[], []]
        by_group[gdn] = [5]
        by_group[attn] = [1, 2, 3]
        _run_step(sched, worker, caches, req_id="seed", toks=toks, by_group=by_group,
                  populate=lambda m: [caches[ln][:, [1, 2]].fill_(1.5) for ln in kv_cfg.kv_cache_groups[attn].layer_names])

        q = toks + [5]
        q_by_group = [[], []]
        q_by_group[gdn] = [15]
        q_by_group[attn] = [10, 11, 12]
        r = _req("race", q)
        assert sched.get_num_new_matched_tokens(r, 0) == (32, False)
        sched.update_state_after_alloc(r, _blocks(q_by_group), 32)
        meta = sched.build_connector_meta(_new_req_output("race", q, q_by_group, 32, 1))
        worker._groups[gdn].prefix_cache.delete(meta.loads[0].cache_keys_by_group[gdn])
        for ln in kv_cfg.kv_cache_groups[attn].layer_names:
            caches[ln][:, [10, 11]] = -42.0
        worker.bind_connector_metadata(meta)
        with pytest.raises(RuntimeError, match="synchronous HMA KV load failed"):
            worker.start_load_kv(_fwd_ctx(caches))
        worker.clear_connector_metadata()
        for ln in kv_cfg.kv_cache_groups[attn].layer_names:
            assert torch.all(caches[ln][:, [10, 11]] == -42.0)
        for ln in kv_cfg.kv_cache_groups[gdn].layer_names:
            assert all(torch.all(t == 0) for t in _peek_state(caches[ln], spec, 15))


class TestAlignModeBoundaryAuthority:
    """P0-1: an align-mode column is only saved under a boundary it provably holds."""

    @staticmethod
    def _sched(mamba_block_size: int) -> tuple[OasisKVConnector, int, int]:
        vcfg = _vcfg(_extra("ram", "none", None), kv_dtype=torch.float32)
        kv_cfg = _qwen35_kv_cfg(_gdn_spec(mamba_cache_mode="align", block_size=mamba_block_size), attn_block_size=16)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        return sched, _group_idx(sched, "mamba"), _group_idx(sched, "full")

    @staticmethod
    def _cached(req_id: str, n_comp: int, n_sched: int, new_blocks: Any) -> Any:
        return SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[req_id], new_block_ids=[new_blocks], num_computed_tokens=[n_comp]),
            num_scheduled_tokens={req_id: n_sched},
            finished_req_ids=set(),
        )

    @pytest.mark.parametrize("hash_col0", [None, 4992, 4096], ids=["no-kcm", "internal-ckpt-4992", "hashed-4096"])
    def test_internal_prefill_checkpoint_column_not_labelled_4096(self, hash_col0):
        sched, gdn, attn = self._sched(4096)
        toks = list(range(5000))  # 5000 % lcm(16, 4096) != 0: the prompt end is not a checkpoint
        by_group = [[], []]
        by_group[gdn] = [101, 102]  # column 0 holds vLLM's internal prefill checkpoint, NOT the 4096 state
        by_group[attn] = list(range(1, 314))
        if hash_col0 is not None:
            kcm = _FakeKVCacheManager()
            kcm.set("ic", by_group, {gdn: {0: hash_col0}})
            sched._kv_cache_manager = kcm
        r = _req("ic", toks)
        assert sched.get_num_new_matched_tokens(r, 0) == (0, False)
        sched.update_state_after_alloc(r, _blocks(by_group), 0)
        meta = sched.build_connector_meta(_new_req_output("ic", toks, by_group, 0, len(toks)))
        if hash_col0 == 4096:
            assert len(meta.saves) == 1 and meta.saves[0].recurrent_boundaries == [4096]
            assert meta.saves[0].recurrent_block_ids_by_group[gdn] == [101]
        else:
            assert meta.saves == []

    @pytest.mark.parametrize(
        "col_hashes, expect",
        [
            (None, {64: 102}),  # no per-block hashes: only the prompt-end column
            ({}, {64: 102}),  # kcm present, blocks unhashed: still only the prompt-end column
            ({0: 32, 1: 64}, {32: 101, 64: 102}),  # authoritative: both exact checkpoints
            ({0: 24, 1: 64}, {64: 102}),  # column 0 hash covers 24 tokens -> skipped
            ({0: 16, 1: 48}, {}),  # prompt-end column hashed at a different count -> never trusted
        ],
        ids=["no-kcm", "unhashed", "auth-32-64", "auth-24-skip", "auth-mismatch-end"],
    )
    def test_chunked_prefill_scratch_column_not_labelled_32(self, col_hashes, expect):
        sched, gdn, attn = self._sched(32)
        toks = list(range(64))
        step1 = [[], []]
        step1[gdn] = [101]
        step1[attn] = [1]
        full = [[], []]
        full[gdn] = [101, 102]
        full[attn] = [1, 2, 3, 4]
        kcm = _FakeKVCacheManager() if col_hashes is not None else None
        if kcm is not None:
            kcm.set("ck", step1, {})
            sched._kv_cache_manager = kcm
        r = _req("ck", toks)
        assert sched.get_num_new_matched_tokens(r, 0) == (0, False)
        sched.update_state_after_alloc(r, _blocks(step1), 0)
        # Chunk 1 computes 16 tokens: column 0 now holds the 16-token state (not a 32-token checkpoint).
        meta_a = sched.build_connector_meta(_new_req_output("ck", toks, step1, 0, 16))
        assert meta_a.saves == []
        if kcm is not None:
            kcm.set("ck", full, {gdn: col_hashes})
        new_blocks = [[], []]
        new_blocks[gdn] = [102]
        new_blocks[attn] = [2, 3, 4]
        meta_b = sched.build_connector_meta(self._cached("ck", 16, 48, tuple(new_blocks)))
        if not expect:
            assert meta_b.saves == []
            return
        assert len(meta_b.saves) == 1
        assert meta_b.saves[0].recurrent_boundaries == sorted(expect)
        assert meta_b.saves[0].recurrent_block_ids_by_group[gdn] == [expect[b] for b in sorted(expect)]


class TestCrossProcessMultiTurnNvme:
    def test_turn3_discovers_turn2_checkpoint_despite_turn1_hit_in_memory(self, tmp_path):
        """P0-3: separate scheduler/worker caches; Turn 1 saves 64 -> Turn 2 hits 64, saves 128 -> Turn 3 hits 128."""
        nvme_dir = tmp_path / "multiturn"
        vcfg = _vcfg(_extra("nvme", "none", nvme_dir), kv_dtype=torch.float32)
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)
        mk = lambda role: OasisKVConnector(  # noqa: E731
            vcfg, role, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=0.0
        )
        sched, worker = mk(KVConnectorRole.SCHEDULER), mk(KVConnectorRole.WORKER)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        caches = _make_caches(kv_cfg, num_blocks=48, attn_dtype=torch.float32, packed=False)
        worker.register_kv_caches(caches)
        gen = torch.Generator().manual_seed(64128)
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names
        state = {n: {ln: _rand_states(spec, gen) for ln in gdn_layers} for n in (64, 128)}
        kv_src = {ln: torch.randn((2, 8, 16, 2, 64), generator=gen) for ln in attn_layers}

        t1 = list(range(10_000, 10_064))
        t2 = t1 + list(range(20_000, 20_064))
        t3 = t2 + list(range(30_000, 30_032))

        def _turn(req_id: str, toks: list[int], gdn_blk: int, attn_blks: list[int], end_state: int | None,
                  check: Callable[[], None] | None = None) -> tuple[int, OasisKVConnectorMetadata]:
            by_group = [[], []]
            by_group[gdn] = [gdn_blk]
            by_group[attn] = attn_blks

            def _forward(m: int) -> None:
                n_full = min(len(toks), 128) // 16
                for ln in attn_layers:
                    caches[ln][:, attn_blks[m // 16 : n_full]] = kv_src[ln][:, m // 16 : n_full]
                if end_state is not None:
                    for ln in gdn_layers:
                        _poke_state(caches[ln], spec, gdn_blk, state[end_state][ln])

            return _run_step(sched, worker, caches, req_id=req_id, toks=toks, by_group=by_group,
                             populate=_forward, after_load=check)

        m1, meta1 = _turn("t1", t1, 3, [1, 2, 4, 5], 64)
        assert m1 == 0 and meta1.saves[0].recurrent_boundaries == [64]

        m2, meta2 = _turn("t2", t2, 13, list(range(6, 14)), 128)
        assert m2 == 64 and not meta2.loads[0].failed
        assert meta2.saves[0].recurrent_boundaries == [128]
        # The scheduler's recurrent index now holds Turn 1's 64-token checkpoint in memory.
        assert 64 in sched._recurrent_exact_boundaries(sched._groups[gdn], t3[:128])

        def _check128() -> None:
            for ln in gdn_layers:
                for got, src in zip(_peek_state(caches[ln], spec, 23), state[128][ln]):
                    assert torch.equal(got, src)
            for ln in attn_layers:
                assert torch.equal(caches[ln][:, list(range(30, 38))], kv_src[ln])
            # Hit-source tier is reported while the request is live (cleared on finish).
            assert sched.get_external_cache_hit_sources(_req("t3", t3), 128) == {"nvme": 128}

        m3, meta3 = _turn("t3", t3, 23, list(range(30, 40)), None, check=_check128)
        assert m3 == 128, "Turn 3 must discover Turn 2's NVMe checkpoint, not stall on Turn 1's in-memory hit"
        assert not meta3.loads[0].failed and meta3.loads[0].tier == "nvme"

    def test_consumer_worker_refreshes_stale_nvme_index_rank0_and_tp1(self, tmp_path):
        """Worker load resolution refreshes a stale consumer NVMe index on BOTH rank 0 and TP rank 1.

        Consumer workers start with ONLY the 64-token checkpoint indexed (and a 60s rescan cooldown).
        Producer workers then write 128-token checkpoints. When the scheduler matches 128 tokens, both
        consumer rank 0 (exact key `get(key)` miss) and consumer rank 1 (stale 64-token attention prefix
        hit masking the 128-token file + exact recurrent miss) must refresh and load 128 bit-identically.
        """
        nvme_dir = tmp_path / "consumer_refresh"
        spec = _gdn_spec()
        kv_cfg = _qwen35_kv_cfg(spec)

        def _mk(role: KVConnectorRole, tp_rank: int, cooldown_s: float) -> OasisKVConnector:
            parallel = SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1, tp_rank=tp_rank, pp_rank=0)
            vcfg = _vcfg(_extra("nvme", "none", nvme_dir), kv_dtype=torch.float32, parallel=parallel)
            return OasisKVConnector(
                vcfg, role, kv_cfg, share_process_cache=False, nvme_rescan_cooldown_s=cooldown_s
            )

        sched = _mk(KVConnectorRole.SCHEDULER, 0, 0.0)
        prod_r0, prod_r1 = _mk(KVConnectorRole.WORKER, 0, 60.0), _mk(KVConnectorRole.WORKER, 1, 60.0)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names

        prod_caches = {r: _make_caches(kv_cfg, num_blocks=48, attn_dtype=torch.float32, packed=False) for r in (0, 1)}
        prod_r0.register_kv_caches(prod_caches[0])
        prod_r1.register_kv_caches(prod_caches[1])

        state: dict[int, dict[int, dict[str, list[torch.Tensor]]]] = {}
        kv_src: dict[int, dict[str, torch.Tensor]] = {}
        for r in (0, 1):
            gen = torch.Generator().manual_seed(9000 + r)
            state[r] = {n: {ln: _rand_states(spec, gen) for ln in gdn_layers} for n in (64, 128)}
            kv_src[r] = {ln: torch.randn((2, 8, 16, 2, 64), generator=gen) for ln in attn_layers}

        t1 = list(range(40_000, 40_064))
        t2 = t1 + list(range(50_000, 50_064))
        t3 = t2 + list(range(60_000, 60_032))

        def _save_turn(req_id: str, toks: list[int], gdn_blk: int, attn_blks: list[int], end_state: int) -> None:
            by_group = [[], []]
            by_group[gdn] = [gdn_blk]
            by_group[attn] = attn_blks
            req = _req(req_id, toks)
            m, _ = sched.get_num_new_matched_tokens(req, 0)
            sched.update_state_after_alloc(req, _blocks(by_group), m)
            meta = sched.build_connector_meta(_new_req_output(req_id, toks, by_group, m, len(toks) - m))
            n_full = min(len(toks), 128) // 16
            for r, w in ((0, prod_r0), (1, prod_r1)):
                w.bind_connector_metadata(meta)
                if meta.loads:
                    w.start_load_kv(_fwd_ctx(prod_caches[r]))
                for ln in attn_layers:
                    prod_caches[r][ln][:, attn_blks[m // 16 : n_full]] = kv_src[r][ln][:, m // 16 : n_full]
                for ln in gdn_layers:
                    _poke_state(prod_caches[r][ln], spec, gdn_blk, state[r][end_state][ln])
                for ln, kv in prod_caches[r].items():
                    w.wait_for_layer_load(ln)
                    w.save_kv_layer(ln, kv, attn_metadata=None)
                w.wait_for_save()
                w.clear_connector_metadata()
            sched.request_finished_all_groups(req, tuple(list(g) for g in by_group))

        # Turn 1: both ranks commit 64-token checkpoints.
        _save_turn("t1", t1, 3, [1, 2, 4, 5], 64)

        # Separate consumer workers start now: their NVMe indices see ONLY the 64-token checkpoints.
        cons_r0, cons_r1 = _mk(KVConnectorRole.WORKER, 0, 60.0), _mk(KVConnectorRole.WORKER, 1, 60.0)
        cons_caches = {r: _make_caches(kv_cfg, num_blocks=48, attn_dtype=torch.float32, packed=False) for r in (0, 1)}
        cons_r0.register_kv_caches(cons_caches[0])
        cons_r1.register_kv_caches(cons_caches[1])
        # Sanity: consumer rank 1 currently matches only 64 tokens for `t3[:128]` before refresh.
        stale_hit = cons_r1._match_group_prefix(cons_r1._groups[attn], t3[:128], min_blocks=1, allow_nvme_refresh=False)
        assert stale_hit is not None and stale_hit[0] == 64

        # Turn 2: producer ranks commit 128-token checkpoints (invisible to consumers' stale indices).
        _save_turn("t2", t2, 13, list(range(6, 14)), 128)

        # Turn 3: scheduler matches 128 tokens; both stale consumer workers must refresh and load 128.
        by_group3 = [[], []]
        by_group3[gdn] = [23]
        by_group3[attn] = list(range(30, 40))
        req3 = _req("t3", t3)
        m3, _ = sched.get_num_new_matched_tokens(req3, 0)
        assert m3 == 128
        sched.update_state_after_alloc(req3, _blocks(by_group3), m3)
        meta3 = sched.build_connector_meta(_new_req_output("t3", t3, by_group3, m3, len(t3) - m3))
        assert len(meta3.loads) == 1 and meta3.loads[0].matched_tokens == 128

        for r, w in ((0, cons_r0), (1, cons_r1)):
            w.bind_connector_metadata(meta3)
            w.start_load_kv(_fwd_ctx(cons_caches[r]))
            w.clear_connector_metadata()
            for ln in gdn_layers:
                for got, src in zip(_peek_state(cons_caches[r][ln], spec, 23), state[r][128][ln]):
                    assert torch.equal(got, src)
            for ln in attn_layers:
                assert torch.equal(cons_caches[r][ln][:, list(range(30, 38))], kv_src[r][ln])


class TestRecurrentLayoutEdgeCases:
    """P1-2: single-state byte specs, 3-D packed pages, and forward_context list unwrapping."""

    def test_single_state_uint8_tensor_is_tuple_layout(self):
        spec = MambaSpec(block_size=16, shapes=((48,),), dtypes=(torch.uint8,), page_size_padded=64,
                         mamba_type=MambaAttentionBackendEnum.MAMBA1)
        geom = _extract_recurrent_geom(spec, group_idx=0)
        kv = torch.zeros((6, 48), dtype=torch.uint8)  # 48 != page_size_bytes (64), but matches the state shape
        assert _detect_recurrent_layer_layout(kv, geom, layer_name="m") == ("tuple", 6)
        src = [torch.arange(48, dtype=torch.uint8)]
        _write_recurrent_block(kv, geom, 3, src, layer_name="m")
        assert torch.equal(_read_recurrent_block(kv, geom, 3, layer_name="m")[0], src[0])

    def test_packed_3d_page_roundtrip(self):
        spec = _gdn_spec(packed=True)
        geom = _extract_recurrent_geom(spec, group_idx=0)
        kv3 = torch.zeros((5, 1, spec.page_size_bytes), dtype=torch.uint8)
        assert _detect_recurrent_layer_layout(kv3, geom, layer_name="m") == ("packed", 5)
        gen = torch.Generator().manual_seed(3)
        src = _rand_states(spec, gen)
        _write_recurrent_block(kv3, geom, 2, src, layer_name="m")
        for got, s in zip(_read_recurrent_block(kv3, geom, 2, layer_name="m"), src):
            assert got.dtype == s.dtype and torch.equal(got, s)
        # Byte-identical to the 2-D packed layout.
        kv2 = kv3.view(5, spec.page_size_bytes)
        for got, s in zip(_peek_state(kv2, spec, 2), src):
            assert torch.equal(got, s)
        bad = torch.zeros((5, 1, spec.page_size_bytes - 64), dtype=torch.uint8)
        with pytest.raises(ValueError, match="page_size_bytes"):
            _detect_recurrent_layer_layout(bad, geom, layer_name="m")

    def test_packed_4d_strided_lbnhc_content_bytes_roundtrip(self):
        """Real vLLM 0.34.0 `LBNHC` layout: 4-D uint8 `[nb, 1, 1, content_bytes]` strided by `page_size_bytes`."""
        spec = _gdn_spec(packed=True)
        geom = _extract_recurrent_geom(spec, group_idx=0)
        assert geom.content_size_bytes < geom.page_size_bytes
        backing = torch.zeros((5, spec.page_size_bytes), dtype=torch.uint8)
        kv4 = torch.as_strided(
            backing,
            size=(5, 1, 1, geom.content_size_bytes),
            stride=(geom.page_size_bytes, geom.content_size_bytes, geom.content_size_bytes, 1),
        )
        assert not kv4.is_contiguous() and kv4[0].is_contiguous()
        assert _detect_recurrent_layer_layout(kv4, geom, layer_name="m") == ("packed", 5)
        gen = torch.Generator().manual_seed(34)
        src = _rand_states(spec, gen)
        _write_recurrent_block(kv4, geom, 2, src, layer_name="m")
        for got, s in zip(_read_recurrent_block(kv4, geom, 2, layer_name="m"), src):
            assert got.dtype == s.dtype and torch.equal(got, s)
        # Adjacent block padding untouched and byte-identical to 2-D view.
        assert torch.all(backing[2, geom.content_size_bytes :] == 0)
        for got, s in zip(_peek_state(backing, spec, 2), src):
            assert torch.equal(got, s)

    def test_align_sync_load_mirrors_state_to_running_block(self, tmp_path):
        """vLLM 0.34 align-mode sync loads must write BOTH `idx_hit` (APC block) AND `idx_run` (forward state)."""
        spec = _gdn_spec(mamba_cache_mode="align", block_size=64, packed=True)
        kv_cfg = _qwen35_kv_cfg(spec, attn_block_size=16)
        vcfg = _vcfg(_extra("ram", "none", None), kv_dtype=torch.float32)
        sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cfg)
        worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cfg)
        gdn, attn = _group_idx(sched, "mamba"), _group_idx(sched, "full")
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        attn_layers = kv_cfg.kv_cache_groups[attn].layer_names
        caches = _make_caches(kv_cfg, num_blocks=48, attn_dtype=torch.float32, packed=True)
        worker.register_kv_caches(caches)

        gen = torch.Generator().manual_seed(3404)
        st128 = {ln: _rand_states(spec, gen) for ln in gdn_layers}
        garbage = {ln: _rand_states(spec, gen) for ln in gdn_layers}
        kv_src = {ln: torch.randn((2, 8, 16, 2, 64), generator=gen) for ln in attn_layers}

        # Step 1: save exact 128-token checkpoint (idx=1 -> bid=12).
        t1 = list(range(70_000, 70_128))
        kcm = _FakeKVCacheManager()
        sched._kv_cache_manager = kcm
        by1 = [[], []]
        by1[gdn] = [11, 12]
        by1[attn] = list(range(1, 9))
        kcm.set("s1", by1, {gdn: {0: 64, 1: 128}})

        def _pop1(_m: int) -> None:
            for ln in attn_layers:
                caches[ln][:, list(range(1, 9))] = kv_src[ln]
            for ln in gdn_layers:
                _poke_state(caches[ln], spec, 12, st128[ln])

        _run_step(sched, worker, caches, req_id="s1", toks=t1, by_group=by1, populate=_pop1)

        # Step 2: 140-token prompt hits 128 (idx_hit=1 -> bid=21) + schedules 12 tokens into idx_run=2 (bid=22).
        # Pre-fill bid=22 with stale cross-group garbage (as vLLM 0.34 does before start_load_kv).
        t2 = t1 + list(range(80_000, 80_012))
        by2 = [[], []]
        by2[gdn] = [0, 21, 22]
        by2[attn] = list(range(20, 29))
        kcm.set("s2", by2, {gdn: {1: 128}})
        for ln in gdn_layers:
            _poke_state(caches[ln], spec, 22, garbage[ln])

        def _check_both() -> None:
            for ln in gdn_layers:
                for bid in (21, 22):
                    for got, src in zip(_peek_state(caches[ln], spec, bid), st128[ln]):
                        assert torch.equal(got, src), f"block {bid} did not receive restored 128-token state"

        m2, meta2 = _run_step(sched, worker, caches, req_id="s2", toks=t2, by_group=by2, after_load=_check_both)
        assert m2 == 128
        assert meta2.loads[0].block_ids_by_group[gdn] == [21, 22]

    @pytest.mark.parametrize("packed", [False, True], ids=["tuple", "packed"])
    def test_forward_context_recurrent_lists_not_treated_as_virtual_engine(self, packed):
        spec = _gdn_spec(packed=packed)
        kv_cfg = _qwen35_kv_cfg(spec)
        worker = OasisKVConnector(_vcfg(_extra("ram", "int8", None)), KVConnectorRole.WORKER, kv_cfg)
        gdn = _group_idx(worker, "mamba")
        caches = _make_caches(kv_cfg, num_blocks=4, attn_dtype=torch.bfloat16, packed=packed)
        gdn_layers = kv_cfg.kv_cache_groups[gdn].layer_names
        wrapped: dict[str, Any] = {}
        for i, ln in enumerate(gdn_layers):
            raw = caches[ln]
            if packed:
                wrapped[ln] = [raw]  # 1-element virtual-engine list around a packed page tensor
            elif i % 2 == 0:
                wrapped[ln] = list(raw)  # bare multi-state list [conv_state, ssm_state]
            else:
                wrapped[ln] = [raw]  # 1-element virtual-engine list around the state tuple
        assert not worker._registered_kv_caches
        resolved = dict(worker._resolve_layer_kv_caches(_fwd_ctx(wrapped)))
        for ln in gdn_layers:
            got = resolved[ln]
            if packed:
                assert got is caches[ln]
            else:
                assert len(got) == 2 and all(a is b for a, b in zip(got, caches[ln]))
            assert _detect_recurrent_layer_layout(got, worker._groups[gdn].recurrent, layer_name=ln)[0] == (
                "packed" if packed else "tuple"
            )
