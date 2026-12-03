"""Track G: SGLang hybrid SWA `OKVP1` prefix caching + session spill/restore.

Covers lossless SWA window co-save in `OasisKVSnapshot.swa_tensors`, SWA-aware sub-prefix slicing and
match-time validation, `OasisSWATokenToKVPoolAllocator.alloc_restored_prefix`, coordinator
save/match/restore/spill paths, config-signature isolation and fail-loudly launch guards, on
Gemma 4 26B-A4B-like, Gemma 4 E4B Shared-KV, Gemma 3 (logit cap) and gpt-oss (sinks) geometries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oasiskv import OasisConfig  # noqa: E402
from oasiskv.prefix_cache import (  # noqa: E402
    OasisKVSnapshot,
    OasisPrefixCache,
    PrefixCacheConfig,
    build_config_sig,
    chain_block_hashes,
    config_sig_namespace,
)

from integrations.sglang import (  # noqa: E402
    OasisKVAttnBackend,
    OasisKVCoordinator,
    OasisMHATokenToKVPool,
    OasisSWATokenToKVPoolAllocator,
)
import integrations.sglang.oasiskv_coordinator as _oc  # noqa: E402
from test_broad_model_support import (  # noqa: E402
    _Mode,
    _MockSwaMhaPool,
    _MockSWAKVPool,
    _dense_ref_attention,
)

B = 8  # block_size == page_size


# ===========================================================================
# Harness
# ===========================================================================


@dataclass
class _Spec:
    owner_full_ids: list[int]
    swa_ids: list[int]
    layers: list[SimpleNamespace]
    hq: int
    hkv_full: int
    d_full: int
    hkv_swa: int
    d_swa: int
    window_left: int
    model_type: str = "gemma4"
    layer_kv_source: list[int] | None = None
    graph_full_ids: tuple[int, ...] | None = None
    hf_extra: dict[str, Any] = field(default_factory=dict)


def _layer(lid: int, *, swa: bool, hq: int, hkv: int, d: int, window_left: int, scaling: float,
           graph_lid: int | None = None, logit_cap: float = 0.0, sinks: torch.Tensor | None = None) -> SimpleNamespace:
    ns = SimpleNamespace(
        layer_id=lid,
        graph_layer_id=lid if graph_lid is None else graph_lid,
        scaling=scaling,
        tp_q_head_num=hq,
        tp_k_head_num=hkv,
        head_dim=d,
        v_head_dim=d,
        sliding_window_size=window_left if swa else -1,
        logit_cap=logit_cap,
    )
    if sinks is not None:
        ns.sinks = sinks
    return ns


def _gemma4_26b_a4b_spec(window_left: int = 11) -> _Spec:
    """Gemma 4 26B-A4B-like dual geometry: global D=512 (Hkv=2), SWA D=256 (Hkv=4), scaling=1.0."""
    hq = 4
    layers = [
        _layer(0, swa=True, hq=hq, hkv=4, d=256, window_left=window_left, scaling=1.0),
        _layer(1, swa=False, hq=hq, hkv=2, d=512, window_left=window_left, scaling=1.0),
        _layer(2, swa=True, hq=hq, hkv=4, d=256, window_left=window_left, scaling=1.0),
        _layer(3, swa=False, hq=hq, hkv=2, d=512, window_left=window_left, scaling=1.0),
    ]
    return _Spec([1, 3], [0, 2], layers, hq, 2, 512, 4, 256, window_left)


def _small_spec(window_left: int = 11, *, d_swa: int = 32, swa_ids: tuple[int, ...] = (0,)) -> _Spec:
    hq, hkv, d = 4, 2, 64
    layers = [_layer(i, swa=True, hq=hq, hkv=hkv, d=d_swa, window_left=window_left, scaling=d_swa ** -0.5) for i in swa_ids]
    full_id = max(swa_ids) + 1
    layers.append(_layer(full_id, swa=False, hq=hq, hkv=hkv, d=d, window_left=window_left, scaling=d ** -0.5))
    return _Spec([full_id], list(swa_ids), layers, hq, hkv, d, hkv, d_swa, window_left, model_type="gemma3")


@dataclass
class _Stack:
    spec: _Spec
    full_pool: OasisMHATokenToKVPool
    swa_pool: _MockSwaMhaPool
    wrapper: _MockSWAKVPool
    alloc: OasisSWATokenToKVPoolAllocator
    req_to_token: torch.Tensor
    coord: OasisKVCoordinator
    backend: OasisKVAttnBackend


def _cache_json(mode: str, nvme_dir: Path | None, min_blocks: int = 2) -> str:
    cfg: dict[str, Any] = {"cache_mode": mode, "prefix_cache_min_blocks": min_blocks, "prefix_cache_fsync": False}
    if mode in ("ram", "mixed"):
        cfg["prefix_cache_ram_gb"] = 0.5
    if mode in ("nvme", "mixed"):
        assert nvme_dir is not None
        cfg["prefix_cache_dir"] = str(nvme_dir)
        cfg["prefix_cache_nvme_gb"] = 1.0
    return json.dumps(cfg)


def _build(
    spec: _Spec,
    *,
    pcie: str = "none",
    idx: str = "sphere_int4",
    cache_json: str | None = None,
    window: int | None = -1,
    rows: int = 4,
    size_swa: int = 512,
    num_pages: int = 64,
    swa_dtype: torch.dtype = torch.float32,
    lazy_host_slabs: bool = False,
    poison_swa: bool = True,
    rel_extent: int = 0,
    local_blocks: int = 3,
) -> _Stack:
    n_full = len(spec.layer_kv_source) if spec.layer_kv_source is not None else len(spec.owner_full_ids)
    cfg = OasisConfig(
        num_layers=n_full,
        num_q_heads=spec.hq,
        num_kv_heads=spec.hkv_full,
        head_dim=spec.d_full,
        block_size=B,
        max_seq_len=256,
        resident_tokens=64,  # W = 8 blocks
        sink_blocks=2,
        local_blocks=local_blocks,
        transfer_cap_c=2,
        kv_dtype=torch.float32,
        pcie_quant=pcie,
        index_quant=idx,
        batch_size=rows,
        lazy_cpu_alloc=lazy_host_slabs,
        cpu_chunk_blocks=4,
    )
    kw: dict[str, Any] = {}
    if lazy_host_slabs:
        kw.update(lazy_host_slabs=True, host_chunk_blocks=4)
    if spec.layer_kv_source is not None:
        kw["layer_kv_source"] = spec.layer_kv_source
    full_pool = OasisMHATokenToKVPool(cfg, num_pages=num_pages, device="cpu", rel_extent=rel_extent, **kw)
    if spec.graph_full_ids is not None:
        full_pool.model_graph_layer_ids = spec.graph_full_ids
    swa_pool = _MockSwaMhaPool(
        size=size_swa, page_size=B, dtype=swa_dtype, head_num=spec.hkv_swa, head_dim=spec.d_swa,
        layer_num=len(spec.swa_ids),
    )
    if poison_swa:
        # Any read of an SWA slot the restore did not write shows up as a huge parity error.
        for t in (*swa_pool.k_buffer, *swa_pool.v_buffer):
            t.fill_(1e4)
    wrapper = _MockSWAKVPool(full_pool, swa_pool, spec.owner_full_ids, spec.swa_ids)
    alloc = OasisSWATokenToKVPoolAllocator(
        size=full_pool.logical_size, size_swa=size_swa, page_size=B, dtype=torch.float32, device="cpu", kvcache=wrapper,
    )
    req_to_token = torch.zeros((rows, 256), dtype=torch.int64)
    coord = OasisKVCoordinator(
        full_pool, alloc, req_to_token, max_bs=rows, max_draft_tokens=2,
        config_json=cache_json, prefix_cache_model_id="swa-test-model",
        sliding_window_size=spec.window_left if window == -1 else window,
        rel_extent=rel_extent,
    )
    hf = SimpleNamespace(model_type=spec.model_type, num_kv_shared_layers=0, **spec.hf_extra)
    runner = SimpleNamespace(
        token_to_kv_pool=wrapper,
        oasiskv_coordinator=coord,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        model_config=SimpleNamespace(hf_config=hf, hf_text_config=hf),
    )
    backend = OasisKVAttnBackend(runner)
    return _Stack(spec, full_pool, swa_pool, wrapper, alloc, req_to_token, coord, backend)


@dataclass
class _Truth:
    q: list[torch.Tensor]          # per forward layer: (S_max, Hq, D_l)
    k: dict[int, torch.Tensor]     # per owner layer_id: (S_max, Hkv_l, D_l)
    v: dict[int, torch.Tensor]


def _make_truth(spec: _Spec, s_max: int = 128, seed: int = 7) -> _Truth:
    gen = torch.Generator().manual_seed(seed)
    q, k, v = [], {}, {}
    for layer in spec.layers:
        q.append(torch.randn((s_max, spec.hq, layer.head_dim), generator=gen) * 0.25)
        if layer.layer_id not in k:
            k[layer.layer_id] = torch.randn((s_max, layer.tp_k_head_num, layer.head_dim), generator=gen) * 0.25
            v[layer.layer_id] = torch.randn((s_max, layer.tp_k_head_num, layer.v_head_dim), generator=gen) * 0.25
    return _Truth(q, k, v)


def _is_shared(layer: SimpleNamespace) -> bool:
    return layer.graph_layer_id != layer.layer_id


def _alloc_extend(st: _Stack, row: int, p: int, e: int) -> torch.Tensor:
    last = st.req_to_token[row, p - 1 : p] if p > 0 else torch.tensor([-1])
    locs = st.alloc.alloc_extend(
        torch.tensor([p]), torch.tensor([p]), torch.tensor([p + e]), torch.tensor([p + e]), last, e
    )
    assert locs is not None
    st.req_to_token[row, p : p + e] = locs
    return locs


def _alloc_decode(st: _Stack, row: int, cur_s: int) -> torch.Tensor:
    d = st.alloc.alloc_decode(
        torch.tensor([cur_s]), torch.tensor([cur_s]), st.req_to_token[row, cur_s - 2 : cur_s - 1]
    )
    assert d is not None
    st.req_to_token[row, cur_s - 1] = d[0]
    return d


def _extend(st: _Stack, tr: _Truth, row: int, p: int, e: int) -> list[torch.Tensor]:
    locs = _alloc_extend(st, row, p, e)
    fb = SimpleNamespace(
        forward_mode=_Mode("extend"), batch_size=1, req_pool_indices=torch.tensor([row]),
        extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[e], out_cache_loc=locs,
    )
    st.backend.init_forward_metadata(fb)
    outs = []
    for i, layer in enumerate(st.spec.layers):
        q = tr.q[i][p : p + e].reshape(e, -1)
        if _is_shared(layer):
            out = st.backend.forward(q, None, None, layer, fb, save_kv_cache=False)
        else:
            k = tr.k[layer.layer_id][p : p + e].reshape(e, -1)
            v = tr.v[layer.layer_id][p : p + e].reshape(e, -1)
            out = st.backend.forward(q, k, v, layer, fb, save_kv_cache=True)
        outs.append(out)
    return outs


def _decode(st: _Stack, tr: _Truth, row: int, cur_s: int) -> list[torch.Tensor]:
    d_loc = _alloc_decode(st, row, cur_s)
    fb = SimpleNamespace(
        forward_mode=_Mode("decode"), batch_size=1, real_batch_size=1,
        req_pool_indices=torch.tensor([row]), req_pool_indices_cpu=torch.tensor([row]),
        seq_lens=torch.tensor([cur_s]), seq_lens_cpu=torch.tensor([cur_s]), out_cache_loc=d_loc,
    )
    st.backend.init_forward_metadata(fb)
    pos = cur_s - 1
    outs = []
    for i, layer in enumerate(st.spec.layers):
        q = tr.q[i][pos : pos + 1].reshape(1, -1)
        if _is_shared(layer):
            out = st.backend.forward(q, None, None, layer, fb, save_kv_cache=False)
        else:
            k = tr.k[layer.layer_id][pos : pos + 1].reshape(1, -1)
            v = tr.v[layer.layer_id][pos : pos + 1].reshape(1, -1)
            out = st.backend.forward(q, k, v, layer, fb, save_kv_cache=True)
        outs.append(out)
    return outs


def _dense(spec: _Spec, tr: _Truth, i: int, p: int, e: int) -> torch.Tensor:
    layer = spec.layers[i]
    return _dense_ref_attention(
        tr.q[i][p : p + e],
        tr.k[layer.layer_id][: p + e],
        tr.v[layer.layer_id][: p + e],
        sm_scale=layer.scaling,
        prefix_len=p,
        window_left=layer.sliding_window_size,
        logit_cap=layer.logit_cap,
        sinks=getattr(layer, "sinks", None),
    )


def _admit(st: _Stack, row: int, end: int) -> SimpleNamespace:
    # No token ids on the req -> auto-caching is skipped; tests cache explicitly.
    req = SimpleNamespace(req_pool_idx=row, extend_end=end)
    st.coord.admit_request_into_staging(req)
    st.coord.move_ready_reqs()
    assert st.full_pool.seq_lens[row] == end
    return req


def _release(st: _Stack, row: int, length: int) -> None:
    st.coord.release_request(SimpleNamespace(req_pool_idx=row))
    st.alloc.free(st.req_to_token[row, :length])


def _assert_no_leaks(st: _Stack) -> None:
    assert st.alloc.conserve_available_size() == st.alloc.size_full
    assert st.alloc.swa_available_size() == st.swa_pool.size
    assert st.alloc.phys_available_pages() == st.full_pool.num_pages
    assert int((st.alloc.full_to_swa_index_mapping[:-1] != 0).sum()) == 0


def _toks(n: int, base: int = 1000) -> list[int]:
    return [base + i for i in range(n)]


def _run_suffix_and_decode(st: _Stack, tr: _Truth, row: int, L: int, S: int, n_dec: int) -> list[list[torch.Tensor]]:
    stages = [_extend(st, tr, row, L, S - L)]
    _admit(st, row, S)
    for t in range(n_dec):
        stages.append(_decode(st, tr, row, S + t + 1))
    return stages


def _cold_baseline(spec: _Spec, tr: _Truth, L: int, S: int, n_dec: int, **build_kw: Any) -> list[list[torch.Tensor]]:
    st = _build(spec, cache_json=None, **build_kw)
    _extend(st, tr, 0, 0, L)
    return _run_suffix_and_decode(st, tr, 0, L, S, n_dec)


def _check_vs_dense(spec: _Spec, tr: _Truth, stages: list[list[torch.Tensor]], S: int, L: int, atol: float) -> None:
    starts = [(L, S - L)] + [(S + t, 1) for t in range(len(stages) - 1)]
    for (p, e), outs in zip(starts, stages):
        for i, out in enumerate(outs):
            torch.testing.assert_close(out, _dense(spec, tr, i, p, e), atol=atol, rtol=atol)


# ===========================================================================
# Part 1: OKVP1 SWA tensor extension + slicing + validated match (no SGLang stack)
# ===========================================================================


def _tiny_cfg() -> OasisConfig:
    return OasisConfig(
        num_layers=1, num_q_heads=2, num_kv_heads=1, head_dim=16, block_size=4, max_seq_len=64,
        resident_tokens=16, sink_blocks=1, local_blocks=1, kv_dtype=torch.float32,
    )


def _tiny_snap(seq_len: int, *, swa_live: tuple[int, int] | None, window: int = 5, kind: str = "prefix",
               dtype: torch.dtype = torch.bfloat16) -> OasisKVSnapshot:
    cfg = _tiny_cfg()
    nb = seq_len // 4
    swa_tensors = None
    meta = None
    if swa_live is not None:
        lo, hi = swa_live
        t = hi - lo
        k = torch.arange(2 * t * 3 * 8, dtype=torch.float32).reshape(2, t, 3, 8).to(dtype)
        swa_tensors = {"k": k, "v": (k.float() * -1.5).to(dtype)}
        meta = {"swa": {"live_start": lo, "live_end": hi, "window_tokens": window, "num_swa_layers": 2,
                        "num_swa_kv_heads": 3, "swa_head_dim_k": 8, "swa_head_dim_v": 8, "swa_dtype": "bfloat16"}}
    return OasisKVSnapshot(
        key="k", seq_len=seq_len, n_blocks=nb, config_sig=build_config_sig(cfg),
        host_k=torch.randn(1, 1, nb, 4, 16), host_v=torch.randn(1, 1, nb, 4, 16),
        index_tensors={"k_min": torch.randn(1, 1, nb, 16), "k_max": torch.randn(1, 1, nb, 16)},
        resident_meta=meta, kind=kind, swa_tensors=swa_tensors,
    )


def test_okvp1_swa_tensors_roundtrip_bit_exact_and_backwards_compatible(tmp_path: Path) -> None:
    snap = _tiny_snap(24, swa_live=(8, 24))
    path = tmp_path / "swa.okvp1"
    size = snap.save_okvp1(path)
    assert size == snap.estimate_okvp1_size()
    assert snap.nbytes() > _tiny_snap(24, swa_live=None).nbytes()  # swa payload is accounted for
    back = OasisKVSnapshot.load_okvp1(path)
    assert back.swa_tensors is not None and set(back.swa_tensors) == {"k", "v"}
    for name in ("k", "v"):
        assert back.swa_tensors[name].dtype == torch.bfloat16
        assert torch.equal(back.swa_tensors[name], snap.swa_tensors[name])
    assert back.resident_meta == snap.resident_meta
    # CRC covers the swa payload: flip one payload byte inside the swa region -> load fails.
    manifest, header_total, *_ = OasisKVSnapshot.read_header_okvp1(path)
    swa_entry = next(e for e in manifest["tensors"] if e["name"] == "swa.k")
    raw = bytearray(path.read_bytes())
    raw[header_total + swa_entry["offset"] + 3] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Corrupted"):
        OasisKVSnapshot.load_okvp1(path)
    # Snapshots without SWA keep loading with swa_tensors=None (format unchanged).
    plain = _tiny_snap(24, swa_live=None)
    plain.save_okvp1(tmp_path / "plain.okvp1")
    assert OasisKVSnapshot.load_okvp1(tmp_path / "plain.okvp1").swa_tensors is None
    with pytest.raises(ValueError, match="exactly keys"):
        OasisKVSnapshot(key="x", seq_len=4, n_blocks=1, config_sig={}, host_k=torch.zeros(1),
                        host_v=torch.zeros(1), swa_tensors={"k": torch.zeros(1)})


def test_slice_blocks_swa_window_inside_live_span_and_evicted_raises() -> None:
    snap = _tiny_snap(24, swa_live=(8, 24), window=5)
    # n_blocks=4 -> new_seq_len=16, needs [11, 16) inside [8, 24) -> ok, exact slice.
    s16 = snap.slice_blocks(4)
    assert s16.seq_len == 16
    meta = s16.swa_meta()
    assert meta is not None and (meta["live_start"], meta["live_end"]) == (11, 16)
    assert meta["num_swa_kv_heads"] == 3 and meta["window_tokens"] == 5
    assert torch.equal(s16.swa_tensors["k"], snap.swa_tensors["k"][:, 3:8])
    assert torch.equal(s16.swa_tensors["v"], snap.swa_tensors["v"][:, 3:8])
    # n_blocks=3 -> 12 needs [7, 12) but saved span starts at 8 -> evicted before save.
    with pytest.raises(ValueError, match="evicted"):
        snap.slice_blocks(3)
    # Short prefixes need the window from 0 ([0, min(L, W))).
    full_live = _tiny_snap(24, swa_live=(0, 24), window=5)
    s4 = full_live.slice_blocks(1)
    assert (s4.swa_meta()["live_start"], s4.swa_meta()["live_end"]) == (0, 4)
    # swa_tensors without metadata fails closed.
    broken = _tiny_snap(24, swa_live=(8, 24))
    broken.resident_meta = None
    with pytest.raises(ValueError, match="resident_meta"):
        broken.slice_blocks(4)


@pytest.mark.parametrize("mode", ["ram", "nvme"])
def test_prefix_cache_match_validator_falls_back_and_reads_meta_without_payload(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = PrefixCacheConfig(
        ram_budget_bytes=(1 << 26) if mode == "ram" else 0,
        nvme_dir=tmp_path / "c" if mode == "nvme" else None,
        nvme_budget_bytes=(1 << 28) if mode == "nvme" else 0,
        cache_mode=mode, fsync_nvme=False,
    )
    pc = OasisPrefixCache(cfg)
    toks = _toks(24)
    deep = _tiny_snap(24, swa_live=(8, 24), window=5)
    shallow = _tiny_snap(8, swa_live=(0, 8), window=5)
    pc.put_prefix(toks, deep)
    pc.put_prefix(toks, shallow)
    sig = deep.config_sig

    def _validator(key: str, n: int, _tier: Any) -> bool:
        meta = pc.get_snapshot_resident_meta(key)["swa"]
        return meta["live_start"] <= max(0, n - 5) and n <= meta["live_end"]

    if mode == "nvme":
        # Fresh index over the same dir: metadata comes from the manifest, payload is never read.
        pc = OasisPrefixCache(cfg)
        load_calls: list[Any] = []

        def _no_payload_reads(*a: Any, **k: Any) -> Any:
            load_calls.append(a)
            raise AssertionError("match-time validation must not load tensor payloads")

        monkeypatch.setattr(OasisKVSnapshot, "load_okvp1", _no_payload_reads)
        monkeypatch.setattr(OasisKVSnapshot, "load_okvp1_file", _no_payload_reads)
        hit = pc.match_prefix(toks[:20], sig, validator=_validator)
        monkeypatch.undo()
        assert load_calls == []
    else:
        hit = pc.match_prefix(toks[:20], sig, validator=_validator)
    # 20 tokens needs [15, 20) inside the deep parent's [8, 24) -> served by sub-prefix slicing.
    assert hit is not None and hit[0] == 20
    # 12 needs [7, 12) -> deep parent rejected; 8 -> shallow exact snapshot accepted.
    hit12 = pc.match_prefix(toks[:12], sig, validator=_validator)
    assert hit12 is not None and hit12[0] == 8
    # Without validator the legacy behaviour is unchanged (longest hit).
    assert pc.match_prefix(toks[:12], sig)[0] == 12
    assert pc.get_snapshot_resident_meta("missing") is None


# ===========================================================================
# Part 2: Hybrid SWA allocator restore
# ===========================================================================


@pytest.mark.parametrize("prefix_len,live_start", [(40, 0), (40, 29), (43, 13), (43, 42), (5, 2)])
def test_swa_alloc_restored_prefix_page_offsets_continuation_and_zero_leaks(prefix_len: int, live_start: int) -> None:
    st = _build(_small_spec(), cache_json=None, poison_swa=False)
    alloc = st.alloc
    swa_before = alloc.swa_available_size()
    res = alloc.alloc_restored_prefix(prefix_len, swa_live_start=live_start)
    assert res is not None
    locs, kept = res
    swa_alloc_start = (live_start // B) * B
    n_pages = -(-(prefix_len - swa_alloc_start) // B)
    assert alloc.swa_available_size() == swa_before - n_pages * B
    m = alloc.translate_loc_from_full_to_swa(locs)
    assert (m[:live_start] == 0).all()
    assert (m[live_start:] > 0).all()
    pos = torch.arange(prefix_len)
    assert torch.equal(m[live_start:] % B, pos[live_start:] % B)
    assert torch.equal(locs % B, pos % B)
    st.req_to_token[0, :prefix_len] = locs
    # Decode continues on the same (partial) full + SWA page, then crosses into fresh pages.
    for cur_s in range(prefix_len + 1, prefix_len + 11):
        d = _alloc_decode(st, 0, cur_s)
        prev_full = st.req_to_token[0, cur_s - 2]
        prev_swa = alloc.translate_loc_from_full_to_swa(prev_full.view(1))
        new_swa = alloc.translate_loc_from_full_to_swa(d)
        if (cur_s - 1) % B != 0:
            assert int(d[0]) == int(prev_full) + 1
            assert int(new_swa[0]) == int(prev_swa[0]) + 1
        else:
            assert int(d[0]) % B == 0 and int(new_swa[0]) % B == 0
    alloc.free_phys_pages_list(kept)
    alloc.free(st.req_to_token[0, : prefix_len + 10])
    _assert_no_leaks(st)


def test_swa_alloc_restored_prefix_rejects_and_rolls_back_without_leaks() -> None:
    st = _build(_small_spec(), cache_json=None, size_swa=64, poison_swa=False)
    alloc = st.alloc
    # Invalid arguments.
    assert alloc.alloc_restored_prefix(0) is None
    assert alloc.alloc_restored_prefix(16, swa_live_start=16) is None
    assert alloc.alloc_restored_prefix(16, swa_live_start=-1) is None
    _assert_no_leaks(st)
    # SWA capacity short (64 slots = 8 pages, need 9) -> clean None, full side untouched.
    assert alloc.alloc_restored_prefix(72, swa_live_start=0) is None
    _assert_no_leaks(st)
    # SWA allocator failure after full allocation -> full rollback (logical, physical, SWA).
    orig = alloc.swa_attn_allocator.alloc
    alloc.swa_attn_allocator.alloc = lambda n: None  # type: ignore[method-assign]
    try:
        assert alloc.alloc_restored_prefix(16) is None
    finally:
        alloc.swa_attn_allocator.alloc = orig  # type: ignore[method-assign]
    _assert_no_leaks(st)
    # Non page-ordered SWA slots raise loudly with full rollback.
    alloc.swa_attn_allocator.alloc = lambda n: orig(n).flip(0)  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="page-ordered"):
            alloc.alloc_restored_prefix(16)
    finally:
        alloc.swa_attn_allocator.alloc = orig  # type: ignore[method-assign]
    _assert_no_leaks(st)
    # Per-request SWA ring layouts are unsupported.
    alloc._swa_req_ring = True
    assert alloc.alloc_restored_prefix(16) is None
    alloc._swa_req_ring = False
    _assert_no_leaks(st)


# ===========================================================================
# Part 3: End-to-end coordinator prefix cache (Gemma 4 26B-A4B dual geometry)
# ===========================================================================


@pytest.mark.parametrize("mode", ["ram", "nvme", "mixed"])
@pytest.mark.parametrize("tier", [("none", "sphere_int4"), ("int8", "int8"), ("wht_int4", "sphere_int4")])
def test_gemma4_26b_a4b_swa_prefix_cache_restore_parity(tmp_path: Path, mode: str, tier: tuple[str, str]) -> None:
    pcie, idx = tier
    spec = _gemma4_26b_a4b_spec(window_left=11)
    tr = _make_truth(spec, seed=26)
    L, S, n_dec = 32, 44, 10  # S + n_dec <= W*B = 64 (dense regime)
    toks = _toks(S)
    nvme = tmp_path / "nvme"
    cache_json = _cache_json(mode, nvme)

    cold = _cold_baseline(spec, tr, L, S, n_dec, pcie=pcie, idx=idx)

    st = _build(spec, pcie=pcie, idx=idx, cache_json=cache_json)
    assert st.coord.cache_mode == mode
    sig = st.coord._prefix_config_sig()
    assert sig["swa_head_dim_k"] == 256 and sig["head_dim"] == 512 and sig["swa_window_size"] == 11
    assert sig["swa_num_layers"] == 2 and sig["swa_num_kv_heads"] == 4 and sig["swa_layer_ids"] == [0, 2]
    _extend(st, tr, 0, 0, L)
    _admit(st, 0, L)
    key = st.coord.cache_request_prefix(0, toks[:L], persist_nvme=(mode != "ram"))
    assert key is not None
    stored = st.coord.prefix_cache.get(key, promote_to_ram=False)
    # Bounded SWA capture: ceil_align(2 * 11, 8) = 24 tokens -> saves [8, 32) instead of full [0, 32).
    assert stored.swa_tensors["k"].shape == (2, 24, 4, 256)
    assert stored.swa_meta()["live_start"] == 8 and stored.swa_meta()["live_end"] == L

    # Warm restore into row 1 of the same coordinator.
    matched, pre_locs = st.coord.try_restore_prefix(toks, row=1)
    assert matched == L and pre_locs is not None
    m1 = st.alloc.translate_loc_from_full_to_swa(pre_locs)
    assert (m1[:8] == 0).all() and (m1[8:] > 0).all()
    warm = _run_suffix_and_decode(st, tr, 1, L, S, n_dec)

    runs = [warm]
    if mode != "ram":
        # Cold process restart: fresh pools + coordinator over the same NVMe dir.
        st2 = _build(spec, pcie=pcie, idx=idx, cache_json=cache_json)
        assert st2.coord.prefix_cache.stats().nvme_entries >= 1
        m2, l2 = st2.coord.try_restore_prefix(toks, row=0)
        assert m2 == L and l2 is not None
        runs.append(_run_suffix_and_decode(st2, tr, 0, L, S, n_dec))
        _release(st2, 0, S + n_dec)
        _assert_no_leaks(st2)

    # Full layers: cold reads the prefix from exact staging pages, restore from quantized host slabs.
    full_tol = {"none": 1e-5, "int8": 2e-2, "wht_int4": 1e-1}[pcie]
    for run in runs:
        for stage_r, stage_c in zip(run, cold):
            for i, (o_r, o_c) in enumerate(zip(stage_r, stage_c)):
                if spec.layers[i].sliding_window_size >= 0:
                    assert torch.equal(o_r, o_c), f"SWA layer {i} not bit-exact vs cold baseline"
                else:
                    torch.testing.assert_close(o_r, o_c, atol=full_tol, rtol=full_tol)
    if len(runs) == 2:
        for stage_w, stage_n in zip(*runs):
            for o_w, o_n in zip(stage_w, stage_n):
                assert torch.equal(o_w, o_n), "warm vs cold-NVMe restore must be bit-identical"
    if pcie == "none":
        _check_vs_dense(spec, tr, warm, S, L, atol=1e-4)

    _release(st, 0, L)
    _release(st, 1, S + n_dec)
    _assert_no_leaks(st)


def test_gemma4_e4b_shared_kv_swa_prefix_cache_cold_nvme_reload(tmp_path: Path) -> None:
    """Gemma 4 E4B: Shared-KV full layers (5, 7 alias 3) + deduplicated physical SWA layers (4 aliases 2)."""
    hq, d_full, hkv_full, d_swa, hkv_swa, wl = 4, 64, 2, 32, 2, 15
    layers = [
        _layer(0, swa=True, hq=hq, hkv=hkv_swa, d=d_swa, window_left=wl, scaling=1.0, graph_lid=0),
        _layer(1, swa=False, hq=hq, hkv=hkv_full, d=d_full, window_left=wl, scaling=1.0, graph_lid=1),
        _layer(2, swa=True, hq=hq, hkv=hkv_swa, d=d_swa, window_left=wl, scaling=1.0, graph_lid=2),
        _layer(3, swa=False, hq=hq, hkv=hkv_full, d=d_full, window_left=wl, scaling=1.0, graph_lid=3),
        _layer(2, swa=True, hq=hq, hkv=hkv_swa, d=d_swa, window_left=wl, scaling=1.0, graph_lid=4),
        _layer(3, swa=False, hq=hq, hkv=hkv_full, d=d_full, window_left=wl, scaling=1.0, graph_lid=5),
        _layer(3, swa=False, hq=hq, hkv=hkv_full, d=d_full, window_left=wl, scaling=1.0, graph_lid=7),
    ]
    spec = _Spec([1, 3], [0, 2], layers, hq, hkv_full, d_full, hkv_swa, d_swa, wl,
                 layer_kv_source=[0, 1, 1, 1], graph_full_ids=(1, 3, 5, 7))
    tr = _make_truth(spec, seed=44)
    L, S, n_dec = 32, 41, 12
    toks = _toks(S, base=5000)
    cache_json = _cache_json("nvme", tmp_path / "nvme")

    cold = _cold_baseline(spec, tr, L, S, n_dec, lazy_host_slabs=True)
    st = _build(spec, cache_json=cache_json, lazy_host_slabs=True)
    assert st.full_pool.has_shared_kv
    sig = st.coord._prefix_config_sig()
    assert sig["layer_kv_source"] == [0, 1, 1, 1] and sig["swa_num_layers"] == 2
    _extend(st, tr, 0, 0, L)
    _admit(st, 0, L)
    key = st.coord.cache_request_prefix(0, toks[:L], persist_nvme=True)
    assert key is not None
    _release(st, 0, L)
    _assert_no_leaks(st)

    st2 = _build(spec, cache_json=cache_json, lazy_host_slabs=True)
    matched, _ = st2.coord.try_restore_prefix(toks, row=2)
    assert matched == L
    restored = _run_suffix_and_decode(st2, tr, 2, L, S, n_dec)
    for stage_r, stage_c in zip(restored, cold):
        for i, (o_r, o_c) in enumerate(zip(stage_r, stage_c)):
            if spec.layers[i].sliding_window_size >= 0:
                assert torch.equal(o_r, o_c)
            else:
                torch.testing.assert_close(o_r, o_c, atol=1e-5, rtol=1e-5)
    _check_vs_dense(spec, tr, restored, S, L, atol=1e-4)
    _release(st2, 2, S + n_dec)
    _assert_no_leaks(st2)


@pytest.mark.parametrize("model", ["gemma3_logit_cap", "gpt_oss_sinks"])
def test_gemma3_and_gpt_oss_swa_prefix_cache_roundtrip(tmp_path: Path, model: str) -> None:
    hq, hkv, d, wl = 4, 2, 64, 15
    if model == "gemma3_logit_cap":
        cap = 30.0
        layers = [
            _layer(0, swa=True, hq=hq, hkv=hkv, d=d, window_left=wl, scaling=d ** -0.5, logit_cap=cap),
            _layer(1, swa=False, hq=hq, hkv=hkv, d=d, window_left=wl, scaling=d ** -0.5, logit_cap=cap),
        ]
        spec = _Spec([1], [0], layers, hq, hkv, d, hkv, d, wl, model_type="gemma3",
                     hf_extra={"attn_logit_softcapping": cap, "query_pre_attn_scalar": d})
    else:
        layers = [
            _layer(0, swa=True, hq=hq, hkv=hkv, d=d, window_left=wl, scaling=d ** -0.5,
                   sinks=torch.tensor([2.5, -1.0, 4.0, 0.5])),
            _layer(1, swa=False, hq=hq, hkv=hkv, d=d, window_left=wl, scaling=d ** -0.5,
                   sinks=torch.tensor([3.0, 1.5, -0.5, 5.0])),
        ]
        spec = _Spec([1], [0], layers, hq, hkv, d, hkv, d, wl, model_type="gpt_oss")
    tr = _make_truth(spec, seed=33)
    L, S, n_dec = 40, 50, 8
    toks = _toks(S, base=300)
    cache_json = _cache_json("mixed", tmp_path / "nvme")
    st = _build(spec, cache_json=cache_json)
    _extend(st, tr, 0, 0, 24)
    _extend(st, tr, 0, 24, L - 24)
    _admit(st, 0, L)
    assert st.coord.cache_request_prefix(0, toks[:L], persist_nvme=True) is not None
    st2 = _build(spec, cache_json=cache_json)
    matched, _ = st2.coord.try_restore_prefix(toks, row=1)
    assert matched == L
    restored = _run_suffix_and_decode(st2, tr, 1, L, S, n_dec)
    _check_vs_dense(spec, tr, restored, S, L, atol=1e-4)
    _release(st2, 1, S + n_dec)
    _assert_no_leaks(st2)


# ===========================================================================
# Part 4: SWA eviction before save + sub-prefix slicing safety
# ===========================================================================


def test_swa_eviction_exact_hit_subprefix_decline_fallback_and_inside_slice(tmp_path: Path) -> None:
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=91)
    st = _build(spec, cache_json=_cache_json("ram", None), rows=4)
    toks = _toks(64)
    L = 48
    _extend(st, tr, 0, 0, L)
    # Upstream SWA eviction freed [0, 24) before the prefix is cached.
    st.alloc.free_swa(st.req_to_token[0, :24])
    _admit(st, 0, L)
    key = st.coord.cache_request_prefix(0, toks[:L])
    assert key is not None
    snap = st.coord.prefix_cache.get(key)
    assert (snap.swa_meta()["live_start"], snap.swa_meta()["live_end"]) == (24, 48)
    assert snap.swa_tensors["k"].shape[1] == 24

    # (a) Exact-length hit restores only [24, 48) into the SWA pool: [0, 24) stays unmapped.
    S = 56
    swa_before = st.alloc.swa_available_size()
    matched, pre_locs = st.coord.try_restore_prefix(toks[:S], row=1)
    assert matched == L
    m = st.alloc.translate_loc_from_full_to_swa(pre_locs)
    assert (m[:24] == 0).all() and (m[24:] > 0).all()
    assert st.alloc.swa_available_size() == swa_before - 24
    stages = _run_suffix_and_decode(st, tr, 1, L, S, 4)
    _check_vs_dense(spec, tr, stages, S, L, atol=1e-4)
    _release(st, 1, S + 4)

    # (b) Sub-prefix 32 needs [21, 32) but 21 < live_start=24 -> declined (as are 24 and 16).
    q_sub = toks[:32] + [9_999] * 9
    assert st.coord.match_prefix(q_sub) is None
    avail_before = (st.alloc.conserve_available_size(), st.alloc.swa_available_size(), st.alloc.phys_available_pages())
    assert st.coord.try_restore_prefix(q_sub, row=2) == (0, None)
    assert avail_before == (st.alloc.conserve_available_size(), st.alloc.swa_available_size(), st.alloc.phys_available_pages())
    # ...and with an earlier valid checkpoint at 16 the match falls back to it.
    _extend(st, tr, 2, 0, 16)
    _admit(st, 2, 16)
    assert st.coord.cache_request_prefix(2, toks[:16]) is not None
    _release(st, 2, 16)
    hit = st.coord.match_prefix(q_sub)
    assert hit is not None and hit[0] == 16

    # (c) Sub-prefix 40 needs [29, 40) inside [24, 48) -> served by slicing the 48-token parent.
    S2 = 47
    q_in = toks[:40] + [8_888] * 7
    hit40 = st.coord.match_prefix(q_in)
    assert hit40 is not None and hit40[0] == 40 and hit40[1] == key
    matched2, locs2 = st.coord.try_restore_prefix(q_in, row=3)
    assert matched2 == 40
    m2 = st.alloc.translate_loc_from_full_to_swa(locs2)
    # Rounded page slack [24, 29) stays unmapped (0) so stale slots never masquerade as live.
    assert (m2[:29] == 0).all() and (m2[29:] > 0).all()
    stages2 = _run_suffix_and_decode(st, tr, 3, 40, S2, 3)
    _check_vs_dense(spec, tr, stages2, S2, 40, atol=1e-4)
    _release(st, 3, S2 + 3)
    _release(st, 0, L)
    _assert_no_leaks(st)


def test_cache_request_prefix_skips_when_window_already_evicted(caplog: pytest.LogCaptureFixture) -> None:
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=5)
    st = _build(spec, cache_json=_cache_json("ram", None))
    _extend(st, tr, 0, 0, 40)
    st.alloc.free_swa(st.req_to_token[0, :32])  # live [32, 40): 8 < 11 required tokens
    _admit(st, 0, 40)
    with caplog.at_level("WARNING"):
        assert st.coord.cache_request_prefix(0, _toks(40)) is None
    assert "already evicted" in caplog.text
    assert st.coord.prefix_cache.stats().ram_entries == 0
    with pytest.raises(ValueError, match="live SWA span"):
        st.coord.spill_session("evicted", 0)
    assert st.full_pool.is_row_bound(0)  # nothing freed on the failed spill
    _release(st, 0, 40)
    _assert_no_leaks(st)


# ===========================================================================
# Part 5: Session spill / restore on SWA hybrids (aligned + unaligned)
# ===========================================================================


@pytest.mark.parametrize("seq_len", [40, 43])
def test_swa_session_spill_restore_continuation_and_atomic_rollback(tmp_path: Path, seq_len: int) -> None:
    spec = _gemma4_26b_a4b_spec(window_left=11)
    tr = _make_truth(spec, seed=seq_len)
    cache_json = _cache_json("nvme", tmp_path / "nvme")
    st = _build(spec, cache_json=cache_json)
    _extend(st, tr, 0, 0, 32)
    _admit(st, 0, 32)
    for cur_s in range(33, seq_len + 1):
        _decode(st, tr, 0, cur_s)
    assert int(st.full_pool.seq_lens[0]) == seq_len
    dst = st.coord.spill_session("sess", 0)
    assert dst is not None and dst.exists()
    _assert_no_leaks(st)  # 0 leaked full logical / physical / SWA pages after spill

    st2 = _build(spec, cache_json=cache_json)
    state0 = (st2.alloc.conserve_available_size(), st2.alloc.swa_available_size(), st2.alloc.phys_available_pages())
    orig = st2.coord._restore_swa_snapshot_window

    def _boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("injected SWA restore failure")

    st2.coord._restore_swa_snapshot_window = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="injected"):
        st2.coord.restore_session("sess", row=1)
    assert state0 == (st2.alloc.conserve_available_size(), st2.alloc.swa_available_size(), st2.alloc.phys_available_pages())
    assert int((st2.alloc.full_to_swa_index_mapping[:-1] != 0).sum()) == 0
    assert st2.coord.prefix_cache.stats().nvme_entries == 1  # claim aborted, session kept
    st2.coord._restore_swa_snapshot_window = orig  # type: ignore[method-assign]

    restored = st2.coord.restore_session("sess", row=1)
    assert restored is not None
    r_len, r_locs, _ = restored
    assert r_len == seq_len
    assert st2.coord.prefix_cache.stats().nvme_entries == 0
    m = st2.alloc.translate_loc_from_full_to_swa(r_locs)
    assert (m[seq_len - 11 :] > 0).all()
    # Next turn: extend continues on the partial last page (full AND SWA offsets contiguous).
    e = 9
    stages = [_extend(st2, tr, 1, seq_len, e)]
    new_locs = st2.req_to_token[1, seq_len : seq_len + e]
    if seq_len % B:
        assert int(new_locs[0]) == int(r_locs[-1]) + 1
        assert int(st2.alloc.translate_loc_from_full_to_swa(new_locs[:1])[0]) == int(m[-1]) + 1
    S = seq_len + e
    _admit(st2, 1, S)
    for t in range(3):
        stages.append(_decode(st2, tr, 1, S + t + 1))
    _check_vs_dense(spec, tr, stages, S, seq_len, atol=1e-4)
    _release(st2, 1, S + 3)
    _assert_no_leaks(st2)


# ===========================================================================
# Part 6: Config signature isolation + fail-loudly launch guards
# ===========================================================================


@pytest.mark.parametrize(
    "variant",
    ["window", "swa_head_dim", "swa_num_layers", "swa_dtype", "identical"],
)
def test_swa_config_signature_isolation(tmp_path: Path, variant: str) -> None:
    nvme = tmp_path / "nvme"
    cache_json = _cache_json("nvme", nvme)
    base = _small_spec(window_left=11)
    tr = _make_truth(base, seed=12)
    st = _build(base, cache_json=cache_json)
    toks = _toks(40)
    _extend(st, tr, 0, 0, 32)
    _admit(st, 0, 32)
    assert st.coord.cache_request_prefix(0, toks[:32]) is not None

    kw: dict[str, Any] = {}
    spec_b = base
    if variant == "window":
        spec_b = _small_spec(window_left=12)
    elif variant == "swa_head_dim":
        spec_b = _small_spec(window_left=11, d_swa=16)
    elif variant == "swa_num_layers":
        spec_b = _small_spec(window_left=11, swa_ids=(0, 1))
    elif variant == "swa_dtype":
        kw["swa_dtype"] = torch.bfloat16
    st_b = _build(spec_b, cache_json=cache_json, **kw)
    hit = st_b.coord.match_prefix(toks)
    if variant == "identical":
        assert hit is not None and hit[0] == 32
    else:
        assert hit is None
        assert st_b.coord.try_restore_prefix(toks, row=0) == (0, None)
        _assert_no_leaks(st_b)


def test_swa_session_restore_rejects_geometry_mismatch_before_allocating(tmp_path: Path) -> None:
    cache_json = _cache_json("nvme", tmp_path / "nvme")
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=3)
    st = _build(spec, cache_json=cache_json)
    _extend(st, tr, 0, 0, 24)
    _admit(st, 0, 24)
    st.coord.spill_session("s", 0)
    st_b = _build(_small_spec(window_left=12), cache_json=cache_json)
    with pytest.raises(ValueError, match="swa_window_size"):
        st_b.coord.restore_session("s", row=0)
    _assert_no_leaks(st_b)
    assert st_b.coord.prefix_cache.stats().nvme_entries == 1


def test_swa_fail_loudly_launch_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("OasisPrefixCache must not be constructed on a rejected hybrid SWA launch")

    cache_json = _cache_json("nvme", tmp_path / "nvme")
    spec = _small_spec(window_left=11)

    st = _build(spec, cache_json=None)  # cache off: no guards apply
    full_pool, alloc, rtt = st.full_pool, st.alloc, st.req_to_token
    monkeypatch.setattr(_oc, "OasisPrefixCache", _forbid)

    with pytest.raises(ValueError, match="hybrid SWA.*sliding_window_size"):
        OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json=cache_json)
    with pytest.raises(ValueError, match="hybrid SWA.*sliding_window_size"):
        OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json=cache_json, sliding_window_size=0)
    alloc._swa_req_ring = True
    with pytest.raises(ValueError, match="hybrid SWA.*swa_req_ring"):
        OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json=cache_json, sliding_window_size=11)
    alloc._swa_req_ring = False

    # Inkling 2 Mini: looped ShortConv + SWA (rel_extent > 0) has un-snapshotted recurrent state.
    st_rel = _build(spec, cache_json=None, rel_extent=8, local_blocks=3)
    with pytest.raises(ValueError, match="hybrid SWA.*rel_extent"):
        OasisKVCoordinator(
            st_rel.full_pool, st_rel.alloc, st_rel.req_to_token, max_bs=4,
            config_json=cache_json, sliding_window_size=11, rel_extent=8,
        )

    # Missing swa_kv_pool.
    swa_pool = st.wrapper.swa_kv_pool
    st.wrapper.swa_kv_pool = None
    with pytest.raises(ValueError, match="hybrid SWA.*swa_kv_pool"):
        OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json=cache_json, sliding_window_size=11)
    st.wrapper.swa_kv_pool = swa_pool
    assert not (tmp_path / "nvme").exists()  # no NVMe dir created / scanned on any rejected launch

    # Window size resolved from the SWA kvcache when not passed explicitly; cache_mode='off' skips guards.
    monkeypatch.undo()
    st.wrapper.sliding_window_size = 11
    ok = OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json=cache_json)
    assert ok._swa_window_size == 11 and ok.cache_mode == "nvme"
    off = OasisKVCoordinator(full_pool, alloc, rtt, max_bs=4, config_json='{"cache_mode": "off"}')
    assert off.prefix_cache is None


# ===========================================================================
# Part 7: Review-hardening regressions (unaligned slack, stale rows, bounds, 4D HND, wiring)
# ===========================================================================


def test_unaligned_live_start_restore_recache_never_exposes_poisoned_slack() -> None:
    """Restoring an unaligned live_start must leave [page_floor(live_start), live_start) unmapped so
    a subsequent re-cache never marks stale/poisoned SWA slots live or serves them to a shorter sub-prefix."""
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=77)
    st = _build(spec, cache_json=_cache_json("ram", None), rows=4, poison_swa=True)
    toks = _toks(64, base=7000)

    # Row 0: build 48 tokens, evict [0, 24), cache -> live span [24, 48).
    _extend(st, tr, 0, 0, 48)
    st.alloc.free_swa(st.req_to_token[0, :24])
    _admit(st, 0, 48)
    key48 = st.coord.cache_request_prefix(0, toks[:48])
    assert key48 is not None

    # Sub-prefix 40 slices the 48-token parent to live_start = 40 - 11 = 29 (unaligned to B=8!).
    q40 = toks[:40] + [11_111] * 8
    matched, locs = st.coord.try_restore_prefix(q40, row=1)
    assert matched == 40 and locs is not None
    m = st.alloc.translate_loc_from_full_to_swa(locs)
    assert (m[:29] == 0).all() and (m[29:] > 0).all()

    # Re-cache row 1 at 40 tokens (using a distinct cache to inspect the exported live_start directly).
    ext = st.coord._extract_swa_snapshot_window(1, 40)
    assert ext is not None
    swa_tensors, swa_meta = ext
    assert swa_meta["live_start"] == 29 and swa_meta["live_end"] == 40
    assert swa_tensors["k"].shape[1] == 11
    assert torch.isfinite(swa_tensors["k"]).all() and (swa_tensors["k"].abs() < 1e4).all()

    # After inserting row 1's re-cached 40-token snapshot into a fresh cache, a shorter 32-token query
    # (needs [21, 32), intersecting slack [24, 29)) MUST be declined rather than served stale data.
    st2 = _build(spec, cache_json=_cache_json("ram", None), rows=2, poison_swa=True)
    snap40 = st.full_pool.export_snapshot(
        1, model_id=st.coord.prefix_cache_model_id, include_resident_exact=False, align_to_block=True, seq_len_override=40
    )
    snap40 = st.coord._attach_swa_window(snap40, ext)
    st2.coord.prefix_cache.put_prefix(toks[:40], snap40)
    assert st2.coord.match_prefix(toks[:32] + [22_222] * 4) is None
    assert st2.coord.match_prefix(toks[:40] + [22_222] * 4)[0] == 40

    _release(st, 0, 48)
    _release(st, 1, 40)
    _assert_no_leaks(st)


def test_stale_req_to_token_zeroed_on_spill_and_failed_restore(tmp_path: Path) -> None:
    """`req_to_token` must not retain freed slot IDs after spill_session, failed try_restore_prefix,
    or failed restore_session (both commit_session_restore=False and exception paths)."""
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=88)
    cache_json = _cache_json("nvme", tmp_path / "nvme")
    st = _build(spec, cache_json=cache_json, rows=4)
    toks = _toks(48, base=8000)

    # 1) spill_session zeroes req_to_token[row, :S] when free_logical_locs=True.
    _extend(st, tr, 0, 0, 32)
    _admit(st, 0, 32)
    assert int((st.req_to_token[0, :32] != 0).sum()) == 32
    st.coord.spill_session("sess_zero", 0)
    assert (st.req_to_token[0, :32] == 0).all()
    _assert_no_leaks(st)

    # 2) restore_session failure when commit_session_restore returns False zeroes req_to_token.
    orig_commit = st.coord.prefix_cache.commit_session_restore
    st.coord.prefix_cache.commit_session_restore = lambda _c: False  # type: ignore[method-assign]
    try:
        assert st.coord.restore_session("sess_zero", row=1) is None
    finally:
        st.coord.prefix_cache.commit_session_restore = orig_commit  # type: ignore[method-assign]
    assert (st.req_to_token[1, :32] == 0).all()
    _assert_no_leaks(st)

    # 3) restore_session exception after copying locs zeroes req_to_token.
    orig_swa_restore = st.coord._restore_swa_snapshot_window
    st.coord._restore_swa_snapshot_window = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="boom"):
            st.coord.restore_session("sess_zero", row=2)
    finally:
        st.coord._restore_swa_snapshot_window = orig_swa_restore  # type: ignore[method-assign]
    assert (st.req_to_token[2, :32] == 0).all()
    _assert_no_leaks(st)

    # 4) try_restore_prefix failure after copying locs zeroes req_to_token.
    res = st.coord.restore_session("sess_zero", row=0, delete_after_restore=True)
    assert res is not None
    assert st.coord.cache_request_prefix(0, toks[:32]) is not None
    _release(st, 0, 32)
    st.coord._restore_swa_snapshot_window = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom2"))  # type: ignore[method-assign]
    try:
        assert st.coord.try_restore_prefix(toks[:40], row=3) == (0, None)
    finally:
        st.coord._restore_swa_snapshot_window = orig_swa_restore  # type: ignore[method-assign]
    assert (st.req_to_token[3, :32] == 0).all()
    _assert_no_leaks(st)


def test_swa_snapshot_size_cap_and_pre_gather_budget_skip(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Prefix caching bounds saved SWA tokens (no unbounded multi-GB copies on long prompts),
    spill_session saves only the exact window, and over-budget skips BEFORE calling _swa_gather."""
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=99)
    # Long 56-token prompt with NO SWA eviction: default cap = ceil_align(2*11, 8) = 24 tokens.
    st = _build(spec, cache_json=_cache_json("ram", None), rows=2)
    toks = _toks(64, base=9000)
    _extend(st, tr, 0, 0, 56)
    _admit(st, 0, 56)
    key = st.coord.cache_request_prefix(0, toks[:56])
    assert key is not None
    snap = st.coord.prefix_cache.get(key)
    assert snap is not None
    assert snap.swa_tensors["k"].shape[1] == 24
    assert (snap.swa_meta()["live_start"], snap.swa_meta()["live_end"]) == (32, 56)

    # spill_session saves ONLY exact required window (11 tokens), never extra history.
    st.coord.spill_session("sess_exact", 0)
    claim = st.coord.prefix_cache.begin_session_restore("sess_exact", consume=False)
    assert claim is not None
    assert claim.snap.swa_tensors["k"].shape[1] == 11
    assert (claim.snap.swa_meta()["live_start"], claim.snap.swa_meta()["live_end"]) == (45, 56)
    st.coord.prefix_cache.abort_session_restore(claim)
    _assert_no_leaks(st)

    # Pre-gather budget check: tiny ram_budget_bytes skips BEFORE _swa_gather is ever invoked.
    tiny_cfg = json.dumps({"cache_mode": "ram", "prefix_cache_ram_gb": 1e-7, "prefix_cache_min_blocks": 2})
    st_tiny = _build(spec, cache_json=tiny_cfg, rows=2)
    _extend(st_tiny, tr, 0, 0, 32)
    _admit(st_tiny, 0, 32)
    gather_calls: list[int] = []
    orig_gather = st_tiny.coord._swa_gather

    def _forbid_gather(layer: int, locs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gather_calls.append(layer)
        return orig_gather(layer, locs)

    st_tiny.coord._swa_gather = _forbid_gather  # type: ignore[method-assign]
    with caplog.at_level("WARNING"):
        assert st_tiny.coord.cache_request_prefix(0, toks[:32]) is None
    assert gather_calls == []
    assert "exceeds cache budget" in caplog.text
    _release(st_tiny, 0, 32)
    _assert_no_leaks(st_tiny)


def test_swa_4d_hnd_start_layer_and_refresh_nvme_index(tmp_path: Path) -> None:
    """4D HND SWA buffers `[num_pages, H_kv, page_size, D]`, non-zero PP `start_layer`, and
    `refresh_nvme_index()` metadata hydration all round-trip losslessly."""

    class _HndSwaPool:
        def __init__(self, num_slots: int, n_layers: int, hkv: int, d: int, page_size: int, start_layer: int) -> None:
            self.layer_num = n_layers
            self.start_layer = start_layer
            self.dtype = torch.float32
            n_pages = (num_slots + page_size - 1) // page_size + 2
            self._k = [torch.full((n_pages, hkv, page_size, d), 7777.0) for _ in range(n_layers)]
            self._v = [torch.full((n_pages, hkv, page_size, d), -7777.0) for _ in range(n_layers)]
            for l in range(n_layers):
                self._k[l][0, :, 0, :].zero_()
                self._v[l][0, :, 0, :].zero_()

        def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
            idx = int(layer_id) - self.start_layer
            if not (0 <= idx < self.layer_num):
                raise IndexError(f"layer_id {layer_id} outside [{self.start_layer}, {self.start_layer + self.layer_num})")
            return self._k[idx], self._v[idx]

    nvme = tmp_path / "nvme"
    cache_json = _cache_json("nvme", nvme)
    spec = _small_spec(window_left=11)
    st = _build(spec, cache_json=None, rows=2)
    # Replace swa_kv_pool with a 4D HND pool whose start_layer=4 (pipeline stage 1).
    hnd_pool = _HndSwaPool(512, n_layers=1, hkv=spec.hkv_swa, d=spec.d_swa, page_size=B, start_layer=4)
    st.wrapper.swa_kv_pool = hnd_pool
    coord = OasisKVCoordinator(
        st.full_pool, st.alloc, st.req_to_token, max_bs=2, config_json=cache_json, sliding_window_size=11
    )
    assert coord._prefix_config_sig()["swa_start_layer"] == 4

    # Populate 32 tokens directly into full pool + 4D HND SWA pool.
    toks = _toks(40, base=12000)
    locs = st.alloc.alloc_extend(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([32]), torch.tensor([32]), torch.tensor([-1]), 32
    )
    assert locs is not None
    st.req_to_token[0, :32] = locs
    swa_locs = st.alloc.translate_loc_from_full_to_swa(locs).to(torch.int64)
    gen = torch.Generator().manual_seed(42)
    k_ref = torch.randn(32, spec.hkv_swa, spec.d_swa, generator=gen)
    v_ref = torch.randn(32, spec.hkv_swa, spec.d_swa, generator=gen)
    pg, off = swa_locs // B, swa_locs % B
    hnd_pool._k[0][pg, :, off, :] = k_ref
    hnd_pool._v[0][pg, :, off, :] = v_ref
    # Write dummy full-layer KV and admit row 0.
    k_full = torch.randn(32, spec.hkv_full, spec.d_full, generator=gen)
    v_full = torch.randn(32, spec.hkv_full, spec.d_full, generator=gen)
    st.full_pool.set_kv_buffer(None, locs, k_full, v_full, layer_id_override=0)
    surplus = coord._admit_row_from_staging(0, 32)
    if surplus:
        st.alloc.free_phys_pages_list(surplus)
    assert coord.cache_request_prefix(0, toks[:32], persist_nvme=True) is not None

    # Separate observer starts empty before write? Create fresh coordinator AFTER write, then also add a
    # second snapshot and call refresh_nvme_index() on a second reader to verify manifest metadata hydration.
    st2 = _build(spec, cache_json=None, rows=2)
    hnd_pool2 = _HndSwaPool(512, n_layers=1, hkv=spec.hkv_swa, d=spec.d_swa, page_size=B, start_layer=4)
    st2.wrapper.swa_kv_pool = hnd_pool2
    coord2 = OasisKVCoordinator(
        st2.full_pool, st2.alloc, st2.req_to_token, max_bs=2, config_json=cache_json, sliding_window_size=11
    )
    # Write a 40-token snapshot from st via a second row so coord2 discovers it via refresh_nvme_index().
    coord2.prefix_cache._nvme.clear()
    coord2.prefix_cache._subprefix.clear()
    coord2.prefix_cache._nvme_bytes = 0
    assert coord2.prefix_cache.refresh_nvme_index() >= 1
    hit = coord2.match_prefix(toks)
    assert hit is not None and hit[0] == 32
    m_len, r_locs = coord2.try_restore_prefix(toks, row=1)
    assert m_len == 32 and r_locs is not None
    r_swa = st2.alloc.translate_loc_from_full_to_swa(r_locs[8:32]).to(torch.int64)
    rpg, roff = r_swa // B, r_swa % B
    assert torch.equal(hnd_pool2._k[0][rpg, :, roff, :], k_ref[8:32])
    assert torch.equal(hnd_pool2._v[0][rpg, :, roff, :], v_ref[8:32])
    st2.alloc.free_phys_pages_list(st2.full_pool.unbind_request(1))
    st2.full_pool.release_host_chunks(1)
    st2.alloc.free(r_locs)
    _assert_no_leaks(st2)


def test_apply_wiring_prepare_for_extend_enables_paged_swa_and_excludes_ring() -> None:
    """Execute the actual `managers/schedule_batch.py` `prepare_for_extend` snippet from `apply_wiring.py`
    to confirm paged hybrid SWA models hit `match_prefix` + `try_restore_prefix` while `swa_req_ring=True` stays off."""
    src = (ROOT / "integrations" / "sglang" / "apply_wiring.py").read_text()
    marker = 'edit("managers/schedule_batch.py",\n\'\'\'        # Init tensors'
    pos = src.find(marker)
    assert pos != -1, "could not locate prepare_for_extend edit block in apply_wiring.py"
    # Extract the replacement body (second triple-quoted string inside this edit() call).
    q1 = src.index("'''", pos)
    q2 = src.index("'''", q1 + 3)
    q3 = src.index("'''", q2 + 3)
    q4 = src.index("'''", q3 + 3)
    snippet = src[q3 + 3 : q4]
    assert "has_window_pool" not in snippet, "prepare_for_extend must no longer exclude paged hybrid SWA models"
    assert "swa_req_ring" in snippet

    # Dedent snippet into a real function and execute it against our real SWA allocator + coordinator.
    import textwrap
    import types

    fn_src = "def _run_hook(self):\n" + textwrap.indent(textwrap.dedent(snippet), "    ") + "\n    return input_ids\n"
    ns: dict[str, Any] = {}
    exec(fn_src, ns)  # noqa: S102
    run_hook = ns["_run_hook"]

    # Provide stub `sglang.srt.mem_cache.allocation` in sys.modules for the snippet's local import.
    spec = _small_spec(window_left=11)
    tr = _make_truth(spec, seed=55)
    st = _build(spec, cache_json=_cache_json("ram", None), rows=4)
    toks = _toks(44, base=15000)
    _extend(st, tr, 0, 0, 32)
    _admit(st, 0, 32)
    assert st.coord.cache_request_prefix(0, toks[:32]) is not None

    alloc_calls: list[int] = []
    released_rows: list[int] = []

    def _fake_alloc_req_slots(_storage: Any, _state: Any, reqs_arg: list[Any], _tree: Any) -> list[int]:
        row = 1 + len(alloc_calls)
        alloc_calls.append(row)
        reqs_arg[0].kv.req_pool_idx = row
        reqs_arg[0].kv.holds_kv = True
        return [row]

    def _fake_release_row(req: Any) -> None:
        assert req.kv.holds_kv and req.kv.req_pool_idx is not None
        released_rows.append(int(req.kv.req_pool_idx))
        req.kv.req_pool_idx = None
        req.kv.holds_kv = False

    fake_storage = SimpleNamespace(release_row=_fake_release_row)
    fake_mod = types.ModuleType("sglang.srt.mem_cache.allocation")
    fake_mod.alloc_req_slots = _fake_alloc_req_slots  # type: ignore[attr-defined]
    fake_mod.kv_storage_of = lambda _rtp, _alloc: fake_storage  # type: ignore[attr-defined]
    saved_mods = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.mem_cache", "sglang.srt.mem_cache.allocation")}
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["sglang.srt.mem_cache.allocation"] = fake_mod
    try:
        def _make_req(fill_ids: list[int]) -> Any:
            kv = SimpleNamespace(holds_kv=False, kv_allocated_len=0, req_pool_idx=None)
            return SimpleNamespace(
                prefix_len=0,
                extend_batch_idx=0,
                kv=kv,
                multimodal_inputs=None,
                input_embeds=None,
                positional_embed_overrides=None,
                full_untruncated_fill_ids=list(fill_ids),
                extend_end=len(fill_ids),
                get_fill_ids=lambda: list(fill_ids),
            )

        # 1) Paged hybrid SWA (`has_window_pool=True`, `swa_req_ring=False`) MUST restore the 32-token prefix.
        req_paged = _make_req(toks)
        batch_paged = SimpleNamespace(
            reqs=[req_paged],
            oasiskv_coordinator=st.coord,
            token_to_kv_pool_allocator=st.alloc,
            req_to_token_pool=st.req_to_token,
            tree_cache=None,
            chunked_req=None,
            contains_last_prefill_chunk=False,
        )
        out_ids = run_hook(batch_paged)
        assert req_paged.prefix_len == 32
        assert req_paged.kv.kv_allocated_len == 32
        assert req_paged.kv.holds_kv is True
        assert out_ids == [toks[32:]]
        assert len(alloc_calls) == 1 and released_rows == []

        # 2) Failed restore (e.g. capacity shortfall -> try_restore_prefix returns (0, None)) MUST release
        #    the newly acquired row so downstream `alloc_for_extend` never sees a half-bound row.
        req_fail = _make_req(toks)
        orig_try = st.coord.try_restore_prefix
        st.coord.try_restore_prefix = lambda *_a, **_k: (0, None)  # type: ignore[method-assign]
        try:
            batch_fail = SimpleNamespace(
                reqs=[req_fail],
                oasiskv_coordinator=st.coord,
                token_to_kv_pool_allocator=st.alloc,
                req_to_token_pool=st.req_to_token,
                tree_cache=None,
                chunked_req=None,
                contains_last_prefill_chunk=False,
            )
            out_fail = run_hook(batch_fail)
        finally:
            st.coord.try_restore_prefix = orig_try  # type: ignore[method-assign]
        assert req_fail.prefix_len == 0
        assert req_fail.kv.kv_allocated_len == 0
        assert req_fail.kv.holds_kv is False and req_fail.kv.req_pool_idx is None
        assert out_fail == [toks]
        assert len(alloc_calls) == 2 and released_rows == [2]

        # 3) `swa_req_ring=True` MUST stay excluded from the hook.
        req_ring = _make_req(toks)
        st.alloc._swa_req_ring = True
        try:
            batch_ring = SimpleNamespace(
                reqs=[req_ring],
                oasiskv_coordinator=st.coord,
                token_to_kv_pool_allocator=st.alloc,
                req_to_token_pool=st.req_to_token,
                tree_cache=None,
                chunked_req=None,
                contains_last_prefill_chunk=False,
            )
            out_ring = run_hook(batch_ring)
        finally:
            st.alloc._swa_req_ring = False
        assert req_ring.prefix_len == 0
        assert req_ring.kv.kv_allocated_len == 0
        assert out_ring == [toks]
        assert len(alloc_calls) == 2
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    _release(st, 0, 32)
    _release(st, 1, 32)
    _assert_no_leaks(st)


def test_swa_meta_parser_fails_closed_on_nonfinite_and_bool_values() -> None:
    """Malformed JSON numbers like `1e999` (float inf), `nan`, or `bool` fail closed instead of raising."""
    from oasiskv.prefix_cache import swa_meta_from_resident_meta, swa_window_covers

    bad_headers = [
        {"swa": {"live_start": float("inf"), "live_end": 32, "window_tokens": 11}},
        {"swa": {"live_start": 0, "live_end": float("inf"), "window_tokens": 11}},
        {"swa": {"live_start": 0, "live_end": 32, "window_tokens": float("nan")}},
        {"swa": {"live_start": False, "live_end": 32, "window_tokens": True}},
        {"swa": json.loads('{"live_start": 1e999, "live_end": 32, "window_tokens": 11}')},
    ]
    for hdr in bad_headers:
        assert swa_meta_from_resident_meta(hdr) is None
        assert swa_window_covers(hdr, 32, 11) is False
