"""Apply OasisKV wiring to an SGLang checkout (exact-anchor replacements; fails loudly on drift)."""
import re, sys
from pathlib import Path

# Usage: apply_wiring.py <sglang-checkout> [<oasiskv-sglang-src-dir>]
# The runtime modules live in src/oasiskv/integrations/sglang/. The files next to this script are
# 5-line `OASISKV_REPO_SHIM` aliases, so a legacy `integrations/sglang` argument (or none) is
# resolved to the real sources; copying a shim into SGLang would break the server.
_REAL_SRC = Path(__file__).resolve().parents[2] / "src/oasiskv/integrations/sglang"


def _resolve_src(arg):
    src = Path(arg) if arg else _REAL_SRC
    probe = src / "oasiskv_backend.py"
    if probe.is_file() and "OASISKV_REPO_SHIM" in probe.read_text():
        src = _REAL_SRC
    for name in ("oasiskv_memory_pool.py", "oasiskv_draft_ring.py", "oasiskv_coordinator.py", "oasiskv_backend.py", "oasiskv_qsa.py"):
        f = src / name
        if not f.is_file():
            raise FileNotFoundError(f"missing OasisKV SGLang source {f}")
        if "OASISKV_REPO_SHIM" in f.read_text():
            raise RuntimeError(f"refusing to copy repo shim {f} into SGLang")
    return src


SG = Path(sys.argv[1]) / "python/sglang/srt"
SRC = _resolve_src(sys.argv[2] if len(sys.argv) > 2 else None)
print(f"OasisKV SGLang sources: {SRC}")


def edit(rel, old, new, count=1):
    p = SG / rel
    s = p.read_text()
    n = s.count(old)
    assert n == count, f"{rel}: anchor found {n}x, expected {count}:\n{old}"
    p.write_text(s.replace(old, new))


def edit_any(rel, variants, count=1):
    """Apply the first matching (old, new) anchor variant (supports v1.0.0 and PR #55182 qwen4 branch)."""
    p = SG / rel
    s = p.read_text()
    for old, new in variants:
        if s.count(old) == count:
            p.write_text(s.replace(old, new))
            return
    raise AssertionError(
        f"{rel}: none of {len(variants)} anchor variants matched (expected {count}x):\n{variants[0][0]}"
    )


# ---- new files (relative imports -> in-tree absolute imports)
def copy(name, dst, subs):
    s = (SRC / name).read_text()
    for a, b in subs:
        assert a in s, (name, a)
        s = s.replace(a, b)
    (SG / dst).write_text(s)

copy("oasiskv_memory_pool.py", "mem_cache/oasiskv_memory_pool.py", [])
copy("oasiskv_draft_ring.py", "mem_cache/oasiskv_draft_ring.py", [])
copy("oasiskv_coordinator.py", "managers/oasiskv_coordinator.py",
     [("from .oasiskv_memory_pool import", "from sglang.srt.mem_cache.oasiskv_memory_pool import")])
copy("oasiskv_backend.py", "layers/attention/oasiskv_backend.py",
     [("from .oasiskv_coordinator import", "from sglang.srt.managers.oasiskv_coordinator import"),
      ("from .oasiskv_memory_pool import", "from sglang.srt.mem_cache.oasiskv_memory_pool import")])
copy("oasiskv_qsa.py", "mem_cache/oasiskv_qsa.py",
     [("from .oasiskv_memory_pool import", "from sglang.srt.mem_cache.oasiskv_memory_pool import")])

# ---- 1. server args: arg_groups/fields/memory.py
edit("arg_groups/fields/memory.py",
'''            aliases=["--hierarchical-sparse-attention-extra-config"],
        ),
    ] = None
''',
'''            aliases=["--hierarchical-sparse-attention-extra-config"],
        ),
    ] = None

    # -------------------------------------------------------------------------
    # OasisKV lookahead sparse KV prefetch (GQA/MHA)
    # -------------------------------------------------------------------------
    enable_oasiskv: A[
        bool,
        "Enable OasisKV lookahead sparse KV prefetch (requires --attention-backend oasiskv and --disable-radix-cache)",
    ] = False
    oasiskv_config: A[
        Optional[str],
        Arg(
            help='A dictionary in JSON string format for OasisKV. Example: \\'{"resident_tokens": 2048, "sink_blocks": 4, "local_blocks": 8, "transfer_cap_c": 4, "pcie_quant": "int8", "max_draft_tokens": 0}\\'',
        ),
    ] = None
''')

# ---- 2. server-arg validation: arg_groups/hisparse_hook.py + overrides.py
p = SG / "arg_groups/hisparse_hook.py"
p.write_text(p.read_text() + '''

def validate_oasiskv(server_args: ServerArgs) -> None:
    """Validate --enable-oasiskv constraints (radix cache, backend, speculation shape)."""

    cfg = resolving_view(server_args)
    if not cfg.enable_oasiskv:
        return
    assert cfg.disable_radix_cache, (
        "OasisKV rewrites per-head page contents in place; it requires --disable-radix-cache."
    )
    if cfg.enable_hisparse:
        raise ValueError("--enable-oasiskv and --enable-hisparse are mutually exclusive.")
    if getattr(cfg, "enable_unified_memory", False):
        raise ValueError("--enable-oasiskv is incompatible with --enable-unified-memory.")
    if cfg.enable_mixed_chunk:
        raise ValueError("--enable-oasiskv does not support --enable-mixed-chunk yet.")
    backends = {
        b
        for b in (cfg.attention_backend, cfg.prefill_attention_backend, cfg.decode_attention_backend)
        if b is not None
    }
    _qsa_prof = None
    try:
        from sglang.srt.arg_groups.model_override_base import model_config_of
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        _mc = model_config_of(server_args)
        if _mc is not None:
            _qsa_prof = parse_qsa_profile(_mc.hf_config)
    except (ImportError, AttributeError):
        _qsa_prof = None

    if _qsa_prof is not None:
        if getattr(cfg, "disaggregation_mode", "null") != "null":
            raise ValueError(
                "--enable-oasiskv with QSA does not support prefill/decode disaggregation."
            )
        if getattr(cfg, "enable_hierarchical_cache", False):
            raise ValueError(
                "--enable-oasiskv with QSA does not support --enable-hierarchical-cache."
            )
        if getattr(cfg, "enable_two_batch_overlap", False) or getattr(cfg, "enable_single_batch_overlap", False):
            raise ValueError(
                "--enable-oasiskv with QSA does not support two-batch/single-batch overlap "
                "(--enable-two-batch-overlap / --enable-single-batch-overlap)."
            )
        if (
            int(getattr(cfg, "attn_dcp_size", 1) or 1) > 1
            or int(getattr(cfg, "prefill_cp_size", 1) or 1) > 1
            or int(getattr(cfg, "cp_size", 1) or 1) > 1
        ):
            raise ValueError(
                "--enable-oasiskv with QSA does not support context parallelism (DCP/CP)."
            )
        from sglang.srt.mem_cache.oasiskv_qsa import parse_qsa_oasiskv_config

        _qsa_cfg = parse_qsa_oasiskv_config(
            cfg.oasiskv_config,
            compress_ratio=_qsa_prof.compress_ratio,
            indexer_budget=_qsa_prof.budget,
        )
        # tp_size > 1 is supported: OasisQSAPrefixCoordinator agrees on hit lengths with
        # all_reduce(MIN) over the TP CPU group and rolls back partial restores.
        if _qsa_cfg.cache_mode != "off" and int(getattr(cfg, "pp_size", 1) or 1) > 1:
            raise ValueError(
                "--enable-oasiskv with QSA prefix caching (cache_mode="
                f"{_qsa_cfg.cache_mode!r}) does not support pipeline parallelism (--pp-size > 1)."
            )
        if _qsa_cfg.cache_mode != "off" and getattr(cfg, "enable_dp_attention", False):
            raise ValueError(
                "--enable-oasiskv with QSA prefix caching does not support --enable-dp-attention "
                "(DP ranks schedule different requests, so TP hit-length consensus would deadlock)."
            )
        _spec_alg = cfg.speculative_algorithm
        if _spec_alg is not None and str(_spec_alg).upper() != "NONE":
            _alg_up = str(_spec_alg).upper()
            if _alg_up not in ("NEXTN", "EAGLE"):
                raise ValueError(
                    f"--enable-oasiskv with QSA supports NEXTN/EAGLE MTP speculative decoding only, got {_spec_alg!r}."
                )
            # MTP + cache_mode != "off" is supported: OKQ2 checkpoints also carry the 1-layer
            # draft QSA pool, keyed on the bigram tail token the draft consumed.
    elif backends != {"oasiskv"}:
        raise ValueError(
            f"--enable-oasiskv requires --attention-backend oasiskv, got {sorted(backends)}."
        )
    algorithm = cfg.speculative_algorithm
    if algorithm is not None and algorithm.upper() != "NONE":
        if (cfg.speculative_eagle_topk or 1) != 1:
            raise ValueError("OasisKV speculative commit supports linear speculation only (--speculative-eagle-topk 1).")
        if getattr(cfg, "speculative_draft_attention_backend", None) == "oasiskv":
            raise ValueError(
                "--enable-oasiskv draft worker uses dense MHA attention (e.g. flashinfer or triton), "
                "not --speculative-draft-attention-backend oasiskv."
            )
        if cfg.max_running_requests is None and getattr(cfg, "max_mamba_cache_size", None) is None:
            raise ValueError(
                "--enable-oasiskv with speculative decoding requires --max-running-requests "
                "(to bound draft KV pool and target verify scratch VRAM)."
            )
    from sglang.srt.mem_cache.oasiskv_draft_ring import parse_draft_ring_config

    ring_enabled, ring_window, ring_sink = parse_draft_ring_config(cfg.oasiskv_config)
    if ring_enabled:
        if getattr(cfg, "enable_dp_attention", False):
            raise ValueError(
                "--enable-oasiskv with draft_ring_window > 0 does not support --enable-dp-attention "
                "(intermediate draft-prefill chunk skipping can deadlock DP collectives)."
            )
        if int(getattr(cfg, "pp_size", 1) or 1) > 1:
            raise ValueError(
                "--enable-oasiskv with draft_ring_window > 0 does not support pipeline parallelism (--pp-size > 1)."
            )
        page = max(int(getattr(cfg, "page_size", 1) or 1), 1)
        if ring_window % page != 0 or ring_sink % page != 0:
            raise ValueError(
                f"OasisKV draft_ring_window ({ring_window}) and draft_ring_sink ({ring_sink}) "
                f"must be multiples of --page-size ({page})."
            )
''')
edit("arg_groups/overrides.py",
'''    from sglang.srt.arg_groups.hisparse_hook import validate_hisparse

    validate_hisparse(view)
    return {}
''',
'''    from sglang.srt.arg_groups.hisparse_hook import validate_hisparse

    validate_hisparse(view)
    return {}


@register_post_process
def _oasiskv_validation(view: Any) -> dict:
    """Read-only validation pass: --enable-oasiskv constraints."""
    from sglang.srt.arg_groups.hisparse_hook import validate_oasiskv

    validate_oasiskv(view)
    return {}
''')

# ---- 3. attention_registry.py + CLI choices.py
edit("arg_groups/choices.py",
'''    "flex_attention",
''',
'''    "flex_attention",
    "oasiskv",
''')
edit("layers/attention/attention_registry.py",
'''@register_attention_backend("flex_attention")
''',
'''@register_attention_backend("oasiskv")
def create_oasiskv_backend(runner):
    from sglang.srt.layers.attention.oasiskv_backend import OasisKVAttnBackend

    return OasisKVAttnBackend(runner)


@register_attention_backend("flex_attention")
''')
edit("layers/attention/attention_registry.py",
'''                prefill_be = runner.prefill_attention_backend_str
                decode_be = runner.decode_attention_backend_str
                assert prefill_be in allowed and decode_be in allowed, (
''',
'''                prefill_be = runner.prefill_attention_backend_str
                decode_be = runner.decode_attention_backend_str
                if prefill_be == "oasiskv" or decode_be == "oasiskv":
                    allowed = set(allowed) | {"oasiskv"}
                assert prefill_be in allowed and decode_be in allowed, (
''')

edit("layers/attention/attention_registry.py",
'''            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                    QwenSparseAttnBackend,
                )

                logger.info("Using QSA for sparse full-attention layers.")
                full_attn_backend = QwenSparseAttnBackend(runner)
''',
'''            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.runtime_context import get_memory

                if get_memory().enable_oasiskv:
                    from sglang.srt.mem_cache.oasiskv_qsa import (
                        OasisQSAAttnBackend,
                    )

                    logger.info(
                        "Using BasinKV OasisQSAAttnBackend for sparse full-attention layers."
                    )
                    full_attn_backend = OasisQSAAttnBackend(runner)
                else:
                    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                        QwenSparseAttnBackend,
                    )

                    logger.info("Using QSA for sparse full-attention layers.")
                    full_attn_backend = QwenSparseAttnBackend(runner)
''')

edit("model_executor/pool_configurator.py",
'''        cell_size += self._compute_qsa_cell_size(
            hf_config=model_config.hf_config,
            num_layers=num_layers,
            kv_shard_size=kvc.kv_shard_size,
        )
        return cell_size
''',
'''        _qsa_cell = self._compute_qsa_cell_size(
            hf_config=model_config.hf_config,
            num_layers=num_layers,
            kv_shard_size=kvc.kv_shard_size,
        )
        if _qsa_cell > 0 and get_memory().enable_oasiskv:
            # OasisKV QSA offloads full K/V to pinned host pages (both target & MTP draft);
            # only the compressed QSA indexer keys scale per token in GPU HBM (fixed CLOCK slabs
            # are charged separately in KVCacheConfigurator._oasiskv_qsa_gpu_fixed_bytes).
            return _qsa_cell
        cell_size += _qsa_cell
        return cell_size
''')

# ---- 4. kv_cache_configurator.py: pool + allocator (plain MHA + Hybrid Linear GDN + QSA + MTP draft sizing/addressability/ring)
edit("mem_cache/kv_cache_configurator.py",
'''            elif isinstance(token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator):
                # HiSparse's target allocator hands out logical IDs from its
                # host-expanded address space. Draft KV is direct-indexed by
                # those shared IDs, so its GPU pool must span the same space.
                draft_virtual_id_space = token_to_kv_pool_allocator.size_full
                page = max(int(self.pool_page_size or 1), 1)
                draft_virtual_id_space = (
                    (draft_virtual_id_space + page - 1) // page * page
                )
                sizes = msgspec.structs.replace(
                    sizes, max_total_num_tokens=draft_virtual_id_space
                )
''',
'''            elif isinstance(
                token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator
            ) or getattr(token_to_kv_pool_allocator, "is_oasiskv", False):
                # HiSparse / OasisKV target allocators hand out logical IDs from
                # their host-expanded address space (size_full). For OasisKV, if
                # draft_ring_window > 0, use a static O(R * W_draft) sink+local
                # ring pool instead of spanning size_full (leaving
                # draft_virtual_id_space = None to bypass the size_full assert).
                _is_oasis = getattr(token_to_kv_pool_allocator, "is_oasiskv", False)
                _ring_enabled = False
                if _is_oasis:
                    from sglang.srt.mem_cache.oasiskv_draft_ring import (
                        build_draft_ring_table,
                        parse_draft_ring_config,
                    )

                    _ring_enabled, _ring_window, _ring_sink = parse_draft_ring_config(
                        get_memory().oasiskv_config
                    )
                if _is_oasis and _ring_enabled:
                    if self.layer_info.num_effective_layers != 1:
                        raise ValueError(
                            "OasisKV draft KV ring requires a 1-layer draft model "
                            f"(got num_effective_layers={self.layer_info.num_effective_layers})."
                        )
                    if getattr(token_to_kv_pool_allocator, "is_translating", False):
                        raise ValueError(
                            "OasisKV draft KV ring requires a non-translating allocator on the draft runner."
                        )
                    page = max(int(self.pool_page_size or 1), 1)
                    max_draft = max(1, int(get_spec().speculative_num_draft_tokens or 1))
                    num_rows, max_ctx = req_to_token_pool.req_to_token.shape
                    ring_table, ring_layout = build_draft_ring_table(
                        num_rows=num_rows,
                        max_ctx=max_ctx,
                        page_size=page,
                        sink_tokens=_ring_sink,
                        window_tokens=_ring_window,
                        max_draft_tokens=max_draft,
                        device=self.device,
                    )
                    _oasiskv_pending_draft_ring = (ring_table, ring_layout)
                    sizes = msgspec.structs.replace(
                        sizes, max_total_num_tokens=ring_layout.draft_ring_tokens
                    )
                else:
                    draft_virtual_id_space = token_to_kv_pool_allocator.size_full
                    page = max(int(self.pool_page_size or 1), 1)
                    draft_virtual_id_space = (
                        (draft_virtual_id_space + page - 1) // page * page
                    )
                    if _is_oasis:
                        reserved_tokens = getattr(
                            token_to_kv_pool_allocator, "_oasiskv_reserved_draft_tokens", None
                        )
                        if reserved_tokens is not None and draft_virtual_id_space > reserved_tokens:
                            logger.warning(
                                "OasisKV draft_virtual_id_space (%d) exceeds upfront reserved draft tokens (%d).",
                                draft_virtual_id_space,
                                reserved_tokens,
                            )
                    sizes = msgspec.structs.replace(
                        sizes, max_total_num_tokens=draft_virtual_id_space
                    )
''')
edit("mem_cache/kv_cache_configurator.py",
'''        state = runner_state(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            table_owns_state=draft_owns_state,
        )
''',
'''        # Both anchors live in KVCacheConfigurator._init_pools; fail loudly if upstream splits it.
        _oasis_ring = locals().get("_oasiskv_pending_draft_ring")
        if locals().get("_ring_enabled") and _oasis_ring is None:
            raise RuntimeError(
                "OasisKV draft ring was enabled in _init_pools but _oasiskv_pending_draft_ring was missing"
            )
        if _oasis_ring is not None:
            from sglang.srt.mem_cache.oasiskv_draft_ring import (
                DraftRingReqToTokenPool,
            )

            req_to_token_pool = DraftRingReqToTokenPool(
                req_to_token_pool, _oasis_ring[0], _oasis_ring[1]
            )
        state = runner_state(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            table_owns_state=draft_owns_state,
        )
''')
edit("mem_cache/kv_cache_configurator.py",
'''        token_to_kv_pool = pool_class(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=state_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **extra_args,
        )
''',
'''        if get_memory().enable_oasiskv and (not self.is_draft_worker or qsa_profile is not None):
            if self.use_mla_backend or self.kv_shard_rank is not None:
                raise ValueError(
                    "--enable-oasiskv hybrid linear support does not support MLA or KV-sharding."
                )
            if qsa_profile is not None:
                from sglang.srt.mem_cache.oasiskv_qsa import (
                    build_oasiskv_qsa_full_pool,
                )

                _qsa_full_pool = build_oasiskv_qsa_full_pool(
                    max_total_num_tokens=max_total_num_tokens,
                    page_size=self.pool_page_size,
                    kv_dtype=self.kv_cache_dtype,
                    num_kv_heads=self.model_config.get_num_kv_heads(
                        get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                    ),
                    head_dim=self.model_config.head_dim,
                    full_attention_layer_ids=full_attention_layer_ids,
                    num_rows=req_to_token_pool.req_to_token.shape[0],
                    max_context_len=req_to_token_pool.req_to_token.shape[1],
                    device=self.device,
                    config_json=get_memory().oasiskv_config,
                    compress_ratio=qsa_profile.compress_ratio,
                    indexer_budget=qsa_profile.budget,
                    enable_memory_saver=get_exec().features.enable_memory_saver,
                )
                full_pool_class = lambda **_kw: _qsa_full_pool
            elif not self.is_draft_worker:
                from sglang.srt.mem_cache.oasiskv_draft_ring import (
                    strip_draft_ring_config,
                )
                from sglang.srt.mem_cache.oasiskv_memory_pool import build_oasiskv_pool

                extra_args["full_kv_pool"] = build_oasiskv_pool(
                    max_total_num_tokens=max_total_num_tokens,
                    page_size=self.pool_page_size,
                    kv_dtype=self.kv_cache_dtype,
                    num_q_heads=self.model_config.get_num_attention_heads(
                        get_parallel().attn_tp_size
                    ),
                    num_kv_heads=self.model_config.get_num_kv_heads(
                        get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                    ),
                    head_dim=self.model_config.head_dim,
                    num_layers=len(full_attention_layer_ids),
                    start_layer=0,
                    max_context_len=req_to_token_pool.req_to_token.shape[1],
                    num_rows=req_to_token_pool.req_to_token.shape[0],
                    device=self.device,
                    config_json=strip_draft_ring_config(get_memory().oasiskv_config),
                )
        token_to_kv_pool = pool_class(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=state_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=(
                self.post_capture_kv_active
                and quant_method is None
                and not (
                    get_memory().enable_oasiskv
                    and qsa_profile is not None
                )
            ),
            **extra_args,
        )
''')
edit("mem_cache/kv_cache_configurator.py",
'''    def _dflash_draft_kv_ring_bytes(self) -> int:
''',
'''    def _oasiskv_qsa_gpu_fixed_bytes(self) -> int:
        if self.is_draft_worker or not get_memory().enable_oasiskv:
            return 0
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        qsa_profile = parse_qsa_profile(self.model_config.hf_config)
        if qsa_profile is None:
            return 0
        from sglang.srt.mem_cache.oasiskv_qsa import (
            estimate_qsa_gpu_fixed_bytes,
            parse_qsa_oasiskv_config,
        )

        qsa_cfg = parse_qsa_oasiskv_config(
            get_memory().oasiskv_config,
            compress_ratio=qsa_profile.compress_ratio,
            indexer_budget=qsa_profile.budget,
        )
        sched_reqs = get_schedule().max_running_requests
        if sched_reqs is not None:
            max_num_reqs = max(1, int(sched_reqs) // self.attn_dp_size)
        elif (
            self.mambaish_config is not None
            and get_schedule().max_mamba_cache_size is not None
        ):
            max_num_reqs = max(
                1,
                int(get_schedule().max_mamba_cache_size)
                // max(1, self._calculate_mamba_ratio()),
            )
        else:
            max_num_reqs = 64
        num_rows = (
            self._req_pool_rows(max_num_reqs) + self._req_pool_pre_alloc_size() + 1
        )
        _row_w_fn = globals().get("get_req_to_token_row_width")
        if _row_w_fn is not None:
            max_ctx = int(_row_w_fn(self.model_config.context_len))
        else:
            max_ctx = int(self.model_config.context_len) + int(
                globals()["get_req_to_token_headroom"]()
            )
        if self.mambaish_config is not None:
            num_qsa_layers = len(
                [
                    i
                    for i in self.mambaish_config.full_attention_layer_ids
                    if self.layer_info.start_layer <= i < self.layer_info.end_layer
                ]
            )
        else:
            num_qsa_layers = self.layer_info.num_effective_layers
        fixed_bytes = estimate_qsa_gpu_fixed_bytes(
            num_rows=num_rows,
            max_context_len=max_ctx,
            num_qsa_layers=num_qsa_layers,
            num_kv_heads=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            kv_dtype=self.kv_cache_dtype,
            qsa_cfg=qsa_cfg,
        )
        if not self.spec_algorithm.is_none():
            _draft_qsa_layers = int(
                getattr(self.spec_aux_config, "eagle_draft_num_layers", None)
                or getattr(self.spec_aux_config, "draft_kv_num_layers", None)
                or 1
            )
            fixed_bytes += estimate_qsa_gpu_fixed_bytes(
                num_rows=num_rows,
                max_context_len=max_ctx,
                num_qsa_layers=_draft_qsa_layers,
                num_kv_heads=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                head_dim=self.model_config.head_dim,
                kv_dtype=self.kv_cache_dtype,
                qsa_cfg=qsa_cfg,
            )
        logger.info(
            "OasisKV QSA fixed GPU reservation: rows=%d W=%d tok layers=%d -> %.2f GiB",
            num_rows,
            qsa_cfg.resident_tokens,
            num_qsa_layers,
            fixed_bytes / (1 << 30),
        )
        return fixed_bytes

    def _oasiskv_draft_kv_bytes(self) -> int:
        if (
            self.is_draft_worker
            or not get_memory().enable_oasiskv
            or self.spec_algorithm.is_none()
        ):
            return 0
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        if parse_qsa_profile(self.model_config.hf_config) is not None:
            return 0
        from sglang.srt.mem_cache.oasiskv_memory_pool import (
            oasiskv_spec_reserved_bytes,
        )

        sched_reqs = get_schedule().max_running_requests
        if sched_reqs is not None:
            max_num_reqs = max(1, int(sched_reqs) // self.attn_dp_size)
        elif (
            self.mambaish_config is not None
            and get_schedule().max_mamba_cache_size is not None
        ):
            max_num_reqs = max(
                1,
                int(get_schedule().max_mamba_cache_size)
                // max(1, self._calculate_mamba_ratio()),
            )
        else:
            raise ValueError(
                "--enable-oasiskv with speculative decoding requires --max-running-requests "
                "(to bound draft KV pool and target verify scratch VRAM)."
            )
        aux = self.spec_aux_config
        draft_cfg = aux.draft_model_config or self.model_config
        draft_layers = int(aux.draft_kv_num_layers or 1)
        req_rows = (
            self._req_pool_rows(max_num_reqs) + self._req_pool_pre_alloc_size() + 1
        )
        _row_w_fn = globals().get("get_req_to_token_row_width")
        if _row_w_fn is not None:
            extra_ctx = max(
                0,
                int(_row_w_fn(self.model_config.context_len))
                - int(self.model_config.context_len),
            )
        else:
            extra_ctx = int(globals()["get_req_to_token_headroom"]())
        if self.is_hybrid_swa:
            target_layers = len(self.layer_info.full_attention_layer_ids)
        elif self.mambaish_config is not None:
            target_layers = len(
                [
                    i
                    for i in self.mambaish_config.full_attention_layer_ids
                    if self.layer_info.start_layer <= i < self.layer_info.end_layer
                ]
            )
        else:
            target_layers = self.layer_info.num_effective_layers
        max_draft = int(get_spec().speculative_num_draft_tokens or 1)
        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
        from sglang.srt.mem_cache.oasiskv_draft_ring import (
            oasiskv_draft_ring_reserved_bytes,
            parse_draft_ring_config,
        )

        kv_cache_dtype_str = get_model().kv_cache_dtype
        draft_kv_str = get_spec().speculative_draft_kv_cache_dtype
        draft_backend = get_spec().speculative_draft_attention_backend or "flashinfer"
        resolves_auto = (
            draft_kv_str if draft_kv_str is not None else kv_cache_dtype_str
        ) == "auto"
        draft_quant_config = (
            _draft_quant_config(draft_cfg)
            if resolves_auto
            else getattr(draft_cfg, "quant_config", None)
        )
        _, draft_kv_dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=kv_cache_dtype_str,
            quant_config=draft_quant_config,
            model_dtype=draft_cfg.dtype,
            is_draft_worker=True,
            is_dflash=self.spec_algorithm.is_dflash_family(),
            speculative_draft_attention_backend=draft_backend,
            speculative_draft_kv_cache_dtype=draft_kv_str,
        )
        ring_enabled, ring_window, ring_sink = parse_draft_ring_config(
            get_memory().oasiskv_config
        )
        if ring_enabled:
            if draft_layers != 1:
                raise ValueError(
                    "OasisKV draft KV ring requires a 1-layer draft model "
                    f"(got draft_layers={draft_layers})."
                )
            (
                total_bytes,
                draft_logical_tokens,
                scratch_bytes,
                _ring_layout,
            ) = oasiskv_draft_ring_reserved_bytes(
                req_rows=req_rows,
                context_len=int(self.model_config.context_len),
                extra_context_len=int(extra_ctx),
                page_size=max(int(self.pool_page_size or 1), 1),
                sink_tokens=ring_sink,
                window_tokens=ring_window,
                draft_num_layers=draft_layers,
                draft_num_kv_heads=draft_cfg.get_num_kv_heads(
                    self.draft_attn_tp_size, get_parallel().attn_dcp_size
                ),
                draft_head_dim=draft_cfg.head_dim,
                target_num_layers=target_layers,
                target_num_q_heads=self.model_config.get_num_attention_heads(
                    get_parallel().attn_tp_size
                ),
                target_num_kv_heads=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                target_head_dim=self.model_config.head_dim,
                max_draft_tokens=max_draft,
                kv_dtype=self.kv_cache_dtype,
                draft_kv_dtype=draft_kv_dtype,
            )
            draft_mode_desc = f"ring(W={ring_window},S={ring_sink},dtype={draft_kv_dtype})"
        else:
            total_bytes, draft_logical_tokens, scratch_bytes = oasiskv_spec_reserved_bytes(
                req_rows=req_rows,
                context_len=int(self.model_config.context_len),
                extra_context_len=int(extra_ctx),
                page_size=max(int(self.pool_page_size or 1), 1),
                draft_num_layers=draft_layers,
                draft_num_kv_heads=draft_cfg.get_num_kv_heads(
                    self.draft_attn_tp_size, get_parallel().attn_dcp_size
                ),
                draft_head_dim=draft_cfg.head_dim,
                target_num_layers=target_layers,
                target_num_q_heads=self.model_config.get_num_attention_heads(
                    get_parallel().attn_tp_size
                ),
                target_num_kv_heads=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                target_head_dim=self.model_config.head_dim,
                max_draft_tokens=max_draft,
                kv_dtype=self.kv_cache_dtype,
                draft_kv_dtype=draft_kv_dtype,
            )
            draft_mode_desc = f"full(dtype={draft_kv_dtype})"
        import sglang.srt.mem_cache.oasiskv_memory_pool as _oasiskv_mp

        if not hasattr(_oasiskv_mp, "_RESERVED_DRAFT_TOKENS_BY_CFG"):
            _oasiskv_mp._RESERVED_DRAFT_TOKENS_BY_CFG = {}
        _oasiskv_mp._RESERVED_DRAFT_TOKENS_BY_CFG[id(self)] = draft_logical_tokens
        logger.info(
            "OasisKV spec reservation [%s]: draft=%d tokens x %d layer(s) (%.2f GB) + verify scratch (%.2f GB) = %.2f GB charged to KV budget.",
            draft_mode_desc,
            draft_logical_tokens,
            draft_layers,
            (total_bytes - scratch_bytes) / (1 << 30),
            scratch_bytes / (1 << 30),
            total_bytes / (1 << 30),
        )
        return total_bytes

    def _dflash_draft_kv_ring_bytes(self) -> int:
''')
edit("mem_cache/kv_cache_configurator.py",
'''        rest_memory -= self._dflash_draft_kv_ring_bytes() / (1 << 30)
''',
'''        rest_memory -= self._dflash_draft_kv_ring_bytes() / (1 << 30)
        rest_memory -= self._oasiskv_draft_kv_bytes() / (1 << 30)
        rest_memory -= self._oasiskv_qsa_gpu_fixed_bytes() / (1 << 30)
''')
edit("mem_cache/kv_cache_configurator.py",
'''    def _apply_token_constraints(self, token_capacity: int) -> int:
        """Apply external constraints to token capacity: user cap, PP sync.

        Page alignment is handled by the configurator, not here.
        If constraints change the value, the configurator re-runs and re-aligns.
        """
        user_limit = get_schedule().max_total_tokens
''',
'''    def _apply_token_constraints(self, token_capacity: int) -> int:
        """Apply external constraints to token capacity: user cap, PP sync.

        Page alignment is handled by the configurator, not here.
        If constraints change the value, the configurator re-runs and re-aligns.
        """
        if get_memory().enable_oasiskv and not self.is_draft_worker:
            from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

            _qsa_prof = parse_qsa_profile(self.model_config.hf_config)
            if _qsa_prof is not None:
                from oasiskv.qsa_sglang_cuda import compute_qsa_host_page_layout
                from sglang.srt.mem_cache.oasiskv_memory_pool import (
                    _host_os_reserve_bytes,
                    _read_host_mem_available_bytes,
                )
                from sglang.srt.mem_cache.oasiskv_qsa import parse_qsa_oasiskv_config

                _qsa_cfg = parse_qsa_oasiskv_config(
                    get_memory().oasiskv_config,
                    compress_ratio=_qsa_prof.compress_ratio,
                    indexer_budget=_qsa_prof.budget,
                )
                _page = max(int(self.pool_page_size or 64), 1)
                _n_layers = (
                    len(
                        [
                            i
                            for i in self.mambaish_config.full_attention_layer_ids
                            if self.layer_info.start_layer <= i < self.layer_info.end_layer
                        ]
                    )
                    if self.mambaish_config is not None
                    else self.layer_info.num_effective_layers
                )
                if not self.spec_algorithm.is_none():
                    _n_layers += int(
                        getattr(self.spec_aux_config, "eagle_draft_num_layers", None)
                        or getattr(self.spec_aux_config, "draft_kv_num_layers", None)
                        or 1
                    )
                _, _, _, _, _pbytes = compute_qsa_host_page_layout(
                    page_size=_page,
                    num_kv_heads=self.model_config.get_num_kv_heads(
                        get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                    ),
                    head_dim=self.model_config.head_dim,
                    kv_dtype=self.kv_cache_dtype,
                    pcie_quant=_qsa_cfg.pcie_quant,
                )
                _bytes_per_page = max(1, _n_layers * _pbytes)
                _host_cap_bytes = None
                if _qsa_cfg.host_ram_gb is not None:
                    _host_cap_bytes = int(_qsa_cfg.host_ram_gb * (1 << 30))
                else:
                    _avail = _read_host_mem_available_bytes()
                    if _avail is not None:
                        _res = _host_os_reserve_bytes()
                        _host_cap_bytes = max(
                            _bytes_per_page * 64,
                            min(int(0.65 * _avail), max(int(0.50 * _avail), _avail - max(_res, 16 << 30))),
                        )
                if _host_cap_bytes is not None:
                    _host_max_toks = (_host_cap_bytes // _bytes_per_page) * _page
                    token_capacity = min(token_capacity, _host_max_toks)
                if get_memory().disable_radix_cache and get_schedule().max_running_requests is not None:
                    _row_w_fn = globals().get("get_req_to_token_row_width")
                    if _row_w_fn is not None:
                        _req_span = int(_row_w_fn(self.model_config.context_len))
                    else:
                        _req_span = int(self.model_config.context_len) + int(
                            globals()["get_req_to_token_headroom"]()
                        )
                    _req_span = ((_req_span + _page - 1) // _page) * _page
                    _req_cap = (
                        max(1, int(get_schedule().max_running_requests) // self.attn_dp_size)
                        * _req_span
                    )
                    token_capacity = min(token_capacity, _req_cap)
        user_limit = get_schedule().max_total_tokens
''')
edit("mem_cache/kv_cache_configurator.py",
'''                follows_target_swa = self._draft_follows_target_swa()
                token_to_kv_pool = self._build_mha_kv_pool(
                    max_total_num_tokens=(
                        self.memory_pool_config.swa_max_total_num_tokens
                        if follows_target_swa
                        else sizes.max_total_num_tokens
                    ),
                    mha_pool_class=mha_pool_class,
                    quant_method=quant_method,
                )
''',
'''                follows_target_swa = self._draft_follows_target_swa()
                if get_memory().enable_oasiskv and not self.is_draft_worker:
                    from sglang.srt.mem_cache.oasiskv_draft_ring import (
                        strip_draft_ring_config,
                    )
                    from sglang.srt.mem_cache.oasiskv_memory_pool import (
                        build_oasiskv_pool,
                    )

                    token_to_kv_pool = build_oasiskv_pool(
                        max_total_num_tokens=sizes.max_total_num_tokens,
                        page_size=self.pool_page_size,
                        kv_dtype=self.kv_cache_dtype,
                        num_q_heads=self.model_config.get_num_attention_heads(
                            get_parallel().attn_tp_size
                        ),
                        num_kv_heads=self.model_config.get_num_kv_heads(
                            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                        ),
                        head_dim=self.model_config.head_dim,
                        num_layers=self.layer_info.num_effective_layers,
                        start_layer=self.layer_info.start_layer,
                        max_context_len=req_to_token_pool.req_to_token.shape[1],
                        num_rows=req_to_token_pool.req_to_token.shape[0],
                        device=self.device,
                        config_json=strip_draft_ring_config(get_memory().oasiskv_config),
                    )
                else:
                    token_to_kv_pool = self._build_mha_kv_pool(
                        max_total_num_tokens=(
                            self.memory_pool_config.swa_max_total_num_tokens
                            if follows_target_swa
                            else sizes.max_total_num_tokens
                        ),
                        mha_pool_class=mha_pool_class,
                        quant_method=quant_method,
                    )
''')
edit("mem_cache/kv_cache_configurator.py",
'''        if get_memory().enable_unified_memory:
            capacity = allocator.size_full
''',
'''        if get_memory().enable_unified_memory or getattr(allocator, "is_oasiskv", False):
            capacity = allocator.size_full
''')
edit("mem_cache/kv_cache_configurator.py",
'''            if self.is_hybrid_swa:
                token_to_kv_pool = self._build_hybrid_swa_kv_pool(
                    full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                    swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                    mha_pool_class=mha_pool_class,
                )
''',
'''            if self.is_hybrid_swa:
                token_to_kv_pool = self._build_hybrid_swa_kv_pool(
                    full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                    swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                    mha_pool_class=mha_pool_class,
                    req_to_token_pool=req_to_token_pool,
                )
''')
edit("mem_cache/kv_cache_configurator.py",
'''    def _build_hybrid_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
        mha_pool_class: type,
    ) -> KVCache:
''',
'''    def _build_hybrid_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
        mha_pool_class: type,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
    ) -> KVCache:
''')
edit("mem_cache/kv_cache_configurator.py",
'''        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
''',
'''        full_kv_pool_class = None
        if get_memory().enable_oasiskv and not self.is_draft_worker:
            assert req_to_token_pool is not None, (
                "--enable-oasiskv hybrid SWA pool build requires req_to_token_pool"
            )
            from sglang.srt.mem_cache.oasiskv_draft_ring import (
                strip_draft_ring_config,
            )
            from sglang.srt.mem_cache.oasiskv_memory_pool import build_oasiskv_pool

            _hf_text = getattr(self.model_config, "hf_text_config", None)
            num_kv_shared = int(getattr(_hf_text, "num_kv_shared_layers", 0) or 0)
            _shared_full_entries = []
            if num_kv_shared > 0:
                _layer_types = list(getattr(_hf_text, "layer_types", None) or ())
                _n_hidden = int(getattr(_hf_text, "num_hidden_layers", len(_layer_types)) or len(_layer_types))
                _first_shared = _n_hidden - num_kv_shared
                _prev_types = _layer_types[:_first_shared]
                _start_l = int(self.layer_info.start_layer)
                _end_l = int(self.layer_info.end_layer)
                for _lid in range(max(_first_shared, _start_l), min(_n_hidden, _end_l)):
                    if _lid < len(_layer_types) and _layer_types[_lid] == "full_attention":
                        if "full_attention" not in _prev_types:
                            raise ValueError(
                                f"OasisKV shared full-attention layer {_lid} has no owner in layers 0..{_first_shared - 1}"
                            )
                        _owner_gid = len(_prev_types) - 1 - _prev_types[::-1].index("full_attention")
                        _shared_full_entries.append((int(_lid), int(_owner_gid)))
            _shared_full_set = {_lid for _lid, _ in _shared_full_entries}
            _owner_gids = [int(gid) for gid in full_attention_layer_ids if int(gid) not in _shared_full_set]
            _owner_to_dense = {gid: i for i, gid in enumerate(_owner_gids)}
            _graph_lids = list(_owner_gids)
            _layer_kv_source = list(range(len(_owner_gids)))
            for _lid, _owner_gid in _shared_full_entries:
                if _owner_gid not in _owner_to_dense:
                    raise ValueError(
                        f"OasisKV shared full-attention layer {_lid} references owner {_owner_gid} "
                        f"outside this stage's full_attention_layer_ids={list(full_attention_layer_ids)}"
                    )
                _graph_lids.append(_lid)
                _layer_kv_source.append(_owner_to_dense[_owner_gid])
            _has_shared_full = len(_shared_full_entries) > 0
            _oasis_full_tokens = full_max_total_num_tokens
            if _has_shared_full and len(_graph_lids) > len(full_attention_layer_ids) > 0:
                # Only scale when upstream passed owner-only full_attention_layer_ids (budgeted
                # for fewer layers than len(_graph_lids)); when upstream already includes shared
                # full layers, len(_graph_lids) == len(full_attention_layer_ids) and no scaling is needed.
                _oasis_full_tokens = (
                    (full_max_total_num_tokens * len(full_attention_layer_ids))
                    // len(_graph_lids)
                    // self.pool_page_size
                ) * self.pool_page_size
                _oasis_full_tokens = max(_oasis_full_tokens, self.pool_page_size)
            _rel_extent = int(
                getattr(_hf_text, "rel_extent", 0)
                or getattr(self.model_config.hf_config, "rel_extent", 0)
                or 0
            )
            oasis_full_pool = build_oasiskv_pool(
                max_total_num_tokens=_oasis_full_tokens,
                page_size=self.pool_page_size,
                kv_dtype=self.kv_cache_dtype,
                num_q_heads=self.model_config.get_num_attention_heads(
                    get_parallel().attn_tp_size
                ),
                num_kv_heads=self.model_config.get_num_kv_heads(
                    get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                ),
                head_dim=self.model_config.head_dim,
                num_layers=len(_graph_lids),
                start_layer=0,
                max_context_len=req_to_token_pool.req_to_token.shape[1],
                num_rows=req_to_token_pool.req_to_token.shape[0],
                device=self.device,
                config_json=strip_draft_ring_config(get_memory().oasiskv_config),
                rel_extent=_rel_extent,
                layer_kv_source=_layer_kv_source if _has_shared_full else None,
            )
            if _has_shared_full:
                oasis_full_pool.model_graph_layer_ids = tuple(_graph_lids)
            full_kv_pool_class = lambda **_kw: oasis_full_pool
            full_max_total_num_tokens = _oasis_full_tokens
        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            token_to_kv_pool_class=swa_pool_class,
            full_kv_pool_class=full_kv_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
''')
edit("mem_cache/kv_cache_configurator.py",
'''                elif self.is_hybrid_swa:
                    token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                        sizes.full_max_total_num_tokens,
                        sizes.swa_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                        req_to_token_pool=req_to_token_pool,
                    )
''',
'''                elif self.is_hybrid_swa:
                    if getattr(
                        getattr(token_to_kv_pool, "full_kv_pool", None),
                        "is_oasiskv",
                        False,
                    ):
                        from sglang.srt.mem_cache.oasiskv_memory_pool import (
                            OasisSWATokenToKVPoolAllocator,
                        )

                        token_to_kv_pool_allocator = OasisSWATokenToKVPoolAllocator(
                            token_to_kv_pool.full_kv_pool.logical_size,
                            sizes.swa_max_total_num_tokens,
                            page_size=get_schedule().page_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                            req_to_token_pool=req_to_token_pool,
                        )
                        import sglang.srt.mem_cache.oasiskv_memory_pool as _oasiskv_mp

                        token_to_kv_pool_allocator._oasiskv_reserved_draft_tokens = getattr(
                            _oasiskv_mp, "_RESERVED_DRAFT_TOKENS_BY_CFG", {}
                        ).pop(id(self), None)
                    else:
                        token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                            sizes.full_max_total_num_tokens,
                            sizes.swa_max_total_num_tokens,
                            page_size=get_schedule().page_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                            req_to_token_pool=req_to_token_pool,
                        )
''')
edit("mem_cache/kv_cache_configurator.py",
'''                else:
                    if get_memory().enable_hisparse:
                        from sglang.srt.mem_cache.sparsity import (
                            parse_hisparse_config,
                        )
''',
'''                else:
                    _oasis_inner = (
                        token_to_kv_pool.full_kv_pool
                        if isinstance(token_to_kv_pool, HybridLinearKVPool)
                        else token_to_kv_pool
                    )
                    if getattr(_oasis_inner, "is_oasiskv_qsa", False):
                        from sglang.srt.mem_cache.oasiskv_qsa import (
                            OasisQSAPagedAllocator,
                        )

                        token_to_kv_pool_allocator = OasisQSAPagedAllocator(
                            sizes.max_total_num_tokens,
                            page_size=get_schedule().page_size,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=token_to_kv_pool,
                            need_sort=need_sort,
                        )
                    elif getattr(_oasis_inner, "is_oasiskv", False):
                        from sglang.srt.mem_cache.oasiskv_memory_pool import (
                            OasisTokenToKVPoolAllocator,
                        )

                        token_to_kv_pool_allocator = OasisTokenToKVPoolAllocator(
                            _oasis_inner.logical_size,
                            kvcache=token_to_kv_pool,
                        )
                        import sglang.srt.mem_cache.oasiskv_memory_pool as _oasiskv_mp

                        token_to_kv_pool_allocator._oasiskv_reserved_draft_tokens = getattr(
                            _oasiskv_mp, "_RESERVED_DRAFT_TOKENS_BY_CFG", {}
                        ).pop(id(self), None)
                    elif get_memory().enable_hisparse:
                        from sglang.srt.mem_cache.sparsity import (
                            parse_hisparse_config,
                        )
''')

# ---- 4b. mem_cache/allocation.py: logical-only spec decode reservations for OasisKV (own branch, no HiSparse dependency)
edit("mem_cache/allocation.py",
'''                if out_cache_loc is None:
                    raise RuntimeError(
                        "HiSparse spec decode failed to allocate logical KV slots."
                    )
            else:
''',
'''                if out_cache_loc is None:
                    raise RuntimeError(
                        "HiSparse spec decode failed to allocate logical KV slots."
                    )
            elif getattr(allocator, "is_oasiskv", False):
                # OasisKV reserves logical target slots here (zero physical staging pages);
                # target verify writes into scratch and commits only accepted tokens into W pages.
                out_cache_loc = allocator.alloc_logical_only(
                    cur_kv_lens,
                    cur_kv_lens_cpu,
                    nxt_kv_lens,
                    nxt_kv_lens_cpu,
                    last_loc,
                    num_needed_tokens,
                )
                if out_cache_loc is None:
                    raise RuntimeError(
                        "OasisKV spec decode failed to allocate logical KV slots."
                    )
            else:
''')

# ---- 5. model_runner.py
edit("model_executor/model_runner.py",
'''    if not is_draft_worker:
        return None
    return draft_attention_backend or get_spec().speculative_draft_attention_backend
''',
'''    if not is_draft_worker:
        return None
    resolved = draft_attention_backend or get_spec().speculative_draft_attention_backend
    if resolved is None and get_memory().enable_oasiskv and get_exec().kernel.attention_backend == "oasiskv":
        # Non-QSA OasisKV draft workers use a standard dense MHA KV pool, never the OasisKV target backend.
        return "flashinfer"
    return resolved
''')
edit("model_executor/model_runner.py",
'''        # For hisparse (must be set before initialize() so CUDA graph capture can see it)
        self.hisparse_coordinator = None
''',
'''        # For hisparse (must be set before initialize() so CUDA graph capture can see it)
        self.hisparse_coordinator = None
        # OasisKV coordinator (target KV only; created before CUDA graph capture)
        self.oasiskv_coordinator = None
''')
edit("model_executor/model_runner.py",
'''        self.maybe_init_hisparse_coordinator()

        self.init_routed_experts_capturer()
''',
'''        self.maybe_init_hisparse_coordinator()
        self.maybe_init_oasiskv_coordinator()

        self.init_routed_experts_capturer()
''')
edit("model_executor/model_runner.py",
'''    def maybe_init_hisparse_coordinator(self):
''',
'''    def maybe_init_oasiskv_coordinator(self):
        if not get_memory().enable_oasiskv or self.is_draft_worker:
            return
        import json

        from sglang.srt.managers.oasiskv_coordinator import OasisKVCoordinator

        extra = json.loads(get_memory().oasiskv_config or "{}")
        max_draft = 0
        if not self.spec_algorithm.is_none():
            max_draft = extra.get(
                "max_draft_tokens", get_spec().speculative_num_draft_tokens
            )
        if getattr(
            getattr(self.token_to_kv_pool, "full_kv_pool", None),
            "is_oasiskv_qsa",
            False,
        ):
            from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
            from sglang.srt.mem_cache.oasiskv_qsa import (
                OasisQSAPrefixCoordinator,
                parse_qsa_oasiskv_config,
            )

            _qsa_prof = parse_qsa_profile(self.model_config.hf_config)
            _qsa_cfg = parse_qsa_oasiskv_config(
                get_memory().oasiskv_config,
                compress_ratio=_qsa_prof.compress_ratio if _qsa_prof is not None else 4,
                indexer_budget=_qsa_prof.budget if _qsa_prof is not None else 2048,
            )
            if _qsa_cfg.cache_mode != "off":
                _par = get_parallel()
                self.oasiskv_coordinator = OasisQSAPrefixCoordinator(
                    qsa_kv_pool=self.token_to_kv_pool,
                    allocator=self.token_to_kv_pool_allocator,
                    req_to_token=self.req_to_token_pool.req_to_token,
                    qsa_cfg=_qsa_cfg,
                    model_id=str(getattr(self.model_config, "model_path", "") or ""),
                    tp_rank=int(getattr(_par, "tp_rank", 0) or 0),
                    tp_size=int(getattr(_par, "tp_size", 1) or 1),
                    pp_rank=int(getattr(_par, "pp_rank", 0) or 0),
                    pp_size=int(getattr(_par, "pp_size", 1) or 1),
                    expect_draft=not self.spec_algorithm.is_none(),
                    tp_group=getattr(getattr(_par, "tp_group", None), "cpu_group", None),
                )
            return
        oasis_pool = (
            self.token_to_kv_pool.full_kv_pool
            if hasattr(self.token_to_kv_pool, "full_kv_pool")
            and getattr(self.token_to_kv_pool.full_kv_pool, "is_oasiskv", False)
            else self.token_to_kv_pool
        )
        _par = get_parallel()
        _rel_extent = int(
            getattr(oasis_pool, "rel_extent", 0)
            or getattr(getattr(self.model_config, "hf_text_config", None), "rel_extent", 0)
            or getattr(getattr(self.model_config, "hf_config", None), "rel_extent", 0)
            or 0
        )
        # Hybrid SWA prefix/session cache co-saves the SWA window ending at each cached length; prefer the
        # layer-level window (`window_left`, exact) and fall back to HF `sliding_window` (one token wider).
        _swa_size = getattr(self, "sliding_window_size", None)
        if not _swa_size or int(_swa_size) <= 0:
            _swa_size = (
                getattr(getattr(self.model_config, "hf_text_config", None), "sliding_window", None)
                or getattr(getattr(self.model_config, "hf_config", None), "sliding_window", None)
            )
        self.oasiskv_coordinator = OasisKVCoordinator(
            pool=oasis_pool,
            allocator=self.token_to_kv_pool_allocator,
            req_to_token=self.req_to_token_pool.req_to_token,
            max_bs=self.req_to_token_pool.req_to_token.shape[0],
            max_draft_tokens=max_draft,
            config_json=get_memory().oasiskv_config,
            prefix_cache_model_id=str(getattr(self.model_config, "model_path", "") or ""),
            tp_rank=int(getattr(_par, "tp_rank", 0) or 0),
            tp_size=int(getattr(_par, "tp_size", 1) or 1),
            pp_rank=int(getattr(_par, "pp_rank", 0) or 0),
            pp_size=int(getattr(_par, "pp_size", 1) or 1),
            rel_extent=_rel_extent,
            sliding_window_size=int(_swa_size) if _swa_size and int(_swa_size) > 0 else None,
        )

    def maybe_init_hisparse_coordinator(self):
''')
edit("model_executor/model_runner.py",
'''    @property
    def logical_max_total_num_tokens(self):
        """Request-token capacity in logical tokens, not per-rank DCP rows."""
''',
'''    @property
    def logical_max_total_num_tokens(self):
        """Request-token capacity in logical tokens, not per-rank DCP rows."""
        if getattr(self, "oasiskv_coordinator", None) is not None:
            return getattr(
                self.token_to_kv_pool_allocator,
                "size_full",
                self.token_to_kv_pool_allocator.size,
            )
''')
edit("model_executor/model_runner.py",
'''        if self.enable_hisparse:
            # HiSparse uses the host-backed full pool capacity.
''',
'''        if self.enable_hisparse or self.oasiskv_coordinator is not None:
            # HiSparse / OasisKV use the host-backed full logical pool capacity.
''')

# ---- 6. decode_cuda_graph_runner.py: host req ids + real_batch_size on the replay view (no device sync)
edit("model_executor/runner/decode_cuda_graph_runner.py",
'''        req_pool_indices=buffers.req_pool_indices[:bs],
        seq_lens=buffers.seq_lens[:bs],
''',
'''        req_pool_indices=buffers.req_pool_indices[:bs],
        req_pool_indices_cpu=getattr(forward_batch, "req_pool_indices_cpu", None),
        real_batch_size=raw_bs,
        seq_lens=buffers.seq_lens[:bs],
''')

# ---- 7. scheduler.py: coordinator handle + staging reclaim each loop
edit("managers/scheduler.py",
'''        self.init_hisparse_coordinator()
''',
'''        self.init_hisparse_coordinator()
        self.oasiskv_coordinator = getattr(
            self.tp_worker.model_runner, "oasiskv_coordinator", None
        )
        if self.oasiskv_coordinator is not None:
            self.oasiskv_coordinator.set_decode_producer_stream(self.forward_stream)
''')
edit("managers/scheduler.py",
'''        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
''',
'''        # OasisKV: return surplus staging pages of admitted requests (event polls only).
        if self.oasiskv_coordinator is not None:
            self.oasiskv_coordinator.move_ready_reqs()
            running_batch.batch_is_full = False
        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
''')

# ---- 8. batch_result_processor.py: admit prefilled requests
edit("managers/scheduler_components/batch_result_processor.py",
'''                        if get_memory().enable_hisparse:
                            kv_ops.append(
                                partial(
                                    self.hisparse_coordinator.admit_request_into_staging,
                                    req,
                                )
                            )
''',
'''                        if get_memory().enable_hisparse:
                            kv_ops.append(
                                partial(
                                    self.hisparse_coordinator.admit_request_into_staging,
                                    req,
                                )
                            )
                        if self.oasiskv_coordinator is not None:
                            kv_ops.append(
                                partial(
                                    self.oasiskv_coordinator.admit_request_into_staging,
                                    req,
                                )
                            )
''')

# ---- 9. request_retirer.py: finish/abort + retract cleanup
edit("managers/scheduler_components/request_retirer.py",
'''        # HiSparse clears its mapping of the row before the row is freed.
        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)
''',
'''        # HiSparse clears its mapping of the row before the row is freed.
        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)
        if req.kv.holds_kv and self.oasiskv_coordinator is not None:
            self.oasiskv_coordinator.release_request(req)
''')
edit("managers/scheduler_components/request_retirer.py",
'''        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)

        # PD decode backs the KV up''',
'''        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)
        if req.kv.holds_kv and self.oasiskv_coordinator is not None:
            self.oasiskv_coordinator.release_request(req)

        # PD decode backs the KV up''')

# ---- 10. eagle_worker_common.py: disable post-verify shortcut & commit only verified tokens
edit("speculative/eagle_worker_common.py",
'''    clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)
    # SGLang's post-verify graphs when they are on, for a batch they can replay;
    # they skip the c128 cleanup below, so not for a KV pool that needs it.
    post = (
        None
        if post_verify_graphs is None or clears_c128
''',
'''    clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)
    _oasis_coord = getattr(target_worker.model_runner, "oasiskv_coordinator", None)
    # Native QSA's OasisQSAPrefixCoordinator has no post-verify commit (QSA verify KV is
    # written straight to host pages), so it keeps SGLang's post-verify graphs.
    has_oasiskv = _oasis_coord is not None and not getattr(
        _oasis_coord, "is_oasiskv_qsa", False
    )
    # SGLang's post-verify graphs when they are on, for a batch they can replay;
    # they skip the c128 / OasisKV post-verify commit below, so disable them when active.
    post = (
        None
        if post_verify_graphs is None or clears_c128 or has_oasiskv
''')
edit("speculative/eagle_worker_common.py",
'''    if batch.hisparse_coordinator is not None:
        batch.hisparse_coordinator.commit_spec_accept_tokens(
            batch=batch,
            accept_indices=accept_index,
        )
''',
'''    if batch.hisparse_coordinator is not None:
        batch.hisparse_coordinator.commit_spec_accept_tokens(
            batch=batch,
            accept_indices=accept_index,
        )
    oasiskv = getattr(target_worker.model_runner, "oasiskv_coordinator", None)
    if getattr(oasiskv, "is_oasiskv_qsa", False):
        oasiskv = None  # QSA prefix coordinator: nothing to commit post-verify
    if oasiskv is not None and not batch.forward_mode.is_idle():
        # deliberate: one host read of accept_lens per verify step (linear spec only).
        rows_cpu = (
            batch.req_pool_indices_cpu.tolist()
            if getattr(batch, "req_pool_indices_cpu", None) is not None
            else batch.req_pool_indices.tolist()
        )
        oasiskv.commit_spec_accept_tokens(rows_cpu, accept_lens.tolist())
''')

# ---- 10b. OasisKV draft KV ring: Anchor B2 (spec_utils), Anchor C (eagle_worker_v2.draft),
#           Anchor D (eagle_worker_common + eagle_info), Anchor E (eagle_worker_v2._draft_extend_for_prefill)
edit("speculative/spec_utils.py",
'''    # Read through the resolving view: handle_speculative_decoding declares both
    # fields rather than assigning them, so the raw field holds the unvalidated input.
    cfg = resolving_view(model_runner.server_args)
    window_size = int(cfg.speculative_draft_window_size or 0)
''',
'''    _ring_pool = getattr(model_runner, "req_to_token_pool", None)
    if getattr(_ring_pool, "is_draft_ring", False):
        return int(_ring_pool.draft_window_size), int(_ring_pool.draft_sink_size)
    # Read through the resolving view: handle_speculative_decoding declares both
    # fields rather than assigning them, so the raw field holds the unvalidated input.
    cfg = resolving_view(model_runner.server_args)
    window_size = int(cfg.speculative_draft_window_size or 0)
''')

edit("speculative/eagle_worker_v2.py",
'''        forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            target_translator=self.target_worker.model_runner.runner_ids,
            num_draft_tokens=self.speculative_num_draft_tokens,
        )
''',
'''        _draft_ring = getattr(
            self.draft_runner.req_to_token_pool, "is_draft_ring", False
        )
        forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
            draft_input,
            (
                self.draft_runner.req_to_token_pool
                if _draft_ring
                else self.req_to_token_pool
            ),
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            # Intentionally disable target_translator under draft ring: prepare_for_draft
            # populates batch.out_cache_loc from draft_runner.req_to_token_pool (ring IDs),
            # so target_translator.plan would export ring IDs into verify_input.prepared_out_cache_loc.
            # With target_translator=None, eagle_prepare_for_verify cleanly rebuilds target
            # logical IDs from the target req_to_token_pool.
            target_translator=(
                None if _draft_ring else self.target_worker.model_runner.runner_ids
            ),
            num_draft_tokens=self.speculative_num_draft_tokens,
        )
''')

edit("speculative/eagle_worker_common.py",
'''    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=return_hidden_states_before_norm,
        extend_position_info=extend_position_info,
        iteration_ids=None if widen else iteration_ids,
    )
    # Forward sees post-write length (draft extend writes num_draft_tokens
    # slots); mutation stays on forward_batch to preserve SB.seq_lens.
''',
'''    _ring_pool = getattr(draft_model_runner, "req_to_token_pool", None)
    _is_draft_ring = getattr(_ring_pool, "is_draft_ring", False)
    if _is_draft_ring:
        assert num_front_tokens == 0, (
            f"OasisKV draft KV ring does not support widened draft-extend windows "
            f"(num_front_tokens={num_front_tokens})."
        )
        draft_extend_input.draft_ring_window_size = int(_ring_pool.draft_window_size)
        draft_extend_input.draft_ring_sink_size = int(_ring_pool.draft_sink_size)
        draft_extend_input.draft_ring_table = _ring_pool.req_to_token
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=return_hidden_states_before_norm,
        extend_position_info=extend_position_info,
        iteration_ids=None if (widen or _is_draft_ring) else iteration_ids,
    )
    if _is_draft_ring and not batch.forward_mode.is_idle():
        from sglang.srt.mem_cache.oasiskv_draft_ring import gather_draft_ring_locs

        # Re-gather ring write locs on forward_batch only (never mutate batch.out_cache_loc).
        forward_batch.out_cache_loc = gather_draft_ring_locs(
            _ring_pool.req_to_token,
            batch.req_pool_indices,
            batch.seq_lens,
            num_window_tokens,
        )
    # Forward sees post-write length (draft extend writes num_draft_tokens
    # slots); mutation stays on forward_batch to preserve SB.seq_lens.
''')

edit("speculative/eagle_info.py",
'''    # None for draft-extend's idle batch; attention backends fall back to
    # rebuilding plain metadata from seq_lens when this is None.
    kv_indptr: torch.Tensor = None

    def __post_init__(self):
''',
'''    # None for draft-extend's idle batch; attention backends fall back to
    # rebuilding plain metadata from seq_lens when this is None.
    kv_indptr: torch.Tensor = None

    # OasisKV static draft KV ring read clip (< 0 = disabled; >= 0 = active).
    draft_ring_window_size: int = -1
    draft_ring_sink_size: int = 0
    draft_ring_table: Optional[torch.Tensor] = None

    def __post_init__(self):
''')

edit("speculative/eagle_info.py",
'''        # Constant num_tokens_per_req qo layout (required for cuda-graph capture).
        qo_indptr = torch.arange(
            0,
            (bs + 1) * self.num_tokens_per_req,
            step=self.num_tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)
''',
'''        # Constant num_tokens_per_req qo layout (required for cuda-graph capture).
        qo_indptr = torch.arange(
            0,
            (bs + 1) * self.num_tokens_per_req,
            step=self.num_tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        if window is None and self.draft_ring_window_size >= 0:
            from sglang.srt.mem_cache.oasiskv_draft_ring import (
                build_draft_extend_ring_kv_indices,
            )

            ring_table = (
                self.draft_ring_table
                if self.draft_ring_table is not None
                else runner_ids.req_to_token
            )
            kv_indices, cum_kv_seq_len = build_draft_extend_ring_kv_indices(
                ring_table,
                req_pool_indices,
                paged_kernel_lens,
                sink_tokens=self.draft_ring_sink_size,
                window_tokens=self.draft_ring_window_size,
                num_tokens_per_req=self.num_tokens_per_req,
            )
            return kv_indices, cum_kv_seq_len, qo_indptr, None
        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)
''')

edit_any("speculative/eagle_worker_v2.py", [
    # SGLang v1.0.0
    (
'''        self.draft_runtime.note_draft_extend()
        # Construct input_ids
        if not batch.forward_mode.is_idle():
''',
'''        self.draft_runtime.note_draft_extend()
        if not batch.forward_mode.is_idle() and getattr(
            self.draft_runner.req_to_token_pool, "is_draft_ring", False
        ):
            return self._draft_extend_for_prefill_ring(
                batch,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                mm_input_embeds=mm_input_embeds,
            )
        # Construct input_ids
        if not batch.forward_mode.is_idle():
'''
    ),
    # SGLang qwen4 branch (PR #55182)
    (
'''        self.draft_runtime.note_draft_extend()
        if self.can_split_prefill_draft_extend and should_split_prefill_draft_extend(
''',
'''        self.draft_runtime.note_draft_extend()
        if not batch.forward_mode.is_idle() and getattr(
            self.draft_runner.req_to_token_pool, "is_draft_ring", False
        ):
            return self._draft_extend_for_prefill_ring(
                batch,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                mm_input_embeds=mm_input_embeds,
            )
        if self.can_split_prefill_draft_extend and should_split_prefill_draft_extend(
'''
    ),
])

edit("speculative/eagle_worker_v2.py",
'''    def _draft_extend_for_prefill(
''',
'''    def _draft_extend_for_prefill_ring(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor] = None,
    ) -> EagleDraftInput:
        """OasisKV static ring draft prefill: skip empty intermediate chunks, write only
        [0, S) U [max(S, P - W_win), P) with ring locs (<= S + W_win total writes), and
        run the final token via clipped DRAFT_EXTEND_V2 so live ring pages never wrap."""
        import copy

        from sglang.srt.mem_cache.oasiskv_draft_ring import (
            build_text_mrope_positions,
            select_prefill_ring_keep_indices,
        )

        def _req_has_mm(req) -> bool:
            mm = getattr(req, "multimodal_inputs", None)
            if mm is None:
                return False
            contains_mm = getattr(mm, "contains_mm_input", None)
            if callable(contains_mm):
                return bool(contains_mm())
            mm_items = getattr(mm, "mm_items", None)
            if mm_items is not None:
                return len(mm_items) > 0
            return True

        if mm_input_embeds is not None or any(_req_has_mm(r) for r in batch.reqs):
            raise ValueError(
                "OasisKV draft KV ring does not support multimodal inputs yet."
            )

        ring_pool = self.draft_runner.req_to_token_pool
        ring_table = ring_pool.req_to_token
        sink_tokens = int(ring_pool.draft_sink_size)
        window_tokens = int(ring_pool.draft_window_size)
        bs = len(batch.reqs)
        device = self.device

        prefix_lens = [int(p) for p in batch.prefix_lens]
        extend_lens = [int(e) for e in batch.extend_lens]
        end_lens = [p + e for p, e in zip(prefix_lens, extend_lens, strict=True)]
        total_prompt_lens = [
            max(
                end_i,
                len(
                    getattr(r, "fill_ids", None)
                    or getattr(r, "full_untruncated_fill_ids", None)
                    or r.origin_input_ids
                ),
            )
            for end_i, r in zip(end_lens, batch.reqs, strict=True)
        ]
        is_final = [
            (r is not batch.chunked_req) and (end_i >= tot_i)
            for r, end_i, tot_i in zip(batch.reqs, end_lens, total_prompt_lens, strict=True)
        ]
        keep_per_req = [
            select_prefill_ring_keep_indices(p_i, e_i, tot_i, sink_tokens, window_tokens)
            for p_i, e_i, tot_i in zip(
                prefix_lens, extend_lens, total_prompt_lens, strict=True
            )
        ]
        any_final = any(is_final)
        total_keep = sum(len(k) for k in keep_per_req)

        def _stub_ring_draft_input() -> EagleDraftInput:
            hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                self.draft_runner
            )
            use_rej = get_spec().speculative_use_rejection_sampling
            return EagleDraftInput(
                topk_p=torch.zeros((bs, self.topk), dtype=torch.float32, device=device),
                topk_index=torch.zeros((bs, self.topk), dtype=torch.int64, device=device),
                draft_probs=(
                    torch.zeros(
                        (bs, self.draft_probs_vocab_size),
                        dtype=torch.float32,
                        device=device,
                    )
                    if use_rej
                    else None
                ),
                hidden_states=(
                    torch.zeros((bs, hidden_size), dtype=hidden_dtype, device=device)
                    if hidden_size is not None
                    else None
                ),
                bonus_tokens=next_token_ids,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
                cuda_graph_compatible=not self.seed_dsa_topk_from_draft_extend,
            )

        # Intermediate chunk(s) completely outside [0, S) U [max(S, P - W_win), P): skip!
        if not any_final and total_keep == 0:
            return _stub_ring_draft_input()

        # Rotate input_ids left by 1 per request, matching stock prefill.
        tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)
        new_input_ids = torch.empty_like(batch.input_ids)
        req_offsets = []
        pt = 0
        for i, e_i in enumerate(extend_lens):
            req_offsets.append(pt)
            ids_i = batch.input_ids[pt : pt + e_i]
            new_input_ids[pt : pt + e_i].copy_(
                torch.cat((ids_i[1:], tail_tokens[i].reshape(1)))
            )
            pt += e_i
        assert pt == batch.input_ids.numel()

        # Fast path: every request fits completely in [0, S + W_win) -> zero wrap, run stock.
        all_fit_in_ring = all(
            tot_i <= sink_tokens + window_tokens and len(k_i) == e_i
            for tot_i, k_i, e_i in zip(
                total_prompt_lens, keep_per_req, extend_lens, strict=True
            )
        )
        if all_fit_in_ring:
            flat_req = []
            flat_pos = []
            for i, (p_i, e_i) in enumerate(zip(prefix_lens, extend_lens, strict=True)):
                flat_req.extend([i] * e_i)
                flat_pos.extend(range(p_i, p_i + e_i))
            flat_req_t = torch.tensor(flat_req, dtype=torch.int64, device=device)
            flat_pos_t = torch.tensor(flat_pos, dtype=torch.int64, device=device)
            ring_batch = copy.copy(batch)
            ring_batch.input_ids = new_input_ids
            ring_batch.out_cache_loc = ring_table[
                batch.req_pool_indices[flat_req_t].to(torch.int64), flat_pos_t
            ].to(torch.int64)
            if getattr(batch, "multimodal_inputs", None) is not None:
                ring_batch.multimodal_inputs = [None] * bs
            return self._run_draft_extend_for_prefill(
                ring_batch,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                mm_input_embeds=None,
                iteration_ids=None,
            )

        # Sub-pass 1: write K/V for kept tokens (excluding each finishing req's last token,
        # which runs in Sub-pass 2 to produce exact clipped-window logits & hidden states).
        # Keep bs unchanged (every request present) by emitting a 1-token dummy write to
        # padding slot 0 for any request with 0 kept tokens in this sub-pass, so per-request
        # batch fields (orig_seq_lens, sampling_info, lora_ids, etc.) stay aligned with bs.
        per_req_kv_lens = []
        flat_tok_idx = []
        flat_req_idx = []
        flat_pos = []
        flat_is_real = []
        any_real_kv = False
        for i in range(bs):
            k_i = keep_per_req[i]
            if any_final and is_final[i]:
                # Final token (e_i - 1) is guaranteed to be k_i[-1] when W_win > 0.
                k_kv = k_i[:-1] if (k_i and k_i[-1] == extend_lens[i] - 1) else k_i
            else:
                k_kv = k_i
            base_tok = req_offsets[i]
            if k_kv:
                any_real_kv = True
                per_req_kv_lens.append(len(k_kv))
                p_i = prefix_lens[i]
                flat_tok_idx.extend(base_tok + j for j in k_kv)
                flat_req_idx.extend([i] * len(k_kv))
                flat_pos.extend(p_i + j for j in k_kv)
                flat_is_real.extend([True] * len(k_kv))
            else:
                # 1-token dummy redirected to padding slot 0 (never touches live ring pages).
                per_req_kv_lens.append(1)
                flat_tok_idx.append(base_tok)
                flat_req_idx.append(i)
                flat_pos.append(0)
                flat_is_real.append(False)

        use_mrope = bool(getattr(self.draft_runner.model_config, "model_is_mrope", False))
        if any_real_kv:
            flat_tok_t = torch.tensor(flat_tok_idx, dtype=torch.int64, device=device)
            flat_req_t = torch.tensor(flat_req_idx, dtype=torch.int64, device=device)
            flat_pos_t = torch.tensor(flat_pos, dtype=torch.int64, device=device)
            real_mask_t = torch.tensor(flat_is_real, dtype=torch.bool, device=device)
            total_kv = len(flat_tok_idx)

            kv_out_loc = ring_table[
                batch.req_pool_indices[flat_req_t].to(torch.int64), flat_pos_t
            ].to(torch.int64)
            kv_out_loc = torch.where(
                real_mask_t, kv_out_loc, torch.zeros_like(kv_out_loc)
            )

            kv_batch = copy.copy(batch)
            kv_batch.input_ids = new_input_ids[flat_tok_t]
            kv_batch.out_cache_loc = kv_out_loc
            if getattr(batch, "multimodal_inputs", None) is not None:
                kv_batch.multimodal_inputs = [None] * bs
            kv_batch.prefix_lens = [0] * bs
            kv_batch.extend_lens = per_req_kv_lens
            kv_batch.extend_num_tokens = total_kv
            kv_batch.seq_lens = torch.tensor(
                per_req_kv_lens, dtype=torch.int64, device=device
            )
            kv_batch.seq_lens_cpu = torch.tensor(per_req_kv_lens, dtype=torch.int64)
            kv_batch.seq_lens_sum = total_kv
            kv_batch.return_logprob = False
            kv_batch.extend_input_logprob_token_ids = None
            if batch.global_num_tokens is not None:
                kv_batch.global_num_tokens = [total_kv]
                kv_batch.global_num_tokens_for_logprob = [bs]
            if batch.draft_global_num_tokens is not None:
                kv_batch.draft_global_num_tokens = [total_kv]
                kv_batch.draft_global_num_tokens_for_logprob = [bs]
            kv_batch.spec_info = EagleDraftExtendInput(
                hidden_states=target_hidden_states[flat_tok_t],
                positions=flat_pos_t,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
            )
            kv_fwd = ForwardBatch.init_new(
                kv_batch,
                self.draft_runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
                iteration_ids=None,
            )
            kv_fwd.positions = flat_pos_t
            if use_mrope or getattr(kv_fwd, "mrope_positions", None) is not None:
                kv_fwd.mrope_positions = build_text_mrope_positions(flat_pos_t)
            kv_fwd.return_logprob = False
            with self._draft_canary_ctx(kv_fwd):
                self.draft_runner.forward(kv_fwd)

        if not any_final:
            return _stub_ring_draft_input()

        # Sub-pass 2: run 1 final token per req via DRAFT_EXTEND_V2 with ring clip
        # [0, S) U [max(S, P - W_win), P) (window_eff = W_win - 1 + 1 = W_win) so
        # finishing requests produce exact next_draft_input without wrapping the ring.
        last_rows = [req_offsets[i] + extend_lens[i] - 1 for i in range(bs)]
        last_pos = [end_lens[i] - 1 for i in range(bs)]
        last_rows_t = torch.tensor(last_rows, dtype=torch.int64, device=device)
        last_pos_t = torch.tensor(last_pos, dtype=torch.int64, device=device)
        last_out_loc = ring_table[
            batch.req_pool_indices.to(torch.int64), last_pos_t
        ].to(torch.int64)
        if not all(is_final):
            # Mixed bs > 1 batch: redirect non-final chunk rows to padding slot 0 so we
            # never clobber a live ring page for an intermediate chunk.
            final_mask = torch.tensor(is_final, dtype=torch.bool, device=device)
            last_out_loc = torch.where(
                final_mask, last_out_loc, torch.zeros_like(last_out_loc)
            )

        last_batch = copy.copy(batch)
        last_batch.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        last_batch.input_ids = tail_tokens
        last_batch.out_cache_loc = last_out_loc
        if getattr(batch, "multimodal_inputs", None) is not None:
            last_batch.multimodal_inputs = [None] * bs
        last_batch.prefix_lens = last_pos
        last_batch.extend_lens = [1] * bs
        last_batch.extend_num_tokens = bs
        last_batch.seq_lens = batch.seq_lens
        last_batch.seq_lens_cpu = batch.seq_lens_cpu
        last_batch.seq_lens_sum = batch.seq_lens_sum
        last_batch.return_logprob = False
        last_batch.extend_input_logprob_token_ids = None
        if batch.global_num_tokens is not None:
            last_batch.global_num_tokens = [bs]
            last_batch.global_num_tokens_for_logprob = [bs]
        if batch.draft_global_num_tokens is not None:
            last_batch.draft_global_num_tokens = [bs]
            last_batch.draft_global_num_tokens_for_logprob = [bs]
        last_batch.spec_info = EagleDraftExtendInput(
            hidden_states=target_hidden_states[last_rows_t],
            num_correct_drafts=torch.zeros((bs,), dtype=torch.int32, device=device),
            num_accept_tokens=torch.ones((bs,), dtype=torch.int32, device=device),
            num_accept_tokens_cpu=[1] * bs,
            positions=last_pos_t,
            select_index=torch.arange(bs, dtype=torch.int64, device=device),
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
            draft_ring_window_size=max(window_tokens - 1, 0),
            draft_ring_sink_size=sink_tokens,
            draft_ring_table=ring_table,
        )
        capture_hidden_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.LAST
        )
        last_fwd = ForwardBatch.init_new(
            last_batch,
            self.draft_runner,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=False,
            iteration_ids=None,
        )
        last_fwd.positions = last_pos_t
        if use_mrope or getattr(last_fwd, "mrope_positions", None) is not None:
            last_fwd.mrope_positions = build_text_mrope_positions(last_pos_t)
        last_fwd.seq_lens = batch.seq_lens
        last_fwd.seq_lens_cpu = batch.seq_lens_cpu
        last_fwd.return_logprob = False
        with self._draft_canary_ctx(last_fwd):
            logits_output = self.draft_runner.forward(last_fwd).logits_output
        maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill_ring")
        maybe_detect_inf(logits_output.next_token_logits, "draft_extend_for_prefill_ring")

        use_rejection_sampling = get_spec().speculative_use_rejection_sampling
        if use_rejection_sampling:
            probs, topk_p, topk_index = sample_draft_proposal(
                logits_output.next_token_logits,
                batch.sampling_info.temperatures,
                batch.sampling_info.top_ks if self.use_fused_draft_sample else None,
                sampling_seed=batch.sampling_info.sampling_seed,
                positions=batch.seq_lens,
                fused=self.use_fused_draft_sample,
            )
        else:
            probs = renorm_draft_probs(
                logits_output.next_token_logits, batch.sampling_info, False
            )
            topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
        return EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=probs if use_rejection_sampling else None,
            hidden_states=logits_output.hidden_states,
            bonus_tokens=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
            cuda_graph_compatible=not self.seed_dsa_topk_from_draft_extend,
        )

    def _draft_extend_for_prefill(
''')
# ---- 11. plumb the coordinator into the scheduler components
edit("managers/scheduler_components/request_retirer.py",
'''        hisparse_coordinator: Optional[HiSparseCoordinator],
        uocr_runtime: Optional[UocrSchedulerRuntime],
''',
'''        hisparse_coordinator: Optional[HiSparseCoordinator],
        uocr_runtime: Optional[UocrSchedulerRuntime],
        oasiskv_coordinator: Optional[object] = None,
''')
edit("managers/scheduler_components/request_retirer.py",
'''        self.hisparse_coordinator = hisparse_coordinator
''',
'''        self.hisparse_coordinator = hisparse_coordinator
        self.oasiskv_coordinator = oasiskv_coordinator
''')
edit("managers/scheduler_components/batch_result_processor.py",
'''    hisparse_coordinator: Optional[HiSparseCoordinator]
    req_to_token_pool: ReqToTokenPool
''',
'''    hisparse_coordinator: Optional[HiSparseCoordinator]
    oasiskv_coordinator: Optional[object] = None
    req_to_token_pool: ReqToTokenPool
''')
edit("managers/scheduler.py",
'''            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            uocr_runtime=self.uocr_runtime,
''',
'''            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            oasiskv_coordinator=self.oasiskv_coordinator,
            uocr_runtime=self.uocr_runtime,
''')
edit("managers/scheduler.py",
'''            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
''',
'''            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            oasiskv_coordinator=self.oasiskv_coordinator,
            req_to_token_pool=self.req_to_token_pool,
''')
edit("managers/scheduler.py",
'''        new_batch.hisparse_coordinator = self.hisparse_coordinator
''',
'''        new_batch.hisparse_coordinator = self.hisparse_coordinator
        new_batch.oasiskv_coordinator = self.oasiskv_coordinator
''')
edit_any("managers/scheduler.py", [
    # SGLang v1.0.0
    (
'''        new_batch.prepare_for_extend()

        if self.tp_worker.model_runner.prefill_aware_swa:
''',
'''        new_batch.prepare_for_extend()
        if (
            self.oasiskv_coordinator is not None
            and self.chunked_req is not None
            and self.chunked_req.extend_end is not None
            and self.chunked_req.extend_end >= len(self.chunked_req.full_untruncated_fill_ids)
        ):
            _cr = self.chunked_req
            move([_cr], self.prefill_launched_reqs)
            new_batch.chunked_req = None
            new_batch.contains_last_prefill_chunk = True

        if self.tp_worker.model_runner.prefill_aware_swa:
'''
    ),
    # SGLang qwen4 branch (PR #55182)
    (
'''        new_batch.prepare_for_extend()
        self.sampler_params_pool.write(new_batch.reqs)
        self.penalty_status_pool.alloc(new_batch.reqs)
        self.penalty_status_pool.reset_history(new_batch.reqs)

        if self.tp_worker.model_runner.prefill_aware_swa:
''',
'''        new_batch.prepare_for_extend()
        self.sampler_params_pool.write(new_batch.reqs)
        self.penalty_status_pool.alloc(new_batch.reqs)
        self.penalty_status_pool.reset_history(new_batch.reqs)
        if (
            self.oasiskv_coordinator is not None
            and self.chunked_req is not None
            and self.chunked_req.extend_end is not None
            and self.chunked_req.extend_end >= len(self.chunked_req.full_untruncated_fill_ids)
        ):
            _cr = self.chunked_req
            move([_cr], self.prefill_launched_reqs)
            new_batch.chunked_req = None
            new_batch.contains_last_prefill_chunk = True

        if self.tp_worker.model_runner.prefill_aware_swa:
'''
    ),
])
edit("managers/schedule_batch.py",
'''    # HiSparse (engine-level coordinator ref, same across batches)
    hisparse_coordinator: Optional[HiSparseCoordinator] = None
''',
'''    # HiSparse / OasisKV (engine-level coordinator refs, same across batches)
    hisparse_coordinator: Optional[HiSparseCoordinator] = None
    oasiskv_coordinator: Optional[object] = None
''')
edit("managers/schedule_batch.py",
'''        # Init tensors
        reqs = self.reqs
        input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
''',
'''        # Init tensors
        reqs = self.reqs
        _oasis_is_qsa = bool(getattr(self.oasiskv_coordinator, "is_oasiskv_qsa", False))
        if (
            self.oasiskv_coordinator is not None
            and getattr(self.oasiskv_coordinator, "cache_mode", "off") != "off"
            and (_oasis_is_qsa or getattr(self.token_to_kv_pool_allocator, "state", None) is None)
            and not getattr(self.token_to_kv_pool_allocator, "swa_req_ring", False)
        ):
            from sglang.srt.mem_cache.allocation import alloc_req_slots, kv_storage_of

            _oasis_storage = kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            )
            for _r in reqs:
                if (
                    _r.prefix_len == 0
                    and _r.extend_batch_idx == 0
                    and not _r.kv.holds_kv
                    and (
                        _r.multimodal_inputs is None
                        or (
                            callable(getattr(_r.multimodal_inputs, "contains_mm_input", None))
                            and not _r.multimodal_inputs.contains_mm_input()
                        )
                    )
                    and _r.input_embeds is None
                    and _r.positional_embed_overrides is None
                    and not getattr(_r, "lora_path", None)
                    and not getattr(_r, "lora_id", None)
                    and not getattr(_r, "cache_salt", None)
                ):
                    _full_fill = (
                        _r.full_untruncated_fill_ids
                        if len(_r.full_untruncated_fill_ids) > 0
                        else _r.get_fill_ids()
                    )
                    _extra_key = getattr(_r, "extra_key", None)
                    _max_pref = len(_full_fill) - 1
                    if getattr(_r, "return_logprob", False):
                        _lp_start = getattr(_r, "logprob_start_len", None)
                        if _lp_start is not None:
                            _max_pref = min(_max_pref, int(_lp_start))
                        else:
                            _max_pref = 0
                    if _max_pref <= 0:
                        _hit = None
                    elif _oasis_is_qsa:
                        _hit = self.oasiskv_coordinator.match_prefix(
                            _full_fill,
                            leave_last_token=True,
                            extra_key=_extra_key,
                            max_prefix_len=_max_pref,
                        )
                    else:
                        if _extra_key:
                            _hit = None
                        else:
                            _hit = self.oasiskv_coordinator.match_prefix(
                                _full_fill, leave_last_token=True
                            )
                            if _hit is not None and _hit[0] > _max_pref:
                                _hit = None
                    if _hit is not None and 0 < _hit[0] <= _max_pref:
                        _row = alloc_req_slots(
                            _oasis_storage,
                            getattr(self.token_to_kv_pool_allocator, "state", None),
                            [_r],
                            self.tree_cache,
                        )[0]
                        _matched = 0
                        try:
                            if _oasis_is_qsa:
                                _ps_qsa = max(1, int(getattr(self.token_to_kv_pool_allocator, "page_size", 1)))
                                _rem_after = max(1, len(_full_fill) - int(_hit[0]))
                                if _r.extend_end is not None and _r.extend_end > 0:
                                    _rem_after = min(_rem_after, max(1, int(_r.extend_end)))
                                _min_free_after = ((_rem_after + _ps_qsa - 1) // _ps_qsa + 1) * _ps_qsa
                                _matched, _ = self.oasiskv_coordinator.try_restore_prefix(
                                    _full_fill,
                                    _row,
                                    mamba_pool_idx=_r.kv.mamba_pool_idx,
                                    leave_last_token=True,
                                    extra_key=_extra_key,
                                    max_prefix_len=_max_pref,
                                    prematched=_hit,
                                    min_free_after_restore=_min_free_after,
                                )
                            else:
                                _matched, _ = self.oasiskv_coordinator.try_restore_prefix(
                                    _full_fill, _row, leave_last_token=True
                                )
                        finally:
                            if _matched <= 0 and _r.kv.holds_kv:
                                _oasis_storage.release_row(_r)
                        if _matched > 0:
                            _r.prefix_len = _matched
                            _r.kv.kv_allocated_len = _matched
                            if _oasis_is_qsa:
                                # Prevent SGLang's deferred Mamba clear from wiping restored state
                                _r.kv.mamba_needs_clear = False
                                _r.kv.mamba_cow_src_index = None
                            if _r.extend_end is not None and _r.extend_end <= _matched:
                                _chunk_cap = max(1, _r.extend_end)
                                _r.extend_end = min(len(_full_fill), _matched + _chunk_cap)
                                if _r.extend_end >= len(_full_fill) and getattr(self, "chunked_req", None) is _r:
                                    self.chunked_req = None
                                    self.contains_last_prefill_chunk = True
                                if hasattr(self, "chunked_req_next_prompt_token"):
                                    # EAGLE/NEXTN draft extend reads this as the last-position tail
                                    # token; it was computed from the pre-restore extend_end.
                                    self.chunked_req_next_prompt_token = (
                                        _compute_chunked_req_next_prompt_token(
                                            self.chunked_req,
                                            getattr(self.model_config, "token_id_vocab_size", None)
                                            or self.model_config.vocab_size,
                                        )
                                    )
        input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
''')

# ---- 14. invariant_checker.py: use conservation view for OasisKV so transient OS MemAvailable
#          fluctuations do not trigger false pool-leak errors while real slab leaks (>=1 slab) do.
_ic_path = SG / "managers/scheduler_components/invariant_checker.py"
if _ic_path.exists():
    _ic_src = _ic_path.read_text()
    _ic_anchor = "        full_available = ps.full_available_size\n"
    _ic_repl = (
        "        full_available = ps.full_available_size\n"
        '        if getattr(allocator, "is_oasiskv", False) or getattr(allocator, "is_oasiskv_qsa", False):\n'
        "            full_available = allocator.conserve_available_size()\n"
    )
    if _ic_anchor in _ic_src:
        assert _ic_src.count(_ic_anchor) == 1, "invariant_checker.py: unexpected duplicate anchor"
        _ic_path.write_text(_ic_src.replace(_ic_anchor, _ic_repl, 1))
    else:
        # Older SGLang layout (e.g. a3f0bff5): _check_idle_pools reads ps.full_available_size directly.
        _ic_old = "            available=ps.full_available_size,\n"
        _ic_new = (
            '            available=(self.token_to_kv_pool_allocator.conserve_available_size() '
            'if (getattr(self.token_to_kv_pool_allocator, "is_oasiskv", False) '
            'or getattr(self.token_to_kv_pool_allocator, "is_oasiskv_qsa", False)) '
            'else ps.full_available_size),\n'
        )
        if _ic_old in _ic_src:
            _ic_path.write_text(_ic_src.replace(_ic_old, _ic_new, 1))

# ---- 15. models/inkling_common/attn.py: accept attention_backend == "oasiskv" while keeping
#          ShortConv, QK-norm, log-scaling tau, and forwarding rel_logits via rel_bias=.
_inkling_attn_path = SG / "models/inkling_common/attn.py"
if _inkling_attn_path.exists():
    edit("models/inkling_common/attn.py",
'''        attention_backend = serving_attention_backend(forward_batch)
        assert attention_backend in ("fa4", "triton")
''',
'''        attention_backend = serving_attention_backend(forward_batch)
        assert attention_backend in ("fa4", "triton", "oasiskv")
''')
    edit("models/inkling_common/attn.py",
'''            if fa4:
                attn_output = self.attn(
                    q,
                    k,
                    v,
                    forward_batch,
                    save_kv_cache=not prologue_did_store,
                    score_mod=get_inkling_relative_attention_score_mod(self.rel_extent),
                    aux_tensors=[rel_logits],
                    **extra_attn_kwargs,
                )
            else:
''',
'''            if fa4:
                attn_output = self.attn(
                    q,
                    k,
                    v,
                    forward_batch,
                    save_kv_cache=not prologue_did_store,
                    score_mod=get_inkling_relative_attention_score_mod(self.rel_extent),
                    aux_tensors=[rel_logits],
                    **extra_attn_kwargs,
                )
            elif attention_backend == "oasiskv":
                attn_output = self.attn(
                    q,
                    k,
                    v,
                    forward_batch,
                    save_kv_cache=not prologue_did_store,
                    rel_bias=rel_logits,
                    **extra_attn_kwargs,
                )
            else:
''')

# ---- 16. arg_groups/model_hook.py: allow "oasiskv" in model-specific attention backend allowlists
#          (GptOssForCausalLM, Gemma4*, Llama4*, Exaone4*).
_model_hook_path = SG / "arg_groups/model_hook.py"
if _model_hook_path.exists():
    edit("arg_groups/model_hook.py",
'''            supported_backends = [
                "triton",
                "trtllm_mha",
                "fa3",
                "fa4",
                "ascend",
                "intel_amx",
                "intel_xpu",
                "aiter",
            ]
''',
'''            supported_backends = [
                "triton",
                "trtllm_mha",
                "fa3",
                "fa4",
                "ascend",
                "intel_amx",
                "intel_xpu",
                "aiter",
                "oasiskv",
            ]
''')
    edit("arg_groups/model_hook.py",
'''        accepted_backends = gemma4_attention_backends()
        assert (
            prefill_backend in accepted_backends and decode_backend in accepted_backends
        ), (
''',
'''        accepted_backends = (*gemma4_attention_backends(), "oasiskv")
        assert (
            prefill_backend in accepted_backends and decode_backend in accepted_backends
        ), (
''')
    edit("arg_groups/model_hook.py",
'''        assert attention_backend in {
            "fa3",
            "aiter",
            "triton",
            "ascend",
            "trtllm_mha",
            "intel_xpu",
        }, (
''',
'''        assert attention_backend in {
            "fa3",
            "aiter",
            "triton",
            "ascend",
            "trtllm_mha",
            "intel_xpu",
            "oasiskv",
        }, (
''')
    edit("arg_groups/model_hook.py",
'''            accepted_backends = ["fa3", "triton", "trtllm_mha"]
            attention_backend = resolved_view(server_args).attention_backend
''',
'''            accepted_backends = ["fa3", "triton", "trtllm_mha", "oasiskv"]
            attention_backend = resolved_view(server_args).attention_backend
''')

# ---- 17. Native QSA Phase-2: MTP NEXTN draft pool/backend wiring + QSA prefix cache hooks
edit("mem_cache/kv_cache_configurator.py",
'''        # Initialize token_to_kv_pool_allocator
        need_sort = get_disagg().disaggregation_mode in ("decode", "prefill")
        if token_to_kv_pool_allocator is None:
''',
'''        # Initialize token_to_kv_pool_allocator
        need_sort = get_disagg().disaggregation_mode in ("decode", "prefill")
        if (
            token_to_kv_pool_allocator is not None
            and getattr(token_to_kv_pool_allocator, "is_oasiskv_qsa", False)
            and getattr(
                getattr(token_to_kv_pool, "full_kv_pool", None),
                "is_oasiskv_qsa",
                False,
            )
        ):
            token_to_kv_pool_allocator.register_draft_pool(
                token_to_kv_pool.full_kv_pool
            )
            # MTP + OKQ2: hand the draft QSATokenToKVPool to the target's prefix coordinator
            # (or stash it for a coordinator created later) so checkpoints carry draft KV.
            _oasis_drafts = getattr(
                token_to_kv_pool_allocator, "_oasiskv_qsa_draft_kv_pools", None
            )
            if _oasis_drafts is None:
                _oasis_drafts = []
                token_to_kv_pool_allocator._oasiskv_qsa_draft_kv_pools = _oasis_drafts
            if token_to_kv_pool not in _oasis_drafts:
                _oasis_drafts.append(token_to_kv_pool)
            _oasis_coord = getattr(
                token_to_kv_pool_allocator, "_oasiskv_qsa_prefix_coordinator", None
            )
            if _oasis_coord is not None:
                _oasis_coord.register_draft_qsa_kv_pool(token_to_kv_pool)
        if token_to_kv_pool_allocator is None:
''')

edit("speculative/draft_utils.py",
'''        # The draft is full-attention only: give it a QSA backend of its own
        # instead of the hybrid wrapper whose linear side has no draft layers.
        backend = QwenSparseAttnBackend(self.draft_model_runner)
''',
'''        # The draft is full-attention only: give it a QSA backend of its own
        # instead of the hybrid wrapper whose linear side has no draft layers.
        if getattr(
            getattr(self.draft_model_runner.token_to_kv_pool, "full_kv_pool", None),
            "is_oasiskv_qsa",
            False,
        ):
            from sglang.srt.mem_cache.oasiskv_qsa import OasisQSAAttnBackend

            backend = OasisQSAAttnBackend(self.draft_model_runner)
        else:
            backend = QwenSparseAttnBackend(self.draft_model_runner)
''')

edit("layers/attention/qwen_sparse_attn_backend.py",
'''        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]
''',
'''        _qsa_backend_cls = QwenSparseAttnBackend
        if getattr(
            getattr(model_runner.token_to_kv_pool, "full_kv_pool", None),
            "is_oasiskv_qsa",
            False,
        ):
            from sglang.srt.mem_cache.oasiskv_qsa import OasisQSAAttnBackend

            _qsa_backend_cls = OasisQSAAttnBackend
        self.attn_backends = [
            _qsa_backend_cls(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]
''')

edit("managers/scheduler.py",
'''        if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
            if self.require_mlp_sync:
''',
'''        if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get() or (
            self.oasiskv_coordinator is not None
            and getattr(self.oasiskv_coordinator, "is_oasiskv_qsa", False)
            and getattr(self.oasiskv_coordinator, "cache_mode", "off") != "off"
        ):
            if self.require_mlp_sync:
''')

edit("managers/scheduler_components/batch_result_processor.py",
'''                    skip_stream_req = req

                    # Incrementally update input logprobs.
''',
'''                    skip_stream_req = req
                    if (
                        self.oasiskv_coordinator is not None
                        and getattr(self.oasiskv_coordinator, "is_oasiskv_qsa", False)
                        and getattr(self.oasiskv_coordinator, "cache_mode", "off") != "off"
                    ):
                        from sglang.srt.runtime_context import (
                            get_schedule as _get_sched,
                        )

                        kv_ops.append(
                            partial(
                                self.oasiskv_coordinator.on_prefill_chunk_done,
                                req,
                                chunk_size=int(_get_sched().chunked_prefill_size or 8192),
                            )
                        )

                    # Incrementally update input logprobs.
''')

print("wiring applied")
