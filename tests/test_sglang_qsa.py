"""Unit and CUDA-parity tests for Native QSA-Guided BasinKV in SGLang v1.0.0."""

from __future__ import annotations

import pytest
import torch

from oasiskv.integrations.sglang.oasiskv_qsa import (
    OasisQSAConfig,
    OasisQSAFullKVPool,
    estimate_qsa_gpu_fixed_bytes,
    parse_qsa_oasiskv_config,
)
from oasiskv.qsa_sglang_cuda import (
    compute_qsa_host_page_layout,
    get_qsa_sglang_cuda_lib,
    ref_dequantize_int8_vec,
    ref_quantize_int8_vec,
)


def _assert_clock_bijection(pool: OasisQSAFullKVPool, layer: int, row: int) -> None:
    p2s = pool.pool_to_slot[layer, row].cpu().tolist()
    s2p = pool.slot_to_pool[layer, row].cpu().tolist()
    # No leaked -2 CAS sentinels
    assert -2 not in p2s, f"Leaked -2 CAS sentinel in pool_to_slot[l={layer}, r={row}]"
    seen_slots: set[int] = set()
    for p, s in enumerate(p2s):
        if s >= 0:
            assert 0 <= s < pool.W_pools
            assert s not in seen_slots, f"Duplicate slot {s} mapped in pool_to_slot"
            seen_slots.add(s)
            assert s2p[s] == p, f"Bijection broken: p2s[{p}]={s} but s2p[{s}]={s2p[s]}"
    for s, p in enumerate(s2p):
        if p >= 0:
            assert p2s[p] == s, f"Bijection broken: s2p[{s}]={p} but p2s[{p}]={p2s[p]}"


def test_parse_qsa_config_defaults_and_validation() -> None:
    cfg = parse_qsa_oasiskv_config(None)
    assert cfg.resident_tokens == 4096
    assert cfg.resident_pools == 1024
    assert cfg.pcie_quant == "int8"
    assert cfg.host_ram_gb is None

    cfg2 = parse_qsa_oasiskv_config('{"resident_tokens": 8192, "pcie_quant": "none", "host_ram_gb": 32}')
    assert cfg2.resident_tokens == 8192
    assert cfg2.resident_pools == 2048
    assert cfg2.pcie_quant == "none"
    assert cfg2.host_ram_gb == 32.0

    with pytest.raises(ValueError, match="wht_int4"):
        parse_qsa_oasiskv_config('{"pcie_quant": "wht_int4"}')
    with pytest.raises(ValueError, match="prefix_cache_dir"):
        parse_qsa_oasiskv_config('{"cache_mode": "nvme"}')
    with pytest.raises(ValueError, match="cache_mode"):
        parse_qsa_oasiskv_config('{"cache_mode": "invalid_tier"}')
    with pytest.raises(ValueError, match="indexer_budget"):
        parse_qsa_oasiskv_config('{"resident_tokens": 1024}', compress_ratio=4, indexer_budget=2048)
    with pytest.raises(ValueError, match="divisible"):
        parse_qsa_oasiskv_config('{"resident_tokens": 4098}', compress_ratio=4, indexer_budget=2048)
    with pytest.raises(ValueError, match="Unknown"):
        parse_qsa_oasiskv_config('{"not_a_real_key": 123}')

    # Prefix cache tier validation & auto-inference
    cfg_ram = parse_qsa_oasiskv_config('{"cache_mode": "ram", "prefix_cache_ram_gb": 2.0}')
    assert cfg_ram.cache_mode == "ram" and cfg_ram.prefix_cache_ram_gb == 2.0
    cfg_mixed = parse_qsa_oasiskv_config('{"prefix_cache_dir": "/tmp/qsa_pc", "prefix_cache_min_tokens": 1024}')
    assert cfg_mixed.cache_mode == "mixed" and cfg_mixed.prefix_cache_min_tokens == 1024
    cfg_nvme = parse_qsa_oasiskv_config('{"cache_mode": "nvme", "prefix_cache_dir": "/tmp/qsa_pc"}')
    assert cfg_nvme.cache_mode == "nvme"
    cfg_flags = parse_qsa_oasiskv_config('{"prefix_cache_verify_crc": "false", "prefix_cache_fsync": "0"}')
    assert cfg_flags.prefix_cache_verify_crc is False and cfg_flags.prefix_cache_fsync is False
    with pytest.raises(ValueError, match="boolean"):
        parse_qsa_oasiskv_config('{"prefix_cache_verify_crc": "maybe"}')


def test_host_page_layout_and_gpu_budget() -> None:
    qtag, off_v, off_ks, off_vs, pbytes = compute_qsa_host_page_layout(
        page_size=64, num_kv_heads=2, head_dim=256, kv_dtype=torch.bfloat16, pcie_quant="int8"
    )
    assert qtag == 1
    assert off_v == 32768
    assert off_ks == 65536
    assert off_vs == 66048
    assert pbytes == 66560
    assert pbytes % 256 == 0

    qtag0, off_v0, off_ks0, off_vs0, pbytes0 = compute_qsa_host_page_layout(
        page_size=64, num_kv_heads=2, head_dim=256, kv_dtype=torch.bfloat16, pcie_quant="none"
    )
    assert qtag0 == 0
    assert off_ks0 == 0 and off_vs0 == 0
    assert off_v0 == 65536
    assert pbytes0 == 131072

    fixed = estimate_qsa_gpu_fixed_bytes(
        num_rows=17,
        max_context_len=262144,
        num_qsa_layers=10,
        num_kv_heads=2,
        head_dim=256,
        kv_dtype=torch.bfloat16,
        qsa_cfg=OasisQSAConfig(),
    )
    # 17 rows * 80 MiB hot KV (~1.33 GiB) + tables (~45 MiB) + 1 GiB 2x prefill scratch < 3.0 GiB
    assert 2.0 * (1 << 30) < fixed < 3.0 * (1 << 30)


def test_qsa_paged_allocator_v1_contract_and_small_pool_bounds() -> None:
    """Verify OasisQSAPagedAllocator against SGLang v1.0.0 PagedTokenToKVPoolAllocator contract:
    1) base __init__ calls self.clear() before subclass finishes init,
    2) small pools clip free_pages strictly to [1 .. total_pages] (no OOB pages),
    3) alloc_decode matches v1.0.0 3-arg signature (no num_new_pages),
    4) available_size() stays stable logical capacity even when host growth is capped."""
    from types import SimpleNamespace
    from oasiskv.integrations.sglang import oasiskv_qsa as qsa_mod

    class _StubSglangPagedAllocatorV1:
        def __init__(self, size, page_size, dtype, device, kvcache, need_sort=False):
            self.size = size
            self.page_size = page_size
            self.dtype = dtype
            self.device = device
            self.kvcache = kvcache
            self.need_sort = need_sort
            self.num_staged_pages = 0
            self.free_pages = torch.empty(0, dtype=torch.int64)
            self.decode_calls = []
            # SGLang v1.0.0 base constructor invokes self.clear() immediately!
            self.clear()

        def merge_and_sort_free(self):
            pass

        def clear(self):
            self.free_pages = torch.arange(1, self.size // self.page_size + 1, dtype=torch.int64)

        def alloc(self, need_size: int):
            n = need_size // self.page_size
            if n > len(self.free_pages):
                return None
            pages = self.free_pages[:n]
            self.free_pages = self.free_pages[n:]
            return (pages[:, None] * self.page_size + torch.arange(self.page_size)).reshape(-1)

        def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
            # Strict v1.0.0 signature: NO num_new_pages parameter!
            self.decode_calls.append((seq_lens, seq_lens_cpu, last_loc))
            return self.alloc(len(seq_lens) * self.page_size)

    # Small pool: size=256, page_size=64 -> total_pages=4, while grow_chunk_pages=512
    cfg = OasisQSAConfig(
        resident_tokens=24,
        pcie_quant="int8",
        compress_ratio=4,
        indexer_budget=16,
        initial_host_pages=16,
        grow_chunk_pages=512,
    )

    if qsa_mod._SglangPagedAllocatorBase is object:
        # Offline / CPU-only dev environment without SGLang installed: bind onto strict v1.0.0 stub.
        TestAlloc = type(
            "TestOasisQSAPagedAllocator",
            (qsa_mod.OasisQSAPagedAllocator, _StubSglangPagedAllocatorV1),
            {},
        )
        pool = OasisQSAFullKVPool(
            size=256,
            page_size=64,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=2,
            device="cpu",
            num_rows=3,
            max_context_len=128,
            qsa_cfg=cfg,
        )
        wrapper = SimpleNamespace(full_kv_pool=pool)
        alloc = TestAlloc(256, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=wrapper)
        assert pool.max_pages == 5  # page 0 + 4 live pages [1..4]
        assert alloc.free_pages.tolist() == [1, 2, 3, 4]
        assert alloc.available_size() == 256

        # Verify v1.0.0 3-arg alloc_decode works cleanly without TypeError
        out = alloc.alloc_decode(torch.tensor([65]), torch.tensor([65]), torch.tensor([127]))
        assert out is not None and len(alloc.decode_calls) == 1
        assert int(out.max().item()) < 5 * 64
        assert alloc.available_size() == 192
        alloc.clear()
        assert alloc.free_pages.tolist() == [1, 2, 3, 4]
        assert alloc.available_size() == 256
    elif torch.cuda.is_available():
        # Real SGLang v1.0.0 + CUDA: exercise the actual OasisQSAPagedAllocator + Triton alloc_decode_kernel
        gpu_pool = OasisQSAFullKVPool(
            size=256,
            page_size=64,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=2,
            device="cuda",
            num_rows=3,
            max_context_len=128,
            qsa_cfg=cfg,
        )
        gpu_alloc = qsa_mod.OasisQSAPagedAllocator(
            256,
            page_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=SimpleNamespace(full_kv_pool=gpu_pool),
        )
        assert gpu_pool.max_pages == 5
        assert gpu_alloc.free_pages.tolist() == [1, 2, 3, 4]
        assert gpu_alloc.available_size() == 256
        g_out = gpu_alloc.alloc_decode(
            torch.tensor([65], dtype=torch.int64, device="cuda"),
            torch.tensor([65], dtype=torch.int64),
            torch.tensor([127], dtype=torch.int64, device="cuda"),
        )
        assert g_out is not None and int(g_out.max().item()) < 5 * 64
        assert gpu_alloc.available_size() == 192
        gpu_alloc.clear()
        assert gpu_alloc.free_pages.tolist() == [1, 2, 3, 4]
        assert gpu_alloc.available_size() == 256


@pytest.mark.parametrize("pcie_quant", ["int8", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_pool_store_reconstruct_and_clock_cpu(pcie_quant: str, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    page_size = 16
    H_kv, D = 2, 64
    num_layers = 2
    num_rows = 4  # row 0 = dummy padding
    max_ctx = 128
    # Small W_pools=6 (24 tokens) so eviction is stressed heavily
    cfg = OasisQSAConfig(
        resident_tokens=24,
        pcie_quant=pcie_quant,
        compress_ratio=4,
        indexer_budget=16,
        initial_host_pages=16,
        grow_chunk_pages=8,
    )
    pool = OasisQSAFullKVPool(
        size=256,
        page_size=page_size,
        dtype=dtype,
        head_num=H_kv,
        head_dim=D,
        layer_num=num_layers,
        device="cpu",
        num_rows=num_rows,
        max_context_len=max_ctx,
        qsa_cfg=cfg,
    )
    pool.set_model_layer_ids([3, 7])
    pool.ensure_backed_pages(16)

    # Sequence 1 (row=1, len=43, non-multiple of 4), Sequence 2 (row=2, len=36)
    seq1_len, seq2_len = 43, 36
    req_to_token = torch.zeros((num_rows, max_ctx), dtype=torch.int32)
    # Assign non-contiguous physical pages to verify indirection
    locs1 = torch.arange(16, 16 + seq1_len, dtype=torch.int64)  # pages 1..3
    locs2 = torch.arange(80, 80 + seq2_len, dtype=torch.int64)  # pages 5..7
    req_to_token[1, :seq1_len] = locs1.to(torch.int32)
    req_to_token[2, :seq2_len] = locs2.to(torch.int32)

    k1 = torch.randn((seq1_len, H_kv, D), dtype=dtype)
    v1 = torch.randn((seq1_len, H_kv, D), dtype=dtype)
    k2 = torch.randn((seq2_len, H_kv, D), dtype=dtype)
    v2 = torch.randn((seq2_len, H_kv, D), dtype=dtype)

    # Store prefix (first 32 tokens of seq1, 24 tokens of seq2) + padding slot 0
    pad_loc = torch.tensor([0], dtype=torch.int64)
    pool.store_tokens_uva(3, torch.cat([locs1[:32], locs2[:24], pad_loc]), torch.cat([k1[:32], k2[:24], torch.ones((1, H_kv, D), dtype=dtype)]), torch.cat([v1[:32], v2[:24], torch.ones((1, H_kv, D), dtype=dtype)]))

    # Test chunked prefill reconstruction: only reference pools 0, 3, 7 of seq1 and pools 1, 5 of seq2
    chunk1_k, chunk1_v = k1[32:], v1[32:]
    chunk2_k, chunk2_v = k2[24:], v2[24:]
    # Store chunk tokens as forward_extend does
    pool.store_tokens_uva(3, torch.cat([locs1[32:], locs2[24:]]), torch.cat([chunk1_k, chunk2_k]), torch.cat([chunk1_v, chunk2_v]))

    topk_prefill = torch.full((len(chunk1_k) + len(chunk2_k), 12), -1, dtype=torch.int32)
    # Seq1 queries reference tokens in pools 0 (0..3), 3 (12..15), 7 (28..31)
    topk_prefill[: len(chunk1_k), :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    topk_prefill[: len(chunk1_k), 4:8] = torch.tensor([12, 13, 14, 15], dtype=torch.int32)
    topk_prefill[: len(chunk1_k), 8:12] = torch.tensor([28, 29, 30, 31], dtype=torch.int32)
    # Seq2 queries reference tokens in pools 1 (4..7) and 5 (20..23)
    topk_prefill[len(chunk1_k) :, :4] = torch.tensor([4, 5, 6, 7], dtype=torch.int32)
    topk_prefill[len(chunk1_k) :, 4:8] = torch.tensor([20, 21, 22, 23], dtype=torch.int32)

    t2b = torch.cat([
        torch.zeros(len(chunk1_k), dtype=torch.int32),
        torch.ones(len(chunk2_k), dtype=torch.int32),
    ])
    cu_k = torch.tensor([0, seq1_len, seq1_len + seq2_len], dtype=torch.int32)
    packed_k, packed_v = pool.reconstruct_prefill_layer(
        layer_id=3,
        k_chunk=torch.cat([chunk1_k, chunk2_k]),
        v_chunk=torch.cat([chunk1_v, chunk2_v]),
        topk_indices=topk_prefill,
        token_to_batch_idx=t2b,
        req_to_token=req_to_token,
        req_indices=torch.tensor([1, 2], dtype=torch.int32),
        extend_lens=[len(chunk1_k), len(chunk2_k)],
        sequence_lens=[seq1_len, seq2_len],
        cu_seqlens_k=cu_k,
        output_dtype=dtype,
    )

    def _expected(x: torch.Tensor) -> torch.Tensor:
        if pcie_quant == "none":
            return x
        q, s = ref_quantize_int8_vec(x)
        return ref_dequantize_int8_vec(q, s, dtype)

    # Referenced prefix pools match golden exactly; current chunks are exact BF16/FP16
    for t in [0, 1, 2, 3, 12, 13, 14, 15, 28, 29, 30, 31]:
        torch.testing.assert_close(packed_k[t], _expected(k1[t]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(packed_v[t], _expected(v1[t]), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(packed_k[32:seq1_len], chunk1_k)
    torch.testing.assert_close(packed_v[32:seq1_len], chunk1_v)
    for t in [4, 5, 6, 7, 20, 21, 22, 23]:
        torch.testing.assert_close(packed_k[seq1_len + t], _expected(k2[t]), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(packed_k[seq1_len + 24 : seq1_len + seq2_len], chunk2_k)

    # Decode CLOCK admission + eviction stress over multiple steps (including padding row 0)
    # Step A: admit 4 pools (0, 2, 5, 10 [partial tail 40..42]) for row 1, plus dummy row 0
    topk_dec = torch.full((3, 16), -1, dtype=torch.int32)
    topk_dec[0, :15] = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11, 20, 21, 22, 23, 40, 41, 42], dtype=torch.int32)
    topk_dec[1, :8] = torch.tensor([4, 5, 6, 7, 32, 33, 34, 35], dtype=torch.int32)
    # Row 2 is dummy padding (r=0)
    topk_dec[2, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    vc = torch.empty(3, dtype=torch.int32)
    cuk = torch.empty(4, dtype=torch.int32)
    out_k = torch.empty((48, H_kv, D), dtype=dtype)
    out_v = torch.empty((48, H_kv, D), dtype=dtype)
    pool.clock_admit_fill_and_pack(
        layer_id=3,
        topk_indices=topk_dec,
        seq_lens=torch.tensor([seq1_len, seq2_len, 0], dtype=torch.int32),
        row_req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int32),
        req_to_token=req_to_token,
        valid_counts=vc,
        cu_seqlens_k=cuk,
        out_k=out_k,
        out_v=out_v,
        rows_per_req=1,
        zero_fill_cols=0,
    )
    assert vc.tolist() == [15, 8, 0]
    assert cuk.tolist() == [0, 15, 23, 23]
    _assert_clock_bijection(pool, 0, 1)
    _assert_clock_bijection(pool, 0, 2)
    for j, t in enumerate([0, 1, 2, 3, 8, 9, 10, 11, 20, 21, 22, 23, 40, 41, 42]):
        torch.testing.assert_close(out_k[j], _expected(k1[t]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_v[j], _expected(v1[t]), atol=1e-4, rtol=1e-4)

    # In-place hot update on decode token 43 (pool 10 is ALREADY resident in CLOCK!)
    new_k43 = torch.randn((1, H_kv, D), dtype=dtype)
    new_v43 = torch.randn((1, H_kv, D), dtype=dtype)
    loc43 = torch.tensor([16 + 43], dtype=torch.int64)
    req_to_token[1, 43] = 16 + 43
    pool.store_tokens_uva(
        3,
        loc43,
        new_k43,
        new_v43,
        req_pool_indices=torch.tensor([1], dtype=torch.int32),
        positions=torch.tensor([43], dtype=torch.int32),
    )
    # Verify exact unquantized BF16/FP16 value landed in hot slab for token 43
    hslot10 = int(pool.pool_to_slot[0, 1, 10].item())
    assert hslot10 >= 0
    torch.testing.assert_close(pool.hot_k[0, 1, hslot10, 3], new_k43[0])
    torch.testing.assert_close(pool.hot_v[0, 1, hslot10, 3], new_v43[0])

    # Step B: force CLOCK eviction (W_pools=6; row 1 currently holds 4 pools, now request 5 brand new pools)
    topk_evict = torch.full((1, 20), -1, dtype=torch.int32)
    evict_toks = [4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 31]
    topk_evict[0] = torch.tensor(evict_toks, dtype=torch.int32)
    vc1 = torch.empty(1, dtype=torch.int32)
    cuk1 = torch.empty(2, dtype=torch.int32)
    ok1 = torch.empty((20, H_kv, D), dtype=dtype)
    ov1 = torch.empty((20, H_kv, D), dtype=dtype)
    pool.clock_admit_fill_and_pack(
        layer_id=3,
        topk_indices=topk_evict,
        seq_lens=torch.tensor([44], dtype=torch.int32),
        row_req_pool_indices=torch.tensor([1], dtype=torch.int32),
        req_to_token=req_to_token,
        valid_counts=vc1,
        cu_seqlens_k=cuk1,
        out_k=ok1,
        out_v=ov1,
    )
    assert vc1.tolist() == [20]
    _assert_clock_bijection(pool, 0, 1)
    for j, t in enumerate(evict_toks):
        torch.testing.assert_close(ok1[j], _expected(k1[t]), atol=1e-4, rtol=1e-4)

    # Step C: wide speculative verify (rows_per_req=4) exceeding W_pools=6 unique pools
    # -> verifies overflow direct-host fallback AND strided zero_fill_cols=16
    verify_topk = torch.full((4, 12), -1, dtype=torch.int32)
    # 9 distinct pools across 4 rows (> W_pools=6!)
    verify_topk[0, :8] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    verify_topk[1, :8] = torch.tensor([8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int32)
    verify_topk[2, :8] = torch.tensor([16, 17, 18, 19, 20, 21, 22, 23], dtype=torch.int32)
    verify_topk[3, :12] = torch.tensor([24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35], dtype=torch.int32)
    vc_v = torch.empty(4, dtype=torch.int32)
    ok_v = torch.full((4 * 16, H_kv, D), float("nan"), dtype=dtype)
    ov_v = torch.full((4 * 16, H_kv, D), float("nan"), dtype=dtype)
    pool.clock_admit_fill_and_pack(
        layer_id=3,
        topk_indices=verify_topk,
        seq_lens=torch.tensor([41, 42, 43, 44], dtype=torch.int32),
        row_req_pool_indices=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
        req_to_token=req_to_token,
        valid_counts=vc_v,
        cu_seqlens_k=None,
        out_k=ok_v,
        out_v=ov_v,
        rows_per_req=4,
        zero_fill_cols=16,
    )
    assert vc_v.tolist() == [8, 8, 8, 12]
    _assert_clock_bijection(pool, 0, 1)
    assert not torch.isnan(ok_v).any()
    assert not torch.isnan(ov_v).any()
    # Check strided tail zero-fill
    assert (ok_v[8:16] == 0).all()
    assert (ok_v[3 * 16 + 12 : 4 * 16] == 0).all()
    # Check overflow pools (pools 6, 7, 8 on row 3) came through intact via fallback
    for j, t in enumerate(range(24, 36)):
        torch.testing.assert_close(ok_v[3 * 16 + j], _expected(k1[t]), atol=1e-4, rtol=1e-4)

    # Reset row 1 must leave row 2 intact
    pool.reset_request_rows([1])
    assert (pool.pool_to_slot[:, 1, :] == -1).all()
    assert (pool.slot_to_pool[:, 1, :] == -1).all()
    assert (pool.pool_to_slot[0, 2, :] >= 0).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QSA CUDA parity & graph tests")
@pytest.mark.parametrize("pcie_quant", ["int8", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_cuda_parity_and_cudagraph(pcie_quant: str, dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    lib = get_qsa_sglang_cuda_lib(dev)
    assert lib is not None, "Expected QSA SGLang CUDA extension to compile and load on CUDA"

    page_size = 64
    H_kv, D = 2, 256
    num_layers = 2
    num_rows = 5
    max_ctx = 512
    cfg = OasisQSAConfig(
        resident_tokens=32,  # 8 pools -> forces eviction
        pcie_quant=pcie_quant,
        compress_ratio=4,
        indexer_budget=24,
        initial_host_pages=32,
        grow_chunk_pages=16,
    )
    pool = OasisQSAFullKVPool(
        size=1024,
        page_size=page_size,
        dtype=dtype,
        head_num=H_kv,
        head_dim=D,
        layer_num=num_layers,
        device=dev,
        num_rows=num_rows,
        max_context_len=max_ctx,
        qsa_cfg=cfg,
    )
    pool.set_model_layer_ids([0, 1])
    pool.ensure_backed_pages(16)

    seq_len = 195  # 3 full pages + partial tail (not divisible by 4)
    req_to_token = torch.zeros((num_rows, max_ctx), dtype=torch.int32, device=dev)
    locs = torch.arange(64, 64 + seq_len, dtype=torch.int64, device=dev)
    req_to_token[1, :seq_len] = locs.to(torch.int32)

    k_all = torch.randn((seq_len, H_kv, D), dtype=dtype, device=dev)
    v_all = torch.randn((seq_len, H_kv, D), dtype=dtype, device=dev)

    # 1. Store prefix + chunked prefill reconstruction parity
    pool.store_tokens_uva(0, locs, k_all, v_all)
    prefix_len = 140
    ext_len = seq_len - prefix_len
    topk_pf = torch.full((ext_len, 16), -1, dtype=torch.int32, device=dev)
    ref_toks = [0, 1, 2, 3, 28, 29, 30, 31, 64, 65, 66, 67, 136, 137, 138, 139]
    topk_pf[:, :] = torch.tensor(ref_toks, dtype=torch.int32, device=dev).unsqueeze(0)
    pk, pv = pool.reconstruct_prefill_layer(
        layer_id=0,
        k_chunk=k_all[prefix_len:],
        v_chunk=v_all[prefix_len:],
        topk_indices=topk_pf,
        token_to_batch_idx=torch.zeros(ext_len, dtype=torch.int32, device=dev),
        req_to_token=req_to_token,
        req_indices=torch.tensor([1], dtype=torch.int32, device=dev),
        extend_lens=[ext_len],
        sequence_lens=[seq_len],
        cu_seqlens_k=torch.tensor([0, seq_len], dtype=torch.int32, device=dev),
        output_dtype=dtype,
    )

    def _expected(x: torch.Tensor) -> torch.Tensor:
        if pcie_quant == "none":
            return x
        q, s = ref_quantize_int8_vec(x)
        return ref_dequantize_int8_vec(q, s, dtype)

    tol = 0.0 if pcie_quant == "none" else 2e-2
    for t in ref_toks:
        torch.testing.assert_close(pk[t], _expected(k_all[t]), atol=tol, rtol=tol)
        torch.testing.assert_close(pv[t], _expected(v_all[t]), atol=tol, rtol=tol)
    torch.testing.assert_close(pk[prefix_len:seq_len], k_all[prefix_len:seq_len])

    # 2. CUDA Graph capture & replay over decode CLOCK + UVA miss fill + pack!
    g_topk = torch.full((2, 24), -1, dtype=torch.int32, device=dev)
    g_sl = torch.tensor([seq_len, 0], dtype=torch.int32, device=dev)
    g_rr = torch.tensor([1, 0], dtype=torch.int32, device=dev)
    g_vc = torch.zeros(2, dtype=torch.int32, device=dev)
    g_cuk = torch.zeros(3, dtype=torch.int32, device=dev)
    g_ok = torch.zeros((48, H_kv, D), dtype=dtype, device=dev)
    g_ov = torch.zeros((48, H_kv, D), dtype=dtype, device=dev)

    step1_toks = [0, 1, 2, 3, 12, 13, 14, 15, 40, 41, 42, 43, 192, 193, 194]
    g_topk[0, : len(step1_toks)] = torch.tensor(step1_toks, dtype=torch.int32, device=dev)

    # Warmup
    pool.clock_admit_fill_and_pack(
        layer_id=0, topk_indices=g_topk, seq_lens=g_sl, row_req_pool_indices=g_rr,
        req_to_token=req_to_token, valid_counts=g_vc, cu_seqlens_k=g_cuk, out_k=g_ok, out_v=g_ov,
    )
    torch.cuda.synchronize()

    # Capture graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pool.clock_admit_fill_and_pack(
            layer_id=0, topk_indices=g_topk, seq_lens=g_sl, row_req_pool_indices=g_rr,
            req_to_token=req_to_token, valid_counts=g_vc, cu_seqlens_k=g_cuk, out_k=g_ok, out_v=g_ov,
        )

    # Replay with brand new pools forcing CLOCK evictions inside the captured CUDA graph!
    step2_toks = [20, 21, 22, 23, 60, 61, 62, 63, 80, 81, 82, 83, 100, 101, 102, 103, 120, 121, 122, 123, 140, 141, 142, 143]
    g_topk.fill_(-1)
    g_topk[0, : len(step2_toks)] = torch.tensor(step2_toks, dtype=torch.int32, device=dev)
    graph.replay()
    torch.cuda.synchronize()

    assert g_vc.tolist() == [24, 0]
    assert g_cuk.tolist() == [0, 24, 24]
    _assert_clock_bijection(pool, 0, 1)
    for j, t in enumerate(step2_toks):
        torch.testing.assert_close(g_ok[j], _expected(k_all[t]), atol=tol, rtol=tol)
        torch.testing.assert_close(g_ov[j], _expected(v_all[t]), atol=tol, rtol=tol)

    # 3. Duplicate req_pool_idx across two concurrent blocks (rows_per_req=1, rr=[1, 1])
    #    verifies req_owner prevents inter-block CLOCK races and fallback produces exact K/V!
    dup_topk = torch.full((2, 16), -1, dtype=torch.int32, device=dev)
    row0_toks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    row1_toks = [160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175]
    dup_topk[0] = torch.tensor(row0_toks, dtype=torch.int32, device=dev)
    dup_topk[1] = torch.tensor(row1_toks, dtype=torch.int32, device=dev)
    dup_vc = torch.zeros(2, dtype=torch.int32, device=dev)
    dup_cuk = torch.zeros(3, dtype=torch.int32, device=dev)
    dup_ok = torch.zeros((32, H_kv, D), dtype=dtype, device=dev)
    dup_ov = torch.zeros((32, H_kv, D), dtype=dtype, device=dev)
    pool.clock_admit_fill_and_pack(
        layer_id=0,
        topk_indices=dup_topk,
        seq_lens=torch.tensor([seq_len, seq_len], dtype=torch.int32, device=dev),
        row_req_pool_indices=torch.tensor([1, 1], dtype=torch.int32, device=dev),
        req_to_token=req_to_token,
        valid_counts=dup_vc,
        cu_seqlens_k=dup_cuk,
        out_k=dup_ok,
        out_v=dup_ov,
        rows_per_req=1,
    )
    torch.cuda.synchronize()
    assert dup_vc.tolist() == [16, 16]
    assert dup_cuk.tolist() == [0, 16, 32]
    _assert_clock_bijection(pool, 0, 1)
    for j, t in enumerate(row0_toks):
        torch.testing.assert_close(dup_ok[j], _expected(k_all[t]), atol=tol, rtol=tol)
    for j, t in enumerate(row1_toks):
        torch.testing.assert_close(dup_ok[16 + j], _expected(k_all[t]), atol=tol, rtol=tol)


def test_qsa_allocator_mtp_draft_pool_lockstep() -> None:
    """Verify target + 1-layer MTP draft OasisQSAFullKVPool stay in exact page-backing lockstep,
    and `_detect_uniform_rows_per_req` returns K only for TARGET_VERIFY (1 for ragged DRAFT_EXTEND_V2)."""
    from types import SimpleNamespace
    from oasiskv.integrations.sglang import oasiskv_qsa as qsa_mod

    # 1. Verify _detect_uniform_rows_per_req safety across decode / TARGET_VERIFY / ragged DRAFT_EXTEND_V2
    fm_verify = SimpleNamespace(is_target_verify=lambda: True)
    fm_draft_ext = SimpleNamespace(is_target_verify=lambda: False)
    fb_verify = SimpleNamespace(forward_mode=fm_verify, spec_info=SimpleNamespace(draft_token_num=4), batch_size=2)
    fb_ragged = SimpleNamespace(forward_mode=fm_draft_ext, spec_info=SimpleNamespace(draft_token_num=4), batch_size=2)
    assert qsa_mod._detect_uniform_rows_per_req(torch.tensor([1, 1, 1, 1, 2, 2, 2, 2]), fb_verify) == 4
    # Even if row count happens to be divisible by 4, DRAFT_EXTEND_V2 can be ragged -> must return 1!
    assert qsa_mod._detect_uniform_rows_per_req(torch.tensor([1, 1, 1, 2, 2, 2, 2, 2]), fb_ragged) == 1
    assert qsa_mod._detect_uniform_rows_per_req(torch.tensor([1, 1, 2, 2, 2]), fb_ragged) == 1

    # 2. Verify target + 1-layer draft pool lockstep page backing
    cfg = OasisQSAConfig(
        resident_tokens=24,
        pcie_quant="int8",
        compress_ratio=4,
        indexer_budget=16,
        initial_host_pages=4,
        grow_chunk_pages=4,
    )
    if qsa_mod._SglangPagedAllocatorBase is object:
        class _StubBase:
            def __init__(self, size, page_size, dtype, device, kvcache, need_sort=False):
                self.size = size
                self.page_size = page_size
                self.dtype = dtype
                self.device = device
                self.kvcache = kvcache
                self.need_sort = need_sort
                self.num_staged_pages = 0
                self.free_pages = torch.empty(0, dtype=torch.int64)
                self.clear()

            def merge_and_sort_free(self):
                pass

            def clear(self):
                self.free_pages = torch.arange(1, self.size // self.page_size + 1, dtype=torch.int64)

            def alloc(self, need_size: int):
                n = need_size // self.page_size
                if n > len(self.free_pages):
                    return None
                pages = self.free_pages[:n]
                self.free_pages = self.free_pages[n:]
                return (pages[:, None] * self.page_size + torch.arange(self.page_size)).reshape(-1)

        TestAlloc = type("TestMtpAlloc", (qsa_mod.OasisQSAPagedAllocator, _StubBase), {})
        target_pool = OasisQSAFullKVPool(
            size=1024, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
            layer_num=4, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg,
        )
        draft_pool = OasisQSAFullKVPool(
            size=1024, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
            layer_num=1, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg,
        )
        alloc = TestAlloc(1024, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=SimpleNamespace(full_kv_pool=target_pool))
        alloc.register_draft_pool(draft_pool)
        assert alloc.size_full == 1024
        assert draft_pool.backed_pages >= alloc._unbacked_next

        # Allocate 12 pages (> initial_host_pages=4): triggers lazy growth on BOTH target and draft!
        locs = alloc.alloc(12 * 64)
        assert locs is not None and locs.numel() == 12 * 64
        max_pid = int(locs.max().item()) // 64
        assert target_pool.backed_pages > max_pid
        assert draft_pool.backed_pages > max_pid

        # Write to page max_pid on draft pool -> must succeed cleanly
        k1 = torch.randn(64, 2, 64, dtype=torch.bfloat16)
        v1 = torch.randn(64, 2, 64, dtype=torch.bfloat16)
        draft_pool.store_tokens_uva(0, locs[-64:], k1, v1)
        alloc.clear()
        assert int(draft_pool.pool_to_slot.max().item()) == -1


def test_qsa_prefix_cache_okq2_ram_nvme_reload_and_corruption(tmp_path) -> None:
    """End-to-end test of OasisQSAPrefixCoordinator + OKQ2 (RAM, mixed, NVMe, cross-restart
    reload, non-aligned pending QSA ring, Mamba + PLE siblings, CRC32 corruption rejection)."""
    from types import SimpleNamespace
    from oasiskv.integrations.sglang.oasiskv_qsa import (
        OasisQSAPrefixCoordinator,
        parse_qsa_oasiskv_config,
    )

    torch.manual_seed(123)
    page_size = 64
    cr = 4
    L_qsa = 2
    H_kv, D = 2, 64
    H_idx, D_idx = 1, 32
    num_rows = 6
    max_ctx = 512
    total_tokens = 2048

    class _MockMambaPool:
        def __init__(self):
            self.mamba_cache = SimpleNamespace(
                conv=[torch.zeros(3, num_rows, 16, 3, dtype=torch.bfloat16)],
                temporal=torch.zeros(3, num_rows, 4, 8, 8, dtype=torch.bfloat16),
            )
            self.short_conv = torch.zeros(2, num_rows, 8, 3, dtype=torch.bfloat16)
            self.ngram_ctx = torch.zeros(num_rows, 2, dtype=torch.int64)
            self._slot_siblings = [
                SimpleNamespace(name="ShortConvPool"),
                SimpleNamespace(name="NGramPool"),
            ]

        def get_cpu_copy(self, indices: torch.Tensor):
            idx = indices.long()
            conv_cpu = [c[:, idx].clone() for c in self.mamba_cache.conv]
            temp_cpu = self.mamba_cache.temporal[:, idx].clone()
            sibs = [self.short_conv[:, idx].clone(), self.ngram_ctx[idx].clone()]
            return (conv_cpu, temp_cpu, sibs)

        def load_cpu_copy(self, mamba_cpu, indices: torch.Tensor):
            idx = indices.long()
            conv_cpu, temp_cpu, sibs = mamba_cpu
            for i, c in enumerate(self.mamba_cache.conv):
                c[:, idx] = conv_cpu[i]
            self.mamba_cache.temporal[:, idx] = temp_cpu
            self.short_conv[:, idx] = sibs[0]
            self.ngram_ctx[idx] = sibs[1]

    class _MockAllocator:
        def __init__(self, full_pool: OasisQSAFullKVPool):
            self.page_size = page_size
            self.full_pool = full_pool
            self.free_pages = list(range(1, total_tokens // page_size + 1))

        def alloc(self, need_size: int):
            n = need_size // self.page_size
            if n > len(self.free_pages):
                return None
            pages = self.free_pages[:n]
            self.free_pages = self.free_pages[n:]
            self.full_pool.ensure_backed_pages(max(pages) + 1)
            return torch.cat([
                torch.arange(p * self.page_size, (p + 1) * self.page_size, dtype=torch.int64)
                for p in pages
            ])

        def free(self, locs: torch.Tensor):
            pids = sorted({int(s) // self.page_size for s in locs.tolist() if int(s) > 0})
            self.free_pages.extend(pids)

    def _make_stack(cache_mode: str, cache_dir: str | None, *, pcie_quant: str = "int8", model_id: str = "Qwen/Qwen4-35B-A3B-FP8"):
        cfg_dict = {
            "resident_tokens": 24,
            "pcie_quant": pcie_quant,
            "initial_host_pages": 16,
            "grow_chunk_pages": 16,
            "cache_mode": cache_mode,
            "prefix_cache_ram_gb": 0.5,
            "prefix_cache_nvme_gb": 1.0,
            "prefix_cache_min_tokens": 64,
        }
        if cache_dir is not None:
            cfg_dict["prefix_cache_dir"] = cache_dir
        import json as _json
        qcfg = parse_qsa_oasiskv_config(_json.dumps(cfg_dict), compress_ratio=cr, indexer_budget=16)
        full_pool = OasisQSAFullKVPool(
            size=total_tokens, page_size=page_size, dtype=torch.bfloat16, head_num=H_kv, head_dim=D,
            layer_num=L_qsa, device="cpu", num_rows=num_rows, max_context_len=max_ctx, qsa_cfg=qcfg,
        )
        mamba_pool = _MockMambaPool()
        ring_size = 8
        qsa_kv_pool = SimpleNamespace(
            full_kv_pool=full_pool,
            mamba_pool=mamba_pool,
            qsa_compress_ratio=cr,
            qsa_ring_size=ring_size,
            qsa_compressed_dtype=torch.bfloat16,
            qsa_index_kv_heads=H_idx,
            qsa_index_head_dim=D_idx,
            qsa_compressed_k_buffer_pool=[
                torch.zeros(total_tokens // cr + 64, H_idx, D_idx, dtype=torch.bfloat16)
                for _ in range(L_qsa)
            ],
            qsa_key_state_buffer_pool=[
                torch.zeros(num_rows * ring_size, H_idx, D_idx, dtype=torch.bfloat16)
                for _ in range(L_qsa)
            ],
            qsa_rope_position_buffer=torch.zeros(num_rows * ring_size, 3, dtype=torch.int64),
        )
        alloc = _MockAllocator(full_pool)
        req_to_token = torch.zeros(num_rows, max_ctx, dtype=torch.int32)
        coord = OasisQSAPrefixCoordinator(
            qsa_kv_pool=qsa_kv_pool,
            allocator=alloc,
            req_to_token=req_to_token,
            qsa_cfg=qcfg,
            model_id=model_id,
        )
        return qsa_kv_pool, full_pool, mamba_pool, alloc, req_to_token, coord

    cache_dir = str(tmp_path / "okq2_cache")
    qsa_pool, full_pool, mamba, alloc, r2t, coord = _make_stack("mixed", cache_dir)

    # Simulate a 192-token prompt chunked at 128 -> 192 (page_size=64 aligned) plus verify
    # that unaligned completion lengths (e.g. 171) are safely skipped so SGLang's QSA extend
    # indexer never receives a non-group-aligned prefix_len.
    prompt = list(range(1000, 1192))
    locs = alloc.alloc(3 * page_size)  # 3 pages = 192 slots
    r2t[1, :192] = locs.to(torch.int32)

    # Populate full KV, compressed QSA K, and Mamba/PLE state
    ks = [torch.randn(192, H_kv, D, dtype=torch.bfloat16) for _ in range(L_qsa)]
    vs = [torch.randn(192, H_kv, D, dtype=torch.bfloat16) for _ in range(L_qsa)]
    for l in range(L_qsa):
        full_pool.store_tokens_uva(l, locs, ks[l], vs[l])
    comp_slots_128 = (locs[0:128:cr] // cr).long()
    comp_slots_192 = (locs[0:192:cr] // cr).long()
    for l in range(L_qsa):
        qsa_pool.qsa_compressed_k_buffer_pool[l][comp_slots_192] = torch.randn(48, H_idx, D_idx, dtype=torch.bfloat16)

    # Chunk-1 Mamba state at pos=128
    mamba.mamba_cache.conv[0][:, 1] = torch.randn(3, 16, 3, dtype=torch.bfloat16)
    mamba.mamba_cache.temporal[:, 1] = torch.randn(3, 4, 8, 8, dtype=torch.bfloat16)
    mamba.short_conv[:, 1] = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    mamba.ngram_ctx[1] = torch.tensor([1126, 1127], dtype=torch.int64)
    snap_128_conv = mamba.mamba_cache.conv[0][:, 1].clone()
    snap_128_temp = mamba.mamba_cache.temporal[:, 1].clone()
    snap_128_sc = mamba.short_conv[:, 1].clone()
    snap_128_ng = mamba.ngram_ctx[1].clone()
    snap_128_comp = [qsa_pool.qsa_compressed_k_buffer_pool[l][comp_slots_128].clone() for l in range(L_qsa)]
    snap_128_pages = full_pool.snapshot_host_pages([int(locs[0]) // page_size, int(locs[64]) // page_size])

    req_mid = SimpleNamespace(
        origin_input_ids=prompt,
        extend_end=128,
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1)),
    )
    assert coord.on_prefill_chunk_done(req_mid, chunk_size=64) is True

    # Unaligned prompt completion (171 % 64 != 0) must be skipped cleanly
    req_unaligned = SimpleNamespace(
        origin_input_ids=prompt[:171],
        extend_end=171,
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1)),
    )
    assert coord.admit_request_into_staging(req_unaligned) is False

    # Aligned completion Mamba state at pos=192
    mamba.mamba_cache.conv[0][:, 1] = torch.randn(3, 16, 3, dtype=torch.bfloat16)
    mamba.mamba_cache.temporal[:, 1] = torch.randn(3, 4, 8, 8, dtype=torch.bfloat16)
    mamba.short_conv[:, 1] = torch.randn(2, 8, 3, dtype=torch.bfloat16)
    mamba.ngram_ctx[1] = torch.tensor([1190, 1191], dtype=torch.int64)
    snap_192_conv = mamba.mamba_cache.conv[0][:, 1].clone()
    snap_192_comp = [qsa_pool.qsa_compressed_k_buffer_pool[l][comp_slots_192].clone() for l in range(L_qsa)]
    assert coord.admit_request_into_staging(req_mid) is True
    assert coord.stats["saves"] == 2
    coord.flush()  # Drain background async NVMe writer deterministically

    # extra_key isolation & input-logprob max_prefix_len cap
    assert coord.match_prefix(prompt + [5001], leave_last_token=True, extra_key="tenant-B") is None
    assert coord.match_prefix(prompt + [5001], leave_last_token=True, max_prefix_len=100) is None
    hit_capped = coord.match_prefix(prompt + [5001], leave_last_token=True, max_prefix_len=140)
    assert hit_capped is not None and hit_capped[0] == 128
    # Verify quant_method accessor contract exists for SGLang FlashInfer draft backend init
    assert hasattr(full_pool, "get_kv_cache_quant_method") and full_pool.get_kv_cache_quant_method() is full_pool.quant_method

    # Shared-document query (same first 128 tokens, different suffix) -> hits 128!
    q_shared = prompt[:128] + [9999, 9998, 9997, 9996]
    matched, r_locs = coord.try_restore_prefix(q_shared, row=2, mamba_pool_idx=torch.tensor(2), leave_last_token=True)
    assert matched == 128 and r_locs is not None and r_locs.numel() == 128
    assert torch.equal(mamba.mamba_cache.conv[0][:, 2], snap_128_conv)
    assert torch.equal(mamba.mamba_cache.temporal[:, 2], snap_128_temp)
    assert torch.equal(mamba.short_conv[:, 2], snap_128_sc)
    assert torch.equal(mamba.ngram_ctx[2], snap_128_ng)
    restored_pids = [int(r_locs[0]) // page_size, int(r_locs[64]) // page_size]
    assert torch.equal(full_pool.snapshot_host_pages(restored_pids), snap_128_pages)
    r_comp_slots = (r_locs[0:128:cr] // cr).long()
    for l in range(L_qsa):
        assert torch.equal(qsa_pool.qsa_compressed_k_buffer_pool[l][r_comp_slots], snap_128_comp[l])

    # Cross-restart fresh server reload from NVMe (multi-turn follow-up > 192 hits exact 192!)
    # Also drop a stale .tmp file to verify startup hygiene removes it
    stale_tmp = tmp_path / "okq2_cache" / ".okq2_stale_crash.tmp"
    stale_tmp.write_bytes(b"partial")
    qsa2, full2, mamba2, alloc2, r2t2, coord2 = _make_stack("nvme", cache_dir)
    assert not stale_tmp.exists()
    q_turn2 = prompt + [5001, 5002, 5003]
    matched2, r_locs2 = coord2.try_restore_prefix(q_turn2, row=3, mamba_pool_idx=torch.tensor(3), leave_last_token=True)
    assert matched2 == 192 and r_locs2 is not None and r_locs2.numel() == 192
    assert torch.equal(mamba2.mamba_cache.conv[0][:, 3], snap_192_conv)
    r_comp_slots2 = (r_locs2[0:192:cr] // cr).long()
    for l in range(L_qsa):
        assert torch.equal(qsa2.qsa_compressed_k_buffer_pool[l][r_comp_slots2], snap_192_comp[l])

    # Namespace isolation: different pcie_quant or model_id must miss cleanly
    _, _, _, _, _, coord_other = _make_stack("nvme", cache_dir, pcie_quant="none")
    assert coord_other.match_prefix(q_turn2, leave_last_token=True) is None
    assert len(coord_other.cache._foreign_nvme) >= 2  # tracked for bounded directory eviction

    # Corruption resilience: flip a JSON header byte on file 0 (header CRC32) and payload byte on file 1
    okq2_files = sorted((tmp_path / "okq2_cache").glob("*.okq2"))
    assert len(okq2_files) >= 2
    hdr_raw = bytearray(okq2_files[0].read_bytes())
    hdr_raw[24] ^= 0x01  # inside JSON header -> rejected at scan by header CRC32!
    okq2_files[0].write_bytes(bytes(hdr_raw))
    pay_raw = bytearray(okq2_files[1].read_bytes())
    pay_raw[-1] ^= 0xFF  # inside payload -> rejected at read by payload CRC32!
    okq2_files[1].write_bytes(bytes(pay_raw))
    _, _, _, alloc3, _, coord3 = _make_stack("nvme", cache_dir)
    assert not okq2_files[0].exists()  # corrupt header file unlinked on startup scan
    free_before = len(alloc3.free_pages)
    m_bad, l_bad = coord3.try_restore_prefix(q_turn2, row=4, mamba_pool_idx=torch.tensor(4), leave_last_token=True)
    assert m_bad == 0 and l_bad is None
    assert len(alloc3.free_pages) == free_before  # zero page leak on corruption!
    for c in (coord, coord2, coord_other, coord3):
        c.close()
