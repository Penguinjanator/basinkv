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
    with pytest.raises(ValueError, match="cache_mode"):
        parse_qsa_oasiskv_config('{"cache_mode": "nvme"}')
    with pytest.raises(ValueError, match="indexer_budget"):
        parse_qsa_oasiskv_config('{"resident_tokens": 1024}', compress_ratio=4, indexer_budget=2048)
    with pytest.raises(ValueError, match="divisible"):
        parse_qsa_oasiskv_config('{"resident_tokens": 4098}', compress_ratio=4, indexer_budget=2048)
    with pytest.raises(ValueError, match="Unknown"):
        parse_qsa_oasiskv_config('{"not_a_real_key": 123}')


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
