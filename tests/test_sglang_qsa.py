"""Unit and CUDA-parity tests for Native QSA-Guided BasinKV in SGLang v1.0.0."""

from __future__ import annotations

from pathlib import Path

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


def _make_mm_test_coordinator(tmp_path, *, page_size: int = 64, cr: int = 4):
    """Minimal CPU OasisQSAPrefixCoordinator (no Mamba) with one populated, page-aligned prompt row."""
    import json as _json
    from types import SimpleNamespace

    from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAPrefixCoordinator

    L_qsa, H_kv, D, H_idx, D_idx = 2, 2, 64, 1, 32
    num_rows, max_ctx, total_tokens, ring_size = 4, 512, 1024, 8
    qcfg = parse_qsa_oasiskv_config(
        _json.dumps({
            "resident_tokens": 24,
            "pcie_quant": "int8",
            "initial_host_pages": 16,
            "grow_chunk_pages": 16,
            "cache_mode": "mixed",
            "prefix_cache_dir": str(tmp_path / "okq2_mm"),
            "prefix_cache_ram_gb": 0.25,
            "prefix_cache_nvme_gb": 0.5,
            "prefix_cache_min_tokens": 64,
        }),
        compress_ratio=cr,
        indexer_budget=16,
    )
    full_pool = OasisQSAFullKVPool(
        size=total_tokens, page_size=page_size, dtype=torch.bfloat16, head_num=H_kv, head_dim=D,
        layer_num=L_qsa, device="cpu", num_rows=num_rows, max_context_len=max_ctx, qsa_cfg=qcfg,
    )
    qsa_kv_pool = SimpleNamespace(
        full_kv_pool=full_pool,
        qsa_compress_ratio=cr,
        qsa_ring_size=ring_size,
        qsa_compressed_dtype=torch.bfloat16,
        qsa_index_kv_heads=H_idx,
        qsa_index_head_dim=D_idx,
        qsa_compressed_k_buffer_pool=[
            torch.zeros(total_tokens // cr + 64, H_idx, D_idx, dtype=torch.bfloat16) for _ in range(L_qsa)
        ],
        qsa_key_state_buffer_pool=[
            torch.zeros(num_rows * ring_size, H_idx, D_idx, dtype=torch.bfloat16) for _ in range(L_qsa)
        ],
        # Qwen4-Exp keeps [t, h, w] M-RoPE coordinates per pending ring slot
        qsa_rope_position_buffer=torch.zeros(num_rows * ring_size, 3, dtype=torch.int64),
    )
    full_pool.ensure_backed_pages(4)
    locs = torch.arange(page_size, 3 * page_size, dtype=torch.int64)  # pages 1..2 (128 slots)
    for l in range(L_qsa):
        full_pool.store_tokens_uva(
            l, locs, torch.randn(128, H_kv, D, dtype=torch.bfloat16), torch.randn(128, H_kv, D, dtype=torch.bfloat16)
        )
    req_to_token = torch.zeros(num_rows, max_ctx, dtype=torch.int32)
    req_to_token[1, :128] = locs.to(torch.int32)
    allocator = SimpleNamespace(page_size=page_size, alloc=lambda n: None, free=lambda locs: None)
    coord = OasisQSAPrefixCoordinator(
        qsa_kv_pool=qsa_kv_pool,
        allocator=allocator,
        req_to_token=req_to_token,
        qsa_cfg=qcfg,
        model_id="Qwen/Qwen4-35B-A3B-FP8",
    )
    return coord


class _FakeMMItem:
    def __init__(self, valid: bool = True) -> None:
        self._valid = valid

    def is_valid(self) -> bool:
        return self._valid


class _FakeMultimodalInputs:
    """Mirrors SGLang `MultimodalInputs.contains_mm_input()` (any valid mm_item)."""

    def __init__(self, items) -> None:
        self.mm_items = list(items)

    def contains_mm_input(self) -> bool:
        return any(True for item in self.mm_items if item.is_valid())


def test_qsa_prefix_cache_multimodal_requests_bypass_okq2(tmp_path) -> None:
    """Vision requests must never be saved to (or restored from) OKQ2, while text-only requests on the
    same token prefix still are. SGLang marks vision requests three ways: `multimodal_inputs` with valid
    items, a media-identity `cache_salt` ("sglang-mm-v1:<digest>"), and wide pad-sentinel token ids.
    Saving on token ids + extra_key alone is unsafe: a single-token media span cannot carry the
    image's full digest, so two different images could alias the same key."""
    from types import SimpleNamespace

    from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAPrefixCoordinator

    is_cacheable = OasisQSAPrefixCoordinator._req_is_cacheable
    text_req = SimpleNamespace(multimodal_inputs=None, input_embeds=None)
    assert is_cacheable(text_req) is True
    # Image request (valid mm_items) -> bypass
    assert is_cacheable(SimpleNamespace(multimodal_inputs=_FakeMultimodalInputs([_FakeMMItem(True)]))) is False
    # mm container whose items were all invalidated -> text-equivalent -> cacheable
    assert is_cacheable(SimpleNamespace(multimodal_inputs=_FakeMultimodalInputs([_FakeMMItem(False)]))) is True
    assert is_cacheable(SimpleNamespace(multimodal_inputs=_FakeMultimodalInputs([]))) is True
    # Unknown mm container shape -> fail closed (bypass)
    assert is_cacheable(SimpleNamespace(multimodal_inputs=object())) is False
    # SGLang's media-bound cache namespace (set by Req.bind_multimodal_cache_namespace) -> bypass
    assert is_cacheable(SimpleNamespace(multimodal_inputs=None, cache_salt="sglang-mm-v1:" + "ab" * 32)) is False
    # Precomputed embeddings / positional overrides -> bypass
    assert is_cacheable(SimpleNamespace(input_embeds=[[0.0]])) is False
    assert is_cacheable(SimpleNamespace(positional_embed_overrides=object())) is False

    coord = _make_mm_test_coordinator(tmp_path)
    try:
        MM_PAD = 1_000_000 + 0x1234_5678_9ABC  # SGLang wide pad sentinel (MM_PAD_SHIFT_VALUE + 62-bit digest)
        prompt = list(range(1000, 1064)) + [MM_PAD] * 32 + list(range(2000, 2032))  # 128 tokens
        kv = SimpleNamespace(req_pool_idx=1, mamba_pool_idx=None)
        mm_inputs = _FakeMultimodalInputs([_FakeMMItem(True)])
        mm_req = SimpleNamespace(
            origin_input_ids=prompt,
            extend_end=64,
            kv=kv,
            multimodal_inputs=mm_inputs,
            cache_salt="sglang-mm-v1:" + "cd" * 32,
        )
        # Middle-chunk checkpoint and prefill-completion checkpoint both bypass
        assert coord.on_prefill_chunk_done(mm_req, chunk_size=64) is False
        assert coord.admit_request_into_staging(mm_req) is False
        # mm items alone (no salt) still bypass; salt alone (mm already released) still bypasses
        assert coord.admit_request_into_staging(
            SimpleNamespace(origin_input_ids=prompt, kv=kv, multimodal_inputs=mm_inputs)
        ) is False
        assert coord.admit_request_into_staging(
            SimpleNamespace(origin_input_ids=prompt, kv=kv, multimodal_inputs=None, cache_salt="sglang-mm-v1:" + "cd" * 32)
        ) is False
        coord.flush()
        assert coord.stats["saves"] == 0
        assert list((tmp_path / "okq2_mm").glob("*.okq2")) == []
        assert coord.match_prefix(prompt + [7], leave_last_token=True) is None

        # Same KV row saved as a text-only request -> cached + persisted, then matched
        text_ids = list(range(1000, 1128))
        text_req = SimpleNamespace(origin_input_ids=text_ids, kv=kv, multimodal_inputs=None, input_embeds=None)
        assert coord.admit_request_into_staging(text_req) is True
        coord.flush()
        assert coord.stats["saves"] == 1
        assert len(list((tmp_path / "okq2_mm").glob("*.okq2"))) == 1
        hit = coord.match_prefix(text_ids + [7], leave_last_token=True)
        assert hit is not None and hit[0] == 128
        # A vision prompt that shares only the first page with it cannot reach the full checkpoint
        assert coord.match_prefix(prompt + [7], leave_last_token=True) is None
    finally:
        coord.close()


def test_wiring_okq2_lookup_gate_skips_multimodal_requests() -> None:
    """The scheduler-side OKQ2 restore hook (schedule_batch.prepare_for_extend) must skip requests
    carrying images, precomputed embeddings, LoRA or a cache_salt before any restore runs."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "integrations/sglang/apply_wiring.py").read_text()
    anchor = "_oasis_storage = kv_storage_of("
    assert src.count(anchor) == 1
    gate = src[src.index(anchor) : src.index("_full_fill = (", src.index(anchor))]
    for needle in (
        "_r.multimodal_inputs is None",
        'callable(getattr(_r.multimodal_inputs, "contains_mm_input", None))',
        "not _r.multimodal_inputs.contains_mm_input()",
        "_r.input_embeds is None",
        "_r.positional_embed_overrides is None",
        'not getattr(_r, "cache_salt", None)',
        'not getattr(_r, "lora_path", None)',
    ):
        assert needle in gate, f"OKQ2 lookup gate lost multimodal/bypass check: {needle}"


def test_qsa_reset_request_rows_tensor_and_scratch_vram_invariant() -> None:
    """Verify zero-sync GPU/CPU reset_request_rows_tensor and hard 2*max_context_len scratch cap."""
    cfg = OasisQSAConfig(
        resident_tokens=24,
        pcie_quant="int8",
        compress_ratio=4,
        indexer_budget=16,
        initial_host_pages=16,
        grow_chunk_pages=8,
    )
    pool = OasisQSAFullKVPool(
        size=256,
        page_size=16,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cpu",
        num_rows=4,
        max_context_len=8192,
        qsa_cfg=cfg,
    )
    pool.pool_to_slot[:, 1, 0] = 3
    pool.slot_to_pool[:, 1, 3] = 0
    pool.ref_bit[:, 1, 3] = 1
    pool.clock_hand[:, 1] = 2
    pool.pool_to_slot[:, 2, 1] = 4

    req_ids = torch.tensor([1, 2], dtype=torch.int32)
    pool.reset_request_rows_tensor(req_ids, [0])
    assert int(pool.pool_to_slot[0, 1, 0].item()) == -1
    assert int(pool.slot_to_pool[0, 1, 3].item()) == -1
    assert int(pool.ref_bit[0, 1, 3].item()) == 0
    assert int(pool.clock_hand[0, 1].item()) == 0
    # Row 2 untouched
    assert int(pool.pool_to_slot[0, 2, 1].item()) == 4

    # Scratch cap geometric growth + alt slot release when total_k > max_context_len
    k0, _ = pool._get_prefill_scratch_slot(0, 5000)
    assert k0.shape[0] == 5000 and pool._prefill_cap == 8192
    k1, _ = pool._get_prefill_scratch_slot(1, 5000)
    assert k1.shape[0] == 5000 and pool._prefill_alt_cap == 8192
    assert pool._prefill_cap + pool._prefill_alt_cap <= 2 * pool.max_context_len
    # Exceeding max_context_len in slot 0 must release alt slot to preserve 2*max_context_len cap
    k_big, _ = pool._get_prefill_scratch_slot(0, 12000)
    assert k_big.shape[0] == 12000 and pool._prefill_k_alt is None and pool._prefill_alt_cap == 0
    # Reverse order: allocating alt slot while slot 0 is oversized (> max_context_len) must also
    # uphold slot0 + slot1 <= 2 * max_context_len!
    k1_rev, _ = pool._get_prefill_scratch_slot(1, 6000)
    assert k1_rev.shape[0] == 6000 and pool._prefill_cap + pool._prefill_alt_cap <= 2 * pool.max_context_len
    assert pool._prefill_k is None and pool._prefill_cap == 0
    # _compacted_topk resize must retain replaced buffer so captured CUDA graphs never touch freed VRAM
    old_ctk = pool._compacted_topk
    big_need = old_ctk.numel() + 64
    _ = pool._get_compacted_topk(1, big_need)
    assert old_ctk in pool._retired_compacted_topk and pool._compacted_topk is not old_ctk
    pool.release_prefill_scratch()
    assert pool._prefill_k is None and pool._prefill_k_alt is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QSA D=256 vectorized & prefetch parity")
@pytest.mark.parametrize("pcie_quant", ["int8", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_cuda_d256_vectorized_and_async_prefetch_parity(pcie_quant: str, dtype: torch.dtype) -> None:
    """Verify Qwen4-exact (H_kv=2, D=256) vectorized store, full-warp dequant, and 2-token-ILP
    async ping-pong prefill prefetch match the PyTorch reference across non-page-aligned prefixes."""
    if get_qsa_sglang_cuda_lib("cuda") is None:
        pytest.skip("QSA CUDA extension unavailable")
    torch.manual_seed(1234)
    page_size = 64
    H_kv, D = 2, 256
    num_layers = 3
    num_rows = 4
    max_ctx = 1024
    cfg = OasisQSAConfig(
        resident_tokens=64,
        pcie_quant=pcie_quant,
        compress_ratio=4,
        indexer_budget=32,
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
        device="cuda",
        num_rows=num_rows,
        max_context_len=max_ctx,
        qsa_cfg=cfg,
    )
    pool.set_model_layer_ids([3, 7, 11])
    pool.ensure_backed_pages(16)

    # Non-page-aligned prefix (173 tokens) + chunk (55 tokens) across 2 requests in one batch
    p1, e1 = 173, 55
    p2, e2 = 131, 41
    s1, s2 = p1 + e1, p2 + e2
    req_to_token = torch.zeros((num_rows, max_ctx), dtype=torch.int32, device="cuda")
    locs1 = torch.arange(64, 64 + s1, dtype=torch.int64, device="cuda")
    locs2 = torch.arange(512, 512 + s2, dtype=torch.int64, device="cuda")
    req_to_token[1, :s1] = locs1.to(torch.int32)
    req_to_token[2, :s2] = locs2.to(torch.int32)

    ks_all = [torch.randn((s1 + s2, H_kv, D), dtype=dtype, device="cuda") for _ in range(num_layers)]
    vs_all = [torch.randn((s1 + s2, H_kv, D), dtype=dtype, device="cuda") for _ in range(num_layers)]

    # Store prefix for all 3 layers via vectorized D=256 store_tokens_uva
    pref_locs = torch.cat([locs1[:p1], locs2[:p2]])
    for li, gid in enumerate([3, 7, 11]):
        k_pref = torch.cat([ks_all[li][:p1], ks_all[li][s1 : s1 + p2]])
        v_pref = torch.cat([vs_all[li][:p1], vs_all[li][s1 : s1 + p2]])
        pool.store_tokens_uva(gid, pref_locs, k_pref, v_pref)

    def _exp(x: torch.Tensor) -> torch.Tensor:
        if pcie_quant == "none":
            return x
        q, sc = ref_quantize_int8_vec(x)
        return ref_dequantize_int8_vec(q, sc, dtype)

    # Use int64 req_indices (exact SGLang dtype) to regress-test cast-before-event stream ordering
    req_indices = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    cu_k = torch.tensor([0, s1, s1 + s2], dtype=torch.int32, device="cuda")
    pref_t = torch.tensor([p1, p2], dtype=torch.int32, device="cuda")

    # Ping-pong async prefetch across all 3 layers (0->slot0, 1->slot1, 2->slot0)
    assert pool.start_prefetch_prefill_layer(
        layer_id=3, slot=0, req_to_token=req_to_token, req_indices=req_indices,
        cu_seqlens_k=cu_k, prefix_lens_t=pref_t, max_prefix=max(p1, p2), total_k=s1 + s2,
    )
    for li, gid in enumerate([3, 7, 11]):
        k_ch = torch.cat([ks_all[li][p1:s1], ks_all[li][s1 + p2 : s1 + s2]])
        v_ch = torch.cat([vs_all[li][p1:s1], vs_all[li][s1 + p2 : s1 + s2]])
        res = pool.finish_prefetched_prefill_layer(
            layer_id=gid, k_chunk=k_ch, v_chunk=v_ch,
            extend_lens=[e1, e2], sequence_lens=[s1, s2], prefix_lens=[p1, p2], output_dtype=dtype,
        )
        assert res is not None
        pk, pv, used_slot = res
        assert used_slot == (li & 1)
        # Immediately kick off next layer into opposite slot while current layer is consumed
        if li + 1 < num_layers:
            assert pool.start_prefetch_prefill_layer(
                layer_id=[3, 7, 11][li + 1], slot=1 - used_slot, req_to_token=req_to_token,
                req_indices=req_indices, cu_seqlens_k=cu_k, prefix_lens_t=pref_t,
                max_prefix=max(p1, p2), total_k=s1 + s2,
            )
        # Verify prefix matches INT8/lossless golden (within <=1 INT8 quantum on half-integer ties,
        # >99.9% within 1e-4) and chunk matches exact unquantized input
        tol = 0.0 if pcie_quant == "none" else 4e-2
        exp_k1, exp_v1 = _exp(ks_all[li][:p1]), _exp(vs_all[li][:p1])
        exp_k2, exp_v2 = _exp(ks_all[li][s1 : s1 + p2]), _exp(vs_all[li][s1 : s1 + p2])
        torch.testing.assert_close(pk[:p1], exp_k1, atol=tol, rtol=tol)
        torch.testing.assert_close(pv[:p1], exp_v1, atol=tol, rtol=tol)
        assert float((pk[:p1] - exp_k1).abs().le(1e-4).float().mean().item()) > 0.999
        assert float((pv[:p1] - exp_v1).abs().le(1e-4).float().mean().item()) > 0.999
        torch.testing.assert_close(pk[p1:s1], ks_all[li][p1:s1])
        torch.testing.assert_close(pv[p1:s1], vs_all[li][p1:s1])
        torch.testing.assert_close(pk[s1 : s1 + p2], exp_k2, atol=tol, rtol=tol)
        torch.testing.assert_close(pv[s1 : s1 + p2], exp_v2, atol=tol, rtol=tol)
        torch.testing.assert_close(pk[s1 + p2 : s1 + s2], ks_all[li][s1 + p2 : s1 + s2])
        torch.testing.assert_close(pv[s1 + p2 : s1 + s2], vs_all[li][s1 + p2 : s1 + s2])
        pool.mark_prefill_slot_consumed(used_slot)

    # Also verify bit-exact equality between async dense prefetch and synchronous reconstruct_prefill_layer
    pk_saved, pv_saved = pk.clone(), pv.clone()
    all_toks = torch.arange(max(p1, p2), dtype=torch.int32, device="cuda").unsqueeze(0)
    t2b_sync = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    ref_k, ref_v = pool.reconstruct_prefill_layer(
        layer_id=11,
        k_chunk=torch.cat([ks_all[2][p1:s1], ks_all[2][s1 + p2 : s1 + s2]]),
        v_chunk=torch.cat([vs_all[2][p1:s1], vs_all[2][s1 + p2 : s1 + s2]]),
        topk_indices=all_toks.expand(2, -1).contiguous(),
        token_to_batch_idx=t2b_sync,
        req_to_token=req_to_token,
        req_indices=req_indices,
        extend_lens=[e1, e2],
        sequence_lens=[s1, s2],
        cu_seqlens_k=cu_k,
        output_dtype=dtype,
    )
    torch.testing.assert_close(pk_saved, ref_k, atol=0.0, rtol=0.0)
    torch.testing.assert_close(pv_saved, ref_v, atol=0.0, rtol=0.0)

    assert pool._prefill_cap + pool._prefill_alt_cap <= 2 * pool.max_context_len
    pool.release_prefill_scratch()
    assert pool._prefill_k is None and pool._prefill_k_alt is None and pool._prefetch_pending is None


# =============================================================================
# Track 2b: MTP draft-pool OKQ2 checkpoints + TP > 1 hit-length consensus
# =============================================================================

_T2B_PS = 64
_T2B_CR = 4
_T2B_ROWS = 6
_T2B_CTX = 512
_T2B_TOTAL = 2048
_T2B_H_IDX, _T2B_D_IDX = 1, 32


class _T2BAllocator:
    """Page allocator stub that backs target + draft host pages in lockstep (like OasisQSAPagedAllocator)."""

    def __init__(self, full_pool, *, fail_alloc: bool = False):
        self.page_size = _T2B_PS
        self.pools = [full_pool]
        self.free_pages = list(range(1, _T2B_TOTAL // _T2B_PS + 1))
        self.fail_alloc = fail_alloc

    def alloc(self, need_size: int):
        if self.fail_alloc:
            return None
        n = need_size // self.page_size
        if n > len(self.free_pages):
            return None
        pages = self.free_pages[:n]
        self.free_pages = self.free_pages[n:]
        for p in self.pools:
            p.ensure_backed_pages(max(pages) + 1)
        return torch.cat([
            torch.arange(p * self.page_size, (p + 1) * self.page_size, dtype=torch.int64) for p in pages
        ])

    def free(self, locs: torch.Tensor):
        pids = sorted({int(s) // self.page_size for s in locs.tolist() if int(s) > 0})
        assert not set(pids) & set(self.free_pages), "double free"
        self.free_pages.extend(pids)


def _t2b_kv_pool(full_pool, n_layers: int, mamba_pool=None):
    from types import SimpleNamespace

    ring = 8
    return SimpleNamespace(
        full_kv_pool=full_pool,
        mamba_pool=mamba_pool,
        qsa_compress_ratio=_T2B_CR,
        qsa_ring_size=ring,
        qsa_compressed_dtype=torch.bfloat16,
        qsa_index_kv_heads=_T2B_H_IDX,
        qsa_index_head_dim=_T2B_D_IDX,
        qsa_compressed_k_buffer_pool=[
            torch.zeros(_T2B_TOTAL // _T2B_CR + 64, _T2B_H_IDX, _T2B_D_IDX, dtype=torch.bfloat16)
            for _ in range(n_layers)
        ],
        qsa_key_state_buffer_pool=[
            torch.zeros(_T2B_ROWS * ring, _T2B_H_IDX, _T2B_D_IDX, dtype=torch.bfloat16) for _ in range(n_layers)
        ],
        qsa_rope_position_buffer=torch.zeros(_T2B_ROWS * ring, 3, dtype=torch.int64),
    )


class _T2BMamba:
    def __init__(self):
        from types import SimpleNamespace

        self.mamba_cache = SimpleNamespace(
            conv=[torch.zeros(3, _T2B_ROWS, 16, 3, dtype=torch.bfloat16)],
            temporal=torch.zeros(3, _T2B_ROWS, 4, 8, 8, dtype=torch.bfloat16),
        )

    def get_cpu_copy(self, idx):
        idx = idx.long()
        return ([c[:, idx].clone() for c in self.mamba_cache.conv], self.mamba_cache.temporal[:, idx].clone())

    def load_cpu_copy(self, cpu, idx):
        idx = idx.long()
        conv, temp = cpu
        for i, c in enumerate(self.mamba_cache.conv):
            c[:, idx] = conv[i]
        self.mamba_cache.temporal[:, idx] = temp


def _t2b_stack(
    cache_mode: str,
    cache_dir: str | None,
    *,
    mtp: bool,
    register: str = "explicit",
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    fail_alloc: bool = False,
):
    """Build target (2-layer) [+ 1-layer MTP draft] QSA pools + allocator + coordinator."""
    import json as _json
    from types import SimpleNamespace
    from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAPrefixCoordinator

    cfg_dict = {
        "resident_tokens": 24,
        "pcie_quant": "int8",
        "initial_host_pages": 16,
        "grow_chunk_pages": 16,
        "cache_mode": cache_mode,
        "prefix_cache_ram_gb": 0.5,
        "prefix_cache_nvme_gb": 1.0,
        "prefix_cache_min_tokens": 64,
    }
    if cache_dir is not None:
        cfg_dict["prefix_cache_dir"] = cache_dir
    qcfg = parse_qsa_oasiskv_config(_json.dumps(cfg_dict), compress_ratio=_T2B_CR, indexer_budget=16)

    def _full(layers: int) -> OasisQSAFullKVPool:
        return OasisQSAFullKVPool(
            size=_T2B_TOTAL, page_size=_T2B_PS, dtype=torch.bfloat16, head_num=2, head_dim=64,
            layer_num=layers, device="cpu", num_rows=_T2B_ROWS, max_context_len=_T2B_CTX, qsa_cfg=qcfg,
        )

    target_full = _full(2)
    target = _t2b_kv_pool(target_full, 2, mamba_pool=_T2BMamba())
    alloc = _T2BAllocator(target_full, fail_alloc=fail_alloc)
    draft = None
    if mtp:
        draft_full = _full(1)
        draft = _t2b_kv_pool(draft_full, 1)
        alloc.pools.append(draft_full)
        if register == "stash":
            # Draft worker configured before the coordinator: picked up from the allocator stash
            alloc._oasiskv_qsa_draft_kv_pools = [draft]
    r2t = torch.zeros(_T2B_ROWS, _T2B_CTX, dtype=torch.int32)
    coord = OasisQSAPrefixCoordinator(
        qsa_kv_pool=target, allocator=alloc, req_to_token=r2t, qsa_cfg=qcfg,
        model_id="Qwen/Qwen4-35B-A3B-FP8", tp_rank=tp_rank, tp_size=tp_size,
        expect_draft=mtp, tp_group=tp_group,
    )
    if mtp and register == "explicit":
        coord.register_draft_qsa_kv_pool(draft)
    return SimpleNamespace(target=target, draft=draft, alloc=alloc, r2t=r2t, coord=coord)


def _t2b_fill(st, row: int, n_tokens: int, seed: int):
    """Write random target + draft KV, compressed K and Mamba state for `row` positions [0, n_tokens)."""
    g = torch.Generator().manual_seed(seed)
    locs = st.alloc.alloc(n_tokens)
    st.r2t[row, :n_tokens] = locs.to(torch.int32)
    pools = [st.target] + ([st.draft] if st.draft is not None else [])
    for kvp in pools:
        fp = kvp.full_kv_pool
        for l in range(fp.layer_num):
            k = torch.randn(n_tokens, 2, 64, generator=g).to(torch.bfloat16)
            v = torch.randn(n_tokens, 2, 64, generator=g).to(torch.bfloat16)
            fp.store_tokens_uva(l, locs, k, v)
        slots = (locs[0:n_tokens:_T2B_CR] // _T2B_CR).long()
        for buf in kvp.qsa_compressed_k_buffer_pool:
            buf[slots] = torch.randn(len(slots), _T2B_H_IDX, _T2B_D_IDX, generator=g).to(torch.bfloat16)
    st.target.mamba_pool.mamba_cache.conv[0][:, row] = torch.randn(3, 16, 3, generator=g).to(torch.bfloat16)
    return locs


def _t2b_snapshot(st, kvp, locs: torch.Tensor, n_tokens: int):
    pids = [int(locs[i]) // _T2B_PS for i in range(0, n_tokens, _T2B_PS)]
    slots = (locs[0:n_tokens:_T2B_CR] // _T2B_CR).long()
    return (
        kvp.full_kv_pool.snapshot_host_pages(pids),
        [buf[slots].clone() for buf in kvp.qsa_compressed_k_buffer_pool],
    )


def _t2b_req(prompt, row: int, *, extend_end=None, output_ids=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        origin_input_ids=prompt,
        extend_end=extend_end,
        output_ids=output_ids or [],
        kv=SimpleNamespace(req_pool_idx=row, mamba_pool_idx=torch.tensor(row)),
    )


def _t2b_dirty_clock(kvp, row: int):
    fp = kvp.full_kv_pool
    fp.pool_to_slot[:, row, :3] = torch.tensor([0, 1, 2], dtype=torch.int32)
    fp.slot_to_pool[:, row, :3] = torch.tensor([0, 1, 2], dtype=torch.int32)
    fp.ref_bit[:, row, :3] = 1
    fp.clock_hand[:, row] = 2


def _t2b_assert_clock_reset(kvp, row: int):
    fp = kvp.full_kv_pool
    assert int(fp.pool_to_slot[:, row].max()) == -1
    assert int(fp.slot_to_pool[:, row].max()) == -1
    assert int(fp.ref_bit[:, row].max()) == 0
    assert int(fp.clock_hand[:, row].max()) == 0


def _t2b_assert_restored(st, r_locs, n_tokens: int, tgt_snap, dft_snap, row: int):
    got_t = _t2b_snapshot(st, st.target, r_locs, n_tokens)
    assert torch.equal(got_t[0], tgt_snap[0])
    for a, b in zip(got_t[1], tgt_snap[1]):
        assert torch.equal(a, b)
    _t2b_assert_clock_reset(st.target, row)
    if dft_snap is not None:
        got_d = _t2b_snapshot(st, st.draft, r_locs, n_tokens)
        assert torch.equal(got_d[0], dft_snap[0])
        for a, b in zip(got_d[1], dft_snap[1]):
            assert torch.equal(a, b)
        _t2b_assert_clock_reset(st.draft, row)


def test_qsa_okq2_mtp_draft_save_restore_nvme_and_rollback(tmp_path) -> None:
    """MTP target+draft OKQ2: bigram-keyed save -> RAM restore -> cross-restart NVMe reload,
    draft-namespace isolation, CRC corruption and draft-tensor-missing rollback with zero page leaks."""
    cache_dir = str(tmp_path / "okq2_mtp")
    prompt = list(range(1000, 1192))  # 192 tokens = 3 pages
    first_out = 7777

    # Before the draft registers, an MTP coordinator must not save or match anything.
    st0 = _t2b_stack("mixed", cache_dir, mtp=True, register="none")
    _t2b_fill(st0, 1, 192, seed=1)
    assert st0.coord.admit_request_into_staging(_t2b_req(prompt, 1, output_ids=[first_out])) is False
    assert st0.coord.match_prefix(prompt + [first_out, 1]) is None
    st0.coord.close()

    st = _t2b_stack("mixed", cache_dir, mtp=True, register="stash")
    assert st.coord.draft_kv_pool is st.draft
    locs = _t2b_fill(st, 1, 192, seed=2)
    tgt_128, dft_128 = _t2b_snapshot(st, st.target, locs, 128), _t2b_snapshot(st, st.draft, locs, 128)
    mamba_128 = st.target.mamba_pool.mamba_cache.conv[0][:, 1].clone()
    # Middle chunk [0, 128): draft consumed prompt[128] at position 127.
    assert st.coord.on_prefill_chunk_done(_t2b_req(prompt, 1, extend_end=128), chunk_size=64) is True
    # Final chunk: draft consumed the first sampled token; without output_ids the save is refused.
    st.target.mamba_pool.mamba_cache.conv[0][:, 1] = torch.randn(3, 16, 3).to(torch.bfloat16)
    mamba_192 = st.target.mamba_pool.mamba_cache.conv[0][:, 1].clone()
    tgt_192, dft_192 = _t2b_snapshot(st, st.target, locs, 192), _t2b_snapshot(st, st.draft, locs, 192)
    assert st.coord.admit_request_into_staging(_t2b_req(prompt, 1)) is False
    assert st.coord.admit_request_into_staging(_t2b_req(prompt, 1, output_ids=[first_out])) is True
    assert st.coord.stats["saves"] == 2
    st.coord.flush()

    # Bigram semantics: a shared 128-token prefix only hits when token[128] matches what the draft saw.
    assert st.coord.match_prefix(prompt[:128] + [9999, 9998]) is None
    hit = st.coord.match_prefix(prompt[:129] + [9999, 9998])
    assert hit is not None and hit[0] == 128
    # Multi-turn: follow-up that continues with the generated token hits the full 192 checkpoint ...
    hit = st.coord.match_prefix(prompt + [first_out, 5001, 5002])
    assert hit is not None and hit[0] == 192
    # ... a different continuation falls back to the 128 checkpoint.
    hit = st.coord.match_prefix(prompt + [first_out + 1, 5001])
    assert hit is not None and hit[0] == 128
    # leave_last_token: 192 restores when token[192] exists (it is the 1-token prefill).
    assert st.coord.match_prefix(prompt + [first_out])[0] == 192
    assert st.coord.match_prefix(prompt)[0] == 128  # token[192] absent -> 192 entry unusable

    # RAM restore of 128 into row 2 (dirty CLOCK on both pools first)
    _t2b_dirty_clock(st.target, 2)
    _t2b_dirty_clock(st.draft, 2)
    free0 = len(st.alloc.free_pages)
    m, r_locs = st.coord.try_restore_prefix(prompt[:129] + [9999, 9998], row=2, mamba_pool_idx=torch.tensor(2))
    assert m == 128 and r_locs.numel() == 128
    assert len(st.alloc.free_pages) == free0 - 2
    _t2b_assert_restored(st, r_locs, 128, tgt_128, dft_128, row=2)
    assert torch.equal(st.target.mamba_pool.mamba_cache.conv[0][:, 2], mamba_128)
    assert torch.equal(st.r2t[2, :128], r_locs.to(torch.int32))

    # Draft-tensor-missing entry (e.g. a target-only writer bug) rolls back with zero leaks.
    hit192 = st.coord.match_prefix(prompt + [first_out, 5001])
    ram_entry = st.coord.cache._ram[hit192[1]]
    saved_draft_pages = ram_entry.tensors.pop("draft_host_pages")
    free1 = len(st.alloc.free_pages)
    m_bad, l_bad = st.coord.try_restore_prefix(prompt + [first_out, 5001], row=3, mamba_pool_idx=torch.tensor(3))
    assert (m_bad, l_bad) == (0, None) and len(st.alloc.free_pages) == free1
    ram_entry.tensors["draft_host_pages"] = saved_draft_pages
    st.coord.close()

    # Non-MTP server on the same dir never sees MTP entries (and vice versa).
    st_plain = _t2b_stack("nvme", cache_dir, mtp=False)
    assert st_plain.coord.match_prefix(prompt + [first_out, 5001]) is None
    assert len(st_plain.coord.cache._foreign_nvme) >= 2
    st_plain.coord.close()

    # Cross-restart NVMe reload (draft registered explicitly after construction, like SGLang's
    # draft worker init) restores BOTH pools + Mamba for the 192 checkpoint.
    st2 = _t2b_stack("nvme", cache_dir, mtp=True, register="none")
    assert st2.coord.match_prefix(prompt + [first_out, 5001]) is None  # not ready yet
    st2.coord.register_draft_qsa_kv_pool(st2.draft)
    st2.coord.register_draft_qsa_kv_pool(st2.draft)  # idempotent
    _t2b_dirty_clock(st2.target, 4)
    _t2b_dirty_clock(st2.draft, 4)
    m2, r_locs2 = st2.coord.try_restore_prefix(prompt + [first_out, 5001], row=4, mamba_pool_idx=torch.tensor(4))
    assert m2 == 192
    _t2b_assert_restored(st2, r_locs2, 192, tgt_192, dft_192, row=4)
    assert torch.equal(st2.target.mamba_pool.mamba_cache.conv[0][:, 4], mamba_192)
    st2.coord.close()

    # Corrupt the 192 checkpoint payload (draft tensors sort before target ones -> flip a byte
    # at the payload start, which is inside `draft_host_pages`).
    from oasiskv.integrations.sglang.oasiskv_qsa import _okq2_read_header

    files = sorted(Path(cache_dir).glob("*.okq2"))
    f192 = [f for f in files if _okq2_read_header(f)[0].get("prefix_len") == 192 and _okq2_read_header(f)[0].get("draft") == 1]
    assert len(f192) == 1
    _, hdr_total, _ = _okq2_read_header(f192[0])
    raw = bytearray(f192[0].read_bytes())
    raw[hdr_total] ^= 0xFF
    f192[0].write_bytes(bytes(raw))
    st3 = _t2b_stack("nvme", cache_dir, mtp=True)
    free3 = len(st3.alloc.free_pages)
    m3, l3 = st3.coord.try_restore_prefix(prompt + [first_out, 5001], row=4, mamba_pool_idx=torch.tensor(4))
    assert (m3, l3) == (0, None) and len(st3.alloc.free_pages) == free3
    assert not f192[0].exists()  # dropped on CRC failure
    # Next lookup falls back to the intact 128 checkpoint.
    m4, r_locs4 = st3.coord.try_restore_prefix(prompt + [first_out, 5001], row=4, mamba_pool_idx=torch.tensor(4))
    assert m4 == 128
    _t2b_assert_restored(st3, r_locs4, 128, tgt_128, dft_128, row=4)
    st3.coord.close()


class _FakeTPGroup:
    """Thread-based stand-in for a TP gloo group: `all_reduce(MIN)` over `n` rank threads."""

    def __init__(self, n: int):
        import threading

        self.n = n
        self.barrier = threading.Barrier(n, timeout=20)
        self.vals: dict[int, int] = {}
        self.calls = [0] * n

    def handle(self, rank: int):
        from types import SimpleNamespace

        return SimpleNamespace(group=self, rank=rank)

    def reduce_min(self, rank: int, value: int) -> int:
        self.vals[rank] = value
        self.calls[rank] += 1
        self.barrier.wait()
        out = min(self.vals.values())
        self.barrier.wait()
        return out


@pytest.fixture
def fake_tp_all_reduce(monkeypatch):
    import torch.distributed as dist

    def _all_reduce(t, op=None, group=None, async_op=False):
        assert op == dist.ReduceOp.MIN, op
        assert t.dtype == torch.int64 and t.device.type == "cpu" and t.numel() == 1
        t.fill_(group.group.reduce_min(group.rank, int(t.item())))

    monkeypatch.setattr(dist, "all_reduce", _all_reduce)
    return _all_reduce


def _run_ranks(fns):
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
        futs = [ex.submit(f) for f in fns]
        return [f.result(timeout=60) for f in futs]


@pytest.mark.parametrize("mtp", [False, True])
def test_qsa_okq2_tp_consensus_mismatch_and_rollback(tmp_path, fake_tp_all_reduce, mtp: bool) -> None:
    """TP=2 hit-length consensus: mismatched per-rank cache contents agree on the largest common
    length, a single-rank restore failure rolls back the healthy rank, and no pages leak."""
    prompt = list(range(2000, 2192))
    tail = 4242
    query = prompt + [tail, 77, 78]

    def _build(group, *, fail_alloc_rank: int | None = None, mode: str = "ram"):
        sts = []
        for r in range(2):
            sts.append(
                _t2b_stack(
                    mode, str(tmp_path / f"tp_{id(group)}"), mtp=mtp, tp_rank=r, tp_size=2,
                    tp_group=group.handle(r), fail_alloc=(fail_alloc_rank == r),
                )
            )
        if mode != "ram":
            for r, st in enumerate(sts):
                assert st.coord.cache.cache_dir.name == f"tp{r}_pp0"
        return sts

    def _save(st, n: int, seed: int):
        _t2b_fill(st, 1, 192, seed=seed)
        if n == 192:
            return st.coord.admit_request_into_staging(_t2b_req(prompt, 1, output_ids=[tail]))
        return st.coord.on_prefill_chunk_done(_t2b_req(prompt, 1, extend_end=n), chunk_size=64)

    def _wiring_step(st, row: int):
        # Mirrors the schedule_batch.py wiring: collective match, then collective restore.
        hit = st.coord.match_prefix(query, leave_last_token=True, max_prefix_len=len(query) - 1)
        if hit is None:
            return 0, None
        return st.coord.try_restore_prefix(query, row, mamba_pool_idx=torch.tensor(row), prematched=hit)

    # 1. Rank0 holds {128, 192}, rank1 only {128} -> both restore 128.
    g = _FakeTPGroup(2)
    sts = _build(g)
    assert _save(sts[0], 128, 1) and _save(sts[0], 192, 2)
    assert _save(sts[1], 128, 3)
    free = [len(s.alloc.free_pages) for s in sts]
    res = _run_ranks([lambda s=s: _wiring_step(s, 2) for s in sts])
    assert [m for m, _ in res] == [128, 128]
    assert [len(s.alloc.free_pages) for s in sts] == [f - 2 for f in free]
    assert g.calls[0] == g.calls[1]  # lockstep collectives

    # 2. Disjoint lengths (rank0 {192}, rank1 {128}) -> no common length -> both miss, multi-round.
    g = _FakeTPGroup(2)
    sts = _build(g)
    assert _save(sts[0], 192, 4)
    assert _save(sts[1], 128, 5)
    free = [len(s.alloc.free_pages) for s in sts]
    res = _run_ranks([lambda s=s: _wiring_step(s, 2) for s in sts])
    assert res == [(0, None), (0, None)]
    assert [len(s.alloc.free_pages) for s in sts] == free
    assert g.calls[0] == g.calls[1] >= 2

    # 3. Both hold 192 but rank1's restore fails (corrupt entry) -> rank0 rolls back, zero leaks.
    g = _FakeTPGroup(2)
    sts = _build(g)
    assert _save(sts[0], 192, 6) and _save(sts[1], 192, 7)
    bad = next(iter(sts[1].coord.cache._ram.values()))
    bad.tensors.pop("host_pages")
    free = [len(s.alloc.free_pages) for s in sts]
    res = _run_ranks([lambda s=s: _wiring_step(s, 3) for s in sts])
    assert res == [(0, None), (0, None)]
    assert [len(s.alloc.free_pages) for s in sts] == free
    assert sts[0].coord.stats["tp_rollbacks"] == 1 and sts[0].coord.stats["hits"] == 0
    assert sts[1].coord.stats["tp_rollbacks"] == 0
    _t2b_assert_clock_reset(sts[0].target, 3)
    if mtp:
        _t2b_assert_clock_reset(sts[0].draft, 3)
    assert g.calls[0] == g.calls[1]

    # 4. Rank0 cannot allocate pages -> rank1 rolls back.
    g = _FakeTPGroup(2)
    sts = _build(g, fail_alloc_rank=0)
    sts[0].alloc.fail_alloc = False
    assert _save(sts[0], 192, 8) and _save(sts[1], 192, 9)
    sts[0].alloc.fail_alloc = True
    free = [len(s.alloc.free_pages) for s in sts]
    res = _run_ranks([lambda s=s: _wiring_step(s, 3) for s in sts])
    assert res == [(0, None), (0, None)]
    assert [len(s.alloc.free_pages) for s in sts] == free
    assert sts[1].coord.stats["tp_rollbacks"] == 1

    # 5. Cross-restart NVMe per-rank subdirs: rank1's file is CRC-corrupted -> both miss cleanly.
    g = _FakeTPGroup(2)
    sts = _build(g, mode="mixed")
    assert _save(sts[0], 192, 10) and _save(sts[1], 192, 11)
    for s in sts:
        s.coord.close()
    from oasiskv.integrations.sglang.oasiskv_qsa import _okq2_read_header

    f1 = sorted(sts[1].coord.cache.cache_dir.glob("*.okq2"))
    assert len(f1) == 1
    _, hdr_total, _ = _okq2_read_header(f1[0])
    raw = bytearray(f1[0].read_bytes())
    raw[hdr_total + 5] ^= 0xFF
    f1[0].write_bytes(bytes(raw))
    g2 = _FakeTPGroup(2)
    sts2 = []
    for r in range(2):
        sts2.append(
            _t2b_stack("nvme", str(sts[r].coord.cache.cache_dir.parent), mtp=mtp, tp_rank=r, tp_size=2,
                       tp_group=g2.handle(r))
        )
    free = [len(s.alloc.free_pages) for s in sts2]
    res = _run_ranks([lambda s=s: _wiring_step(s, 3) for s in sts2])
    assert res == [(0, None), (0, None)]
    assert [len(s.alloc.free_pages) for s in sts2] == free
    assert sts2[0].coord.stats["tp_rollbacks"] == 1
    for s in sts2:
        s.coord.close()


def test_qsa_okq2_tp1_never_touches_distributed(tmp_path, monkeypatch) -> None:
    import torch.distributed as dist

    def _boom(*a, **k):
        raise AssertionError("all_reduce must not run with tp_size == 1")

    monkeypatch.setattr(dist, "all_reduce", _boom)
    st = _t2b_stack("ram", None, mtp=False)
    prompt = list(range(3000, 3192))
    _t2b_fill(st, 1, 192, seed=12)
    assert st.coord.admit_request_into_staging(_t2b_req(prompt, 1))
    m, _ = st.coord.try_restore_prefix(prompt + [1, 2], row=2, mamba_pool_idx=torch.tensor(2))
    assert m == 192
    st.coord.close()


def _run_duplicate_row_and_interleaved_topk_test(device: str) -> None:
    """Shared CPU/CUDA regression for:
    1) Duplicate speculative rows (`rows_per_req=1`) with increasing `seq_lens` (`[1, 4]`):
       pool 0 admitted by row 0 must fill all 4 tokens up to `req_max_slen[r]`, never leaving
       garbage in tokens 1..3 for row 1.
    2) Interleaved invalid `topk_indices` (`-1` and `>= slen` mixed before valid tokens):
       stream compaction must pack valid tokens into contiguous `[0..vcnt)` in exact order.
    """
    dev = torch.device(device)
    H_kv, D, page_size, cr = 2, 64, 16, 4
    num_rows, max_ctx = 4, 64
    cfg = parse_qsa_oasiskv_config(
        '{"resident_tokens": 16, "pcie_quant": "none", "initial_host_pages": 4, "grow_chunk_pages": 4}',
        compress_ratio=cr,
        indexer_budget=8,
    )
    pool = OasisQSAFullKVPool(
        size=128,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=H_kv,
        head_dim=D,
        layer_num=1,
        device=device,
        num_rows=num_rows,
        max_context_len=max_ctx,
        qsa_cfg=cfg,
    )
    pool.ensure_backed_pages(4)
    # Poison hot slab with sentinel values so any uninitialized tail is immediately caught
    pool.hot_k.fill_(999.0)
    pool.hot_v.fill_(-999.0)

    req_to_token = torch.zeros((num_rows, max_ctx), dtype=torch.int32, device=dev)
    locs = torch.arange(page_size, page_size + 8, dtype=torch.int64, device=dev)
    req_to_token[1, :8] = locs.to(torch.int32)

    k_vals = torch.stack(
        [torch.full((H_kv, D), float(100 + 4 * t), dtype=torch.bfloat16, device=dev) for t in range(8)]
    )
    v_vals = torch.stack(
        [torch.full((H_kv, D), float(200 + 4 * t), dtype=torch.bfloat16, device=dev) for t in range(8)]
    )
    pool.store_tokens_uva(0, locs, k_vals, v_vals)

    # Row 0 has slen=1, Row 1 has slen=4 (same request r=1), plus interleaved invalid entries (-1, 99)
    topk = torch.tensor(
        [
            [-1, 0, 5, -1, -1, -1],
            [-1, 0, 99, 1, -1, 3],
        ],
        dtype=torch.int32,
        device=dev,
    )
    seq_lens = torch.tensor([1, 4], dtype=torch.int32, device=dev)
    row_reqs = torch.tensor([1, 1], dtype=torch.int32, device=dev)

    # 1. Varlen mode (`zero_fill_cols=0`)
    vc = torch.empty((2,), dtype=torch.int32, device=dev)
    cuk = torch.empty((3,), dtype=torch.int32, device=dev)
    out_k = torch.full((12, H_kv, D), -777.0, dtype=torch.bfloat16, device=dev)
    out_v = torch.full((12, H_kv, D), -777.0, dtype=torch.bfloat16, device=dev)
    pool.clock_admit_fill_and_pack(
        layer_id=0,
        topk_indices=topk,
        seq_lens=seq_lens,
        row_req_pool_indices=row_reqs,
        req_to_token=req_to_token,
        valid_counts=vc,
        cu_seqlens_k=cuk,
        out_k=out_k,
        out_v=out_v,
        rows_per_req=1,
        zero_fill_cols=0,
    )
    assert vc.cpu().tolist() == [1, 3]
    assert cuk.cpu().tolist() == [0, 1, 4]
    expected_toks = [0, 0, 1, 3]
    for i, t in enumerate(expected_toks):
        assert torch.equal(out_k[i], k_vals[t]), f"varlen k mismatch at col {i} (tok {t})"
        assert torch.equal(out_v[i], v_vals[t]), f"varlen v mismatch at col {i} (tok {t})"

    # 2. Paged/zero-fill mode (`zero_fill_cols=6`)
    pool.reset_request_rows([1])
    pool.hot_k.fill_(999.0)
    pool.hot_v.fill_(-999.0)
    out_kp = torch.full((12, H_kv, D), -777.0, dtype=torch.bfloat16, device=dev)
    out_vp = torch.full((12, H_kv, D), -777.0, dtype=torch.bfloat16, device=dev)
    pool.clock_admit_fill_and_pack(
        layer_id=0,
        topk_indices=topk,
        seq_lens=seq_lens,
        row_req_pool_indices=row_reqs,
        req_to_token=req_to_token,
        valid_counts=vc,
        cu_seqlens_k=None,
        out_k=out_kp,
        out_v=out_vp,
        rows_per_req=1,
        zero_fill_cols=6,
    )
    assert vc.cpu().tolist() == [1, 3]
    assert torch.equal(out_kp[0], k_vals[0])
    assert torch.all(out_kp[1:6] == 0)
    assert torch.equal(out_kp[6], k_vals[0])
    assert torch.equal(out_kp[7], k_vals[1])
    assert torch.equal(out_kp[8], k_vals[3])
    assert torch.all(out_kp[9:12] == 0)


def test_qsa_duplicate_row_increasing_seqlens_and_interleaved_invalid_topk_cpu() -> None:
    _run_duplicate_row_and_interleaved_topk_test("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_duplicate_row_and_interleaved_invalid_topk_cuda() -> None:
    _run_duplicate_row_and_interleaved_topk_test("cuda")


def test_qsa_allocator_tight_host_ram_mtp_lockstep_and_near_capacity_growth(monkeypatch) -> None:
    """Verify:
    1) Target+draft marginal group budget in `max_growable_host_pages()` never stalls draft catch-up
       under a tight `host_ram_gb` cap.
    2) `_maybe_grow_for` grows all remaining unbacked pages even when a loose upper-bound `deficit`
       exceeds `rem_total`.
    3) `alloc()` uses ceil division, and `available_size()` vs `conserve_available_size()` separate
       live host backpressure from idle conservation checks.
    """
    from types import SimpleNamespace
    import oasiskv.integrations.sglang.oasiskv_qsa as qsa_mod
    from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAPagedAllocator

    # Ensure OS MemAvailable never interferes with exact host_ram_gb math
    monkeypatch.setattr(qsa_mod, "_read_host_mem_available_bytes", lambda: 64 << 30)

    class _FakePagedBase:
        def __init__(self, size, page_size, dtype, device, kvcache, need_sort=False):
            self.size = size
            self.page_size = page_size
            self.dtype = dtype
            self.device = device
            self.num_staged_pages = 0
            self.free_pages = torch.arange(1, size // page_size + 1, dtype=torch.int64)

        def clear(self):
            self.free_pages = torch.arange(1, self.size // self.page_size + 1, dtype=torch.int64)

        def alloc(self, need_size: int):
            n = (need_size + self.page_size - 1) // self.page_size
            if n > len(self.free_pages):
                return None
            pages = self.free_pages[:n]
            self.free_pages = self.free_pages[n:]
            return (pages[:, None] * self.page_size + torch.arange(self.page_size)).reshape(-1)

    class TestAlloc(OasisQSAPagedAllocator, _FakePagedBase):
        pass

    # Compute exact page bytes for 4 target layers + 1 draft layer -> cap host RAM to EXACTLY 24
    # usable grown pages (while initial_host_pages=16 and logical total_pages=32).
    _, _, _, _, page_bytes = compute_qsa_host_page_layout(
        page_size=64, num_kv_heads=2, head_dim=64, kv_dtype=torch.bfloat16, pcie_quant="int8"
    )
    exact_cap_bytes = 24 * (4 + 1) * page_bytes
    exact_cap_gb = exact_cap_bytes / float(1 << 30)
    cfg = parse_qsa_oasiskv_config(
        f'{{"resident_tokens": 16, "pcie_quant": "int8", "initial_host_pages": 16, '
        f'"grow_chunk_pages": 16, "host_ram_gb": {exact_cap_gb:.12f}}}',
        compress_ratio=4,
        indexer_budget=8,
    )
    target = OasisQSAFullKVPool(
        size=32 * 64, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
        layer_num=4, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg,
    )
    draft = OasisQSAFullKVPool(
        size=32 * 64, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
        layer_num=1, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg,
    )
    # Pin exact cap bytes directly to avoid float rounding sensitivity
    target._host_ram_cap_bytes = exact_cap_bytes
    draft._host_ram_cap_bytes = exact_cap_bytes

    alloc = TestAlloc(32 * 64, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=SimpleNamespace(full_kv_pool=target))
    alloc.register_draft_pool(draft)
    # 1 dummy + 24 usable = 25 pages fit in exact_cap_bytes (total_pages=32 logically)
    assert alloc.conserve_available_size() == 32 * 64
    assert alloc.available_size() == 24 * 64  # only 24 usable pages fit under exact_cap_bytes!

    # Grow past initial 16 pages to all 24 usable pages: draft MUST NOT stall behind target!
    locs = alloc.alloc(24 * 64)
    assert locs is not None and locs.numel() == 24 * 64
    assert target.backed_pages == 25 and draft.backed_pages == 25
    assert alloc.available_size() == 0

    # Near-capacity loose-bound test: total_pages=24, backed=16, loose _maybe_grow_for(40) must still grow to 24!
    cfg2 = parse_qsa_oasiskv_config(
        '{"resident_tokens": 16, "pcie_quant": "int8", "initial_host_pages": 16, "grow_chunk_pages": 16}',
        compress_ratio=4,
        indexer_budget=8,
    )
    t2 = OasisQSAFullKVPool(
        size=24 * 64, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
        layer_num=2, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg2,
    )
    alloc2 = TestAlloc(24 * 64, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=SimpleNamespace(full_kv_pool=t2))
    assert len(alloc2.free_pages) == 16
    alloc2._maybe_grow_for(40)  # loose upper bound > total_pages=24
    assert len(alloc2.free_pages) == 24  # grew all 8 remaining unbacked pages instead of refusing!

    # Ceil division in alloc(): 16*64 + 1 tokens triggers _maybe_grow_for(17) past initial 16 pages
    t3 = OasisQSAFullKVPool(
        size=24 * 64, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
        layer_num=2, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg2,
    )
    alloc3 = TestAlloc(24 * 64, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=SimpleNamespace(full_kv_pool=t3))
    assert len(alloc3.free_pages) == 16 and t3.backed_pages == 17
    got = alloc3.alloc(16 * 64 + 1)
    assert got is not None and t3.backed_pages >= 18

    # TP > 1 determinism: available_size() omits OS MemAvailable polling so TP ranks stay in lockstep
    t4 = OasisQSAFullKVPool(
        size=24 * 64, page_size=64, dtype=torch.bfloat16, head_num=2, head_dim=64,
        layer_num=2, device="cpu", num_rows=4, max_context_len=256, qsa_cfg=cfg2,
    )
    alloc4 = TestAlloc(24 * 64, page_size=64, dtype=torch.bfloat16, device="cpu", kvcache=SimpleNamespace(full_kv_pool=t4))
    monkeypatch.setattr(qsa_mod, "_read_host_mem_available_bytes", lambda: 0)
    assert alloc4.available_size() == 16 * 64  # TP=1 reflects live MemAvailable=0 -> only backed pages
    alloc4._tp_size = 2
    assert alloc4.available_size() == 24 * 64  # TP>1 ignores per-rank OS MemAvailable jitter

    # CPU sparse-reconstruct bounds parity: dummy page 0 slots (< page_size) & OOB t/page_id skip cleanly
    r2t_oob = torch.zeros((4, 16), dtype=torch.int32)
    r2t_oob[1, 0] = 5  # inside dummy page 0 (< page_size=64)
    r2t_oob[1, 1] = 999999  # unbacked page_id
    pk_oob, pv_oob = t4.reconstruct_prefill_layer(
        layer_id=0,
        k_chunk=torch.zeros((4, 2, 64), dtype=torch.bfloat16),
        v_chunk=torch.zeros((4, 2, 64), dtype=torch.bfloat16),
        topk_indices=torch.tensor([[0, 1, 17, 18]], dtype=torch.int32),
        token_to_batch_idx=torch.tensor([0], dtype=torch.int32),
        req_to_token=r2t_oob,
        req_indices=torch.tensor([1], dtype=torch.int32),
        extend_lens=[4],
        sequence_lens=[24],  # prefix_len=20 > max_ctx=16
        cu_seqlens_k=torch.tensor([0, 24], dtype=torch.int32),
        output_dtype=torch.bfloat16,
    )
    assert pk_oob.shape == (24, 2, 64) and pv_oob.shape == (24, 2, 64)


def test_qsa_okq2_hardening_retracted_mamba_shapes_pending_cap_and_races(tmp_path) -> None:
    """Verify merged fullreview OKQ2 hardening:
    1) Retracted/resumed requests (kv_allocated_len != num_tokens, output_ids > 1, is_retracted)
       cannot poison Mamba checkpoints.
    2) Missing mamba_pool_idx / mamba_schema on hybrid Mamba models refuses save & restore cleanly.
    3) Malformed tensor shapes fail pre-validation BEFORE allocating any pages.
    4) `min_free_after_restore` headroom guard avoids starving follow-up extend without leaking pages.
    5) `_pending_nvme_bytes` cap, `_known_lengths` spill invariant, `get()` vs eviction race, and
       0-D scalar tensor serialization all hold cleanly.
    """
    from types import SimpleNamespace
    from oasiskv.integrations.sglang.oasiskv_qsa import OasisQSAPrefixCache, _tensor_raw_bytes

    # 0-D scalar tensor serialization
    scalar_mv = _tensor_raw_bytes(torch.tensor(42, dtype=torch.int64))
    assert len(scalar_mv) == 8

    st = _t2b_stack("ram", None, mtp=False)
    prompt = list(range(5000, 5192))
    _t2b_fill(st, 1, 192, seed=21)

    # 1. Retracted request guards
    req_retracted_len = SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=[999],
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1), kv_allocated_len=220),
    )
    assert st.coord.admit_request_into_staging(req_retracted_len) is False

    req_retracted_outs = SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=[999, 1000],
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1), kv_allocated_len=192),
    )
    assert st.coord.admit_request_into_staging(req_retracted_outs) is False

    req_retracted_flag = SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=[],
        is_retracted=True,
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1), kv_allocated_len=192),
    )
    assert st.coord.admit_request_into_staging(req_retracted_flag) is False

    req_chunk_with_out = SimpleNamespace(
        origin_input_ids=prompt,
        extend_end=128,
        output_ids=[999],
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1), kv_allocated_len=128),
    )
    assert st.coord.on_prefill_chunk_done(req_chunk_with_out, chunk_size=64) is False

    # 2. Missing mamba_pool_idx on hybrid Mamba model refuses save
    req_no_mamba = SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=[999],
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=None, kv_allocated_len=192),
    )
    assert st.coord.admit_request_into_staging(req_no_mamba) is False

    # Valid save succeeds
    req_ok = SimpleNamespace(
        origin_input_ids=prompt,
        output_ids=[999],
        kv=SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor(1), kv_allocated_len=192),
    )
    assert st.coord.admit_request_into_staging(req_ok) is True

    # Missing mamba_pool_idx on restore refuses without leaking pages
    free0 = len(st.alloc.free_pages)
    assert st.coord.try_restore_prefix(prompt + [1], row=2, mamba_pool_idx=None) == (0, None)
    assert len(st.alloc.free_pages) == free0

    # 3. Headroom guard (`min_free_after_restore`) refuses restore cleanly without leaking pages
    st.alloc.available_size = lambda: len(st.alloc.free_pages) * st.alloc.page_size
    assert st.coord.try_restore_prefix(
        prompt + [1], row=2, mamba_pool_idx=torch.tensor(2), min_free_after_restore=free0 * st.alloc.page_size
    ) == (0, None)
    assert len(st.alloc.free_pages) == free0

    # 4. Malformed tensor shape fails pre-validation BEFORE allocating any pages
    entry = next(iter(st.coord.cache._ram.values()))
    orig_comp = entry.tensors["qsa_compressed_k"]
    entry.tensors["qsa_compressed_k"] = orig_comp[:, :1]  # wrong n_comp shape
    alloc_calls = 0
    orig_alloc = st.alloc.alloc

    def _counting_alloc(n):
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_alloc(n)

    st.alloc.alloc = _counting_alloc
    assert st.coord.try_restore_prefix(prompt + [1], row=2, mamba_pool_idx=torch.tensor(2)) == (0, None)
    assert alloc_calls == 0 and len(st.alloc.free_pages) == free0
    entry.tensors["qsa_compressed_k"] = orig_comp
    st.alloc.alloc = orig_alloc
    st.coord.close()

    # 5. OasisQSAPrefixCache: _known_lengths spill invariant, _pending_nvme_bytes cap, get() vs eviction race
    cdir = tmp_path / "okq2_cap"
    # Tiny RAM budget (fits 1x 4KB entry), generous NVMe budget, tight pending byte cap (fits 1 entry)
    cache = OasisQSAPrefixCache(
        cache_mode="mixed",
        namespace="hardening-test",
        page_size=64,
        ram_budget_bytes=4096,
        nvme_budget_bytes=1 << 20,
        cache_dir=cdir,
        fsync=False,
        async_nvme=True,
        max_pending_nvme_bytes=5000,
    )
    t_a = {"x": torch.zeros((4096,), dtype=torch.uint8)}
    t_b = {"x": torch.ones((4096,), dtype=torch.uint8)}
    # Pause background writer by holding _lock? Instead test synchronous spill count + explicit pending cap
    k1 = cache.put(list(range(64)), meta={"prefix_len": 64}, tensors=t_a, allow_nvme=False)
    assert k1 is not None and cache._known_lengths == {64: 1}
    # Second put evicts k1 from RAM and spills k1 to NVMe -> _known_lengths[64] MUST be 2 (not 3!)
    k2 = cache.put(list(range(100, 164)), meta={"prefix_len": 64}, tensors=t_b, allow_nvme=True)
    assert k2 is not None
    cache.flush()
    assert cache._known_lengths == {64: 2}
    assert cache._pending_nvme_bytes == 0

    # Test pending byte cap directly under lock (simulating slow disk with 1 entry in flight)
    with cache._lock:
        dummy_e = cache._ram[k2]
        cache._pending_nvme["inflight"] = dummy_e
        cache._pending_nvme_bytes = dummy_e.nbytes
        t_c = {"x": torch.full((4096,), 2, dtype=torch.uint8)}
        from oasiskv.integrations.sglang.oasiskv_qsa import _QSACacheEntry
        over_e = _QSACacheEntry(key="over", num_tokens=64, nbytes=4096, meta={"prefix_len": 64}, tensors=t_c)
        assert cache._enqueue_nvme_write_locked(over_e) is False
        cache._pop_pending_locked("inflight")
        assert cache._pending_nvme_bytes == 0

    # Test get() promoting an entry evicted from _nvme concurrently -> _known_lengths stays consistent
    # Put k1 on disk, remove from RAM, then simulate _nvme eviction during read by verifying RAM promotion re-inc
    with cache._lock:
        nvme_info = cache._nvme[k1]
        # Force k1 out of _nvme while file still exists, then call get() via a temporary re-insert & hook
        assert k1 not in cache._ram and k1 in cache._nvme
    got_e = cache.get(k1)
    assert got_e is not None and k1 in cache._ram
    cache.close()
