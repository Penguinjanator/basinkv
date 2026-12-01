"""Direct CUDA kernel & multi-stream CUDA Graph verification suite for OasisKV.

Runs on any NVIDIA GPU (e.g. via `python scripts/run_on_colab.py benchmarks/oasiskv/verify_cuda_kernels.py --gpu T4`).
Verifies:
  1. `uva_store_block_raw` & `uva_store_block_int8_fp16` (including near-zero scale non-underflow)
     + eviction + `uva_gather` round-trip parity
  2. `append_token_inplace_kernel` exactness & out-of-bounds `pos` safety guard
  3. `delta_select_evict_rebind_kernel` `eligible_mask` guard when `num_eligible < sparse_slots`
  4. Multi-stream CUDA Graph capture + replay with `submit_lookahead_graph_safe` & `join_bg_stream_graph_safe`
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from oasiskv import AsyncPrefetchCoordinator, OasisConfig, TieredKVPool, sparse_working_set_attention


def verify_uva_store_and_refetch(pcie_quant: str) -> None:
    torch.manual_seed(7)
    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        max_seq_len=1024,
        resident_tokens=128,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float16,
        pcie_quant=pcie_quant,
    )
    pool = TieredKVPool(cfg, device="cuda")
    coord = AsyncPrefetchCoordinator(pool)

    # Start mid-block in sparse regime (323 % 16 = 3 -> block 20 partial)
    S = 323
    k_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
    v_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
    for l in range(cfg.num_layers):
        pool.prefill_layer(l, k_init, v_init)

    needle_blk = S // cfg.block_size  # 20
    needle_k = torch.ones(cfg.head_dim, device="cuda", dtype=torch.float16) * 4.0
    needle_v = torch.linspace(-2.0, 2.0, cfg.head_dim, device="cuda", dtype=torch.float16)

    # Append 48 tokens (including a near-zero token and a needle token inside block 20)
    for i in range(48):
        kn = torch.randn(cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
        vn = torch.randn(cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
        if i == 1:
            kn.zero_()
            vn.fill_(1e-7)
        elif i == 2:
            kn[0] = needle_k
            vn[0] = needle_v
        for l in range(cfg.num_layers):
            pool.append_token_layer(l, kn, vn)

    pool.flush_tail_to_cpu(sync=True)
    pool.verify_invariants()
    assert int(pool.cpu_to_gpu[0, 0, needle_blk].item()) == -1, "Block 20 should have rotated out and evicted"

    if pcie_quant == "int8":
        assert pool.cpu_k_scale is not None and pool.cpu_v_scale is not None
        # Near-zero token (blk 20, off 4) must have strictly positive FP16 scale and zero quantized codes
        assert float(pool.cpu_k_scale[0, 0, needle_blk, 4, 0].item()) > 0.0
        assert torch.all(pool.cpu_k[0, 0, needle_blk, 4] == 0)

    # Re-fetch block 20 via CUDA UVA gather
    q_look = torch.zeros(cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=torch.float16)
    q_look[:4] = needle_k
    for l in range(cfg.num_layers):
        coord.submit_lookahead(l, q_look, step=1)
        coord.wait_layer_ready(l)
    torch.cuda.synchronize()
    pool.verify_invariants()
    assert int(pool.cpu_to_gpu[0, 0, needle_blk].item()) >= cfg.sparse_slot_start, "Block 20 must be re-fetched!"

    # Verify dequantized needle value recovered accurately from GPU slot
    slot = int(pool.cpu_to_gpu[0, 0, needle_blk].item())
    got_v = pool.gpu_v[0, 0, slot, 5].float()
    cos = F.cosine_similarity(got_v, needle_v.float(), dim=0).item()
    assert cos > 0.995, f"Expected >0.995 cosine parity for {pcie_quant}, got {cos:.5f}"
    print(f"  [PASS] UVA store -> evict -> UVA gather ({pcie_quant}): needle cos = {cos:.5f}")


def verify_short_eligible_and_cuda_graph() -> None:
    torch.manual_seed(11)
    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        max_seq_len=512,
        resident_tokens=128,  # 8 blocks: 1 sink + 5 sparse + 2 local
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float16,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cuda")
    coord = AsyncPrefetchCoordinator(pool)

    # Prefill 144 tokens (9 blocks: 1 sink, 2 local, ONLY 6 blocks eligible -> test with only 2 blocks eligible!)
    S = 144
    k_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
    v_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
    for l in range(cfg.num_layers):
        pool.prefill_layer(l, k_init, v_init)
        # Clear sparse slots so misses are forced
        pool.gpu_to_cpu[l, :, cfg.sparse_slot_start : cfg.sparse_slot_end] = -1
        for b in range(cfg.sink_blocks, pool.local_window_start_block(l)):
            pool.cpu_to_gpu[l, :, b] = -1

    # Deliberately set ONLY 1 block eligible (< sparse_slots=5) to verify eligible_mask kernel guard!
    eligible_mask = torch.zeros((1, cfg.max_blocks), dtype=torch.bool, device="cuda")
    eligible_mask[0, 3] = True
    step_buf = torch.tensor([1], dtype=torch.int64, device="cuda")
    pos_buf = torch.tensor([S], dtype=torch.int64, device="cuda")
    q_buf = torch.randn(cfg.num_layers, cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=torch.float16)
    k_new = torch.randn(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16)
    v_new = torch.randn(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16)

    # Test out-of-bounds pos guard in append_token_inplace_kernel (must safely no-op without crash/OOB!)
    oob_pos = torch.tensor([cfg.max_seq_len + 99], dtype=torch.int64, device="cuda")
    pool.append_token_graph_safe(0, k_new[0], v_new[0], oob_pos)
    torch.cuda.synchronize()

    # Capture & replay multi-stream CUDA Graph with append_token_graph_safe + submit_lookahead_graph_safe
    for l in range(cfg.num_layers):
        pool.prepare_new_tail_block(l, S // cfg.block_size)

    def _body() -> None:
        for l in range(cfg.num_layers):
            pool.append_token_graph_safe(l, k_new[l], v_new[l], pos_buf)
            coord.submit_lookahead_graph_safe(l, q_buf[l], step_buf, eligible_mask)
        coord.join_bg_stream_graph_safe()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _body()
    step_buf.fill_(2)
    g.replay()
    torch.cuda.synchronize()

    pool.verify_invariants()
    # ONLY block 3 should have been admitted into sparse slots; NO masked/unpopulated blocks!
    for l in range(cfg.num_layers):
        for h in range(cfg.num_kv_heads):
            sparse_blocks = [
                int(x) for x in pool.gpu_to_cpu[l, h, cfg.sparse_slot_start : cfg.sparse_slot_end].tolist() if x >= 0
            ]
            assert sparse_blocks == [3], f"Expected ONLY eligible block [3], got {sparse_blocks}"
    print("  [PASS] Short-eligible kernel guard + OOB pos guard + multi-stream CUDA Graph replay")


def verify_batched_cuda_graph() -> None:
    torch.manual_seed(99)
    cfg = OasisConfig(
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        max_seq_len=512,
        resident_tokens=128,
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.float16,
        pcie_quant="int8",
        batch_size=3,
    )
    pool = TieredKVPool(cfg, device="cuda")
    coord = AsyncPrefetchCoordinator(pool)
    req_lens = [160, 179, 205]
    for r, s_len in enumerate(req_lens):
        k_init = torch.randn(cfg.num_kv_heads, s_len, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
        v_init = torch.randn(cfg.num_kv_heads, s_len, cfg.head_dim, device="cuda", dtype=torch.float16) * 0.2
        for l in range(cfg.num_layers):
            pool.prefill_layer(l, k_init, v_init, req_idx=r)
            hs = pool._req_head_slice(r)
            pool.gpu_to_cpu[l, hs, cfg.sparse_slot_start : cfg.sparse_slot_end] = -1
            for b in range(cfg.sink_blocks, pool.local_window_start_block(l, req_idx=r)):
                pool.cpu_to_gpu[l, hs, b] = -1

    # Distinct single eligible block per request (req 0 -> blk 2, req 1 -> blk 4, req 2 -> blk 6)
    elig = torch.zeros((cfg.batch_size, cfg.max_blocks), dtype=torch.bool, device="cuda")
    targets = [2, 4, 6]
    for r, b in enumerate(targets):
        elig[r, b] = True
    step_buf = torch.tensor([1], dtype=torch.int64, device="cuda")
    pos_buf = torch.tensor(req_lens, dtype=torch.int64, device="cuda")
    q_buf = torch.randn(cfg.num_layers, cfg.batch_size, cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=torch.float16)
    k_new = torch.randn(cfg.num_layers, cfg.total_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16)
    v_new = torch.randn(cfg.num_layers, cfg.total_kv_heads, cfg.head_dim, device="cuda", dtype=torch.float16)

    # Verify strict input validation rejects bad eligible_mask and bad pos_buf shapes
    try:
        bad_elig = torch.ones((cfg.batch_size, 1), dtype=torch.bool, device="cuda")
        coord.submit_lookahead_graph_safe(0, q_buf[0], step_buf, bad_elig)
        raise AssertionError("Should have rejected (B, 1) broadcast eligible_mask")
    except ValueError:
        pass
    try:
        bad_pos = torch.tensor([160], dtype=torch.int64, device="cuda")
        pool.append_token_graph_safe(0, k_new[0], v_new[0], bad_pos)
        raise AssertionError("Should have rejected short pos_buf in batched mode")
    except ValueError:
        pass

    for l in range(cfg.num_layers):
        pool.prepare_new_tail_block(l, req_lens[0] // cfg.block_size, req_idx=0)

    def _body() -> None:
        for l in range(cfg.num_layers):
            pool.append_token_graph_safe(l, k_new[l], v_new[l], pos_buf)
            coord.submit_lookahead_graph_safe(l, q_buf[l], step_buf, elig)
        coord.join_bg_stream_graph_safe()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _body()
    step_buf.fill_(2)
    g.replay()
    torch.cuda.synchronize()

    pool.verify_invariants()
    for l in range(cfg.num_layers):
        for r, expected_blk in enumerate(targets):
            hs = pool._req_head_slice(r)
            for h in range(hs.start, hs.stop):
                got_blks = [
                    int(x) for x in pool.gpu_to_cpu[l, h, cfg.sparse_slot_start : cfg.sparse_slot_end].tolist() if x >= 0
                ]
                assert got_blks == [expected_blk], f"Req {r} head {h}: expected [{expected_blk}], got {got_blks}"
    print("  [PASS] Batched ragged CUDA Graph + per-request eligible_mask + strict input validation")


def verify_bf16_int8_cuda() -> None:
    """Verify native bfloat16 CUDA kernels (append, INT8 UVA store, INT8 UVA gather) including >8.32e6 outliers."""
    if not torch.cuda.is_bf16_supported():
        print("  [SKIP] BF16 CUDA verification (GPU compute capability < 8.0)")
        return
    torch.manual_seed(19)
    cfg = OasisConfig(
        num_layers=1,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        max_seq_len=512,
        resident_tokens=128,
        sink_blocks=1,
        local_blocks=2,
        transfer_cap_c=2,
        kv_dtype=torch.bfloat16,
        pcie_quant="int8",
    )
    pool = TieredKVPool(cfg, device="cuda")
    coord = AsyncPrefetchCoordinator(pool)
    S = 323
    k_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    v_init = torch.randn(cfg.num_kv_heads, S, cfg.head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    pool.prefill_layer(0, k_init, v_init)

    needle_blk = S // cfg.block_size  # 20
    big_k = torch.zeros(cfg.head_dim, device="cuda", dtype=torch.bfloat16)
    big_k[0] = torch.tensor(8_388_608.0, dtype=torch.bfloat16)
    big_v = torch.zeros(cfg.head_dim, device="cuda", dtype=torch.bfloat16)
    big_v[0] = torch.tensor(-8_388_608.0, dtype=torch.bfloat16)

    for i in range(48):
        kn = torch.randn(cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        vn = torch.randn(cfg.num_kv_heads, cfg.head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        if i == 2:
            kn[0] = big_k
            vn[0] = big_v
        pool.append_token_layer(0, kn, vn)

    pool.flush_tail_to_cpu(sync=True)
    assert pool.cpu_k_scale is not None and pool.cpu_k_scale.dtype == torch.float32
    assert torch.isfinite(pool.cpu_k_scale[0, 0, needle_blk, 5, 0]).all()

    # Fetch block 20 directly back to sparse slot 1 via BF16 INT8 UVA gather kernel
    src_b = torch.tensor([[needle_blk], [needle_blk]], dtype=torch.int64, device="cuda")
    dst_s = torch.tensor([[1], [1]], dtype=torch.int64, device="cuda")
    valid = torch.tensor([[True], [True]], dtype=torch.bool, device="cuda")
    pool.fetch_blocks_uva(0, src_b, dst_s, valid)
    torch.cuda.synchronize()
    rec_k = pool.gpu_k[0, 0, 1, 5]
    rec_v = pool.gpu_v[0, 0, 1, 5]
    assert torch.isfinite(rec_k).all() and torch.isfinite(rec_v).all(), "BF16 INT8 CUDA produced NaN/Inf!"
    assert abs(float(rec_k[0].item()) - 8_388_608.0) / 8_388_608.0 < 0.02
    assert abs(float(rec_v[0].item()) + 8_388_608.0) / 8_388_608.0 < 0.02
    assert float(rec_k[1].item()) == 0.0
    print("  [PASS] BF16 CUDA UVA store + gather (FP32 scales, >8.32e6 outlier, zero NaNs)")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    print(f"=== OASISKV CUDA KERNEL VERIFICATION on {torch.cuda.get_device_name(0)} ===")
    verify_uva_store_and_refetch("none")
    verify_uva_store_and_refetch("int8")
    verify_bf16_int8_cuda()
    verify_short_eligible_and_cuda_graph()
    verify_batched_cuda_graph()
    print("=== ALL CUDA KERNEL & GRAPH CHECKS PASSED ===")


if __name__ == "__main__":
    main()
