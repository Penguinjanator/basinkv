"""CUDA kernels & PyTorch reference for Native QSA-Guided BasinKV in SGLang.

Provides zero-copy PCIe UVA pinned-host INT8 / BF16 KV storage and a bounded
per-request GPU CLOCK working set for Qwen4-Exp Query-Sparse Attention (QSA):

1. `qsa_store_tokens_uva`: Quantizes (INT8) or copies (BF16/FP16) newly computed
   `(k, v)` tokens directly to pinned host pages addressed by `out_cache_loc`,
   and updates any already-resident CLOCK hot slot in place (zero INT8 round-trip
   for active pools).
2. `qsa_reconstruct_prefill_uva`: During chunked prefill (`prefix_len > 0`),
   marks only prefix pools referenced by `topk_indices` via a compact bitset
   and streams ONLY those referenced pools from pinned host UVA into a shared
   1-layer GPU prefill scratch (`packed_k`, `packed_v`).
3. `qsa_clock_admit_fill_and_pack`: 100% static-shape, CUDA-graph-capturable
   decode & speculative-verify pipeline:
   - Deterministic 512-thread 2-sweep CLOCK victim selection per unique request
     (lock-free `atomicCAS` dedup on `pool_to_slot` across all rows of a
     request, zero inter-block race even on multi-token `TARGET_VERIFY`).
   - Coalesced 16-byte `uint4` UVA miss fills from pinned host pages into the
     fixed per-request GPU hot slab (`hot_k`, `hot_v`).
   - High-bandwidth HBM compact pack into SGLang's `(packed_k, packed_v)` with
     an automatic direct-UVA overflow fallback if wide speculative verify ever
     exceeds `W_pools` unique pools in one step.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Any

import torch

_logger = logging.getLogger(__name__)
_QSA_CUDA_LIBS: dict[tuple[int, int], "_QsaSglangCudaLib | None"] = {}
_QSA_CUDA_LOCK = threading.Lock()
_SCALE_MIN: float = 1e-30


def align256(n: int) -> int:
    return (int(n) + 255) & ~255


def compute_qsa_host_page_layout(
    *,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    pcie_quant: str,
) -> tuple[int, int, int, int, int]:
    """Return `(quant_tag, off_v, off_ks, off_vs, page_bytes)` for one QSA layer page.

    Host page layout (256-byte aligned sections):
      - `pcie_quant == "int8"` (`quant_tag = 1`):
        K_i8 `[page_size, H_kv, D]` @ 0,
        V_i8 `[page_size, H_kv, D]` @ `off_v`,
        K_scale `[page_size, H_kv]` float32 @ `off_ks`,
        V_scale `[page_size, H_kv]` float32 @ `off_vs`.
      - `pcie_quant == "none"` (`quant_tag = 0`, lossless BF16/FP16):
        K `[page_size, H_kv, D]` @ 0,
        V `[page_size, H_kv, D]` @ `off_v`,
        `off_ks = off_vs = 0`.
    """
    if pcie_quant == "int8":
        quant_tag = 1
        k_bytes = int(page_size) * int(num_kv_heads) * int(head_dim)
        off_v = align256(k_bytes)
        scale_bytes = int(page_size) * int(num_kv_heads) * 4
        off_ks = align256(off_v + k_bytes)
        off_vs = align256(off_ks + scale_bytes)
        page_bytes = align256(off_vs + scale_bytes)
        return quant_tag, off_v, off_ks, off_vs, page_bytes
    if pcie_quant == "none":
        quant_tag = 0
        elem_bytes = torch.empty((), dtype=kv_dtype).element_size()
        k_bytes = int(page_size) * int(num_kv_heads) * int(head_dim) * elem_bytes
        off_v = align256(k_bytes)
        page_bytes = align256(off_v + k_bytes)
        return quant_tag, off_v, 0, 0, page_bytes
    raise ValueError(
        f"Unsupported QSA pcie_quant={pcie_quant!r}; use 'int8' (recommended for Qwen4) or 'none'. "
        "(Qwen4 unnormalized V has 6.1x outliers, so 4-bit 'wht_int4' is disabled on QSA.)"
    )


def _dtype_tag(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    raise ValueError(f"QSA BasinKV supports float16/bfloat16 KV, got {dtype}")


_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

static constexpr int QSA_MAX_MISS_PER_REQ = 1024;
static constexpr int QSA_MAX_W_WORDS = 256;  // up to 8,192 pools (32K hot tokens) per req

template <typename T>
__device__ __forceinline__ float _to_f32(T x);
template <>
__device__ __forceinline__ float _to_f32<__half>(__half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float _to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T _from_f32(float x);
template <>
__device__ __forceinline__ __half _from_f32<__half>(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 _from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float _warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <typename T>
__device__ __forceinline__ void _quantize_store_vec_i8_warp(
    const T* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_scale,
    int D,
    int lane
) {
    float local_max = 0.0f;
    for (int d = lane; d < D; d += 32) {
        local_max = fmaxf(local_max, fabsf(_to_f32(src[d])));
    }
    float max_abs = _warp_max_f32(local_max);
    float scale = (max_abs > 1e-30f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = (max_abs > 1e-30f) ? (127.0f / max_abs) : 0.0f;
    if (lane == 0) {
        *dst_scale = scale;
    }
    for (int d = lane; d < D; d += 32) {
        float qf = rintf(_to_f32(src[d]) * inv_scale);
        int qi = static_cast<int>(qf);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        dst_q[d] = static_cast<int8_t>(qi);
    }
}

template <typename T>
__device__ __forceinline__ void _copy_vec_t_warp(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int D,
    int lane
) {
    const bool aligned16 =
        ((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (aligned16) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        int n4 = D >> 3;
        for (int i = lane; i < n4; i += 32) {
            d4[i] = s4[i];
        }
    } else {
        for (int d = lane; d < D; d += 32) {
            dst[d] = src[d];
        }
    }
}

template <typename T>
__device__ __forceinline__ void _dequant_load_vec_i8_warp(
    const int8_t* __restrict__ src_q,
    float scale,
    T* __restrict__ dst,
    int D,
    int lane
) {
    const bool aligned16 =
        ((D & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (aligned16) {
        const uint4* sq4 = reinterpret_cast<const uint4*>(src_q);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        int n16 = D >> 4;
        for (int g = lane; g < n16; g += 32) {
            uint4 packed = sq4[g];
            const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
            alignas(16) T tmp[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                tmp[j] = _from_f32<T>(static_cast<float>(bytes[j]) * scale);
            }
            const uint4* t4 = reinterpret_cast<const uint4*>(tmp);
            dst4[2 * g] = t4[0];
            dst4[2 * g + 1] = t4[1];
        }
    } else {
        for (int d = lane; d < D; d += 32) {
            dst[d] = _from_f32<T>(static_cast<float>(src_q[d]) * scale);
        }
    }
}

template <typename T>
__device__ __forceinline__ void _load_host_token_warp(
    const uint8_t* __restrict__ page_base,
    int tip,
    int h,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    T* __restrict__ dst_k,
    T* __restrict__ dst_v,
    int lane
) {
    int64_t vec_idx = static_cast<int64_t>(tip) * H_kv + h;
    if (quant_tag == 1) {
        const int8_t* kq = reinterpret_cast<const int8_t*>(page_base) + vec_idx * D;
        const int8_t* vq = reinterpret_cast<const int8_t*>(page_base + off_v) + vec_idx * D;
        float ks = reinterpret_cast<const float*>(page_base + off_ks)[vec_idx];
        float vs = reinterpret_cast<const float*>(page_base + off_vs)[vec_idx];
        _dequant_load_vec_i8_warp<T>(kq, ks, dst_k, D, lane);
        _dequant_load_vec_i8_warp<T>(vq, vs, dst_v, D, lane);
    } else {
        const T* hk = reinterpret_cast<const T*>(page_base) + vec_idx * D;
        const T* hv = reinterpret_cast<const T*>(page_base + off_v) + vec_idx * D;
        _copy_vec_t_warp<T>(hk, dst_k, D, lane);
        _copy_vec_t_warp<T>(hv, dst_v, D, lane);
    }
}

// =========================================================================
// Kernel 1: Store tokens to pinned host UVA page (+ optional hot-slab update)
// =========================================================================
template <typename T>
__global__ void qsa_store_tokens_uva_kernel(
    const T* __restrict__ k_in,
    const T* __restrict__ v_in,
    const int64_t* __restrict__ out_cache_loc,
    const int64_t* __restrict__ host_page_ptrs,
    int layer_idx,
    int max_pages,
    int page_size,
    int N,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    // Optional in-place CLOCK hot update (pass nullptr to skip)
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ pool_to_slot,
    T* __restrict__ hot_k,
    T* __restrict__ hot_v,
    int max_reqs,
    int max_pools,
    int W_pools,
    int compress_ratio
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    if (i >= N || h >= H_kv) return;

    int64_t slot = out_cache_loc[i];
    if (slot <= 0) return;  // padding sink
    int64_t page_id = slot / page_size;
    int tip = static_cast<int>(slot - page_id * page_size);
    if (page_id < 0 || page_id >= max_pages) return;

    uint8_t* page_base = reinterpret_cast<uint8_t*>(
        host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
    );
    if (page_base == nullptr) return;

    const T* src_k = k_in + (static_cast<int64_t>(i) * H_kv + h) * D;
    const T* src_v = v_in + (static_cast<int64_t>(i) * H_kv + h) * D;
    int64_t vec_idx = static_cast<int64_t>(tip) * H_kv + h;

    if (quant_tag == 1) {
        int8_t* dst_kq = reinterpret_cast<int8_t*>(page_base) + vec_idx * D;
        int8_t* dst_vq = reinterpret_cast<int8_t*>(page_base + off_v) + vec_idx * D;
        float* dst_ks = reinterpret_cast<float*>(page_base + off_ks) + vec_idx;
        float* dst_vs = reinterpret_cast<float*>(page_base + off_vs) + vec_idx;
        _quantize_store_vec_i8_warp<T>(src_k, dst_kq, dst_ks, D, lane);
        _quantize_store_vec_i8_warp<T>(src_v, dst_vq, dst_vs, D, lane);
    } else {
        T* dst_hk = reinterpret_cast<T*>(page_base) + vec_idx * D;
        T* dst_hv = reinterpret_cast<T*>(page_base + off_v) + vec_idx * D;
        _copy_vec_t_warp<T>(src_k, dst_hk, D, lane);
        _copy_vec_t_warp<T>(src_v, dst_hv, D, lane);
    }

    if (hot_k != nullptr && req_pool_indices != nullptr && positions != nullptr && pool_to_slot != nullptr) {
        int r = req_pool_indices[i];
        int pos = positions[i];
        if (r > 0 && r < max_reqs && pos >= 0) {
            int p = pos / compress_ratio;
            int c = pos - p * compress_ratio;
            if (p < max_pools) {
                int hslot = pool_to_slot[static_cast<int64_t>(r) * max_pools + p];
                if (hslot >= 0 && hslot < W_pools) {
                    int64_t dst_off =
                        ((((static_cast<int64_t>(r) * W_pools + hslot) * compress_ratio + c) * H_kv) + h) * D;
                    _copy_vec_t_warp<T>(src_k, hot_k + dst_off, D, lane);
                    _copy_vec_t_warp<T>(src_v, hot_v + dst_off, D, lane);
                }
            }
        }
    }
}

// =========================================================================
// Kernel 2: Mark prefix pools referenced by chunked-prefill topk_indices
// =========================================================================
__global__ void qsa_mark_used_pools_kernel(
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ token_to_batch_idx,
    const int32_t* __restrict__ prefix_lens,
    uint32_t* __restrict__ used_bits,
    int N_q,
    int topk,
    int max_words,
    int compress_ratio
) {
    int q = blockIdx.x;
    if (q >= N_q) return;
    int b = token_to_batch_idx[q];
    int plen = prefix_lens[b];
    if (plen <= 0) return;

    const int32_t* row = topk_indices + static_cast<int64_t>(q) * topk;
    uint32_t* bits = used_bits + static_cast<int64_t>(b) * max_words;
    for (int j = threadIdx.x; j < topk; j += blockDim.x) {
        int tok = row[j];
        if (tok >= 0 && tok < plen) {
            int p = tok / compress_ratio;
            int w = p >> 5;
            if (w < max_words) {
                atomicOr(&bits[w], 1u << (p & 31));
            }
        }
    }
}

// =========================================================================
// Kernel 3: Reconstruct referenced prefix pools into 1-layer GPU scratch
// =========================================================================
template <typename T>
__global__ void qsa_reconstruct_prefill_uva_kernel(
    const int64_t* __restrict__ host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* __restrict__ req_to_token,
    int max_ctx,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ cu_seqlens_k,
    const int32_t* __restrict__ prefix_lens,
    const uint32_t* __restrict__ used_bits,
    int max_words,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int page_size,
    int compress_ratio,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs
) {
    int p = blockIdx.x;
    int b = blockIdx.y;
    int plen = prefix_lens[b];
    int tok0 = p * compress_ratio;
    if (tok0 >= plen) return;

    if (used_bits != nullptr) {
        int w = p >> 5;
        if (w < max_words) {
            if ((used_bits[static_cast<int64_t>(b) * max_words + w] & (1u << (p & 31))) == 0u) {
                return;
            }
        }
    }

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;
    int r = req_indices[b];
    int64_t out_base = cu_seqlens_k[b];
    int n_tok = plen - tok0;
    if (n_tok > compress_ratio) n_tok = compress_ratio;
    int total_items = n_tok * H_kv;

    for (int item = warp_id; item < total_items; item += num_warps) {
        int c = item / H_kv;
        int h = item - c * H_kv;
        int t = tok0 + c;
        int slot = req_to_token[static_cast<int64_t>(r) * max_ctx + t];
        if (slot <= 0) continue;
        int page_id = slot / page_size;
        int tip = slot - page_id * page_size;
        if (page_id < 0 || page_id >= max_pages) continue;
        const uint8_t* page_base = reinterpret_cast<const uint8_t*>(
            host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
        );
        if (page_base == nullptr) continue;
        T* dst_k = out_k + ((out_base + t) * H_kv + h) * D;
        T* dst_v = out_v + ((out_base + t) * H_kv + h) * D;
        _load_host_token_warp<T>(
            page_base, tip, h, H_kv, D, quant_tag, off_v, off_ks, off_vs, dst_k, dst_v, lane
        );
    }
}

// =========================================================================
// Kernel 4a: Deterministic 512-thread 2-sweep CLOCK admission per request
// =========================================================================
__global__ void qsa_clock_admit_kernel(
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ row_req_pool_indices,
    int batch,
    int rows_per_req,
    int topk,
    int compress_ratio,
    int32_t* __restrict__ pool_to_slot,
    int32_t* __restrict__ slot_to_pool,
    uint8_t* __restrict__ ref_bit,
    int32_t* __restrict__ clock_hand,
    int32_t* __restrict__ req_owner,
    int max_reqs,
    int max_pools,
    int W_pools,
    int32_t* __restrict__ miss_items,
    int max_miss_items,
    int32_t* __restrict__ d_total_misses,
    int32_t* __restrict__ valid_counts
) {
    int rq = blockIdx.x;
    int tid = threadIdx.x;
    int row0 = rq * rows_per_req;
    if (row0 >= batch) return;

    int row_end = row0 + rows_per_req;
    if (row_end > batch) row_end = batch;
    int r = row_req_pool_indices[row0];

    if (r <= 0 || r >= max_reqs) {
        for (int row = row0 + tid; row < row_end; row += blockDim.x) {
            valid_counts[row] = 0;
        }
        return;
    }

    __shared__ uint32_t s_pinned[QSA_MAX_W_WORDS];
    __shared__ int32_t s_miss_pools[QSA_MAX_MISS_PER_REQ];
    __shared__ int32_t s_n_miss;
    __shared__ int32_t s_max_slen;
    __shared__ int32_t s_warp_counts[16];
    __shared__ int32_t s_best_off[16];
    __shared__ int32_t s_chosen_off;
    __shared__ int32_t s_miss_base;
    __shared__ int32_t s_claimed;

    int w_words = (W_pools + 31) >> 5;
    for (int w = tid; w < w_words; w += blockDim.x) {
        s_pinned[w] = 0u;
    }
    if (tid == 0) {
        s_n_miss = 0;
        s_max_slen = 0;
        // Exclusive per-launch claim on request `r`: if another block already owns `r`
        // (e.g. CUDA-graph padding duplicating row 0, or DP-padded verify), this block still
        // computes valid_counts but skips CLOCK mutation so pack falls back cleanly to UVA.
        s_claimed = (atomicCAS(&req_owner[r], -1, rq) == -1) ? 1 : 0;
    }
    __syncthreads();
    const bool owns_clock = (s_claimed != 0);

    int32_t* p2s = pool_to_slot + static_cast<int64_t>(r) * max_pools;
    int32_t* s2p = slot_to_pool + static_cast<int64_t>(r) * W_pools;
    uint8_t* rbit = ref_bit + static_cast<int64_t>(r) * W_pools;

    int warp = tid >> 5;
    int lane = tid & 31;

    // Phase 1: Count valid tokens per row + register hits & deduplicated misses
    for (int row = row0; row < row_end; ++row) {
        int r_row = row_req_pool_indices[row];
        int slen = (r_row > 0 && r_row < max_reqs) ? seq_lens[row] : 0;
        const bool admit_row = owns_clock && (r_row == r);
        if (tid == 0 && admit_row && slen > s_max_slen) s_max_slen = slen;

        const int32_t* idx_row = topk_indices + static_cast<int64_t>(row) * topk;
        int local_cnt = 0;
        for (int j = tid; j < topk; j += blockDim.x) {
            int tok = idx_row[j];
            if (tok >= 0 && tok < slen) {
                local_cnt += 1;
                if (admit_row) {
                    int p = tok / compress_ratio;
                    bool is_first_in_run = (j == 0);
                    if (!is_first_in_run) {
                        int prev = idx_row[j - 1];
                        is_first_in_run = (prev < 0 || prev >= slen || (prev / compress_ratio) != p);
                    }
                    if (is_first_in_run && p < max_pools) {
                        int slot = p2s[p];
                        if (slot >= 0 && slot < W_pools) {
                            rbit[slot] = 1;
                            atomicOr(&s_pinned[slot >> 5], 1u << (slot & 31));
                        } else if (slot == -1) {
                            int prev_val = atomicCAS(&p2s[p], -1, -2);
                            if (prev_val == -1) {
                                int m_idx = atomicAdd(&s_n_miss, 1);
                                if (m_idx < QSA_MAX_MISS_PER_REQ) {
                                    s_miss_pools[m_idx] = p;
                                } else {
                                    // Overflow guard: never leak sentinel -2
                                    p2s[p] = -1;
                                }
                            } else if (prev_val >= 0 && prev_val < W_pools) {
                                rbit[prev_val] = 1;
                                atomicOr(&s_pinned[prev_val >> 5], 1u << (prev_val & 31));
                            }
                        }
                    }
                }
            }
        }
        // Warp + block reduction for valid_counts[row]
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, off);
        }
        if (lane == 0) s_warp_counts[warp] = local_cnt;
        __syncthreads();
        if (warp == 0) {
            int v = (lane < 16) ? s_warp_counts[lane] : 0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) valid_counts[row] = v;
        }
        __syncthreads();
    }

    if (!owns_clock) return;
    int n_miss = s_n_miss;
    if (n_miss > QSA_MAX_MISS_PER_REQ) n_miss = QSA_MAX_MISS_PER_REQ;
    if (n_miss <= 0) return;

    // Reserve output slots in global miss_items buffer
    if (tid == 0) {
        s_miss_base = atomicAdd(d_total_misses, n_miss);
    }
    __syncthreads();

    int hand = clock_hand[r];
    if (hand < 0 || hand >= W_pools) hand = 0;

    // Phase 2: Deterministic 2-sweep 512-thread CLOCK victim selection
    for (int m = 0; m < n_miss; ++m) {
        int p = s_miss_pools[m];

        // Sweep 1: smallest offset with !pinned && ref_bit == 0
        int my_s1 = W_pools;
        int my_s2 = W_pools;
        for (int off = tid; off < W_pools; off += blockDim.x) {
            int s = hand + off;
            if (s >= W_pools) s -= W_pools;
            bool pin = ((s_pinned[s >> 5] >> (s & 31)) & 1u) != 0u;
            if (!pin) {
                if (my_s2 == W_pools) my_s2 = off;
                if (rbit[s] == 0 && my_s1 == W_pools) my_s1 = off;
            }
        }
        // Warp min for sweep 1 and sweep 2
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            my_s1 = min(my_s1, __shfl_down_sync(0xffffffffu, my_s1, o));
            my_s2 = min(my_s2, __shfl_down_sync(0xffffffffu, my_s2, o));
        }
        if (lane == 0) {
            s_warp_counts[warp] = my_s1;
            s_best_off[warp] = my_s2;
        }
        __syncthreads();
        if (warp == 0) {
            int v1 = (lane < 16) ? s_warp_counts[lane] : W_pools;
            int v2 = (lane < 16) ? s_best_off[lane] : W_pools;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                v1 = min(v1, __shfl_down_sync(0xffffffffu, v1, o));
                v2 = min(v2, __shfl_down_sync(0xffffffffu, v2, o));
            }
            if (lane == 0) {
                s_chosen_off = (v1 < W_pools) ? v1 : (W_pools + v2);
            }
        }
        __syncthreads();

        int chosen = s_chosen_off;
        bool used_sweep2 = (chosen >= W_pools);
        int victim_off = used_sweep2 ? (chosen - W_pools) : chosen;
        int out_i = s_miss_base + m;
        if (victim_off >= W_pools || out_i >= max_miss_items) {
            // All W_pools slots are pinned by this step (wide verify overflow) or
            // miss buffer cap reached: restore p2s[p] = -1 so pack kernel uses direct UVA fallback.
            if (tid == 0) {
                p2s[p] = -1;
                if (out_i < max_miss_items) {
                    miss_items[4 * out_i + 0] = -1;
                }
            }
            __syncthreads();
            continue;
        }

        // Clear ref_bit on all unpinned slots passed before victim (or full sweep 1 + prefix of sweep 2)
        int clear_limit = used_sweep2 ? W_pools : victim_off;
        for (int off = tid; off < clear_limit; off += blockDim.x) {
            int s = hand + off;
            if (s >= W_pools) s -= W_pools;
            bool pin = ((s_pinned[s >> 5] >> (s & 31)) & 1u) != 0u;
            if (!pin) rbit[s] = 0;
        }
        __syncthreads();

        int victim = hand + victim_off;
        if (victim >= W_pools) victim -= W_pools;
        if (tid == 0) {
            int old_p = s2p[victim];
            if (old_p >= 0 && old_p < max_pools) {
                p2s[old_p] = -1;
            }
            s2p[victim] = p;
            p2s[p] = victim;
            rbit[victim] = 1;
            s_pinned[victim >> 5] |= (1u << (victim & 31));
            int out_i = s_miss_base + m;
            if (out_i < max_miss_items) {
                miss_items[4 * out_i + 0] = r;
                miss_items[4 * out_i + 1] = p;
                miss_items[4 * out_i + 2] = victim;
                miss_items[4 * out_i + 3] = s_max_slen;
            }
        }
        hand = victim + 1;
        if (hand >= W_pools) hand = 0;
        __syncthreads();
    }

    if (tid == 0) {
        clock_hand[r] = hand;
    }
}

// =========================================================================
// Kernel 4b: Persistent 4*SM-wave coalesced UVA miss fill into GPU hot slab
// =========================================================================
template <typename T>
__global__ void qsa_uva_fill_misses_kernel(
    const int64_t* __restrict__ host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* __restrict__ req_to_token,
    int max_ctx,
    const int32_t* __restrict__ miss_items,
    const int32_t* __restrict__ d_total_misses,
    int max_miss_items,
    T* __restrict__ hot_k,
    T* __restrict__ hot_v,
    int W_pools,
    int compress_ratio,
    int page_size,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs
) {
    int total = *d_total_misses;
    if (total > max_miss_items) total = max_miss_items;
    if (total <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;

    for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
        int r = miss_items[4 * idx + 0];
        if (r <= 0) continue;
        int p = miss_items[4 * idx + 1];
        int hslot = miss_items[4 * idx + 2];
        int slen = miss_items[4 * idx + 3];
        int tok0 = p * compress_ratio;
        int n_tok = slen - tok0;
        if (n_tok > compress_ratio) n_tok = compress_ratio;
        if (n_tok <= 0) continue;

        int total_items = n_tok * H_kv;
        for (int item = warp_id; item < total_items; item += num_warps) {
            int c = item / H_kv;
            int h = item - c * H_kv;
            int t = tok0 + c;
            int full_slot = req_to_token[static_cast<int64_t>(r) * max_ctx + t];
            if (full_slot <= 0) continue;
            int page_id = full_slot / page_size;
            int tip = full_slot - page_id * page_size;
            if (page_id < 0 || page_id >= max_pages) continue;
            const uint8_t* page_base = reinterpret_cast<const uint8_t*>(
                host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
            );
            if (page_base == nullptr) continue;
            int64_t dst_off =
                ((((static_cast<int64_t>(r) * W_pools + hslot) * compress_ratio + c) * H_kv) + h) * D;
            _load_host_token_warp<T>(
                page_base, tip, h, H_kv, D, quant_tag, off_v, off_ks, off_vs,
                hot_k + dst_off, hot_v + dst_off, lane
            );
        }
    }
}

// =========================================================================
// Kernel 4c: Prefix sum valid_counts -> cu_seqlens_k (1 block, static)
// =========================================================================
__global__ void qsa_prefix_sum_cu_k_kernel(
    const int32_t* __restrict__ valid_counts,
    int32_t* __restrict__ cu_seqlens_k,
    int batch
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int acc = 0;
        cu_seqlens_k[0] = 0;
        for (int i = 0; i < batch; ++i) {
            acc += valid_counts[i];
            cu_seqlens_k[i + 1] = acc;
        }
    }
}

// =========================================================================
// Kernel 4d: Compact pack from GPU hot slab (+ UVA overflow fallback)
// =========================================================================
template <typename T>
__global__ void qsa_pack_from_hot_kernel(
    const T* __restrict__ hot_k,
    const T* __restrict__ hot_v,
    const int32_t* __restrict__ pool_to_slot,
    const int64_t* __restrict__ host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* __restrict__ req_to_token,
    int max_ctx,
    const int32_t* __restrict__ row_req_pool_indices,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ valid_counts,
    const int32_t* __restrict__ cu_seqlens_k,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int batch,
    int topk,
    int zero_fill_cols,
    int max_reqs,
    int max_pools,
    int W_pools,
    int compress_ratio,
    int page_size,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs
) {
    // Grid: (batch, ceil(num_cols / 4)), Block: 128 threads = 4 warps (1 warp per col * H_kv)
    int row = blockIdx.x;
    int col_base = blockIdx.y * 4;
    if (row >= batch) return;

    int num_cols = (zero_fill_cols > 0) ? zero_fill_cols : topk;
    int vcnt = valid_counts[row];
    int r = row_req_pool_indices[row];
    int slen = seq_lens[row];
    int64_t out_row_base = (zero_fill_cols > 0)
        ? (static_cast<int64_t>(row) * zero_fill_cols)
        : static_cast<int64_t>(cu_seqlens_k[row]);

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = col_base + warp_id;
    if (col >= num_cols) return;

    if (col >= vcnt || col >= topk || r <= 0 || r >= max_reqs) {
        if (zero_fill_cols > 0) {
            for (int h = 0; h < H_kv; ++h) {
                T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
                T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
                for (int d = lane; d < D; d += 32) {
                    dk[d] = _from_f32<T>(0.0f);
                    dv[d] = _from_f32<T>(0.0f);
                }
            }
        }
        return;
    }

    int tok = topk_indices[static_cast<int64_t>(row) * topk + col];
    if (tok < 0 || tok >= slen) {
        if (zero_fill_cols > 0) {
            for (int h = 0; h < H_kv; ++h) {
                T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
                T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
                for (int d = lane; d < D; d += 32) {
                    dk[d] = _from_f32<T>(0.0f);
                    dv[d] = _from_f32<T>(0.0f);
                }
            }
        }
        return;
    }

    int p = tok / compress_ratio;
    int c = tok - p * compress_ratio;
    int hslot = (p < max_pools) ? pool_to_slot[static_cast<int64_t>(r) * max_pools + p] : -1;

    if (hslot >= 0 && hslot < W_pools) {
        for (int h = 0; h < H_kv; ++h) {
            int64_t src_off =
                ((((static_cast<int64_t>(r) * W_pools + hslot) * compress_ratio + c) * H_kv) + h) * D;
            T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
            T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
            _copy_vec_t_warp<T>(hot_k + src_off, dk, D, lane);
            _copy_vec_t_warp<T>(hot_v + src_off, dv, D, lane);
        }
    } else {
        // Direct UVA overflow fallback (rare wide-verify overflow when all W_pools are pinned)
        int full_slot = req_to_token[static_cast<int64_t>(r) * max_ctx + tok];
        if (full_slot <= 0) return;
        int page_id = full_slot / page_size;
        int tip = full_slot - page_id * page_size;
        if (page_id < 0 || page_id >= max_pages) return;
        const uint8_t* page_base = reinterpret_cast<const uint8_t*>(
            host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
        );
        if (page_base == nullptr) return;
        for (int h = 0; h < H_kv; ++h) {
            T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
            T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
            _load_host_token_warp<T>(
                page_base, tip, h, H_kv, D, quant_tag, off_v, off_ks, off_vs, dk, dv, lane
            );
        }
    }
}

extern "C" {

int qsa_host_get_device_pointer(void* host_ptr, uint64_t* dev_ptr_out) {
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    *dev_ptr_out = reinterpret_cast<uint64_t>(dev_ptr);
    return 0;
}

int qsa_store_tokens_uva_launch(
    const void* k_in,
    const void* v_in,
    const int64_t* out_cache_loc,
    const int64_t* host_page_ptrs,
    int layer_idx,
    int max_pages,
    int page_size,
    int N,
    int H_kv,
    int D,
    int dtype_tag,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const int32_t* req_pool_indices,
    const int32_t* positions,
    const int32_t* pool_to_slot,
    void* hot_k,
    void* hot_v,
    int max_reqs,
    int max_pools,
    int W_pools,
    int compress_ratio,
    uintptr_t stream_raw
) {
    if (N <= 0 || H_kv <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    dim3 grid(N, H_kv);
    dim3 block(32);
    if (dtype_tag == 0) {
        qsa_store_tokens_uva_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_in),
            reinterpret_cast<const __half*>(v_in),
            out_cache_loc, host_page_ptrs, layer_idx, max_pages, page_size,
            N, H_kv, D, quant_tag, off_v, off_ks, off_vs,
            req_pool_indices, positions, pool_to_slot,
            reinterpret_cast<__half*>(hot_k), reinterpret_cast<__half*>(hot_v),
            max_reqs, max_pools, W_pools, compress_ratio
        );
    } else if (dtype_tag == 1) {
        qsa_store_tokens_uva_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_in),
            reinterpret_cast<const __nv_bfloat16*>(v_in),
            out_cache_loc, host_page_ptrs, layer_idx, max_pages, page_size,
            N, H_kv, D, quant_tag, off_v, off_ks, off_vs,
            req_pool_indices, positions, pool_to_slot,
            reinterpret_cast<__nv_bfloat16*>(hot_k), reinterpret_cast<__nv_bfloat16*>(hot_v),
            max_reqs, max_pools, W_pools, compress_ratio
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int qsa_reconstruct_prefill_uva_launch(
    const int32_t* topk_indices,
    const int32_t* token_to_batch_idx,
    int N_q,
    int topk,
    const int64_t* host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* req_to_token,
    int max_ctx,
    const int32_t* req_indices,
    const int32_t* cu_seqlens_k,
    const int32_t* prefix_lens,
    uint32_t* used_bits,
    int max_words,
    int max_prefix_pools,
    int B,
    void* out_k,
    void* out_v,
    int page_size,
    int compress_ratio,
    int H_kv,
    int D,
    int dtype_tag,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    uintptr_t stream_raw
) {
    if (B <= 0 || max_prefix_pools <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (used_bits != nullptr && topk_indices != nullptr && N_q > 0 && topk > 0) {
        cudaError_t zerr = cudaMemsetAsync(
            used_bits, 0, static_cast<size_t>(B) * max_words * sizeof(uint32_t), stream
        );
        if (zerr != cudaSuccess) return static_cast<int>(zerr);
        qsa_mark_used_pools_kernel<<<N_q, 128, 0, stream>>>(
            topk_indices, token_to_batch_idx, prefix_lens, used_bits,
            N_q, topk, max_words, compress_ratio
        );
    }
    dim3 grid(max_prefix_pools, B);
    dim3 block(128);
    if (dtype_tag == 0) {
        qsa_reconstruct_prefill_uva_kernel<__half><<<grid, block, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens, used_bits, max_words,
            reinterpret_cast<__half*>(out_k), reinterpret_cast<__half*>(out_v),
            page_size, compress_ratio, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else if (dtype_tag == 1) {
        qsa_reconstruct_prefill_uva_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens, used_bits, max_words,
            reinterpret_cast<__nv_bfloat16*>(out_k), reinterpret_cast<__nv_bfloat16*>(out_v),
            page_size, compress_ratio, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int qsa_clock_admit_fill_pack_launch(
    const int32_t* topk_indices,
    const int32_t* seq_lens,
    const int32_t* row_req_pool_indices,
    int batch,
    int rows_per_req,
    int topk,
    int zero_fill_cols,
    int compress_ratio,
    int32_t* pool_to_slot,
    int32_t* slot_to_pool,
    uint8_t* ref_bit,
    int32_t* clock_hand,
    int32_t* req_owner,
    int max_reqs,
    int max_pools,
    int W_pools,
    int32_t* miss_items,
    int max_miss_items,
    int32_t* d_total_misses,
    const int64_t* host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* req_to_token,
    int max_ctx,
    void* hot_k,
    void* hot_v,
    int32_t* valid_counts,
    int32_t* cu_seqlens_k,
    void* out_k,
    void* out_v,
    int page_size,
    int H_kv,
    int D,
    int dtype_tag,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int fill_blocks,
    uintptr_t stream_raw
) {
    if (batch <= 0 || topk <= 0) return 0;
    if (W_pools <= 0 || W_pools > QSA_MAX_W_WORDS * 32) return -2;
    if (rows_per_req <= 0) rows_per_req = 1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);

    cudaError_t zerr = cudaMemsetAsync(d_total_misses, 0, sizeof(int32_t), stream);
    if (zerr != cudaSuccess) return static_cast<int>(zerr);
    zerr = cudaMemsetAsync(req_owner, 0xff, static_cast<size_t>(max_reqs) * sizeof(int32_t), stream);
    if (zerr != cudaSuccess) return static_cast<int>(zerr);

    int num_reqs = (batch + rows_per_req - 1) / rows_per_req;
    qsa_clock_admit_kernel<<<num_reqs, 512, 0, stream>>>(
        topk_indices, seq_lens, row_req_pool_indices,
        batch, rows_per_req, topk, compress_ratio,
        pool_to_slot, slot_to_pool, ref_bit, clock_hand, req_owner,
        max_reqs, max_pools, W_pools,
        miss_items, max_miss_items, d_total_misses, valid_counts
    );

    if (cu_seqlens_k != nullptr && zero_fill_cols == 0) {
        qsa_prefix_sum_cu_k_kernel<<<1, 1, 0, stream>>>(valid_counts, cu_seqlens_k, batch);
    }

    int fb = (fill_blocks > 0) ? fill_blocks : 128;
    int num_cols = (zero_fill_cols > 0) ? zero_fill_cols : topk;
    dim3 pack_grid(batch, (num_cols + 3) / 4);

    if (dtype_tag == 0) {
        qsa_uva_fill_misses_kernel<__half><<<fb, 128, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            miss_items, d_total_misses, max_miss_items,
            reinterpret_cast<__half*>(hot_k), reinterpret_cast<__half*>(hot_v),
            W_pools, compress_ratio, page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
        qsa_pack_from_hot_kernel<__half><<<pack_grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(hot_k), reinterpret_cast<const __half*>(hot_v),
            pool_to_slot, host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            row_req_pool_indices, topk_indices, seq_lens, valid_counts, cu_seqlens_k,
            reinterpret_cast<__half*>(out_k), reinterpret_cast<__half*>(out_v),
            batch, topk, zero_fill_cols, max_reqs, max_pools, W_pools, compress_ratio,
            page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else if (dtype_tag == 1) {
        qsa_uva_fill_misses_kernel<__nv_bfloat16><<<fb, 128, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            miss_items, d_total_misses, max_miss_items,
            reinterpret_cast<__nv_bfloat16*>(hot_k), reinterpret_cast<__nv_bfloat16*>(hot_v),
            W_pools, compress_ratio, page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
        qsa_pack_from_hot_kernel<__nv_bfloat16><<<pack_grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hot_k), reinterpret_cast<const __nv_bfloat16*>(hot_v),
            pool_to_slot, host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            row_req_pool_indices, topk_indices, seq_lens, valid_counts, cu_seqlens_k,
            reinterpret_cast<__nv_bfloat16*>(out_k), reinterpret_cast<__nv_bfloat16*>(out_v),
            batch, topk, zero_fill_cols, max_reqs, max_pools, W_pools, compress_ratio,
            page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
"""


class _QsaSglangCudaLib:
    def __init__(self, cdll: ctypes.CDLL) -> None:
        self._cdll = cdll
        self._get_dev_ptr = cdll.qsa_host_get_device_pointer
        self._get_dev_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self._get_dev_ptr.restype = ctypes.c_int

        self._store = cdll.qsa_store_tokens_uva_launch
        self._store.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        self._store.restype = ctypes.c_int

        self._recon = cdll.qsa_reconstruct_prefill_uva_launch
        self._recon.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_uint64,
        ]
        self._recon.restype = ctypes.c_int

        self._admit_pack = cdll.qsa_clock_admit_fill_pack_launch
        self._admit_pack.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_uint64,
        ]
        self._admit_pack.restype = ctypes.c_int

    def get_host_device_pointer(self, host_tensor: torch.Tensor) -> int:
        out = ctypes.c_uint64(0)
        rc = self._get_dev_ptr(ctypes.c_void_p(host_tensor.data_ptr()), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with rc={rc}")
        return int(out.value)

    def store_tokens_uva(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_cache_loc: torch.Tensor,
        host_page_ptrs: torch.Tensor,
        *,
        layer_idx: int,
        page_size: int,
        quant_tag: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        req_pool_indices: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        pool_to_slot: torch.Tensor | None = None,
        hot_k: torch.Tensor | None = None,
        hot_v: torch.Tensor | None = None,
        compress_ratio: int = 4,
    ) -> None:
        kc = k.contiguous()
        vc = v.contiguous()
        loc = out_cache_loc.to(dtype=torch.int64).contiguous()
        N, H_kv, D = kc.shape
        if N == 0:
            return
        max_pages = int(host_page_ptrs.shape[1])
        r_ptr = 0
        p_ptr = 0
        p2s_ptr = 0
        hk_ptr = 0
        hv_ptr = 0
        max_reqs = 0
        max_pools = 0
        W_pools = 0
        if (
            req_pool_indices is not None
            and positions is not None
            and pool_to_slot is not None
            and hot_k is not None
            and hot_v is not None
        ):
            r_t = req_pool_indices.to(dtype=torch.int32).contiguous()
            pos_t = positions.to(dtype=torch.int32).contiguous()
            r_ptr = r_t.data_ptr()
            p_ptr = pos_t.data_ptr()
            p2s_ptr = pool_to_slot.data_ptr()
            hk_ptr = hot_k.data_ptr()
            hv_ptr = hot_v.data_ptr()
            max_reqs, max_pools = int(pool_to_slot.shape[0]), int(pool_to_slot.shape[1])
            W_pools = int(hot_k.shape[1])
        stream = torch.cuda.current_stream(kc.device).cuda_stream
        rc = self._store(
            kc.data_ptr(), vc.data_ptr(), loc.data_ptr(), host_page_ptrs.data_ptr(),
            int(layer_idx), max_pages, int(page_size), int(N), int(H_kv), int(D),
            _dtype_tag(kc.dtype), int(quant_tag), int(off_v), int(off_ks), int(off_vs),
            r_ptr, p_ptr, p2s_ptr, hk_ptr, hv_ptr,
            max_reqs, max_pools, W_pools, int(compress_ratio), stream,
        )
        if rc != 0:
            raise RuntimeError(f"qsa_store_tokens_uva_launch failed with rc={rc}")

    def reconstruct_prefill_uva(
        self,
        *,
        topk_indices: torch.Tensor | None,
        token_to_batch_idx: torch.Tensor | None,
        host_page_ptrs: torch.Tensor,
        layer_idx: int,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        prefix_lens: torch.Tensor,
        used_bits: torch.Tensor | None,
        max_prefix_pools: int,
        out_k: torch.Tensor,
        out_v: torch.Tensor,
        page_size: int,
        compress_ratio: int,
        quant_tag: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
    ) -> None:
        B = int(req_indices.shape[0])
        if B == 0 or max_prefix_pools <= 0:
            return
        max_pages = int(host_page_ptrs.shape[1])
        max_ctx = int(req_to_token.shape[1])
        H_kv, D = int(out_k.shape[1]), int(out_k.shape[2])
        req_i32 = req_indices.to(dtype=torch.int32).contiguous()
        cuk_i32 = cu_seqlens_k.to(dtype=torch.int32).contiguous()
        plen_i32 = prefix_lens.to(dtype=torch.int32).contiguous()
        rtt_i32 = req_to_token if req_to_token.dtype == torch.int32 and req_to_token.is_contiguous() else req_to_token.to(dtype=torch.int32).contiguous()
        N_q = 0
        topk = 0
        topk_ptr = 0
        t2b_ptr = 0
        ub_ptr = 0
        max_words = 0
        if topk_indices is not None and token_to_batch_idx is not None and used_bits is not None:
            tk_i32 = topk_indices if topk_indices.dtype == torch.int32 and topk_indices.is_contiguous() else topk_indices.to(dtype=torch.int32).contiguous()
            t2b_i32 = token_to_batch_idx if token_to_batch_idx.dtype == torch.int32 and token_to_batch_idx.is_contiguous() else token_to_batch_idx.to(dtype=torch.int32).contiguous()
            N_q, topk = int(tk_i32.shape[0]), int(tk_i32.shape[1])
            topk_ptr = tk_i32.data_ptr()
            t2b_ptr = t2b_i32.data_ptr()
            ub_ptr = used_bits.data_ptr()
            max_words = int(used_bits.shape[1])
        stream = torch.cuda.current_stream(out_k.device).cuda_stream
        rc = self._recon(
            topk_ptr, t2b_ptr, N_q, topk,
            host_page_ptrs.data_ptr(), int(layer_idx), max_pages,
            rtt_i32.data_ptr(), max_ctx,
            req_i32.data_ptr(), cuk_i32.data_ptr(), plen_i32.data_ptr(),
            ub_ptr, max_words, int(max_prefix_pools), B,
            out_k.data_ptr(), out_v.data_ptr(),
            int(page_size), int(compress_ratio), H_kv, D,
            _dtype_tag(out_k.dtype), int(quant_tag), int(off_v), int(off_ks), int(off_vs),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"qsa_reconstruct_prefill_uva_launch failed with rc={rc}")

    def clock_admit_fill_and_pack(
        self,
        *,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        row_req_pool_indices: torch.Tensor,
        rows_per_req: int,
        zero_fill_cols: int,
        compress_ratio: int,
        pool_to_slot: torch.Tensor,
        slot_to_pool: torch.Tensor,
        ref_bit: torch.Tensor,
        clock_hand: torch.Tensor,
        req_owner: torch.Tensor,
        miss_items: torch.Tensor,
        d_total_misses: torch.Tensor,
        host_page_ptrs: torch.Tensor,
        layer_idx: int,
        req_to_token: torch.Tensor,
        hot_k: torch.Tensor,
        hot_v: torch.Tensor,
        valid_counts: torch.Tensor,
        cu_seqlens_k: torch.Tensor | None,
        out_k: torch.Tensor,
        out_v: torch.Tensor,
        page_size: int,
        quant_tag: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        fill_blocks: int,
    ) -> None:
        batch, topk = int(topk_indices.shape[0]), int(topk_indices.shape[1])
        if batch == 0 or topk == 0:
            return
        tk = topk_indices if topk_indices.dtype == torch.int32 and topk_indices.is_contiguous() else topk_indices.to(dtype=torch.int32).contiguous()
        sl = seq_lens if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous() else seq_lens.to(dtype=torch.int32).contiguous()
        rr = row_req_pool_indices if row_req_pool_indices.dtype == torch.int32 and row_req_pool_indices.is_contiguous() else row_req_pool_indices.to(dtype=torch.int32).contiguous()
        rtt = req_to_token if req_to_token.dtype == torch.int32 and req_to_token.is_contiguous() else req_to_token.to(dtype=torch.int32).contiguous()
        max_reqs, max_pools = int(pool_to_slot.shape[0]), int(pool_to_slot.shape[1])
        W_pools = int(hot_k.shape[1])
        H_kv, D = int(out_k.shape[1]), int(out_k.shape[2])
        max_pages = int(host_page_ptrs.shape[1])
        max_ctx = int(rtt.shape[1])
        max_miss_items = int(miss_items.shape[0])
        cuk_ptr = cu_seqlens_k.data_ptr() if cu_seqlens_k is not None else 0
        stream = torch.cuda.current_stream(out_k.device).cuda_stream
        rc = self._admit_pack(
            tk.data_ptr(), sl.data_ptr(), rr.data_ptr(),
            batch, int(rows_per_req), topk, int(zero_fill_cols), int(compress_ratio),
            pool_to_slot.data_ptr(), slot_to_pool.data_ptr(), ref_bit.data_ptr(), clock_hand.data_ptr(),
            req_owner.data_ptr(),
            max_reqs, max_pools, W_pools,
            miss_items.data_ptr(), max_miss_items, d_total_misses.data_ptr(),
            host_page_ptrs.data_ptr(), int(layer_idx), max_pages, rtt.data_ptr(), max_ctx,
            hot_k.data_ptr(), hot_v.data_ptr(),
            valid_counts.data_ptr(), cuk_ptr, out_k.data_ptr(), out_v.data_ptr(),
            int(page_size), H_kv, D, _dtype_tag(out_k.dtype), int(quant_tag),
            int(off_v), int(off_ks), int(off_vs), int(fill_blocks), stream,
        )
        if rc != 0:
            raise RuntimeError(f"qsa_clock_admit_fill_pack_launch failed with rc={rc}")


def get_qsa_sglang_cuda_lib(device: torch.device | str | None = None) -> _QsaSglangCudaLib | None:
    """Compile (cached) and load the QSA SGLang CUDA extension, or return None on CPU / disabled."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if os.environ.get("OASISKV_DISABLE_QSA_CUDA", "0").strip().lower() in ("1", "true", "yes"):
        return None
    from ._cuda_ext_cache import build_or_load_cuda_so, load_verified_cuda_cdll, require_nvidia_cuda

    require_nvidia_cuda("OasisKV SGLang QSA")
    cap = torch.cuda.get_device_capability(dev)
    with _QSA_CUDA_LOCK:
        if cap in _QSA_CUDA_LIBS:
            return _QSA_CUDA_LIBS[cap]
        arch = f"sm_{cap[0]}{cap[1]}"
        digest = hashlib.sha256(f"{arch}\n{_CUDA_SRC}".encode("utf-8")).hexdigest()[:12]
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).is_file():
            _logger.warning("nvcc not found; falling back to PyTorch QSA reference")
            _QSA_CUDA_LIBS[cap] = None
            return None
        try:
            so_path = build_or_load_cuda_so(
                subdir="qsa_sglang",
                stem=f"liboasiskv_qsa_sglang_{arch}_{digest}",
                cuda_src=_CUDA_SRC,
                arch=arch,
                nvcc=nvcc,
            )
        except RuntimeError as exc:
            _logger.warning(
                "QSA SGLang CUDA build failed (arch=%s); falling back to PyTorch reference: %s",
                arch, str(exc).strip()[:400],
            )
            _QSA_CUDA_LIBS[cap] = None
            return None
        wrapper = _QsaSglangCudaLib(load_verified_cuda_cdll(so_path))
        _QSA_CUDA_LIBS[cap] = wrapper
        return wrapper


# =========================================================================
# Exact PyTorch Reference Helpers (CPU unit tests & GPU parity checks)
# =========================================================================

@torch.no_grad()
def ref_quantize_int8_vec(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    max_abs = xf.abs().amax(dim=-1)
    nonzero = max_abs > _SCALE_MIN
    scale = torch.where(nonzero, max_abs / 127.0, torch.ones_like(max_abs))
    inv_scale = torch.where(nonzero, 127.0 / max_abs.clamp(min=_SCALE_MIN), torch.zeros_like(max_abs))
    q = torch.round(xf * inv_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float32)


@torch.no_grad()
def ref_dequantize_int8_vec(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scale.float().unsqueeze(-1)).to(out_dtype)
