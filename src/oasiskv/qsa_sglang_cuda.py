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

template <typename T>
__device__ __forceinline__ uint32_t _pack2_from_f32(float a, float b);
template <>
__device__ __forceinline__ uint32_t _pack2_from_f32<__half>(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}
template <>
__device__ __forceinline__ uint32_t _pack2_from_f32<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

template <typename T>
__device__ __forceinline__ uint2 _dequant4_i8(uint32_t w, float scale) {
    float f0 = static_cast<float>(static_cast<int8_t>(w & 0xffu)) * scale;
    float f1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)) * scale;
    float f2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)) * scale;
    float f3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xffu)) * scale;
    return make_uint2(_pack2_from_f32<T>(f0, f1), _pack2_from_f32<T>(f2, f3));
}

template <typename T>
__device__ __forceinline__ void _dequant_store16_i8(uint4 packed, float scale, uint4* dst4, int g) {
    uint2 a = _dequant4_i8<T>(packed.x, scale);
    uint2 b = _dequant4_i8<T>(packed.y, scale);
    uint2 c = _dequant4_i8<T>(packed.z, scale);
    uint2 d = _dequant4_i8<T>(packed.w, scale);
    dst4[2 * g]     = make_uint4(a.x, a.y, b.x, b.y);
    dst4[2 * g + 1] = make_uint4(c.x, c.y, d.x, d.y);
}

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
    // Fast 1-pass vectorized path for D == 256 (Qwen4): 1x uint4 HBM read + 1x uint2 coalesced PCIe store per lane
    if (
        D == 256 &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_q) & 7u) == 0u)
    ) {
        uint4 raw = reinterpret_cast<const uint4*>(src)[lane];
        const T* t_ptr = reinterpret_cast<const T*>(&raw);
        float vals[8];
        float local_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vf = _to_f32(t_ptr[j]);
            vals[j] = vf;
            local_max = fmaxf(local_max, fabsf(vf));
        }
        float max_abs = _warp_max_f32(local_max);
        float scale = (max_abs > 1e-30f) ? __fdiv_rn(max_abs, 127.0f) : 1.0f;
        float inv_scale = (max_abs > 1e-30f) ? __fdiv_rn(127.0f, max_abs) : 0.0f;
        if (lane == 0) {
            *dst_scale = scale;
        }
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qi = __float2int_rn(vals[j] * inv_scale);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            w0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (j * 8));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int qi = __float2int_rn(vals[j + 4] * inv_scale);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            w1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (j * 8));
        }
        reinterpret_cast<uint2*>(dst_q)[lane] = make_uint2(w0, w1);
        return;
    }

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
            _dequant_store16_i8<T>(sq4[g], scale, dst4, g);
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

// Full-warp, all-heads coalesced token load (100% warp utilization on Qwen4 H_kv=2, D=256,
// issuing K_i8 + V_i8 + scales in flight simultaneously across PCIe UVA).
template <typename T>
__device__ __forceinline__ void _load_host_token_all_heads_warp(
    const uint8_t* __restrict__ page_base,
    int tip,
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
    int64_t tok_vec_base = static_cast<int64_t>(tip) * H_kv;
    if (quant_tag == 1) {
        const int8_t* kq = reinterpret_cast<const int8_t*>(page_base) + tok_vec_base * D;
        const int8_t* vq = reinterpret_cast<const int8_t*>(page_base + off_v) + tok_vec_base * D;
        const bool fast =
            (H_kv <= 32) &&
            ((D & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(kq) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(vq) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_k) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_v) & 15u) == 0u);
        if (fast) {
            const float* ks_ptr = reinterpret_cast<const float*>(page_base + off_ks) + tok_vec_base;
            const float* vs_ptr = reinterpret_cast<const float*>(page_base + off_vs) + tok_vec_base;
            float my_ks = (lane < H_kv) ? ks_ptr[lane] : 0.0f;
            float my_vs = (lane < H_kv) ? vs_ptr[lane] : 0.0f;
            const uint4* kq4 = reinterpret_cast<const uint4*>(kq);
            const uint4* vq4 = reinterpret_cast<const uint4*>(vq);
            uint4* dk4 = reinterpret_cast<uint4*>(dst_k);
            uint4* dv4 = reinterpret_cast<uint4*>(dst_v);
            int head_chunks = D >> 4;
            int n16 = H_kv * head_chunks;
            for (int g0 = 0; g0 < n16; g0 += 32) {
                int g = g0 + lane;
                int h = (g < n16) ? (g / head_chunks) : 0;
                uint4 pk = (g < n16) ? kq4[g] : make_uint4(0u, 0u, 0u, 0u);
                uint4 pv = (g < n16) ? vq4[g] : make_uint4(0u, 0u, 0u, 0u);
                float ks = __shfl_sync(0xffffffffu, my_ks, h);
                float vs = __shfl_sync(0xffffffffu, my_vs, h);
                if (g < n16) {
                    _dequant_store16_i8<T>(pk, ks, dk4, g);
                    _dequant_store16_i8<T>(pv, vs, dv4, g);
                }
            }
            return;
        }
    } else {
        const T* hk = reinterpret_cast<const T*>(page_base) + tok_vec_base * D;
        const T* hv = reinterpret_cast<const T*>(page_base + off_v) + tok_vec_base * D;
        int total_elems = H_kv * D;
        const bool aligned16 =
            ((total_elems & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(hk) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(hv) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_k) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst_v) & 15u) == 0u);
        if (aligned16) {
            const uint4* sk4 = reinterpret_cast<const uint4*>(hk);
            const uint4* sv4 = reinterpret_cast<const uint4*>(hv);
            uint4* dk4 = reinterpret_cast<uint4*>(dst_k);
            uint4* dv4 = reinterpret_cast<uint4*>(dst_v);
            int n4 = total_elems >> 3;
            for (int i = lane; i < n4; i += 32) {
                uint4 pk = sk4[i];
                uint4 pv = sv4[i];
                dk4[i] = pk;
                dv4[i] = pv;
            }
            return;
        }
    }
    for (int h = 0; h < H_kv; ++h) {
        _load_host_token_warp<T>(
            page_base, tip, h, H_kv, D, quant_tag, off_v, off_ks, off_vs,
            dst_k + static_cast<int64_t>(h) * D,
            dst_v + static_cast<int64_t>(h) * D,
            lane
        );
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
    if (slot < page_size) return;  // dummy page 0 / padding sink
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
    int max_reqs,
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
    if (r < 0 || r >= max_reqs) return;
    int64_t out_base = cu_seqlens_k[b];
    int n_tok = plen - tok0;
    if (n_tok > compress_ratio) n_tok = compress_ratio;
    int64_t tok_stride = static_cast<int64_t>(H_kv) * D;

    for (int c = warp_id; c < n_tok; c += num_warps) {
        int t = tok0 + c;
        if (t < 0 || t >= max_ctx) continue;
        int slot = req_to_token[static_cast<int64_t>(r) * max_ctx + t];
        if (slot < page_size) continue;
        int page_id = slot / page_size;
        int tip = slot - page_id * page_size;
        if (page_id < 0 || page_id >= max_pages) continue;
        const uint8_t* page_base = reinterpret_cast<const uint8_t*>(
            host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
        );
        if (page_base == nullptr) continue;
        T* dst_k = out_k + (out_base + t) * tok_stride;
        T* dst_v = out_v + (out_base + t) * tok_stride;
        _load_host_token_all_heads_warp<T>(
            page_base, tip, H_kv, D, quant_tag, off_v, off_ks, off_vs, dst_k, dst_v, lane
        );
    }
}

// =========================================================================
// Kernel 3b: Persistent bounded-SM dense prefix UVA prefetch (2 tokens/warp ILP)
// =========================================================================
template <typename T>
__global__ void qsa_reconstruct_prefill_dense_uva_kernel(
    const int64_t* __restrict__ host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* __restrict__ req_to_token,
    int max_reqs,
    int max_ctx,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ cu_seqlens_k,
    const int32_t* __restrict__ prefix_lens,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int page_size,
    int H_kv,
    int D,
    int quant_tag,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs
) {
    // Grid: (persistent_blocks_per_req, B), Block: 256 threads = 8 warps, 16 tokens per tile (2/warp)
    int b = blockIdx.y;
    int plen = prefix_lens[b];
    if (plen <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = req_indices[b];
    if (r < 0 || r >= max_reqs) return;
    int64_t out_base = cu_seqlens_k[b];
    const int32_t* rtt_row = req_to_token + static_cast<int64_t>(r) * max_ctx;
    const int64_t* layer_ptrs = host_page_ptrs + static_cast<int64_t>(layer_idx) * max_pages;
    int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
    int n_tiles = (plen + 15) >> 4;

    const bool fast_2tok_i8 =
        (quant_tag == 1) &&
        (H_kv <= 32) &&
        ((D & 15) == 0) &&
        ((H_kv * (D >> 4)) == 32) &&
        ((reinterpret_cast<uintptr_t>(out_k) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_v) & 15u) == 0u);
    int head_chunks = D >> 4;
    int h_lane = (fast_2tok_i8 && head_chunks > 0) ? (lane / head_chunks) : 0;

    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        int t0 = (tile << 4) + warp_id;
        int t1 = t0 + 8;

        const uint8_t* pb0 = nullptr;
        int tip0 = 0;
        if (t0 < plen && t0 < max_ctx) {
            int slot0 = rtt_row[t0];
            if (slot0 >= page_size) {
                int pid0 = slot0 / page_size;
                if (pid0 >= 0 && pid0 < max_pages) {
                    pb0 = reinterpret_cast<const uint8_t*>(layer_ptrs[pid0]);
                    tip0 = slot0 - pid0 * page_size;
                }
            }
        }

        const uint8_t* pb1 = nullptr;
        int tip1 = 0;
        if (t1 < plen && t1 < max_ctx) {
            int slot1 = rtt_row[t1];
            if (slot1 >= page_size) {
                int pid1 = slot1 / page_size;
                if (pid1 >= 0 && pid1 < max_pages) {
                    pb1 = reinterpret_cast<const uint8_t*>(layer_ptrs[pid1]);
                    tip1 = slot1 - pid1 * page_size;
                }
            }
        }

        if (fast_2tok_i8) {
            uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pv1 = make_uint4(0u, 0u, 0u, 0u);
            float my_ks0 = 0.0f, my_vs0 = 0.0f;
            float my_ks1 = 0.0f, my_vs1 = 0.0f;

            // Issue both tokens' K_i8, V_i8, and scale PCIe loads together for 2x latency hiding
            if (pb0 != nullptr) {
                int64_t vb0 = static_cast<int64_t>(tip0) * H_kv;
                pk0 = reinterpret_cast<const uint4*>(pb0 + vb0 * D)[lane];
                pv0 = reinterpret_cast<const uint4*>(pb0 + off_v + vb0 * D)[lane];
                if (lane < H_kv) {
                    my_ks0 = reinterpret_cast<const float*>(pb0 + off_ks)[vb0 + lane];
                    my_vs0 = reinterpret_cast<const float*>(pb0 + off_vs)[vb0 + lane];
                }
            }
            if (pb1 != nullptr) {
                int64_t vb1 = static_cast<int64_t>(tip1) * H_kv;
                pk1 = reinterpret_cast<const uint4*>(pb1 + vb1 * D)[lane];
                pv1 = reinterpret_cast<const uint4*>(pb1 + off_v + vb1 * D)[lane];
                if (lane < H_kv) {
                    my_ks1 = reinterpret_cast<const float*>(pb1 + off_ks)[vb1 + lane];
                    my_vs1 = reinterpret_cast<const float*>(pb1 + off_vs)[vb1 + lane];
                }
            }

            float ks0 = __shfl_sync(0xffffffffu, my_ks0, h_lane);
            float vs0 = __shfl_sync(0xffffffffu, my_vs0, h_lane);
            float ks1 = __shfl_sync(0xffffffffu, my_ks1, h_lane);
            float vs1 = __shfl_sync(0xffffffffu, my_vs1, h_lane);

            if (pb0 != nullptr) {
                uint4* dk0 = reinterpret_cast<uint4*>(out_k + (out_base + t0) * tok_stride);
                uint4* dv0 = reinterpret_cast<uint4*>(out_v + (out_base + t0) * tok_stride);
                _dequant_store16_i8<T>(pk0, ks0, dk0, lane);
                _dequant_store16_i8<T>(pv0, vs0, dv0, lane);
            }
            if (pb1 != nullptr) {
                uint4* dk1 = reinterpret_cast<uint4*>(out_k + (out_base + t1) * tok_stride);
                uint4* dv1 = reinterpret_cast<uint4*>(out_v + (out_base + t1) * tok_stride);
                _dequant_store16_i8<T>(pk1, ks1, dk1, lane);
                _dequant_store16_i8<T>(pv1, vs1, dv1, lane);
            }
        } else {
            if (pb0 != nullptr) {
                _load_host_token_all_heads_warp<T>(
                    pb0, tip0, H_kv, D, quant_tag, off_v, off_ks, off_vs,
                    out_k + (out_base + t0) * tok_stride,
                    out_v + (out_base + t0) * tok_stride,
                    lane
                );
            }
            if (pb1 != nullptr) {
                _load_host_token_all_heads_warp<T>(
                    pb1, tip1, H_kv, D, quant_tag, off_v, off_ks, off_vs,
                    out_k + (out_base + t1) * tok_stride,
                    out_v + (out_base + t1) * tok_stride,
                    lane
                );
            }
        }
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
    int32_t* __restrict__ req_max_slen,
    int max_reqs,
    int max_pools,
    int W_pools,
    int32_t* __restrict__ miss_items,
    int max_miss_items,
    int32_t* __restrict__ d_total_misses,
    int32_t* __restrict__ valid_counts,
    int32_t* __restrict__ compacted_topk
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

    // Phase 1: Count + order-preserving stream-compact valid tokens per row,
    // track global per-request max seq_len across duplicate blocks, and register CLOCK misses.
    for (int row = row0; row < row_end; ++row) {
        int r_row = row_req_pool_indices[row];
        int slen = (r_row > 0 && r_row < max_reqs) ? seq_lens[row] : 0;
        if (tid == 0 && r_row > 0 && r_row < max_reqs && slen > 0) {
            atomicMax(&req_max_slen[r_row], slen);
        }
        const bool admit_row = owns_clock && (r_row == r);
        if (tid == 0 && admit_row && slen > s_max_slen) s_max_slen = slen;

        const int32_t* idx_row = topk_indices + static_cast<int64_t>(row) * topk;
        int32_t* comp_row = (compacted_topk != nullptr)
            ? (compacted_topk + static_cast<int64_t>(row) * topk)
            : nullptr;
        int row_valid = 0;
        for (int chunk = 0; chunk < topk; chunk += blockDim.x) {
            int j = chunk + tid;
            int tok = (j < topk) ? idx_row[j] : -1;
            bool valid = (j < topk) && (tok >= 0) && (tok < slen);
            if (valid && admit_row) {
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
                                atomicExch(&p2s[p], -1);
                            }
                        } else if (prev_val >= 0 && prev_val < W_pools) {
                            rbit[prev_val] = 1;
                            atomicOr(&s_pinned[prev_val >> 5], 1u << (prev_val & 31));
                        }
                    }
                }
            }
            uint32_t mask = __ballot_sync(0xffffffffu, valid);
            int lane_off = __popc(mask & ((1u << lane) - 1u));
            int warp_tot = __popc(mask);
            if (lane == 0) s_warp_counts[warp] = warp_tot;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int w = 0; w < 16; ++w) {
                    s_best_off[w] = acc;
                    acc += s_warp_counts[w];
                }
                s_chosen_off = acc;
            }
            __syncthreads();
            if (valid && comp_row != nullptr) {
                comp_row[row_valid + s_best_off[warp] + lane_off] = tok;
            }
            row_valid += s_chosen_off;
            __syncthreads();
        }
        if (tid == 0) {
            valid_counts[row] = row_valid;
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
    int max_reqs,
    int max_ctx,
    const int32_t* __restrict__ req_max_slen,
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
        if (r <= 0 || r >= max_reqs) continue;
        int p = miss_items[4 * idx + 1];
        int hslot = miss_items[4 * idx + 2];
        int slen = miss_items[4 * idx + 3];
        if (req_max_slen != nullptr) {
            int r_max = req_max_slen[r];
            if (r_max > slen) slen = r_max;
        }
        if (slen > max_ctx) slen = max_ctx;
        int tok0 = p * compress_ratio;
        int n_tok = slen - tok0;
        if (n_tok > compress_ratio) n_tok = compress_ratio;
        if (n_tok <= 0) continue;

        int64_t tok_stride = static_cast<int64_t>(H_kv) * D;
        for (int c = warp_id; c < n_tok; c += num_warps) {
            int t = tok0 + c;
            if (t < 0 || t >= max_ctx) continue;
            int full_slot = req_to_token[static_cast<int64_t>(r) * max_ctx + t];
            if (full_slot < page_size) continue;
            int page_id = full_slot / page_size;
            int tip = full_slot - page_id * page_size;
            if (page_id < 0 || page_id >= max_pages) continue;
            const uint8_t* page_base = reinterpret_cast<const uint8_t*>(
                host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
            );
            if (page_base == nullptr) continue;
            int64_t dst_off =
                ((static_cast<int64_t>(r) * W_pools + hslot) * compress_ratio + c) * tok_stride;
            _load_host_token_all_heads_warp<T>(
                page_base, tip, H_kv, D, quant_tag, off_v, off_ks, off_vs,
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
    if (tok < 0 || tok >= slen || tok >= max_ctx) {
        for (int h = 0; h < H_kv; ++h) {
            T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
            T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
            for (int d = lane; d < D; d += 32) {
                dk[d] = _from_f32<T>(0.0f);
                dv[d] = _from_f32<T>(0.0f);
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
        int page_id = (full_slot >= page_size) ? (full_slot / page_size) : -1;
        int tip = (page_id >= 0) ? (full_slot - page_id * page_size) : 0;
        const uint8_t* page_base = (page_id >= 0 && page_id < max_pages)
            ? reinterpret_cast<const uint8_t*>(
                host_page_ptrs[static_cast<int64_t>(layer_idx) * max_pages + page_id]
            )
            : nullptr;
        if (page_base == nullptr) {
            for (int h = 0; h < H_kv; ++h) {
                T* dk = out_k + ((out_row_base + col) * H_kv + h) * D;
                T* dv = out_v + ((out_row_base + col) * H_kv + h) * D;
                for (int d = lane; d < D; d += 32) {
                    dk[d] = _from_f32<T>(0.0f);
                    dv[d] = _from_f32<T>(0.0f);
                }
            }
            return;
        }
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
    int max_reqs,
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
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens, used_bits, max_words,
            reinterpret_cast<__half*>(out_k), reinterpret_cast<__half*>(out_v),
            page_size, compress_ratio, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else if (dtype_tag == 1) {
        qsa_reconstruct_prefill_uva_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens, used_bits, max_words,
            reinterpret_cast<__nv_bfloat16*>(out_k), reinterpret_cast<__nv_bfloat16*>(out_v),
            page_size, compress_ratio, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int qsa_reconstruct_prefill_dense_uva_launch(
    const int64_t* host_page_ptrs,
    int layer_idx,
    int max_pages,
    const int32_t* req_to_token,
    int max_reqs,
    int max_ctx,
    const int32_t* req_indices,
    const int32_t* cu_seqlens_k,
    const int32_t* prefix_lens,
    int max_prefix,
    int B,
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
    int max_blocks,
    uintptr_t stream_raw
) {
    if (B <= 0 || max_prefix <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    int max_tiles = (max_prefix + 15) >> 4;
    int blocks_x = max_tiles;
    if (max_blocks > 0) {
        int per_b = max_blocks / B;
        if (per_b < 1) per_b = 1;
        if (blocks_x > per_b) blocks_x = per_b;
    }
    dim3 grid(blocks_x, B);
    dim3 block(256);
    if (dtype_tag == 0) {
        qsa_reconstruct_prefill_dense_uva_kernel<__half><<<grid, block, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens,
            reinterpret_cast<__half*>(out_k), reinterpret_cast<__half*>(out_v),
            page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else if (dtype_tag == 1) {
        qsa_reconstruct_prefill_dense_uva_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx,
            req_indices, cu_seqlens_k, prefix_lens,
            reinterpret_cast<__nv_bfloat16*>(out_k), reinterpret_cast<__nv_bfloat16*>(out_v),
            page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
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
    int32_t* req_max_slen,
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
    int32_t* compacted_topk,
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
    if (req_max_slen != nullptr) {
        zerr = cudaMemsetAsync(req_max_slen, 0, static_cast<size_t>(max_reqs) * sizeof(int32_t), stream);
        if (zerr != cudaSuccess) return static_cast<int>(zerr);
    }

    int num_reqs = (batch + rows_per_req - 1) / rows_per_req;
    qsa_clock_admit_kernel<<<num_reqs, 512, 0, stream>>>(
        topk_indices, seq_lens, row_req_pool_indices,
        batch, rows_per_req, topk, compress_ratio,
        pool_to_slot, slot_to_pool, ref_bit, clock_hand, req_owner, req_max_slen,
        max_reqs, max_pools, W_pools,
        miss_items, max_miss_items, d_total_misses, valid_counts, compacted_topk
    );

    if (cu_seqlens_k != nullptr && zero_fill_cols == 0) {
        qsa_prefix_sum_cu_k_kernel<<<1, 1, 0, stream>>>(valid_counts, cu_seqlens_k, batch);
    }

    int fb = (fill_blocks > 0) ? fill_blocks : 128;
    int num_cols = (zero_fill_cols > 0) ? zero_fill_cols : topk;
    dim3 pack_grid(batch, (num_cols + 3) / 4);
    const int32_t* pack_topk = (compacted_topk != nullptr) ? compacted_topk : topk_indices;

    if (dtype_tag == 0) {
        qsa_uva_fill_misses_kernel<__half><<<fb, 128, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx, req_max_slen,
            miss_items, d_total_misses, max_miss_items,
            reinterpret_cast<__half*>(hot_k), reinterpret_cast<__half*>(hot_v),
            W_pools, compress_ratio, page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
        qsa_pack_from_hot_kernel<__half><<<pack_grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(hot_k), reinterpret_cast<const __half*>(hot_v),
            pool_to_slot, host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            row_req_pool_indices, pack_topk, seq_lens, valid_counts, cu_seqlens_k,
            reinterpret_cast<__half*>(out_k), reinterpret_cast<__half*>(out_v),
            batch, topk, zero_fill_cols, max_reqs, max_pools, W_pools, compress_ratio,
            page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
    } else if (dtype_tag == 1) {
        qsa_uva_fill_misses_kernel<__nv_bfloat16><<<fb, 128, 0, stream>>>(
            host_page_ptrs, layer_idx, max_pages, req_to_token, max_reqs, max_ctx, req_max_slen,
            miss_items, d_total_misses, max_miss_items,
            reinterpret_cast<__nv_bfloat16*>(hot_k), reinterpret_cast<__nv_bfloat16*>(hot_v),
            W_pools, compress_ratio, page_size, H_kv, D, quant_tag, off_v, off_ks, off_vs
        );
        qsa_pack_from_hot_kernel<__nv_bfloat16><<<pack_grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hot_k), reinterpret_cast<const __nv_bfloat16*>(hot_v),
            pool_to_slot, host_page_ptrs, layer_idx, max_pages, req_to_token, max_ctx,
            row_req_pool_indices, pack_topk, seq_lens, valid_counts, cu_seqlens_k,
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
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_uint64,
        ]
        self._recon.restype = ctypes.c_int

        self._recon_dense = cdll.qsa_reconstruct_prefill_dense_uva_launch
        self._recon_dense.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_uint64,
        ]
        self._recon_dense.restype = ctypes.c_int

        self._admit_pack = cdll.qsa_clock_admit_fill_pack_launch
        self._admit_pack.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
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
            if r_t.numel() < N or pos_t.numel() < N:
                raise ValueError(
                    f"store_tokens_uva requires req_pool_indices/positions numel >= N ({N}), "
                    f"got {r_t.numel()}/{pos_t.numel()}"
                )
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
        max_reqs = int(req_to_token.shape[0])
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
            if not used_bits.is_contiguous() or used_bits.dtype != torch.int32:
                raise ValueError(
                    f"reconstruct_prefill_uva requires contiguous int32 used_bits, "
                    f"got contiguous={used_bits.is_contiguous()} dtype={used_bits.dtype}"
                )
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
            rtt_i32.data_ptr(), max_reqs, max_ctx,
            req_i32.data_ptr(), cuk_i32.data_ptr(), plen_i32.data_ptr(),
            ub_ptr, max_words, int(max_prefix_pools), B,
            out_k.data_ptr(), out_v.data_ptr(),
            int(page_size), int(compress_ratio), H_kv, D,
            _dtype_tag(out_k.dtype), int(quant_tag), int(off_v), int(off_ks), int(off_vs),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"qsa_reconstruct_prefill_uva_launch failed with rc={rc}")

    def reconstruct_prefill_dense_uva(
        self,
        *,
        host_page_ptrs: torch.Tensor,
        layer_idx: int,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        prefix_lens: torch.Tensor,
        max_prefix: int,
        out_k: torch.Tensor,
        out_v: torch.Tensor,
        page_size: int,
        quant_tag: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        max_blocks: int = 0,
    ) -> None:
        B = int(req_indices.shape[0])
        if B == 0 or max_prefix <= 0:
            return
        max_pages = int(host_page_ptrs.shape[1])
        max_reqs = int(req_to_token.shape[0])
        max_ctx = int(req_to_token.shape[1])
        H_kv, D = int(out_k.shape[1]), int(out_k.shape[2])
        req_i32 = req_indices if req_indices.dtype == torch.int32 and req_indices.is_contiguous() else req_indices.to(dtype=torch.int32).contiguous()
        cuk_i32 = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.is_contiguous() else cu_seqlens_k.to(dtype=torch.int32).contiguous()
        plen_i32 = prefix_lens if prefix_lens.dtype == torch.int32 and prefix_lens.is_contiguous() else prefix_lens.to(dtype=torch.int32).contiguous()
        rtt_i32 = req_to_token if req_to_token.dtype == torch.int32 and req_to_token.is_contiguous() else req_to_token.to(dtype=torch.int32).contiguous()
        stream = torch.cuda.current_stream(out_k.device).cuda_stream
        rc = self._recon_dense(
            host_page_ptrs.data_ptr(), int(layer_idx), max_pages,
            rtt_i32.data_ptr(), max_reqs, max_ctx,
            req_i32.data_ptr(), cuk_i32.data_ptr(), plen_i32.data_ptr(),
            int(max_prefix), B,
            out_k.data_ptr(), out_v.data_ptr(),
            int(page_size), H_kv, D,
            _dtype_tag(out_k.dtype), int(quant_tag), int(off_v), int(off_ks), int(off_vs),
            int(max_blocks), stream,
        )
        if rc != 0:
            raise RuntimeError(f"qsa_reconstruct_prefill_dense_uva_launch failed with rc={rc}")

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
        req_max_slen: torch.Tensor | None = None,
        miss_items: torch.Tensor,
        d_total_misses: torch.Tensor,
        host_page_ptrs: torch.Tensor,
        layer_idx: int,
        req_to_token: torch.Tensor,
        hot_k: torch.Tensor,
        hot_v: torch.Tensor,
        valid_counts: torch.Tensor,
        compacted_topk: torch.Tensor | None = None,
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
        rms_ptr = req_max_slen.data_ptr() if req_max_slen is not None else 0
        ctk_ptr = 0
        if compacted_topk is not None:
            if not compacted_topk.is_contiguous() or compacted_topk.dtype != torch.int32 or compacted_topk.numel() < batch * topk:
                raise ValueError(
                    f"compacted_topk must be contiguous int32 with numel >= {batch * topk}, "
                    f"got shape={tuple(compacted_topk.shape)} dtype={compacted_topk.dtype}"
                )
            ctk_ptr = compacted_topk.data_ptr()
        stream = torch.cuda.current_stream(out_k.device).cuda_stream
        rc = self._admit_pack(
            tk.data_ptr(), sl.data_ptr(), rr.data_ptr(),
            batch, int(rows_per_req), topk, int(zero_fill_cols), int(compress_ratio),
            pool_to_slot.data_ptr(), slot_to_pool.data_ptr(), ref_bit.data_ptr(), clock_hand.data_ptr(),
            req_owner.data_ptr(), rms_ptr,
            max_reqs, max_pools, W_pools,
            miss_items.data_ptr(), max_miss_items, d_total_misses.data_ptr(),
            host_page_ptrs.data_ptr(), int(layer_idx), max_pages, rtt.data_ptr(), max_ctx,
            hot_k.data_ptr(), hot_v.data_ptr(),
            valid_counts.data_ptr(), ctk_ptr, cuk_ptr, out_k.data_ptr(), out_v.data_ptr(),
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
