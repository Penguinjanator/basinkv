"""Fused WHT-INT4 Host KV Compression (PyTorch golden + CUDA warp-shuffle RWHT kernels).

Applies an orthonormal Randomized Walsh-Hadamard Transform (RWHT) per token vector before
symmetric signed 4-bit quantization (`q in [-7, +7]`, 2 nibbles/byte in `uint8` as
`(q0 + 8) | ((q1 + 8) << 4)`) with a per-token FP32 scale:
  - Forward:  `y = H_D (signs * x)`, `scale = max(|y|).clamp(min=1e-30) / 7.0`, `q = round(y / scale)`
  - Inverse:  `y_hat = q * scale`,   `x_hat = signs * (H_D y_hat)`

Because `H_D` is symmetric orthonormal (`H_D^2 = I`) and `signs in {-1, +1}^D`, RWHT spreads
heavy-tailed transformer K/V outlier channels uniformly across all `D` coordinates while
cutting DDR5 RAM, NVMe `OKVP1` checkpoints, and PCIe gather bandwidth by ~2.0x vs INT8
(~3.88x vs BF16/FP16 at `D=256`: `132 B/tok` vs `260 B/tok` INT8 vs `512 B/tok` BF16).

Supports `head_dim in {64, 128, 192, 256, 320, 512}` (full orthonormal WHT for power-of-2 D,
block-64 orthonormal WHT for 192/320), matching `sphere_index_cuda.py`.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any

import torch

from .sphere_index_cuda import SUPPORTED_HEAD_DIMS, make_randomized_wht_signs

_SCALE_MIN: float = 1e-30
_WHT_KV_SIGN_SEED: int = 2026
_WHT_KV_LIBS: dict[tuple[int, int], "_WhtKvLibWrapper | None"] = {}
_WHT_KV_BUILD_LOCK = threading.Lock()
_logger = logging.getLogger(__name__)

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

template <typename T>
__device__ __forceinline__ float _to_f32(T x);
template <>
__device__ __forceinline__ float _to_f32<__half>(__half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float _to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <>
__device__ __forceinline__ float _to_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ T _from_f32(float x);
template <>
__device__ __forceinline__ __half _from_f32<__half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 _from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <>
__device__ __forceinline__ float _from_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ float2 _load_pair_f32(const T* ptr) {
    return make_float2(_to_f32(ptr[0]), _to_f32(ptr[1]));
}
template <>
__device__ __forceinline__ float2 _load_pair_f32<__half>(const __half* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        __half2 h2 = *reinterpret_cast<const __half2*>(ptr);
        return __half22float2(h2);
    }
    return make_float2(__half2float(ptr[0]), __half2float(ptr[1]));
}
template <>
__device__ __forceinline__ float2 _load_pair_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(ptr);
        return __bfloat1622float2(b2);
    }
    return make_float2(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]));
}
template <>
__device__ __forceinline__ float2 _load_pair_f32<float>(const float* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        return *reinterpret_cast<const float2*>(ptr);
    }
    return make_float2(ptr[0], ptr[1]);
}

template <typename T>
__device__ __forceinline__ void _store_pair_f32(T* ptr, float a, float b) {
    ptr[0] = _from_f32<T>(a);
    ptr[1] = _from_f32<T>(b);
}
template <>
__device__ __forceinline__ void _store_pair_f32<__half>(__half* ptr, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__half2*>(ptr) = __floats2half2_rn(a, b);
        return;
    }
    ptr[0] = __float2half(a);
    ptr[1] = __float2half(b);
}
template <>
__device__ __forceinline__ void _store_pair_f32<__nv_bfloat16>(__nv_bfloat16* ptr, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(a, b);
        return;
    }
    ptr[0] = __float2bfloat16(a);
    ptr[1] = __float2bfloat16(b);
}
template <>
__device__ __forceinline__ void _store_pair_f32<float>(float* ptr, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        *reinterpret_cast<float2*>(ptr) = make_float2(a, b);
        return;
    }
    ptr[0] = a;
    ptr[1] = b;
}

__device__ __forceinline__ float _warp_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, offset);
        if (isnan(other) || other > v) v = other;
    }
    return v;
}

// In-register orthonormal WHT across a 32-thread warp (zero shared memory).
// Lane l in [0, 31] owns C = D/64 pairs (v[2*c], v[2*c+1]) at d = c*64 + 2*l + {0, 1}.
template <int D_CONST>
__device__ __forceinline__ void _warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c];
        float b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float other = __shfl_xor_sync(0xffffffffu, x, mask);
            v[i] = hi ? (other - x) : (x + other);
        }
    }
    if constexpr (D_CONST == 128) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r];
            float b = v[2 + r];
            v[r]     = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[0 + r];
            float b0 = v[2 + r];
            v[0 + r] = a0 + b0;
            v[2 + r] = a0 - b0;

            float a1 = v[4 + r];
            float b1 = v[6 + r];
            v[4 + r] = a1 + b1;
            v[6 + r] = a1 - b1;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r];
            float b = v[4 + r];
            v[r]     = a + b;
            v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
        // Stage 6 (bit 6, h = 64): (0,1), (2,3), (4,5), (6,7)
        #pragma unroll
        for (int base = 0; base < 16; base += 4) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r];
                float b = v[base + 2 + r];
                v[base + r]     = a + b;
                v[base + 2 + r] = a - b;
            }
        }
        // Stage 7 (bit 7, h = 128): (0,2), (1,3), (4,6), (5,7)
        #pragma unroll
        for (int base = 0; base < 16; base += 8) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r];
                float b = v[base + 4 + r];
                v[base + r]     = a + b;
                v[base + 4 + r] = a - b;
            }
        }
        // Stage 8 (bit 8, h = 256): (0,4), (1,5), (2,6), (3,7)
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r];
            float b = v[8 + r];
            v[r]     = a + b;
            v[8 + r] = a - b;
        }
    }

    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        v[i] *= inv_sqrt;
    }
}

template <typename T, int D_CONST>
__device__ __forceinline__ void _quantize_one_token_warp(
    const T* __restrict__ src_tok,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed,
    float* __restrict__ dst_scale,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d = c * 64 + 2 * lane;
        float2 p = _load_pair_f32<T>(src_tok + d);
        v[2 * c]     = p.x * signs[d];
        v[2 * c + 1] = p.y * signs[d + 1];
    }
    _warp_wht_inplace<D_CONST>(v, lane);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float av = fabsf(v[i]);
        if (av > amax) amax = av;
    }
    amax = _warp_max_all(amax);
    float scale = amax * (1.0f / 7.0f);
    if (!(scale >= 1e-30f)) scale = 1e-30f;
    float inv_scale = 1.0f / scale;

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int byte_idx = c * 32 + lane;
        float r0 = rintf(v[2 * c] * inv_scale);
        float r1 = rintf(v[2 * c + 1] * inv_scale);
        int q0 = static_cast<int>(fminf(fmaxf(r0, -7.0f), 7.0f));
        int q1 = static_cast<int>(fminf(fmaxf(r1, -7.0f), 7.0f));
        dst_packed[byte_idx] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
    }
    if (lane == 0) {
        *dst_scale = scale;
    }
}

template <typename T, int D_CONST>
__device__ __forceinline__ void _dequantize_one_token_warp(
    const uint8_t* __restrict__ src_packed,
    float scale,
    const float* __restrict__ signs,
    T* __restrict__ dst_tok,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        int q0 = static_cast<int>(b & 0x0Fu) - 8;
        int q1 = static_cast<int>((b >> 4) & 0x0Fu) - 8;
        v[2 * c]     = static_cast<float>(q0) * scale;
        v[2 * c + 1] = static_cast<float>(q1) * scale;
    }
    _warp_wht_inplace<D_CONST>(v, lane);

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d = c * 64 + 2 * lane;
        _store_pair_f32<T>(dst_tok + d, v[2 * c] * signs[d], v[2 * c + 1] * signs[d + 1]);
    }
}

template <typename T, int D_CONST>
__global__ void wht_int4_quantize_kernel(
    const T* __restrict__ x,
    const float* __restrict__ signs,
    uint8_t* __restrict__ out_packed,
    float* __restrict__ out_scale,
    int64_t N
) {
    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;
    _quantize_one_token_warp<T, D_CONST>(
        x + warp_id * D_CONST,
        signs,
        out_packed + warp_id * (D_CONST / 2),
        out_scale + warp_id,
        lane
    );
}

template <typename T, int D_CONST>
__global__ void wht_int4_dequantize_kernel(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scale,
    const float* __restrict__ signs,
    T* __restrict__ out_x,
    int64_t N
) {
    int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;
    _dequantize_one_token_warp<T, D_CONST>(
        packed + warp_id * (D_CONST / 2),
        scale[warp_id],
        signs,
        out_x + warp_id * D_CONST,
        lane
    );
}

// Fused 1-launch CUDA-graph-safe UVA gather from lazy chunked WHT-INT4 host slabs -> paged HND GPU buffers.
// Grid: (bs * H * C), Block: 256 (8 warps); each warp handles tokens `t = warp_id, warp_id + 8, ...`
template <typename T, int D_CONST>
__global__ void uva_gather_paged_hnd_wht_int4_chunked_kernel(
    const int64_t* __restrict__ chunk_ptrs,   // (R+1, num_chunks) device pointers to packed slabs
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const float* __restrict__ signs,          // (D,)
    T* __restrict__ gpu_k,                    // (P, H, B, D)
    T* __restrict__ gpu_v,                    // (P, H, B, D)
    const int64_t* __restrict__ block_table,  // (R+1, W)
    const int64_t* __restrict__ rows,         // (bs,)
    const int64_t* __restrict__ src_blk,      // (bs * H, C)
    const int64_t* __restrict__ dst_slot,     // (bs * H, C)
    const uint8_t* __restrict__ valid,        // (bs * H, C)
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t R1,
    int64_t W,
    int64_t M,
    int64_t B
) {
    int64_t task = static_cast<int64_t>(blockIdx.x);
    int64_t bh = task / C;
    int64_t b_idx = bh / H;
    int64_t h = bh - b_idx * H;
    if (b_idx >= bs || !valid[task]) return;

    int64_t r = rows[b_idx];
    int64_t sb = src_blk[task];
    int64_t ds = dst_slot[task];
    if (r < 0 || r >= R1 || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    int64_t page = block_table[r * W + ds];
    if (page <= 0) return;

    int64_t c_blk = 1LL << chunk_blk_shift;
    int64_t c_id = sb >> chunk_blk_shift;
    int64_t c_loc = sb & (c_blk - 1);
    if (c_id < 0 || c_id >= num_chunks) return;

    uintptr_t base_addr = static_cast<uintptr_t>(chunk_ptrs[r * num_chunks + c_id]);
    if (base_addr == 0u) return;

    const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(base_addr);
    constexpr int64_t D_HALF = D_CONST / 2;
    int64_t tok_base = (h * c_blk + c_loc) * B;
    const uint8_t* src_k = slab_base + tok_base * D_HALF;
    const uint8_t* src_v = slab_base + off_v + tok_base * D_HALF;
    const float* src_ks = reinterpret_cast<const float*>(slab_base + off_ks) + tok_base;
    const float* src_vs = reinterpret_cast<const float*>(slab_base + off_vs) + tok_base;

    T* dst_k = gpu_k + ((page * H + h) * B) * D_CONST;
    T* dst_v = gpu_v + ((page * H + h) * B) * D_CONST;

    int warp_in_blk = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    int lane = threadIdx.x & 31;
    for (int64_t t = warp_in_blk; t < B; t += num_warps) {
        _dequantize_one_token_warp<T, D_CONST>(
            src_k + t * D_HALF, src_ks[t], signs, dst_k + t * D_CONST, lane
        );
        _dequantize_one_token_warp<T, D_CONST>(
            src_v + t * D_HALF, src_vs[t], signs, dst_v + t * D_CONST, lane
        );
    }
}

// Fused 1-launch UVA gather of arbitrary union block ids from lazy chunked WHT-INT4 host slabs
// into contiguous NHD prefill tile buffers `dst_k, dst_v (t_len, H, D)`.
// Grid: (U_tile * H), Block: 256 (8 warps); each warp dequantizes tokens `t = warp_id, warp_id + 8, ...`
template <typename T, int D_CONST>
__global__ void uva_load_prefill_blocks_wht_int4_chunked_kernel(
    const int64_t* __restrict__ chunk_ptrs,   // (R+1, num_chunks) device pointers to packed slabs
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const float* __restrict__ signs,          // (D,)
    T* __restrict__ dst_k,                    // (t_len, H, D)
    T* __restrict__ dst_v,                    // (t_len, H, D)
    const int64_t* __restrict__ block_ids,    // (U_tile,)
    int64_t U_tile,
    int64_t row,
    int64_t t_len,
    int64_t H,
    int64_t R1,
    int64_t M,
    int64_t B
) {
    int64_t task = static_cast<int64_t>(blockIdx.x);
    int64_t u = task / H;
    int64_t h = task - u * H;
    if (u >= U_tile || row < 0 || row >= R1) return;

    int64_t sb = block_ids[u];
    if (sb < 0 || sb >= M) return;

    int64_t c_blk = 1LL << chunk_blk_shift;
    int64_t c_id = sb >> chunk_blk_shift;
    int64_t c_loc = sb & (c_blk - 1);
    if (c_id < 0 || c_id >= num_chunks) return;

    uintptr_t base_addr = static_cast<uintptr_t>(chunk_ptrs[row * num_chunks + c_id]);
    if (base_addr == 0u) return;

    const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(base_addr);
    constexpr int64_t D_HALF = D_CONST / 2;
    int64_t tok_base = (h * c_blk + c_loc) * B;
    const uint8_t* src_k = slab_base + tok_base * D_HALF;
    const uint8_t* src_v = slab_base + off_v + tok_base * D_HALF;
    const float* src_ks = reinterpret_cast<const float*>(slab_base + off_ks) + tok_base;
    const float* src_vs = reinterpret_cast<const float*>(slab_base + off_vs) + tok_base;

    int warp_in_blk = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t out_tok_base = u * B;
    for (int64_t t = warp_in_blk; t < B; t += num_warps) {
        int64_t tok_out = out_tok_base + t;
        if (tok_out >= t_len) break;
        int64_t dst_off = (tok_out * H + h) * D_CONST;
        _dequantize_one_token_warp<T, D_CONST>(
            src_k + t * D_HALF, src_ks[t], signs, dst_k + dst_off, lane
        );
        _dequantize_one_token_warp<T, D_CONST>(
            src_v + t * D_HALF, src_vs[t], signs, dst_v + dst_off, lane
        );
    }
}

extern "C" {

int wht_int4_quantize_launch(
    const void* x_dev,
    const float* signs_dev,
    uint8_t* out_packed_dev,
    float* out_scale_dev,
    int64_t N,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (N <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid(static_cast<unsigned int>((N + warps_per_block - 1) / warps_per_block));
    #define DISPATCH_Q(T) \
        do { \
            const T* xp = reinterpret_cast<const T*>(x_dev); \
            if (D == 64) wht_int4_quantize_kernel<T, 64><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else if (D == 128) wht_int4_quantize_kernel<T, 128><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else if (D == 192) wht_int4_quantize_kernel<T, 192><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else if (D == 256) wht_int4_quantize_kernel<T, 256><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else if (D == 320) wht_int4_quantize_kernel<T, 320><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else if (D == 512) wht_int4_quantize_kernel<T, 512><<<grid, block, 0, stream>>>(xp, signs_dev, out_packed_dev, out_scale_dev, N); \
            else return -3; \
        } while (0)
    if (dtype_tag == 0) { DISPATCH_Q(__half); }
    else if (dtype_tag == 1) { DISPATCH_Q(__nv_bfloat16); }
    else if (dtype_tag == 2) { DISPATCH_Q(float); }
    else return -1;
    #undef DISPATCH_Q
    return static_cast<int>(cudaGetLastError());
}

int wht_int4_dequantize_launch(
    const uint8_t* packed_dev,
    const float* scale_dev,
    const float* signs_dev,
    void* out_x_dev,
    int64_t N,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (N <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int warps_per_block = 8;
    dim3 block(warps_per_block * 32);
    dim3 grid(static_cast<unsigned int>((N + warps_per_block - 1) / warps_per_block));
    #define DISPATCH_DQ(T) \
        do { \
            T* op = reinterpret_cast<T*>(out_x_dev); \
            if (D == 64) wht_int4_dequantize_kernel<T, 64><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else if (D == 128) wht_int4_dequantize_kernel<T, 128><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else if (D == 192) wht_int4_dequantize_kernel<T, 192><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else if (D == 256) wht_int4_dequantize_kernel<T, 256><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else if (D == 320) wht_int4_dequantize_kernel<T, 320><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else if (D == 512) wht_int4_dequantize_kernel<T, 512><<<grid, block, 0, stream>>>(packed_dev, scale_dev, signs_dev, op, N); \
            else return -3; \
        } while (0)
    if (dtype_tag == 0) { DISPATCH_DQ(__half); }
    else if (dtype_tag == 1) { DISPATCH_DQ(__nv_bfloat16); }
    else if (dtype_tag == 2) { DISPATCH_DQ(float); }
    else return -1;
    #undef DISPATCH_DQ
    return static_cast<int>(cudaGetLastError());
}

int uva_gather_paged_hnd_wht_int4_chunked_launch(
    const int64_t* chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const float* signs_dev,
    void* gpu_k,
    void* gpu_v,
    const int64_t* block_table,
    const int64_t* rows,
    const int64_t* src_blk,
    const int64_t* dst_slot,
    const uint8_t* valid,
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t R1,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    int64_t tasks = bs * H * C;
    if (tasks <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(tasks));
    dim3 block(256);
    #define DISPATCH_G(T) \
        do { \
            T* gk = reinterpret_cast<T*>(gpu_k); \
            T* gv = reinterpret_cast<T*>(gpu_v); \
            if (D == 64) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 64><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else if (D == 128) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 128><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else if (D == 192) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 192><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else if (D == 256) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 256><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else if (D == 320) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 320><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else if (D == 512) uva_gather_paged_hnd_wht_int4_chunked_kernel<T, 512><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, gk, gv, block_table, rows, src_blk, dst_slot, valid, bs, H, C, R1, W, M, B); \
            else return -3; \
        } while (0)
    if (dtype_tag == 0) { DISPATCH_G(__half); }
    else if (dtype_tag == 1) { DISPATCH_G(__nv_bfloat16); }
    else if (dtype_tag == 2) { DISPATCH_G(float); }
    else return -1;
    #undef DISPATCH_G
    return static_cast<int>(cudaGetLastError());
}

int uva_load_prefill_blocks_wht_int4_chunked_launch(
    const int64_t* chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const float* signs_dev,
    void* dst_k,
    void* dst_v,
    const int64_t* block_ids,
    int64_t U_tile,
    int64_t row,
    int64_t t_len,
    int64_t H,
    int64_t R1,
    int64_t M,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    int64_t tasks = U_tile * H;
    if (tasks <= 0 || t_len <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(tasks));
    dim3 block(256);
    #define DISPATCH_B(T) \
        do { \
            T* dk = reinterpret_cast<T*>(dst_k); \
            T* dv = reinterpret_cast<T*>(dst_v); \
            if (D == 64) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 64><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else if (D == 128) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 128><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else if (D == 192) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 192><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else if (D == 256) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 256><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else if (D == 320) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 320><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else if (D == 512) uva_load_prefill_blocks_wht_int4_chunked_kernel<T, 512><<<grid, block, 0, stream>>>(chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, signs_dev, dk, dv, block_ids, U_tile, row, t_len, H, R1, M, B); \
            else return -3; \
        } while (0)
    if (dtype_tag == 0) { DISPATCH_B(__half); }
    else if (dtype_tag == 1) { DISPATCH_B(__nv_bfloat16); }
    else if (dtype_tag == 2) { DISPATCH_B(float); }
    else return -1;
    #undef DISPATCH_B
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
"""


def _wht_pow2(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    y = x.float()
    h = 1
    while h < d:
        y = y.view(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], d)
        h <<= 1
    return y * (d ** -0.5)


def _wht_last_dim(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"WHT-INT4 KV requires head_dim in {SUPPORTED_HEAD_DIMS}, got {d}")
    if (d & (d - 1)) == 0:
        return _wht_pow2(x)
    # Block-64 orthonormal WHT for D in {192, 320} (matches _warp_wht_inplace).
    return _wht_pow2(x.reshape(*x.shape[:-1], d // 64, 64)).reshape(*x.shape[:-1], d)


def make_wht_kv_signs(d: int, seed: int = _WHT_KV_SIGN_SEED, device: torch.device | str = "cpu") -> torch.Tensor:
    return make_randomized_wht_signs(d, seed=seed, device=device)


def _dtype_tag(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float32:
        return 2
    raise TypeError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


class _WhtKvLibWrapper:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._quant = lib.wht_int4_quantize_launch
        self._quant.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._quant.restype = ctypes.c_int

        self._dequant = lib.wht_int4_dequantize_launch
        self._dequant.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._dequant.restype = ctypes.c_int

        self._gather_chunked = lib.uva_gather_paged_hnd_wht_int4_chunked_launch
        self._gather_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._gather_chunked.restype = ctypes.c_int

        self._load_prefill_blocks_chunked = lib.uva_load_prefill_blocks_wht_int4_chunked_launch
        self._load_prefill_blocks_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._load_prefill_blocks_chunked.restype = ctypes.c_int

    def quantize(self, x: torch.Tensor, signs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim < 1 or not x.is_floating_point():
            raise ValueError(f"WHT-INT4 quantize requires a floating-point tensor with ndim>=1, got {tuple(x.shape)}/{x.dtype}")
        lead = x.shape[:-1]
        d = x.shape[-1]
        if d not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"WHT-INT4 KV requires head_dim in {SUPPORTED_HEAD_DIMS}, got {d}")
        if signs.numel() != d:
            raise ValueError(f"WHT-INT4 signs must have {d} elements, got shape {tuple(signs.shape)}")
        if signs.dtype != torch.float32 or signs.device != x.device or signs.shape != (d,):
            signs = signs.to(device=x.device, dtype=torch.float32).reshape(d)
        xc = x.contiguous()
        sc = signs.contiguous()
        n = xc.numel() // d
        packed = torch.empty((*lead, d // 2), dtype=torch.uint8, device=xc.device)
        scale = torch.empty((*lead, 1), dtype=torch.float32, device=xc.device)
        if n > 0:
            stream = torch.cuda.current_stream(xc.device).cuda_stream
            rc = self._quant(
                xc.data_ptr(), sc.data_ptr(), packed.data_ptr(), scale.data_ptr(),
                n, d, _dtype_tag(xc.dtype), stream,
            )
            if rc != 0:
                raise RuntimeError(f"wht_int4_quantize_launch failed with rc={rc}")
        return packed, scale

    def dequantize(
        self, packed: torch.Tensor, scale: torch.Tensor, signs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        d = _validate_wht_dequant_inputs(packed, scale, signs)
        lead = packed.shape[:-1]
        if signs.dtype != torch.float32 or signs.device != packed.device or signs.shape != (d,):
            signs = signs.to(device=packed.device, dtype=torch.float32).reshape(d)
        pc = packed.contiguous()
        sl = scale.to(dtype=torch.float32).contiguous()
        sg = signs.contiguous()
        n = pc.numel() // (d // 2)
        out = torch.empty((*lead, d), dtype=out_dtype, device=pc.device)
        if n > 0:
            stream = torch.cuda.current_stream(pc.device).cuda_stream
            rc = self._dequant(
                pc.data_ptr(), sl.data_ptr(), sg.data_ptr(), out.data_ptr(),
                n, d, _dtype_tag(out_dtype), stream,
            )
            if rc != 0:
                raise RuntimeError(f"wht_int4_dequantize_launch failed with rc={rc}")
        return out

    def uva_gather_paged_hnd_chunked(
        self,
        chunk_ptrs: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        signs: torch.Tensor,
        gpu_k: torch.Tensor,
        gpu_v: torch.Tensor,
        block_table: torch.Tensor,
        rows: torch.Tensor,
        src_blk: torch.Tensor,
        dst_slot: torch.Tensor,
        valid: torch.Tensor,
        max_blocks: int,
    ) -> None:
        bs = rows.shape[0]
        _, H, B, D = gpu_k.shape
        if signs.dtype != torch.float32 or signs.device != gpu_k.device or signs.shape != (D,):
            signs = signs.to(device=gpu_k.device, dtype=torch.float32).reshape(D)
        if chunk_ptrs.dtype != torch.int64 or block_table.dtype != torch.int64:
            raise TypeError("chunk_ptrs and block_table must be int64 tensors")
        if rows.dtype != torch.int64 or src_blk.dtype != torch.int64 or dst_slot.dtype != torch.int64:
            raise TypeError("rows, src_blk, and dst_slot must be int64 tensors")
        if valid.dtype not in (torch.bool, torch.uint8):
            raise TypeError(f"valid must be bool or uint8, got {valid.dtype}")
        if not (chunk_ptrs.is_contiguous() and block_table.is_contiguous() and rows.is_contiguous()
                and src_blk.is_contiguous() and dst_slot.is_contiguous() and valid.is_contiguous()):
            raise ValueError("gather index tensors must be contiguous")
        C = src_blk.shape[1]
        R1, num_chunks = chunk_ptrs.shape
        W = block_table.shape[1]
        stream = torch.cuda.current_stream(gpu_k.device).cuda_stream
        rc = self._gather_chunked(
            chunk_ptrs.data_ptr(),
            int(num_chunks),
            int(chunk_blk_shift),
            int(off_v),
            int(off_ks),
            int(off_vs),
            signs.data_ptr(),
            gpu_k.data_ptr(),
            gpu_v.data_ptr(),
            block_table.data_ptr(),
            rows.data_ptr(),
            src_blk.data_ptr(),
            dst_slot.data_ptr(),
            valid.data_ptr(),
            int(bs), int(H), int(C), int(R1), int(W), int(max_blocks), int(B), int(D),
            _dtype_tag(gpu_k.dtype),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"uva_gather_paged_hnd_wht_int4_chunked_launch failed with rc={rc}")

    def uva_load_prefill_blocks_chunked(
        self,
        chunk_ptrs: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        signs: torch.Tensor,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
        block_ids: torch.Tensor,
        row: int,
        block_size: int,
        max_blocks: int,
    ) -> None:
        t_len, H, D = dst_k.shape
        if t_len <= 0 or block_ids.numel() == 0:
            return
        if dst_v.shape != (t_len, H, D) or dst_v.dtype != dst_k.dtype:
            raise ValueError(f"dst_k/dst_v mismatch: {dst_k.shape}/{dst_k.dtype} vs {dst_v.shape}/{dst_v.dtype}")
        if not (dst_k.is_contiguous() and dst_v.is_contiguous() and chunk_ptrs.is_contiguous()):
            raise ValueError("dst_k, dst_v, and chunk_ptrs must be contiguous")
        if chunk_ptrs.dtype != torch.int64:
            raise TypeError("chunk_ptrs must be int64")
        bids = block_ids.to(device=dst_k.device, dtype=torch.int64).contiguous()
        if bids.ndim != 1:
            raise ValueError(f"block_ids must be 1D, got {tuple(bids.shape)}")
        u_tile = int(bids.numel())
        if t_len > u_tile * block_size:
            raise ValueError(f"t_len={t_len} exceeds U_tile*B={u_tile * block_size}")
        if signs.dtype != torch.float32 or signs.device != dst_k.device or signs.shape != (D,):
            signs = signs.to(device=dst_k.device, dtype=torch.float32).reshape(D)
        R1, num_chunks = chunk_ptrs.shape
        stream = torch.cuda.current_stream(dst_k.device).cuda_stream
        rc = self._load_prefill_blocks_chunked(
            chunk_ptrs.data_ptr(),
            int(num_chunks),
            int(chunk_blk_shift),
            int(off_v),
            int(off_ks),
            int(off_vs),
            signs.data_ptr(),
            dst_k.data_ptr(),
            dst_v.data_ptr(),
            bids.data_ptr(),
            u_tile,
            int(row),
            int(t_len),
            int(H),
            int(R1),
            int(max_blocks),
            int(block_size),
            int(D),
            _dtype_tag(dst_k.dtype),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"uva_load_prefill_blocks_wht_int4_chunked_launch failed with rc={rc}")


def _validate_wht_dequant_inputs(
    packed: torch.Tensor, scale: torch.Tensor, signs: torch.Tensor
) -> int:
    if packed.ndim < 1:
        raise ValueError(f"WHT-INT4 packed must have ndim>=1, got shape {tuple(packed.shape)}")
    if packed.dtype != torch.uint8:
        raise TypeError(f"WHT-INT4 packed must be uint8, got {packed.dtype}")
    d = packed.shape[-1] * 2
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"WHT-INT4 KV requires head_dim in {SUPPORTED_HEAD_DIMS}, got {d}")
    lead = packed.shape[:-1]
    if scale.device != packed.device:
        raise ValueError(f"WHT-INT4 scale device {scale.device} must match packed device {packed.device}")
    if not scale.is_floating_point():
        raise TypeError(f"WHT-INT4 scale must be floating-point, got {scale.dtype}")
    if scale.shape != (*lead, 1) and scale.shape != lead:
        raise ValueError(
            f"WHT-INT4 scale shape {tuple(scale.shape)} does not match packed leading shape {tuple(lead)}"
        )
    if signs.numel() != d:
        raise ValueError(f"WHT-INT4 signs must have {d} elements, got shape {tuple(signs.shape)}")
    return d


def get_wht_kv_cuda_lib(device: torch.device) -> _WhtKvLibWrapper | None:
    # ROCm/HIP PyTorch reports device.type == "cuda" (and gfx90a reports capability (9, 0)), so a
    # host that also has nvcc would otherwise build an sm_90 NVIDIA .so and launch it on a HIP
    # stream. Always use the PyTorch WHT-INT4 reference on HIP builds.
    if getattr(torch.version, "hip", None):
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if os.environ.get("OASISKV_DISABLE_WHT_KV_CUDA", "0").strip().lower() in ("1", "true", "yes"):
        return None
    from ._cuda_ext_cache import build_or_load_cuda_so, load_verified_cuda_cdll

    cap = torch.cuda.get_device_capability(device)
    with _WHT_KV_BUILD_LOCK:
        if cap in _WHT_KV_LIBS:
            return _WHT_KV_LIBS[cap]
        arch = f"sm_{cap[0]}{cap[1]}"
        digest = hashlib.sha256(f"{arch}\n{_CUDA_SRC}".encode("utf-8")).hexdigest()[:12]
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).is_file():
            _logger.warning("nvcc not found; falling back to PyTorch WHT-INT4 KV reference")
            _WHT_KV_LIBS[cap] = None
            return None
        try:
            so_path = build_or_load_cuda_so(
                subdir="wht_kv",
                stem=f"liboasiskv_wht_kv_{arch}_{digest}",
                cuda_src=_CUDA_SRC,
                arch=arch,
                nvcc=nvcc,
            )
        except RuntimeError as exc:
            _logger.warning(
                "WHT-INT4 CUDA build failed (arch=%s); falling back to PyTorch reference: %s",
                arch, str(exc).strip()[:400],
            )
            _WHT_KV_LIBS[cap] = None
            return None
        wrapper = _WhtKvLibWrapper(load_verified_cuda_cdll(so_path))
        _WHT_KV_LIBS[cap] = wrapper
        return wrapper


@torch.no_grad()
def wht_int4_quantize_reference(
    x: torch.Tensor, signs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch golden RWHT + symmetric signed INT4 packing `(..., D) -> ((..., D//2) uint8, (..., 1) float32)`."""
    d = x.shape[-1]
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"WHT-INT4 KV requires head_dim in {SUPPORTED_HEAD_DIMS}, got {d}")
    sf = signs.to(device=x.device, dtype=torch.float32)
    y = _wht_last_dim(x.float() * sf)
    scale = (y.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=_SCALE_MIN)
    q = torch.round(y / scale).clamp(-7.0, 7.0).to(torch.int16)
    packed = ((q[..., 0::2] + 8) | ((q[..., 1::2] + 8) << 4)).to(torch.uint8)
    return packed, scale


@torch.no_grad()
def wht_int4_dequantize_reference(
    packed: torch.Tensor,
    scale: torch.Tensor,
    signs: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """PyTorch golden INT4 unpack + inverse RWHT `((..., D//2) uint8, (..., 1) f32) -> (..., D) out_dtype`."""
    d = _validate_wht_dequant_inputs(packed, scale, signs)
    sf = signs.to(device=packed.device, dtype=torch.float32).reshape(d)
    p16 = packed.to(torch.int16)
    q0 = (p16 & 0x0F) - 8
    q1 = ((p16 >> 4) & 0x0F) - 8
    q = torch.stack((q0, q1), dim=-1).reshape(*packed.shape[:-1], d).float()
    sc = scale.float().reshape(*packed.shape[:-1], 1)
    y_hat = q * sc
    x_hat = _wht_last_dim(y_hat) * sf
    return x_hat.to(out_dtype)


@torch.no_grad()
def quantize_wht_int4_per_token(
    x: torch.Tensor, signs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(..., D)` token vectors to WHT-INT4 using fused CUDA warp kernel when on CUDA."""
    if x.device.type == "cuda":
        lib = get_wht_kv_cuda_lib(x.device)
        if lib is not None:
            return lib.quantize(x, signs)
    return wht_int4_quantize_reference(x, signs)


@torch.no_grad()
def dequantize_wht_int4_per_token(
    packed: torch.Tensor,
    scale: torch.Tensor,
    signs: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize `(..., D//2)` WHT-INT4 token vectors using fused CUDA warp kernel when on CUDA."""
    _validate_wht_dequant_inputs(packed, scale, signs)
    if packed.device.type == "cuda":
        lib = get_wht_kv_cuda_lib(packed.device)
        if lib is not None:
            return lib.dequantize(packed, scale, signs, out_dtype)
    return wht_int4_dequantize_reference(packed, scale, signs, out_dtype)
