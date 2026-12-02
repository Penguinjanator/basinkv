"""Fused SphereIndex INT4 WHT CUDA kernels and PyTorch golden references.

Implements compact SphereIndex sealing (per-block FP32 centroid -> deterministic randomized
Walsh-Hadamard transform -> symmetric INT4 packing + FP32 scale + FP16 RoPE/NoPE Euclidean radii)
and fused query-RWHT + INT4 dot-product + beta-radius scoring for both single-request and
batched CUDA-graph-safe serving.

Storage per KV block of B tokens x head_dim D:
  - packed: (..., D // 2) uint8, pairs of signed 4-bit integers q0, q1 in [-7, 7]
            stored as (uint8_t)((q0 + 8) | ((q1 + 8) << 4))
  - scale:  (...,) float32, max(|mu_rot|) / 7.0 clamped >= 1e-30
  - radii:  (..., 2) float16, (r_rope, r_nope) clamped to [0, 65504.0]

Total index bytes per block: D // 2 + 8 (e.g., 136 B for D=256, 72 B for D=128).
Compiles directly with `nvcc --shared -Xcompiler -fPIC -O3` and binds via `ctypes`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any

import torch

SUPPORTED_HEAD_DIMS: tuple[int, ...] = (64, 128, 192, 256, 320, 512)
_FP16_MAX: float = 65504.0
_SCALE_MIN: float = 1e-30
_SPHERE_LIBS: dict[tuple[int, int], _SphereLibWrapper] = {}
_SPHERE_BUILD_LOCK = threading.Lock()

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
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

__device__ __forceinline__ int64_t _load_idx(const void* ptr, int64_t i, int is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ float _warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float _warp_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, offset);
        if (isnan(other) || other > v) v = other;
    }
    return v;
}

// In-register orthonormal Walsh-Hadamard Transform across a 32-thread warp (zero shared memory).
// Layout: lane l in [0, 31] owns C = D/64 pairs (v[2*c], v[2*c+1]) at dimensions
//   d = c * 64 + 2 * l + r,  c in [0, C-1], r in {0, 1}.
// - Power-of-2 D in {64, 128, 256, 512}: full-D orthonormal WHT (1 / sqrt(D)).
// - Non-power-of-2 D in {192, 320}: block-diagonal 64-element orthonormal WHT (1 / sqrt(64)).
template <int D_CONST>
__device__ __forceinline__ void _warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;

    // Stage 0 (bit 0, h = 1): intra-register pair butterfly
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c];
        float b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }

    // Stages 1..5 (bits 1..5, h = 2, 4, 8, 16, 32): warp-shuffle butterflies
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

    // Cross-chunk stages for power-of-2 D > 64 (purely in registers)
    if constexpr (D_CONST == 128) {
        // Stage 6 (bit 6, h = 64): chunk 0 <-> chunk 1
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r];
            float b = v[2 + r];
            v[r]     = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
        // Stage 6 (bit 6, h = 64): (0,1) and (2,3)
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
        // Stage 7 (bit 7, h = 128): (0,2) and (1,3)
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

// Warp-level sealing of one (B, D) key block into packed INT4 + FP32 scale + FP16 (r_rope, r_nope).
template <typename T, int D_CONST>
__device__ __forceinline__ void _sphere_seal_one_block_warp(
    const T* __restrict__ k_blk,       // (B, D)
    const float* __restrict__ signs,   // (D,)
    int64_t B,
    int64_t rope_dim,
    uint8_t* __restrict__ dst_packed,  // (D/2,)
    float* __restrict__ dst_scale,     // (1,)
    __half* __restrict__ dst_radii,    // (2,)
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] = 0.0f;
    }

    // Pass 1: centroid mu = mean_{t=0..B-1} K[t] in FP32
    for (int64_t t = 0; t < B; ++t) {
        const T* k_row = k_blk + t * D_CONST;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = _load_pair_f32<T>(k_row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }

    const float inv_B = 1.0f / static_cast<float>(B);
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] *= inv_B;
    }

    // Pass 2: Euclidean radii r_rope, r_nope = max_t ||K[t] - mu||_2 (0 when B == 1)
    float max_sq_rope = 0.0f;
    float max_sq_nope = 0.0f;
    if (B > 1) {
        for (int64_t t = 0; t < B; ++t) {
            const T* k_row = k_blk + t * D_CONST;
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = _load_pair_f32<T>(k_row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) {
                    sq_rope = fmaf(df0, df0, sq_rope);
                } else {
                    sq_nope = fmaf(df0, df0, sq_nope);
                }
                if (d0 + 1 < rope_dim) {
                    sq_rope = fmaf(df1, df1, sq_rope);
                } else {
                    sq_nope = fmaf(df1, df1, sq_nope);
                }
            }
            sq_rope = _warp_sum(sq_rope);
            sq_nope = _warp_sum(sq_nope);
            if (lane == 0) {
                if (isnan(sq_rope) || sq_rope > max_sq_rope) max_sq_rope = sq_rope;
                if (isnan(sq_nope) || sq_nope > max_sq_nope) max_sq_nope = sq_nope;
            }
        }
    }
    if (lane == 0) {
        float r_rope = fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f);
        float r_nope = fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f);
        dst_radii[0] = __float2half(r_rope);
        dst_radii[1] = __float2half(r_nope);
    }

    // Pass 3: randomized WHT on mu + symmetric INT4 packing
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = _load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }

    _warp_wht_inplace<D_CONST>(mu, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > local_max) local_max = a;
    }
    float max_abs = _warp_max_all(local_max);
    float scale = fmaxf(max_abs / 7.0f, 1e-30f);
    if (lane == 0) {
        *dst_scale = scale;
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float f0 = fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f);
        float f1 = fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f);
        int q0 = static_cast<int>(f0);
        int q1 = static_cast<int>(f1);
        uint8_t packed_byte = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
        dst_packed[c * 32 + lane] = packed_byte;
    }
}

// Bulk prefill sealing kernel: 4 warps (128 threads) per CTA, 1 warp per block.
template <typename T, int D_CONST>
__global__ __launch_bounds__(128) void sphere_seal_blocks_kernel(
    const T* __restrict__ k_blocks,    // (N, B, D)
    const float* __restrict__ signs,   // (D,)
    uint8_t* __restrict__ out_packed,  // (N, D/2)
    float* __restrict__ out_scale,     // (N,)
    __half* __restrict__ out_radii,    // (N, 2)
    int64_t N,
    int64_t B,
    int64_t rope_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (blk >= N) return;

    _sphere_seal_one_block_warp<T, D_CONST>(
        k_blocks + blk * (B * D_CONST),
        signs,
        B,
        rope_dim,
        out_packed + blk * (D_CONST / 2),
        out_scale + blk,
        out_radii + blk * 2,
        lane
    );
}

// Decode boundary rotation sealing kernel: seals (B_active, H_kv, B, D) directly into
// (R, H_kv, M_max, ...) buffers in 1 CUDA-graph-safe launch without host sync.
template <typename T, int D_CONST>
__global__ __launch_bounds__(128) void sphere_seal_single_blocks_kernel(
    const T* __restrict__ k_hot,       // (B_active, H_kv, B, D)
    const float* __restrict__ signs,   // (D,)
    uint8_t* __restrict__ dst_packed,  // (R, H_kv, M_max, D/2)
    float* __restrict__ dst_scale,     // (R, H_kv, M_max)
    __half* __restrict__ dst_radii,    // (R, H_kv, M_max, 2)
    const void* __restrict__ row_ids,  // (B_active,)
    const void* __restrict__ blk_ids,  // (B_active,) or (B_active, H_kv)
    int64_t B_active,
    int64_t R,
    int64_t H_kv,
    int64_t M_max,
    int64_t B,
    int64_t rope_dim,
    int row_is_i64,
    int blk_is_i64,
    int blk_per_head
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (idx >= B_active * H_kv) return;

    int64_t bi = idx / H_kv;
    int64_t h = idx - bi * H_kv;
    int64_t row = _load_idx(row_ids, bi, row_is_i64);
    int64_t blk = _load_idx(blk_ids, blk_per_head ? idx : bi, blk_is_i64);
    if (row < 0 || row >= R || blk < 0 || blk >= M_max) return;

    int64_t dst_idx = (row * H_kv + h) * M_max + blk;
    _sphere_seal_one_block_warp<T, D_CONST>(
        k_hot + idx * (B * D_CONST),
        signs,
        B,
        rope_dim,
        dst_packed + dst_idx * (D_CONST / 2),
        dst_scale + dst_idx,
        dst_radii + dst_idx * 2,
        lane
    );
}

// Helper to unpack 8 signed INT4 values (stored as nibble + 8) from a 32-bit word into 8 floats.
__device__ __forceinline__ void _unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// Fused SphereIndex scoring kernel:
//   - Grid: (ceil(M_cap / 64), H_kv, B_batch), Block: 256 threads (8 warps).
//   - Fuses query RWHT + (qn_rope, qn_nope) norms into shared memory (<= 16.5 KB static smem).
//   - Streams 64 KV blocks per CTA using vectorized uint4/uint2/uint32_t INT4 loads with zero
//     shared-memory bank conflicts, factoring scale_mu outside the inner dot product, adding
//     beta * (qn_rope * r_rope + qn_nope * r_nope), and taking max over G * q_toks.
template <typename Q_T, int D_CONST>
__global__ __launch_bounds__(256, (D_CONST == 512) ? 2 : 4) void sphere_score_blocks_kernel(
    const Q_T* __restrict__ q,          // (B_batch, q_toks, H_q, D)
    const uint8_t* __restrict__ packed, // (R, H_kv, M_max, D/2)
    const float* __restrict__ scale,    // (R, H_kv, M_max)
    const __half* __restrict__ radii,   // (R, H_kv, M_max, 2)
    const float* __restrict__ signs,    // (D,)
    const void* __restrict__ row_ids,   // nullptr -> row=0; else (B_batch,)
    const void* __restrict__ num_valid, // nullptr -> fixed_num_valid; else (B_batch,)
    float* __restrict__ out_scores,     // (B_batch, H_kv, M_cap)
    int64_t B_batch,
    int64_t q_toks,
    int64_t H_q,
    int64_t H_kv,
    int64_t R,
    int64_t M_max,
    int64_t M_cap,
    int64_t rope_dim,
    int64_t fixed_num_valid,
    float beta,
    int row_is_i64,
    int nv_is_i64
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : ((D_CONST == 512) ? 16 : 8);
    constexpr int SUBWARPS_PER_WARP = 32 / SUBWARP;
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * SUBWARPS_PER_WARP;
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS_PER_SUBWARP = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;  // 1, 2, or 4
    constexpr int ELEMS_PER_LANE = D_CONST / SUBWARP;  // 16, 32, 24, 32, 40, 32
    constexpr int Q_TILE =
        (D_CONST <= 128) ? 32 :
        (D_CONST <= 256) ? 16 :
        (D_CONST == 320) ? 12 :
                            8;

    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int64_t h_kv = static_cast<int64_t>(blockIdx.y);
    const int64_t bi = static_cast<int64_t>(blockIdx.z);
    if (bi >= B_batch || h_kv >= H_kv || tile_start >= M_cap) return;

    int64_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M_cap) tile_end = M_cap;

    const int64_t row = (row_ids != nullptr) ? _load_idx(row_ids, bi, row_is_i64) : 0;
    const int64_t nv_raw = (num_valid != nullptr) ? _load_idx(num_valid, bi, nv_is_i64) : fixed_num_valid;
    int64_t nv_eff = (row >= 0 && row < R && nv_raw > 0) ? nv_raw : 0;
    if (nv_eff > M_max) nv_eff = M_max;
    if (nv_eff > M_cap) nv_eff = M_cap;

    const int tid = threadIdx.x;
    float* __restrict__ out_row = out_scores + (bi * H_kv + h_kv) * M_cap;

    // Fast uniform early exit when this entire M-tile is padding (>= nv_eff)
    if (tile_start >= nv_eff) {
        for (int64_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    const unsigned int sub_mask =
        ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int64_t G = H_q / H_kv;
    const int64_t q_cnt = q_toks * G;

    const int64_t rh = row * H_kv + h_kv;
    const uint8_t* __restrict__ packed_base = packed + (rh * M_max) * (D_CONST / 2);
    const float* __restrict__ scale_base = scale + rh * M_max;
    const __half* __restrict__ radii_base = radii + (rh * M_max) * 2;
    const bool use_beta = (beta != 0.0f);

    float best[ITERS_PER_SUBWARP];
    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        best[it] = -INFINITY;
    }

    for (int64_t q0 = 0; q0 < q_cnt; q0 += Q_TILE) {
        int q_n = static_cast<int>(q_cnt - q0);
        if (q_n > Q_TILE) q_n = Q_TILE;

        // Stage 1: Warps transform q[q0 .. q0 + q_n) in registers and stage into smem_q
        // (transposed layout eliminates bank conflicts in Stage 2 reads)
        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int64_t qi = q0 + ql;
            int64_t qt = qi / G;
            int64_t g = qi - qt * G;
            const Q_T* q_vec = q + (((bi * q_toks + qt) * H_q) + (h_kv * G + g)) * D_CONST;

            float v[2 * C];
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = _load_pair_f32<Q_T>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) {
                        sq_rope = fmaf(pq.x, pq.x, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.x, pq.x, sq_nope);
                    }
                    if (d0 + 1 < rope_dim) {
                        sq_rope = fmaf(pq.y, pq.y, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.y, pq.y, sq_nope);
                    }
                }
                float2 ps = _load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }

            if (use_beta) {
                sq_rope = _warp_sum(sq_rope);
                sq_nope = _warp_sum(sq_nope);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_rope);
                    smem_qn_nope[ql] = sqrtf(sq_nope);
                }
            }

            _warp_wht_inplace<D_CONST>(v, lane);

            // Store into transposed smem_q[ql * D_CONST + dst_k * SUBWARP + dst_gl] for conflict-free Stage 2 reads
            float* sq_dst = smem_q + ql * D_CONST;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl;
                    int dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4;
                        dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5;
                        dst_k = d & 31;
                    } else {
                        // D = 192, 320: SUBWARP = 8, round u = d >> 6, gl = (d >> 3) & 7, j = d & 7
                        dst_gl = (d >> 3) & 7;
                        dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

        // Stage 2: Score each sub-warp's blocks against ql in [0, q_n)
        #pragma unroll
        for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
            int64_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b >= nv_eff) {
                if (q0 == 0 && gl == 0) {
                    out_row[b] = -INFINITY;
                }
                continue;
            }

            const uint8_t* p_blk = packed_base + b * (D_CONST / 2);
            float kv[(D_CONST == 512) ? 1 : ELEMS_PER_LANE];
            uint4 raw_512 = {0u, 0u, 0u, 0u};

            if constexpr (D_CONST == 64) {
                const uint8_t* p = p_blk + gl * 8;
                uint2 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    raw = *reinterpret_cast<const uint2*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                _unpack_u32_to_8f(raw.x, kv + 0);
                _unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256) {
                const uint8_t* p = p_blk + gl * 16;
                uint4 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                    raw = *reinterpret_cast<const uint4*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                _unpack_u32_to_8f(raw.x, kv + 0);
                _unpack_u32_to_8f(raw.y, kv + 8);
                _unpack_u32_to_8f(raw.z, kv + 16);
                _unpack_u32_to_8f(raw.w, kv + 24);
            } else if constexpr (D_CONST == 512) {
                // Keep 16B coalesced uint4 packed in 4 registers and unpack 8 nibbles at a time
                // inside the ql loop so register pressure stays low and avoids local-memory spills.
                const uint8_t* p = p_blk + gl * 16;
                if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                    raw_512 = *reinterpret_cast<const uint4*>(p);
                } else {
                    memcpy(&raw_512, p, sizeof(raw_512));
                }
            } else {
                // D = 192 (C=3) or D = 320 (C=5): C coalesced 32-byte rounds across 8 lanes
                #pragma unroll
                for (int u = 0; u < C; ++u) {
                    const uint8_t* p = p_blk + (u * 8 + gl) * 4;
                    uint32_t w;
                    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                        w = *reinterpret_cast<const uint32_t*>(p);
                    } else {
                        memcpy(&w, p, sizeof(w));
                    }
                    _unpack_u32_to_8f(w, kv + u * 8);
                }
            }

            float sc = 0.0f;
            float r_rope = 0.0f;
            float r_nope = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const __half* rp = radii_base + b * 2;
                    if ((reinterpret_cast<uintptr_t>(rp) & 3u) == 0u) {
                        float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(rp));
                        r_rope = r2.x;
                        r_nope = r2.y;
                    } else {
                        r_rope = __half2float(rp[0]);
                        r_nope = __half2float(rp[1]);
                    }
                }
            }

            float cur_best = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
                if constexpr (D_CONST == 512) {
                    float kv8[8];
                    _unpack_u32_to_8f(raw_512.x, kv8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc = fmaf(sq_ptr[(0 + k) * SUBWARP], kv8[k], acc);
                    _unpack_u32_to_8f(raw_512.y, kv8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc = fmaf(sq_ptr[(8 + k) * SUBWARP], kv8[k], acc);
                    _unpack_u32_to_8f(raw_512.z, kv8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc = fmaf(sq_ptr[(16 + k) * SUBWARP], kv8[k], acc);
                    _unpack_u32_to_8f(raw_512.w, kv8);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc = fmaf(sq_ptr[(24 + k) * SUBWARP], kv8[k], acc);
                } else {
                    #pragma unroll
                    for (int k = 0; k < ELEMS_PER_LANE; ++k) {
                        acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
                    }
                }
                #pragma unroll
                for (int offset = SUBWARP >> 1; offset > 0; offset >>= 1) {
                    acc += __shfl_down_sync(sub_mask, acc, offset, SUBWARP);
                }
                if (gl == 0) {
                    float score = acc * sc;
                    if (use_beta) {
                        score = fmaf(
                            beta,
                            fmaf(smem_qn_rope[ql], r_rope, smem_qn_nope[ql] * r_nope),
                            score
                        );
                    }
                    if ((q0 == 0 && ql == 0) || isnan(score) || score > cur_best) {
                        cur_best = score;
                    }
                }
            }
            best[it] = cur_best;
        }

        if (q0 + Q_TILE < q_cnt) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        int64_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b < nv_eff && gl == 0) {
            out_row[b] = best[it];
        }
    }
}

// Signed INT8x4 dot product: sum_i a.i8[i] * b.i8[i] + c.
// sm_61+ uses the native __dp4a; older arches use an exact FP32 inner loop (|a| <= 127, 0 <= b <= 15,
// so every partial sum stays below 2^24 for D <= 512 and the FP32 result is bit-identical).
__device__ __forceinline__ int _dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    float acc = static_cast<float>(c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float ai = static_cast<float>(static_cast<int8_t>((a >> (8 * i)) & 0xFF));
        const float bi = static_cast<float>(static_cast<int8_t>((b >> (8 * i)) & 0xFF));
        acc = fmaf(ai, bi, acc);
    }
    return static_cast<int>(acc);
#endif
}

// __dp4a SphereIndex scoring kernel (INT8 rotated query x INT4 key centroid).
//   - Same grid / block / output contract as `sphere_score_blocks_kernel`.
//   - Stage 1: each warp rotates one query in registers (RWHT), computes q_scale = max|q_rot| / 127,
//     quantizes to symmetric INT8 and stores it in shared memory as (even-dim, odd-dim) INT8x4 lanes
//     per 32-bit INT4 key word (4x less smem than the FP32 kernel), plus sum(q_int8) per query.
//   - Stage 2: each 32-bit key word (8 nibbles, stored as q + 8) splits into two INT8x4 lanes with
//     two AND/shift ops (`w & 0x0F0F0F0F`, `(w >> 4) & 0x0F0F0F0F`) and feeds 2 __dp4a. The +8
//     nibble offset is removed once per query: dot = dp4a_sum - 8 * sum(q_int8).
//   - score = dot * (q_scale * k_scale) + beta * (qn_rope * r_rope + qn_nope * r_nope), max over G * q_toks.
template <typename Q_T, int D_CONST>
__global__ __launch_bounds__(256, 4) void sphere_score_blocks_dp4a_kernel(
    const Q_T* __restrict__ q,          // (B_batch, q_toks, H_q, D)
    const uint8_t* __restrict__ packed, // (R, H_kv, M_max, D/2)
    const float* __restrict__ scale,    // (R, H_kv, M_max)
    const __half* __restrict__ radii,   // (R, H_kv, M_max, 2)
    const float* __restrict__ signs,    // (D,)
    const void* __restrict__ row_ids,   // nullptr -> row=0; else (B_batch,)
    const void* __restrict__ num_valid, // nullptr -> fixed_num_valid; else (B_batch,)
    float* __restrict__ out_scores,     // (B_batch, H_kv, M_cap)
    int64_t B_batch,
    int64_t q_toks,
    int64_t H_q,
    int64_t H_kv,
    int64_t R,
    int64_t M_max,
    int64_t M_cap,
    int64_t rope_dim,
    int64_t fixed_num_valid,
    float beta,
    int row_is_i64,
    int nv_is_i64
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : ((D_CONST == 512) ? 16 : 8);
    constexpr int SUBWARPS_PER_WARP = 32 / SUBWARP;
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * SUBWARPS_PER_WARP;
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS_PER_SUBWARP = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;  // 1, 2, or 4
    constexpr int NW = D_CONST / 8;                 // 32-bit INT4 words per block
    constexpr int WORDS_PER_LANE = NW / SUBWARP;    // 2, 4, 3, 4, 5, 4
    constexpr bool STRIDED = (D_CONST == 192 || D_CONST == 320);
    constexpr int Q_TILE =
        (D_CONST <= 128) ? 64 :
        (D_CONST <= 320) ? 32 :
                           16;

    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int64_t h_kv = static_cast<int64_t>(blockIdx.y);
    const int64_t bi = static_cast<int64_t>(blockIdx.z);
    if (bi >= B_batch || h_kv >= H_kv || tile_start >= M_cap) return;

    int64_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M_cap) tile_end = M_cap;

    const int64_t row = (row_ids != nullptr) ? _load_idx(row_ids, bi, row_is_i64) : 0;
    const int64_t nv_raw = (num_valid != nullptr) ? _load_idx(num_valid, bi, nv_is_i64) : fixed_num_valid;
    int64_t nv_eff = (row >= 0 && row < R && nv_raw > 0) ? nv_raw : 0;
    if (nv_eff > M_max) nv_eff = M_max;
    if (nv_eff > M_cap) nv_eff = M_cap;

    const int tid = threadIdx.x;
    float* __restrict__ out_row = out_scores + (bi * H_kv + h_kv) * M_cap;

    if (tile_start >= nv_eff) {
        for (int64_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ int smem_q8[Q_TILE * NW * 2];  // per query: NW x (even-dim INT8x4, odd-dim INT8x4)
    __shared__ float smem_qs[Q_TILE];
    __shared__ int smem_qsum[Q_TILE];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    const unsigned int sub_mask =
        ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int64_t G = H_q / H_kv;
    const int64_t q_cnt = q_toks * G;

    const int64_t rh = row * H_kv + h_kv;
    const uint8_t* __restrict__ packed_base = packed + (rh * M_max) * (D_CONST / 2);
    const float* __restrict__ scale_base = scale + rh * M_max;
    const __half* __restrict__ radii_base = radii + (rh * M_max) * 2;
    const bool use_beta = (beta != 0.0f);

    float best[ITERS_PER_SUBWARP];
    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        best[it] = -INFINITY;
    }

    for (int64_t q0 = 0; q0 < q_cnt; q0 += Q_TILE) {
        int q_n = static_cast<int>(q_cnt - q0);
        if (q_n > Q_TILE) q_n = Q_TILE;

        // Stage 1: rotate + INT8-quantize q[q0 .. q0 + q_n) into smem_q8.
        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int64_t qi = q0 + ql;
            int64_t qt = qi / G;
            int64_t g = qi - qt * G;
            const Q_T* q_vec = q + (((bi * q_toks + qt) * H_q) + (h_kv * G + g)) * D_CONST;

            float v[2 * C];
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = _load_pair_f32<Q_T>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) {
                        sq_rope = fmaf(pq.x, pq.x, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.x, pq.x, sq_nope);
                    }
                    if (d0 + 1 < rope_dim) {
                        sq_rope = fmaf(pq.y, pq.y, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.y, pq.y, sq_nope);
                    }
                }
                float2 ps = _load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }

            if (use_beta) {
                sq_rope = _warp_sum(sq_rope);
                sq_nope = _warp_sum(sq_nope);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_rope);
                    smem_qn_nope[ql] = sqrtf(sq_nope);
                }
            }

            _warp_wht_inplace<D_CONST>(v, lane);

            float local_max = 0.0f;
            bool lane_nonfinite = false;
            #pragma unroll
            for (int i = 0; i < 2 * C; ++i) {
                float a = fabsf(v[i]);
                if (!isfinite(a)) {
                    lane_nonfinite = true;
                } else if (a > local_max) {
                    local_max = a;
                }
            }
            const bool any_nonfinite = (_warp_sum(lane_nonfinite ? 1.0f : 0.0f) > 0.0f);
            const float qs = any_nonfinite ? NAN : fmaxf(_warp_max_all(local_max) / 127.0f, 1e-30f);

            signed char* q8_dst = reinterpret_cast<signed char*>(smem_q8 + ql * NW * 2);
            int lane_sum = 0;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int d = c * 64 + 2 * lane + r;
                    const int qv = any_nonfinite
                        ? 0
                        : static_cast<int>(fminf(fmaxf(rintf(v[2 * c + r] / qs), -127.0f), 127.0f));
                    lane_sum += qv;
                    const int w = d >> 3;
                    const int j = d & 7;
                    // word 2w holds even dims (8w + 0, 2, 4, 6), word 2w + 1 holds odd dims (8w + 1, 3, 5, 7)
                    q8_dst[w * 8 + (j & 1) * 4 + (j >> 1)] = static_cast<signed char>(qv);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                lane_sum += __shfl_xor_sync(0xffffffffu, lane_sum, offset);
            }
            if (lane == 0) {
                smem_qs[ql] = qs;
                smem_qsum[ql] = lane_sum;
            }
        }
        __syncthreads();

        // Stage 2: __dp4a scoring of each sub-warp's blocks against ql in [0, q_n)
        #pragma unroll
        for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
            int64_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b >= nv_eff) {
                if (q0 == 0 && gl == 0) {
                    out_row[b] = -INFINITY;
                }
                continue;
            }

            const uint8_t* p_blk = packed_base + b * (D_CONST / 2);
            uint32_t kw[WORDS_PER_LANE];
            if constexpr (D_CONST == 64) {
                const uint8_t* p = p_blk + gl * 8;
                uint2 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    raw = *reinterpret_cast<const uint2*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                kw[0] = raw.x;
                kw[1] = raw.y;
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                const uint8_t* p = p_blk + gl * 16;
                uint4 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                    raw = *reinterpret_cast<const uint4*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                kw[0] = raw.x;
                kw[1] = raw.y;
                kw[2] = raw.z;
                kw[3] = raw.w;
            } else {
                #pragma unroll
                for (int u = 0; u < WORDS_PER_LANE; ++u) {
                    const uint8_t* p = p_blk + (u * SUBWARP + gl) * 4;
                    uint32_t w;
                    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                        w = *reinterpret_cast<const uint32_t*>(p);
                    } else {
                        memcpy(&w, p, sizeof(w));
                    }
                    kw[u] = w;
                }
            }

            int k_lo[WORDS_PER_LANE];
            int k_hi[WORDS_PER_LANE];
            #pragma unroll
            for (int u = 0; u < WORDS_PER_LANE; ++u) {
                k_lo[u] = static_cast<int>(kw[u] & 0x0F0F0F0Fu);
                k_hi[u] = static_cast<int>((kw[u] >> 4) & 0x0F0F0F0Fu);
            }

            float sc = 0.0f;
            float r_rope = 0.0f;
            float r_nope = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const __half* rp = radii_base + b * 2;
                    if ((reinterpret_cast<uintptr_t>(rp) & 3u) == 0u) {
                        float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(rp));
                        r_rope = r2.x;
                        r_nope = r2.y;
                    } else {
                        r_rope = __half2float(rp[0]);
                        r_nope = __half2float(rp[1]);
                    }
                }
            }

            float cur_best = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const int* q_row = smem_q8 + ql * NW * 2;
                int acc = 0;
                #pragma unroll
                for (int u = 0; u < WORDS_PER_LANE; ++u) {
                    const int widx = STRIDED ? (u * SUBWARP + gl) : (gl * WORDS_PER_LANE + u);
                    acc = _dp4a_s8(q_row[2 * widx], k_lo[u], acc);
                    acc = _dp4a_s8(q_row[2 * widx + 1], k_hi[u], acc);
                }
                #pragma unroll
                for (int offset = SUBWARP >> 1; offset > 0; offset >>= 1) {
                    acc += __shfl_down_sync(sub_mask, acc, offset, SUBWARP);
                }
                if (gl == 0) {
                    const int dot_i = acc - 8 * smem_qsum[ql];
                    float score = static_cast<float>(dot_i) * (smem_qs[ql] * sc);
                    if (use_beta) {
                        score = fmaf(
                            beta,
                            fmaf(smem_qn_rope[ql], r_rope, smem_qn_nope[ql] * r_nope),
                            score
                        );
                    }
                    if ((q0 == 0 && ql == 0) || isnan(score) || score > cur_best) {
                        cur_best = score;
                    }
                }
            }
            best[it] = cur_best;
        }

        if (q0 + Q_TILE < q_cnt) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        int64_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b < nv_eff && gl == 0) {
            out_row[b] = best[it];
        }
    }
}

extern "C" {

int launch_sphere_seal_blocks(
    const void* k_blocks_dev,
    const float* signs_dev,
    uint8_t* out_packed_dev,
    float* out_scale_dev,
    void* out_radii_dev,
    int64_t N,
    int64_t B,
    int64_t D,
    int64_t rope_dim,
    int dtype_tag,
    void* stream_ptr
) {
    if (N <= 0) return 0;
    if (B <= 0 || rope_dim < 0 || rope_dim > D) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>((N + 3) / 4));
    dim3 block(128);
    __half* radii_h = reinterpret_cast<__half*>(out_radii_dev);

    #define DISPATCH_SEAL_D(T) \
        do { \
            const T* kp = reinterpret_cast<const T*>(k_blocks_dev); \
            if (D == 64) { \
                sphere_seal_blocks_kernel<T, 64><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else if (D == 128) { \
                sphere_seal_blocks_kernel<T, 128><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else if (D == 192) { \
                sphere_seal_blocks_kernel<T, 192><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else if (D == 256) { \
                sphere_seal_blocks_kernel<T, 256><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else if (D == 320) { \
                sphere_seal_blocks_kernel<T, 320><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else if (D == 512) { \
                sphere_seal_blocks_kernel<T, 512><<<grid, block, 0, stream>>>(kp, signs_dev, out_packed_dev, out_scale_dev, radii_h, N, B, rope_dim); \
            } else { \
                return -3; \
            } \
        } while (0)

    if (dtype_tag == 0) {
        DISPATCH_SEAL_D(__half);
    } else if (dtype_tag == 1) {
        DISPATCH_SEAL_D(__nv_bfloat16);
    } else if (dtype_tag == 2) {
        DISPATCH_SEAL_D(float);
    } else {
        return -1;
    }
    #undef DISPATCH_SEAL_D
    return static_cast<int>(cudaGetLastError());
}

int launch_sphere_seal_single_blocks(
    const void* k_hot_dev,
    const float* signs_dev,
    uint8_t* dst_packed_dev,
    float* dst_scale_dev,
    void* dst_radii_dev,
    const void* row_ids_dev,
    const void* blk_ids_dev,
    int64_t B_active,
    int64_t R,
    int64_t H_kv,
    int64_t M_max,
    int64_t B,
    int64_t D,
    int64_t rope_dim,
    int dtype_tag,
    int row_is_i64,
    int blk_is_i64,
    int blk_per_head,
    void* stream_ptr
) {
    if (B_active <= 0 || H_kv <= 0 || R == 0 || M_max == 0) return 0;
    if (R < 0 || M_max < 0 || B <= 0 || rope_dim < 0 || rope_dim > D) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int64_t total = B_active * H_kv;
    dim3 grid(static_cast<unsigned int>((total + 3) / 4));
    dim3 block(128);
    __half* radii_h = reinterpret_cast<__half*>(dst_radii_dev);

    #define DISPATCH_SEAL_SINGLE_D(T) \
        do { \
            const T* kp = reinterpret_cast<const T*>(k_hot_dev); \
            if (D == 64) { \
                sphere_seal_single_blocks_kernel<T, 64><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else if (D == 128) { \
                sphere_seal_single_blocks_kernel<T, 128><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else if (D == 192) { \
                sphere_seal_single_blocks_kernel<T, 192><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else if (D == 256) { \
                sphere_seal_single_blocks_kernel<T, 256><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else if (D == 320) { \
                sphere_seal_single_blocks_kernel<T, 320><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else if (D == 512) { \
                sphere_seal_single_blocks_kernel<T, 512><<<grid, block, 0, stream>>>(kp, signs_dev, dst_packed_dev, dst_scale_dev, radii_h, row_ids_dev, blk_ids_dev, B_active, R, H_kv, M_max, B, rope_dim, row_is_i64, blk_is_i64, blk_per_head); \
            } else { \
                return -3; \
            } \
        } while (0)

    if (dtype_tag == 0) {
        DISPATCH_SEAL_SINGLE_D(__half);
    } else if (dtype_tag == 1) {
        DISPATCH_SEAL_SINGLE_D(__nv_bfloat16);
    } else if (dtype_tag == 2) {
        DISPATCH_SEAL_SINGLE_D(float);
    } else {
        return -1;
    }
    #undef DISPATCH_SEAL_SINGLE_D
    return static_cast<int>(cudaGetLastError());
}

int launch_sphere_score_blocks(
    const void* q_dev,
    const uint8_t* packed_dev,
    const float* scale_dev,
    const void* radii_dev,
    const float* signs_dev,
    const void* row_ids_dev,
    const void* num_valid_dev,
    float* out_scores_dev,
    int64_t B_batch,
    int64_t q_toks,
    int64_t H_q,
    int64_t H_kv,
    int64_t R,
    int64_t M_max,
    int64_t M_cap,
    int64_t D,
    int64_t rope_dim,
    int64_t fixed_num_valid,
    float beta,
    int q_dtype_tag,
    int row_is_i64,
    int nv_is_i64,
    void* stream_ptr
) {
    if (B_batch <= 0 || H_kv <= 0 || M_cap <= 0) return 0;
    if (q_toks <= 0 || H_q <= 0 || (H_q % H_kv) != 0 || R <= 0 || M_max < 0 || rope_dim < 0 || rope_dim > D) {
        return -2;
    }
    if (H_kv > 65535 || B_batch > 65535) return -4;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(
        static_cast<unsigned int>((M_cap + 63) / 64),
        static_cast<unsigned int>(H_kv),
        static_cast<unsigned int>(B_batch)
    );
    dim3 block(256);
    const __half* radii_h = reinterpret_cast<const __half*>(radii_dev);

    #define DISPATCH_SCORE_D(QT) \
        do { \
            const QT* qp = reinterpret_cast<const QT*>(q_dev); \
            if (D == 64) { \
                sphere_score_blocks_kernel<QT, 64><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 128) { \
                sphere_score_blocks_kernel<QT, 128><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 192) { \
                sphere_score_blocks_kernel<QT, 192><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 256) { \
                sphere_score_blocks_kernel<QT, 256><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 320) { \
                sphere_score_blocks_kernel<QT, 320><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 512) { \
                sphere_score_blocks_kernel<QT, 512><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else { \
                return -3; \
            } \
        } while (0)

    if (q_dtype_tag == 0) {
        DISPATCH_SCORE_D(__half);
    } else if (q_dtype_tag == 1) {
        DISPATCH_SCORE_D(__nv_bfloat16);
    } else if (q_dtype_tag == 2) {
        DISPATCH_SCORE_D(float);
    } else {
        return -1;
    }
    #undef DISPATCH_SCORE_D
    return static_cast<int>(cudaGetLastError());
}

int launch_sphere_score_blocks_dp4a(
    const void* q_dev,
    const uint8_t* packed_dev,
    const float* scale_dev,
    const void* radii_dev,
    const float* signs_dev,
    const void* row_ids_dev,
    const void* num_valid_dev,
    float* out_scores_dev,
    int64_t B_batch,
    int64_t q_toks,
    int64_t H_q,
    int64_t H_kv,
    int64_t R,
    int64_t M_max,
    int64_t M_cap,
    int64_t D,
    int64_t rope_dim,
    int64_t fixed_num_valid,
    float beta,
    int q_dtype_tag,
    int row_is_i64,
    int nv_is_i64,
    void* stream_ptr
) {
    if (B_batch <= 0 || H_kv <= 0 || M_cap <= 0) return 0;
    if (q_toks <= 0 || H_q <= 0 || (H_q % H_kv) != 0 || R <= 0 || M_max < 0 || rope_dim < 0 || rope_dim > D) {
        return -2;
    }
    if (H_kv > 65535 || B_batch > 65535) return -4;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(
        static_cast<unsigned int>((M_cap + 63) / 64),
        static_cast<unsigned int>(H_kv),
        static_cast<unsigned int>(B_batch)
    );
    dim3 block(256);
    const __half* radii_h = reinterpret_cast<const __half*>(radii_dev);

    #define DISPATCH_SCORE_DP4A_D(QT) \
        do { \
            const QT* qp = reinterpret_cast<const QT*>(q_dev); \
            if (D == 64) { \
                sphere_score_blocks_dp4a_kernel<QT, 64><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 128) { \
                sphere_score_blocks_dp4a_kernel<QT, 128><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 192) { \
                sphere_score_blocks_dp4a_kernel<QT, 192><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 256) { \
                sphere_score_blocks_dp4a_kernel<QT, 256><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 320) { \
                sphere_score_blocks_dp4a_kernel<QT, 320><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else if (D == 512) { \
                sphere_score_blocks_dp4a_kernel<QT, 512><<<grid, block, 0, stream>>>(qp, packed_dev, scale_dev, radii_h, signs_dev, row_ids_dev, num_valid_dev, out_scores_dev, B_batch, q_toks, H_q, H_kv, R, M_max, M_cap, rope_dim, fixed_num_valid, beta, row_is_i64, nv_is_i64); \
            } else { \
                return -3; \
            } \
        } while (0)

    if (q_dtype_tag == 0) {
        DISPATCH_SCORE_DP4A_D(__half);
    } else if (q_dtype_tag == 1) {
        DISPATCH_SCORE_DP4A_D(__nv_bfloat16);
    } else if (q_dtype_tag == 2) {
        DISPATCH_SCORE_DP4A_D(float);
    } else {
        return -1;
    }
    #undef DISPATCH_SCORE_DP4A_D
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
"""


# ---------------------------------------------------------------------------
# Deterministic Randomized Walsh-Hadamard Transform (PyTorch golden math)
# ---------------------------------------------------------------------------

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_head_dim(d: int) -> None:
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={d}; expected one of {SUPPORTED_HEAD_DIMS}")


def _validate_rope_dim(rope_dim: int, d: int) -> None:
    if not (0 <= rope_dim <= d):
        raise ValueError(f"rope_dim must satisfy 0 <= rope_dim <= D ({d}), got {rope_dim}")


def _validate_signs(signs: torch.Tensor, d: int, device: torch.device) -> torch.Tensor:
    if signs.ndim != 1 or signs.shape[0] != d:
        raise ValueError(f"signs must have shape ({d},), got {tuple(signs.shape)}")
    if signs.device != device:
        raise ValueError(f"signs device ({signs.device}) must match input device ({device})")
    if signs.dtype != torch.float32:
        signs = signs.float()
    if not signs.is_contiguous():
        signs = signs.contiguous()
    return signs


def make_randomized_wht_signs(
    d: int,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create deterministic +/-1.0f WHT sign vector matching `bench_sphere_gate.py`."""
    if d <= 0:
        raise ValueError(f"d must be positive, got {d}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.where(torch.randint(0, 2, (d,), generator=g) == 1, 1.0, -1.0)
    return signs.to(device=device, dtype=torch.float32)


def _wht_pow2_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal WHT along last dimension for power-of-2 D."""
    d = x.shape[-1]
    assert _is_power_of_two(d), f"D={d} must be power of 2"
    y = x.float()
    h = 1
    while h < d:
        y = y.view(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return y * (1.0 / math.sqrt(d))


def wht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal WHT along last dim: full-D for power-of-2, block-64 for non-pow2 multiples of 64."""
    d = x.shape[-1]
    if _is_power_of_two(d):
        return _wht_pow2_last_dim(x)
    if d > 0 and (d % 64) == 0:
        chunks = x.reshape(*x.shape[:-1], d // 64, 64)
        return _wht_pow2_last_dim(chunks).reshape(*x.shape)
    raise ValueError(f"D={d} must be a power of 2 or a positive multiple of 64")


def rwht(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Deterministic Randomized Walsh-Hadamard Transform (orthogonal, norm & dot preserving)."""
    if signs.ndim != 1 or signs.shape[0] != x.shape[-1]:
        raise ValueError(f"signs shape {tuple(signs.shape)} incompatible with last dim {x.shape[-1]}")
    return wht_last_dim(x.float() * signs.float())


def sphere_index_bytes_per_block(head_dim: int) -> int:
    """Exact storage footprint per KV block in bytes: D // 2 (INT4) + 4 (FP32 scale) + 4 (2x FP16 radii)."""
    _validate_head_dim(head_dim)
    return head_dim // 2 + 8


# ---------------------------------------------------------------------------
# Pure PyTorch Golden References
# ---------------------------------------------------------------------------

@torch.no_grad()
def sphere_seal_reference(
    k_blocks: torch.Tensor,
    signs: torch.Tensor,
    rope_dim: int,
    out_packed: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_radii: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Golden PyTorch reference for sealing key blocks `(..., B, D)` into SphereIndex INT4 WHT."""
    if k_blocks.ndim < 3:
        raise ValueError(f"k_blocks must have at least 3 dims (..., B, D), got {tuple(k_blocks.shape)}")
    lead = k_blocks.shape[:-2]
    b_len, d = k_blocks.shape[-2], k_blocks.shape[-1]
    if b_len <= 0:
        raise ValueError(f"Block size B must be >= 1, got {b_len}")
    _validate_head_dim(d)
    _validate_rope_dim(rope_dim, d)
    dev = k_blocks.device
    signs_f = _validate_signs(signs, d, dev)

    exp_packed = (*lead, d // 2)
    exp_scale = tuple(lead)
    exp_radii = (*lead, 2)

    if out_packed is not None:
        if out_packed.shape != exp_packed or out_packed.dtype != torch.uint8 or out_packed.device != dev:
            raise ValueError(f"out_packed must be uint8 {exp_packed} on {dev}")
    if out_scale is not None:
        if out_scale.shape != exp_scale or out_scale.dtype != torch.float32 or out_scale.device != dev:
            raise ValueError(f"out_scale must be float32 {exp_scale} on {dev}")
    if out_radii is not None:
        if out_radii.shape != exp_radii or out_radii.dtype != torch.float16 or out_radii.device != dev:
            raise ValueError(f"out_radii must be float16 {exp_radii} on {dev}")

    if k_blocks.numel() == 0:
        packed = out_packed if out_packed is not None else torch.empty(exp_packed, dtype=torch.uint8, device=dev)
        scale = out_scale if out_scale is not None else torch.empty(exp_scale, dtype=torch.float32, device=dev)
        radii = out_radii if out_radii is not None else torch.empty(exp_radii, dtype=torch.float16, device=dev)
        return packed, scale, radii

    kf = k_blocks.float()
    mu = kf.mean(dim=-2)  # (*lead, D)
    if b_len == 1:
        r_rope = torch.zeros(lead, dtype=torch.float32, device=dev)
        r_nope = torch.zeros(lead, dtype=torch.float32, device=dev)
    else:
        diff = kf - mu.unsqueeze(-2)
        if rope_dim > 0:
            r_rope = torch.linalg.vector_norm(diff[..., :rope_dim], dim=-1).amax(dim=-1)
        else:
            r_rope = torch.zeros(lead, dtype=torch.float32, device=dev)
        if rope_dim < d:
            r_nope = torch.linalg.vector_norm(diff[..., rope_dim:], dim=-1).amax(dim=-1)
        else:
            r_nope = torch.zeros(lead, dtype=torch.float32, device=dev)

    radii_val = torch.stack((r_rope, r_nope), dim=-1).clamp(min=0.0, max=_FP16_MAX).to(torch.float16)

    mu_rot = rwht(mu, signs_f)
    scale_val = (mu_rot.abs().amax(dim=-1) / 7.0).clamp(min=_SCALE_MIN)
    q = torch.round(mu_rot / scale_val.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16)
    q0 = q[..., 0::2] + 8
    q1 = q[..., 1::2] + 8
    packed_val = (q0 | (q1 << 4)).to(torch.uint8)

    if out_packed is not None:
        out_packed.copy_(packed_val)
        packed_res = out_packed
    else:
        packed_res = packed_val

    if out_scale is not None:
        out_scale.copy_(scale_val)
        scale_res = out_scale
    else:
        scale_res = scale_val

    if out_radii is not None:
        out_radii.copy_(radii_val)
        radii_res = out_radii
    else:
        radii_res = radii_val

    return packed_res, scale_res, radii_res


@torch.no_grad()
def sphere_seal_single_blocks_reference(
    k_hot_blocks: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_scale: torch.Tensor,
    dst_radii: torch.Tensor,
    row_ids: torch.Tensor,
    blk_ids: torch.Tensor,
    signs: torch.Tensor,
    rope_dim: int,
) -> None:
    """Golden PyTorch reference for sealing `(B_active, H_kv, B, D)` into `(R, H_kv, M_max, ...)`."""
    if k_hot_blocks.ndim != 4:
        raise ValueError(f"k_hot_blocks must be 4D (B_active, H_kv, B, D), got {tuple(k_hot_blocks.shape)}")
    b_act, h_kv, b_len, d = k_hot_blocks.shape
    if dst_packed.ndim != 4 or dst_scale.ndim != 3 or dst_radii.ndim != 4:
        raise ValueError("dst buffers must have shapes (R, H_kv, M_max, D//2), (R, H_kv, M_max), (R, H_kv, M_max, 2)")
    r_rows, h_dst, m_max, d_half = dst_packed.shape
    if h_dst != h_kv or d_half != d // 2:
        raise ValueError(f"dst_packed shape {tuple(dst_packed.shape)} incompatible with k_hot_blocks {tuple(k_hot_blocks.shape)}")
    if dst_scale.shape != (r_rows, h_kv, m_max) or dst_radii.shape != (r_rows, h_kv, m_max, 2):
        raise ValueError("dst_scale / dst_radii shape mismatch with dst_packed")
    if row_ids.ndim != 1 or row_ids.shape[0] != b_act:
        raise ValueError(f"row_ids must have shape ({b_act},), got {tuple(row_ids.shape)}")
    if blk_ids.ndim == 1:
        if blk_ids.shape[0] != b_act:
            raise ValueError(f"blk_ids must have shape ({b_act},), got {tuple(blk_ids.shape)}")
        blk_2d = blk_ids.unsqueeze(1).expand(b_act, h_kv)
    elif blk_ids.ndim == 2:
        if blk_ids.shape != (b_act, h_kv):
            raise ValueError(f"blk_ids must have shape ({b_act}, {h_kv}), got {tuple(blk_ids.shape)}")
        blk_2d = blk_ids
    else:
        raise ValueError(f"blk_ids must be 1D or 2D, got {tuple(blk_ids.shape)}")

    if b_act == 0 or h_kv == 0 or r_rows == 0 or m_max == 0:
        return
    if b_len <= 0:
        raise ValueError(f"Block size B must be >= 1, got {b_len}")

    dev = k_hot_blocks.device
    packed, scale, radii = sphere_seal_reference(k_hot_blocks, signs, rope_dim)
    rows_i64 = row_ids.to(dtype=torch.int64, device=dev)
    blk_2d_i64 = blk_2d.to(dtype=torch.int64, device=dev)
    heads = torch.arange(h_kv, dtype=torch.int64, device=dev)

    # Zero host sync (CUDA-graph-safe): iterate static B_active lanes sequentially using
    # 1-D index_select + index_copy_ on flattened views so PyTorch never calls .item() during capture.
    dp_flat = dst_packed.view(r_rows * h_kv * m_max, d // 2)
    ds_flat = dst_scale.view(r_rows * h_kv * m_max)
    dr_flat = dst_radii.view(r_rows * h_kv * m_max, 2)
    for bi in range(b_act):
        r_i = rows_i64[bi]
        b_i = blk_2d_i64[bi]
        valid = (r_i >= 0) & (r_i < r_rows) & (b_i >= 0) & (b_i < m_max)
        sr_i = r_i.clamp(0, r_rows - 1)
        sb_i = b_i.clamp(0, m_max - 1)
        flat_idx = (sr_i * h_kv + heads) * m_max + sb_i
        dp_flat.index_copy_(0, flat_idx, torch.where(valid.unsqueeze(-1), packed[bi], dp_flat.index_select(0, flat_idx)))
        ds_flat.index_copy_(0, flat_idx, torch.where(valid, scale[bi], ds_flat.index_select(0, flat_idx)))
        dr_flat.index_copy_(0, flat_idx, torch.where(valid.unsqueeze(-1), radii[bi], dr_flat.index_select(0, flat_idx)))


def _unpack_int4_to_f32(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `(..., D // 2)` uint8 nibbles into `(..., D)` float32 integers in [-7, +7]."""
    p = packed.to(torch.int16)
    q0 = (p & 0xF) - 8
    q1 = ((p >> 4) & 0xF) - 8
    return torch.stack((q0, q1), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).float()


def _quantize_q_rot_int8(q_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector INT8 quantization of rotated queries, matching the `__dp4a` kernel.

    Returns `(q_int8_as_f32, q_scale)` where `q_scale = max(|q_rot|) / 127` (clamped >= 1e-30) has a
    trailing singleton dim, and `q_int8_as_f32 = clamp(round_half_even(q_rot / q_scale), -127, 127)`.
    Any vector containing a non-finite lane yields `q_scale = NaN` and `q8 = 0`, matching the CUDA
    kernel so NaN propagates identically even when `beta == 0`.
    """
    nonfinite = ~torch.isfinite(q_rot).all(dim=-1, keepdim=True)
    safe_q = torch.where(nonfinite, torch.zeros_like(q_rot), q_rot)
    q_scale = (safe_q.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=_SCALE_MIN)
    q8 = torch.round(safe_q / q_scale).clamp(-127.0, 127.0)
    if bool(nonfinite.any().item()):
        nan_t = torch.tensor(float("nan"), dtype=q_scale.dtype, device=q_scale.device)
        q_scale = torch.where(nonfinite, nan_t, q_scale)
        q8 = torch.where(nonfinite, torch.zeros_like(q8), q8)
    return q8, q_scale


def _rotated_dot(
    q_rot: torch.Tensor,
    k_int4: torch.Tensor,
    k_scale: torch.Tensor,
    q_int8: bool,
) -> torch.Tensor:
    """`(N, Q, D) x (N, M, D) -> (N, Q, M)` scaled dot; `k_scale` is `(N, 1, M)`.

    With `q_int8=True` the integer dot `q_int8 . k_int4` is exact in FP32 (|sum| < 2^24) and is
    rescaled by `q_scale * k_scale`, exactly as the CUDA `__dp4a` kernel does.
    """
    if not q_int8:
        return torch.bmm(q_rot, k_int4.transpose(1, 2)) * k_scale
    q8, q_scale = _quantize_q_rot_int8(q_rot)
    return torch.bmm(q8, k_int4.transpose(1, 2)) * (q_scale * k_scale)


@torch.no_grad()
def sphere_score_reference(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
) -> torch.Tensor:
    """Golden PyTorch reference for SphereIndex INT4 WHT scoring (single-request and batched).

    Fully vectorized with zero `.item()` / host syncs so `OASISKV_DISABLE_SPHERE_CUDA=1`
    remains CUDA-graph-safe on GPU.
    """
    return _sphere_score_reference_impl(
        q, packed, scale, radii, signs, num_valid, rope_dim, beta=beta,
        out_scores=out_scores, row_ids=row_ids, m_cap=m_cap, q_int8=False,
    )


@torch.no_grad()
def _sphere_score_blocks_dp4a_ref(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
) -> torch.Tensor:
    """PyTorch reference for `sphere_score_blocks_dp4a`: identical to `sphere_score_reference` except the
    rotated query is quantized to symmetric per-vector INT8 before the INT4 dot (same rounding as CUDA)."""
    return _sphere_score_reference_impl(
        q, packed, scale, radii, signs, num_valid, rope_dim, beta=beta,
        out_scores=out_scores, row_ids=row_ids, m_cap=m_cap, q_int8=True,
    )


def _sphere_score_reference_impl(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
    q_int8: bool = False,
) -> torch.Tensor:
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta}")

    dev = q.device
    if packed.ndim == 3:
        # Single-request mode: packed (H_kv, M_max, D//2)
        if row_ids is not None:
            raise ValueError("row_ids is only valid for 4D batched packed buffers")
        h_kv, m_max, d_half = packed.shape
        d = d_half * 2
        _validate_head_dim(d)
        _validate_rope_dim(rope_dim, d)
        if scale.shape != (h_kv, m_max) or radii.shape != (h_kv, m_max, 2):
            raise ValueError("scale/radii shape mismatch with 3D packed")

        if q.ndim == 2:
            q_3d = q.unsqueeze(0)
        elif q.ndim == 3:
            q_3d = q
        else:
            raise ValueError(f"Single-request q must be 2D (H_q, D) or 3D (q_toks, H_q, D), got {tuple(q.shape)}")
        q_toks, h_q, d_q = q_3d.shape
        if d_q != d or h_q <= 0 or (h_q % h_kv) != 0:
            raise ValueError(f"q shape {tuple(q.shape)} incompatible with H_kv={h_kv}, D={d}")
        signs_f = _validate_signs(signs, d, dev)

        is_tensor_nv = isinstance(num_valid, torch.Tensor)
        if is_tensor_nv:
            if num_valid.numel() != 1:
                raise ValueError(f"Single-request mode requires scalar num_valid, got shape {tuple(num_valid.shape)}")
            if num_valid.device != dev:
                raise ValueError(f"num_valid device ({num_valid.device}) must match q device ({dev})")
            nv_clamped_t = num_valid.reshape(1).to(dtype=torch.int64, device=dev).clamp(min=0, max=m_max)
            default_cap = m_max
            nv_int: int | None = None
        else:
            nv_raw = int(num_valid)
            if nv_raw < 0:
                raise ValueError(f"num_valid must be >= 0, got {nv_raw}")
            nv_int = min(nv_raw, m_max)
            default_cap = nv_int
            nv_clamped_t = None

        if out_scores is not None:
            if out_scores.ndim != 2 or out_scores.shape[0] != h_kv or out_scores.dtype != torch.float32 or out_scores.device != dev:
                raise ValueError(f"out_scores must be float32 ({h_kv}, M_cap) on {dev}")
            eff_cap = out_scores.shape[1]
            if m_cap is not None and int(m_cap) != eff_cap:
                raise ValueError(f"m_cap={m_cap} disagrees with out_scores.shape[1]={eff_cap}")
        else:
            eff_cap = int(m_cap) if m_cap is not None else default_cap
            if eff_cap < 0:
                raise ValueError(f"m_cap must be >= 0, got {eff_cap}")

        if eff_cap == 0:
            return out_scores if out_scores is not None else torch.empty((h_kv, 0), dtype=torch.float32, device=dev)

        m_compute = min(m_max, eff_cap) if is_tensor_nv else min(nv_int if nv_int is not None else 0, eff_cap)
        result = torch.full((h_kv, eff_cap), float("-inf"), dtype=torch.float32, device=dev)
        if m_compute > 0:
            g = h_q // h_kv
            qf = q_3d.float().reshape(q_toks, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, q_toks * g, d)
            q_rot = rwht(qf, signs_f)
            k_int4 = _unpack_int4_to_f32(packed[:, :m_compute, :])  # (H_kv, m_compute, D)
            dot = _rotated_dot(q_rot, k_int4, scale[:, :m_compute].float().unsqueeze(1), q_int8)
            if beta != 0.0:
                if rope_dim > 0:
                    qn_rope = torch.linalg.vector_norm(qf[..., :rope_dim], dim=-1, keepdim=True)
                else:
                    qn_rope = torch.zeros((h_kv, q_toks * g, 1), dtype=torch.float32, device=dev)
                if rope_dim < d:
                    qn_nope = torch.linalg.vector_norm(qf[..., rope_dim:], dim=-1, keepdim=True)
                else:
                    qn_nope = torch.zeros((h_kv, q_toks * g, 1), dtype=torch.float32, device=dev)
                r_f = radii[:, :m_compute, :].float()
                rad = qn_rope * r_f[..., 0].unsqueeze(1) + qn_nope * r_f[..., 1].unsqueeze(1)
                dot = dot + float(beta) * rad
            scores_comp = dot.max(dim=1).values  # (H_kv, m_compute)
            if nv_clamped_t is not None:
                col_idx = torch.arange(m_compute, dtype=torch.int64, device=dev).unsqueeze(0)
                valid_mask = col_idx < nv_clamped_t.unsqueeze(0)
                scores_comp = torch.where(valid_mask, scores_comp, torch.full_like(scores_comp, float("-inf")))
            result[:, :m_compute] = scores_comp

        if out_scores is not None:
            out_scores.copy_(result)
            return out_scores
        return result

    if packed.ndim == 4:
        # Batched serving mode: packed (R, H_kv, M_max, D//2)
        if row_ids is None:
            raise ValueError("row_ids is required when packed is 4D (R, H_kv, M_max, D//2)")
        r_rows, h_kv, m_max, d_half = packed.shape
        d = d_half * 2
        _validate_head_dim(d)
        _validate_rope_dim(rope_dim, d)
        if scale.shape != (r_rows, h_kv, m_max) or radii.shape != (r_rows, h_kv, m_max, 2):
            raise ValueError("scale/radii shape mismatch with 4D packed")

        if q.ndim == 3:
            q_4d = q.unsqueeze(1)
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(
                f"Batched q must be 3D (B_batch, H_q, D) or 4D (B_batch, q_toks, H_q, D), got {tuple(q.shape)}"
            )
        b_batch, q_toks, h_q, d_q = q_4d.shape
        if d_q != d or h_q <= 0 or (h_q % h_kv) != 0:
            raise ValueError(f"q shape {tuple(q.shape)} incompatible with H_kv={h_kv}, D={d}")
        if row_ids.ndim != 1 or row_ids.shape[0] != b_batch:
            raise ValueError(f"row_ids must have shape ({b_batch},), got {tuple(row_ids.shape)}")
        signs_f = _validate_signs(signs, d, dev)

        if out_scores is not None:
            if (
                out_scores.ndim != 3
                or out_scores.shape[:2] != (b_batch, h_kv)
                or out_scores.dtype != torch.float32
                or out_scores.device != dev
            ):
                raise ValueError(f"out_scores must be float32 ({b_batch}, {h_kv}, M_cap) on {dev}")
            eff_cap = out_scores.shape[2]
            if m_cap is not None and int(m_cap) != eff_cap:
                raise ValueError(f"m_cap={m_cap} disagrees with out_scores.shape[2]={eff_cap}")
        else:
            eff_cap = int(m_cap) if m_cap is not None else m_max
            if eff_cap < 0:
                raise ValueError(f"m_cap must be >= 0, got {eff_cap}")

        if b_batch == 0 or eff_cap == 0:
            return (
                out_scores
                if out_scores is not None
                else torch.empty((b_batch, h_kv, eff_cap), dtype=torch.float32, device=dev)
            )

        if isinstance(num_valid, torch.Tensor):
            if num_valid.ndim != 1 or num_valid.shape[0] != b_batch:
                raise ValueError(f"num_valid must have shape ({b_batch},), got {tuple(num_valid.shape)}")
            nv_vec = num_valid.to(dtype=torch.int64, device=dev)
        else:
            nv_raw = int(num_valid)
            if nv_raw < 0:
                raise ValueError(f"num_valid must be >= 0, got {nv_raw}")
            nv_vec = torch.full((b_batch,), nv_raw, dtype=torch.int64, device=dev)

        rows_i64 = row_ids.to(dtype=torch.int64, device=dev)
        result = torch.full((b_batch, h_kv, eff_cap), float("-inf"), dtype=torch.float32, device=dev)
        m_compute = min(m_max, eff_cap)

        if r_rows > 0 and m_compute > 0:
            row_valid = (rows_i64 >= 0) & (rows_i64 < r_rows)
            safe_rows = rows_i64.clamp(min=0, max=r_rows - 1)
            nv_eff = torch.where(row_valid, nv_vec.clamp(min=0, max=m_max), torch.zeros_like(nv_vec))

            p_sel = packed.index_select(0, safe_rows)[:, :, :m_compute, :]  # (B_batch, H_kv, m_compute, D//2)
            s_sel = scale.index_select(0, safe_rows)[:, :, :m_compute].float()  # (B_batch, H_kv, m_compute)
            r_sel = radii.index_select(0, safe_rows)[:, :, :m_compute, :].float()  # (B_batch, H_kv, m_compute, 2)

            g = h_q // h_kv
            qf = (
                q_4d.float()
                .reshape(b_batch, q_toks, h_kv, g, d)
                .permute(0, 2, 1, 3, 4)
                .reshape(b_batch * h_kv, q_toks * g, d)
            )
            q_rot = rwht(qf, signs_f)
            k_int4 = _unpack_int4_to_f32(p_sel).reshape(b_batch * h_kv, m_compute, d)
            dot = _rotated_dot(q_rot, k_int4, s_sel.reshape(b_batch * h_kv, 1, m_compute), q_int8)
            if beta != 0.0:
                if rope_dim > 0:
                    qn_rope = torch.linalg.vector_norm(qf[..., :rope_dim], dim=-1, keepdim=True)
                else:
                    qn_rope = torch.zeros((b_batch * h_kv, q_toks * g, 1), dtype=torch.float32, device=dev)
                if rope_dim < d:
                    qn_nope = torch.linalg.vector_norm(qf[..., rope_dim:], dim=-1, keepdim=True)
                else:
                    qn_nope = torch.zeros((b_batch * h_kv, q_toks * g, 1), dtype=torch.float32, device=dev)
                r_flat = r_sel.reshape(b_batch * h_kv, m_compute, 2)
                rad = qn_rope * r_flat[..., 0].unsqueeze(1) + qn_nope * r_flat[..., 1].unsqueeze(1)
                dot = dot + float(beta) * rad

            scores_comp = dot.max(dim=1).values.reshape(b_batch, h_kv, m_compute)
            col_idx = torch.arange(m_compute, dtype=torch.int64, device=dev).view(1, 1, m_compute)
            valid_mask = col_idx < nv_eff.view(b_batch, 1, 1)
            result[:, :, :m_compute] = torch.where(
                valid_mask, scores_comp, torch.full_like(scores_comp, float("-inf"))
            )

        if out_scores is not None:
            out_scores.copy_(result)
            return out_scores
        return result

    raise ValueError(f"packed must be 3D (H_kv, M_max, D//2) or 4D (R, H_kv, M_max, D//2), got {tuple(packed.shape)}")


# ---------------------------------------------------------------------------
# ctypes CUDA Extension Wrapper & JIT Compiler
# ---------------------------------------------------------------------------

def _dtype_tag(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float32:
        return 2
    raise TypeError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _idx_is_i64(tensor: torch.Tensor, name: str) -> int:
    if tensor.dtype == torch.int32:
        return 0
    if tensor.dtype == torch.int64:
        return 1
    raise TypeError(f"{name} must be int32 or int64, got {tensor.dtype}")


def _use_cuda_kernel(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if os.environ.get("OASISKV_DISABLE_SPHERE_CUDA", "0").strip().lower() in ("1", "true", "yes"):
        return False
    return True


class _SphereLibWrapper:
    _SEAL_BLOCKS_ARGTYPES = [
        ctypes.c_void_p,  # k_blocks_dev
        ctypes.c_void_p,  # signs_dev
        ctypes.c_void_p,  # out_packed_dev
        ctypes.c_void_p,  # out_scale_dev
        ctypes.c_void_p,  # out_radii_dev
        ctypes.c_int64,   # N
        ctypes.c_int64,   # B
        ctypes.c_int64,   # D
        ctypes.c_int64,   # rope_dim
        ctypes.c_int,     # dtype_tag
        ctypes.c_void_p,  # stream_ptr
    ]

    _SEAL_SINGLE_ARGTYPES = [
        ctypes.c_void_p,  # k_hot_dev
        ctypes.c_void_p,  # signs_dev
        ctypes.c_void_p,  # dst_packed_dev
        ctypes.c_void_p,  # dst_scale_dev
        ctypes.c_void_p,  # dst_radii_dev
        ctypes.c_void_p,  # row_ids_dev
        ctypes.c_void_p,  # blk_ids_dev
        ctypes.c_int64,   # B_active
        ctypes.c_int64,   # R
        ctypes.c_int64,   # H_kv
        ctypes.c_int64,   # M_max
        ctypes.c_int64,   # B
        ctypes.c_int64,   # D
        ctypes.c_int64,   # rope_dim
        ctypes.c_int,     # dtype_tag
        ctypes.c_int,     # row_is_i64
        ctypes.c_int,     # blk_is_i64
        ctypes.c_int,     # blk_per_head
        ctypes.c_void_p,  # stream_ptr
    ]

    _SCORE_BLOCKS_ARGTYPES = [
        ctypes.c_void_p,  # q_dev
        ctypes.c_void_p,  # packed_dev
        ctypes.c_void_p,  # scale_dev
        ctypes.c_void_p,  # radii_dev
        ctypes.c_void_p,  # signs_dev
        ctypes.c_void_p,  # row_ids_dev
        ctypes.c_void_p,  # num_valid_dev
        ctypes.c_void_p,  # out_scores_dev
        ctypes.c_int64,   # B_batch
        ctypes.c_int64,   # q_toks
        ctypes.c_int64,   # H_q
        ctypes.c_int64,   # H_kv
        ctypes.c_int64,   # R
        ctypes.c_int64,   # M_max
        ctypes.c_int64,   # M_cap
        ctypes.c_int64,   # D
        ctypes.c_int64,   # rope_dim
        ctypes.c_int64,   # fixed_num_valid
        ctypes.c_float,   # beta
        ctypes.c_int,     # q_dtype_tag
        ctypes.c_int,     # row_is_i64
        ctypes.c_int,     # nv_is_i64
        ctypes.c_void_p,  # stream_ptr
    ]

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

        self._seal_blocks = lib.launch_sphere_seal_blocks
        self._seal_blocks.argtypes = self._SEAL_BLOCKS_ARGTYPES
        self._seal_blocks.restype = ctypes.c_int

        self._seal_single = lib.launch_sphere_seal_single_blocks
        self._seal_single.argtypes = self._SEAL_SINGLE_ARGTYPES
        self._seal_single.restype = ctypes.c_int

        self._score_blocks = lib.launch_sphere_score_blocks
        self._score_blocks.argtypes = self._SCORE_BLOCKS_ARGTYPES
        self._score_blocks.restype = ctypes.c_int

        self._score_blocks_dp4a = lib.launch_sphere_score_blocks_dp4a
        self._score_blocks_dp4a.argtypes = self._SCORE_BLOCKS_ARGTYPES
        self._score_blocks_dp4a.restype = ctypes.c_int

    def seal_blocks(
        self,
        k_blocks: torch.Tensor,
        signs: torch.Tensor,
        out_packed: torch.Tensor,
        out_scale: torch.Tensor,
        out_radii: torch.Tensor,
        rope_dim: int,
    ) -> None:
        n, b_len, d = k_blocks.shape
        if n == 0:
            return
        dtag = _dtype_tag(k_blocks.dtype)
        dev = k_blocks.device
        with torch.cuda.device(dev):
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            rc = self._seal_blocks(
                k_blocks.data_ptr(),
                signs.data_ptr(),
                out_packed.data_ptr(),
                out_scale.data_ptr(),
                out_radii.data_ptr(),
                n,
                b_len,
                d,
                int(rope_dim),
                dtag,
                stream_ptr,
            )
        if rc != 0:
            raise RuntimeError(f"launch_sphere_seal_blocks failed: cudaError={rc}")

    def seal_single_blocks(
        self,
        k_hot: torch.Tensor,
        signs: torch.Tensor,
        dst_packed: torch.Tensor,
        dst_scale: torch.Tensor,
        dst_radii: torch.Tensor,
        row_ids: torch.Tensor,
        blk_ids: torch.Tensor,
        rope_dim: int,
    ) -> None:
        b_act, h_kv, b_len, d = k_hot.shape
        r_rows, _, m_max, _ = dst_packed.shape
        if b_act == 0 or h_kv == 0 or r_rows == 0 or m_max == 0:
            return
        dtag = _dtype_tag(k_hot.dtype)
        row_i64 = _idx_is_i64(row_ids, "row_ids")
        blk_i64 = _idx_is_i64(blk_ids, "blk_ids")
        blk_per_head = 1 if blk_ids.ndim == 2 else 0
        dev = k_hot.device
        with torch.cuda.device(dev):
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            rc = self._seal_single(
                k_hot.data_ptr(),
                signs.data_ptr(),
                dst_packed.data_ptr(),
                dst_scale.data_ptr(),
                dst_radii.data_ptr(),
                row_ids.data_ptr(),
                blk_ids.data_ptr(),
                b_act,
                r_rows,
                h_kv,
                m_max,
                b_len,
                d,
                int(rope_dim),
                dtag,
                row_i64,
                blk_i64,
                blk_per_head,
                stream_ptr,
            )
        if rc != 0:
            raise RuntimeError(f"launch_sphere_seal_single_blocks failed: cudaError={rc}")

    def score_blocks(
        self,
        q_4d: torch.Tensor,
        packed_4d: torch.Tensor,
        scale_3d: torch.Tensor,
        radii_4d: torch.Tensor,
        signs: torch.Tensor,
        out_scores_3d: torch.Tensor,
        rope_dim: int,
        beta: float,
        row_ids: torch.Tensor | None,
        num_valid_tensor: torch.Tensor | None,
        fixed_num_valid: int,
        dp4a: bool = False,
    ) -> None:
        b_batch, q_toks, h_q, d = q_4d.shape
        r_rows, h_kv, m_max, _ = packed_4d.shape
        m_cap = out_scores_3d.shape[2]
        if b_batch == 0 or h_kv == 0 or m_cap == 0:
            return
        q_dtag = _dtype_tag(q_4d.dtype)
        row_ptr = row_ids.data_ptr() if row_ids is not None else 0
        row_i64 = _idx_is_i64(row_ids, "row_ids") if row_ids is not None else 0
        nv_ptr = num_valid_tensor.data_ptr() if num_valid_tensor is not None else 0
        nv_i64 = _idx_is_i64(num_valid_tensor, "num_valid") if num_valid_tensor is not None else 0
        dev = q_4d.device
        with torch.cuda.device(dev):
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            launch = self._score_blocks_dp4a if dp4a else self._score_blocks
            rc = launch(
                q_4d.data_ptr(),
                packed_4d.data_ptr(),
                scale_3d.data_ptr(),
                radii_4d.data_ptr(),
                signs.data_ptr(),
                row_ptr,
                nv_ptr,
                out_scores_3d.data_ptr(),
                b_batch,
                q_toks,
                h_q,
                h_kv,
                r_rows,
                m_max,
                m_cap,
                d,
                int(rope_dim),
                int(fixed_num_valid),
                float(beta),
                q_dtag,
                row_i64,
                nv_i64,
                stream_ptr,
            )
        if rc != 0:
            name = "launch_sphere_score_blocks_dp4a" if dp4a else "launch_sphere_score_blocks"
            raise RuntimeError(f"{name} failed: cudaError={rc}")


def get_sphere_extension(device: torch.device | int | None = None) -> _SphereLibWrapper:
    """JIT-compile (cached per SM arch and user) and return the SphereIndex CUDA ctypes wrapper."""
    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    arch_key = (cc_major, cc_minor)
    cached = _SPHERE_LIBS.get(arch_key)
    if cached is not None:
        return cached

    with _SPHERE_BUILD_LOCK:
        cached = _SPHERE_LIBS.get(arch_key)
        if cached is not None:
            return cached

        from ._cuda_ext_cache import build_or_load_cuda_so, load_verified_cuda_cdll, require_nvidia_cuda

        # Miss path only (a HIP process never populates the cache): HIP reports NVIDIA-looking
        # capabilities (gfx90a -> (9, 0)), so never JIT an sm_XX build there.
        require_nvidia_cuda("SphereIndex CUDA extension")
        arch = f"sm_{cc_major}{cc_minor}"
        sig = hashlib.sha256((_CUDA_SRC + arch).encode()).hexdigest()[:12]
        so_path = build_or_load_cuda_so(
            subdir="sphere",
            stem=f"sphere_index_{arch}_{sig}",
            cuda_src=_CUDA_SRC,
            arch=arch,
        )
        wrapper = _SphereLibWrapper(load_verified_cuda_cdll(so_path))
        _SPHERE_LIBS[arch_key] = wrapper
        return wrapper


# ---------------------------------------------------------------------------
# Public High-Level API (CUDA-accelerated with automatic PyTorch fallback)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sphere_seal_blocks(
    k_blocks: torch.Tensor,
    signs: torch.Tensor,
    rope_dim: int,
    out_packed: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_radii: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seal key blocks `(..., B, D)` (BF16/FP16/FP32) into compact SphereIndex INT4 WHT buffers.

    Returns `(packed, scale, radii)` with shapes `(..., D//2) uint8`, `(...,) float32`, `(..., 2) float16`.
    CUDA-graph-safe when `out_*` tensors are pre-allocated (zero host syncs).
    """
    if not _use_cuda_kernel(k_blocks.device):
        return sphere_seal_reference(k_blocks, signs, rope_dim, out_packed, out_scale, out_radii)

    if k_blocks.ndim < 3:
        raise ValueError(f"k_blocks must have at least 3 dims (..., B, D), got {tuple(k_blocks.shape)}")
    lead = k_blocks.shape[:-2]
    b_len, d = k_blocks.shape[-2], k_blocks.shape[-1]
    if b_len <= 0:
        raise ValueError(f"Block size B must be >= 1, got {b_len}")
    _validate_head_dim(d)
    _validate_rope_dim(rope_dim, d)
    _dtype_tag(k_blocks.dtype)
    dev = k_blocks.device
    signs_c = _validate_signs(signs, d, dev)

    exp_packed = (*lead, d // 2)
    exp_scale = tuple(lead)
    exp_radii = (*lead, 2)

    if out_packed is None:
        out_packed = torch.empty(exp_packed, dtype=torch.uint8, device=dev)
    elif out_packed.shape != exp_packed or out_packed.dtype != torch.uint8 or out_packed.device != dev or not out_packed.is_contiguous():
        raise ValueError(f"out_packed must be contiguous uint8 {exp_packed} on {dev}")

    if out_scale is None:
        out_scale = torch.empty(exp_scale, dtype=torch.float32, device=dev)
    elif out_scale.shape != exp_scale or out_scale.dtype != torch.float32 or out_scale.device != dev or not out_scale.is_contiguous():
        raise ValueError(f"out_scale must be contiguous float32 {exp_scale} on {dev}")

    if out_radii is None:
        out_radii = torch.empty(exp_radii, dtype=torch.float16, device=dev)
    elif out_radii.shape != exp_radii or out_radii.dtype != torch.float16 or out_radii.device != dev or not out_radii.is_contiguous():
        raise ValueError(f"out_radii must be contiguous float16 {exp_radii} on {dev}")

    n = 1
    for dim in lead:
        n *= dim
    if n == 0:
        return out_packed, out_scale, out_radii

    k_c = k_blocks if k_blocks.is_contiguous() else k_blocks.contiguous()
    ext = get_sphere_extension(dev)
    ext.seal_blocks(
        k_c.view(n, b_len, d),
        signs_c,
        out_packed.view(n, d // 2),
        out_scale.view(n),
        out_radii.view(n, 2),
        rope_dim,
    )
    return out_packed, out_scale, out_radii


@torch.no_grad()
def sphere_seal_single_blocks(
    k_hot_blocks: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_scale: torch.Tensor,
    dst_radii: torch.Tensor,
    row_ids: torch.Tensor,
    blk_ids: torch.Tensor,
    signs: torch.Tensor,
    rope_dim: int,
) -> None:
    """Seal `(B_active, H_kv, B, D)` hot blocks directly into `(R, H_kv, M_max, ...)` buffers.

    Designed for decode block-boundary rotation: 1 CUDA-graph-safe kernel launch, zero host sync.
    Lanes with out-of-range `row_ids` or `blk_ids` (e.g., negative padding) are safely skipped.
    """
    if not _use_cuda_kernel(k_hot_blocks.device):
        sphere_seal_single_blocks_reference(
            k_hot_blocks, dst_packed, dst_scale, dst_radii, row_ids, blk_ids, signs, rope_dim
        )
        return

    if k_hot_blocks.ndim != 4:
        raise ValueError(f"k_hot_blocks must be 4D (B_active, H_kv, B, D), got {tuple(k_hot_blocks.shape)}")
    b_act, h_kv, b_len, d = k_hot_blocks.shape
    if b_len <= 0:
        raise ValueError(f"Block size B must be >= 1, got {b_len}")
    _validate_head_dim(d)
    _validate_rope_dim(rope_dim, d)
    _dtype_tag(k_hot_blocks.dtype)
    dev = k_hot_blocks.device

    if dst_packed.ndim != 4 or dst_scale.ndim != 3 or dst_radii.ndim != 4:
        raise ValueError("dst buffers must have shapes (R, H_kv, M_max, D//2), (R, H_kv, M_max), (R, H_kv, M_max, 2)")
    r_rows, h_dst, m_max, d_half = dst_packed.shape
    if h_dst != h_kv or d_half != d // 2:
        raise ValueError(f"dst_packed shape {tuple(dst_packed.shape)} incompatible with k_hot_blocks {tuple(k_hot_blocks.shape)}")
    if dst_scale.shape != (r_rows, h_kv, m_max) or dst_radii.shape != (r_rows, h_kv, m_max, 2):
        raise ValueError("dst_scale / dst_radii shape mismatch with dst_packed")
    if dst_packed.dtype != torch.uint8 or dst_scale.dtype != torch.float32 or dst_radii.dtype != torch.float16:
        raise TypeError("dst buffers must be (uint8, float32, float16)")
    if dst_packed.device != dev or dst_scale.device != dev or dst_radii.device != dev:
        raise ValueError("All destination buffers must reside on the same device as k_hot_blocks")
    if not (dst_packed.is_contiguous() and dst_scale.is_contiguous() and dst_radii.is_contiguous()):
        raise ValueError("dst_packed, dst_scale, and dst_radii must be contiguous")

    if row_ids.ndim != 1 or row_ids.shape[0] != b_act or row_ids.device != dev:
        raise ValueError(f"row_ids must have shape ({b_act},) on {dev}")
    if blk_ids.device != dev:
        raise ValueError(f"blk_ids must reside on {dev}")
    if blk_ids.ndim == 1:
        if blk_ids.shape[0] != b_act:
            raise ValueError(f"blk_ids must have shape ({b_act},), got {tuple(blk_ids.shape)}")
    elif blk_ids.ndim == 2:
        if blk_ids.shape != (b_act, h_kv):
            raise ValueError(f"blk_ids must have shape ({b_act}, {h_kv}), got {tuple(blk_ids.shape)}")
    else:
        raise ValueError(f"blk_ids must be 1D or 2D, got {tuple(blk_ids.shape)}")

    if b_act == 0 or h_kv == 0:
        return

    signs_c = _validate_signs(signs, d, dev)
    k_c = k_hot_blocks if k_hot_blocks.is_contiguous() else k_hot_blocks.contiguous()
    row_c = row_ids if row_ids.is_contiguous() else row_ids.contiguous()
    blk_c = blk_ids if blk_ids.is_contiguous() else blk_ids.contiguous()

    ext = get_sphere_extension(dev)
    ext.seal_single_blocks(k_c, signs_c, dst_packed, dst_scale, dst_radii, row_c, blk_c, rope_dim)


@torch.no_grad()
def sphere_score_blocks(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
) -> torch.Tensor:
    """Fused SphereIndex INT4 WHT scoring for both single-request and batched serving.

    Single-request mode (`packed` is 3D `(H_kv, M_max, D//2)`):
      - `q`: `(H_q, D)` or `(q_toks, H_q, D)`
      - `num_valid`: `int` (valid block count)
      - returns `(H_kv, M_cap)` float32 (default `M_cap = num_valid`, padding blocks `>= num_valid` set to `-inf`).

    Batched mode (`packed` is 4D `(R, H_kv, M_max, D//2)`):
      - `q`: `(B_batch, H_q, D)` or `(B_batch, q_toks, H_q, D)`
      - `row_ids`: `(B_batch,)` int32/int64
      - `num_valid`: `(B_batch,)` int32/int64 tensor (`num_valid_per_row`) or scalar int
      - returns `(B_batch, H_kv, M_cap)` float32 (default `M_cap = M_max`, padding blocks `>= num_valid` set to `-inf`).

    100% CUDA-graph-safe on GPU (zero `.item()`, zero host syncs).
    """
    return _sphere_score_blocks_dispatch(
        q, packed, scale, radii, signs, num_valid, rope_dim, beta=beta,
        out_scores=out_scores, row_ids=row_ids, m_cap=m_cap, dp4a=False,
    )


@torch.no_grad()
def sphere_score_blocks_dp4a(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
) -> torch.Tensor:
    """`__dp4a` INT8-query x INT4-key variant of `sphere_score_blocks` (identical signature and output contract).

    The RWHT-rotated query is quantized per vector to symmetric INT8 (`q_scale = max|q_rot| / 127`) in shared
    memory and dotted against the INT4 centroids with `__dp4a` (exact FP32 fallback below sm_61); the result is
    rescaled by `q_scale * k_scale` before the beta-radius term. On CPU, or with `OASISKV_DISABLE_SPHERE_CUDA=1`,
    it runs `_sphere_score_blocks_dp4a_ref`, which models the same INT8 quantization so accuracy tests stay exact.
    """
    return _sphere_score_blocks_dispatch(
        q, packed, scale, radii, signs, num_valid, rope_dim, beta=beta,
        out_scores=out_scores, row_ids=row_ids, m_cap=m_cap, dp4a=True,
    )


@torch.no_grad()
def _sphere_score_blocks_dispatch(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int | torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    out_scores: torch.Tensor | None = None,
    *,
    row_ids: torch.Tensor | None = None,
    m_cap: int | None = None,
    dp4a: bool = False,
) -> torch.Tensor:
    if not _use_cuda_kernel(q.device):
        return _sphere_score_reference_impl(
            q, packed, scale, radii, signs, num_valid, rope_dim, beta=beta,
            out_scores=out_scores, row_ids=row_ids, m_cap=m_cap, q_int8=dp4a,
        )

    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta}")

    dev = q.device
    _dtype_tag(q.dtype)
    if packed.dtype != torch.uint8 or scale.dtype != torch.float32 or radii.dtype != torch.float16:
        raise TypeError("Index buffers must be packed: uint8, scale: float32, radii: float16")
    if packed.device != dev or scale.device != dev or radii.device != dev:
        raise ValueError("packed, scale, and radii must reside on the same device as q")
    if not (packed.is_contiguous() and scale.is_contiguous() and radii.is_contiguous()):
        raise ValueError("packed, scale, and radii must be contiguous")

    ext = get_sphere_extension(dev)

    if packed.ndim == 3:
        if row_ids is not None:
            raise ValueError("row_ids is only valid for 4D batched packed buffers")
        h_kv, m_max, d_half = packed.shape
        d = d_half * 2
        _validate_head_dim(d)
        _validate_rope_dim(rope_dim, d)
        if scale.shape != (h_kv, m_max) or radii.shape != (h_kv, m_max, 2):
            raise ValueError("scale/radii shape mismatch with 3D packed")

        if q.ndim == 2:
            q_4d = q.unsqueeze(0).unsqueeze(0)
        elif q.ndim == 3:
            q_4d = q.unsqueeze(0)
        else:
            raise ValueError(f"Single-request q must be 2D (H_q, D) or 3D (q_toks, H_q, D), got {tuple(q.shape)}")
        _, q_toks, h_q, d_q = q_4d.shape
        if d_q != d or h_q <= 0 or (h_q % h_kv) != 0:
            raise ValueError(f"q shape {tuple(q.shape)} incompatible with H_kv={h_kv}, D={d}")
        signs_c = _validate_signs(signs, d, dev)

        nv_tensor: torch.Tensor | None = None
        fixed_nv = 0
        if isinstance(num_valid, torch.Tensor):
            if num_valid.numel() != 1 or num_valid.device != dev:
                raise ValueError(f"Single-request tensor num_valid must have 1 element on {dev}")
            nv_tensor = num_valid.reshape(1)
            if not nv_tensor.is_contiguous():
                nv_tensor = nv_tensor.contiguous()
            if out_scores is not None:
                eff_cap = out_scores.shape[1]
            elif m_cap is not None:
                eff_cap = int(m_cap)
            else:
                eff_cap = m_max
        else:
            nv_raw = int(num_valid)
            if nv_raw < 0:
                raise ValueError(f"num_valid must be >= 0, got {nv_raw}")
            fixed_nv = min(nv_raw, m_max)
            if out_scores is not None:
                eff_cap = out_scores.shape[1]
            elif m_cap is not None:
                eff_cap = int(m_cap)
            else:
                eff_cap = fixed_nv

        if eff_cap < 0:
            raise ValueError(f"m_cap must be >= 0, got {eff_cap}")

        if out_scores is not None:
            if (
                out_scores.ndim != 2
                or out_scores.shape != (h_kv, eff_cap)
                or out_scores.dtype != torch.float32
                or out_scores.device != dev
                or not out_scores.is_contiguous()
            ):
                raise ValueError(f"out_scores must be contiguous float32 ({h_kv}, {eff_cap}) on {dev}")
            if m_cap is not None and int(m_cap) != eff_cap:
                raise ValueError(f"m_cap={m_cap} disagrees with out_scores.shape[1]={eff_cap}")
            out_2d = out_scores
        else:
            out_2d = torch.empty((h_kv, eff_cap), dtype=torch.float32, device=dev)

        if eff_cap == 0:
            return out_2d

        q_c = q_4d if q_4d.is_contiguous() else q_4d.contiguous()
        ext.score_blocks(
            q_c,
            packed.unsqueeze(0),
            scale.unsqueeze(0),
            radii.unsqueeze(0),
            signs_c,
            out_2d.unsqueeze(0),
            rope_dim,
            beta,
            row_ids=None,
            num_valid_tensor=nv_tensor,
            fixed_num_valid=fixed_nv,
            dp4a=dp4a,
        )
        return out_2d

    if packed.ndim == 4:
        if row_ids is None:
            raise ValueError("row_ids is required when packed is 4D (R, H_kv, M_max, D//2)")
        r_rows, h_kv, m_max, d_half = packed.shape
        d = d_half * 2
        _validate_head_dim(d)
        _validate_rope_dim(rope_dim, d)
        if scale.shape != (r_rows, h_kv, m_max) or radii.shape != (r_rows, h_kv, m_max, 2):
            raise ValueError("scale/radii shape mismatch with 4D packed")

        if q.ndim == 3:
            q_4d = q.unsqueeze(1)
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(
                f"Batched q must be 3D (B_batch, H_q, D) or 4D (B_batch, q_toks, H_q, D), got {tuple(q.shape)}"
            )
        b_batch, q_toks, h_q, d_q = q_4d.shape
        if d_q != d or h_q <= 0 or (h_q % h_kv) != 0:
            raise ValueError(f"q shape {tuple(q.shape)} incompatible with H_kv={h_kv}, D={d}")
        if row_ids.ndim != 1 or row_ids.shape[0] != b_batch or row_ids.device != dev:
            raise ValueError(f"row_ids must have shape ({b_batch},) on {dev}")
        signs_c = _validate_signs(signs, d, dev)

        nv_tensor = None
        fixed_nv = 0
        if isinstance(num_valid, torch.Tensor):
            if num_valid.ndim != 1 or num_valid.shape[0] != b_batch or num_valid.device != dev:
                raise ValueError(f"num_valid must have shape ({b_batch},) on {dev}")
            nv_tensor = num_valid if num_valid.is_contiguous() else num_valid.contiguous()
        else:
            fixed_nv = int(num_valid)
            if fixed_nv < 0:
                raise ValueError(f"num_valid must be >= 0, got {fixed_nv}")

        if out_scores is not None:
            if (
                out_scores.ndim != 3
                or out_scores.shape[:2] != (b_batch, h_kv)
                or out_scores.dtype != torch.float32
                or out_scores.device != dev
                or not out_scores.is_contiguous()
            ):
                raise ValueError(f"out_scores must be contiguous float32 ({b_batch}, {h_kv}, M_cap) on {dev}")
            eff_cap = out_scores.shape[2]
            if m_cap is not None and int(m_cap) != eff_cap:
                raise ValueError(f"m_cap={m_cap} disagrees with out_scores.shape[2]={eff_cap}")
            out_3d = out_scores
        else:
            eff_cap = int(m_cap) if m_cap is not None else m_max
            if eff_cap < 0:
                raise ValueError(f"m_cap must be >= 0, got {eff_cap}")
            out_3d = torch.empty((b_batch, h_kv, eff_cap), dtype=torch.float32, device=dev)

        if b_batch == 0 or eff_cap == 0:
            return out_3d

        q_c = q_4d if q_4d.is_contiguous() else q_4d.contiguous()
        row_c = row_ids if row_ids.is_contiguous() else row_ids.contiguous()
        ext.score_blocks(
            q_c,
            packed,
            scale,
            radii,
            signs_c,
            out_3d,
            rope_dim,
            beta,
            row_ids=row_c,
            num_valid_tensor=nv_tensor,
            fixed_num_valid=fixed_nv,
            dp4a=dp4a,
        )
        return out_3d

    raise ValueError(f"packed must be 3D (H_kv, M_max, D//2) or 4D (R, H_kv, M_max, D//2), got {tuple(packed.shape)}")


@torch.no_grad()
def sphere_score_blocks_batched(
    q: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    row_ids: torch.Tensor,
    num_valid_per_row: torch.Tensor,
    rope_dim: int,
    beta: float = 0.10,
    m_cap: int | None = None,
    out_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convenience wrapper for batched CUDA-graph-safe SphereIndex scoring."""
    return sphere_score_blocks(
        q,
        packed,
        scale,
        radii,
        signs,
        num_valid_per_row,
        rope_dim,
        beta=beta,
        out_scores=out_scores,
        row_ids=row_ids,
        m_cap=m_cap,
    )


def qblock_mean_queries(q_chunk: torch.Tensor, q_block_size: int) -> torch.Tensor:
    """Mean query per `q_block_size`-token block: `(chunk_len, H_q, D) -> (ceil(chunk_len / B_q), H_q, D)` FP32.

    The trailing block may be shorter than `B_q`; it is averaged over its real tokens only.
    Because the RWHT is linear, the mean of raw queries equals the mean of rotated queries.
    """
    if q_chunk.ndim != 3:
        raise ValueError(f"q_chunk must be 3D (chunk_len, H_q, D), got {tuple(q_chunk.shape)}")
    if q_block_size <= 0:
        raise ValueError(f"q_block_size must be >= 1, got {q_block_size}")
    n_tok, h_q, d = q_chunk.shape
    n_blk = (n_tok + q_block_size - 1) // q_block_size
    if n_blk == 0:
        return torch.empty((0, h_q, d), dtype=torch.float32, device=q_chunk.device)
    pad = n_blk * q_block_size - n_tok
    qf = q_chunk.float()
    if pad:
        qf = torch.cat([qf, qf.new_zeros((pad, h_q, d))], dim=0)
    sums = qf.view(n_blk, q_block_size, h_q, d).sum(dim=1)
    counts = torch.full((n_blk,), float(q_block_size), dtype=torch.float32, device=q_chunk.device)
    counts[-1] = float(q_block_size - pad)
    return sums / counts.view(n_blk, 1, 1)


def qblock_causal_queries(q_chunk: torch.Tensor, q_block_size: int) -> torch.Tensor:
    """Strictly causal representative query per `q_block_size`-token block: first token `q[qb * B_q]`."""
    if q_chunk.ndim != 3:
        raise ValueError(f"q_chunk must be 3D (chunk_len, H_q, D), got {tuple(q_chunk.shape)}")
    if q_block_size <= 0:
        raise ValueError(f"q_block_size must be >= 1, got {q_block_size}")
    if q_chunk.shape[0] == 0:
        return torch.empty((0, q_chunk.shape[1], q_chunk.shape[2]), dtype=torch.float32, device=q_chunk.device)
    return q_chunk[0::q_block_size].float().contiguous()


def _score_qblocks_reference(
    q_mean: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    nv: int,
    rope_dim: int,
    beta: float,
    q_int8: bool,
) -> torch.Tensor:
    """PyTorch path of `score_qblocks_against_sphere`: same math as the batched reference (max over G) but
    unpacks the shared index once instead of once per query block. Returns `(N_qblk, H_kv, nv)`."""
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    n_blk, h_q_eff, d = q_mean.shape
    h_kv = packed.shape[0]
    _validate_head_dim(d)
    _validate_rope_dim(rope_dim, d)
    if scale.shape != packed.shape[:2] or radii.shape != (*packed.shape[:2], 2):
        raise ValueError("scale/radii shape mismatch with 3D packed")
    signs_f = _validate_signs(signs, d, q_mean.device)
    g = h_q_eff // h_kv
    qf = q_mean.float().view(n_blk, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, n_blk * g, d)
    q_rot = rwht(qf, signs_f)
    k_int4 = _unpack_int4_to_f32(packed[:, :nv, :])  # (H_kv, nv, D)
    dot = _rotated_dot(q_rot, k_int4, scale[:, :nv].float().unsqueeze(1), q_int8)  # (H_kv, N*G, nv)
    if beta != 0.0:
        zeros = torch.zeros((h_kv, n_blk * g, 1), dtype=torch.float32, device=q_mean.device)
        qn_rope = torch.linalg.vector_norm(qf[..., :rope_dim], dim=-1, keepdim=True) if rope_dim > 0 else zeros
        qn_nope = torch.linalg.vector_norm(qf[..., rope_dim:], dim=-1, keepdim=True) if rope_dim < d else zeros
        r_f = radii[:, :nv, :].float()
        dot = dot + float(beta) * (qn_rope * r_f[..., 0].unsqueeze(1) + qn_nope * r_f[..., 1].unsqueeze(1))
    return dot.view(h_kv, n_blk, g, nv).amax(dim=2).permute(1, 0, 2).contiguous()


@torch.no_grad()
def score_qblocks_against_sphere(
    q_chunk: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    radii: torch.Tensor,
    signs: torch.Tensor,
    num_valid: int,
    rope_dim: int,
    *,
    q_block_size: int = 128,
    beta: float = 0.10,
    gqa_reduce: str = "max",
    use_dp4a: bool = True,
    causal_rep: bool = False,
) -> torch.Tensor:
    """Score `N_qblk = ceil(chunk_len / B_q)` mean query blocks against prior SphereIndex blocks in one launch.

    Args:
      q_chunk: `(chunk_len, H_q, D)` prefill chunk queries (any float dtype).
      packed / scale / radii: single-request SphereIndex buffers `(H_kv, M_max, D//2)`, `(H_kv, M_max)`,
        `(H_kv, M_max, 2)` (e.g. `pool.sphere_packed[layer, row]`).
      num_valid: number of sealed prior blocks to score (`M_prior`); blocks `>= num_valid` are never read.
      gqa_reduce: `"max"` scores each of the G query heads' block means and takes the max (same as decode);
        `"mean"` averages the G heads first (one query per KV head, G x cheaper).
      use_dp4a: run the `__dp4a` INT8-query kernel (or its PyTorch reference on CPU) instead of FP32.

    Returns:
      `(N_qblk, H_kv, num_valid)` float32 scores.

    On CUDA this is a single batched-mode launch of the (dp4a or FP32) scoring kernel with
    `B_batch = N_qblk` and every row id pointing at the same request; on CPU it runs the PyTorch reference.
    """
    if packed.ndim != 3:
        raise ValueError(f"packed must be 3D (H_kv, M_max, D//2), got {tuple(packed.shape)}")
    if gqa_reduce not in ("max", "mean"):
        raise ValueError(f"gqa_reduce must be 'max' or 'mean', got {gqa_reduce!r}")
    h_kv, m_max, d_half = packed.shape
    d = d_half * 2
    if q_chunk.ndim != 3 or q_chunk.shape[-1] != d or q_chunk.shape[1] % h_kv != 0:
        raise ValueError(f"q_chunk shape {tuple(q_chunk.shape)} incompatible with H_kv={h_kv}, D={d}")
    nv = int(num_valid)
    if nv < 0 or nv > m_max:
        raise ValueError(f"num_valid must be in [0, {m_max}], got {nv}")

    q_mean = qblock_causal_queries(q_chunk, q_block_size) if causal_rep else qblock_mean_queries(q_chunk, q_block_size)  # (N, H_q, D) FP32
    n_blk = q_mean.shape[0]
    if gqa_reduce == "mean":
        g = q_chunk.shape[1] // h_kv
        q_mean = q_mean.view(n_blk, h_kv, g, d).mean(dim=2)
    if n_blk == 0 or nv == 0:
        return torch.full((n_blk, h_kv, nv), float("-inf"), dtype=torch.float32, device=q_chunk.device)

    if not _use_cuda_kernel(q_chunk.device):
        return _score_qblocks_reference(q_mean, packed, scale, radii, signs, nv, rope_dim, beta, use_dp4a)

    q_mean = q_mean.contiguous()
    row_ids = torch.zeros((n_blk,), dtype=torch.int32, device=q_chunk.device)
    scorer = sphere_score_blocks_dp4a if use_dp4a else sphere_score_blocks
    return scorer(
        q_mean,
        packed.unsqueeze(0),
        scale.unsqueeze(0),
        radii.unsqueeze(0),
        signs,
        nv,
        rope_dim,
        beta=beta,
        row_ids=row_ids,
        m_cap=nv,
    )


# ---------------------------------------------------------------------------
# Latency & HBM Bandwidth Benchmark Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_sphere_index_cuda(
    *,
    batch_size: int = 1,
    h_q: int = 32,
    h_kv: int = 4,
    num_blocks: int = 8192,
    block_size: int = 16,
    head_dim: int = 256,
    rope_dim: int = 64,
    q_toks: int = 1,
    beta: float = 0.10,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 10,
    iters: int = 50,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Benchmark SphereIndex sealing and scoring latency + effective HBM bandwidth.

    Uses CUDA events on GPU (or `time.perf_counter` on CPU) and reports bytes/block
    compression against Quest BF16 (`4*D` B) and Quest INT8 (`2*D + 8` B).
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    signs = make_randomized_wht_signs(head_dim, seed=2026, device=dev)

    # Seal benchmark on a realistic prefill slice (capped to avoid OOM on huge M)
    seal_n = min(batch_size * h_kv * num_blocks, 4096)
    k_blocks = torch.randn((seal_n, block_size, head_dim), dtype=dtype, device=dev)
    packed_seal = torch.empty((seal_n, head_dim // 2), dtype=torch.uint8, device=dev)
    scale_seal = torch.empty((seal_n,), dtype=torch.float32, device=dev)
    radii_seal = torch.empty((seal_n, 2), dtype=torch.float16, device=dev)

    # Score benchmark buffers
    packed = torch.randint(1, 255, (batch_size, h_kv, num_blocks, head_dim // 2), dtype=torch.uint8, device=dev)
    scale = torch.rand((batch_size, h_kv, num_blocks), dtype=torch.float32, device=dev).clamp(min=1e-4)
    radii = torch.rand((batch_size, h_kv, num_blocks, 2), dtype=torch.float16, device=dev)
    q = torch.randn((batch_size, q_toks, h_q, head_dim), dtype=dtype, device=dev)
    row_ids = torch.arange(batch_size, dtype=torch.int32, device=dev)
    num_valid = torch.full((batch_size,), num_blocks, dtype=torch.int32, device=dev)
    out_scores = torch.empty((batch_size, h_kv, num_blocks), dtype=torch.float32, device=dev)

    for _ in range(warmup):
        sphere_seal_blocks(k_blocks, signs, rope_dim, packed_seal, scale_seal, radii_seal)
        sphere_score_blocks_batched(
            q, packed, scale, radii, signs, row_ids, num_valid, rope_dim, beta=beta, out_scores=out_scores
        )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

        ev0.record()
        for _ in range(iters):
            sphere_seal_blocks(k_blocks, signs, rope_dim, packed_seal, scale_seal, radii_seal)
        ev1.record()
        torch.cuda.synchronize(dev)
        seal_us = (ev0.elapsed_time(ev1) * 1000.0) / iters

        ev0.record()
        for _ in range(iters):
            sphere_score_blocks_batched(
                q, packed, scale, radii, signs, row_ids, num_valid, rope_dim, beta=beta, out_scores=out_scores
            )
        ev1.record()
        torch.cuda.synchronize(dev)
        score_us = (ev0.elapsed_time(ev1) * 1000.0) / iters
    else:
        t0 = time.perf_counter()
        for _ in range(iters):
            sphere_seal_blocks(k_blocks, signs, rope_dim, packed_seal, scale_seal, radii_seal)
        seal_us = ((time.perf_counter() - t0) * 1e6) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            sphere_score_blocks_batched(
                q, packed, scale, radii, signs, row_ids, num_valid, rope_dim, beta=beta, out_scores=out_scores
            )
        score_us = ((time.perf_counter() - t0) * 1e6) / iters

    bpb = sphere_index_bytes_per_block(head_dim)
    # Effective HBM traffic for scoring: read index (bpb B/block) + write FP32 score (4 B/block) + read Q
    score_bytes = (
        batch_size * h_kv * num_blocks * (bpb + 4)
        + q.numel() * q.element_size()
        + signs.numel() * 4
    )
    score_gbps = (score_bytes / 1e9) / max(score_us * 1e-6, 1e-12)

    seal_bytes = seal_n * (block_size * head_dim * k_blocks.element_size() + bpb)
    seal_gbps = (seal_bytes / 1e9) / max(seal_us * 1e-6, 1e-12)

    quest_bf16_bpb = 4 * head_dim
    quest_int8_bpb = 2 * head_dim + 8

    return {
        "device": str(dev),
        "batch_size": batch_size,
        "h_q": h_q,
        "h_kv": h_kv,
        "num_blocks": num_blocks,
        "tokens_per_req": num_blocks * block_size,
        "head_dim": head_dim,
        "rope_dim": rope_dim,
        "q_toks": q_toks,
        "beta": beta,
        "bytes_per_block": bpb,
        "compression_vs_quest_bf16": quest_bf16_bpb / bpb,
        "compression_vs_quest_int8": quest_int8_bpb / bpb,
        "seal_blocks_n": seal_n,
        "seal_us": seal_us,
        "seal_gbps": seal_gbps,
        "score_us": score_us,
        "score_gbps": score_gbps,
    }
